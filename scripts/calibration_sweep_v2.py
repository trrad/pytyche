"""Variable-DGP SBC calibration sweep — production default for R(p) training.

Generates diverse DGPs (variable cluster structure, cluster count, positive
fraction, effect contrast, signal complexity, cluster weights), fits BCF
(4ch GPU), then computes both individual-level AND segment-level diagnostics
for SBC R(p) correction training.

This is the RunPod default sweep script (calibration_sweep_v2.py). It
produces the R(p) artifact consumed by pytyche.target.sequential at deployment
time via TargetingSimConfig.sbc_correction_path.

Unlike calibration_sweep.py (fixed templates), this uses run_dgp_sweep.py's
random DGP generation — variable-DGP topology sampling is the
methodologically correct sampling for SBC theory, avoiding overfit to known
DGP shapes. It also adds segment-level diagnostics on top of
individual-level, relevant for Thompson allocation gates.

Reliability features:
  --resume         Skip configs with existing summary.json
  --aggregate-only Re-aggregate from disk without fitting
  Error isolation  Failed configs get error stubs, sweep continues
  progress.json    Written after every config for external monitoring
  JAX cleanup      jax.clear_caches() between fits

Usage:
  python scripts/calibration_sweep_v2.py --n-configs 10 --dry-run
  python scripts/calibration_sweep_v2.py --n-configs 100 --scales 250000
  python scripts/calibration_sweep_v2.py --resume --output-dir runs/cal_sweep_v2_...
  python scripts/calibration_sweep_v2.py --aggregate-only --output-dir runs/cal_sweep_v2_...
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

# Configure JAX memory fraction before any transitive jax import. JAX's
# default of 0.75 (~12 GB on a 16 GB card) leaves the GFR autotuner short
# of headroom at large scales (6+ GB transient allocations); 0.95 matches
# the container path in runpod_sweep.py and is required for 4ch fits at
# n_visitors >= ~500k.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

import numpy as np
import pandas as pd

# `from dvclive.live import Live` is lazy — imported inside main()'s sweep loop
# after the early-return paths (--dry-run, --aggregate-only) finish. dvclive is
# only used inside the `with Live(...)` block (per-fit metrics logging); making
# it module-top forced subprocess invocations of this script from Python envs
# without the `tracking` extra installed (e.g. system python, CI dry-run smokes
# in tests/test_bcf/test_topology.py) to fail with ModuleNotFoundError before
# even reaching --dry-run's early-return.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dvclive.live import Live

from pytyche.experiments.manifest import build_manifest, write_manifest
from pytyche.generators.core import compute_potential_outcomes, sample_features

from run_dgp_sweep import (
    SweepConfig,
    build_generator_config,
    sample_calibration_config,
)

#: Generator-family identifier surfaced in dvclive params and in
#: ``manifest.json``'s ``pytyche.calibration.generator_family`` field.
#: This script uses the variable-DGP v2 family from ``run_dgp_sweep``.
_GENERATOR_FAMILY: str = "v2"

from pytyche.calibrate._coverage_levels import COVERAGE_LEVELS, level_suffix


# ---------------------------------------------------------------------------
# Single-fit runner
# ---------------------------------------------------------------------------


def _build_observed(
    experiment_id: str,
    features_df: pd.DataFrame,
    Z: np.ndarray,
    converted: np.ndarray,
    Y_rev: np.ndarray,
):
    """ObservedExperimentData for the public fit boundary.

    Expects rows already in variant-block order (control rows, then
    treatment rows).  Each variant's frame carries ``VISITOR_SCHEMA``,
    the feature columns, and the reserved ``propensity`` column set to
    the design's constant 0.5 (50/50 uniform assignment) — at K=2 the
    extraction adapter forwards this column verbatim rather than falling
    back to the empirical arm share.
    """
    from pytyche.contracts import ObservedExperimentData, VariantData

    variants = []
    for code, name in ((0, "control"), (1, "treatment")):
        mask = np.asarray(Z == code)
        feats = features_df.loc[mask].reset_index(drop=True)
        n = len(feats)
        frame = pd.DataFrame({
            "visitor_id": [f"{name}_v{i}" for i in range(n)],
            "experiment_id": experiment_id,
            "variant": name,
            "converted": converted[mask],
            "revenue": Y_rev[mask],
            "orders_count": converted[mask].astype(np.int64),
            "sessions_count": np.ones(n, dtype=np.int64),
            "propensity": np.full(n, 0.5),
        })
        for col in feats.columns:
            frame[col] = feats[col].to_numpy()
        variants.append(VariantData(
            name=name,
            visitors=frame,
            n_visitors=n,
            n_conversions=int(converted[mask].sum()),
            total_revenue=float(Y_rev[mask].sum()),
        ))
    return ObservedExperimentData(
        experiment_id=experiment_id,
        metric="revenue_per_visitor",
        variants=variants,
    )


def fit_and_diagnose(
    sc: SweepConfig,
    n_visitors: int,
    log_fn,
    *,
    alpha_tau: float | None = None,
    beta_tau: float | None = None,
    num_trees_tau: int | None = None,
    num_trees_mu: int | None = None,
    focal_severity: bool = False,
    num_burnin: int = 100,
    num_mcmc: int = 200,
    num_gfr_sweeps: int = 5,
    num_chains: int = 4,
    retain_topology_history: bool = False,
    save_samples_dir: Path | None = None,
    save_channel_traces_dir: Path | None = None,
) -> dict:
    """Generate data, fit BCF, compute individual + segment diagnostics.

    ``save_samples_dir`` (from ``--save-samples``) writes the consolidated
    ``rpv_cate_samples.npy`` + ``true_cate.npy`` after the fit — the single
    mechanism ``scripts/evaluate_layered_calibration.py`` reads from.

    ``save_channel_traces_dir`` (from ``--save-channel-traces``) sets
    ``GPUBCFConfig.trace_path`` so the per-chunk raw channel ``.npz`` files
    (mu_b/tau_b/mu_c/tau_c/tau0) are persisted for offline diagnostics. The
    two flags are independent: typical pilot use is ``--save-samples`` only
    on the test sweep (~4× less disk than wiring both), with
    ``--save-channel-traces`` opt-in when investigating MCMC behavior.
    """
    from pytyche.bcf.diagnostics import (
        compute_segment_diagnostics,
        compute_slim_diagnostics,
        extract_diagnostics_gpu,
    )
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle import fit_hurdle_bcf

    t0 = time.perf_counter()

    # 1. Generate data from DGP spec
    gen_config, _ = build_generator_config(sc)
    rng = np.random.default_rng(sc.seed + 1)

    features_df = sample_features(gen_config.feature_sampler, rng, n_visitors)
    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    # TruthResult fields are Optional because the dataclass is shared across metric
    # modes; this script only handles revenue_per_visitor where all six are populated.
    # Bind to local names so the type narrowing carries through the rest of the function.
    p0, p1 = truth.p0_values, truth.p1_values
    m0, m1 = truth.m0_values, truth.m1_values
    sigma0, sigma1 = truth.sigma0_values, truth.sigma1_values
    if (p0 is None or p1 is None or m0 is None or m1 is None
            or sigma0 is None or sigma1 is None):
        raise RuntimeError(
            "fit_and_diagnose requires a revenue_per_visitor truth with all "
            "p0/p1/m0/m1/sigma0/sigma1 fields populated; got a TruthResult "
            "with some fields None — check gen_config.metric_mode."
        )
    rpv0 = p0 * m0
    rpv1 = p1 * m1
    true_tau = rpv1 - rpv0

    # Encode features
    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(
        sorted(features_encoded.columns), axis=1,
    )
    X = features_encoded.values.astype(float)
    feature_names = list(features_encoded.columns)

    # 50/50 uniform assignment
    Z = rng.integers(0, 2, size=len(X)).astype(float)
    p_convert = np.where(Z, p1, p0)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, m1, m0)
    sigma_z = np.where(Z, sigma1, sigma0)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)

    data_gen_time = time.perf_counter() - t0
    log_fn(f"data gen {data_gen_time:.1f}s  n={n_visitors:,d}  conv={converted.mean():.1%}")

    # 2. Fit GPU BCF (4ch)
    # The fit boundary extracts arrays in variant-block order (control
    # rows, then treatment rows) — permute every row-aligned array into
    # that order so diagnostics and saved arrays stay aligned with the
    # fitted rows.
    order = np.argsort(Z, kind="stable")
    features_df = features_df.iloc[order].reset_index(drop=True)
    X = X[order]
    Z = Z[order]
    converted = converted[order]
    Y_rev = Y_rev[order]
    true_tau = true_tau[order]
    p0, p1, m0, m1 = p0[order], p1[order], m0[order], m1[order]

    bcf_overrides = {}
    if alpha_tau is not None:
        bcf_overrides["alpha_tau"] = alpha_tau
    if beta_tau is not None:
        bcf_overrides["beta_tau"] = beta_tau
    if num_trees_tau is not None:
        bcf_overrides["num_trees_tau"] = num_trees_tau
    if num_trees_mu is not None:
        bcf_overrides["num_trees_mu"] = num_trees_mu
    if focal_severity:
        bcf_overrides["focal_severity"] = True

    trace_path = (
        str(save_channel_traces_dir) if save_channel_traces_dir is not None else None
    )

    gpu_config = GPUBCFConfig(
        num_burnin=num_burnin,
        num_mcmc=num_mcmc,
        num_gfr_sweeps=num_gfr_sweeps,
        num_chains=num_chains,
        random_seed=sc.seed,
        retain_channel_samples=True,
        retain_topology_history=retain_topology_history,
        trace_path=trace_path,
        **bcf_overrides,
    )

    observed = _build_observed(
        f"calsweep-{sc.config_id}-seed{sc.seed}", features_df, Z, converted, Y_rev,
    )

    t_fit = time.perf_counter()
    # The manifest below reads gpu_config's fields; fit from the same
    # fields so the two cannot drift.
    fit_kwargs = asdict(gpu_config)
    seed = fit_kwargs.pop("random_seed")
    result = fit_hurdle_bcf(observed, pooling="joint", seed=seed, **fit_kwargs)
    fit_time = time.perf_counter() - t_fit
    gfr_s = result.phase_timing.get("gfr_seconds", 0) if result.phase_timing else 0
    log_fn(f"BCF fit {fit_time:.1f}s (gfr={gfr_s:.1f}s, sweeps={gpu_config.num_gfr_sweeps})")

    rpv_cate_samples = result.rpv_cate_samples  # (n, S)

    # 3. Build BCFDiagnosticData for compute_slim_diagnostics
    diag = extract_diagnostics_gpu(
        result, Z, Y_rev,
        true_rpv_cate=true_tau,
        true_p0=p0,
        true_p1=p1,
        true_m0=m0,
        true_m1=m1,
    )

    # 4. Individual-level diagnostics (extended coverage levels)
    metrics = compute_slim_diagnostics(diag)

    # 5. Segment-level diagnostics
    seg_metrics = compute_segment_diagnostics(
        rpv_cate_samples, true_tau, X, feature_names,
        depth=3,
    )

    total_time = time.perf_counter() - t0

    # Merge all metrics
    summary: dict = {
        "config_id": sc.config_id,
        "n_visitors": n_visitors,
        "n_clusters": sc.n_clusters,
        "positive_fraction": sc.positive_fraction,
        "effect_contrast": sc.effect_contrast,
        "signal_complexity": sc.signal_complexity,
        "baseline_rate": sc.baseline_rate,
        "effect_scale": sc.effect_scale,
        "hte_scale": sc.hte_scale,
        "prognostic_scale": sc.prognostic_scale,
        "seed": sc.seed,
        "data_gen_seconds": round(data_gen_time, 1),
        "fit_seconds": round(fit_time, 1),
        "total_seconds": round(total_time, 1),
        "num_gfr_sweeps": gpu_config.num_gfr_sweeps,
        "gfr_seconds": round(gfr_s, 1),
        "num_burnin": gpu_config.num_burnin,
        "num_mcmc": gpu_config.num_mcmc,
        "num_chains": gpu_config.num_chains,
        "alpha_tau": gpu_config.alpha_tau,
        "beta_tau": gpu_config.beta_tau,
        "num_trees_tau": gpu_config.num_trees_tau,
        "num_trees_mu": gpu_config.num_trees_mu,
    }
    # Individual metrics (prefixed with "metrics.")
    for k, v in metrics.items():
        summary[f"metrics.{k}"] = v
    # Segment metrics (prefixed with "seg.")
    for k, v in seg_metrics.items():
        summary[f"seg.{k}"] = v

    # --save-samples: persist the consolidated posterior arrays the test-sweep
    # evaluation harness (scripts/evaluate_layered_calibration.py) reads via
    # np.load. The chunked channel .npz files written by GPUBCFConfig.trace_path
    # capture raw per-chain channels for offline analysis; rpv_cate_samples.npy
    # is the single mechanism the evaluation pipeline consumes.
    if save_samples_dir is not None:
        save_samples_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_samples_dir / "rpv_cate_samples.npy", rpv_cate_samples)
        np.save(save_samples_dir / "true_cate.npy", true_tau)

    return summary


def _safe(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return ""
    return str(val)


def _write_progress(
    output_dir: Path,
    completed: int,
    failed: int,
    skipped: int,
    total: int,
    last_config: str,
    elapsed_s: float,
) -> None:
    """Write progress.json to output dir for external monitoring."""
    remaining = total - completed - failed - skipped
    avg_time = elapsed_s / completed if completed > 0 else 0.0
    estimated_remaining = avg_time * remaining

    progress = {
        "completed": completed,
        "failed": failed,
        "skipped": skipped,
        "total": total,
        "last_config": last_config,
        "elapsed_s": round(elapsed_s, 1),
        "estimated_remaining_s": round(estimated_remaining, 1),
    }
    (output_dir / "progress.json").write_text(
        json.dumps(progress, indent=2) + "\n"
    )


def _aggregate_from_disk(sweep_dir: Path) -> None:
    """Re-read all config_*/summary.json from disk and write aggregate.csv.

    Skips error stubs (have "error" key but no metrics). Builds column union
    across all configs so heterogeneous summaries still produce a valid CSV.
    """
    summaries: list[dict] = []
    for summary_path in sorted(sweep_dir.glob("config_*/summary.json")):
        with open(summary_path) as f:
            data = json.load(f)
        # Skip error stubs
        if "error" in data and not any(k.startswith("metrics.") for k in data):
            continue
        summaries.append(data)

    if not summaries:
        print("No completed results found for aggregation.", file=sys.stderr)
        return

    # Union of all columns, preserving insertion order
    all_columns: list[str] = []
    seen: set[str] = set()
    for s in summaries:
        for k in s:
            if k not in seen:
                all_columns.append(k)
                seen.add(k)

    csv_path = sweep_dir / "aggregate.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_columns, extrasaction="ignore")
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: _safe(v) for k, v in s.items()})

    print(f"  aggregate.csv: {len(summaries)} rows, {len(all_columns)} columns", file=sys.stderr)


# ---------------------------------------------------------------------------
# Per-sweep manifest + per-fit dvclive logging helpers
# ---------------------------------------------------------------------------


def _compute_experiment_id() -> str:
    """Build the ``{iso8601}_{short_sha}`` experiment_id required by the manifest schema.

    Matches the regex
    ``^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}-[0-9]{2}-[0-9]{2}Z_[0-9a-f]{7,40}$``
    declared in ``docs/specs/experiment-manifest-schema.json``.
    """
    iso = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    short_sha = subprocess.run(
        ["git", "rev-parse", "--short=7", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return f"{iso}_{short_sha}"


def _write_sweep_manifest(
    sweep_dir: Path,
    args: argparse.Namespace,
    scales: list[int],
) -> None:
    """Build + write ``manifest.json`` to ``sweep_dir``.

    Populates the ``pytyche.calibration`` namespace with master_seed,
    n_configs, scales, generator_family, sweep_kind, save_samples, plus
    links.trained_correction_from when set.
    """
    calibration_ext: dict[str, object] = {
        "master_seed": args.master_seed,
        "n_configs": args.n_configs,
        "scales": list(scales),
        "generator_family": _GENERATOR_FAMILY,
        "sweep_kind": args.sweep_kind,
        "save_samples": bool(args.save_samples),
    }
    if args.links_trained_from is not None:
        # Carry both identifiers: sweep_id is locatable from params.yaml +
        # `runs/<sweep_id>/`; experiment_id is globally unique (timestamp+sha)
        # and matches the train sweep's `manifest.json[experiment_id]`. The
        # train sweep's manifest is read here so the experiment_id resolves at
        # link time rather than asking the caller to provide both.
        link: dict[str, str] = {"trained_correction_from": args.links_trained_from}
        train_manifest_path = (
            sweep_dir.parent / args.links_trained_from / "manifest.json"
        )
        if train_manifest_path.exists():
            with open(train_manifest_path) as f:
                link["trained_correction_experiment_id"] = json.load(f)["experiment_id"]
        calibration_ext["links"] = link

    # Resolve GPUBCFConfig defaults so the manifest is self-describing — a
    # consumer reading manifest.json alone sees the actual values used, not
    # `null` placeholders meaning "no CLI override." Imports inside the
    # function so this script's --help / --dry-run paths don't drag in JAX.
    from pytyche.bcf.config import GPUBCFConfig  # noqa: PLC0415
    _default = GPUBCFConfig()

    manifest = build_manifest(
        experiment_id=_compute_experiment_id(),
        params={
            "n_burnin": args.num_burnin,
            "num_mcmc": args.num_mcmc,
            "num_gfr_sweeps": args.num_gfr_sweeps,
            "num_chains": args.num_chains,
            # CLI override OR GPUBCFConfig default, resolved at write time.
            "alpha_tau": (
                args.alpha_tau if args.alpha_tau is not None else _default.alpha_tau
            ),
            "beta_tau": (
                args.beta_tau if args.beta_tau is not None else _default.beta_tau
            ),
            "num_trees_tau": (
                args.num_trees_tau if args.num_trees_tau is not None
                else _default.num_trees_tau
            ),
            "num_trees_mu": (
                args.num_trees_mu if args.num_trees_mu is not None
                else _default.num_trees_mu
            ),
            # GPUBCFConfig defaults the harness doesn't override (captured for
            # reproducibility — alpha_mu/beta_mu/max_depth/etc.).
            "alpha_mu": _default.alpha_mu,
            "beta_mu": _default.beta_mu,
            "max_depth": _default.max_depth,
            "num_cuts": _default.num_cuts,
            "min_samples_leaf": _default.min_samples_leaf,
            "gfr_backend": _default.gfr_backend,
            "focal_severity": bool(args.focal_severity),
            "patch_bartz": bool(args.patch_bartz),
            "retain_topology": bool(args.retain_topology),
        },
        pytyche_extensions={"calibration": calibration_ext},
        data_provenance={"kind": "synthetic", "seed": args.master_seed},
    )
    write_manifest(manifest, sweep_dir / "manifest.json")


def _log_fit_to_dvclive(
    live: Live,
    sc: SweepConfig,
    n_visitors: int,
    summary: dict,
) -> None:
    """Log the per-fit metrics + params enumerated in the experiment-tracking spec.

    Metrics: ``coverage_<suffix>`` for each level in ``COVERAGE_LEVELS``,
    plus ``rmse``, ``bias``, ``wall_seconds``. Params: ``config_seed``
    (per-fit derived seed), ``n_visitors``, ``generator_family``.
    """
    for level in COVERAGE_LEVELS:
        key = f"metrics.coverage_{level_suffix(level)}"
        if key in summary:
            live.log_metric(f"coverage_{level_suffix(level)}", float(summary[key]))

    if "metrics.rmse" in summary:
        live.log_metric("rmse", float(summary["metrics.rmse"]))
    if "metrics.bias" in summary:
        live.log_metric("bias", float(summary["metrics.bias"]))
    if "total_seconds" in summary:
        live.log_metric("wall_seconds", float(summary["total_seconds"]))

    live.log_param("config_seed", sc.seed)
    live.log_param("n_visitors", n_visitors)
    live.log_param("generator_family", _GENERATOR_FAMILY)


def _log_fit_failure_to_dvclive(
    live: Live,
    sc: SweepConfig,
    n_visitors: int,
) -> None:
    """Log NaN metrics + 0.0 wall for a failed fit.

    Keeps the metrics file aligned step-for-step with the per-config grid so
    downstream readers don't have to special-case missing rows. Params are
    still logged so the failed fit is identifiable.
    """
    for level in COVERAGE_LEVELS:
        live.log_metric(f"coverage_{level_suffix(level)}", float("nan"))
    live.log_metric("rmse", float("nan"))
    live.log_metric("bias", float("nan"))
    live.log_metric("wall_seconds", 0.0)

    live.log_param("config_seed", sc.seed)
    live.log_param("n_visitors", n_visitors)
    live.log_param("generator_family", _GENERATOR_FAMILY)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment-mean SBC calibration sweep")
    parser.add_argument("--n-configs", type=int, default=100)
    parser.add_argument(
        "--scales",
        type=str,
        default="250000",
        help=(
            "Comma-separated visitor counts (e.g., 250000,500000,1000000), or "
            "'auto' to use each config's v2-sampled n_visitors_per_round."
        ),
    )
    parser.add_argument(
        "--replicates-per-config",
        type=int,
        default=1,
        help=(
            "Number of replicate fits per (config, scale) cell. Replicates "
            "share the SweepConfig DGP-class but offset the seed deterministically "
            "(seed += rep_idx * 1_000_003), so data draws + MCMC chains differ."
        ),
    )
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--master-seed", type=int, default=2026_0325)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Skip configs with existing summary.json")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Skip fitting; re-aggregate from existing summary.json files")
    parser.add_argument("--alpha-tau", type=float, default=None,
                        help="Override alpha_tau tree prior (default: GPUBCFConfig default)")
    parser.add_argument("--beta-tau", type=float, default=None,
                        help="Override beta_tau tree prior (default: GPUBCFConfig default)")
    parser.add_argument("--num-trees-tau", type=str, default=None,
                        help="Override num_trees_tau (int or comma-separated list for grid)")
    parser.add_argument("--num-trees-mu", type=str, default=None,
                        help="Override num_trees_mu (int or comma-separated list for grid)")
    parser.add_argument("--focal-severity", action="store_true",
                        help="Upweight severity LML by n/n_conv in split decisions")
    parser.add_argument("--num-burnin", type=int, default=100)
    parser.add_argument("--num-mcmc", type=int, default=200)
    parser.add_argument("--num-gfr-sweeps", type=int, default=5)
    parser.add_argument("--num-chains", type=int, default=4)
    parser.add_argument("--patch-bartz", action="store_true",
                        help="Apply pytyche.bcf._bartz_patch.apply_patch() before fitting "
                             "(traverse_tree unroll=1; required for >=750k×4ch on 16 GB cards)")
    parser.add_argument(
        "--retain-topology",
        action="store_true",
        help=(
            "Retain per-iter per-tree topology hashes + move metadata across "
            "the full burn-in + MCMC trace, surfaced as topology.* / topology.mu.* / "
            "topology.tau.* keys in summary.json via compute_slim_diagnostics. "
            "Memory cost: ~14 bytes per (chain, iter, tree) entry — ~4 MB at "
            "production defaults (4 chains x 300 iters x 250 trees), ~140 MB at "
            "10000 iters with the same shape. Off by default."
        ),
    )
    parser.add_argument("--worker-id", type=int, default=0,
                        help="Worker index for manifest partitioning (0-indexed)")
    parser.add_argument("--num-workers", type=int, default=1,
                        help="Total number of workers")
    parser.add_argument(
        "--sweep-kind",
        choices=["train", "test", "exploratory"],
        default="exploratory",
        help=(
            "Sweep kind, surfaced in manifest.json's "
            "pytyche.calibration.sweep_kind field. Default 'exploratory' for "
            "ad-hoc runs; 'train' for sweeps that produce R(p) corrections "
            "and 'test' for sweeps that evaluate them."
        ),
    )
    parser.add_argument(
        "--links-trained-from",
        type=str,
        default=None,
        help=(
            "experiment_id of the train sweep this test sweep evaluates. "
            "Populates manifest.json's "
            "pytyche.calibration.links.trained_correction_from. Only "
            "meaningful when --sweep-kind test."
        ),
    )
    parser.add_argument(
        "--save-samples",
        action="store_true",
        help=(
            "Persist per-fit rpv_cate_samples.npy + true_cate.npy under each "
            "config dir. Required for the test sweep's evaluation pipeline; "
            "off by default — train sweeps don't need the per-fit posterior "
            "arrays on disk. ~800MB per fit."
        ),
    )
    parser.add_argument(
        "--save-channel-traces",
        action="store_true",
        help=(
            "Persist per-chunk raw channel traces (mu_b/tau_b/mu_c/tau_c/tau0 "
            ".npz files) under each config dir via GPUBCFConfig.trace_path. "
            "For offline MCMC diagnostics — NOT required by the evaluation "
            "pipeline. Independent of --save-samples; can be combined. "
            "~3.2GB per fit."
        ),
    )
    args = parser.parse_args()

    # Reject malformed flag combos loudly (per CLAUDE.md "errors must be visible").
    if args.links_trained_from is not None and args.sweep_kind != "test":
        parser.error(
            "--links-trained-from is only meaningful with --sweep-kind test "
            f"(got --sweep-kind {args.sweep_kind!r})"
        )

    if args.patch_bartz:
        from pytyche.bcf import _bartz_patch
        _bartz_patch.apply_patch()
        print("[cal_sweep_v2] applied pytyche.bcf._bartz_patch (unroll=1)", file=sys.stderr)

    # Aggregate-only mode: re-read from disk, no fitting
    if args.aggregate_only:
        if not args.output_dir:
            parser.error("--aggregate-only requires --output-dir")
        sweep_dir = Path(args.output_dir)
        print(f"Aggregating results from {sweep_dir}/", file=sys.stderr)
        _aggregate_from_disk(sweep_dir)
        return

    scales_auto = args.scales.strip().lower() == "auto"
    scales = (
        [] if scales_auto
        else [int(s.strip()) for s in args.scales.split(",")]
    )
    tau_tree_values = (
        [int(t.strip()) for t in args.num_trees_tau.split(",")]
        if args.num_trees_tau else [None]
    )
    mu_tree_values = (
        [int(t.strip()) for t in args.num_trees_mu.split(",")]
        if args.num_trees_mu else [None]
    )

    rng = np.random.default_rng(args.master_seed)
    base_configs = [sample_calibration_config(i, rng) for i in range(args.n_configs)]

    # Expand: base config × scale × num_trees_tau × num_trees_mu × replicate.
    # In auto-scale mode, each config contributes a single scale (its v2-sampled
    # n_visitors_per_round) instead of multiplying across a CLI-supplied list.
    all_configs: list[tuple[SweepConfig, int, int | None, int | None]] = []
    for sc in base_configs:
        per_config_scales = [sc.n_visitors_per_round] if scales_auto else scales
        for n_vis in per_config_scales:
            for n_tau in tau_tree_values:
                for n_mu in mu_tree_values:
                    for rep_idx in range(args.replicates_per_config):
                        sc_rep = (
                            sc if rep_idx == 0
                            else replace(sc, seed=sc.seed + rep_idx * 1_000_003)
                        )
                        all_configs.append((sc_rep, n_vis, n_tau, n_mu))

    # Sort by n_visitors to distribute load evenly across workers via modulo
    all_configs.sort(key=lambda c: c[1])

    if args.dry_run:
        # Partition for display
        configs = (
            [c for i, c in enumerate(all_configs) if i % args.num_workers == args.worker_id]
            if args.num_workers > 1 else all_configs
        )
        scale_str = "auto (per-config)" if scales_auto else f"{len(scales)} scales"
        grid_dims = f"{len(base_configs)} DGPs × {scale_str}"
        if args.replicates_per_config > 1:
            grid_dims += f" × {args.replicates_per_config} replicates"
        if len(tau_tree_values) > 1:
            grid_dims += f" × {len(tau_tree_values)} tau_trees"
        if len(mu_tree_values) > 1:
            grid_dims += f" × {len(mu_tree_values)} mu_trees"
        print(f"Sampled {grid_dims} = {len(all_configs)} total configs")
        if args.num_workers > 1:
            print(f"Worker {args.worker_id}/{args.num_workers}: {len(configs)} configs")
        if scales_auto:
            unique_n_vis = sorted({n_vis for _, n_vis, _, _ in all_configs})
            print(f"Scales: auto — sampled {len(unique_n_vis)} unique values from v2 "
                  f"(range {min(unique_n_vis):,d}–{max(unique_n_vis):,d})")
        else:
            print(f"Scales: {', '.join(f'{s:,d}' for s in scales)}")
        print(f"retain_topology_history={args.retain_topology}")
        if len(tau_tree_values) > 1:
            print(f"Tau trees: {', '.join(str(t) for t in tau_tree_values)}")
        if len(mu_tree_values) > 1:
            print(f"Mu trees: {', '.join(str(t) for t in mu_tree_values)}")
        print()
        header = f"{'id':>4} {'clust':>5} {'pos%':>5} {'contr':>5} {'signal':>6} {'eff':>5} {'base':>5} {'hte':>5} {'prog':>5} {'n_vis':>9} {'T_tau':>5} {'T_mu':>5} {'seed':>6}"
        print(header)
        print("-" * len(header))
        for i, (sc, n_vis, n_tau, n_mu) in enumerate(configs[:40]):
            t_tau_str = f"{n_tau:5d}" if n_tau is not None else "  def"
            t_mu_str = f"{n_mu:5d}" if n_mu is not None else "  def"
            print(
                f"{i:4d} {sc.n_clusters:5d} {sc.positive_fraction:5.2f} "
                f"{sc.effect_contrast:5.3f} {sc.signal_complexity:>6} {sc.effect_scale:5.2f} "
                f"{sc.baseline_rate:5.3f} {sc.hte_scale:5.2f} {sc.prognostic_scale:5.2f} "
                f"{n_vis:>9,d} {t_tau_str} {t_mu_str} {sc.seed:6d}"
            )
        if len(configs) > 40:
            print(f"  ... ({len(configs) - 40} more)")
        from collections import Counter
        print(f"\nN clusters: {sorted(Counter(sc.n_clusters for sc, *_ in configs).items())}")
        print(f"Positive fraction: [{min(sc.positive_fraction for sc, *_ in configs):.2f}, {max(sc.positive_fraction for sc, *_ in configs):.2f}]")
        return

    # Output directory
    if args.output_dir:
        sweep_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        sweep_dir = Path("runs") / f"cal_sweep_v2_{timestamp}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Build + write per-sweep manifest.json. The experiment_id format
    # ({iso8601}_{short_sha}) matches the JSON Schema pattern at
    # docs/specs/experiment-manifest-schema.json. We compute it independently
    # of the sweep-dir timestamp so the legacy `cal_sweep_v2_<stamp>/` naming
    # stays stable — the manifest's experiment_id is the canonical cross-sweep
    # identifier (used by --links-trained-from etc.).
    _write_sweep_manifest(sweep_dir, args, scales)

    # Save full manifest BEFORE partitioning (recoverable if any worker crashes)
    full_configs_data = []
    for i, (sc, n_vis, n_tau, n_mu) in enumerate(all_configs):
        d = {k: v for k, v in asdict(sc).items() if k != "dgp_spec"}
        d["n_visitors"] = n_vis
        d["num_trees_tau"] = n_tau
        d["num_trees_mu"] = n_mu
        d["full_index"] = i
        full_configs_data.append(d)
    (sweep_dir / "configs.json").write_text(
        json.dumps(full_configs_data, indent=2, default=str) + "\n"
    )

    # Worker partitioning: each worker takes every Nth entry
    if args.num_workers > 1:
        configs = [c for i, c in enumerate(all_configs) if i % args.num_workers == args.worker_id]
    else:
        configs = list(all_configs)

    grid_desc = f"{len(base_configs)} DGPs × {len(scales)} scales"
    if len(tau_tree_values) > 1:
        grid_desc += f" × {len(tau_tree_values)} tau_trees"
    if len(mu_tree_values) > 1:
        grid_desc += f" × {len(mu_tree_values)} mu_trees"
    print(f"Segment-Mean SBC Calibration Sweep", file=sys.stderr)
    print(f"  configs: {len(configs)} ({grid_desc})", file=sys.stderr)
    if args.num_workers > 1:
        print(f"  worker: {args.worker_id}/{args.num_workers} ({len(configs)} of {len(all_configs)} configs)", file=sys.stderr)
    print(f"  scales: {', '.join(f'{s:,d}' for s in scales)}", file=sys.stderr)
    if len(tau_tree_values) > 1:
        print(f"  tau_trees: {', '.join(str(t) for t in tau_tree_values)}", file=sys.stderr)
    if args.alpha_tau is not None or args.beta_tau is not None:
        print(f"  tau prior: alpha_tau={args.alpha_tau}, beta_tau={args.beta_tau}", file=sys.stderr)
    print(f"  output: {sweep_dir}/", file=sys.stderr)
    if args.resume:
        print(f"  resume: enabled", file=sys.stderr)
    print(file=sys.stderr)

    completed = 0
    failed = 0
    skipped = 0
    sweep_t0 = time.perf_counter()
    total = len(configs)

    # Wrap the per-fit loop with dvclive.Live so each fit gets a step entry
    # under <sweep_dir>/dvclive/. dvcyaml=False and save_dvc_exp=False keep
    # this from auto-creating dvc.yaml stages — the pipeline (dvc.yaml at
    # repo root) is managed separately.
    #
    # Lazy import: --dry-run and --aggregate-only return earlier (lines 569,
    # 601) without ever reaching this loop, so we don't need dvclive at module
    # load. Keeping the import here means subprocess invocations from Python
    # envs without the `tracking` extra (system python in test_topology, etc.)
    # can still exercise the dry-run path.
    from dvclive.live import Live  # noqa: PLC0415

    with Live(
        dir=str(sweep_dir / "dvclive"),
        save_dvc_exp=False,
        dvcyaml=False,
    ) as live:
        for idx, (sc, n_vis, n_tau, n_mu) in enumerate(configs):
            config_dir = sweep_dir / f"config_{idx:04d}"
            summary_path = config_dir / "summary.json"
            config_label = f"config_{idx:04d}"

            # Resume: skip if summary.json already exists
            if args.resume and summary_path.exists():
                print(f"[{idx + 1}/{total}] {config_label} — skipped (exists)", file=sys.stderr)
                skipped += 1
                _write_progress(
                    sweep_dir, completed, failed, skipped, total,
                    config_label, time.perf_counter() - sweep_t0,
                )
                continue

            elapsed = time.perf_counter() - sweep_t0
            rate = completed / elapsed if elapsed > 0 and completed > 0 else 0
            remaining = total - idx
            eta_h = (remaining / rate / 3600) if rate > 0 else 0

            tau_desc = f" T_tau={n_tau}" if n_tau is not None else ""
            mu_desc = f" T_mu={n_mu}" if n_mu is not None else ""
            print(
                f"[{idx + 1}/{total}] "
                f"{sc.n_clusters}clust pos={sc.positive_fraction:.2f} "
                f"eff={sc.effect_scale:.2f} n={n_vis:,d}{tau_desc}{mu_desc} "
                f"(ETA {eta_h:.1f}h)",
                file=sys.stderr,
            )

            def log_fn(msg: str) -> None:
                print(f"    {msg}", file=sys.stderr)

            try:
                summary = fit_and_diagnose(
                    sc, n_vis, log_fn,
                    alpha_tau=args.alpha_tau,
                    beta_tau=args.beta_tau,
                    num_trees_tau=n_tau,
                    num_trees_mu=n_mu,
                    focal_severity=args.focal_severity,
                    num_burnin=args.num_burnin,
                    num_mcmc=args.num_mcmc,
                    num_gfr_sweeps=args.num_gfr_sweeps,
                    num_chains=args.num_chains,
                    retain_topology_history=args.retain_topology,
                    save_samples_dir=config_dir if args.save_samples else None,
                    save_channel_traces_dir=(
                        config_dir if args.save_channel_traces else None
                    ),
                )

                # Save per-config JSON
                config_dir.mkdir(exist_ok=True)
                summary_path.write_text(
                    json.dumps(summary, indent=2, default=str) + "\n"
                )

                completed += 1

                # Per-fit dvclive logging. Params logged every step are
                # idempotent; dvclive deduplicates.
                _log_fit_to_dvclive(live, sc, n_vis, summary)

                cov90 = summary.get("metrics.coverage_90", "?")
                seg_cov90 = summary.get("seg.seg_coverage_90", "?")
                print(
                    f"    done — cov90={cov90} seg_cov90={seg_cov90} "
                    f"({summary['total_seconds']:.0f}s)",
                    file=sys.stderr,
                )

            except Exception as e:
                # Write error stub so resume skips this config
                config_dir.mkdir(exist_ok=True)
                summary_path.write_text(json.dumps({
                    "config_id": getattr(sc, "config_id", config_label),
                    "error": str(e),
                    "n_visitors": n_vis,
                    "seed": sc.seed,
                }, indent=2) + "\n")
                failed += 1
                print(f"    FAILED: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc(file=sys.stderr)
                # Log the failure to dvclive too so the metrics file has an
                # entry for every config (per-step alignment). Coverage +
                # rmse + bias are NaN; wall_seconds is 0.0; params still
                # describe what was attempted.
                _log_fit_failure_to_dvclive(live, sc, n_vis)

            # Advance the dvclive step counter once per config (completed or
            # failed). Skipped configs (resume hit) do not advance the step
            # so the metrics file reflects only fits actually attempted in
            # this invocation.
            live.next_step()

            _write_progress(
                sweep_dir, completed, failed, skipped, total,
                config_label, time.perf_counter() - sweep_t0,
            )

            # Clear JAX caches between fits to prevent memory accumulation
            try:
                import jax
                jax.clear_caches()
            except ImportError:
                pass

    # Aggregate from disk (not in-memory list) — safe after crashes
    print(f"\nAggregating results from disk...", file=sys.stderr)
    _aggregate_from_disk(sweep_dir)

    total_time = time.perf_counter() - sweep_t0
    print(f"\nSweep complete: {completed} ok, {failed} failed, {skipped} skipped, {total_time / 3600:.1f}h", file=sys.stderr)
    print(f"Results: {sweep_dir}/", file=sys.stderr)

    # Auto-stop RunPod pod when sweep completes (avoids billing for idle time)
    _runpod_auto_stop()


def _runpod_auto_stop() -> None:
    """Stop the current RunPod pod if running on one."""
    import os
    import subprocess

    pod_id = os.environ.get("RUNPOD_POD_ID")
    if not pod_id:
        return

    print(f"\nStopping RunPod pod {pod_id}...", file=sys.stderr)
    try:
        subprocess.run(["runpodctl", "stop", "pod", pod_id], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        print(f"Failed to stop pod: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
