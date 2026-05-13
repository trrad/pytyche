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
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pytyche.generate.core import compute_potential_outcomes, sample_features

from run_dgp_sweep import (
    SweepConfig,
    build_generator_config,
    sample_config,
)


# ---------------------------------------------------------------------------
# Single-fit runner
# ---------------------------------------------------------------------------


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
) -> dict:
    """Generate data, fit BCF, compute individual + segment diagnostics."""
    from pytyche.bcf.diagnostics import (
        compute_segment_diagnostics,
        compute_slim_diagnostics,
        extract_diagnostics_gpu,
    )
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf

    t0 = time.perf_counter()

    # 1. Generate data from DGP spec
    gen_config, _meta = build_generator_config(sc)
    rng = np.random.default_rng(sc.seed + 1)

    features_df = sample_features(gen_config.feature_sampler, rng, n_visitors)
    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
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
    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)

    data_gen_time = time.perf_counter() - t0
    log_fn(f"data gen {data_gen_time:.1f}s  n={n_visitors:,d}  conv={converted.mean():.1%}")

    # 2. Fit GPU BCF (4ch)
    pi = np.full(len(X), 0.5)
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
    gpu_config = GPUBCFConfig(
        num_burnin=num_burnin,
        num_mcmc=num_mcmc,
        num_gfr_sweeps=num_gfr_sweeps,
        num_chains=num_chains,
        random_seed=sc.seed,
        retain_channel_samples=True,
        retain_topology_history=retain_topology_history,
        **bcf_overrides,
    )

    t_fit = time.perf_counter()
    result = fit_joint_hurdle_bcf(X, Z, Y_rev, pi, gpu_config)
    fit_time = time.perf_counter() - t_fit
    gfr_s = result.phase_timing.get("gfr_seconds", 0) if result.phase_timing else 0
    log_fn(f"BCF fit {fit_time:.1f}s (gfr={gfr_s:.1f}s, sweeps={gpu_config.num_gfr_sweeps})")

    rpv_cate_samples = result.rpv_cate_samples  # (n, S)

    # 3. Build BCFDiagnosticData for compute_slim_diagnostics
    diag = extract_diagnostics_gpu(
        result, Z, Y_rev,
        true_rpv_cate=true_tau,
        true_p0=truth.p0_values,
        true_p1=truth.p1_values,
        true_m0=truth.m0_values,
        true_m1=truth.m1_values,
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
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment-mean SBC calibration sweep")
    parser.add_argument("--n-configs", type=int, default=100)
    parser.add_argument("--scales", type=str, default="250000",
                        help="Comma-separated visitor counts (e.g., 250000,500000,1000000)")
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
    args = parser.parse_args()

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

    scales = [int(s.strip()) for s in args.scales.split(",")]
    tau_tree_values = (
        [int(t.strip()) for t in args.num_trees_tau.split(",")]
        if args.num_trees_tau else [None]
    )
    mu_tree_values = (
        [int(t.strip()) for t in args.num_trees_mu.split(",")]
        if args.num_trees_mu else [None]
    )

    rng = np.random.default_rng(args.master_seed)
    base_configs = [sample_config(i, rng) for i in range(args.n_configs)]

    # Expand: each base config × each scale × each num_trees_tau × each num_trees_mu
    all_configs: list[tuple[SweepConfig, int, int | None, int | None]] = []
    for sc in base_configs:
        for n_vis in scales:
            for n_tau in tau_tree_values:
                for n_mu in mu_tree_values:
                    all_configs.append((sc, n_vis, n_tau, n_mu))

    # Sort by n_visitors to distribute load evenly across workers via modulo
    all_configs.sort(key=lambda c: c[1])

    if args.dry_run:
        # Partition for display
        configs = (
            [c for i, c in enumerate(all_configs) if i % args.num_workers == args.worker_id]
            if args.num_workers > 1 else all_configs
        )
        grid_dims = f"{len(base_configs)} DGPs × {len(scales)} scales"
        if len(tau_tree_values) > 1:
            grid_dims += f" × {len(tau_tree_values)} tau_trees"
        if len(mu_tree_values) > 1:
            grid_dims += f" × {len(mu_tree_values)} mu_trees"
        print(f"Sampled {grid_dims} = {len(all_configs)} total configs")
        if args.num_workers > 1:
            print(f"Worker {args.worker_id}/{args.num_workers}: {len(configs)} configs")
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
            )

            # Save per-config JSON
            config_dir.mkdir(exist_ok=True)
            summary_path.write_text(
                json.dumps(summary, indent=2, default=str) + "\n"
            )

            completed += 1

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
