"""Fixed-template SBC sweep + prior-sensitivity specialist.

Generates a manifest of BCF fit configurations via random sampling (default)
or Latin Hypercube Sampling over fixed DGP templates (constant,
monotone_gradient, clustered_realistic, clustered_complex), runs each fit
sequentially, collects slim diagnostics (coverage, rank, RMSE,
miscalibration), and produces an aggregate summary.

Role: prior-sensitivity specialist. Use --sweep-hyperparams to jointly vary
DGP × BCF prior knobs (alpha_tau, beta_tau, num_trees_*, focal_severity) for
prior-sensitivity research. Also the fallback for LHS sampling.

For production SBC R(p) training (variable-DGP topology sampling), use
calibration_sweep_v2.py instead — it is the RunPod default.

Usage:
  # Dry run — generate manifest, print summary, exit
  python scripts/calibration_sweep.py --n-configs 4 --scales 5000 --dry-run

  # Smoke test — 4 fast fits
  python scripts/calibration_sweep.py --n-configs 4 --scales 5000 --num-mcmc 50 --num-burnin 50

  # Prior-sensitivity sweep (joint DGP × BCF hyperparameter variation)
  python scripts/calibration_sweep.py --n-configs 100 --scales 250000 --sweep-hyperparams

  # LHS sampling (backward compat)
  python scripts/calibration_sweep.py --sampling lhs --n-configs 10 --seeds 42,123,456

  # Resume interrupted sweep
  python scripts/calibration_sweep.py --output-dir runs/cal_sweep_20260310_120000 --resume

  # RunPod: explicitly request this script instead of the v2 default
  python runpod_sweep.py launch --sweep-script calibration_sweep.py \\
    --sweep-args "--n-configs 100 --scales 250000 --sweep-hyperparams"
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

# Template sets — clustered templates have extra dimensions
UNIVERSAL_TEMPLATES = ("constant", "monotone_gradient")
CLUSTERED_TEMPLATES = ("clustered_realistic", "clustered_complex")
ALL_TEMPLATES = UNIVERSAL_TEMPLATES + CLUSTERED_TEMPLATES

# Template weights for random sampling (clustered templates get 2× weight)
TEMPLATE_WEIGHTS: dict[str, float] = {
    "constant": 1.0,
    "monotone_gradient": 1.0,
    "clustered_realistic": 2.0,
    "clustered_complex": 2.0,
}

# ---------------------------------------------------------------------------
# Knob specifications for random sampling
# ---------------------------------------------------------------------------

# DGP knobs — each config draws from these distributions.
# Dispatch: "values" → categorical, "discrete"+center → discrete truncnorm,
#           "discrete" (no center) → uniform randint, "center" → truncnorm,
#           low+high only → uniform continuous.
KNOB_DEFAULTS: dict[str, dict[str, Any]] = {
    # Continuous: truncated normal — center + range, focused exploration
    "effect_scale":   {"center": 0.4, "low": 0.05, "high": 0.8},
    "baseline_rate":  {"center": 0.08, "low": 0.02, "high": 0.15},
    "severity_sigma": {"center": 0.6, "low": 0.2, "high": 1.2},
    "hte_scale":      {"center": 0.5, "low": 0.0, "high": 1.0},      # clustered only
    # Discrete range: uniform randint
    "n_nuisance":     {"low": 2, "high": 30, "discrete": True},
    "n_correlated":   {"low": 0, "high": 10, "discrete": True},       # clustered only
}

# BCF hyperparameter knobs (used with --sweep-hyperparams)
HYPER_DEFAULTS: dict[str, dict[str, Any]] = {
    "num_gfr":    {"center": 5, "low": 2, "high": 8, "discrete": True},
    "num_burnin": {"center": 100, "low": 50, "high": 400, "discrete": True},
}

# Which knobs apply only to clustered templates
CLUSTERED_ONLY_KNOBS = {"hte_scale", "n_correlated"}

# VRAM model — fitted to sweep measurements (500k–8M, 1–4 chains, 5% buffer).
# Two-component: shared input data + per-chain (fixed overhead + scaling).
# total_gb = SHARED_PER_M * N_m + num_chains * (FIXED_PER_CHAIN + PER_CHAIN_PER_M * N_m)
VRAM_SHARED_GB_PER_MILLION = 2.309       # input data: X, y, basis (allocated once)
VRAM_FIXED_GB_PER_CHAIN = 0.972          # tree structures, priors (per chain)
VRAM_PER_CHAIN_GB_PER_MILLION = 2.544    # leaf_indices, z, state (per chain per M)


# ---------------------------------------------------------------------------
# Knob sampling
# ---------------------------------------------------------------------------


def sample_knob(rng: np.random.Generator, spec: dict[str, Any]) -> Any:
    """Draw a single value from a knob specification.

    Dispatch logic:
    - Has "values" → categorical: rng.choice(values)
    - Has "discrete": True + "center" → discrete truncated normal
    - Has "discrete": True (no center) → uniform rng.integers(low, high+1)
    - Has "center" → continuous truncated normal, sigma = (high - low) / 4
    - Has only "low", "high" → continuous uniform
    """
    if "values" in spec:
        return rng.choice(spec["values"])

    low, high = spec["low"], spec["high"]
    is_discrete = spec.get("discrete", False)

    if "center" in spec:
        from scipy.stats import truncnorm

        center = spec["center"]
        sigma = (high - low) / 4
        a = (low - center) / sigma
        b = (high - center) / sigma
        val = truncnorm.rvs(a, b, loc=center, scale=sigma, random_state=rng)
        if is_discrete:
            return int(np.clip(round(val), low, high))
        return float(val)

    if is_discrete:
        return int(rng.integers(low, high + 1))

    return float(rng.uniform(low, high))


def sample_knobs(
    rng: np.random.Generator,
    template: str,
    sweep_hyperparams: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample DGP knobs (and optionally hyperparams) for a template.

    Returns (dgp_params, hyper_overrides).
    """
    is_clustered = template in CLUSTERED_TEMPLATES

    dgp_params: dict[str, Any] = {}
    for name, spec in KNOB_DEFAULTS.items():
        if name in CLUSTERED_ONLY_KNOBS and not is_clustered:
            continue
        dgp_params[name] = sample_knob(rng, spec)

    hyper_overrides: dict[str, Any] = {}
    if sweep_hyperparams:
        for name, spec in HYPER_DEFAULTS.items():
            hyper_overrides[name] = sample_knob(rng, spec)

    return dgp_params, hyper_overrides


# ---------------------------------------------------------------------------
# VRAM estimation
# ---------------------------------------------------------------------------


def estimate_vram_gb(n_visitors: int, num_chains: int) -> float:
    """Estimate GPU VRAM usage in GB.

    Two-component model fitted to sweep measurements (500k–8M visitors,
    1–4 chains). Accounts for shared input data (allocated once) and
    per-chain state (tree structures + leaf indices). Includes 5% buffer.
    """
    n_m = n_visitors / 1_000_000
    return (
        VRAM_SHARED_GB_PER_MILLION * n_m
        + num_chains * (VRAM_FIXED_GB_PER_CHAIN + VRAM_PER_CHAIN_GB_PER_MILLION * n_m)
    )


def detect_gpu_vram_gb() -> float | None:
    """Auto-detect available GPU VRAM in GB. Returns None if unavailable."""
    import subprocess
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            mib = int(result.stdout.strip().split("\n")[0])
            return mib / 1024
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return None


# ---------------------------------------------------------------------------
# Manifest generation — random sampling (default)
# ---------------------------------------------------------------------------


def generate_manifest_random(
    n_configs: int,
    templates: tuple[str, ...],
    scales: list[int],
    num_chains: int = 4,
    rng_seed: int = 0,
    sweep_hyperparams: bool = False,
    chain_seed_offset: int = 0,
) -> list[dict[str, Any]]:
    """Generate randomly-sampled manifest of fit configurations.

    Each config gets a unique seed from the RNG. Templates are drawn
    with weights (clustered 2×). Each config is crossed with all scales.

    Parameters
    ----------
    n_configs :
        Total number of DGP configurations to generate (not per-template).
    scales :
        Visitor counts — each config is crossed with all scales.
    num_chains :
        Chain count for all configs.
    chain_seed_offset :
        Offset for split-chain mode. When > 0, adds to seed and appends
        _chain{offset} to config_id. Use for recombining split chains.
    """
    rng = np.random.default_rng(rng_seed)

    # Build template weights for the requested templates
    weights = np.array([TEMPLATE_WEIGHTS.get(t, 1.0) for t in templates])
    weights = weights / weights.sum()

    # Draw template assignments
    template_draws = rng.choice(list(templates), size=n_configs, p=weights)

    manifest: list[dict[str, Any]] = []
    for idx in range(n_configs):
        template = template_draws[idx]
        dgp_params, hyper_overrides = sample_knobs(
            rng, template, sweep_hyperparams,
        )
        base_seed = int(rng.integers(0, 2**31))
        seed = base_seed + chain_seed_offset

        chain_tag = f"_chain{chain_seed_offset}" if chain_seed_offset > 0 else ""

        for n_visitors in scales:
            scale_tag = (
                f"n{n_visitors // 1000}k"
                if n_visitors >= 1000
                else f"n{n_visitors}"
            )
            config_id = (
                f"{template}_{idx:04d}_{scale_tag}_seed{base_seed}{chain_tag}"
            )
            entry: dict[str, Any] = {
                "config_id": config_id,
                "template": template,
                "seed": seed,
                "n_visitors": n_visitors,
                "num_chains": num_chains,
                "dgp_params": dgp_params,
            }
            if hyper_overrides:
                entry["hyper_overrides"] = hyper_overrides
            if chain_seed_offset > 0:
                entry["chain_seed_offset"] = chain_seed_offset
            manifest.append(entry)

    return manifest


# ---------------------------------------------------------------------------
# Manifest generation — LHS (backward compat)
# ---------------------------------------------------------------------------


def generate_manifest_lhs(
    n_configs: int,
    templates: tuple[str, ...],
    seeds: list[int],
    scales: list[int],
    chains_list: list[int] | None = None,
    rng_seed: int = 0,
) -> list[dict[str, Any]]:
    """Generate LHS-sampled manifest (original behavior, backward compat).

    Uses scipy.stats.qmc.LatinHypercube to sample per-template
    (different dimensionality for clustered vs universal templates).
    Each sample is crossed with seeds, scales, and chains lists.

    Ranges are derived from KNOB_DEFAULTS (low, high).
    """
    from scipy.stats.qmc import LatinHypercube

    manifest: list[dict[str, Any]] = []
    rng_offset = 0
    vary_chains = chains_list is not None and len(chains_list) > 1

    for template in templates:
        is_clustered = template in CLUSTERED_TEMPLATES

        # Build (name, low, high, is_discrete) from KNOB_DEFAULTS
        knobs = []
        for name, spec in KNOB_DEFAULTS.items():
            if name in CLUSTERED_ONLY_KNOBS and not is_clustered:
                continue
            knobs.append((name, spec["low"], spec["high"], spec.get("discrete", False)))

        d = len(knobs)
        sampler = LatinHypercube(d=d, rng=rng_seed + rng_offset)
        rng_offset += 1
        unit_samples = sampler.random(n=n_configs)

        for config_idx in range(n_configs):
            dgp_params: dict[str, Any] = {}
            for j, (name, lo, hi, is_discrete) in enumerate(knobs):
                val = lo + unit_samples[config_idx, j] * (hi - lo)
                if is_discrete:
                    val = int(round(val))
                dgp_params[name] = val

            for n_visitors in scales:
                scale_tag = (
                    f"n{n_visitors // 1000}k"
                    if n_visitors >= 1000
                    else f"n{n_visitors}"
                )
                for seed in seeds:
                    for num_chains in (chains_list or [4]):
                        chain_tag = (
                            f"_ch{num_chains}" if vary_chains else ""
                        )
                        config_id = (
                            f"{template}_{config_idx:03d}"
                            f"_{scale_tag}_seed{seed}{chain_tag}"
                        )
                        manifest.append({
                            "config_id": config_id,
                            "template": template,
                            "seed": seed,
                            "n_visitors": n_visitors,
                            "num_chains": num_chains,
                            "dgp_params": dgp_params,
                        })

    return manifest


# ---------------------------------------------------------------------------
# Manifest sorting
# ---------------------------------------------------------------------------


def sort_manifest(manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort manifest by (n_visitors, num_chains) for JIT cache reuse.

    JAX/XLA compiles once per (N, chains) shape (~44s). Sorting groups
    same-shape configs together so the JIT cost is paid once per shape.
    Sort is stable — within the same shape, configs stay in generation order.
    """
    return sorted(manifest, key=lambda e: (e["n_visitors"], e["num_chains"]))


# ---------------------------------------------------------------------------
# Fit and summarize
# ---------------------------------------------------------------------------


def fit_and_summarize(
    entry: dict[str, Any],
    bcf_hyperparams: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Run one BCF fit and compute slim diagnostics.

    Returns summary dict with DGP params, diagnostics, and timing.
    Writes hw_metrics.csv, cpu_metrics.csv, and run_log.jsonl alongside
    summary.json for resource observability.
    """
    from pytyche.bcf.diagnostics import compute_slim_diagnostics
    from pytyche.diagnostics.run_monitor import (
        HWMonitor, RunLog, build_resource_summary, probe_jax_peak_memory_mb,
    )

    # Import here to avoid JAX init overhead when just generating manifest
    from run_bcf_diagnostics import generate_and_fit

    config_dir = output_dir / entry["config_id"]
    config_dir.mkdir(parents=True, exist_ok=True)

    dgp = entry["dgp_params"]
    quiet_console = Console(file=io.StringIO(), stderr=True)
    run_log = RunLog()
    hw_monitor = HWMonitor()

    # Apply per-config hyper overrides (from --sweep-hyperparams)
    effective_hypers = dict(bcf_hyperparams)
    if "hyper_overrides" in entry:
        effective_hypers.update(entry["hyper_overrides"])

    # Map DGP params → generate_and_fit kwargs
    fit_kwargs = {
        "estimator": effective_hypers.get("estimator", "gpu"),
        "n_visitors": entry["n_visitors"],
        "template_name": entry["template"],
        "effect_scale": dgp["effect_scale"],
        "baseline_rate": dgp["baseline_rate"],
        "hte_scale": dgp.get("hte_scale", 0.0),
        "n_nuisance": dgp["n_nuisance"],
        "n_correlated": dgp.get("n_correlated", 0),
        "severity_sigma": dgp["severity_sigma"],
        "num_trees_mu": effective_hypers.get("num_trees_mu", 200),
        "num_trees_tau": effective_hypers.get("num_trees_tau", 50),
        "num_gfr": effective_hypers.get("num_gfr", 5),
        "num_burnin": effective_hypers.get("num_burnin", 100),
        "num_mcmc": effective_hypers.get("num_mcmc", 200),
        "seed": entry["seed"],
        "console": quiet_console,
        "num_chains": entry.get("num_chains", effective_hypers.get("num_chains", 4)),
        "gfr_backend": effective_hypers.get("gfr_backend", "gpu"),
    }

    run_log.log_event("fit_start", {"config_id": entry["config_id"]})
    hw_monitor.start(config_dir)

    t0 = time.perf_counter()
    diag = generate_and_fit(**fit_kwargs)
    fit_time = time.perf_counter() - t0

    # Probe JAX memory before clearing caches — reflects actual working set
    # NOTE: peak_bytes_in_use is a lifetime high-water mark per XLA allocator.
    # Only the first config per pod process gets an accurate reading;
    # subsequent configs inherit the stale peak from earlier fits.
    jax_peak_mb = probe_jax_peak_memory_mb()

    gpu_csv, cpu_csv, dmon_csv = hw_monitor.stop()
    run_log.log_phase("fit", fit_time)

    # Slim diagnostics
    metrics = compute_slim_diagnostics(diag)

    # Extract phase timing and data_gen from diagnostics result
    diag_timing = getattr(diag, "_timing", {}) or {}
    phase_timing = diag_timing.get("phases")
    data_gen_seconds = diag_timing.get("data_gen_seconds")

    # Build resource summary from hardware monitor output
    resource_summary = build_resource_summary(gpu_csv, cpu_csv, dmon_csv)
    resource_summary.jax_peak_bytes_mb = jax_peak_mb

    timing: dict[str, Any] = {
        "fit_seconds": round(fit_time, 2),
        "total_seconds": round(fit_time, 2),
    }
    if phase_timing:
        timing["phases"] = phase_timing
    if data_gen_seconds is not None:
        timing["data_gen_seconds"] = data_gen_seconds

    summary: dict[str, Any] = {
        "config_id": entry["config_id"],
        "template": entry["template"],
        "seed": entry["seed"],
        "n_visitors": entry["n_visitors"],
        "num_chains": entry.get("num_chains", 4),
        "dgp_params": dgp,
        "bcf_hyperparams": {
            k: v for k, v in effective_hypers.items()
            if k != "estimator"
        },
        "metrics": metrics,
        "timing": timing,
        "resources": resource_summary.to_dict(),
    }

    if "hyper_overrides" in entry:
        summary["hyper_overrides"] = entry["hyper_overrides"]
    if entry.get("chain_seed_offset"):
        summary["chain_seed_offset"] = entry["chain_seed_offset"]

    run_log.log_event("fit_complete", {
        "fit_seconds": round(fit_time, 2),
        "peak_vram_mb": resource_summary.peak_vram_mb,
    })

    json_path = config_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    run_log.write(config_dir / "run_log.jsonl")

    return summary


# ---------------------------------------------------------------------------
# Progress reporting
# ---------------------------------------------------------------------------


def _write_progress(
    output_dir: Path,
    completed: int,
    failed: int,
    skipped: int,
    total: int,
    last_config: str,
    elapsed_s: float,
    vram_skipped: list[str],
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
    if vram_skipped:
        progress["vram_skipped"] = vram_skipped

    (output_dir / "progress.json").write_text(
        json.dumps(progress, indent=2) + "\n"
    )


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------


def run_sweep(
    manifest: list[dict[str, Any]],
    bcf_hyperparams: dict[str, Any],
    output_dir: Path,
    console: Console,
    resume: bool = False,
    vram_budget_gb: float | None = None,
) -> list[dict[str, Any]]:
    """Run all fits in manifest sequentially.

    Parameters
    ----------
    vram_budget_gb :
        Available GPU VRAM in GB. If set, configs exceeding 85% of this
        budget are skipped with an error in the summary. Auto-detected
        if not provided.
    """
    if vram_budget_gb is None:
        vram_budget_gb = detect_gpu_vram_gb()
        if vram_budget_gb:
            console.print(f"  Detected GPU VRAM: {vram_budget_gb:.1f} GB")

    results: list[dict[str, Any]] = []
    total = len(manifest)
    completed = 0
    failed = 0
    skipped = 0
    vram_skipped: list[str] = []
    sweep_t0 = time.perf_counter()

    for i, entry in enumerate(manifest, 1):
        config_id = entry["config_id"]

        # Resume support: skip if summary.json already exists
        summary_path = output_dir / config_id / "summary.json"
        if resume and summary_path.exists():
            console.print(f"[{i}/{total}] {config_id} — skipped (exists)")
            with open(summary_path) as f:
                results.append(json.load(f))
            skipped += 1
            _write_progress(
                output_dir, completed, failed, skipped, total,
                config_id, time.perf_counter() - sweep_t0, vram_skipped,
            )
            continue

        # VRAM check: skip if estimated usage exceeds 85% of budget
        if vram_budget_gb:
            est_vram = estimate_vram_gb(
                entry["n_visitors"], entry["num_chains"],
            )
            vram_limit = vram_budget_gb * 0.85
            if est_vram > vram_limit:
                console.print(
                    f"[{i}/{total}] {config_id} — skipped "
                    f"(VRAM: {est_vram:.1f}GB > {vram_limit:.1f}GB budget)"
                )
                vram_skipped.append(config_id)
                error_dir = output_dir / config_id
                error_dir.mkdir(parents=True, exist_ok=True)
                (error_dir / "summary.json").write_text(json.dumps({
                    "config_id": config_id,
                    "error": f"VRAM skip: {est_vram:.1f}GB > {vram_limit:.1f}GB",
                    "timing": {"fit_seconds": 0},
                }, indent=2) + "\n")
                failed += 1
                _write_progress(
                    output_dir, completed, failed, skipped, total,
                    config_id, time.perf_counter() - sweep_t0, vram_skipped,
                )
                continue

        t0 = time.perf_counter()
        try:
            summary = fit_and_summarize(entry, bcf_hyperparams, output_dir)
            elapsed = time.perf_counter() - t0
            cov95 = summary["metrics"].get("coverage_95", float("nan"))
            console.print(
                f"[{i}/{total}] {config_id} — {elapsed:.0f}s — cov95={cov95:.3f}"
            )
            results.append(summary)
            completed += 1
        except Exception as e:
            elapsed = time.perf_counter() - t0
            console.print(
                f"[{i}/{total}] {config_id} — FAILED ({elapsed:.0f}s): {e}"
            )
            # Write error summary so resume skips it
            error_dir = output_dir / config_id
            error_dir.mkdir(parents=True, exist_ok=True)
            (error_dir / "summary.json").write_text(json.dumps({
                "config_id": config_id,
                "error": str(e),
                "timing": {"fit_seconds": round(elapsed, 2)},
            }, indent=2) + "\n")
            failed += 1

        _write_progress(
            output_dir, completed, failed, skipped, total,
            config_id, time.perf_counter() - sweep_t0, vram_skipped,
        )

        # Clear JAX caches between fits to prevent memory accumulation
        try:
            import jax
            jax.clear_caches()
        except ImportError:
            pass

    return results


# ---------------------------------------------------------------------------
# Aggregate results
# ---------------------------------------------------------------------------


def _flatten_dict(d: dict, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dict with dot-separated keys.

    Lists and non-dict values are kept as-is.
    """
    items: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if prefix else k
        if isinstance(v, dict):
            items.update(_flatten_dict(v, f"{key}."))
        else:
            items[key] = v
    return items


def _flatten_summary(s: dict[str, Any]) -> dict[str, Any]:
    """Flatten a summary.json into a single-level dict for CSV.

    Top-level scalars stay as-is. Nested sections (dgp_params, metrics,
    timing, resources, bcf_hyperparams) are flattened with the section
    name as prefix: dgp_params.effect_scale, metrics.coverage_95, etc.
    """
    row: dict[str, Any] = {}
    for k, v in s.items():
        if isinstance(v, dict):
            for inner_k, inner_v in _flatten_dict(v).items():
                row[f"{k}.{inner_k}"] = inner_v
        elif isinstance(v, list):
            # Skip list values in CSV (e.g. vram_skipped)
            continue
        else:
            row[k] = v
    return row


def aggregate_results(
    output_dir: Path,
    console: Console,
    extra_dirs: list[Path] | None = None,
) -> None:
    """Read all summary.json files, produce aggregate CSV and summary table.

    Parameters
    ----------
    extra_dirs :
        Additional directories to scan for summary.json files (for
        cross-run aggregation).
    """
    dirs = [output_dir]
    if extra_dirs:
        dirs.extend(extra_dirs)

    summaries = []
    for d in dirs:
        for summary_path in sorted(d.glob("*/summary.json")):
            with open(summary_path) as f:
                data = json.load(f)
            if "error" in data and "metrics" not in data:
                continue
            summaries.append(data)

    if not summaries:
        console.print("[yellow]No completed results found.[/]")
        return

    # Dynamic CSV: flatten all summaries, collect union of keys
    flat_rows = [_flatten_summary(s) for s in summaries]
    all_keys = set()
    for row in flat_rows:
        all_keys.update(row.keys())

    # Sort columns: identity fields first, then sections alphabetically
    identity_fields = [
        "config_id", "template", "seed", "n_visitors", "num_chains",
    ]
    section_order = [
        "dgp_params.", "hyper_overrides.", "metrics.", "bcf_hyperparams.",
        "timing.", "resources.",
    ]

    def _col_sort_key(col: str) -> tuple[int, int, str]:
        if col in identity_fields:
            return (0, identity_fields.index(col), col)
        for i, prefix in enumerate(section_order):
            if col.startswith(prefix):
                return (1, i, col)
        return (2, 0, col)

    fieldnames = sorted(all_keys, key=_col_sort_key)

    # Write CSV
    csv_path = output_dir / "aggregate.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames, extrasaction="ignore",
        )
        writer.writeheader()
        for row in flat_rows:
            writer.writerow(row)
    console.print(f"  Wrote {csv_path} ({len(flat_rows)} rows, {len(fieldnames)} columns)")

    # Per-template × scale × chains summary table
    import collections
    groups: dict[tuple[str, int, int], list[dict]] = collections.defaultdict(list)
    for s in summaries:
        key = (s["template"], s["n_visitors"], s.get("num_chains", 4))
        groups[key].append(s.get("metrics", {}))

    t = Table(
        title="Sweep Summary (mean ± std across configs × seeds)",
        show_header=True,
        header_style="bold",
        border_style="dim",
    )
    t.add_column("Template", style="bold")
    t.add_column("N", justify="right")
    t.add_column("Ch", justify="right")
    t.add_column("Fits", justify="right")
    t.add_column("Cov95", justify="right")
    t.add_column("Rank ρ", justify="right")
    t.add_column("RMSE", justify="right")
    t.add_column("Miscal", justify="right")
    t.add_column("HTE SNR", justify="right")
    t.add_column("PPC bin", justify="right")

    for (template, n_vis, n_ch), metrics_list in sorted(groups.items()):
        def _stat(key: str) -> str:
            vals = [m.get(key) for m in metrics_list if m.get(key) is not None]
            if not vals:
                return "N/A"
            arr = np.array(vals, dtype=float)
            return f"{arr.mean():.3f}±{arr.std():.3f}"

        t.add_row(
            template,
            f"{n_vis:,d}",
            str(n_ch),
            str(len(metrics_list)),
            _stat("coverage_95"),
            _stat("rank_rho"),
            _stat("rmse"),
            _stat("miscalibration_area"),
            _stat("hte_snr"),
            _stat("ppc_binary_mae"),
        )

    console.print(t)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SBC calibration sweep over DGP space",
    )
    parser.add_argument(
        "--sampling", type=str, default="random",
        choices=["random", "lhs"],
        help="Sampling method: random (default) or lhs (backward compat)",
    )
    parser.add_argument(
        "--n-configs", type=int, default=10,
        help="Total configs for random, per-template for lhs (default: 10)",
    )
    parser.add_argument(
        "--templates", type=str, default=",".join(ALL_TEMPLATES),
        help=f"Comma-separated templates (default: {','.join(ALL_TEMPLATES)})",
    )
    parser.add_argument(
        "--scales", type=str, default="250000",
        help="Comma-separated visitor counts (default: 250000)",
    )
    parser.add_argument(
        "--rng-seed", type=int, default=0,
        help="RNG seed for random sampling (default: 0)",
    )
    parser.add_argument(
        "--sweep-hyperparams", action="store_true",
        help="Draw num_gfr and num_burnin per-config from HYPER_DEFAULTS",
    )
    # LHS-specific args (backward compat)
    parser.add_argument(
        "--seeds", type=str, default="42,123,456",
        help="Comma-separated seeds for LHS mode (default: 42,123,456)",
    )
    # Chain config
    parser.add_argument(
        "--num-chains", type=str, default="4",
        help="Chain count (int for random, comma-sep for LHS crossing, default: 4)",
    )
    parser.add_argument(
        "--chain-seed-offset", type=int, default=0,
        help="Chain seed offset for split-chain mode (default: 0)",
    )
    # BCF hyperparameters
    parser.add_argument(
        "--num-gfr", type=int, default=5,
        help="GFR warmstart iterations (default: 5)",
    )
    parser.add_argument(
        "--num-burnin", type=int, default=100,
        help="Burn-in MCMC iterations (default: 100)",
    )
    parser.add_argument(
        "--num-mcmc", type=int, default=200,
        help="Retained MCMC iterations (default: 200)",
    )
    parser.add_argument(
        "--num-trees-mu", type=int, default=200,
        help="Prognostic trees (default: 200)",
    )
    parser.add_argument(
        "--num-trees-tau", type=int, default=50,
        help="Treatment trees (default: 50)",
    )
    parser.add_argument(
        "--gfr-backend", type=str, default="gpu",
        choices=["gpu", "cpu"],
        help="GFR backend (default: gpu)",
    )
    # Worker partitioning
    parser.add_argument(
        "--worker-id", type=int, default=0,
        help="Worker index for manifest partitioning, 0-indexed (default: 0)",
    )
    parser.add_argument(
        "--num-workers", type=int, default=1,
        help="Total number of workers for manifest partitioning (default: 1)",
    )
    # Output / control
    parser.add_argument(
        "--aggregate-only", action="store_true",
        help="Skip fitting; aggregate existing results in --output-dir",
    )
    parser.add_argument(
        "--extra-dirs", type=str, default=None,
        help="Comma-separated extra dirs for cross-run aggregation",
    )
    parser.add_argument(
        "--output-dir", type=str, default="",
        help="Results directory (default: runs/cal_sweep_<timestamp>)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Generate manifest and print summary, then exit",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip configs with existing summary.json",
    )
    args = parser.parse_args()

    console = Console(stderr=True)

    # Aggregate-only mode: skip manifest generation and fitting
    if args.aggregate_only:
        if not args.output_dir:
            parser.error("--aggregate-only requires --output-dir")
        output_dir = Path(args.output_dir)
        extra_dirs = (
            [Path(d.strip()) for d in args.extra_dirs.split(",")]
            if args.extra_dirs else None
        )
        console.print(f"[bold]Aggregating results from {output_dir}/[/]")
        aggregate_results(output_dir, console, extra_dirs=extra_dirs)
        return

    # Parse list arguments
    templates = tuple(t.strip() for t in args.templates.split(","))
    scales = [int(s.strip()) for s in args.scales.split(",")]

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / f"cal_sweep_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate manifest based on sampling method
    if args.sampling == "random":
        num_chains = int(args.num_chains.split(",")[0])
        manifest = generate_manifest_random(
            n_configs=args.n_configs,
            templates=templates,
            scales=scales,
            num_chains=num_chains,
            rng_seed=args.rng_seed,
            sweep_hyperparams=args.sweep_hyperparams,
            chain_seed_offset=args.chain_seed_offset,
        )
    else:
        # LHS backward compat
        seeds = [int(s.strip()) for s in args.seeds.split(",")]
        chains_list = [int(c.strip()) for c in args.num_chains.split(",")]
        manifest = generate_manifest_lhs(
            n_configs=args.n_configs,
            templates=templates,
            seeds=seeds,
            scales=scales,
            chains_list=chains_list,
            rng_seed=args.rng_seed,
        )

    # Sort by (n_visitors, num_chains) for JIT cache reuse
    manifest = sort_manifest(manifest)

    # Write full manifest (before partitioning)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    full_total = len(manifest)

    # Worker partitioning: each worker takes every Nth entry
    if args.num_workers > 1:
        manifest = [
            e for i, e in enumerate(manifest)
            if i % args.num_workers == args.worker_id
        ]

    total = len(manifest)

    # Summary
    console.print(f"[bold]Calibration Sweep[/]")
    console.print(f"  Sampling: {args.sampling}")
    console.print(f"  Templates: {', '.join(templates)}")
    console.print(f"  Configs: {args.n_configs}")
    console.print(f"  Scales: {[f'{s:,d}' for s in scales]}")
    if args.sampling == "random":
        console.print(f"  RNG seed: {args.rng_seed}")
        if args.chain_seed_offset:
            console.print(f"  Chain seed offset: {args.chain_seed_offset}")
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",")]
        console.print(f"  Seeds: {seeds}")
    console.print(f"  Chains: {args.num_chains}")
    console.print(f"  Total fits: {full_total} (this worker: {total}, worker {args.worker_id}/{args.num_workers})")
    console.print(f"  Output: {output_dir}/")
    console.print(f"  Manifest: {manifest_path}")

    if args.dry_run:
        # VRAM estimates per scale
        num_chains = int(args.num_chains.split(",")[0])
        for scale in scales:
            est = estimate_vram_gb(scale, num_chains)
            console.print(
                f"  VRAM est: {scale:,d} visitors × {num_chains}ch = {est:.1f} GB"
            )

        # Config count breakdown
        t = Table(title="Manifest Summary", border_style="dim")
        t.add_column("Template", style="bold")
        t.add_column("Configs", justify="right")
        for tmpl in templates:
            count = sum(1 for e in manifest if e["template"] == tmpl)
            t.add_row(tmpl, str(count))
        t.add_row("[bold]Total[/]", f"[bold]{total}[/]")
        console.print(t)
        console.print("[dim]Dry run — no fits executed.[/]")
        return

    # BCF hyperparams (num_chains comes from manifest entries)
    bcf_hyperparams = {
        "estimator": "gpu",
        "num_gfr": args.num_gfr,
        "num_burnin": args.num_burnin,
        "num_mcmc": args.num_mcmc,
        "num_trees_mu": args.num_trees_mu,
        "num_trees_tau": args.num_trees_tau,
        "gfr_backend": args.gfr_backend,
    }

    console.print(f"\n[bold]Starting sweep...[/]")
    t0 = time.perf_counter()

    run_sweep(
        manifest=manifest,
        bcf_hyperparams=bcf_hyperparams,
        output_dir=output_dir,
        console=console,
        resume=args.resume,
    )

    elapsed = time.perf_counter() - t0
    console.print(f"\n[bold]Sweep complete in {elapsed:.0f}s[/]")

    # Aggregate
    console.print(f"\n[bold]Aggregating results...[/]")
    aggregate_results(output_dir, console)

    console.print(f"\n[bold green]Results:[/] {output_dir}/")

    # Auto-stop RunPod pod when sweep completes (avoids billing for idle time)
    _runpod_auto_stop(console)


def _runpod_auto_stop(console: Console) -> None:
    """Stop the current RunPod pod if running on one."""
    import os
    import subprocess

    pod_id = os.environ.get("RUNPOD_POD_ID")
    if not pod_id:
        return

    console.print(f"\n[bold]Stopping RunPod pod {pod_id}...[/]")
    try:
        subprocess.run(["runpodctl", "stop", "pod", pod_id], check=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        console.print(f"[yellow]Failed to stop pod: {e}[/]")


if __name__ == "__main__":
    main()
