"""SBC calibration sweep: LHS random search over DGP space.

Generates a manifest of BCF fit configurations via Latin Hypercube Sampling,
runs each fit sequentially, collects slim diagnostics (coverage, rank, RMSE,
miscalibration), and produces an aggregate summary.

Designed to run locally for smoke tests and on RunPod A100 for production sweeps.

Usage:
  # Dry run — generate manifest, print summary, exit
  python scripts/calibration_sweep.py --n-configs 2 --n-visitors 5000 --seeds 42 --dry-run

  # Smoke test — 4 fast fits
  python scripts/calibration_sweep.py --n-configs 1 --n-visitors 5000 --seeds 42 --num-mcmc 50 --num-burnin 50

  # Production sweep on A100
  python scripts/calibration_sweep.py --n-configs 30 --n-visitors 250000 --seeds 42,123,456

  # Resume interrupted sweep
  python scripts/calibration_sweep.py --output-dir runs/cal_sweep_20260310_120000 --resume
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

# LHS dimension ranges
UNIVERSAL_DIMS = {
    "effect_scale": (0.05, 0.8),
    "baseline_rate": (0.02, 0.15),
    "n_nuisance": (2, 30),       # int, rounded — stress-test variable selection
    "severity_sigma": (0.2, 1.2),
}

CLUSTERED_EXTRA_DIMS = {
    "hte_scale": (0.0, 1.0),
    "n_correlated": (0, 10),     # int, rounded — stress-test confounding adjustment
}

INT_DIMS = {"n_nuisance", "n_correlated"}


# ---------------------------------------------------------------------------
# Manifest generation
# ---------------------------------------------------------------------------


def generate_manifest(
    n_configs: int,
    templates: tuple[str, ...],
    seeds: list[int],
    scales: list[int],
    chains_list: list[int] | None = None,
    rng_seed: int = 0,
    n_configs_override: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Generate LHS-sampled manifest of fit configurations.

    Uses scipy.stats.qmc.LatinHypercube to sample per-template
    (different dimensionality for clustered vs universal templates).
    Each sample is crossed with seeds, scales, and chains lists.

    Parameters
    ----------
    n_configs :
        Default LHS points per template.
    chains_list :
        Chain counts to cross. If None or single-element, chains are not
        included in the config_id (backwards compatible).
    n_configs_override :
        Per-template overrides, e.g. {"constant": 2, "monotone_gradient": 4}.
    """
    from scipy.stats.qmc import LatinHypercube

    overrides = n_configs_override or {}
    manifest: list[dict[str, Any]] = []
    rng_offset = 0
    vary_chains = chains_list is not None and len(chains_list) > 1

    for template in templates:
        template_n = overrides.get(template, n_configs)
        if template_n <= 0:
            continue

        is_clustered = template in CLUSTERED_TEMPLATES
        dims = dict(UNIVERSAL_DIMS)
        if is_clustered:
            dims.update(CLUSTERED_EXTRA_DIMS)

        dim_names = list(dims.keys())
        d = len(dim_names)

        sampler = LatinHypercube(d=d, rng=rng_seed + rng_offset)
        rng_offset += 1
        unit_samples = sampler.random(n=template_n)  # (template_n, d) in [0,1]

        for config_idx in range(template_n):
            dgp_params: dict[str, Any] = {}
            for j, name in enumerate(dim_names):
                lo, hi = dims[name]
                val = lo + unit_samples[config_idx, j] * (hi - lo)
                if name in INT_DIMS:
                    val = int(round(val))
                dgp_params[name] = val

            # Cross with scales, seeds, and chains
            for n_visitors in scales:
                scale_tag = f"n{n_visitors // 1000}k" if n_visitors >= 1000 else f"n{n_visitors}"
                for seed in seeds:
                    for num_chains in (chains_list or [4]):
                        chain_tag = f"_ch{num_chains}" if vary_chains else ""
                        config_id = f"{template}_{config_idx:03d}_{scale_tag}_seed{seed}{chain_tag}"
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
    from pytyche.v2.bcf_diagnostics import compute_slim_diagnostics
    from pytyche.v2.run_monitor import (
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

    # Map DGP params → generate_and_fit kwargs
    fit_kwargs = {
        "estimator": bcf_hyperparams.get("estimator", "gpu"),
        "n_visitors": entry["n_visitors"],
        "template_name": entry["template"],
        "effect_scale": dgp["effect_scale"],
        "baseline_rate": dgp["baseline_rate"],
        "hte_scale": dgp.get("hte_scale", 0.0),
        "n_nuisance": dgp["n_nuisance"],
        "n_correlated": dgp.get("n_correlated", 0),
        "severity_sigma": dgp["severity_sigma"],
        "num_trees_mu": bcf_hyperparams.get("num_trees_mu", 200),
        "num_trees_tau": bcf_hyperparams.get("num_trees_tau", 50),
        "num_gfr": bcf_hyperparams.get("num_gfr", 10),
        "num_burnin": bcf_hyperparams.get("num_burnin", 100),
        "num_mcmc": bcf_hyperparams.get("num_mcmc", 200),
        "seed": entry["seed"],
        "console": quiet_console,
        "num_chains": entry.get("num_chains", bcf_hyperparams.get("num_chains", 4)),
        "gfr_backend": bcf_hyperparams.get("gfr_backend", "gpu"),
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
            k: v for k, v in bcf_hyperparams.items()
            if k != "estimator"
        },
        "metrics": metrics,
        "timing": timing,
        "resources": resource_summary.to_dict(),
    }

    run_log.log_event("fit_complete", {
        "fit_seconds": round(fit_time, 2),
        "peak_vram_mb": resource_summary.peak_vram_mb,
    })

    json_path = config_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    run_log.write(config_dir / "run_log.jsonl")

    return summary


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------


def run_sweep(
    manifest: list[dict[str, Any]],
    bcf_hyperparams: dict[str, Any],
    output_dir: Path,
    console: Console,
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Run all fits in manifest sequentially."""
    results: list[dict[str, Any]] = []
    total = len(manifest)

    for i, entry in enumerate(manifest, 1):
        config_id = entry["config_id"]

        # Resume support: skip if summary.json already exists
        summary_path = output_dir / config_id / "summary.json"
        if resume and summary_path.exists():
            console.print(f"[{i}/{total}] {config_id} — skipped (exists)")
            with open(summary_path) as f:
                results.append(json.load(f))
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
        except Exception as e:
            elapsed = time.perf_counter() - t0
            console.print(
                f"[{i}/{total}] {config_id} — FAILED ({elapsed:.0f}s): {e}"
            )
            # Write error summary so resume skips it
            error_dir = output_dir / config_id
            error_dir.mkdir(parents=True, exist_ok=True)
            error_summary = {
                "config_id": config_id,
                "error": str(e),
                "timing": {"fit_seconds": round(elapsed, 2)},
            }
            (error_dir / "summary.json").write_text(
                json.dumps(error_summary, indent=2) + "\n"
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


def aggregate_results(
    output_dir: Path,
    console: Console,
) -> None:
    """Read all summary.json files, produce aggregate CSV and summary table."""
    summaries = []
    for summary_path in sorted(output_dir.glob("*/summary.json")):
        with open(summary_path) as f:
            data = json.load(f)
        if "error" in data and "metrics" not in data:
            continue
        summaries.append(data)

    if not summaries:
        console.print("[yellow]No completed results found.[/]")
        return

    # Build flat rows for CSV
    fieldnames = [
        "config_id", "template", "seed", "n_visitors",
        "effect_scale", "baseline_rate", "n_nuisance", "severity_sigma",
        "hte_scale", "n_correlated",
        # Coverage at 7 levels
        "coverage_5", "coverage_10", "coverage_20",
        "coverage_50", "coverage_80", "coverage_90", "coverage_95",
        "rank_rho", "sign_accuracy", "rmse", "bias", "miscalibration_area",
        "sigma2_mean", "sigma2_split_half_ratio",
        "est_spread", "post_width", "hte_snr", "true_spread",
        # Quintile breakdown (5 quintiles × 6 metrics)
        *[f"q{q}_{m}" for q in range(1, 6)
          for m in ("coverage_90", "sign_accuracy", "rmse", "bias", "est_mean", "true_mean")],
        # SBC rank diagnostics
        "rank_ks_stat", "rank_ks_pval",
        # P(τ>0) calibration curve (10 bins)
        *[f"ptau_bin{k}_{m}" for k in range(10)
          for m in ("predicted", "actual", "n")],
        "ptau_calibration_mae", "ptau_calibration_bias",
        # Sign boundary coverage
        "sign_boundary_n", "sign_boundary_coverage_90",
        # Interval width distribution
        "post_width_q25", "post_width_q75", "post_width_cv",
        # PPC scalars
        "ppc_binary_mae", "ppc_continuous_mae", "ppc_n_converters",
        # Channel calibration (empty for GPU-only)
        "binary_coverage_90", "binary_coverage_95",
        "composed_coverage_90", "composed_coverage_95",
        "fit_seconds",
    ]

    rows = []
    for s in summaries:
        dgp = s.get("dgp_params", {})
        metrics = s.get("metrics", {})
        timing = s.get("timing", {})
        row = {
            "config_id": s["config_id"],
            "template": s["template"],
            "seed": s["seed"],
            "n_visitors": s["n_visitors"],
            **{k: dgp.get(k, "") for k in [
                "effect_scale", "baseline_rate", "n_nuisance", "severity_sigma",
                "hte_scale", "n_correlated",
            ]},
            **{k: metrics.get(k, "") for k in [
                "coverage_5", "coverage_10", "coverage_20",
                "coverage_50", "coverage_80", "coverage_90", "coverage_95",
                "rank_rho", "sign_accuracy", "rmse", "bias", "miscalibration_area",
                "sigma2_mean", "sigma2_split_half_ratio",
                "est_spread", "post_width", "hte_snr", "true_spread",
            ]},
            **{f"q{q}_{m}": metrics.get(f"q{q}_{m}", "")
               for q in range(1, 6)
               for m in ("coverage_90", "sign_accuracy", "rmse", "bias", "est_mean", "true_mean")},
            **{k: metrics.get(k, "") for k in [
                "rank_ks_stat", "rank_ks_pval",
            ]},
            **{f"ptau_bin{k}_{m}": metrics.get(f"ptau_bin{k}_{m}", "")
               for k in range(10)
               for m in ("predicted", "actual", "n")},
            **{k: metrics.get(k, "") for k in [
                "ptau_calibration_mae", "ptau_calibration_bias",
                "sign_boundary_n", "sign_boundary_coverage_90",
                "post_width_q25", "post_width_q75", "post_width_cv",
            ]},
            **{k: metrics.get(k, "") for k in [
                "ppc_binary_mae", "ppc_continuous_mae", "ppc_n_converters",
                "binary_coverage_90", "binary_coverage_95",
                "composed_coverage_90", "composed_coverage_95",
            ]},
            "fit_seconds": timing.get("fit_seconds", ""),
        }
        rows.append(row)

    # Write CSV
    csv_path = output_dir / "aggregate.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    console.print(f"  Wrote {csv_path} ({len(rows)} rows)")

    # Per-template × scale summary table
    import collections
    groups: dict[tuple[str, int], list[dict]] = collections.defaultdict(list)
    for s in summaries:
        key = (s["template"], s["n_visitors"])
        groups[key].append(s.get("metrics", {}))

    t = Table(
        title="Sweep Summary (mean ± std across configs × seeds)",
        show_header=True,
        header_style="bold",
        border_style="dim",
    )
    t.add_column("Template", style="bold")
    t.add_column("N", justify="right")
    t.add_column("Fits", justify="right")
    t.add_column("Cov95", justify="right")
    t.add_column("Rank ρ", justify="right")
    t.add_column("RMSE", justify="right")
    t.add_column("Miscal", justify="right")
    t.add_column("HTE SNR", justify="right")
    t.add_column("PPC bin", justify="right")

    for (template, n_vis), metrics_list in sorted(groups.items()):
        def _stat(key: str) -> str:
            vals = [m.get(key) for m in metrics_list if m.get(key) is not None]
            if not vals:
                return "N/A"
            arr = np.array(vals, dtype=float)
            return f"{arr.mean():.3f}±{arr.std():.3f}"

        t.add_row(
            template,
            f"{n_vis:,d}",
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
        "--n-configs", type=int, default=10,
        help="LHS points per clustered template (default: 10)",
    )
    parser.add_argument(
        "--n-configs-simple", type=int, default=None,
        help="LHS points for constant template (default: n_configs // 4, min 1)",
    )
    parser.add_argument(
        "--n-configs-gradient", type=int, default=None,
        help="LHS points for monotone_gradient template (default: n_configs // 2, min 1)",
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
        "--seeds", type=str, default="42,123,456",
        help="Comma-separated seeds (default: 42,123,456)",
    )
    parser.add_argument(
        "--num-chains", type=str, default="4",
        help="Comma-separated chain counts to sweep (default: 4)",
    )
    parser.add_argument(
        "--num-gfr", type=int, default=10,
        help="GFR warmstart iterations (default: 10)",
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
        "--gfr-backend", type=str, default="cpu",
        choices=["gpu", "cpu"],
        help="GFR backend (default: cpu)",
    )
    parser.add_argument(
        "--worker-id", type=int, default=0,
        help="Worker index for manifest partitioning, 0-indexed (default: 0)",
    )
    parser.add_argument(
        "--num-workers", type=int, default=1,
        help="Total number of workers for manifest partitioning (default: 1)",
    )
    parser.add_argument(
        "--aggregate-only", action="store_true",
        help="Skip fitting; aggregate existing results in --output-dir",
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
        console.print(f"[bold]Aggregating results from {output_dir}/[/]")
        aggregate_results(output_dir, console)
        return

    # Parse list arguments
    templates = tuple(t.strip() for t in args.templates.split(","))
    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    scales = [int(s.strip()) for s in args.scales.split(",")]
    chains_list = [int(c.strip()) for c in args.num_chains.split(",")]

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = Path("runs") / f"cal_sweep_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Per-template config counts: clustered gets full n_configs,
    # simple templates get fewer (sanity checks, not primary targets)
    n_simple = args.n_configs_simple if args.n_configs_simple is not None else max(1, args.n_configs // 4)
    n_gradient = args.n_configs_gradient if args.n_configs_gradient is not None else max(1, args.n_configs // 2)
    n_configs_override = {
        "constant": n_simple,
        "monotone_gradient": n_gradient,
    }

    # Generate manifest
    manifest = generate_manifest(
        n_configs=args.n_configs,
        templates=templates,
        seeds=seeds,
        scales=scales,
        chains_list=chains_list,
        n_configs_override=n_configs_override,
    )

    # Write full manifest (before partitioning)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    full_total = len(manifest)

    # Worker partitioning: each worker takes every Nth entry
    if args.num_workers > 1:
        manifest = [e for i, e in enumerate(manifest) if i % args.num_workers == args.worker_id]

    total = len(manifest)

    # Summary
    console.print(f"[bold]Calibration Sweep[/]")
    console.print(f"  Templates: {', '.join(templates)}")
    console.print(f"  LHS configs: constant={n_simple}, gradient={n_gradient}, clustered={args.n_configs}")
    console.print(f"  Seeds: {seeds}")
    console.print(f"  Scales: {[f'{s:,d}' for s in scales]}")
    console.print(f"  Chains: {chains_list}")
    console.print(f"  Total fits: {full_total} (this worker: {total}, worker {args.worker_id}/{args.num_workers})")
    console.print(f"  Output: {output_dir}/")
    console.print(f"  Manifest: {manifest_path}")

    if args.dry_run:
        # Print config count breakdown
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
