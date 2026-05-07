"""Randomized sweep over sequential targeting configurations.

Samples configs from continuous/discrete ranges, runs each sequentially on GPU,
and aggregates results into a single CSV + per-config JSON summaries.

Usage:
  python scripts/run_targeting_sweep.py --n-configs 120 --output-dir runs/targeting_sweep_YYYYMMDD
  python scripts/run_targeting_sweep.py --n-configs 10 --dry-run  # preview configs without running
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pytyche.v2.sequential_targeting import (
    SimulationResult,
    TargetingSimConfig,
    run_sequential_targeting,
)

# Imported from sibling script — must be on PYTHONPATH or run from scripts/
from run_sequential_targeting import build_round_summary


# ---------------------------------------------------------------------------
# Config sampling
# ---------------------------------------------------------------------------

MAX_CUMULATIVE_VISITORS = 1_200_000

TEMPLATES = ("clustered_realistic", "clustered_complex")
N_NUISANCE_CHOICES = (0, 3, 5, 8, 12, 20)
N_ROUNDS_CHOICES = (2, 3, 4, 5, 6)


@dataclass(frozen=True)
class SweepConfig:
    """One sampled configuration for the sweep."""

    config_id: int
    template: str
    effect_scale: float
    baseline_rate: float
    hte_scale: float
    n_nuisance: int
    n_visitors_per_round: int
    n_rounds: int
    correction: bool
    seed: int

    @property
    def n_cumulative(self) -> int:
        return self.n_visitors_per_round * self.n_rounds


def sample_config(config_id: int, rng: np.random.Generator) -> SweepConfig:
    """Sample one config from the parameter ranges, respecting VRAM constraint."""
    for _ in range(1000):
        template = rng.choice(TEMPLATES)
        effect_scale = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        baseline_rate = float(rng.uniform(0.02, 0.10))
        hte_scale = float(rng.uniform(0.0, 1.0))
        n_nuisance = int(rng.choice(N_NUISANCE_CHOICES))
        n_visitors = int(np.exp(rng.uniform(np.log(30_000), np.log(300_000))))
        # Round to nearest 10k for cleaner configs
        n_visitors = max(10_000, round(n_visitors / 10_000) * 10_000)
        n_rounds = int(rng.choice(N_ROUNDS_CHOICES))
        correction = bool(rng.random() < 0.70)
        seed = int(rng.integers(10_000, 100_000))

        if n_visitors * n_rounds <= MAX_CUMULATIVE_VISITORS:
            return SweepConfig(
                config_id=config_id,
                template=template,
                effect_scale=round(effect_scale, 3),
                baseline_rate=round(baseline_rate, 3),
                hte_scale=round(hte_scale, 3),
                n_nuisance=n_nuisance,
                n_visitors_per_round=n_visitors,
                n_rounds=n_rounds,
                correction=correction,
                seed=seed,
            )
    raise RuntimeError("Failed to sample valid config after 1000 attempts")


def sample_configs(n: int, master_seed: int = 2026_0319) -> list[SweepConfig]:
    """Sample n configs with a reproducible master seed."""
    rng = np.random.default_rng(master_seed)
    return [sample_config(i, rng) for i in range(n)]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

# Columns for the aggregate CSV
METRIC_COLUMNS = [
    # Final round metrics
    "final_rpv_policy", "final_rpv_oracle", "final_oracle_gap",
    "final_lift_vs_uniform",
    "final_cate_rmse", "final_gate_rmse", "final_rank_corr",
    "final_tpr", "final_fpr", "final_precision", "final_f1",
    "final_treat_pct", "final_sign_accuracy",
    "final_ci_width", "final_segments_ci_x0",
    "final_n_segments", "final_segment_stability",
    # Round 1 baseline (for delta computation)
    "r1_cate_rmse", "r1_rank_corr", "r1_tpr", "r1_fpr",
    # Improvement deltas (final - round1)
    "delta_rmse", "delta_rank_corr", "delta_tpr", "delta_fpr",
    # Timing
    "total_seconds", "mean_bcf_seconds",
]

PARAM_COLUMNS = [
    "config_id", "template", "effect_scale", "baseline_rate", "hte_scale",
    "n_nuisance", "n_visitors_per_round", "n_rounds", "n_cumulative",
    "correction", "seed",
]


def _safe(val: float | None) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return ""
    return str(val)


def run_one(
    sc: SweepConfig,
    correction_path: str | None,
    log_fn,
) -> tuple[dict, SimulationResult]:
    """Run one sequential targeting config, return flat metrics dict."""
    t0 = time.perf_counter()

    config = TargetingSimConfig(
        template_name=sc.template,
        n_rounds=sc.n_rounds,
        n_visitors_per_round=sc.n_visitors_per_round,
        effect_scale=sc.effect_scale,
        baseline_rate=sc.baseline_rate,
        hte_scale=sc.hte_scale,
        epsilon=0.10,
        tree_depth=3,
        n_nuisance=sc.n_nuisance,
        n_correlated=0,
        estimator="gpu",
        visitor_schedule="fixed",
        seed=sc.seed,
        sbc_correction_path=correction_path if sc.correction else None,
    )

    result = run_sequential_targeting(config, log_fn=log_fn)
    total_time = time.perf_counter() - t0

    final = result.metrics[-1]
    first = result.metrics[0]

    row: dict = {}

    # Params
    for col in PARAM_COLUMNS:
        if col == "n_cumulative":
            row[col] = sc.n_cumulative
        elif col == "correction":
            row[col] = sc.correction
        else:
            row[col] = getattr(sc, col)

    # Final round metrics
    row["final_rpv_policy"] = round(final.rpv_policy, 4)
    row["final_rpv_oracle"] = round(final.rpv_oracle, 4)
    row["final_oracle_gap"] = round(final.rpv_oracle - final.rpv_policy, 4)
    row["final_lift_vs_uniform"] = round(final.rpv_policy - final.rpv_uniform, 4)
    row["final_cate_rmse"] = round(final.cate_rmse, 3)
    row["final_gate_rmse"] = round(final.gate_rmse, 3)
    row["final_rank_corr"] = round(final.cate_rank_corr, 3) if np.isfinite(final.cate_rank_corr) else None
    row["final_tpr"] = round(final.tpr, 3) if np.isfinite(final.tpr) else None
    row["final_fpr"] = round(final.fpr, 3) if np.isfinite(final.fpr) else None
    row["final_precision"] = round(final.precision, 3) if np.isfinite(final.precision) else None
    row["final_f1"] = round(final.f1, 3) if np.isfinite(final.f1) else None
    row["final_treat_pct"] = round(final.treat_fraction * 100, 1)
    row["final_sign_accuracy"] = round(final.bcf_diagnostics["sign_acc"], 3) if final.bcf_diagnostics else None
    row["final_ci_width"] = round(final.corrected_ci_width_mean, 2) if final.corrected_ci_width_mean else None
    row["final_segments_ci_x0"] = final.segments_ci_excludes_zero
    row["final_n_segments"] = final.n_segments
    row["final_segment_stability"] = round(final.segment_stability, 3) if np.isfinite(final.segment_stability) else None

    # Round 1 baseline
    row["r1_cate_rmse"] = round(first.cate_rmse, 3)
    row["r1_rank_corr"] = round(first.cate_rank_corr, 3) if np.isfinite(first.cate_rank_corr) else None
    row["r1_tpr"] = round(first.tpr, 3) if np.isfinite(first.tpr) else None
    row["r1_fpr"] = round(first.fpr, 3) if np.isfinite(first.fpr) else None

    # Deltas
    row["delta_rmse"] = round(final.cate_rmse - first.cate_rmse, 3)
    if np.isfinite(final.cate_rank_corr) and np.isfinite(first.cate_rank_corr):
        row["delta_rank_corr"] = round(final.cate_rank_corr - first.cate_rank_corr, 3)
    else:
        row["delta_rank_corr"] = None
    if np.isfinite(final.tpr) and np.isfinite(first.tpr):
        row["delta_tpr"] = round(final.tpr - first.tpr, 3)
    else:
        row["delta_tpr"] = None
    if np.isfinite(final.fpr) and np.isfinite(first.fpr):
        row["delta_fpr"] = round(final.fpr - first.fpr, 3)
    else:
        row["delta_fpr"] = None

    # Timing
    row["total_seconds"] = round(total_time, 1)
    row["mean_bcf_seconds"] = round(
        sum(m.wall_time for m in result.metrics) / len(result.metrics), 1
    )

    return row, result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _print_running_summary(
    rows: list[dict], completed: int, total: int, t0: float,
) -> None:
    """Print a mid-sweep summary grouped by key dimensions."""
    elapsed_h = (time.perf_counter() - t0) / 3600
    print(f"\n{'=' * 70}", file=sys.stderr)
    print(f"  Progress: {completed}/{total} ({elapsed_h:.1f}h elapsed)", file=sys.stderr)

    # Group by template
    for tmpl in TEMPLATES:
        subset = [r for r in rows if r["template"] == tmpl]
        if not subset:
            continue
        tprs = [r["final_tpr"] for r in subset if r["final_tpr"] is not None]
        fprs = [r["final_fpr"] for r in subset if r["final_fpr"] is not None]
        gaps = [r["final_oracle_gap"] for r in subset]
        ranks = [r["final_rank_corr"] for r in subset if r["final_rank_corr"] is not None]
        print(
            f"  {tmpl} (n={len(subset)}): "
            f"TPR={np.mean(tprs):.3f}±{np.std(tprs):.3f}  "
            f"FPR={np.mean(fprs):.3f}±{np.std(fprs):.3f}  "
            f"gap={np.mean(gaps):.3f}  "
            f"rank_r={np.mean(ranks):.3f}",
            file=sys.stderr,
        )

    # Correction on vs off
    corr_on = [r for r in rows if r["correction"]]
    corr_off = [r for r in rows if not r["correction"]]
    if corr_on and corr_off:
        tpr_on = np.mean([r["final_tpr"] for r in corr_on if r["final_tpr"] is not None])
        fpr_on = np.mean([r["final_fpr"] for r in corr_on if r["final_fpr"] is not None])
        tpr_off = np.mean([r["final_tpr"] for r in corr_off if r["final_tpr"] is not None])
        fpr_off = np.mean([r["final_fpr"] for r in corr_off if r["final_fpr"] is not None])
        print(
            f"  correction ON  (n={len(corr_on)}): TPR={tpr_on:.3f}  FPR={fpr_on:.3f}",
            file=sys.stderr,
        )
        print(
            f"  correction OFF (n={len(corr_off)}): TPR={tpr_off:.3f}  FPR={fpr_off:.3f}",
            file=sys.stderr,
        )

    print(f"{'=' * 70}\n", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Randomized sequential targeting sweep")
    parser.add_argument("--n-configs", type=int, default=120)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--correction-path", type=str, default="runs/sweep_20260317_031240/corrections/")
    parser.add_argument("--master-seed", type=int, default=2026_0319)
    parser.add_argument("--dry-run", action="store_true", help="Print configs without running")
    parser.add_argument("--resume-from", type=int, default=0, help="Skip configs before this index")
    args = parser.parse_args()

    configs = sample_configs(args.n_configs, args.master_seed)

    if args.dry_run:
        print(f"Sampled {len(configs)} configs (master_seed={args.master_seed}):\n")
        header = f"{'id':>4} {'template':<22} {'eff':>5} {'base':>5} {'hte':>5} {'nuis':>4} {'n_vis':>7} {'rnds':>4} {'cum':>8} {'corr':>4} {'seed':>6}"
        print(header)
        print("-" * len(header))
        for sc in configs:
            print(
                f"{sc.config_id:4d} {sc.template:<22} {sc.effect_scale:5.2f} "
                f"{sc.baseline_rate:5.3f} {sc.hte_scale:5.2f} {sc.n_nuisance:4d} "
                f"{sc.n_visitors_per_round:7,d} {sc.n_rounds:4d} {sc.n_cumulative:8,d} "
                f"{'Y' if sc.correction else 'N':>4} {sc.seed:6d}"
            )
        # Stats
        cums = [sc.n_cumulative for sc in configs]
        print(f"\nCumulative visitors: min={min(cums):,d}  median={int(np.median(cums)):,d}  max={max(cums):,d}")
        n_corr = sum(1 for sc in configs if sc.correction)
        print(f"Correction: {n_corr} on / {len(configs) - n_corr} off")
        n_real = sum(1 for sc in configs if sc.template == "clustered_realistic")
        print(f"Templates: {n_real} realistic / {len(configs) - n_real} complex")
        # Estimated runtime
        avg_cum = np.mean(cums)
        # Rough model: ~60s base + 0.15s per 1000 cumulative visitors per round
        est_per_config = 60 + (avg_cum / 1000) * 0.15
        est_total_hr = (est_per_config * len(configs)) / 3600
        print(f"Estimated runtime: ~{est_total_hr:.1f} hours")
        return

    # Output directory
    if args.output_dir:
        sweep_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        sweep_dir = Path("runs") / f"targeting_sweep_{timestamp}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    # Verify correction path exists if any configs use it
    correction_path = args.correction_path
    if any(sc.correction for sc in configs):
        cp = Path(correction_path)
        if not cp.is_dir():
            print(f"ERROR: correction path not found: {cp}", file=sys.stderr)
            sys.exit(1)

    # Save sampled configs
    configs_data = [asdict(sc) for sc in configs]
    (sweep_dir / "configs.json").write_text(json.dumps(configs_data, indent=2) + "\n")

    # CSV setup
    all_columns = PARAM_COLUMNS + METRIC_COLUMNS
    csv_path = sweep_dir / "aggregate.csv"
    write_header = not csv_path.exists() or args.resume_from == 0

    print(f"Sequential Targeting Sweep", file=sys.stderr)
    print(f"  configs: {len(configs)}", file=sys.stderr)
    print(f"  resume_from: {args.resume_from}", file=sys.stderr)
    print(f"  output: {sweep_dir}/", file=sys.stderr)
    print(file=sys.stderr)

    completed = 0
    failed = 0
    all_rows: list[dict] = []
    sweep_t0 = time.perf_counter()

    with open(csv_path, "a" if args.resume_from > 0 else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_columns, extrasaction="ignore")
        if write_header:
            writer.writeheader()
            f.flush()

        for sc in configs:
            if sc.config_id < args.resume_from:
                continue

            elapsed = time.perf_counter() - sweep_t0
            rate = completed / elapsed if elapsed > 0 and completed > 0 else 0
            remaining = len(configs) - sc.config_id
            eta_s = remaining / rate if rate > 0 else 0
            eta_h = eta_s / 3600

            print(
                f"[{sc.config_id + 1}/{len(configs)}] "
                f"{sc.template} eff={sc.effect_scale:.2f} nuis={sc.n_nuisance} "
                f"n={sc.n_visitors_per_round:,d}×{sc.n_rounds} "
                f"corr={'Y' if sc.correction else 'N'} seed={sc.seed}"
                f"  (ETA {eta_h:.1f}h)",
                file=sys.stderr,
            )

            def log_fn(round_idx: int, msg: str) -> None:
                print(f"    [{round_idx + 1}/{sc.n_rounds}] {msg}", file=sys.stderr)

            try:
                row, result = run_one(sc, correction_path, log_fn)

                # Write CSV row
                # Convert None to empty string for CSV
                csv_row = {k: _safe(v) if isinstance(v, (float, type(None))) else v for k, v in row.items()}
                writer.writerow(csv_row)
                f.flush()

                # Save per-config JSON
                config_summary = {
                    "sweep_config": asdict(sc),
                    "rounds": [build_round_summary(rr) for rr in result.rounds],
                }
                config_dir = sweep_dir / f"config_{sc.config_id:04d}"
                config_dir.mkdir(exist_ok=True)
                (config_dir / "summary.json").write_text(
                    json.dumps(config_summary, indent=2, default=str) + "\n"
                )

                completed += 1
                all_rows.append(row)
                print(
                    f"    done — gap={row['final_oracle_gap']:.2f} "
                    f"TPR={_safe(row['final_tpr'])} FPR={_safe(row['final_fpr'])} "
                    f"F1={_safe(row['final_f1'])} "
                    f"rank_r={_safe(row['final_rank_corr'])} "
                    f"({row['total_seconds']:.0f}s)",
                    file=sys.stderr,
                )

                # Running summary every 10 completed configs
                if completed % 10 == 0:
                    _print_running_summary(all_rows, completed, len(configs), sweep_t0)

            except Exception as e:
                failed += 1
                print(f"    FAILED: {e}", file=sys.stderr)
                # Write a row with just params + error marker
                error_row = {col: getattr(sc, col, "") for col in PARAM_COLUMNS}
                error_row["n_cumulative"] = sc.n_cumulative
                error_row["correction"] = sc.correction
                error_row["total_seconds"] = -1  # sentinel for failure
                writer.writerow(error_row)
                f.flush()

    total_time = time.perf_counter() - sweep_t0
    print(file=sys.stderr)
    print(f"Sweep complete: {completed} succeeded, {failed} failed, {total_time / 3600:.1f}h total", file=sys.stderr)
    print(f"Results: {sweep_dir}/", file=sys.stderr)
    print(f"  aggregate.csv  — {completed + failed} rows", file=sys.stderr)
    print(f"  configs.json   — {len(configs)} sampled configurations", file=sys.stderr)


if __name__ == "__main__":
    main()
