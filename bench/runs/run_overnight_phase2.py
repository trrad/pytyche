"""Phase 2 overnight driver: 4ch CPU + 1ch GPU pairings + chart render.

Kicked off after the CPU ladder (phase 1) completes. Runs:

1. ``joint_hurdle 500k 4ch cpu_stochtree`` — fills the missing publication
   speedup point at the 500k 4ch hurdle row.
2. ``joint_hurdle 750k 4ch cpu_stochtree`` — max-n 4ch hurdle.
3. ``joint_hurdle {250k, 500k, 750k} 1ch gpu`` — pairs the new 1ch hurdle
   CPU rows from phase 1 so the chart can include 1ch hurdle scaling.
4. Renders ``bench/results/chart.png`` and writes a summary table.

Resume-aware: any row already in ``bench/results.csv`` is skipped.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

import pytyche.bcf._bartz_patch as _bartz_patch  # noqa: E402
_bartz_patch.apply_patch()
print("[phase2] applied pytyche.bcf._bartz_patch (unroll=1)")

from bench.harness import (  # noqa: E402
    DEFAULT_BUDGET, append_row, read_existing_keys, run_one,
)

CSV = REPO / "bench" / "results.csv"
HW_ID = "rtx5000-32core"
HW_LABEL = "Quadro RTX 5000 16GB / Xeon Gold 6130 / 192GB"
SEED = 2026

# (algorithm, fixture, n, n_chains, estimator)
PHASE2: list[tuple[str, str, int, int, str]] = [
    # 4ch hurdle CPU — completes the publication grid 4ch curve
    ("joint_hurdle", "pytyche_clustered_realistic", 500_000, 4, "cpu_stochtree"),
    ("joint_hurdle", "pytyche_clustered_realistic", 750_000, 4, "cpu_stochtree"),
    # 1ch hurdle GPU — pairs the phase-1 1ch CPU rows so the chart can
    # show a hurdle-1ch curve in addition to hurdle-4ch.
    ("joint_hurdle", "pytyche_clustered_realistic", 250_000, 1, "gpu"),
    ("joint_hurdle", "pytyche_clustered_realistic", 500_000, 1, "gpu"),
    ("joint_hurdle", "pytyche_clustered_realistic", 750_000, 1, "gpu"),
]


def check_no_zombies() -> None:
    proc = subprocess.run(
        ["pgrep", "-af", "spawn_main"],
        capture_output=True, text=True, check=False,
    )
    leftover = [
        line for line in proc.stdout.splitlines()
        if line and "grep" not in line
    ]
    if leftover:
        print(f"[phase2] WARNING: {len(leftover)} zombie spawn workers:")
        for line in leftover:
            print(f"  {line}")


def main() -> int:
    existing = read_existing_keys(CSV)
    print(f"[phase2] {len(existing)} rows already in {CSV}")

    n_done = 0
    n_skipped = 0
    n_failed = 0
    t_phase = time.perf_counter()

    for algo, fixture, n, n_chains, estimator in PHASE2:
        key = (algo, estimator, str(n), str(n_chains), fixture, str(SEED), HW_ID)
        if key in existing:
            print(f"[phase2] skip (already done): {algo} n={n:,} ch={n_chains} {estimator}")
            n_skipped += 1
            continue

        check_no_zombies()
        t0 = time.perf_counter()
        print(f"\n[phase2] === RUN {algo} n={n:,} ch={n_chains} {estimator} ===")
        try:
            row = run_one(
                algorithm=algo,
                fixture=fixture,
                n=n,
                n_chains=n_chains,
                estimator=estimator,
                seed=SEED,
                budget=DEFAULT_BUDGET,
                hardware_id=HW_ID,
                hardware_label=HW_LABEL,
            )
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"[phase2] FAILED after {elapsed:.0f}s: {e!r}")
            n_failed += 1
            continue
        elapsed = time.perf_counter() - t0
        append_row(CSV, row)
        rmse_s = "n/a" if row.rmse is None else f"{row.rmse:.4f}"
        cov_s = "n/a" if row.coverage_90 is None else f"{row.coverage_90:.3f}"
        print(
            f"[phase2] DONE {algo} n={n:,} ch={n_chains} {estimator}: "
            f"wall={elapsed:.0f}s fit={row.fit_seconds:.0f}s "
            f"rmse={rmse_s} cov={cov_s}"
        )
        n_done += 1

    total = time.perf_counter() - t_phase
    print(
        f"\n[phase2] FINISHED in {total/60:.1f} min: "
        f"{n_done} new, {n_skipped} skipped, {n_failed} failed"
    )

    # --- Phase 3: render chart + write summary ---
    print("\n[phase2] === PHASE 3: chart + summary ===")
    chart_path = REPO / "bench" / "results" / "chart.png"
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from bench.analyze import (
            ALGOS, ALGO_DEFAULT_CHAINS, _load_rows, _apply_filter,
            _pair_speedups, render_chart, print_summary_table,
        )
        rows = _load_rows(CSV)
        rows = _apply_filter(rows, {"hardware_id": HW_ID})
        render_chart(rows, chart_path)
        print(f"[phase2] wrote chart: {chart_path}")

        # Build a per-(algo, n_chains) speedup table for the summary md.
        speedups = _pair_speedups(rows)
        summary_path = REPO / "bench" / "runs" / "overnight_summary_2026-05-08.md"
        with open(summary_path, "w") as f:
            f.write(f"# Overnight bench summary — {time.strftime('%Y-%m-%d %H:%M')}\n\n")
            f.write(f"Hardware: `{HW_LABEL}` (id `{HW_ID}`)\n\n")
            f.write(f"Chart: `{chart_path.relative_to(REPO)}`\n\n")
            f.write("## Speedup ratios (cpu_stochtree wallclock / gpu wallclock)\n\n")
            for algo in ALGOS:
                if algo not in speedups:
                    continue
                pairs = sorted(speedups[algo], key=lambda t: (t[2], t[0]))
                if not pairs:
                    continue
                f.write(f"### {algo}\n\n")
                f.write("| n | n_chains | speedup |\n|---|---:|---:|\n")
                for n, ratio, ch in pairs:
                    f.write(f"| {n:,} | {ch} | {ratio:.2f}× |\n")
                f.write("\n")
        print(f"[phase2] wrote summary: {summary_path}")
        # Also dump the table to stdout so it shows in the log.
        print_summary_table(rows, headline_chains=4)
        print()
        print_summary_table(rows, headline_chains=1)
    except Exception as e:
        print(f"[phase2] CHART/SUMMARY FAILED: {e!r}")
        return 2

    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
