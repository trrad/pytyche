#!/usr/bin/env python3
"""Summarize results from a GFR sweep batch experiment."""

import json
import sys
from pathlib import Path

def main():
    batch_dir = Path(sys.argv[1])
    gfr_levels = [0, 3, 5, 10]
    seeds = [42, 123, 456, 789, 1024]

    header = f"{'GFR':>4} {'Seed':>6} {'Cov50':>7} {'Cov80':>7} {'Cov90':>7} {'Cov95':>7} {'Rank_r':>7} {'RMSE':>7} {'Miscal':>7}"
    print(header)
    print("-" * len(header))

    # Collect for averages
    by_gfr: dict[int, list[dict]] = {g: [] for g in gfr_levels}

    for gfr in gfr_levels:
        for seed in seeds:
            label = f"gfr{gfr}_seed{seed}"
            link = batch_dir / label
            summary_file = link / "summary.json"
            if not summary_file.exists():
                print(f"{gfr:>4} {seed:>6}  -- missing --")
                continue
            s = json.load(open(summary_file))
            c = s["coverage"]
            sc = s.get("scorecard", {})
            def _val(x):
                return x["value"] if isinstance(x, dict) else x
            row = {
                "cov50": c["coverage_50"],
                "cov80": c["coverage_80"],
                "cov90": c["coverage_90"],
                "cov95": c["coverage_95"],
                "rank": _val(sc.get("rank_corr", 0)),
                "rmse": _val(sc.get("rmse", 0)),
                "miscal": _val(sc.get("miscalibration_area", 0)),
            }
            by_gfr[gfr].append(row)
            print(
                f"{gfr:>4} {seed:>6} "
                f"{row['cov50']:>7.3f} {row['cov80']:>7.3f} "
                f"{row['cov90']:>7.3f} {row['cov95']:>7.3f} "
                f"{row['rank']:>7.3f} {row['rmse']:>7.3f} "
                f"{row['miscal']:>7.3f}"
            )
        print()

    # Averages per GFR level
    print("=" * len(header))
    print(f"{'GFR':>4} {'':>6} {'Cov50':>7} {'Cov80':>7} {'Cov90':>7} {'Cov95':>7} {'Rank_r':>7} {'RMSE':>7} {'Miscal':>7}")
    print("-" * len(header))
    for gfr in gfr_levels:
        rows = by_gfr[gfr]
        if not rows:
            print(f"{gfr:>4}  {'mean':>5}  -- no data --")
            continue
        n = len(rows)
        avg = {k: sum(r[k] for r in rows) / n for k in rows[0]}
        print(
            f"{gfr:>4}  {'mean':>5} "
            f"{avg['cov50']:>7.3f} {avg['cov80']:>7.3f} "
            f"{avg['cov90']:>7.3f} {avg['cov95']:>7.3f} "
            f"{avg['rank']:>7.3f} {avg['rmse']:>7.3f} "
            f"{avg['miscal']:>7.3f}"
        )


if __name__ == "__main__":
    main()
