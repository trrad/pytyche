"""Compare cov90 across pilot runs at matched config.

Pulls cov90 + mean_width + accept rates per cell, computes per-cell mean
and std across seeds, and prints delta-from-cell-A (the OpenBT-comparable
quantity)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, stdev


def load_pilot(d: Path):
    """Return cell -> [{seed, cov90, mean_width, rotate_acc, perturb_cv_acc}]."""
    cells = {"a": [], "b": [], "c": []}
    for f in sorted(d.glob("seed*_cell*.json")):
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        seed = data["config"]["seed"]
        cell = f.stem.split("_cell")[-1]
        results = data.get("results", {})
        # The bartz key includes the label suffix
        bartz_key = next(
            (k for k in results if k.startswith("bartz")), None
        )
        if bartz_key is None:
            continue
        r = results[bartz_key]
        acc = r.get("accept", {})
        cells[cell].append({
            "seed": seed,
            "cov90": r["cov90"],
            "mean_width": r["mean_width"],
            "rotate_acc_per_step": acc.get("main_mean_rotate_acc_per_step", 0),
            "perturb_cv_acc_per_step": acc.get(
                "main_mean_perturb_cv_acc_per_step", 0
            ),
        })
    return cells


def summarize(d: Path, label: str):
    if not d.exists():
        print(f"\n=== {label} ({d}) — directory missing ===")
        return None
    cells = load_pilot(d)
    if not any(cells.values()):
        print(f"\n=== {label} ({d}) — no data ===")
        return None
    print(f"\n=== {label} ({d}) ===")
    cell_means = {}
    for cell in ["a", "b", "c"]:
        runs = cells[cell]
        if not runs:
            continue
        cov_vals = [r["cov90"] for r in runs]
        mw_vals = [r["mean_width"] for r in runs]
        rot_vals = [r["rotate_acc_per_step"] for r in runs]
        pcv_vals = [r["perturb_cv_acc_per_step"] for r in runs]
        cov_m = mean(cov_vals)
        cov_s = stdev(cov_vals) if len(cov_vals) > 1 else 0.0
        mw_m = mean(mw_vals)
        rot_m = mean(rot_vals)
        pcv_m = mean(pcv_vals)
        cell_means[cell] = cov_m
        print(
            f"  cell {cell} ({len(runs)} seeds): "
            f"cov90={cov_m:.3f}±{cov_s:.3f}  mean_w={mw_m:.3f}  "
            f"rot_acc/step={rot_m:.2f}  pcv_acc/step={pcv_m:.2f}"
        )
    if "a" in cell_means:
        a = cell_means["a"]
        for cell in ["b", "c"]:
            if cell in cell_means:
                delta = cell_means[cell] - a
                print(f"  Δ cell {cell} - cell a: {delta:+.3f}")
    return cell_means


def main():
    base = Path("/var/home/tim/projects/pytyche/runs")
    pilots = [
        (
            base / "pratola-friedman-2026-05-14-multiseed",
            "BEFORE both fixes (multiseed pilot, n=2000 nt=100)",
        ),
        (
            base / "pratola-friedman-2026-05-14-after-prior-fix",
            "After earlier prior fix (n=2000 nt=100)",
        ),
        (
            base / "pratola-friedman-2026-05-15-prior-fix-pilot",
            "After earlier prior fix - 5/15 runs",
        ),
        (
            base / "pratola-friedman-2026-05-15-oob-and-inf-fix-pilot",
            "AFTER OOB + inf fixes (today's pilot)",
        ),
    ]
    means_per_run = []
    for d, lbl in pilots:
        m = summarize(d, lbl)
        means_per_run.append((lbl, m))

    # Cross-pilot delta
    print("\n=== CROSS-PILOT DELTAS (cell B and cell C cov90 trends) ===")
    print(f"  {'pilot':<60s} {'cellA':>7s} {'cellB':>7s} {'cellC':>7s} {'ΔB-A':>7s} {'ΔC-A':>7s}")
    for lbl, m in means_per_run:
        if m is None:
            continue
        a = m.get("a", float("nan"))
        b = m.get("b", float("nan"))
        c = m.get("c", float("nan"))
        dba = (b - a) if a == a and b == b else float("nan")
        dca = (c - a) if a == a and c == c else float("nan")
        print(
            f"  {lbl[:60]:<60s} {a:>7.3f} {b:>7.3f} {c:>7.3f} {dba:>+7.3f} {dca:>+7.3f}"
        )
    print("\n  OpenBT-Pratola-HP (single seed, full scale): cov90 0.687 → 0.742 → 0.882")
    print("  Pratola paper (target):                       cov90 0.53 → 0.96 (combined rot+pcv)")


if __name__ == "__main__":
    main()
