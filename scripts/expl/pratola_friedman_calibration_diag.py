"""Bartz Friedman replication — rich calibration diagnostics for visual inspection.

Runs bartz at one seed across 3 cells (A: grow/prune, B: +rotate, C: +rotate+pcv),
saves full posterior draws on test set, and produces plots showing the shape of
miscalibration:

  1. Calibration curve — empirical vs nominal coverage at 10 levels
  2. PIT histogram — should be uniform if posterior is calibrated
  3. Bias vs f_true scatter — where does posterior mean systematically err?
  4. Width vs f_true scatter — where are intervals too narrow?
  5. Width-conditional coverage at 90% — do narrow intervals cover less?

Each plot overlays the 3 cells so visual comparison is direct.

Usage:
  PYTHONPATH=src python3 scripts/expl/pratola_friedman_calibration_diag.py \\
    --seed 20260513 --out runs/calibration_diag_<label>/

Outputs (under --out):
  draws_cell_{a,b,c}.npz     - full draws + metadata
  metrics.json               - multi-level coverage etc.
  plot_calibration.png       - all 3 cells overlaid
  plot_pit.png               - 3 panels
  plot_bias_scatter.png      - 3 panels
  plot_width_scatter.png     - 3 panels
  plot_width_cond_cov.png    - 3 panels
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pratola_friedman_replication import (
    make_data,
    fit_bartz_nonlocal,
)


CELLS = [
    ("a", 0.0, 0.0, "grow/prune only"),
    ("b", 0.2, 0.0, "+rotate (0.2)"),
    ("c", 0.2, 0.2, "+rotate (0.2) +pcv (0.2)"),
]

# Coverage levels for the calibration curve.
COVERAGE_LEVELS = [0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def coverage_curve(f_test, draws):
    """Return per-level empirical coverage and mean width."""
    cov = []
    mw = []
    for lv in COVERAGE_LEVELS:
        lo = (1.0 - lv) / 2.0
        hi = 1.0 - lo
        q_lo = np.quantile(draws, lo, axis=0)
        q_hi = np.quantile(draws, hi, axis=0)
        cov.append(float(((f_test >= q_lo) & (f_test <= q_hi)).mean()))
        mw.append(float(np.mean(q_hi - q_lo)))
    return cov, mw


def pit_values(f_test, draws):
    """PIT(y_i) = empirical CDF of posterior at the true value.
    For well-calibrated posterior, PIT values should be ~uniform.
    Each PIT_i = fraction of draws <= f_test_i."""
    return np.mean(draws <= f_test[None, :], axis=0)


def width_conditional_coverage(f_test, draws, level=0.9, n_bins=10):
    """Group test points by interval width quantile, compute coverage in each bin.
    If posterior is consistently miscalibrated, all bins miss equally; if there's
    width-conditional miscalibration, narrow bins cover less."""
    lo = (1.0 - level) / 2.0
    hi = 1.0 - lo
    q_lo = np.quantile(draws, lo, axis=0)
    q_hi = np.quantile(draws, hi, axis=0)
    width = q_hi - q_lo
    in_ci = (f_test >= q_lo) & (f_test <= q_hi)
    # Bin by width quantile
    bin_edges = np.quantile(width, np.linspace(0, 1, n_bins + 1))
    bin_edges[-1] += 1e-9  # include max
    bin_idx = np.searchsorted(bin_edges[1:-1], width)
    bins = []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            bins.append({"count": 0, "mean_width": 0.0, "coverage": float("nan")})
            continue
        bins.append({
            "count": int(mask.sum()),
            "mean_width": float(width[mask].mean()),
            "coverage": float(in_ci[mask].mean()),
        })
    return bins


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--p", type=int, default=10)
    parser.add_argument("--sigma2", type=float, default=0.1)
    parser.add_argument("--ntree", type=int, default=100)
    parser.add_argument("--nskip", type=int, default=2000)
    parser.add_argument("--ndpost", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Generating Friedman DGP at seed={args.seed}, n={args.n}")
    X_train, y_train, f_train, X_test, y_test, f_test = make_data(
        args.n, args.p, args.sigma2, args.seed
    )

    all_metrics = {}
    all_draws = {}
    for lbl, rot, pcv, name in CELLS:
        print(f"\n=== Cell {lbl}: {name} ===")
        draws, elapsed, fit = fit_bartz_nonlocal(
            X_train, y_train, X_test,
            ntree=args.ntree, ndpost=args.ndpost, nskip=args.nskip,
            seed=args.seed, rotate_prob=rot, perturb_cv_prob=pcv,
        )
        # draws shape: (ndpost, n_test)
        cov, mw = coverage_curve(f_test, draws)
        pit = pit_values(f_test, draws)
        wcc = width_conditional_coverage(f_test, draws, level=0.9, n_bins=10)
        yhat_mean = draws.mean(axis=0)
        bias = yhat_mean - f_test

        print(f"  time={elapsed:.1f}s")
        for lv, c, w in zip(COVERAGE_LEVELS, cov, mw):
            print(f"    nominal {lv:.2f}: emp_cov={c:.3f}  mean_w={w:.3f}")
        print(f"    bias: mean={bias.mean():+.3f}  rmse={np.sqrt((bias**2).mean()):.3f}")

        np.savez(out / f"draws_cell_{lbl}.npz",
                 draws=draws.astype(np.float32),
                 f_test=f_test.astype(np.float32),
                 X_test=X_test.astype(np.float32))
        all_draws[lbl] = (draws, f_test, X_test, pit, bias)
        all_metrics[lbl] = {
            "name": name, "rotate_prob": rot, "perturb_cv_prob": pcv,
            "time_sec": elapsed,
            "coverage_levels": COVERAGE_LEVELS,
            "empirical_coverage": cov,
            "mean_width": mw,
            "bias_mean": float(bias.mean()),
            "bias_rmse": float(np.sqrt((bias ** 2).mean())),
            "width_conditional_coverage_at_90": wcc,
        }

    (out / "metrics.json").write_text(json.dumps(all_metrics, indent=2))

    # --- PLOTS ---
    cell_colors = {"a": "tab:gray", "b": "tab:orange", "c": "tab:red"}
    cell_labels = {lbl: f"{lbl}: {n}" for lbl, _, _, n in CELLS}

    # Plot 1: Calibration curve
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="nominal (y=x)")
    for lbl in ["a", "b", "c"]:
        cov = all_metrics[lbl]["empirical_coverage"]
        ax.plot(COVERAGE_LEVELS, cov, "o-",
                color=cell_colors[lbl], label=cell_labels[lbl], lw=2, ms=6)
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(f"Calibration curve (Friedman, n={args.n}, seed={args.seed})\n"
                 f"Above y=x = under-confident; below = over-confident")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "plot_calibration.png", dpi=110)
    plt.close(fig)
    print(f"\nSaved plot_calibration.png")

    # Plot 2: PIT histogram (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, lbl in zip(axes, ["a", "b", "c"]):
        pit = all_draws[lbl][3]
        ax.hist(pit, bins=20, range=(0, 1), color=cell_colors[lbl],
                alpha=0.7, edgecolor="black")
        ax.axhline(len(pit) / 20, color="black", ls="--", lw=1,
                   label="uniform")
        ax.set_title(f"Cell {lbl}: {all_metrics[lbl]['name']}")
        ax.set_xlabel("PIT value")
        ax.set_xlim(0, 1)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("count")
    fig.suptitle(f"PIT histogram — uniform = well-calibrated\n"
                 f"U-shape = posterior too narrow (truth often in tails)\n"
                 f"inverted U = posterior too wide")
    fig.tight_layout()
    fig.savefig(out / "plot_pit.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_pit.png")

    # Plot 3: Bias scatter (yhat_mean - f_true) vs f_true
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, lbl in zip(axes, ["a", "b", "c"]):
        _, f_true, _, _, bias = all_draws[lbl]
        ax.scatter(f_true, bias, s=8, alpha=0.4, color=cell_colors[lbl])
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set_title(f"Cell {lbl}: bias_mean={all_metrics[lbl]['bias_mean']:+.3f}, "
                     f"rmse={all_metrics[lbl]['bias_rmse']:.3f}")
        ax.set_xlabel("true f(x)")
    axes[0].set_ylabel("posterior_mean − f_true")
    fig.suptitle("Per-point bias — sloped = shrinkage; bimodal = mode-mixture errors")
    fig.tight_layout()
    fig.savefig(out / "plot_bias_scatter.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_bias_scatter.png")

    # Plot 4: 90%-CI width vs f_true
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, lbl in zip(axes, ["a", "b", "c"]):
        draws, f_true, _, _, _ = all_draws[lbl]
        q_lo = np.quantile(draws, 0.05, axis=0)
        q_hi = np.quantile(draws, 0.95, axis=0)
        width = q_hi - q_lo
        ax.scatter(f_true, width, s=8, alpha=0.4, color=cell_colors[lbl])
        ax.set_title(f"Cell {lbl}: mean_w={width.mean():.3f}")
        ax.set_xlabel("true f(x)")
    axes[0].set_ylabel("90% CI width")
    fig.suptitle("90% CI width per point — flat=homogeneous, U-shape=tail under-coverage")
    fig.tight_layout()
    fig.savefig(out / "plot_width_scatter.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_width_scatter.png")

    # Plot 5: Width-conditional coverage
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, lbl in zip(axes, ["a", "b", "c"]):
        wcc = all_metrics[lbl]["width_conditional_coverage_at_90"]
        widths = [b["mean_width"] for b in wcc if b["count"] > 0]
        covs = [b["coverage"] for b in wcc if b["count"] > 0]
        ax.plot(widths, covs, "o-", color=cell_colors[lbl], ms=6, lw=2)
        ax.axhline(0.9, color="black", ls="--", lw=1, label="nominal 90%")
        ax.set_title(f"Cell {lbl}")
        ax.set_xlabel("mean width in bin")
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("empirical coverage")
    fig.suptitle("Width-conditional coverage at nominal 90% — "
                 "flat line = uniformly miscalibrated; sloped = miscalibration "
                 "is width-dependent")
    fig.tight_layout()
    fig.savefig(out / "plot_width_cond_cov.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_width_cond_cov.png")

    print(f"\nDone. Outputs in {out}")


if __name__ == "__main__":
    main()
