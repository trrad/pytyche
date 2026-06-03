"""Side-by-side bartz vs OpenBT calibration diagnostic on IDENTICAL data.

Loads OpenBT golden ref's x1/y1/xp0 and mdraws (already computed at n_train=1500,
n_test=5000, ntree=200, Pratola HPs, seed=20260513), then runs bartz on the
SAME train + test inputs and produces side-by-side plots:

  - Calibration curve: bartz cell {A,B,C} vs OpenBT cell {A,B,C} overlaid
  - PIT histograms: 2×3 grid (bartz row, OpenBT row, cells as columns)
  - Bias scatter, width scatter, width-conditional coverage: same 2×3 grid

Test target: latent f(x_test) (no noise) per Pratola's setup.

Usage:
  PYTHONPATH=src python3 scripts/expl/pratola_bartz_vs_openbt_calibration.py \\
    --golden runs/openbt-golden --out runs/bartz_vs_openbt_<label>/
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
    friedman,
    fit_bartz_nonlocal,
)


CELLS = [
    ("a", 0.0, 0.0, "grow/prune only"),
    ("b", 0.2, 0.0, "+rotate (0.2)"),
    ("c", 0.2, 0.2, "+rotate (0.2) +pcv (0.2)"),
]
COVERAGE_LEVELS = [0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def load_openbt_inputs(cell_dir: Path):
    """Read x1, y1, xp0 from an OpenBT golden ref directory."""
    x_train = np.loadtxt(cell_dir / "x1")
    y_train = np.loadtxt(cell_dir / "y1")
    x_test = np.loadtxt(cell_dir / "xp0")
    return x_train, y_train, x_test


def load_openbt_mdraws(cell_dir: Path):
    """Read mdraws0 (ndpost, n_test) — posterior draws of f."""
    return np.loadtxt(cell_dir / "model.mdraws0")


def coverage_curve(f_test, draws):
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
    return np.mean(draws <= f_test[None, :], axis=0)


def width_conditional_coverage(f_test, draws, level=0.9, n_bins=10):
    lo = (1.0 - level) / 2.0
    hi = 1.0 - lo
    q_lo = np.quantile(draws, lo, axis=0)
    q_hi = np.quantile(draws, hi, axis=0)
    width = q_hi - q_lo
    in_ci = (f_test >= q_lo) & (f_test <= q_hi)
    bin_edges = np.quantile(width, np.linspace(0, 1, n_bins + 1))
    bin_edges[-1] += 1e-9
    bin_idx = np.searchsorted(bin_edges[1:-1], width)
    bins = []
    for b in range(n_bins):
        m = bin_idx == b
        if m.sum() == 0:
            bins.append((0.0, float("nan"), 0))
        else:
            bins.append((float(width[m].mean()), float(in_ci[m].mean()), int(m.sum())))
    return bins


def compute_diagnostics(label, draws, f_test):
    cov, mw = coverage_curve(f_test, draws)
    pit = pit_values(f_test, draws)
    wcc = width_conditional_coverage(f_test, draws)
    yhat_mean = draws.mean(axis=0)
    bias = yhat_mean - f_test
    width90 = np.quantile(draws, 0.95, axis=0) - np.quantile(draws, 0.05, axis=0)
    print(f"  [{label}] cov90={cov[7]:.3f}  mean_w90={mw[7]:.3f}  "
          f"rmse={np.sqrt((bias**2).mean()):.3f}")
    return {
        "coverage": cov, "mean_width": mw, "pit": pit, "wcc": wcc,
        "bias": bias, "width90": width90, "yhat_mean": yhat_mean,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=str, default="runs/openbt-golden")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--ntree", type=int, default=200)
    ap.add_argument("--nskip", type=int, default=2000)
    ap.add_argument("--ndpost", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260513)
    ap.add_argument("--bartz-sigest", type=float, default=2.4049,
                    help="match OpenBT-Pratola-HP sigest")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    golden = Path(args.golden)

    # Load OpenBT data inputs from cell_a (all 3 cells used same data).
    x_train, y_train, x_test = load_openbt_inputs(
        golden / "cell_a_pratola_n1500"
    )
    f_test = friedman(x_test)
    print(f"Loaded OpenBT data: x_train{x_train.shape}, x_test{x_test.shape}")
    print(f"  f_test range: [{f_test.min():.2f}, {f_test.max():.2f}]")

    bartz_results = {}
    openbt_results = {}

    for lbl, rot, pcv, name in CELLS:
        print(f"\n=== Cell {lbl}: {name} ===")
        # Run bartz on identical data.
        print(f"  fitting bartz (rot={rot}, pcv={pcv}, sigest={args.bartz_sigest})...")
        bartz_draws, t, _ = fit_bartz_nonlocal(
            x_train, y_train, x_test,
            ntree=args.ntree, ndpost=args.ndpost, nskip=args.nskip,
            seed=args.seed, rotate_prob=rot, perturb_cv_prob=pcv,
            sigest=args.bartz_sigest,
        )
        print(f"  bartz fit time: {t:.1f}s")
        bartz_results[lbl] = compute_diagnostics(
            f"bartz cell {lbl}", bartz_draws, f_test
        )
        np.save(out / f"bartz_draws_cell_{lbl}.npy", bartz_draws.astype(np.float32))

        # Load OpenBT golden mdraws.
        print(f"  loading OpenBT mdraws for cell {lbl}...")
        ob_draws = load_openbt_mdraws(golden / f"cell_{lbl}_pratola_n1500")
        openbt_results[lbl] = compute_diagnostics(
            f"openbt cell {lbl}", ob_draws, f_test
        )

    # Save metrics
    metrics_serializable = {}
    for system_name, system_res in [("bartz", bartz_results),
                                     ("openbt", openbt_results)]:
        metrics_serializable[system_name] = {}
        for lbl in ["a", "b", "c"]:
            r = system_res[lbl]
            metrics_serializable[system_name][lbl] = {
                "coverage_levels": COVERAGE_LEVELS,
                "empirical_coverage": r["coverage"],
                "mean_width": r["mean_width"],
                "bias_mean": float(r["bias"].mean()),
                "bias_rmse": float(np.sqrt((r["bias"] ** 2).mean())),
                "wcc": r["wcc"],
            }
    (out / "metrics.json").write_text(json.dumps(metrics_serializable, indent=2))

    # ---- PLOTS ----
    cell_colors = {"a": "tab:gray", "b": "tab:orange", "c": "tab:red"}
    system_styles = {"bartz": "-", "openbt": "--"}

    # Plot 1: Calibration curves overlaid (3 cells × 2 systems = 6 lines)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="nominal y=x")
    for system_name, res in [("bartz", bartz_results), ("openbt", openbt_results)]:
        for lbl in ["a", "b", "c"]:
            cov = res[lbl]["coverage"]
            ax.plot(COVERAGE_LEVELS, cov, system_styles[system_name],
                    marker="o", color=cell_colors[lbl],
                    label=f"{system_name} {lbl}", lw=2, ms=5, alpha=0.85)
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage")
    ax.set_title(f"Calibration curves: bartz vs OpenBT (Friedman, n={x_train.shape[0]}, seed={args.seed})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(out / "plot_calibration.png", dpi=110)
    plt.close(fig)
    print(f"\nSaved plot_calibration.png")

    # Plot 2: PIT histograms — 2 rows (bartz, openbt) × 3 cols (cells)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (system_name, res) in enumerate(
            [("bartz", bartz_results), ("openbt", openbt_results)]
        ):
            ax = axes[row, col]
            pit = res[lbl]["pit"]
            ax.hist(pit, bins=20, range=(0, 1), color=cell_colors[lbl],
                    alpha=0.7, edgecolor="black")
            ax.axhline(len(pit) / 20, color="black", ls=":", lw=1)
            ax.set_title(f"{system_name} cell {lbl}")
            if col == 0: ax.set_ylabel(f"{system_name}\ncount")
            if row == 1: ax.set_xlabel("PIT value")
    fig.suptitle("PIT histograms — uniform = well-calibrated; "
                 "U-shape = posterior too narrow; inverted-U = posterior too wide")
    fig.tight_layout(); fig.savefig(out / "plot_pit.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_pit.png")

    # Plot 3: Bias scatter (y_post - f_true) vs f_true
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (system_name, res) in enumerate(
            [("bartz", bartz_results), ("openbt", openbt_results)]
        ):
            ax = axes[row, col]
            ax.scatter(f_test, res[lbl]["bias"], s=3, alpha=0.3,
                       color=cell_colors[lbl])
            ax.axhline(0, color="black", ls=":", lw=1)
            rmse = np.sqrt((res[lbl]["bias"] ** 2).mean())
            ax.set_title(f"{system_name} cell {lbl} (rmse={rmse:.3f})")
            if col == 0: ax.set_ylabel(f"{system_name}\nposterior_mean − f_true")
            if row == 1: ax.set_xlabel("true f(x)")
    fig.suptitle("Per-point bias (posterior mean − truth)")
    fig.tight_layout(); fig.savefig(out / "plot_bias_scatter.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_bias_scatter.png")

    # Plot 4: 90% CI width vs f_true
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (system_name, res) in enumerate(
            [("bartz", bartz_results), ("openbt", openbt_results)]
        ):
            ax = axes[row, col]
            ax.scatter(f_test, res[lbl]["width90"], s=3, alpha=0.3,
                       color=cell_colors[lbl])
            mean_w = res[lbl]["width90"].mean()
            ax.set_title(f"{system_name} cell {lbl} (mean_w={mean_w:.3f})")
            if col == 0: ax.set_ylabel(f"{system_name}\n90% CI width")
            if row == 1: ax.set_xlabel("true f(x)")
    fig.suptitle("90% CI width per test point")
    fig.tight_layout(); fig.savefig(out / "plot_width_scatter.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_width_scatter.png")

    # Plot 5: Width-conditional coverage at 90%
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (system_name, res) in enumerate(
            [("bartz", bartz_results), ("openbt", openbt_results)]
        ):
            ax = axes[row, col]
            wcc = res[lbl]["wcc"]
            ws = [w for (w, c, n) in wcc if n > 0]
            cs = [c for (w, c, n) in wcc if n > 0]
            ax.plot(ws, cs, "o-", color=cell_colors[lbl], lw=2)
            ax.axhline(0.9, color="black", ls=":", lw=1)
            ax.set_title(f"{system_name} cell {lbl}")
            ax.set_ylim(0, 1)
            if col == 0: ax.set_ylabel(f"{system_name}\nempirical coverage")
            if row == 1: ax.set_xlabel("mean width in bin")
    fig.suptitle("Width-conditional coverage at nominal 90%")
    fig.tight_layout(); fig.savefig(out / "plot_width_cond_cov.png", dpi=110)
    plt.close(fig)
    print(f"Saved plot_width_cond_cov.png")

    print(f"\nDone. Plots in {out}")
    print("\n=== SUMMARY (cov90 from coverage curve) ===")
    print(f"  {'system':<8} {'cell_a':>8} {'cell_b':>8} {'cell_c':>8} {'ΔB-A':>8} {'ΔC-A':>8}")
    for system_name, res in [("bartz", bartz_results), ("openbt", openbt_results)]:
        a = res["a"]["coverage"][7]; b = res["b"]["coverage"][7]; c = res["c"]["coverage"][7]
        print(f"  {system_name:<8} {a:>8.3f} {b:>8.3f} {c:>8.3f} {b-a:>+8.3f} {c-a:>+8.3f}")


if __name__ == "__main__":
    main()
