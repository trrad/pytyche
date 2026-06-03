"""Re-analyze the matched bartz-vs-OpenBT run from saved draws, fixing the
centering-scale bug (bartz fit OpenBT's mean-centered y1, so its draws are
centered; shift them by the offset into Friedman scale)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GOLDEN = Path("/var/home/tim/projects/pytyche/runs/openbt-golden")
RUN = Path("/var/home/tim/projects/pytyche/runs/bartz_vs_openbt_matched_2026-05-15")
COVERAGE_LEVELS = [0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def friedman(X):
    return (10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
            + 20.0 * (X[:, 2] - 0.5) ** 2
            + 10.0 * X[:, 3] + 5.0 * X[:, 4])


def coverage_curve(f, d):
    cov, mw = [], []
    for lv in COVERAGE_LEVELS:
        lo, hi = (1 - lv) / 2, 1 - (1 - lv) / 2
        ql, qh = np.quantile(d, lo, axis=0), np.quantile(d, hi, axis=0)
        cov.append(float(((f >= ql) & (f <= qh)).mean()))
        mw.append(float(np.mean(qh - ql)))
    return cov, mw


def pit_values(f, d):
    return np.mean(d <= f[None, :], axis=0)


def wcc(f, d, level=0.9, nb=10):
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    ql, qh = np.quantile(d, lo, axis=0), np.quantile(d, hi, axis=0)
    w = qh - ql
    inci = (f >= ql) & (f <= qh)
    edges = np.quantile(w, np.linspace(0, 1, nb + 1))
    edges[-1] += 1e-9
    idx = np.searchsorted(edges[1:-1], w)
    out = []
    for b in range(nb):
        m = idx == b
        if m.sum() == 0:
            out.append((0.0, float("nan"), 0))
        else:
            out.append((float(w[m].mean()), float(inci[m].mean()), int(m.sum())))
    return out


def diag(label, draws, f):
    cov, mw = coverage_curve(f, draws)
    pit = pit_values(f, draws)
    w = wcc(f, draws)
    ym = draws.mean(axis=0)
    bias = ym - f
    w90 = np.quantile(draws, 0.95, axis=0) - np.quantile(draws, 0.05, axis=0)
    print(f"  [{label}] cov50={cov[3]:.3f} cov90={cov[7]:.3f} cov99={cov[9]:.3f} "
          f"mean_w90={mw[7]:.3f} rmse={np.sqrt((bias**2).mean()):.3f}")
    return {"coverage": cov, "mean_width": mw, "pit": pit, "wcc": w,
            "bias": bias, "width90": w90}


def main():
    x_train = np.loadtxt(GOLDEN / "cell_a_pratola_n1500" / "x1")
    x_test = np.loadtxt(GOLDEN / "cell_a_pratola_n1500" / "xp0")
    f_test = friedman(x_test)
    offset = float(friedman(x_train).mean())
    print(f"Centering offset (friedman(x_train).mean()) = {offset:.4f}")
    print(f"f_test (friedman scale): mean={f_test.mean():.3f}\n")

    bartz, openbt = {}, {}
    for lbl in ["a", "b", "c"]:
        bd = np.load(RUN / f"bartz_draws_cell_{lbl}.npy").astype(np.float64)
        bd = bd + offset  # shift centered bartz draws into Friedman scale
        bartz[lbl] = diag(f"bartz cell {lbl}", bd, f_test)
        od = np.loadtxt(GOLDEN / f"cell_{lbl}_pratola_n1500" / "model.mdraws0")
        openbt[lbl] = diag(f"openbt cell {lbl}", od, f_test)

    # metrics.json
    ser = {}
    for sysn, sysr in [("bartz", bartz), ("openbt", openbt)]:
        ser[sysn] = {}
        for lbl in ["a", "b", "c"]:
            r = sysr[lbl]
            ser[sysn][lbl] = {
                "coverage_levels": COVERAGE_LEVELS,
                "empirical_coverage": r["coverage"],
                "mean_width": r["mean_width"],
                "bias_mean": float(r["bias"].mean()),
                "bias_rmse": float(np.sqrt((r["bias"] ** 2).mean())),
                "wcc": r["wcc"],
            }
    (RUN / "metrics_fixed.json").write_text(json.dumps(ser, indent=2))

    cc = {"a": "tab:gray", "b": "tab:orange", "c": "tab:red"}
    ss = {"bartz": "-", "openbt": "--"}

    # Calibration
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="nominal y=x")
    for sysn, res in [("bartz", bartz), ("openbt", openbt)]:
        for lbl in ["a", "b", "c"]:
            ax.plot(COVERAGE_LEVELS, res[lbl]["coverage"], ss[sysn],
                    marker="o", color=cc[lbl], lw=2, ms=5, alpha=0.85,
                    label=f"{sysn} {lbl}")
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage")
    ax.set_title("Calibration: bartz (solid) vs OpenBT (dashed)\n"
                 "Friedman n=1500 seed=20260513, matched data")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(RUN / "plot_calibration.png", dpi=110)
    plt.close(fig)

    # PIT 2x3
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (sysn, res) in enumerate([("bartz", bartz), ("openbt", openbt)]):
            ax = axes[row, col]
            pit = res[lbl]["pit"]
            ax.hist(pit, bins=20, range=(0, 1), color=cc[lbl], alpha=0.7,
                    edgecolor="black")
            ax.axhline(len(pit) / 20, color="black", ls=":", lw=1)
            ax.set_title(f"{sysn} cell {lbl}")
            if col == 0: ax.set_ylabel(f"{sysn}\ncount")
            if row == 1: ax.set_xlabel("PIT value")
    fig.suptitle("PIT histograms — uniform=calibrated, U-shape=too narrow, "
                 "inverted-U=too wide")
    fig.tight_layout(); fig.savefig(RUN / "plot_pit.png", dpi=110)
    plt.close(fig)

    # width-conditional coverage 2x3
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (sysn, res) in enumerate([("bartz", bartz), ("openbt", openbt)]):
            ax = axes[row, col]
            w = res[lbl]["wcc"]
            ws = [a for (a, b, n) in w if n > 0]
            cs = [b for (a, b, n) in w if n > 0]
            ax.plot(ws, cs, "o-", color=cc[lbl], lw=2)
            ax.axhline(0.9, color="black", ls=":", lw=1)
            ax.set_title(f"{sysn} cell {lbl}")
            ax.set_ylim(0, 1)
            if col == 0: ax.set_ylabel(f"{sysn}\nempirical coverage")
            if row == 1: ax.set_xlabel("mean width in bin")
    fig.suptitle("Width-conditional coverage at nominal 90%")
    fig.tight_layout(); fig.savefig(RUN / "plot_width_cond_cov.png", dpi=110)
    plt.close(fig)

    # width vs f_true 2x3
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (sysn, res) in enumerate([("bartz", bartz), ("openbt", openbt)]):
            ax = axes[row, col]
            ax.scatter(f_test, res[lbl]["width90"], s=3, alpha=0.3, color=cc[lbl])
            ax.set_title(f"{sysn} cell {lbl} (mean_w={res[lbl]['width90'].mean():.3f})")
            if col == 0: ax.set_ylabel(f"{sysn}\n90% CI width")
            if row == 1: ax.set_xlabel("true f(x)")
    fig.suptitle("90% CI width per test point vs true f(x)")
    fig.tight_layout(); fig.savefig(RUN / "plot_width_scatter.png", dpi=110)
    plt.close(fig)

    # bias vs f_true 2x3
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for col, lbl in enumerate(["a", "b", "c"]):
        for row, (sysn, res) in enumerate([("bartz", bartz), ("openbt", openbt)]):
            ax = axes[row, col]
            ax.scatter(f_test, res[lbl]["bias"], s=3, alpha=0.3, color=cc[lbl])
            ax.axhline(0, color="black", ls=":", lw=1)
            rmse = np.sqrt((res[lbl]["bias"] ** 2).mean())
            ax.set_title(f"{sysn} cell {lbl} (rmse={rmse:.3f})")
            if col == 0: ax.set_ylabel(f"{sysn}\npost_mean − f_true")
            if row == 1: ax.set_xlabel("true f(x)")
    fig.suptitle("Per-point bias (posterior mean − truth)")
    fig.tight_layout(); fig.savefig(RUN / "plot_bias_scatter.png", dpi=110)
    plt.close(fig)

    print("\n=== SUMMARY (cov90) ===")
    print(f"  {'system':<8} {'cell_a':>8} {'cell_b':>8} {'cell_c':>8} {'ΔB-A':>8} {'ΔC-A':>8}")
    for sysn, res in [("bartz", bartz), ("openbt", openbt)]:
        a, b, c = (res[x]["coverage"][7] for x in "abc")
        print(f"  {sysn:<8} {a:>8.3f} {b:>8.3f} {c:>8.3f} {b-a:>+8.3f} {c-a:>+8.3f}")
    print(f"\n  Plots regenerated in {RUN}")


if __name__ == "__main__":
    main()
