"""Variance decomposition on train #1 replicates.

Question this answers: for the per-config achieved-coverage spread the
pilot observed (0.25–0.85 at desired=0.5), how much is **DGP-class
effect** (signal — different DGPs are inherently harder/easier to
calibrate) vs **data-realization + MCMC noise** (stochasticity at fixed
DGP-class)?

ANOVA setup:
- 27 DGP-classes × 3 replicates = 81 fits in train #1
- Replicates share all v2 DGP knobs (n_clusters, positive_fraction,
  effect_contrast, signal_complexity, baseline_rate, effect_scale,
  hte_scale, prognostic_scale, n_visitors); only ``seed`` differs.

Metric per desired coverage level X:
- within-class SD: mean over classes of within-class SD of achieved coverage
- between-class SD: SD of class-mean achieved coverages
- ICC1 = between / (between + within) — share of variance attributable to
  DGP-class effect (high = signal-dominated; low = noise-dominated).

Output:
- stdout: table of within/between SD + ICC1 per desired level
- ``docs/scratch/variance_decomp_train1_<sha>.png``: spaghetti plot per
  desired level (classes sorted by class-mean achieved coverage; each
  class shows its 3 replicate measurements vertically).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TRAIN_DIR = Path(
    "/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_095501"
)
KEY_COLS = [
    "n_clusters", "positive_fraction", "effect_contrast", "signal_complexity",
    "baseline_rate", "effect_scale", "hte_scale", "prognostic_scale",
    "n_visitors",
]
DESIRED_LEVELS = [0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995]


def _level_col(level: float) -> str:
    pct = level * 100
    suffix = str(int(pct)) if pct == int(pct) else str(pct).replace(".", "")
    return f"metrics.coverage_{suffix}"


def main() -> None:
    agg = pd.read_csv(TRAIN_DIR / "aggregate.csv")
    print(f"Loaded {len(agg)} rows from {TRAIN_DIR.name}")
    print()

    # Sanity: confirm every DGP-class has 3 replicates.
    groups = agg.groupby(KEY_COLS, sort=False)
    rep_counts = groups.size()
    assert (rep_counts == 3).all(), (
        f"Expected 3 replicates per DGP-class; found counts {rep_counts.unique()}."
    )
    print(f"DGP-classes: {len(rep_counts)} (all with 3 replicates)")
    print()

    # Per-desired-level decomposition.
    print(f"{'desired':>8} {'mean':>8} {'within_SD':>10} {'between_SD':>11} {'ICC1':>7}")
    print("-" * 50)
    rows = []
    for level in DESIRED_LEVELS:
        col = _level_col(level)
        if col not in agg.columns:
            continue
        x = agg[col].to_numpy(dtype=np.float64)
        # Class means + per-replicate residuals.
        class_means = groups[col].mean()
        # Within-class residual SD (pooled across classes).
        within_resid = []
        for _, grp_df in groups:
            grp_vals = grp_df[col].to_numpy(dtype=np.float64)
            within_resid.extend(grp_vals - grp_vals.mean())
        within_sd = float(np.std(within_resid, ddof=1))
        between_sd = float(np.std(class_means.to_numpy(dtype=np.float64), ddof=1))
        # ICC1 (one-way random-effects intraclass correlation).
        total_var = between_sd**2 + within_sd**2
        icc1 = (between_sd**2) / total_var if total_var > 0 else float("nan")
        rows.append({
            "desired": level,
            "mean": float(x.mean()),
            "within_sd": within_sd,
            "between_sd": between_sd,
            "icc1": icc1,
        })
        print(
            f"{level:>8.3f} {x.mean():>8.4f} {within_sd:>10.4f} "
            f"{between_sd:>11.4f} {icc1:>7.3f}"
        )

    # Spaghetti plot — one panel per key desired level, sorted classes.
    sha_proc = subprocess.run(
        ["git", "-C", "/var/home/tim/projects/pytyche", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    sha = sha_proc.stdout.strip()
    output_path = (
        Path("/var/home/tim/projects/pytyche/docs/scratch")
        / f"variance_decomp_train1_{sha}.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    panels = [0.5, 0.8, 0.9, 0.95, 0.99, 0.995]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, level in zip(axes.flat, panels):
        col = _level_col(level)
        if col not in agg.columns:
            ax.set_title(f"desired={level} (no data)")
            continue
        # Class-mean order
        class_order = (
            agg.groupby(KEY_COLS, sort=False)[col].mean()
            .sort_values().reset_index()
        )
        # Map each row to its class rank
        class_order["rank"] = range(len(class_order))
        merged = agg.merge(class_order[KEY_COLS + ["rank"]], on=KEY_COLS)
        # Scatter individual replicates
        ax.scatter(merged["rank"], merged[col], alpha=0.5, s=20, color="tab:blue",
                   label="replicate")
        # Class means
        ax.scatter(
            class_order["rank"], class_order[col],
            color="black", marker="_", s=80, label="class mean",
        )
        ax.axhline(level, color="tab:red", linestyle="--", linewidth=1,
                   label=f"target={level}", alpha=0.6)
        ax.set_title(f"desired={level}")
        ax.set_ylabel("achieved coverage")
        ax.set_xlabel("DGP-class (sorted by class mean)")
        ax.grid(True, alpha=0.3)
        if level == panels[0]:
            ax.legend(loc="upper left", fontsize=9)

    fig.suptitle(
        f"Variance decomposition — train #1 ({len(rep_counts)} classes × 3 reps)\n"
        f"Each panel: one desired level. Sorted by class mean.",
        y=1.00,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    print()
    print(f"Plot: {output_path}")


if __name__ == "__main__":
    main()
