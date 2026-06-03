"""Axis-correlation plots on pooled train data (#1 + #2).

For each desired coverage level X ∈ {0.5, 0.9, 0.95}, plot achieved
coverage against each v2 DGP axis. A lowess smoother shows the conditional
mean. Pooled across all 146 train fits.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _binned_smoother(
    x: np.ndarray, y: np.ndarray, *, log_x: bool, n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Conditional-mean smoother via equal-mass binning on x (or log x)."""
    x_t = np.log(x) if log_x else x
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(x_t, quantiles)
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(n_bins, np.nan)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (x_t >= lo) & (x_t <= hi if i == n_bins - 1 else x_t < hi)
        if mask.any():
            means[i] = y[mask].mean()
    valid = ~np.isnan(means)
    return (np.exp(centers[valid]) if log_x else centers[valid]), means[valid]

TRAIN_DIRS = [
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_095501"),
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_153508"),
]
NUMERIC_AXES = [
    ("n_visitors", "scale", True),    # log_x?
    ("baseline_rate", "baseline conversion rate", False),
    ("hte_scale", "within-segment heterogeneity", False),
    ("effect_scale", "effect magnitude", True),
    ("positive_fraction", "positive-effect cluster fraction", False),
    ("effect_contrast", "positive/negative effect contrast", False),
    ("prognostic_scale", "prognostic effect magnitude", False),
    ("n_clusters", "n_clusters (discrete)", False),
]
CATEGORICAL_AXES = [
    ("signal_complexity", ["none", "linear", "mixed"]),
]
DESIRED_PANELS = [0.5, 0.9, 0.95]


def _level_col(level: float) -> str:
    pct = level * 100
    suffix = str(int(pct)) if pct == int(pct) else str(pct).replace(".", "")
    return f"metrics.coverage_{suffix}"


def main() -> None:
    frames = []
    for d in TRAIN_DIRS:
        df = pd.read_csv(d / "aggregate.csv")
        df["sweep"] = d.name
        frames.append(df)
    agg = pd.concat(frames, ignore_index=True)
    print(f"Pooled {len(agg)} fits from {len(frames)} sweeps")

    sha = subprocess.run(
        ["git", "-C", "/var/home/tim/projects/pytyche", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    out_dir = Path("/var/home/tim/projects/pytyche/docs/scratch")
    out_dir.mkdir(parents=True, exist_ok=True)

    for desired in DESIRED_PANELS:
        col = _level_col(desired)
        if col not in agg.columns:
            print(f"  skip desired={desired}: column {col} not in aggregate")
            continue

        n_axes = len(NUMERIC_AXES) + len(CATEGORICAL_AXES)
        ncols = 3
        nrows = (n_axes + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
        axes_flat = axes.flatten()

        for ax_idx, (axis_name, label, log_x) in enumerate(NUMERIC_AXES):
            ax = axes_flat[ax_idx]
            if axis_name not in agg.columns:
                ax.set_title(f"{axis_name} (missing)")
                continue
            x = agg[axis_name].to_numpy(dtype=np.float64)
            y = agg[col].to_numpy(dtype=np.float64)
            mask = np.isfinite(x) & np.isfinite(y)
            x, y = x[mask], y[mask]
            ax.scatter(x, y, alpha=0.35, s=18, color="tab:blue")
            sx, sy = _binned_smoother(x, y, log_x=log_x, n_bins=10)
            ax.plot(sx, sy, color="tab:red", linewidth=2, marker="o",
                    markersize=4, label="binned mean (10 bins)")
            ax.axhline(desired, color="grey", linestyle="--", linewidth=1, alpha=0.6)
            ax.set_xlabel(label)
            ax.set_ylabel(f"achieved at desired={desired}")
            if log_x:
                ax.set_xscale("log")
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{axis_name}")
            if ax_idx == 0:
                ax.legend(loc="lower right", fontsize=8)

        # Categorical axes
        for cat_idx, (axis_name, levels) in enumerate(CATEGORICAL_AXES):
            ax = axes_flat[len(NUMERIC_AXES) + cat_idx]
            if axis_name not in agg.columns:
                ax.set_title(f"{axis_name} (missing)")
                continue
            data_by_level = [
                agg.loc[agg[axis_name] == lvl, col].dropna().to_numpy(dtype=np.float64)
                for lvl in levels
            ]
            positions = np.arange(len(levels))
            bp = ax.boxplot(data_by_level, positions=positions, showfliers=False)
            for pos, vals in zip(positions, data_by_level):
                jitter = np.random.normal(loc=pos, scale=0.06, size=len(vals))
                ax.scatter(jitter, vals, alpha=0.4, s=14, color="tab:blue")
            ax.set_xticks(positions)
            ax.set_xticklabels(levels)
            ax.axhline(desired, color="grey", linestyle="--", linewidth=1, alpha=0.6)
            ax.set_ylabel(f"achieved at desired={desired}")
            ax.set_title(axis_name)
            ax.grid(True, alpha=0.3)

        # Hide unused panels
        for j in range(n_axes, len(axes_flat)):
            axes_flat[j].axis("off")

        fig.suptitle(
            f"Axis-coverage relationships — pooled train (n={len(agg)}), desired={desired}",
            y=1.00,
        )
        fig.tight_layout()
        out_path = out_dir / f"axis_corr_pooled_desired{int(desired * 1000):04d}_{sha}.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
