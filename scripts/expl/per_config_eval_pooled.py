"""Per-config evaluation of the pooled correction, sliced by scale + n_clusters.

The summary.csv reports per-(config, desired) achieved coverage. Join with
the test sweep's aggregate.csv to attach scale + n_clusters per config,
then scatter achieved vs scale at each desired level — to see whether the
pooled correction over/under-shoots systematically along the dominant
axis from analysis (b).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEST_SWEEP = Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_150251")
EVAL_DIR = Path("/var/home/tim/projects/pytyche/runs/pooled_train_v2/evaluation")
DESIRED_PANELS = [0.5, 0.8, 0.9, 0.95, 0.99]


def main() -> None:
    eval_df = pd.read_csv(EVAL_DIR / "summary.csv")
    test_agg = pd.read_csv(TEST_SWEEP / "aggregate.csv")
    test_agg["config_id_str"] = test_agg["config_id"].apply(lambda i: f"config_{i:04d}")
    merged = eval_df.merge(
        test_agg[["config_id_str", "n_visitors", "n_clusters", "baseline_rate",
                  "hte_scale", "effect_scale"]],
        left_on="config_id", right_on="config_id_str",
    )
    print(f"merged {len(merged)} rows ({merged.config_id.nunique()} unique configs)")
    print(f"scale range: {merged.n_visitors.min():,} – {merged.n_visitors.max():,}")
    print(f"clusters: {sorted(merged.n_clusters.unique())}")

    sha = subprocess.run(
        ["git", "-C", "/var/home/tim/projects/pytyche", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    out_dir = Path("/var/home/tim/projects/pytyche/docs/scratch")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(DESIRED_PANELS), figsize=(4 * len(DESIRED_PANELS), 4.5))
    cmap = plt.get_cmap("viridis")

    for ax, desired in zip(axes, DESIRED_PANELS):
        sub = merged[merged.desired.round(3) == round(desired, 3)]
        if sub.empty:
            ax.set_title(f"desired={desired} (no data)")
            continue
        clusters = sub.n_clusters.to_numpy()
        norm = plt.Normalize(vmin=2, vmax=8)
        sc = ax.scatter(
            sub.n_visitors, sub.achieved,
            c=clusters, cmap=cmap, norm=norm, s=80, edgecolor="black", linewidth=0.4,
            label="calibrated",
        )
        ax.scatter(
            sub.n_visitors, sub.baseline_achieved,
            c=clusters, cmap=cmap, norm=norm, s=50, marker="x",
            label="baseline (uncorrected)",
        )
        ax.axhline(desired, color="tab:red", linestyle="--", linewidth=1.2, alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("n_visitors (scale)")
        ax.set_ylabel("achieved coverage")
        ax.set_title(f"desired={desired}")
        ax.grid(True, alpha=0.3)
        if desired == DESIRED_PANELS[0]:
            ax.legend(loc="lower left", fontsize=8)

    cbar = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.02, label="n_clusters")
    cbar.set_ticks([2, 3, 4, 5, 6, 8])

    fig.suptitle(
        f"Per-config calibrated coverage vs scale — pooled train v2 → test #1 (n={merged.config_id.nunique()})",
        y=1.02,
    )
    out_path = out_dir / f"per_config_eval_pooled_{sha}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
