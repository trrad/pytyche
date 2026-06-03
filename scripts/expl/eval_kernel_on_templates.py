"""Evaluate the scale-kernel layered correction on the 3-template test sweep.

For each test fit (template × seed): fit a fresh LayeredCalibrationCorrection
on the v2 train data weighted by Gaussian kernel on log(scale) centered at
the test config's scale (here fixed at 250k). Apply via library, record
achieved coverage per desired level.

Output: per-template median achieved + per-config scatter colored by template.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pytyche.calibrate.layered import apply_layered_calibration  # noqa: E402

from scale_kernel_layered import fit_layered_at_scale  # noqa: E402

TRAIN_DIRS = [
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_095501"),
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_153508"),
]
TEMPLATE_TEST = Path(
    "/var/home/tim/projects/pytyche/runs/template_test_5417781"
)
DESIRED_PANELS = [0.5, 0.8, 0.9, 0.95, 0.99]
TEMPLATE_COLORS = {
    "clustered_realistic": "tab:blue",
    "monotone_gradient": "tab:orange",
    "sparse_benefit": "tab:green",
}


def main() -> None:
    frames = [pd.read_csv(d / "aggregate.csv") for d in TRAIN_DIRS]
    train = pd.concat(frames, ignore_index=True)
    print(f"train={len(train)}")

    template_agg = pd.read_csv(TEMPLATE_TEST / "aggregate.csv")
    print(f"template_test={len(template_agg)} fits across "
          f"{template_agg['template'].nunique()} templates")
    print()

    sha = subprocess.run(
        ["git", "-C", "/var/home/tim/projects/pytyche", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    out_dir = Path("/var/home/tim/projects/pytyche/docs/scratch")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'config':>30} {'template':>20} {'desired':>8} "
          f"{'cal_ach':>8} {'naive':>7}")
    print("-" * 84)

    per_row: list[dict] = []
    for _, cfg_row in template_agg.iterrows():
        cfg_name = cfg_row["config_id"]
        cfg_dir = TEMPLATE_TEST / cfg_name
        samp_path = cfg_dir / "rpv_cate_samples.npy"
        truth_path = cfg_dir / "true_cate.npy"
        if not samp_path.exists():
            continue
        samples = np.load(samp_path)
        truth = np.load(truth_path)
        scale = float(cfg_row["n_visitors"])
        template = cfg_row["template"]

        correction = fit_layered_at_scale(train, scale)

        samples_jax = jnp.asarray(samples)
        result = SimpleNamespace(rpv_cate_samples=samples_jax)
        for desired in DESIRED_PANELS:
            ci = apply_layered_calibration(result, correction, desired)
            lo = np.asarray(ci.lower)
            hi = np.asarray(ci.upper)
            cal_achieved = float(((truth >= lo) & (truth <= hi)).mean())
            naive_tail = (1.0 - desired) / 2.0
            base = np.quantile(samples, [naive_tail, 1.0 - naive_tail], axis=1)
            naive_achieved = float(((truth >= base[0]) & (truth <= base[1])).mean())
            print(f"{cfg_name:>30s} {template:>20s} {desired:>8.3f} "
                  f"{cal_achieved:>8.4f} {naive_achieved:>7.4f}")
            per_row.append({
                "config_id": cfg_name,
                "template": template,
                "desired": desired,
                "calibrated_achieved": cal_achieved,
                "naive_achieved": naive_achieved,
            })

    df = pd.DataFrame(per_row)

    # Median per (template, desired)
    print()
    print("Median achieved per (template, desired):")
    print(f"{'template':>22} | "
          + " | ".join(f"{d:>8.3f}" for d in DESIRED_PANELS))
    print("-" * (24 + 11 * len(DESIRED_PANELS)))
    for template in sorted(df.template.unique()):
        meds_cal = [
            df[(df.template == template) & (df.desired == d)].calibrated_achieved.median()
            for d in DESIRED_PANELS
        ]
        meds_nai = [
            df[(df.template == template) & (df.desired == d)].naive_achieved.median()
            for d in DESIRED_PANELS
        ]
        print(f"  {template:>20s} | "
              + " | ".join(f"{m:>8.4f}" for m in meds_cal)
              + " (calibrated)")
        print(f"  {' ' * 20} | "
              + " | ".join(f"{m:>8.4f}" for m in meds_nai)
              + " (naive)")

    # Aggregated v2-test result for comparison (median across the prior
    # in-distribution test).
    print()
    print("Reference — v2-test median (in-distribution, kernel correction):")
    v2_ref = {0.5: 0.4973, 0.8: 0.7764, 0.9: 0.8866, 0.95: 0.9190, 0.99: 0.9514}
    print(f"  {'v2-test':>20s} | "
          + " | ".join(f"{v2_ref[d]:>8.4f}" for d in DESIRED_PANELS))

    # Plot: per-template scatter colored, target line.
    fig, axes = plt.subplots(1, len(DESIRED_PANELS), figsize=(4 * len(DESIRED_PANELS), 4.5))
    for ax, desired in zip(axes, DESIRED_PANELS):
        sub = df[df.desired == desired]
        for template in sorted(sub.template.unique()):
            tsub = sub[sub.template == template]
            color = TEMPLATE_COLORS.get(template, "tab:gray")
            ax.scatter(
                np.arange(len(tsub)), tsub.calibrated_achieved.to_numpy(),
                color=color, s=80, edgecolor="black", linewidth=0.4,
                label=template if desired == DESIRED_PANELS[0] else None,
            )
            ax.scatter(
                np.arange(len(tsub)), tsub.naive_achieved.to_numpy(),
                color=color, s=50, marker="x", alpha=0.6,
            )
        ax.axhline(desired, color="tab:red", linestyle="--", alpha=0.7)
        # v2-test reference line
        ax.axhline(v2_ref[desired], color="grey", linestyle=":", linewidth=1.2, alpha=0.7)
        ax.set_xlabel("seed index")
        ax.set_ylabel("achieved coverage")
        ax.set_title(f"desired={desired}")
        ax.grid(True, alpha=0.3)
        if desired == DESIRED_PANELS[0]:
            ax.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        f"Scale-kernel layered correction — 3-template test (n={len(df.config_id.unique())}), "
        f"trained on v2 only",
        y=1.02,
    )
    out_path = out_dir / f"template_test_eval_{sha}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
