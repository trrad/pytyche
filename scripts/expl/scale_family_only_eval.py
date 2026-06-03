"""Cell 2: pure scale-family (single-c) correction across whole coverage range.

Capacity-axis test isolating "low-cap parametric on simulated DGPs" vs the
existing "high-cap isotonic on simulated DGPs". Both use the same train
data and same kernel-weighted scale-aware fit; this script swaps the
deployment logic from layered (isotonic below ceiling + scale-family above)
to pure scale-family (c-inverted at every desired level).

Comparison target: kernel-weighted layered result on the same test sweeps.
Metric: per-config |achieved - desired| across the 3-template held-out + the
within-family test sweep.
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
import scipy.stats  # noqa: E402

from scale_kernel_layered import fit_layered_at_scale  # noqa: E402

TRAIN_DIRS = [
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_095501"),
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_153508"),
]
WITHIN_FAMILY_TEST = Path(
    "/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_150251"
)
TEMPLATE_TEST = Path(
    "/var/home/tim/projects/pytyche/runs/template_test_5417781"
)
DESIRED_PANELS = [0.5, 0.8, 0.9, 0.95, 0.99]


def _invert_scale_family(c: float, desired_actual: float) -> float:
    """Find nominal n* such that scale-family predicts actual=desired_actual.

    Model: actual(p) = 2·Φ(c·Φ⁻¹((1+p)/2)) − 1
    Invert: n* = 2·Φ(Φ⁻¹((1+desired)/2) / c) − 1
    """
    z_desired = scipy.stats.norm.ppf((1.0 + desired_actual) / 2.0)
    z_nominal = z_desired / c
    n_star = 2.0 * scipy.stats.norm.cdf(z_nominal) - 1.0
    return float(np.clip(n_star, 0.01, 0.999))


def _apply_scale_family_only(
    samples: np.ndarray, c: float, desired_levels: tuple[float, ...],
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Compute calibrated (lower, upper) per desired level using pure scale-family."""
    samples_jax = jnp.asarray(samples)
    tails = []
    for d in desired_levels:
        n_star = _invert_scale_family(c, d)
        tails.append((1.0 - n_star) / 2.0)
    tails_arr = jnp.asarray(tails)
    qs = jnp.concatenate([tails_arr, 1.0 - tails_arr])
    endpoints = np.asarray(jnp.quantile(samples_jax, qs, axis=1))
    out = {}
    n = len(desired_levels)
    for i, d in enumerate(desired_levels):
        out[d] = (endpoints[i], endpoints[i + n])
    return out


def _evaluate_test_dir(
    train: pd.DataFrame, test_dir: Path, test_agg: pd.DataFrame,
    cfg_name_fn,
) -> list[dict]:
    """Evaluate scale-family-only and layered side-by-side on a test dir."""
    per_row = []
    for _, cfg_row in test_agg.iterrows():
        cfg_name = cfg_name_fn(cfg_row)
        cfg_dir = test_dir / cfg_name
        samp_path = cfg_dir / "rpv_cate_samples.npy"
        truth_path = cfg_dir / "true_cate.npy"
        if not samp_path.exists():
            continue
        samples = np.load(samp_path)
        truth = np.load(truth_path)
        scale = float(cfg_row["n_visitors"])

        # Refit kernel-weighted at this config's scale
        correction = fit_layered_at_scale(train, scale)
        c_kernel = correction.scale_family.c

        # Cell 2: pure scale-family across whole curve
        sf_intervals = _apply_scale_family_only(samples, c_kernel, tuple(DESIRED_PANELS))

        # Naive baseline
        samples_jax = jnp.asarray(samples)
        naive_tails = jnp.asarray([(1.0 - d) / 2.0 for d in DESIRED_PANELS])
        naive_qs = jnp.concatenate([naive_tails, 1.0 - naive_tails])
        naive_endpoints = np.asarray(jnp.quantile(samples_jax, naive_qs, axis=1))

        for i, desired in enumerate(DESIRED_PANELS):
            lo_sf, hi_sf = sf_intervals[desired]
            ach_sf = float(((truth >= lo_sf) & (truth <= hi_sf)).mean())
            n_d = len(DESIRED_PANELS)
            ach_naive = float(((truth >= naive_endpoints[i]) & (truth <= naive_endpoints[i + n_d])).mean())
            per_row.append({
                "config_id": cfg_name,
                "scale": scale,
                "n_clusters": int(cfg_row.get("n_clusters", -1)),
                "template": cfg_row.get("template", "v2"),
                "desired": desired,
                "scale_family_only_achieved": ach_sf,
                "naive_achieved": ach_naive,
                "c_kernel": float(c_kernel),
            })
    return per_row


def main() -> None:
    frames = [pd.read_csv(d / "aggregate.csv") for d in TRAIN_DIRS]
    train = pd.concat(frames, ignore_index=True)
    print(f"train: {len(train)} fits")

    # Within-family test
    wf_agg = pd.read_csv(WITHIN_FAMILY_TEST / "aggregate.csv")
    wf_cfg_name = lambda row: f"config_{int(row['config_id']):04d}"
    print(f"within-family test: {len(wf_agg)} configs")
    wf_rows = _evaluate_test_dir(train, WITHIN_FAMILY_TEST, wf_agg, wf_cfg_name)

    # 3-template test
    tt_agg = pd.read_csv(TEMPLATE_TEST / "aggregate.csv")
    tt_cfg_name = lambda row: row["config_id"]
    print(f"3-template test: {len(tt_agg)} configs")
    tt_rows = _evaluate_test_dir(train, TEMPLATE_TEST, tt_agg, tt_cfg_name)

    df_wf = pd.DataFrame(wf_rows)
    df_wf["test_set"] = "within-family"
    df_tt = pd.DataFrame(tt_rows)
    df_tt["test_set"] = "3-template"
    df = pd.concat([df_wf, df_tt], ignore_index=True)

    print()
    print("=" * 80)
    print("Median achieved coverage — scale-family-only (cell 2)")
    print("=" * 80)
    print(f"{'test_set':>15} {'desired':>8} {'scale_family':>12} {'naive':>8} "
          f"{'|sf-d|':>8} {'|naive-d|':>10}")
    print("-" * 70)
    for test_set in ["within-family", "3-template"]:
        sub = df[df.test_set == test_set]
        for desired in DESIRED_PANELS:
            ssub = sub[sub.desired == desired]
            if ssub.empty:
                continue
            sf_med = ssub.scale_family_only_achieved.median()
            naive_med = ssub.naive_achieved.median()
            print(f"{test_set:>15} {desired:>8.3f} {sf_med:>12.4f} {naive_med:>8.4f} "
                  f"{abs(sf_med - desired):>8.4f} {abs(naive_med - desired):>10.4f}")

    # Compare to known kernel-weighted layered result on within-family test
    # (from session memory: 0.4973, 0.7764, 0.8866, 0.9190, 0.9514)
    kernel_layered_ref = {0.5: 0.4973, 0.8: 0.7764, 0.9: 0.8866, 0.95: 0.9190, 0.99: 0.9514}
    print()
    print("Comparison on within-family test — scale-family-only (cell 2) vs kernel-weighted layered")
    print(f"{'desired':>8} {'sf_only':>10} {'sf|diff|':>10} {'layered_ref':>11} {'layered|diff|':>13}")
    print("-" * 55)
    sub = df[df.test_set == "within-family"]
    for desired in DESIRED_PANELS:
        ssub = sub[sub.desired == desired]
        if ssub.empty:
            continue
        sf_med = ssub.scale_family_only_achieved.median()
        layered_med = kernel_layered_ref[desired]
        print(f"{desired:>8.3f} {sf_med:>10.4f} {abs(sf_med - desired):>10.4f} "
              f"{layered_med:>11.4f} {abs(layered_med - desired):>13.4f}")

    # Per-config spread comparison: scale-family only
    print()
    print("Per-config |achieved - desired| spread (5/50/95 percentiles)")
    print(f"{'test_set':>15} {'desired':>8} {'p5':>8} {'p50':>8} {'p95':>8} {'spread (p95-p5)':>16}")
    print("-" * 65)
    for test_set in ["within-family", "3-template"]:
        sub = df[df.test_set == test_set]
        for desired in DESIRED_PANELS:
            ssub = sub[sub.desired == desired]
            if ssub.empty:
                continue
            diffs = (ssub.scale_family_only_achieved - desired).abs().to_numpy()
            p5, p50, p95 = np.percentile(diffs, [5, 50, 95])
            print(f"{test_set:>15} {desired:>8.3f} {p5:>8.4f} {p50:>8.4f} "
                  f"{p95:>8.4f} {p95 - p5:>16.4f}")

    # Plot: side-by-side per-config achieved coverage for sf-only vs layered
    sha = subprocess.run(
        ["git", "-C", "/var/home/tim/projects/pytyche", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    out_dir = Path("/var/home/tim/projects/pytyche/docs/scratch")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, len(DESIRED_PANELS), figsize=(4 * len(DESIRED_PANELS), 8))
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(vmin=2, vmax=8)
    for row_idx, test_set in enumerate(["within-family", "3-template"]):
        sub = df[df.test_set == test_set]
        for col_idx, desired in enumerate(DESIRED_PANELS):
            ax = axes[row_idx, col_idx]
            ssub = sub[sub.desired == desired]
            if ssub.empty:
                ax.set_visible(False)
                continue
            xs = np.arange(len(ssub))
            if test_set == "within-family":
                ax.scatter(xs, ssub.scale_family_only_achieved,
                           c=ssub.n_clusters, cmap=cmap, norm=norm,
                           s=80, edgecolor="black", linewidth=0.4,
                           label="sf-only")
            else:
                # color by template for the 3-template panel
                tcolors = {"clustered_realistic": "tab:blue",
                           "monotone_gradient": "tab:orange",
                           "sparse_benefit": "tab:green"}
                colors = [tcolors.get(t, "tab:gray") for t in ssub.template]
                ax.scatter(xs, ssub.scale_family_only_achieved,
                           c=colors, s=80, edgecolor="black", linewidth=0.4)
            ax.axhline(desired, color="tab:red", linestyle="--", alpha=0.7)
            ax.set_xlabel("config")
            ax.set_ylabel("achieved")
            ax.set_title(f"{test_set} d={desired}")
            ax.grid(True, alpha=0.3)
    fig.suptitle(
        f"Cell 2: scale-family-only across whole curve — single c per config from kernel-weighted fit",
        y=1.00,
    )
    fig.tight_layout()
    out_path = out_dir / f"scale_family_only_eval_{sha}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
