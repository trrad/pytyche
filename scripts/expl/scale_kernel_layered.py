"""Scale-aware layered correction via kernel-weighted refits.

For each test config at scale S, fit a fresh ``LayeredCalibrationCorrection``
on the train data with rows weighted by a Gaussian kernel on log(scale)
centered at log(S). The existing ``apply_layered_calibration`` runs unchanged
— all the R(p) + scale-family + invert + ceiling machinery comes from the
library. The only new code is the kernel-weighted fitter.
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
import scipy.optimize  # noqa: E402
import scipy.stats  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

from pytyche.calibrate._coverage_levels import COVERAGE_LEVELS, level_suffix  # noqa: E402
from pytyche.calibrate.layered import (  # noqa: E402
    CoverageCorrection,
    LayeredCalibrationCorrection,
    ScaleFamilyCorrection,
    apply_layered_calibration,
)

TRAIN_DIRS = [
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_095501"),
    Path("/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_153508"),
]
TEST_SWEEP = Path(
    "/var/home/tim/projects/pytyche/runs/cal_sweep_v2_20260528_150251"
)
DESIRED_PANELS = [0.5, 0.8, 0.9, 0.95, 0.99]
DEFAULT_BANDWIDTH_LOG = 0.5  # Gaussian SD on log(scale)


def _level_col(level: float) -> str:
    return f"metrics.coverage_{level_suffix(level)}"


def _extract_pairs(
    train_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack (nominal, actual, log_scale) triples from the train aggregate."""
    nominals: list[float] = []
    actuals: list[float] = []
    log_scales: list[float] = []
    log_s_per_row = np.log(train_df["n_visitors"].to_numpy(dtype=np.float64))
    for lvl in COVERAGE_LEVELS:
        col = _level_col(lvl)
        if col not in train_df.columns:
            continue
        vals = train_df[col].to_numpy(dtype=np.float64)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                nominals.append(lvl)
                actuals.append(float(v))
                log_scales.append(float(log_s_per_row[i]))
    return (
        np.asarray(nominals, dtype=np.float64),
        np.asarray(actuals, dtype=np.float64),
        np.asarray(log_scales, dtype=np.float64),
    )


def _kernel_weights(log_scale_pairs: np.ndarray, target_log_scale: float, bandwidth: float) -> np.ndarray:
    z = (log_scale_pairs - target_log_scale) / bandwidth
    return np.exp(-0.5 * z * z)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    vs = values[order]
    ws = weights[order]
    cum = np.cumsum(ws)
    half = cum[-1] / 2
    idx = int(np.searchsorted(cum, half))
    return float(vs[idx])


def fit_layered_at_scale(
    train_df: pd.DataFrame, target_scale: float, *, bandwidth: float = DEFAULT_BANDWIDTH_LOG,
) -> LayeredCalibrationCorrection:
    """Kernel-weighted refit at a specific target scale."""
    nom_pairs, act_pairs, ls_pairs = _extract_pairs(train_df)
    weights = _kernel_weights(ls_pairs, np.log(target_scale), bandwidth)

    # R(p) isotonic with sklearn sample_weight.
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    iso.fit(nom_pairs, act_pairs, sample_weight=weights)
    cov = CoverageCorrection(
        x_thresholds=tuple(float(v) for v in iso.X_thresholds_),
        y_values=tuple(float(v) for v in iso.y_thresholds_),
    )

    # Scale-family c: weighted RSS minimization, same model as the library fitter.
    def _model_actual(c: float, p: np.ndarray) -> np.ndarray:
        return 2.0 * scipy.stats.norm.cdf(c * scipy.stats.norm.ppf((1.0 + p) / 2.0)) - 1.0

    def _objective(c: float) -> float:
        residuals = act_pairs - _model_actual(c, nom_pairs)
        return float(np.sum(weights * residuals * residuals))

    opt = scipy.optimize.minimize_scalar(_objective, bounds=(0.05, 5.0), method="bounded")
    c_fit = float(opt.x)  # type: ignore[attr-defined]

    # max_recorded_actual: weighted median at the ceiling level.
    ceiling_level = max(COVERAGE_LEVELS)
    ceiling_mask = nom_pairs == ceiling_level
    max_recorded_actual = _weighted_median(
        act_pairs[ceiling_mask], weights[ceiling_mask],
    )

    sf = ScaleFamilyCorrection(
        c=c_fit,
        max_recorded_nominal=float(ceiling_level),
        max_recorded_actual=max_recorded_actual,
        fit_method="gaussian_scale_lsq_weighted",
        n_points_fit=int(nom_pairs.size),
    )
    return LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=cov,
        scale_family=sf,
    )


def main() -> None:
    frames = [pd.read_csv(d / "aggregate.csv") for d in TRAIN_DIRS]
    train = pd.concat(frames, ignore_index=True)
    test_agg = pd.read_csv(TEST_SWEEP / "aggregate.csv")
    print(f"train={len(train)}, test={len(test_agg)}")

    sha = subprocess.run(
        ["git", "-C", "/var/home/tim/projects/pytyche", "rev-parse", "--short=7", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    out_dir = Path("/var/home/tim/projects/pytyche/docs/scratch")
    out_dir.mkdir(parents=True, exist_ok=True)

    print()
    print(f"{'config':>10} {'scale':>8} {'clust':>5} "
          f"{'desired':>8} {'cal_ach':>8} {'naive':>7}")
    print("-" * 56)

    per_row: list[dict] = []
    for cfg_id in sorted(test_agg["config_id"].unique()):
        cfg_dir = TEST_SWEEP / f"config_{int(cfg_id):04d}"
        samp_path = cfg_dir / "rpv_cate_samples.npy"
        truth_path = cfg_dir / "true_cate.npy"
        if not samp_path.exists():
            continue  # OOM-failed config
        samples = np.load(samp_path)
        truth = np.load(truth_path)
        cfg_row = test_agg[test_agg["config_id"] == cfg_id].iloc[0]
        scale = float(cfg_row["n_visitors"])
        clust = int(cfg_row["n_clusters"])

        correction = fit_layered_at_scale(train, scale)

        samples_jax = jnp.asarray(samples)
        result = SimpleNamespace(rpv_cate_samples=samples_jax)
        for desired in DESIRED_PANELS:
            ci = apply_layered_calibration(result, correction, desired)
            lo = np.asarray(ci.lower)
            hi = np.asarray(ci.upper)
            cal_achieved = float(((truth >= lo) & (truth <= hi)).mean())
            # Naive baseline
            naive_tail = (1.0 - desired) / 2.0
            base = np.quantile(samples, [naive_tail, 1.0 - naive_tail], axis=1)
            naive_achieved = float(((truth >= base[0]) & (truth <= base[1])).mean())
            print(f"{int(cfg_id):>10d} {scale:>8.0f} {clust:>5d} "
                  f"{desired:>8.3f} {cal_achieved:>8.4f} {naive_achieved:>7.4f}")
            per_row.append({
                "config_id": int(cfg_id),
                "scale": scale,
                "n_clusters": clust,
                "desired": desired,
                "calibrated_achieved": cal_achieved,
                "naive_achieved": naive_achieved,
                "method": ci.method,
            })

    df = pd.DataFrame(per_row)

    print()
    print("Median achieved coverage by desired level:")
    print(f"{'desired':>8} {'kernel':>8} {'naive':>7} {'pooled_ref':>11}")
    pooled_ref = {0.5: 0.4567, 0.8: 0.7381, 0.9: 0.8652, 0.95: 0.9245, 0.99: 0.9514}
    for desired in DESIRED_PANELS:
        sub = df[df.desired == desired]
        if sub.empty:
            continue
        print(f"{desired:>8.3f} {sub.calibrated_achieved.median():>8.4f} "
              f"{sub.naive_achieved.median():>7.4f} {pooled_ref[desired]:>11.4f}")

    # Per-config plot, colored by n_clusters.
    fig, axes = plt.subplots(1, len(DESIRED_PANELS), figsize=(4 * len(DESIRED_PANELS), 4.5))
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(vmin=2, vmax=8)
    sc = None
    for ax, desired in zip(axes, DESIRED_PANELS):
        sub = df[df.desired == desired]
        sc = ax.scatter(sub.scale, sub.calibrated_achieved, c=sub.n_clusters,
                        cmap=cmap, norm=norm, s=80, edgecolor="black", linewidth=0.4,
                        label="kernel-weighted layered")
        ax.scatter(sub.scale, sub.naive_achieved, c=sub.n_clusters,
                   cmap=cmap, norm=norm, s=50, marker="x", label="baseline (naive)")
        ax.axhline(desired, color="tab:red", linestyle="--", alpha=0.7)
        ax.set_xscale("log")
        ax.set_xlabel("scale (n_visitors)")
        ax.set_ylabel("achieved coverage")
        ax.set_title(f"desired={desired}")
        ax.grid(True, alpha=0.3)
        if desired == DESIRED_PANELS[0]:
            ax.legend(loc="lower left", fontsize=8)
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.02, label="n_clusters")
        cbar.set_ticks([2, 3, 4, 5, 6, 8])
    fig.suptitle(
        f"Scale-kernel layered correction (bandwidth=log {DEFAULT_BANDWIDTH_LOG}) — test (n={df.config_id.nunique()})",
        y=1.02,
    )
    out_path = out_dir / f"scale_kernel_eval_{sha}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
