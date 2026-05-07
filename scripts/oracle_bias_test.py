"""Oracle bias test for BCF tau forest.

Confirms that within-leaf bias in the piecewise-constant tau forest is the
dominant source of posterior undercoverage. Uses ground truth from known DGPs
to compute per-leaf oracle bias, then applies constant and linear corrections.

Correction methods:
  - dtreeK-constant: Fit a depth-K decision tree on X predicting oracle bias
    (true_tau - tau_hat), then shift posterior draws by the per-leaf constant.
  - dtreeK-linear: Same grouping but fit per-leaf linear regression of bias
    on X, apply per-leaf linear correction to each draw.

If corrected coverage >> uncorrected, within-leaf bias is confirmed as
dominant and smooth tau leaves (ridgeBART-style) are the right fix.

Usage:
  python scripts/oracle_bias_test.py --n-visitors 250000
  python scripts/oracle_bias_test.py --n-visitors 250000 --n-configs 5 --scales 250000,500000
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from pytyche.bcf.diagnostics import (
    compute_coverage,
    compute_miscalibration_area,
    presort_samples,
)
from pytyche.v2.generate_core import compute_potential_outcomes, sample_features


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OracleTestConfig:
    config_id: int
    n_visitors: int
    seed: int
    # BCF hyperparameters
    num_trees_tau: int = 200
    alpha_tau: float = 0.95
    beta_tau: float = 2.0
    thin_factor: int = 2
    num_chains: int = 4
    num_burnin: int = 200
    num_mcmc: int = 200


# ---------------------------------------------------------------------------
# Data generation — reuses run_dgp_sweep infrastructure
# ---------------------------------------------------------------------------

def generate_data(
    n_visitors: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate features, treatment, outcome, and ground truth arrays.

    Returns (X, Z, Y_rev, pi, true_tau, features_df_encoded).
    """
    from run_dgp_sweep import build_generator_config, sample_config

    rng_cfg = np.random.default_rng(seed)
    sc = sample_config(0, rng_cfg)
    gen_config, _meta = build_generator_config(sc)
    rng = np.random.default_rng(seed + 1)

    features_df = sample_features(gen_config.feature_sampler, rng, n_visitors)
    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
    true_tau = rpv1 - rpv0

    # Encode features for BCF
    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(
        sorted(features_encoded.columns), axis=1,
    )
    X = features_encoded.values.astype(float)

    # 50/50 treatment assignment
    Z = rng.integers(0, 2, size=len(X)).astype(float)
    pi = np.full(len(X), 0.5)
    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)

    return X, Z, Y_rev, pi, true_tau, X  # X used as both BCF input and correction features


def fit_bcf(
    X: np.ndarray, Z: np.ndarray, Y_rev: np.ndarray, pi: np.ndarray,
    cfg: OracleTestConfig,
):
    """Fit BCF with channel sample retention. Returns JointGPUBCFResult."""
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf

    gpu_config = GPUBCFConfig(
        num_burnin=cfg.num_burnin,
        num_mcmc=cfg.num_mcmc,
        num_trees_mu=200,
        num_trees_tau=cfg.num_trees_tau,
        alpha_tau=cfg.alpha_tau,
        beta_tau=cfg.beta_tau,
        num_chains=cfg.num_chains,
        thin_factor=cfg.thin_factor,
        random_seed=cfg.seed,
        retain_channel_samples=True,
    )

    return fit_joint_hurdle_bcf(X, Z, Y_rev, pi, gpu_config)


# ---------------------------------------------------------------------------
# Oracle bias correction methods
# ---------------------------------------------------------------------------

def compute_uncorrected_metrics(
    rpv_samples: np.ndarray, true_tau: np.ndarray,
) -> dict:
    """Compute baseline coverage, RMSE, miscalibration for uncorrected posterior."""
    sorted_s = presort_samples(rpv_samples)
    cov = compute_coverage(rpv_samples, true_tau, sorted_samples=sorted_s)
    miscal = compute_miscalibration_area(rpv_samples, true_tau, sorted_samples=sorted_s)
    tau_hat = rpv_samples.mean(axis=1)
    rmse = float(np.sqrt(np.mean((tau_hat - true_tau) ** 2)))
    return {
        "method": "uncorrected",
        "groups": "-",
        **cov,
        "rmse": rmse,
        "miscal_area": miscal,
    }


def apply_dtree_constant_correction(
    rpv_samples: np.ndarray,
    true_tau: np.ndarray,
    X: np.ndarray,
    max_depth: int,
) -> dict:
    """Fit decision tree on oracle bias, apply per-leaf constant correction."""
    tau_hat = rpv_samples.mean(axis=1)
    oracle_bias = true_tau - tau_hat  # what we're missing

    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=50)
    tree.fit(X, oracle_bias)
    leaf_ids = tree.apply(X)
    unique_leaves = np.unique(leaf_ids)

    # Per-leaf mean bias correction
    corrected = rpv_samples.copy()
    for leaf in unique_leaves:
        mask = leaf_ids == leaf
        leaf_bias = oracle_bias[mask].mean()
        corrected[mask] += leaf_bias

    sorted_s = presort_samples(corrected)
    cov = compute_coverage(corrected, true_tau, sorted_samples=sorted_s)
    miscal = compute_miscalibration_area(corrected, true_tau, sorted_samples=sorted_s)
    corrected_hat = corrected.mean(axis=1)
    rmse = float(np.sqrt(np.mean((corrected_hat - true_tau) ** 2)))
    return {
        "method": f"dtree{max_depth}-constant",
        "groups": len(unique_leaves),
        **cov,
        "rmse": rmse,
        "miscal_area": miscal,
    }


def apply_dtree_linear_correction(
    rpv_samples: np.ndarray,
    true_tau: np.ndarray,
    X: np.ndarray,
    max_depth: int,
) -> dict:
    """Fit decision tree grouping + per-leaf linear regression of oracle bias on X."""
    tau_hat = rpv_samples.mean(axis=1)
    oracle_bias = true_tau - tau_hat

    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=50)
    tree.fit(X, oracle_bias)
    leaf_ids = tree.apply(X)
    unique_leaves = np.unique(leaf_ids)

    # Per-leaf linear correction: regress bias on X within each leaf
    corrected = rpv_samples.copy()
    for leaf in unique_leaves:
        mask = leaf_ids == leaf
        X_leaf = X[mask]
        bias_leaf = oracle_bias[mask]
        if X_leaf.shape[0] < X_leaf.shape[1] + 2:
            # Not enough samples for linear regression — fall back to constant
            corrected[mask] += bias_leaf.mean()
        else:
            lr = LinearRegression()
            lr.fit(X_leaf, bias_leaf)
            predicted_bias = lr.predict(X_leaf)
            corrected[mask] += predicted_bias[:, np.newaxis]

    sorted_s = presort_samples(corrected)
    cov = compute_coverage(corrected, true_tau, sorted_samples=sorted_s)
    miscal = compute_miscalibration_area(corrected, true_tau, sorted_samples=sorted_s)
    corrected_hat = corrected.mean(axis=1)
    rmse = float(np.sqrt(np.mean((corrected_hat - true_tau) ** 2)))
    return {
        "method": f"dtree{max_depth}-linear",
        "groups": len(unique_leaves),
        **cov,
        "rmse": rmse,
        "miscal_area": miscal,
    }


def apply_channel_recompose_correction(
    result,
    true_tau: np.ndarray,
    X: np.ndarray,
    max_depth: int,
) -> dict:
    """Fine-grained oracle bias correction using deeper tree (more leaves).

    Uses max_depth=6 (~64 leaves) with smaller min_samples_leaf to approximate
    per-tau-leaf correction without needing BCF tree traversal.
    """
    # Finer-grained RPV correction using a deeper tree (max_depth=6 → ~64 leaves).
    # Channel-level correction would need per-channel ground truth; this uses RPV directly.
    tau_hat = result.rpv_cate_samples.mean(axis=1)
    oracle_bias = true_tau - tau_hat

    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=20)
    tree.fit(X, oracle_bias)
    leaf_ids = tree.apply(X)
    unique_leaves = np.unique(leaf_ids)

    corrected = result.rpv_cate_samples.copy()
    for leaf in unique_leaves:
        mask = leaf_ids == leaf
        corrected[mask] += oracle_bias[mask].mean()

    sorted_s = presort_samples(corrected)
    cov = compute_coverage(corrected, true_tau, sorted_samples=sorted_s)
    miscal = compute_miscalibration_area(corrected, true_tau, sorted_samples=sorted_s)
    corrected_hat = corrected.mean(axis=1)
    rmse = float(np.sqrt(np.mean((corrected_hat - true_tau) ** 2)))
    return {
        "method": f"dtree{max_depth}-fine",
        "groups": len(unique_leaves),
        **cov,
        "rmse": rmse,
        "miscal_area": miscal,
    }


# ---------------------------------------------------------------------------
# Quintile breakdown
# ---------------------------------------------------------------------------

def compute_quintile_coverage(
    rpv_samples: np.ndarray, true_tau: np.ndarray,
) -> list[dict]:
    """Per-quintile coverage at 90% level, grouped by posterior mean magnitude."""
    tau_hat = rpv_samples.mean(axis=1)
    n = len(tau_hat)
    ranks = np.argsort(np.argsort(tau_hat))
    q_ids = np.minimum(ranks * 5 // n, 4)

    sorted_s = presort_samples(rpv_samples)
    rows = []
    for q in range(5):
        mask = q_ids == q
        if mask.sum() == 0:
            continue
        cov = compute_coverage(
            rpv_samples[mask], true_tau[mask],
            sorted_samples=sorted_s[mask],
            levels=(0.90,),
        )
        rows.append({
            "quintile": q + 1,
            "n": int(mask.sum()),
            "true_mean": float(true_tau[mask].mean()),
            "est_mean": float(tau_hat[mask].mean()),
            "cov90": cov["coverage_90"],
        })
    return rows


# ---------------------------------------------------------------------------
# Run one config
# ---------------------------------------------------------------------------

def run_one(cfg: OracleTestConfig) -> tuple[list[dict], list[dict]]:
    """Run oracle bias test for one DGP config. Returns (method_rows, quintile_rows)."""
    print(f"\n{'='*60}")
    print(f"Config {cfg.config_id}: n={cfg.n_visitors:,d}, seed={cfg.seed}")
    print(f"{'='*60}")

    t0 = time.perf_counter()
    X, Z, Y_rev, pi, true_tau, X_corr = generate_data(cfg.n_visitors, cfg.seed)
    t_data = time.perf_counter() - t0
    print(f"  data gen: {t_data:.1f}s, n={cfg.n_visitors:,d}")

    t0 = time.perf_counter()
    result = fit_bcf(X, Z, Y_rev, pi, cfg)
    t_fit = time.perf_counter() - t0
    print(f"  BCF fit: {t_fit:.1f}s")
    print(f"  channel retention: {'OK' if result.p0_samples is not None else 'MISSING'}")

    rpv_samples = result.rpv_cate_samples

    # Run all correction methods
    methods = []
    methods.append(compute_uncorrected_metrics(rpv_samples, true_tau))
    for depth in (3, 4):
        methods.append(apply_dtree_constant_correction(rpv_samples, true_tau, X_corr, depth))
    methods.append(apply_dtree_linear_correction(rpv_samples, true_tau, X_corr, max_depth=4))
    methods.append(apply_channel_recompose_correction(result, true_tau, X_corr, max_depth=6))

    # Compute deltas vs uncorrected
    base = methods[0]
    for m in methods:
        m["config_id"] = cfg.config_id
        m["n_visitors"] = cfg.n_visitors
        m["seed"] = cfg.seed
        m["fit_time"] = round(t_fit, 1)
        if m["method"] != "uncorrected":
            m["delta_cov90"] = round(m["coverage_90"] - base["coverage_90"], 4)
            m["delta_rmse"] = round(m["rmse"] - base["rmse"], 4)
        else:
            m["delta_cov90"] = "-"
            m["delta_rmse"] = "-"

    # Print table
    print(f"\n  {'Method':<20s} {'Groups':>6s} {'Cov90':>7s} {'RMSE':>8s} "
          f"{'MiscalA':>8s} {'Δcov90':>7s} {'Δrmse':>8s}")
    print(f"  {'-'*20} {'-'*6} {'-'*7} {'-'*8} {'-'*8} {'-'*7} {'-'*8}")
    for m in methods:
        dcov = m["delta_cov90"] if m["delta_cov90"] == "-" else f"{m['delta_cov90']:+.4f}"
        drmse = m["delta_rmse"] if m["delta_rmse"] == "-" else f"{m['delta_rmse']:+.4f}"
        print(f"  {m['method']:<20s} {str(m['groups']):>6s} {m['coverage_90']:>7.4f} "
              f"{m['rmse']:>8.4f} {m['miscal_area']:>8.4f} {dcov:>7s} {drmse:>8s}")

    # Quintile breakdown (uncorrected)
    q_uncorrected = compute_quintile_coverage(rpv_samples, true_tau)

    print(f"\n  Quintile breakdown (uncorrected):")
    print(f"  {'Q':>3s} {'N':>7s} {'TrueMean':>10s} {'EstMean':>10s} {'Cov90':>7s}")
    for q in q_uncorrected:
        print(f"  {q['quintile']:>3d} {q['n']:>7d} {q['true_mean']:>10.4f} "
              f"{q['est_mean']:>10.4f} {q['cov90']:>7.4f}")

    # Tag quintile rows
    q_rows = []
    for q in q_uncorrected:
        q["config_id"] = cfg.config_id
        q["n_visitors"] = cfg.n_visitors
        q["method"] = "uncorrected"
        q_rows.append(q)

    return methods, q_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Oracle bias test for BCF tau forest")
    parser.add_argument("--n-visitors", type=int, default=250_000,
                        help="Visitors per fit (default 250k)")
    parser.add_argument("--scales", type=str, default=None,
                        help="Comma-separated visitor counts, e.g. 250000,500000")
    parser.add_argument("--n-configs", type=int, default=5,
                        help="Number of random DGP configs per scale")
    parser.add_argument("--seed-base", type=int, default=42_000,
                        help="Base seed for DGP sampling")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory for CSV output (default: runs/oracle_bias_<timestamp>)")
    args = parser.parse_args()

    if args.scales:
        scales = [int(s.strip()) for s in args.scales.split(",")]
    else:
        scales = [args.n_visitors]

    # Output directory
    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_dir = Path(f"runs/oracle_bias_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_methods = []
    all_quintiles = []
    config_id = 0

    for n_visitors in scales:
        print(f"\n{'#'*60}")
        print(f"# Scale: {n_visitors:,d} visitors")
        print(f"{'#'*60}")

        for _ in range(args.n_configs):
            seed = args.seed_base + config_id * 1000
            cfg = OracleTestConfig(
                config_id=config_id,
                n_visitors=n_visitors,
                seed=seed,
            )
            methods, q_rows = run_one(cfg)
            all_methods.extend(methods)
            all_quintiles.extend(q_rows)
            config_id += 1

    # Write CSVs
    if all_methods:
        methods_path = out_dir / "oracle_bias_methods.csv"
        fieldnames = list(all_methods[0].keys())
        with open(methods_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_methods)
        print(f"\nMethods CSV: {methods_path}")

    if all_quintiles:
        q_path = out_dir / "oracle_bias_quintiles.csv"
        fieldnames = list(all_quintiles[0].keys())
        with open(q_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_quintiles)
        print(f"Quintiles CSV: {q_path}")

    # Summary across all configs
    print(f"\n{'='*60}")
    print("AGGREGATE SUMMARY")
    print(f"{'='*60}")

    method_names = sorted(set(m["method"] for m in all_methods))
    print(f"\n  {'Method':<20s} {'MeanCov90':>9s} {'MeanRMSE':>9s} {'MeanMiscal':>10s}")
    print(f"  {'-'*20} {'-'*9} {'-'*9} {'-'*10}")
    for name in method_names:
        rows = [m for m in all_methods if m["method"] == name]
        mean_cov = np.mean([r["coverage_90"] for r in rows])
        mean_rmse = np.mean([r["rmse"] for r in rows])
        mean_miscal = np.mean([r["miscal_area"] for r in rows])
        print(f"  {name:<20s} {mean_cov:>9.4f} {mean_rmse:>9.4f} {mean_miscal:>10.4f}")

    print(f"\nOutput: {out_dir}")


if __name__ == "__main__":
    main()
