"""Detailed homoscedastic vs heteroscedastic BCF comparison.

Generates 250k clustered_realistic data and fits both configs,
then computes detailed diagnostics for over-regularization analysis.
"""
from __future__ import annotations

import sys
import time

import jax
import numpy as np
from scipy.stats import spearmanr

# Reuse data generation from blocked_validation
sys.path.insert(0, ".")
from scripts.blocked_validation import generate_data


def compute_detailed_metrics(rpv_cate_samples: np.ndarray, true_tau: np.ndarray) -> dict:
    """Compute detailed CATE diagnostics from posterior samples."""
    n = len(true_tau)
    cate_hat = rpv_cate_samples.mean(axis=1)

    # --- CATE quantiles ---
    pcts = [5, 25, 50, 75, 95]
    true_qs = np.percentile(true_tau, pcts)
    hat_qs = np.percentile(cate_hat, pcts)

    # --- Overall RMSE and rank corr ---
    rmse_all = float(np.sqrt(np.mean((cate_hat - true_tau) ** 2)))
    rank_all = float(spearmanr(cate_hat, true_tau).statistic)

    # --- Decile analysis ---
    abs_tau = np.abs(true_tau)
    decile_edges = np.percentile(abs_tau, np.arange(0, 110, 10))
    decile_edges[-1] += 1e-6  # include max
    decile_labels = [f"D{i}" for i in range(1, 11)]
    decile_rmse = []
    decile_rank = []
    decile_n = []
    for i in range(10):
        mask = (abs_tau >= decile_edges[i]) & (abs_tau < decile_edges[i + 1])
        if mask.sum() < 10:
            decile_rmse.append(float("nan"))
            decile_rank.append(float("nan"))
            decile_n.append(int(mask.sum()))
            continue
        decile_rmse.append(float(np.sqrt(np.mean((cate_hat[mask] - true_tau[mask]) ** 2))))
        decile_rank.append(float(spearmanr(cate_hat[mask], true_tau[mask]).statistic))
        decile_n.append(int(mask.sum()))

    # --- Posterior interval coverage and width ---
    q05 = np.quantile(rpv_cate_samples, 0.05, axis=1)
    q95 = np.quantile(rpv_cate_samples, 0.95, axis=1)
    covered = (true_tau >= q05) & (true_tau <= q95)
    coverage_90 = float(covered.mean())
    interval_widths = q95 - q05
    median_width = float(np.median(interval_widths))

    # --- Shrinkage diagnostic ---
    post_std = float(cate_hat.std())
    true_std = float(true_tau.std())
    shrinkage_ratio = post_std / true_std if true_std > 0 else float("nan")

    # --- Tail recovery (top/bottom 10%) ---
    top10_mask = true_tau >= np.percentile(true_tau, 90)
    bot10_mask = true_tau <= np.percentile(true_tau, 10)
    tail_mask = top10_mask | bot10_mask

    tail_rmse = float(np.sqrt(np.mean((cate_hat[tail_mask] - true_tau[tail_mask]) ** 2)))
    tail_rank = float(spearmanr(cate_hat[tail_mask], true_tau[tail_mask]).statistic)

    top_rmse = float(np.sqrt(np.mean((cate_hat[top10_mask] - true_tau[top10_mask]) ** 2)))
    top_rank = float(spearmanr(cate_hat[top10_mask], true_tau[top10_mask]).statistic)
    bot_rmse = float(np.sqrt(np.mean((cate_hat[bot10_mask] - true_tau[bot10_mask]) ** 2)))
    bot_rank = float(spearmanr(cate_hat[bot10_mask], true_tau[bot10_mask]).statistic)

    # --- Coverage by decile ---
    decile_coverage = []
    for i in range(10):
        mask = (abs_tau >= decile_edges[i]) & (abs_tau < decile_edges[i + 1])
        if mask.sum() < 10:
            decile_coverage.append(float("nan"))
            continue
        decile_coverage.append(float(covered[mask].mean()))

    return {
        "pcts": pcts,
        "true_qs": true_qs,
        "hat_qs": hat_qs,
        "rmse_all": rmse_all,
        "rank_all": rank_all,
        "decile_labels": decile_labels,
        "decile_rmse": decile_rmse,
        "decile_rank": decile_rank,
        "decile_n": decile_n,
        "decile_coverage": decile_coverage,
        "coverage_90": coverage_90,
        "median_width": median_width,
        "shrinkage_ratio": shrinkage_ratio,
        "post_std": post_std,
        "true_std": true_std,
        "tail_rmse": tail_rmse,
        "tail_rank": tail_rank,
        "top_rmse": top_rmse,
        "top_rank": top_rank,
        "bot_rmse": bot_rmse,
        "bot_rank": bot_rank,
    }


def print_metrics(label: str, m: dict, wall: float):
    """Print metrics in a clear table format."""
    print(f"\n{'=' * 80}")
    print(f"  {label}  (wall: {wall:.1f}s)")
    print(f"{'=' * 80}")

    # CATE quantiles
    print(f"\n  CATE Quantiles (posterior mean vs true):")
    print(f"  {'Pct':>6}  {'True':>10}  {'Estimated':>10}  {'Ratio':>8}")
    print(f"  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*8}")
    for i, p in enumerate(m["pcts"]):
        t, h = m["true_qs"][i], m["hat_qs"][i]
        ratio = h / t if abs(t) > 1e-8 else float("nan")
        print(f"  {p:>5}%  {t:>10.4f}  {h:>10.4f}  {ratio:>8.3f}")

    # Overall
    print(f"\n  Overall: RMSE={m['rmse_all']:.4f}, Rank corr={m['rank_all']:.4f}")

    # Shrinkage
    print(f"\n  Shrinkage Diagnostic:")
    print(f"    True CATE std:      {m['true_std']:.4f}")
    print(f"    Posterior CATE std:  {m['post_std']:.4f}")
    print(f"    Shrinkage ratio:    {m['shrinkage_ratio']:.4f}  (<1 = over-regularized)")

    # Coverage
    print(f"\n  Posterior Interval (90%):")
    print(f"    Coverage:     {m['coverage_90']:.4f}  (nominal: 0.90)")
    print(f"    Median width: {m['median_width']:.4f}")

    # Decile table
    print(f"\n  Group-level by |true CATE| decile:")
    print(f"  {'Decile':>6}  {'N':>7}  {'RMSE':>8}  {'Rank':>8}  {'Cov90':>8}")
    print(f"  {'-'*6}  {'-'*7}  {'-'*8}  {'-'*8}  {'-'*8}")
    for i in range(10):
        print(
            f"  {m['decile_labels'][i]:>6}  {m['decile_n'][i]:>7}  "
            f"{m['decile_rmse'][i]:>8.4f}  {m['decile_rank'][i]:>8.4f}  "
            f"{m['decile_coverage'][i]:>8.4f}"
        )

    # Tail recovery
    print(f"\n  Tail Recovery (top/bottom 10% of true CATE):")
    print(f"    Combined: RMSE={m['tail_rmse']:.4f}, Rank corr={m['tail_rank']:.4f}")
    print(f"    Top 10%:  RMSE={m['top_rmse']:.4f}, Rank corr={m['top_rank']:.4f}")
    print(f"    Bot 10%:  RMSE={m['bot_rmse']:.4f}, Rank corr={m['bot_rank']:.4f}")


def print_comparison(m_homo: dict, m_hetero: dict):
    """Print side-by-side comparison."""
    print(f"\n{'=' * 80}")
    print(f"  COMPARISON: Heteroscedastic vs Homoscedastic")
    print(f"{'=' * 80}")

    print(f"\n  {'Metric':<30}  {'Homo':>10}  {'Hetero':>10}  {'Delta':>10}  {'%Chg':>8}")
    print(f"  {'-'*30}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}")

    rows = [
        ("Overall RMSE", m_homo["rmse_all"], m_hetero["rmse_all"], False),
        ("Overall Rank Corr", m_homo["rank_all"], m_hetero["rank_all"], True),
        ("Shrinkage Ratio", m_homo["shrinkage_ratio"], m_hetero["shrinkage_ratio"], True),
        ("90% Coverage", m_homo["coverage_90"], m_hetero["coverage_90"], True),
        ("90% Median Width", m_homo["median_width"], m_hetero["median_width"], False),
        ("Tail RMSE", m_homo["tail_rmse"], m_hetero["tail_rmse"], False),
        ("Tail Rank Corr", m_homo["tail_rank"], m_hetero["tail_rank"], True),
        ("Top 10% RMSE", m_homo["top_rmse"], m_hetero["top_rmse"], False),
        ("Top 10% Rank Corr", m_homo["top_rank"], m_hetero["top_rank"], True),
        ("Bot 10% RMSE", m_homo["bot_rmse"], m_hetero["bot_rmse"], False),
        ("Bot 10% Rank Corr", m_homo["bot_rank"], m_hetero["bot_rank"], True),
    ]

    for name, v_h, v_het, higher_better in rows:
        delta = v_het - v_h
        pct = 100 * delta / abs(v_h) if abs(v_h) > 1e-8 else float("nan")
        marker = ""
        if higher_better:
            marker = " +" if delta > 0 else " -" if delta < 0 else ""
        else:
            marker = " +" if delta < 0 else " -" if delta > 0 else ""
        print(f"  {name:<30}  {v_h:>10.4f}  {v_het:>10.4f}  {delta:>+10.4f}  {pct:>+7.1f}%{marker}")

    # Decile RMSE comparison
    print(f"\n  Decile RMSE comparison:")
    print(f"  {'Decile':>6}  {'Homo':>8}  {'Hetero':>8}  {'Delta':>8}")
    print(f"  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}")
    for i in range(10):
        d = m_hetero["decile_rmse"][i] - m_homo["decile_rmse"][i]
        print(
            f"  {m_homo['decile_labels'][i]:>6}  "
            f"{m_homo['decile_rmse'][i]:>8.4f}  "
            f"{m_hetero['decile_rmse'][i]:>8.4f}  "
            f"{d:>+8.4f}"
        )


def main():
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf

    N = 250_000
    SEED = 42

    devs = jax.devices()
    print(f"JAX devices: {[str(d) for d in devs]}")

    # Generate data
    print(f"\nGenerating {N:,} clustered_realistic visitors...")
    t0 = time.perf_counter()
    X, Z, Y_rev, pi, true_tau = generate_data(N, seed=SEED, template="clustered_realistic")
    t_data = time.perf_counter() - t0
    print(f"  Data gen: {t_data:.1f}s, {X.shape[1]} features")
    print(f"  Conv rate: {(Y_rev > 0).mean():.1%}")
    print(f"  True CATE: mean={true_tau.mean():.4f}, std={true_tau.std():.4f}, "
          f"range=[{true_tau.min():.4f}, {true_tau.max():.4f}]")

    common_config = dict(
        num_burnin=200,
        num_mcmc=200,
        num_trees_mu=200,
        num_trees_tau=50,
        random_seed=SEED,
        num_chains=4,
        num_gfr_sweeps=5,
        gfr_backend="gpu",
        diagnostic_interval=50,
    )

    results = {}

    # --- Homoscedastic ---
    print("\n" + "=" * 80)
    print("  Fitting HOMOSCEDASTIC (freeze_gamma=True)...")
    print("=" * 80)
    config_homo = GPUBCFConfig(**common_config, freeze_gamma=True)
    t0 = time.perf_counter()
    res_homo = fit_joint_hurdle_bcf(X, Z, Y_rev, pi, config_homo)
    wall_homo = time.perf_counter() - t0
    print(f"  Done in {wall_homo:.1f}s")
    print(f"  tau0: {res_homo.tau0_samples.mean():.4f} +/- {res_homo.tau0_samples.std():.4f}")
    print(f"  sigma2: {res_homo.sigma2_samples.mean():.4f} +/- {res_homo.sigma2_samples.std():.4f}")
    m_homo = compute_detailed_metrics(res_homo.rpv_cate_samples, true_tau)
    print_metrics("HOMOSCEDASTIC (freeze_gamma=True)", m_homo, wall_homo)

    # --- Heteroscedastic ---
    print("\n" + "=" * 80)
    print("  Fitting HETEROSCEDASTIC (freeze_gamma=False)...")
    print("=" * 80)
    config_hetero = GPUBCFConfig(**common_config, freeze_gamma=False)
    t0 = time.perf_counter()
    res_hetero = fit_joint_hurdle_bcf(X, Z, Y_rev, pi, config_hetero)
    wall_hetero = time.perf_counter() - t0
    print(f"  Done in {wall_hetero:.1f}s")
    print(f"  tau0: {res_hetero.tau0_samples.mean():.4f} +/- {res_hetero.tau0_samples.std():.4f}")
    print(f"  sigma2: {res_hetero.sigma2_samples.mean():.4f} +/- {res_hetero.sigma2_samples.std():.4f}")
    m_hetero = compute_detailed_metrics(res_hetero.rpv_cate_samples, true_tau)
    print_metrics("HETEROSCEDASTIC (freeze_gamma=False)", m_hetero, wall_hetero)

    # --- Comparison ---
    print_comparison(m_homo, m_hetero)

    print(f"\nTotal wall time: {wall_homo + wall_hetero:.1f}s")


if __name__ == "__main__":
    main()
