"""BCF diagnostic on 500k clustered_realistic data.

Generates 500k visitors (same seed/config as sequential targeting run),
does 50/50 assignment, fits joint hurdle BCF, then computes detailed
diagnostics: rank correlation, sign accuracy, decile bucket analysis,
per-cluster breakdown.

Takes ~30 min for the BCF fit.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pytyche.v2.generate_core import compute_potential_outcomes, sample_features
from pytyche.v2.generate_scenarios import TEMPLATES
from pytyche.v2.sequential_targeting import TargetingSimConfig, _fit_bcf


def main() -> None:
    t_total = time.perf_counter()

    # ── Config: same as the 500k sequential targeting run ──
    config = TargetingSimConfig(
        template_name="clustered_realistic",
        n_visitors_per_round=500_000,
        n_rounds=1,
        effect_scale=0.20,
        hte_scale=1.0,
        n_correlated=20,
        n_nuisance=15,
        seed=42,
        num_trees_mu=200,
        num_trees_tau=50,
        num_gfr=10,
        num_burnin=100,
        num_mcmc=200,
    )

    # ── 1. Generate features ──
    print(f"[{_elapsed(t_total)}] Generating {config.n_visitors_per_round:,d} visitors...", flush=True)
    template_fn = TEMPLATES[config.template_name]
    gen_config, meta = template_fn(
        metric_id="revenue_per_visitor",
        effect_scale=config.effect_scale,
        baseline_rate=config.baseline_rate,
        hte_scale=config.hte_scale,
        seed=config.seed,
        n_visitors=config.n_visitors_per_round,
        n_nuisance=config.n_nuisance,
        n_correlated=config.n_correlated,
    )

    rng = np.random.default_rng(config.seed + 1)  # same as round_idx=0
    features_df = sample_features(gen_config.feature_sampler, rng, config.n_visitors_per_round)
    print(f"[{_elapsed(t_total)}] Features sampled: {features_df.shape}", flush=True)

    # ── 2. Truth ──
    truth = compute_potential_outcomes(features_df, gen_config.metric_mode, gen_config.revenue_model)
    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
    true_tau = rpv1 - rpv0

    # Keep cluster_id for per-cluster analysis
    cluster_id = features_df["cluster_id"].values.copy() if "cluster_id" in features_df.columns else None
    print(f"[{_elapsed(t_total)}] Truth computed. true_tau range: [{true_tau.min():.4f}, {true_tau.max():.4f}]", flush=True)

    # ── 3. Encode features (same as sequential_targeting runner) ──
    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(sorted(features_encoded.columns), axis=1)
    X = features_encoded.values.astype(float)
    print(f"[{_elapsed(t_total)}] Encoded features: {X.shape} ({len(features_encoded.columns)} cols)", flush=True)

    # ── 4. 50/50 assignment ──
    Z = rng.integers(0, 2, size=len(X)).astype(float)
    pi = np.full(len(X), 0.5)

    # ── 5. Sample observed outcomes ──
    from scipy.stats import norm as sp_norm
    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)
    print(f"[{_elapsed(t_total)}] Observed outcomes sampled. Y_rev mean={Y_rev.mean():.4f}, nonzero%={100*(Y_rev>0).mean():.1f}%", flush=True)

    # ── 6. Fit BCF ──
    print(f"[{_elapsed(t_total)}] Fitting joint hurdle BCF (this takes ~30 min)...", flush=True)
    t_bcf = time.perf_counter()
    estimates = _fit_bcf(X, Z, Y_rev, pi, config)
    bcf_time = time.perf_counter() - t_bcf
    tau_hat = estimates["rpv_cates"]
    print(f"[{_elapsed(t_total)}] BCF fit complete in {bcf_time:.1f}s", flush=True)
    print(f"[{_elapsed(t_total)}] tau_hat range: [{tau_hat.min():.4f}, {tau_hat.max():.4f}]", flush=True)

    # ── 7. Diagnostics ──
    print("\n" + "=" * 72)
    print("BCF DIAGNOSTICS — 500k clustered_realistic")
    print("=" * 72)

    # 7a. Overall rank correlation
    corr, pval = spearmanr(tau_hat, true_tau)
    print(f"\nSpearman rank correlation:  {corr:.4f}  (p={pval:.2e})")

    # 7b. Sign accuracy
    sign_match = np.sign(tau_hat) == np.sign(true_tau)
    print(f"Sign accuracy:             {sign_match.mean():.4f}")

    # 7c. Fraction negative
    frac_neg_true = (true_tau < 0).mean()
    frac_neg_est = (tau_hat < 0).mean()
    print(f"Frac negative (true):      {frac_neg_true:.4f}")
    print(f"Frac negative (estimated): {frac_neg_est:.4f}")

    # 7d. RMSE
    rmse = np.sqrt(np.mean((tau_hat - true_tau) ** 2))
    print(f"CATE RMSE:                 {rmse:.4f}")

    # 7e. MAE
    mae = np.mean(np.abs(tau_hat - true_tau))
    print(f"CATE MAE:                  {mae:.4f}")

    # 7f. Mean true vs est
    print(f"Mean true CATE:            {true_tau.mean():.4f}")
    print(f"Mean estimated CATE:       {tau_hat.mean():.4f}")

    # ── 8. Decile bucket analysis ──
    print("\n" + "-" * 72)
    print("DECILE BUCKET ANALYSIS (by estimated CATE rank)")
    print("-" * 72)
    n = len(tau_hat)
    ranks = np.argsort(np.argsort(tau_hat))
    n_buckets = 10
    bucket_ids = np.minimum(ranks * n_buckets // n, n_buckets - 1)

    header = f"{'Decile':>6} {'Size':>7} {'Est Mean':>10} {'True Mean':>10} {'True %Neg':>10} {'Est %Neg':>10} {'RMSE':>8}"
    print(header)
    print("-" * len(header))
    for q in range(n_buckets):
        mask = bucket_ids == q
        size = int(mask.sum())
        est_mean = tau_hat[mask].mean()
        true_mean = true_tau[mask].mean()
        true_frac_neg = (true_tau[mask] < 0).mean()
        est_frac_neg = (tau_hat[mask] < 0).mean()
        bucket_rmse = np.sqrt(np.mean((tau_hat[mask] - true_tau[mask]) ** 2))
        print(f"{q:>6d} {size:>7d} {est_mean:>10.4f} {true_mean:>10.4f} {true_frac_neg:>10.4f} {est_frac_neg:>10.4f} {bucket_rmse:>8.4f}")

    # ── 9. Per-cluster breakdown ──
    if cluster_id is not None:
        print("\n" + "-" * 72)
        print("PER-CLUSTER BREAKDOWN")
        print("-" * 72)
        unique_clusters = sorted(np.unique(cluster_id).astype(int))
        header = f"{'Cluster':>7} {'Size':>7} {'True Mean':>10} {'Est Mean':>10} {'Rank Corr':>10} {'True %Neg':>10} {'Est %Neg':>10} {'RMSE':>8} {'Sign Acc':>9}"
        print(header)
        print("-" * len(header))
        for cid in unique_clusters:
            mask = cluster_id == cid
            size = int(mask.sum())
            true_mean = true_tau[mask].mean()
            est_mean = tau_hat[mask].mean()
            c_corr, _ = spearmanr(tau_hat[mask], true_tau[mask])
            true_frac_neg = (true_tau[mask] < 0).mean()
            est_frac_neg = (tau_hat[mask] < 0).mean()
            c_rmse = np.sqrt(np.mean((tau_hat[mask] - true_tau[mask]) ** 2))
            c_sign = (np.sign(tau_hat[mask]) == np.sign(true_tau[mask])).mean()
            print(f"{cid:>7d} {size:>7d} {true_mean:>10.4f} {est_mean:>10.4f} {c_corr:>10.4f} {true_frac_neg:>10.4f} {est_frac_neg:>10.4f} {c_rmse:>8.4f} {c_sign:>9.4f}")

    # ── 10. Posterior uncertainty summary ──
    rpv_cate_samples = estimates["rpv_cate_samples"]  # (n, S)
    print("\n" + "-" * 72)
    print("POSTERIOR UNCERTAINTY SUMMARY")
    print("-" * 72)
    posterior_std = rpv_cate_samples.std(axis=1)
    print(f"Posterior std (mean):      {posterior_std.mean():.4f}")
    print(f"Posterior std (median):    {np.median(posterior_std):.4f}")
    print(f"Posterior std (90th pct):  {np.percentile(posterior_std, 90):.4f}")

    # Coverage: fraction where true tau is within 80% credible interval
    lo = np.percentile(rpv_cate_samples, 10, axis=1)
    hi = np.percentile(rpv_cate_samples, 90, axis=1)
    coverage_80 = ((true_tau >= lo) & (true_tau <= hi)).mean()
    print(f"80% credible interval coverage: {coverage_80:.4f}")

    lo95 = np.percentile(rpv_cate_samples, 2.5, axis=1)
    hi95 = np.percentile(rpv_cate_samples, 97.5, axis=1)
    coverage_95 = ((true_tau >= lo95) & (true_tau <= hi95)).mean()
    print(f"95% credible interval coverage: {coverage_95:.4f}")

    # P(tau > 0) calibration
    p_pos = (rpv_cate_samples > 0).mean(axis=1)
    truly_pos = true_tau > 0
    print(f"\nP(tau>0) summary:")
    print(f"  Mean P(tau>0):           {p_pos.mean():.4f}")
    print(f"  Median P(tau>0):         {np.median(p_pos):.4f}")
    print(f"  Actual frac positive:    {truly_pos.mean():.4f}")

    print(f"\n[{_elapsed(t_total)}] Total elapsed: {time.perf_counter() - t_total:.1f}s")
    print("Done.")


def _elapsed(t0: float) -> str:
    """Format elapsed time since t0."""
    dt = time.perf_counter() - t0
    m, s = divmod(int(dt), 60)
    return f"{m:02d}:{s:02d}"


if __name__ == "__main__":
    main()
