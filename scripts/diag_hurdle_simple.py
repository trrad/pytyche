"""Diagnostic: 2-group hurdle BCF with continuous HTE + nuisance features.

DGP (50k visitors, 5% base conversion, ~$100 base AOV):
  Features: group (binary), x1 (HTE driver), x2-x6 (nuisance)

  Baseline surfaces (mu forest must absorb these):
    p0(x) = Phi(Phi^-1(0.05) + 0.5*(x2-0.5) + 0.3*(x3-0.5))
    log_m0(x) = log(100) + 0.3*(x4-0.5) - 0.2*(x5-0.5)

  Treatment effect (tau forest target):
    Group 0: zero CATE — p1 = p0, m1 = m0
    Group 1: CATE scales with x1:
      p1 = p0 + 0.02 * x1          (conv lift: 0 at x1=0, +0.02 at x1=1)
      log_m1 = log_m0 + 0.10 * x1  (sev lift: 0 at x1=0, +10% at x1=1)

  x6 is pure noise (no effect on anything).

Usage: podman compose exec pytyche python scripts/diag_hurdle_simple.py
"""

from __future__ import annotations

import time

import numpy as np
from scipy.special import ndtri  # probit (Phi^-1)
from scipy.stats import norm as sp_norm
from scipy.stats import spearmanr

from pytyche.v2.hurdle_proto import (
    HurdleProtoConfig,
    fit_hurdle_bcf_proto,
)

# ---------------------------------------------------------------------------
# DGP parameters
# ---------------------------------------------------------------------------
N = 50_000
SEED = 42
BASE_CONV = 0.05   # baseline conversion (at nuisance=0.5)
SIGMA = 0.5        # lognormal dispersion
N_NUISANCE = 5     # x2..x6

# Treatment effect knobs (group 1 only)
CONV_LIFT_SLOPE = 0.02   # max delta-p at x1=1
SEV_LIFT_SLOPE = 0.10    # max delta-log-m at x1=1


def generate_data(rng: np.random.Generator):
    """Generate 2-group hurdle experiment with continuous HTE + nuisance."""
    # --- Features ---
    group = np.zeros(N)
    group[N // 2:] = 1.0
    group = group[rng.permutation(N)]

    x1 = rng.uniform(0, 1, N)          # HTE driver
    nuisance = rng.uniform(0, 1, (N, N_NUISANCE))  # x2..x6
    x2, x3, x4, x5, x6 = nuisance.T

    X = np.column_stack([group, x1, nuisance])
    feature_names = ["group", "x1"] + [f"x{i}" for i in range(2, 2 + N_NUISANCE)]

    # --- Treatment assignment ---
    Z = rng.binomial(1, 0.5, N).astype(float)

    # --- Baseline surfaces (prognostic — same for both arms) ---
    probit_base = ndtri(BASE_CONV)  # ≈ -1.645
    p0 = sp_norm.cdf(probit_base + 0.5 * (x2 - 0.5) + 0.3 * (x3 - 0.5))
    log_m0 = np.log(100) + 0.3 * (x4 - 0.5) - 0.2 * (x5 - 0.5)
    m0 = np.exp(log_m0)

    # --- Treatment surfaces ---
    conv_lift = group * CONV_LIFT_SLOPE * x1       # 0 for G0, 0..0.02 for G1
    sev_lift = group * SEV_LIFT_SLOPE * x1         # 0 for G0, 0..0.10 for G1

    p1 = p0 + conv_lift
    log_m1 = log_m0 + sev_lift
    m1 = np.exp(log_m1)

    # --- Observed outcomes ---
    p_actual = np.where(Z == 1, p1, p0)
    Y_conv = rng.binomial(1, p_actual, N).astype(float)

    log_m_actual = np.where(Z == 1, log_m1, log_m0)
    mu_actual = log_m_actual - SIGMA**2 / 2   # adjust for lognormal mean
    Y_rev = np.zeros(N)
    conv_mask = Y_conv.astype(bool)
    Y_rev[conv_mask] = rng.lognormal(mu_actual[conv_mask], SIGMA)

    # --- True CATEs (revenue-scale) ---
    true_rpv = p1 * m1 - p0 * m0
    true_conv = (p1 - p0) * m0          # (p1-p0)*m0
    true_aov = p1 * (m1 - m0)           # p1*(m1-m0)

    return (X, Z, Y_conv, Y_rev, feature_names,
            group, x1, true_rpv, true_conv, true_aov, p0, m0)


def print_section(title: str) -> None:
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


def main() -> None:
    rng = np.random.default_rng(SEED)
    (X, Z, Y_conv, Y_rev, feat_names,
     group, x1, true_rpv, true_conv, true_aov, p0, m0) = generate_data(rng)

    g0 = group == 0
    g1 = group == 1

    # --- Verify DGP ---
    print_section("Data Generation Verification")
    print(f"  N = {N:,}   Group 0: {g0.sum():,}   Group 1: {g1.sum():,}")
    print(f"  Features: {feat_names}")
    print(f"  Treatment: {Z.sum():,.0f} treated, {(1-Z).sum():,.0f} control")
    print()

    print(f"  Baseline surfaces (across all visitors):")
    print(f"    p0:  mean={p0.mean():.4f}  std={p0.std():.4f}  range=[{p0.min():.4f}, {p0.max():.4f}]")
    print(f"    m0:  mean=${m0.mean():.2f}  std=${m0.std():.2f}  range=[${m0.min():.2f}, ${m0.max():.2f}]")
    print(f"    RPV0: mean=${(p0 * m0).mean():.4f}")
    print()

    print(f"  True CATE distribution:")
    print(f"    RPV:  mean=${true_rpv.mean():.4f}  std=${true_rpv.std():.4f}  "
          f"range=[${true_rpv.min():.4f}, ${true_rpv.max():.4f}]")
    print(f"    Conv: mean=${true_conv.mean():.4f}  std=${true_conv.std():.4f}")
    print(f"    AOV:  mean=${true_aov.mean():.4f}  std=${true_aov.std():.4f}")
    print()

    # Group-level truth
    for label, mask in [("Group 0", g0), ("Group 1", g1)]:
        print(f"  {label}:")
        print(f"    True RPV CATE:  mean=${true_rpv[mask].mean():.4f}  std=${true_rpv[mask].std():.4f}")
        ctrl = mask & (Z == 0)
        treat = mask & (Z == 1)
        print(f"    Observed conv:  ctrl={Y_conv[ctrl].mean():.4f}  treat={Y_conv[treat].mean():.4f}")
        print(f"    Observed RPV:   ctrl=${Y_rev[ctrl].mean():.4f}  treat=${Y_rev[treat].mean():.4f}")

    # x1-quartile truth within group 1
    print()
    print(f"  Group 1 true RPV CATE by x1 quartile:")
    g1_idx = np.where(g1)[0]
    quartiles = np.percentile(x1[g1], [0, 25, 50, 75, 100])
    for q in range(4):
        lo, hi = quartiles[q], quartiles[q + 1]
        qmask = g1 & (x1 >= lo) & (x1 < (hi + 1e-9 if q == 3 else hi))
        print(f"    Q{q+1} (x1 in [{lo:.2f}, {hi:.2f}]): "
              f"mean=${true_rpv[qmask].mean():.4f}  n={qmask.sum():,}")

    # --- Fit model ---
    print_section("Fitting Hurdle BCF Prototype")
    config = HurdleProtoConfig(
        num_trees_mu=50,
        num_trees_tau=25,
        num_gfr=10,
        num_mcmc=200,
        max_depth=4,
        min_samples_leaf=10,
        random_seed=SEED,
    )
    print(f"  Config: {config.num_trees_mu} mu + {config.num_trees_tau} tau trees, "
          f"GFR={config.num_gfr}, MCMC={config.num_mcmc}, "
          f"depth={config.max_depth}, min_leaf={config.min_samples_leaf}")

    t0 = time.perf_counter()
    result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, config)
    elapsed = time.perf_counter() - t0
    print(f"  Fit time: {elapsed:.1f}s")
    print(f"  sigma2 posterior: mean={result.sigma2_samples.mean():.4f} "
          f"(truth={SIGMA**2:.4f})")

    # --- Group-level recovery ---
    print_section("Group-Level Recovery")
    print(f"  {'':15s}  {'True':>10s}  {'Estimated':>10s}  {'Error':>10s}")
    print(f"  {'─'*50}")
    for label, mask in [("G0", g0), ("G1", g1)]:
        for ch_name, est, true in [
            ("RPV", result.rpv_cates, true_rpv),
            ("Conv", result.conv_revenue_cates, true_conv),
            ("AOV", result.aov_revenue_cates, true_aov),
        ]:
            t = true[mask].mean()
            e = est[mask].mean()
            print(f"  {ch_name + ' ' + label:15s}  ${t:9.4f}  ${e:9.4f}  ${e - t:+9.4f}")

    # --- Per-visitor variation ---
    print_section("Per-Visitor Variation")
    n_unique = len(np.unique(np.round(result.rpv_cates, 6)))
    print(f"  Unique RPV CATE values (6dp): {n_unique:,}")
    print(f"  RPV CATE std within groups:")
    print(f"    Group 0: {result.rpv_cates[g0].std():.6f}")
    print(f"    Group 1: {result.rpv_cates[g1].std():.6f}")
    print(f"    (True G1 std: {true_rpv[g1].std():.4f})")

    # --- x1-quartile recovery within group 1 ---
    print_section("Group 1: Recovery by x1 Quartile")
    print(f"  {'Quartile':10s}  {'True RPV':>10s}  {'Est RPV':>10s}  {'Error':>10s}  "
          f"{'True Conv':>10s}  {'Est Conv':>10s}")
    print(f"  {'─'*72}")
    for q in range(4):
        lo, hi = quartiles[q], quartiles[q + 1]
        qmask = g1 & (x1 >= lo) & (x1 < (hi + 1e-9 if q == 3 else hi))
        t_rpv = true_rpv[qmask].mean()
        e_rpv = result.rpv_cates[qmask].mean()
        t_conv = true_conv[qmask].mean()
        e_conv = result.conv_revenue_cates[qmask].mean()
        print(f"  {'Q' + str(q+1):10s}  ${t_rpv:9.4f}  ${e_rpv:9.4f}  ${e_rpv - t_rpv:+9.4f}  "
              f"${t_conv:9.4f}  ${e_conv:9.4f}")

    # --- Rank correlation ---
    print_section("Rank Correlation (Spearman)")
    for label, est, true in [
        ("RPV (all)", result.rpv_cates, true_rpv),
        ("Conv (all)", result.conv_revenue_cates, true_conv),
        ("AOV (all)", result.aov_revenue_cates, true_aov),
        ("RPV (G1 only)", result.rpv_cates[g1], true_rpv[g1]),
    ]:
        rho, _ = spearmanr(est, true)
        if np.isfinite(rho):
            print(f"  {label:20s}  rho = {rho:+.4f}")
        else:
            print(f"  {label:20s}  rho = N/A")

    # Group separation AUC
    n_pairs = 10_000
    idx_g0 = rng.choice(np.where(g0)[0], n_pairs)
    idx_g1 = rng.choice(np.where(g1)[0], n_pairs)
    auc = (result.rpv_cates[idx_g1] > result.rpv_cates[idx_g0]).mean()
    print(f"\n  P(est_G1 > est_G0) = {auc:.4f}")

    # --- f_conv / f_sev diagnostics ---
    print_section("Latent Function Diagnostics")
    f_conv_mean = result.f_conv_samples.mean(axis=1)
    f_sev_mean = result.f_sev_samples.mean(axis=1)
    print(f"  f_conv (probit-scale) posterior mean:")
    print(f"    All: mean={f_conv_mean.mean():.4f}  std={f_conv_mean.std():.4f}")
    for label, mask in [("G0", g0), ("G1", g1)]:
        print(f"    {label}: mean={f_conv_mean[mask].mean():.4f}  std={f_conv_mean[mask].std():.4f}")
    print(f"  f_sev (log-scale) posterior mean:")
    print(f"    All: mean={f_sev_mean.mean():.4f}  std={f_sev_mean.std():.4f}")
    for label, mask in [("G0", g0), ("G1", g1)]:
        print(f"    {label}: mean={f_sev_mean[mask].mean():.4f}  std={f_sev_mean[mask].std():.4f}")

    # --- Conversion / severity on native scales ---
    print_section("Channel Diagnostics (Native Scales)")
    print(f"  Conversion CATE (probability-scale):")
    print(f"    G0: est={result.conversion_cates[g0].mean():+.6f}  true=0.000000")
    print(f"    G1: est={result.conversion_cates[g1].mean():+.6f}  true={CONV_LIFT_SLOPE * x1[g1].mean():+.6f}")
    print(f"  Severity CATE (log-scale):")
    print(f"    G0: est={result.severity_cates[g0].mean():+.6f}  true=0.000000")
    print(f"    G1: est={result.severity_cates[g1].mean():+.6f}  true={SEV_LIFT_SLOPE * x1[g1].mean():+.6f}")


if __name__ == "__main__":
    main()
