"""Diagnostic: Prototype vs StochTree independent decomposition on hurdle DGP.

Same DGP as diag_hurdle_simple.py (50k visitors, 7 features, 2 groups).
Fits both the shared-tree prototype and StochTree's BCFModel (independent
probit + Gaussian decomposition) for direct comparison.

Usage: podman compose exec pytyche python scripts/diag_hurdle_stochtree.py
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import norm as sp_norm
from scipy.stats import spearmanr

from pytyche.v2.hurdle_proto import HurdleProtoConfig, fit_hurdle_bcf_proto
from pytyche.v2.stochtree_bcf import (
    StochTreeBCFConfig,
    fit_binary_bcf_st,
    fit_continuous_bcf_st,
)

# ---------------------------------------------------------------------------
# DGP parameters (identical to diag_hurdle_simple.py)
# ---------------------------------------------------------------------------
N = 50_000
SEED = 42
BASE_CONV = 0.05
SIGMA = 0.5
CONV_LIFT_SLOPE = 0.02
SEV_LIFT_SLOPE = 0.10


def generate_data(rng: np.random.Generator):
    """Generate 2-group hurdle experiment with continuous HTE + nuisance."""
    group = np.zeros(N)
    group[N // 2 :] = 1.0
    group = group[rng.permutation(N)]

    x1 = rng.uniform(0, 1, N)
    nuisance = rng.uniform(0, 1, (N, 5))
    x2, x3, x4, x5, _x6 = nuisance.T

    X = np.column_stack([group, x1, nuisance])
    Z = rng.binomial(1, 0.5, N).astype(float)

    probit_base = ndtri(BASE_CONV)
    p0 = sp_norm.cdf(probit_base + 0.5 * (x2 - 0.5) + 0.3 * (x3 - 0.5))
    log_m0 = np.log(100) + 0.3 * (x4 - 0.5) - 0.2 * (x5 - 0.5)
    m0 = np.exp(log_m0)

    conv_lift = group * CONV_LIFT_SLOPE * x1
    sev_lift = group * SEV_LIFT_SLOPE * x1

    p1 = p0 + conv_lift
    log_m1 = log_m0 + sev_lift
    m1 = np.exp(log_m1)

    p_actual = np.where(Z == 1, p1, p0)
    Y_conv = rng.binomial(1, p_actual, N).astype(float)

    log_m_actual = np.where(Z == 1, log_m1, log_m0)
    mu_actual = log_m_actual - SIGMA**2 / 2
    Y_rev = np.zeros(N)
    conv_mask = Y_conv.astype(bool)
    Y_rev[conv_mask] = rng.lognormal(mu_actual[conv_mask], SIGMA)

    true_rpv = p1 * m1 - p0 * m0
    return X, Z, Y_conv, Y_rev, group, x1, true_rpv


# ---------------------------------------------------------------------------
# StochTree independent hurdle decomposition
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StochTreeDiag:
    """Diagnostic results from StochTree hurdle decomposition."""

    rpv_cates: np.ndarray
    conv_cates: np.ndarray       # Phi(mu+tau) - Phi(mu), prob-scale
    sev_cates_conv: np.ndarray   # tau_sev posterior mean (log-scale, converters)
    tau_conv_mean: np.ndarray    # tau_hat binary BCF mean (probit scale, all)
    tau_sev_mean: np.ndarray     # tau_hat severity BCF mean (log scale, converters)
    mu_conv_mean: np.ndarray     # mu_hat binary BCF mean (probit scale, all)
    mu_conv_raw: np.ndarray      # mu_hat binary BCF raw (n, n_samples)
    tau_conv_raw: np.ndarray     # tau_hat binary BCF raw (n, n_samples)
    bin_model: object            # BCFModel instance for probing internals
    converter_mask: np.ndarray
    Z: np.ndarray
    elapsed: float


def fit_stochtree_hurdle(
    X: np.ndarray,
    Z: np.ndarray,
    Y_conv: np.ndarray,
    Y_rev: np.ndarray,
) -> StochTreeDiag:
    """Fit independent probit + Gaussian BCFs via StochTree, return RPV CATEs.

    Uses the existing stochtree_bcf wrappers. Composition follows the same
    pattern as fit_hurdle_bcf_st but operates on raw arrays.
    """
    n = len(X)
    propensity = np.full(n, 0.5)
    converter_mask = Y_conv.astype(bool)

    st_config = StochTreeBCFConfig(
        num_gfr=10,
        num_burnin=100,
        num_mcmc=200,
        num_trees_mu=200,
        num_trees_tau=50,
        random_seed=SEED,
    )

    t0 = time.perf_counter()

    # Step 1: Conversion BCF (probit) on all visitors
    bin_result = fit_binary_bcf_st(X, Z, Y_conv, propensity, st_config)

    # Step 2: Severity BCF (Gaussian) on converters only
    X_conv = X[converter_mask]
    Z_conv = Z[converter_mask]
    prop_conv = propensity[converter_mask]
    Y_log = np.log(np.clip(Y_rev[converter_mask], 1e-10, None))
    cont_result = fit_continuous_bcf_st(Y_log, X_conv, Z_conv, prop_conv, st_config)

    # Step 3: Compose RPV CATEs from posterior samples
    # StochTree standardizes the probit latent variable:
    #   mu_hat = mu_centered * y_std + y_bar
    # where y_bar = Phi^-1(base_rate), y_std = 1.0 for probit.
    # To recover probabilities: Phi((mu_hat - y_bar) / y_std)
    mu_conv = bin_result.mu_hat    # (n, n_samples)
    tau_conv = bin_result.tau_hat   # (n, n_samples)
    y_bar_conv = bin_result.model.y_bar
    y_std_conv = bin_result.model.y_std
    mu_probit = (mu_conv - y_bar_conv) / y_std_conv
    tau_probit = tau_conv / y_std_conv
    p0_all = sp_norm.cdf(mu_probit)
    p1_all = sp_norm.cdf(mu_probit + tau_probit)

    # Conversion CATEs on probability scale
    conv_cates = (p1_all - p0_all).mean(axis=1)

    # Severity: de-standardize sigma2, compute lognormal means
    mu_sev = cont_result.mu_hat    # (n_conv, n_samples)
    tau_sev = cont_result.tau_hat   # (n_conv, n_samples)
    y_std = cont_result.y_std
    sigma2_orig = cont_result.sigma2_samples * y_std * y_std

    sev0_conv = np.exp(mu_sev + 0.5 * sigma2_orig[np.newaxis, :])
    sev1_conv = np.exp(mu_sev + tau_sev + 0.5 * sigma2_orig[np.newaxis, :])

    # Align sample counts
    n_samples = min(p0_all.shape[1], sev0_conv.shape[1])

    # Compose RPV for converters (have severity predictions)
    p0_c = p0_all[converter_mask, :n_samples]
    p1_c = p1_all[converter_mask, :n_samples]
    rpv_samples_conv = (p1_c * sev1_conv[:, :n_samples]
                        - p0_c * sev0_conv[:, :n_samples])

    # For non-converters: use population mean severity
    mean_sev0 = float(sev0_conv[:, :n_samples].mean())
    mean_sev1 = float(sev1_conv[:, :n_samples].mean())
    p0_nc = p0_all[~converter_mask, :n_samples]
    p1_nc = p1_all[~converter_mask, :n_samples]
    rpv_samples_non = p1_nc * mean_sev1 - p0_nc * mean_sev0

    rpv_cates = np.zeros(n)
    rpv_cates[converter_mask] = rpv_samples_conv.mean(axis=1)
    rpv_cates[~converter_mask] = rpv_samples_non.mean(axis=1)

    elapsed = time.perf_counter() - t0
    return StochTreeDiag(
        rpv_cates=rpv_cates,
        conv_cates=conv_cates,
        sev_cates_conv=tau_sev.mean(axis=1),
        tau_conv_mean=tau_conv.mean(axis=1),
        tau_sev_mean=tau_sev.mean(axis=1),
        mu_conv_mean=mu_conv.mean(axis=1),
        mu_conv_raw=mu_conv,
        tau_conv_raw=tau_conv,
        bin_model=bin_result.model,
        converter_mask=converter_mask,
        Z=Z,
        elapsed=elapsed,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    rng = np.random.default_rng(SEED)
    X, Z, Y_conv, Y_rev, group, x1, true_rpv = generate_data(rng)

    g0 = group == 0
    g1 = group == 1

    # x1 quartile boundaries for G1
    quartiles = np.percentile(x1[g1], [0, 25, 50, 75, 100])

    # Precompute truth
    true_g0 = true_rpv[g0].mean()
    true_g1 = true_rpv[g1].mean()
    true_q = []
    for q in range(4):
        lo, hi = quartiles[q], quartiles[q + 1]
        qmask = g1 & (x1 >= lo) & (x1 < (hi + 1e-9 if q == 3 else hi))
        true_q.append(true_rpv[qmask].mean())

    # --- Fit prototype ---
    print("Fitting prototype...", flush=True)
    proto_config = HurdleProtoConfig(
        num_trees_mu=50,
        num_trees_tau=25,
        num_gfr=10,
        num_mcmc=200,
        max_depth=4,
        min_samples_leaf=10,
        random_seed=SEED,
    )
    t0 = time.perf_counter()
    proto_result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, proto_config)
    proto_time = time.perf_counter() - t0
    proto_rpv = proto_result.rpv_cates
    print(f"  done ({proto_time:.0f}s)", flush=True)

    # --- Fit StochTree independent decomposition ---
    print("Fitting StochTree independent decomposition...", flush=True)
    st_diag = fit_stochtree_hurdle(X, Z, Y_conv, Y_rev)
    st_rpv = st_diag.rpv_cates
    st_time = st_diag.elapsed
    print(f"  done ({st_time:.0f}s)", flush=True)

    # --- StochTree intermediate diagnostics ---
    print()
    print("=" * 78)
    print("  StochTree Intermediate Diagnostics")
    print("=" * 78)

    # tau_hat by treatment assignment (detect adaptive coding behavior)
    z0 = Z == 0
    z1 = Z == 1
    print(f"\n  tau_conv (probit-scale posterior mean):")
    print(f"    All:      mean={st_diag.tau_conv_mean.mean():+.6f}  "
          f"std={st_diag.tau_conv_mean.std():.6f}")
    print(f"    Z=0 only: mean={st_diag.tau_conv_mean[z0].mean():+.6f}  "
          f"std={st_diag.tau_conv_mean[z0].std():.6f}")
    print(f"    Z=1 only: mean={st_diag.tau_conv_mean[z1].mean():+.6f}  "
          f"std={st_diag.tau_conv_mean[z1].std():.6f}")
    print(f"    G0:       mean={st_diag.tau_conv_mean[g0].mean():+.6f}")
    print(f"    G1:       mean={st_diag.tau_conv_mean[g1].mean():+.6f}")

    # Conversion CATEs: Phi(mu+tau) - Phi(mu)
    print(f"\n  conv_cates (prob-scale, Phi(mu+tau)-Phi(mu)):")
    print(f"    All:      mean={st_diag.conv_cates.mean():+.6f}")
    print(f"    Z=0 only: mean={st_diag.conv_cates[z0].mean():+.6f}")
    print(f"    Z=1 only: mean={st_diag.conv_cates[z1].mean():+.6f}")
    print(f"    G0:       mean={st_diag.conv_cates[g0].mean():+.6f}")
    print(f"    G1:       mean={st_diag.conv_cates[g1].mean():+.6f}")

    # Severity tau by treatment assignment (converters only)
    cm = st_diag.converter_mask
    Z_conv = Z[cm]
    print(f"\n  tau_sev (log-scale, converters only, n={cm.sum()}):")
    print(f"    All:      mean={st_diag.tau_sev_mean.mean():+.6f}  "
          f"std={st_diag.tau_sev_mean.std():.6f}")
    print(f"    Z=0 only: mean={st_diag.tau_sev_mean[Z_conv == 0].mean():+.6f}")
    print(f"    Z=1 only: mean={st_diag.tau_sev_mean[Z_conv == 1].mean():+.6f}")
    g0_conv = group[cm] == 0
    g1_conv = group[cm] == 1
    print(f"    G0:       mean={st_diag.tau_sev_mean[g0_conv].mean():+.6f}")
    print(f"    G1:       mean={st_diag.tau_sev_mean[g1_conv].mean():+.6f}")

    # Binary BCF model internals
    bin_model = st_diag.bin_model
    print(f"\n  Binary BCF model internals:")
    for attr in ["y_bar", "y_std", "b_0", "b_1"]:
        if hasattr(bin_model, attr):
            val = getattr(bin_model, attr)
            print(f"    {attr} = {val}")
        else:
            print(f"    {attr} = (not available)")

    # mu_hat diagnostics (is it on probit scale?)
    mu_m = st_diag.mu_conv_mean
    print(f"\n  mu_conv (probit-scale posterior mean):")
    print(f"    All:  mean={mu_m.mean():+.4f}  std={mu_m.std():.4f}  "
          f"range=[{mu_m.min():+.4f}, {mu_m.max():+.4f}]")
    print(f"    Z=0:  mean={mu_m[z0].mean():+.4f}")
    print(f"    Z=1:  mean={mu_m[z1].mean():+.4f}")
    print(f"    G0:   mean={mu_m[g0].mean():+.4f}")
    print(f"    G1:   mean={mu_m[g1].mean():+.4f}")
    print(f"    Phi(mu_all_mean)={sp_norm.cdf(mu_m.mean()):.4f}  "
          f"(expect ~{Y_conv.mean():.4f} base rate)")

    # Sanity: manual CATE for a few G1 visitors
    print(f"\n  Manual CATE check (5 random G1 visitors):")
    g1_idx = np.where(g1)[0][:5]
    mu_raw = st_diag.mu_conv_raw   # (n, n_samples)
    tau_raw = st_diag.tau_conv_raw  # (n, n_samples)
    for i in g1_idx:
        mu_i = mu_raw[i, :]  # all MCMC samples for visitor i
        tau_i = tau_raw[i, :]
        p0_i = sp_norm.cdf(mu_i)
        p1_i = sp_norm.cdf(mu_i + tau_i)
        cate_i = (p1_i - p0_i).mean()
        print(f"    visitor {i}: mu_mean={mu_i.mean():+.4f}  "
              f"tau_mean={tau_i.mean():+.4f}  "
              f"Phi(mu)={p0_i.mean():.4f}  "
              f"Phi(mu+tau)={p1_i.mean():.4f}  "
              f"CATE={cate_i:+.6f}")

    # Check if tau_hat is really on probit scale or much smaller
    print(f"\n  tau_conv raw sample stats (all visitors):")
    print(f"    shape: {tau_raw.shape}")
    print(f"    sample 0 stats: mean={tau_raw[:, 0].mean():+.6f}  "
          f"std={tau_raw[:, 0].std():.6f}")
    print(f"    sample -1 stats: mean={tau_raw[:, -1].mean():+.6f}  "
          f"std={tau_raw[:, -1].std():.6f}")
    print(f"    G1 posterior mean range: "
          f"[{st_diag.tau_conv_mean[g1].min():+.6f}, "
          f"{st_diag.tau_conv_mean[g1].max():+.6f}]")

    # RPV by treatment assignment
    print(f"\n  rpv_cates by Z:")
    print(f"    Z=0 only: mean={st_rpv[z0].mean():+.6f}")
    print(f"    Z=1 only: mean={st_rpv[z1].mean():+.6f}")

    # --- Compute metrics ---
    def metrics(est, label):
        """Return dict of metrics for one estimator."""
        est_g0 = est[g0].mean()
        est_g1 = est[g1].mean()
        est_q = []
        for q in range(4):
            lo, hi = quartiles[q], quartiles[q + 1]
            qmask = g1 & (x1 >= lo) & (x1 < (hi + 1e-9 if q == 3 else hi))
            est_q.append(est[qmask].mean())

        rho_all = spearmanr(est, true_rpv).statistic
        rho_g1 = spearmanr(est[g1], true_rpv[g1]).statistic

        return dict(
            label=label,
            g0=est_g0,
            g1=est_g1,
            g0_err=est_g0 - true_g0,
            g1_err=est_g1 - true_g1,
            q=est_q,
            rho_all=rho_all,
            rho_g1=rho_g1,
        )

    proto_m = metrics(proto_rpv, "Prototype")
    st_m = metrics(st_rpv, "StochTree")

    # --- Print comparison table ---
    print()
    print("=" * 78)
    print("  Prototype vs StochTree Independent Decomposition")
    print(f"  N={N:,}, 5% base conv, $100 AOV, sigma={SIGMA}")
    print("=" * 78)
    print()

    # Header
    w = 12
    hdr = (
        f"{'':20s} {'Truth':>{w}s} {'Prototype':>{w}s} {'StochTree':>{w}s}"
    )
    print(hdr)
    print("-" * len(hdr))

    # Group means
    print(f"{'G0 RPV CATE':20s} ${true_g0:{w-1}.4f} "
          f"${proto_m['g0']:{w-1}.4f} ${st_m['g0']:{w-1}.4f}")
    print(f"{'G1 RPV CATE':20s} ${true_g1:{w-1}.4f} "
          f"${proto_m['g1']:{w-1}.4f} ${st_m['g1']:{w-1}.4f}")

    # Errors
    print(f"{'G0 error':20s} {'':>{w}s} "
          f"${proto_m['g0_err']:+{w-1}.4f} ${st_m['g0_err']:+{w-1}.4f}")
    print(f"{'G1 error':20s} {'':>{w}s} "
          f"${proto_m['g1_err']:+{w-1}.4f} ${st_m['g1_err']:+{w-1}.4f}")

    print("-" * len(hdr))

    # G1 quartile breakdown
    for q in range(4):
        label = f"G1 Q{q+1}"
        print(f"{label:20s} ${true_q[q]:{w-1}.4f} "
              f"${proto_m['q'][q]:{w-1}.4f} ${st_m['q'][q]:{w-1}.4f}")

    print("-" * len(hdr))

    # Rank correlation
    def fmt_rho(r):
        return f"{r:+{w}.4f}" if np.isfinite(r) else f"{'N/A':>{w}s}"

    print(f"{'Spearman rho (all)':20s} {'':>{w}s} "
          f"{fmt_rho(proto_m['rho_all'])} {fmt_rho(st_m['rho_all'])}")
    print(f"{'Spearman rho (G1)':20s} {'':>{w}s} "
          f"{fmt_rho(proto_m['rho_g1'])} {fmt_rho(st_m['rho_g1'])}")

    # Wall time
    print(f"{'Wall time':20s} {'':>{w}s} "
          f"{proto_time:{w}.0f}s {st_time:{w}.0f}s")

    print()


if __name__ == "__main__":
    main()
