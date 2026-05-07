"""Sweep tau and mu leaf priors to diagnose scale bias.

Same DGP as diag_hurdle_simple.py (2-group, continuous x1, 5 nuisance).
Runs the model 6 times with different prior settings and prints a compact
comparison table.

Usage: podman compose exec pytyche python scripts/diag_hurdle_prior_sweep.py
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import norm as sp_norm

from pytyche.research.hurdle_proto import HurdleProtoConfig, fit_hurdle_bcf_proto

# ---------------------------------------------------------------------------
# DGP (identical to diag_hurdle_simple.py)
# ---------------------------------------------------------------------------
N = 50_000
SEED = 42
BASE_CONV = 0.05
SIGMA = 0.5
CONV_LIFT_SLOPE = 0.02
SEV_LIFT_SLOPE = 0.10


def generate_data(rng: np.random.Generator):
    group = np.zeros(N)
    group[N // 2:] = 1.0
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
    true_conv = (p1 - p0) * m0
    true_aov = p1 * (m1 - m0)

    return X, Z, Y_conv, Y_rev, group, x1, true_rpv, true_conv, true_aov


# ---------------------------------------------------------------------------
# Prior configurations to sweep
# ---------------------------------------------------------------------------
CONFIGS = {
    "default": dict(tau_conv_mu=0.005, tau_sev_mu=0.005,
                    tau_conv_tau=0.01, tau_sev_tau=0.01),
    "tight tau": dict(tau_conv_mu=0.005, tau_sev_mu=0.005,
                      tau_conv_tau=0.002, tau_sev_tau=0.002),
    "very tight tau": dict(tau_conv_mu=0.005, tau_sev_mu=0.005,
                           tau_conv_tau=0.0005, tau_sev_tau=0.0005),
    "loose mu": dict(tau_conv_mu=0.02, tau_sev_mu=0.02,
                     tau_conv_tau=0.01, tau_sev_tau=0.01),
    "loose mu + tight tau": dict(tau_conv_mu=0.02, tau_sev_mu=0.02,
                                 tau_conv_tau=0.002, tau_sev_tau=0.002),
    "very loose mu + tight tau": dict(tau_conv_mu=0.05, tau_sev_mu=0.05,
                                      tau_conv_tau=0.002, tau_sev_tau=0.002),
}


def main() -> None:
    rng = np.random.default_rng(SEED)
    X, Z, Y_conv, Y_rev, group, x1, true_rpv, true_conv, true_aov = generate_data(rng)

    g0 = group == 0
    g1 = group == 1

    # x1 quartile boundaries for G1
    quartiles = np.percentile(x1[g1], [0, 25, 50, 75, 100])

    true_g0 = true_rpv[g0].mean()
    true_g1 = true_rpv[g1].mean()

    true_q = []
    for q in range(4):
        lo, hi = quartiles[q], quartiles[q + 1]
        qmask = g1 & (x1 >= lo) & (x1 < (hi + 1e-9 if q == 3 else hi))
        true_q.append(true_rpv[qmask].mean())

    print(f"DGP: N={N:,}, 5% base conv, $100 base AOV, sigma={SIGMA}")
    print(f"True RPV CATEs: G0=${true_g0:.3f}  G1=${true_g1:.3f}")
    print(f"True G1 by x1 quartile: {['${:.3f}'.format(v) for v in true_q]}")
    print()

    # Header
    hdr = (f"{'Config':28s} {'G0':>7s} {'G1':>7s} {'G0err':>7s} {'G1err':>7s} "
           f"{'Q1':>7s} {'Q2':>7s} {'Q3':>7s} {'Q4':>7s} {'time':>6s}")
    print(hdr)
    print("─" * len(hdr))

    for name, prior_kw in CONFIGS.items():
        config = HurdleProtoConfig(
            num_trees_mu=50,
            num_trees_tau=25,
            num_gfr=10,
            num_mcmc=200,
            max_depth=4,
            min_samples_leaf=10,
            random_seed=SEED,
            **prior_kw,
        )

        t0 = time.perf_counter()
        result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, config)
        elapsed = time.perf_counter() - t0

        est_g0 = result.rpv_cates[g0].mean()
        est_g1 = result.rpv_cates[g1].mean()

        est_q = []
        for q in range(4):
            lo, hi = quartiles[q], quartiles[q + 1]
            qmask = g1 & (x1 >= lo) & (x1 < (hi + 1e-9 if q == 3 else hi))
            est_q.append(result.rpv_cates[qmask].mean())

        print(f"{name:28s} {est_g0:+7.3f} {est_g1:+7.3f} "
              f"{est_g0 - true_g0:+7.3f} {est_g1 - true_g1:+7.3f} "
              f"{est_q[0]:+7.3f} {est_q[1]:+7.3f} {est_q[2]:+7.3f} {est_q[3]:+7.3f} "
              f"{elapsed:5.0f}s")

    print()
    print(f"{'(truth)':28s} {true_g0:+7.3f} {true_g1:+7.3f} "
          f"{'':>7s} {'':>7s} "
          f"{true_q[0]:+7.3f} {true_q[1]:+7.3f} {true_q[2]:+7.3f} {true_q[3]:+7.3f}")


if __name__ == "__main__":
    main()
