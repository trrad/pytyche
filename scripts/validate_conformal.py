"""Validate DR pseudo-outcomes for BCF posterior calibration.

Tests:
1. DR pseudo-outcome unbiasedness on a trivial DGP (known ATE)
2. DR unbiasedness with imperfect outcome model (doubly-robust property)
3. Variable propensity correctness (0.3, 0.5, 0.7)

NOTE: Split-conformal calibration of BCF intervals is blocked — see
conformal_calibration.py module docstring for details.  The DR
pseudo-outcomes themselves are validated and useful for diagnostics;
the conformal step needs a different approach for hurdle outcomes.

Usage:
  podman compose exec pytyche python scripts/validate_conformal.py
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm as sp_norm

from pytyche.v2.conformal_calibration import compute_dr_pseudo_outcomes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _header(msg: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {msg}")
    print(f"{'=' * 60}")


def _subheader(msg: str) -> None:
    print(f"\n--- {msg} ---")


def _ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def _warn(msg: str) -> None:
    print(f"  [!!] {msg}")


def _info(msg: str) -> None:
    print(f"  {msg}")


# ---------------------------------------------------------------------------
# Test 1: DR pseudo-outcome unbiasedness
# ---------------------------------------------------------------------------


def test_dr_unbiasedness() -> bool:
    """Verify DR pseudo-outcomes are unbiased for the true ATE."""
    _header("Test 1: DR pseudo-outcome unbiasedness")
    passed = True

    rng = np.random.default_rng(42)
    n = 50_000
    true_ate = 2.0

    # Trivial DGP: Y(0) ~ N(10, 1), Y(1) ~ N(12, 1), constant CATE = 2
    X = rng.standard_normal((n, 3))
    propensity = np.full(n, 0.5)
    Z = rng.binomial(1, propensity).astype(float)

    Y0 = 10.0 + rng.standard_normal(n)
    Y1 = 12.0 + rng.standard_normal(n)
    Y_obs = np.where(Z, Y1, Y0)

    # Perfect outcome model
    mu_hat_0 = np.full(n, 10.0)
    mu_hat_1 = np.full(n, 12.0)
    tau_hat = mu_hat_1 - mu_hat_0

    dr = compute_dr_pseudo_outcomes(Y_obs, Z, mu_hat_0, mu_hat_1, tau_hat, propensity)
    dr_mean = float(dr.mean())
    dr_se = float(dr.std() / np.sqrt(n))

    _info(f"True ATE:      {true_ate:.3f}")
    _info(f"DR mean:       {dr_mean:.3f} +/- {dr_se:.4f}")
    _info(f"Bias:          {dr_mean - true_ate:.4f}")

    if abs(dr_mean - true_ate) < 3 * dr_se:
        _ok("DR mean within 3 SE of true ATE")
    else:
        _warn(f"DR mean deviates by {abs(dr_mean - true_ate) / dr_se:.1f} SE")
        passed = False

    # With imperfect outcome model — should still be unbiased
    _subheader("Imperfect outcome model (biased mu_hat)")
    mu_hat_0_bad = np.full(n, 9.0)   # biased by -1
    mu_hat_1_bad = np.full(n, 13.0)  # biased by +1
    tau_hat_bad = mu_hat_1_bad - mu_hat_0_bad

    dr_bad = compute_dr_pseudo_outcomes(
        Y_obs, Z, mu_hat_0_bad, mu_hat_1_bad, tau_hat_bad, propensity,
    )
    dr_bad_mean = float(dr_bad.mean())
    dr_bad_se = float(dr_bad.std() / np.sqrt(n))

    _info(f"DR mean (biased model): {dr_bad_mean:.3f} +/- {dr_bad_se:.4f}")
    _info(f"Bias:                   {dr_bad_mean - true_ate:.4f}")

    if abs(dr_bad_mean - true_ate) < 3 * dr_bad_se:
        _ok("DR remains unbiased despite biased outcome model (doubly-robust!)")
    else:
        _warn(f"Bias exceeds 3 SE: {abs(dr_bad_mean - true_ate) / dr_bad_se:.1f} SE")
        passed = False

    # With variable propensity
    _subheader("Variable propensity")
    prop_var = sp_norm.cdf(X[:, 0])
    prop_var = np.clip(prop_var, 0.1, 0.9)
    Z_var = rng.binomial(1, prop_var).astype(float)
    Y_obs_var = np.where(Z_var, Y1, Y0)

    dr_var = compute_dr_pseudo_outcomes(
        Y_obs_var, Z_var, mu_hat_0, mu_hat_1, tau_hat, prop_var,
    )
    dr_var_mean = float(dr_var.mean())
    dr_var_se = float(dr_var.std() / np.sqrt(n))

    _info(f"Propensity range: [{prop_var.min():.2f}, {prop_var.max():.2f}]")
    _info(f"DR mean (var prop): {dr_var_mean:.3f} +/- {dr_var_se:.4f}")

    if abs(dr_var_mean - true_ate) < 3 * dr_var_se:
        _ok("DR unbiased with variable propensity")
    else:
        _warn(f"Variable propensity bias: {abs(dr_var_mean - true_ate) / dr_var_se:.1f} SE")
        passed = False

    return passed


# ---------------------------------------------------------------------------
# Test 2: Fixed propensity sweep
# ---------------------------------------------------------------------------


def test_propensity_sweep() -> bool:
    """Verify DR formula handles non-0.5 propensity correctly."""
    _header("Test 2: Propensity sweep (0.3, 0.5, 0.7)")
    passed = True

    rng = np.random.default_rng(123)
    n = 100_000
    true_ate = 3.0

    Y0 = 10.0 + rng.standard_normal(n)
    Y1 = 13.0 + rng.standard_normal(n)

    mu_hat_0 = np.full(n, 10.0)
    mu_hat_1 = np.full(n, 13.0)
    tau_hat = mu_hat_1 - mu_hat_0

    for prop_val in [0.3, 0.5, 0.7]:
        _subheader(f"Propensity = {prop_val}")
        propensity = np.full(n, prop_val)
        Z = rng.binomial(1, propensity).astype(float)
        Y_obs = np.where(Z, Y1, Y0)

        dr = compute_dr_pseudo_outcomes(Y_obs, Z, mu_hat_0, mu_hat_1, tau_hat, propensity)
        dr_mean = float(dr.mean())
        dr_se = float(dr.std() / np.sqrt(n))

        _info(f"DR mean: {dr_mean:.4f}, SE: {dr_se:.4f}, bias: {dr_mean - true_ate:.4f}")
        if abs(dr_mean - true_ate) < 3 * dr_se:
            _ok(f"Unbiased at propensity={prop_val}")
        else:
            _warn(f"Biased at propensity={prop_val}: {(dr_mean - true_ate) / dr_se:.1f} SE")
            passed = False

    return passed


# ---------------------------------------------------------------------------
# Test 3: DR variance scaling (documents the hurdle issue)
# ---------------------------------------------------------------------------


def test_dr_variance_hurdle() -> None:
    """Show DR pseudo-outcome variance for hurdle revenue vs continuous."""
    _header("Test 3: DR variance — continuous vs hurdle revenue")

    rng = np.random.default_rng(42)
    n = 50_000

    # Case A: Continuous outcome (like Alaa et al.)
    _subheader("Continuous outcome (no zero-inflation)")
    Y0_cont = 10.0 + rng.standard_normal(n)
    Y1_cont = 12.0 + rng.standard_normal(n)
    Z = rng.binomial(1, 0.5, n).astype(float)
    Y_obs_cont = np.where(Z, Y1_cont, Y0_cont)

    dr_cont = compute_dr_pseudo_outcomes(
        Y_obs_cont, Z,
        np.full(n, 10.0), np.full(n, 12.0), np.full(n, 2.0),
        np.full(n, 0.5),
    )
    _info(f"DR std:        {dr_cont.std():.3f}")
    _info(f"True CATE std: {(Y1_cont - Y0_cont).std():.3f}")
    _info(f"Ratio:         {dr_cont.std() / max((Y1_cont - Y0_cont).std(), 1e-10):.1f}x")

    # Case B: Hurdle revenue (zero-inflated, skewed)
    _subheader("Hurdle revenue (zero-inflated, skewed)")
    p0, p1 = 0.05, 0.06
    m0, m1 = 50.0, 55.0
    conv0 = rng.random(n) < p0
    conv1 = rng.random(n) < p1
    Y0_rev = np.where(conv0, np.exp(rng.normal(np.log(m0), 0.5, n)), 0.0)
    Y1_rev = np.where(conv1, np.exp(rng.normal(np.log(m1), 0.5, n)), 0.0)
    Y_obs_rev = np.where(Z, Y1_rev, Y0_rev)

    true_rpv0 = p0 * m0
    true_rpv1 = p1 * m1
    true_cate = true_rpv1 - true_rpv0

    dr_rev = compute_dr_pseudo_outcomes(
        Y_obs_rev, Z,
        np.full(n, true_rpv0), np.full(n, true_rpv1), np.full(n, true_cate),
        np.full(n, 0.5),
    )
    _info(f"DR std:        {dr_rev.std():.3f}")
    _info(f"True CATE:     {true_cate:.3f} (constant)")
    _info(f"DR std / CATE: {dr_rev.std() / max(abs(true_cate), 1e-10):.0f}x")
    _info("")
    _info("This ~100x ratio is why conformal calibration fails on hurdle")
    _info("revenue: the nonconformity scores are dominated by IPW noise,")
    _info("not by posterior miscalibration.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 60)
    print("  DR Pseudo-Outcome Validation")
    print("=" * 60)

    t0 = time.perf_counter()

    p1 = test_dr_unbiasedness()
    p2 = test_propensity_sweep()
    test_dr_variance_hurdle()

    _header("Summary")
    elapsed = time.perf_counter() - t0
    _info(f"Total time: {elapsed:.1f}s")
    _info(f"DR unbiasedness:   {'PASS' if p1 else 'FAIL'}")
    _info(f"Propensity sweep:  {'PASS' if p2 else 'FAIL'}")
    _info(f"Variance analysis: (informational — documents hurdle limitation)")

    if p1 and p2:
        _info("")
        _ok("All tests passed. DR pseudo-outcomes are validated.")
    else:
        _warn("Some tests failed.")


if __name__ == "__main__":
    main()
