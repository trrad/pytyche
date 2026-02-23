"""
Tests for pytyche.models.revenue — HurdleLogNormal revenue model.

TDD: Tests written before production code.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest

from pytyche.models.revenue import fit_revenue
from tests.conftest import BUSINESS, NUMERICAL, RECOVERY
from tests.generators import make_revenue_experiment


# ---------------------------------------------------------------------------
# Sampling defaults for fast test runs
# ---------------------------------------------------------------------------

_TEST_SAMPLE_KWARGS = {
    "draws": 500,
    "tune": 300,
    "cores": 1,
    "chains": 2,
    "random_seed": 42,
}


# ---------------------------------------------------------------------------
# Test 1: Recovery of conversion rate
# ---------------------------------------------------------------------------


class TestConversionRateRecovery:
    """Posterior mean of psi_control recovers the planted conversion rate."""

    @pytest.fixture(scope="class")
    def recovery_data(self):
        return make_revenue_experiment(
            n=2000, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="clean"
        )

    @pytest.fixture(scope="class")
    def recovery_idata(self, recovery_data) -> az.InferenceData:
        return fit_revenue(recovery_data, **_TEST_SAMPLE_KWARGS)

    def test_psi_control_recovered(self, recovery_idata: az.InferenceData) -> None:
        post_mean = float(recovery_idata.posterior["psi_control"].mean())
        assert abs(post_mean - 0.30) < RECOVERY, (
            f"psi_control posterior mean {post_mean:.4f} not within {RECOVERY} of 0.30"
        )


# ---------------------------------------------------------------------------
# Test 2: Recovery of log-AOV
# ---------------------------------------------------------------------------


class TestLogAOVRecovery:
    """Posterior mean of mu_control recovers the planted log-AOV."""

    @pytest.fixture(scope="class")
    def recovery_data(self):
        return make_revenue_experiment(
            n=2000, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="clean"
        )

    @pytest.fixture(scope="class")
    def recovery_idata(self, recovery_data) -> az.InferenceData:
        return fit_revenue(recovery_data, **_TEST_SAMPLE_KWARGS)

    def test_mu_control_recovered(self, recovery_idata: az.InferenceData) -> None:
        true_mu = np.log(50.0)  # ln(50) ~ 3.912
        post_mean = float(recovery_idata.posterior["mu_control"].mean())
        assert abs(post_mean - true_mu) < RECOVERY, (
            f"mu_control posterior mean {post_mean:.4f} not within {RECOVERY} of {true_mu:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 3: Decomposition consistency (rpv = psi * severity)
# ---------------------------------------------------------------------------


class TestDecompositionConsistency:
    """RPV = psi * severity holds exactly in posterior samples."""

    @pytest.fixture(scope="class")
    def decomp_data(self):
        return make_revenue_experiment(
            n=2000, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="clean"
        )

    @pytest.fixture(scope="class")
    def decomp_idata(self, decomp_data) -> az.InferenceData:
        return fit_revenue(decomp_data, **_TEST_SAMPLE_KWARGS)

    def test_rpv_equals_psi_times_severity(self, decomp_idata: az.InferenceData) -> None:
        rpv_samples = decomp_idata.posterior["rpv_control"].values.flatten()
        psi_samples = decomp_idata.posterior["psi_control"].values.flatten()
        severity_samples = decomp_idata.posterior["severity_control"].values.flatten()
        np.testing.assert_allclose(
            rpv_samples, psi_samples * severity_samples, atol=NUMERICAL
        )


# ---------------------------------------------------------------------------
# Test 4: Frequency + severity decomposition
# ---------------------------------------------------------------------------


class TestFrequencySeverityDecomposition:
    """With identical variants, frequency and severity effects are near zero."""

    @pytest.fixture(scope="class")
    def decomp_data(self):
        return make_revenue_experiment(
            n=2000, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="clean"
        )

    @pytest.fixture(scope="class")
    def decomp_idata(self, decomp_data) -> az.InferenceData:
        return fit_revenue(decomp_data, **_TEST_SAMPLE_KWARGS)

    def test_frequency_effect_near_zero(self, decomp_idata: az.InferenceData) -> None:
        freq_effect = float(
            decomp_idata.posterior["frequency_effect_treatment_vs_control"].mean()
        )
        assert abs(freq_effect) < BUSINESS, (
            f"frequency_effect posterior mean {freq_effect:.4f} not within {BUSINESS} of 0.0"
        )

    def test_severity_effect_near_zero(self, decomp_idata: az.InferenceData) -> None:
        sev_effect = float(
            decomp_idata.posterior["severity_effect_treatment_vs_control"].mean()
        )
        assert abs(sev_effect) < BUSINESS, (
            f"severity_effect posterior mean {sev_effect:.4f} not within {BUSINESS} of 0.0"
        )


# ---------------------------------------------------------------------------
# Test 5: Convergence
# ---------------------------------------------------------------------------


class TestConvergence:
    """MCMC chains converge: R-hat < 1.01 and ESS > 400 for free parameters."""

    @pytest.fixture(scope="class")
    def convergence_data(self):
        return make_revenue_experiment(
            n=2000, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="clean"
        )

    @pytest.fixture(scope="class")
    def convergence_idata(self, convergence_data) -> az.InferenceData:
        # More draws/tune than the default test kwargs to ensure convergence
        # diagnostics pass reliably for the 6-parameter HurdleLogNormal model.
        convergence_kwargs = {
            **_TEST_SAMPLE_KWARGS,
            "draws": 1000,
            "tune": 500,
        }
        return fit_revenue(convergence_data, **convergence_kwargs)

    def test_rhat_below_threshold(self, convergence_idata: az.InferenceData) -> None:
        free_params = [
            v
            for v in convergence_idata.posterior.data_vars
            if v.startswith(("psi_", "mu_", "sigma_"))
        ]
        summary = az.summary(convergence_idata, var_names=free_params)
        rhat_values = summary["r_hat"]
        for param, rhat in rhat_values.items():
            assert rhat < 1.01, f"R-hat for {param} = {rhat:.4f} >= 1.01"

    def test_ess_above_threshold(self, convergence_idata: az.InferenceData) -> None:
        free_params = [
            v
            for v in convergence_idata.posterior.data_vars
            if v.startswith(("psi_", "mu_", "sigma_"))
        ]
        summary = az.summary(convergence_idata, var_names=free_params)
        ess_values = summary["ess_bulk"]
        for param, ess in ess_values.items():
            assert ess > 400, f"ESS for {param} = {ess:.0f} <= 400"


# ---------------------------------------------------------------------------
# Test 6: Prior predictive sanity
# ---------------------------------------------------------------------------


class TestPriorPredictive:
    """Prior predictive RPV is positive and in a plausible range."""

    def test_prior_predictive_rpv_plausible(self) -> None:
        import pymc as pm

        from pytyche.contracts import RevenuePrior

        prior = RevenuePrior(psi_a=1, psi_b=1, mu_mean=3.0, mu_sd=2.0, sigma_sd=1.5)

        with pm.Model():
            psi = pm.Beta("psi_control", alpha=prior.psi_a, beta=prior.psi_b)
            mu = pm.Normal("mu_control", mu=prior.mu_mean, sigma=prior.mu_sd)
            sigma = pm.HalfNormal("sigma_control", sigma=prior.sigma_sd)

            import pytensor.tensor as pt

            severity = pm.Deterministic(
                "severity_control", pt.exp(mu + sigma**2 / 2)
            )
            pm.Deterministic("rpv_control", psi * severity)

            prior_pred = pm.sample_prior_predictive(draws=100, random_seed=42)

        rpv_samples = prior_pred.prior["rpv_control"].values.flatten()
        # Use median — the prior has heavy right tails (lognormal severity)
        # so the mean is dominated by extreme draws. The median is a more
        # stable sanity check that priors aren't degenerate.
        median_rpv = float(np.median(rpv_samples))
        assert median_rpv > 0, f"Prior predictive median RPV {median_rpv} should be positive"
        assert median_rpv < 10000, (
            f"Prior predictive median RPV {median_rpv} should be < 10000 (degenerate priors)"
        )
