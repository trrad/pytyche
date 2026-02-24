"""
Tests for pytyche.models.binary — Beta-Binomial conversion rate model.

TDD: Tests written before production code.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest

from pytyche.contracts import BetaPrior, ExperimentData, VariantData
from pytyche.models.binary import fit_binary
from tests.conftest import RECOVERY, STATISTICAL
from tests.generators import make_binary_experiment

pytestmark = pytest.mark.statistical


# ---------------------------------------------------------------------------
# Sampling defaults for fast test runs
# ---------------------------------------------------------------------------

_TEST_SAMPLE_KWARGS = {
    "draws": 500,
    "tune": 300,
    "cores": 2,
    "chains": 2,
    "random_seed": 42,
}


# ---------------------------------------------------------------------------
# Test 1: Recovery test
# ---------------------------------------------------------------------------


class TestRecovery:
    """Posterior means recover planted conversion rates within RECOVERY tolerance."""

    @pytest.fixture(scope="class")
    def recovery_data(self) -> ExperimentData:
        return make_binary_experiment(
            n_control=1000, n_treat=1000, p_control=0.10, p_treat=0.15, seed=42
        )

    @pytest.fixture(scope="class")
    def recovery_idata(self, recovery_data: ExperimentData) -> az.InferenceData:
        return fit_binary(recovery_data, **_TEST_SAMPLE_KWARGS)

    def test_treatment_rate_recovered(
        self, recovery_idata: az.InferenceData
    ) -> None:
        post_mean = float(recovery_idata.posterior["p_treatment"].mean())
        assert abs(post_mean - 0.15) < RECOVERY, (
            f"p_treatment posterior mean {post_mean:.4f} not within {RECOVERY} of 0.15"
        )

    def test_control_rate_recovered(
        self, recovery_idata: az.InferenceData
    ) -> None:
        post_mean = float(recovery_idata.posterior["p_control"].mean())
        assert abs(post_mean - 0.10) < RECOVERY, (
            f"p_control posterior mean {post_mean:.4f} not within {RECOVERY} of 0.10"
        )


# ---------------------------------------------------------------------------
# Test 2: Convergence test
# ---------------------------------------------------------------------------


class TestConvergence:
    """MCMC chains converge: R-hat < 1.01 and ESS > 400 for all parameters."""

    @pytest.fixture(scope="class")
    def convergence_data(self) -> ExperimentData:
        return make_binary_experiment(
            n_control=1000, n_treat=1000, p_control=0.10, p_treat=0.15, seed=42
        )

    @pytest.fixture(scope="class")
    def convergence_idata(self, convergence_data: ExperimentData) -> az.InferenceData:
        return fit_binary(convergence_data, **_TEST_SAMPLE_KWARGS)

    def test_rhat_below_threshold(
        self, convergence_idata: az.InferenceData
    ) -> None:
        # Check free parameters only; deterministic transforms can have
        # near-zero variance (e.g. expected_loss near 0) yielding NaN r_hat.
        p_vars = [v for v in convergence_idata.posterior.data_vars if v.startswith("p_")]
        summary = az.summary(convergence_idata, var_names=p_vars)
        rhat_values = summary["r_hat"]
        for param, rhat in rhat_values.items():
            assert rhat < 1.01, f"R-hat for {param} = {rhat:.4f} >= 1.01"

    def test_ess_above_threshold(
        self, convergence_idata: az.InferenceData
    ) -> None:
        p_vars = [v for v in convergence_idata.posterior.data_vars if v.startswith("p_")]
        summary = az.summary(convergence_idata, var_names=p_vars)
        ess_values = summary["ess_bulk"]
        for param, ess in ess_values.items():
            assert ess > 400, f"ESS for {param} = {ess:.0f} <= 400"


# ---------------------------------------------------------------------------
# Test 3: Conjugate known-answer
# ---------------------------------------------------------------------------


class TestConjugateKnownAnswer:
    """With Beta(1,1) prior and known data, posterior mean matches analytic answer."""

    @pytest.fixture(scope="class")
    def conjugate_idata(self) -> az.InferenceData:
        # Single-variant experiment: 1000 visitors, 50 conversions
        # Beta(1,1) + Binomial(1000, 50) -> Beta(51, 951)
        # Posterior mean = 51 / (51 + 951) = 51 / 1002 ≈ 0.05090
        import pandas as pd

        visitors = pd.DataFrame(
            {
                "visitor_id": [f"v{i}" for i in range(1000)],
                "experiment_id": "conjugate-test",
                "variant": "sole_variant",
                "converted": [1] * 50 + [0] * 950,
                "revenue": [0.0] * 1000,
                "orders_count": [1] * 50 + [0] * 950,
                "sessions_count": [1] * 1000,
            }
        )
        variant = VariantData(
            name="sole_variant",
            visitors=visitors,
            n_visitors=1000,
            n_conversions=50,
            total_revenue=0.0,
        )
        data = ExperimentData(
            experiment_id="conjugate-test",
            metric="conversion_rate",
            variants=[variant],
        )
        prior = BetaPrior(a=1, b=1)
        return fit_binary(data, prior=prior, **_TEST_SAMPLE_KWARGS)

    def test_posterior_mean_matches_analytic(
        self, conjugate_idata: az.InferenceData
    ) -> None:
        expected = 51.0 / 1002.0  # ≈ 0.05090
        post_mean = float(conjugate_idata.posterior["p_sole_variant"].mean())
        assert abs(post_mean - expected) < STATISTICAL, (
            f"Posterior mean {post_mean:.5f} not within {STATISTICAL} "
            f"of analytic {expected:.5f}"
        )


# ---------------------------------------------------------------------------
# Test 4: Loss ordering
# ---------------------------------------------------------------------------


class TestLossOrdering:
    """When treatment is clearly better, expected loss for treatment < control."""

    @pytest.fixture(scope="class")
    def loss_data(self) -> ExperimentData:
        return make_binary_experiment(
            n_control=2000, n_treat=2000, p_control=0.05, p_treat=0.20, seed=42
        )

    @pytest.fixture(scope="class")
    def loss_idata(self, loss_data: ExperimentData) -> az.InferenceData:
        return fit_binary(loss_data, **_TEST_SAMPLE_KWARGS)

    def test_treatment_loss_less_than_control(
        self, loss_idata: az.InferenceData
    ) -> None:
        loss_treatment = float(
            loss_idata.posterior["expected_loss_treatment"].mean()
        )
        loss_control = float(
            loss_idata.posterior["expected_loss_control"].mean()
        )
        assert loss_treatment < loss_control, (
            f"Expected loss treatment ({loss_treatment:.5f}) should be "
            f"< control ({loss_control:.5f})"
        )


# ---------------------------------------------------------------------------
# Test 5: Compare-to-control vs best-of-rest
# ---------------------------------------------------------------------------


class TestComparisonMethods:
    """Both comparison methods run and produce distinct deterministic names."""

    @pytest.fixture(scope="class")
    def method_data(self) -> ExperimentData:
        return make_binary_experiment(
            n_control=500, n_treat=500, p_control=0.10, p_treat=0.12, seed=42
        )

    @pytest.fixture(scope="class")
    def ctc_idata(self, method_data: ExperimentData) -> az.InferenceData:
        return fit_binary(
            method_data,
            comparison_method="compare_to_control",
            **_TEST_SAMPLE_KWARGS,
        )

    @pytest.fixture(scope="class")
    def bor_idata(self, method_data: ExperimentData) -> az.InferenceData:
        return fit_binary(
            method_data,
            comparison_method="best_of_rest",
            **_TEST_SAMPLE_KWARGS,
        )

    def test_compare_to_control_produces_trace(
        self, ctc_idata: az.InferenceData
    ) -> None:
        var_names = list(ctc_idata.posterior.data_vars)
        assert any("reluplift" in v for v in var_names), (
            f"No reluplift variable found in compare_to_control trace. "
            f"Variables: {var_names}"
        )

    def test_best_of_rest_produces_trace(
        self, bor_idata: az.InferenceData
    ) -> None:
        var_names = list(bor_idata.posterior.data_vars)
        assert any("reluplift" in v for v in var_names), (
            f"No reluplift variable found in best_of_rest trace. "
            f"Variables: {var_names}"
        )

    def test_different_deterministic_names(
        self, ctc_idata: az.InferenceData, bor_idata: az.InferenceData
    ) -> None:
        ctc_vars = set(ctc_idata.posterior.data_vars)
        bor_vars = set(bor_idata.posterior.data_vars)
        # The reluplift deterministic names should differ between the two methods
        ctc_lifts = {v for v in ctc_vars if "reluplift" in v}
        bor_lifts = {v for v in bor_vars if "reluplift" in v}
        assert ctc_lifts != bor_lifts, (
            f"Expected different reluplift variable names between methods. "
            f"compare_to_control: {ctc_lifts}, best_of_rest: {bor_lifts}"
        )
