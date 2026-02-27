"""
Multi-seed calibration tests for pytyche Bayesian models.

These tests exercise the run_calibration harness against the real MCMC models
(fit_binary, fit_revenue) across multiple seeds and sample sizes. They verify
that the models produce well-calibrated credible intervals and recover true
parameters within tolerance.

All tests are marked @pytest.mark.slow — skip with: pytest -m "not slow"
"""

from __future__ import annotations

from typing import Any

import arviz as az
import pytest

from pytyche.contracts import ExperimentData
from pytyche.models.binary import fit_binary
from pytyche.models.revenue import fit_revenue
from tests.generators import make_binary_experiment, make_revenue_experiment
from tests.recovery import run_calibration

pytestmark = [pytest.mark.slow, pytest.mark.statistical]


# ---------------------------------------------------------------------------
# MCMC sampling parameters — small for speed, sufficient for calibration
# ---------------------------------------------------------------------------

_MCMC_KWARGS = {
    "draws": 1000,
    "tune": 500,
    "cores": 1,
    "chains": 2,
}


# ---------------------------------------------------------------------------
# Helpers: wrap models and generators for the calibration harness
# ---------------------------------------------------------------------------


def _derive_seed(data: ExperimentData) -> int:
    """Derive a deterministic integer seed from the experiment ID."""
    return hash(data.experiment_id) % (2**31)


def _binary_model_fn(data: ExperimentData) -> dict[str, Any]:
    """Model function wrapping fit_binary for the calibration harness."""
    seed = _derive_seed(data)
    idata = fit_binary(data, random_seed=seed, **_MCMC_KWARGS)

    # Point estimate: posterior mean of p_treatment
    estimate = float(idata.posterior["p_treatment"].mean())

    # Credible intervals on p_treatment
    hdi_95 = az.hdi(idata, hdi_prob=0.95)["p_treatment"].values
    hdi_80 = az.hdi(idata, hdi_prob=0.80)["p_treatment"].values

    assert data.ground_truth is not None
    true_value = data.ground_truth["p_treat"]

    return {
        "estimate": estimate,
        "ci_95_low": float(hdi_95[0]),
        "ci_95_high": float(hdi_95[1]),
        "ci_80_low": float(hdi_80[0]),
        "ci_80_high": float(hdi_80[1]),
        "true_value": true_value,
    }


def _binary_generator_fn(n: int, seed: int) -> ExperimentData:
    """Generator function wrapping make_binary_experiment."""
    return make_binary_experiment(
        n_control=n // 2,
        n_treat=n - n // 2,
        p_control=0.10,
        p_treat=0.15,
        seed=seed,
    )


def _revenue_model_fn(data: ExperimentData) -> dict[str, Any]:
    """Model function wrapping fit_revenue for the calibration harness."""
    seed = _derive_seed(data)
    idata = fit_revenue(data, random_seed=seed, **_MCMC_KWARGS)

    # Point estimate: posterior mean of psi_control (conversion rate)
    estimate = float(idata.posterior["psi_control"].mean())

    # Credible intervals on psi_control
    hdi_95 = az.hdi(idata, hdi_prob=0.95)["psi_control"].values
    hdi_80 = az.hdi(idata, hdi_prob=0.80)["psi_control"].values

    assert data.ground_truth is not None
    true_value = data.ground_truth["conv_rate"]

    return {
        "estimate": estimate,
        "ci_95_low": float(hdi_95[0]),
        "ci_95_high": float(hdi_95[1]),
        "ci_80_low": float(hdi_80[0]),
        "ci_80_high": float(hdi_80[1]),
        "true_value": true_value,
    }


def _revenue_generator_fn(n: int, seed: int) -> ExperimentData:
    """Generator function wrapping make_revenue_experiment."""
    return make_revenue_experiment(
        n=n,
        conv_rate=0.30,
        aov_median=50.0,
        aov_sigma=0.5,
        seed=seed,
        noise="clean",
    )


# ---------------------------------------------------------------------------
# Calibration tests
# ---------------------------------------------------------------------------


class TestBinaryCalibration:
    """Multi-seed calibration of fit_binary via the run_calibration harness."""

    def test_binary_model_calibrated(self) -> None:
        """Binary model credible intervals are well-calibrated across seeds."""
        result = run_calibration(
            model_fn=_binary_model_fn,
            generator_fn=_binary_generator_fn,
            n_runs=20,
            sample_sizes=[500, 2000],
        )
        # run_calibration asserts internally (coverage_95 >= 0.85, mean_error < RECOVERY).
        # If we reach here, the model passed calibration.
        for n in [500, 2000]:
            assert n in result
            assert result[n]["coverage_95"] >= 0.85
            assert result[n]["mean_error"] < 0.1


class TestRevenueCalibration:
    """Multi-seed calibration of fit_revenue via the run_calibration harness."""

    def test_revenue_model_calibrated(self) -> None:
        """Revenue model credible intervals are well-calibrated across seeds."""
        result = run_calibration(
            model_fn=_revenue_model_fn,
            generator_fn=_revenue_generator_fn,
            n_runs=20,
            sample_sizes=[500, 2000],
        )
        # run_calibration asserts internally (coverage_95 >= 0.85, mean_error < RECOVERY).
        # If we reach here, the model passed calibration.
        for n in [500, 2000]:
            assert n in result
            assert result[n]["coverage_95"] >= 0.85
            assert result[n]["mean_error"] < 0.1
