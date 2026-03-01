"""Tests for the BCF model builder (binary and continuous variants).

MCMC-based tests — ``@pytest.mark.statistical``. Module-scoped fixtures
run one fit each, shared across all compilation tests in each section.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import arviz as az
import pytest

from pytyche.v2.bcf import fit_binary_bcf, fit_continuous_bcf, extract_binary_cates, extract_continuous_cates, _prepare_bcf_data
from tests.conftest import EXACT, BUSINESS
from pytyche.v2.analyze import SamplingConfig
from pytyche.v2.contracts import ObservedExperimentData
from pytyche.v2.generate_core import generate_v2_core
from pytyche.v2.generate_scenarios import reversal_scenario, heavy_tail_scenario, sparse_benefit_scenario, nonlinear_scenario


# ---------------------------------------------------------------------------
# Sampling config — minimal for compilation tests (shapes only, not accuracy)
# ---------------------------------------------------------------------------

_FAST_BCF = SamplingConfig(draws=200, tune=100, chains=2, cores=2, random_seed=42)


# ---------------------------------------------------------------------------
# Module-scoped fixture — single fit shared across all compilation tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reversal_binary_fit() -> tuple[az.InferenceData, ObservedExperimentData]:
    config, _meta = reversal_scenario(n_visitors=500, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed
    idata = fit_binary_bcf(observed, ["x1", "x2"], _FAST_BCF)
    return idata, observed


# ---------------------------------------------------------------------------
# Compilation tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_binary_bcf_produces_inference_data(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    assert isinstance(idata, az.InferenceData)


@pytest.mark.statistical
def test_binary_bcf_has_mu_tau_posteriors(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    posterior_vars = list(idata.posterior.data_vars)
    assert "mu" in posterior_vars
    assert "tau" in posterior_vars


@pytest.mark.statistical
def test_binary_bcf_posterior_shapes(reversal_binary_fit: tuple) -> None:
    idata, observed = reversal_binary_fit
    n_visitors = sum(v.n_visitors for v in observed.variants)
    chains = _FAST_BCF.chains
    draws = _FAST_BCF.draws

    mu_shape = idata.posterior["mu"].shape
    tau_shape = idata.posterior["tau"].shape

    assert mu_shape == (chains, draws, n_visitors)
    assert tau_shape == (chains, draws, n_visitors)


# ---------------------------------------------------------------------------
# Continuous BCF fixture — single fit shared across all continuous tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def continuous_fit() -> tuple[az.InferenceData, int]:
    config, _meta = heavy_tail_scenario(n_visitors=500, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    X, Z, Y_conv, Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    mask = Y_conv.astype(bool)
    X_conv, Z_conv = X[mask], Z[mask]
    Y_log = np.log(np.clip(Y_rev[mask], 1e-10, None))

    idata = fit_continuous_bcf(Y_log, X_conv, Z_conv, _FAST_BCF)
    return idata, len(Y_log)


# ---------------------------------------------------------------------------
# Continuous BCF compilation tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_continuous_bcf_produces_inference_data(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    assert isinstance(idata, az.InferenceData)


@pytest.mark.statistical
def test_continuous_bcf_has_mu_tau_sigma_posteriors(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    posterior_vars = list(idata.posterior.data_vars)
    assert "mu" in posterior_vars
    assert "tau" in posterior_vars
    assert "sigma" in posterior_vars


@pytest.mark.statistical
def test_continuous_bcf_posterior_shapes(continuous_fit: tuple) -> None:
    idata, n_converters = continuous_fit
    chains = _FAST_BCF.chains
    draws = _FAST_BCF.draws

    mu_shape = idata.posterior["mu"].shape
    tau_shape = idata.posterior["tau"].shape
    sigma_shape = idata.posterior["sigma"].shape

    assert mu_shape == (chains, draws, n_converters)
    assert tau_shape == (chains, draws, n_converters)
    assert sigma_shape == (chains, draws)


# ---------------------------------------------------------------------------
# Binary CATE extraction tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_binary_cates_shape(reversal_binary_fit: tuple) -> None:
    idata, observed = reversal_binary_fit
    n_visitors = sum(v.n_visitors for v in observed.variants)
    cates = extract_binary_cates(idata)
    assert cates.shape == (n_visitors,)


@pytest.mark.statistical
def test_binary_cates_probability_scale(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    cates = extract_binary_cates(idata)
    # Probability differences must lie in (-1, 1); raw logit-scale tau can be much larger
    assert np.all(cates > -1.0)
    assert np.all(cates < 1.0)


@pytest.mark.statistical
def test_binary_cates_not_raw_tau(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    raw_tau_mean = idata.posterior["tau"].values.mean(axis=(0, 1))
    cates = extract_binary_cates(idata)
    # extract_binary_cates applies invlogit transform — result must differ from raw tau mean
    assert not np.allclose(cates, raw_tau_mean)


# ---------------------------------------------------------------------------
# Continuous CATE extraction tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_continuous_cates_shape(continuous_fit: tuple) -> None:
    idata, n_converters = continuous_fit
    cates = extract_continuous_cates(idata)
    assert cates.shape == (n_converters,)


@pytest.mark.statistical
def test_continuous_cates_finite(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    cates = extract_continuous_cates(idata)
    assert np.all(np.isfinite(cates))


@pytest.mark.statistical
def test_continuous_cates_is_mean_tau(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    raw_tau_mean = idata.posterior["tau"].values.mean(axis=(0, 1))
    cates = extract_continuous_cates(idata)
    # Continuous CATEs are exactly the posterior mean of tau — no transform applied
    np.testing.assert_allclose(cates, raw_tau_mean, atol=EXACT)


# ---------------------------------------------------------------------------
# Recovery test infrastructure
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RecoveryFixture:
    """Pre-fitted BCF results for a scenario, with aligned truth.

    Attributes
    ----------
    idata:
        Posterior samples from fit_binary_bcf.
    cates:
        Estimated per-visitor CATEs from extract_binary_cates (probability scale).
    true_cates:
        Ground-truth CATEs in observed visitor order (control then treatment),
        recomputed from surfaces applied to the observed feature matrix.
    features:
        Feature matrix X in observed visitor order.
    treatment:
        Treatment indicator Z (0=control, 1=treatment).
    """

    idata: az.InferenceData
    cates: np.ndarray
    true_cates: np.ndarray
    features: np.ndarray
    treatment: np.ndarray


# Sampling config for recovery tests — more draws than compilation tests for
# accurate posterior means, but still bounded to stay within the 10-minute budget.
_RECOVERY_SAMPLING = SamplingConfig(draws=1000, tune=500, chains=2, cores=2, random_seed=42)


def _compute_true_cates_in_observed_order(
    config,
    observed: ObservedExperimentData,
) -> np.ndarray:
    """Compute truth CATEs aligned with the observed visitor concatenation order.

    The generator's assign_and_observe splits visitors via random indices so the
    observed DataFrame order (control then treatment) differs from the original
    feature matrix order that CalibrationTruth.cate_per_visitor uses.

    Solution: recompute truth CATEs by applying the config's surfaces to the
    observed-order feature matrix.  Surfaces are deterministic functions of
    features, so this is exact.

    Parameters
    ----------
    config:
        V2GeneratorConfig — provides metric_mode with p0_surface and p1_surface.
    observed:
        ObservedExperimentData — variants[0] is control, variants[1] is treatment.

    Returns
    -------
    np.ndarray
        Per-visitor true CATEs in observed order (control then treatment).
    """
    all_visitors = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )
    features_df = all_visitors[["x1", "x2"]]
    p0 = config.metric_mode.p0_surface.fn(features_df)
    p1 = config.metric_mode.p1_surface.fn(features_df)
    return (p1 - p0).astype(float)


# ---------------------------------------------------------------------------
# Recovery fixtures — one module-scoped fit per scenario
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reversal_recovery() -> RecoveryFixture:
    """Fit binary BCF on reversal_scenario and compute aligned truth CATEs."""
    config, _meta = reversal_scenario(n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    idata = fit_binary_bcf(observed, ["x1", "x2"], _RECOVERY_SAMPLING)
    cates = extract_binary_cates(idata)
    true_cates = _compute_true_cates_in_observed_order(config, observed)

    X, Z, _Y_conv, _Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    return RecoveryFixture(
        idata=idata,
        cates=cates,
        true_cates=true_cates,
        features=X,
        treatment=Z,
    )


@pytest.fixture(scope="module")
def sparse_benefit_recovery() -> RecoveryFixture:
    """Fit binary BCF on sparse_benefit_scenario and compute aligned truth CATEs."""
    config, _meta = sparse_benefit_scenario(n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    idata = fit_binary_bcf(observed, ["x1", "x2"], _RECOVERY_SAMPLING)
    cates = extract_binary_cates(idata)
    true_cates = _compute_true_cates_in_observed_order(config, observed)

    X, Z, _Y_conv, _Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    return RecoveryFixture(
        idata=idata,
        cates=cates,
        true_cates=true_cates,
        features=X,
        treatment=Z,
    )


@pytest.fixture(scope="module")
def nonlinear_recovery() -> RecoveryFixture:
    """Fit binary BCF on nonlinear_scenario and compute aligned truth CATEs."""
    config, _meta = nonlinear_scenario(n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    idata = fit_binary_bcf(observed, ["x1", "x2"], _RECOVERY_SAMPLING)
    cates = extract_binary_cates(idata)
    true_cates = _compute_true_cates_in_observed_order(config, observed)

    X, Z, _Y_conv, _Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    return RecoveryFixture(
        idata=idata,
        cates=cates,
        true_cates=true_cates,
        features=X,
        treatment=Z,
    )


# ---------------------------------------------------------------------------
# Task 4.1: Reversal recovery tests
# ---------------------------------------------------------------------------


class TestReversalRecovery:
    """BCF CATE recovery tests on the reversal scenario (S2 gate)."""

    @pytest.mark.statistical
    def test_rmse_within_business(self, reversal_recovery: RecoveryFixture) -> None:
        rmse = float(np.sqrt(np.mean(
            (reversal_recovery.cates - reversal_recovery.true_cates) ** 2
        )))
        assert rmse < BUSINESS, (
            f"RMSE {rmse:.4f} exceeds BUSINESS={BUSINESS}. "
            f"CATE range: estimated [{reversal_recovery.cates.min():.4f}, "
            f"{reversal_recovery.cates.max():.4f}], "
            f"true [{reversal_recovery.true_cates.min():.4f}, "
            f"{reversal_recovery.true_cates.max():.4f}]"
        )

    @pytest.mark.statistical
    def test_sign_accuracy(self, reversal_recovery: RecoveryFixture) -> None:
        sign_correct = (
            np.sign(reversal_recovery.cates) == np.sign(reversal_recovery.true_cates)
        )
        accuracy = float(sign_correct.mean())
        assert accuracy >= 0.70, (
            f"Sign accuracy {accuracy:.2f} < 0.70. "
            f"Correct: {sign_correct.sum()}/{len(sign_correct)}"
        )

    @pytest.mark.statistical
    def test_identifies_positive_and_negative(
        self, reversal_recovery: RecoveryFixture
    ) -> None:
        has_positive = bool(np.any(reversal_recovery.cates > 0))
        has_negative = bool(np.any(reversal_recovery.cates < 0))
        assert has_positive, (
            f"No positive CATE visitors identified. "
            f"CATE range: [{reversal_recovery.cates.min():.4f}, "
            f"{reversal_recovery.cates.max():.4f}]"
        )
        assert has_negative, (
            f"No negative CATE visitors identified. "
            f"CATE range: [{reversal_recovery.cates.min():.4f}, "
            f"{reversal_recovery.cates.max():.4f}]"
        )


# ---------------------------------------------------------------------------
# Task 4.2: Sparse benefit recovery tests
# ---------------------------------------------------------------------------


class TestSparseBenefitRecovery:
    """BCF CATE recovery tests on the sparse benefit scenario (S2 gate)."""

    @pytest.mark.statistical
    def test_rmse_within_business(
        self, sparse_benefit_recovery: RecoveryFixture
    ) -> None:
        rmse = float(np.sqrt(np.mean(
            (sparse_benefit_recovery.cates - sparse_benefit_recovery.true_cates) ** 2
        )))
        assert rmse < BUSINESS, (
            f"RMSE {rmse:.4f} exceeds BUSINESS={BUSINESS}. "
            f"CATE range: estimated [{sparse_benefit_recovery.cates.min():.4f}, "
            f"{sparse_benefit_recovery.cates.max():.4f}], "
            f"true [{sparse_benefit_recovery.true_cates.min():.4f}, "
            f"{sparse_benefit_recovery.true_cates.max():.4f}]"
        )


# ---------------------------------------------------------------------------
# Task 4.3: Nonlinear recovery tests
# ---------------------------------------------------------------------------


class TestNonlinearRecovery:
    """BCF CATE recovery tests on the nonlinear scenario (S2 gate)."""

    @pytest.mark.statistical
    def test_rmse_within_business(self, nonlinear_recovery: RecoveryFixture) -> None:
        rmse = float(np.sqrt(np.mean(
            (nonlinear_recovery.cates - nonlinear_recovery.true_cates) ** 2
        )))
        assert rmse < BUSINESS, (
            f"RMSE {rmse:.4f} exceeds BUSINESS={BUSINESS}. "
            f"CATE range: estimated [{nonlinear_recovery.cates.min():.4f}, "
            f"{nonlinear_recovery.cates.max():.4f}], "
            f"true [{nonlinear_recovery.true_cates.min():.4f}, "
            f"{nonlinear_recovery.true_cates.max():.4f}]"
        )
