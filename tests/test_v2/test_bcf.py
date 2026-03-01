"""Tests for the BCF model builder (binary and continuous variants).

MCMC-based tests — ``@pytest.mark.statistical``. Module-scoped fixtures
run one fit each, shared across all compilation tests in each section.
"""

from __future__ import annotations

import numpy as np
import arviz as az
import pytest

from pytyche.v2.bcf import fit_binary_bcf, fit_continuous_bcf, extract_binary_cates, extract_continuous_cates, _prepare_bcf_data
from tests.conftest import EXACT
from pytyche.v2.analyze import SamplingConfig
from pytyche.v2.contracts import ObservedExperimentData
from pytyche.v2.generate_core import generate_v2_core
from pytyche.v2.generate_scenarios import reversal_scenario, heavy_tail_scenario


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
