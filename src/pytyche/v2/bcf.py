"""BCF (Bayesian Causal Forest) model builder — spike implementation.

Provides ``fit_binary_bcf`` (Bernoulli likelihood) and ``fit_continuous_bcf``
(Normal likelihood) using PyMC-BART. Both follow the BCF paper (Hahn, Murray,
Carvalho 2020):

    mu = BART(X_with_propensity)   — prognostic component (200 trees)
    tau = BART(X)                  — treatment effect component (50 trees)

Binary:
    p   = invlogit(mu + tau * Z)
    Y   ~ Bernoulli(p)

Continuous (converters only, log-scale outcome):
    sigma ~ HalfNormal(1.5)
    Y_log ~ Normal(mu + tau * Z, sigma)

Propensity is fixed at 0.5 (balanced randomized design) and appended to
mu's feature matrix so the pattern is correct for future observational use.

Public API
----------
    fit_binary_bcf(observed, feature_cols, sampling_config) -> InferenceData
    fit_continuous_bcf(Y_log, X, Z, sampling_config) -> InferenceData
    extract_binary_cates(idata) -> np.ndarray
    extract_continuous_cates(idata) -> np.ndarray
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pymc_bart as pmb
from scipy.special import expit

from pytyche.v2.analyze import SamplingConfig
from pytyche.v2.contracts import ObservedExperimentData


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _prepare_bcf_data(
    observed: ObservedExperimentData,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned arrays from observed experiment data for BCF fitting.

    Concatenates variants in order (control first, treatment second) and
    builds treatment indicator Z, outcome arrays, and feature matrices.

    Parameters
    ----------
    observed:
        Validated experiment data with exactly 2 variants.
        ``variants[0]`` is control, ``variants[1]`` is treatment.
    feature_cols:
        Column names from visitor DataFrames to use as covariates X.

    Returns
    -------
    tuple of (X, Z, Y_conv, Y_rev, X_with_prop)
        X:           Feature matrix, shape (n_total, len(feature_cols)), float.
        Z:           Treatment indicator, shape (n_total,); 0=control, 1=treatment.
        Y_conv:      Binary conversion outcome, shape (n_total,), float.
        Y_rev:       Revenue outcome, shape (n_total,), float.
        X_with_prop: X with constant 0.5 propensity column appended,
                     shape (n_total, len(feature_cols) + 1).
    """
    all_visitors = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )
    X = all_visitors[feature_cols].values.astype(float)
    Z = np.concatenate([
        np.zeros(observed.variants[0].n_visitors),
        np.ones(observed.variants[1].n_visitors),
    ])
    Y_conv = all_visitors["converted"].values.astype(float)
    Y_rev = all_visitors["revenue"].values.astype(float)
    X_with_prop = np.column_stack([X, np.full(len(X), 0.5)])
    return X, Z, Y_conv, Y_rev, X_with_prop


# ---------------------------------------------------------------------------
# Binary BCF fitter
# ---------------------------------------------------------------------------


def fit_binary_bcf(
    observed: ObservedExperimentData,
    feature_cols: list[str],
    sampling_config: SamplingConfig,
) -> az.InferenceData:
    """Fit a binary BCF model (Bernoulli likelihood) to observed data.

    Builds a PyMC model with:
    - ``mu``: prognostic BART (200 trees, uses X + propensity column)
    - ``tau``: treatment effect BART (50 trees, uses X only)
    - ``p = invlogit(mu + tau * Z)``
    - ``y_obs ~ Bernoulli(p)``

    Parameters
    ----------
    observed:
        Validated experiment data with exactly 2 variants.
        ``variants[0]`` is control (Z=0), ``variants[1]`` is treatment (Z=1).
    feature_cols:
        Covariate column names from visitor DataFrames.
    sampling_config:
        MCMC sampling parameters (draws, tune, chains, cores, seed, sampler).

    Returns
    -------
    az.InferenceData
        Posterior samples including ``mu`` and ``tau`` BART variables.
        Shape per variable: (chains, draws, n_total_visitors).
    """
    X, Z, Y_conv, _Y_rev, X_with_prop = _prepare_bcf_data(observed, feature_cols)

    with pm.Model():
        mu = pmb.BART("mu", X=X_with_prop, Y=Y_conv, m=200)
        # Y=Z initializes tau's scale around treatment indicator range;
        # actual likelihood is defined by y_obs downstream.
        tau = pmb.BART("tau", X=X, Y=Z, m=50)
        p = pm.math.invlogit(mu + tau * Z)
        pm.Bernoulli("y_obs", p=p, observed=Y_conv)
        # PGBART handles all BART variables; nuts_sampler is not applicable.
        idata = pm.sample(
            draws=sampling_config.draws,
            tune=sampling_config.tune,
            chains=sampling_config.chains,
            cores=sampling_config.cores,
            random_seed=sampling_config.random_seed,
            step=[pmb.PGBART([mu, tau])],
        )

    return idata


# ---------------------------------------------------------------------------
# Continuous BCF fitter
# ---------------------------------------------------------------------------


def fit_continuous_bcf(
    Y_log: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    sampling_config: SamplingConfig,
) -> az.InferenceData:
    """Fit a continuous BCF model (Normal likelihood) on log-scale outcome.

    Intended for the severity component of a hurdle pipeline: fits on
    log-revenue of converters only (a caller-provided subset of visitors).
    The caller is responsible for subsetting X, Z, and Y_log to converters.

    Builds a PyMC model with:
    - ``mu``: prognostic BART (200 trees, uses X + propensity column)
    - ``tau``: treatment effect BART (50 trees, uses X only)
    - ``sigma ~ HalfNormal(1.5)``
    - ``y_obs ~ Normal(mu + tau * Z, sigma)``

    Parameters
    ----------
    Y_log:
        Log-scale outcome array, shape (n,). Typically ``log(revenue)`` for
        converters, clipped to avoid ``log(0)``.
    X:
        Feature matrix, shape (n, n_features), float.
    Z:
        Treatment indicator, shape (n,); 0=control, 1=treatment.
    sampling_config:
        MCMC sampling parameters (draws, tune, chains, cores, seed, sampler).

    Returns
    -------
    az.InferenceData
        Posterior samples including ``mu``, ``tau`` BART variables and scalar
        ``sigma``. Shape per BART variable: (chains, draws, n). Shape of
        sigma: (chains, draws).
    """
    X_with_prop = np.column_stack([X, np.full(len(X), 0.5)])

    with pm.Model():
        mu = pmb.BART("mu", X=X_with_prop, Y=Y_log, m=200)
        # Y=Z initializes tau's scale around treatment indicator range;
        # actual likelihood is defined by y_obs downstream.
        tau = pmb.BART("tau", X=X, Y=Z, m=50)
        sigma = pm.HalfNormal("sigma", sigma=1.5)
        pm.Normal("y_obs", mu=mu + tau * Z, sigma=sigma, observed=Y_log)
        # PGBART handles BART variables; NUTS handles sigma. nuts_sampler not forwarded.
        idata = pm.sample(
            draws=sampling_config.draws,
            tune=sampling_config.tune,
            chains=sampling_config.chains,
            cores=sampling_config.cores,
            random_seed=sampling_config.random_seed,
            step=[pmb.PGBART([mu, tau]), pm.NUTS([sigma])],
        )

    return idata


# ---------------------------------------------------------------------------
# CATE extractors
# ---------------------------------------------------------------------------


def extract_binary_cates(idata: az.InferenceData) -> np.ndarray:
    """Extract per-visitor CATEs on the probability scale from binary BCF.

    Computes the posterior mean of ``invlogit(mu + tau) - invlogit(mu)``
    across all chains and draws.  This gives the treatment effect as a
    change in conversion probability, not as a raw logit-scale difference.

    Parameters
    ----------
    idata:
        InferenceData from ``fit_binary_bcf``.  Must contain posterior
        variables ``mu`` and ``tau`` with shape ``(chains, draws, n_visitors)``.

    Returns
    -------
    np.ndarray
        Shape ``(n_visitors,)`` — posterior mean CATE per visitor on the
        probability scale.  Values lie in ``(-1, 1)``.
    """
    mu = idata.posterior["mu"].values    # (chains, draws, n_visitors)
    tau = idata.posterior["tau"].values  # (chains, draws, n_visitors)
    cate_samples = expit(mu + tau) - expit(mu)  # (chains, draws, n_visitors)
    return cate_samples.mean(axis=(0, 1))        # (n_visitors,)


def extract_continuous_cates(idata: az.InferenceData) -> np.ndarray:
    """Extract per-visitor CATEs on the log scale from continuous BCF.

    For the continuous model ``Y_log ~ Normal(mu + tau * Z, sigma)``, ``tau``
    directly represents the treatment effect on the log scale.  No additional
    transform is applied.

    Parameters
    ----------
    idata:
        InferenceData from ``fit_continuous_bcf``.  Must contain posterior
        variable ``tau`` with shape ``(chains, draws, n_converters)``.

    Returns
    -------
    np.ndarray
        Shape ``(n_converters,)`` — posterior mean CATE per converter on the
        log scale.
    """
    tau = idata.posterior["tau"].values  # (chains, draws, n_converters)
    return tau.mean(axis=(0, 1))         # (n_converters,)
