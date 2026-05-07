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
    extract_cate_ci(idata, level, outcome) -> tuple[np.ndarray, np.ndarray]
"""

from __future__ import annotations

import dataclasses

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pymc_bart as pmb
from scipy.special import expit
from scipy.stats import spearmanr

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


def extract_cate_ci(
    idata: az.InferenceData,
    level: float = 0.90,
    outcome: str = "binary",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-visitor credible intervals for CATEs from the BCF posterior.

    For binary outcomes, CATEs are computed per sample on the probability
    scale (``invlogit(mu + tau) - invlogit(mu)``), then quantiles are taken
    across all samples.  This correctly propagates uncertainty through the
    nonlinear logit transform.

    For continuous outcomes, quantiles of raw ``tau`` are used directly
    (tau is already on the CATE scale).

    Parameters
    ----------
    idata:
        InferenceData from ``fit_binary_bcf`` or ``fit_continuous_bcf``.
    level:
        Credible interval level, e.g. 0.90 for 90% CI.
    outcome:
        ``"binary"`` (default) or ``"continuous"``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(lower, upper)`` — per-visitor CI bounds, each shape ``(n_visitors,)``.
        The interval ``[lower[i], upper[i]]`` covers the CATE for visitor ``i``
        at the requested credible level.
    """
    alpha = (1 - level) / 2
    if outcome == "binary":
        mu = idata.posterior["mu"].values      # (chains, draws, n_visitors)
        tau = idata.posterior["tau"].values
        cate_samples = expit(mu + tau) - expit(mu)  # (chains, draws, n_visitors)
        cate_flat = cate_samples.reshape(-1, cate_samples.shape[-1])  # (total_samples, n)
    else:  # continuous
        tau = idata.posterior["tau"].values
        cate_flat = tau.reshape(-1, tau.shape[-1])
    lower = np.quantile(cate_flat, alpha, axis=0)
    upper = np.quantile(cate_flat, 1 - alpha, axis=0)
    return lower, upper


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


# ---------------------------------------------------------------------------
# Group-level CATE evaluator
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GroupRecoveryResult:
    """Results from group-level CATE evaluation.

    Attributes
    ----------
    group_names:
        Sorted list of group labels (stringified).
    group_mean_estimated:
        Mapping from group name to mean estimated CATE for that group.
    group_mean_true:
        Mapping from group name to mean true CATE for that group.
    sign_accuracy:
        Fraction of groups where the estimated group-mean CATE has the
        correct sign (matches the true group-mean CATE sign).
    rank_correlation:
        Spearman rank correlation between estimated and true group means.
        For 2 groups, this is ±1.0 based on ordering agreement.
    """

    group_names: list[str]
    group_mean_estimated: dict[str, float]
    group_mean_true: dict[str, float]
    sign_accuracy: float
    rank_correlation: float


def evaluate_group_recovery(
    cate_estimates: np.ndarray,
    true_cates: np.ndarray,
    groups: np.ndarray,
) -> GroupRecoveryResult:
    """Evaluate group-level CATE recovery against generator truth.

    Groups are truth-defined (e.g., by x1 sign or benefit threshold) rather
    than discovered by the model.  This checks whether BCF recovers the
    planted heterogeneous effect structure at the group level.

    Parameters
    ----------
    cate_estimates:
        Per-visitor estimated CATEs, shape ``(n_visitors,)``.
    true_cates:
        Per-visitor true CATEs from generator, shape ``(n_visitors,)``.
    groups:
        Per-visitor group labels (integer or string), shape ``(n_visitors,)``.
        Labels are stringified internally.

    Returns
    -------
    GroupRecoveryResult
        Per-group mean CATEs, sign accuracy, and Spearman rank correlation.
    """
    unique_groups = sorted(set(str(g) for g in groups))
    est_means: dict[str, float] = {}
    true_means: dict[str, float] = {}
    for g in unique_groups:
        mask = np.array([str(x) == g for x in groups])
        est_means[g] = float(np.mean(cate_estimates[mask]))
        true_means[g] = float(np.mean(true_cates[mask]))

    # Sign accuracy: fraction of groups with correct estimated-mean sign
    n_correct = sum(
        1 for g in unique_groups
        if np.sign(est_means[g]) == np.sign(true_means[g])
    )
    sign_acc = n_correct / len(unique_groups)

    # Spearman rank correlation of group means
    est_vals = [est_means[g] for g in unique_groups]
    true_vals = [true_means[g] for g in unique_groups]
    if len(unique_groups) >= 3:
        rho, _ = spearmanr(est_vals, true_vals)
    else:
        # With 2 groups, rank correlation is determined by ordering agreement
        rho = 1.0 if (
            np.sign(est_vals[0] - est_vals[1]) == np.sign(true_vals[0] - true_vals[1])
        ) else -1.0

    return GroupRecoveryResult(
        group_names=unique_groups,
        group_mean_estimated=est_means,
        group_mean_true=true_means,
        sign_accuracy=sign_acc,
        rank_correlation=float(rho),
    )


# ---------------------------------------------------------------------------
# Hurdle BCF decomposition
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HurdleDecomposition:
    """Result of fit_hurdle_bcf — per-visitor decomposed RPV CATEs.

    All arrays are aligned to the FULL visitor set (n_total visitors,
    control then treatment). Non-converters have severity_cates = 0
    and their RPV contribution comes only from the conversion effect.

    Attributes
    ----------
    conversion_cates:
        Per-visitor conversion CATEs on the probability scale, shape (n_total,).
    severity_cates:
        Per-visitor severity CATEs on the log scale, shape (n_total,).
        Zero for non-converters; meaningful only for converters.
    rpv_cates:
        Composed RPV CATEs on the revenue scale, shape (n_total,).
        Computed from posterior samples: ``p1*sev1 - p0*sev0``.
    converter_mask:
        Boolean mask indicating observed converters, shape (n_total,).
    conversion_idata:
        Posterior samples from the conversion BCF.
    severity_idata:
        Posterior samples from the severity BCF (converters only).
    """

    conversion_cates: np.ndarray
    severity_cates: np.ndarray
    rpv_cates: np.ndarray
    converter_mask: np.ndarray
    conversion_idata: az.InferenceData
    severity_idata: az.InferenceData


def fit_hurdle_bcf(
    observed: ObservedExperimentData,
    feature_cols: list[str],
    sampling_config: SamplingConfig,
) -> HurdleDecomposition:
    """Fit independent conversion and severity BCFs and compose RPV CATEs.

    Runs two BCF models on the hurdle metric components:

    1. **Conversion BCF** (Bernoulli likelihood) — on all visitors.
    2. **Severity BCF** (Normal likelihood on log-revenue) — on converters only.

    RPV CATEs are composed from posterior samples:
    ``CATE_rpv[i] = p1[i] * sev1[i] - p0[i] * sev0[i]``

    For converters, sev0/sev1 come from the severity model posteriors.
    For non-converters, an approximation uses the population mean severity
    from the severity posterior.

    Parameters
    ----------
    observed:
        Validated experiment data with exactly 2 variants.
        ``variants[0]`` is control, ``variants[1]`` is treatment.
    feature_cols:
        Covariate column names from visitor DataFrames.
    sampling_config:
        MCMC sampling parameters shared by both BCF fits.

    Returns
    -------
    HurdleDecomposition
        Per-visitor decomposed RPV CATEs with posterior references.
    """
    # Step 1: Prepare data
    X, Z, Y_conv, Y_rev, _X_with_prop = _prepare_bcf_data(observed, feature_cols)
    n_total = len(X)
    mask = Y_conv.astype(bool)

    # Step 2: Fit conversion BCF on all visitors
    conv_idata = fit_binary_bcf(observed, feature_cols, sampling_config)

    # Step 3: Subset to converters and fit severity BCF
    X_conv = X[mask]
    Z_conv = Z[mask]
    Y_log = np.log(np.clip(Y_rev[mask], 1e-10, None))
    sev_idata = fit_continuous_bcf(Y_log, X_conv, Z_conv, sampling_config)

    # Step 4: Extract point-estimate CATEs
    conversion_cates = extract_binary_cates(conv_idata)  # (n_total,)

    severity_cates_conv = extract_continuous_cates(sev_idata)  # (n_converters,)
    severity_cates = np.zeros(n_total)
    severity_cates[mask] = severity_cates_conv

    # Step 5: Compose RPV CATEs from posterior samples
    mu_conv = conv_idata.posterior["mu"].values    # (chains, draws, n_total)
    tau_conv = conv_idata.posterior["tau"].values  # (chains, draws, n_total)
    mu_sev = sev_idata.posterior["mu"].values      # (chains, draws, n_conv)
    tau_sev = sev_idata.posterior["tau"].values    # (chains, draws, n_conv)
    # sigma is per-draw — shape (chains, draws). Expand for broadcasting.
    sigma_sev = sev_idata.posterior["sigma"].values[:, :, np.newaxis]  # (chains, draws, 1)

    # Per-sample conversion probabilities for ALL visitors
    p0 = expit(mu_conv)            # (chains, draws, n_total)
    p1 = expit(mu_conv + tau_conv)  # (chains, draws, n_total)

    # Per-sample expected severity on the REVENUE scale for CONVERTERS.
    # The severity BCF is Normal on log-revenue, so mu_sev estimates E[log(Y)|ctrl, x].
    # The generator uses mu_lognormal = log(m) - sigma^2/2 so that E[Y] = m.
    # To recover E[Y] from the posterior, apply the lognormal identity:
    #   E[Y|ctrl, x] = exp(mu_sev + sigma^2/2)
    # This corrects for the Jensen's inequality gap between exp(E[log(Y)]) and E[Y].
    sev0 = np.exp(mu_sev + 0.5 * sigma_sev**2)           # (chains, draws, n_conv)
    sev1 = np.exp(mu_sev + tau_sev + 0.5 * sigma_sev**2)  # (chains, draws, n_conv)

    # Compose RPV CATEs at converter positions
    p0_conv = p0[:, :, mask]   # (chains, draws, n_conv)
    p1_conv = p1[:, :, mask]   # (chains, draws, n_conv)
    rpv_samples_conv = p1_conv * sev1 - p0_conv * sev0  # (chains, draws, n_conv)

    # For non-converters: use population mean expected severity from the severity model
    mean_sev0 = float(sev0.mean())
    mean_sev1 = float(sev1.mean())
    non_mask = ~mask
    p0_non = p0[:, :, non_mask]  # (chains, draws, n_non_conv)
    p1_non = p1[:, :, non_mask]  # (chains, draws, n_non_conv)
    rpv_samples_non = p1_non * mean_sev1 - p0_non * mean_sev0

    # Assemble full RPV CATE array from posterior means
    rpv_cates = np.zeros(n_total)
    rpv_cates[mask] = rpv_samples_conv.mean(axis=(0, 1))
    rpv_cates[non_mask] = rpv_samples_non.mean(axis=(0, 1))

    return HurdleDecomposition(
        conversion_cates=conversion_cates,
        severity_cates=severity_cates,
        rpv_cates=rpv_cates,
        converter_mask=mask,
        conversion_idata=conv_idata,
        severity_idata=sev_idata,
    )
