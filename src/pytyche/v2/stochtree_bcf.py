"""BCF via StochTree — independent hurdle decomposition (Phase 1).

Port of ``bcf.py`` from PyMC-BART to StochTree's XBART/MCMC sampler.
Same public contract: binary conversion BCF + continuous severity BCF,
composed into RPV CATEs via the hurdle decomposition.

StochTree differences from PyMC-BART:
- GFR (grow-from-root) warmstart gives faster convergence than PGBART.
- Albert-Chib probit data augmentation for binary outcomes (no PGBART).
- C++ XBART sampler: much faster per-iteration, better mixing.
- Posterior stored as forest containers, not ArviZ InferenceData.

Public API
----------
    fit_binary_bcf_st(X, Z, Y_conv, propensity, config) -> BinaryBCFResult
    fit_continuous_bcf_st(Y_log, X, Z, propensity, config) -> ContinuousBCFResult
    fit_hurdle_bcf_st(observed, feature_cols, config) -> HurdleDecomposition
    StochTreeBCFConfig — sampling parameters
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from stochtree import BCFModel
from stochtree.hurdle_bcf import HurdleBCFModel

from pytyche.v2.contracts import ObservedExperimentData


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class StochTreeBCFConfig:
    """Sampling configuration for StochTree BCF.

    Attributes
    ----------
    num_gfr:
        Number of GFR (grow-from-root) warmstart iterations. These are fast
        exploratory samples that initialize tree structure.
    num_burnin:
        Number of MCMC burn-in iterations after GFR warmstart.
    num_mcmc:
        Number of MCMC samples to retain for posterior inference.
    num_trees_mu:
        Number of trees in the prognostic (mu) forest.
    num_trees_tau:
        Number of trees in the treatment effect (tau) forest.
    random_seed:
        Seed for reproducibility.
    """

    num_gfr: int = 10
    num_burnin: int = 100
    num_mcmc: int = 100
    num_trees_mu: int = 200
    num_trees_tau: int = 50
    random_seed: int = 42

    def __post_init__(self) -> None:
        for name in ("num_gfr", "num_burnin", "num_mcmc",
                      "num_trees_mu", "num_trees_tau"):
            val = getattr(self, name)
            if not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val}")


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BinaryBCFResult:
    """Result from binary (probit) BCF fit via StochTree.

    Attributes
    ----------
    model:
        Fitted BCFModel instance with posterior forests.
    mu_hat:
        Prognostic predictions, shape (n, num_mcmc). Probit scale.
    tau_hat:
        Treatment effect predictions, shape (n, num_mcmc). Probit scale.
    n_obs:
        Number of observations.
    """

    model: BCFModel
    mu_hat: np.ndarray
    tau_hat: np.ndarray
    n_obs: int


@dataclasses.dataclass(frozen=True)
class ContinuousBCFResult:
    """Result from continuous (Gaussian) BCF fit via StochTree.

    Attributes
    ----------
    model:
        Fitted BCFModel instance with posterior forests.
    mu_hat:
        Prognostic predictions, shape (n, num_mcmc).
    tau_hat:
        Treatment effect predictions, shape (n, num_mcmc).
    sigma2_samples:
        Global variance samples, shape (num_mcmc,).
    y_bar:
        Mean of the outcome used for standardization.
    y_std:
        Std of the outcome used for standardization.
    n_obs:
        Number of observations.
    """

    model: BCFModel
    mu_hat: np.ndarray
    tau_hat: np.ndarray
    sigma2_samples: np.ndarray
    y_bar: float
    y_std: float
    n_obs: int


@dataclasses.dataclass(frozen=True)
class HurdleDecompositionST:
    """Result of fit_hurdle_bcf_st — per-visitor decomposed RPV CATEs.

    All arrays are aligned to the FULL visitor set (n_total visitors,
    control then treatment).

    Attributes
    ----------
    conversion_cates:
        Per-visitor conversion CATEs on the probability scale, shape (n_total,).
    severity_cates:
        Per-visitor severity CATEs on the log scale, shape (n_total,).
        Zero for non-converters.
    rpv_cates:
        Composed RPV CATEs on the revenue scale, shape (n_total,).
    conv_revenue_cates:
        Conversion-channel CATEs on the revenue scale: (p1-p0)*m0, in $/visitor.
        Shape (n_total,).
    aov_revenue_cates:
        AOV-channel CATEs on the revenue scale: p1*(m1-m0), in $/visitor.
        Shape (n_total,).
    converter_mask:
        Boolean mask indicating observed converters, shape (n_total,).
    binary_result:
        Posterior from the conversion BCF.
    continuous_result:
        Posterior from the severity BCF (converters only).
    wall_clock_seconds:
        Total fit time in seconds.
    """

    conversion_cates: np.ndarray
    severity_cates: np.ndarray
    rpv_cates: np.ndarray
    conv_revenue_cates: np.ndarray
    aov_revenue_cates: np.ndarray
    converter_mask: np.ndarray
    binary_result: BinaryBCFResult
    continuous_result: ContinuousBCFResult
    wall_clock_seconds: float


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _prepare_bcf_data(
    observed: ObservedExperimentData,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract aligned arrays from observed experiment data for BCF fitting.

    Returns (X, Z, Y_conv, Y_rev, propensity).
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
    # Balanced randomized design: constant propensity
    propensity = np.full(len(X), 0.5)
    return X, Z, Y_conv, Y_rev, propensity


# ---------------------------------------------------------------------------
# Binary BCF (probit)
# ---------------------------------------------------------------------------


def fit_binary_bcf_st(
    X: np.ndarray,
    Z: np.ndarray,
    Y_conv: np.ndarray,
    propensity: np.ndarray,
    config: StochTreeBCFConfig,
) -> BinaryBCFResult:
    """Fit a binary BCF model using StochTree's probit data augmentation.

    Uses Albert-Chib latent variable approach: Y_binary maps to a latent
    continuous variable via probit link. The BCF mu/tau forests operate on
    the probit scale. CATEs are extracted as Phi(mu + tau) - Phi(mu).

    Parameters
    ----------
    X : shape (n, p)
        Feature matrix.
    Z : shape (n,)
        Treatment indicator (0/1).
    Y_conv : shape (n,)
        Binary conversion outcome (0/1).
    propensity : shape (n,)
        Known propensity scores.
    config :
        Sampling configuration.
    """
    bcf = BCFModel()
    bcf.sample(
        X_train=X,
        Z_train=Z,
        y_train=Y_conv,
        propensity_train=propensity,
        num_gfr=config.num_gfr,
        num_burnin=config.num_burnin,
        num_mcmc=config.num_mcmc,
        general_params={
            "probit_outcome_model": True,
            "sample_sigma2_global": False,
            "adaptive_coding": True,
            "random_seed": config.random_seed,
        },
        prognostic_forest_params={
            "num_trees": config.num_trees_mu,
            "alpha": 0.95,
            "beta": 2.0,
        },
        treatment_effect_forest_params={
            "num_trees": config.num_trees_tau,
            "alpha": 0.75,
            "beta": 3.0,
        },
    )

    # Extract posterior predictions on probit scale
    # mu_hat_train shape: (n, num_samples) where num_samples depends on
    # keep_gfr/keep_burnin settings (default: only MCMC retained)
    mu_hat = np.squeeze(bcf.mu_hat_train)
    tau_hat = np.squeeze(bcf.tau_hat_train)

    # Ensure 2D: (n, num_samples)
    if mu_hat.ndim == 1:
        mu_hat = mu_hat[:, np.newaxis]
        tau_hat = tau_hat[:, np.newaxis]

    return BinaryBCFResult(
        model=bcf,
        mu_hat=mu_hat,
        tau_hat=tau_hat,
        n_obs=len(X),
    )


# ---------------------------------------------------------------------------
# Continuous BCF (Gaussian)
# ---------------------------------------------------------------------------


def fit_continuous_bcf_st(
    Y_log: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    propensity: np.ndarray,
    config: StochTreeBCFConfig,
) -> ContinuousBCFResult:
    """Fit a continuous BCF model on log-scale outcome via StochTree.

    Parameters
    ----------
    Y_log : shape (n,)
        Log-transformed positive outcome (e.g., log(revenue) for converters).
    X : shape (n, p)
        Feature matrix.
    Z : shape (n,)
        Treatment indicator (0/1).
    propensity : shape (n,)
        Known propensity scores.
    config :
        Sampling configuration.
    """
    bcf = BCFModel()
    bcf.sample(
        X_train=X,
        Z_train=Z,
        y_train=Y_log,
        propensity_train=propensity,
        num_gfr=config.num_gfr,
        num_burnin=config.num_burnin,
        num_mcmc=config.num_mcmc,
        general_params={
            "sample_sigma2_global": True,
            "adaptive_coding": True,
            "random_seed": config.random_seed,
        },
        prognostic_forest_params={
            "num_trees": config.num_trees_mu,
            "alpha": 0.95,
            "beta": 2.0,
        },
        treatment_effect_forest_params={
            "num_trees": config.num_trees_tau,
            "alpha": 0.75,
            "beta": 3.0,
        },
    )

    mu_hat = np.squeeze(bcf.mu_hat_train)
    tau_hat = np.squeeze(bcf.tau_hat_train)
    sigma2_samples = np.array(bcf.global_var_samples)

    if mu_hat.ndim == 1:
        mu_hat = mu_hat[:, np.newaxis]
        tau_hat = tau_hat[:, np.newaxis]

    return ContinuousBCFResult(
        model=bcf,
        mu_hat=mu_hat,
        tau_hat=tau_hat,
        sigma2_samples=sigma2_samples,
        y_bar=float(bcf.y_bar),
        y_std=float(bcf.y_std),
        n_obs=len(X),
    )


# ---------------------------------------------------------------------------
# CATE extractors
# ---------------------------------------------------------------------------


def extract_binary_cates_st(result: BinaryBCFResult) -> np.ndarray:
    """Extract per-visitor CATEs on the probability scale from probit BCF.

    Computes mean of [Phi(mu + tau) - Phi(mu)] across posterior samples.
    StochTree standardizes the probit latent variable (y_bar = Phi^-1(base_rate),
    y_std = 1.0), so mu_hat is on the standardized scale. We undo that here
    before applying the normal CDF.
    """
    # mu_hat, tau_hat: (n, num_samples) on standardized probit scale
    y_bar = result.model.y_bar
    y_std = result.model.y_std
    mu_probit = (result.mu_hat - y_bar) / y_std
    tau_probit = result.tau_hat / y_std
    cate_samples = norm.cdf(mu_probit + tau_probit) - norm.cdf(mu_probit)
    return cate_samples.mean(axis=1)


def extract_continuous_cates_st(result: ContinuousBCFResult) -> np.ndarray:
    """Extract per-visitor CATEs on the log scale from continuous BCF.

    StochTree de-standardizes mu_hat and tau_hat internally, so tau_hat
    is already on the original log-revenue scale.
    """
    return result.tau_hat.mean(axis=1)


def extract_binary_cate_ci_st(
    result: BinaryBCFResult,
    level: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-visitor credible intervals for binary CATEs."""
    alpha = (1 - level) / 2
    y_bar = result.model.y_bar
    y_std = result.model.y_std
    mu_probit = (result.mu_hat - y_bar) / y_std
    tau_probit = result.tau_hat / y_std
    cate_samples = norm.cdf(mu_probit + tau_probit) - norm.cdf(mu_probit)
    lower = np.quantile(cate_samples, alpha, axis=1)
    upper = np.quantile(cate_samples, 1 - alpha, axis=1)
    return lower, upper


# ---------------------------------------------------------------------------
# Hurdle BCF decomposition
# ---------------------------------------------------------------------------


def fit_hurdle_bcf_st(
    observed: ObservedExperimentData,
    feature_cols: list[str],
    config: StochTreeBCFConfig,
) -> HurdleDecompositionST:
    """Fit independent conversion and severity BCFs via StochTree.

    Same decomposition as ``bcf.fit_hurdle_bcf`` but using StochTree backend:
    1. Binary BCF (probit) for conversion on all visitors.
    2. Continuous BCF (Gaussian) for log-severity on converters only.
    3. Compose RPV CATEs from posterior samples.

    Parameters
    ----------
    observed:
        Validated experiment data with exactly 2 variants.
    feature_cols:
        Covariate column names.
    config:
        StochTree sampling configuration.
    """
    start = time.time()

    # Step 1: Prepare data
    X, Z, Y_conv, Y_rev, propensity = _prepare_bcf_data(observed, feature_cols)
    n_total = len(X)
    mask = Y_conv.astype(bool)

    # Step 2: Fit conversion BCF on all visitors
    binary_result = fit_binary_bcf_st(X, Z, Y_conv, propensity, config)

    # Step 3: Subset to converters and fit severity BCF
    X_conv = X[mask]
    Z_conv = Z[mask]
    prop_conv = propensity[mask]
    Y_log = np.log(np.clip(Y_rev[mask], 1e-10, None))
    continuous_result = fit_continuous_bcf_st(Y_log, X_conv, Z_conv, prop_conv, config)

    # Step 4: Extract point-estimate CATEs
    conversion_cates = extract_binary_cates_st(binary_result)

    severity_cates_conv = extract_continuous_cates_st(continuous_result)
    severity_cates = np.zeros(n_total)
    severity_cates[mask] = severity_cates_conv

    # Step 5: Compose RPV CATEs from posterior samples
    #
    # Conversion probabilities from probit model.
    # StochTree standardizes the probit latent variable:
    #   y_bar = Phi^-1(base_rate), y_std = 1.0
    #   mu_hat is returned on the standardized scale: mu_centered + y_bar
    # To get correct probabilities we undo standardization:
    #   p0[i,s] = Phi((mu_conv[i,s] - y_bar) / y_std)
    #   p1[i,s] = Phi((mu_conv[i,s] - y_bar) / y_std + tau_conv[i,s] / y_std)
    mu_conv = binary_result.mu_hat       # (n_total, num_samples_conv)
    tau_conv = binary_result.tau_hat      # (n_total, num_samples_conv)
    y_bar_conv = binary_result.model.y_bar
    y_std_conv = binary_result.model.y_std
    mu_probit = (mu_conv - y_bar_conv) / y_std_conv
    tau_probit = tau_conv / y_std_conv
    p0 = norm.cdf(mu_probit)                    # (n_total, num_samples_conv)
    p1 = norm.cdf(mu_probit + tau_probit)       # (n_total, num_samples_conv)

    # Severity on revenue scale from continuous model.
    # StochTree de-standardizes mu_hat and tau_hat internally:
    #   mu_hat = mu_raw * y_std + y_bar  (original log-revenue scale)
    #   tau_hat = tau_raw * y_std         (original log-revenue scale)
    # But global_var_samples stays on standardized scale.
    mu_sev = continuous_result.mu_hat    # (n_conv, num_samples_sev)
    tau_sev = continuous_result.tau_hat   # (n_conv, num_samples_sev)
    y_std = continuous_result.y_std
    sigma2_std = continuous_result.sigma2_samples  # standardized scale

    # De-standardize sigma^2 to original log-revenue scale
    sigma2_orig = sigma2_std * y_std * y_std  # (num_samples_sev,)

    # Lognormal identity: E[Y] = exp(mu_log + sigma^2/2)
    # mu_sev and tau_sev are already on original log-revenue scale
    sev0 = np.exp(mu_sev + 0.5 * sigma2_orig[np.newaxis, :])
    sev1 = np.exp(mu_sev + tau_sev + 0.5 * sigma2_orig[np.newaxis, :])

    # Number of posterior samples may differ between conversion and severity.
    # Use the minimum for RPV composition.
    n_samples = min(p0.shape[1], sev0.shape[1])

    # Compose RPV CATEs at converter positions
    p0_conv = p0[mask, :n_samples]    # (n_conv, n_samples)
    p1_conv = p1[mask, :n_samples]    # (n_conv, n_samples)
    sev0_s = sev0[:, :n_samples]      # (n_conv, n_samples)
    sev1_s = sev1[:, :n_samples]      # (n_conv, n_samples)
    rpv_samples_conv = p1_conv * sev1_s - p0_conv * sev0_s

    # For non-converters: use population mean expected severity
    mean_sev0 = float(sev0_s.mean())
    mean_sev1 = float(sev1_s.mean())
    non_mask = ~mask
    p0_non = p0[non_mask, :n_samples]
    p1_non = p1[non_mask, :n_samples]
    rpv_samples_non = p1_non * mean_sev1 - p0_non * mean_sev0

    # Assemble full RPV CATE array from posterior means
    rpv_cates = np.zeros(n_total)
    rpv_cates[mask] = rpv_samples_conv.mean(axis=1)
    rpv_cates[non_mask] = rpv_samples_non.mean(axis=1)

    # Revenue-scale channel decomposition ($/visitor)
    # Conversion channel: (p1-p0)*m0 — revenue lift from converting more visitors
    # AOV channel: p1*(m1-m0) — revenue lift from higher spend per converter
    conv_rev_samples_conv = (p1_conv - p0_conv) * sev0_s
    aov_rev_samples_conv = p1_conv * (sev1_s - sev0_s)

    conv_rev_samples_non = (p1_non - p0_non) * mean_sev0
    aov_rev_samples_non = p1_non * (mean_sev1 - mean_sev0)

    conv_revenue_cates = np.zeros(n_total)
    conv_revenue_cates[mask] = conv_rev_samples_conv.mean(axis=1)
    conv_revenue_cates[non_mask] = conv_rev_samples_non.mean(axis=1)

    aov_revenue_cates = np.zeros(n_total)
    aov_revenue_cates[mask] = aov_rev_samples_conv.mean(axis=1)
    aov_revenue_cates[non_mask] = aov_rev_samples_non.mean(axis=1)

    elapsed = time.time() - start

    return HurdleDecompositionST(
        conversion_cates=conversion_cates,
        severity_cates=severity_cates,
        rpv_cates=rpv_cates,
        conv_revenue_cates=conv_revenue_cates,
        aov_revenue_cates=aov_revenue_cates,
        converter_mask=mask,
        binary_result=binary_result,
        continuous_result=continuous_result,
        wall_clock_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Joint hurdle BCF result container
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class JointHurdleResult:
    """Result from the joint hurdle BCF model (HurdleBCFModel).

    Holds the fitted model and key metadata for downstream access.
    Separate from ``BinaryBCFResult`` / ``ContinuousBCFResult`` because
    the joint model produces interleaved binary + continuous samples from
    a single sampler — there is no independent sub-model to reference.

    Attributes
    ----------
    model:
        Fitted HurdleBCFModel instance with posterior arrays attached.
    n_obs:
        Number of observations the model was fit on.
    num_gfr:
        Number of GFR iterations used (= burn-in boundary).
    num_mcmc:
        Number of retained MCMC samples.
    """

    model: HurdleBCFModel
    n_obs: int
    num_gfr: int
    num_mcmc: int


# ---------------------------------------------------------------------------
# Joint hurdle BCF decomposition
# ---------------------------------------------------------------------------


def fit_hurdle_bcf_joint_st(
    observed: ObservedExperimentData,
    feature_cols: list[str],
    config: StochTreeBCFConfig,
) -> HurdleDecompositionST:
    """Fit a joint hurdle BCF via HurdleBCFModel and return decomposed CATEs.

    Uses a single two-forest model with shared hurdle vector leaves
    [mu_binary, mu_continuous] rather than two independent BCF fits.
    Both channels are sampled jointly, capturing cross-channel correlations
    in tree structure.

    The returned ``HurdleDecompositionST`` uses the same schema as
    ``fit_hurdle_bcf_st`` so callers can treat both interchangeably.
    ``binary_result`` and ``continuous_result`` are ``None`` because there
    are no independent sub-model posteriors; the joint model is stored in
    ``binary_result`` as a ``JointHurdleResult``.

    Parameters
    ----------
    observed:
        Validated experiment data with exactly 2 variants.
    feature_cols:
        Covariate column names present in the visitor DataFrames.
    config:
        StochTree sampling configuration.  ``num_burnin`` is ignored — the
        joint model has no post-GFR burn-in phase; GFR samples serve as
        warm-up and ``num_mcmc`` samples are retained.

    Notes
    -----
    CATE extraction differs from the independent model in two ways:

    1. No standardization to undo.  The joint model operates on raw
       probit (binary channel) and raw log-revenue (continuous channel)
       scales.  ``mu_binary_samples`` and ``tau_binary_samples`` are
       directly on the probit scale; ``mu_cont_samples`` and
       ``tau_cont_samples`` are on the log-revenue scale.

    2. ``tau_binary_samples`` and ``tau_cont_samples`` are the RAW forest
       predictions before Z-masking.  They represent the treatment effect
       for ALL units.  The counterfactual treated probability for unit i
       is therefore ``Phi(mu_b[i] + tau_b[i])`` regardless of Z[i].
    """
    start = time.time()

    # Step 1: Prepare data (all visitors, both variants)
    X, Z, Y_conv, Y_rev, propensity = _prepare_bcf_data(observed, feature_cols)
    n_total = len(X)
    mask = Y_conv.astype(bool)

    # Step 2: Fit joint model
    model = HurdleBCFModel()
    model.sample(
        X_train=X,
        Z_train=Z,
        y_train=Y_rev,
        pi_train=propensity,
        num_trees_mu=config.num_trees_mu,
        num_trees_tau=config.num_trees_tau,
        alpha_mu=0.95,
        beta_mu=2.0,
        alpha_tau=0.25,
        beta_tau=3.0,
        num_gfr=config.num_gfr,
        num_mcmc=config.num_mcmc,
        random_seed=config.random_seed,
    )

    # Step 3: Discard GFR warm-up — only retain MCMC samples
    burn_in = model.num_gfr

    mu_b = model.mu_binary_samples[:, burn_in:]   # (n, S)
    mu_c = model.mu_cont_samples[:, burn_in:]      # (n, S)
    tau_b = model.tau_binary_samples[:, burn_in:]  # (n, S) — raw tau, all units
    tau_c = model.tau_cont_samples[:, burn_in:]    # (n, S) — raw tau, all units
    s2 = model.sigma2_samples[burn_in:]            # (S,)

    # Step 4: Derive conversion probabilities
    # Adaptive coding: b0=-0.5 (control), b1=+0.5 (treated).
    # mu_b is the midpoint; tau_b is the treatment effect parameter.
    b0, b1 = -0.5, 0.5
    p0 = norm.cdf(mu_b + b0 * tau_b)               # (n, S)
    p1 = norm.cdf(mu_b + b1 * tau_b)               # (n, S)

    # Step 5: Expected severity from lognormal identity E[Y] = exp(mu + sigma^2/2)
    # mu_c and tau_c are on the log-revenue scale; s2 is the continuous channel
    # variance (already on the original log-revenue scale — no de-standardization).
    sev0 = np.exp(mu_c + b0 * tau_c + s2[np.newaxis, :] / 2.0)  # (n, S)
    sev1 = np.exp(mu_c + b1 * tau_c + s2[np.newaxis, :] / 2.0)  # (n, S)

    # Step 6: Compute per-visitor posterior mean CATEs
    rpv_cates = (p1 * sev1 - p0 * sev0).mean(axis=1)

    conversion_cates = (p1 - p0).mean(axis=1)
    severity_cates = tau_c.mean(axis=1)                      # log scale

    conv_revenue_cates = ((p1 - p0) * sev0).mean(axis=1)    # $/visitor
    aov_revenue_cates = (p1 * (sev1 - sev0)).mean(axis=1)   # $/visitor

    elapsed = time.time() - start

    joint_result = JointHurdleResult(
        model=model,
        n_obs=n_total,
        num_gfr=model.num_gfr,
        num_mcmc=model.num_mcmc,
    )

    return HurdleDecompositionST(
        conversion_cates=conversion_cates,
        severity_cates=severity_cates,
        rpv_cates=rpv_cates,
        conv_revenue_cates=conv_revenue_cates,
        aov_revenue_cates=aov_revenue_cates,
        converter_mask=mask,
        binary_result=joint_result,  # type: ignore[arg-type]
        continuous_result=None,      # type: ignore[arg-type]
        wall_clock_seconds=elapsed,
    )
