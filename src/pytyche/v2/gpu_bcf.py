"""GPU BCF via bartz — two-forest Bayesian Causal Forest on GPU.

Phases 1-3 of the GPU BCF plan: continuous, probit, and composed hurdle BCF.
Uses bartz's JAX-based BART sampler with a custom two-forest MCMC loop.

Architecture
------------
BCF needs two forests (mu: prognostic, tau: treatment effect) with interleaved
sweeps — bartz's ``step()`` does a single-forest sweep, so we build a custom
loop calling ``step_trees()`` twice per iteration with residual replacement.

The tau forest uses bartz's ``error_scale`` / ``prec_scale`` mechanism to
implement basis-weighted sufficient statistics:
    - error_scale = 1/|basis| → prec_scale = basis² = 0.25 (adaptive coding)
    - resid = raw_residual / basis → weighted sums give Σ(r·h) and Σ(h²)

Public API
----------
    fit_continuous_bcf_gpu(X, Z, y, propensity, config) -> ContinuousGPUBCFResult
    fit_binary_bcf_gpu(X, Z, y_binary, propensity, config) -> BinaryGPUBCFResult
    fit_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config) -> dict
    GPUBCFConfig — sampling parameters
"""

from __future__ import annotations

import dataclasses
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import replace
from jax import lax, random
from scipy.stats import norm as sp_norm

from bartz import prepcovars
from bartz.grove import evaluate_forest
from bartz.mcmcstep import init, make_p_nonterminal
from bartz.mcmcstep._step import step_error_cov_inv, step_trees
from bartz.jaxext import truncated_normal_onesided


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GPUBCFConfig:
    """Sampling configuration for GPU BCF via bartz.

    Attributes
    ----------
    num_burnin:
        Number of MCMC burn-in iterations (discarded).
    num_mcmc:
        Number of MCMC samples to retain for posterior inference.
    num_trees_mu:
        Number of trees in the prognostic (mu) forest.
    num_trees_tau:
        Number of trees in the treatment effect (tau) forest.
    max_depth:
        Maximum tree depth (controls p_nonterminal array length).
    alpha_mu / beta_mu:
        Tree prior hyperparameters for mu forest.
    alpha_tau / beta_tau:
        Tree prior hyperparameters for tau forest (tighter = more regularized).
    num_cuts:
        Number of quantile-based split cutpoints per covariate.
    random_seed:
        Seed for JAX PRNG.
    """

    num_burnin: int = 200
    num_mcmc: int = 200
    num_trees_mu: int = 200
    num_trees_tau: int = 50
    max_depth: int = 6
    alpha_mu: float = 0.95
    beta_mu: float = 2.0
    alpha_tau: float = 0.75
    beta_tau: float = 3.0
    num_cuts: int = 100
    random_seed: int = 42


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ContinuousGPUBCFResult:
    """Result from continuous GPU BCF."""

    mu_samples: np.ndarray  # (n, num_mcmc) prognostic predictions (standardized)
    tau_samples: np.ndarray  # (n, num_mcmc) treatment effects (standardized)
    sigma2_samples: np.ndarray  # (num_mcmc,) error variance (standardized)
    y_bar: float
    y_std: float
    wall_clock_seconds: float


@dataclasses.dataclass(frozen=True)
class BinaryGPUBCFResult:
    """Result from binary (probit) GPU BCF."""

    mu_samples: np.ndarray  # (n, num_mcmc) prognostic predictions (probit scale)
    tau_samples: np.ndarray  # (n, num_mcmc) treatment effects (probit scale)
    wall_clock_seconds: float


# ---------------------------------------------------------------------------
# Data preprocessing
# ---------------------------------------------------------------------------


def _preprocess_covariates(
    X: np.ndarray, num_cuts: int = 100
) -> tuple[jax.Array, jax.Array]:
    """Quantilize and bin covariates for bartz.

    Returns (X_binned, max_split) with X_binned shape (p, n).
    """
    X_t = jnp.asarray(X.T, dtype=jnp.float32)  # bartz wants (p, n)
    splits, max_split = prepcovars.quantilized_splits_from_matrix(X_t, num_cuts)
    X_binned = prepcovars.bin_predictors(X_t, splits)
    return X_binned, max_split


def _compute_basis(Z: np.ndarray) -> np.ndarray:
    """Adaptive coding basis: b0=-0.5 (control), b1=+0.5 (treated)."""
    b0, b1 = -0.5, 0.5
    return np.where(Z > 0.5, b1, b0).astype(np.float32)


# ---------------------------------------------------------------------------
# Phase 1: Continuous BCF
# ---------------------------------------------------------------------------


def fit_continuous_bcf_gpu(
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    propensity: np.ndarray,
    config: GPUBCFConfig,
) -> ContinuousGPUBCFResult:
    """Fit continuous-outcome BCF on GPU via bartz.

    Two-forest MCMC: mu (prognostic) + tau (treatment effect) with
    basis-weighted sufficient statistics via prec_scale.

    Parameters
    ----------
    X : (n, p) covariate matrix
    Z : (n,) treatment indicator (0/1)
    y : (n,) continuous outcome
    propensity : (n,) propensity scores (unused by bartz, reserved for interface compat)
    config : GPUBCFConfig
    """
    start = time.time()
    n = X.shape[0]
    basis = _compute_basis(Z)

    # Standardize outcome
    y_bar = float(y.mean())
    y_std = float(y.std())
    y_scaled = ((y - y_bar) / y_std).astype(np.float32)

    # Preprocess covariates
    X_binned, max_split = _preprocess_covariates(X, config.num_cuts)

    # Initialize mu and tau forests (copy inputs — init() donates buffers)
    X_mu, ms_mu = jnp.array(X_binned), jnp.array(max_split)
    X_tau, ms_tau = jnp.array(X_binned), jnp.array(max_split)
    mu_state = _init_mu_forest(X_mu, ms_mu, y_scaled, n, config)
    tau_state = _init_tau_forest(X_tau, ms_tau, y_scaled, basis, n, config)

    # Run custom two-forest MCMC loop
    mu_samples, tau_samples, sigma2_samples = _run_continuous_bcf_loop(
        mu_state, tau_state, y_scaled, basis, config,
    )

    elapsed = time.time() - start
    return ContinuousGPUBCFResult(
        mu_samples=mu_samples,
        tau_samples=tau_samples,
        sigma2_samples=sigma2_samples,
        y_bar=y_bar,
        y_std=y_std,
        wall_clock_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Phase 2: Binary (probit) BCF
# ---------------------------------------------------------------------------


def fit_binary_bcf_gpu(
    X: np.ndarray,
    Z: np.ndarray,
    y_binary: np.ndarray,
    propensity: np.ndarray,
    config: GPUBCFConfig,
) -> BinaryGPUBCFResult:
    """Fit binary BCF (Albert-Chib probit) on GPU via bartz.

    Parameters
    ----------
    X : (n, p) covariate matrix
    Z : (n,) treatment indicator (0/1)
    y_binary : (n,) binary outcome (bool or 0/1)
    propensity : (n,) propensity scores (reserved for interface compat)
    config : GPUBCFConfig
    """
    start = time.time()
    n = X.shape[0]
    basis = _compute_basis(Z)

    X_binned, max_split = _preprocess_covariates(X, config.num_cuts)
    y_bool = np.asarray(y_binary, dtype=bool)

    # Initialize latent z for probit: +0.5 for y=True, -0.5 for y=False
    z_init = np.where(y_bool, 0.5, -0.5).astype(np.float32)

    # Initialize mu and tau forests as continuous (float32 z)
    # We handle probit z-sampling ourselves in the custom loop.
    # Copy inputs — init() donates buffers.
    X_mu, ms_mu = jnp.array(X_binned), jnp.array(max_split)
    X_tau, ms_tau = jnp.array(X_binned), jnp.array(max_split)
    mu_state = _init_mu_forest_binary(X_mu, ms_mu, z_init, n, config)
    tau_state = _init_tau_forest_binary(X_tau, ms_tau, z_init, basis, n, config)

    # Run probit BCF loop
    mu_samples, tau_samples = _run_binary_bcf_loop(
        mu_state, tau_state, y_bool, basis, config,
    )

    elapsed = time.time() - start
    return BinaryGPUBCFResult(
        mu_samples=mu_samples,
        tau_samples=tau_samples,
        wall_clock_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Phase 3: Composed hurdle BCF
# ---------------------------------------------------------------------------


def fit_hurdle_bcf_gpu(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    propensity: np.ndarray,
    config: GPUBCFConfig,
) -> dict:
    """Fit independent hurdle BCF (binary + continuous) on GPU.

    Same decomposition as stochtree_bcf.fit_hurdle_bcf_st:
    1. Binary BCF (probit) for conversion on all visitors.
    2. Continuous BCF (Gaussian) for log-severity on converters only.
    3. Compose RPV CATEs from posterior samples.

    Returns dict matching _fit_bcf interface:
        rpv_cates: (n,) posterior mean
        rpv_cate_samples: (n, S) full posterior
    """
    n_total = len(X)
    Y_conv = (Y_rev > 0).astype(bool)
    converter_mask = Y_conv

    # 1. Binary BCF on all visitors
    binary_result = fit_binary_bcf_gpu(X, Z, Y_conv, propensity, config)

    # 2. Continuous BCF on converters only (log-revenue)
    mask = converter_mask
    X_conv = X[mask]
    Z_conv = Z[mask]
    prop_conv = propensity[mask]
    Y_log = np.log(np.clip(Y_rev[mask], 1e-10, None)).astype(np.float32)
    continuous_result = fit_continuous_bcf_gpu(
        X_conv, Z_conv, Y_log, prop_conv, config,
    )

    # 3. Compose RPV CATEs from posterior samples
    return _compose_hurdle_cates(
        binary_result, continuous_result, mask, n_total,
    )


def _compose_hurdle_cates(
    binary_result: BinaryGPUBCFResult,
    continuous_result: ContinuousGPUBCFResult,
    converter_mask: np.ndarray,
    n_total: int,
) -> dict:
    """Compose RPV CATEs from independent binary + continuous BCF results.

    Matches stochtree_bcf composition logic (lines 452-527).
    """
    b0, b1 = -0.5, 0.5

    # Conversion probabilities from probit posterior
    # mu_samples / tau_samples are on probit (latent z) scale
    mu_b = binary_result.mu_samples  # (n_total, S)
    tau_b = binary_result.tau_samples  # (n_total, S)
    p0 = sp_norm.cdf(mu_b + b0 * tau_b)
    p1 = sp_norm.cdf(mu_b + b1 * tau_b)

    # Expected severity from continuous posterior (log-revenue scale)
    mu_c = continuous_result.mu_samples  # (n_conv, S)
    tau_c = continuous_result.tau_samples  # (n_conv, S)
    sigma2 = continuous_result.sigma2_samples  # (S,)
    # De-standardize to original log-revenue scale
    y_std = continuous_result.y_std
    y_bar = continuous_result.y_bar
    mu_c_orig = mu_c * y_std + y_bar
    tau_c_orig = tau_c * y_std
    sigma2_orig = sigma2 * y_std * y_std

    # Lognormal E[Y] = exp(mu + sigma²/2)
    sev0 = np.exp(mu_c_orig + b0 * tau_c_orig + 0.5 * sigma2_orig[np.newaxis, :])
    sev1 = np.exp(mu_c_orig + b1 * tau_c_orig + 0.5 * sigma2_orig[np.newaxis, :])

    n_samples = min(p0.shape[1], sev0.shape[1])

    # Compose RPV at converter positions
    p0_conv = p0[converter_mask, :n_samples]
    p1_conv = p1[converter_mask, :n_samples]
    sev0_s = sev0[:, :n_samples]
    sev1_s = sev1[:, :n_samples]
    rpv_samples_conv = p1_conv * sev1_s - p0_conv * sev0_s

    # Non-converters: use population mean severity
    mean_sev0 = float(sev0_s.mean())
    mean_sev1 = float(sev1_s.mean())
    non_mask = ~converter_mask
    p0_non = p0[non_mask, :n_samples]
    p1_non = p1[non_mask, :n_samples]
    rpv_samples_non = p1_non * mean_sev1 - p0_non * mean_sev0

    # Assemble full arrays
    rpv_cate_samples = np.zeros((n_total, n_samples))
    rpv_cate_samples[converter_mask] = rpv_samples_conv
    rpv_cate_samples[non_mask] = rpv_samples_non

    return {
        "rpv_cates": rpv_cate_samples.mean(axis=1),
        "rpv_cate_samples": rpv_cate_samples,
    }


# ---------------------------------------------------------------------------
# Forest initialization helpers
# ---------------------------------------------------------------------------


def _sigma2_prior_params(
    y_scaled: np.ndarray,
) -> tuple[float, float]:
    """Compute inverse-gamma prior params for error variance.

    Uses the BART default: place 90% prior mass below the marginal variance.
    df=3, scale chosen so P(sigma² < var(y)) ≈ 0.9.
    """
    df = 3.0
    # With standardized y, var(y) ≈ 1.0
    # scale = 2 * beta where IG(alpha, beta) with alpha = df/2
    # For standardized y: scale ≈ df (places prior mean at 1.0)
    scale = df
    return df, scale


def _init_mu_forest(
    X_binned: jax.Array,
    max_split: jax.Array,
    y_scaled: np.ndarray,
    n: int,
    config: GPUBCFConfig,
):
    """Initialize prognostic (mu) forest state for continuous outcome."""
    df, scale = _sigma2_prior_params(y_scaled)
    return init(
        X=X_binned,
        y=jnp.asarray(y_scaled, dtype=jnp.float32),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=config.num_trees_mu,
        p_nonterminal=make_p_nonterminal(config.max_depth, config.alpha_mu, config.beta_mu),
        leaf_prior_cov_inv=jnp.float32(config.num_trees_mu),
        error_cov_df=jnp.float32(df),
        error_cov_scale=jnp.float32(scale),
    )


def _init_tau_forest(
    X_binned: jax.Array,
    max_split: jax.Array,
    y_scaled: np.ndarray,
    basis: np.ndarray,
    n: int,
    config: GPUBCFConfig,
):
    """Initialize treatment effect (tau) forest state for continuous outcome.

    Uses error_scale = 1/|basis| so prec_scale = basis², enabling
    basis-weighted sufficient statistics in the tree stepping.
    """
    df, scale = _sigma2_prior_params(y_scaled)
    error_scale = (1.0 / np.abs(basis)).astype(np.float32)

    # Tau leaf prior: tighter than mu (more regularization on treatment effects)
    # Prior variance = 1/(num_trees * leaf_prior_cov_inv), so larger inv = tighter
    leaf_prior_inv = float(config.num_trees_tau) * 4.0

    return init(
        X=X_binned,
        y=jnp.asarray(y_scaled, dtype=jnp.float32),  # placeholder for shape
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=config.num_trees_tau,
        p_nonterminal=make_p_nonterminal(config.max_depth, config.alpha_tau, config.beta_tau),
        leaf_prior_cov_inv=jnp.float32(leaf_prior_inv),
        error_cov_df=jnp.float32(df),
        error_cov_scale=jnp.float32(scale),
        error_scale=jnp.asarray(error_scale),
    )


def _init_mu_forest_binary(
    X_binned: jax.Array,
    max_split: jax.Array,
    z_init: np.ndarray,
    n: int,
    config: GPUBCFConfig,
):
    """Initialize mu forest for binary (probit) outcome.

    Uses float32 y (latent z), not bool — bartz doesn't allow error_scale
    on bool outcomes, and we need error_scale on the tau forest. We handle
    probit z-sampling ourselves in the custom loop.
    """
    return init(
        X=X_binned,
        y=jnp.asarray(z_init, dtype=jnp.float32),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=config.num_trees_mu,
        p_nonterminal=make_p_nonterminal(config.max_depth, config.alpha_mu, config.beta_mu),
        leaf_prior_cov_inv=jnp.float32(config.num_trees_mu),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(3.0),
    )


def _init_tau_forest_binary(
    X_binned: jax.Array,
    max_split: jax.Array,
    z_init: np.ndarray,
    basis: np.ndarray,
    n: int,
    config: GPUBCFConfig,
):
    """Initialize tau forest for binary (probit) outcome.

    Option A: no error_scale (prec_scale stays None = 1.0). Since bartz
    asserts error_scale is None for bool y, and we use float32 z as a
    workaround, skipping error_scale is simplest.

    Without prec_scale=0.25, data gets 4× more relative weight vs prior.
    Compensate by increasing leaf_prior_cov_inv by 4× to maintain the
    same prior-data balance as the continuous tau forest.
    """
    # Continuous tau: leaf_prior_inv = num_trees_tau * 4.0, prec_scale = 0.25
    # Binary tau:     leaf_prior_inv = num_trees_tau * 16.0, prec_scale = None (1.0)
    # These give the same effective regularization ratio.
    leaf_prior_inv = float(config.num_trees_tau) * 16.0

    return init(
        X=X_binned,
        y=jnp.asarray(z_init, dtype=jnp.float32),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=config.num_trees_tau,
        p_nonterminal=make_p_nonterminal(config.max_depth, config.alpha_tau, config.beta_tau),
        leaf_prior_cov_inv=jnp.float32(leaf_prior_inv),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(3.0),
    )


# ---------------------------------------------------------------------------
# MCMC loops — JIT'd via lax.scan for GPU performance
# ---------------------------------------------------------------------------


def _run_continuous_bcf_loop(
    mu_state,
    tau_state,
    y_scaled: np.ndarray,
    basis: np.ndarray,
    config: GPUBCFConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wrapper that dispatches to JIT'd continuous BCF loop."""
    y_jax = jnp.asarray(y_scaled, dtype=jnp.float32)
    basis_jax = jnp.asarray(basis, dtype=jnp.float32)
    key = random.key(config.random_seed)

    mu_samples, tau_samples, sigma2_samples = _continuous_bcf_scan(
        mu_state, tau_state, y_jax, basis_jax, key,
        config.num_burnin, config.num_mcmc,
    )

    # Convert to numpy (n_mcmc, n) → (n, n_mcmc)
    return np.array(mu_samples).T, np.array(tau_samples).T, np.array(sigma2_samples)


@partial(jax.jit, static_argnums=(5, 6), donate_argnums=(0, 1))
def _continuous_bcf_scan(mu_state, tau_state, y, basis, key, n_burnin, n_mcmc):
    """JIT'd two-forest MCMC for continuous BCF via lax.scan.

    Compiles the entire loop as a single XLA program — no Python dispatch
    overhead between iterations. This is the same pattern bartz's run_mcmc
    uses internally (lax.while_loop over mcmcstep.step).

    """
    sigma2_inv = jnp.float32(1.0)

    def step(mu_s, tau_s, sigma2_inv, key, y, basis):
        key, k_mu, k_tau, k_sig = random.split(key, 4)

        # step_trees does backfitting: for each tree, adds back old prediction
        # then subtracts new. So resid must be partial_y - current_forest_sum.
        mu_pred = evaluate_forest(mu_s.X, mu_s.forest, sum_batch_axis=0)
        tau_pred = evaluate_forest(tau_s.X, tau_s.forest, sum_batch_axis=0)

        # 1. Mu sweep: partial_y = y - tau*basis; resid = partial_y - mu_sum
        mu_resid = y - tau_pred * basis - mu_pred
        mu_s = replace(mu_s, resid=mu_resid, error_cov_inv=sigma2_inv)
        mu_s = step_trees(k_mu, mu_s)

        # 2. Tau sweep: partial_y = (y - mu_new)/basis; resid = partial_y - tau_sum
        mu_pred_new = evaluate_forest(mu_s.X, mu_s.forest, sum_batch_axis=0)
        tau_resid = (y - mu_pred_new) / basis - tau_pred
        tau_s = replace(tau_s, resid=tau_resid, error_cov_inv=sigma2_inv)
        tau_s = step_trees(k_tau, tau_s)

        # 3. Sample sigma² from combined residuals
        tau_pred_new = evaluate_forest(tau_s.X, tau_s.forest, sum_batch_axis=0)
        combined_resid = y - mu_pred_new - tau_pred_new * basis
        mu_s = replace(mu_s, resid=combined_resid)
        mu_s = step_error_cov_inv(k_sig, mu_s)
        sigma2_inv = mu_s.error_cov_inv

        return mu_s, tau_s, sigma2_inv, key, mu_pred_new, tau_pred_new

    # Burnin phase (no output saved)
    def burnin_body(carry, _):
        mu_s, tau_s, s2inv, k = carry
        mu_s, tau_s, s2inv, k, _, _ = step(mu_s, tau_s, s2inv, k, y, basis)
        return (mu_s, tau_s, s2inv, k), None

    carry = (mu_state, tau_state, sigma2_inv, key)
    carry, _ = lax.scan(burnin_body, carry, None, length=n_burnin)

    # MCMC phase (save samples)
    def mcmc_body(carry, _):
        mu_s, tau_s, s2inv, k = carry
        mu_s, tau_s, s2inv, k, mu_pred, tau_pred = step(
            mu_s, tau_s, s2inv, k, y, basis,
        )
        sigma2 = jnp.float32(1.0) / s2inv
        return (mu_s, tau_s, s2inv, k), (mu_pred, tau_pred, sigma2)

    carry, (mu_samples, tau_samples, sigma2_samples) = lax.scan(
        mcmc_body, carry, None, length=n_mcmc,
    )

    # mu_samples: (n_mcmc, n), tau_samples: (n_mcmc, n), sigma2_samples: (n_mcmc,)
    return mu_samples, tau_samples, sigma2_samples


def _run_binary_bcf_loop(
    mu_state,
    tau_state,
    y_bool: np.ndarray,
    basis: np.ndarray,
    config: GPUBCFConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Wrapper that dispatches to JIT'd binary BCF loop."""
    basis_jax = jnp.asarray(basis, dtype=jnp.float32)
    y_jax = jnp.asarray(y_bool, dtype=bool)
    key = random.key(config.random_seed)

    mu_samples, tau_samples = _binary_bcf_scan(
        mu_state, tau_state, y_jax, basis_jax, key,
        config.num_burnin, config.num_mcmc,
    )

    return np.array(mu_samples).T, np.array(tau_samples).T


@partial(jax.jit, static_argnums=(5, 6), donate_argnums=(0, 1))
def _binary_bcf_scan(mu_state, tau_state, y_bool, basis, key, n_burnin, n_mcmc):
    """JIT'd two-forest MCMC for binary (probit) BCF via lax.scan.

    Same as continuous, but error_cov_inv is fixed at 1.0 (probit unit
    variance) and latent z is sampled via truncated normal after each sweep.
    """
    sigma2_inv = jnp.float32(1.0)  # fixed for probit
    z = jnp.where(y_bool, jnp.float32(0.5), jnp.float32(-0.5))

    def step(mu_s, tau_s, z, key, y, basis):
        key, k_mu, k_tau, k_z = random.split(key, 4)

        mu_pred = evaluate_forest(mu_s.X, mu_s.forest, sum_batch_axis=0)
        tau_pred = evaluate_forest(tau_s.X, tau_s.forest, sum_batch_axis=0)

        # 1. Mu sweep: resid = (z - tau*basis) - mu_sum
        mu_resid = z - tau_pred * basis - mu_pred
        mu_s = replace(mu_s, resid=mu_resid, error_cov_inv=sigma2_inv)
        mu_s = step_trees(k_mu, mu_s)

        # 2. Tau sweep: resid = (z - mu_new)/basis - tau_sum
        mu_pred_new = evaluate_forest(mu_s.X, mu_s.forest, sum_batch_axis=0)
        tau_resid = (z - mu_pred_new) / basis - tau_pred
        tau_s = replace(tau_s, resid=tau_resid, error_cov_inv=sigma2_inv)
        tau_s = step_trees(k_tau, tau_s)

        # 3. Sample latent z via truncated normal
        tau_pred_new = evaluate_forest(tau_s.X, tau_s.forest, sum_batch_axis=0)
        combined_pred = mu_pred_new + tau_pred_new * basis
        resid = truncated_normal_onesided(k_z, (), ~y, -combined_pred)
        z = combined_pred + resid

        return mu_s, tau_s, z, key, mu_pred_new, tau_pred_new

    # Burnin phase
    def burnin_body(carry, _):
        mu_s, tau_s, z, k = carry
        mu_s, tau_s, z, k, _, _ = step(mu_s, tau_s, z, k, y_bool, basis)
        return (mu_s, tau_s, z, k), None

    carry = (mu_state, tau_state, z, key)
    carry, _ = lax.scan(burnin_body, carry, None, length=n_burnin)

    # MCMC phase
    def mcmc_body(carry, _):
        mu_s, tau_s, z, k = carry
        mu_s, tau_s, z, k, mu_pred, tau_pred = step(
            mu_s, tau_s, z, k, y_bool, basis,
        )
        return (mu_s, tau_s, z, k), (mu_pred, tau_pred)

    carry, (mu_samples, tau_samples) = lax.scan(
        mcmc_body, carry, None, length=n_mcmc,
    )

    return mu_samples, tau_samples


# ---------------------------------------------------------------------------
# Phase 4: Joint shared-tree hurdle BCF — Custom MCMC with joint likelihood
# ---------------------------------------------------------------------------
#
# Each tree stores shared structure (var_tree, split_tree) with dual leaf
# arrays: alpha_leaves (probit/conversion) and beta_leaves (log-severity).
# Grow/prune decisions use the JOINT hurdle log-marginal:
#
#     lml_joint = lml_conv(alpha) + lml_sev(beta)
#
# This ensures tree structure is informed by both channels simultaneously,
# matching the pure-Python prototype in hurdle_proto.py.
# ---------------------------------------------------------------------------


from bartz.grove import (
    is_actual_leaf,
    is_leaves_parent,
    traverse_forest as _traverse_forest,
)


@dataclasses.dataclass(frozen=True)
class JointGPUBCFResult:
    """Result from joint shared-tree hurdle BCF on GPU.

    Each tree simultaneously estimates conversion (probit) and severity
    (log-revenue) parameters via shared tree structure. This couples the
    two channels so splits are jointly informative.
    """

    mu_binary_samples: np.ndarray   # (n, S) probit-scale prognostic
    tau_binary_samples: np.ndarray  # (n, S) probit-scale treatment effect
    mu_cont_samples: np.ndarray     # (n, S) log-scale prognostic
    tau_cont_samples: np.ndarray    # (n, S) log-scale treatment effect
    sigma2_samples: np.ndarray      # (S,) continuous channel variance
    wall_clock_seconds: float


# ---------------------------------------------------------------------------
# Joint hurdle: sufficient statistics (scatter-add into leaf-indexed arrays)
# ---------------------------------------------------------------------------


def _hurdle_sufficient_stats(
    leaf_indices: jax.Array,
    resid: jax.Array,
    mask: jax.Array,
    basis: jax.Array,
    tree_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute basis-weighted sufficient statistics per leaf node.

    For each leaf, accumulates:
        sum_hr  = sum(h_i * r_i)   — basis-weighted residual
        sum_h2  = sum(h_i^2)       — basis precision
        sum_r2  = sum(r_i^2)       — raw SSE (for log-marginal)
        count   = sum(mask_i)      — number of contributing observations

    Parameters
    ----------
    leaf_indices : (n,) which leaf each observation falls into
    resid : (n,) residuals for this channel
    mask : (n,) bool — which observations contribute (all True for conversion,
           converter_mask for severity)
    basis : (n,) basis weights (1.0 for mu forest, b0/b1 for tau forest)
    tree_size : total nodes in the tree heap (2^d)

    Returns
    -------
    (sum_hr, sum_h2, sum_r2, count) each of shape (tree_size,)
    """
    mask_f = mask.astype(jnp.float32)
    r_masked = resid * mask_f
    h_masked = basis * mask_f
    zeros = jnp.zeros(tree_size, jnp.float32)
    sum_hr = zeros.at[leaf_indices].add(h_masked * resid)
    sum_h2 = zeros.at[leaf_indices].add(h_masked * basis)
    sum_r2 = zeros.at[leaf_indices].add(r_masked * resid)
    count = zeros.at[leaf_indices].add(mask_f)
    return sum_hr, sum_h2, sum_r2, count


# ---------------------------------------------------------------------------
# Joint hurdle: log-marginal likelihood
# ---------------------------------------------------------------------------


def _log_marginal_leaves(
    sum_hr: jax.Array,
    sum_h2: jax.Array,
    sum_r2: jax.Array,
    count: jax.Array,
    sigma2: jax.Array,
    tau_prior: jax.Array,
) -> jax.Array:
    """Per-leaf log-marginal likelihood for Normal-Normal conjugacy.

    Model:  r_i | theta ~ N(h_i * theta, sigma2)
    Prior:  theta ~ N(0, tau_prior)

    Returns a per-leaf scalar; sum over active leaves for the tree total.

    Uses the integrated marginal (theta analytically marginalized):
        precision = sum_h2 / sigma2 + 1/tau_prior
        lml = -0.5*log(precision*tau_prior)
              - sum_r2/(2*sigma2)
              + sum_hr^2 / (2*sigma2^2*precision)
              - count/2 * log(2*pi*sigma2)

    For leaves with count=0, returns 0 (no data, no contribution).
    """
    precision = sum_h2 / sigma2 + 1.0 / tau_prior
    log_det = -0.5 * jnp.log(precision * tau_prior)
    data_fit = -sum_r2 / (2 * sigma2) + sum_hr ** 2 / (2 * sigma2 ** 2 * precision)
    normalizer = -count / 2 * jnp.log(2 * jnp.pi * sigma2)
    lml = log_det + data_fit + normalizer
    # Zero out leaves with no data (avoid NaN from log(0))
    return jnp.where(count > 0, lml, 0.0)


def _log_marginal_hurdle_tree(
    leaf_indices: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    tree_size: int,
    n: int,
) -> jax.Array:
    """Total joint log-marginal likelihood for a hurdle tree.

    Sums lml_conv + lml_sev over all active leaves.
    """
    all_true = jnp.ones(n, dtype=bool)

    # Conversion: all visitors contribute, known variance = 1.0 (probit)
    ss_conv = _hurdle_sufficient_stats(
        leaf_indices, resid_conv, all_true, basis, tree_size,
    )
    lml_conv = _log_marginal_leaves(*ss_conv, jnp.float32(1.0), tau_conv)

    # Severity: only converters contribute
    ss_sev = _hurdle_sufficient_stats(
        leaf_indices, resid_sev, conv_mask, basis, tree_size,
    )
    lml_sev = _log_marginal_leaves(*ss_sev, sigma2_sev, tau_sev)

    return jnp.sum(lml_conv) + jnp.sum(lml_sev)


# ---------------------------------------------------------------------------
# Joint hurdle: grow/prune proposals
# ---------------------------------------------------------------------------


def _hurdle_propose_grow(
    key: jax.Array,
    var_tree: jax.Array,
    split_tree: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    p_nonterminal: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, bool]:
    """Propose a GROW move on a single hurdle tree.

    Picks a random leaf, selects a random variable and split point,
    and converts the leaf into an internal node. Returns the proposed
    tree structure and the structural log-ratio for MH.

    Parameters
    ----------
    key : PRNG key
    var_tree : (half_size,) current split variables
    split_tree : (half_size,) current split points (0 = leaf)
    X_binned : (p, n) binned covariate matrix
    max_split : (p,) max split index per variable
    p_nonterminal : (max_depth-1,) depth prior probabilities

    Returns
    -------
    (new_var_tree, new_split_tree, log_ratio_struct, allowed)
    """
    half_size = split_tree.shape[0]

    k1, k2, k3 = random.split(key, 3)

    # Find growable leaves (actual leaves in the internal-node portion)
    leaf_mask = is_actual_leaf(split_tree)  # (half_size,)
    n_leaves = jnp.sum(leaf_mask)

    # Pick a random leaf
    leaf_probs = jnp.where(leaf_mask, 1.0, 0.0)
    leaf_probs = leaf_probs / jnp.maximum(leaf_probs.sum(), 1.0)
    leaf_idx = random.choice(k1, half_size, p=leaf_probs)

    # Compute depth of selected leaf: floor(log2(leaf_idx))
    depth = jnp.floor(jnp.log2(jnp.maximum(leaf_idx, 1).astype(jnp.float32))).astype(jnp.int32)

    # Check: leaf's children must fit in the half_size array
    left_child = leaf_idx * 2
    allowed = (left_child + 1 < half_size) & (n_leaves > 0)

    # Pick random variable and split point
    p = max_split.shape[0]
    var = random.randint(k2, (), 0, p)
    split_val = random.randint(k3, (), 1, jnp.maximum(max_split[var], 2).astype(jnp.int32))

    # Construct proposed tree
    new_var_tree = var_tree.at[leaf_idx].set(var.astype(var_tree.dtype))
    new_split_tree = split_tree.at[leaf_idx].set(split_val.astype(split_tree.dtype))

    # Structural prior ratio for grow
    # P(split at depth d) / P(no split at depth d)
    # + 2 * log(1 - P(split at depth d+1))
    p_split = p_nonterminal[jnp.minimum(depth, p_nonterminal.shape[0] - 1)]
    child_depth = depth + 1
    p_split_child = jnp.where(
        child_depth < p_nonterminal.shape[0],
        p_nonterminal[jnp.minimum(child_depth, p_nonterminal.shape[0] - 1)],
        0.0,
    )
    log_struct = (
        jnp.log(p_split) - jnp.log(1 - p_split)
        + 2 * jnp.log(1 - p_split_child)
    )

    # Proposal ratio: grow picks 1/n_leaves, reverse (prune) picks 1/n_SI_after
    n_si_after = jnp.sum(is_leaves_parent(new_split_tree))
    log_proposal = (
        jnp.log(1.0 / jnp.maximum(n_si_after, 1).astype(jnp.float32))
        - jnp.log(1.0 / jnp.maximum(n_leaves, 1).astype(jnp.float32))
    )

    log_ratio_struct = log_struct + log_proposal

    return new_var_tree, new_split_tree, log_ratio_struct, allowed


def _hurdle_propose_prune(
    key: jax.Array,
    var_tree: jax.Array,
    split_tree: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, bool]:
    """Propose a PRUNE move on a single hurdle tree.

    Picks a random singly-internal node (both children are leaves),
    converts it to a leaf by zeroing its split. Returns proposed tree
    and structural log-ratio for MH.

    Returns
    -------
    (new_var_tree, new_split_tree, log_ratio_struct, allowed)
    """
    half_size = split_tree.shape[0]

    # Find singly-internal nodes
    si_mask = is_leaves_parent(split_tree)
    n_si = jnp.sum(si_mask)

    # Pick random SI node
    si_probs = jnp.where(si_mask, 1.0, 0.0)
    si_probs = si_probs / jnp.maximum(si_probs.sum(), 1.0)
    node_idx = random.choice(key, half_size, p=si_probs)

    allowed = n_si > 0

    # Construct proposed tree: zero the split to make it a leaf
    new_split_tree = split_tree.at[node_idx].set(0)
    new_var_tree = var_tree.at[node_idx].set(0)

    # Structural prior ratio (reverse of grow)
    depth = jnp.floor(jnp.log2(jnp.maximum(node_idx, 1).astype(jnp.float32))).astype(jnp.int32)

    # We need p_nonterminal but don't have it here — compute inline
    # Actually, we return the negative of grow's ratio, which is simpler:
    # For prune, the log_ratio is -(grow's log_ratio)
    # But we need to compute it from this direction.

    # Count leaves after prune: current leaves - 1 (two children removed,
    # parent becomes leaf = net -1)
    n_leaves_before = jnp.sum(is_actual_leaf(split_tree))
    n_leaves_after = n_leaves_before - 1

    # Count SI nodes after prune
    n_si_after = jnp.sum(is_leaves_parent(new_split_tree))

    # Proposal ratio: prune picks 1/n_si, reverse (grow) picks 1/n_leaves_after
    log_proposal = (
        jnp.log(1.0 / jnp.maximum(n_leaves_after, 1).astype(jnp.float32))
        - jnp.log(1.0 / jnp.maximum(n_si, 1).astype(jnp.float32))
    )

    # Note: log_struct is negative of grow's. We pass p_nonterminal via
    # the caller to avoid duplicating the array in the scan carry.
    # For now, return log_proposal only; caller adds the struct prior.

    return new_var_tree, new_split_tree, log_proposal, allowed


# ---------------------------------------------------------------------------
# Joint hurdle: single-tree MH step + leaf sampling
# ---------------------------------------------------------------------------


def _hurdle_step_tree(
    key: jax.Array,
    var_tree: jax.Array,
    split_tree: jax.Array,
    alpha_leaves: jax.Array,
    beta_leaves: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    leaf_indices: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    p_nonterminal: jax.Array,
    n: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One MH step for a single hurdle tree.

    1. Propose grow or prune (50/50)
    2. Compute current vs proposed joint log-marginal
    3. Accept/reject via MH
    4. Sample alpha and beta leaves from conjugate posteriors

    Returns (var_tree, split_tree, alpha_leaves, beta_leaves, leaf_indices)
    """
    half_size = split_tree.shape[0]
    tree_size = alpha_leaves.shape[0]

    k_move, k_grow, k_prune, k_u, k_alpha, k_beta = random.split(key, 6)

    # Decide grow vs prune
    n_si = jnp.sum(is_leaves_parent(split_tree))
    n_leaves = jnp.sum(is_actual_leaf(split_tree))
    # If stump (no SI nodes), must grow. If max depth, must prune.
    # Otherwise 50/50.
    force_grow = n_si == 0
    do_grow = jnp.where(force_grow, True, random.uniform(k_move) < 0.5)

    # Propose grow
    grow_var, grow_split, grow_log_ratio, grow_ok = _hurdle_propose_grow(
        k_grow, var_tree, split_tree, X_binned, max_split, p_nonterminal,
    )

    # Propose prune
    prune_var, prune_split, prune_log_ratio, prune_ok = _hurdle_propose_prune(
        k_prune, var_tree, split_tree,
    )

    # Select proposed tree based on move type
    prop_var = jnp.where(do_grow, grow_var, prune_var)
    prop_split = jnp.where(do_grow, grow_split, prune_split)
    move_allowed = jnp.where(do_grow, grow_ok, prune_ok)

    # Compute leaf indices for proposed tree
    prop_leaf_indices = _traverse_forest(
        X_binned, prop_var[jnp.newaxis], prop_split[jnp.newaxis],
    )[0]  # (n,) — squeeze out the tree dimension

    # Current joint log-marginal
    lml_current = _log_marginal_hurdle_tree(
        leaf_indices, resid_conv, resid_sev, conv_mask, basis,
        sigma2_sev, tau_conv, tau_sev, tree_size, n,
    )

    # Proposed joint log-marginal
    lml_proposed = _log_marginal_hurdle_tree(
        prop_leaf_indices, resid_conv, resid_sev, conv_mask, basis,
        sigma2_sev, tau_conv, tau_sev, tree_size, n,
    )

    # For grow: add structural prior ratio from the proposal function
    # For prune: the structural ratio is the negative of what grow would give
    # Since _hurdle_propose_prune returns only proposal ratio, we need the
    # struct prior too. The likelihood ratio (lml_proposed - lml_current)
    # already captures the data evidence. For prune, the struct log-ratio
    # is the negative of grow's.
    #
    # Simpler approach: the MH ratio from the data is lml_proposed - lml_current.
    # The grow function returns the full non-likelihood log-ratio (struct + proposal).
    # For prune, we negate the struct part but keep the proposal part.
    # Since we don't separately track struct for prune, use the
    # symmetric property: prune's full ratio = -(grow's full ratio that
    # would reverse it). This means:
    #   For grow: log_accept = grow_log_ratio + lml_proposed - lml_current
    #   For prune: log_accept = prune_log_ratio + lml_proposed - lml_current
    #     where prune_log_ratio includes the (negated) struct prior via the
    #     proposal ratio term from _hurdle_propose_prune.
    #
    # Actually _hurdle_propose_prune only returns the proposal ratio, not
    # the struct prior. To keep it simple and correct, compute the full
    # MH ratio for prune as -(grow ratio that would undo it):
    # Accept prune if log(u) < (lml_proposed - lml_current) + prune_log_ratio
    # But we also need the depth-based struct prior for prune.
    #
    # Let's add the depth prior for prune inline:
    # For a prune at node of depth d:
    #   log_struct_prune = log(1-p_split(d)) - log(p_split(d))
    #                     - 2*log(1 - p_split(d+1))
    # This is exactly -(grow's log_struct).

    # Find which node we're pruning to get its depth
    si_mask = is_leaves_parent(split_tree)
    si_probs = jnp.where(si_mask, 1.0, 0.0)
    si_probs = si_probs / jnp.maximum(si_probs.sum(), 1.0)
    # Reconstruct the prune node index (same key → same choice)
    prune_node = random.choice(k_prune, half_size, p=si_probs)
    prune_depth = jnp.floor(jnp.log2(jnp.maximum(prune_node, 1).astype(jnp.float32))).astype(jnp.int32)

    p_split_prune = p_nonterminal[jnp.minimum(prune_depth, p_nonterminal.shape[0] - 1)]
    child_depth_prune = prune_depth + 1
    p_split_child_prune = jnp.where(
        child_depth_prune < p_nonterminal.shape[0],
        p_nonterminal[jnp.minimum(child_depth_prune, p_nonterminal.shape[0] - 1)],
        0.0,
    )
    log_struct_prune = (
        jnp.log(1 - p_split_prune) - jnp.log(p_split_prune)
        - 2 * jnp.log(1 - p_split_child_prune)
    )

    prune_full_log_ratio = prune_log_ratio + log_struct_prune

    log_ratio_struct = jnp.where(do_grow, grow_log_ratio, prune_full_log_ratio)
    log_accept = log_ratio_struct + lml_proposed - lml_current

    # MH accept/reject
    log_u = jnp.log(random.uniform(k_u))
    accepted = move_allowed & (log_u < log_accept)

    # Apply accepted move
    final_var = jnp.where(accepted, prop_var, var_tree)
    final_split = jnp.where(accepted, prop_split, split_tree)
    final_leaf_indices = jnp.where(accepted, prop_leaf_indices, leaf_indices)

    # --- Sample leaf parameters from conjugate posteriors ---

    all_true = jnp.ones(n, dtype=bool)

    # Alpha (conversion): all visitors, known variance = 1.0
    ss_conv = _hurdle_sufficient_stats(
        final_leaf_indices, resid_conv, all_true, basis, tree_size,
    )
    sum_hr_c, sum_h2_c, _, count_c = ss_conv
    prec_alpha = sum_h2_c + 1.0 / tau_conv
    mean_alpha = sum_hr_c / prec_alpha
    std_alpha = jnp.sqrt(1.0 / prec_alpha)
    alpha_leaves = mean_alpha + std_alpha * random.normal(k_alpha, shape=(tree_size,))
    # Zero out non-leaf positions (not strictly necessary but cleaner)
    alpha_leaves = jnp.where(count_c > 0, alpha_leaves, 0.0)

    # Beta (severity): converters only, known variance = sigma2_sev
    ss_sev = _hurdle_sufficient_stats(
        final_leaf_indices, resid_sev, conv_mask, basis, tree_size,
    )
    sum_hr_s, sum_h2_s, _, count_s = ss_sev
    prec_beta = sum_h2_s / sigma2_sev + 1.0 / tau_sev
    mean_beta = (sum_hr_s / sigma2_sev) / prec_beta
    std_beta = jnp.sqrt(1.0 / prec_beta)
    beta_leaves = mean_beta + std_beta * random.normal(k_beta, shape=(tree_size,))
    beta_leaves = jnp.where(count_c > 0, beta_leaves, 0.0)

    return final_var, final_split, alpha_leaves, beta_leaves, final_leaf_indices


# ---------------------------------------------------------------------------
# Joint hurdle: forest-level backfitting sweep
# ---------------------------------------------------------------------------


def _hurdle_evaluate_dual_forest(
    leaf_indices: jax.Array,
    alpha_trees: jax.Array,
    beta_trees: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate conversion and severity predictions from dual-leaf forests.

    Parameters
    ----------
    leaf_indices : (num_trees, n) leaf node for each obs in each tree
    alpha_trees : (num_trees, tree_size) conversion leaf values
    beta_trees : (num_trees, tree_size) severity leaf values

    Returns
    -------
    (conv_pred, sev_pred) each of shape (n,)
    """
    conv_pred = jax.vmap(lambda at, li: at[li])(alpha_trees, leaf_indices).sum(axis=0)
    sev_pred = jax.vmap(lambda bt, li: bt[li])(beta_trees, leaf_indices).sum(axis=0)
    return conv_pred, sev_pred


def _hurdle_step_forest(
    key: jax.Array,
    var_trees: jax.Array,
    split_trees: jax.Array,
    alpha_trees: jax.Array,
    beta_trees: jax.Array,
    leaf_indices_all: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    p_nonterminal: jax.Array,
    n: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One backfitting sweep over all trees in a hurdle forest.

    For each tree (sequentially via lax.scan):
      1. Add back tree t's old contribution to residuals
      2. Run MH step (grow/prune with joint likelihood)
      3. Sample new leaf parameters
      4. Subtract tree t's new contribution from residuals

    Returns updated (var_trees, split_trees, alpha_trees, beta_trees,
    leaf_indices_all).
    """
    num_trees = var_trees.shape[0]
    tree_size = alpha_trees.shape[1]
    keys = random.split(key, num_trees)

    def backfit_one(carry, tree_idx):
        r_conv, r_sev, vts, sts, ats, bts, lis = carry

        # 1. Add back old tree's contribution
        old_alpha = ats[tree_idx]
        old_beta = bts[tree_idx]
        old_li = lis[tree_idx]
        old_conv_pred = old_alpha[old_li]
        old_sev_pred = old_beta[old_li]
        r_conv = r_conv + old_conv_pred * basis
        r_sev = r_sev + old_sev_pred * basis

        # Current residuals for this tree (without basis scaling —
        # basis weighting is handled inside sufficient stats)
        # For mu forest (basis=1): r_conv IS the raw residual
        # For tau forest (basis=b0/b1): sufficient stats use h_i weighting

        # 2. MH step with joint likelihood
        new_vt, new_st, new_al, new_bl, new_li = _hurdle_step_tree(
            keys[tree_idx],
            vts[tree_idx], sts[tree_idx],
            ats[tree_idx], bts[tree_idx],
            X_binned, max_split, old_li,
            r_conv, r_sev,
            conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev,
            p_nonterminal, n,
        )

        # 3. Update arrays
        vts = vts.at[tree_idx].set(new_vt)
        sts = sts.at[tree_idx].set(new_st)
        ats = ats.at[tree_idx].set(new_al)
        bts = bts.at[tree_idx].set(new_bl)
        lis = lis.at[tree_idx].set(new_li)

        # 4. Subtract new tree's contribution
        new_conv_pred = new_al[new_li]
        new_sev_pred = new_bl[new_li]
        r_conv = r_conv - new_conv_pred * basis
        r_sev = r_sev - new_sev_pred * basis

        return (r_conv, r_sev, vts, sts, ats, bts, lis), None

    init_carry = (
        resid_conv, resid_sev,
        var_trees, split_trees, alpha_trees, beta_trees, leaf_indices_all,
    )
    (_, _, new_vts, new_sts, new_ats, new_bts, new_lis), _ = lax.scan(
        backfit_one, init_carry, jnp.arange(num_trees),
    )

    return new_vts, new_sts, new_ats, new_bts, new_lis


# ---------------------------------------------------------------------------
# Joint hurdle: public API + JIT'd MCMC scan
# ---------------------------------------------------------------------------


def fit_joint_hurdle_bcf_gpu(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    propensity: np.ndarray,
    config: GPUBCFConfig,
) -> JointGPUBCFResult:
    """Fit joint shared-tree hurdle BCF on GPU via custom JAX MCMC.

    Architecture: Two forests (mu, tau) where each tree has shared structure
    but separate leaf values for conversion (alpha) and severity (beta).
    Grow/prune proposals are accepted/rejected using the joint hurdle
    log-marginal likelihood (lml_conv + lml_sev).

    Parameters
    ----------
    X : (n, p) covariate matrix
    Z : (n,) treatment indicator (0/1)
    Y_rev : (n,) revenue outcome (0 for non-converters)
    propensity : (n,) propensity scores (reserved)
    config : GPUBCFConfig
    """
    start = time.time()
    n = X.shape[0]
    basis = _compute_basis(Z)
    converter_mask = (Y_rev > 0)
    Y_log = np.zeros(n, dtype=np.float32)
    Y_log[converter_mask] = np.log(
        np.clip(Y_rev[converter_mask], 1e-10, None),
    ).astype(np.float32)

    # Preprocess covariates
    X_binned, max_split = _preprocess_covariates(X, config.num_cuts)

    # Initialize latent z for probit
    z_init = np.where(converter_mask, 0.5, -0.5).astype(np.float32)

    # Initialize forests using bartz's init() for properly shaped arrays
    X_mu, ms_mu = jnp.array(X_binned), jnp.array(max_split)
    X_tau, ms_tau = jnp.array(X_binned), jnp.array(max_split)

    mu_state = _init_hurdle_forest(
        X_mu, ms_mu, z_init, n,
        config.num_trees_mu, config.alpha_mu, config.beta_mu,
        float(config.num_trees_mu), config.max_depth,
    )
    tau_state = _init_hurdle_forest(
        X_tau, ms_tau, z_init, n,
        config.num_trees_tau, config.alpha_tau, config.beta_tau,
        float(config.num_trees_tau) * 4.0, config.max_depth,
    )

    # Extract tree arrays and initialize dual leaves
    mu_var_trees = mu_state.forest.var_tree
    mu_split_trees = mu_state.forest.split_tree
    mu_alpha_trees = jnp.zeros_like(mu_state.forest.leaf_tree)
    mu_beta_trees = jnp.zeros_like(mu_state.forest.leaf_tree)
    mu_leaf_indices = mu_state.forest.leaf_indices
    mu_p_nt = mu_state.forest.p_nonterminal

    tau_var_trees = tau_state.forest.var_tree
    tau_split_trees = tau_state.forest.split_tree
    tau_alpha_trees = jnp.zeros_like(tau_state.forest.leaf_tree)
    tau_beta_trees = jnp.zeros_like(tau_state.forest.leaf_tree)
    tau_leaf_indices = tau_state.forest.leaf_indices
    tau_p_nt = tau_state.forest.p_nonterminal

    # Convert to JAX
    z_jax = jnp.asarray(z_init, dtype=jnp.float32)
    y_log_jax = jnp.asarray(Y_log, dtype=jnp.float32)
    basis_jax = jnp.asarray(basis, dtype=jnp.float32)
    conv_mask_jax = jnp.asarray(converter_mask, dtype=bool)
    key = random.key(config.random_seed)

    results = _joint_hurdle_bcf_scan(
        mu_var_trees, mu_split_trees, mu_alpha_trees, mu_beta_trees,
        mu_leaf_indices, mu_p_nt,
        tau_var_trees, tau_split_trees, tau_alpha_trees, tau_beta_trees,
        tau_leaf_indices, tau_p_nt,
        X_binned, max_split,
        z_jax, y_log_jax, basis_jax, conv_mask_jax,
        key,
        config.num_burnin, config.num_mcmc,
    )

    mu_b, tau_b, mu_c, tau_c, sigma2 = results
    elapsed = time.time() - start
    return JointGPUBCFResult(
        mu_binary_samples=np.array(mu_b).T,
        tau_binary_samples=np.array(tau_b).T,
        mu_cont_samples=np.array(mu_c).T,
        tau_cont_samples=np.array(tau_c).T,
        sigma2_samples=np.array(sigma2),
        wall_clock_seconds=elapsed,
    )


def _init_hurdle_forest(
    X_binned: jax.Array,
    max_split: jax.Array,
    y_placeholder: np.ndarray,
    n: int,
    num_trees: int,
    alpha: float,
    beta: float,
    leaf_prior_inv: float,
    max_depth: int,
):
    """Initialize a bartz forest state for hurdle trees.

    We reuse bartz's init() to get properly shaped tree arrays (var_tree,
    split_tree, leaf_tree) and the X/leaf_indices structure.
    """
    return init(
        X=X_binned,
        y=jnp.asarray(y_placeholder, dtype=jnp.float32),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(max_depth, alpha, beta),
        leaf_prior_cov_inv=jnp.float32(leaf_prior_inv),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(3.0),
    )


# ---------------------------------------------------------------------------
# Joint hurdle: JIT'd MCMC scan
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnums=(19, 20))
def _joint_hurdle_bcf_scan(
    mu_vt, mu_st, mu_at, mu_bt, mu_li, mu_pnt,
    tau_vt, tau_st, tau_at, tau_bt, tau_li, tau_pnt,
    X_binned, max_split,
    z, y_log, basis, conv_mask,
    key, n_burnin, n_mcmc,
):
    """JIT'd joint hurdle BCF via lax.scan.

    Uses custom MCMC with joint hurdle likelihood for grow/prune decisions.
    Each tree simultaneously estimates conversion (alpha) and severity (beta)
    parameters — splits are accepted only when they improve the JOINT model.
    """
    n = X_binned.shape[1]
    sigma2_sev = jnp.float32(1.0)

    # Prior variances for leaf parameters (matching hurdle_proto defaults)
    tau_conv_mu = jnp.float32(0.005)
    tau_sev_mu = jnp.float32(0.005)
    tau_conv_tau = jnp.float32(0.01)
    tau_sev_tau = jnp.float32(0.01)

    conv_float = conv_mask.astype(jnp.float32)
    mu_basis = jnp.ones(n, jnp.float32)  # mu forest uses unit basis

    def step(mu_vt, mu_st, mu_at, mu_bt, mu_li,
             tau_vt, tau_st, tau_at, tau_bt, tau_li,
             z, sigma2_sev, key):
        key, k_mu, k_tau, k_z, k_sig = random.split(key, 5)

        # Current forest predictions
        mu_conv, mu_sev = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)
        tau_conv, tau_sev = _hurdle_evaluate_dual_forest(tau_li, tau_at, tau_bt)

        # === Mu forest sweep ===
        # Residuals: subtract tau AND mu forest contributions. Backfitting
        # inside _hurdle_step_forest adds back each tree's contribution
        # before stepping it (giving the partial residual for that tree).
        r_conv_mu = z - tau_conv * basis - mu_conv
        r_sev_mu = y_log - tau_sev * basis - mu_sev

        mu_vt, mu_st, mu_at, mu_bt, mu_li = _hurdle_step_forest(
            k_mu,
            mu_vt, mu_st, mu_at, mu_bt, mu_li,
            X_binned, max_split,
            r_conv_mu, r_sev_mu,
            conv_mask, mu_basis,
            sigma2_sev, tau_conv_mu, tau_sev_mu,
            mu_pnt, n,
        )

        # New mu predictions
        mu_conv_new, mu_sev_new = _hurdle_evaluate_dual_forest(
            mu_li, mu_at, mu_bt,
        )

        # === Tau forest sweep ===
        # Residuals: subtract mu AND tau forest contributions
        r_conv_tau = z - mu_conv_new - tau_conv * basis
        r_sev_tau = y_log - mu_sev_new - tau_sev * basis

        tau_vt, tau_st, tau_at, tau_bt, tau_li = _hurdle_step_forest(
            k_tau,
            tau_vt, tau_st, tau_at, tau_bt, tau_li,
            X_binned, max_split,
            r_conv_tau, r_sev_tau,
            conv_mask, basis,
            sigma2_sev, tau_conv_tau, tau_sev_tau,
            tau_pnt, n,
        )

        # New tau predictions
        tau_conv_new, tau_sev_new = _hurdle_evaluate_dual_forest(
            tau_li, tau_at, tau_bt,
        )

        # === Sample sigma² (severity, converters only) ===
        sev_combined = y_log - mu_sev_new - tau_sev_new * basis
        sev_sse = jnp.sum(jnp.where(conv_mask, sev_combined ** 2, 0.0))
        n_conv = jnp.sum(conv_float)
        a_post = 3.0 + n_conv / 2.0
        b_post = 1.0 + sev_sse / 2.0
        sigma2_sev = b_post / random.gamma(k_sig, a_post, shape=())

        # === Albert-Chib: sample latent probit z ===
        combined_conv = mu_conv_new + tau_conv_new * basis
        resid_z = truncated_normal_onesided(k_z, (), ~conv_mask, -combined_conv)
        z = combined_conv + resid_z

        return (mu_vt, mu_st, mu_at, mu_bt, mu_li,
                tau_vt, tau_st, tau_at, tau_bt, tau_li,
                z, sigma2_sev, key,
                mu_conv_new, tau_conv_new, mu_sev_new, tau_sev_new, sigma2_sev)

    # Burnin
    def burnin_body(carry, _):
        (mvt, mst, mat, mbt, mli,
         tvt, tst, tat, tbt, tli,
         z_, s2, k) = carry
        (mvt, mst, mat, mbt, mli,
         tvt, tst, tat, tbt, tli,
         z_, s2, k, _, _, _, _, _) = step(
            mvt, mst, mat, mbt, mli,
            tvt, tst, tat, tbt, tli,
            z_, s2, k,
        )
        return (mvt, mst, mat, mbt, mli,
                tvt, tst, tat, tbt, tli,
                z_, s2, k), None

    carry = (mu_vt, mu_st, mu_at, mu_bt, mu_li,
             tau_vt, tau_st, tau_at, tau_bt, tau_li,
             z, sigma2_sev, key)
    carry, _ = lax.scan(burnin_body, carry, None, length=n_burnin)

    # MCMC sampling
    def mcmc_body(carry, _):
        (mvt, mst, mat, mbt, mli,
         tvt, tst, tat, tbt, tli,
         z_, s2, k) = carry
        (mvt, mst, mat, mbt, mli,
         tvt, tst, tat, tbt, tli,
         z_, s2, k,
         mu_conv, tau_conv, mu_sev, tau_sev, sigma2_out) = step(
            mvt, mst, mat, mbt, mli,
            tvt, tst, tat, tbt, tli,
            z_, s2, k,
        )
        return (
            (mvt, mst, mat, mbt, mli,
             tvt, tst, tat, tbt, tli,
             z_, s2, k),
            (mu_conv, tau_conv, mu_sev, tau_sev, sigma2_out),
        )

    carry, (mu_b_s, tau_b_s, mu_c_s, tau_c_s, sigma2_s) = (
        lax.scan(mcmc_body, carry, None, length=n_mcmc)
    )

    return mu_b_s, tau_b_s, mu_c_s, tau_c_s, sigma2_s
