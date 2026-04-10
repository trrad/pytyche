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
import json
import math
import time
import warnings
from collections import deque
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import replace
from jax import lax, random
from scipy.stats import norm as sp_norm

from scipy.optimize import brentq
from scipy.special import digamma, polygamma

from bartz import prepcovars
from bartz.grove import evaluate_forest
from bartz.mcmcstep import init, make_p_nonterminal
from bartz.mcmcstep._step import step_error_cov_inv, step_trees
from bartz.jaxext import truncated_normal_onesided

try:
    from stochtree.hurdle_bcf import HurdleBCFModel
    _HAS_STOCHTREE = True
except ImportError:
    _HAS_STOCHTREE = False


# ---------------------------------------------------------------------------
# Leaf index dtype selection (VRAM optimization)
# ---------------------------------------------------------------------------


def _leaf_index_dtype(max_depth: int) -> jnp.dtype:
    """Smallest unsigned int dtype for heap node indices at given tree depth.

    bartz uses 1-indexed heap layout (root=1, left=2i, right=2i+1).
    Max node ID at depth d is 2^d - 1 (e.g., 63 at depth 6).
    """
    max_node = 2 ** max_depth - 1
    if max_node <= 255:     # max_depth <= 7
        return jnp.uint8
    if max_node <= 65535:   # max_depth <= 15
        return jnp.uint16
    return jnp.int32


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
    num_chains:
        Number of parallel MCMC chains (vmapped). 1 = single-chain (legacy).
    diagnostic_interval:
        Iterations per chunk for between-chunk diagnostics. Must divide both
        num_burnin and num_mcmc evenly.
    thin_factor:
        Keep every thin_factor-th sample during MCMC (1 = keep all).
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
    num_chains: int = 1
    diagnostic_interval: int = 50
    thin_factor: int = 1
    num_gfr_sweeps: int = 5
    min_samples_leaf: int = 5
    gfr_backend: str = "gpu"  # "gpu" = JAX GFR, "cpu" = StochTree GFR
    trace_path: str | None = None  # If set, write raw channel .npz per chunk
    # Heteroscedastic severity (per-leaf precision) hyperparameters
    var_tau_sev: float = 0.5  # Signal-to-noise for gamma prior moment-matching (Linero default)
    kappa_sev: float = 1.0  # Normal-Gamma prior precision scaling for beta
    tau0_a_prior: float = 1.0  # Global precision shape prior
    tau0_b_prior: float = 1.0  # Global precision rate prior
    freeze_gamma: bool = False  # Debug: hold gamma at init, skip recentering
    retain_channel_samples: bool = False  # Retain per-draw p0/p1/sev0/sev1 on CPU

    focal_severity: bool = False  # Upweight severity LML by n/n_conv so each converter contributes equally to splits


def compute_num_trees_tau(
    n: int,
    d_tau: float = 3.0,
    sigma_tau: float = 0.5,
    coverage: float = 0.90,
    floor: int = 50,
    ceiling: int = 400,
) -> int:
    """Formula-driven tau tree count for target CI coverage.

    T_min = ceil((d_tau * sigma_tau * sqrt(n) / (2 * z))^(2/3))

    The tau forest's piecewise-constant approximation has O(1) bias that
    dominates the posterior at large n (O(1/sqrt(n)) concentration). This
    formula computes the minimum T to keep bias below the CI half-width
    at the target coverage level.

    Parameters
    ----------
    n : cumulative sample size
    d_tau : effective CATE dimensionality (treatment effect modifiers)
    sigma_tau : CATE heterogeneity on standardized/probit scale
    coverage : target CI coverage level (0.90 = 90%)
    floor : minimum tree count (BCF needs some for variable selection)
    ceiling : maximum tree count (VRAM bound)
    """
    z = sp_norm.ppf(1 - (1 - coverage) / 2)
    t_min = (d_tau * sigma_tau * math.sqrt(n) / (2 * z)) ** (2 / 3)
    return int(min(max(math.ceil(t_min), floor), ceiling))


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
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Quantilize and bin covariates for bartz.

    Returns (X_binned, max_split, splits) with X_binned shape (p, n).
    The splits array is needed for CPU GFR → GPU threshold mapping.
    """
    X_t = jnp.asarray(X.T, dtype=jnp.float32)  # bartz wants (p, n)
    splits, max_split = prepcovars.quantilized_splits_from_matrix(X_t, num_cuts)
    X_binned = prepcovars.bin_predictors(X_t, splits)
    return X_binned, max_split, splits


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
    X_binned, max_split, _splits = _preprocess_covariates(X, config.num_cuts)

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

    X_binned, max_split, _splits = _preprocess_covariates(X, config.num_cuts)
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


# ---------------------------------------------------------------------------
# On-GPU RPV CATE composition (avoids 4x (n,S) CPU transfer)
# ---------------------------------------------------------------------------


def _compose_rpv_cate_jax(
    mu_b: jax.Array,
    tau_b: jax.Array,
    mu_c: jax.Array,
    tau_c: jax.Array,
    s2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compose RPV CATE on GPU from channel-level posteriors.

    Inputs: mu_b, tau_b, mu_c, tau_c have shape (S, C, n) float32.
            s2 has shape (S, C) float32.

    Returns:
        rpv_cate: (S, C, n) float32 — per-sample composed RPV CATE
        p0:       (S, C, n) float32 — P(convert|control) per draw
        p1:       (S, C, n) float32 — P(convert|treated) per draw
        sev0:     (S, C, n) float32 — E[sev|control,convert] per draw
        sev1:     (S, C, n) float32 — E[sev|treated,convert] per draw
        p0_sum:   (n,) float32 — sum of P(convert|control) across (S, C)
        p1_sum:   (n,) float32 — sum of P(convert|treated) across (S, C)
        sev0_sum: (n,) float32 — sum of E[sev|control] across (S, C)
        sev1_sum: (n,) float32 — sum of E[sev|treated] across (S, C)
    """
    b0, b1 = -0.5, 0.5
    s2_exp = s2[:, :, None]  # (S, C, 1) — broadcast over n

    p0 = jax.scipy.special.ndtr(mu_b + b0 * tau_b)
    p1 = jax.scipy.special.ndtr(mu_b + b1 * tau_b)
    sev0 = jnp.exp(mu_c + b0 * tau_c + s2_exp / 2.0)
    sev1 = jnp.exp(mu_c + b1 * tau_c + s2_exp / 2.0)

    rpv0 = p0 * sev0
    rpv1 = p1 * sev1
    rpv_cate = rpv1 - rpv0

    # Sum over (S, C) for running-mean accumulation on CPU
    p0_sum = p0.sum(axis=(0, 1))
    p1_sum = p1.sum(axis=(0, 1))
    sev0_sum = sev0.sum(axis=(0, 1))
    sev1_sum = sev1.sum(axis=(0, 1))

    return rpv_cate, p0, p1, sev0, sev1, p0_sum, p1_sum, sev0_sum, sev1_sum


@dataclasses.dataclass(frozen=True)
class JointGPUBCFResult:
    """Result from joint shared-tree hurdle BCF on GPU.

    Each tree simultaneously estimates conversion (probit) and severity
    (log-revenue) parameters via shared tree structure. This couples the
    two channels so splits are jointly informative.

    RPV CATEs are composed on-GPU (float32) and transferred to CPU for
    policy tree fitting. Channel-level per-draw arrays (p0, p1, sev0, sev1)
    are optionally retained as JAX arrays on GPU for semiparametric correction.

    When num_chains > 1, samples are concatenated across chains:
    S_total = (num_mcmc / thin_factor) * num_chains.
    """

    rpv_cate_samples: np.ndarray    # (n, S_total) float32 — composed on GPU, transferred to CPU
    p0_mean: np.ndarray             # (n,) float32 — E[Φ(μ_b + b₀·τ_b)]
    p1_mean: np.ndarray             # (n,) float32 — E[Φ(μ_b + b₁·τ_b)]
    sev0_mean: np.ndarray           # (n,) float32 — E[exp(μ_c + b₀·τ_c + σ²/2)]
    sev1_mean: np.ndarray           # (n,) float32 — E[exp(μ_c + b₁·τ_c + σ²/2)]
    tau0_samples: np.ndarray        # (S_total,) float32 — global precision
    tau_hat_quantiles: np.ndarray | None  # (S_total, 5) [q05,q25,q50,q75,q95] or None
    wall_clock_seconds: float
    num_chains: int = 1
    num_gfr_sweeps: int = 0
    diagnostics: dict | None = None  # rhat_tau0, per_chain_ess, etc.
    phase_timing: dict | None = None  # per-phase wall-clock breakdown
    # Per-draw channel arrays — JAX arrays on GPU, or None if not retained
    p0_samples: Any | None = None   # jax.Array (n, S_total) — P(convert|control) per draw
    p1_samples: Any | None = None   # jax.Array (n, S_total) — P(convert|treated) per draw
    sev0_samples: Any | None = None  # jax.Array (n, S_total) — E[sev|control,convert] per draw
    sev1_samples: Any | None = None  # jax.Array (n, S_total) — E[sev|treated,convert] per draw

    @property
    def sigma2_samples(self) -> np.ndarray:
        """Backward-compat shim: return 1/tau0 as sigma2 for downstream code."""
        return 1.0 / self.tau0_samples


# ---------------------------------------------------------------------------
# Per-channel semiparametric posterior correction (GPU)
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("num_segments",))
def compute_channel_correction_gpu(
    p0: jax.Array,
    p1: jax.Array,
    sev0: jax.Array,
    sev1: jax.Array,
    Y: jax.Array,
    Z: jax.Array,
    pi: jax.Array,
    leaf_ids: jax.Array,
    key: jax.Array,
    num_segments: int,
    sigma2: jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Per-channel semiparametric correction for segment GATEs on GPU.

    Three correction methods:
    1. gate_channel — ratio EIF decomposition (binary + severity on full sample)
    2. gate_rpv — per-arm RPV pseudo-outcome (comparison baseline)
    3. gate_log — converter-restricted log-space severity correction (requires sigma2)

    Method 3 exploits the hurdle model's independence assumption: severity is
    conditionally independent of conversion given (X, Z). This lets us correct
    severity among converters only, where log(Y) residuals are ~ N(0, σ²) —
    well-behaved, no zero-inflation.

    Parameters
    ----------
    p0 : (n, S) — P(convert|control) per posterior draw
    p1 : (n, S) — P(convert|treated) per posterior draw
    sev0 : (n, S) — E[severity|control, convert] per draw
    sev1 : (n, S) — E[severity|treated, convert] per draw
    Y : (n,) — observed revenue
    Z : (n,) — treatment assignment (0/1)
    pi : (n,) — propensity scores
    leaf_ids : (n,) int — segment (policy tree leaf) assignments
    key : PRNG key for Bayesian bootstrap weights
    num_segments : number of unique segments (static for JIT)
    sigma2 : (S,) — error variance per draw (needed for gate_log method)

    Returns
    -------
    dict with keys:
        gate_channel : (K, S) — ratio EIF corrected GATE draws
        gate_rpv : (K, S) — per-arm RPV corrected GATE draws
        gate_log : (K, S) — converter-restricted log-space corrected GATE draws
        seg_counts : (K,) — observations per segment
    """
    n, S = p0.shape
    D = (Y > 0).astype(jnp.float32)  # (n,) conversion indicator
    log_Y = jnp.where(D > 0.5, jnp.log(jnp.maximum(Y, 1e-10)), 0.0)  # (n,)

    # Bayesian bootstrap weights ~ Exp(1), independent per draw
    w = jax.random.exponential(key, shape=(n, S))  # (n, S)

    # Converter-restricted BB weights (zero for non-converters)
    w_conv = w * D[:, None]  # (n, S)

    # Segment counts
    seg_counts = jax.ops.segment_sum(jnp.ones(n), leaf_ids, num_segments)  # (K,)
    seg_counts_safe = jnp.maximum(seg_counts, 1.0)

    # Segment sums via vmap over S dimension
    def _seg_sum_col(col):
        """segment_sum for one column over n dimension."""
        return jax.ops.segment_sum(col, leaf_ids, num_segments)

    # Per-draw BB-weighted denominators: full sample and converter-only
    w_seg_sum = jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(w)  # (K, S)
    w_seg_sum_safe = jnp.maximum(w_seg_sum, 1e-10)
    w_conv_seg_sum = jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(w_conv)  # (K, S)
    w_conv_seg_sum_safe = jnp.maximum(w_conv_seg_sum, 1e-10)

    # ── Binary channel correction (shared by all methods) ────────────

    def _correct_binary(p_z, z_val):
        """BB-corrected segment mean of P(convert|arm z). Returns (K, S)."""
        arm_mask = (Z == z_val).astype(jnp.float32)
        e_z = jnp.where(z_val > 0.5, pi, 1 - pi)
        ipw_z = arm_mask / jnp.maximum(e_z, 1e-10)
        # AIPW pseudo-outcome [self-centering: E[φ_b] = p_z]
        phi_b = p_z + ipw_z[:, None] * (D[:, None] - p_z)  # (n, S)
        return jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(w * phi_b) / w_seg_sum_safe

    p0_tilde = _correct_binary(p0, 0.0)  # (K, S)
    p1_tilde = _correct_binary(p1, 1.0)  # (K, S)

    # ── Method 1: Ratio EIF (binary + severity on full sample) ───────

    def _correct_ratio_eif(p_z, sev_z, z_val):
        """Ratio EIF correction for conditional severity. Returns (K, S)."""
        arm_mask = (Z == z_val).astype(jnp.float32)
        e_z = jnp.where(z_val > 0.5, pi, 1 - pi)
        ipw_z = arm_mask / jnp.maximum(e_z, 1e-10)
        rpv_z = p_z * sev_z
        phi_b = p_z + ipw_z[:, None] * (D[:, None] - p_z)
        phi_A = rpv_z + ipw_z[:, None] * (Y[:, None] - rpv_z)
        # Plug-in segment means
        p_bar = jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(p_z) / seg_counts_safe[:, None]
        rpv_seg = jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(rpv_z)
        m_bar = rpv_seg / jnp.maximum(
            jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(p_z), 1e-10,
        )
        # Ratio EIF (centered at 0)
        phi_c = (1.0 / jnp.maximum(p_bar[leaf_ids], 1e-10)) * (
            phi_A - m_bar[leaf_ids] * phi_b
        )
        # One-step: m̃ = m̄ + BB-mean(EIF)
        return m_bar + jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(w * phi_c) / w_seg_sum_safe

    m0_ratio = _correct_ratio_eif(p0, sev0, 0.0)  # (K, S)
    m1_ratio = _correct_ratio_eif(p1, sev1, 1.0)
    gate_channel = p1_tilde * m1_ratio - p0_tilde * m0_ratio

    # ── Method 2: Per-arm RPV pseudo-outcome ─────────────────────────

    def _correct_rpv(p_z, sev_z, z_val):
        """AIPW correction for E[RPV_z | S]. Returns (K, S)."""
        arm_mask = (Z == z_val).astype(jnp.float32)
        e_z = jnp.where(z_val > 0.5, pi, 1 - pi)
        ipw_z = arm_mask / jnp.maximum(e_z, 1e-10)
        rpv_z = p_z * sev_z
        phi_A = rpv_z + ipw_z[:, None] * (Y[:, None] - rpv_z)
        return jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(w * phi_A) / w_seg_sum_safe

    rpv0_tilde = _correct_rpv(p0, sev0, 0.0)
    rpv1_tilde = _correct_rpv(p1, sev1, 1.0)
    gate_rpv = rpv1_tilde - rpv0_tilde

    # ── Method 3: Converter-restricted log-space severity ────────────
    # Correct E[log(M) | D=1, Z=z, S] among converters only, then
    # back-transform to level via exp(corrected_log + σ²/2).
    # Residuals log(Y) - log_mu_z ~ N(0, σ²) — no zero-inflation.

    # Use sigma2 = 0 as fallback (makes gate_log = gate_channel approximately)
    s2 = sigma2 if sigma2 is not None else jnp.zeros(S)

    def _correct_sev_log(p_z, sev_z, z_val):
        """Log-space severity correction among converters. Returns (K, S)."""
        # Log-normal location parameter: log(sev_z) - σ²/2
        log_mu_z = jnp.log(jnp.maximum(sev_z, 1e-10)) - s2[None, :] / 2  # (n, S)

        # Propensity among converters: P(Z=z | D=1, X) = p_z·e_z / (p1·π + p0·(1-π))
        # General formula; with π=0.5 simplifies to p_z / (p0 + p1)
        e_z = jnp.where(z_val > 0.5, pi, 1 - pi)  # (n,)
        p_marginal = p0 * (1 - pi[:, None]) + p1 * pi[:, None]  # (n, S) P(D=1|X)
        e_z_conv = p_z * e_z[:, None] / jnp.maximum(p_marginal, 1e-10)  # (n, S)

        # Arm mask restricted to converters
        arm_conv = D * (Z == z_val).astype(jnp.float32)  # (n,) converters in arm z
        ipw_conv = arm_conv[:, None] / jnp.maximum(e_z_conv, 1e-10)  # (n, S)

        # AIPW pseudo-outcome for E[log(M) | D=1, Z=z] among converters
        # For converters in arm z: log_mu + (1/e_conv)(log(Y) - log_mu)
        # For converters in other arm: log_mu (model prediction)
        # For non-converters: masked out by w_conv
        phi_log = log_mu_z + ipw_conv * (log_Y[:, None] - log_mu_z)  # (n, S)

        # BB-weighted segment mean (converter weights only)
        corrected_log = (
            jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(w_conv * phi_log)
            / w_conv_seg_sum_safe
        )  # (K, S)

        # Back-transform to level: E[M | D=1] = exp(E[log(M)] + σ²/2)
        return jnp.exp(corrected_log + s2[None, :] / 2)  # (K, S)

    sev0_log = _correct_sev_log(p0, sev0, 0.0)
    sev1_log = _correct_sev_log(p1, sev1, 1.0)
    gate_log = p1_tilde * sev1_log - p0_tilde * sev0_log

    # ── Method 4: Binary-only correction + plug-in severity ──────
    # Correct dp = p1-p0 semiparametrically (bounded residuals).
    # Leave severity uncorrected (already well-calibrated per channel
    # decomposition diagnostic: sev0=0.898, sev1=0.934 at 90%).
    sev0_seg = jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(sev0) / seg_counts_safe[:, None]
    sev1_seg = jax.vmap(_seg_sum_col, in_axes=1, out_axes=1)(sev1) / seg_counts_safe[:, None]
    gate_dp = p1_tilde * sev1_seg - p0_tilde * sev0_seg

    return {
        "gate_channel": gate_channel,
        "gate_rpv": gate_rpv,
        "gate_log": gate_log,
        "gate_dp": gate_dp,
        "seg_counts": seg_counts,
    }


# ---------------------------------------------------------------------------
# Batched scatter-add (reduce GPU atomic contention)
# ---------------------------------------------------------------------------

_DEFAULT_NUM_BATCHES = 1024  # matches bartz GPU default


def _fused_scatter_add(
    indices: jax.Array,
    values_stack: jax.Array,
    size: int,
    num_batches: int = _DEFAULT_NUM_BATCHES,
) -> jax.Array:
    """Scatter-add K value arrays sharing the same index in one operation.

    Instead of K separate scatter-adds into K (size, num_batches) buffers,
    scatters into a single (K, size, num_batches) buffer with one ``.at[].add()``
    call, then sums along the batch axis.

    Parameters
    ----------
    indices : (n,) int — destination bin for each observation
    values_stack : (K, n) float32 — K value arrays to scatter
    size : number of output bins
    num_batches : contention-reduction batches

    Returns
    -------
    (K, size) float32 — per-quantity scatter-add results
    """
    k = values_stack.shape[0]
    n = indices.shape[0]
    batch_idx = jnp.arange(n) % num_batches
    k_idx = jnp.arange(k)[:, jnp.newaxis]  # (K, 1) for broadcast
    # indices and batch_idx broadcast to (K, n)
    return (
        jnp.zeros((k, size, num_batches), jnp.float32)
        .at[k_idx, indices, batch_idx]
        .add(values_stack)
        .sum(axis=2)
    )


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
    stack = jnp.stack([
        h_masked * resid,   # sum_hr
        h_masked * basis,   # sum_h2
        r_masked * resid,   # sum_r2
        mask_f,             # count
    ])  # (4, n)
    results = _fused_scatter_add(leaf_indices, stack, tree_size)  # (4, tree_size)
    return results[0], results[1], results[2], results[3]


# ---------------------------------------------------------------------------
# Gamma prior moment-matching (Linero et al. 2020)
# ---------------------------------------------------------------------------


def _solve_gamma_prior(
    num_trees_total: int,
    var_tau: float = 0.5,
) -> tuple[float, float]:
    """Solve for (a_gamma, b_gamma) via Linero's moment-matching.

    Target: trigamma(a) = var_tau / num_trees_total
    Then:   b = exp(digamma(a))  [ensures E[log(gamma)] = 0]

    Uses brentq on f(a) = trigamma(a) - target (monotone decreasing, unique root).
    """
    target_var = var_tau / num_trees_total
    def f(a):
        return float(polygamma(1, a) - target_var)
    a_gamma = float(brentq(f, 1e-4, 1e6))
    b_gamma = float(np.exp(digamma(a_gamma)))
    return a_gamma, b_gamma


# ---------------------------------------------------------------------------
# Joint hurdle: precision-weighted sufficient statistics (Normal-Gamma)
# ---------------------------------------------------------------------------


def _hurdle_sufficient_stats_ng(
    leaf_indices: jax.Array,
    resid: jax.Array,
    mask: jax.Array,
    basis: jax.Array,
    precision: jax.Array,
    tree_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Precision-weighted sufficient statistics per leaf for Normal-Gamma model.

    For each leaf, accumulates:
        sum_vr  = Σ(v_i * h_i * r_i)   — precision-weighted basis×residual
        sum_vh2 = Σ(v_i * h_i²)        — precision-weighted basis²
        sum_vr2 = Σ(v_i * r_i²)        — precision-weighted residual² (SSE)
        sum_logv= Σ(log(v_i))          — log-precision (LogLT normalizer)
        count   = Σ(mask_i)

    Where v_i = tau_0 * tau_hat_i (per-observation precision).
    """
    mask_f = mask.astype(jnp.float32)
    v = precision * mask_f
    h = basis * mask_f
    r = resid * mask_f
    stack = jnp.stack([
        v * h * resid,          # sum_vr
        v * h * basis,          # sum_vh2 (note: h already has mask, so v*h*basis = v*mask*h²)
        v * r * resid,          # sum_vr2
        jnp.log(jnp.maximum(precision, 1e-30)) * mask_f,  # sum_logv
        mask_f,                 # count
    ])  # (5, n)
    results = _fused_scatter_add(leaf_indices, stack, tree_size)  # (5, tree_size)
    return results[0], results[1], results[2], results[3], results[4]


# ---------------------------------------------------------------------------
# Joint hurdle: log-marginal likelihood
# ---------------------------------------------------------------------------


def _log_marginal_leaves_ng(
    sum_vr: jax.Array,
    sum_vh2: jax.Array,
    sum_vr2: jax.Array,
    sum_logv: jax.Array,
    count: jax.Array,
    a_tau: jax.Array,
    b_tau: jax.Array,
    kappa: jax.Array,
) -> jax.Array:
    """Per-leaf log-marginal likelihood for Normal-Gamma conjugacy.

    Model:  r_i | beta, gamma ~ N(h_i * beta, 1 / (tau_0 * tau_hat_i))
    Prior:  beta | gamma ~ N(0, 1/(kappa * gamma))
            gamma ~ Gamma(a_tau, b_tau)

    Returns per-leaf scalar; sum over active leaves for tree total.
    """
    w = sum_vh2
    Y_bar = sum_vr / jnp.maximum(w, 1e-10)
    SSE = jnp.maximum(sum_vr2 - w * Y_bar ** 2, 0.0)

    kappa_post = kappa + w
    a_post = a_tau + 0.5 * count
    b_post = b_tau + 0.5 * SSE + 0.5 * kappa * w * Y_bar ** 2 / jnp.maximum(kappa_post, 1e-10)
    b_post = jnp.maximum(b_post, 1e-10)

    lml = (0.5 * sum_logv
           - count * 0.5 * jnp.log(2 * jnp.pi)
           + 0.5 * jnp.log(kappa / jnp.maximum(kappa_post, 1e-10))
           + jax.lax.lgamma(a_post)
           - a_post * jnp.log(b_post)
           + a_tau * jnp.log(b_tau) - jax.lax.lgamma(a_tau))

    return jnp.where(count > 0, lml, 0.0)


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


def _log_marginal_hurdle_tree_ng(
    leaf_indices: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    precision: jax.Array,
    tau_conv: jax.Array,
    a_tau: jax.Array,
    b_tau: jax.Array,
    kappa: jax.Array,
    tree_size: int,
    n: int,
    sev_weight: float = 1.0,
) -> jax.Array:
    """Joint log-marginal for a hurdle tree with Normal-Gamma severity.

    Conversion channel: unchanged (Normal-Normal, probit sigma²=1).
    Severity channel: Normal-Gamma with per-observation precision.
    sev_weight: upweight severity LML in split decisions (1.0 = current).
    """
    all_true = jnp.ones(n, dtype=bool)

    # Conversion: all visitors, known variance = 1.0 (probit)
    ss_conv = _hurdle_sufficient_stats(
        leaf_indices, resid_conv, all_true, basis, tree_size,
    )
    lml_conv = _log_marginal_leaves(*ss_conv, jnp.float32(1.0), tau_conv)

    # Severity: Normal-Gamma, converters only, precision-weighted
    ss_sev = _hurdle_sufficient_stats_ng(
        leaf_indices, resid_sev, conv_mask, basis, precision, tree_size,
    )
    lml_sev = _log_marginal_leaves_ng(*ss_sev, a_tau, b_tau, kappa)

    return jnp.sum(lml_conv) + sev_weight * jnp.sum(lml_sev)


# ---------------------------------------------------------------------------
# GFR (Grow-From-Root) warm-start
# ---------------------------------------------------------------------------
#
# GFR grows entire trees top-down in one pass per tree per sweep, sampling
# splits proportional to marginal likelihood (He & Hahn 2021, XBART). This
# gives much better initial tree structures than cold-start from stumps.
#
# Architecture:
#   _gfr_grow_tree()   — grow one tree from root (level-by-level BFS)
#   _gfr_sweep()       — one backfitting pass over all trees in both forests
#   _gfr_warmstart()   — multiple GFR sweeps, vmapped over chains
# ---------------------------------------------------------------------------


def _gfr_level_split_logps(
    node_assignments: jax.Array,
    level_start: int,
    num_nodes: int,
    X_binned: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    max_split: jax.Array,
    depth: int,
    alpha: float,
    beta: float,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute split log-probabilities for ALL nodes at a depth level at once.

    Uses compound-index scatter-add to evaluate all (node, feature, cutpoint)
    combinations in a single pass over the data per feature, instead of one
    pass per node. This is the key vectorization for GPU performance.

    The compound index trick:
        cidx = local_node * max_cuts + X_binned[f]
    maps each observation to a unique slot in a (num_nodes * max_cuts,) array.
    After scatter-add and reshape to (num_nodes, max_cuts), cumsum along axis=1
    gives left-child stats for every cutpoint of every node simultaneously.

    Parameters
    ----------
    node_assignments : (n,) which tree node each observation currently sits in
    level_start : first node index at this depth (2^depth)
    num_nodes : number of nodes at this depth (2^depth)
    X_binned : (p, n) binned covariates
    resid_conv, resid_sev : (n,) current residuals
    conv_mask : (n,) bool — converter mask
    basis : (n,) basis weights
    sigma2_sev, tau_conv, tau_sev : scalars
    max_split : (p,) max bin index per feature
    depth : current depth (for tree prior)
    alpha, beta : tree prior hyperparameters
    max_cuts : max cutpoint bins

    Returns
    -------
    (split_logps, no_split_logps, node_counts)
    split_logps : (num_nodes, p * max_cuts) log-probs per (node, feature*cut)
    no_split_logps : (num_nodes,) log-prob of not splitting per node
    node_counts : (num_nodes,) count of observations per node
    """
    n = X_binned.shape[1]
    p = X_binned.shape[0]
    level_end = level_start + num_nodes

    # Mask: which observations are at this depth level
    in_level = (node_assignments >= level_start) & (node_assignments < level_end)
    in_level_f = in_level.astype(jnp.float32)
    conv_in_level = in_level & conv_mask
    conv_in_level_f = conv_in_level.astype(jnp.float32)

    # Local node index (0..num_nodes-1) for each observation
    local_node = node_assignments - level_start  # may be negative for out-of-level obs

    # Weighted quantities for scatter (out-of-level obs get zero weight)
    h = basis * in_level_f
    h_conv = basis * conv_in_level_f
    r_conv_masked = resid_conv * in_level_f
    r_sev_masked = resid_sev * conv_in_level_f

    # Tree prior
    p_split = alpha / (1.0 + depth) ** beta
    log_split_prior = jnp.log(p_split)
    log_no_split = jnp.log(1.0 - p_split)

    compound_size = num_nodes * max_cuts

    def eval_feature(f):
        """Evaluate all cutpoints for feature f across all nodes at this level."""
        x_f = X_binned[f]  # (n,) bin indices

        # Compound index: local_node * max_cuts + bin_index
        # Clip local_node to avoid negative OOB (out-of-level obs have zero weight)
        cidx = jnp.clip(local_node, 0) * max_cuts + x_f

        # Fused scatter-add: 8 quantities in one operation
        stack = jnp.stack([
            h * resid_conv,                  # hr_c
            h * basis * in_level_f,          # h2_c
            r_conv_masked * resid_conv,      # r2_c
            in_level_f,                      # cnt_c
            h_conv * resid_sev,              # hr_s
            h_conv * basis * conv_in_level_f,  # h2_s
            r_sev_masked * resid_sev,        # r2_s
            conv_in_level_f,                 # cnt_s
        ])  # (8, n)
        fused = _fused_scatter_add(cidx, stack, compound_size)  # (8, compound_size)
        hr_c, h2_c, r2_c, cnt_c = fused[0], fused[1], fused[2], fused[3]
        hr_s, h2_s, r2_s, cnt_s = fused[4], fused[5], fused[6], fused[7]

        # Reshape to (num_nodes, max_cuts) and cumsum along cuts axis
        hr_c = jnp.cumsum(hr_c.reshape(num_nodes, max_cuts), axis=1)
        h2_c = jnp.cumsum(h2_c.reshape(num_nodes, max_cuts), axis=1)
        r2_c = jnp.cumsum(r2_c.reshape(num_nodes, max_cuts), axis=1)
        cnt_c = jnp.cumsum(cnt_c.reshape(num_nodes, max_cuts), axis=1)

        hr_s = jnp.cumsum(hr_s.reshape(num_nodes, max_cuts), axis=1)
        h2_s = jnp.cumsum(h2_s.reshape(num_nodes, max_cuts), axis=1)
        r2_s = jnp.cumsum(r2_s.reshape(num_nodes, max_cuts), axis=1)
        cnt_s = jnp.cumsum(cnt_s.reshape(num_nodes, max_cuts), axis=1)

        # Node totals = last column of cumsum (all bins accumulated)
        tot_hr_c = hr_c[:, -1:]  # (num_nodes, 1) for broadcast
        tot_h2_c = h2_c[:, -1:]
        tot_r2_c = r2_c[:, -1:]
        tot_cnt_c = cnt_c[:, -1:]
        tot_hr_s = hr_s[:, -1:]
        tot_h2_s = h2_s[:, -1:]
        tot_r2_s = r2_s[:, -1:]
        tot_cnt_s = cnt_s[:, -1:]

        # Right child = total - left
        right_hr_c = tot_hr_c - hr_c
        right_h2_c = tot_h2_c - h2_c
        right_r2_c = tot_r2_c - r2_c
        right_cnt_c = tot_cnt_c - cnt_c
        right_hr_s = tot_hr_s - hr_s
        right_h2_s = tot_h2_s - h2_s
        right_r2_s = tot_r2_s - r2_s
        right_cnt_s = tot_cnt_s - cnt_s

        # Log-marginal likelihoods — all shapes (num_nodes, max_cuts)
        left_lml = (
            _log_marginal_leaves(hr_c, h2_c, r2_c, cnt_c, jnp.float32(1.0), tau_conv)
            + _log_marginal_leaves(hr_s, h2_s, r2_s, cnt_s, sigma2_sev, tau_sev)
        )
        right_lml = (
            _log_marginal_leaves(right_hr_c, right_h2_c, right_r2_c, right_cnt_c,
                                 jnp.float32(1.0), tau_conv)
            + _log_marginal_leaves(right_hr_s, right_h2_s, right_r2_s, right_cnt_s,
                                   sigma2_sev, tau_sev)
        )
        split_lml = left_lml + right_lml  # (num_nodes, max_cuts)

        # Validity mask: min 5 obs per child, cutpoint < max_split[f]
        cut_indices = jnp.arange(max_cuts)[jnp.newaxis, :]  # (1, max_cuts)
        valid = (cnt_c >= 5) & (right_cnt_c >= 5) & (cut_indices < max_split[f])

        return jnp.where(valid, split_lml + log_split_prior, -jnp.inf)

    # Vectorize over features: result is (p, num_nodes, max_cuts)
    per_feature = jax.vmap(eval_feature)(jnp.arange(p))

    # Reshape to (num_nodes, p * max_cuts) — matches the Gumbel-max indexing
    split_logps = jnp.transpose(per_feature, (1, 0, 2)).reshape(num_nodes, p * max_cuts)

    # --- No-split log-probs per node ---
    # Node totals via fused scatter-add
    # Clip local_node to avoid negative OOB (out-of-level obs have zero weight)
    ln = jnp.clip(local_node, 0)
    ns_stack = jnp.stack([
        h * resid_conv,
        h * basis * in_level_f,
        r_conv_masked * resid_conv,
        in_level_f,
        h_conv * resid_sev,
        h_conv * basis * conv_in_level_f,
        r_sev_masked * resid_sev,
        conv_in_level_f,
    ])  # (8, n)
    ns_fused = _fused_scatter_add(ln, ns_stack, num_nodes)  # (8, num_nodes)
    ns_hr_c, ns_h2_c, ns_r2_c, ns_cnt_c = ns_fused[0], ns_fused[1], ns_fused[2], ns_fused[3]
    ns_hr_s, ns_h2_s, ns_r2_s, ns_cnt_s = ns_fused[4], ns_fused[5], ns_fused[6], ns_fused[7]

    no_split_lml = (
        _log_marginal_leaves(ns_hr_c, ns_h2_c, ns_r2_c, ns_cnt_c,
                             jnp.float32(1.0), tau_conv)
        + _log_marginal_leaves(ns_hr_s, ns_h2_s, ns_r2_s, ns_cnt_s,
                               sigma2_sev, tau_sev)
    )
    # XBART cutpoint-count adjustment (He & Hahn 2021): the no-split option
    # competes against num_valid_splits alternatives in the Gumbel-max.
    # Without this correction, splits are over-represented by a factor of
    # num_valid_splits, producing excessively deep trees.
    num_valid_splits = jnp.sum(split_logps > -jnp.inf, axis=1)  # (num_nodes,)
    cutpoint_adj = jnp.log(jnp.maximum(num_valid_splits, 1).astype(jnp.float32))
    no_split_logps = no_split_lml + log_no_split + cutpoint_adj  # (num_nodes,)

    return split_logps, no_split_logps, ns_cnt_c


def _gfr_grow_tree(
    key: jax.Array,
    X_binned: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    max_split: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    alpha: float,
    beta: float,
    max_depth: int,
    half_size: int,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Grow one tree from root via GFR (XBART/He-Hahn algorithm).

    Level-by-level BFS growth. At each depth, evaluates ALL nodes
    simultaneously using compound-index scatter-add, then samples
    split vs no-split for each node in parallel via Gumbel-max.

    Parameters
    ----------
    key : PRNG key
    X_binned : (p, n) binned covariates
    resid_conv, resid_sev : (n,) current residuals
    conv_mask : (n,) converter mask
    basis : (n,) basis weights (1.0 for mu, b0/b1 for tau)
    max_split : (p,) max split index per feature
    sigma2_sev : scalar, severity variance
    tau_conv, tau_sev : scalar, leaf prior variances
    alpha, beta : tree prior hyperparameters
    max_depth : maximum tree depth
    half_size : internal node array size
    max_cuts : max cutpoint bins (pre-computed outside JIT)

    Returns
    -------
    (var_tree, split_tree, leaf_indices)
    var_tree : (half_size,) split variables
    split_tree : (half_size,) split points (0 = leaf)
    leaf_indices : (n,) which leaf each obs falls into
    """
    n = X_binned.shape[1]
    p = X_binned.shape[0]

    # Initialize tree arrays (all zeros = all leaves = stump)
    var_tree = jnp.zeros(half_size, dtype=jnp.uint8)
    split_tree = jnp.zeros(half_size, dtype=jnp.uint8)

    # Track which node each obs belongs to (start at root = node 1)
    node_assignments = jnp.ones(n, dtype=jnp.int32)

    for depth in range(max_depth - 1):
        key, k_depth = random.split(key)
        level_start = 2 ** depth
        num_nodes = 2 ** depth
        level_end = level_start + num_nodes

        # Skip if all nodes at this level are beyond half_size
        if level_start >= half_size:
            break
        # Skip if children would be beyond the tree
        if level_start * 2 + 1 >= 2 * half_size:
            break

        # 1. Vectorized split evaluation — all nodes at this depth at once
        split_logps, no_split_logps, node_counts = _gfr_level_split_logps(
            node_assignments, level_start, num_nodes,
            X_binned, resid_conv, resid_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, max_split,
            depth, alpha, beta, max_cuts,
        )
        # split_logps: (num_nodes, p * max_cuts)
        # no_split_logps: (num_nodes,)
        # node_counts: (num_nodes,)

        # 2. Vectorized Gumbel-max sampling — all nodes in parallel
        all_logps = jnp.concatenate(
            [split_logps, no_split_logps[:, jnp.newaxis]], axis=1,
        )  # (num_nodes, p * max_cuts + 1)
        gumbel_noise = -jnp.log(-jnp.log(
            random.uniform(k_depth, all_logps.shape, minval=1e-10, maxval=1.0 - 1e-7),
        ))
        chosen = jnp.argmax(all_logps + gumbel_noise, axis=1)  # (num_nodes,)

        # 3. Decode split decisions
        is_no_split = (chosen == p * max_cuts) | (node_counts < 2)
        chosen_feature = (chosen // max_cuts).astype(jnp.int32)
        chosen_cut = chosen % max_cuts
        chosen_split_val = (chosen_cut + 1).astype(jnp.int32)

        # Node indices in the tree array
        node_indices = jnp.arange(num_nodes) + level_start

        # Clamp node_indices to valid range for nodes beyond half_size
        valid_node = node_indices < half_size
        split_mask = ~is_no_split & valid_node

        # 4. Vectorized tree array update
        var_tree = var_tree.at[node_indices].set(
            jnp.where(split_mask,
                       chosen_feature.astype(jnp.uint8),
                       var_tree[node_indices]),
        )
        split_tree = split_tree.at[node_indices].set(
            jnp.where(split_mask,
                       chosen_split_val.astype(jnp.uint8),
                       split_tree[node_indices]),
        )

        # 5. Vectorized node_assignments update — all obs in parallel
        # For each obs, look up which node it's in, get that node's split decision
        obs_local = node_assignments - level_start  # local node index per obs
        in_level = (node_assignments >= level_start) & (node_assignments < level_end)

        # Gather per-obs split decisions from per-node arrays
        # Clamp obs_local to valid range for out-of-level obs (they'll be masked)
        obs_local_safe = jnp.clip(obs_local, 0, num_nodes - 1)
        obs_splits = split_mask[obs_local_safe]  # does this obs's node split?
        obs_feat = chosen_feature[obs_local_safe]  # which feature?
        obs_split_val = chosen_split_val[obs_local_safe]  # which cutpoint?

        # Look up each obs's feature value at the chosen split feature
        obs_x = X_binned[obs_feat, jnp.arange(n)]  # gather: X_binned[f_i, i]
        goes_right = obs_x >= obs_split_val

        node_assignments = jnp.where(
            in_level & obs_splits,
            node_assignments * 2 + goes_right.astype(jnp.int32),
            node_assignments,
        )

    # node_assignments already tracks leaf indices in bartz heap convention
    # (root=1, left=2i, right=2i+1) — no need to re-traverse.
    # Cast to compact dtype (half_size is a Python int, resolved at trace time)
    li_dtype = jnp.uint8 if half_size * 2 <= 256 else jnp.uint16
    return var_tree, split_tree, node_assignments.astype(li_dtype)


def _gfr_sample_leaves(
    key: jax.Array,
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
) -> tuple[jax.Array, jax.Array]:
    """Sample leaf values from posterior given fixed tree structure.

    Parameters
    ----------
    key : PRNG key
    leaf_indices : (n,) leaf assignment for each obs
    resid_conv, resid_sev : (n,) residuals
    conv_mask : (n,) converter mask
    basis : (n,) basis weights
    sigma2_sev : scalar
    tau_conv, tau_sev : scalar leaf prior variances
    tree_size : total nodes in tree heap
    n : number of observations

    Returns
    -------
    (alpha_leaves, beta_leaves) each of shape (tree_size,)
    """
    k_a, k_b = random.split(key)
    all_true = jnp.ones(n, dtype=bool)

    # Conversion leaf posterior (all obs, sigma² = 1 for probit)
    ss_conv = _hurdle_sufficient_stats(
        leaf_indices, resid_conv, all_true, basis, tree_size,
    )
    sum_hr_c, sum_h2_c, _, count_c = ss_conv
    prec_a = sum_h2_c + 1.0 / tau_conv
    mean_a = sum_hr_c / prec_a
    std_a = jnp.sqrt(1.0 / prec_a)
    alpha_leaves = mean_a + std_a * random.normal(k_a, (tree_size,))
    alpha_leaves = jnp.where(count_c > 0, alpha_leaves, 0.0)

    # Severity leaf posterior (converters only)
    ss_sev = _hurdle_sufficient_stats(
        leaf_indices, resid_sev, conv_mask, basis, tree_size,
    )
    sum_hr_s, sum_h2_s, _, _ = ss_sev
    prec_b = sum_h2_s / sigma2_sev + 1.0 / tau_sev
    mean_b = (sum_hr_s / sigma2_sev) / prec_b
    std_b = jnp.sqrt(1.0 / prec_b)
    beta_leaves = mean_b + std_b * random.normal(k_b, (tree_size,))
    beta_leaves = jnp.where(count_c > 0, beta_leaves, 0.0)

    return alpha_leaves, beta_leaves


def _gfr_sweep_forest(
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
    alpha: float,
    beta: float,
    max_depth: int,
    n: int,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
           jax.Array, jax.Array]:
    """One GFR backfitting sweep over all trees in a forest.

    For each tree: add back old contribution, grow new tree from root via
    GFR, sample leaves, subtract new contribution.

    Returns updated (var_trees, split_trees, alpha_trees, beta_trees,
    leaf_indices_all, resid_conv, resid_sev).
    """
    num_trees = var_trees.shape[0]
    tree_size = alpha_trees.shape[1]
    half_size = split_trees.shape[1]
    keys = random.split(key, num_trees)

    # Sequential over trees (backfitting requires it)
    def body(carry, per_tree):
        r_conv, r_sev, a_trees, b_trees, li_all, vt_all, st_all = carry
        tree_idx, tree_key = per_tree

        old_alpha = a_trees[tree_idx]
        old_beta = b_trees[tree_idx]
        old_li = li_all[tree_idx]

        # Add back old contribution
        r_conv = r_conv + old_alpha[old_li] * basis
        r_sev = r_sev + old_beta[old_li] * basis

        # Grow new tree from root
        k_grow, k_leaves = random.split(tree_key)
        new_vt, new_st, new_li = _gfr_grow_tree(
            k_grow, X_binned, r_conv, r_sev, conv_mask, basis,
            max_split, sigma2_sev, tau_conv, tau_sev,
            alpha, beta, max_depth, half_size, max_cuts,
        )

        # Sample leaf values
        new_alpha, new_beta = _gfr_sample_leaves(
            k_leaves, new_li, r_conv, r_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, tree_size, n,
        )

        # Subtract new contribution
        r_conv = r_conv - new_alpha[new_li] * basis
        r_sev = r_sev - new_beta[new_li] * basis

        # Update arrays
        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        li_all = li_all.at[tree_idx].set(new_li)
        vt_all = vt_all.at[tree_idx].set(new_vt)
        st_all = st_all.at[tree_idx].set(new_st)

        return (r_conv, r_sev, a_trees, b_trees, li_all, vt_all, st_all), None

    tree_indices = jnp.arange(num_trees)
    init_carry = (resid_conv, resid_sev, alpha_trees, beta_trees,
                  leaf_indices_all, var_trees, split_trees)
    (r_conv_out, r_sev_out, new_ats, new_bts, new_lis, new_vts, new_sts), _ = lax.scan(
        body, init_carry, (tree_indices, keys),
    )

    return new_vts, new_sts, new_ats, new_bts, new_lis, r_conv_out, r_sev_out


def _gfr_single_chain_sweep(
    mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
    tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
    z, tau_0, tau_hat, key,
    X_binned, max_split, y_log, basis, conv_mask,
    mu_pnt, tau_pnt,
    alpha_mu, beta_mu, alpha_tau, beta_tau, max_depth, max_cuts,
):
    """One GFR sweep for a single chain (mu forest + tau forest + gibbs steps).

    Same structure as _single_chain_step but uses GFR instead of MCMC
    grow/prune for tree structure updates. GFR uses Normal-Normal model
    internally (tau_hat=ones, sigma2_sev=1/tau_0). Gamma arrays (mu_gt,
    tau_gt) are threaded through unchanged — GFR does not update gamma.
    """
    n = X_binned.shape[1]
    key, k_mu, k_tau, k_z, k_sig = random.split(key, 5)

    num_mu = mu_at.shape[0]
    num_tau = tau_at.shape[0]
    tau_conv_mu = jnp.float32(1.0 / num_mu)
    tau_sev_mu = jnp.float32(1.0 / num_mu)
    tau_conv_tau = jnp.float32(1.0 / num_tau)
    tau_sev_tau = jnp.float32(1.0 / num_tau)

    mu_basis = jnp.ones(n, jnp.float32)

    # GFR uses homoscedastic sigma2 (tau_hat=ones during GFR, sigma2=1/tau_0)
    sigma2_sev = 1.0 / jnp.maximum(tau_0, 1e-10)

    # Current predictions
    mu_conv, mu_sev = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)
    tau_conv, tau_sev = _hurdle_evaluate_dual_forest(tau_li, tau_at, tau_bt)

    # === Mu forest GFR sweep ===
    r_conv_mu = z - tau_conv * basis - mu_conv
    r_sev_mu = y_log - tau_sev * basis - mu_sev

    (mu_vt, mu_st, mu_at, mu_bt, mu_li,
     r_conv_mu, r_sev_mu) = _gfr_sweep_forest(
        k_mu, mu_vt, mu_st, mu_at, mu_bt, mu_li,
        X_binned, max_split, r_conv_mu, r_sev_mu,
        conv_mask, mu_basis, sigma2_sev,
        tau_conv_mu, tau_sev_mu,
        alpha_mu, beta_mu, max_depth, n, max_cuts,
    )

    mu_conv_new, mu_sev_new = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)

    # === Tau forest GFR sweep ===
    r_conv_tau = z - mu_conv_new - tau_conv * basis
    r_sev_tau = y_log - mu_sev_new - tau_sev * basis

    (tau_vt, tau_st, tau_at, tau_bt, tau_li,
     r_conv_tau, r_sev_tau) = _gfr_sweep_forest(
        k_tau, tau_vt, tau_st, tau_at, tau_bt, tau_li,
        X_binned, max_split, r_conv_tau, r_sev_tau,
        conv_mask, basis, sigma2_sev,
        tau_conv_tau, tau_sev_tau,
        alpha_tau, beta_tau, max_depth, n, max_cuts,
    )

    tau_conv_new, tau_sev_new = _hurdle_evaluate_dual_forest(tau_li, tau_at, tau_bt)

    # === Sample tau_0 (global precision, conjugate Gamma; tau_hat=ones during GFR) ===
    conv_float = conv_mask.astype(jnp.float32)
    sev_combined = y_log - mu_sev_new - tau_sev_new * basis
    sev_sse = jnp.sum(jnp.where(conv_mask, sev_combined ** 2, 0.0))
    n_conv = jnp.sum(conv_float)
    a_post = 3.0 + n_conv / 2.0
    b_post = jnp.maximum(1.0 + sev_sse / 2.0, 1e-10)
    tau_0 = random.gamma(k_sig, a_post) / b_post

    # === Albert-Chib: sample latent probit z ===
    combined_conv = mu_conv_new + tau_conv_new * basis
    resid_z = truncated_normal_onesided(k_z, (), ~conv_mask, -combined_conv)
    z = combined_conv + resid_z

    return (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
            tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
            z, tau_0, tau_hat, key)


# ---------------------------------------------------------------------------
# CPU GFR via StochTree → bartz format conversion
# ---------------------------------------------------------------------------


def _convert_stochtree_forest_to_bartz(
    container,
    forest_num: int,
    num_trees: int,
    splits_np: np.ndarray,
    max_split_np: np.ndarray,
    half_size: int,
    tree_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a StochTree ForestContainer to bartz's heap-indexed arrays.

    Uses ``container.dump_json_string()`` to bulk-export the entire forest in
    one call (~50ms), then walks the JSON in pure Python. This replaces the
    previous per-node C++ API approach (~30k calls, ~13s per chain).

    StochTree JSON structure per tree:
        internal_nodes, leaves: lists of node IDs
        left[nid], right[nid]: child pointers (-1 for leaves)
        split_index[nid]: feature index (-1 for leaves)
        threshold[nid]: float threshold
        leaf_vector[k]: flattened leaf values (stride = output_dim)

    bartz heap layout: root=1, left=2i, right=2i+1.
    StochTree layout: root=0, children via left[nid]/right[nid].

    Returns (var_trees, split_trees, alpha_trees, beta_trees).
    """
    data = json.loads(container.dump_json_string())
    forest = data[f"forest_{forest_num}"]

    var_trees = np.zeros((num_trees, half_size), dtype=np.int32)
    split_trees = np.zeros((num_trees, half_size), dtype=np.int32)
    alpha_trees = np.zeros((num_trees, tree_size), dtype=np.float32)
    beta_trees = np.zeros((num_trees, tree_size), dtype=np.float32)

    for t in range(num_trees):
        tree = forest[f"tree_{t}"]
        left = tree["left"]        # list[int], indexed by node ID
        right = tree["right"]      # list[int]
        split_idx = tree["split_index"]  # list[int]
        thresh_arr = tree["threshold"]   # list[float]
        leaf_vector = tree.get("leaf_vector")  # list[float], stride=output_dim
        lv_begin = tree.get("leaf_vector_begin")  # list[int], per-node offsets
        leaves_set = set(tree["leaves"])

        # BFS walk: (stochtree_node_id, bartz_heap_index)
        queue = deque([(0, 1)])

        while queue:
            st_node, bartz_idx = queue.popleft()

            if st_node in leaves_set:
                if bartz_idx < tree_size and leaf_vector is not None:
                    start = lv_begin[st_node]  # offset into leaf_vector
                    alpha_trees[t, bartz_idx] = leaf_vector[start]
                    beta_trees[t, bartz_idx] = leaf_vector[start + 1]
                continue

            if bartz_idx >= half_size:
                # Tree deeper than bartz max_depth — truncate to leaf
                if bartz_idx < tree_size and leaf_vector is not None and lv_begin is not None:
                    start = lv_begin[st_node]
                    alpha_trees[t, bartz_idx] = leaf_vector[start]
                    beta_trees[t, bartz_idx] = leaf_vector[start + 1]
                warnings.warn(
                    f"Tree {t} node {st_node} at bartz index {bartz_idx} "
                    f"exceeds half_size {half_size}; truncated to leaf.",
                    stacklevel=2,
                )
                continue

            # Internal node: map threshold to bartz bin index
            feat = split_idx[st_node]
            thresh = thresh_arr[st_node]

            n_valid = int(max_split_np[feat])
            bin_idx = int(np.searchsorted(
                splits_np[feat, :n_valid], thresh, side='right',
            ))
            bin_idx = max(1, min(bin_idx, n_valid))

            var_trees[t, bartz_idx] = feat
            split_trees[t, bartz_idx] = bin_idx

            queue.append((left[st_node], 2 * bartz_idx))
            queue.append((right[st_node], 2 * bartz_idx + 1))

    return var_trees, split_trees, alpha_trees, beta_trees


def _run_cpu_gfr(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    splits_np: np.ndarray,
    max_split_np: np.ndarray,
    config: GPUBCFConfig,
) -> list[dict]:
    """Run GFR warm-start on CPU via StochTree for all chains sequentially.

    Each chain uses all CPU cores via OpenMP (StochTree's C++ backend).
    Returns per-chain dicts with converted tree arrays and latent state.
    """
    if not _HAS_STOCHTREE:
        raise ImportError(
            "gfr_backend='cpu' requires the stochtree package "
            "(feat/hurdle-bcf-two-phase branch). Install from "
            "stochtree-src or set gfr_backend='gpu'."
        )

    half_size = 2 ** (config.max_depth - 1)
    tree_size = 2 ** config.max_depth

    # Reproducible per-chain seeds
    seq = np.random.SeedSequence(config.random_seed)
    chain_seeds = seq.spawn(config.num_chains)

    chain_results = []
    for c in range(config.num_chains):
        seed = int(chain_seeds[c].generate_state(1)[0]) % (2**31)
        print(f"  CPU GFR chain {c + 1}/{config.num_chains}...", flush=True)

        model = HurdleBCFModel()
        model.sample_gfr(
            X_train=X,
            Z_train=Z,
            y_train=Y_rev,
            pi_train=None,  # No propensity — keeps feature space aligned with bartz
            num_trees_mu=config.num_trees_mu,
            num_trees_tau=config.num_trees_tau,
            alpha_mu=config.alpha_mu,
            beta_mu=config.beta_mu,
            alpha_tau=config.alpha_tau,
            beta_tau=config.beta_tau,
            min_samples_leaf=config.min_samples_leaf,
            max_depth=config.max_depth - 1,  # StochTree counts splits, bartz counts levels
            cutpoint_grid_size=config.num_cuts,
            num_gfr=config.num_gfr_sweeps,
            expected_mcmc=0,  # We only want GFR, MCMC runs on GPU
            random_seed=seed,
        )

        # Convert last GFR forest to bartz format
        last_forest = model._container_mu.num_samples() - 1
        mu_var, mu_split, mu_alpha, mu_beta = _convert_stochtree_forest_to_bartz(
            model._container_mu, last_forest, config.num_trees_mu,
            splits_np, max_split_np, half_size, tree_size,
        )
        tau_var, tau_split, tau_alpha, tau_beta = _convert_stochtree_forest_to_bartz(
            model._container_tau, last_forest, config.num_trees_tau,
            splits_np, max_split_np, half_size, tree_size,
        )

        chain_results.append({
            "mu_var": mu_var,
            "mu_split": mu_split,
            "mu_alpha": mu_alpha,
            "mu_beta": mu_beta,
            "tau_var": tau_var,
            "tau_split": tau_split,
            "tau_alpha": tau_alpha,
            "tau_beta": tau_beta,
            "z_star": np.asarray(model._z_star, dtype=np.float32),
            "sigma2_cont": np.float32(model._sigma2_cont),
        })

        # Print GFR diagnostic
        print(f"    sigma2={model._sigma2_cont:.4f}", flush=True)

    return chain_results


def _assemble_carry_from_cpu_gfr(
    chain_results: list[dict],
    X_binned: jax.Array,
    config: GPUBCFConfig,
    n: int,
) -> tuple:
    """Construct the 16-element carry tuple from per-chain CPU GFR results.

    Stacks per-chain tree arrays, computes leaf_indices by traversing the
    converted trees on GPU via bartz's traverse_forest, and assembles the
    carry in identical format to the GPU GFR path.

    Carry format: (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
                   tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
                   z, tau_0, tau_hat, keys)
    """
    num_chains = config.num_chains

    # Stack per-chain arrays → (num_chains, num_trees, ...)
    mu_var_trees = jnp.array(np.stack([r["mu_var"] for r in chain_results]))
    mu_split_trees = jnp.array(np.stack([r["mu_split"] for r in chain_results]))
    mu_alpha_trees = jnp.array(np.stack([r["mu_alpha"] for r in chain_results]))
    mu_beta_trees = jnp.array(np.stack([r["mu_beta"] for r in chain_results]))

    tau_var_trees = jnp.array(np.stack([r["tau_var"] for r in chain_results]))
    tau_split_trees = jnp.array(np.stack([r["tau_split"] for r in chain_results]))
    tau_alpha_trees = jnp.array(np.stack([r["tau_alpha"] for r in chain_results]))
    tau_beta_trees = jnp.array(np.stack([r["tau_beta"] for r in chain_results]))

    # Compute leaf_indices on GPU by traversing the converted trees.
    # _traverse_forest expects (num_trees, half_size) and returns (num_trees, n).
    # We vmap over chains.
    @jax.jit
    @jax.vmap
    def traverse_all_chains(var_trees, split_trees):
        return _traverse_forest(X_binned, var_trees, split_trees)

    li_dtype = _leaf_index_dtype(config.max_depth)
    mu_leaf_indices = traverse_all_chains(mu_var_trees, mu_split_trees).astype(li_dtype)
    tau_leaf_indices = traverse_all_chains(tau_var_trees, tau_split_trees).astype(li_dtype)

    # Transfer latent state; convert sigma2_cont → tau_0
    z_all = jnp.array(np.stack([r["z_star"] for r in chain_results]))
    sigma2_cpu = np.array([r["sigma2_cont"] for r in chain_results])
    tau0_all = jnp.array((1.0 / np.maximum(sigma2_cpu, 1e-10)).astype(np.float32))

    # Initialize gamma trees at 1.0 (neutral) — CPU GFR doesn't run gamma sampling
    mu_tree_size = mu_alpha_trees.shape[2]
    tau_tree_size = tau_alpha_trees.shape[2]
    mu_gamma_trees = jnp.ones((num_chains, config.num_trees_mu, mu_tree_size), jnp.float32)
    tau_gamma_trees = jnp.ones((num_chains, config.num_trees_tau, tau_tree_size), jnp.float32)

    # Initialize tau_hat at 1.0 (uniform precision) — CPU GFR is homoscedastic
    tau_hat_all = jnp.ones((num_chains, n), jnp.float32)

    # Generate chain PRNG keys (offset from GFR seeds to avoid collision)
    key = random.key(config.random_seed + 1_000_000)
    chain_keys = random.split(key, num_chains)

    return (
        mu_var_trees, mu_split_trees, mu_alpha_trees, mu_beta_trees,
        mu_gamma_trees, mu_leaf_indices,
        tau_var_trees, tau_split_trees, tau_alpha_trees, tau_beta_trees,
        tau_gamma_trees, tau_leaf_indices,
        z_all, tau0_all, tau_hat_all, chain_keys,
    )


def _gfr_warmstart(carry, shared, num_sweeps, n,
                    alpha_mu, beta_mu, alpha_tau, beta_tau, max_depth):
    """Run GFR warm-start sweeps across all chains.

    Uses a Python loop over sweeps (each sweep is JIT'd). Each chain
    gets independent tree structures via different PRNG keys.

    Parameters
    ----------
    carry : 13-tuple of per-chain state (same shape as MCMC carry)
    shared : 7-tuple of broadcast data
    num_sweeps : number of GFR sweeps to run
    n : number of observations
    alpha_mu, beta_mu, alpha_tau, beta_tau : tree prior hyperparameters
    max_depth : maximum tree depth
    """
    (X_binned, max_split, y_log, basis, conv_mask,
     mu_pnt, tau_pnt, _msl) = shared

    # Compute max_cuts as a Python int BEFORE JIT tracing
    max_cuts = int(max_split.max()) + 1

    @jax.jit
    def one_gfr_sweep(carry):
        def per_chain(chain_carry):
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k) = chain_carry
            return _gfr_single_chain_sweep(
                mvt, mst, mat, mbt, mgt, mli,
                tvt, tst, tat, tbt, tgt, tli,
                z_, tau0_, th_, k,
                X_binned, max_split, y_log, basis, conv_mask,
                mu_pnt, tau_pnt,
                alpha_mu, beta_mu, alpha_tau, beta_tau, max_depth, max_cuts,
            )
        return jax.vmap(per_chain)(carry)

    sweep_times: list[dict[str, Any]] = []
    for sweep in range(num_sweeps):
        t_sweep = time.time()
        carry = one_gfr_sweep(carry)
        # Quick tau_0 diagnostic (index 13 in new carry)
        tau0_vals = carry[13]  # tau_0 per chain
        sweep_sec = time.time() - t_sweep
        sweep_times.append({"sweep": sweep + 1, "seconds": round(sweep_sec, 2)})
        print(f"  GFR sweep {sweep + 1}/{num_sweeps}: "
              f"sigma2={float(jnp.mean(1.0 / jnp.maximum(tau0_vals, 1e-10))):.4f} ({sweep_sec:.1f}s)",
              flush=True)

    return carry, sweep_times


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
    p_nonterminal: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, bool]:
    """Propose a PRUNE move on a single hurdle tree.

    Picks a random singly-internal node (both children are leaves),
    converts it to a leaf by zeroing its split. Returns proposed tree
    and full structural+proposal log-ratio for MH (matching grow's
    return convention).

    Returns
    -------
    (new_var_tree, new_split_tree, log_ratio_full, allowed)
    """
    half_size = split_tree.shape[0]

    si_mask = is_leaves_parent(split_tree)
    n_si = jnp.sum(si_mask)

    si_probs = jnp.where(si_mask, 1.0, 0.0)
    si_probs = si_probs / jnp.maximum(si_probs.sum(), 1.0)
    node_idx = random.choice(key, half_size, p=si_probs)

    allowed = n_si > 0

    new_split_tree = split_tree.at[node_idx].set(0)
    new_var_tree = var_tree.at[node_idx].set(0)

    # Structural prior ratio (negative of grow's)
    depth = jnp.floor(jnp.log2(jnp.maximum(node_idx, 1).astype(jnp.float32))).astype(jnp.int32)
    p_split = p_nonterminal[jnp.minimum(depth, p_nonterminal.shape[0] - 1)]
    child_depth = depth + 1
    p_split_child = jnp.where(
        child_depth < p_nonterminal.shape[0],
        p_nonterminal[jnp.minimum(child_depth, p_nonterminal.shape[0] - 1)],
        0.0,
    )
    log_struct = (
        jnp.log(1 - p_split) - jnp.log(p_split)
        - 2 * jnp.log(1 - p_split_child)
    )

    # Proposal ratio
    n_leaves_after = jnp.sum(is_actual_leaf(split_tree)) - 1
    log_proposal = (
        jnp.log(1.0 / jnp.maximum(n_leaves_after, 1).astype(jnp.float32))
        - jnp.log(1.0 / jnp.maximum(n_si, 1).astype(jnp.float32))
    )

    return new_var_tree, new_split_tree, log_struct + log_proposal, allowed


# ---------------------------------------------------------------------------
# Joint hurdle: 3-stage parallel/sequential stepping
# ---------------------------------------------------------------------------
#
# Restructured from per-tree sequential stepping to bartz's proven pattern:
#   Stage 1 (vmap): Propose grow/prune for ALL trees, pre-traverse, pre-sample
#   Stage 2 (scan): For each tree — suff stats, MH, leaf sample, backfit
#   Stage 3 (vmap): Apply accepted structural moves
#
# This reduces kernel launches from ~1500 to ~3 per forest per iteration.
# ---------------------------------------------------------------------------


def _propose_single_tree(
    key: jax.Array,
    var_tree: jax.Array,
    split_tree: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    p_nonterminal: jax.Array,
    min_samples_leaf: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Propose a grow/prune move for one tree and pre-traverse.

    Returns (prop_var, prop_split, prop_leaf_indices, log_ratio, allowed, log_u).
    """
    k_move, k_grow, k_prune, k_u = random.split(key, 4)

    n_si = jnp.sum(is_leaves_parent(split_tree))
    force_grow = n_si == 0
    do_grow = jnp.where(force_grow, True, random.uniform(k_move) < 0.5)

    grow_var, grow_split, grow_lr, grow_ok = _hurdle_propose_grow(
        k_grow, var_tree, split_tree, X_binned, max_split, p_nonterminal,
    )
    prune_var, prune_split, prune_lr, prune_ok = _hurdle_propose_prune(
        k_prune, var_tree, split_tree, p_nonterminal,
    )

    prop_var = jnp.where(do_grow, grow_var, prune_var)
    prop_split = jnp.where(do_grow, grow_split, prune_split)
    log_ratio = jnp.where(do_grow, grow_lr, prune_lr)
    allowed = jnp.where(do_grow, grow_ok, prune_ok)
    log_u = jnp.log(random.uniform(k_u))

    # Pre-traverse proposed tree to get leaf indices
    prop_li = _traverse_forest(
        X_binned, prop_var[jnp.newaxis], prop_split[jnp.newaxis],
    )[0]
    # Cast to carry-compatible dtype (split_tree.shape[0] is static at trace time)
    tree_size_static = 2 * split_tree.shape[0]
    prop_li = prop_li.astype(jnp.uint8 if tree_size_static <= 256 else jnp.uint16)

    # Enforce min_samples_leaf: reject proposals where any leaf has too few obs
    n = X_binned.shape[1]
    tree_size = tree_size_static
    leaf_counts = jnp.zeros(tree_size, dtype=jnp.int32).at[prop_li].add(1)
    occupied = leaf_counts > 0
    min_count = jnp.min(jnp.where(occupied, leaf_counts, n))
    allowed = allowed & (min_count >= min_samples_leaf)

    return prop_var, prop_split, prop_li, log_ratio, allowed, log_u


# ---------------------------------------------------------------------------
# Joint hurdle: forest-level backfitting sweep (3-stage)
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
    gamma_trees: jax.Array,
    leaf_indices_all: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    tau_hat: jax.Array,
    tau_0: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    a_gamma: jax.Array,
    b_gamma: jax.Array,
    a_tau: jax.Array,
    b_tau: jax.Array,
    kappa: jax.Array,
    p_nonterminal: jax.Array,
    n: int,
    min_samples_leaf: jax.Array = jnp.int32(5),
    freeze_gamma: bool = False,
    sev_weight: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One backfitting sweep via 3-stage parallel/sequential pattern.

    Stage 1 (vmap over trees): Propose grow/prune, pre-traverse proposed
        structures, pre-sample noise for leaf posteriors.
    Stage 2 (lax.scan over trees): For each tree — add back old contribution,
        compute joint lml for current & proposed, accept/reject, sample
        leaves from posterior, backfit residuals. Per-leaf gamma is updated
        via Normal-Gamma conjugate sampling.
    Stage 3 (vmap over trees): Apply accepted structural moves to var_tree
        and split_tree arrays.

    Returns updated (var_trees, split_trees, alpha_trees, beta_trees,
    gamma_trees, leaf_indices_all, tau_hat, accepted_all).
    """

    num_trees = var_trees.shape[0]
    tree_size = alpha_trees.shape[1]
    k_propose, k_noise = random.split(key)

    # === Stage 1: Parallel proposals (vmap across trees) ===
    propose_keys = random.split(k_propose, num_trees)
    (prop_var_trees, prop_split_trees, prop_leaf_indices,
     log_ratios, allowed_all, log_u_all) = jax.vmap(
        _propose_single_tree,
        in_axes=(0, 0, 0, None, None, None, None),
    )(propose_keys, var_trees, split_trees, X_binned, max_split, p_nonterminal,
      min_samples_leaf)

    # Pre-sample noise for leaf posteriors (one draw per tree per node)
    k_a, k_b, k_gamma_master = random.split(k_noise, 3)
    noise_alpha = random.normal(k_a, (num_trees, tree_size))
    noise_beta = random.normal(k_b, (num_trees, tree_size))
    # Per-tree PRNG keys for gamma sampling (random.gamma needs explicit keys)
    gamma_keys = random.split(k_gamma_master, num_trees)

    # === Stage 2: Accept + leaf sample + backfit ===
    all_true = jnp.ones(n, dtype=bool)

    # --- Sequential path ---
    def sequential_body(carry, per_tree):
        r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry = carry
        (tree_idx, prop_li, log_ratio_struct,
         allow, lu, noise_a, noise_b, key_gamma) = per_tree

        old_alpha = a_trees[tree_idx]
        old_beta = b_trees[tree_idx]
        old_gamma = g_trees[tree_idx]  # (tree_size,) per-leaf precision multipliers
        old_li = li_all[tree_idx]

        # Multiplicative backfit: divide out this tree's old gamma contribution
        tau_hat_carry = tau_hat_carry / jnp.maximum(old_gamma[old_li], 1e-10)

        # Add back old tree contribution to residuals
        r_conv = r_conv + old_alpha[old_li] * basis
        r_sev = r_sev + old_beta[old_li] * basis

        # Per-observation precision (without this tree's gamma)
        precision = tau_0 * tau_hat_carry

        # Current joint lml (Normal-Gamma severity)
        lml_current = _log_marginal_hurdle_tree_ng(
            old_li, r_conv, r_sev, conv_mask, basis,
            precision, tau_conv, a_tau, b_tau, kappa, tree_size, n,
            sev_weight,
        )

        # Proposed joint lml
        lml_proposed = _log_marginal_hurdle_tree_ng(
            prop_li, r_conv, r_sev, conv_mask, basis,
            precision, tau_conv, a_tau, b_tau, kappa, tree_size, n,
            sev_weight,
        )

        # Accept/reject
        log_accept = log_ratio_struct + lml_proposed - lml_current
        accepted = allow & (lu < log_accept)

        # Select winning leaf indices
        final_li = jnp.where(accepted, prop_li, old_li)

        # Sample alpha leaves (conversion: all visitors, sigma²=1, unchanged)
        ss_conv = _hurdle_sufficient_stats(
            final_li, r_conv, all_true, basis, tree_size,
        )
        sum_hr_c, sum_h2_c, _, count_c = ss_conv
        prec_alpha = sum_h2_c + 1.0 / tau_conv
        mean_alpha = sum_hr_c / prec_alpha
        std_alpha = jnp.sqrt(1.0 / prec_alpha)
        new_alpha = mean_alpha + std_alpha * noise_a
        new_alpha = jnp.where(count_c > 0, new_alpha, 0.0)

        # Sample beta leaves (severity: Normal posterior, converters only)
        # Using precision-weighted suff stats from Normal-Gamma model
        ss_sev = _hurdle_sufficient_stats_ng(
            final_li, r_sev, conv_mask, basis, precision, tree_size,
        )
        sum_vr_s, sum_vh2_s, sum_vr2_s, _, count_s = ss_sev

        prec_beta = sum_vh2_s + kappa
        mean_beta = sum_vr_s / jnp.maximum(prec_beta, 1e-10)
        std_beta = jnp.sqrt(1.0 / jnp.maximum(prec_beta, 1e-10))
        new_beta = mean_beta + std_beta * noise_b
        new_beta = jnp.where(count_s > 0, new_beta, 0.0)

        # Sample gamma leaves from Gamma posterior (Normal-Gamma conjugacy)
        # After sampling beta, per-leaf SSE = sum_vr2 - 2*beta*sum_vr + beta^2*sum_vh2
        leaf_sse = sum_vr2_s - 2.0 * new_beta * sum_vr_s + new_beta ** 2 * sum_vh2_s
        leaf_sse = jnp.maximum(leaf_sse, 0.0)
        a_gam_post = a_gamma + count_s / 2.0
        b_gam_post = b_gamma + 0.5 * leaf_sse
        b_gam_post = jnp.maximum(b_gam_post, 1e-10)
        # Sample: gamma ~ Gamma(a_post, b_post) → JAX gives Gamma(a,1), scale by 1/b_post
        raw_gamma = random.gamma(key_gamma, a_gam_post)  # (tree_size,)
        new_gamma = raw_gamma / b_gam_post
        new_gamma = jnp.clip(new_gamma, 1e-4, 1e4)
        # Uninhabited leaves: neutral multiplicative identity = 1.0
        new_gamma = jnp.where(count_s > 0, new_gamma, 1.0)

        # If freeze_gamma, keep gamma at 1.0 (captured at trace time)
        if freeze_gamma:
            new_gamma = jnp.ones_like(new_gamma)

        # Backfit: subtract new contribution
        r_conv = r_conv - new_alpha[final_li] * basis
        r_sev = r_sev - new_beta[final_li] * basis

        # Multiplicative backfit: multiply in this tree's new gamma
        tau_hat_carry = tau_hat_carry * new_gamma[final_li]

        # Update arrays
        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        g_trees = g_trees.at[tree_idx].set(new_gamma)
        li_all = li_all.at[tree_idx].set(final_li)

        return (r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry), accepted

    tree_indices = jnp.arange(num_trees)
    scan_inputs = (
        tree_indices, prop_leaf_indices, log_ratios,
        allowed_all, log_u_all, noise_alpha, noise_beta, gamma_keys,
    )
    init_carry = (resid_conv, resid_sev, alpha_trees, beta_trees,
                  gamma_trees, leaf_indices_all, tau_hat)
    (_, _, new_ats, new_bts, new_gts, new_lis, new_tau_hat), accepted_all = lax.scan(
        sequential_body, init_carry, scan_inputs,
    )

    # === Stage 3: Parallel structural updates (vmap across trees) ===
    new_vts = jnp.where(
        accepted_all[:, jnp.newaxis], prop_var_trees, var_trees,
    )
    new_sts = jnp.where(
        accepted_all[:, jnp.newaxis], prop_split_trees, split_trees,
    )

    return new_vts, new_sts, new_ats, new_bts, new_gts, new_lis, new_tau_hat, accepted_all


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

    Supports multi-chain via jax.vmap and chunked execution with live
    diagnostics between chunks. Set config.num_chains > 1 for multi-chain.

    Parameters
    ----------
    X : (n, p) covariate matrix
    Z : (n,) treatment indicator (0/1)
    Y_rev : (n,) revenue outcome (0 for non-converters)
    propensity : (n,) propensity scores (reserved)
    config : GPUBCFConfig
    """
    start = time.time()
    t_phase = time.time()  # phase boundary timer
    n = X.shape[0]
    num_chains = config.num_chains
    basis = _compute_basis(Z)
    converter_mask = (Y_rev > 0)
    Y_log = np.zeros(n, dtype=np.float32)
    Y_log[converter_mask] = np.log(
        np.clip(Y_rev[converter_mask], 1e-10, None),
    ).astype(np.float32)

    # Preprocess covariates
    X_binned, max_split, splits = _preprocess_covariates(X, config.num_cuts)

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
    li_dtype = _leaf_index_dtype(config.max_depth)
    mu_var_trees = mu_state.forest.var_tree
    mu_split_trees = mu_state.forest.split_tree
    mu_alpha_trees = jnp.zeros_like(mu_state.forest.leaf_tree)
    mu_beta_trees = jnp.zeros_like(mu_state.forest.leaf_tree)
    mu_leaf_indices = mu_state.forest.leaf_indices.astype(li_dtype)
    mu_p_nt = mu_state.forest.p_nonterminal

    tau_var_trees = tau_state.forest.var_tree
    tau_split_trees = tau_state.forest.split_tree
    tau_alpha_trees = jnp.zeros_like(tau_state.forest.leaf_tree)
    tau_beta_trees = jnp.zeros_like(tau_state.forest.leaf_tree)
    tau_leaf_indices = tau_state.forest.leaf_indices.astype(li_dtype)
    tau_p_nt = tau_state.forest.p_nonterminal

    # Compute Normal-Gamma hyperparameters via Linero moment-matching
    # Per-forest tree count (not T_mu + T_tau) — gamma controls within-forest variance
    a_gamma_py, b_gamma_py = _solve_gamma_prior(config.num_trees_tau, config.var_tau_sev)
    # a_tau / b_tau for Normal-Gamma leaf lml (same as gamma prior moments)
    a_tau_ng_py = a_gamma_py
    b_tau_ng_py = b_gamma_py

    # Convert to JAX
    z_jax = jnp.asarray(z_init, dtype=jnp.float32)
    y_log_jax = jnp.asarray(Y_log, dtype=jnp.float32)
    basis_jax = jnp.asarray(basis, dtype=jnp.float32)
    conv_mask_jax = jnp.asarray(converter_mask, dtype=bool)

    # Replicate per-chain state with distinct PRNG keys
    key = random.key(config.random_seed)
    chain_keys = random.split(key, num_chains)

    def replicate(arr):
        return jnp.broadcast_to(arr, (num_chains,) + arr.shape).copy()

    mu_tree_size = mu_alpha_trees.shape[1]
    tau_tree_size = tau_alpha_trees.shape[1]
    # Initialize gamma trees at 1.0 (neutral multiplicative identity)
    mu_gamma_init = jnp.ones((config.num_trees_mu, mu_tree_size), jnp.float32)
    tau_gamma_init = jnp.ones((config.num_trees_tau, tau_tree_size), jnp.float32)
    # Initialize tau_hat at 1.0 and tau_0 at 1.0 (homoscedastic start)
    tau_hat_init = jnp.ones(n, jnp.float32)
    tau_0_init = jnp.float32(1.0)

    carry = (
        replicate(mu_var_trees), replicate(mu_split_trees),
        replicate(mu_alpha_trees), replicate(mu_beta_trees),
        replicate(mu_gamma_init), replicate(mu_leaf_indices),
        replicate(tau_var_trees), replicate(tau_split_trees),
        replicate(tau_alpha_trees), replicate(tau_beta_trees),
        replicate(tau_gamma_init), replicate(tau_leaf_indices),
        replicate(z_jax), replicate(tau_0_init), replicate(tau_hat_init),
        chain_keys,
    )

    shared = (
        X_binned, max_split,
        y_log_jax, basis_jax, conv_mask_jax,
        mu_p_nt, tau_p_nt,
        jnp.int32(config.min_samples_leaf),
    )

    data_prep_seconds = time.time() - t_phase

    # --- GFR warm-start phase (before MCMC) ---
    t_phase = time.time()
    gfr_sweep_times: list[dict[str, Any]] = []
    if config.num_gfr_sweeps > 0:
        if config.gfr_backend == "cpu":
            # CPU GFR via StochTree (fast C++ OpenMP)
            splits_np = np.asarray(splits)
            max_split_np = np.asarray(max_split, dtype=np.int32)
            print(f"  CPU GFR warm-start: {config.num_gfr_sweeps} sweeps, "
                  f"{config.num_chains} chain(s)...", flush=True)
            t_gfr = time.time()
            chain_results = _run_cpu_gfr(
                X, Z, Y_rev, splits_np, max_split_np, config,
            )
            carry = _assemble_carry_from_cpu_gfr(
                chain_results, X_binned, config, n,
            )
            print(f"  CPU GFR complete ({time.time() - t_gfr:.1f}s)", flush=True)
        else:
            # Existing GPU GFR (JAX)
            print(f"  GFR warm-start: {config.num_gfr_sweeps} sweeps...",
                  flush=True)
            carry, gpu_gfr_sweep_times = _gfr_warmstart(
                carry, shared, config.num_gfr_sweeps, n,
                config.alpha_mu, config.beta_mu,
                config.alpha_tau, config.beta_tau,
                config.max_depth,
            )
            gfr_sweep_times = gpu_gfr_sweep_times
            print(f"  GFR warm-start complete", flush=True)

    gfr_seconds = time.time() - t_phase

    # Chunk parameters
    t_phase = time.time()
    mcmc_chunk_times: list[dict[str, Any]] = []
    chunk_len = config.diagnostic_interval
    n_burnin_chunks = config.num_burnin // chunk_len
    n_mcmc_chunks = config.num_mcmc // chunk_len
    # Handle remainder if num_burnin/num_mcmc not divisible by chunk_len
    burnin_remainder = config.num_burnin % chunk_len
    mcmc_remainder = config.num_mcmc % chunk_len

    thin = config.thin_factor
    total_chunks = n_burnin_chunks + (1 if burnin_remainder else 0) + \
        n_mcmc_chunks + (1 if mcmc_remainder else 0)
    diag_log = []

    # NG hyperparams as kwargs for _run_chunk/_run_sampling_chunk
    _ng_kwargs = dict(
        a_gamma=a_gamma_py, b_gamma=b_gamma_py,
        a_tau_ng=a_tau_ng_py, b_tau_ng=b_tau_ng_py,
        kappa_ng=float(config.kappa_sev),
        tau0_a_prior=float(config.tau0_a_prior),
        tau0_b_prior=float(config.tau0_b_prior),
        freeze_gamma=bool(config.freeze_gamma),
        sev_weight=1.0,  # Placeholder for future VALOR focal weighting
    )

    # --- Burn-in phase (discard samples) ---
    chunk_idx = 0
    for i in range(n_burnin_chunks):
        chunk_idx += 1
        t_chunk = time.time()
        carry, tau0_trace, mu_ar_trace, tau_ar_trace = _run_chunk(
            carry, shared, chunk_len, n,
            **_ng_kwargs,
        )
        # Use tau0 trace as the diagnostic scalar (convert to sigma2 for display)
        s2_np = 1.0 / np.maximum(np.array(tau0_trace), 1e-10)  # (chunk_len, num_chains)
        th_qs = _tau_hat_quantiles_from_carry(carry)
        diag_entry = _between_chunk_diagnostics(
            s2_np, chunk_idx, total_chunks, "burnin", diag_log, th_qs,
        )
        diag_entry["mu_accept_rate"] = float(np.array(mu_ar_trace).mean())
        diag_entry["tau_accept_rate"] = float(np.array(tau_ar_trace).mean())
        diag_log.append(diag_entry)
        mcmc_chunk_times.append({
            "chunk": chunk_idx, "seconds": round(time.time() - t_chunk, 2),
            "phase": "burnin",
        })

    if burnin_remainder > 0:
        chunk_idx += 1
        t_chunk = time.time()
        carry, tau0_trace, mu_ar_trace, tau_ar_trace = _run_chunk(
            carry, shared, burnin_remainder, n,
            **_ng_kwargs,
        )
        s2_np = 1.0 / np.maximum(np.array(tau0_trace), 1e-10)
        th_qs = _tau_hat_quantiles_from_carry(carry)
        diag_entry = _between_chunk_diagnostics(
            s2_np, chunk_idx, total_chunks, "burnin", diag_log, th_qs,
        )
        diag_entry["mu_accept_rate"] = float(np.array(mu_ar_trace).mean())
        diag_entry["tau_accept_rate"] = float(np.array(tau_ar_trace).mean())
        diag_log.append(diag_entry)
        mcmc_chunk_times.append({
            "chunk": chunk_idx, "seconds": round(time.time() - t_chunk, 2),
            "phase": "burnin",
        })

    # --- MCMC sampling phase (compose RPV CATE on GPU, transfer only result) ---
    all_rpv, all_sigma2 = [], []
    # Optional per-draw channel sample retention (CPU numpy arrays)
    all_p0: list[np.ndarray] = [] if config.retain_channel_samples else None  # type: ignore[assignment]
    all_p1: list[np.ndarray] = [] if config.retain_channel_samples else None  # type: ignore[assignment]
    all_sev0: list[np.ndarray] = [] if config.retain_channel_samples else None  # type: ignore[assignment]
    all_sev1: list[np.ndarray] = [] if config.retain_channel_samples else None  # type: ignore[assignment]
    # Accumulate channel mean sums for running average
    p0_sum = np.zeros(n, dtype=np.float32)
    p1_sum = np.zeros(n, dtype=np.float32)
    sev0_sum = np.zeros(n, dtype=np.float32)
    sev1_sum = np.zeros(n, dtype=np.float32)
    total_sc_samples = 0  # count of (S_chunk * C) for mean normalization

    # Optional trace persistence for full posterior analysis
    trace_dir: Path | None = None
    if config.trace_path is not None:
        trace_dir = Path(config.trace_path)
        trace_dir.mkdir(parents=True, exist_ok=True)

    def _process_sampling_chunk(
        carry, chunk_length, chunk_idx, trace_chunk_idx,
    ):
        """Run one sampling chunk, compose on GPU, transfer composed result."""
        nonlocal total_sc_samples
        (carry, tau0_trace, mu_b, tau_b, mu_c, tau_c, tau0_kept,
         mu_ar_trace, tau_ar_trace) = _run_sampling_chunk(
            carry, shared, chunk_length, thin, n,
            **_ng_kwargs,
        )

        # Compose RPV CATE on GPU — mu_b etc. are (S_chunk, C, n) JAX arrays
        # tau0_kept: (S_kept, num_chains) — use as sigma2=1/tau0 for compose
        sigma2_for_compose = 1.0 / jnp.maximum(tau0_kept, 1e-10)
        (rpv_chunk, _p0_chunk, _p1_chunk, _sev0_chunk, _sev1_chunk,
         p0_s, p1_s, sev0_s, sev1_s) = _compose_rpv_cate_jax(
            mu_b, tau_b, mu_c, tau_c, sigma2_for_compose,
        )

        # Transfer only composed result + sums to CPU (float32)
        all_rpv.append(np.array(rpv_chunk, dtype=np.float32))
        all_sigma2.append(np.array(tau0_kept, dtype=np.float32))  # store tau_0

        # Optionally retain per-draw channel arrays on CPU
        if all_p0 is not None:
            all_p0.append(np.array(_p0_chunk, dtype=np.float32))
            all_p1.append(np.array(_p1_chunk, dtype=np.float32))
            all_sev0.append(np.array(_sev0_chunk, dtype=np.float32))
            all_sev1.append(np.array(_sev1_chunk, dtype=np.float32))
        p0_sum[:] += np.array(p0_s, dtype=np.float32)
        p1_sum[:] += np.array(p1_s, dtype=np.float32)
        sev0_sum[:] += np.array(sev0_s, dtype=np.float32)
        sev1_sum[:] += np.array(sev1_s, dtype=np.float32)
        s_chunk = rpv_chunk.shape[0]
        c_chunk = rpv_chunk.shape[1]
        total_sc_samples += s_chunk * c_chunk

        # Optional: write raw channel arrays to disk for offline analysis
        if trace_dir is not None:
            np.savez(
                trace_dir / f"chunk_{trace_chunk_idx:03d}.npz",
                mu_b=np.array(mu_b, dtype=np.float32),
                tau_b=np.array(tau_b, dtype=np.float32),
                mu_c=np.array(mu_c, dtype=np.float32),
                tau_c=np.array(tau_c, dtype=np.float32),
                tau0=np.array(tau0_kept, dtype=np.float32),
            )

        # Between-chunk diagnostics (CPU-side, uses tau0 trace as sigma2)
        s2_np = 1.0 / np.maximum(np.array(tau0_trace), 1e-10)
        th_qs = _tau_hat_quantiles_from_carry(carry)
        diag_entry = _between_chunk_diagnostics(
            s2_np, chunk_idx, total_chunks, "mcmc", diag_log, th_qs,
        )
        diag_entry["mu_accept_rate"] = float(np.array(mu_ar_trace).mean())
        diag_entry["tau_accept_rate"] = float(np.array(tau_ar_trace).mean())
        diag_log.append(diag_entry)
        return carry

    trace_chunk_idx = 0
    for i in range(n_mcmc_chunks):
        chunk_idx += 1
        t_chunk = time.time()
        carry = _process_sampling_chunk(
            carry, chunk_len, chunk_idx, trace_chunk_idx,
        )
        mcmc_chunk_times.append({
            "chunk": chunk_idx, "seconds": round(time.time() - t_chunk, 2),
            "phase": "mcmc",
        })
        trace_chunk_idx += 1

    if mcmc_remainder > 0:
        chunk_idx += 1
        t_chunk = time.time()
        carry = _process_sampling_chunk(
            carry, mcmc_remainder, chunk_idx, trace_chunk_idx,
        )
        mcmc_chunk_times.append({
            "chunk": chunk_idx, "seconds": round(time.time() - t_chunk, 2),
            "phase": "mcmc",
        })

    mcmc_seconds = time.time() - t_phase

    # Assemble results: concatenate across chunks, then reshape across chains
    t_phase = time.time()
    # rpv chunks: (S_chunk, C, n) → concatenated (S_per_chain, C, n)
    rpv_all = np.concatenate(all_rpv, axis=0)    # (S_per_chain, C, n)
    s2_all = np.concatenate(all_sigma2, axis=0)  # (S_per_chain, C) — tau_0 samples

    # Reshape to (n, S_total): (S, C, n) -> (n, S*C)
    S_per = rpv_all.shape[0]
    rpv_out = rpv_all.transpose(2, 0, 1).reshape(n, S_per * num_chains)
    tau0_out = s2_all.reshape(S_per * num_chains)

    # Reshape retained channel samples identically
    p0_out = p1_out = sev0_out = sev1_out = None
    if all_p0 is not None:
        p0_out = np.concatenate(all_p0, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)
        p1_out = np.concatenate(all_p1, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)
        sev0_out = np.concatenate(all_sev0, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)
        sev1_out = np.concatenate(all_sev1, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)

    # Normalize channel mean sums → means
    p0_mean = p0_sum / total_sc_samples
    p1_mean = p1_sum / total_sc_samples
    sev0_mean = sev0_sum / total_sc_samples
    sev1_mean = sev1_sum / total_sc_samples

    compose_seconds = time.time() - t_phase

    elapsed = time.time() - start

    # PPC summary — vectorized binned comparison of posterior means vs observed
    t_phase = time.time()
    ppc = _compute_ppc_summary(
        p0_mean=p0_mean, p1_mean=p1_mean,
        sev0_mean=sev0_mean, sev1_mean=sev1_mean,
        Z=Z, Y_rev=Y_rev, converter_mask=converter_mask,
    )

    # Compile final diagnostics
    diagnostics = _compile_diagnostics(diag_log, s2_all) if diag_log else None
    if diagnostics is None:
        diagnostics = {}
    diagnostics["ppc"] = ppc
    diagnostics_seconds = time.time() - t_phase

    # Build phase timing breakdown
    phase_timing = {
        "data_prep_seconds": round(data_prep_seconds, 2),
        "gfr_seconds": round(gfr_seconds, 2),
        "gfr_sweeps": gfr_sweep_times,
        "mcmc_seconds": round(mcmc_seconds, 2),
        "mcmc_chunks": mcmc_chunk_times,
        "compose_seconds": round(compose_seconds, 2),
        "diagnostics_seconds": round(diagnostics_seconds, 2),
        "total_seconds": round(elapsed, 2),
    }

    return JointGPUBCFResult(
        rpv_cate_samples=rpv_out,
        p0_mean=p0_mean,
        p1_mean=p1_mean,
        sev0_mean=sev0_mean,
        sev1_mean=sev1_mean,
        tau0_samples=tau0_out,
        tau_hat_quantiles=_tau_hat_quantiles_from_carry(carry),
        wall_clock_seconds=elapsed,
        num_chains=num_chains,
        num_gfr_sweeps=config.num_gfr_sweeps,
        diagnostics=diagnostics,
        phase_timing=phase_timing,
        p0_samples=p0_out,
        p1_samples=p1_out,
        sev0_samples=sev0_out,
        sev1_samples=sev1_out,
    )


def _compute_ppc_summary(
    p0_mean: np.ndarray,
    p1_mean: np.ndarray,
    sev0_mean: np.ndarray,
    sev1_mean: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    converter_mask: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Vectorized mean-level posterior predictive check.

    Compares posterior mean predictions against observed data using binned
    summaries. Computed on CPU from (n,) channel means — no GPU transfer.

    Binary PPC: bin visitors by predicted conversion probability, compare
    predicted vs observed conversion rate per bin.

    Continuous PPC: bin converters by predicted log-severity, compare
    predicted vs observed mean log-revenue per bin.
    """
    # --- Binary PPC ---
    p_pred = np.where(Z > 0.5, p1_mean, p0_mean)
    bin_edges = np.quantile(p_pred, np.linspace(0, 1, n_bins + 1))
    bin_edges[-1] += 1e-10  # include max
    bin_idx = np.clip(np.digitize(p_pred, bin_edges) - 1, 0, n_bins - 1)

    observed_conv = converter_mask.astype(np.float64)
    bin_counts = np.bincount(bin_idx, minlength=n_bins)
    bin_pred_sum = np.bincount(bin_idx, weights=p_pred, minlength=n_bins)
    bin_obs_sum = np.bincount(bin_idx, weights=observed_conv, minlength=n_bins)

    # Mask out empty bins
    nonempty = bin_counts > 0
    bin_pred_rate = np.where(nonempty, bin_pred_sum / bin_counts, 0.0)
    bin_obs_rate = np.where(nonempty, bin_obs_sum / bin_counts, 0.0)

    binary_mae = float(np.abs(bin_pred_rate[nonempty] - bin_obs_rate[nonempty]).mean())

    # --- Continuous PPC (converters only) ---
    n_converters = int(converter_mask.sum())
    continuous_result: dict = {
        "continuous_mae": float("nan"),
        "continuous_log_pred": [],
        "continuous_log_obs": [],
        "continuous_bin_sizes": [],
        "n_converters": n_converters,
    }

    if n_converters >= n_bins:
        sev_pred = np.where(
            Z[converter_mask] > 0.5,
            sev1_mean[converter_mask],
            sev0_mean[converter_mask],
        )
        log_pred = np.log(np.clip(sev_pred, 1e-10, None))
        log_obs = np.log(np.clip(Y_rev[converter_mask], 1e-10, None))

        c_edges = np.quantile(log_pred, np.linspace(0, 1, n_bins + 1))
        c_edges[-1] += 1e-10
        c_idx = np.clip(np.digitize(log_pred, c_edges) - 1, 0, n_bins - 1)

        c_counts = np.bincount(c_idx, minlength=n_bins)
        c_pred_sum = np.bincount(c_idx, weights=log_pred, minlength=n_bins)
        c_obs_sum = np.bincount(c_idx, weights=log_obs, minlength=n_bins)

        c_nonempty = c_counts > 0
        c_pred_mean = np.where(c_nonempty, c_pred_sum / c_counts, 0.0)
        c_obs_mean = np.where(c_nonempty, c_obs_sum / c_counts, 0.0)

        continuous_mae = float(
            np.abs(c_pred_mean[c_nonempty] - c_obs_mean[c_nonempty]).mean()
        )
        continuous_result = {
            "continuous_mae": continuous_mae,
            "continuous_log_pred": c_pred_mean[c_nonempty].tolist(),
            "continuous_log_obs": c_obs_mean[c_nonempty].tolist(),
            "continuous_bin_sizes": c_counts[c_nonempty].tolist(),
            "n_converters": n_converters,
        }

    return {
        "binary_mae": binary_mae,
        "binary_predicted": bin_pred_rate[nonempty].tolist(),
        "binary_observed": bin_obs_rate[nonempty].tolist(),
        "binary_bin_sizes": bin_counts[nonempty].tolist(),
        **continuous_result,
    }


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
# Joint hurdle: chunked MCMC scan with multi-chain vmap
# ---------------------------------------------------------------------------


def _single_chain_step(
    mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
    tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
    z, tau_0, tau_hat, key,
    X_binned, max_split, y_log, basis, conv_mask,
    mu_pnt, tau_pnt, min_samples_leaf,
    a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
    tau0_a_prior, tau0_b_prior,
    freeze_gamma: bool = False,
    sev_weight: float = 1.0,
):
    """One MCMC iteration for a single chain (heteroscedastic Normal-Gamma model).

    Carry: (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
            tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
            z, tau_0, tau_hat, key)

    Returns (carry_fields..., mu_conv, tau_conv, mu_sev, tau_sev, tau_0,
    tau_hat_quantiles, mu_accept_rate, tau_accept_rate).
    Separated from JIT so it can be vmapped across chains.
    """
    n = X_binned.shape[1]
    key, k_mu, k_tau, k_z, k_sig = random.split(key, 5)

    # Prior variances for leaf parameters — 1/num_trees scaling (matches GFR phase)
    num_mu = mu_at.shape[0]
    num_tau = tau_at.shape[0]
    tau_conv_mu = jnp.float32(1.0 / num_mu)
    tau_sev_mu = jnp.float32(1.0 / num_mu)
    tau_conv_tau = jnp.float32(1.0 / num_tau)
    tau_sev_tau = jnp.float32(1.0 / num_tau)

    conv_float = conv_mask.astype(jnp.float32)
    mu_basis = jnp.ones(n, jnp.float32)

    # Current forest predictions
    mu_conv, mu_sev = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)
    tau_conv, tau_sev = _hurdle_evaluate_dual_forest(tau_li, tau_at, tau_bt)

    # === Mu forest sweep ===
    r_conv_mu = z - tau_conv * basis - mu_conv
    r_sev_mu = y_log - tau_sev * basis - mu_sev

    (mu_vt, mu_st, mu_at, mu_bt, mu_gt,
     mu_li, tau_hat, mu_acc) = _hurdle_step_forest(
        k_mu,
        mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
        X_binned, max_split,
        r_conv_mu, r_sev_mu,
        conv_mask, mu_basis,
        tau_hat, tau_0,
        tau_conv_mu, tau_sev_mu,
        a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
        mu_pnt, n, min_samples_leaf,
        freeze_gamma, sev_weight,
    )

    mu_conv_new, mu_sev_new = _hurdle_evaluate_dual_forest(
        mu_li, mu_at, mu_bt,
    )
    mu_accept_rate = mu_acc.astype(jnp.float32).mean()

    # === Tau forest sweep ===
    r_conv_tau = z - mu_conv_new - tau_conv * basis
    r_sev_tau = y_log - mu_sev_new - tau_sev * basis

    (tau_vt, tau_st, tau_at, tau_bt, tau_gt,
     tau_li, tau_hat, tau_acc) = _hurdle_step_forest(
        k_tau,
        tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
        X_binned, max_split,
        r_conv_tau, r_sev_tau,
        conv_mask, basis,
        tau_hat, tau_0,
        tau_conv_tau, tau_sev_tau,
        a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
        tau_pnt, n, min_samples_leaf,
        freeze_gamma, sev_weight,
    )

    tau_conv_new, tau_sev_new = _hurdle_evaluate_dual_forest(
        tau_li, tau_at, tau_bt,
    )
    tau_accept_rate = tau_acc.astype(jnp.float32).mean()

    # === Geometric recentering of tau_hat (if not freeze_gamma) ===
    # Absorb the geometric mean of tau_hat into tau_0 to keep tau_hat centered.
    # freeze_gamma is a Python bool resolved at trace time.
    n_conv = jnp.sum(conv_float)
    if not freeze_gamma:
        log_tau_hat = jnp.log(jnp.maximum(tau_hat, 1e-30))
        log_mean = jnp.sum(jnp.where(conv_mask, log_tau_hat, 0.0)) / jnp.maximum(n_conv, 1.0)
        scale = jnp.exp(log_mean)
        tau_hat = tau_hat / scale
        tau_0 = tau_0 * scale

    # === Sample tau_0 (global precision, conjugate Gamma update) ===
    sev_combined = y_log - mu_sev_new - tau_sev_new * basis
    weighted_sse = jnp.sum(jnp.where(conv_mask, tau_hat * sev_combined ** 2, 0.0))
    a_post = tau0_a_prior + n_conv / 2.0
    b_post = tau0_b_prior + weighted_sse / 2.0
    b_post = jnp.maximum(b_post, 1e-10)
    tau_0 = random.gamma(k_sig, a_post) / b_post

    # === Albert-Chib: sample latent probit z ===
    combined_conv = mu_conv_new + tau_conv_new * basis
    resid_z = truncated_normal_onesided(k_z, (), ~conv_mask, -combined_conv)
    z = combined_conv + resid_z

    # === tau_hat quantiles for diagnostics ===
    th_q = jnp.quantile(tau_hat, jnp.array([0.05, 0.25, 0.5, 0.75, 0.95]))

    return (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
            tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
            z, tau_0, tau_hat, key,
            mu_conv_new, tau_conv_new, mu_sev_new, tau_sev_new, tau_0,
            th_q, mu_accept_rate, tau_accept_rate)


def _make_chunk_fn(
    n: int,
    a_gamma: float = 1.0,
    b_gamma: float = 1.0,
    a_tau_ng: float = 1.0,
    b_tau_ng: float = 1.0,
    kappa_ng: float = 1.0,
    tau0_a_prior: float = 1.0,
    tau0_b_prior: float = 1.0,
    freeze_gamma: bool = False,
    sev_weight: float = 1.0,
):
    """Build JIT-compiled chunk functions for burnin and sampling.

    Returns (run_burnin_chunk, run_sampling_chunk) — both JIT'd with
    static chunk_length so they're compiled once per unique length.

    The inner vmap maps across chains (axis 0 of carry), while shared
    data (X_binned, priors, etc.) is broadcast.

    NG hyperparams are captured in the closure and used as Python
    constants at trace time.

    Carry format (16 elements):
        (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
         tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
         z, tau_0, tau_hat, key)
    """
    # Convert NG hyperparams to JAX scalars once (captured in closure)
    _a_gamma = jnp.float32(a_gamma)
    _b_gamma = jnp.float32(b_gamma)
    _a_tau_ng = jnp.float32(a_tau_ng)
    _b_tau_ng = jnp.float32(b_tau_ng)
    _kappa_ng = jnp.float32(kappa_ng)
    _tau0_a = jnp.float32(tau0_a_prior)
    _tau0_b = jnp.float32(tau0_b_prior)

    @partial(jax.jit, static_argnums=(2,))
    def run_burnin_chunk(carry, shared, chunk_length):
        """Run chunk_length burnin iterations, return carry + traces."""
        (X_binned, max_split, y_log, basis, conv_mask,
         mu_pnt, tau_pnt, msl) = shared

        def one_iter(carry, _):
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k) = carry
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k,
             _, _, _, _, tau0_out,
             _th_q, mu_ar, tau_ar) = _single_chain_step(
                mvt, mst, mat, mbt, mgt, mli,
                tvt, tst, tat, tbt, tgt, tli,
                z_, tau0_, th_, k,
                X_binned, max_split, y_log, basis, conv_mask,
                mu_pnt, tau_pnt, msl,
                _a_gamma, _b_gamma, _a_tau_ng, _b_tau_ng, _kappa_ng,
                _tau0_a, _tau0_b,
                freeze_gamma, sev_weight,
            )
            return (mvt, mst, mat, mbt, mgt, mli,
                    tvt, tst, tat, tbt, tgt, tli,
                    z_, tau0_, th_, k), (tau0_out, mu_ar, tau_ar)

        # vmap across chains: carry elements have chain axis 0, shared None
        def chain_scan(chain_carry, _dummy):
            return lax.scan(one_iter, chain_carry, None, length=chunk_length)

        vmapped_scan = jax.vmap(chain_scan, in_axes=(0, None))
        new_carry, (tau0_trace, mu_ar_trace, tau_ar_trace) = vmapped_scan(
            carry, None,
        )
        # tau0_trace: (num_chains, chunk_length)
        # mu_ar_trace/tau_ar_trace: (num_chains, chunk_length)
        return (new_carry, tau0_trace.T,
                mu_ar_trace.T, tau_ar_trace.T)

    @partial(jax.jit, static_argnums=(2, 3))
    def run_sampling_chunk(carry, shared, chunk_length, thin_factor):
        """Run chunk_length sampling iterations, return carry + thinned samples."""
        (X_binned, max_split, y_log, basis, conv_mask,
         mu_pnt, tau_pnt, msl) = shared

        def one_iter(carry, iter_idx):
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k) = carry
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k,
             mu_conv, tau_conv, mu_sev, tau_sev, tau0_out,
             th_q, mu_ar, tau_ar) = _single_chain_step(
                mvt, mst, mat, mbt, mgt, mli,
                tvt, tst, tat, tbt, tgt, tli,
                z_, tau0_, th_, k,
                X_binned, max_split, y_log, basis, conv_mask,
                mu_pnt, tau_pnt, msl,
                _a_gamma, _b_gamma, _a_tau_ng, _b_tau_ng, _kappa_ng,
                _tau0_a, _tau0_b,
                freeze_gamma, sev_weight,
            )
            return (
                (mvt, mst, mat, mbt, mgt, mli,
                 tvt, tst, tat, tbt, tgt, tli,
                 z_, tau0_, th_, k),
                (mu_conv, tau_conv, mu_sev, tau_sev, tau0_out,
                 mu_ar, tau_ar),
            )

        def chain_scan(chain_carry, _dummy):
            return lax.scan(
                one_iter, chain_carry,
                jnp.arange(chunk_length), length=chunk_length,
            )

        vmapped_scan = jax.vmap(chain_scan, in_axes=(0, None))
        new_carry, (mu_b, tau_b, mu_c, tau_c, tau0,
                    mu_ar, tau_ar) = vmapped_scan(carry, None)
        # Shapes: mu_b etc. = (num_chains, chunk_length, n)
        #         tau0 = (num_chains, chunk_length)
        #         mu_ar/tau_ar = (num_chains, chunk_length)

        # Thin: keep every thin_factor-th sample
        keep_idx = jnp.arange(0, chunk_length, thin_factor)
        mu_b = mu_b[:, keep_idx, :]
        tau_b = tau_b[:, keep_idx, :]
        mu_c = mu_c[:, keep_idx, :]
        tau_c = tau_c[:, keep_idx, :]
        tau0_kept = tau0[:, keep_idx]

        # Transpose to (S_kept, num_chains, n) and (S_kept, num_chains)
        mu_b = jnp.transpose(mu_b, (1, 0, 2))
        tau_b = jnp.transpose(tau_b, (1, 0, 2))
        mu_c = jnp.transpose(mu_c, (1, 0, 2))
        tau_c = jnp.transpose(tau_c, (1, 0, 2))
        tau0_kept = tau0_kept.T

        tau0_trace = tau0.T  # (chunk_length, num_chains) for diagnostics
        mu_ar_trace = mu_ar.T  # (chunk_length, num_chains)
        tau_ar_trace = tau_ar.T
        return (new_carry, tau0_trace, mu_b, tau_b, mu_c, tau_c, tau0_kept,
                mu_ar_trace, tau_ar_trace)

    return run_burnin_chunk, run_sampling_chunk


# Module-level cache for chunk functions keyed by config hash
_chunk_fn_cache: dict[tuple, tuple] = {}


def _get_chunk_fns(
    n: int,
    a_gamma: float = 1.0,
    b_gamma: float = 1.0,
    a_tau_ng: float = 1.0,
    b_tau_ng: float = 1.0,
    kappa_ng: float = 1.0,
    tau0_a_prior: float = 1.0,
    tau0_b_prior: float = 1.0,
    freeze_gamma: bool = False,
    sev_weight: float = 1.0,
):
    """Get or create cached chunk functions for given params."""
    cache_key = (n, a_gamma, b_gamma,
                 a_tau_ng, b_tau_ng, kappa_ng, tau0_a_prior, tau0_b_prior,
                 freeze_gamma, sev_weight)
    if cache_key not in _chunk_fn_cache:
        _chunk_fn_cache[cache_key] = _make_chunk_fn(
            n,
            a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
            tau0_a_prior, tau0_b_prior, freeze_gamma, sev_weight,
        )
    return _chunk_fn_cache[cache_key]


def _run_chunk(carry, shared, chunk_length, n,
               a_gamma=1.0, b_gamma=1.0, a_tau_ng=1.0, b_tau_ng=1.0,
               kappa_ng=1.0, tau0_a_prior=1.0, tau0_b_prior=1.0,
               freeze_gamma=False, sev_weight=1.0):
    """Run a burnin chunk, return (new_carry, tau0_trace, accept_traces)."""
    burnin_fn, _ = _get_chunk_fns(
        n,
        a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
        tau0_a_prior, tau0_b_prior, freeze_gamma, sev_weight,
    )
    return burnin_fn(carry, shared, chunk_length)


def _run_sampling_chunk(carry, shared, chunk_length, thin, n,
                        a_gamma=1.0, b_gamma=1.0, a_tau_ng=1.0, b_tau_ng=1.0,
                        kappa_ng=1.0, tau0_a_prior=1.0, tau0_b_prior=1.0,
                        freeze_gamma=False, sev_weight=1.0):
    """Run a sampling chunk, return (carry, tau0_trace, samples..., accept_traces)."""
    _, sampling_fn = _get_chunk_fns(
        n,
        a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
        tau0_a_prior, tau0_b_prior, freeze_gamma, sev_weight,
    )
    return sampling_fn(carry, shared, chunk_length, thin)


# ---------------------------------------------------------------------------
# Between-chunk diagnostics (CPU-side)
# ---------------------------------------------------------------------------


def _split_rhat(chains: np.ndarray) -> float:
    """Compute split-R-hat for a (num_samples, num_chains) array.

    Uses the rank-normalized split-R-hat from Vehtari et al. (2021).
    For simplicity, uses the basic split-R-hat (split each chain in half).
    """
    S, C = chains.shape
    if S < 4 or C < 2:
        return float("nan")

    # Split each chain in half
    half = S // 2
    split_chains = np.concatenate(
        [chains[:half, :], chains[half:2*half, :]], axis=1,
    )  # (half, 2*C)

    M = 2 * C
    N = half
    chain_means = split_chains.mean(axis=0)  # (M,)
    grand_mean = chain_means.mean()
    B = N * np.var(chain_means, ddof=1)
    W = np.mean(np.var(split_chains, axis=0, ddof=1))

    if W < 1e-15:
        return 1.0

    var_hat = (N - 1) / N * W + B / N
    return float(np.sqrt(var_hat / W))


def _bulk_ess(chains: np.ndarray) -> np.ndarray:
    """Compute bulk ESS per chain using the initial positive autocorrelation.

    Returns array of shape (num_chains,).
    """
    S, C = chains.shape
    ess = np.zeros(C)
    for c in range(C):
        x = chains[:, c]
        x = x - x.mean()
        var = np.var(x, ddof=0)
        if var < 1e-15:
            ess[c] = float(S)
            continue
        # Compute autocorrelations up to lag S//2
        max_lag = S // 2
        rho = np.zeros(max_lag)
        for lag in range(1, max_lag):
            rho[lag] = np.mean(x[:-lag] * x[lag:]) / var
        # Sum positive pairs of autocorrelations
        tau = 1.0
        for lag in range(1, max_lag - 1, 2):
            pair = rho[lag] + rho[lag + 1]
            if pair < 0:
                break
            tau += 2 * pair
        ess[c] = S / tau
    return ess


def _tau_hat_quantiles_from_carry(carry) -> np.ndarray:
    """Extract tau_hat quantiles from carry tuple.

    carry[14] is tau_hat with shape (num_chains, n).
    Returns (5,) array: [q05, q25, q50, q75, q95] averaged across chains.
    """
    tau_hat_arr = np.array(carry[14])  # (num_chains, n)
    qs = np.quantile(tau_hat_arr, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1)  # (5, C)
    return qs.mean(axis=1)  # (5,) averaged across chains


def _between_chunk_diagnostics(
    sigma2_trace: np.ndarray,
    chunk_idx: int,
    total_chunks: int,
    phase: str,
    history: list,
    tau_hat_quantiles: np.ndarray | None = None,
) -> dict:
    """Compute and print between-chunk diagnostics.

    sigma2_trace: (chunk_length, num_chains)
    tau_hat_quantiles: (5,) — [q05, q25, q50, q75, q95] of tau_hat product
    """
    num_chains = sigma2_trace.shape[1]
    entry = {
        "chunk": chunk_idx,
        "phase": phase,
        "sigma2_mean": float(sigma2_trace.mean()),
    }

    # tau_hat quantile spread
    th_suffix = ""
    if tau_hat_quantiles is not None:
        entry["tau_hat_q05"] = float(tau_hat_quantiles[0])
        entry["tau_hat_q50"] = float(tau_hat_quantiles[2])
        entry["tau_hat_q95"] = float(tau_hat_quantiles[4])
        q05, q95 = tau_hat_quantiles[0], tau_hat_quantiles[4]
        th_suffix = f"  th[{q05:.3f},{tau_hat_quantiles[2]:.3f},{q95:.3f}]"
        if q05 > 0 and q95 / q05 > 1000:
            th_suffix += " ⚠ DIVERGENT"

    if num_chains >= 2:
        # Accumulate sigma2 within current phase for R-hat
        # (reset at burnin→MCMC boundary so burnin non-stationarity
        # doesn't inflate MCMC-phase R-hat)
        same_phase = [
            h.get("_sigma2_raw", np.empty((0, num_chains)))
            for h in history if h.get("phase") == phase
        ]
        all_s2 = np.concatenate(same_phase + [sigma2_trace], axis=0)
        entry["_sigma2_raw"] = sigma2_trace  # store for accumulation
        rhat = _split_rhat(all_s2)
        ess = _bulk_ess(all_s2)
        entry["rhat_sigma2"] = rhat
        entry["ess_per_chain"] = ess.tolist()

        converged = rhat < 1.05
        mark = "  converged" if converged else ""
        ess_str = "[" + ", ".join(f"{e:.0f}" for e in ess) + "]"
        print(
            f"  [{chunk_idx}/{total_chunks}] "
            f"R-hat(sigma2)={rhat:.3f}  "
            f"ESS={ess_str}"
            f"{th_suffix}{mark}",
            flush=True,
        )
    else:
        entry["_sigma2_raw"] = sigma2_trace
        s2_mean = float(sigma2_trace.mean())
        print(
            f"  [{chunk_idx}/{total_chunks}] sigma2={s2_mean:.4f}"
            f"{th_suffix}",
            flush=True,
        )

    return entry


def _compile_diagnostics(diag_log: list, s2_all: np.ndarray) -> dict:
    """Compile final diagnostics dict from chunk log.

    s2_all: (S_per_chain, num_chains) — the full MCMC sigma2 trace.
    Preserves the chunk-by-chunk trajectory for ESS accumulation curves
    and burn-in adequacy assessment.
    """
    result = {}
    C = s2_all.shape[1]

    if C >= 2:
        result["rhat_sigma2"] = _split_rhat(s2_all)
        result["ess_per_chain"] = _bulk_ess(s2_all).tolist()
    result["sigma2_mean"] = float(s2_all.mean())
    result["sigma2_std"] = float(s2_all.std())
    result["num_chunks"] = len(diag_log)

    # Chunk-by-chunk trajectory (strip raw arrays, keep scalars)
    trajectory = []
    for entry in diag_log:
        t = {
            "chunk": entry["chunk"],
            "phase": entry["phase"],
            "sigma2_mean": entry["sigma2_mean"],
        }
        if "rhat_sigma2" in entry:
            t["rhat_sigma2"] = entry["rhat_sigma2"]
        if "ess_per_chain" in entry:
            t["ess_per_chain"] = entry["ess_per_chain"]
        if "mu_accept_rate" in entry:
            t["mu_accept_rate"] = entry["mu_accept_rate"]
        if "tau_accept_rate" in entry:
            t["tau_accept_rate"] = entry["tau_accept_rate"]
        for k in ("tau_hat_q05", "tau_hat_q50", "tau_hat_q95"):
            if k in entry:
                t[k] = entry[k]
        trajectory.append(t)
    result["trajectory"] = trajectory

    # Acceptance rate summaries (mean over MCMC chunks only)
    mcmc_entries = [e for e in diag_log if e["phase"] == "mcmc"]
    if mcmc_entries and "mu_accept_rate" in mcmc_entries[0]:
        result["mu_accept_rate"] = float(np.mean(
            [e["mu_accept_rate"] for e in mcmc_entries],
        ))
        result["tau_accept_rate"] = float(np.mean(
            [e["tau_accept_rate"] for e in mcmc_entries],
        ))

    return result
