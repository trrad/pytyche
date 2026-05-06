"""Phase 2 — independent binary/probit BCF (Albert-Chib data augmentation).

Two-forest Bayesian Causal Forest for binary outcomes, executed on GPU via
bartz's JAX BART sampler with Albert-Chib probit data augmentation. Maintains
a prognostic forest (``mu``) and a treatment-effect forest (``tau``) updated
by interleaved backfitting sweeps, with the latent ``z`` resampled from a
one-sided truncated normal conditional on the binary observation after each
mu/tau sweep.

The MCMC loop is compiled as a single XLA program via ``lax.scan`` — no
Python dispatch between iterations. Error variance is fixed at 1 (probit
unit-variance identification); the only stochastic update beyond the trees
is the latent-z step.

Public API
----------
``fit_binary_bcf_gpu`` — entry point returning ``BinaryGPUBCFResult``.

Internal helpers
----------------
``_init_mu_forest_binary``  — initialize prognostic forest state on float32
                              latent z (bartz disallows ``error_scale`` on
                              bool y, so we drive z ourselves).
``_init_tau_forest_binary`` — initialize treatment-effect forest with
                              compensating ``leaf_prior_cov_inv`` (4×) since
                              we skip the basis-weighted ``error_scale`` on
                              the binary path.
``_run_binary_bcf_loop``    — host-side wrapper that prepares inputs and
                              dispatches to the JIT'd scan.
``_binary_bcf_scan``        — JIT'd two-forest MCMC with embedded
                              Albert-Chib z-update via
                              ``truncated_normal_onesided``.

Import graph
------------
``gpu_bcf_binary`` imports configuration types from
``pytyche.v2.gpu_bcf_config`` and the shared preprocessing helpers
``_compute_basis`` / ``_preprocess_covariates`` from the orchestrator
``pytyche.v2.gpu_bcf``. The orchestrator re-exports ``fit_binary_bcf_gpu``
from this module after those preprocessing helpers are defined to avoid the
otherwise-circular module load.
"""

from __future__ import annotations

import time
from functools import partial
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from bartz.grove import evaluate_forest
from bartz.jaxext import truncated_normal_onesided
from bartz.mcmcstep import init, make_p_nonterminal
from bartz.mcmcstep._step import step_trees

from pytyche.v2.gpu_bcf_config import GPUBCFConfig, BinaryGPUBCFResult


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
    # Late import: ``_compute_basis`` and ``_preprocess_covariates`` live in the
    # orchestrator (shared with continuous + joint hurdle paths). Importing at
    # call time (rather than module top) avoids the otherwise-circular module
    # load since ``gpu_bcf`` re-exports ``fit_binary_bcf_gpu`` from here.
    from pytyche.v2.gpu_bcf import _compute_basis, _preprocess_covariates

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
# Forest initialization helpers
# ---------------------------------------------------------------------------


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
