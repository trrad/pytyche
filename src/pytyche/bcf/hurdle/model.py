"""Joint shared-tree hurdle BCF model: public API and single-chain step.

Extracted from ``pytyche.v2.gpu_bcf`` at Stage G of establish-canonical-api.
Contains ``_fit_joint_hurdle_bcf`` (the private raw-array core; renamed from ``fit_joint_hurdle_bcf_gpu``
per design D5) and the single-chain MCMC step ``_single_chain_step``.

Import graph (canonical paths, post-Stage G):
    pytyche.bcf.kernels         → _hurdle_evaluate_dual_forest
    pytyche.bcf.lml             → _solve_gamma_prior
    pytyche.bcf.config          → GPUBCFConfig, HurdleBCFResult, _leaf_index_dtype
    pytyche.bcf.preprocess      → _compute_basis, _preprocess_covariates
    pytyche.bcf.cpu_gfr         → _run_cpu_gfr, _assemble_carry_from_cpu_gfr
    pytyche.bcf.gfr             → _gfr_warmstart
    pytyche.bcf.hurdle.proposals → _init_hurdle_forest
    pytyche.bcf.hurdle.step     → _hurdle_step_forest
    pytyche.bcf.hurdle.orchestration → _make_chunk_fn, _get_chunk_fns, ...
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
from bartz.jaxext import truncated_normal_onesided
from jax import random
from tqdm.auto import tqdm

from pytyche.bcf.config import (
    GPUBCFConfig,
    HurdleBCFResult,
    _leaf_index_dtype,
)
from pytyche.bcf.cpu_gfr import _assemble_carry_from_cpu_gfr, _run_cpu_gfr
from pytyche.bcf.gfr import _gfr_warmstart
from pytyche.bcf.hurdle.orchestration import (
    _compute_ppc_summary,
    _run_chunk,
    _run_sampling_chunk,
)
from pytyche.bcf.hurdle.proposals import _init_hurdle_forest
from pytyche.bcf.hurdle.step import _hurdle_step_forest
from pytyche.bcf.kernels import _contract_tau_basis, _hurdle_evaluate_dual_forest
from pytyche.bcf.lml import _solve_gamma_prior
from pytyche.bcf.preprocess import _compute_basis, _preprocess_covariates
from pytyche.diagnostics.convergence import (
    _between_chunk_diagnostics,
    _compile_diagnostics,
    _tau_hat_quantiles_from_carry,
)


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
    per_leaf_gamma: bool = False,
    retain_topology_history: bool = False,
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
    r_conv_mu = z - _contract_tau_basis(tau_conv, basis) - mu_conv
    r_sev_mu = y_log - _contract_tau_basis(tau_sev, basis) - mu_sev

    if retain_topology_history:
        (mu_vt, mu_st, mu_at, mu_bt, mu_gt,
         mu_li, tau_hat, mu_acc,
         mu_hash_lo, mu_hash_hi, mu_move_type,
         mu_internal_node_count) = _hurdle_step_forest(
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
            per_leaf_gamma,
            retain_topology_history=True,
        )
    else:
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
            per_leaf_gamma,
        )

    mu_conv_new, mu_sev_new = _hurdle_evaluate_dual_forest(
        mu_li, mu_at, mu_bt,
    )
    mu_accept_rate = mu_acc.astype(jnp.float32).mean()

    # === Tau forest sweep ===
    r_conv_tau = z - mu_conv_new - _contract_tau_basis(tau_conv, basis)
    r_sev_tau = y_log - mu_sev_new - _contract_tau_basis(tau_sev, basis)

    if retain_topology_history:
        (tau_vt, tau_st, tau_at, tau_bt, tau_gt,
         tau_li, tau_hat, tau_acc,
         tau_hash_lo, tau_hash_hi, tau_move_type,
         tau_internal_node_count) = _hurdle_step_forest(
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
            per_leaf_gamma,
            retain_topology_history=True,
        )
    else:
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
            per_leaf_gamma,
        )

    tau_conv_new, tau_sev_new = _hurdle_evaluate_dual_forest(
        tau_li, tau_at, tau_bt,
    )
    tau_accept_rate = tau_acc.astype(jnp.float32).mean()

    # === Geometric recentering of tau_hat (NG path only) ===
    # Absorb the geometric mean of tau_hat into tau_0 to keep tau_hat centered.
    # No-op on the per_leaf_gamma=False path where tau_hat is fixed at 1.0.
    n_conv = jnp.sum(conv_float)
    if per_leaf_gamma and not freeze_gamma:
        log_tau_hat = jnp.log(jnp.maximum(tau_hat, 1e-30))
        log_mean = jnp.sum(jnp.where(conv_mask, log_tau_hat, 0.0)) / jnp.maximum(n_conv, 1.0)
        scale = jnp.exp(log_mean)
        tau_hat = tau_hat / scale
        tau_0 = tau_0 * scale

    # === Sample tau_0 (global precision, conjugate Gamma update) ===
    sev_combined = y_log - mu_sev_new - _contract_tau_basis(tau_sev_new, basis)
    if per_leaf_gamma:
        weighted_sse = jnp.sum(jnp.where(conv_mask, tau_hat * sev_combined ** 2, 0.0))
    else:
        # tau_hat ≡ 1.0 on this branch — drop the per-obs reweighting kernel.
        weighted_sse = jnp.sum(jnp.where(conv_mask, sev_combined ** 2, 0.0))
    a_post = tau0_a_prior + n_conv / 2.0
    b_post = tau0_b_prior + weighted_sse / 2.0
    b_post = jnp.maximum(b_post, 1e-10)
    tau_0 = random.gamma(k_sig, a_post) / b_post

    # === Albert-Chib: sample latent probit z ===
    combined_conv = mu_conv_new + _contract_tau_basis(tau_conv_new, basis)
    resid_z = truncated_normal_onesided(k_z, (), ~conv_mask, -combined_conv)
    z = combined_conv + resid_z

    # === tau_hat quantiles for diagnostics ===
    th_q = jnp.quantile(tau_hat, jnp.array([0.05, 0.25, 0.5, 0.75, 0.95]))

    if retain_topology_history:
        # Concatenate per-forest retention along the trees axis. The leading
        # num_trees_mu columns are the mu forest; the remainder is tau.
        # The {mu,tau}_hash_* / move_type / internal_node_count vars are bound
        # in the earlier `if retain_topology_history:` branches; pyright can't
        # cross-link the two blocks via the parameter.
        forest_hash_lo = jnp.concatenate([mu_hash_lo, tau_hash_lo])  # pyright: ignore[reportPossiblyUnboundVariable]
        forest_hash_hi = jnp.concatenate([mu_hash_hi, tau_hash_hi])  # pyright: ignore[reportPossiblyUnboundVariable]
        forest_move_type = jnp.concatenate([mu_move_type, tau_move_type])  # pyright: ignore[reportPossiblyUnboundVariable]
        forest_internal_node_count = jnp.concatenate(
            [mu_internal_node_count, tau_internal_node_count],  # pyright: ignore[reportPossiblyUnboundVariable]
        )
        forest_accepted = jnp.concatenate([mu_acc, tau_acc])
        return (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
                tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
                z, tau_0, tau_hat, key,
                mu_conv_new, tau_conv_new, mu_sev_new, tau_sev_new, tau_0,
                th_q, mu_accept_rate, tau_accept_rate,
                forest_hash_lo, forest_hash_hi, forest_move_type,
                forest_internal_node_count, forest_accepted)
    return (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
            tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
            z, tau_0, tau_hat, key,
            mu_conv_new, tau_conv_new, mu_sev_new, tau_sev_new, tau_0,
            th_q, mu_accept_rate, tau_accept_rate)


def _fit_joint_hurdle_bcf(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    propensity: np.ndarray,
    config: GPUBCFConfig,
    *,
    progress: bool = False,
) -> HurdleBCFResult:
    """Fit joint shared-tree hurdle BCF on GPU via custom JAX MCMC.

    Private raw-array core. Public surface is ``pytyche.bcf.hurdle.fit_hurdle_bcf``.
    ``progress`` renders tqdm phase bars (GFR warm-start, MCMC chunks) on
    stderr; the default is fully silent.

    Architecture: Two forests (mu, tau) where each tree has shared structure
    but separate leaf values for conversion (alpha) and severity (beta).
    Grow/prune proposals are accepted/rejected using the joint hurdle
    log-marginal likelihood (lml_conv + lml_sev).

    Supports multi-chain via jax.vmap and chunked execution with live
    diagnostics between chunks. Set config.num_chains > 1 for multi-chain.

    Multi-arm generalization
    ------------------------
    The number of arms K is inferred from the treatment vector:
    ``K = int(Z.max()) + 1``. Arm 0 is always control.

    K = 2 (binary treatment, ``Z in {0, 1}``) routes to the legacy
    binary-arm path, which is bit-identical to the pre-change implementation.
    K >= 3 routes to the multivariate path, which fits one shared prognostic
    forest (mu) and one treatment forest whose leaves carry a (K-1) vector of
    contrast-basis coefficients.  (The leaf components are coupled coordinates,
    not per-treatment effects — the control basis row loads on every column —
    but the composed ``rpv_cate_samples`` ARE genuine treatment-vs-control
    contrasts, evaluated per arm and differenced.)  Every posterior draw
    produces a *joint* sample over all K-1 contrasts, so the contrasts are
    correlated within each draw rather than estimated independently.

    For K >= 3, ``_compute_basis(Z)`` returns an ``(n, K-1)`` matrix with
    treatment-vs-control reference coding: column j is ``+0.5`` if
    ``Z = j+1`` (treatment arm j+1), ``-0.5`` if ``Z = 0`` (control), and
    ``0`` otherwise.  The mu (prognostic) forest uses a scalar basis
    ``ones(n)`` at every K.

    The StochTree CPU GFR backend (``gfr_backend="cpu"``) is not extended
    to multi-arm; passing K >= 3 with ``gfr_backend="cpu"`` raises
    ``NotImplementedError``. The GPU GFR path (``gfr_backend="gpu"``,
    the default and production path) carries multi-arm.

    Parameters
    ----------
    X : (n, p) covariate matrix
    Z : (n,) integer treatment-arm indicator in ``{0, 1, ..., K-1}``.
        K is inferred as ``int(Z.max()) + 1``. K = 2 (binary) routes to
        the legacy path; K >= 3 routes to the multivariate path.
    Y_rev : (n,) revenue outcome (0 for non-converters)
    propensity : (n,) propensity scores (reserved)
    config : GPUBCFConfig

    Returns
    -------
    HurdleBCFResult
        Sample arrays follow the visitor-major, chains-concatenated
        convention.  ``S_total = (num_mcmc / thin_factor) * num_chains``.

        The populated fields differ by K:

        **K >= 3 (multi-arm path)**

        ``rpv_cate_samples`` : ``(n, S_total, K-1)`` float32, CPU.
            Always populated.  The jointly-sampled contrast posterior for
            every visitor: contrast j is the revenue-per-visitor CATE for
            arm j+1 vs. control.  The K-1 values per draw per visitor are
            correlated — they come from a single multivariate leaf draw.

        ``p_samples`` : ``(n, S_total, K)`` jax.Array or ``None``.
            Per-arm conversion probability per draw.  ``None`` unless
            ``config.retain_channel_samples=True``.

        ``sev_samples`` : ``(n, S_total, K)`` jax.Array or ``None``.
            Per-arm conditional severity per draw.  ``None`` unless
            ``config.retain_channel_samples=True``.

        The legacy paired fields ``p0_samples``, ``p1_samples``,
        ``sev0_samples``, ``sev1_samples`` are ``None`` at K >= 3.

        **K = 2 (binary-arm path)**

        ``rpv_cate_samples`` : ``(n, S_total)`` float32, CPU.
            Always populated.  Scalar contrast (arm 1 vs. control).

        ``p0_samples``, ``p1_samples`` : ``(n, S_total)`` jax.Array or
            ``None``.  Populated when ``config.retain_channel_samples=True``.

        ``sev0_samples``, ``sev1_samples`` : ``(n, S_total)`` jax.Array or
            ``None``.  Populated when ``config.retain_channel_samples=True``.

        The new per-arm fields ``p_samples`` and ``sev_samples`` are
        ``None`` at K = 2.

        **Shape-invariant at every K**

        ``tau0_samples`` : ``(S_total,)`` float32.
            Global severity precision — scalar at every K.  Each visitor
            is in one arm and observes one log-revenue value, so the
            severity residual is a per-visitor scalar regardless of K.

        ``sigma2_samples`` : property returning ``1 / tau0_samples``.
            Backward-compatible variance view of the same scalar quantity.
    """
    start = time.time()
    t_phase = time.time()  # phase boundary timer
    n = X.shape[0]
    num_chains = config.num_chains
    basis = _compute_basis(Z)
    K = int(Z.max()) + 1
    observed_levels = np.unique(np.asarray(Z).astype(int))
    if not np.array_equal(observed_levels, np.arange(K)):
        raise ValueError(
            f"Z must contain every treatment level 0..{K - 1} (K is inferred "
            f"as max(Z) + 1 = {K}); observed levels {observed_levels.tolist()}. "
            "A missing level would be fit as a phantom arm with prior-only "
            "contrast estimates — re-index treatment levels to a contiguous "
            "0-based encoding."
        )
    if K >= 3 and config.gfr_backend == "cpu":
        raise NotImplementedError(
            "gfr_backend='cpu' (StochTree CPU GFR) supports only K=2 (binary-arm); "
            f"got K={K}. Use the default gfr_backend='gpu' for multi-arm (K>=3) fits."
        )
    if K >= 3 and config.per_leaf_gamma:
        raise NotImplementedError(
            "per_leaf_gamma=True (NG per-leaf precision modifiers) supports "
            f"only K=2 (binary-arm); got K={K}. Multi-arm fits run the NN "
            "(homoscedastic) path — fit with per_leaf_gamma=False."
        )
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
    if K >= 3:
        # At K>=3 the tau forest leaves must carry a trailing (K-1) axis so
        # the MV step/GFR bodies can index a_trees[tree_idx] as (tree_size, K-1).
        _num_trees_tau, _tree_size = tau_state.forest.leaf_tree.shape
        tau_alpha_trees = jnp.zeros(
            (_num_trees_tau, _tree_size, K - 1),
            dtype=tau_state.forest.leaf_tree.dtype,
        )
        tau_beta_trees = jnp.zeros(
            (_num_trees_tau, _tree_size, K - 1),
            dtype=tau_state.forest.leaf_tree.dtype,
        )
    else:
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
            chain_results = _run_cpu_gfr(
                X, Z, Y_rev, splits_np, max_split_np, config,
                progress=progress,
            )
            carry = _assemble_carry_from_cpu_gfr(
                chain_results, X_binned, config, n,
            )
        else:
            # Existing GPU GFR (JAX)
            carry, gpu_gfr_sweep_times = _gfr_warmstart(
                carry, shared, config.num_gfr_sweeps, n,
                config.alpha_mu, config.beta_mu,
                config.alpha_tau, config.beta_tau,
                config.max_depth,
                progress=progress,
            )
            gfr_sweep_times = gpu_gfr_sweep_times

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
    retain_topology = bool(config.retain_topology_history)
    _ng_kwargs = {
        "a_gamma": a_gamma_py, "b_gamma": b_gamma_py,
        "a_tau_ng": a_tau_ng_py, "b_tau_ng": b_tau_ng_py,
        "kappa_ng": float(config.kappa_sev),
        "tau0_a_prior": float(config.tau0_a_prior),
        "tau0_b_prior": float(config.tau0_b_prior),
        "freeze_gamma": bool(config.freeze_gamma),
        "sev_weight": 1.0,  # Placeholder for future VALOR focal weighting
        "per_leaf_gamma": bool(config.per_leaf_gamma),
        "retain_topology_history": retain_topology,
    }

    # Retention accumulators (one list per chunk; concatenated along axis=1
    # at the end into a single TopologyHistory). Each per-chunk array is
    # shape (num_chains, chunk_length, num_trees_mu + num_trees_tau) on
    # device — we transfer to host as we go to keep the GPU footprint low.
    all_hash_lo: list[np.ndarray] = [] if retain_topology else None  # type: ignore[assignment]
    all_hash_hi: list[np.ndarray] = [] if retain_topology else None  # type: ignore[assignment]
    all_move_type: list[np.ndarray] = [] if retain_topology else None  # type: ignore[assignment]
    all_internal_node_count: list[np.ndarray] = [] if retain_topology else None  # type: ignore[assignment]
    all_accepted: list[np.ndarray] = [] if retain_topology else None  # type: ignore[assignment]

    mcmc_bar = tqdm(
        total=total_chunks, desc="MCMC", disable=not progress, leave=False,
    )

    def _advance_bar(entry: dict) -> None:
        """One bar tick per completed chunk, postfix from its diagnostics."""
        if progress:
            postfix = {"phase": entry["phase"]}
            if "rhat_sigma2" in entry:
                postfix["R-hat"] = f"{entry['rhat_sigma2']:.3f}"
            else:
                postfix["sigma2"] = f"{entry['sigma2_mean']:.4f}"
            if entry.get("tau_hat_divergent"):
                postfix["tau_hat"] = "DIVERGENT"
            mcmc_bar.set_postfix(postfix)
        mcmc_bar.update(1)

    # --- Burn-in phase (discard samples) ---
    chunk_idx = 0
    for _i in range(n_burnin_chunks):
        chunk_idx += 1
        t_chunk = time.time()
        if retain_topology:
            (carry, tau0_trace, mu_ar_trace, tau_ar_trace,
             hash_lo_trace, hash_hi_trace, move_type_trace,
             internal_node_count_trace, accepted_trace) = _run_chunk(
                carry, shared, chunk_len, n,
                **_ng_kwargs,
            )
            # Layout is (num_chains, chunk_length, num_trees_total) — direct
            # axis=1 concat across chunks reconstructs the iter axis.
            all_hash_lo.append(np.array(hash_lo_trace, dtype=np.uint32))
            all_hash_hi.append(np.array(hash_hi_trace, dtype=np.uint32))
            all_move_type.append(np.array(move_type_trace, dtype=np.uint8))
            all_internal_node_count.append(
                np.array(internal_node_count_trace, dtype=np.int32),
            )
            all_accepted.append(np.array(accepted_trace, dtype=np.bool_))
        else:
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
        _advance_bar(diag_entry)

    if burnin_remainder > 0:
        chunk_idx += 1
        t_chunk = time.time()
        if retain_topology:
            (carry, tau0_trace, mu_ar_trace, tau_ar_trace,
             hash_lo_trace, hash_hi_trace, move_type_trace,
             internal_node_count_trace, accepted_trace) = _run_chunk(
                carry, shared, burnin_remainder, n,
                **_ng_kwargs,
            )
            all_hash_lo.append(np.array(hash_lo_trace, dtype=np.uint32))
            all_hash_hi.append(np.array(hash_hi_trace, dtype=np.uint32))
            all_move_type.append(np.array(move_type_trace, dtype=np.uint8))
            all_internal_node_count.append(
                np.array(internal_node_count_trace, dtype=np.int32),
            )
            all_accepted.append(np.array(accepted_trace, dtype=np.bool_))
        else:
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
        _advance_bar(diag_entry)

    # --- MCMC sampling phase (compose RPV CATE on GPU, transfer only result) ---
    all_rpv, all_sigma2 = [], []
    # Channel accumulators — only the K-appropriate set is populated.
    # K>=3: all_p / all_sev hold (S, C, n, K) chunks; K=2 accumulators are None.
    # K=2: all_p0/all_p1/all_sev0/all_sev1 hold (S, C, n) chunks; MV ones are None.
    # pyright can't narrow on the host int K so use type: ignore at assignment and
    # pyright: ignore[reportPossiblyUnboundVariable] at use sites inside branches.
    all_p: list[np.ndarray] | None = (  # K>=3 path
        ([] if config.retain_channel_samples else None) if K >= 3 else None
    )
    all_sev: list[np.ndarray] | None = (
        ([] if config.retain_channel_samples else None) if K >= 3 else None
    )
    all_p0: list[np.ndarray] | None = (  # K=2 path
        ([] if config.retain_channel_samples else None) if K < 3 else None
    )
    all_p1: list[np.ndarray] | None = (
        ([] if config.retain_channel_samples else None) if K < 3 else None
    )
    all_sev0: list[np.ndarray] | None = (
        ([] if config.retain_channel_samples else None) if K < 3 else None
    )
    all_sev1: list[np.ndarray] | None = (
        ([] if config.retain_channel_samples else None) if K < 3 else None
    )
    # Running mean sums (K=2 only); None at K>=3 — guarded by K < 3 checks at use
    p0_sum: np.ndarray | None = np.zeros(n, dtype=np.float32) if K < 3 else None
    p1_sum: np.ndarray | None = np.zeros(n, dtype=np.float32) if K < 3 else None
    sev0_sum: np.ndarray | None = np.zeros(n, dtype=np.float32) if K < 3 else None
    sev1_sum: np.ndarray | None = np.zeros(n, dtype=np.float32) if K < 3 else None
    total_sc_samples = 0  # count of (S_chunk * C) for mean normalization

    # Optional trace persistence for full posterior analysis
    trace_dir: Path | None = None
    if config.trace_path is not None:
        trace_dir = Path(config.trace_path)
        trace_dir.mkdir(parents=True, exist_ok=True)

    from pytyche.bcf.hurdle.compose import _compose_rpv_cate_jax  # noqa: PLC0415

    def _process_sampling_chunk(
        carry, chunk_length, chunk_idx, trace_chunk_idx,
    ):
        """Run one sampling chunk, compose on GPU, transfer composed result."""
        nonlocal total_sc_samples
        if retain_topology:
            (carry, tau0_trace, mu_b, tau_b, mu_c, tau_c, tau0_kept,
             mu_ar_trace, tau_ar_trace,
             hash_lo_trace, hash_hi_trace, move_type_trace,
             internal_node_count_trace, accepted_trace) = _run_sampling_chunk(
                carry, shared, chunk_length, thin, n,
                **_ng_kwargs,
            )
            # Retention is unthinned (covers every iter pre-thin); shape is
            # (num_chains, chunk_length, num_trees_total).
            all_hash_lo.append(np.array(hash_lo_trace, dtype=np.uint32))
            all_hash_hi.append(np.array(hash_hi_trace, dtype=np.uint32))
            all_move_type.append(np.array(move_type_trace, dtype=np.uint8))
            all_internal_node_count.append(
                np.array(internal_node_count_trace, dtype=np.int32),
            )
            all_accepted.append(np.array(accepted_trace, dtype=np.bool_))
        else:
            (carry, tau0_trace, mu_b, tau_b, mu_c, tau_c, tau0_kept,
             mu_ar_trace, tau_ar_trace) = _run_sampling_chunk(
                carry, shared, chunk_length, thin, n,
                **_ng_kwargs,
            )

        # Compose RPV CATE on GPU — mu_b etc. are (S_chunk, C, n[, K-1]) JAX arrays
        # tau0_kept: (S_kept, num_chains) — use as sigma2=1/tau0 for compose
        sigma2_for_compose = 1.0 / jnp.maximum(tau0_kept, 1e-10)

        if K >= 3:
            # K>=3: compose returns 5-tuple; tau_b/tau_c are (S, C, n, K-1)
            (rpv_chunk, p_chunk, sev_chunk,
             _p_sum, _sev_sum) = _compose_rpv_cate_jax(
                mu_b, tau_b, mu_c, tau_c, sigma2_for_compose,
            )
            # Transfer only composed result to CPU (float32)
            all_rpv.append(np.array(rpv_chunk, dtype=np.float32))
            all_sigma2.append(np.array(tau0_kept, dtype=np.float32))  # store tau_0
            # Optionally retain per-arm channel arrays on CPU
            if all_p is not None:
                assert all_sev is not None  # co-populated with all_p (same retain_channel_samples gate)
                all_p.append(np.array(p_chunk, dtype=np.float32))
                all_sev.append(np.array(sev_chunk, dtype=np.float32))
        else:
            # K=2: compose returns 9-tuple; tau_b/tau_c are (S, C, n)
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
                assert all_p1 is not None and all_sev0 is not None and all_sev1 is not None
                all_p1.append(np.array(_p1_chunk, dtype=np.float32))
                all_sev0.append(np.array(_sev0_chunk, dtype=np.float32))
                all_sev1.append(np.array(_sev1_chunk, dtype=np.float32))
            # Running mean sums: always non-None at K=2 (guarded by outer K<3 init)
            assert p0_sum is not None and p1_sum is not None
            assert sev0_sum is not None and sev1_sum is not None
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
    for _i in range(n_mcmc_chunks):
        chunk_idx += 1
        t_chunk = time.time()
        carry = _process_sampling_chunk(
            carry, chunk_len, chunk_idx, trace_chunk_idx,
        )
        mcmc_chunk_times.append({
            "chunk": chunk_idx, "seconds": round(time.time() - t_chunk, 2),
            "phase": "mcmc",
        })
        _advance_bar(diag_log[-1])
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
        _advance_bar(diag_log[-1])

    mcmc_bar.close()
    mcmc_seconds = time.time() - t_phase

    # Assemble results: concatenate across chunks, then reshape across chains
    t_phase = time.time()
    s2_all = np.concatenate(all_sigma2, axis=0)  # (S_per_chain, C) — tau_0 samples
    tau0_out = s2_all.reshape(s2_all.shape[0] * num_chains)

    if K >= 3:
        # rpv_all: (S_per, C, n, K-1) → (n, S_total, K-1)
        rpv_all = np.concatenate(all_rpv, axis=0)
        S_per = rpv_all.shape[0]
        rpv_out = rpv_all.transpose(2, 0, 1, 3).reshape(n, S_per * num_chains, K - 1)
        # Retained per-arm channel samples: (S_per, C, n, K) → (n, S_total, K)
        p_samples_out: np.ndarray | None = None
        sev_samples_out: np.ndarray | None = None
        if all_p is not None:
            assert all_sev is not None  # co-populated with all_p (same retain_channel_samples gate)
            p_samples_out = np.concatenate(all_p, axis=0).transpose(2, 0, 1, 3).reshape(
                n, S_per * num_chains, K,
            )
            sev_samples_out = np.concatenate(all_sev, axis=0).transpose(2, 0, 1, 3).reshape(
                n, S_per * num_chains, K,
            )
        # Legacy paired means/samples are absent at K>=3
        p0_mean_out: np.ndarray | None = None
        p1_mean_out: np.ndarray | None = None
        sev0_mean_out: np.ndarray | None = None
        sev1_mean_out: np.ndarray | None = None
        p0_out = p1_out = sev0_out = sev1_out = None
    else:
        # rpv_all: (S_per, C, n) → (n, S_total)
        rpv_all = np.concatenate(all_rpv, axis=0)
        S_per = rpv_all.shape[0]
        rpv_out = rpv_all.transpose(2, 0, 1).reshape(n, S_per * num_chains)
        # Reshape retained channel samples identically
        p0_out = p1_out = sev0_out = sev1_out = None
        if all_p0 is not None:
            assert all_p1 is not None and all_sev0 is not None and all_sev1 is not None
            p0_out = np.concatenate(all_p0, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)
            p1_out = np.concatenate(all_p1, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)
            sev0_out = np.concatenate(all_sev0, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)
            sev1_out = np.concatenate(all_sev1, axis=0).transpose(2, 0, 1).reshape(n, S_per * num_chains)
        # Normalize channel mean sums → means (always non-None at K=2)
        assert p0_sum is not None and p1_sum is not None
        assert sev0_sum is not None and sev1_sum is not None
        p0_mean_out = p0_sum / total_sc_samples
        p1_mean_out = p1_sum / total_sc_samples
        sev0_mean_out = sev0_sum / total_sc_samples
        sev1_mean_out = sev1_sum / total_sc_samples
        # MV arrays absent at K=2
        p_samples_out = None
        sev_samples_out = None

    compose_seconds = time.time() - t_phase

    elapsed = time.time() - start

    # PPC summary — vectorized binned comparison of posterior means vs observed.
    # Requires the legacy paired means (p0_mean, p1_mean, sev0_mean, sev1_mean);
    # only available at K=2. At K>=3 skip PPC (per-arm PPC binning is out of scope).
    t_phase = time.time()
    if K == 2:
        # At K=2 the paired means are always populated (set in the K=2 assembly
        # branch above); narrow for pyright instead of suppressing per-arg.
        assert (
            p0_mean_out is not None and p1_mean_out is not None
            and sev0_mean_out is not None and sev1_mean_out is not None
        )
        ppc = _compute_ppc_summary(
            p0_mean=p0_mean_out,
            p1_mean=p1_mean_out,
            sev0_mean=sev0_mean_out,
            sev1_mean=sev1_mean_out,
            Z=Z, Y_rev=Y_rev, converter_mask=converter_mask,
        )
    else:
        ppc = {}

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

    # Assemble per-iter topology retention into a TopologyHistory dataclass.
    # Chunk-fn returns arrays in (num_chains, chunk_length, num_trees_total)
    # layout — concatenating along axis=1 reconstructs the full iter axis
    # (length num_burnin + num_mcmc, since retention is unthinned on the
    # sampling path). Burn-in chunks come first in append order, so the
    # leading config.num_burnin entries along axis=1 are the burn-in iters.
    topology_history = None
    if retain_topology:
        from pytyche.bcf.diagnostics.topology import (  # noqa: PLC0415
            TopologyHistory,
            combine_lanes,
        )

        hash_lo_full = np.concatenate(all_hash_lo, axis=1)
        hash_hi_full = np.concatenate(all_hash_hi, axis=1)
        move_type_full = np.concatenate(all_move_type, axis=1)
        internal_node_count_full = np.concatenate(
            all_internal_node_count, axis=1,
        )
        accepted_full = np.concatenate(all_accepted, axis=1)

        # Combine the two uint32 lanes into a single uint64 hash on host
        # (JAX runs with x64 disabled; NumPy supports uint64 freely).
        # combine_lanes returns uint64|ndarray; the ndarray branch applies here.
        hashes_uint64 = cast(np.ndarray, combine_lanes(hash_lo_full, hash_hi_full))

        topology_history = TopologyHistory(
            hashes=hashes_uint64,
            move_type=move_type_full,
            accepted=accepted_full,
            internal_node_count=internal_node_count_full,
            burnin_iters=int(config.num_burnin),
            num_trees_mu=int(config.num_trees_mu),
        )

    return HurdleBCFResult(
        rpv_cate_samples=rpv_out,
        p0_mean=p0_mean_out,
        p1_mean=p1_mean_out,
        sev0_mean=sev0_mean_out,
        sev1_mean=sev1_mean_out,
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
        p_samples=p_samples_out,
        sev_samples=sev_samples_out,
        topology_history=topology_history,
        pooling="joint",
    )
