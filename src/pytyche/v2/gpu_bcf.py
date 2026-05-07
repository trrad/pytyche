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

import time
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import random
from scipy.stats import norm as sp_norm

from bartz.jaxext import truncated_normal_onesided

# Re-exports from canonical ``pytyche.bcf.*`` modules — preserve the public/private
# import surface so existing call sites can keep using `from pytyche.v2.gpu_bcf
# import X` regardless of where X is now defined. This facade stays in place
# through Stage I of establish-canonical-api.
from pytyche.bcf.kernels import (
    _DEFAULT_NUM_BATCHES,
    _fused_scatter_add,
    _hurdle_evaluate_dual_forest,
)
from pytyche.bcf.lml import (
    _solve_gamma_prior,
)
from pytyche.bcf.config import (
    GPUBCFConfig,
    ContinuousGPUBCFResult,
    BinaryGPUBCFResult,
    JointGPUBCFResult,
    compute_num_trees_tau,
    _leaf_index_dtype,
)
from pytyche.diagnostics.convergence import (
    _split_rhat,
    _bulk_ess,
    _tau_hat_quantiles_from_carry,
    _between_chunk_diagnostics,
    _compile_diagnostics,
)
from pytyche.bcf.cpu_gfr import (
    _HAS_STOCHTREE,
    _convert_stochtree_forest_to_bartz,
    _run_cpu_gfr,
    _assemble_carry_from_cpu_gfr,
)
from pytyche.bcf.gfr import _gfr_warmstart


# ---------------------------------------------------------------------------
# Data preprocessing — moved to pytyche.bcf.preprocess at Stage C; re-exported
# here for backward compatibility with consumers that imported from the
# orchestrator. The lazy-import dance in bcf/{continuous,binary}.py is gone.
# ---------------------------------------------------------------------------

from pytyche.bcf.preprocess import _compute_basis, _preprocess_covariates  # noqa: E402

from pytyche.bcf.continuous import fit_continuous_bcf  # noqa: E402
from pytyche.bcf.binary import fit_binary_bcf  # noqa: E402

# Backward-compat aliases so existing consumers that call ``fit_continuous_bcf_gpu``
# and ``fit_binary_bcf_gpu`` keep working through Stage I (when the facade is
# removed). The _gpu suffix was stripped by D5 at Stage B.
fit_continuous_bcf_gpu = fit_continuous_bcf
fit_binary_bcf_gpu = fit_binary_bcf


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
# Joint hurdle: grow/prune proposals — extracted to pytyche.bcf.hurdle.proposals
# ---------------------------------------------------------------------------

from pytyche.bcf.hurdle.proposals import (
    _hurdle_propose_grow,
    _hurdle_propose_prune,
    _propose_single_tree,
    _init_hurdle_forest,
)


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


# ---------------------------------------------------------------------------
# Joint hurdle: forest-level backfitting sweep — extracted to hurdle/step.py
# ---------------------------------------------------------------------------

from pytyche.bcf.hurdle.step import _hurdle_step_forest


# ---------------------------------------------------------------------------
# PPC summary + chunk machinery — extracted to pytyche.bcf.hurdle.orchestration
# ---------------------------------------------------------------------------

from pytyche.bcf.hurdle.orchestration import (
    _compute_ppc_summary,
    _make_chunk_fn,
    _chunk_fn_cache,
    _get_chunk_fns,
    _run_chunk,
    _run_sampling_chunk,
)


# ---------------------------------------------------------------------------
# Joint hurdle: public API + JIT'd MCMC scan — extracted to hurdle/model.py
# ---------------------------------------------------------------------------

from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf, _single_chain_step

# Backward-compat alias so existing consumers that call ``fit_joint_hurdle_bcf_gpu``
# keep working through Stage I (when this facade is removed). The _gpu suffix
# was stripped per D5 at Stage G.
fit_joint_hurdle_bcf_gpu = fit_joint_hurdle_bcf

