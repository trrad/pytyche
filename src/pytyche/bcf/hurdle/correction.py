"""Per-channel semiparametric posterior correction for segment GATEs.

Extracted from ``pytyche.v2.gpu_bcf`` at Stage H of establish-canonical-api.
Contains ``compute_channel_correction`` (renamed from ``compute_channel_correction_gpu``
per design D5).

Import graph (canonical paths, post-Stage H):
    jax, jax.numpy — GPU array operations
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.jit, static_argnames=("num_segments",))
def compute_channel_correction(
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
