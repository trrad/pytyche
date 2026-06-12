"""Composed (independent) hurdle BCF: public API and CATE composition helpers.

Extracted from ``pytyche.v2.gpu_bcf`` at Stage I of establish-canonical-api.

Contents:

- ``fit_hurdle_bcf`` (renamed from ``fit_hurdle_bcf_gpu`` per design D5).
- ``_compose_hurdle_cates`` — CPU NumPy composition from independent
  BCF results.
- ``_compose_rpv_cate_jax`` — GPU JAX composition (avoids 4x (n, S) CPU
  transfer).

Import graph (canonical paths, post-Stage I):

- ``pytyche.bcf.config`` → ``GPUBCFConfig``, ``BinaryBCFResult``,
  ``ContinuousBCFResult``.
- ``pytyche.bcf.continuous`` → ``_fit_continuous_bcf``.
- ``pytyche.bcf.binary`` → ``_fit_binary_bcf``.
- ``jax``, ``jax.numpy`` → GPU composition.
- ``numpy``, ``scipy`` → CPU composition.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm as sp_norm

from pytyche.bcf.binary import _fit_binary_bcf
from pytyche.bcf.config import (
    BinaryBCFResult,
    ContinuousBCFResult,
    GPUBCFConfig,
)
from pytyche.bcf.continuous import _fit_continuous_bcf


def _fit_independent_hurdle_bcf(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    propensity: np.ndarray,
    config: GPUBCFConfig,
) -> dict:
    """Fit independent hurdle BCF (binary + continuous) on GPU.

    Private raw-array core for the independent-pooling path.
    Public surface is ``pytyche.bcf.hurdle.fit_hurdle_bcf(pooling='independent')``.

    Same decomposition as stochtree_bcf.fit_hurdle_bcf_st:
    1. Binary BCF (probit) for conversion on all visitors.
    2. Continuous BCF (Gaussian) for log-severity on converters only.
    3. Compose RPV CATEs from posterior samples.

    Returns dict with keys:
        rpv_cates: (n,) posterior mean
        rpv_cate_samples: (n, S) full posterior
        p0_samples: (n, S) P(convert|control) per draw
        p1_samples: (n, S) P(convert|treated) per draw
        sev0_samples: (n, S) E[sev|control] per draw (converter-specific rows;
                      non-converter rows use population mean sev0)
        sev1_samples: (n, S) E[sev|treated] per draw (same convention)
        wall_clock_seconds: total wall-clock time
        continuous_result: ContinuousBCFResult for tau0/sigma2 extraction
    """
    import time
    t_start = time.time()

    n_total = len(X)
    Y_conv = (Y_rev > 0).astype(bool)
    converter_mask = Y_conv

    # 1. Binary BCF on all visitors
    binary_result = _fit_binary_bcf(X, Z, Y_conv, propensity, config)

    # 2. Continuous BCF on converters only (log-revenue)
    mask = converter_mask
    X_conv = X[mask]
    Z_conv = Z[mask]
    prop_conv = propensity[mask]
    Y_log = np.log(np.clip(Y_rev[mask], 1e-10, None)).astype(np.float32)
    continuous_result = _fit_continuous_bcf(
        X_conv, Z_conv, Y_log, prop_conv, config,
    )

    # 3. Compose RPV CATEs from posterior samples (extended with channel arrays)
    composed = _compose_hurdle_cates(
        binary_result, continuous_result, mask, n_total,
    )
    composed["wall_clock_seconds"] = time.time() - t_start
    composed["continuous_result"] = continuous_result
    return composed


def _compose_hurdle_cates(
    binary_result: BinaryBCFResult,
    continuous_result: ContinuousBCFResult,
    converter_mask: np.ndarray,
    n_total: int,
) -> dict:
    """Compose RPV CATEs from independent binary + continuous BCF results.

    Matches stochtree_bcf composition logic (lines 452-527).

    Returns a dict with keys:
        rpv_cates: (n,) posterior mean
        rpv_cate_samples: (n, S) full posterior (byte-identical to pre-change)
        p0_samples: (n, S) P(convert|control) per draw — full-n probit CDF
        p1_samples: (n, S) P(convert|treated) per draw — full-n probit CDF
        sev0_samples: (n, S) E[sev|control] per draw; converter rows get the
                      row-specific severity draw; non-converter rows get the
                      population-mean severity scalar the composition used.
                      Identity rpv == p1*sev1 - p0*sev0 holds globally/exactly.
        sev1_samples: (n, S) analogous to sev0_samples for the treated arm.
    """
    b0, b1 = -0.5, 0.5

    # Conversion probabilities from probit posterior
    # mu_samples / tau_samples are on probit (latent z) scale
    mu_b = binary_result.mu_samples  # (n_total, S)
    tau_b = binary_result.tau_samples  # (n_total, S)
    # np.asarray narrows scipy.stats.norm.cdf's float | ndarray return for pyright.
    p0 = np.asarray(sp_norm.cdf(mu_b + b0 * tau_b))
    p1 = np.asarray(sp_norm.cdf(mu_b + b1 * tau_b))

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

    # Build full-n per-draw channel arrays so the RPV identity holds globally.
    # Converter rows: row-specific severity draws.
    # Non-converter rows: the same population-mean scalar the composition used.
    # This ensures p1_samples * sev1_samples - p0_samples * sev0_samples == rpv_cate_samples exactly.
    p0_trimmed = p0[:, :n_samples].astype(np.float32)
    p1_trimmed = p1[:, :n_samples].astype(np.float32)

    sev0_full = np.empty((n_total, n_samples), dtype=np.float32)
    sev1_full = np.empty((n_total, n_samples), dtype=np.float32)
    sev0_full[converter_mask] = sev0_s.astype(np.float32)
    sev0_full[non_mask] = mean_sev0
    sev1_full[converter_mask] = sev1_s.astype(np.float32)
    sev1_full[non_mask] = mean_sev1

    return {
        "rpv_cates": rpv_cate_samples.mean(axis=1),
        "rpv_cate_samples": rpv_cate_samples,
        "p0_samples": p0_trimmed,
        "p1_samples": p1_trimmed,
        "sev0_samples": sev0_full,
        "sev1_samples": sev1_full,
    }


def _compose_rpv_cate_jax(
    mu_b: jax.Array,
    tau_b: jax.Array,
    mu_c: jax.Array,
    tau_c: jax.Array,
    s2: jax.Array,
) -> tuple[jax.Array, ...]:
    """Compose RPV CATE on GPU from channel-level posteriors.

    Dispatches to the MV path when ``tau_b.ndim == 4`` (K≥3 arms); otherwise
    uses the scalar K=2 path.

    K=2 path inputs: mu_b, tau_b, mu_c, tau_c have shape (S, C, n) float32;
                     s2 has shape (S, C) float32.

    K=2 path returns a 9-tuple:
        rpv_cate: (S, C, n) float32 — per-sample composed RPV CATE
        p0:       (S, C, n) float32 — P(convert|control) per draw
        p1:       (S, C, n) float32 — P(convert|treated) per draw
        sev0:     (S, C, n) float32 — E[sev|control,convert] per draw
        sev1:     (S, C, n) float32 — E[sev|treated,convert] per draw
        p0_sum:   (n,) float32 — sum of P(convert|control) across (S, C)
        p1_sum:   (n,) float32 — sum of P(convert|treated) across (S, C)
        sev0_sum: (n,) float32 — sum of E[sev|control] across (S, C)
        sev1_sum: (n,) float32 — sum of E[sev|treated] across (S, C)

    K≥3 path: see ``_compose_rpv_cate_jax_mv`` docstring.
    """
    if tau_b.ndim == 4:
        return _compose_rpv_cate_jax_mv(mu_b, tau_b, mu_c, tau_c, s2)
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


def _compose_rpv_cate_jax_mv(
    mu_b: jax.Array,
    tau_b: jax.Array,
    mu_c: jax.Array,
    tau_c: jax.Array,
    s2: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compose per-arm RPV CATEs on GPU for K≥3 arms (multivariate contrast).

    Reference-contrast coding: arm 0 is the control arm (all basis entries
    −0.5); arm k (k=1,...,K−1) is the k-th treatment arm (+0.5 in column k−1).

    Inputs
    ------
    mu_b, mu_c : jax.Array, shape (S, C, n) float32
        Prognostic and severity posterior mean trees; shared across arms.
    tau_b, tau_c : jax.Array, shape (S, C, n, K-1) float32
        Per-contrast treatment-effect trees.  Trailing axis has K−1 columns,
        one per treatment arm.
    s2 : jax.Array, shape (S, C) float32
        Posterior log-severity variance.

    Returns (5-tuple)
    -----------------
    rpv_cate : (S, C, n, K-1) float32
        Per-contrast RPV CATE.  Column j = RPV(arm j+1) − RPV(arm 0).
    p : (S, C, n, K) float32
        P(convert) for all K arms stacked in trailing axis (arm 0 first).
    sev : (S, C, n, K) float32
        E[sev|convert] for all K arms stacked in trailing axis (arm 0 first).
    p_sum : (n, K) float32
        Sum of p over (S, C); for running-mean accumulation on CPU.
    sev_sum : (n, K) float32
        Sum of sev over (S, C); for running-mean accumulation on CPU.
    """
    s2_exp = s2[:, :, None]                               # (S, C, 1)
    tau_b_sum = jnp.sum(tau_b, axis=-1)                   # (S, C, n)
    tau_c_sum = jnp.sum(tau_c, axis=-1)                   # (S, C, n)
    p_ctrl = jax.scipy.special.ndtr(mu_b - 0.5 * tau_b_sum)            # (S, C, n)
    sev_ctrl = jnp.exp(mu_c - 0.5 * tau_c_sum + s2_exp / 2.0)          # (S, C, n)
    p_trt = jax.scipy.special.ndtr(mu_b[..., None] + 0.5 * tau_b)      # (S, C, n, K-1)
    sev_trt = jnp.exp(mu_c[..., None] + 0.5 * tau_c + s2_exp[..., None] / 2.0)  # (S, C, n, K-1)
    p = jnp.concatenate([p_ctrl[..., None], p_trt], axis=-1)          # (S, C, n, K)
    sev = jnp.concatenate([sev_ctrl[..., None], sev_trt], axis=-1)    # (S, C, n, K)
    rpv_arm = p * sev                                                  # (S, C, n, K)
    rpv_cate = rpv_arm[..., 1:] - rpv_arm[..., :1]                     # (S, C, n, K-1)
    p_sum = p.sum(axis=(0, 1))                                         # (n, K)
    sev_sum = sev.sum(axis=(0, 1))                                     # (n, K)
    return rpv_cate, p, sev, p_sum, sev_sum
