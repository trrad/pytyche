"""Pure-math sufficient statistics and log-marginal likelihoods for the GPU BCF.

This module holds the closed-form pieces of the joint hurdle BCF posterior:
basis-weighted sufficient statistics aggregated per leaf, the matching
log-marginal likelihoods (Normal-Normal and Normal-Gamma conjugacy), and the
moment-matched gamma prior used to set ``(a_tau, b_tau)``.

It is "pure math" in the sense that every function here depends only on its
arguments and on JAX/numpy/scipy primitives — no module-level state, no GPU
device handles, no JIT-compiled kernels of its own.

Import graph
------------
``gpu_bcf_lml`` imports from ``pytyche.v2.gpu_bcf_kernels`` (for
``_fused_scatter_add``) and nothing else from sibling ``gpu_bcf_*`` modules.
The orchestrator and the GFR module import FROM here, never the other way
around — see ``gpu_bcf_kernels`` for the same convention applied at the
bottom of the import graph.

Contents
--------
``_solve_gamma_prior`` — Linero moment-matching for ``(a_gamma, b_gamma)``.
``_hurdle_sufficient_stats`` — basis-weighted (Normal-Normal) per-leaf stats.
``_hurdle_sufficient_stats_ng`` — precision-weighted (Normal-Gamma) per-leaf stats.
``_log_marginal_leaves`` — per-leaf log-marginal under Normal-Normal conjugacy.
``_log_marginal_leaves_ng`` — per-leaf log-marginal under Normal-Gamma conjugacy.
``_log_marginal_hurdle_tree`` — total joint log-marginal for a hurdle tree (NN severity).
``_log_marginal_hurdle_tree_ng`` — total joint log-marginal for a hurdle tree (NG severity).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma, polygamma

from pytyche.bcf.kernels import _fused_scatter_add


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


def _hurdle_sufficient_stats_joint(
    leaf_indices: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    precision: jax.Array,
    tree_size: int,
) -> jax.Array:
    """Fused conv+sev sufficient stats per leaf with a single scatter-add.

    Fuses ``_hurdle_sufficient_stats`` (4 conv stats) and
    ``_hurdle_sufficient_stats_ng`` (5 sev stats) into one stack of nine
    channels scattered with a single ``_fused_scatter_add`` call. Returns the
    raw `(9, tree_size)` array so callers can index by stat:

    Index 0..3 — conversion (Normal-Normal, all visitors):
        0: sum_hr_c   = Σ h_i r_conv_i
        1: sum_h2_c   = Σ h_i²
        2: sum_r2_c   = Σ r_conv_i²
        3: count_c    = n  (all visitors contribute)
    Index 4..8 — severity (Normal-Gamma, converters only, precision-weighted):
        4: sum_vr_s   = Σ v_i h_i r_sev_i  (v_i = precision_i * mask_i)
        5: sum_vh2_s  = Σ v_i h_i²
        6: sum_vr2_s  = Σ v_i r_sev_i²
        7: sum_logv_s = Σ log(v_i)         (effective: log(precision_i)*mask_i)
        8: count_s    = Σ mask_i

    Halves the scatter-add launch count per tree per move evaluation
    relative to the dual ``_hurdle_sufficient_stats*`` calls.
    """
    n = leaf_indices.shape[0]
    all_true_f = jnp.ones(n, jnp.float32)
    mask_f = conv_mask.astype(jnp.float32)
    v = precision * mask_f      # zero on non-converters by mask
    h_sev = basis * mask_f
    r_sev_masked = resid_sev * mask_f
    log_v = jnp.log(jnp.maximum(precision, 1e-30)) * mask_f

    stack = jnp.stack([
        # --- conversion channel (mask = all-true) ---
        basis * resid_conv,       # sum_hr_c
        basis * basis,            # sum_h2_c
        resid_conv * resid_conv,  # sum_r2_c
        all_true_f,               # count_c
        # --- severity channel (mask = converter_mask) ---
        v * h_sev * resid_sev,    # sum_vr_s
        v * h_sev * basis,        # sum_vh2_s
        v * r_sev_masked * resid_sev,  # sum_vr2_s
        log_v,                    # sum_logv_s
        mask_f,                   # count_s
    ])  # (9, n)
    return _fused_scatter_add(leaf_indices, stack, tree_size)


def _hurdle_sufficient_stats_joint_nn(
    leaf_indices: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    tree_size: int,
) -> jax.Array:
    """Fused conv+sev Normal-Normal sufficient stats per leaf.

    Used by the ``per_leaf_gamma=False`` path: severity is Normal-Normal with
    sigma² absorbed into the global ``tau_0`` (no per-obs precision weighting),
    so the conv (4 stats) and sev (4 stats) sufficient stats can share an
    8-channel fused scatter-add.

    Index 0..3 — conversion (all visitors):
        0: sum_hr_c   = Σ h_i r_conv_i
        1: sum_h2_c   = Σ h_i²
        2: sum_r2_c   = Σ r_conv_i²
        3: count_c    = n
    Index 4..7 — severity (converters only):
        4: sum_hr_s   = Σ_{i: conv_i} h_i r_sev_i
        5: sum_h2_s   = Σ_{i: conv_i} h_i²
        6: sum_r2_s   = Σ_{i: conv_i} r_sev_i²
        7: count_s    = Σ conv_mask_i
    """
    n = leaf_indices.shape[0]
    all_true_f = jnp.ones(n, jnp.float32)
    mask_f = conv_mask.astype(jnp.float32)
    h_sev = basis * mask_f
    r_sev_masked = resid_sev * mask_f

    stack = jnp.stack([
        # --- conversion channel (all visitors) ---
        basis * resid_conv,       # sum_hr_c
        basis * basis,            # sum_h2_c
        resid_conv * resid_conv,  # sum_r2_c
        all_true_f,               # count_c
        # --- severity channel (converters only) ---
        h_sev * resid_sev,        # sum_hr_s
        h_sev * basis,            # sum_h2_s
        r_sev_masked * resid_sev,  # sum_r2_s
        mask_f,                   # count_s
    ])  # (8, n)
    return _fused_scatter_add(leaf_indices, stack, tree_size)


def _log_marginal_hurdle_ratio_nn(
    old_li: jax.Array,
    prop_li: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    tree_size: int,
    sev_weight: float = 1.0,
) -> jax.Array:
    """Log marginal-likelihood ratio with Normal-Normal severity.

    Fast-path used by ``per_leaf_gamma=False``: severity is Normal-Normal at
    fixed scale ``sigma2_sev = 1/tau_0`` (no per-leaf gamma multiplier and no
    per-observation precision weighting). Returns ``lml(prop) - lml(old)``
    using one fused 8-channel scatter-add per leaf assignment.

    Mathematically equivalent to::

        _log_marginal_hurdle_tree(prop_li, ...)
        - _log_marginal_hurdle_tree(old_li, ...)
    """
    ss_old = _hurdle_sufficient_stats_joint_nn(
        old_li, resid_conv, resid_sev, conv_mask, basis, tree_size,
    )
    ss_prop = _hurdle_sufficient_stats_joint_nn(
        prop_li, resid_conv, resid_sev, conv_mask, basis, tree_size,
    )

    sigma2_one = jnp.float32(1.0)

    lml_conv_old = jnp.sum(_log_marginal_leaves(
        ss_old[0], ss_old[1], ss_old[2], ss_old[3], sigma2_one, tau_conv,
    ))
    lml_conv_prop = jnp.sum(_log_marginal_leaves(
        ss_prop[0], ss_prop[1], ss_prop[2], ss_prop[3], sigma2_one, tau_conv,
    ))

    lml_sev_old = jnp.sum(_log_marginal_leaves(
        ss_old[4], ss_old[5], ss_old[6], ss_old[7], sigma2_sev, tau_sev,
    ))
    lml_sev_prop = jnp.sum(_log_marginal_leaves(
        ss_prop[4], ss_prop[5], ss_prop[6], ss_prop[7], sigma2_sev, tau_sev,
    ))

    return (
        (lml_conv_prop - lml_conv_old)
        + sev_weight * (lml_sev_prop - lml_sev_old)
    )


def _hurdle_move_resids_and_counts(
    leaf_indices_deep: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    tree_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-leaf basis-weighted resid sums + leaf counts for one tree.

    Single fused 4-channel scatter-add into ``(tree_size,)`` bins, keyed by
    the *deeper* leaf-indices for the tree (post-grow / pre-prune). The
    bartz-style accept step extracts only ``move.{left, right}`` from these
    arrays — O(1) per tree per channel — and forms ``total = left + right``.

    Returns
    -------
    sum_hr_conv, count_conv : (tree_size,) — basis-weighted residual sum and
        observation count for the conversion channel (all visitors).
    sum_hr_sev, count_sev   : (tree_size,) — same but only converters
        contribute (severity channel, mask = ``conv_mask``).
    """
    n = leaf_indices_deep.shape[0]
    all_true_f = jnp.ones(n, jnp.float32)
    mask_f = conv_mask.astype(jnp.float32)
    h_sev = basis * mask_f

    stack = jnp.stack([
        basis * resid_conv,        # sum_hr_conv
        all_true_f,                # count_conv
        h_sev * resid_sev,         # sum_hr_sev (mask absorbed in h_sev)
        mask_f,                    # count_sev
    ])  # (4, n)
    out = _fused_scatter_add(leaf_indices_deep, stack, tree_size)
    return out[0], out[1], out[2], out[3]


def _hurdle_move_log_lk_ratio_grow(
    sum_hr_left: jax.Array,
    sum_hr_right: jax.Array,
    sum_hr_total: jax.Array,
    count_left: jax.Array,
    count_right: jax.Array,
    count_total: jax.Array,
    sigma2: jax.Array,
    tau_prior: jax.Array,
    basis_sq: jax.Array,
) -> jax.Array:
    """O(1) Normal-Normal log-lml ratio for one channel of one tree's GROW move.

    Returns ``log p(r | tree.split) - log p(r | tree.unsplit)``. For PRUNE
    moves negate this externally (bartz pattern: same formula computes
    ``log_lml(deeper) - log_lml(shallower)``; PRUNE = shallower minus
    deeper).

    Closed-form Normal-Normal conjugate ratio derived from
    ``_log_marginal_leaves`` summed at the three involved leaves; the
    sum_r2 / count*log(2π σ²) terms drop out because
    ``leaf_total_sum_r2 == sum_r2_left + sum_r2_right``.

    Parameters
    ----------
    sum_hr_{left,right,total}: basis-weighted residual sums in the affected
        leaves.
    count_{left,right,total}: number of contributing observations.
    sigma2: error variance (1.0 for the conversion / probit channel,
        ``1/tau_0`` for severity on the per-leaf-gamma=False path).
    tau_prior: leaf-mean prior variance.
    basis_sq: ``basis²`` per observation, treated here as a constant. For
        ±0.5 (tau forest) and 1.0 (mu forest) the basis is uniform over
        contributing observations, so ``Σ h_i² = count × basis_sq``.
    """
    sum_h2_left = count_left * basis_sq
    sum_h2_right = count_right * basis_sq
    sum_h2_total = count_total * basis_sq

    T_left = sigma2 + sum_h2_left * tau_prior
    T_right = sigma2 + sum_h2_right * tau_prior
    T_total = sigma2 + sum_h2_total * tau_prior

    log_det_diff = 0.5 * jnp.log(
        sigma2 * T_total / jnp.maximum(T_left * T_right, 1e-30)
    )
    data_fit_diff = (tau_prior / (2.0 * sigma2)) * (
        sum_hr_left * sum_hr_left / jnp.maximum(T_left, 1e-30)
        + sum_hr_right * sum_hr_right / jnp.maximum(T_right, 1e-30)
        - sum_hr_total * sum_hr_total / jnp.maximum(T_total, 1e-30)
    )
    return log_det_diff + data_fit_diff


def _log_marginal_hurdle_ratio_ng(
    old_li: jax.Array,
    prop_li: jax.Array,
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
    sev_weight: float = 1.0,
) -> jax.Array:
    """Log marginal-likelihood ratio between proposed and current tree structure.

    Mathematically equivalent to::

        _log_marginal_hurdle_tree_ng(prop_li, ...)
        - _log_marginal_hurdle_tree_ng(old_li, ...)

    but each tree-evaluation uses a single fused scatter-add over both
    conversion and severity channels (9 stats), halving the per-tree
    scatter-add launch count vs the dual ``_log_marginal_hurdle_tree_ng``
    invocation. Returns a scalar log-ratio suitable for an MH accept step.
    """
    ss_old = _hurdle_sufficient_stats_joint(
        old_li, resid_conv, resid_sev, conv_mask, basis, precision, tree_size,
    )
    ss_prop = _hurdle_sufficient_stats_joint(
        prop_li, resid_conv, resid_sev, conv_mask, basis, precision, tree_size,
    )

    sigma2_one = jnp.float32(1.0)

    lml_conv_old = jnp.sum(_log_marginal_leaves(
        ss_old[0], ss_old[1], ss_old[2], ss_old[3], sigma2_one, tau_conv,
    ))
    lml_conv_prop = jnp.sum(_log_marginal_leaves(
        ss_prop[0], ss_prop[1], ss_prop[2], ss_prop[3], sigma2_one, tau_conv,
    ))

    lml_sev_old = jnp.sum(_log_marginal_leaves_ng(
        ss_old[4], ss_old[5], ss_old[6], ss_old[7], ss_old[8],
        a_tau, b_tau, kappa,
    ))
    lml_sev_prop = jnp.sum(_log_marginal_leaves_ng(
        ss_prop[4], ss_prop[5], ss_prop[6], ss_prop[7], ss_prop[8],
        a_tau, b_tau, kappa,
    ))

    return (
        (lml_conv_prop - lml_conv_old)
        + sev_weight * (lml_sev_prop - lml_sev_old)
    )
