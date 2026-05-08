"""Hurdle BCF forest-level backfitting sweep (3-stage pattern).

Extracted from ``pytyche.v2.gpu_bcf`` at Stage E of establish-canonical-api.
Internal helper used by the joint hurdle MCMC loop.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax, random

from pytyche.bcf.lml import (
    _hurdle_sufficient_stats,
    _hurdle_sufficient_stats_ng,
    _log_marginal_hurdle_tree_ng,
)
from pytyche.bcf.hurdle.proposals import _propose_single_tree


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
    per_leaf_gamma: bool = True,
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
