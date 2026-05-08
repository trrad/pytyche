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
    _hurdle_move_log_lk_ratio_grow,
    _hurdle_move_resids_and_counts,
    _log_marginal_hurdle_ratio_ng,
)
from pytyche.bcf.hurdle.proposals import (
    _propose_single_tree,
    _propose_single_tree_with_move,
)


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
        leaves from posterior, backfit residuals.

        Two body variants, selected by the static ``per_leaf_gamma`` flag:

        - ``True`` (legacy): Normal-Gamma severity with per-leaf gamma
          multipliers; per-obs precision = ``tau_0 * tau_hat``; tau_hat is
          updated multiplicatively after each tree.
        - ``False`` (new default): Normal-Normal severity with global
          ``sigma²_sev = 1/tau_0`` and no per-leaf gamma; gamma_trees and
          tau_hat are passed through untouched. Drops one scatter-add per
          tree (no NG sufficient-stats kernel) and the per-tree gamma
          sample, the largest sequential-stage cost reductions.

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
    if per_leaf_gamma:
        # Legacy path: only the proposed leaf indices and structural ratio
        # are needed; per-tree gamma sampling stays sequential.
        (prop_var_trees, prop_split_trees, prop_leaf_indices,
         log_ratios, allowed_all, log_u_all) = jax.vmap(
            _propose_single_tree,
            in_axes=(0, 0, 0, None, None, None, None),
        )(propose_keys, var_trees, split_trees, X_binned, max_split,
          p_nonterminal, min_samples_leaf)
        moves = None
        leaf_indices_deep = prop_leaf_indices  # unused on this branch
    else:
        # Move-aware fast path: also emit a HurdleMove pytree per tree, used
        # for the O(1) bartz-style lml ratio in the sequential body.
        (prop_var_trees, prop_split_trees, prop_leaf_indices,
         log_ratios, allowed_all, log_u_all, moves) = jax.vmap(
            _propose_single_tree_with_move,
            in_axes=(0, 0, 0, None, None, None, None),
        )(propose_keys, var_trees, split_trees, X_binned, max_split,
          p_nonterminal, min_samples_leaf)
        # Deeper leaf indices: post-grow for grow moves, current (= old_li)
        # for prune moves. Single fused scatter in the sequential body keys
        # off this array, halving scatter count vs the dual old/prop scheme.
        leaf_indices_deep = jnp.where(
            moves.grow[:, None], prop_leaf_indices, leaf_indices_all,
        )

    # Pre-sample noise for leaf posteriors (one draw per tree per node)
    k_a, k_b, k_gamma_master = random.split(k_noise, 3)
    noise_alpha = random.normal(k_a, (num_trees, tree_size))
    noise_beta = random.normal(k_b, (num_trees, tree_size))
    # Per-tree PRNG keys for gamma sampling. The False path doesn't sample
    # gamma but we still consume one split to keep the PRNG stream identical
    # in shape between the two branches; the keys go unused there.
    gamma_keys = random.split(k_gamma_master, num_trees)

    # === Stage 2: Accept + leaf sample + backfit ===
    all_true = jnp.ones(n, dtype=bool)

    # --- Sequential body (legacy Normal-Gamma severity, per-leaf gamma path) ---
    def sequential_body_ng(carry, per_tree):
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

        # Joint log-marginal ratio (Normal-Gamma severity).
        lml_diff = _log_marginal_hurdle_ratio_ng(
            old_li, prop_li, r_conv, r_sev, conv_mask, basis,
            precision, tau_conv, a_tau, b_tau, kappa, tree_size,
            sev_weight,
        )

        # Accept/reject
        log_accept = log_ratio_struct + lml_diff
        accepted = allow & (lu < log_accept)

        # Select winning leaf indices
        final_li = jnp.where(accepted, prop_li, old_li)

        # Sample alpha leaves (conversion: all visitors, sigma²=1)
        ss_conv = _hurdle_sufficient_stats(
            final_li, r_conv, all_true, basis, tree_size,
        )
        sum_hr_c, sum_h2_c, _, count_c = ss_conv
        prec_alpha = sum_h2_c + 1.0 / tau_conv
        mean_alpha = sum_hr_c / prec_alpha
        std_alpha = jnp.sqrt(1.0 / prec_alpha)
        new_alpha = mean_alpha + std_alpha * noise_a
        new_alpha = jnp.where(count_c > 0, new_alpha, 0.0)

        # Sample beta leaves (severity: Normal posterior with NG suff stats)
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
        leaf_sse = sum_vr2_s - 2.0 * new_beta * sum_vr_s + new_beta ** 2 * sum_vh2_s
        leaf_sse = jnp.maximum(leaf_sse, 0.0)
        a_gam_post = a_gamma + count_s / 2.0
        b_gam_post = b_gamma + 0.5 * leaf_sse
        b_gam_post = jnp.maximum(b_gam_post, 1e-10)
        raw_gamma = random.gamma(key_gamma, a_gam_post)
        new_gamma = raw_gamma / b_gam_post
        new_gamma = jnp.clip(new_gamma, 1e-4, 1e4)
        new_gamma = jnp.where(count_s > 0, new_gamma, 1.0)

        if freeze_gamma:
            new_gamma = jnp.ones_like(new_gamma)

        # Backfit: subtract new contribution
        r_conv = r_conv - new_alpha[final_li] * basis
        r_sev = r_sev - new_beta[final_li] * basis

        # Multiplicative backfit: multiply in this tree's new gamma
        tau_hat_carry = tau_hat_carry * new_gamma[final_li]

        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        g_trees = g_trees.at[tree_idx].set(new_gamma)
        li_all = li_all.at[tree_idx].set(final_li)

        return (r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry), accepted

    # --- Sequential body (Normal-Normal severity, move-aware fast path) ---
    # Uniform basis² across observations: 0.25 (tau forest, ±0.5) or 1.0
    # (mu forest, +1.0). Computed once at trace time.
    basis_sq = (basis * basis)[0]

    def sequential_body_nn(carry, per_tree):
        r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry = carry
        (tree_idx, prop_li, li_deep_t,
         move_grow, move_node, move_left, move_right,
         log_ratio_struct, allow, lu, noise_a, noise_b, _key_gamma) = per_tree

        old_alpha = a_trees[tree_idx]
        old_beta = b_trees[tree_idx]
        old_li = li_all[tree_idx]

        # Add back old tree contribution to residuals (uses CURRENT structure).
        r_conv = r_conv + old_alpha[old_li] * basis
        r_sev = r_sev + old_beta[old_li] * basis

        # Severity scale: sigma² = 1/tau_0 (homoscedastic across observations,
        # same for all trees in this iteration).
        sigma2_one = jnp.float32(1.0)
        sigma2_sev = jnp.float32(1.0) / jnp.maximum(tau_0, 1e-10)

        # ONE fused scatter into the deeper structure's leaves.
        sum_hr_c, count_c, sum_hr_s, count_s = _hurdle_move_resids_and_counts(
            li_deep_t, r_conv, r_sev, conv_mask, basis, tree_size,
        )

        # Reconstruct sufficient stats at move.node = sum(left, right). This
        # makes leaf sampling consistent whether the move is accepted or
        # rejected: when grow rejected / prune accepted we sample using the
        # merged value at move.node; when grow accepted / prune rejected we
        # sample left/right individually from the same scatter.
        L = move_left
        R = move_right
        N = move_node
        sum_hr_c_total = sum_hr_c[L] + sum_hr_c[R]
        sum_hr_s_total = sum_hr_s[L] + sum_hr_s[R]
        count_c_total = count_c[L] + count_c[R]
        count_s_total = count_s[L] + count_s[R]
        sum_hr_c = sum_hr_c.at[N].set(sum_hr_c_total)
        sum_hr_s = sum_hr_s.at[N].set(sum_hr_s_total)
        count_c = count_c.at[N].set(count_c_total)
        count_s = count_s.at[N].set(count_s_total)

        # O(1) lml ratios per channel — assume GROW direction.
        log_lk_grow_conv = _hurdle_move_log_lk_ratio_grow(
            sum_hr_c[L], sum_hr_c[R], sum_hr_c_total,
            count_c[L], count_c[R], count_c_total,
            sigma2_one, tau_conv, basis_sq,
        )
        log_lk_grow_sev = _hurdle_move_log_lk_ratio_grow(
            sum_hr_s[L], sum_hr_s[R], sum_hr_s_total,
            count_s[L], count_s[R], count_s_total,
            sigma2_sev, tau_sev, basis_sq,
        )
        log_lk_grow = log_lk_grow_conv + sev_weight * log_lk_grow_sev
        # PRUNE: log lml(prune) - log lml(current) = -log lml_grow.
        log_lk_ratio = jnp.where(move_grow, log_lk_grow, -log_lk_grow)

        log_accept = log_ratio_struct + log_lk_ratio
        accepted = allow & (lu < log_accept)
        final_li = jnp.where(accepted, prop_li, old_li)

        # Sample leaves using the (modified) sum_hr/count arrays. sum_h2 is
        # implicit: sum_h2[leaf] = count[leaf] * basis_sq because basis² is
        # uniform across observations.
        sum_h2_c = count_c * basis_sq
        sum_h2_s = count_s * basis_sq

        prec_alpha = sum_h2_c + 1.0 / tau_conv
        mean_alpha = sum_hr_c / prec_alpha
        std_alpha = jnp.sqrt(1.0 / prec_alpha)
        new_alpha = mean_alpha + std_alpha * noise_a
        new_alpha = jnp.where(count_c > 0, new_alpha, 0.0)

        prec_beta = sum_h2_s / sigma2_sev + 1.0 / tau_sev
        mean_beta = (sum_hr_s / sigma2_sev) / prec_beta
        std_beta = jnp.sqrt(1.0 / prec_beta)
        new_beta = mean_beta + std_beta * noise_b
        new_beta = jnp.where(count_s > 0, new_beta, 0.0)

        # Backfit: subtract new contribution (uses FINAL structure).
        r_conv = r_conv - new_alpha[final_li] * basis
        r_sev = r_sev - new_beta[final_li] * basis

        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        # g_trees and tau_hat_carry pass through unchanged on this branch.
        li_all = li_all.at[tree_idx].set(final_li)

        return (r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry), accepted

    tree_indices = jnp.arange(num_trees)
    if per_leaf_gamma:
        sequential_body = sequential_body_ng
        scan_inputs = (
            tree_indices, prop_leaf_indices, log_ratios,
            allowed_all, log_u_all, noise_alpha, noise_beta, gamma_keys,
        )
    else:
        sequential_body = sequential_body_nn
        # moves and leaf_indices_deep are emitted only on this branch.
        assert moves is not None
        scan_inputs = (
            tree_indices,
            prop_leaf_indices,
            leaf_indices_deep,
            moves.grow,
            moves.node,
            moves.left,
            moves.right,
            log_ratios,
            allowed_all,
            log_u_all,
            noise_alpha,
            noise_beta,
            gamma_keys,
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
