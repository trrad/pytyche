"""Hurdle BCF forest-level backfitting sweep (3-stage pattern).

Extracted from ``pytyche.v2.gpu_bcf`` at Stage E of establish-canonical-api.
Internal helper used by the joint hurdle MCMC loop.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax, random

from pytyche.bcf.diagnostics.topology import topology_hash_lanes
from pytyche.bcf.hurdle.proposals import _propose_single_tree_with_move
from pytyche.bcf.lml import (
    _hurdle_count_trees,
    _hurdle_resid_sums,
    _hurdle_resid_sums_mv,
    _hurdle_sufficient_stats,
    _hurdle_sufficient_stats_ng,
    _log_marginal_hurdle_ratio_ng,
    _mv_leaf_draw,
    _mv_log_lk_ratio_grow,
    _precompute_leaf_terms_hurdle,
    _precompute_likelihood_terms_hurdle,
)

_DEFAULT_MIN_SAMPLES_LEAF = jnp.int32(5)


def _hurdle_step_forest_mv(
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
    p_nonterminal: jax.Array,
    n: int,
    min_samples_leaf: jax.Array = _DEFAULT_MIN_SAMPLES_LEAF,
    sev_weight: float = 1.0,
    retain_topology_history: bool = False,
) -> tuple[jax.Array, ...]:
    """One backfitting sweep for the multivariate (K≥3) hurdle BCF (NN leaf update).

    Mirrors ``_hurdle_step_forest``'s ``sequential_body_nn`` fast path but with
    ``(K-1)``-contrast vector leaves: ``alpha_trees`` / ``beta_trees`` carry a
    trailing ``K-1`` axis of shape ``(num_trees, tree_size, K-1)``.

    This function is entered via the ``basis.ndim == 2`` dispatch at the top of
    ``_hurdle_step_forest``; it is never called directly by user code.  The scalar
    (``basis.ndim == 1``) path is byte-identical to pre-5b code — this function
    adds zero overhead on that path.

    Algorithm outline:

    Stage 1 (vmap over trees): Propose grow/prune via
        ``_propose_single_tree_with_move``; compute deeper leaf indices for
        grow moves.  Pre-sample ``(K-1)``-vector noise per tree per leaf for
        both channels.

    Stage 2 (lax.scan over trees): For each tree — add back old contribution
        (contract ``(K-1)`` leaf vector against basis row), accumulate per-leaf
        multivariate sufficient statistics via ``_hurdle_resid_sums_mv``,
        compute the O(1) MV log-lml ratio via ``_mv_log_lk_ratio_grow``,
        accept/reject, merge stats at ``move.node``, draw new leaf vectors via
        ``_mv_leaf_draw`` (Normal-Normal conjugacy), zero never-occupied leaves,
        backfit residuals.  ``gamma_trees`` and ``tau_hat`` pass through
        unchanged (NN path — no per-leaf-gamma update).

    Stage 3 (element-wise, K-independent): Apply accepted structural moves to
        ``var_trees`` / ``split_trees``.

    Returns the same 8-tuple (or 12-tuple when ``retain_topology_history=True``)
    as the scalar path:
        ``(var_trees, split_trees, alpha_trees, beta_trees,
           gamma_trees, leaf_indices_all, tau_hat, accepted_all)``
    plus (when ``retain_topology_history=True``):
        ``hash_lo_per_tree, hash_hi_per_tree, move_type_per_tree, internal_node_count_per_tree``

    Reference
    ---------
    multi-arm-joint-hurdle-bcf change, batch 5b spec.
    """
    num_trees = var_trees.shape[0]
    tree_size = alpha_trees.shape[1]
    K1 = basis.shape[1]
    k_propose, k_noise = random.split(key)

    # === Stage 1: proposals (vmap), identical to the scalar NN path ===
    propose_keys = random.split(k_propose, num_trees)
    (prop_var_trees, prop_split_trees, prop_leaf_indices,
     log_ratios, allowed_all, log_u_all, moves) = jax.vmap(
        _propose_single_tree_with_move,
        in_axes=(0, 0, 0, None, None, None, None),
    )(propose_keys, var_trees, split_trees, X_binned, max_split,
      p_nonterminal, min_samples_leaf)
    leaf_indices_deep = jnp.where(
        moves.grow[:, None], prop_leaf_indices, leaf_indices_all,
    )

    # Pre-sample (K-1)-vector noise per tree per leaf, per channel.
    k_a, k_b = random.split(k_noise)
    noise_alpha = random.normal(k_a, (num_trees, tree_size, K1))
    noise_beta = random.normal(k_b, (num_trees, tree_size, K1))

    sigma2_conv = jnp.float32(1.0)
    sigma2_sev = jnp.float32(1.0) / jnp.maximum(tau_0, 1e-10)

    def sequential_body_mv(carry, per_tree):
        r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry = carry
        (tree_idx, prop_li, li_deep_t, move_grow, move_node, move_left,
         move_right, log_ratio_struct, allow, lu, noise_a, noise_b) = per_tree

        old_alpha = a_trees[tree_idx]   # (tree_size, K1)
        old_beta = b_trees[tree_idx]
        old_li = li_all[tree_idx]

        # Add back old contribution; CONTRACT the (K-1) leaf-vector dot basis-row.
        r_conv = r_conv + jnp.sum(old_alpha[old_li] * basis, axis=-1)
        r_sev = r_sev + jnp.sum(old_beta[old_li] * basis, axis=-1)

        # perf-follow-up: this structure-only sum_h2 (residual-independent) could be hoisted to the parallel pre-compute stage; gated on the K=10 characterization (tasks.md 11.3).
        # Multivariate per-leaf sufficient stats on the deeper structure.
        sum_hr_c, sum_hr_s, sum_h2_c, sum_h2_s = _hurdle_resid_sums_mv(
            li_deep_t, r_conv, r_sev, conv_mask, basis, tree_size,
        )

        L, R, N = move_left, move_right, move_node
        # O(1) grow-direction multivariate log-lml ratio from the UN-merged
        # left/right child stats (read before merging at N; N != L, R).
        lk_conv = _mv_log_lk_ratio_grow(
            sum_hr_c[L], sum_h2_c[L], sum_hr_c[R], sum_h2_c[R], sigma2_conv, tau_conv,
        )
        lk_sev = _mv_log_lk_ratio_grow(
            sum_hr_s[L], sum_h2_s[L], sum_hr_s[R], sum_h2_s[R], sigma2_sev, tau_sev,
        )
        log_lk_grow = lk_conv + sev_weight * lk_sev
        log_lk_ratio = jnp.where(move_grow, log_lk_grow, -log_lk_grow)
        log_accept = log_ratio_struct + log_lk_ratio
        accepted = allow & (lu < log_accept)
        final_li = jnp.where(accepted, prop_li, old_li)

        # Merge stats at move.node so leaf sampling at N uses the total
        # (rejected-grow / accepted-prune cases), matching the scalar path.
        sum_hr_c = sum_hr_c.at[N].set(sum_hr_c[L] + sum_hr_c[R])
        sum_hr_s = sum_hr_s.at[N].set(sum_hr_s[L] + sum_hr_s[R])
        sum_h2_c = sum_h2_c.at[N].set(sum_h2_c[L] + sum_h2_c[R])
        sum_h2_s = sum_h2_s.at[N].set(sum_h2_s[L] + sum_h2_s[R])

        # Multivariate leaf draws (batched over tree_size leaves).
        new_alpha = _mv_leaf_draw(sum_hr_c, sum_h2_c, sigma2_conv, tau_conv, noise_a)
        new_beta = _mv_leaf_draw(sum_hr_s, sum_h2_s, sigma2_sev, tau_sev, noise_b)

        # Zero never-occupied leaves (trace of sum_h2 > 0 iff >=1 obs/converter),
        # matching the scalar `where(count>0, ..., 0)` semantics.
        occ_conv = jnp.diagonal(sum_h2_c, axis1=-2, axis2=-1).sum(-1) > 0
        occ_sev = jnp.diagonal(sum_h2_s, axis1=-2, axis2=-1).sum(-1) > 0
        new_alpha = jnp.where(occ_conv[:, None], new_alpha, 0.0)
        new_beta = jnp.where(occ_sev[:, None], new_beta, 0.0)

        # Backfit: subtract new contribution (contract over contrast axis).
        r_conv = r_conv - jnp.sum(new_alpha[final_li] * basis, axis=-1)
        r_sev = r_sev - jnp.sum(new_beta[final_li] * basis, axis=-1)

        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        li_all = li_all.at[tree_idx].set(final_li)
        # g_trees, tau_hat_carry pass through unchanged (NN path).

        if retain_topology_history:
            final_var = jnp.where(accepted, prop_var_trees[tree_idx], var_trees[tree_idx])
            final_split = jnp.where(accepted, prop_split_trees[tree_idx], split_trees[tree_idx])
            hash_lo, hash_hi = topology_hash_lanes(final_var, final_split)
            move_type = jnp.where(move_grow, jnp.uint8(0), jnp.uint8(1))
            internal_node_count = jnp.sum(final_split != 0).astype(jnp.int32)
            scan_out = (accepted, hash_lo, hash_hi, move_type, internal_node_count)
        else:
            scan_out = accepted
        return (r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry), scan_out

    tree_indices = jnp.arange(num_trees)
    scan_inputs = (
        tree_indices, prop_leaf_indices, leaf_indices_deep,
        moves.grow, moves.node, moves.left, moves.right,
        log_ratios, allowed_all, log_u_all, noise_alpha, noise_beta,
    )
    init_carry = (resid_conv, resid_sev, alpha_trees, beta_trees,
                  gamma_trees, leaf_indices_all, tau_hat)
    if retain_topology_history:
        (_, _, new_ats, new_bts, new_gts, new_lis, new_tau_hat), scan_outs = lax.scan(  # pyright: ignore[reportAssignmentType]
            sequential_body_mv, init_carry, scan_inputs,
        )
        (accepted_all, hash_lo_per_tree, hash_hi_per_tree,
         move_type_per_tree, internal_node_count_per_tree) = scan_outs
    else:
        (_, _, new_ats, new_bts, new_gts, new_lis, new_tau_hat), accepted_all = lax.scan(
            sequential_body_mv, init_carry, scan_inputs,
        )

    # === Stage 3: structural updates (var/split trees, K-independent) ===
    new_vts = jnp.where(
        accepted_all[:, jnp.newaxis], prop_var_trees, var_trees,  # pyright: ignore[reportCallIssue, reportArgumentType]
    )
    new_sts = jnp.where(
        accepted_all[:, jnp.newaxis], prop_split_trees, split_trees,  # pyright: ignore[reportCallIssue, reportArgumentType]
    )

    if retain_topology_history:
        return (  # pyright: ignore[reportReturnType, reportPossiblyUnboundVariable]
            new_vts, new_sts, new_ats, new_bts, new_gts, new_lis, new_tau_hat, accepted_all,  # pyright: ignore[reportReturnType]
            hash_lo_per_tree, hash_hi_per_tree, move_type_per_tree, internal_node_count_per_tree,  # pyright: ignore[reportPossiblyUnboundVariable]
        )
    return new_vts, new_sts, new_ats, new_bts, new_gts, new_lis, new_tau_hat, accepted_all  # pyright: ignore[reportReturnType]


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
    min_samples_leaf: jax.Array = _DEFAULT_MIN_SAMPLES_LEAF,
    freeze_gamma: bool = False,
    sev_weight: float = 1.0,
    per_leaf_gamma: bool = False,
    retain_topology_history: bool = False,
) -> tuple[jax.Array, ...]:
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

    retain_topology_history (default False):
        When True, the per-tree scan emits four additional output
        channels per iter: ``hash_lo`` / ``hash_hi`` (uint32 polynomial
        hash lanes), ``move_type`` (uint8, 0=grow, 1=prune), and
        ``internal_node_count`` (int32). When False (default), the
        return tuple is the legacy 8-tuple — byte-identical XLA codegen.
    """

    if basis.ndim == 2:
        return _hurdle_step_forest_mv(
            key, var_trees, split_trees, alpha_trees, beta_trees, gamma_trees,
            leaf_indices_all, X_binned, max_split, resid_conv, resid_sev,
            conv_mask, basis, tau_hat, tau_0, tau_conv, tau_sev,
            p_nonterminal, n, min_samples_leaf, sev_weight,
            retain_topology_history,
        )

    num_trees = var_trees.shape[0]
    tree_size = alpha_trees.shape[1]
    k_propose, k_noise = random.split(key)

    # === Stage 1: Parallel proposals (vmap across trees) ===
    propose_keys = random.split(k_propose, num_trees)
    if per_leaf_gamma:
        # NG path consumes the move-aware proposal too (per design D11). The
        # NG lml ratio does full recompute and does NOT use the move metadata;
        # the move tuple is purely a retention input on this branch. After
        # this consolidation, both paths share the same proposal interface
        # — one fewer divergence to maintain.
        (prop_var_trees, prop_split_trees, prop_leaf_indices,
         log_ratios, allowed_all, log_u_all, moves) = jax.vmap(
            _propose_single_tree_with_move,
            in_axes=(0, 0, 0, None, None, None, None),
        )(propose_keys, var_trees, split_trees, X_binned, max_split,
          p_nonterminal, min_samples_leaf)
        leaf_indices_deep = prop_leaf_indices  # unused by sequential_body_ng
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
        # off this array.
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

    # === Stage 1b: Parallel pre-compute of structure-only factors (NN path only) ===
    # On the False (NN) branch we hoist count_trees, prelkv (T_left/right/total
    # + log_sqrt + exp_factor per tree) and prelf (per-leaf mean_factor +
    # centered_leaves) out of the sequential body. Only sum_hr (residual-
    # dependent) remains inside the per-tree scan.
    if not per_leaf_gamma:
        assert moves is not None  # for type checker
        # Uniform basis² across observations: 0.25 (tau forest) or 1.0 (mu).
        # Computed once at trace time from the (constant-magnitude) basis.
        basis_sq = (basis * basis)[0]

        # Count_trees per channel, vmap'd over trees. Keys off leaf_indices_deep
        # so that for grow moves the children counts are populated and for
        # prune moves the original (deeper) counts are used.
        count_trees_conv, count_trees_sev = jax.vmap(
            _hurdle_count_trees, in_axes=(0, None, None),
        )(leaf_indices_deep, conv_mask, tree_size)

        # Merge counts at move.node = left + right per tree, so leaf sampling
        # at move.node uses the count_total posterior in the rejected-grow /
        # accepted-prune cases.
        def _merge_at_node(ct, ml, mr, mn):
            total = ct[ml] + ct[mr]
            return ct.at[mn].set(total)

        count_trees_conv_merged = jax.vmap(_merge_at_node)(
            count_trees_conv, moves.left, moves.right, moves.node,
        )
        count_trees_sev_merged = jax.vmap(_merge_at_node)(
            count_trees_sev, moves.left, moves.right, moves.node,
        )

        # Severity scale on the NN path: sigma² = 1/tau_0 (homoscedastic).
        sigma2_sev = jnp.float32(1.0) / jnp.maximum(tau_0, 1e-10)

        prelkv_conv, prelkv_sev = _precompute_likelihood_terms_hurdle(
            count_trees_conv, count_trees_sev,
            moves.left, moves.right,
            tau_conv, tau_sev, sigma2_sev, basis_sq,
        )
        prelf_alpha, prelf_beta = _precompute_leaf_terms_hurdle(
            count_trees_conv_merged, count_trees_sev_merged,
            tau_conv, tau_sev, sigma2_sev, basis_sq,
            noise_alpha, noise_beta,
        )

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

        if retain_topology_history:
            # Retention channels: 4 per-tree per-iter outputs. Python-level
            # branch on the static flag — XLA never sees this when False, so
            # the default-off path is byte-identical to pre-Batch-6 codegen.
            final_var = jnp.where(
                accepted, prop_var_trees[tree_idx], var_trees[tree_idx],
            )
            final_split = jnp.where(
                accepted, prop_split_trees[tree_idx], split_trees[tree_idx],
            )
            hash_lo, hash_hi = topology_hash_lanes(final_var, final_split)
            # 0 = grow, 1 = prune (per TopologyHistory contract).
            move_type = jnp.where(
                moves.grow[tree_idx], jnp.uint8(0), jnp.uint8(1),
            )
            # bartz 1-indexed heap: position 0 is unused and always 0;
            # leaves carry split=0. So split != 0 counts exactly internal nodes.
            internal_node_count = jnp.sum(final_split != 0).astype(jnp.int32)
            scan_out = (
                accepted, hash_lo, hash_hi, move_type, internal_node_count,
            )
        else:
            scan_out = accepted

        return (r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry), scan_out

    # --- Sequential body (Normal-Normal severity, parallel-LML fast path) ---
    # Element-wise arithmetic only: one residual scatter per tree per
    # iteration, three O(1) lookups per channel for the lml ratio, and
    # per-leaf alpha/beta sampling via pre-computed prelf factors.
    def sequential_body_nn(carry, per_tree):
        r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry = carry
        (tree_idx, prop_li, li_deep_t,
         move_grow, move_node, move_left, move_right,
         log_ratio_struct, allow, lu,
         prelkv_conv_T_left, prelkv_conv_T_right, prelkv_conv_T_total,
         prelkv_conv_log_sqrt,
         prelkv_sev_T_left, prelkv_sev_T_right, prelkv_sev_T_total,
         prelkv_sev_log_sqrt,
         prelf_alpha_mf, prelf_alpha_cl,
         prelf_beta_mf, prelf_beta_cl) = per_tree

        old_alpha = a_trees[tree_idx]
        old_beta = b_trees[tree_idx]
        old_li = li_all[tree_idx]

        # Add back old tree contribution to residuals (uses CURRENT structure).
        r_conv = r_conv + old_alpha[old_li] * basis
        r_sev = r_sev + old_beta[old_li] * basis

        # ONE residual-only fused scatter into the deeper structure's leaves
        # (2 channels). Counts and structure factors come from Stage 1.
        sum_hr_c, sum_hr_s = _hurdle_resid_sums(
            li_deep_t, r_conv, r_sev, conv_mask, basis, tree_size,
        )

        # Merge sum_hr at move.node = left + right so leaf sampling at
        # move.node consumes the merged sum (matches Stage 1's merged count).
        L = move_left
        R = move_right
        N = move_node
        sum_hr_c_left = sum_hr_c[L]
        sum_hr_c_right = sum_hr_c[R]
        sum_hr_c_total = sum_hr_c_left + sum_hr_c_right
        sum_hr_s_left = sum_hr_s[L]
        sum_hr_s_right = sum_hr_s[R]
        sum_hr_s_total = sum_hr_s_left + sum_hr_s_right
        sum_hr_c = sum_hr_c.at[N].set(sum_hr_c_total)
        sum_hr_s = sum_hr_s.at[N].set(sum_hr_s_total)

        # O(1) per-tree GROW-direction log-lml ratio (consumes Stage 1 prelkv).
        # exp_factor is a scalar shared across trees; we receive prelkv fields
        # unpacked from the Stage 1 vmap.
        exp_factor_conv = tau_conv / 2.0  # sigma2_conv=1; matches Stage 1
        exp_factor_sev = tau_sev / (
            2.0 * (jnp.float32(1.0) / jnp.maximum(tau_0, 1e-10))
        )
        log_lk_conv = prelkv_conv_log_sqrt + exp_factor_conv * (
            sum_hr_c_left * sum_hr_c_left / prelkv_conv_T_left
            + sum_hr_c_right * sum_hr_c_right / prelkv_conv_T_right
            - sum_hr_c_total * sum_hr_c_total / prelkv_conv_T_total
        )
        log_lk_sev = prelkv_sev_log_sqrt + exp_factor_sev * (
            sum_hr_s_left * sum_hr_s_left / prelkv_sev_T_left
            + sum_hr_s_right * sum_hr_s_right / prelkv_sev_T_right
            - sum_hr_s_total * sum_hr_s_total / prelkv_sev_T_total
        )
        log_lk_grow = log_lk_conv + sev_weight * log_lk_sev
        # PRUNE: ratio = -GROW result (deeper minus shallower).
        log_lk_ratio = jnp.where(move_grow, log_lk_grow, -log_lk_grow)

        log_accept = log_ratio_struct + log_lk_ratio
        accepted = allow & (lu < log_accept)
        final_li = jnp.where(accepted, prop_li, old_li)

        # Leaf sampling via element-wise multiply with Stage 1 prelf factors.
        # mean_factor and centered_leaves are 0 at empty leaves, so empty-leaf
        # alpha/beta come out 0 without an explicit mask.
        new_alpha = prelf_alpha_mf * sum_hr_c + prelf_alpha_cl
        new_beta = prelf_beta_mf * sum_hr_s + prelf_beta_cl

        # Backfit: subtract new contribution (uses FINAL structure).
        r_conv = r_conv - new_alpha[final_li] * basis
        r_sev = r_sev - new_beta[final_li] * basis

        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        # g_trees and tau_hat_carry pass through unchanged on this branch.
        li_all = li_all.at[tree_idx].set(final_li)

        if retain_topology_history:
            # Retention channels: 4 per-tree per-iter outputs. Python-level
            # branch on the static flag — XLA never sees this when False, so
            # the default-off path is byte-identical to pre-Batch-6 codegen.
            final_var = jnp.where(
                accepted, prop_var_trees[tree_idx], var_trees[tree_idx],
            )
            final_split = jnp.where(
                accepted, prop_split_trees[tree_idx], split_trees[tree_idx],
            )
            hash_lo, hash_hi = topology_hash_lanes(final_var, final_split)
            # 0 = grow, 1 = prune (per TopologyHistory contract). Use the
            # per-tree move_grow already unpacked from the per_tree tuple.
            move_type = jnp.where(move_grow, jnp.uint8(0), jnp.uint8(1))
            # bartz 1-indexed heap: position 0 is unused and always 0;
            # leaves carry split=0. So split != 0 counts exactly internal nodes.
            internal_node_count = jnp.sum(final_split != 0).astype(jnp.int32)
            scan_out = (
                accepted, hash_lo, hash_hi, move_type, internal_node_count,
            )
        else:
            scan_out = accepted

        return (r_conv, r_sev, a_trees, b_trees, g_trees, li_all, tau_hat_carry), scan_out

    tree_indices = jnp.arange(num_trees)
    if per_leaf_gamma:
        sequential_body = sequential_body_ng
        scan_inputs = (
            tree_indices, prop_leaf_indices, log_ratios,
            allowed_all, log_u_all, noise_alpha, noise_beta, gamma_keys,
        )
    else:
        sequential_body = sequential_body_nn
        # moves, leaf_indices_deep, prelkv_*, prelf_* emitted only on this branch.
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
            # Per-tree prelkv_conv fields (T_left/right/total + log_sqrt).
            # prelkv_conv/prelkv_sev/prelf_alpha/prelf_beta are bound in the
            # earlier `if not per_leaf_gamma:` block at lines 168-181; pyright
            # can't cross-link the two same-condition branches.
            prelkv_conv.T_left,       # pyright: ignore[reportPossiblyUnboundVariable]
            prelkv_conv.T_right,      # pyright: ignore[reportPossiblyUnboundVariable]
            prelkv_conv.T_total,      # pyright: ignore[reportPossiblyUnboundVariable]
            prelkv_conv.log_sqrt_term,  # pyright: ignore[reportPossiblyUnboundVariable]
            # Per-tree prelkv_sev fields.
            prelkv_sev.T_left,        # pyright: ignore[reportPossiblyUnboundVariable]
            prelkv_sev.T_right,       # pyright: ignore[reportPossiblyUnboundVariable]
            prelkv_sev.T_total,       # pyright: ignore[reportPossiblyUnboundVariable]
            prelkv_sev.log_sqrt_term, # pyright: ignore[reportPossiblyUnboundVariable]
            # Per-tree prelf factors (mean_factor, centered_leaves).
            prelf_alpha.mean_factor,    # pyright: ignore[reportPossiblyUnboundVariable]
            prelf_alpha.centered_leaves,  # pyright: ignore[reportPossiblyUnboundVariable]
            prelf_beta.mean_factor,     # pyright: ignore[reportPossiblyUnboundVariable]
            prelf_beta.centered_leaves,   # pyright: ignore[reportPossiblyUnboundVariable]
        )
    init_carry = (resid_conv, resid_sev, alpha_trees, beta_trees,
                  gamma_trees, leaf_indices_all, tau_hat)
    if retain_topology_history:
        (_, _, new_ats, new_bts, new_gts, new_lis, new_tau_hat), scan_outs = lax.scan(  # pyright: ignore[reportAssignmentType] — branch-conditional scan output shape
            sequential_body, init_carry, scan_inputs,
        )
        (accepted_all, hash_lo_per_tree, hash_hi_per_tree,
         move_type_per_tree, internal_node_count_per_tree) = scan_outs
    else:
        (_, _, new_ats, new_bts, new_gts, new_lis, new_tau_hat), accepted_all = lax.scan(
            sequential_body, init_carry, scan_inputs,
        )

    # === Stage 3: Parallel structural updates (vmap across trees) ===
    # jnp.newaxis is None; numpy stubs don't accept it as an indexing key but
    # JAX runtime handles it as the standard broadcast-axis idiom.
    new_vts = jnp.where(
        accepted_all[:, jnp.newaxis], prop_var_trees, var_trees,  # pyright: ignore[reportCallIssue, reportArgumentType]
    )
    new_sts = jnp.where(
        accepted_all[:, jnp.newaxis], prop_split_trees, split_trees,  # pyright: ignore[reportCallIssue, reportArgumentType]
    )

    if retain_topology_history:
        # hash_*_per_tree etc. are bound in the matching `if
        # retain_topology_history:` branch above; pyright can't cross-link.
        # Return-type ignore: accepted_all is unpacked from a wider tuple shape
        # in the if branch above (carrying topology history outputs).
        return (  # pyright: ignore[reportReturnType, reportPossiblyUnboundVariable]
            new_vts, new_sts, new_ats, new_bts, new_gts, new_lis, new_tau_hat, accepted_all,  # pyright: ignore[reportReturnType]
            hash_lo_per_tree, hash_hi_per_tree, move_type_per_tree, internal_node_count_per_tree,  # pyright: ignore[reportPossiblyUnboundVariable]
        )
    return new_vts, new_sts, new_ats, new_bts, new_gts, new_lis, new_tau_hat, accepted_all  # pyright: ignore[reportReturnType]
