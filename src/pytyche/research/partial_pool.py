"""Partial-pooling hurdle BCF — research prototype.

Tests whether adding a *severity-only* tree pool to the joint hurdle BCF
recovers severity HTE that the shared (conversion-dominated) partition
suppresses, without losing the borrowing-strength the shared pool provides.

Decomposition under test (treatment forest only; mu stays fully shared)::

    f_sev(x) = sum_{shared trees} beta   +   sum_{sev-only trees} beta

- The SHARED pool splits on the joint conversion+severity lml (today's model);
  its severity leaves fit severity HTE that aligns with conversion's partition.
- The SEV-ONLY pool splits on the severity lml alone, on the residual left
  *after* the shared pool backfits — so it carves severity-orthogonal structure
  the shared partition never split on.

This is a research-grade JAX build: single chain, GFR warm-start + MCMC, the
homoscedastic Normal-Normal severity model (``per_leaf_gamma=False`` analog).
It reuses the production per-channel primitives (``_precompute_lk_one_channel``,
``_precompute_leaf_one_channel``, ``_propose_single_tree_with_move``, the GFR
grow-from-root) — the sev-only sweeps are the severity halves of the production
kernels. It is NOT production-hardened (no multi-chain, no fingerprint
bit-identity, no full orchestration carry); ``n_sevonly=0`` reduces to the
production single-chain joint hurdle fit (Gate 1).

See the conversation design notes: the goal is the recovery measurement across
(orthogonal vs aligned drivers) x (low vs high conversion), scored on the
severity-channel CATE the sev-only pool is supposed to rescue.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax, random

from pytyche.bcf.hurdle.proposals import _propose_single_tree_with_move
from pytyche.bcf.kernels import _fused_scatter_add
from pytyche.bcf.lml import (
    _hurdle_count_trees,
    _hurdle_sufficient_stats,
    _log_marginal_leaves,
    _precompute_leaf_one_channel,
    _precompute_lk_one_channel,
)

_DEFAULT_MIN_SAMPLES_LEAF = jnp.int32(5)


def _sev_only_step_forest(
    key: jax.Array,
    var_trees: jax.Array,
    split_trees: jax.Array,
    beta_trees: jax.Array,
    leaf_indices_all: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    tau_0: jax.Array,
    tau_sev: jax.Array,
    p_nonterminal: jax.Array,
    n: int,
    min_samples_leaf: jax.Array = _DEFAULT_MIN_SAMPLES_LEAF,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One backfitting sweep for a SEVERITY-ONLY tree pool.

    The severity half of ``_hurdle_step_forest``'s ``per_leaf_gamma=False``
    (Normal-Normal) path: same channel-agnostic grow/prune proposals, but the
    split acceptance and leaf sampling use the severity channel only, and only
    ``resid_sev`` is backfit. Each tree carries a single ``beta`` leaf value
    (conversion ``alpha`` is absent — these trees do not touch ``f_conv``).

    Severity error variance is homoscedastic ``sigma2_sev = 1 / tau_0`` (NN).
    Severity sufficient statistics are accumulated over converters only
    (``conv_mask``), basis-weighted for the treatment forest.

    Returns updated ``(var_trees, split_trees, beta_trees, leaf_indices_all,
    accepted)``.
    """
    num_trees = var_trees.shape[0]
    tree_size = beta_trees.shape[1]
    k_propose, k_noise = random.split(key)

    # === Stage 1: channel-agnostic grow/prune proposals (vmap over trees) ===
    propose_keys = random.split(k_propose, num_trees)
    (prop_var_trees, prop_split_trees, prop_leaf_indices,
     log_ratios, allowed_all, log_u_all, moves) = jax.vmap(
        _propose_single_tree_with_move,
        in_axes=(0, 0, 0, None, None, None, None),
    )(propose_keys, var_trees, split_trees, X_binned, max_split,
      p_nonterminal, min_samples_leaf)

    # Deeper leaf indices: post-grow for grow moves, current for prune moves.
    leaf_indices_deep = jnp.where(
        moves.grow[:, None], prop_leaf_indices, leaf_indices_all,
    )

    noise_beta = random.normal(k_noise, (num_trees, tree_size))

    # === Stage 1b: severity-only structure factors (hoisted out of the scan) ===
    basis_sq = (basis * basis)[0]  # uniform 0.25 (tau) or 1.0 (mu)
    sigma2_sev = jnp.float32(1.0) / jnp.maximum(tau_0, 1e-10)

    # Converter counts per leaf, keyed off the deeper structure.
    def _count_sev(li):
        _, count_sev = _hurdle_count_trees(li, conv_mask, tree_size)
        return count_sev
    count_trees_sev = jax.vmap(_count_sev)(leaf_indices_deep)

    def _merge_at_node(ct, ml, mr, mn):
        return ct.at[mn].set(ct[ml] + ct[mr])
    count_sev_merged = jax.vmap(_merge_at_node)(
        count_trees_sev, moves.left, moves.right, moves.node,
    )

    count_left_sev = jnp.take_along_axis(
        count_trees_sev, moves.left[:, None], axis=1,
    ).squeeze(1)
    count_right_sev = jnp.take_along_axis(
        count_trees_sev, moves.right[:, None], axis=1,
    ).squeeze(1)
    prelkv_sev = _precompute_lk_one_channel(
        count_left_sev, count_right_sev, sigma2_sev, tau_sev, basis_sq,
    )
    prelf_beta = _precompute_leaf_one_channel(
        count_sev_merged, sigma2_sev, tau_sev, basis_sq, noise_beta,
    )

    # exp_factor is a scalar (shared across trees); recompute inline like the
    # production sequential body rather than threading it through the scan.
    exp_factor_sev = tau_sev / (2.0 * sigma2_sev)
    h_sev_full = basis * conv_mask.astype(jnp.float32)

    # === Stage 2: accept + leaf sample + backfit (scan over trees) ===
    def body(carry, per_tree):
        r_sev, b_trees, li_all = carry
        (tree_idx, prop_li, li_deep_t,
         move_grow, move_node, move_left, move_right,
         log_ratio_struct, allow, lu,
         T_left, T_right, T_total, log_sqrt,
         pf_mf, pf_cl) = per_tree

        old_beta = b_trees[tree_idx]
        old_li = li_all[tree_idx]

        # Add back this tree's old contribution (uses CURRENT structure).
        r_sev = r_sev + old_beta[old_li] * basis

        # One residual-only scatter into the deeper structure's leaves.
        sum_hr_s = _fused_scatter_add(
            li_deep_t, (h_sev_full * r_sev)[None, :], tree_size,
        )[0]

        # Merge sum_hr at move.node = left + right (matches Stage 1b counts).
        L, R, N = move_left, move_right, move_node
        s_L = sum_hr_s[L]
        s_R = sum_hr_s[R]
        s_T = s_L + s_R
        sum_hr_s = sum_hr_s.at[N].set(s_T)

        # O(1) GROW-direction log-lml ratio; PRUNE negates.
        log_lk_grow = log_sqrt + exp_factor_sev * (
            s_L * s_L / T_left + s_R * s_R / T_right - s_T * s_T / T_total
        )
        log_lk_ratio = jnp.where(move_grow, log_lk_grow, -log_lk_grow)

        accepted = allow & (lu < log_ratio_struct + log_lk_ratio)
        final_li = jnp.where(accepted, prop_li, old_li)

        new_beta = pf_mf * sum_hr_s + pf_cl

        # Subtract new contribution (uses FINAL structure).
        r_sev = r_sev - new_beta[final_li] * basis

        b_trees = b_trees.at[tree_idx].set(new_beta)
        li_all = li_all.at[tree_idx].set(final_li)
        return (r_sev, b_trees, li_all), accepted

    tree_indices = jnp.arange(num_trees)
    scan_inputs = (
        tree_indices, prop_leaf_indices, leaf_indices_deep,
        moves.grow, moves.node, moves.left, moves.right,
        log_ratios, allowed_all, log_u_all,
        prelkv_sev.T_left, prelkv_sev.T_right, prelkv_sev.T_total,
        prelkv_sev.log_sqrt_term,
        prelf_beta.mean_factor, prelf_beta.centered_leaves,
    )
    init_carry = (resid_sev, beta_trees, leaf_indices_all)
    (_, new_bts, new_lis), accepted_all = lax.scan(
        body, init_carry, scan_inputs,
    )

    # === Stage 3: structural updates (vmap over trees) ===
    new_vts = jnp.where(accepted_all[:, None], prop_var_trees, var_trees)
    new_sts = jnp.where(accepted_all[:, None], prop_split_trees, split_trees)

    return new_vts, new_sts, new_bts, new_lis, accepted_all


# ---------------------------------------------------------------------------
# Sev-only GFR warm-start (severity-half of pytyche.bcf.gfr)
# ---------------------------------------------------------------------------
# Severity-only strip of the production XBART/He-Hahn grow-from-root. Only the
# severity scatter quantities (hr_s, h2_s, r2_s, cnt_s) and the severity
# marginal are used; validity / node counts key off CONVERTER counts (a leaf
# with too few converters carries no severity signal). Backfits resid_sev only.


def _sev_gfr_level_split_logps(
    node_assignments, level_start, num_nodes,
    X_binned, resid_sev, conv_mask, basis,
    sigma2_sev, tau_sev, max_split, depth, alpha, beta, max_cuts,
):
    """Split log-probs for all nodes at one depth — severity channel only."""
    p = X_binned.shape[0]
    level_end = level_start + num_nodes

    in_level = (node_assignments >= level_start) & (node_assignments < level_end)
    conv_in_level = in_level & conv_mask
    conv_in_level_f = conv_in_level.astype(jnp.float32)

    local_node = node_assignments - level_start
    h_conv = basis * conv_in_level_f  # basis on converters in this level

    p_split = alpha / (1.0 + depth) ** beta
    log_split_prior = jnp.log(p_split)
    log_no_split = jnp.log(1.0 - p_split)

    compound_size = num_nodes * max_cuts

    def eval_feature(f):
        x_f = X_binned[f]
        cidx = jnp.clip(local_node, 0) * max_cuts + x_f
        stack = jnp.stack([
            h_conv * resid_sev,                  # hr_s
            h_conv * basis * conv_in_level_f,    # h2_s = basis^2 * conv_in_level
            (resid_sev * conv_in_level_f) * resid_sev,  # r2_s
            conv_in_level_f,                     # cnt_s
        ])  # (4, n)
        fused = _fused_scatter_add(cidx, stack, compound_size)  # (4, compound)
        hr, h2, r2, cnt = fused[0], fused[1], fused[2], fused[3]

        hr = jnp.cumsum(hr.reshape(num_nodes, max_cuts), axis=1)
        h2 = jnp.cumsum(h2.reshape(num_nodes, max_cuts), axis=1)
        r2 = jnp.cumsum(r2.reshape(num_nodes, max_cuts), axis=1)
        cnt = jnp.cumsum(cnt.reshape(num_nodes, max_cuts), axis=1)

        tot_hr, tot_h2 = hr[:, -1:], h2[:, -1:]
        tot_r2, tot_cnt = r2[:, -1:], cnt[:, -1:]
        r_hr, r_h2 = tot_hr - hr, tot_h2 - h2
        r_r2, r_cnt = tot_r2 - r2, tot_cnt - cnt

        left_lml = _log_marginal_leaves(hr, h2, r2, cnt, sigma2_sev, tau_sev)
        right_lml = _log_marginal_leaves(r_hr, r_h2, r_r2, r_cnt, sigma2_sev, tau_sev)
        split_lml = left_lml + right_lml

        cut_idx = jnp.arange(max_cuts)[jnp.newaxis, :]
        valid = (cnt >= 5) & (r_cnt >= 5) & (cut_idx < max_split[f])
        return jnp.where(valid, split_lml + log_split_prior, -jnp.inf)

    per_feature = jax.vmap(eval_feature)(jnp.arange(p))
    split_logps = jnp.transpose(per_feature, (1, 0, 2)).reshape(num_nodes, p * max_cuts)

    # No-split per node (converter totals)
    ln = jnp.clip(local_node, 0)
    ns_stack = jnp.stack([
        h_conv * resid_sev,
        h_conv * basis * conv_in_level_f,
        (resid_sev * conv_in_level_f) * resid_sev,
        conv_in_level_f,
    ])
    ns = _fused_scatter_add(ln, ns_stack, num_nodes)
    no_split_lml = _log_marginal_leaves(ns[0], ns[1], ns[2], ns[3], sigma2_sev, tau_sev)

    num_valid = jnp.sum(split_logps > -jnp.inf, axis=1)
    cutpoint_adj = jnp.log(jnp.maximum(num_valid, 1).astype(jnp.float32))
    no_split_logps = no_split_lml + log_no_split + cutpoint_adj
    return split_logps, no_split_logps, ns[3]  # node_counts = converter counts


def _sev_gfr_grow_tree(
    key, X_binned, resid_sev, conv_mask, basis, max_split,
    sigma2_sev, tau_sev, alpha, beta, max_depth, half_size, max_cuts,
):
    """Grow one severity-only tree from root (level-by-level BFS)."""
    n = X_binned.shape[1]
    var_tree = jnp.zeros(half_size, dtype=jnp.uint8)
    split_tree = jnp.zeros(half_size, dtype=jnp.uint8)
    node_assignments = jnp.ones(n, dtype=jnp.int32)

    for depth in range(max_depth - 1):
        key, k_depth = random.split(key)
        level_start = 2 ** depth
        num_nodes = 2 ** depth
        level_end = level_start + num_nodes
        if level_start >= half_size:
            break
        if level_start * 2 + 1 >= 2 * half_size:
            break

        split_logps, no_split_logps, node_counts = _sev_gfr_level_split_logps(
            node_assignments, level_start, num_nodes,
            X_binned, resid_sev, conv_mask, basis,
            sigma2_sev, tau_sev, max_split, depth, alpha, beta, max_cuts,
        )
        all_logps = jnp.concatenate([split_logps, no_split_logps[:, None]], axis=1)
        gumbel = -jnp.log(-jnp.log(
            random.uniform(k_depth, all_logps.shape, minval=1e-10, maxval=1.0 - 1e-7),
        ))
        chosen = jnp.argmax(all_logps + gumbel, axis=1)

        is_no_split = (chosen == p_max_cuts(X_binned, max_cuts)) | (node_counts < 2)
        chosen_feature = (chosen // max_cuts).astype(jnp.int32)
        chosen_cut = chosen % max_cuts
        chosen_split_val = (chosen_cut + 1).astype(jnp.int32)

        node_indices = jnp.arange(num_nodes) + level_start
        valid_node = node_indices < half_size
        split_mask = ~is_no_split & valid_node

        var_tree = var_tree.at[node_indices].set(
            jnp.where(split_mask, chosen_feature.astype(jnp.uint8), var_tree[node_indices]))
        split_tree = split_tree.at[node_indices].set(
            jnp.where(split_mask, chosen_split_val.astype(jnp.uint8), split_tree[node_indices]))

        obs_local = node_assignments - level_start
        in_level = (node_assignments >= level_start) & (node_assignments < level_end)
        obs_local_safe = jnp.clip(obs_local, 0, num_nodes - 1)
        obs_splits = split_mask[obs_local_safe]
        obs_feat = chosen_feature[obs_local_safe]
        obs_split_val = chosen_split_val[obs_local_safe]
        obs_x = X_binned[obs_feat, jnp.arange(n)]
        goes_right = obs_x >= obs_split_val
        node_assignments = jnp.where(
            in_level & obs_splits,
            node_assignments * 2 + goes_right.astype(jnp.int32),
            node_assignments)

    li_dtype = jnp.uint8 if half_size * 2 <= 256 else jnp.uint16
    return var_tree, split_tree, node_assignments.astype(li_dtype)


def p_max_cuts(X_binned, max_cuts):
    """The 'no-split' column index in the concatenated logp array."""
    return X_binned.shape[0] * max_cuts


def _sev_gfr_sample_leaves(
    key, leaf_indices, resid_sev, conv_mask, basis,
    sigma2_sev, tau_sev, tree_size, n,
):
    """Sample severity leaf values (beta) given fixed tree structure."""
    sum_hr_s, sum_h2_s, _, count_s = _hurdle_sufficient_stats(
        leaf_indices, resid_sev, conv_mask, basis, tree_size,
    )
    prec_b = sum_h2_s / sigma2_sev + 1.0 / tau_sev
    mean_b = (sum_hr_s / sigma2_sev) / prec_b
    std_b = jnp.sqrt(1.0 / prec_b)
    beta_leaves = mean_b + std_b * random.normal(key, (tree_size,))
    return jnp.where(count_s > 0, beta_leaves, 0.0)


def _sev_gfr_sweep_forest(
    key, var_trees, split_trees, beta_trees, leaf_indices_all,
    X_binned, max_split, resid_sev, conv_mask, basis,
    sigma2_sev, tau_sev, alpha, beta, max_depth, n, max_cuts,
):
    """One severity-only GFR backfitting sweep over all trees in the pool."""
    num_trees = var_trees.shape[0]
    tree_size = beta_trees.shape[1]
    half_size = split_trees.shape[1]
    keys = random.split(key, num_trees)

    def body(carry, per_tree):
        r_sev, b_trees, li_all, vt_all, st_all = carry
        tree_idx, tree_key = per_tree
        old_beta = b_trees[tree_idx]
        old_li = li_all[tree_idx]
        r_sev = r_sev + old_beta[old_li] * basis

        k_grow, k_leaves = random.split(tree_key)
        new_vt, new_st, new_li = _sev_gfr_grow_tree(
            k_grow, X_binned, r_sev, conv_mask, basis, max_split,
            sigma2_sev, tau_sev, alpha, beta, max_depth, half_size, max_cuts)
        new_beta = _sev_gfr_sample_leaves(
            k_leaves, new_li, r_sev, conv_mask, basis,
            sigma2_sev, tau_sev, tree_size, n)
        r_sev = r_sev - new_beta[new_li] * basis

        b_trees = b_trees.at[tree_idx].set(new_beta)
        li_all = li_all.at[tree_idx].set(new_li)
        vt_all = vt_all.at[tree_idx].set(new_vt)
        st_all = st_all.at[tree_idx].set(new_st)
        return (r_sev, b_trees, li_all, vt_all, st_all), None

    init = (resid_sev, beta_trees, leaf_indices_all, var_trees, split_trees)
    (r_sev_out, new_bts, new_lis, new_vts, new_sts), _ = lax.scan(
        body, init, (jnp.arange(num_trees), keys))
    return new_vts, new_sts, new_bts, new_lis, r_sev_out


# ---------------------------------------------------------------------------
# Standalone single-chain partial-pool runner
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402

from bartz.jaxext import truncated_normal_onesided  # noqa: E402

from pytyche.bcf.config import _leaf_index_dtype  # noqa: E402
from pytyche.bcf.gfr import _gfr_sweep_forest  # noqa: E402
from pytyche.bcf.hurdle.proposals import _init_hurdle_forest  # noqa: E402
from pytyche.bcf.hurdle.step import _hurdle_step_forest  # noqa: E402
from pytyche.bcf.kernels import _hurdle_evaluate_dual_forest  # noqa: E402
from pytyche.bcf.preprocess import _compute_basis, _preprocess_covariates  # noqa: E402

# Module-level JITs: compile once per (static args, input shape) and reuse
# across fits and chains (avoids recompiling the slow 250k constant-fold on
# every fit_partial_pool_hurdle call).
step_jit = jax.jit(
    _hurdle_step_forest,
    static_argnames=("n", "freeze_gamma", "sev_weight",
                     "per_leaf_gamma", "retain_topology_history"),
)
sev_step_jit = jax.jit(_sev_only_step_forest, static_argnums=(13,))
gfr_jit = jax.jit(_gfr_sweep_forest, static_argnums=(17, 18, 19))
sev_gfr_jit = jax.jit(_sev_gfr_sweep_forest, static_argnums=(14, 15, 16))


def _eval_beta(li, beta_trees):
    """Sum over trees of beta_trees[t][li[t]] (severity-only forest eval)."""
    return _hurdle_evaluate_dual_forest(li, beta_trees, beta_trees)[1]


def _init_forest_arrays(X_binned, max_split, z_init, n, num_trees, alpha, beta,
                        max_depth, li_dtype):
    st = _init_hurdle_forest(
        jnp.array(X_binned), jnp.array(max_split), z_init, n,
        num_trees, alpha, beta, float(max(num_trees, 1)), max_depth,
    )
    return (st.forest.var_tree, st.forest.split_tree,
            jnp.zeros_like(st.forest.leaf_tree),  # alpha
            jnp.zeros_like(st.forest.leaf_tree),  # beta
            st.forest.leaf_indices.astype(li_dtype),
            st.forest.p_nonterminal)


def fit_partial_pool_hurdle(
    X, Z, Y_rev, *,
    n_trees_mu=50, n_trees_tau_shared=25, n_trees_tau_sevonly=0,
    num_gfr=5, num_burnin=50, num_mcmc=100,
    max_depth=5, num_cuts=100,
    alpha_mu=0.95, beta_mu=2.0, alpha_tau=0.75, beta_tau=3.0,
    min_samples_leaf=5, seed=0,
):
    """Single-chain partial-pool joint hurdle BCF (research prototype).

    mu forest: fully shared (joint conversion+severity). tau forest: a shared
    pool (joint) + a severity-only pool of ``n_trees_tau_sevonly`` trees.
    Variance budget: tau severity prior variance = 1/(n_shared + n_sevonly) on
    BOTH the shared pool's severity leaves and the sev-only pool, so total
    f_sev prior variance is invariant to the pool split; n_sevonly=0 recovers
    the production single-chain joint hurdle model.

    Returns a dict with per-visitor severity log-CATE, conversion CATE, RPV
    CATE (posterior means) and the per-draw severity-CATE samples.
    """
    n = X.shape[0]
    basis = jnp.asarray(_compute_basis(Z), jnp.float32)   # {-0.5, +0.5}
    b0, b1 = -0.5, 0.5
    converter_mask = Y_rev > 0
    Y_log = np.zeros(n, np.float32)
    Y_log[converter_mask] = np.log(np.clip(Y_rev[converter_mask], 1e-10, None)).astype(np.float32)
    y_log = jnp.asarray(Y_log)
    conv_mask = jnp.asarray(converter_mask, bool)
    X_binned, max_split, _splits = _preprocess_covariates(X, num_cuts)
    X_binned = jnp.asarray(X_binned); max_split = jnp.asarray(max_split)
    z_init = np.where(converter_mask, 0.5, -0.5).astype(np.float32)
    z = jnp.asarray(z_init)
    max_cuts = int(np.asarray(max_split).max()) + 1
    li_dtype = _leaf_index_dtype(max_depth)
    mu_basis = jnp.ones(n, jnp.float32)
    ns = max(n_trees_tau_sevonly, 0)

    # --- variance budget ---
    tau_conv_mu = jnp.float32(1.0 / n_trees_mu)
    tau_sev_mu = jnp.float32(1.0 / n_trees_mu)
    tau_conv_sh = jnp.float32(1.0 / n_trees_tau_shared)
    tau_sev_tau = jnp.float32(1.0 / (n_trees_tau_shared + ns))  # shared + sevonly

    # --- init forests ---
    (mu_vt, mu_st, mu_at, mu_bt, mu_li, mu_pnt) = _init_forest_arrays(
        X_binned, max_split, z_init, n, n_trees_mu, alpha_mu, beta_mu, max_depth, li_dtype)
    (ts_vt, ts_st, ts_at, ts_bt, ts_li, tau_pnt) = _init_forest_arrays(
        X_binned, max_split, z_init, n, n_trees_tau_shared, alpha_tau, beta_tau, max_depth, li_dtype)
    mu_gt = jnp.ones_like(mu_bt); ts_gt = jnp.ones_like(ts_bt)
    if ns > 0:
        (so_vt, so_st, _so_a, so_bt, so_li, _so_p) = _init_forest_arrays(
            X_binned, max_split, z_init, n, ns, alpha_tau, beta_tau, max_depth, li_dtype)
    tau_hat = jnp.ones(n, jnp.float32)
    tau_0 = jnp.float32(1.0)
    half = mu_st.shape[1]

    # NG kwargs (unused on the NN path but required positionally).
    ng = dict(a_gamma=jnp.float32(1.0), b_gamma=jnp.float32(1.0),
              a_tau=jnp.float32(1.0), b_tau=jnp.float32(1.0), kappa=jnp.float32(1.0))
    msl = jnp.int32(min_samples_leaf)

    key = random.key(seed)

    def mu_tau_sev_preds():
        mc, msv = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)
        tc, tsv = _hurdle_evaluate_dual_forest(ts_li, ts_at, ts_bt)
        sov = _eval_beta(so_li, so_bt) if ns > 0 else jnp.zeros(n, jnp.float32)
        return mc, msv, tc, tsv, sov

    # ---------------- GFR warm-start ----------------
    for _g in range(num_gfr):
        key, k_mu, k_ts, k_so, k_sig, k_z = random.split(key, 6)
        sigma2_sev = 1.0 / jnp.maximum(tau_0, 1e-10)
        mc, msv, tc, tsv, sov = mu_tau_sev_preds()
        # mu
        r_c = z - tc * basis - mc
        r_s = y_log - (tsv + sov) * basis - msv
        mu_vt, mu_st, mu_at, mu_bt, mu_li, _, _ = gfr_jit(
            k_mu, mu_vt, mu_st, mu_at, mu_bt, mu_li, X_binned, max_split,
            r_c, r_s, conv_mask, mu_basis, sigma2_sev, tau_conv_mu, tau_sev_mu,
            alpha_mu, beta_mu, max_depth, n, max_cuts)
        mc, msv = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)
        # tau-shared
        r_c = z - mc - tc * basis
        r_s = y_log - msv - (tsv + sov) * basis
        ts_vt, ts_st, ts_at, ts_bt, ts_li, _, _ = gfr_jit(
            k_ts, ts_vt, ts_st, ts_at, ts_bt, ts_li, X_binned, max_split,
            r_c, r_s, conv_mask, basis, sigma2_sev, tau_conv_sh, tau_sev_tau,
            alpha_tau, beta_tau, max_depth, n, max_cuts)
        tc, tsv = _hurdle_evaluate_dual_forest(ts_li, ts_at, ts_bt)
        # tau-sevonly
        if ns > 0:
            r_s = y_log - msv - tsv * basis - sov * basis
            so_vt, so_st, so_bt, so_li, _ = sev_gfr_jit(
                k_so, so_vt, so_st, so_bt, so_li, X_binned, max_split,
                r_s, conv_mask, basis, sigma2_sev, tau_sev_tau,
                alpha_tau, beta_tau, max_depth, n, max_cuts)
            sov = _eval_beta(so_li, so_bt)
        # tau_0 + z
        sev_comb = y_log - msv - (tsv + sov) * basis
        sse = jnp.sum(jnp.where(conv_mask, sev_comb ** 2, 0.0))
        nconv = jnp.sum(conv_mask.astype(jnp.float32))
        tau_0 = random.gamma(k_sig, 3.0 + nconv / 2.0) / jnp.maximum(1.0 + sse / 2.0, 1e-10)
        comb_c = mc + tc * basis
        z = comb_c + truncated_normal_onesided(k_z, (), ~conv_mask, -comb_c)

    # ---------------- MCMC ----------------
    sev_cate_draws = []
    conv_cate_draws = []
    rpv_draws = []
    total = num_burnin + num_mcmc
    for it in range(total):
        key, k_mu, k_ts, k_so, k_sig, k_z = random.split(key, 6)
        mc, msv, tc, tsv, sov = mu_tau_sev_preds()
        # mu sweep
        r_c = z - tc * basis - mc
        r_s = y_log - (tsv + sov) * basis - msv
        mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li, tau_hat, _ = step_jit(
            k_mu, mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li, X_binned, max_split,
            r_c, r_s, conv_mask, mu_basis, tau_hat, tau_0, tau_conv_mu, tau_sev_mu,
            **ng, p_nonterminal=mu_pnt, n=n, min_samples_leaf=msl,
            freeze_gamma=False, sev_weight=1.0, per_leaf_gamma=False)
        mc, msv = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)
        # tau-shared sweep
        r_c = z - mc - tc * basis
        r_s = y_log - msv - (tsv + sov) * basis
        ts_vt, ts_st, ts_at, ts_bt, ts_gt, ts_li, tau_hat, _ = step_jit(
            k_ts, ts_vt, ts_st, ts_at, ts_bt, ts_gt, ts_li, X_binned, max_split,
            r_c, r_s, conv_mask, basis, tau_hat, tau_0, tau_conv_sh, tau_sev_tau,
            **ng, p_nonterminal=tau_pnt, n=n, min_samples_leaf=msl,
            freeze_gamma=False, sev_weight=1.0, per_leaf_gamma=False)
        tc, tsv = _hurdle_evaluate_dual_forest(ts_li, ts_at, ts_bt)
        # tau-sevonly sweep
        if ns > 0:
            r_s = y_log - msv - tsv * basis - sov * basis
            so_vt, so_st, so_bt, so_li, _ = sev_step_jit(
                k_so, so_vt, so_st, so_bt, so_li, X_binned, max_split,
                r_s, conv_mask, basis, tau_0, tau_sev_tau, tau_pnt, n, msl)
            sov = _eval_beta(so_li, so_bt)
        # tau_0
        sev_comb = y_log - msv - (tsv + sov) * basis
        sse = jnp.sum(jnp.where(conv_mask, sev_comb ** 2, 0.0))
        nconv = jnp.sum(conv_mask.astype(jnp.float32))
        tau_0 = random.gamma(k_sig, 3.0 + nconv / 2.0) / jnp.maximum(1.0 + sse / 2.0, 1e-10)
        # z
        comb_c = mc + tc * basis
        z = comb_c + truncated_normal_onesided(k_z, (), ~conv_mask, -comb_c)

        if it >= num_burnin:
            # severity log-CATE per visitor = (b1-b0) * tau_sev_total = tau_sev_total
            tau_sev_total = tsv + sov
            sev_cate_draws.append(np.asarray(tau_sev_total))
            # conversion CATE on prob scale (mu_conv + tau_conv at b1 vs b0)
            p1 = jax.scipy.stats.norm.cdf(mc + b1 * tc)
            p0 = jax.scipy.stats.norm.cdf(mc + b0 * tc)
            conv_cate_draws.append(np.asarray(p1 - p0))
            s2 = 1.0 / jnp.maximum(tau_0, 1e-10)
            m1 = jnp.exp(msv + b1 * tau_sev_total + 0.5 * s2)
            m0 = jnp.exp(msv + b0 * tau_sev_total + 0.5 * s2)
            rpv_draws.append(np.asarray(p1 * m1 - p0 * m0))

    sev = np.stack(sev_cate_draws)   # (num_mcmc, n)
    conv = np.stack(conv_cate_draws)
    rpv = np.stack(rpv_draws)
    return {
        "sev_log_cate": sev.mean(0),
        "sev_log_cate_draws": sev,
        "conv_cate": conv.mean(0),
        "rpv_cate": rpv.mean(0),
        "n_sevonly": ns,
    }
