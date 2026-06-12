"""GPU GFR warm-start (Greedy/Grow-From-Root Forest Refinement) for the GPU BCF.

GFR grows entire trees top-down in one pass per tree per sweep, sampling
splits proportional to marginal likelihood (He & Hahn 2021, XBART). This
gives much better initial tree structures than cold-start from stumps and
is JAX-jit'd for GPU execution.

Architecture
------------
``_gfr_grow_tree()``   — grow one tree from root (level-by-level BFS)
``_gfr_sweep_forest()`` — one backfitting pass over all trees in a forest
``_gfr_warmstart()``    — multiple GFR sweeps, vmapped over chains

Import graph
------------
``gpu_bcf_gfr`` imports the GPU primitives ``_fused_scatter_add`` and
``_hurdle_evaluate_dual_forest`` from ``pytyche.v2.gpu_bcf_kernels``, and the
log-marginal helper ``_log_marginal_leaves`` plus per-leaf sufficient
statistics ``_hurdle_sufficient_stats`` from ``pytyche.v2.gpu_bcf_lml``. The
orchestrator imports FROM here (specifically ``_gfr_warmstart``); nothing in
this module imports back from the orchestrator.
"""

from __future__ import annotations

import time
from typing import Any

import jax
import jax.numpy as jnp
from bartz.jaxext import truncated_normal_onesided
from jax import lax, random
from tqdm.auto import tqdm

from pytyche.bcf.kernels import (
    _contract_tau_basis,
    _fused_scatter_add,
    _hurdle_evaluate_dual_forest,
)
from pytyche.bcf.lml import (
    _hurdle_resid_sums_mv,
    _hurdle_sufficient_stats,
    _log_marginal_leaves,
    _log_marginal_leaves_mv,
    _mv_leaf_draw,
)

# ---------------------------------------------------------------------------
# GFR (Grow-From-Root) warm-start
# ---------------------------------------------------------------------------
#
# GFR grows entire trees top-down in one pass per tree per sweep, sampling
# splits proportional to marginal likelihood (He & Hahn 2021, XBART). This
# gives much better initial tree structures than cold-start from stumps.
#
# Architecture:
#   _gfr_grow_tree()   — grow one tree from root (level-by-level BFS)
#   _gfr_sweep()       — one backfitting pass over all trees in both forests
#   _gfr_warmstart()   — multiple GFR sweeps, vmapped over chains
# ---------------------------------------------------------------------------


def _gfr_level_split_logps(
    node_assignments: jax.Array,
    level_start: int,
    num_nodes: int,
    X_binned: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    max_split: jax.Array,
    depth: int,
    alpha: float,
    beta: float,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute split log-probabilities for ALL nodes at a depth level at once.

    Uses compound-index scatter-add to evaluate all (node, feature, cutpoint)
    combinations in a single pass over the data per feature, instead of one
    pass per node. This is the key vectorization for GPU performance.

    The compound index trick:
        cidx = local_node * max_cuts + X_binned[f]
    maps each observation to a unique slot in a (num_nodes * max_cuts,) array.
    After scatter-add and reshape to (num_nodes, max_cuts), cumsum along axis=1
    gives left-child stats for every cutpoint of every node simultaneously.

    Parameters
    ----------
    node_assignments : (n,) which tree node each observation currently sits in
    level_start : first node index at this depth (2^depth)
    num_nodes : number of nodes at this depth (2^depth)
    X_binned : (p, n) binned covariates
    resid_conv, resid_sev : (n,) current residuals
    conv_mask : (n,) bool — converter mask
    basis : (n,) basis weights
    sigma2_sev, tau_conv, tau_sev : scalars
    max_split : (p,) max bin index per feature
    depth : current depth (for tree prior)
    alpha, beta : tree prior hyperparameters
    max_cuts : max cutpoint bins

    Returns
    -------
    (split_logps, no_split_logps, node_counts)
    split_logps : (num_nodes, p * max_cuts) log-probs per (node, feature*cut)
    no_split_logps : (num_nodes,) log-prob of not splitting per node
    node_counts : (num_nodes,) count of observations per node
    """
    p = X_binned.shape[0]
    level_end = level_start + num_nodes

    # Mask: which observations are at this depth level
    in_level = (node_assignments >= level_start) & (node_assignments < level_end)
    in_level_f = in_level.astype(jnp.float32)
    conv_in_level = in_level & conv_mask
    conv_in_level_f = conv_in_level.astype(jnp.float32)

    # Local node index (0..num_nodes-1) for each observation
    local_node = node_assignments - level_start  # may be negative for out-of-level obs

    # Weighted quantities for scatter (out-of-level obs get zero weight)
    h = basis * in_level_f
    h_conv = basis * conv_in_level_f
    r_conv_masked = resid_conv * in_level_f
    r_sev_masked = resid_sev * conv_in_level_f

    # Tree prior
    p_split = alpha / (1.0 + depth) ** beta
    log_split_prior = jnp.log(p_split)
    log_no_split = jnp.log(1.0 - p_split)

    compound_size = num_nodes * max_cuts

    def eval_feature(f):
        """Evaluate all cutpoints for feature f across all nodes at this level."""
        x_f = X_binned[f]  # (n,) bin indices

        # Compound index: local_node * max_cuts + bin_index
        # Clip local_node to avoid negative OOB (out-of-level obs have zero weight)
        cidx = jnp.clip(local_node, 0) * max_cuts + x_f

        # Fused scatter-add: 8 quantities in one operation
        stack = jnp.stack([
            h * resid_conv,                  # hr_c
            h * basis * in_level_f,          # h2_c
            r_conv_masked * resid_conv,      # r2_c
            in_level_f,                      # cnt_c
            h_conv * resid_sev,              # hr_s
            h_conv * basis * conv_in_level_f,  # h2_s
            r_sev_masked * resid_sev,        # r2_s
            conv_in_level_f,                 # cnt_s
        ])  # (8, n)
        fused = _fused_scatter_add(cidx, stack, compound_size)  # (8, compound_size)
        hr_c, h2_c, r2_c, cnt_c = fused[0], fused[1], fused[2], fused[3]
        hr_s, h2_s, r2_s, cnt_s = fused[4], fused[5], fused[6], fused[7]

        # Reshape to (num_nodes, max_cuts) and cumsum along cuts axis
        hr_c = jnp.cumsum(hr_c.reshape(num_nodes, max_cuts), axis=1)
        h2_c = jnp.cumsum(h2_c.reshape(num_nodes, max_cuts), axis=1)
        r2_c = jnp.cumsum(r2_c.reshape(num_nodes, max_cuts), axis=1)
        cnt_c = jnp.cumsum(cnt_c.reshape(num_nodes, max_cuts), axis=1)

        hr_s = jnp.cumsum(hr_s.reshape(num_nodes, max_cuts), axis=1)
        h2_s = jnp.cumsum(h2_s.reshape(num_nodes, max_cuts), axis=1)
        r2_s = jnp.cumsum(r2_s.reshape(num_nodes, max_cuts), axis=1)
        cnt_s = jnp.cumsum(cnt_s.reshape(num_nodes, max_cuts), axis=1)

        # Node totals = last column of cumsum (all bins accumulated)
        tot_hr_c = hr_c[:, -1:]  # (num_nodes, 1) for broadcast
        tot_h2_c = h2_c[:, -1:]
        tot_r2_c = r2_c[:, -1:]
        tot_cnt_c = cnt_c[:, -1:]
        tot_hr_s = hr_s[:, -1:]
        tot_h2_s = h2_s[:, -1:]
        tot_r2_s = r2_s[:, -1:]
        tot_cnt_s = cnt_s[:, -1:]

        # Right child = total - left
        right_hr_c = tot_hr_c - hr_c
        right_h2_c = tot_h2_c - h2_c
        right_r2_c = tot_r2_c - r2_c
        right_cnt_c = tot_cnt_c - cnt_c
        right_hr_s = tot_hr_s - hr_s
        right_h2_s = tot_h2_s - h2_s
        right_r2_s = tot_r2_s - r2_s
        right_cnt_s = tot_cnt_s - cnt_s

        # Log-marginal likelihoods — all shapes (num_nodes, max_cuts)
        left_lml = (
            _log_marginal_leaves(hr_c, h2_c, r2_c, cnt_c, jnp.float32(1.0), tau_conv)
            + _log_marginal_leaves(hr_s, h2_s, r2_s, cnt_s, sigma2_sev, tau_sev)
        )
        right_lml = (
            _log_marginal_leaves(right_hr_c, right_h2_c, right_r2_c, right_cnt_c,
                                 jnp.float32(1.0), tau_conv)
            + _log_marginal_leaves(right_hr_s, right_h2_s, right_r2_s, right_cnt_s,
                                   sigma2_sev, tau_sev)
        )
        split_lml = left_lml + right_lml  # (num_nodes, max_cuts)

        # Validity mask: min 5 obs per child, cutpoint < max_split[f]
        cut_indices = jnp.arange(max_cuts)[jnp.newaxis, :]  # (1, max_cuts)
        valid = (cnt_c >= 5) & (right_cnt_c >= 5) & (cut_indices < max_split[f])

        return jnp.where(valid, split_lml + log_split_prior, -jnp.inf)

    # Vectorize over features: result is (p, num_nodes, max_cuts)
    per_feature = jax.vmap(eval_feature)(jnp.arange(p))

    # Reshape to (num_nodes, p * max_cuts) — matches the Gumbel-max indexing
    split_logps = jnp.transpose(per_feature, (1, 0, 2)).reshape(num_nodes, p * max_cuts)

    # --- No-split log-probs per node ---
    # Node totals via fused scatter-add
    # Clip local_node to avoid negative OOB (out-of-level obs have zero weight)
    ln = jnp.clip(local_node, 0)
    ns_stack = jnp.stack([
        h * resid_conv,
        h * basis * in_level_f,
        r_conv_masked * resid_conv,
        in_level_f,
        h_conv * resid_sev,
        h_conv * basis * conv_in_level_f,
        r_sev_masked * resid_sev,
        conv_in_level_f,
    ])  # (8, n)
    ns_fused = _fused_scatter_add(ln, ns_stack, num_nodes)  # (8, num_nodes)
    ns_hr_c, ns_h2_c, ns_r2_c, ns_cnt_c = ns_fused[0], ns_fused[1], ns_fused[2], ns_fused[3]
    ns_hr_s, ns_h2_s, ns_r2_s, ns_cnt_s = ns_fused[4], ns_fused[5], ns_fused[6], ns_fused[7]

    no_split_lml = (
        _log_marginal_leaves(ns_hr_c, ns_h2_c, ns_r2_c, ns_cnt_c,
                             jnp.float32(1.0), tau_conv)
        + _log_marginal_leaves(ns_hr_s, ns_h2_s, ns_r2_s, ns_cnt_s,
                               sigma2_sev, tau_sev)
    )
    # XBART cutpoint-count adjustment (He & Hahn 2021): the no-split option
    # competes against num_valid_splits alternatives in the Gumbel-max.
    # Without this correction, splits are over-represented by a factor of
    # num_valid_splits, producing excessively deep trees.
    num_valid_splits = jnp.sum(split_logps > -jnp.inf, axis=1)  # (num_nodes,)
    cutpoint_adj = jnp.log(jnp.maximum(num_valid_splits, 1).astype(jnp.float32))
    no_split_logps = no_split_lml + log_no_split + cutpoint_adj  # (num_nodes,)

    return split_logps, no_split_logps, ns_cnt_c


def _gfr_grow_tree(
    key: jax.Array,
    X_binned: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    max_split: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    alpha: float,
    beta: float,
    max_depth: int,
    half_size: int,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Grow one tree from root via GFR (XBART/He-Hahn algorithm).

    Level-by-level BFS growth. At each depth, evaluates ALL nodes
    simultaneously using compound-index scatter-add, then samples
    split vs no-split for each node in parallel via Gumbel-max.

    Parameters
    ----------
    key : PRNG key
    X_binned : (p, n) binned covariates
    resid_conv, resid_sev : (n,) current residuals
    conv_mask : (n,) converter mask
    basis : (n,) basis weights (1.0 for mu, b0/b1 for tau)
    max_split : (p,) max split index per feature
    sigma2_sev : scalar, severity variance
    tau_conv, tau_sev : scalar, leaf prior variances
    alpha, beta : tree prior hyperparameters
    max_depth : maximum tree depth
    half_size : internal node array size
    max_cuts : max cutpoint bins (pre-computed outside JIT)

    Returns
    -------
    (var_tree, split_tree, leaf_indices)
    var_tree : (half_size,) split variables
    split_tree : (half_size,) split points (0 = leaf)
    leaf_indices : (n,) which leaf each obs falls into
    """
    n = X_binned.shape[1]
    p = X_binned.shape[0]

    # Initialize tree arrays (all zeros = all leaves = stump)
    var_tree = jnp.zeros(half_size, dtype=jnp.uint8)
    split_tree = jnp.zeros(half_size, dtype=jnp.uint8)

    # Track which node each obs belongs to (start at root = node 1)
    node_assignments = jnp.ones(n, dtype=jnp.int32)

    for depth in range(max_depth - 1):
        key, k_depth = random.split(key)
        level_start = 2 ** depth
        num_nodes = 2 ** depth
        level_end = level_start + num_nodes

        # Skip if all nodes at this level are beyond half_size
        if level_start >= half_size:
            break
        # Skip if children would be beyond the tree
        if level_start * 2 + 1 >= 2 * half_size:
            break

        # 1. Vectorized split evaluation — all nodes at this depth at once
        split_logps, no_split_logps, node_counts = _gfr_level_split_logps(
            node_assignments, level_start, num_nodes,
            X_binned, resid_conv, resid_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, max_split,
            depth, alpha, beta, max_cuts,
        )
        # split_logps: (num_nodes, p * max_cuts)
        # no_split_logps: (num_nodes,)
        # node_counts: (num_nodes,)

        # 2. Vectorized Gumbel-max sampling — all nodes in parallel
        all_logps = jnp.concatenate(
            [split_logps, no_split_logps[:, jnp.newaxis]], axis=1,
        )  # (num_nodes, p * max_cuts + 1)
        gumbel_noise = -jnp.log(-jnp.log(
            random.uniform(k_depth, all_logps.shape, minval=1e-10, maxval=1.0 - 1e-7),
        ))
        chosen = jnp.argmax(all_logps + gumbel_noise, axis=1)  # (num_nodes,)

        # 3. Decode split decisions
        is_no_split = (chosen == p * max_cuts) | (node_counts < 2)
        chosen_feature = (chosen // max_cuts).astype(jnp.int32)
        chosen_cut = chosen % max_cuts
        chosen_split_val = (chosen_cut + 1).astype(jnp.int32)

        # Node indices in the tree array
        node_indices = jnp.arange(num_nodes) + level_start

        # Clamp node_indices to valid range for nodes beyond half_size
        valid_node = node_indices < half_size
        split_mask = ~is_no_split & valid_node

        # 4. Vectorized tree array update
        var_tree = var_tree.at[node_indices].set(
            jnp.where(split_mask,
                       chosen_feature.astype(jnp.uint8),
                       var_tree[node_indices]),
        )
        split_tree = split_tree.at[node_indices].set(
            jnp.where(split_mask,
                       chosen_split_val.astype(jnp.uint8),
                       split_tree[node_indices]),
        )

        # 5. Vectorized node_assignments update — all obs in parallel
        # For each obs, look up which node it's in, get that node's split decision
        obs_local = node_assignments - level_start  # local node index per obs
        in_level = (node_assignments >= level_start) & (node_assignments < level_end)

        # Gather per-obs split decisions from per-node arrays
        # Clamp obs_local to valid range for out-of-level obs (they'll be masked)
        obs_local_safe = jnp.clip(obs_local, 0, num_nodes - 1)
        obs_splits = split_mask[obs_local_safe]  # does this obs's node split?
        obs_feat = chosen_feature[obs_local_safe]  # which feature?
        obs_split_val = chosen_split_val[obs_local_safe]  # which cutpoint?

        # Look up each obs's feature value at the chosen split feature
        obs_x = X_binned[obs_feat, jnp.arange(n)]  # gather: X_binned[f_i, i]
        goes_right = obs_x >= obs_split_val

        node_assignments = jnp.where(
            in_level & obs_splits,
            node_assignments * 2 + goes_right.astype(jnp.int32),
            node_assignments,
        )

    # node_assignments already tracks leaf indices in bartz heap convention
    # (root=1, left=2i, right=2i+1) — no need to re-traverse.
    # Cast to compact dtype (half_size is a Python int, resolved at trace time)
    li_dtype = jnp.uint8 if half_size * 2 <= 256 else jnp.uint16
    return var_tree, split_tree, node_assignments.astype(li_dtype)


def _gfr_sample_leaves(
    key: jax.Array,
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
) -> tuple[jax.Array, jax.Array]:
    """Sample leaf values from posterior given fixed tree structure.

    Parameters
    ----------
    key : PRNG key
    leaf_indices : (n,) leaf assignment for each obs
    resid_conv, resid_sev : (n,) residuals
    conv_mask : (n,) converter mask
    basis : (n,) basis weights
    sigma2_sev : scalar
    tau_conv, tau_sev : scalar leaf prior variances
    tree_size : total nodes in tree heap
    n : number of observations

    Returns
    -------
    (alpha_leaves, beta_leaves) each of shape (tree_size,)
    """
    k_a, k_b = random.split(key)
    all_true = jnp.ones(n, dtype=bool)

    # Conversion leaf posterior (all obs, sigma² = 1 for probit)
    ss_conv = _hurdle_sufficient_stats(
        leaf_indices, resid_conv, all_true, basis, tree_size,
    )
    sum_hr_c, sum_h2_c, _, count_c = ss_conv
    prec_a = sum_h2_c + 1.0 / tau_conv
    mean_a = sum_hr_c / prec_a
    std_a = jnp.sqrt(1.0 / prec_a)
    alpha_leaves = mean_a + std_a * random.normal(k_a, (tree_size,))
    alpha_leaves = jnp.where(count_c > 0, alpha_leaves, 0.0)

    # Severity leaf posterior (converters only)
    ss_sev = _hurdle_sufficient_stats(
        leaf_indices, resid_sev, conv_mask, basis, tree_size,
    )
    sum_hr_s, sum_h2_s, _, _ = ss_sev
    prec_b = sum_h2_s / sigma2_sev + 1.0 / tau_sev
    mean_b = (sum_hr_s / sigma2_sev) / prec_b
    std_b = jnp.sqrt(1.0 / prec_b)
    beta_leaves = mean_b + std_b * random.normal(k_b, (tree_size,))
    beta_leaves = jnp.where(count_c > 0, beta_leaves, 0.0)

    return alpha_leaves, beta_leaves


def _gfr_sweep_forest(
    key: jax.Array,
    var_trees: jax.Array,
    split_trees: jax.Array,
    alpha_trees: jax.Array,
    beta_trees: jax.Array,
    leaf_indices_all: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    alpha: float,
    beta: float,
    max_depth: int,
    n: int,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
           jax.Array, jax.Array]:
    """One GFR backfitting sweep over all trees in a forest.

    For each tree: add back old contribution, grow new tree from root via
    GFR, sample leaves, subtract new contribution.

    Returns updated (var_trees, split_trees, alpha_trees, beta_trees,
    leaf_indices_all, resid_conv, resid_sev).
    """
    if basis.ndim == 2:
        return _gfr_sweep_forest_mv(
            key, var_trees, split_trees, alpha_trees, beta_trees, leaf_indices_all,
            X_binned, max_split, resid_conv, resid_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, alpha, beta, max_depth, n, max_cuts,
        )
    num_trees = var_trees.shape[0]
    tree_size = alpha_trees.shape[1]
    half_size = split_trees.shape[1]
    keys = random.split(key, num_trees)

    # Sequential over trees (backfitting requires it)
    def body(carry, per_tree):
        r_conv, r_sev, a_trees, b_trees, li_all, vt_all, st_all = carry
        tree_idx, tree_key = per_tree

        old_alpha = a_trees[tree_idx]
        old_beta = b_trees[tree_idx]
        old_li = li_all[tree_idx]

        # Add back old contribution
        r_conv = r_conv + old_alpha[old_li] * basis
        r_sev = r_sev + old_beta[old_li] * basis

        # Grow new tree from root
        k_grow, k_leaves = random.split(tree_key)
        new_vt, new_st, new_li = _gfr_grow_tree(
            k_grow, X_binned, r_conv, r_sev, conv_mask, basis,
            max_split, sigma2_sev, tau_conv, tau_sev,
            alpha, beta, max_depth, half_size, max_cuts,
        )

        # Sample leaf values
        new_alpha, new_beta = _gfr_sample_leaves(
            k_leaves, new_li, r_conv, r_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, tree_size, n,
        )

        # Subtract new contribution
        r_conv = r_conv - new_alpha[new_li] * basis
        r_sev = r_sev - new_beta[new_li] * basis

        # Update arrays
        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        li_all = li_all.at[tree_idx].set(new_li)
        vt_all = vt_all.at[tree_idx].set(new_vt)
        st_all = st_all.at[tree_idx].set(new_st)

        return (r_conv, r_sev, a_trees, b_trees, li_all, vt_all, st_all), None

    tree_indices = jnp.arange(num_trees)
    init_carry = (resid_conv, resid_sev, alpha_trees, beta_trees,
                  leaf_indices_all, var_trees, split_trees)
    (r_conv_out, r_sev_out, new_ats, new_bts, new_lis, new_vts, new_sts), _ = lax.scan(
        body, init_carry, (tree_indices, keys),
    )

    return new_vts, new_sts, new_ats, new_bts, new_lis, r_conv_out, r_sev_out


def _gfr_level_split_logps_mv(
    node_assignments: jax.Array,
    level_start: int,
    num_nodes: int,
    X_binned: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    max_split: jax.Array,
    depth: int,
    alpha: float,
    beta: float,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute split log-probabilities for ALL nodes at a depth level (multivariate basis).

    Multivariate analogue of ``_gfr_level_split_logps`` for a ``(n, K-1)`` basis
    matrix.  Accumulates ``(K-1)`` first-order and ``(K-1, K-1)`` second-order
    stats per (node, cut) and scores with ``_log_marginal_leaves_mv``.  The K-1
    axis is internal; output shapes are identical to the scalar twin.

    Parameters
    ----------
    node_assignments : (n,) which tree node each observation currently sits in
    level_start : first node index at this depth (2^depth)
    num_nodes : number of nodes at this depth (2^depth)
    X_binned : (p, n) binned covariates
    resid_conv, resid_sev : (n,) current residuals
    conv_mask : (n,) bool — converter mask
    basis : (n, K-1) basis weight matrix
    sigma2_sev, tau_conv, tau_sev : scalars
    max_split : (p,) max bin index per feature
    depth : current depth (for tree prior)
    alpha, beta : tree prior hyperparameters
    max_cuts : max cutpoint bins

    Returns
    -------
    (split_logps, no_split_logps, node_counts)
    split_logps : (num_nodes, p * max_cuts) log-probs per (node, feature*cut)
    no_split_logps : (num_nodes,) log-prob of not splitting per node
    node_counts : (num_nodes,) count of observations per node

    Mirrors the scalar ``_gfr_level_split_logps``; spec: multi-arm-joint-hurdle-bcf
    batch 5c.
    """
    K1 = basis.shape[1]
    p = X_binned.shape[0]
    level_end = level_start + num_nodes

    # Mask: which observations are at this depth level
    in_level = (node_assignments >= level_start) & (node_assignments < level_end)
    in_level_f = in_level.astype(jnp.float32)
    conv_in_level = in_level & conv_mask
    conv_in_level_f = conv_in_level.astype(jnp.float32)

    # Local node index (0..num_nodes-1) for each observation
    local_node = node_assignments - level_start  # may be negative for out-of-level obs

    # Weighted quantities for scatter (out-of-level obs get zero weight)
    h = basis * in_level_f[:, None]                    # (n, K1)
    h_conv = basis * conv_in_level_f[:, None]          # (n, K1)
    r_conv_masked = resid_conv * in_level_f
    r_sev_masked = resid_sev * conv_in_level_f

    # Tree prior
    p_split = alpha / (1.0 + depth) ** beta
    log_split_prior = jnp.log(p_split)
    log_no_split = jnp.log(1.0 - p_split)

    compound_size = num_nodes * max_cuts

    def eval_feature(f):
        """Evaluate all cutpoints for feature f across all nodes at this level (MV)."""
        x_f = X_binned[f]  # (n,) bin indices

        cidx = jnp.clip(local_node, 0) * max_cuts + x_f

        # Conv channel: scatter MV stats
        hr_c = jnp.zeros((compound_size, K1)).at[cidx].add(h * resid_conv[:, None])
        # perf-follow-up: this structure-only sum_h2 (residual-independent) could be hoisted to the parallel pre-compute stage; gated on the K=10 characterization (tasks.md 11.3).
        h2_c = jnp.zeros((compound_size, K1, K1)).at[cidx].add(h[:, :, None] * basis[:, None, :])
        r2_c = jnp.zeros((compound_size,)).at[cidx].add(r_conv_masked * resid_conv)
        cnt_c = jnp.zeros((compound_size,)).at[cidx].add(in_level_f)

        # Sev channel: converters only
        hr_s = jnp.zeros((compound_size, K1)).at[cidx].add(h_conv * resid_sev[:, None])
        h2_s = jnp.zeros((compound_size, K1, K1)).at[cidx].add(h_conv[:, :, None] * basis[:, None, :])
        r2_s = jnp.zeros((compound_size,)).at[cidx].add(r_sev_masked * resid_sev)
        cnt_s = jnp.zeros((compound_size,)).at[cidx].add(conv_in_level_f)

        # Reshape + cumsum over the cut axis
        hr_c = jnp.cumsum(hr_c.reshape(num_nodes, max_cuts, K1), axis=1)
        h2_c = jnp.cumsum(h2_c.reshape(num_nodes, max_cuts, K1, K1), axis=1)
        r2_c = jnp.cumsum(r2_c.reshape(num_nodes, max_cuts), axis=1)
        cnt_c = jnp.cumsum(cnt_c.reshape(num_nodes, max_cuts), axis=1)

        hr_s = jnp.cumsum(hr_s.reshape(num_nodes, max_cuts, K1), axis=1)
        h2_s = jnp.cumsum(h2_s.reshape(num_nodes, max_cuts, K1, K1), axis=1)
        r2_s = jnp.cumsum(r2_s.reshape(num_nodes, max_cuts), axis=1)
        cnt_s = jnp.cumsum(cnt_s.reshape(num_nodes, max_cuts), axis=1)

        # Node totals = last cut (keepdims for broadcast)
        tot_hr_c = hr_c[:, -1:, :]       # (num_nodes, 1, K1)
        tot_h2_c = h2_c[:, -1:, :, :]   # (num_nodes, 1, K1, K1)
        tot_r2_c = r2_c[:, -1:]          # (num_nodes, 1)
        tot_cnt_c = cnt_c[:, -1:]        # (num_nodes, 1)
        tot_hr_s = hr_s[:, -1:, :]
        tot_h2_s = h2_s[:, -1:, :, :]
        tot_r2_s = r2_s[:, -1:]
        tot_cnt_s = cnt_s[:, -1:]

        # Right child = total − left
        right_hr_c = tot_hr_c - hr_c
        right_h2_c = tot_h2_c - h2_c
        right_r2_c = tot_r2_c - r2_c
        right_cnt_c = tot_cnt_c - cnt_c
        right_hr_s = tot_hr_s - hr_s
        right_h2_s = tot_h2_s - h2_s
        right_r2_s = tot_r2_s - r2_s
        right_cnt_s = tot_cnt_s - cnt_s

        # LMLs via _log_marginal_leaves_mv — broadcasts over (num_nodes, max_cuts)
        left_lml = (
            _log_marginal_leaves_mv(hr_c, h2_c, r2_c, cnt_c, jnp.float32(1.0), tau_conv)
            + _log_marginal_leaves_mv(hr_s, h2_s, r2_s, cnt_s, sigma2_sev, tau_sev)
        )
        right_lml = (
            _log_marginal_leaves_mv(right_hr_c, right_h2_c, right_r2_c, right_cnt_c,
                                    jnp.float32(1.0), tau_conv)
            + _log_marginal_leaves_mv(right_hr_s, right_h2_s, right_r2_s, right_cnt_s,
                                      sigma2_sev, tau_sev)
        )
        split_lml = left_lml + right_lml  # (num_nodes, max_cuts)

        # Validity mask: min 5 obs per child, cutpoint < max_split[f]
        cut_indices = jnp.arange(max_cuts)[jnp.newaxis, :]  # (1, max_cuts)
        valid = (cnt_c >= 5) & (right_cnt_c >= 5) & (cut_indices < max_split[f])

        return jnp.where(valid, split_lml + log_split_prior, -jnp.inf)

    # Vectorize over features: result is (p, num_nodes, max_cuts)
    per_feature = jax.vmap(eval_feature)(jnp.arange(p))

    # Reshape to (num_nodes, p * max_cuts) — matches the Gumbel-max indexing
    split_logps = jnp.transpose(per_feature, (1, 0, 2)).reshape(num_nodes, p * max_cuts)

    # --- No-split log-probs per node ---
    ln = jnp.clip(local_node, 0)
    ns_hr_c = jnp.zeros((num_nodes, K1)).at[ln].add(h * resid_conv[:, None])
    ns_h2_c = jnp.zeros((num_nodes, K1, K1)).at[ln].add(h[:, :, None] * basis[:, None, :])
    ns_r2_c = jnp.zeros((num_nodes,)).at[ln].add(r_conv_masked * resid_conv)
    ns_cnt_c = jnp.zeros((num_nodes,)).at[ln].add(in_level_f)

    ns_hr_s = jnp.zeros((num_nodes, K1)).at[ln].add(h_conv * resid_sev[:, None])
    ns_h2_s = jnp.zeros((num_nodes, K1, K1)).at[ln].add(h_conv[:, :, None] * basis[:, None, :])
    ns_r2_s = jnp.zeros((num_nodes,)).at[ln].add(r_sev_masked * resid_sev)
    ns_cnt_s = jnp.zeros((num_nodes,)).at[ln].add(conv_in_level_f)

    no_split_lml = (
        _log_marginal_leaves_mv(ns_hr_c, ns_h2_c, ns_r2_c, ns_cnt_c,
                                jnp.float32(1.0), tau_conv)
        + _log_marginal_leaves_mv(ns_hr_s, ns_h2_s, ns_r2_s, ns_cnt_s,
                                  sigma2_sev, tau_sev)
    )
    # XBART cutpoint-count adjustment: same as scalar twin
    num_valid_splits = jnp.sum(split_logps > -jnp.inf, axis=1)  # (num_nodes,)
    cutpoint_adj = jnp.log(jnp.maximum(num_valid_splits, 1).astype(jnp.float32))
    no_split_logps = no_split_lml + log_no_split + cutpoint_adj  # (num_nodes,)

    return split_logps, no_split_logps, ns_cnt_c


def _gfr_sample_leaves_mv(
    key: jax.Array,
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
) -> tuple[jax.Array, jax.Array]:
    """Sample MV leaf values from posterior given fixed tree structure.

    Multivariate analogue of ``_gfr_sample_leaves`` for a ``(n, K-1)`` basis
    matrix.  Returns ``(alpha_leaves, beta_leaves)`` each of shape
    ``(tree_size, K-1)``.  Empty leaves are zeroed by the conversion-channel
    occupancy check (same semantic as the scalar twin which zeros by
    ``count_c > 0``).

    Mirrors the scalar ``_gfr_sample_leaves``; spec: multi-arm-joint-hurdle-bcf
    batch 5c.
    """
    K1 = basis.shape[1]
    k_a, k_b = random.split(key)
    sum_hr_c, sum_hr_s, sum_h2_c, sum_h2_s = _hurdle_resid_sums_mv(
        leaf_indices, resid_conv, resid_sev, conv_mask, basis, tree_size,
    )
    noise_a = random.normal(k_a, (tree_size, K1))
    noise_b = random.normal(k_b, (tree_size, K1))
    alpha_leaves = _mv_leaf_draw(sum_hr_c, sum_h2_c, jnp.float32(1.0), tau_conv, noise_a)
    beta_leaves = _mv_leaf_draw(sum_hr_s, sum_h2_s, sigma2_sev, tau_sev, noise_b)
    # Zero empty leaves by conversion-count occupancy — mirrors the scalar
    # _gfr_sample_leaves which zeros BOTH channels by `count_c > 0` (gfr.py:434,445).
    occ = jnp.diagonal(sum_h2_c, axis1=-2, axis2=-1).sum(-1) > 0  # (tree_size,) trace>0 iff >=1 obs
    alpha_leaves = jnp.where(occ[:, None], alpha_leaves, 0.0)
    beta_leaves = jnp.where(occ[:, None], beta_leaves, 0.0)
    return alpha_leaves, beta_leaves


def _gfr_grow_tree_mv(
    key: jax.Array,
    X_binned: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    max_split: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    alpha: float,
    beta: float,
    max_depth: int,
    half_size: int,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Grow one tree from root via GFR using a multivariate basis.

    Verbatim copy of ``_gfr_grow_tree`` with ``_gfr_level_split_logps`` replaced
    by ``_gfr_level_split_logps_mv``.  All other logic (BFS growth, Gumbel-max,
    node-assignment update, leaf-index dtype) is K-independent and stays
    identical.

    Parameters
    ----------
    key : PRNG key
    X_binned : (p, n) binned covariates
    resid_conv, resid_sev : (n,) current residuals
    conv_mask : (n,) converter mask
    basis : (n, K-1) basis weight matrix
    max_split : (p,) max split index per feature
    sigma2_sev : scalar, severity variance
    tau_conv, tau_sev : scalar, leaf prior variances
    alpha, beta : tree prior hyperparameters
    max_depth : maximum tree depth
    half_size : internal node array size
    max_cuts : max cutpoint bins

    Returns
    -------
    (var_tree, split_tree, leaf_indices)
    var_tree : (half_size,) split variables
    split_tree : (half_size,) split points (0 = leaf)
    leaf_indices : (n,) which leaf each obs falls into

    Mirrors the scalar ``_gfr_grow_tree``; spec: multi-arm-joint-hurdle-bcf
    batch 5c.
    """
    n = X_binned.shape[1]
    p = X_binned.shape[0]

    # Initialize tree arrays (all zeros = all leaves = stump)
    var_tree = jnp.zeros(half_size, dtype=jnp.uint8)
    split_tree = jnp.zeros(half_size, dtype=jnp.uint8)

    # Track which node each obs belongs to (start at root = node 1)
    node_assignments = jnp.ones(n, dtype=jnp.int32)

    for depth in range(max_depth - 1):
        key, k_depth = random.split(key)
        level_start = 2 ** depth
        num_nodes = 2 ** depth
        level_end = level_start + num_nodes

        # Skip if all nodes at this level are beyond half_size
        if level_start >= half_size:
            break
        # Skip if children would be beyond the tree
        if level_start * 2 + 1 >= 2 * half_size:
            break

        # 1. Vectorized split evaluation — all nodes at this depth at once
        split_logps, no_split_logps, node_counts = _gfr_level_split_logps_mv(
            node_assignments, level_start, num_nodes,
            X_binned, resid_conv, resid_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, max_split,
            depth, alpha, beta, max_cuts,
        )

        # 2. Vectorized Gumbel-max sampling — all nodes in parallel
        all_logps = jnp.concatenate(
            [split_logps, no_split_logps[:, jnp.newaxis]], axis=1,
        )  # (num_nodes, p * max_cuts + 1)
        gumbel_noise = -jnp.log(-jnp.log(
            random.uniform(k_depth, all_logps.shape, minval=1e-10, maxval=1.0 - 1e-7),
        ))
        chosen = jnp.argmax(all_logps + gumbel_noise, axis=1)  # (num_nodes,)

        # 3. Decode split decisions
        is_no_split = (chosen == p * max_cuts) | (node_counts < 2)
        chosen_feature = (chosen // max_cuts).astype(jnp.int32)
        chosen_cut = chosen % max_cuts
        chosen_split_val = (chosen_cut + 1).astype(jnp.int32)

        # Node indices in the tree array
        node_indices = jnp.arange(num_nodes) + level_start

        # Clamp node_indices to valid range for nodes beyond half_size
        valid_node = node_indices < half_size
        split_mask = ~is_no_split & valid_node

        # 4. Vectorized tree array update
        var_tree = var_tree.at[node_indices].set(
            jnp.where(split_mask,
                       chosen_feature.astype(jnp.uint8),
                       var_tree[node_indices]),
        )
        split_tree = split_tree.at[node_indices].set(
            jnp.where(split_mask,
                       chosen_split_val.astype(jnp.uint8),
                       split_tree[node_indices]),
        )

        # 5. Vectorized node_assignments update — all obs in parallel
        obs_local = node_assignments - level_start  # local node index per obs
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
            node_assignments,
        )

    li_dtype = jnp.uint8 if half_size * 2 <= 256 else jnp.uint16
    return var_tree, split_tree, node_assignments.astype(li_dtype)


def _gfr_sweep_forest_mv(
    key: jax.Array,
    var_trees: jax.Array,
    split_trees: jax.Array,
    alpha_trees: jax.Array,
    beta_trees: jax.Array,
    leaf_indices_all: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    resid_conv: jax.Array,
    resid_sev: jax.Array,
    conv_mask: jax.Array,
    basis: jax.Array,
    sigma2_sev: jax.Array,
    tau_conv: jax.Array,
    tau_sev: jax.Array,
    alpha: float,
    beta: float,
    max_depth: int,
    n: int,
    max_cuts: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array,
           jax.Array, jax.Array]:
    """One GFR backfitting sweep over all trees in a forest (multivariate basis).

    Multivariate analogue of ``_gfr_sweep_forest`` for a ``(n, K-1)`` basis
    matrix.  The add-back and subtract lines use dot-product contractions:
    ``jnp.sum(old_alpha[old_li] * basis, axis=-1)`` to reduce ``(n, K-1)``
    to ``(n,)`` residuals.  The ``alpha_trees``/``beta_trees`` arrays carry
    the ``(num_trees, tree_size, K-1)`` shape; ``.at[tree_idx].set(new_alpha)``
    handles ``(tree_size, K-1)`` leaves fine.

    Returns updated (var_trees, split_trees, alpha_trees, beta_trees,
    leaf_indices_all, resid_conv, resid_sev) — same 7-tuple as the scalar twin,
    with ``new_ats``/``new_bts`` of shape ``(num_trees, tree_size, K-1)`` and
    ``r_conv_out``/``r_sev_out`` of shape ``(n,)``.

    Mirrors the scalar ``_gfr_sweep_forest``; spec: multi-arm-joint-hurdle-bcf
    batch 5c.
    """
    num_trees = var_trees.shape[0]
    tree_size = alpha_trees.shape[1]
    half_size = split_trees.shape[1]
    keys = random.split(key, num_trees)

    # Sequential over trees (backfitting requires it)
    def body(carry, per_tree):
        r_conv, r_sev, a_trees, b_trees, li_all, vt_all, st_all = carry
        tree_idx, tree_key = per_tree

        old_alpha = a_trees[tree_idx]   # (tree_size, K-1)
        old_beta = b_trees[tree_idx]    # (tree_size, K-1)
        old_li = li_all[tree_idx]

        # Add back old contribution (contract over K-1 axis)
        r_conv = r_conv + jnp.sum(old_alpha[old_li] * basis, axis=-1)
        r_sev = r_sev + jnp.sum(old_beta[old_li] * basis, axis=-1)

        # Grow new tree from root
        k_grow, k_leaves = random.split(tree_key)
        new_vt, new_st, new_li = _gfr_grow_tree_mv(
            k_grow, X_binned, r_conv, r_sev, conv_mask, basis,
            max_split, sigma2_sev, tau_conv, tau_sev,
            alpha, beta, max_depth, half_size, max_cuts,
        )

        # Sample leaf values
        new_alpha, new_beta = _gfr_sample_leaves_mv(
            k_leaves, new_li, r_conv, r_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, tree_size, n,
        )

        # Subtract new contribution (contract over K-1 axis)
        r_conv = r_conv - jnp.sum(new_alpha[new_li] * basis, axis=-1)
        r_sev = r_sev - jnp.sum(new_beta[new_li] * basis, axis=-1)

        # Update arrays
        a_trees = a_trees.at[tree_idx].set(new_alpha)
        b_trees = b_trees.at[tree_idx].set(new_beta)
        li_all = li_all.at[tree_idx].set(new_li)
        vt_all = vt_all.at[tree_idx].set(new_vt)
        st_all = st_all.at[tree_idx].set(new_st)

        return (r_conv, r_sev, a_trees, b_trees, li_all, vt_all, st_all), None

    tree_indices = jnp.arange(num_trees)
    init_carry = (resid_conv, resid_sev, alpha_trees, beta_trees,
                  leaf_indices_all, var_trees, split_trees)
    (r_conv_out, r_sev_out, new_ats, new_bts, new_lis, new_vts, new_sts), _ = lax.scan(
        body, init_carry, (tree_indices, keys),
    )

    return new_vts, new_sts, new_ats, new_bts, new_lis, r_conv_out, r_sev_out


def _gfr_single_chain_sweep(
    mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
    tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
    z, tau_0, tau_hat, key,
    X_binned, max_split, y_log, basis, conv_mask,
    mu_pnt, tau_pnt,
    alpha_mu, beta_mu, alpha_tau, beta_tau, max_depth, max_cuts,
):
    """One GFR sweep for a single chain (mu forest + tau forest + gibbs steps).

    Same structure as _single_chain_step but uses GFR instead of MCMC
    grow/prune for tree structure updates. GFR uses Normal-Normal model
    internally (tau_hat=ones, sigma2_sev=1/tau_0). Gamma arrays (mu_gt,
    tau_gt) are threaded through unchanged — GFR does not update gamma.
    """
    n = X_binned.shape[1]
    key, k_mu, k_tau, k_z, k_sig = random.split(key, 5)

    num_mu = mu_at.shape[0]
    num_tau = tau_at.shape[0]
    tau_conv_mu = jnp.float32(1.0 / num_mu)
    tau_sev_mu = jnp.float32(1.0 / num_mu)
    tau_conv_tau = jnp.float32(1.0 / num_tau)
    tau_sev_tau = jnp.float32(1.0 / num_tau)

    mu_basis = jnp.ones(n, jnp.float32)

    # GFR uses homoscedastic sigma2 (tau_hat=ones during GFR, sigma2=1/tau_0)
    sigma2_sev = 1.0 / jnp.maximum(tau_0, 1e-10)

    # Current predictions
    mu_conv, mu_sev = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)
    tau_conv, tau_sev = _hurdle_evaluate_dual_forest(tau_li, tau_at, tau_bt)

    # === Mu forest GFR sweep ===
    r_conv_mu = z - _contract_tau_basis(tau_conv, basis) - mu_conv
    r_sev_mu = y_log - _contract_tau_basis(tau_sev, basis) - mu_sev

    (mu_vt, mu_st, mu_at, mu_bt, mu_li,
     r_conv_mu, r_sev_mu) = _gfr_sweep_forest(
        k_mu, mu_vt, mu_st, mu_at, mu_bt, mu_li,
        X_binned, max_split, r_conv_mu, r_sev_mu,
        conv_mask, mu_basis, sigma2_sev,
        tau_conv_mu, tau_sev_mu,
        alpha_mu, beta_mu, max_depth, n, max_cuts,
    )

    mu_conv_new, mu_sev_new = _hurdle_evaluate_dual_forest(mu_li, mu_at, mu_bt)

    # === Tau forest GFR sweep ===
    r_conv_tau = z - mu_conv_new - _contract_tau_basis(tau_conv, basis)
    r_sev_tau = y_log - mu_sev_new - _contract_tau_basis(tau_sev, basis)

    (tau_vt, tau_st, tau_at, tau_bt, tau_li,
     r_conv_tau, r_sev_tau) = _gfr_sweep_forest(
        k_tau, tau_vt, tau_st, tau_at, tau_bt, tau_li,
        X_binned, max_split, r_conv_tau, r_sev_tau,
        conv_mask, basis, sigma2_sev,
        tau_conv_tau, tau_sev_tau,
        alpha_tau, beta_tau, max_depth, n, max_cuts,
    )

    tau_conv_new, tau_sev_new = _hurdle_evaluate_dual_forest(tau_li, tau_at, tau_bt)

    # === Sample tau_0 (global precision, conjugate Gamma; tau_hat=ones during GFR) ===
    conv_float = conv_mask.astype(jnp.float32)
    sev_combined = y_log - mu_sev_new - _contract_tau_basis(tau_sev_new, basis)
    sev_sse = jnp.sum(jnp.where(conv_mask, sev_combined ** 2, 0.0))
    n_conv = jnp.sum(conv_float)
    a_post = 3.0 + n_conv / 2.0
    b_post = jnp.maximum(1.0 + sev_sse / 2.0, 1e-10)
    tau_0 = random.gamma(k_sig, a_post) / b_post

    # === Albert-Chib: sample latent probit z ===
    combined_conv = mu_conv_new + _contract_tau_basis(tau_conv_new, basis)
    resid_z = truncated_normal_onesided(k_z, (), ~conv_mask, -combined_conv)
    z = combined_conv + resid_z

    return (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
            tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
            z, tau_0, tau_hat, key)


def _gfr_warmstart(carry, shared, num_sweeps, n,
                    alpha_mu, beta_mu, alpha_tau, beta_tau, max_depth,
                    *, progress: bool = False):
    """Run GFR warm-start sweeps across all chains.

    Uses a Python loop over sweeps (each sweep is JIT'd). Each chain
    gets independent tree structures via different PRNG keys.

    Parameters
    ----------
    carry : 13-tuple of per-chain state (same shape as MCMC carry)
    shared : 7-tuple of broadcast data
    num_sweeps : number of GFR sweeps to run
    n : number of observations
    alpha_mu, beta_mu, alpha_tau, beta_tau : tree prior hyperparameters
    max_depth : maximum tree depth
    progress : render a tqdm sweep bar on stderr; fully silent when False
    """
    (X_binned, max_split, y_log, basis, conv_mask,
     mu_pnt, tau_pnt, _msl) = shared

    # Compute max_cuts as a Python int BEFORE JIT tracing
    max_cuts = int(max_split.max()) + 1

    @jax.jit
    def one_gfr_sweep(carry):
        def per_chain(chain_carry):
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k) = chain_carry
            return _gfr_single_chain_sweep(
                mvt, mst, mat, mbt, mgt, mli,
                tvt, tst, tat, tbt, tgt, tli,
                z_, tau0_, th_, k,
                X_binned, max_split, y_log, basis, conv_mask,
                mu_pnt, tau_pnt,
                alpha_mu, beta_mu, alpha_tau, beta_tau, max_depth, max_cuts,
            )
        return jax.vmap(per_chain)(carry)

    sweep_times: list[dict[str, Any]] = []
    bar = tqdm(
        total=num_sweeps, desc="GFR warm-start", disable=not progress,
        leave=False,
    )
    try:
        for sweep in range(num_sweeps):
            t_sweep = time.time()
            carry = one_gfr_sweep(carry)
            # Async dispatch returns before the device finishes — block so
            # the recorded per-sweep time measures completed work.
            carry = jax.block_until_ready(carry)
            sweep_sec = time.time() - t_sweep
            sweep_times.append(
                {"sweep": sweep + 1, "seconds": round(sweep_sec, 2)}
            )
            if progress:
                tau0_vals = carry[13]  # tau_0 per chain
                sigma2 = float(jnp.mean(1.0 / jnp.maximum(tau0_vals, 1e-10)))
                bar.set_postfix(sigma2=f"{sigma2:.4f}")
            bar.update(1)
    finally:
        bar.close()

    return carry, sweep_times
