"""Hurdle BCF grow/prune proposals and forest initialisation.

Extracted from ``pytyche.v2.gpu_bcf`` at Stage D of establish-canonical-api.
These are internal helpers used by the joint hurdle MCMC loop.
"""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp
from jax import random

from bartz.grove import (
    is_actual_leaf,
    is_leaves_parent,
    traverse_forest as _traverse_forest,
)
from bartz.mcmcstep import init, make_p_nonterminal


def _hurdle_propose_grow(
    key: jax.Array,
    var_tree: jax.Array,
    split_tree: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    p_nonterminal: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, bool]:
    """Propose a GROW move on a single hurdle tree.

    Picks a random leaf, selects a random variable and split point,
    and converts the leaf into an internal node. Returns the proposed
    tree structure and the structural log-ratio for MH.

    Parameters
    ----------
    key : PRNG key
    var_tree : (half_size,) current split variables
    split_tree : (half_size,) current split points (0 = leaf)
    X_binned : (p, n) binned covariate matrix
    max_split : (p,) max split index per variable
    p_nonterminal : (max_depth-1,) depth prior probabilities

    Returns
    -------
    (new_var_tree, new_split_tree, log_ratio_struct, allowed)
    """
    half_size = split_tree.shape[0]

    k1, k2, k3 = random.split(key, 3)

    # Find growable leaves (actual leaves in the internal-node portion)
    leaf_mask = is_actual_leaf(split_tree)  # (half_size,)
    n_leaves = jnp.sum(leaf_mask)

    # Pick a random leaf
    leaf_probs = jnp.where(leaf_mask, 1.0, 0.0)
    leaf_probs = leaf_probs / jnp.maximum(leaf_probs.sum(), 1.0)
    leaf_idx = random.choice(k1, half_size, p=leaf_probs)

    # Compute depth of selected leaf: floor(log2(leaf_idx))
    depth = jnp.floor(jnp.log2(jnp.maximum(leaf_idx, 1).astype(jnp.float32))).astype(jnp.int32)

    # Check: leaf's children must fit in the half_size array
    left_child = leaf_idx * 2
    allowed = (left_child + 1 < half_size) & (n_leaves > 0)

    # Pick random variable and split point
    p = max_split.shape[0]
    var = random.randint(k2, (), 0, p)
    split_val = random.randint(k3, (), 1, jnp.maximum(max_split[var], 2).astype(jnp.int32))

    # Construct proposed tree
    new_var_tree = var_tree.at[leaf_idx].set(var.astype(var_tree.dtype))
    new_split_tree = split_tree.at[leaf_idx].set(split_val.astype(split_tree.dtype))

    # Structural prior ratio for grow
    # P(split at depth d) / P(no split at depth d)
    # + 2 * log(1 - P(split at depth d+1))
    p_split = p_nonterminal[jnp.minimum(depth, p_nonterminal.shape[0] - 1)]
    child_depth = depth + 1
    p_split_child = jnp.where(
        child_depth < p_nonterminal.shape[0],
        p_nonterminal[jnp.minimum(child_depth, p_nonterminal.shape[0] - 1)],
        0.0,
    )
    log_struct = (
        jnp.log(p_split) - jnp.log(1 - p_split)
        + 2 * jnp.log(1 - p_split_child)
    )

    # Proposal ratio: grow picks 1/n_leaves, reverse (prune) picks 1/n_SI_after
    n_si_after = jnp.sum(is_leaves_parent(new_split_tree))
    log_proposal = (
        jnp.log(1.0 / jnp.maximum(n_si_after, 1).astype(jnp.float32))
        - jnp.log(1.0 / jnp.maximum(n_leaves, 1).astype(jnp.float32))
    )

    log_ratio_struct = log_struct + log_proposal

    return new_var_tree, new_split_tree, log_ratio_struct, allowed


def _hurdle_propose_prune(
    key: jax.Array,
    var_tree: jax.Array,
    split_tree: jax.Array,
    p_nonterminal: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, bool]:
    """Propose a PRUNE move on a single hurdle tree.

    Picks a random singly-internal node (both children are leaves),
    converts it to a leaf by zeroing its split. Returns proposed tree
    and full structural+proposal log-ratio for MH (matching grow's
    return convention).

    Returns
    -------
    (new_var_tree, new_split_tree, log_ratio_full, allowed)
    """
    half_size = split_tree.shape[0]

    si_mask = is_leaves_parent(split_tree)
    n_si = jnp.sum(si_mask)

    si_probs = jnp.where(si_mask, 1.0, 0.0)
    si_probs = si_probs / jnp.maximum(si_probs.sum(), 1.0)
    node_idx = random.choice(key, half_size, p=si_probs)

    allowed = n_si > 0

    new_split_tree = split_tree.at[node_idx].set(0)
    new_var_tree = var_tree.at[node_idx].set(0)

    # Structural prior ratio (negative of grow's)
    depth = jnp.floor(jnp.log2(jnp.maximum(node_idx, 1).astype(jnp.float32))).astype(jnp.int32)
    p_split = p_nonterminal[jnp.minimum(depth, p_nonterminal.shape[0] - 1)]
    child_depth = depth + 1
    p_split_child = jnp.where(
        child_depth < p_nonterminal.shape[0],
        p_nonterminal[jnp.minimum(child_depth, p_nonterminal.shape[0] - 1)],
        0.0,
    )
    log_struct = (
        jnp.log(1 - p_split) - jnp.log(p_split)
        - 2 * jnp.log(1 - p_split_child)
    )

    # Proposal ratio
    n_leaves_after = jnp.sum(is_actual_leaf(split_tree)) - 1
    log_proposal = (
        jnp.log(1.0 / jnp.maximum(n_leaves_after, 1).astype(jnp.float32))
        - jnp.log(1.0 / jnp.maximum(n_si, 1).astype(jnp.float32))
    )

    return new_var_tree, new_split_tree, log_struct + log_proposal, allowed


def _propose_single_tree(
    key: jax.Array,
    var_tree: jax.Array,
    split_tree: jax.Array,
    X_binned: jax.Array,
    max_split: jax.Array,
    p_nonterminal: jax.Array,
    min_samples_leaf: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Propose a grow/prune move for one tree and pre-traverse.

    Returns (prop_var, prop_split, prop_leaf_indices, log_ratio, allowed, log_u).
    """
    k_move, k_grow, k_prune, k_u = random.split(key, 4)

    n_si = jnp.sum(is_leaves_parent(split_tree))
    force_grow = n_si == 0
    do_grow = jnp.where(force_grow, True, random.uniform(k_move) < 0.5)

    grow_var, grow_split, grow_lr, grow_ok = _hurdle_propose_grow(
        k_grow, var_tree, split_tree, X_binned, max_split, p_nonterminal,
    )
    prune_var, prune_split, prune_lr, prune_ok = _hurdle_propose_prune(
        k_prune, var_tree, split_tree, p_nonterminal,
    )

    prop_var = jnp.where(do_grow, grow_var, prune_var)
    prop_split = jnp.where(do_grow, grow_split, prune_split)
    log_ratio = jnp.where(do_grow, grow_lr, prune_lr)
    allowed = jnp.where(do_grow, grow_ok, prune_ok)
    log_u = jnp.log(random.uniform(k_u))

    # Pre-traverse proposed tree to get leaf indices
    prop_li = _traverse_forest(
        X_binned, prop_var[jnp.newaxis], prop_split[jnp.newaxis],
    )[0]
    # Cast to carry-compatible dtype (split_tree.shape[0] is static at trace time)
    tree_size_static = 2 * split_tree.shape[0]
    prop_li = prop_li.astype(jnp.uint8 if tree_size_static <= 256 else jnp.uint16)

    # Enforce min_samples_leaf: reject proposals where any leaf has too few obs
    n = X_binned.shape[1]
    tree_size = tree_size_static
    leaf_counts = jnp.zeros(tree_size, dtype=jnp.int32).at[prop_li].add(1)
    occupied = leaf_counts > 0
    min_count = jnp.min(jnp.where(occupied, leaf_counts, n))
    allowed = allowed & (min_count >= min_samples_leaf)

    return prop_var, prop_split, prop_li, log_ratio, allowed, log_u


def _init_hurdle_forest(
    X_binned: jax.Array,
    max_split: jax.Array,
    y_placeholder: np.ndarray,
    n: int,
    num_trees: int,
    alpha: float,
    beta: float,
    leaf_prior_inv: float,
    max_depth: int,
):
    """Initialize a bartz forest state for hurdle trees.

    We reuse bartz's init() to get properly shaped tree arrays (var_tree,
    split_tree, leaf_tree) and the X/leaf_indices structure.
    """
    return init(
        X=X_binned,
        y=jnp.asarray(y_placeholder, dtype=jnp.float32),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(max_depth, alpha, beta),
        leaf_prior_cov_inv=jnp.float32(leaf_prior_inv),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(3.0),
    )
