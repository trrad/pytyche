"""Dump bartz's per-position log_prior contributions for the worst case
(tree #191), side-by-side with numpy_ref. Find exactly which positions
differ."""
from __future__ import annotations

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._state import make_p_nonterminal
from bartz.grove import tree_depths
from bartz.mcmcstep._moves import split_range

# Re-import _log_prior_for_tree but also rebuild a per-node version below.

HTS = 32
P = 4
ALPHA = 0.95
BETA = 2.0
MAX_DEPTH = 6
NUM_CUTS = 10


def build_realistic_tree(rng, max_internals):
    p_nt = ALPHA / (1.0 + np.arange(MAX_DEPTH + 1)) ** BETA
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.integers(0, P)
    split[1] = rng.integers(1, NUM_CUTS + 1)
    n = 1
    while n < max_internals:
        leaves = []
        for i in range(2, HTS):
            if split[i] == 0 and split[i // 2] != 0:
                depth = int(math.log2(i))
                if depth < MAX_DEPTH - 1:
                    leaves.append((i, depth))
        if not leaves:
            break
        pos, depth = leaves[rng.integers(0, len(leaves))]
        if rng.random() < p_nt[depth]:
            var[pos] = rng.integers(0, P)
            split[pos] = rng.integers(1, NUM_CUTS + 1)
            n += 1
    return var, split


# Mirror of _log_prior_for_tree but returning the per-position contrib
# array (no sum) — for inspection. Functionally identical to the JAX
# version under JIT.

def bartz_per_node_contrib(var_tree_np, split_tree_np):
    """Replicate _log_prior_for_tree per-position, returning a length-HTS
    array of contribs."""
    var_tree = jnp.asarray(var_tree_np)
    split_tree = jnp.asarray(split_tree_np)
    max_split = jnp.full(P, NUM_CUTS, dtype=jnp.uint8)
    p_nonterminal = make_p_nonterminal(MAX_DEPTH, ALPHA, BETA)
    p_propose_grow = p_nonterminal[tree_depths(HTS)]

    tree_size = split_tree.shape[0]
    p = max_split.size
    is_internal = split_tree != 0

    # Reachability
    is_reachable = jnp.zeros(tree_size, dtype=bool).at[1].set(True)
    n_levels = (tree_size - 1).bit_length()
    for depth in range(1, n_levels):
        lo = 2 ** depth
        hi = min(2 ** (depth + 1), tree_size)
        ks = jnp.arange(lo, hi)
        parents = ks // 2
        is_reachable = is_reachable.at[ks].set(
            is_reachable[parents] & is_internal[parents]
        )

    # Per-(node, var) widths via split_range (ancestor only). Then add
    # descendant walk — replicate width_for from _log_prior_for_tree.
    ks_all = jnp.arange(tree_size, dtype=jnp.int32)
    vs_all = jnp.arange(p, dtype=jnp.int32)
    j_arr = jnp.arange(tree_size, dtype=jnp.int32)
    d_max_levels = max(0, (tree_size - 1).bit_length() - 1)
    in_subtree_mat = jnp.zeros((tree_size, tree_size), dtype=bool)
    for shift in range(d_max_levels + 1):
        shifted = (j_arr >> shift)[None, :]
        rs = jnp.arange(tree_size, dtype=jnp.int32)[:, None]
        in_subtree_mat = in_subtree_mat | (shifted == rs)
    in_subtree_mat = in_subtree_mat & (j_arr[None, :] > 0)

    split_i32 = split_tree.astype(jnp.int32)

    def _walk_descendants(subtree_root, ref_var, state_init, is_rl):
        var_match_local = var_tree.astype(jnp.int32) == ref_var.astype(jnp.int32)
        is_internal_local = split_tree != 0
        init_at_root = j_arr == subtree_root
        visited = init_at_root
        state_at = jnp.where(init_at_root, state_init, jnp.int32(0))
        parents = j_arr // 2
        parent_safe = jnp.maximum(parents, 1)
        is_left_child = (j_arr & 1) == 0

        for _ in range(d_max_levels + 1):
            parent_in_bounds = parents > 0
            parent_visited = parent_in_bounds & visited[parent_safe]
            parent_internal = parent_visited & is_internal_local[parent_safe]
            parent_var_match = parent_internal & var_match_local[parent_safe]
            parent_state = state_at[parent_safe]
            parent_split = split_i32[parent_safe]

            if is_rl:
                parent_hit = parent_var_match & (parent_split >= parent_state)
                new_state_hit = parent_split + 1
                descend_dir = ~is_left_child
            else:
                parent_hit = parent_var_match & (parent_split <= parent_state)
                new_state_hit = parent_split - 1
                descend_dir = is_left_child

            parent_no_hit = parent_internal & ~parent_hit
            new_visited = (parent_hit & descend_dir) | parent_no_hit
            new_state = jnp.where(
                parent_hit & descend_dir,
                new_state_hit,
                jnp.where(parent_no_hit, parent_state, state_at),
            )
            visited = visited | new_visited
            state_at = jnp.where(new_visited, new_state, state_at)

        if is_rl:
            is_hit = visited & is_internal_local & var_match_local & (split_i32 >= state_at)
            contribution = split_i32 + 1
            return jnp.max(contribution, initial=state_init, where=is_hit)
        else:
            is_hit = visited & is_internal_local & var_match_local & (split_i32 <= state_at)
            contribution = split_i32 - 1
            return jnp.min(contribution, initial=state_init, where=is_hit)

    def width_for(k, v):
        lo_anc, hi_anc = split_range(var_tree, split_tree, max_split, k, v)
        L_anc_inc = lo_anc
        U_anc_inc = hi_anc - jnp.int32(1)
        var_match_arr = var_tree.astype(jnp.int32) == v
        is_internal_arr = split_tree != 0
        left_root = 2 * k
        right_root = 2 * k + 1
        in_left = in_subtree_mat[left_root]
        in_right = in_subtree_mat[right_root]
        usel = jnp.any(in_left & is_internal_arr & var_match_arr)
        user = jnp.any(in_right & is_internal_arr & var_match_arr)
        max_cut = max_split.at[v].get(mode='fill', fill_value=0).astype(jnp.int32)
        L_init_zero = jnp.int32(0)
        U_init_max = max_cut
        L_desc_from_zero = _walk_descendants(left_root, v, L_init_zero, is_rl=True)
        U_desc_from_max = _walk_descendants(right_root, v, U_init_max, is_rl=False)
        L_desc_from_anc = _walk_descendants(left_root, v, L_anc_inc, is_rl=True)
        U_desc_from_anc = _walk_descendants(right_root, v, U_anc_inc, is_rl=False)
        both = usel & user
        only_left = usel & ~user
        L_final = jnp.where(both, L_desc_from_zero,
                            jnp.where(only_left, L_desc_from_anc, L_anc_inc))
        U_final = jnp.where(both, U_desc_from_max,
                            jnp.where(only_left, U_anc_inc, U_desc_from_anc))
        return jnp.maximum(U_final - L_final + jnp.int32(1), 0)

    widths = jax.vmap(lambda k: jax.vmap(lambda v: width_for(k, v))(vs_all))(ks_all)
    n_goodvars = (widths > 0).sum(axis=-1)
    actual_var = var_tree.astype(jnp.int32)
    n_cutpoints_here = jnp.take_along_axis(widths, actual_var[:, None], axis=-1)[:, 0]

    log_n_goodvars = jnp.where(
        is_internal & (n_goodvars > 0),
        jnp.log(jnp.maximum(n_goodvars, 1).astype(jnp.float32)),
        jnp.float32(0.0),
    )
    log_n_cutpoints = jnp.where(
        is_internal & (n_cutpoints_here > 0),
        jnp.log(jnp.maximum(n_cutpoints_here, 1).astype(jnp.float32)),
        jnp.float32(0.0),
    )

    log_p = jnp.log(p_propose_grow)
    log_1mp = jnp.log1p(-p_propose_grow)
    pnt_contrib = jnp.where(is_internal, log_p, log_1mp)
    contrib = jnp.where(
        is_reachable,
        pnt_contrib - log_n_goodvars - log_n_cutpoints,
        jnp.float32(0.0),
    )
    return (
        np.asarray(contrib),
        np.asarray(is_reachable),
        np.asarray(is_internal),
        np.asarray(n_goodvars),
        np.asarray(n_cutpoints_here),
        np.asarray(log_p),
        np.asarray(log_1mp),
        np.asarray(p_propose_grow),
    )


# Recreate tree #126 from the diag.
ti = 126
rng = np.random.default_rng(20260515 + ti)
max_int = int(rng.integers(3, 12))
var, split = build_realistic_tree(rng, max_int)
n_int = int((split != 0).sum())
print(f"Tree #{ti}: n_internals={n_int}, max_int (target)={max_int}")
print()

(contrib_b, is_reach_b, is_int_b, ng_b, nc_b,
 log_p_b, log_1mp_b, p_propose) = bartz_per_node_contrib(var, split)

# Numpy_ref will give same per-position breakdown; just print bartz cols.
print(f"  pos  d  reach  internal  v   c   p_grow    log_p     log_1mp   ng  nc  contrib")
for k in range(HTS):
    depth = int(math.log2(k)) if k > 0 else -1
    reach_marker = "Y" if is_reach_b[k] else "."
    int_marker = "INT" if is_int_b[k] else "leaf"
    v = int(var[k]) if is_int_b[k] else -1
    c = int(split[k]) if is_int_b[k] else -1
    p_g = float(p_propose[k])
    print(f"  {k:3d} {depth:2d}    {reach_marker}      {int_marker:>4}  "
          f"{v:2d}  {c:2d}  {p_g:.4f}  "
          f"{float(log_p_b[k]):+.4f}  {float(log_1mp_b[k]):+.4f}  "
          f"{int(ng_b[k]):2d}  {int(nc_b[k]):2d}  "
          f"{float(contrib_b[k]):+.6f}")

total_b = float(contrib_b.sum())
print(f"\nBartz total: {total_b:+.6f}")

# Sum only reachable contributions
reach_sum = float(contrib_b[is_reach_b].sum())
print(f"Bartz total (reach mask applied): {reach_sum:+.6f}")
