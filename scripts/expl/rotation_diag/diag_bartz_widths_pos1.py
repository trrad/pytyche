"""Dump bartz's per-(position, var) width at all positions of tree #191.
Identify which variables bartz incorrectly thinks have admissible cuts."""
from __future__ import annotations

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._moves import split_range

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


def bartz_widths_at(var_np, split_np, k, v_target):
    """Replicate bartz's width_for(k, v) exactly. Return components for
    inspection."""
    var_tree = jnp.asarray(var_np)
    split_tree = jnp.asarray(split_np)
    max_split = jnp.full(P, NUM_CUTS, dtype=jnp.uint8)
    j_arr = jnp.arange(HTS, dtype=jnp.int32)
    d_max_levels = max(0, (HTS - 1).bit_length() - 1)
    in_subtree_mat = jnp.zeros((HTS, HTS), dtype=bool)
    for shift in range(d_max_levels + 1):
        shifted = (j_arr >> shift)[None, :]
        rs = jnp.arange(HTS, dtype=jnp.int32)[:, None]
        in_subtree_mat = in_subtree_mat | (shifted == rs)
    in_subtree_mat = in_subtree_mat & (j_arr[None, :] > 0)

    split_i32 = split_tree.astype(jnp.int32)
    v = jnp.int32(v_target)
    kk = jnp.int32(k)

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

    lo_anc, hi_anc = split_range(var_tree, split_tree, max_split, kk, v)
    L_anc_inc = lo_anc
    U_anc_inc = hi_anc - jnp.int32(1)
    var_match_arr = var_tree.astype(jnp.int32) == v
    is_internal_arr = split_tree != 0
    left_root = 2 * kk
    right_root = 2 * kk + 1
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
    width = jnp.maximum(U_final - L_final + jnp.int32(1), 0)
    return {
        "lo_anc": int(lo_anc), "hi_anc": int(hi_anc),
        "L_anc_inc": int(L_anc_inc), "U_anc_inc": int(U_anc_inc),
        "usel": bool(usel), "user": bool(user),
        "L_desc_from_zero": int(L_desc_from_zero),
        "U_desc_from_max": int(U_desc_from_max),
        "L_desc_from_anc": int(L_desc_from_anc),
        "U_desc_from_anc": int(U_desc_from_anc),
        "L_final": int(L_final), "U_final": int(U_final),
        "width": int(width),
    }


ti = 191
rng = np.random.default_rng(20260515 + ti)
max_int = int(rng.integers(3, 12))
var, split = build_realistic_tree(rng, max_int)
print(f"Tree #{ti}: n_internals={int((split != 0).sum())}")
print(f"  Internals (pos, v_0based, c):")
for k in range(1, HTS):
    if split[k] != 0:
        print(f"    pos={k:>2} v={int(var[k])} c={int(split[k])}")
print()

# Focus on root (pos 1), per-var.
k = 1
print(f"=== Bartz width_for(pos={k}, v) breakdown ===")
for v in range(P):
    info = bartz_widths_at(var, split, k, v)
    print(f"\n  v={v}:")
    for kk, vv in info.items():
        print(f"    {kk}: {vv}")

# Also dump pos 2 and pos 3 for comparison.
for k in [2, 3, 4, 7]:
    print(f"\n=== Bartz width_for(pos={k}, v) ===")
    for v in range(P):
        info = bartz_widths_at(var, split, k, v)
        print(f"  v={v}: usel={info['usel']} user={info['user']} "
              f"L_anc={info['L_anc_inc']} U_anc={info['U_anc_inc']} "
              f"L_from_zero={info['L_desc_from_zero']} U_from_max={info['U_desc_from_max']} "
              f"L_from_anc={info['L_desc_from_anc']} U_from_anc={info['U_desc_from_anc']} "
              f"-> L={info['L_final']} U={info['U_final']} width={info['width']}")
