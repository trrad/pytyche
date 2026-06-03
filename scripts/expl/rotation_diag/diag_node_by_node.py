"""Per-node bartz prior contribution for Case 5 to find where the diff is."""
from __future__ import annotations
import sys
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._state import make_p_nonterminal
from bartz.mcmcstep._moves import split_range
from bartz.grove import tree_depths

MAX_DEPTH = 5
HTS = 2 ** (MAX_DEPTH - 1)  # 16
NUM_VARS = 3
NUM_CUTS = 10
ALPHA = 0.95
BETA = 2.0

# Case 5
internals = [(1, 5, 1), (1, 3, 2), (2, 4, 3), (1, 2, 4), (3, 6, 5)]

var = np.zeros(HTS, dtype=np.uint8)
split = np.zeros(HTS, dtype=np.uint8)
for v, c, idx in internals:
    var[idx] = v
    split[idx] = c

var_j = jnp.asarray(var)
split_j = jnp.asarray(split)
max_split = jnp.full(NUM_VARS, NUM_CUTS, dtype=jnp.uint8)
p_nonterminal = make_p_nonterminal(MAX_DEPTH, ALPHA, BETA)
p_propose_grow = p_nonterminal[tree_depths(HTS)]

# Compute per-node widths for ALL vars (manually replicating width_for)
def in_subtree(root_val, hts):
    j = jnp.arange(hts, dtype=jnp.int32)
    d_max = max(0, (hts - 1).bit_length() - 1)
    mask = jnp.zeros(hts, dtype=bool)
    for k in range(d_max + 1):
        mask = mask | ((j >> k) == jnp.int32(root_val))
    return mask & (j > 0)


for k in range(1, HTS):
    if split[k] == 0:
        # Leaf
        continue
    print(f"\nNode k={k} (depth {int(np.log2(k))}, internal v={var[k]} c={split[k]}):")
    is_internal_arr = split_j != 0
    for v_ref in range(NUM_VARS):
        lo_anc, hi_anc = split_range(
            var_j, split_j, max_split, jnp.int32(k), jnp.int32(v_ref),
        )
        var_match = var_j.astype(jnp.int32) == v_ref
        in_left = in_subtree(2 * k, HTS)
        in_right = in_subtree(2 * k + 1, HTS)
        left_mask = in_left & is_internal_arr & var_match
        right_mask = in_right & is_internal_arr & var_match
        initial_r = 1 + max_split.at[v_ref].get(mode='fill', fill_value=0).astype(jnp.int32)
        split_i32 = split_j.astype(jnp.int32)
        max_left = jnp.max(split_i32, initial=0, where=left_mask)
        min_right = jnp.min(split_i32, initial=initial_r, where=right_mask)
        lo = jnp.maximum(lo_anc, max_left + 1)
        hi = jnp.minimum(hi_anc, min_right)
        width = jnp.maximum(hi - lo, 0)
        print(f"  v={v_ref}: lo_anc={int(lo_anc)}, hi_anc={int(hi_anc)}, "
              f"max_left={int(max_left)}, min_right={int(min_right)}, "
              f"lo={int(lo)}, hi={int(hi)}, width={int(width)}")

    # n_goodvars: count of vars with width > 0
    actual_var = int(var[k])
    print(f"  → bartz internal contribution at this node uses v={actual_var}, "
          f"width above is n_cutpoints")
