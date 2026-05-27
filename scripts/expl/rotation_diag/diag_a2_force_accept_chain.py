"""Phase A2 diagnostic: 50-step force-accept-only chain.

Walk a chain through 50 successive force-accepted non-local moves
and track the global state invariant
``y == offset + sum_t leaf_tree[t][leaf_indices[t][i]] + resid[i]``
after each step. If the residual grows over time, there's an
O(epsilon)-per-step compounding bug in accept_move_and_sample_leaves.

Run from /var/home/tim/projects/bartz-ref:
    PYTHONPATH=src python /tmp/diag_a2_force_accept_chain.py
"""
from __future__ import annotations

import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from bartz.grove import traverse_forest
from bartz.mcmcstep import init
from bartz.mcmcstep._moves import propose_moves
from bartz.mcmcstep._step import (
    accept_moves_final_stage,
    accept_moves_parallel_stage,
    accept_moves_sequential_stage,
)

_N = 200
_P = 5
_NUM_TREES = 10
_DEPTH = 4
_NUMCUT = 10
_STEPS = 50


def make_state():
    seed_key = random.key(20260514)
    sub = random.split(seed_key, 2)
    X = random.randint(sub[0], (_P, _N), 0, _NUMCUT + 1, jnp.uint32)
    y = random.normal(sub[1], (_N,))
    max_split = jnp.full(_P, _NUMCUT + 1, jnp.uint32)
    cov_corr_id = jnp.eye(_P, dtype=jnp.float32)
    state = init(
        X=X,
        y=y,
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=_NUM_TREES,
        p_nonterminal=jnp.full(_DEPTH - 1, 0.9),
        leaf_prior_cov_inv=jnp.float32(_NUM_TREES),
        error_cov_df=2.0,
        error_cov_scale=2.0,
        rotate_prob=0.2,
        perturb_cv_prob=0.2,
        cov_correlation=cov_corr_id,
    )
    # Hand-inject the known depth-3 rotatable tree at tree[0].
    var_tree = jnp.zeros_like(state.forest.var_tree)
    split_tree = jnp.zeros_like(state.forest.split_tree)
    var_tree = var_tree.at[0, 1].set(0).at[0, 2].set(1)
    split_tree = split_tree.at[0, 1].set(5).at[0, 2].set(4)
    leaf_indices = traverse_forest(state.X, var_tree, split_tree)
    return replace(
        state,
        forest=replace(
            state.forest,
            var_tree=var_tree,
            split_tree=split_tree,
            leaf_indices=leaf_indices,
        ),
    )


def implied_y(state):
    return (
        float(state.offset)
        + np.sum(
            np.asarray(state.forest.leaf_tree)[
                np.arange(_NUM_TREES)[:, None],
                np.asarray(state.forest.leaf_indices),
            ],
            axis=0,
        )
        + np.asarray(state.resid)
    )


def force_accept_step(state, move_type, key):
    base = propose_moves(key, state.forest)
    # Force tree 0 to the requested non-local move, force-accept.
    move_type_full = base.move_type.at[0].set(jnp.uint8(move_type))
    logu_full = base.logu.at[0].set(jnp.float32(-1e9))
    allowed_full = base.allowed.at[0].set(jnp.bool_(True))
    moves = replace(
        base, move_type=move_type_full, logu=logu_full, allowed=allowed_full
    )
    pso = accept_moves_parallel_stage(random.fold_in(key, 7), state, moves)
    bart, moves2 = accept_moves_sequential_stage(pso)
    new_state = accept_moves_final_stage(
        bart, moves2, pso.pre_move_leaf_indices
    )
    return new_state, bool(pso.moves.allowed[0])


def main(move_type: int):
    state = make_state()
    y0 = implied_y(state)
    residuals = []
    allowed_counts = 0
    for i in range(_STEPS):
        key = random.fold_in(random.key(20260514), i)
        state, allowed = force_accept_step(state, move_type, key)
        allowed_counts += int(allowed)
        y_now = implied_y(state)
        res = float(np.max(np.abs(y_now - y0)))
        residuals.append(res)
    print(f"--- move_type={move_type}, {_STEPS} steps, allowed={allowed_counts}/{_STEPS}")
    arr = np.array(residuals)
    print(f"  initial max|y_now - y0| = {arr[0]:.3e}")
    print(f"  final   max|y_now - y0| = {arr[-1]:.3e}")
    print(f"  max over chain          = {arr.max():.3e}")
    print(f"  median                  = {float(np.median(arr)):.3e}")
    print(f"  first-10 trajectory     = {arr[:10]}")
    print(f"  last-10 trajectory      = {arr[-10:]}")
    # Pass criterion: residual should stay at float32 precision (~1e-6 to 1e-5)
    # over 50 steps. Any growth toward 1e-3 or larger = compounding bug.
    if arr.max() > 1e-3:
        print(f"  ❌ FAIL: residual exceeded 1e-3 — compounding bookkeeping bug")
        return 1
    print(f"  ✓ pass: residual bounded at float32 precision")
    return 0


if __name__ == "__main__":
    rc1 = main(move_type=2)
    rc2 = main(move_type=3)
    sys.exit(rc1 or rc2)
