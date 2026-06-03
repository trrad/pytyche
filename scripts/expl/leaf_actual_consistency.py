"""Check whether Stage B's `leaf_actual` carry equals
``traverse_forest(X, var_tree, final_split_tree)`` after a single perturb
sweep.

`_perturb_one_tree` doesn't return `leaf_actual` directly, but we can
probe it via the consistency identity:

    resid = full_partial - new_leaf_tree[leaf_actual]
    full_partial = resid_input + leaf_tree_input[pre_leaf_indices]

Therefore:

    resid + new_leaf_tree[leaf_actual] = full_partial.

If we substitute the CORRECT live leaves (`traverse_forest` of the final
split_tree) for ``leaf_actual``, the identity should still hold. If it
doesn't, ``leaf_actual`` inside `_perturb_one_tree` was wrong.

Specifically: build full_partial, then test

    resid_B + new_leaf_tree_B[traverse_forest_final] == full_partial.

If equal: leaf_actual == traverse_forest (Stage B's carry is correct).
If not:   leaf_actual differs from traverse_forest → Stage B has a bug.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
sys.path.insert(0, "/var/home/tim/projects/bartz-ref")

import jax.numpy as jnp
from jax import random

from bartz import mcmcstep
from bartz.grove import traverse_forest
from bartz.mcmcstep._step import _perturb_one_tree, step_perturb

DATA = Path(
    "/var/home/tim/projects/pytyche/runs/pratola-multiseed-2026-05-15"
    "/data/seed_20260513"
)
SEED = 20260513
NTREE = 200
MAXDEPTH = 6
SIGEST = 2.4049
WARM_SWEEPS = 100


def main():
    print("loading n=5000 Pratola data + binning...", flush=True)
    X_train = np.loadtxt(DATA / "x_train.txt").astype(np.float32)
    y_train = np.loadtxt(DATA / "y_train.txt").astype(np.float32)
    p = X_train.shape[1]
    numcut = 50
    X_pn = X_train.T
    quantile_edges = np.array(
        [np.linspace(X_pn[v].min(), X_pn[v].max(), numcut + 2)[1:-1]
         for v in range(p)]
    )
    X_int = np.empty_like(X_pn, dtype=np.uint8)
    for v in range(p):
        X_int[v] = np.digitize(X_pn[v], quantile_edges[v]).astype(np.uint8)

    state = mcmcstep.init(
        X=jnp.asarray(X_int),
        y=jnp.asarray(y_train),
        offset=jnp.float32(0.0),
        max_split=jnp.full(p, numcut + 1, jnp.uint32),
        num_trees=NTREE,
        p_nonterminal=jnp.full(MAXDEPTH - 1, 0.95),
        leaf_prior_cov_inv=jnp.float32(NTREE / 4.0),
        error_cov_df=3.0,
        error_cov_scale=SIGEST ** 2,
        min_points_per_leaf=jnp.int32(5),
        perturb_enabled=True,
    )
    state = replace(state, forest=replace(
        state.forest, pertalpha=jnp.full(NTREE, 0.5, jnp.float32)))

    print(f"warming via {WARM_SWEEPS} grow/prune sweeps for non-trivial "
          f"topology...", flush=True)
    warm_key = random.key(0xDEADBEEF)
    for _ in range(WARM_SWEEPS):
        k, warm_key = random.split(warm_key)
        state = mcmcstep.step(k, state)
    n_internal_per_tree = float(
        (state.forest.split_tree[:, 1:] != 0).sum() / NTREE
    )
    print(f"  warmed — avg internal nodes per tree: {n_internal_per_tree:.1f}",
          flush=True)

    print("running step_perturb (Stage B) once...", flush=True)
    perturb_key = random.key(0xBEEF1234)
    state_pre = state  # snapshot for full_partial reconstruction
    state_post = step_perturb(perturb_key, state)

    # Reconstruct full_partial per tree per point.
    # During _perturb_one_tree, the sequential tree_loop threads `resid`. So
    # the per-tree full_partial differs per tree. We can't simply reconstruct
    # it after the sweep. INSTEAD, we exploit the fact that the y-identity
    # must hold:
    #     y = offset + sum_t leaf_tree_post[t][leaf_indices_post[t][i]]
    #         + resid_post[i]
    # And `state.forest.leaf_indices` is set by step_perturb via a fresh
    # traverse_forest of the FINAL split_trees. So check this identity:
    print("checking y-consistency under final state...", flush=True)
    li_post = np.asarray(state_post.forest.leaf_indices)  # (ntree, n)
    leaf_post = np.asarray(state_post.forest.leaf_tree)  # (ntree, tree_size)
    resid_post = np.asarray(state_post.resid)
    y_check = (
        float(state_post.offset)
        + np.sum(np.take_along_axis(leaf_post, li_post, axis=1), axis=0)
        + resid_post
    )
    y_true = y_train.astype(np.float64)
    y_max_diff = np.abs(y_check - y_true).max()
    y_mean_diff = np.abs(y_check - y_true).mean()
    print(f"  max |y - reconstructed|: {y_max_diff:.4e}", flush=True)
    print(f"  mean |y - reconstructed|: {y_mean_diff:.4e}", flush=True)

    if y_max_diff > 1e-3:
        print(f"\n  >>> Y-IDENTITY VIOLATED — leaf_actual inside "
              f"`_perturb_one_tree` does NOT equal "
              f"`traverse_forest(final_split_tree)`. Stage B BUG localised.",
              flush=True)
        # Per-tree breakdown
        per_tree_contrib = np.take_along_axis(leaf_post, li_post, axis=1)
        # If we manually re-traverse using the same final split_tree, do we
        # get a different reconstruction?
        var_trees = state_post.forest.var_tree
        split_trees = state_post.forest.split_tree
        li_recompute = np.asarray(
            traverse_forest(state_post.X, var_trees, split_trees)
        )
        diff_cells = (li_recompute != li_post).sum()
        print(f"  leaf_indices_post vs recomputed: {diff_cells} cells "
              f"differ out of {li_post.size}", flush=True)
    else:
        print(f"\n  >>> Y-identity holds — leaf_actual is consistent with "
              f"final traversal. Bug must be elsewhere.", flush=True)


if __name__ == "__main__":
    main()
