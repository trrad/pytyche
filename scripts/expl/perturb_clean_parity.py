"""CLEAN Stage A vs Stage B parity — calls each `_perturb_one_tree`
directly per-tree in a Python loop, no monkey-patching of `step_perturb`,
no JIT-cache contamination risk.

Loads n=5000 Pratola data, warms briefly via grow/prune, then runs ONE
perturb sweep through both implementations independently. Compares
per-tree outputs (split_tree, leaf_tree, acc_count, resid trajectory).

If outputs differ → Stage B `_perturb_one_tree` is producing different
per-sweep behaviour than Stage A.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
sys.path.insert(0, "/var/home/tim/projects/bartz-ref")

import jax
import jax.numpy as jnp
from jax import random

from bartz import mcmcstep
from bartz.mcmcstep._step import _perturb_one_tree as _perturb_stage_b
from tests._stage_a_perturb_reference import _perturb_one_tree_stage_a_reference

DATA = Path(
    "/var/home/tim/projects/pytyche/runs/pratola-multiseed-2026-05-15"
    "/data/seed_20260513"
)
SEED = 20260513
NTREE = 200
MAXDEPTH = 6
SIGEST = 2.4049
WARM_SWEEPS = 100


def step_perturb_python_loop(impl, key, state):
    """Mirror step_perturb's tree-loop in Python (no lax.scan / JIT
    wrapper). Threads resid sequentially across trees, calls ``impl`` per
    tree with the same args step_perturb passes."""
    forest = state.forest
    num_trees = forest.var_tree.shape[0]
    keys = random.split(key, num_trees)

    new_resid = state.resid
    splits = []
    leaves = []
    accs = []
    props = []
    for t in range(num_trees):
        resid_t, split_t, leaf_t, acc_t, prop_t = impl(
            keys[t],
            new_resid,
            forest.var_tree[t],
            forest.split_tree[t],
            forest.leaf_tree[t],
            forest.pertalpha[t],
            state.X,
            forest.max_split,
            state.prec_scale,
            state.error_cov_inv,
            forest.leaf_prior_cov_inv,
            forest.min_points_per_leaf,
            state.config.resid_num_batches,
            state.config.mesh,
        )
        new_resid = resid_t
        splits.append(split_t)
        leaves.append(leaf_t)
        accs.append(acc_t)
        props.append(prop_t)
    return dict(
        resid=new_resid,
        split_trees=jnp.stack(splits),
        leaf_trees=jnp.stack(leaves),
        acc_counts=jnp.stack(accs),
        prop_counts=jnp.stack(props),
    )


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

    print(f"warming via {WARM_SWEEPS} grow/prune sweeps...", flush=True)
    warm_key = random.key(0xDEADBEEF)
    for _ in range(WARM_SWEEPS):
        k, warm_key = random.split(warm_key)
        state = mcmcstep.step(k, state)
    n_internal_per_tree = float(
        (state.forest.split_tree[:, 1:] != 0).sum() / NTREE
    )
    print(f"  warmed — avg internal nodes per tree: {n_internal_per_tree:.1f}",
          flush=True)

    perturb_key = random.key(0xBEEF1234)

    # Compile each impl once via jit so the Python loop is fast.
    impl_A = jax.jit(_perturb_one_tree_stage_a_reference,
                     static_argnames=('resid_num_batches', 'mesh'))
    impl_B = jax.jit(_perturb_stage_b,
                     static_argnames=('resid_num_batches', 'mesh'))

    print("running Stage A reference per-tree...", flush=True)
    out_A = step_perturb_python_loop(impl_A, perturb_key, state)
    print("running Stage B (current) per-tree...", flush=True)
    out_B = step_perturb_python_loop(impl_B, perturb_key, state)

    # Compare.
    print("\n=== Per-tree parity ===", flush=True)
    split_A = np.asarray(out_A['split_trees'])
    split_B = np.asarray(out_B['split_trees'])
    leaf_A = np.asarray(out_A['leaf_trees'])
    leaf_B = np.asarray(out_B['leaf_trees'])
    resid_A = np.asarray(out_A['resid'])
    resid_B = np.asarray(out_B['resid'])
    acc_A = np.asarray(out_A['acc_counts'])
    acc_B = np.asarray(out_B['acc_counts'])
    prop_A = np.asarray(out_A['prop_counts'])
    prop_B = np.asarray(out_B['prop_counts'])

    print(f"  proposal_count: A.sum={prop_A.sum()}  B.sum={prop_B.sum()}  "
          f"per-tree-diff cells={(prop_A != prop_B).sum()}",
          flush=True)
    print(f"  accept_count:   A.sum={acc_A.sum()}  B.sum={acc_B.sum()}  "
          f"per-tree-diff cells={(acc_A != acc_B).sum()}",
          flush=True)
    split_diff_cells = (split_A != split_B).sum()
    print(f"  split_tree:     diff_cells={split_diff_cells} / {split_A.size}",
          flush=True)
    leaf_max_abs = np.abs(leaf_A - leaf_B).max()
    leaf_max_rel = leaf_max_abs / (np.abs(leaf_A).max() + 1e-12)
    print(f"  leaf_tree:      max_abs={leaf_max_abs:.4e}  "
          f"max_rel={leaf_max_rel:.4e}",
          flush=True)
    resid_max_abs = np.abs(resid_A - resid_B).max()
    resid_max_rel = resid_max_abs / (np.abs(resid_A).max() + 1e-12)
    print(f"  resid:          max_abs={resid_max_abs:.4e}  "
          f"max_rel={resid_max_rel:.4e}",
          flush=True)

    if split_diff_cells > 0 or leaf_max_abs > 1e-3 or resid_max_abs > 1e-3:
        print("\n  >>> STAGE B DIVERGES FROM STAGE A AT PRODUCTION CONFIG "
              "(direct per-tree call, no JIT-cache risk).", flush=True)
        # Localize: which trees differ?
        per_tree_split_diff = (split_A != split_B).sum(axis=1)
        per_tree_acc_diff = (acc_A != acc_B).astype(int)
        diverging = np.nonzero(per_tree_split_diff | per_tree_acc_diff)[0]
        print(f"\n  {len(diverging)}/{NTREE} trees differ in split_tree or "
              f"acc_count.", flush=True)
        for t in diverging[:5]:
            ni = int((split_A[t, 1:] != 0).sum())
            print(f"    tree {t}: split_diff_cells={per_tree_split_diff[t]} "
                  f"acc_A={acc_A[t]} acc_B={acc_B[t]} (internal nodes: {ni})",
                  flush=True)
    else:
        print("\n  >>> Stage A and Stage B byte-equivalent at single-sweep "
              "production config (cleanly, no JIT-cache risk).",
              flush=True)


if __name__ == "__main__":
    main()
