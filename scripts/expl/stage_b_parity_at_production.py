"""Stage A vs Stage B parity on the actual n=5000 Pratola fit config.

Loads the same data the n=5000 perturb cov90 fit uses, builds a state via
`mcmcstep.init` with gbart-matched config (num_trees=200, maxdepth=6,
min_points_per_leaf=5, sigest=2.4049, perturb_enabled=True), warms it
briefly via grow/prune so trees have realistic topology, then runs
`step_perturb` once with the live Stage B `_perturb_one_tree` and once with
the Stage A reference (extracted from commit 4253a6a). Compares per-tree
outputs.

The small-fixture parity test (TestStepPerturbStageBParityVsStageA) passes
at single-tree / n=500 / min_points_per_leaf=None. This script extends to
production-matched config to surface bugs that hide at small scale: large
num_trees + active minperbot + production data shape.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
sys.path.insert(0, "/var/home/tim/projects/bartz-ref")

from dataclasses import replace

import jax.numpy as jnp
from jax import random

from bartz import mcmcstep
from bartz.mcmcstep import _step as step_mod
from bartz.mcmcstep._step import step_perturb
from tests._stage_a_perturb_reference import _perturb_one_tree_stage_a_reference

DATA = Path(
    "/var/home/tim/projects/pytyche/runs/pratola-multiseed-2026-05-15"
    "/data/seed_20260513"
)
SEED = 20260513
N_TRAIN = 5000
NTREE = 200
MAXDEPTH = 6
SIGEST = 2.4049
WARM_SWEEPS = 20  # grow/prune sweeps to produce non-trivial tree topology


def main():
    print("loading n=5000 Pratola data...", flush=True)
    X_train = np.loadtxt(DATA / "x_train.txt").astype(np.float32)  # (n, p)
    y_train = np.loadtxt(DATA / "y_train.txt").astype(np.float32)
    print(f"  X{X_train.shape} y{y_train.shape}", flush=True)

    # bartz expects (p, n); also need integer-binned X (max_split per var).
    # Use a simple quantilize: 50 cuts per var (matches gbart's default
    # numcut). Numeric exactness vs gbart isn't critical for parity — we
    # just need a state both impls process identically.
    p = X_train.shape[1]
    numcut = 50
    X_pn = X_train.T  # (p, n)
    quantile_edges = np.array(
        [np.linspace(X_pn[v].min(), X_pn[v].max(), numcut + 2)[1:-1]
         for v in range(p)]
    )  # (p, numcut)
    X_int = np.empty_like(X_pn, dtype=np.uint8)
    for v in range(p):
        X_int[v] = np.digitize(X_pn[v], quantile_edges[v]).astype(np.uint8)
    max_split = jnp.full(p, numcut + 1, jnp.uint32)

    print(f"  binned X dtype={X_int.dtype} max={X_int.max()}", flush=True)
    print(f"building init state — num_trees={NTREE}, maxdepth={MAXDEPTH}, "
          f"min_points_per_leaf=5...", flush=True)

    state = mcmcstep.init(
        X=jnp.asarray(X_int),
        y=jnp.asarray(y_train),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=NTREE,
        p_nonterminal=jnp.full(MAXDEPTH - 1, 0.95),
        leaf_prior_cov_inv=jnp.float32(NTREE / 4.0),
        error_cov_df=3.0,
        error_cov_scale=SIGEST ** 2,
        min_points_per_leaf=jnp.int32(5),
        perturb_enabled=True,
    )
    # Set a non-trivial pertalpha so the propose window is non-degenerate.
    state = replace(
        state,
        forest=replace(
            state.forest,
            pertalpha=jnp.full(NTREE, 0.5, jnp.float32),
        ),
    )

    # Warm the chain via grow/prune so trees have realistic topology.
    print(f"warming via {WARM_SWEEPS} grow/prune sweeps...", flush=True)
    warm_key = random.key(0xDEADBEEF)
    for i in range(WARM_SWEEPS):
        k, warm_key = random.split(warm_key)
        state = mcmcstep.step(k, state)
    print(f"  warmed — avg internal nodes per tree: "
          f"{float((state.forest.split_tree[:, 1:] != 0).sum() / NTREE):.1f}",
          flush=True)

    # Run step_perturb ONCE under Stage B (live).
    print("step_perturb (Stage B current)...", flush=True)
    perturb_key = random.key(0xBEEF1234)
    out_b = step_perturb(perturb_key, state)
    out_b_split = np.asarray(out_b.forest.split_tree).copy()
    out_b_leaf = np.asarray(out_b.forest.leaf_tree).copy()
    out_b_resid = np.asarray(out_b.resid).copy()
    out_b_acc = np.asarray(out_b.forest.perturb_accept_count).copy()
    out_b_prop = np.asarray(out_b.forest.perturb_proposal_count).copy()

    # Run step_perturb ONCE under Stage A reference via monkey-patch.
    print("step_perturb (Stage A reference, monkey-patched)...", flush=True)
    original = step_mod._perturb_one_tree
    step_mod._perturb_one_tree = _perturb_one_tree_stage_a_reference
    try:
        out_a = step_perturb(perturb_key, state)
        out_a_split = np.asarray(out_a.forest.split_tree).copy()
        out_a_leaf = np.asarray(out_a.forest.leaf_tree).copy()
        out_a_resid = np.asarray(out_a.resid).copy()
        out_a_acc = np.asarray(out_a.forest.perturb_accept_count).copy()
        out_a_prop = np.asarray(out_a.forest.perturb_proposal_count).copy()
    finally:
        step_mod._perturb_one_tree = original

    # Compare.
    print("\n=== PARITY CHECK ===", flush=True)
    print(f"  proposal_count delta: Stage A sum={out_a_prop.sum()}  "
          f"Stage B sum={out_b_prop.sum()}", flush=True)
    print(f"  accept_count delta:   Stage A sum={out_a_acc.sum()}  "
          f"Stage B sum={out_b_acc.sum()}", flush=True)

    split_max_abs = np.abs(out_a_split.astype(int)
                           - out_b_split.astype(int)).max()
    split_diff_cells = (out_a_split != out_b_split).sum()
    leaf_max_abs = np.abs(out_a_leaf - out_b_leaf).max()
    leaf_max_rel = np.abs(out_a_leaf - out_b_leaf).max() / (
        np.abs(out_a_leaf).max() + 1e-12)
    resid_max_abs = np.abs(out_a_resid - out_b_resid).max()
    resid_max_rel = np.abs(out_a_resid - out_b_resid).max() / (
        np.abs(out_a_resid).max() + 1e-12)

    print(f"  split_tree   max_abs_diff={split_max_abs}  "
          f"diff_cells={split_diff_cells} / {out_a_split.size}",
          flush=True)
    print(f"  leaf_tree    max_abs_diff={leaf_max_abs:.4e}  "
          f"max_rel_diff={leaf_max_rel:.4e}",
          flush=True)
    print(f"  resid        max_abs_diff={resid_max_abs:.4e}  "
          f"max_rel_diff={resid_max_rel:.4e}",
          flush=True)

    if split_max_abs > 0:
        # Localise: which trees diverge?
        per_tree_diff = (out_a_split != out_b_split).sum(axis=1)
        diverging = np.nonzero(per_tree_diff)[0]
        print(f"\n  split_tree diverged on {len(diverging)}/{NTREE} trees",
              flush=True)
        for t in diverging[:5]:
            n_internal = int((out_a_split[t, 1:] != 0).sum())
            print(f"    tree {t}: {per_tree_diff[t]} cells differ "
                  f"(internal nodes: {n_internal})", flush=True)

    if (split_max_abs > 0 or leaf_max_abs > 1e-3 or resid_max_abs > 1e-3):
        print("\n  >>> STAGE B DIVERGES FROM STAGE A AT PRODUCTION CONFIG.",
              flush=True)
    else:
        print("\n  >>> Stage B matches Stage A (within FP tol) at production "
              "config.", flush=True)


if __name__ == "__main__":
    main()
