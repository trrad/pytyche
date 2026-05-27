"""Confirm the stale-counts leaf-draw bug.

Setup:
1. Build a state with one tree containing a rotation pivot.
2. Compute pre-rotation per-leaf counts (n_j_PRE).
3. Apply rotation (kernel), get post-rotation tree.
4. Compute post-rotation per-leaf counts (n_j_POST).
5. For each leaf position j where n_j_PRE != n_j_POST, the bartz leaf-draw
   posterior parameters are wrong.
6. Quantify: compute the var_post[j]_BARTZ (using PRE) vs var_post[j]_CORRECT
   (using POST). Report ratio of standard deviations.

This is a STATIC diagnostic — we don't run the chain. We just verify that
the precompute uses pre-rotation counts and quantify the discrepancy.
"""
from __future__ import annotations

import sys
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._rotate import _rotate_at_pivot_jax

HTS = 32
TREE_SIZE = 64
P = 4
N_OBS = 2000
SIGMA = 0.32
TAU = 0.5
NUM_CUTS = 10
N_FIXTURES = 50

rng_global = np.random.default_rng(20260515)


def gen_random_tree(rng, n_internals):
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.integers(0, P)
    split[1] = rng.integers(1, NUM_CUTS + 1)
    cnt = 1
    while cnt < n_internals:
        leaves = [i for i in range(2, HTS)
                  if split[i // 2] != 0 and split[i] == 0]
        if not leaves:
            break
        pos = rng.choice(leaves)
        var[pos] = rng.integers(0, P)
        split[pos] = rng.integers(1, NUM_CUTS + 1)
        cnt += 1
    return var, split


def assign_leaves(var, split, X):
    n = X.shape[0]
    hts = var.shape[0]
    pos = np.ones(n, dtype=np.int32)
    while True:
        in_internal = pos < hts
        active_idx = np.where(in_internal)[0]
        if active_idx.size == 0:
            break
        still_internal = (split[pos[active_idx]] != 0)
        active_idx = active_idx[still_internal]
        if active_idx.size == 0:
            break
        for i in active_idx:
            p = pos[i]
            v_p = var[p]
            c_p = split[p]
            pos[i] = 2 * p + (1 if X[i, v_p] >= c_p else 0)
    return pos


def counts_per_leaf(leaf_idx, tree_size):
    n = np.zeros(tree_size, dtype=np.int32)
    for i in leaf_idx:
        n[i] += 1
    return n


def var_post(n_j, sigma, tau):
    """Correct posterior variance for leaf with n_j obs."""
    return sigma**2 * tau**2 / (sigma**2 + n_j * tau**2)


def main():
    print(f"Leaf-draw bias test: {N_FIXTURES} fixtures, n={N_OBS}, "
          f"σ={SIGMA}, τ={TAU}")
    print()

    rotate_fn = jax.jit(_rotate_at_pivot_jax)
    max_split_jax = jnp.full(P, NUM_CUTS, dtype=jnp.uint8)

    X = rng_global.uniform(0, 10, size=(N_OBS, P)).astype(np.float32)

    # Stats across fixtures
    affected_positions_per_fixture = []
    std_ratio_bartz_correct = []  # bartz_std / correct_std per affected position
    n_pre_for_affected = []
    n_post_for_affected = []

    for fi in range(N_FIXTURES):
        rng = np.random.default_rng(20260515 + fi)
        n_int = int(rng.integers(3, 9))
        var, split = gen_random_tree(rng, n_int)
        pivots = [i for i in range(2, HTS) if split[i] != 0]
        if not pivots:
            continue
        pivot = int(rng.choice(pivots))

        pre_idx = assign_leaves(var, split, X)
        n_pre = counts_per_leaf(pre_idx, TREE_SIZE)

        # Force-allowed rotation (seed=0)
        nv, ns, _, ok, _ = rotate_fn(
            jnp.asarray(var), jnp.asarray(split),
            jnp.int32(pivot), max_split_jax, jax.random.key(0),
        )
        if not bool(ok):
            continue
        nv_np = np.asarray(nv)
        ns_np = np.asarray(ns)
        post_idx = assign_leaves(nv_np[:HTS], ns_np[:HTS], X)
        n_post = counts_per_leaf(post_idx, TREE_SIZE)

        # Find positions where n_PRE != n_POST AND at least one is nonzero
        affected = (n_pre != n_post) & ((n_pre > 0) | (n_post > 0))
        n_affected = int(affected.sum())
        if n_affected == 0:
            continue
        affected_positions_per_fixture.append(n_affected)

        for j in np.where(affected)[0]:
            np_j = n_pre[j]
            npo_j = n_post[j]
            # Bartz uses n_j_PRE
            var_bartz = var_post(np_j, SIGMA, TAU)
            # Correct uses n_j_POST
            var_correct = var_post(npo_j, SIGMA, TAU)
            std_bartz = np.sqrt(var_bartz)
            std_correct = np.sqrt(var_correct)
            std_ratio_bartz_correct.append(std_bartz / std_correct)
            n_pre_for_affected.append(np_j)
            n_post_for_affected.append(npo_j)

    print(f"=== AGGREGATE ===")
    print(f"  fixtures analyzed: {len(affected_positions_per_fixture)}")
    if not affected_positions_per_fixture:
        return
    print(f"  affected positions per fixture: "
          f"mean={np.mean(affected_positions_per_fixture):.1f} "
          f"max={max(affected_positions_per_fixture)}")
    print(f"  total affected positions: {len(std_ratio_bartz_correct)}")

    ratios = np.asarray(std_ratio_bartz_correct)
    print(f"\n  std_BARTZ / std_CORRECT (>1 means bartz is too wide, <1 too tight):")
    print(f"    mean={ratios.mean():.4f}  median={np.median(ratios):.4f}")
    print(f"    min={ratios.min():.4f}  max={ratios.max():.4f}")
    bins = [0.1, 0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 2.0, 5.0]
    for lo, hi in zip(bins[:-1], bins[1:]):
        n = ((ratios >= lo) & (ratios < hi)).sum()
        print(f"    {lo:.2f} <= ratio < {hi:.2f}: {n} ({100*n/len(ratios):.1f}%)")
    n_too_wide = (ratios > 1.05).sum()
    n_too_tight = (ratios < 0.95).sum()
    n_close = ((ratios >= 0.95) & (ratios <= 1.05)).sum()
    print(f"\n  Summary by direction:")
    print(f"    bartz too WIDE (>5% off):   {n_too_wide}/{len(ratios)} "
          f"({100*n_too_wide/len(ratios):.1f}%)")
    print(f"    bartz too TIGHT (>5% off):  {n_too_tight}/{len(ratios)} "
          f"({100*n_too_tight/len(ratios):.1f}%)")
    print(f"    close to correct (<5% off): {n_close}/{len(ratios)} "
          f"({100*n_close/len(ratios):.1f}%)")

    # Worst cases
    print(f"\n=== TOP 5 WORST 'too tight' ===")
    worst_tight = np.argsort(ratios)[:5]
    for i in worst_tight:
        print(f"  n_pre={n_pre_for_affected[i]} n_post={n_post_for_affected[i]} "
              f"ratio={ratios[i]:.4f}")
    print(f"\n=== TOP 5 WORST 'too wide' ===")
    worst_wide = np.argsort(-ratios)[:5]
    for i in worst_wide:
        print(f"  n_pre={n_pre_for_affected[i]} n_post={n_post_for_affected[i]} "
              f"ratio={ratios[i]:.4f}")


if __name__ == "__main__":
    main()
