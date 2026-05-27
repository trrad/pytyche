"""Diagnose whether accepted rotations meaningfully restructure trees,
or are near no-ops.

Hypothesis: Pratola's accepted rotations unlock subsequent grow/prune
acceptance (his combined accept rate goes from 4% baseline to 25% with
rotation, implying b/d alone must also go up ~6×). Our accepted
rotations actively LOWER g+p accept (6.8% → 4.4%). So either:

(a) Our accepted rotations are degenerate / near-identity (kernel
    produces a different proposal than Pratola's would). Subsequent
    g+p sees nearly the same tree, no new exploration.
(b) Our accepted rotations DO change structure but in a way that's
    biased against good g+p targets.

This script captures per-rotation-accept metrics:
- Hamming distance var_tree pre vs post (positions where var changed).
- Hamming distance split_tree pre vs post.
- Fraction of obs whose leaf_index changed (rotation should reshuffle
  observations across leaves).
- Whether the rotation was "same-var" (Pratola §4.3 fast path) or
  "general path" — same-var rotations are structurally trivial.

Output: histograms of these metrics across many accepted rotations.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from dataclasses import replace

from bartz.mcmcstep import init
from bartz.mcmcstep._moves import propose_moves
from bartz.mcmcstep._step import (
    accept_moves_parallel_stage,
    accept_moves_sequential_stage,
    accept_moves_final_stage,
    step_error_cov_inv,
)


N = 5000
P = 10
NUMCUT = 100
NUM_TREES = 200
N_STEPS = 200  # short — we want to see early-chain rotations too

# Friedman setup (full Pratola scale)
def friedman(X):
    return (
        10.0 * jnp.sin(jnp.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
    )


seed_key = random.key(20260513)
sub = random.split(seed_key, 2)
X_np = np.asarray(random.uniform(sub[0], (N, P))).astype(np.float32)
X_uint_np = (X_np * NUMCUT).astype(np.uint32).T  # bartz wants (p, n)
y_signal = np.asarray(friedman(jnp.asarray(X_np))).astype(np.float32)
noise = np.asarray(random.normal(sub[1], (N,))).astype(np.float32) * np.sqrt(0.1)
y_np = y_signal + noise
cov_corr_np = np.eye(P, dtype=np.float32)

ROTATE_PROB = 0.2
PERTURB_CV_PROB = 0.0


def fresh_state():
    kw = dict(
        X=jnp.asarray(X_uint_np),
        y=jnp.asarray(y_np),
        offset=jnp.float32(y_np.mean()),
        max_split=jnp.full(P, NUMCUT + 1, jnp.uint32),
        num_trees=NUM_TREES,
        p_nonterminal=jnp.full(4, 0.9),
        leaf_prior_cov_inv=jnp.float32(NUM_TREES),
        error_cov_df=2.0,
        error_cov_scale=2.0,
        min_points_per_leaf=5,
        rotate_prob=ROTATE_PROB,
        perturb_cv_prob=PERTURB_CV_PROB,
        cov_correlation=jnp.asarray(cov_corr_np),
    )
    return init(**kw)


def step_with_diag(state, key):
    """Like step_trees + step_error_cov_inv but exposing per-tree
    acc and move_type for accepted rotations."""
    k1, k2, k3 = random.split(key, 3)

    # Propose
    moves = propose_moves(
        k1, state.forest,
        rotate_prob=ROTATE_PROB, perturb_cv_prob=PERTURB_CV_PROB,
    )
    # Snapshot pre-move per-tree state. We compare against post-move
    # below to compute structure-change metrics for rotation-accepted trees.
    pre_var_tree = state.forest.var_tree
    pre_split_tree = state.forest.split_tree
    pre_leaf_indices = state.forest.leaf_indices

    pso = accept_moves_parallel_stage(k2, state, moves)
    bart, moves_post = accept_moves_sequential_stage(pso)
    new_state = accept_moves_final_stage(
        bart, moves_post, pso.pre_move_leaf_indices
    )
    # Sample new error_cov_inv to complete the BART step (otherwise the
    # chain is non-standard).
    new_state = step_error_cov_inv(k3, new_state)

    # Per-tree diagnostics for rotation acceptance.
    is_rot_acc = moves_post.acc & (moves_post.move_type == 2)
    # Structural changes per tree.
    var_changed = (pre_var_tree != new_state.forest.var_tree).sum(axis=-1)  # (num_trees,)
    split_changed = (pre_split_tree != new_state.forest.split_tree).sum(axis=-1)
    leaf_idx_changed_frac = (
        pre_leaf_indices != new_state.forest.leaf_indices
    ).mean(axis=-1)

    return new_state, (
        is_rot_acc,
        var_changed,
        split_changed,
        leaf_idx_changed_frac,
        moves_post.move_type,  # for sanity
    )


def run_chain(state_init, key, n_steps):
    keys = random.split(key, n_steps)
    final, diag = lax.scan(step_with_diag, state_init, keys)
    return final, diag


run_chain_jit = jax.jit(run_chain, static_argnums=(2,))

print(f"Running chain ({N_STEPS} steps)...", flush=True)
state_init = fresh_state()
print(f"  initial state built", flush=True)
final, (is_rot_acc, var_changed, split_changed, leaf_idx_changed_frac, move_type) = run_chain_jit(
    state_init, random.key(42), N_STEPS,
)

is_rot_acc = np.asarray(is_rot_acc)  # (n_steps, num_trees)
var_changed = np.asarray(var_changed)
split_changed = np.asarray(split_changed)
leaf_idx_changed_frac = np.asarray(leaf_idx_changed_frac)
move_type = np.asarray(move_type)

# Mask: only consider (step, tree) pairs where rotation was accepted.
rot_acc_mask = is_rot_acc.flatten()
var_acc = var_changed.flatten()[rot_acc_mask]
split_acc = split_changed.flatten()[rot_acc_mask]
leaf_acc = leaf_idx_changed_frac.flatten()[rot_acc_mask]

print(f"\nTotal rotation accepts: {rot_acc_mask.sum()}")
print(f"Total tree-step pairs: {is_rot_acc.size}")
print(f"Rotation accept rate (per tree-step): {rot_acc_mask.mean():.4f}")
print(
    f"Rotation proposals per step: {(move_type == 2).sum(axis=1).mean():.1f} / {NUM_TREES}"
)

print(f"\n=== Structural changes on ACCEPTED rotations ===")
print(f"\n  var_tree positions that changed (out of {2**(4-1)}):")
print(f"    min: {var_acc.min()}, median: {np.median(var_acc):.1f}, max: {var_acc.max()}, mean: {var_acc.mean():.2f}")
print(f"    distribution: {np.bincount(var_acc.astype(int))}")

print(f"\n  split_tree positions that changed:")
print(f"    min: {split_acc.min()}, median: {np.median(split_acc):.1f}, max: {split_acc.max()}, mean: {split_acc.mean():.2f}")
print(f"    distribution: {np.bincount(split_acc.astype(int))}")

print(f"\n  Fraction of observations whose leaf_index changed:")
print(f"    min: {leaf_acc.min():.4f}, median: {np.median(leaf_acc):.4f}, max: {leaf_acc.max():.4f}, mean: {leaf_acc.mean():.4f}")
print(f"    quartiles: {np.percentile(leaf_acc, [10, 25, 50, 75, 90])}")

# How many accepted rotations are "near no-ops"?
near_noop_count = (leaf_acc < 0.01).sum()
print(f"\n  Near no-op rotations (leaf-index change < 1%): {near_noop_count} / {len(leaf_acc)} ({100*near_noop_count/max(len(leaf_acc),1):.1f}%)")

trivial_var = (var_acc == 0).sum()
print(f"  var_tree-identity rotations (no var positions changed): {trivial_var} / {len(var_acc)} ({100*trivial_var/max(len(var_acc),1):.1f}%)")
