"""Diagnose the log_prior_ratio distribution for rotation proposals.

If our `_log_prior_for_tree` helper is producing systematically negative
log_prior_ratio for most proposals, that's a bug. If it's roughly
symmetric (mean ~0), then the low accept rate isn't due to prior
miscalculation.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from bartz.mcmcstep import init
from bartz.mcmcstep._moves import propose_moves
from bartz.mcmcstep._step import (
    accept_moves_parallel_stage,
    accept_moves_sequential_stage,
    accept_moves_final_stage,
    step_error_cov_inv,
    _log_prior_for_tree,
)


N = 5000
P = 10
NUMCUT = 100
NUM_TREES = 200
N_STEPS = 200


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
X_uint_np = (X_np * NUMCUT).astype(np.uint32).T
y_signal = np.asarray(friedman(jnp.asarray(X_np))).astype(np.float32)
noise = np.asarray(random.normal(sub[1], (N,))).astype(np.float32) * np.sqrt(0.1)
y_np = y_signal + noise

ROTATE_PROB = 0.2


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
        save_ratios=True,
        rotate_prob=ROTATE_PROB,
        perturb_cv_prob=0.0,
        cov_correlation=jnp.eye(P, dtype=jnp.float32),
    )
    return init(**kw)


def step_with_full_diag(state, key):
    k1, k2, k3 = random.split(key, 3)
    moves = propose_moves(
        k1, state.forest,
        rotate_prob=ROTATE_PROB, perturb_cv_prob=0.0,
    )
    pre_split_tree = state.forest.split_tree

    pso = accept_moves_parallel_stage(k2, state, moves)
    bart, moves_post = accept_moves_sequential_stage(pso)
    new_state = accept_moves_final_stage(
        bart, moves_post, pso.pre_move_leaf_indices
    )

    # Compute log_prior for pre-move and post-move trees, per-tree.
    p_propose_grow = state.forest.p_propose_grow
    log_prior_pre = jax.vmap(_log_prior_for_tree, in_axes=(0, None))(
        pre_split_tree, p_propose_grow
    )  # (num_trees,)
    # Post-move tree: for rotation, this is moves.prop_split_tree.
    # For non-accepted moves, state still has pre_split_tree, but we want
    # the PROPOSED tree even on rejection. Use moves_post.prop_split_tree
    # (which is set by Stage 1 for non-local lanes regardless of acceptance).
    log_prior_post_proposed = jax.vmap(_log_prior_for_tree, in_axes=(0, None))(
        moves_post.prop_split_tree, p_propose_grow
    )

    new_state = step_error_cov_inv(k3, new_state)

    return new_state, (
        moves_post.acc,
        moves_post.move_type,
        new_state.forest.log_likelihood,  # log_lk for each tree
        moves_post.prop_log_proposal_ratio,
        log_prior_pre,
        log_prior_post_proposed,
    )


def run(state_init, key, n_steps):
    keys = random.split(key, n_steps)
    final, diag = lax.scan(step_with_full_diag, state_init, keys)
    return final, diag


run_jit = jax.jit(run, static_argnums=(2,))

print(f"Running chain ({N_STEPS} steps)...", flush=True)
state = fresh_state()
final, (acc, mt, log_lk, prop_lpr, lp_pre, lp_post) = run_jit(
    state, random.key(42), N_STEPS,
)

acc = np.asarray(acc)
mt = np.asarray(mt)
log_lk = np.asarray(log_lk)
prop_lpr = np.asarray(prop_lpr)
lp_pre = np.asarray(lp_pre)
lp_post = np.asarray(lp_post)

is_rot = (mt == 2).flatten()
acc_flat = acc.flatten()
log_lk_flat = log_lk.flatten()
prop_lpr_flat = prop_lpr.flatten()
log_prior_ratio = (lp_post - lp_pre).flatten()

rot_mask = is_rot
rot_acc = is_rot & acc_flat
rot_rej = is_rot & ~acc_flat

print(f"\nTotal rotation proposals: {rot_mask.sum()}")
print(f"Accepted: {rot_acc.sum()}, rejected: {rot_rej.sum()}")
print(f"Per-attempt accept rate: {rot_acc.sum() / max(rot_mask.sum(), 1):.4f}")


def summary(label, vals):
    print(f"\n{label}:")
    if len(vals) == 0:
        print("  (empty)")
        return
    print(f"  n={len(vals)}, min={vals.min():.3f}, "
          f"p10={np.percentile(vals, 10):.3f}, "
          f"p25={np.percentile(vals, 25):.3f}, "
          f"p50={np.percentile(vals, 50):.3f}, "
          f"p75={np.percentile(vals, 75):.3f}, "
          f"p90={np.percentile(vals, 90):.3f}, "
          f"max={vals.max():.3f}, mean={vals.mean():.3f}")


print("\n=== log_prior_ratio for ROTATION proposals ===")
summary("ALL rotation proposals", log_prior_ratio[rot_mask])
summary("ACCEPTED rotations", log_prior_ratio[rot_acc])
summary("REJECTED rotations", log_prior_ratio[rot_rej])

print("\n=== log_lk_ratio for ROTATION proposals ===")
summary("ALL rotation proposals", log_lk_flat[rot_mask])
summary("ACCEPTED rotations", log_lk_flat[rot_acc])
summary("REJECTED rotations", log_lk_flat[rot_rej])

print("\n=== prop_log_proposal_ratio for ROTATION proposals ===")
summary("ALL rotation proposals", prop_lpr_flat[rot_mask])
summary("ACCEPTED rotations", prop_lpr_flat[rot_acc])
summary("REJECTED rotations", prop_lpr_flat[rot_rej])

# Total log_alpha
log_alpha = log_prior_ratio + log_lk_flat + prop_lpr_flat
print("\n=== Total log_alpha (lk + prior + proposal) for rotations ===")
summary("ALL rotation proposals", log_alpha[rot_mask])
summary("ACCEPTED rotations", log_alpha[rot_acc])
summary("REJECTED rotations", log_alpha[rot_rej])

# Sanity: per the MH, accept if logu <= log_alpha. Check that the
# observed acceptance is consistent.
# log_alpha > 0 implies accept (since logu < 0); log_alpha < some lower
# bound implies reject.
predicted_acc = log_alpha[rot_mask] > 0
print(f"\nSanity: rotations with log_alpha > 0: {predicted_acc.sum()} / {rot_mask.sum()}")
print(f"Observed accepts: {rot_acc.sum()}")
