"""Diagnose the log_lk_ratio distribution of accepted vs rejected
rotations. If rejected rotations cluster near 0 (or have positive lml
ratios), the rejection is driven by log_prior + log_proposal terms,
not by data fit. If rejected rotations have strongly negative lml,
the data genuinely doesn't favor those tree configurations.

This tells us whether our rejection pattern is data-driven (correct
Bayesian behavior given the posterior we sample from) or
sampler-driven (some prior/proposal term tilting accept the wrong way).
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
        save_ratios=True,  # ← capture log_lk_ratio per tree
        rotate_prob=ROTATE_PROB,
        perturb_cv_prob=0.0,
        cov_correlation=jnp.eye(P, dtype=jnp.float32),
    )
    return init(**kw)


def step_with_lml(state, key):
    k1, k2, k3 = random.split(key, 3)
    moves = propose_moves(
        k1, state.forest,
        rotate_prob=ROTATE_PROB, perturb_cv_prob=0.0,
    )
    pso = accept_moves_parallel_stage(k2, state, moves)
    bart, moves_post = accept_moves_sequential_stage(pso)
    new_state = accept_moves_final_stage(
        bart, moves_post, pso.pre_move_leaf_indices
    )
    # log_likelihood is set by Stage 2 when save_ratios=True. It's
    # log_lk_ratio for the proposed move per tree.
    log_lk = new_state.forest.log_likelihood
    log_trans_prior = new_state.forest.log_trans_prior
    new_state = step_error_cov_inv(k3, new_state)
    return new_state, (
        moves_post.acc,
        moves_post.move_type,
        moves_post.logu,
        log_lk,
        log_trans_prior,
        moves_post.prop_log_proposal_ratio,
    )


def run(state_init, key, n_steps):
    keys = random.split(key, n_steps)
    final, diag = lax.scan(step_with_lml, state_init, keys)
    return final, diag


run_jit = jax.jit(run, static_argnums=(2,))

print(f"Running chain ({N_STEPS} steps)...", flush=True)
state = fresh_state()
final, (acc, mt, logu, log_lk, log_tp, prop_lpr) = run_jit(
    state, random.key(42), N_STEPS,
)

acc = np.asarray(acc)
mt = np.asarray(mt)
logu = np.asarray(logu)
log_lk = np.asarray(log_lk)
log_tp = np.asarray(log_tp)
prop_lpr = np.asarray(prop_lpr)

# Filter to rotation proposals (move_type == 2)
is_rot = (mt == 2).flatten()
acc_flat = acc.flatten()
log_lk_flat = log_lk.flatten()
prop_lpr_flat = prop_lpr.flatten()
logu_flat = logu.flatten()

rot_idx = np.where(is_rot)[0]
print(f"\nTotal rotation proposals: {len(rot_idx)}")
print(f"Accepted: {acc_flat[rot_idx].sum()}")
print(f"Rejected: {(~acc_flat[rot_idx]).sum()}")
print(f"Accept rate: {acc_flat[rot_idx].mean():.4f}")

acc_rot = rot_idx[acc_flat[rot_idx]]
rej_rot = rot_idx[~acc_flat[rot_idx]]


def summary(label, lk):
    print(f"\n{label} rotations log_lk_ratio:")
    print(f"  count: {len(lk)}")
    if len(lk) == 0:
        return
    print(f"  min:   {lk.min():.3f}")
    print(f"  10%:   {np.percentile(lk, 10):.3f}")
    print(f"  25%:   {np.percentile(lk, 25):.3f}")
    print(f"  50%:   {np.percentile(lk, 50):.3f}")
    print(f"  75%:   {np.percentile(lk, 75):.3f}")
    print(f"  90%:   {np.percentile(lk, 90):.3f}")
    print(f"  max:   {lk.max():.3f}")
    print(f"  mean:  {lk.mean():.3f}")


summary("ACCEPTED", log_lk_flat[acc_rot])
summary("REJECTED", log_lk_flat[rej_rot])

# What fraction of rejected rotations have log_lk > 0? (Rejected
# despite lml saying it's a good move — means prior+proposal terms
# rejected.)
rej_lk = log_lk_flat[rej_rot]
print(f"\nRejected rotations with log_lk > 0: "
      f"{(rej_lk > 0).sum()} / {len(rej_lk)} ({100*(rej_lk > 0).mean():.1f}%)")
print(f"Rejected rotations with log_lk > -1: "
      f"{(rej_lk > -1).sum()} / {len(rej_lk)} ({100*(rej_lk > -1).mean():.1f}%)")

# Decomposition: log_alpha = log_lk_ratio + log_prior_proposal_ratio
# (where log_prior_proposal_ratio for non-local = prop_log_proposal_ratio
# + log_prior_tree_ratio). We have prop_log_proposal_ratio explicitly.
# log_prior_tree_ratio is NOT directly exposed, but we can compute
# log_alpha = logu boundary: acc <=> logu <= log_alpha, so reject means
# logu > log_alpha. We can extract log_alpha from where the chain almost
# crossed the threshold.

# For rotations: log_alpha = log_lk + prop_log_proposal_ratio + log_prior_tree_ratio
# log_prior_tree_ratio isn't directly saved. Approximate:
# Use prop_log_proposal_ratio + log_lk as a proxy for "log_alpha sans tree prior"
proxy_alpha = log_lk_flat[rot_idx] + prop_lpr_flat[rot_idx]
proxy_acc_rot = proxy_alpha[acc_flat[rot_idx]]
proxy_rej_rot = proxy_alpha[~acc_flat[rot_idx]]
summary("ACCEPTED (lk + proposal)", proxy_acc_rot)
summary("REJECTED (lk + proposal)", proxy_rej_rot)
