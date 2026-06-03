"""Efficient per-iter diagnostic for cell A (rotate=0) vs cell B (rotate=0.2).

Wraps `step_trees` in a `lax.scan`, collecting per-iter scalars as scan
outputs. The whole loop runs as one jit-compiled function — no
materialization barriers per step.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from bartz.mcmcstep import init
from bartz.mcmcstep._step import step_trees


N = 2000
P = 10
NUMCUT = 10
NUM_TREES = 100
N_STEPS = 2000  # match pilot — 1000 burnin + 1000 main

seed_key = random.key(20260513)
sub = random.split(seed_key, 2)
# numpy buffers to avoid donation across two `init` calls
X_np = np.asarray(random.uniform(sub[0], (P, N))).astype(np.float32)
X_uint_np = (X_np * NUMCUT).astype(np.uint32)
y_np = np.asarray(random.normal(sub[1], (N,)))
cov_corr_np = np.corrcoef(X_uint_np.astype(np.float64), rowvar=True).astype(np.float32)


def fresh_state(use_nl: bool):
    kw = dict(
        X=jnp.asarray(X_uint_np),
        y=jnp.asarray(y_np),
        offset=jnp.float32(0.0),
        max_split=jnp.full(P, NUMCUT + 1, jnp.uint32),
        num_trees=NUM_TREES,
        p_nonterminal=jnp.full(4, 0.9),
        leaf_prior_cov_inv=jnp.float32(NUM_TREES),
        error_cov_df=2.0,
        error_cov_scale=2.0,
    )
    if use_nl:
        kw.update(
            rotate_prob=0.2,
            perturb_cv_prob=0.0,
            cov_correlation=jnp.asarray(cov_corr_np),
        )
    return init(**kw)


def implied_y(state):
    """Recover y from the invariant `y = offset + sum_t leaf[t][li[t]] + resid`.

    Returns the per-observation reconstructed y. Drift from the original
    y is the state-invariant violation."""
    # leaf_indices: (num_trees, n); leaf_tree: (num_trees, 2**d)
    li = state.forest.leaf_indices
    lt = state.forest.leaf_tree
    contribs = jnp.take_along_axis(lt, li, axis=1)  # (num_trees, n)
    return state.offset + contribs.sum(axis=0) + state.resid


def run_chain(state_init, key, n_steps, y_true):
    def body(state, k):
        new_state = step_trees(k, state)
        # Per-iter scalar diagnostics — collected as scan outputs so the
        # whole loop runs as a single jit'd computation.
        recon_y = implied_y(new_state)
        invariant_err = jnp.abs(recon_y - y_true).max()
        diag = (
            (new_state.forest.split_tree != 0).astype(jnp.float32).mean(),
            new_state.forest.grow_acc_count,
            new_state.forest.prune_acc_count,
            new_state.forest.grow_prop_count,
            jnp.any(jnp.isnan(new_state.resid)),
            jnp.any(jnp.isinf(new_state.resid)),
            new_state.resid.var(),
            new_state.error_cov_inv,
            invariant_err,
            jnp.abs(new_state.forest.leaf_tree).max(),
        )
        return new_state, diag

    keys = random.split(key, n_steps)
    final, diags = lax.scan(body, state_init, keys)
    return final, diags


run_chain_jit = jax.jit(run_chain, static_argnums=(2,))
y_true_jax = jnp.asarray(y_np)

state_a = fresh_state(False)
state_b = fresh_state(True)
key = random.key(42)

def materialize(diags):
    return tuple(np.asarray(d) for d in diags)


print(f"Running cell A ({N_STEPS} steps)...", flush=True)
_, diags_a = run_chain_jit(state_a, key, N_STEPS, y_true_jax)
fill_a, gac_a, pac_a, gpc_a, nan_a, inf_a, var_a, ecv_a, inv_a, ltmax_a = materialize(diags_a)
print(f"  done", flush=True)

print(f"Running cell B ({N_STEPS} steps)...", flush=True)
_, diags_b = run_chain_jit(state_b, key, N_STEPS, y_true_jax)
fill_b, gac_b, pac_b, gpc_b, nan_b, inf_b, var_b, ecv_b, inv_b, ltmax_b = materialize(diags_b)
print(f"  done", flush=True)

print()
print(f"State invariant max |reconstructed_y - y_true|:")
print(f"  A: max over chain = {inv_a.max():.6f}, at step {inv_a.argmax()+1}")
print(f"  B: max over chain = {inv_b.max():.6f}, at step {inv_b.argmax()+1}")
for thresh in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0):
    first_bad = int(np.argmax(inv_b > thresh))
    if inv_b[first_bad] > thresh:
        print(f"  B: first step where invariant error > {thresh:.0e}: step {first_bad+1} (err = {inv_b[first_bad]:.6e})")
    else:
        print(f"  B: invariant error never exceeds {thresh:.0e}")

# Print invariant error around the first crossing of 1e-4
first_4 = int(np.argmax(inv_b > 1e-4))
if inv_b[first_4] > 1e-4:
    lo = max(0, first_4 - 3)
    hi = min(N_STEPS, first_4 + 7)
    print(f"\nInvariant error trajectory around step {first_4+1}:")
    for i in range(lo, hi):
        print(f"  step {i+1}: inv_err={inv_b[i]:.6e}  var_resid={var_b[i]:.4f}  fill={fill_b[i]:.4f}  g_acc={gac_b[i]}  p_acc={pac_b[i]}")

# Look for NaN / Inf in resid (would indicate broken lml ratio or arithmetic)
print()
print(f"NaN in resid over chain: A={nan_a.any()}  B={nan_b.any()}")
print(f"Inf in resid over chain: A={inf_a.any()}  B={inf_b.any()}")

# Print snapshots
print()
print("step | A: fill  var_r   |leaf|max | B: fill  var_r       |leaf|max  inv_err")
print("-" * 90)
for i in (0, 9, 49, 99, 199, 299, 499, 503, 575, 999, 1499, 1999):
    if i >= N_STEPS:
        continue
    print(
        f"{i+1:4d} | A: {fill_a[i]:.4f} {var_a[i]:.4f}  {ltmax_a[i]:.4f} "
        f"| B: {fill_b[i]:.4f} {var_b[i]:12.4f}  {ltmax_b[i]:.4f}  {inv_b[i]:.2e}"
    )

# Find the exact step where cell B's resid_var explodes (>10x normal)
explosion_idx = np.argmax(var_b > 10.0)
if var_b[explosion_idx] > 10.0:
    print(f"\nCell B resid_var explosion: first occurs at step {explosion_idx+1}")
    lo = max(0, explosion_idx - 5)
    hi = min(N_STEPS, explosion_idx + 5)
    print(f"  Steps {lo+1}..{hi}: var_b = {[float(v) for v in var_b[lo:hi]]}")
    print(f"  Corresponding fill_b: {[float(f) for f in fill_b[lo:hi]]}")
    print(f"  Corresponding g_acc_b: {[int(g) for g in gac_b[lo:hi]]}, p_acc_b: {[int(p) for p in pac_b[lo:hi]]}")

# Cumulative summaries by phase
def phase_summary(name, gac, pac, gpc, fill, ecv):
    burnin_g = gac[:N_STEPS // 2].sum()
    burnin_p = pac[:N_STEPS // 2].sum()
    burnin_gp = gpc[:N_STEPS // 2].sum()
    main_g = gac[N_STEPS // 2:].sum()
    main_p = pac[N_STEPS // 2:].sum()
    main_gp = gpc[N_STEPS // 2:].sum()
    print(
        f"  {name}: burnin g_acc={burnin_g} p_acc={burnin_p} g_prop={burnin_gp} | "
        f"main g_acc={main_g} p_acc={main_p} g_prop={main_gp} | "
        f"final fill={fill[-1]:.4f} final ecv={ecv[-1]:.4f}"
    )

print()
print("Phase summary (burnin = first half, main = second half):")
phase_summary("A", gac_a, pac_a, gpc_a, fill_a, ecv_a)
phase_summary("B", gac_b, pac_b, gpc_b, fill_b, ecv_b)
