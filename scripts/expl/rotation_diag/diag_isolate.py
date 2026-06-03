"""Isolate the cell-B bug: engage _nonlocal_enabled=True but with
rotate_prob=0, perturb_cv_prob=0. My non-local code path runs for every
tree, but no rotations are actually proposed (move_type stays in {0, 1}).

If chain stays stable: the non-local-enabled grow-lane path is correct;
the bug is specifically in the rotation-accept path.

If chain blows up: the bug is in the non-local-enabled code path itself,
manifesting even when no rotations happen.
"""

from dataclasses import replace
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
N_STEPS = 1000  # 500 should expose the bug; 1000 to be safe

seed_key = random.key(20260513)
sub = random.split(seed_key, 2)
X_np = np.asarray(random.uniform(sub[0], (P, N))).astype(np.float32)
X_uint_np = (X_np * NUMCUT).astype(np.uint32)
y_np = np.asarray(random.normal(sub[1], (N,)))


def build_state(scenario: str):
    """Three scenarios:
      'A': vanilla (no nonlocal kwargs, _nonlocal_enabled=False)
      'B': rotate_prob=0.2 (nonlocal active, rotations proposed)
      'C': nonlocal enabled BUT rotate_prob=0, perturb_cv_prob=0
          (override _nonlocal_enabled=True post-init)
    """
    kw = dict(
        X=jnp.asarray(X_uint_np), y=jnp.asarray(y_np),
        offset=jnp.float32(0.0),
        max_split=jnp.full(P, NUMCUT + 1, jnp.uint32),
        num_trees=NUM_TREES, p_nonterminal=jnp.full(4, 0.9),
        leaf_prior_cov_inv=jnp.float32(NUM_TREES),
        error_cov_df=2.0, error_cov_scale=2.0,
    )
    if scenario == 'B':
        kw.update(
            rotate_prob=0.2, perturb_cv_prob=0.0,
            cov_correlation=jnp.eye(P, dtype=jnp.float32),
        )
    elif scenario == 'C':
        # Init without nonlocal kwargs (so rotate_prob=0 stays 0 in the
        # PRNG-flow-preserving Python-static branch), then override
        # _nonlocal_enabled=True and provide cov_correlation post-hoc.
        pass
    state = init(**kw)
    if scenario == 'C':
        forest = replace(
            state.forest,
            _nonlocal_enabled=True,
            cov_correlation=jnp.eye(P, dtype=jnp.float32),
        )
        state = replace(state, forest=forest)
    return state


def implied_y(state):
    li = state.forest.leaf_indices
    lt = state.forest.leaf_tree
    contribs = jnp.take_along_axis(lt, li, axis=1)
    return state.offset + contribs.sum(axis=0) + state.resid


def run(state_init, key, n_steps, y_true):
    def body(state, k):
        new_state = step_trees(k, state)
        recon = implied_y(new_state)
        return new_state, (
            (new_state.forest.split_tree != 0).astype(jnp.float32).mean(),
            new_state.resid.var(),
            jnp.abs(new_state.forest.leaf_tree).max(),
            jnp.abs(recon - y_true).max(),
        )
    keys = random.split(key, n_steps)
    final, diag = lax.scan(body, state_init, keys)
    return final, diag


run_jit = jax.jit(run, static_argnums=(2,))
y_true_jax = jnp.asarray(y_np)

for scenario in ('A', 'B', 'C'):
    state = build_state(scenario)
    print(f"\nScenario {scenario!r}: _nonlocal_enabled={state.forest._nonlocal_enabled}, "
          f"rotate_prob={state.forest.rotate_prob}, perturb_cv_prob={state.forest.perturb_cv_prob}",
          flush=True)
    _, (fill, var, ltmax, inv_err) = run_jit(state, random.key(42), N_STEPS, y_true_jax)
    fill = np.asarray(fill); var = np.asarray(var)
    ltmax = np.asarray(ltmax); inv_err = np.asarray(inv_err)
    # Snapshot at key checkpoints
    for i in (49, 199, 499, 999):
        if i >= N_STEPS:
            continue
        print(f"  step {i+1:4d}: fill={fill[i]:.4f}  var_resid={var[i]:12.4f}  "
              f"|leaf|max={ltmax[i]:.4f}  inv_err={inv_err[i]:.2e}")
    # Highest var seen
    bad = int(np.argmax(var))
    print(f"  max var_resid over chain: {var[bad]:.4f} at step {bad+1} (inv_err={inv_err[bad]:.2e})")
