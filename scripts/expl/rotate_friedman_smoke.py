"""Quick integration smoke test for the JAX rotation primitive on
Friedman data. Generates Friedman (2001), fits bartz with a short
grow/prune run to populate a realistic tree forest, then exercises
``propose_rotate`` via vmap over all 200 trees of a single MCMC
sample. Reports admissibility, log-ratio distribution, and timing.

This is NOT a full Pratola Friedman replication (that's Section 10
of the openspec task list, requires Sections 6-9 — Moves dataclass
extension + three-stage MCMC integration). It's the simplest test
that exercises the rotation kernel at production num_trees and hts
scale on realistic tree topologies (vs the synthetic 4-8 node trees
in the contract test suite).

Usage:
    PYTHONPATH=src python3 scripts/expl/rotate_friedman_smoke.py
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from bartz.BART import gbart
from bartz.mcmcstep import propose_rotate


def friedman(X):
    """Friedman (2001) f(x) with 5 informative covariates."""
    return (
        10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
    )


def main():
    # Data — keep small for quick smoke. Real Pratola is n=5000+5000.
    n_train = 500
    p = 10
    sigma2 = 0.1
    seed = 20260513

    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n_train, p))
    y = friedman(X) + rng.normal(0.0, np.sqrt(sigma2), size=n_train)
    print(f"Friedman data: n={n_train}, p={p}, sigma2={sigma2}")

    # Short bartz fit to populate trees with realistic structure.
    print("Fitting bartz.gbart (ntree=200, ndpost=2, nskip=20)...")
    t0 = time.perf_counter()
    fit = gbart(
        x_train=X.T,
        y_train=y.astype(np.float32),
        type="wbart",
        ntree=200,
        ndpost=2,
        nskip=20,
        seed=seed,
    )
    fit_time = time.perf_counter() - t0
    print(f"  Fit complete in {fit_time:.2f}s")

    # Extract trees from the final MCMC sample.
    var_trees = np.asarray(fit._main_trace.var_tree)
    split_trees = np.asarray(fit._main_trace.split_tree)
    print(f"  var_tree shape: {var_trees.shape}")
    print(f"  split_tree shape: {split_trees.shape}")

    # Shape is (ndpost, ntree, hts) or similar. Flatten to (n_trees, hts).
    var_trees_flat = var_trees.reshape(-1, var_trees.shape[-1])
    split_trees_flat = split_trees.reshape(-1, split_trees.shape[-1])
    n_trees, hts = var_trees_flat.shape
    print(f"  Flattened to {n_trees} trees of hts={hts}")

    # max_split: same for all trees, from the fit's splits.
    splits = fit._splits  # (p, max_split_p) — gbart's split grid
    max_split = np.asarray((splits != 0).sum(axis=1)).astype(np.uint8)
    print(f"  max_split (per var): {max_split[:5]}...")

    # Cold compile + first call.
    print("\nCalling propose_rotate (cold)...")
    key = random.key(seed)
    keys = random.split(key, n_trees)
    t0 = time.perf_counter()
    vfn = jax.vmap(propose_rotate, in_axes=(0, 0, 0, None))
    new_var, new_split, log_ratio, allowed, pivot = vfn(
        keys,
        jnp.asarray(var_trees_flat),
        jnp.asarray(split_trees_flat),
        jnp.asarray(max_split),
    )
    new_var.block_until_ready()
    cold_time = time.perf_counter() - t0
    print(f"  Cold call: {cold_time:.2f}s (includes JIT compile)")

    # Warm call.
    keys = random.split(random.key(seed + 1), n_trees)
    t0 = time.perf_counter()
    new_var, new_split, log_ratio, allowed, pivot = vfn(
        keys,
        jnp.asarray(var_trees_flat),
        jnp.asarray(split_trees_flat),
        jnp.asarray(max_split),
    )
    new_var.block_until_ready()
    warm_time = time.perf_counter() - t0
    print(f"  Warm call: {warm_time:.4f}s")

    # Report admissibility + log_ratio distribution.
    allowed_np = np.asarray(allowed)
    log_ratio_np = np.asarray(log_ratio)
    n_allowed = int(allowed_np.sum())
    n_internal = int((split_trees_flat > 0).any(axis=1).sum())
    print(f"\nResults across {n_trees} trees:")
    print(f"  Trees with non-root internal nodes: {n_internal}")
    print(f"  Rotations allowed: {n_allowed} / {n_trees} ({100 * n_allowed / n_trees:.1f}%)")
    if n_allowed > 0:
        admitted_lr = log_ratio_np[allowed_np]
        print(f"  log_ratio over admitted: min={admitted_lr.min():.3f}, "
              f"max={admitted_lr.max():.3f}, mean={admitted_lr.mean():.3f}")
        # Sanity: no NaN, no Inf.
        if np.any(np.isnan(admitted_lr)) or np.any(np.isinf(admitted_lr)):
            print("  ⚠ WARNING: NaN or Inf in admitted log_ratio!")

    # Verify post-rotation trees are well-formed (no ghosts).
    new_var_np = np.asarray(new_var)
    new_split_np = np.asarray(new_split)
    n_ghost = 0
    for t_idx in range(n_trees):
        for p_idx in range(1, hts):
            if int(new_split_np[t_idx, p_idx]) == 0:
                # p_idx is a leaf — children must be leaves.
                for child in (2 * p_idx, 2 * p_idx + 1):
                    if child < hts and int(new_split_np[t_idx, child]) != 0:
                        n_ghost += 1
    print(f"  Ghost-content positions (below-leaf): {n_ghost}")

    # Pass criteria: well-formed outputs, no NaN/Inf, plausible admit rate.
    # Pratola's papers report 15-65% admit rates depending on tree depth.
    admit_rate = n_allowed / max(n_internal, 1)
    pass_well_formed = n_ghost == 0
    pass_no_nan = not (np.any(np.isnan(log_ratio_np)) or np.any(np.isinf(log_ratio_np)))
    pass_admit_plausible = 0.05 < admit_rate < 0.9
    print(f"\nWell-formed: {pass_well_formed}, no NaN/Inf: {pass_no_nan}, "
          f"admit rate plausible ({admit_rate:.2%}): {pass_admit_plausible}")
    print("Smoke test PASS" if (pass_well_formed and pass_no_nan and pass_admit_plausible)
          else "Smoke test FAIL")


if __name__ == "__main__":
    main()
