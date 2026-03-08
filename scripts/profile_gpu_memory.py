"""Profile GPU memory usage of joint hurdle BCF.

Uses jax.profiler.save_device_memory_profile + manual size accounting
to understand where 12GB goes at n=50k.
"""
import sys
sys.path.insert(0, "pytyche/src")

import jax
import jax.numpy as jnp
import jax.profiler
import numpy as np
import time

from pytyche.v2.gpu_bcf import (
    GPUBCFConfig,
    _compute_basis,
    _preprocess_covariates,
    _init_hurdle_forest,
    _joint_hurdle_bcf_scan,
)
from bartz.mcmcstep import make_p_nonterminal
from jax import random


def fmt_mb(nbytes):
    return f"{nbytes / 1e6:.1f} MB"


def device_mem_used():
    """Current GPU memory used (bytes)."""
    for d in jax.devices():
        stats = d.memory_stats()
        if stats:
            return stats.get("bytes_in_use", 0)
    return 0


def main():
    n = 500_000
    p = 14  # matching clustered_realistic
    config = GPUBCFConfig(
        num_burnin=100,
        num_mcmc=200,
        num_trees_mu=200,
        num_trees_tau=50,
        random_seed=42,
        max_depth=6,
    )

    print(f"Device: {jax.devices()}")
    print(f"n={n:,}, p={p}")
    print(f"trees_mu={config.num_trees_mu}, trees_tau={config.num_trees_tau}")
    print(f"max_depth={config.max_depth}, tree_size={2**(config.max_depth+1)}")
    print()

    mem_start = device_mem_used()
    print(f"[0] Baseline GPU memory: {fmt_mb(mem_start)}")

    # Generate synthetic data (same shape as real run)
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)
    Y_rev = np.abs(rng.standard_normal(n)).astype(np.float32)
    Y_rev[rng.random(n) > 0.05] = 0.0  # ~5% conversion

    basis = _compute_basis(Z)
    converter_mask = (Y_rev > 0)
    Y_log = np.zeros(n, dtype=np.float32)
    Y_log[converter_mask] = np.log(np.clip(Y_rev[converter_mask], 1e-10, None)).astype(np.float32)
    X_binned, max_split = _preprocess_covariates(X, config.num_cuts)
    z_init = np.where(converter_mask, 0.5, -0.5).astype(np.float32)

    # === Theoretical carry state sizes ===
    tree_size = 2 ** (config.max_depth + 1)
    print(f"\n=== Theoretical Array Sizes ===")

    # Forest arrays
    for name, num_trees in [("mu", config.num_trees_mu), ("tau", config.num_trees_tau)]:
        tree_bytes = num_trees * tree_size * 4  # int32 or float32
        li_bytes = num_trees * n * 4  # int32 leaf_indices
        forest_total = 4 * tree_bytes + li_bytes  # var, split, alpha, beta + leaf_indices
        print(f"  {name} forest: 4×tree_arrays={fmt_mb(4*tree_bytes)}, leaf_indices={fmt_mb(li_bytes)}, total={fmt_mb(forest_total)}")

    # Per-iteration intermediates (inside step body)
    step_arrays = {
        "mu_conv, mu_sev (forest eval)": 2 * n * 4,
        "tau_conv, tau_sev (forest eval)": 2 * n * 4,
        "r_conv_mu, r_sev_mu (residuals)": 2 * n * 4,
        "r_conv_tau, r_sev_tau (residuals)": 2 * n * 4,
        "z (latent probit)": n * 4,
        "conv_mask": n,  # bool
    }
    for desc, nbytes in step_arrays.items():
        print(f"  {desc}: {fmt_mb(nbytes)}")

    # MCMC output (stacked across iterations)
    mcmc_out = 4 * config.num_mcmc * n * 4 + config.num_mcmc * 4  # 4 × (S,n) + sigma2
    print(f"  MCMC output (4×{config.num_mcmc}×{n}): {fmt_mb(mcmc_out)}")

    carry_total = sum([
        2 * (4 * config.num_trees_mu * tree_size * 4 + config.num_trees_mu * n * 4),  # both forests
        2 * (4 * config.num_trees_tau * tree_size * 4 + config.num_trees_tau * n * 4),
        n * 4 + 4 + 8,  # z, sigma2, key
    ]) // 2  # fix: mu + tau, not 2× each
    # Correct calculation
    mu_forest = 4 * config.num_trees_mu * tree_size * 4 + config.num_trees_mu * n * 4
    tau_forest = 4 * config.num_trees_tau * tree_size * 4 + config.num_trees_tau * n * 4
    carry_total = mu_forest + tau_forest + n * 4 + 4 + 8
    print(f"\n  CARRY total: {fmt_mb(carry_total)}")
    print(f"  MCMC output total: {fmt_mb(mcmc_out)}")
    print(f"  Theoretical minimum: {fmt_mb(carry_total + mcmc_out)}")

    # === Actual GPU memory ===
    print(f"\n=== Actual GPU Memory ===")

    # Transfer inputs to GPU
    X_mu = jnp.array(X_binned)
    ms_mu = jnp.array(max_split)
    mu_state = _init_hurdle_forest(
        X_mu, ms_mu, z_init, n,
        config.num_trees_mu, config.alpha_mu, config.beta_mu,
        float(config.num_trees_mu), config.max_depth,
    )
    tau_state = _init_hurdle_forest(
        jnp.array(X_binned), jnp.array(max_split), z_init, n,
        config.num_trees_tau, config.alpha_tau, config.beta_tau,
        float(config.num_trees_tau) * 4.0, config.max_depth,
    )

    mu_vt = mu_state.forest.var_tree
    mu_st = mu_state.forest.split_tree
    mu_at = jnp.zeros_like(mu_state.forest.leaf_tree)
    mu_bt = jnp.zeros_like(mu_state.forest.leaf_tree)
    mu_li = mu_state.forest.leaf_indices
    mu_pnt = mu_state.forest.p_nonterminal

    tau_vt = tau_state.forest.var_tree
    tau_st = tau_state.forest.split_tree
    tau_at = jnp.zeros_like(tau_state.forest.leaf_tree)
    tau_bt = jnp.zeros_like(tau_state.forest.leaf_tree)
    tau_li = tau_state.forest.leaf_indices
    tau_pnt = tau_state.forest.p_nonterminal

    z_jax = jnp.asarray(z_init, dtype=jnp.float32)
    y_log_jax = jnp.asarray(Y_log, dtype=jnp.float32)
    basis_jax = jnp.asarray(basis, dtype=jnp.float32)
    conv_mask_jax = jnp.asarray(converter_mask, dtype=bool)
    key = random.key(config.random_seed)

    jax.effects_barrier()
    mem_after_init = device_mem_used()
    print(f"[1] After init (inputs on GPU): {fmt_mb(mem_after_init)} (+{fmt_mb(mem_after_init - mem_start)})")

    # Save pre-JIT profile
    jax.profiler.save_device_memory_profile("runs/gpu_mem_01_pre_jit.prof")

    # Run with TINY config first to trigger JIT without much memory
    print(f"\n[2] Running JIT compilation (burnin=2, mcmc=2)...")
    t0 = time.time()
    results_tiny = _joint_hurdle_bcf_scan(
        mu_vt, mu_st, mu_at, mu_bt, mu_li, mu_pnt,
        tau_vt, tau_st, tau_at, tau_bt, tau_li, tau_pnt,
        X_binned, max_split,
        z_jax, y_log_jax, basis_jax, conv_mask_jax,
        key, 2, 2,
    )
    # Force execution
    jax.block_until_ready(results_tiny)
    t1 = time.time()
    mem_after_tiny = device_mem_used()
    print(f"    JIT compile time: {t1-t0:.1f}s")
    print(f"    GPU memory: {fmt_mb(mem_after_tiny)} (+{fmt_mb(mem_after_tiny - mem_start)})")
    jax.profiler.save_device_memory_profile("runs/gpu_mem_02_post_tiny.prof")

    # Now run full config
    print(f"\n[3] Running full config (burnin={config.num_burnin}, mcmc={config.num_mcmc})...")
    t0 = time.time()
    results = _joint_hurdle_bcf_scan(
        mu_vt, mu_st, mu_at, mu_bt, mu_li, mu_pnt,
        tau_vt, tau_st, tau_at, tau_bt, tau_li, tau_pnt,
        X_binned, max_split,
        z_jax, y_log_jax, basis_jax, conv_mask_jax,
        key, config.num_burnin, config.num_mcmc,
    )
    jax.block_until_ready(results)
    t1 = time.time()
    mem_after_full = device_mem_used()
    print(f"    Execution time: {t1-t0:.1f}s")
    print(f"    GPU memory: {fmt_mb(mem_after_full)} (+{fmt_mb(mem_after_full - mem_start)})")
    jax.profiler.save_device_memory_profile("runs/gpu_mem_03_post_full.prof")

    # Output shapes
    print(f"\n=== Output Array Sizes ===")
    for i, name in enumerate(["mu_b", "tau_b", "mu_c", "tau_c", "sigma2"]):
        arr = results[i]
        print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}, size={fmt_mb(arr.nbytes)}")

    print(f"\n=== Summary ===")
    print(f"  Theoretical minimum: {fmt_mb(carry_total + mcmc_out)}")
    print(f"  Actual peak GPU:     {fmt_mb(mem_after_full)}")
    print(f"  Overhead ratio:      {mem_after_full / (carry_total + mcmc_out):.1f}x")


if __name__ == "__main__":
    main()
