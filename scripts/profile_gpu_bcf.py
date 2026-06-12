"""Profile GPU BCF to identify bandwidth bottlenecks.

Runs at multiple scales (n) and chain counts, timing:
  1. GFR phase (tree growing via scatter-add suff stats)
  2. MCMC phase (forest sweeps via leaf evaluation + scatter-add)
  3. Memory usage per chain

Usage:
    python scripts/profile_gpu_bcf.py
"""

import time
import jax
import numpy as np

# Force GPU
assert jax.default_backend() == "gpu", f"Expected GPU, got {jax.default_backend()}"
device = jax.devices()[0]
print(f"Device: {device.device_kind}")
mem_limit = device.memory_stats()["bytes_limit"]
print(f"VRAM: {mem_limit / 1e9:.1f} GB")
print()

from pytyche.bcf.config import GPUBCFConfig
from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf


def make_synthetic_data(n, seed=42):
    """Minimal synthetic data for profiling (skip full DGP)."""
    rng = np.random.default_rng(seed)
    p = 5
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)
    # Simple hurdle: 5% conversion, log-normal revenue
    convert = rng.binomial(1, 0.05, n).astype(bool)
    revenue = np.where(convert, np.exp(rng.normal(3.5, 0.5, n)), 0.0).astype(np.float32)
    pi = np.full(n, 0.5, dtype=np.float32)
    return X, Z, revenue, pi


def profile_fit(n, num_chains, num_gfr=5, num_burnin=20, num_mcmc=20, seed=42):
    """Time a fit and report per-iteration metrics."""
    X, Z, Y, pi = make_synthetic_data(n, seed)

    cfg = GPUBCFConfig(
        num_trees_mu=200, num_trees_tau=50,
        num_gfr_sweeps=num_gfr, num_burnin=num_burnin, num_mcmc=num_mcmc,
        num_chains=num_chains, random_seed=seed,
    )

    # Timed run (includes JIT compilation on first call per config shape)
    mem_before = device.memory_stats()["bytes_in_use"]

    t0 = time.perf_counter()
    result = _fit_joint_hurdle_bcf(X, Z, Y, pi, config=cfg)
    # Ensure all GPU work is done
    jax.block_until_ready(result.rpv_cate_samples)
    elapsed = time.perf_counter() - t0

    mem_after = device.memory_stats()["peak_bytes_in_use"]
    mem_used = (mem_after - mem_before) / 1e9

    total_iters = (num_gfr + num_burnin + num_mcmc) * num_chains
    per_iter = elapsed / total_iters if total_iters > 0 else 0

    return {
        "n": n,
        "chains": num_chains,
        "total_s": elapsed,
        "per_iter_ms": per_iter * 1000,
        "peak_vram_gb": mem_after / 1e9,
        "vram_delta_gb": mem_used,
        "iters": total_iters,
    }


# --- Scaling experiment ---
print("=" * 70)
print("SCALE PROFILING: vary n, fixed 1 chain, 5 GFR + 20 burn + 20 MCMC")
print("=" * 70)

for n in [5000, 10000, 25000, 50000, 100000]:
    try:
        r = profile_fit(n, num_chains=1)
        print(
            f"  n={r['n']:>7,}  "
            f"{r['total_s']:6.1f}s total  "
            f"{r['per_iter_ms']:6.1f}ms/iter  "
            f"VRAM peak={r['peak_vram_gb']:.2f}GB  "
            f"delta={r['vram_delta_gb']:.2f}GB"
        )
    except Exception as e:
        print(f"  n={n:>7,}  FAILED: {e}")
        break

print()
print("=" * 70)
print("CHAIN SCALING: n=50k, vary chains, 5 GFR + 20 burn + 20 MCMC")
print("=" * 70)

for chains in [1, 2, 4]:
    try:
        r = profile_fit(50000, num_chains=chains)
        print(
            f"  chains={r['chains']}  "
            f"{r['total_s']:6.1f}s total  "
            f"{r['per_iter_ms']:6.1f}ms/iter  "
            f"VRAM peak={r['peak_vram_gb']:.2f}GB  "
            f"delta={r['vram_delta_gb']:.2f}GB"
        )
    except Exception as e:
        print(f"  chains={chains}  FAILED: {e}")
        break

print()
print("=" * 70)
print("JAX PROFILER TRACE: n=50k, 1 chain, 3 GFR + 5 burn + 5 MCMC")
print("=" * 70)
print("Writing trace to /tmp/jax-trace/ ...")

X, Z, Y, pi = make_synthetic_data(50000)
cfg = GPUBCFConfig(
    num_trees_mu=200, num_trees_tau=50,
    num_gfr_sweeps=3, num_burnin=5, num_mcmc=5,
    num_chains=1, random_seed=42,
)

# Pre-compile
_ = _fit_joint_hurdle_bcf(X, Z, Y, pi, config=cfg)
jax.block_until_ready(_)

# Traced run (different seed via config)
cfg2 = GPUBCFConfig(
    num_trees_mu=200, num_trees_tau=50,
    num_gfr_sweeps=3, num_burnin=5, num_mcmc=5,
    num_chains=1, random_seed=99,
)
with jax.profiler.trace("/tmp/jax-trace/"):
    result = _fit_joint_hurdle_bcf(X, Z, Y, pi, config=cfg2)
    jax.block_until_ready(result.rpv_cate_samples)

print("Trace written. View with: tensorboard --logdir /tmp/jax-trace/")
print("Done.")
