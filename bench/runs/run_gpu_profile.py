"""GPU profile: hurdle vs continuous BCF at the same n.

Captures `jax.profiler.trace()` for one fit of each, plus per-iteration
device memory profiles. The hurdle inner loop is now annotated with
`TraceAnnotation` blocks for the 6 phases (mu_eval, mu_step, mu_eval_after,
tau_step, tau_eval_after, tau0_sample, albert_chib, th_quantiles), so the
trace shows where time goes inside each iteration.

Goal: figure out why GPU hurdle is ~4× slower per visitor than GPU
continuous at the same n, given that CPU hurdle and CPU continuous have
roughly the same per-visitor cost (so the gap isn't algorithm-intrinsic).

Output:
    bench/runs/gpu_profile_2026-05-08/
      ├── hurdle_trace/                  (perfetto + xprof viewable)
      ├── continuous_trace/
      ├── hurdle_memory.prof             (pprof format)
      └── continuous_memory.prof
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# JAX env: prealloc=false so memory profile is meaningful, mem_fraction=0.95
# matches the bench's setup so the trace reflects the same allocator behaviour.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

import jax  # noqa: E402
import jax.profiler  # noqa: E402
import numpy as np  # noqa: E402

import pytyche.bcf._bartz_patch as _bartz_patch  # noqa: E402
_bartz_patch.apply_patch()

from bench.fixtures import (  # noqa: E402
    pytyche_clustered_realistic, stochtree_canonical_continuous,
)
from pytyche.bcf.config import GPUBCFConfig  # noqa: E402
from pytyche.bcf.continuous import fit_continuous_bcf  # noqa: E402
from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf  # noqa: E402


N = 250_000
SEED = 2026
# Production bench config: num_gfr=10, num_burnin=100, num_mcmc=200.
# Same in warmup and trace — chunk fns are JIT'd with chunk_length as
# static_argnums, so matching chunk_length=50 (default diagnostic_interval)
# in both means trace measures execution, not compile overhead.
# Skip GFR (it's CPU-side, not what we're profiling).
BENCH = dict(num_gfr=0, num_burnin=100, num_mcmc=200)
WARMUP = BENCH
TRACE = BENCH

OUT_DIR_DEFAULT = REPO / "bench" / "runs" / "gpu_profile_2026-05-08"
OUT_DIR = Path(os.environ.get("PYTYCHE_PROFILE_OUT", str(OUT_DIR_DEFAULT)))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def profile_continuous() -> dict:
    print(f"\n=== continuous BCF GPU at n={N:,} ===")
    fd = stochtree_canonical_continuous(n=N, seed=SEED)

    # Warmup (JIT compilation)
    print("  warmup ...")
    cfg = GPUBCFConfig(
        random_seed=SEED, num_chains=1,
        num_burnin=WARMUP["num_burnin"], num_mcmc=WARMUP["num_mcmc"],
        num_gfr_sweeps=0,
    )
    t = time.perf_counter()
    _ = fit_continuous_bcf(fd.X, fd.Z, fd.y, fd.propensity, cfg)
    print(f"  warmup wall: {time.perf_counter() - t:.1f}s")

    # Memory profile after warmup (steady-state allocations)
    jax.profiler.save_device_memory_profile(
        str(OUT_DIR / "continuous_memory.prof"),
    )

    # Traced run
    print("  traced run ...")
    cfg = GPUBCFConfig(
        random_seed=SEED + 1, num_chains=1,
        num_burnin=TRACE["num_burnin"], num_mcmc=TRACE["num_mcmc"],
        num_gfr_sweeps=0,
    )
    trace_dir = OUT_DIR / "continuous_trace"
    trace_dir.mkdir(exist_ok=True)
    t = time.perf_counter()
    with jax.profiler.trace(str(trace_dir)):
        result = fit_continuous_bcf(fd.X, fd.Z, fd.y, fd.propensity, cfg)
        # tau_samples is already a numpy array (transferred at end of fit)
        _ = result.tau_samples.shape
    wall = time.perf_counter() - t
    n_iters = TRACE["num_burnin"] + TRACE["num_mcmc"]
    per_iter_ms = wall * 1000 / n_iters
    print(f"  traced wall: {wall:.1f}s  ({n_iters} iters → {per_iter_ms:.1f} ms/iter)")
    return {"wall": wall, "n_iters": n_iters, "per_iter_ms": per_iter_ms}


def profile_hurdle() -> dict:
    print(f"\n=== hurdle BCF GPU at n={N:,} ===")
    fd = pytyche_clustered_realistic(n=N, seed=SEED)

    # Warmup (JIT compilation)
    print("  warmup ...")
    cfg = GPUBCFConfig(
        random_seed=SEED, num_chains=1,
        num_burnin=WARMUP["num_burnin"], num_mcmc=WARMUP["num_mcmc"],
        num_gfr_sweeps=0,
        gfr_backend="cpu",  # avoid GPU GFR JIT overhead in warmup
    )
    t = time.perf_counter()
    _ = fit_joint_hurdle_bcf(fd.X, fd.Z, fd.y, fd.propensity, cfg)
    print(f"  warmup wall: {time.perf_counter() - t:.1f}s")

    jax.profiler.save_device_memory_profile(
        str(OUT_DIR / "hurdle_memory.prof"),
    )

    # Traced run
    print("  traced run ...")
    cfg = GPUBCFConfig(
        random_seed=SEED + 1, num_chains=1,
        num_burnin=TRACE["num_burnin"], num_mcmc=TRACE["num_mcmc"],
        num_gfr_sweeps=0,
        gfr_backend="cpu",
    )
    trace_dir = OUT_DIR / "hurdle_trace"
    trace_dir.mkdir(exist_ok=True)
    t = time.perf_counter()
    with jax.profiler.trace(str(trace_dir)):
        result = fit_joint_hurdle_bcf(fd.X, fd.Z, fd.y, fd.propensity, cfg)
        # rpv_cate_samples is already numpy (transferred at end of fit)
        _ = result.rpv_cate_samples.shape
    wall = time.perf_counter() - t
    n_iters = TRACE["num_burnin"] + TRACE["num_mcmc"]
    per_iter_ms = wall * 1000 / n_iters
    print(f"  traced wall: {wall:.1f}s  ({n_iters} iters → {per_iter_ms:.1f} ms/iter)")
    return {"wall": wall, "n_iters": n_iters, "per_iter_ms": per_iter_ms}


def main() -> int:
    print(f"[gpu_profile] output dir: {OUT_DIR}")
    print(f"[gpu_profile] JAX devices: {jax.devices()}")

    cont = profile_continuous()
    hurdle = profile_hurdle()

    ratio = hurdle["per_iter_ms"] / cont["per_iter_ms"]
    print(
        f"\n[gpu_profile] continuous: {cont['per_iter_ms']:.1f} ms/iter  "
        f"hurdle: {hurdle['per_iter_ms']:.1f} ms/iter  "
        f"ratio: {ratio:.2f}×"
    )

    print("\nView traces:")
    print(f"  xprof --logdir {OUT_DIR} (or via tensorboard)")
    print(f"  pprof -web {OUT_DIR}/hurdle_memory.prof")
    print(f"  pprof -web {OUT_DIR}/continuous_memory.prof")
    return 0


if __name__ == "__main__":
    sys.exit(main())
