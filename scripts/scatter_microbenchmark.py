"""Scatter-add microbenchmark: batched atomics vs sort-based methods.

Compares three scatter-add strategies for BCF sufficient statistics:
  (a) Current: batched atomics via _fused_scatter_add (CAS-loop float32)
  (b) argsort + jax.ops.segment_sum
  (c) argsort + cumsum + boundary indexing (avoids segment_sum bugs)

Tests correctness against naive reference, then benchmarks across the
BCF-relevant parameter space.

Usage:
  python scripts/scatter_microbenchmark.py                 # full sweep
  python scripts/scatter_microbenchmark.py --quick          # reduced matrix
  python scripts/scatter_microbenchmark.py --n 1000000 --size 64  # single point
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
from rich.console import Console
from rich.table import Table

console = Console(width=110)


# ---------------------------------------------------------------------------
# Method implementations
# ---------------------------------------------------------------------------

_DEFAULT_NUM_BATCHES = 1024


def scatter_batched_atomics(
    indices: jax.Array,
    values_stack: jax.Array,
    size: int,
    num_batches: int = _DEFAULT_NUM_BATCHES,
) -> jax.Array:
    """Current production method: batched atomics (from gpu_bcf.py)."""
    k = values_stack.shape[0]
    n = indices.shape[0]
    batch_idx = jnp.arange(n) % num_batches
    k_idx = jnp.arange(k)[:, jnp.newaxis]
    return (
        jnp.zeros((k, size, num_batches), jnp.float32)
        .at[k_idx, indices, batch_idx]
        .add(values_stack)
        .sum(axis=2)
    )


def scatter_sort_segment_sum(
    indices: jax.Array,
    values_stack: jax.Array,
    size: int,
) -> jax.Array:
    """Sort indices, then use segment_sum for contention-free aggregation."""
    order = jnp.argsort(indices)
    sorted_idx = indices[order]
    sorted_vals = values_stack[:, order]  # (k, n)

    # segment_sum over sorted segments
    def _segment_one(vals):
        return jax.ops.segment_sum(vals, sorted_idx, num_segments=size)

    return jax.vmap(_segment_one)(sorted_vals)  # (k, size)


def scatter_sort_cumsum(
    indices: jax.Array,
    values_stack: jax.Array,
    size: int,
) -> jax.Array:
    """Sort indices, then cumsum + searchsorted boundary extraction.

    Avoids segment_sum (which has known JAX bugs for some dtypes).
    Uses searchsorted to find first/last positions of each bin in the
    sorted index array, then extracts segment sums via cumsum differences.
    """
    order = jnp.argsort(indices)
    sorted_idx = indices[order]
    sorted_vals = values_stack[:, order]  # (k, n)

    # Cumulative sum along sorted values, prepend zero for boundary math
    cum = jnp.cumsum(sorted_vals, axis=1)  # (k, n)
    cum_ext = jnp.concatenate(
        [jnp.zeros((values_stack.shape[0], 1), jnp.float32), cum], axis=1,
    )  # (k, n+1)

    # For each output bin j, find [first, last) positions via searchsorted
    bins = jnp.arange(size)
    first_pos = jnp.searchsorted(sorted_idx, bins, side="left")   # (size,)
    last_pos = jnp.searchsorted(sorted_idx, bins, side="right")   # (size,) exclusive

    # sum[j] = cum_ext[:, last_pos[j]] - cum_ext[:, first_pos[j]]
    return cum_ext[:, last_pos] - cum_ext[:, first_pos]  # (k, size)


def scatter_naive(
    indices: jax.Array,
    values_stack: jax.Array,
    size: int,
) -> jax.Array:
    """Naive reference: jnp.zeros().at[].add() — single-shot, high contention."""
    k = values_stack.shape[0]
    k_idx = jnp.arange(k)[:, jnp.newaxis]
    return jnp.zeros((k, size), jnp.float32).at[k_idx, indices].add(values_stack)


# ---------------------------------------------------------------------------
# Benchmark harness
# ---------------------------------------------------------------------------

METHODS = {
    "batched_atomics": scatter_batched_atomics,
    "sort_segment_sum": scatter_sort_segment_sum,
    "sort_cumsum": scatter_sort_cumsum,
}


def check_correctness(n: int, size: int, k: int, seed: int = 0):
    """Verify all methods match naive reference."""
    rng = np.random.default_rng(seed)
    indices = jnp.array(rng.integers(0, size, n), dtype=jnp.int32)
    values = jnp.array(rng.standard_normal((k, n)), dtype=jnp.float32)

    ref = scatter_naive(indices, values, size)
    jax.block_until_ready(ref)

    for name, fn in METHODS.items():
        result = fn(indices, values, size)
        jax.block_until_ready(result)
        max_err = float(jnp.max(jnp.abs(result - ref)))
        # Float32 scatter-add ordering can cause small differences
        atol = 1e-2 if n >= 1_000_000 else 1e-3
        if max_err > atol:
            console.print(f"[red]CORRECTNESS FAIL[/] {name}: max_err={max_err:.6f} (atol={atol})")
            return False
        else:
            console.print(f"  [green]OK[/] {name}: max_err={max_err:.6f}")
    return True


def benchmark_one(
    fn,
    indices: jax.Array,
    values: jax.Array,
    size: int,
    warmup: int = 20,
    iters: int = 100,
) -> float:
    """Time a scatter method, return median seconds."""
    # Warmup
    for _ in range(warmup):
        r = fn(indices, values, size)
        jax.block_until_ready(r)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        r = fn(indices, values, size)
        jax.block_until_ready(r)
        times.append(time.perf_counter() - t0)

    return float(np.median(times))


def run_benchmark(
    ns: list[int],
    sizes: list[int],
    ks: list[int],
    warmup: int = 20,
    iters: int = 100,
    seed: int = 0,
) -> list[dict]:
    """Run full benchmark matrix."""
    results = []
    rng = np.random.default_rng(seed)
    total = len(ns) * len(sizes) * len(ks)
    idx = 0

    for n in ns:
        for size in sizes:
            for k in ks:
                idx += 1
                console.print(
                    f"[{idx}/{total}] n={n:,}, size={size}, k={k}",
                    end="  ",
                )

                indices = jnp.array(rng.integers(0, size, n), dtype=jnp.int32)
                values = jnp.array(
                    rng.standard_normal((k, n)), dtype=jnp.float32,
                )

                row: dict[str, int | float] = {"n": n, "size": size, "k": k}
                times_str = []

                for name, fn in METHODS.items():
                    t = benchmark_one(
                        fn, indices, values, size,
                        warmup=warmup, iters=iters,
                    )
                    row[name] = round(t * 1000, 3)  # ms
                    times_str.append(f"{name}={t*1000:.2f}ms")

                console.print("  ".join(times_str))
                results.append(row)

    return results


def main():
    parser = argparse.ArgumentParser(description="Scatter-add microbenchmark")
    parser.add_argument("--quick", action="store_true",
                        help="Reduced test matrix for fast iteration")
    parser.add_argument("--n", type=int, default=None,
                        help="Single n value (overrides matrix)")
    parser.add_argument("--size", type=int, default=None,
                        help="Single size value (overrides matrix)")
    parser.add_argument("--k", type=int, default=None,
                        help="Single k value (overrides matrix)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    console.rule("[bold]Scatter-Add Microbenchmark[/]")
    devs = jax.devices()
    console.print(f"JAX devices: {[str(d) for d in devs]}")

    # Correctness check first
    console.rule("Correctness Check")
    console.print("Small scale (n=10k, size=64, k=4):")
    ok1 = check_correctness(10_000, 64, 4)
    console.print("Medium scale (n=100k, size=256, k=8):")
    ok2 = check_correctness(100_000, 256, 8)
    if not (ok1 and ok2):
        console.print("[red bold]Correctness check failed — aborting benchmark[/]")
        return

    # Build test matrix
    if args.n is not None:
        ns = [args.n]
        sizes = [args.size or 64]
        ks = [args.k or 8]
    elif args.quick:
        ns = [250_000, 1_000_000]
        sizes = [64, 256]
        ks = [4, 8]
    else:
        ns = [250_000, 1_000_000, 4_000_000, 8_000_000]
        sizes = [64, 256, 1024, 2048]
        ks = [1, 4, 8]

    console.rule("Benchmark")
    console.print(f"Matrix: {len(ns)} n × {len(sizes)} size × {len(ks)} k = {len(ns)*len(sizes)*len(ks)} configs")
    console.print(f"Warmup={args.warmup}, iters={args.iters}")

    results = run_benchmark(
        ns, sizes, ks,
        warmup=args.warmup, iters=args.iters, seed=args.seed,
    )

    # Summary table
    console.rule("Results (ms)")
    table = Table(title="Scatter-Add Timing (median ms)")
    table.add_column("n", justify="right")
    table.add_column("size", justify="right")
    table.add_column("k", justify="right")
    table.add_column("batched_atomics", justify="right")
    table.add_column("sort_segment", justify="right")
    table.add_column("sort_cumsum", justify="right")
    table.add_column("best", justify="center")
    table.add_column("speedup", justify="right")

    for r in results:
        method_times: dict[str, float] = {
            "batched_atomics": float(r["batched_atomics"]),
            "sort_segment_sum": float(r["sort_segment_sum"]),
            "sort_cumsum": float(r["sort_cumsum"]),
        }
        best = min(method_times, key=lambda k: method_times[k])
        baseline = method_times["batched_atomics"]
        best_time = method_times[best]
        speedup = baseline / best_time if best_time > 0 else float("inf")

        best_label = {
            "batched_atomics": "atomic",
            "sort_segment_sum": "seg_sum",
            "sort_cumsum": "cumsum",
        }[best]

        # Color the best value green
        def _fmt(name, val):
            s = f"{val:.2f}"
            return f"[green]{s}[/]" if name == best else s

        table.add_row(
            f"{r['n']:,}",
            str(r["size"]),
            str(r["k"]),
            _fmt("batched_atomics", r["batched_atomics"]),
            _fmt("sort_segment_sum", r["sort_segment_sum"]),
            _fmt("sort_cumsum", r["sort_cumsum"]),
            best_label,
            f"{speedup:.2f}x" if best != "batched_atomics" else "-",
        )

    console.print(table)

    # Decision summary
    console.rule("Decision")
    # Check primary regime: n=1M, size=64-256, k=8
    primary = [r for r in results if r["n"] == 1_000_000 and r["size"] <= 256 and r["k"] == 8]
    if primary:
        for r in primary:
            best_sort = min(r["sort_segment_sum"], r["sort_cumsum"])
            ratio = r["batched_atomics"] / best_sort if best_sort > 0 else 0
            console.print(
                f"  n=1M, size={r['size']}, k=8: "
                f"atomic={r['batched_atomics']:.2f}ms, "
                f"best_sort={best_sort:.2f}ms, "
                f"ratio={ratio:.2f}x"
            )
            if ratio >= 2.0:
                console.print("  [green]-> Adopt sort-based (>=2x speedup)[/]")
            else:
                console.print("  [yellow]-> Keep batched atomics (<2x)[/]")
    else:
        console.print("  Primary regime (n=1M) not in test matrix")


if __name__ == "__main__":
    main()
