"""GPU VRAM budget query + peak-VRAM model + vmap-batch planner.

Joint-hurdle GPU peak VRAM (with default ``GPUBCFConfig`` and
``retain_channel_samples=False``) decomposes into three components:

- **Fixed overhead** (~8 MB): static program state.
- **Per-chain init** (~508 MB / chain): bartz forest containers, per-chain
  scratch buffers. Scales linearly in ``n_chains`` independent of n.
- **Per-(visitor × sample × chain) working set** (~13 bytes / nSC): the
  big single-allocation buffer that XLA materialises for the
  ``(channel × n × num_mcmc × n_chains)`` posterior arrays during MCMC
  composition. This is the ceiling that drives OOMs at large n.

::

    peak_vram_mb ≈ FIXED_OVERHEAD_MB
                 + PER_CHAIN_BASE_MB * n_chains
                 + (BYTES_PER_NSC * n * num_mcmc * n_chains) / 1024**2

The constants are calibrated empirically on the dev box (P5000 16 GB):

- ``20k × 1ch × S=200`` → predicted 562, observed 536 MB
- ``20k × 4ch × S=200`` → predicted 2223, observed 2119 MB
- ``100k × 4ch × S=200`` → predicted 3030, observed 2439 MB
- ``2M × 4ch × S=200`` → predicted 22.9 GB, observed OOM at 19.4 GB
  single-alloc request (``BYTES_PER_NSC = 13`` chosen to match this ceiling).

Re-calibrate via the recipe in ``bench/README.md`` for other hardware /
config (different ``num_trees``, ``max_depth``, ``retain_channel_samples``).

Budget detection
----------------
``gpu_total_vram_mb()`` returns JAX's ``bytes_limit`` — what the allocator
will actually allow. To bump that up to a target fraction of the **physical
card** (e.g. 95% of a 16 GB P5000 = 15.2 GB), the harness sets
``XLA_PYTHON_CLIENT_MEM_FRACTION`` before any JAX import. Without it, JAX's
default cap is ~73% (~11.6 GB on a 16 GB card), regardless of
``DEFAULT_BUDGET_FRACTION`` here.
"""

from __future__ import annotations

# Empirical model constants (P5000, default GPUBCFConfig).
#
# Two regimes depending on whether ``pytyche.bcf._bartz_patch`` is applied:
#
# UNPATCHED (default bartz, traverse_tree uses lax.scan(unroll=16)):
#   - K=30 bytes/nSC. Calibrated against 750k×4ch OOM (combined
#     demand ~32 bytes/nSC = 19 GB / 6e8 nSC) and 100k×4ch peak
#     (~30.5 bytes/nSC = 2439 MB / 8e7 nSC). Conservatively rejects
#     750k×4ch (predicts 19 GB > 14.4 GB budget).
#
# PATCHED (``_bartz_patch.apply_patch()`` flips traverse_tree to
# ``unroll=1``, eliminating 4 of 5 simultaneous traverse buffers):
#   - K=22 bytes/nSC. Linear fit across 1M, 1.5M, 2M, 2.5M × 1ch:
#     22.4, 21.6, 22.2, 21.6 bytes/nSC respectively (very stable).
#   - Patched 1ch ceiling on this 16 GB P5000: 2.5M visitors
#     (3M × 1ch hits a separate channel-alloc bottleneck — see below).
#   - Patched 4ch ceiling: 750k visitors (1M × 4ch still hits the
#     channel-alloc layer at +9.71 GiB single alloc).
#
# Second-layer bottleneck (not captured by this linear model):
# ``_compose_rpv_cate_jax`` materialises ``(S_total, C, n) × ~3 channels``
# of float32 = 13 bytes/nSC as a single alloc. This becomes the OOM cause
# at very large n once the patch removes the traverse-tree alloc:
#   - 1M × 4 × 200 = 8e8 nSC → 9.71 GiB attempted → OOM
#   - 3M × 1 × 200 = 6e8 nSC → 7.35 GiB attempted → OOM
# Addressing this requires Lever C (lax.map on n-axis) — out of scope here.
#
# The constants below default to the UNPATCHED regime — the bench harness
# does not auto-apply the patch (it's still an experimental monkey-patch).
# Override via ``--patched-vram-model`` on the harness CLI, or pass the
# constants directly to ``estimate_joint_hurdle_peak_vram_mb()``.
FIXED_OVERHEAD_MB: float = 8.0
PER_CHAIN_BASE_MB: float = 508.0
BYTES_PER_NSC: float = 30.0

# Patched-regime constant — use when ``_bartz_patch.apply_patch()`` is in effect.
BYTES_PER_NSC_PATCHED: float = 22.0

# Fraction of JAX's bytes_limit (which is itself a fraction of physical
# VRAM, controlled by XLA_PYTHON_CLIENT_MEM_FRACTION) that the planner is
# willing to commit. 95% leaves a small headroom for transient peaks not
# fully captured by the linear model.
DEFAULT_BUDGET_FRACTION: float = 0.95


def gpu_total_vram_mb() -> float | None:
    """JAX's allowed VRAM ceiling (``bytes_limit``) on the first GPU, in MB.

    This reflects ``XLA_PYTHON_CLIENT_MEM_FRACTION × physical_VRAM`` (default
    ~73%). To use 95% of physical VRAM, set
    ``XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`` before any JAX import.

    Returns ``None`` if no GPU is available or JAX is not importable.
    """
    try:
        import jax
        gpus = [d for d in jax.local_devices() if d.platform == "gpu"]
        if not gpus:
            return None
        stats = gpus[0].memory_stats()
        if not stats:
            return None
        bytes_limit = stats.get("bytes_limit", 0)
        return float(bytes_limit) / (1024 * 1024) if bytes_limit > 0 else None
    except Exception:
        return None


def estimate_joint_hurdle_peak_vram_mb(
    n: int,
    num_mcmc: int,
    n_chains: int,
    fixed_overhead_mb: float = FIXED_OVERHEAD_MB,
    per_chain_base_mb: float = PER_CHAIN_BASE_MB,
    bytes_per_nsc: float = BYTES_PER_NSC,
) -> float:
    """Predicted peak VRAM in MB for joint-hurdle GPU at ``(n, num_mcmc, n_chains)``.

    See module docstring for the model. The default constants are calibrated
    against the OOM ceiling at 2M×4ch — they over-predict steady-state peak
    at smaller n by ~20%, but the planner needs the alloc-demand ceiling to
    avoid OOMs.
    """
    linear = (bytes_per_nsc * n * num_mcmc * n_chains) / (1024 * 1024)
    return fixed_overhead_mb + per_chain_base_mb * n_chains + linear


def plan_vmap_batches(
    n: int,
    num_mcmc: int,
    n_chains: int,
    budget_mb: float,
    fixed_overhead_mb: float = FIXED_OVERHEAD_MB,
    per_chain_base_mb: float = PER_CHAIN_BASE_MB,
    bytes_per_nsc: float = BYTES_PER_NSC,
) -> list[int]:
    """Pack ``n_chains`` chains into vmap batches that each fit ``budget_mb``.

    Returns a list of per-batch chain counts whose sum equals ``n_chains``.
    Greedy: pick the largest divisor of ``n_chains`` whose estimated VRAM
    fits the budget; repeat until all chains are scheduled.

    Examples on a 16 GB P5000 with ``XLA_PYTHON_CLIENT_MEM_FRACTION=0.95``
    (JAX bytes_limit ≈ 15.2 GB), ``DEFAULT_BUDGET_FRACTION=0.95``
    (effective budget ≈ 14.4 GB), ``num_mcmc=200``:

    - ``plan_vmap_batches(50_000, 200, 4, 14_400)`` → ``[4]``  (~2.5 GB)
    - ``plan_vmap_batches(500_000, 200, 4, 14_400)`` → ``[4]`` (~7 GB)
    - ``plan_vmap_batches(1_000_000, 200, 4, 14_400)`` → ``[4]`` (~12 GB, fits)
    - ``plan_vmap_batches(1_500_000, 200, 4, 14_400)`` → ``[2, 2]`` (4ch ~17 GB, doesn't fit)
    - ``plan_vmap_batches(3_000_000, 200, 4, 14_400)`` → ``[1, 1, 1, 1]`` (sequential)

    If even a single chain does not fit the budget, returns ``[1] * n_chains``
    and lets the runner attempt it anyway — surfacing the OOM is the right
    failure mode (per the "errors must be visible" principle).
    """
    if n_chains <= 0:
        raise ValueError(f"n_chains must be positive, got {n_chains}")

    # Largest batch size that fits, prefer divisors of n_chains for evenness.
    max_batch = n_chains
    while max_batch > 0:
        est = estimate_joint_hurdle_peak_vram_mb(
            n, num_mcmc, max_batch,
            fixed_overhead_mb, per_chain_base_mb, bytes_per_nsc,
        )
        if est <= budget_mb and n_chains % max_batch == 0:
            n_batches = n_chains // max_batch
            return [max_batch] * n_batches
        max_batch -= 1

    # Even single-chain doesn't fit per the model — return all-ones and let
    # the runner surface the OOM.
    return [1] * n_chains
