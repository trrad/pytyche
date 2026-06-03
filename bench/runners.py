"""Six callable wrappers — uniform ``(X, Z, y, propensity, n_chains, seed, budget)``
interface for every (algorithm, estimator-side) combination.

The six runners are::

    GPU                                CPU (stochtree)
    --------------------------------   ---------------------------------------
    run_gpu_continuous                 run_cpu_continuous_st
    run_gpu_binary                     run_cpu_binary_st
    run_gpu_joint_hurdle               run_cpu_joint_hurdle_custom

Each accepts the same arguments and returns a ``BenchResult``. Multi-chain
behaviour:

- ``run_gpu_joint_hurdle`` packs ``n_chains`` into ``jax.vmap`` batches that
  fit the GPU VRAM budget (via ``bench.vram.plan_vmap_batches``). Each batch
  is one GPU pass; batches run sequentially. So ``50k × 4ch`` is one
  4-chain vmap'd pass, ``1M × 4ch`` on a 32 GB card is two 2-chain passes.
- ``run_gpu_continuous`` and ``run_gpu_binary`` do not yet support vmap'd
  chains in their underlying fits — they run ``n_chains`` sequential
  single-chain passes.
- All three CPU runners parallelise chains via ``multiprocessing.Pool``,
  matching the pattern in stochtree's ``demo/debug/parallel_multi_chain.py``.
  Wallclock = max per-process; ``cpu_seconds_total`` = sum.
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import time
from typing import Callable

import numpy as np

from bench.stochtree_workers import (
    _pool_fit_binary_st,
    _pool_fit_continuous_st,
    _pool_fit_joint_hurdle_custom,
)
from bench.vram import (
    DEFAULT_BUDGET_FRACTION,
    gpu_total_vram_mb,
    plan_vmap_batches,
)


# ---------------------------------------------------------------------------
# Shared result dataclass
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BenchResult:
    """Uniform result type returned by every bench runner.

    Wallclock semantics:

    - ``total_seconds`` — end-to-end wallclock for all chains, including
      pool / batch orchestration overhead. This is the time a real user
      would see on the wall.
    - ``fit_seconds`` — max per-chain fit-only time; the pure compute
      wallclock if all chains were perfectly parallel.
    - ``cpu_seconds_total`` — sum of per-chain fit-only times. For CPU pool
      runs this measures aggregate CPU-time across processes; equal to
      ``fit_seconds`` when chains run sequentially (GPU paths).

    ``cate_estimates`` is the posterior-mean CATE per visitor on the metric-
    native scale. ``cate_lower_q05`` / ``cate_upper_q95`` are 5th/95th
    percentile bands across pooled posterior samples (concatenated across
    chains) — used downstream for ``coverage_90`` scorecard computation.

    ``peak_vram_mb_jax`` is sampled from JAX's XLA allocator at the end of
    the fit; the value is monotonic across the process lifetime (cumulative
    peak since process start).
    """

    total_seconds: float
    fit_seconds: float
    gfr_seconds: float | None
    mcmc_seconds: float | None
    peak_vram_mb_jax: float | None
    peak_vram_mb_nvidia: float | None
    cate_estimates: np.ndarray
    cate_lower_q05: np.ndarray | None
    cate_upper_q95: np.ndarray | None
    n_chains_actual: int
    n_samples_total: int
    cpu_seconds_total: float | None = None
    vmap_batch_plan: tuple[int, ...] = ()


def _quantiles(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row 5th/95th percentile across the sample axis.

    Expected shape ``(n, S)`` — n visitors, S pooled posterior samples.
    """
    return (
        np.quantile(samples, 0.05, axis=1).astype(np.float64),
        np.quantile(samples, 0.95, axis=1).astype(np.float64),
    )


def _vram_peak() -> float | None:
    """JAX peak device memory in MB, or ``None`` if no GPU / JAX unavailable."""
    from pytyche.diagnostics.run_monitor import probe_jax_peak_memory_mb
    val = probe_jax_peak_memory_mb()
    return val if val > 0 else None


# ---------------------------------------------------------------------------
# Pool worker functions are imported from ``bench.stochtree_workers`` —
# self-contained, no pytyche imports, no JAX init in the spawn workers.
# That separation cut CPU fit wallclock by ~25× (50k × 1ch went from 1h34m
# pathological to 4 min healthy). See bench/stochtree_workers.py.
# ---------------------------------------------------------------------------


def _run_pool(
    worker: Callable,
    args_per_chain: list[tuple],
    n_chains: int,
) -> tuple[list[float], list[np.ndarray]]:
    """Dispatch ``n_chains`` worker invocations via multiprocessing.Pool.

    Uses the 'spawn' start method explicitly: fork is incompatible with
    multithreaded code, and JAX (already loaded in the parent for any GPU
    rows preceding this one) is multithreaded. Spawn workers re-import
    cleanly so they don't inherit JAX's threading state — at the cost of
    ~1-2 s extra startup per worker. Returns (per-chain elapsed seconds,
    per-chain CATE-sample arrays).
    """
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=n_chains) as pool:
        results = pool.starmap(worker, args_per_chain)
    elapsed_list = [r[0] for r in results]
    samples_list = [r[1] for r in results]
    return elapsed_list, samples_list


# ---------------------------------------------------------------------------
# GPU runners
# ---------------------------------------------------------------------------


def run_gpu_continuous(
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    propensity: np.ndarray,
    n_chains: int,
    seed: int,
    budget: dict,
) -> BenchResult:
    """GPU continuous BCF via ``pytyche.bcf.continuous.fit_continuous_bcf``.

    ``fit_continuous_bcf`` is single-chain — runs ``n_chains`` sequential
    fits with distinct seeds and concatenates ``tau_samples`` across chains.

    ``tau_samples`` from the GPU fit are on the STANDARDIZED y-scale (the
    model standardizes ``y`` internally to ``(y - y_bar) / y_std``). To get
    CATE on the original metric-native scale we multiply by ``y_std`` —
    matches stochtree's ``bcf.tau_hat_train`` which is already de-standardized
    on the CPU side.
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.continuous import fit_continuous_bcf

    t_start = time.perf_counter()
    chain_taus: list[np.ndarray] = []
    per_chain_seconds: list[float] = []
    for chain_idx in range(n_chains):
        config = GPUBCFConfig(
            num_burnin=budget["num_burnin"],
            num_mcmc=budget["num_mcmc"],
            num_gfr_sweeps=budget["num_gfr"],
            random_seed=seed + chain_idx * 1000,
            num_chains=1,
        )
        result = fit_continuous_bcf(X, Z, y, propensity, config)
        # De-standardize: multiply by y_std to get original-scale CATE.
        tau_orig = np.asarray(result.tau_samples) * float(result.y_std)
        chain_taus.append(tau_orig)
        per_chain_seconds.append(float(result.wall_clock_seconds))

    tau_pooled = np.concatenate(chain_taus, axis=1)
    cate = tau_pooled.mean(axis=1).astype(np.float64)
    q05, q95 = _quantiles(tau_pooled)
    total = time.perf_counter() - t_start

    return BenchResult(
        total_seconds=total,
        fit_seconds=max(per_chain_seconds),
        gfr_seconds=None,
        mcmc_seconds=None,
        peak_vram_mb_jax=_vram_peak(),
        peak_vram_mb_nvidia=None,
        cate_estimates=cate,
        cate_lower_q05=q05,
        cate_upper_q95=q95,
        n_chains_actual=n_chains,
        n_samples_total=int(tau_pooled.shape[1]),
        cpu_seconds_total=float(sum(per_chain_seconds)),
        vmap_batch_plan=(1,) * n_chains,
    )


def run_gpu_binary(
    X: np.ndarray,
    Z: np.ndarray,
    y_binary: np.ndarray,
    propensity: np.ndarray,
    n_chains: int,
    seed: int,
    budget: dict,
) -> BenchResult:
    """GPU binary BCF via ``pytyche.bcf.binary.fit_binary_bcf``.

    Sequential multi-chain (no vmap support yet). CATE on the probability
    scale via the adaptive-coding probit-CDF identity (b0=-0.5, b1=+0.5).
    """
    from scipy.stats import norm

    from pytyche.bcf.binary import fit_binary_bcf
    from pytyche.bcf.config import GPUBCFConfig

    t_start = time.perf_counter()
    cate_chain_samples: list[np.ndarray] = []
    per_chain_seconds: list[float] = []
    for chain_idx in range(n_chains):
        config = GPUBCFConfig(
            num_burnin=budget["num_burnin"],
            num_mcmc=budget["num_mcmc"],
            num_gfr_sweeps=budget["num_gfr"],
            random_seed=seed + chain_idx * 1000,
            num_chains=1,
        )
        result = fit_binary_bcf(X, Z, y_binary, propensity, config)
        mu = np.asarray(result.mu_samples)
        tau = np.asarray(result.tau_samples)
        p0 = norm.cdf(mu - 0.5 * tau)
        p1 = norm.cdf(mu + 0.5 * tau)
        cate_chain_samples.append((p1 - p0).astype(np.float64))
        per_chain_seconds.append(float(result.wall_clock_seconds))

    cate_pooled = np.concatenate(cate_chain_samples, axis=1)
    cate = cate_pooled.mean(axis=1).astype(np.float64)
    q05, q95 = _quantiles(cate_pooled)
    total = time.perf_counter() - t_start

    return BenchResult(
        total_seconds=total,
        fit_seconds=max(per_chain_seconds),
        gfr_seconds=None,
        mcmc_seconds=None,
        peak_vram_mb_jax=_vram_peak(),
        peak_vram_mb_nvidia=None,
        cate_estimates=cate,
        cate_lower_q05=q05,
        cate_upper_q95=q95,
        n_chains_actual=n_chains,
        n_samples_total=int(cate_pooled.shape[1]),
        cpu_seconds_total=float(sum(per_chain_seconds)),
        vmap_batch_plan=(1,) * n_chains,
    )


def run_gpu_joint_hurdle(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    propensity: np.ndarray,
    n_chains: int,
    seed: int,
    budget: dict,
    vram_budget_mb: float | None = None,
) -> BenchResult:
    """GPU joint hurdle BCF — vmap'd chain batches sized to fit VRAM.

    Plans batches via ``bench.vram.plan_vmap_batches``: each batch is a
    single ``fit_joint_hurdle_bcf`` call with ``num_chains=batch_size`` (the
    underlying fit uses ``jax.vmap`` for parallel chains). Batches run
    sequentially. Total samples = sum of batch outputs concatenated along
    the chain axis.

    Pass ``vram_budget_mb`` to override the auto-detected budget (default:
    ``DEFAULT_BUDGET_FRACTION`` × total GPU VRAM).
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf

    if vram_budget_mb is None:
        total = gpu_total_vram_mb()
        if total is None:
            raise RuntimeError(
                "run_gpu_joint_hurdle: no GPU detected via JAX. Ensure jax[cuda*] "
                "is installed and a GPU is available."
            )
        vram_budget_mb = DEFAULT_BUDGET_FRACTION * total

    plan = plan_vmap_batches(
        n=X.shape[0],
        num_mcmc=budget["num_mcmc"],
        n_chains=n_chains,
        budget_mb=vram_budget_mb,
    )

    t_start = time.perf_counter()
    rpv_batches: list[np.ndarray] = []
    per_batch_fit_seconds: list[float] = []
    gfr_seconds_first: float | None = None
    mcmc_seconds_first: float | None = None
    chain_offset = 0
    for batch_chains in plan:
        config = GPUBCFConfig(
            num_burnin=budget["num_burnin"],
            num_mcmc=budget["num_mcmc"],
            num_gfr_sweeps=budget["num_gfr"],
            random_seed=seed + chain_offset * 1000,
            num_chains=batch_chains,
        )
        result = fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
        rpv_batches.append(np.asarray(result.rpv_cate_samples))
        per_batch_fit_seconds.append(float(result.wall_clock_seconds))
        phase = result.phase_timing or {}
        if isinstance(phase, dict) and gfr_seconds_first is None:
            gfr_seconds_first = phase.get("gfr_seconds")
            mcmc_seconds_first = phase.get("mcmc_seconds")
        chain_offset += batch_chains

    rpv_pooled = np.concatenate(rpv_batches, axis=1)
    cate = rpv_pooled.mean(axis=1).astype(np.float64)
    q05, q95 = _quantiles(rpv_pooled)
    total_wallclock = time.perf_counter() - t_start

    return BenchResult(
        total_seconds=total_wallclock,
        fit_seconds=max(per_batch_fit_seconds),
        gfr_seconds=float(gfr_seconds_first) if gfr_seconds_first is not None else None,
        mcmc_seconds=float(mcmc_seconds_first) if mcmc_seconds_first is not None else None,
        peak_vram_mb_jax=_vram_peak(),
        peak_vram_mb_nvidia=None,
        cate_estimates=cate,
        cate_lower_q05=q05,
        cate_upper_q95=q95,
        n_chains_actual=n_chains,
        n_samples_total=int(rpv_pooled.shape[1]),
        cpu_seconds_total=float(sum(per_batch_fit_seconds)),
        vmap_batch_plan=tuple(plan),
    )


# ---------------------------------------------------------------------------
# CPU stochtree runners (parallel via multiprocessing.Pool)
# ---------------------------------------------------------------------------


def run_cpu_continuous_st(
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    propensity: np.ndarray,
    n_chains: int,
    seed: int,
    budget: dict,
) -> BenchResult:
    """CPU continuous BCF via upstream ``stochtree.BCFModel`` (no fork mods).

    ``n_chains`` parallel processes via multiprocessing.Pool — same pattern
    as stochtree's own ``demo/debug/parallel_multi_chain.py``. Wallclock =
    pool wallclock; ``cpu_seconds_total`` = sum of per-process fit times.
    """
    args_per_chain = [
        (X, Z, y, propensity, budget, seed + i * 1000) for i in range(n_chains)
    ]
    t_start = time.perf_counter()
    elapsed_list, chain_taus = _run_pool(
        _pool_fit_continuous_st, args_per_chain, n_chains,
    )
    total = time.perf_counter() - t_start

    tau_pooled = np.concatenate(chain_taus, axis=1)
    cate = tau_pooled.mean(axis=1).astype(np.float64)
    q05, q95 = _quantiles(tau_pooled)

    return BenchResult(
        total_seconds=total,
        fit_seconds=max(elapsed_list),
        gfr_seconds=None,
        mcmc_seconds=None,
        peak_vram_mb_jax=None,
        peak_vram_mb_nvidia=None,
        cate_estimates=cate,
        cate_lower_q05=q05,
        cate_upper_q95=q95,
        n_chains_actual=n_chains,
        n_samples_total=int(tau_pooled.shape[1]),
        cpu_seconds_total=float(sum(elapsed_list)),
    )


def run_cpu_binary_st(
    X: np.ndarray,
    Z: np.ndarray,
    y_binary: np.ndarray,
    propensity: np.ndarray,
    n_chains: int,
    seed: int,
    budget: dict,
) -> BenchResult:
    """CPU binary BCF via upstream ``stochtree.BCFModel`` with probit (no fork mods).

    Pool-parallel ``n_chains``. CATE on the probability scale.
    """
    args_per_chain = [
        (X, Z, y_binary, propensity, budget, seed + i * 1000)
        for i in range(n_chains)
    ]
    t_start = time.perf_counter()
    elapsed_list, cate_chain_samples = _run_pool(
        _pool_fit_binary_st, args_per_chain, n_chains,
    )
    total = time.perf_counter() - t_start

    cate_pooled = np.concatenate(cate_chain_samples, axis=1)
    cate = cate_pooled.mean(axis=1).astype(np.float64)
    q05, q95 = _quantiles(cate_pooled)

    return BenchResult(
        total_seconds=total,
        fit_seconds=max(elapsed_list),
        gfr_seconds=None,
        mcmc_seconds=None,
        peak_vram_mb_jax=None,
        peak_vram_mb_nvidia=None,
        cate_estimates=cate,
        cate_lower_q05=q05,
        cate_upper_q95=q95,
        n_chains_actual=n_chains,
        n_samples_total=int(cate_pooled.shape[1]),
        cpu_seconds_total=float(sum(elapsed_list)),
    )


def run_cpu_joint_hurdle_custom(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    propensity: np.ndarray,
    n_chains: int,
    seed: int,
    budget: dict,
) -> BenchResult:
    """CPU joint hurdle via local-fork ``stochtree.hurdle_bcf.HurdleBCFModel``.

    Pool-parallel ``n_chains``. The local fork adds ndtr-based probit-CDF
    hot-loop optimisations that slightly help the CPU side; this is called
    out in ``bench/README.md``.
    """
    args_per_chain = [
        (X, Z, Y_rev, propensity, budget, seed + i * 1000)
        for i in range(n_chains)
    ]
    t_start = time.perf_counter()
    elapsed_list, rpv_chain_samples = _run_pool(
        _pool_fit_joint_hurdle_custom, args_per_chain, n_chains,
    )
    total = time.perf_counter() - t_start

    rpv_pooled = np.concatenate(rpv_chain_samples, axis=1)
    cate = rpv_pooled.mean(axis=1).astype(np.float64)
    q05, q95 = _quantiles(rpv_pooled)

    return BenchResult(
        total_seconds=total,
        fit_seconds=max(elapsed_list),
        gfr_seconds=None,
        mcmc_seconds=None,
        peak_vram_mb_jax=None,
        peak_vram_mb_nvidia=None,
        cate_estimates=cate,
        cate_lower_q05=q05,
        cate_upper_q95=q95,
        n_chains_actual=n_chains,
        n_samples_total=int(rpv_pooled.shape[1]),
        cpu_seconds_total=float(sum(elapsed_list)),
    )


# ---------------------------------------------------------------------------
# Registry — keyed by (algorithm, estimator) tuple
# ---------------------------------------------------------------------------


RunnerFn = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, dict],
    BenchResult,
]


RUNNERS: dict[tuple[str, str], RunnerFn] = {
    ("continuous", "gpu"): run_gpu_continuous,
    ("continuous", "cpu_stochtree"): run_cpu_continuous_st,
    ("binary", "gpu"): run_gpu_binary,
    ("binary", "cpu_stochtree"): run_cpu_binary_st,
    ("joint_hurdle", "gpu"): run_gpu_joint_hurdle,
    ("joint_hurdle", "cpu_stochtree"): run_cpu_joint_hurdle_custom,
}
