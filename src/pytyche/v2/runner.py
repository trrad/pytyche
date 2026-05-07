"""v2 runner — scenario ID construction and single/parallel run pipelines."""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import shutil
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import TYPE_CHECKING, Any, Callable

from pytyche.v2.analyze import SamplingConfig, analyze_v2
from pytyche.v2.calibrate import OracleConfig, calibrate_v2
from pytyche.v2.contracts import CalibrationRecord
from pytyche.v2.generate_core import V2GeneratorConfig, generate_v2_core

if TYPE_CHECKING:
    from pytyche.v2.comparison import MonitoringThresholds


def make_scenario_id(metadata: dict) -> str:
    """Return a deterministic scenario identifier from scenario metadata.

    For single scenarios (no extra knobs beyond scenario_class and seed),
    returns just the scenario class name. For sweep scenarios, returns a
    pipe-delimited string encoding the class name and sorted knob values.

    Canonicalization rules:
    - Exclude ``scenario_class`` and ``seed`` from the knob portion.
    - Sort remaining keys alphabetically.
    - Floats serialized via ``g`` format (no trailing zeros).
    - Ints serialized via ``str()``.
    """
    scenario_class = metadata["scenario_class"]
    excluded = {"scenario_class", "seed"}
    knobs = {k: v for k, v in metadata.items() if k not in excluded}

    if not knobs:
        return scenario_class

    def _serialize(v: float | int | str) -> str:
        if isinstance(v, bool):
            raise TypeError(f"Unsupported knob type: {type(v).__name__}")
        if isinstance(v, float):
            return f"{v:g}"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            return v
        raise TypeError(f"Unsupported knob type: {type(v).__name__}")

    knob_parts = "|".join(
        f"{k}={_serialize(v)}" for k, v in sorted(knobs.items())
    )
    return f"{scenario_class}|{knob_parts}"


def run_single(
    config: V2GeneratorConfig,
    oracle: OracleConfig,
    scenario_id: str,
    seed: int,
    sampling: SamplingConfig | None,
    ci_level: float,
    min_practical_effect: float = 0.02,
    monitoring_thresholds: "MonitoringThresholds | None" = None,
) -> CalibrationRecord:
    """Chain generate_v2_core → analyze_v2 → calibrate_v2 for one seed.

    Overrides the config's seed and experiment_id before generation via
    ``dataclasses.replace``.  Discards the DiagnosticsBundle from analyze_v2.
    """
    run_config = dataclasses.replace(config, seed=seed, experiment_id=f"{scenario_id}-seed{seed}")
    bundle = generate_v2_core(run_config)
    result, _ = analyze_v2(
        bundle.observed,
        sampling=sampling,
        ci_level=ci_level,
        min_practical_effect=min_practical_effect,
        monitoring_thresholds=monitoring_thresholds,
    )
    return calibrate_v2(result, bundle.truth, oracle, scenario_id, seed)


def run_scenario(
    scenario_fn: Callable[..., tuple[V2GeneratorConfig, dict]],
    scenario_kwargs: dict[str, Any],
    seeds: list[int],
    oracle: OracleConfig,
    sampling: SamplingConfig | None,
    ci_level: float,
    min_practical_effect: float = 0.02,
    monitoring_thresholds: "MonitoringThresholds | None" = None,
) -> list[CalibrationRecord]:
    """Call scenario_fn per seed and run_single for each (config, seed) pair.

    Computes scenario_id from the first call's metadata and reuses it for
    all subsequent seeds (scenario_id is stable across seeds by contract).
    """
    records: list[CalibrationRecord] = []
    scenario_id: str | None = None

    for seed in seeds:
        config, metadata = scenario_fn(seed=seed, **scenario_kwargs)
        current_id = make_scenario_id(metadata)
        if scenario_id is None:
            scenario_id = current_id
        elif current_id != scenario_id:
            raise ValueError(
                f"Scenario metadata is not seed-stable: seed {seed} produced "
                f"scenario_id {current_id!r}, expected {scenario_id!r}"
            )
        record = run_single(
            config=config,
            oracle=oracle,
            scenario_id=scenario_id,
            seed=seed,
            sampling=sampling,
            ci_level=ci_level,
            min_practical_effect=min_practical_effect,
            monitoring_thresholds=monitoring_thresholds,
        )
        records.append(record)

    return records


def run_suite(
    scenarios: list[tuple[Callable[..., tuple[V2GeneratorConfig, dict]], dict[str, Any]]],
    seeds: list[int],
    oracle: OracleConfig,
    sampling: SamplingConfig | None,
    ci_level: float,
    min_practical_effect: float = 0.02,
    monitoring_thresholds: "MonitoringThresholds | None" = None,
) -> list[CalibrationRecord]:
    """Iterate over scenario specs, call run_scenario for each, return flat list.

    For each (scenario_fn, scenario_kwargs) in scenarios, calls run_scenario and
    extends the accumulator with the returned records.  All per-scenario lists are
    flattened into a single list before returning.
    """
    records: list[CalibrationRecord] = []
    for scenario_fn, scenario_kwargs in scenarios:
        records.extend(
            run_scenario(
                scenario_fn=scenario_fn,
                scenario_kwargs=scenario_kwargs,
                seeds=seeds,
                oracle=oracle,
                sampling=sampling,
                ci_level=ci_level,
                min_practical_effect=min_practical_effect,
                monitoring_thresholds=monitoring_thresholds,
            )
        )
    return records


def _init_worker(base_dir: str) -> None:
    """Configure per-worker isolation for parallel model fitting.

    Sets per-worker PyTensor compiledir (avoids .lock contention) and caps
    XLA threading (avoids cgroup pids_limit exhaustion at scale).
    """
    worker_dir = os.path.join(base_dir, f"w_{os.getpid()}")
    os.makedirs(worker_dir, exist_ok=True)

    # Append compiledir to existing PYTENSOR_FLAGS (preserves blas__ldflags etc.).
    existing_pt = os.environ.get("PYTENSOR_FLAGS", "")
    compiledir_flag = f"compiledir={worker_dir}"
    os.environ["PYTENSOR_FLAGS"] = (
        f"{existing_pt},{compiledir_flag}" if existing_pt else compiledir_flag
    )

    # Cap XLA Eigen thread pool to 1 thread per worker. Each worker runs chains
    # sequentially (cores=1), so intra-worker parallelism just wastes threads.
    existing_xla = os.environ.get("XLA_FLAGS", "")
    if "--xla_cpu_multi_thread_eigen" not in existing_xla:
        os.environ["XLA_FLAGS"] = (
            f"{existing_xla} --xla_cpu_multi_thread_eigen=false".strip()
        )


def _run_single_task(task: dict[str, Any]) -> CalibrationRecord:
    """Top-level worker function for ProcessPoolExecutor (must be picklable).

    Accepts a dict to avoid multiple positional args in pool.submit().
    Calls run_single after regenerating the config from the scenario function.
    """
    scenario_fn = task["scenario_fn"]
    config, _metadata = scenario_fn(seed=task["seed"], **task["scenario_kwargs"])
    return run_single(
        config=config,
        oracle=task["oracle"],
        scenario_id=task["scenario_id"],
        seed=task["seed"],
        sampling=task["sampling"],
        ci_level=task["ci_level"],
        min_practical_effect=task["min_practical_effect"],
        monitoring_thresholds=task["monitoring_thresholds"],
    )


def run_suite_parallel(
    scenarios: list[tuple[Callable[..., tuple[V2GeneratorConfig, dict]], dict[str, Any]]],
    seeds: list[int],
    oracle: OracleConfig,
    sampling: SamplingConfig | None,
    ci_level: float,
    min_practical_effect: float = 0.02,
    monitoring_thresholds: "MonitoringThresholds | None" = None,
    max_workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    heartbeat: Callable[[int, int, int, float], None] | None = None,
    poll_interval_s: float = 1.0,
    stall_timeout_s: float | None = None,
) -> list[CalibrationRecord]:
    """Like run_suite, but parallelizes across (scenario, seed) pairs.

    Each (scenario_fn, seed) combination is submitted as an independent task
    to a ProcessPoolExecutor. JIT compilation cost is paid once per worker
    process, then amortized across subsequent fits.

    Args:
        max_workers: Number of worker processes. Defaults to half the CPU
            count (assuming 2 cores per fit for chain parallelism).
        progress: Optional callback ``(completed, total) -> None`` called
            after each task completes. Useful for progress bars.
        heartbeat: Optional callback
            ``(completed, total, pending, seconds_since_last_completion) -> None``
            called at each poll interval while tasks are still pending.
        poll_interval_s: Poll interval in seconds for heartbeat/progress checks.
        stall_timeout_s: Optional timeout in seconds since the last completed
            task. If exceeded, pending tasks are cancelled and ``TimeoutError``
            is raised.

    Returns:
        Flat list of CalibrationRecord, same as run_suite.
    """
    if max_workers is None:
        max_workers = max(1, (os.cpu_count() or 4) // 2)

    # Pre-expand tasks and validate scenario_id stability.
    tasks: list[dict[str, Any]] = []
    for scenario_fn, scenario_kwargs in scenarios:
        # Validate seed stability by checking first seed's ID.
        _config_0, meta_0 = scenario_fn(seed=seeds[0], **scenario_kwargs)
        scenario_id = make_scenario_id(meta_0)

        for seed in seeds:
            tasks.append({
                "scenario_fn": scenario_fn,
                "scenario_kwargs": scenario_kwargs,
                "seed": seed,
                "oracle": oracle,
                "scenario_id": scenario_id,
                "sampling": sampling,
                "ci_level": ci_level,
                "min_practical_effect": min_practical_effect,
                "monitoring_thresholds": monitoring_thresholds,
            })

    total = len(tasks)
    records: list[CalibrationRecord] = []

    # Per-worker compiledirs avoid PyTensor .lock contention across processes.
    compiledir_root = tempfile.mkdtemp(prefix="pytyche_compiledir_")
    try:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(compiledir_root,),
        ) as pool:
            futures = {pool.submit(_run_single_task, t): t for t in tasks}
            pending = set(futures.keys())
            completed = 0
            last_completion_ts = time.monotonic()

            while pending:
                done, still_pending = wait(
                    pending,
                    timeout=poll_interval_s,
                    return_when=FIRST_COMPLETED,
                )
                pending = still_pending
                now = time.monotonic()
                since_last_completion = now - last_completion_ts

                if not done:
                    if heartbeat is not None:
                        heartbeat(completed, total, len(pending), since_last_completion)
                    if stall_timeout_s is not None and since_last_completion > stall_timeout_s:
                        for fut in pending:
                            fut.cancel()
                        raise TimeoutError(
                            "run_suite_parallel stalled: "
                            f"no task completion for {since_last_completion:.1f}s "
                            f"(timeout={stall_timeout_s:.1f}s, "
                            f"completed={completed}, total={total}, pending={len(pending)})"
                        )
                    continue

                for future in done:
                    records.append(future.result())
                    completed += 1
                    last_completion_ts = now
                    if progress is not None:
                        progress(completed, total)
    finally:
        shutil.rmtree(compiledir_root, ignore_errors=True)

    return records
