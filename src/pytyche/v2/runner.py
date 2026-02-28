"""v2 runner — scenario ID construction and single-run pipeline."""

from __future__ import annotations

import dataclasses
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

    def _serialize(v: float | int) -> str:
        if isinstance(v, bool):
            raise TypeError(f"Unsupported knob type: {type(v).__name__}")
        if isinstance(v, float):
            return f"{v:g}"
        if isinstance(v, int):
            return str(v)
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
