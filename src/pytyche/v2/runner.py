"""v2 runner — scenario ID construction and single-run pipeline.

Stubs only. Implementation deferred to GREEN phase.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from pytyche.v2.analyze import SamplingConfig, analyze_v2
from pytyche.v2.calibrate import OracleConfig, calibrate_v2
from pytyche.v2.contracts import CalibrationRecord
from pytyche.v2.generate_core import V2GeneratorConfig, generate_v2_core

if TYPE_CHECKING:
    from pytyche.v2.comparison import MonitoringThresholds


def make_scenario_id(metadata: dict) -> str:
    """Return a deterministic scenario identifier from scenario metadata.

    Stub — not yet implemented.
    """
    raise NotImplementedError("make_scenario_id not yet implemented")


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

    Stub — not yet implemented.
    """
    raise NotImplementedError("run_single not yet implemented")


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

    Stub — not yet implemented.
    """
    raise NotImplementedError("run_scenario not yet implemented")


def run_suite(
    scenario_specs: list[dict[str, Any]],
    seeds: list[int],
    oracle: OracleConfig,
    sampling: SamplingConfig | None,
    ci_level: float,
    min_practical_effect: float = 0.02,
    monitoring_thresholds: "MonitoringThresholds | None" = None,
) -> list[CalibrationRecord]:
    """Iterate over scenario specs, call run_scenario for each, return flat list.

    Stub — not yet implemented.
    """
    raise NotImplementedError("run_suite not yet implemented")
