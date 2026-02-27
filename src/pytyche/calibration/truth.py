"""
CalibrationTruth — typed contract for ground-truth payloads in calibration runs.

Provides:
    MetricFamily    — string enum of metric family taxonomy values
    CalibrationTruth — frozen dataclass holding extracted ground-truth fields
    extract_calibration_truth() — fail-closed extractor from ExperimentData

The extractor validates the ground_truth dict from ExperimentData with
fail-closed semantics — any missing or ill-typed field raises ValueError
immediately. No silent defaults or fallbacks.

_COMPONENT_REGISTRY defines the canonical effect_components key sets per
metric_id, to be used for registry-driven component validation by callers.
"""

from __future__ import annotations

import dataclasses
import enum

from pytyche.contracts import ExperimentData
from pytyche.models.metrics import get_metric_spec


class MetricFamily(str, enum.Enum):
    """Abstract metric family taxonomy."""

    BINARY = "binary"
    HURDLE_REAL = "hurdle_real"
    REAL = "real"


@dataclasses.dataclass(frozen=True)
class CalibrationTruth:
    """Validated ground-truth for a single calibration run.

    Fields:
        effect: Absolute metric-native treatment effect.
        metric_id: Canonical metric name (e.g. "conversion_rate").
        metric_family: Abstract family taxonomy value (e.g. "binary").
        effect_components: Decomposition of the effect by named component.
    """

    effect: float
    metric_id: str
    metric_family: str
    effect_components: dict[str, float]


# Registry mapping metric_id -> exact set of expected effect_components keys.
_COMPONENT_REGISTRY: dict[str, frozenset[str]] = {
    "conversion_rate": frozenset({"conv_effect"}),
    "revenue_per_visitor": frozenset({"conv_effect", "aov_effect"}),
    "average_order_value": frozenset({"aov_effect"}),
}


def extract_calibration_truth(data: ExperimentData) -> CalibrationTruth:
    """Extract and validate a CalibrationTruth from ExperimentData.

    Validates the ground_truth dict with fail-closed semantics — every
    missing or invalid field raises ValueError immediately. No silent
    defaults or fallbacks.

    Args:
        data: ExperimentData whose ground_truth dict is validated.

    Returns:
        A frozen CalibrationTruth with all fields validated.

    Raises:
        ValueError: If ground_truth is None, any required field is missing,
            effect is not numeric (int or float), effect_components is not a
            dict, or any effect_components value is not numeric.
    """
    if data.ground_truth is None:
        raise ValueError("ground_truth is required but was None")

    gt = data.ground_truth

    # Validate required fields are present
    _required = ("effect", "metric_id", "metric_family", "effect_components")
    for field in _required:
        if field not in gt:
            raise ValueError(f"ground_truth is missing required field: '{field}'")

    # Validate effect is numeric
    effect_raw = gt["effect"]
    if not isinstance(effect_raw, (int, float)) or isinstance(effect_raw, bool):
        raise ValueError(
            f"ground_truth 'effect' must be numeric (int or float), got {type(effect_raw).__name__!r}"
        )

    # Validate effect_components is a dict
    components_raw = gt["effect_components"]
    if not isinstance(components_raw, dict):
        raise ValueError(
            f"ground_truth 'effect_components' must be a dict, got {type(components_raw).__name__!r}"
        )

    # Validate each value in effect_components is numeric
    for key, val in components_raw.items():
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ValueError(
                f"ground_truth 'effect_components[{key!r}]' must be numeric, "
                f"got {type(val).__name__!r} for key '{key}'"
            )

    metric_id: str = gt["metric_id"]
    metric_family_raw: str = gt["metric_family"]

    # Cross-check metric_id matches the experiment's actual metric
    if metric_id != data.metric:
        raise ValueError(
            f"ground_truth metric_id {metric_id!r} does not match "
            f"ExperimentData.metric {data.metric!r}"
        )

    # Validate effect_components keys match registry
    expected_keys = _COMPONENT_REGISTRY.get(metric_id)
    if expected_keys is None:
        raise ValueError(
            f"Unknown metric_id {metric_id!r} for component validation. "
            f"Known: {sorted(_COMPONENT_REGISTRY)}"
        )
    actual_keys = frozenset(components_raw.keys())
    if actual_keys != expected_keys:
        raise ValueError(
            f"effect_components keys mismatch for metric_id={metric_id!r}: "
            f"expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
        )

    # Cross-check metric_family against MetricSpec registry
    spec = get_metric_spec(metric_id)
    expected_family = spec.metric_family
    if metric_family_raw != expected_family:
        raise ValueError(
            f"metric_family mismatch for metric_id={metric_id!r}: "
            f"ground_truth says {metric_family_raw!r}, registry says {expected_family!r}"
        )

    return CalibrationTruth(
        effect=float(effect_raw),
        metric_id=metric_id,
        metric_family=metric_family_raw,
        effect_components=dict(components_raw),
    )
