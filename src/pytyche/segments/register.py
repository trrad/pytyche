"""
Feature rule to SegmentDefinition conversion and segment registration.

Converts a PyTyche SegmentResult's feature_rules dict into a
SegmentDefinition compatible with the registry YAML schema, and provides
register_segment() for writing that definition to the registry on disk.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from pytyche.contracts import SegmentResult
from pytyche.segments.schema import SegmentDefinition


class SegmentRegistryConflictError(Exception):
    """Raised when register_segment() would overwrite an existing definition."""


def register_segment(
    segment: SegmentResult,
    experiment_id: str,
    registry_path: Path,
) -> Path:
    """Convert a SegmentResult into a registry YAML file and write it to disk.

    Args:
        segment: The SegmentResult to register.
        experiment_id: The experiment ID from which this segment was discovered.
        registry_path: Directory to write the YAML file into.

    Returns:
        The Path to the written YAML file.

    Raises:
        SegmentRegistryConflictError: If a file with the same derived key
            already exists in registry_path.
        ValueError: If segment.stability_score is None.
    """
    if segment.stability_score is None:
        raise ValueError(
            "register_segment() requires a stability_score on the SegmentResult"
        )

    provenance: dict[str, Any] = {
        "source_experiment_id": experiment_id,
        "discovered_at": datetime.now(tz=timezone.utc).isoformat(),
        "discovery_method": "hte_causal_forest",
        "stability_score": segment.stability_score,
    }

    definition = rules_to_definition(
        segment.feature_rules,
        segment,
        experiment_id,
        provenance=provenance,
    )

    output_path = registry_path / f"{definition.key}.yaml"

    if output_path.exists():
        raise SegmentRegistryConflictError(
            f"Key '{definition.key}' already exists at {output_path}"
        )

    raw = dataclasses.asdict(definition)
    output_path.write_text(yaml.dump(raw, default_flow_style=False, allow_unicode=True))

    return output_path

# Map from feature_rules operator symbols to YAML schema operator names.
_OPERATOR_MAP: dict[str, str] = {
    ">": "gt",
    ">=": "gte",
    "<": "lt",
    "<=": "lte",
}


def rules_to_definition(
    feature_rules: dict[str, Any],
    segment: SegmentResult,
    experiment_id: str,
    provenance: dict[str, Any] | None = None,
) -> SegmentDefinition:
    """Convert feature_rules and a SegmentResult into a SegmentDefinition.

    Args:
        feature_rules: Dict mapping feature names to equality values (str)
            or threshold dicts (e.g. {">": 10.0}).
        segment: The SegmentResult providing description and other metadata.
        experiment_id: The experiment ID this segment was discovered in.
        provenance: Optional provenance metadata dict. If provided, it is
            stored on the SegmentDefinition unchanged.

    Returns:
        A SegmentDefinition ready for YAML serialisation.
    """
    key = _derive_key(feature_rules)
    seg_type, rules = _build_rules(feature_rules)

    return SegmentDefinition(
        key=key,
        description=segment.description,
        type=seg_type,
        rules=rules,
        provenance=provenance,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _derive_key(feature_rules: dict[str, Any]) -> str:
    """Derive a snake_case key from the feature names in feature_rules.

    Single feature: the feature name itself.
    Multiple features: feature names joined with '_and_', in insertion order.
    """
    features = list(feature_rules.keys())
    if len(features) == 1:
        return features[0]
    return "_and_".join(features)


def _is_numeric_rule(value: Any) -> bool:
    """Return True if the rule value represents a numeric threshold."""
    return isinstance(value, dict)


def _build_rules(feature_rules: dict[str, Any]) -> tuple[str, Any]:
    """Return (type, rules) for the given feature_rules dict.

    - Single categorical rule → ("categorical", {...})
    - Single numeric rule → ("numeric", {...})
    - Multiple rules → ("categorical", {...}) with conditions list
    """
    if len(feature_rules) == 1:
        feature, value = next(iter(feature_rules.items()))
        if _is_numeric_rule(value):
            return "numeric", _build_numeric_rules(feature, value)
        return "categorical", _build_categorical_rules(feature, value)

    # Compound: multiple features — produce categorical with conditions
    return "categorical", _build_compound_rules(feature_rules)


def _build_categorical_rules(feature: str, value: str) -> dict[str, Any]:
    """Build a categorical rules block for a single string-equality feature."""
    return {
        "conditions": [
            {
                "condition": {"signal": feature, "equals": value},
                "value": value,
            }
        ],
        "default": None,
    }


def _build_numeric_rules(feature: str, thresholds: dict[str, Any]) -> dict[str, Any]:
    """Build a numeric rules block for a single threshold feature."""
    condition: dict[str, Any] = {"signal": feature}
    for operator, threshold_value in thresholds.items():
        yaml_op = _OPERATOR_MAP[operator]
        condition[yaml_op] = threshold_value
    return {"condition": condition}


def _build_compound_rules(feature_rules: dict[str, Any]) -> dict[str, Any]:
    """Build a categorical rules block covering multiple features.

    Each feature produces one condition entry. Numeric features are
    represented as a threshold signal reference; categorical features use
    equality conditions.
    """
    conditions: list[dict[str, Any]] = []
    for feature, value in feature_rules.items():
        if _is_numeric_rule(value):
            # Numeric feature: embed operator comparisons as the condition
            condition: dict[str, Any] = {"signal": feature}
            for operator, threshold_value in value.items():
                yaml_op = _OPERATOR_MAP[operator]
                condition[yaml_op] = threshold_value
            conditions.append({"condition": condition, "value": feature})
        else:
            conditions.append({
                "condition": {"signal": feature, "equals": value},
                "value": value,
            })

    return {"conditions": conditions, "default": None}
