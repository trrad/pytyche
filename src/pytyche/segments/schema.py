"""
Segment definition schema and loader.

Loads YAML segment definition files from a directory, validates them
against the required schema, and returns typed SegmentDefinition dataclasses.

Schema reference: segments/definitions/_schema.yaml
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Any

import yaml

_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
_VALID_TYPES = {"categorical", "numeric", "boolean"}
_REQUIRED_TOP_LEVEL = {"key", "description", "type", "rules"}
_REQUIRED_PROVENANCE = {
    "source_experiment_id",
    "discovered_at",
    "discovery_method",
    "stability_score",
}


@dataclasses.dataclass
class SegmentDefinition:
    """A parsed and validated segment definition from a YAML file."""

    key: str
    description: str
    type: str  # "categorical", "numeric", or "boolean"
    rules: Any  # structure varies by type
    provenance: dict[str, Any] | None = None


def load_definitions(path: Path) -> list[SegmentDefinition]:
    """Read all .yaml files (excluding _schema.yaml) from path.

    Parses each into a SegmentDefinition and validates required fields,
    key format, type value, provenance completeness, and key uniqueness.

    Raises ValueError with a clear message for any schema violation.
    """
    yaml_files = sorted(
        f for f in path.glob("*.yaml") if f.name != "_schema.yaml"
    )

    definitions: list[SegmentDefinition] = []
    seen_keys: dict[str, Path] = {}  # key → file that defined it

    for yaml_file in yaml_files:
        definition = _load_single(yaml_file)
        key = definition.key

        if key in seen_keys:
            raise ValueError(
                f"Duplicate key '{key}' found in:\n"
                f"  {seen_keys[key]}\n"
                f"  {yaml_file}"
            )

        seen_keys[key] = yaml_file
        definitions.append(definition)

    return definitions


def _load_single(yaml_file: Path) -> SegmentDefinition:
    """Parse and validate a single YAML file into a SegmentDefinition."""
    try:
        raw: Any = yaml.safe_load(yaml_file.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"{yaml_file}: invalid YAML — {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(
            f"{yaml_file}: expected a YAML mapping at top level, got {type(raw).__name__}"
        )

    _validate_required_fields(yaml_file, raw)
    _validate_key_format(yaml_file, raw["key"])
    _validate_type_value(yaml_file, raw["type"])

    provenance = raw.get("provenance")
    if provenance is not None:
        _validate_provenance(yaml_file, provenance)

    return SegmentDefinition(
        key=raw["key"],
        description=raw["description"],
        type=raw["type"],
        rules=raw["rules"],
        provenance=provenance,
    )


def _validate_required_fields(yaml_file: Path, raw: dict[str, Any]) -> None:
    missing = _REQUIRED_TOP_LEVEL - raw.keys()
    if missing:
        missing_sorted = sorted(missing)
        raise ValueError(
            f"{yaml_file}: missing required field(s): {', '.join(missing_sorted)}"
        )


def _validate_key_format(yaml_file: Path, key: Any) -> None:
    if not isinstance(key, str):
        raise ValueError(
            f"{yaml_file}: 'key' must be a string, got {type(key).__name__}"
        )
    if not _SNAKE_CASE_RE.match(key):
        raise ValueError(
            f"{yaml_file}: invalid key '{key}' — key must be snake_case "
            f"(pattern: ^[a-z][a-z0-9]*(_[a-z0-9]+)*$)"
        )


def _validate_type_value(yaml_file: Path, type_value: Any) -> None:
    if not isinstance(type_value, str) or type_value not in _VALID_TYPES:
        raise ValueError(
            f"{yaml_file}: invalid type '{type_value}' — "
            f"type must be one of: {', '.join(sorted(_VALID_TYPES))}"
        )


def _validate_provenance(yaml_file: Path, provenance: Any) -> None:
    if not isinstance(provenance, dict):
        raise ValueError(
            f"{yaml_file}: provenance must be a mapping, got {type(provenance).__name__}"
        )
    missing = _REQUIRED_PROVENANCE - provenance.keys()
    if missing:
        missing_sorted = sorted(missing)
        raise ValueError(
            f"{yaml_file}: provenance block is missing required field(s): "
            f"{', '.join(missing_sorted)}"
        )
