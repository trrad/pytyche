"""
Registry validator for segment definitions.

Wraps load_definitions() and adds signal availability checking.

Usage:
    from pytyche.segments.validate import validate_registry

    results = validate_registry(path, known_signals={"utm_medium", "device_type"})
    errors = [r for r in results if r.level == "error"]
    if errors:
        # validation failed
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from pytyche.segments.schema import SegmentDefinition, load_definitions


@dataclasses.dataclass
class ValidationResult:
    """A single validation result — either an error or a warning."""

    level: str  # "error" or "warning"
    message: str


def validate_registry(
    path: Path,
    known_signals: set[str] | None = None,
) -> list[ValidationResult]:
    """Validate all segment definition files in path.

    1. Calls load_definitions(path) to load and validate schema.
       Any ValueError from load_definitions is caught and returned as an
       error-level ValidationResult.
    2. If known_signals is provided, checks each definition's rules for signal
       references. Signals not in known_signals produce warning-level results.

    Returns an empty list when everything is valid (no errors, no warnings).
    Returns a list of ValidationResult objects for any issues found.
    Warnings alone are NOT a failure — callers check for level == "error".
    """
    try:
        definitions = load_definitions(path)
    except ValueError as exc:
        return [ValidationResult(level="error", message=str(exc))]

    if known_signals is None:
        return []

    results: list[ValidationResult] = []
    for definition in definitions:
        signals = _extract_signals(definition)
        for signal in signals:
            if signal not in known_signals:
                results.append(
                    ValidationResult(
                        level="warning",
                        message=(
                            f"Signal '{signal}' referenced in '{definition.key}' "
                            f"is not in the known signal set."
                        ),
                    )
                )
    return results


def _extract_signals(definition: SegmentDefinition) -> list[str]:
    """Extract all signal names referenced in a definition's rules.

    Handles the three rule structures:
    - Categorical: rules.conditions[].condition.signal
    - Boolean:     rules.condition.signal
    - Numeric:     rules.signal (absent for SQL rules)

    Returns a de-duplicated list. Skips any structure that doesn't match
    the expected pattern (best-effort; never raises).
    """
    rules: Any = definition.rules
    if not isinstance(rules, (dict, list)):
        return []

    signals: list[str] = []

    # If rules is a bare list, treat items as condition/value pairs
    items_to_check: list[Any] = []
    if isinstance(rules, list):
        items_to_check = rules
    elif isinstance(rules, dict):
        # Categorical: dict with conditions key containing list
        conditions = rules.get("conditions")
        if isinstance(conditions, list):
            items_to_check = conditions

    for item in items_to_check:
        if not isinstance(item, dict):
            continue
        cond = item.get("condition")
        if isinstance(cond, dict):
            signal = cond.get("signal")
            if isinstance(signal, str):
                signals.append(signal)

    # Boolean and numeric checks only apply to dict-form rules
    if isinstance(rules, dict):
        # Boolean: {condition: {signal: ...}}
        cond = rules.get("condition")
        if isinstance(cond, dict):
            signal = cond.get("signal")
            if isinstance(signal, str):
                signals.append(signal)

        # Numeric (direct signal reference, not SQL)
        if "sql" not in rules:
            signal = rules.get("signal")
            if isinstance(signal, str):
                signals.append(signal)

    # De-duplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for s in signals:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique
