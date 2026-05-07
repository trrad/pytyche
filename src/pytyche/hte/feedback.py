"""
Segment-to-SQL feedback — converts SegmentResult feature rules to SQL WHERE conditions.

Pure function, no side effects. Feature names come from controlled dbt models
(not user input), so SQL injection is not a concern.
"""

from __future__ import annotations

from pytyche.contracts import SegmentResult

# Operators allowed in threshold/range dicts
_VALID_OPS = frozenset({"<", "<=", ">", ">="})


def segment_to_sql_condition(segment: SegmentResult) -> str:
    """Convert a SegmentResult's feature_rules to a SQL WHERE condition string.

    Args:
        segment: A SegmentResult whose feature_rules maps feature names to rules.

    Returns:
        A SQL condition string suitable for use in a WHERE clause.

    Raises:
        ValueError: If feature_rules is empty.
    """
    rules = segment.feature_rules
    if not rules:
        raise ValueError("feature_rules must not be empty")

    clauses: list[str] = []
    for feature, value in rules.items():
        clauses.extend(_feature_clauses(feature, value))

    return " AND ".join(clauses)


def _feature_clauses(feature: str, value: object) -> list[str]:
    """Build SQL clause(s) for a single feature rule.

    Returns a list because range rules produce two clauses.
    """
    if isinstance(value, dict):
        return _dict_clauses(feature, value)
    if isinstance(value, str):
        return [f"{feature} = '{value}'"]
    if isinstance(value, (int, float)):
        return [f"{feature} = {value}"]
    raise TypeError(f"Unsupported rule type for feature '{feature}': {type(value)}")


def _dict_clauses(feature: str, ops: dict[str, object]) -> list[str]:
    """Build comparison clause(s) from an operator dict like {">": 5} or {">=": 2, "<=": 10}."""
    clauses: list[str] = []
    for op, threshold in sorted(ops.items()):
        if op not in _VALID_OPS:
            raise ValueError(f"Unsupported operator '{op}' for feature '{feature}'")
        clauses.append(f"{feature} {op} {threshold}")
    return clauses
