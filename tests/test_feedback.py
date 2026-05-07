"""
Tests for pytyche.hte.feedback — segment-to-SQL feedback.

TDD: Tests written before production code.

Ground truth principles:
    - String feature values produce SQL string equality with single quotes
    - Numeric feature values produce unquoted equality
    - Dict values produce threshold/range comparisons
    - Multiple features are AND-joined
    - Empty feature_rules raises ValueError
    - Output is valid SQL parseable by sqlalchemy.text()
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from pytyche.contracts import SegmentResult
from pytyche.hte.feedback import segment_to_sql_condition


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_segment(feature_rules: dict) -> SegmentResult:
    """Build a minimal SegmentResult with the given feature_rules."""
    return SegmentResult(
        description="test segment",
        feature_rules=feature_rules,
        gate_estimate=0.05,
        gate_ci_low=0.01,
        gate_ci_high=0.09,
        segment_size=100,
        segment_pct=0.25,
    )


# ---------------------------------------------------------------------------
# String equality
# ---------------------------------------------------------------------------


class TestStringEquality:
    def test_single_string_feature(self) -> None:
        segment = _make_segment({"device_type": "mobile"})
        result = segment_to_sql_condition(segment)
        assert result == "device_type = 'mobile'"


# ---------------------------------------------------------------------------
# Numeric threshold
# ---------------------------------------------------------------------------


class TestNumericThreshold:
    def test_greater_than(self) -> None:
        segment = _make_segment({"order_count_30d": {">": 5}})
        result = segment_to_sql_condition(segment)
        assert result == "order_count_30d > 5"

    def test_less_than_or_equal(self) -> None:
        segment = _make_segment({"order_count_30d": {"<=": 5}})
        result = segment_to_sql_condition(segment)
        assert result == "order_count_30d <= 5"


# ---------------------------------------------------------------------------
# Range
# ---------------------------------------------------------------------------


class TestRange:
    def test_range_condition(self) -> None:
        segment = _make_segment({"sessions_count": {">=": 2, "<=": 10}})
        result = segment_to_sql_condition(segment)
        assert "sessions_count >= 2" in result
        assert "sessions_count <= 10" in result
        assert " AND " in result


# ---------------------------------------------------------------------------
# Multiple features
# ---------------------------------------------------------------------------


class TestMultipleFeatures:
    def test_and_joined(self) -> None:
        segment = _make_segment(
            {"device_type": "desktop", "order_count_30d": {"<=": 3}}
        )
        result = segment_to_sql_condition(segment)
        assert "device_type = 'desktop'" in result
        assert "order_count_30d <= 3" in result
        assert " AND " in result


# ---------------------------------------------------------------------------
# Empty rules
# ---------------------------------------------------------------------------


class TestEmptyRules:
    def test_empty_raises_value_error(self) -> None:
        segment = _make_segment({})
        with pytest.raises(ValueError):
            segment_to_sql_condition(segment)


# ---------------------------------------------------------------------------
# sqlalchemy.text() round-trip
# ---------------------------------------------------------------------------


class TestSqlalchemyRoundTrip:
    def test_text_does_not_raise(self) -> None:
        segment = _make_segment(
            {"device_type": "mobile", "order_count_30d": {">": 5}}
        )
        result = segment_to_sql_condition(segment)
        # Should parse without error
        text(result)


# ---------------------------------------------------------------------------
# Numeric equality
# ---------------------------------------------------------------------------


class TestNumericEquality:
    def test_integer_value_not_quoted(self) -> None:
        segment = _make_segment({"day_of_week": 3})
        result = segment_to_sql_condition(segment)
        assert result == "day_of_week = 3"

    def test_float_value_not_quoted(self) -> None:
        segment = _make_segment({"avg_order_value": 42.5})
        result = segment_to_sql_condition(segment)
        assert result == "avg_order_value = 42.5"
