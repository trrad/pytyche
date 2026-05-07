"""
Tests for pytyche.messaging — plain English description functions.

TDD: Tests written before production code.

Exact output strings are tested to nail down the API contract.
"""

from __future__ import annotations

import pytest

from pytyche.contracts import MonitoringRecommendation
from pytyche.messaging import (
    describe_confidence,
    describe_expected_loss,
    describe_lift,
    describe_recommendation,
    format_ci,
)


# ---------------------------------------------------------------------------
# describe_confidence
# ---------------------------------------------------------------------------


class TestDescribeConfidence:
    def test_above_0_95_returns_very_confident(self) -> None:
        assert describe_confidence(0.96) == "very confident"

    def test_exactly_0_95_returns_very_confident(self) -> None:
        # boundary: >0.95 means 0.95 itself falls to next tier
        # spec: "very confident" (>0.95) — 0.95 is NOT > 0.95
        assert describe_confidence(0.95) == "confident"

    def test_above_0_90_returns_confident(self) -> None:
        assert describe_confidence(0.92) == "confident"

    def test_exactly_0_90_returns_confident(self) -> None:
        # >0.90 — 0.90 is NOT > 0.90, falls to next tier
        assert describe_confidence(0.90) == "fairly confident"

    def test_above_0_80_returns_fairly_confident(self) -> None:
        assert describe_confidence(0.85) == "fairly confident"

    def test_exactly_0_80_returns_fairly_confident(self) -> None:
        # >0.80 — 0.80 itself falls to next tier
        assert describe_confidence(0.80) == "somewhat confident"

    def test_above_0_70_returns_somewhat_confident(self) -> None:
        assert describe_confidence(0.75) == "somewhat confident"

    def test_exactly_0_70_returns_uncertain(self) -> None:
        assert describe_confidence(0.70) == "uncertain"

    def test_below_0_70_returns_uncertain(self) -> None:
        assert describe_confidence(0.50) == "uncertain"

    def test_zero_returns_uncertain(self) -> None:
        assert describe_confidence(0.0) == "uncertain"

    def test_one_returns_very_confident(self) -> None:
        assert describe_confidence(1.0) == "very confident"


# ---------------------------------------------------------------------------
# format_ci
# ---------------------------------------------------------------------------


class TestFormatCI:
    def test_basic_format(self) -> None:
        assert format_ci(0.12, 0.45) == "[0.12, 0.45]"

    def test_custom_format_spec(self) -> None:
        assert format_ci(0.1234, 0.4567, fmt=".3f") == "[0.123, 0.457]"

    def test_negative_values(self) -> None:
        assert format_ci(-0.05, 0.15) == "[-0.05, 0.15]"

    def test_zero_values(self) -> None:
        assert format_ci(0.0, 0.0) == "[0.00, 0.00]"

    def test_integer_format(self) -> None:
        assert format_ci(1.0, 2.0, fmt=".0f") == "[1, 2]"


# ---------------------------------------------------------------------------
# describe_lift
# ---------------------------------------------------------------------------


class TestDescribeLift:
    def test_percentage_format_positive(self) -> None:
        result = describe_lift(0.052, 0.021, 0.083, fmt_pct=True)
        assert result == "+5.2% [+2.1%, +8.3%]"

    def test_percentage_format_negative(self) -> None:
        result = describe_lift(-0.030, -0.060, -0.010, fmt_pct=True)
        assert result == "-3.0% [-6.0%, -1.0%]"

    def test_dollar_format_positive(self) -> None:
        result = describe_lift(0.12, 0.05, 0.19, fmt_pct=False)
        assert result == "+$0.12 [+$0.05, +$0.19]"

    def test_dollar_format_negative(self) -> None:
        result = describe_lift(-0.08, -0.15, -0.02, fmt_pct=False)
        assert result == "-$0.08 [-$0.15, -$0.02]"

    def test_zero_lift_percentage(self) -> None:
        result = describe_lift(0.0, -0.01, 0.01, fmt_pct=True)
        assert result == "+0.0% [-1.0%, +1.0%]"


# ---------------------------------------------------------------------------
# describe_expected_loss
# ---------------------------------------------------------------------------


class TestDescribeExpectedLoss:
    def test_formats_as_dollar_per_visitor(self) -> None:
        assert describe_expected_loss(0.12) == "$0.12/visitor"

    def test_small_value(self) -> None:
        assert describe_expected_loss(0.01) == "$0.01/visitor"

    def test_zero_value(self) -> None:
        assert describe_expected_loss(0.0) == "$0.00/visitor"

    def test_larger_value(self) -> None:
        assert describe_expected_loss(1.50) == "$1.50/visitor"


# ---------------------------------------------------------------------------
# describe_recommendation
# ---------------------------------------------------------------------------


def make_rec(
    recommendation: str,
    expected_loss_control: float = 0.01,
    expected_loss_treatment: float = 0.005,
    probability_positive: float = 0.92,
    probability_better: float = 0.75,
    probability_harmful: float = 0.05,
    thresholds: dict | None = None,
) -> MonitoringRecommendation:
    return MonitoringRecommendation(
        recommendation=recommendation,
        expected_loss_control=expected_loss_control,
        expected_loss_treatment=expected_loss_treatment,
        probability_positive=probability_positive,
        probability_better=probability_better,
        probability_harmful=probability_harmful,
        thresholds=thresholds or {
            "expected_loss_tolerance": 0.01,
            "p_positive_threshold": 0.95,
            "p_better_threshold": 0.80,
            "futility_threshold": 0.05,
        },
    )


class TestDescribeRecommendation:
    def test_ship_contains_ship_keyword(self) -> None:
        rec = make_rec("ship")
        result = describe_recommendation(rec)
        assert "ship" in result.lower()

    def test_stop_contains_stop_or_futility(self) -> None:
        rec = make_rec("stop")
        result = describe_recommendation(rec)
        assert "stop" in result.lower() or "futility" in result.lower()

    def test_continue_contains_continue_or_collect(self) -> None:
        rec = make_rec("continue")
        result = describe_recommendation(rec)
        assert "continue" in result.lower() or "collect" in result.lower()

    def test_returns_non_empty_string(self) -> None:
        for rec_value in ("ship", "stop", "continue"):
            rec = make_rec(rec_value)
            result = describe_recommendation(rec)
            assert isinstance(result, str)
            assert len(result) > 0

    def test_ship_mentions_confidence(self) -> None:
        rec = make_rec("ship", probability_positive=0.97)
        result = describe_recommendation(rec)
        # The description should convey confidence
        assert any(word in result.lower() for word in ("confident", "strong", "high", "97"))

    def test_stop_mentions_no_effect(self) -> None:
        rec = make_rec("stop", probability_better=0.02)
        result = describe_recommendation(rec)
        # Should convey lack of effect
        assert any(word in result.lower() for word in ("no", "effect", "futility", "meaningful", "unlikely", "stop"))
