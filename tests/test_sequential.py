"""
Tests for pytyche.sequential — compound stopping rules for sequential monitoring.

TDD: Tests written before production code.

Stopping rules (priority order):
    Ship:       expected_loss_a < tolerance AND p_positive > 0.95 AND p_better > 0.80
    Harm-stop:  p_harmful > harm_threshold (treatment is meaningfully worse)
    Stop:       p_better < 0.05  (futility)
    Continue:   none of the above

Default thresholds:
    expected_loss_tolerance = 0.01
    p_positive_threshold    = 0.95
    p_better_threshold      = 0.80
    futility_threshold      = 0.05
    harm_threshold          = 0.90
"""

from __future__ import annotations

import pytest

from pytyche.contracts import ComparisonResult, MonitoringRecommendation
from pytyche.sequential import monitoring_recommendation

import numpy as np


# ---------------------------------------------------------------------------
# Helpers to build ComparisonResult with controlled values
# ---------------------------------------------------------------------------


def make_comparison(
    probability_positive: float = 0.80,
    probability_better: float = 0.50,
    probability_harmful: float = 0.10,
    expected_loss_a: float = 0.005,
    expected_loss_b: float = 0.005,
) -> ComparisonResult:
    rng = np.random.default_rng(0)
    samples = rng.normal(0.0, 0.01, size=1000)
    loss_samples_a = np.full(1000, expected_loss_a)
    loss_samples_b = np.full(1000, expected_loss_b)
    return ComparisonResult(
        variant_a="treatment",
        variant_b="control",
        method="compare_to_control",
        probability_positive=probability_positive,
        probability_better=probability_better,
        probability_harmful=probability_harmful,
        expected_loss_a=expected_loss_a,
        expected_loss_b=expected_loss_b,
        expected_loss_samples_a=loss_samples_a,
        expected_loss_samples_b=loss_samples_b,
        lift_ci_low=-0.01,
        lift_ci_high=0.01,
        lift_pct_samples=samples * 100,
        lift_dollar_samples=samples,
    )


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


class TestMonitoringRecommendationReturnType:
    def test_returns_monitoring_recommendation_instance(self) -> None:
        comp = make_comparison()
        result = monitoring_recommendation(comp)
        assert isinstance(result, MonitoringRecommendation)

    def test_recommendation_field_is_string(self) -> None:
        comp = make_comparison()
        result = monitoring_recommendation(comp)
        assert isinstance(result.recommendation, str)


# ---------------------------------------------------------------------------
# Ship recommendation (Stucchio's rule: loss_a < tolerance)
# ---------------------------------------------------------------------------


class TestShipRecommendation:
    def test_ship_when_all_conditions_met(self) -> None:
        """All three ship conditions satisfied → recommend ship."""
        comp = make_comparison(
            expected_loss_a=0.005,  # < 0.01 tolerance (risk of shipping is bounded)
            probability_positive=0.96,  # > 0.95
            probability_better=0.85,  # > 0.80
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation == "ship"

    def test_no_ship_when_loss_a_above_tolerance(self) -> None:
        """If expected_loss_a >= tolerance, risk of shipping is too high."""
        comp = make_comparison(
            expected_loss_a=0.02,  # > 0.01
            probability_positive=0.96,
            probability_better=0.85,
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation != "ship"

    def test_no_ship_when_p_positive_below_threshold(self) -> None:
        comp = make_comparison(
            expected_loss_a=0.005,
            probability_positive=0.90,  # < 0.95
            probability_better=0.85,
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation != "ship"

    def test_no_ship_when_p_better_below_threshold(self) -> None:
        comp = make_comparison(
            expected_loss_a=0.005,
            probability_positive=0.96,
            probability_better=0.70,  # < 0.80
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation != "ship"


# ---------------------------------------------------------------------------
# Harm-stop recommendation
# ---------------------------------------------------------------------------


class TestHarmStopRecommendation:
    def test_stop_when_treatment_is_harmful(self) -> None:
        """High probability of harm → stop to protect users."""
        comp = make_comparison(
            probability_harmful=0.95,  # > 0.90 harm_threshold
            probability_better=0.02,
            probability_positive=0.10,
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation == "stop"

    def test_no_harm_stop_when_below_threshold(self) -> None:
        """Below harm threshold → don't stop for harm."""
        comp = make_comparison(
            probability_harmful=0.50,  # < 0.90
            probability_better=0.30,
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation != "stop"

    def test_harm_stop_priority_over_futility(self) -> None:
        """Harm-stop fires before futility when both conditions apply."""
        comp = make_comparison(
            probability_harmful=0.95,  # > 0.90 → harm
            probability_better=0.02,  # < 0.05 → also futility
        )
        # Both harm and futility conditions met — harm takes priority
        result = monitoring_recommendation(comp)
        assert result.recommendation == "stop"

    def test_ship_takes_priority_over_harm(self) -> None:
        """Ship fires first when all ship conditions met (shouldn't co-occur
        with high harm in practice, but verify priority order)."""
        comp = make_comparison(
            expected_loss_a=0.005,
            probability_positive=0.96,
            probability_better=0.85,
            probability_harmful=0.95,  # contradictory but tests priority
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation == "ship"


# ---------------------------------------------------------------------------
# Stop (futility) recommendation
# ---------------------------------------------------------------------------


class TestStopRecommendation:
    def test_stop_when_p_better_below_futility_threshold(self) -> None:
        comp = make_comparison(
            expected_loss_b=0.001,
            probability_positive=0.55,
            probability_better=0.03,  # < 0.05
            probability_harmful=0.10,  # below harm threshold
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation == "stop"

    def test_no_stop_when_p_better_above_futility_threshold(self) -> None:
        comp = make_comparison(
            probability_better=0.10,  # > 0.05
            probability_harmful=0.10,
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation != "stop"


# ---------------------------------------------------------------------------
# Continue recommendation
# ---------------------------------------------------------------------------


class TestContinueRecommendation:
    def test_continue_when_neither_condition_met(self) -> None:
        comp = make_comparison(
            expected_loss_a=0.02,  # above tolerance → no ship
            probability_positive=0.80,  # below ship threshold
            probability_better=0.30,  # above futility, below ship
            probability_harmful=0.10,  # below harm threshold
        )
        result = monitoring_recommendation(comp)
        assert result.recommendation == "continue"


# ---------------------------------------------------------------------------
# Thresholds propagation
# ---------------------------------------------------------------------------


class TestThresholds:
    def test_default_thresholds_stored(self) -> None:
        comp = make_comparison()
        result = monitoring_recommendation(comp)
        assert "expected_loss_tolerance" in result.thresholds
        assert "p_positive_threshold" in result.thresholds
        assert "p_better_threshold" in result.thresholds
        assert "futility_threshold" in result.thresholds
        assert "harm_threshold" in result.thresholds

    def test_default_thresholds_values(self) -> None:
        comp = make_comparison()
        result = monitoring_recommendation(comp)
        assert result.thresholds["expected_loss_tolerance"] == 0.01
        assert result.thresholds["p_positive_threshold"] == 0.95
        assert result.thresholds["p_better_threshold"] == 0.80
        assert result.thresholds["futility_threshold"] == 0.05
        assert result.thresholds["harm_threshold"] == 0.90

    def test_custom_thresholds_accepted(self) -> None:
        comp = make_comparison(
            expected_loss_a=0.005,
            probability_positive=0.96,
            probability_better=0.85,
        )
        custom = {
            "expected_loss_tolerance": 0.001,  # lower tolerance so ship doesn't fire
            "p_positive_threshold": 0.95,
            "p_better_threshold": 0.80,
            "futility_threshold": 0.05,
            "harm_threshold": 0.90,
        }
        result = monitoring_recommendation(comp, thresholds=custom)
        # expected_loss_a=0.005 > 0.001 tolerance → should NOT ship
        assert result.recommendation != "ship"

    def test_custom_thresholds_stored_in_result(self) -> None:
        comp = make_comparison()
        custom = {
            "expected_loss_tolerance": 0.02,
            "p_positive_threshold": 0.90,
            "p_better_threshold": 0.75,
            "futility_threshold": 0.10,
            "harm_threshold": 0.85,
        }
        result = monitoring_recommendation(comp, thresholds=custom)
        assert result.thresholds == custom


# ---------------------------------------------------------------------------
# Evidence fields
# ---------------------------------------------------------------------------


class TestEvidenceFields:
    def test_probability_positive_mirrored(self) -> None:
        comp = make_comparison(probability_positive=0.87)
        result = monitoring_recommendation(comp)
        assert result.probability_positive == 0.87

    def test_probability_better_mirrored(self) -> None:
        comp = make_comparison(probability_better=0.63)
        result = monitoring_recommendation(comp)
        assert result.probability_better == 0.63

    def test_probability_harmful_mirrored(self) -> None:
        comp = make_comparison(probability_harmful=0.15)
        result = monitoring_recommendation(comp)
        assert result.probability_harmful == 0.15

    def test_expected_loss_control_is_loss_b(self) -> None:
        """expected_loss_control corresponds to expected_loss_b (control variant)."""
        comp = make_comparison(expected_loss_b=0.007)
        result = monitoring_recommendation(comp)
        assert result.expected_loss_control == 0.007

    def test_expected_loss_treatment_is_loss_a(self) -> None:
        comp = make_comparison(expected_loss_a=0.003)
        result = monitoring_recommendation(comp)
        assert result.expected_loss_treatment == 0.003
