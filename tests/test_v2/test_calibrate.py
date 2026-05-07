"""Tests for v2 calibration evaluator — OracleConfig, oracle decisions, decision correctness.

Pure unit tests: no MCMC, no statistical markers needed.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime

import numpy as np
import pytest

from tests.conftest import EXACT

from pytyche.v2.calibrate import OracleConfig, _decision_correct, _oracle_decision, _regret, calibrate_v2
from pytyche.v2.contracts import (
    AlignedVisitorArray,
    AnalysisResult,
    CalibrationTruth,
    ClaimLevel,
    ComparisonResult,
    Decision,
    DecompositionSamples,
    MetricFamily,
    MonitoringRecommendation,
)


# ---------------------------------------------------------------------------
# Task 1.1: OracleConfig validation
# ---------------------------------------------------------------------------


class TestOracleConfigValidation:
    def test_valid_config_constructs(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)
        assert config.ship_threshold == 0.01
        assert config.null_epsilon == 0.005

    def test_zero_thresholds_valid(self) -> None:
        config = OracleConfig(ship_threshold=0.0, null_epsilon=0.0)
        assert config.ship_threshold == 0.0
        assert config.null_epsilon == 0.0

    def test_negative_ship_threshold_raises(self) -> None:
        with pytest.raises(ValueError):
            OracleConfig(ship_threshold=-0.01, null_epsilon=0.005)

    def test_negative_null_epsilon_raises(self) -> None:
        with pytest.raises(ValueError):
            OracleConfig(ship_threshold=0.01, null_epsilon=-0.005)

    def test_both_negative_raises(self) -> None:
        with pytest.raises(ValueError):
            OracleConfig(ship_threshold=-0.01, null_epsilon=-0.005)

    def test_frozen_immutability(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            config.ship_threshold = 0.99  # type: ignore[misc]

    def test_null_epsilon_greater_than_ship_threshold_is_valid(self) -> None:
        # Regression lock: no ordering constraint between the two fields.
        # Quick-to-flag-harm, moderate-bar-to-ship policy should construct fine.
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert config.ship_threshold == 0.01
        assert config.null_epsilon == 0.02


# ---------------------------------------------------------------------------
# Task 1.2: Oracle decision boundary tests
# ---------------------------------------------------------------------------


class TestOracleDecision:
    _CONFIG = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)

    def test_effect_above_ship_threshold_returns_ship(self) -> None:
        assert _oracle_decision(0.02, self._CONFIG) == Decision.SHIP

    def test_effect_below_neg_null_epsilon_returns_stop(self) -> None:
        assert _oracle_decision(-0.01, self._CONFIG) == Decision.STOP

    def test_effect_between_thresholds_returns_continue(self) -> None:
        assert _oracle_decision(0.005, self._CONFIG) == Decision.CONTINUE

    def test_effect_exactly_at_ship_threshold_returns_continue(self) -> None:
        # Strict inequality: effect == ship_threshold → CONTINUE, not SHIP
        assert _oracle_decision(0.01, self._CONFIG) == Decision.CONTINUE

    def test_effect_exactly_at_neg_null_epsilon_returns_continue(self) -> None:
        # Strict inequality: effect == -null_epsilon → CONTINUE, not STOP
        assert _oracle_decision(-0.005, self._CONFIG) == Decision.CONTINUE

    def test_negative_effect_above_neg_null_epsilon_returns_continue(self) -> None:
        # Small negative effect, not harmful enough to STOP
        assert _oracle_decision(-0.001, self._CONFIG) == Decision.CONTINUE

    def test_zero_effect_returns_continue(self) -> None:
        assert _oracle_decision(0.0, self._CONFIG) == Decision.CONTINUE

    def test_null_epsilon_gt_ship_threshold_effect_between_returns_continue(
        self,
    ) -> None:
        # OracleConfig where null_epsilon > ship_threshold is valid (regression lock).
        # effect=-0.01 is between -null_epsilon (-0.02) and ship_threshold (0.01)
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert _oracle_decision(-0.01, config) == Decision.CONTINUE

    def test_null_epsilon_gt_ship_threshold_above_ship_returns_ship(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert _oracle_decision(0.015, config) == Decision.SHIP

    def test_null_epsilon_gt_ship_threshold_below_neg_returns_stop(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert _oracle_decision(-0.03, config) == Decision.STOP


# ---------------------------------------------------------------------------
# Task 1.3: Decision correctness — all 9 combinations
# ---------------------------------------------------------------------------


class TestDecisionCorrectness:
    # Ship-is-irreversible semantics:
    #   oracle SHIP → only SHIP is correct
    #   oracle STOP or CONTINUE → any non-SHIP is correct

    def test_oracle_ship_actual_ship_is_correct(self) -> None:
        assert _decision_correct(Decision.SHIP, Decision.SHIP) is True

    def test_oracle_ship_actual_continue_is_incorrect(self) -> None:
        assert _decision_correct(Decision.SHIP, Decision.CONTINUE) is False

    def test_oracle_ship_actual_stop_is_incorrect(self) -> None:
        assert _decision_correct(Decision.SHIP, Decision.STOP) is False

    def test_oracle_stop_actual_stop_is_correct(self) -> None:
        assert _decision_correct(Decision.STOP, Decision.STOP) is True

    def test_oracle_stop_actual_continue_is_correct(self) -> None:
        # Conservative action when oracle says STOP — still non-SHIP, so correct
        assert _decision_correct(Decision.STOP, Decision.CONTINUE) is True

    def test_oracle_stop_actual_ship_is_incorrect(self) -> None:
        assert _decision_correct(Decision.STOP, Decision.SHIP) is False

    def test_oracle_continue_actual_continue_is_correct(self) -> None:
        assert _decision_correct(Decision.CONTINUE, Decision.CONTINUE) is True

    def test_oracle_continue_actual_stop_is_correct(self) -> None:
        # Conservative action when oracle says CONTINUE — still non-SHIP, so correct
        assert _decision_correct(Decision.CONTINUE, Decision.STOP) is True

    def test_oracle_continue_actual_ship_is_incorrect(self) -> None:
        assert _decision_correct(Decision.CONTINUE, Decision.SHIP) is False


# ---------------------------------------------------------------------------
# Task 1.4: Regret formula
# ---------------------------------------------------------------------------


class TestRegret:
    # Correct decision → 0.0
    def test_correct_decision_ship_returns_zero(self) -> None:
        # Oracle says SHIP, actual is SHIP → correct → 0.0
        assert _regret(0.05, Decision.SHIP, Decision.SHIP) == 0.0

    def test_correct_decision_stop_returns_zero(self) -> None:
        # Oracle says STOP, actual is STOP → correct → 0.0
        assert _regret(-0.03, Decision.STOP, Decision.STOP) == 0.0

    def test_correct_decision_continue_returns_zero(self) -> None:
        # Oracle says CONTINUE, actual is CONTINUE → correct → 0.0
        assert _regret(0.005, Decision.CONTINUE, Decision.CONTINUE) == 0.0

    # False ship (actual=SHIP, oracle!=SHIP) → max(-effect, 0.0)
    def test_false_ship_negative_effect_returns_harm_magnitude(self) -> None:
        # Shipped when oracle said stop — harmed users by -effect=0.03
        assert _regret(-0.03, Decision.STOP, Decision.SHIP) == 0.03

    def test_false_ship_zero_effect_returns_zero(self) -> None:
        # No harm if effect is exactly 0.0
        assert _regret(0.0, Decision.STOP, Decision.SHIP) == 0.0

    def test_false_ship_positive_effect_returns_zero(self) -> None:
        # Formula edge case: max(-0.05, 0.0) = 0.0. Oracle said CONTINUE,
        # actual shipped — no regret because the positive effect means no harm.
        assert _regret(0.05, Decision.CONTINUE, Decision.SHIP) == 0.0

    # Missed win (actual!=SHIP, oracle=SHIP) → max(effect, 0.0)
    def test_missed_win_positive_effect_returns_gain_magnitude(self) -> None:
        # Didn't ship when oracle said ship — missed gain of 0.05
        assert _regret(0.05, Decision.SHIP, Decision.CONTINUE) == 0.05

    def test_missed_win_stop_actual_returns_gain_magnitude(self) -> None:
        # Stopped when oracle said ship — missed gain of 0.05
        assert _regret(0.05, Decision.SHIP, Decision.STOP) == 0.05

    def test_missed_win_zero_effect_returns_zero(self) -> None:
        # No gain missed if effect is exactly 0.0
        assert _regret(0.0, Decision.SHIP, Decision.CONTINUE) == 0.0


# ---------------------------------------------------------------------------
# Shared fixture helpers for Tasks 3.1, 3.2, 3.3
# ---------------------------------------------------------------------------


def _make_monitoring(decision: Decision = Decision.SHIP) -> MonitoringRecommendation:
    """Minimal MonitoringRecommendation for test fixtures."""
    return MonitoringRecommendation(
        decision=decision,
        expected_loss_baseline=0.001,
        expected_loss_comparison=0.002,
        probability_positive=0.85,
        probability_better=0.70,
        probability_harmful=0.05,
        thresholds={"expected_loss_tolerance": 0.005},
    )


def _make_binary_comparison(
    lift_samples: np.ndarray | None = None,
    lift_ci: tuple[float, float] = (0.01, 0.03),
) -> ComparisonResult:
    """Hand-crafted ComparisonResult for conversion_rate (binary metric).

    lift_samples are absolute (T - C) in metric-native units, matching
    CalibrationTruth.effect.
    """
    if lift_samples is None:
        lift_samples = np.array([0.015, 0.020, 0.025, 0.018, 0.022])
    return ComparisonResult(
        baseline="control",
        comparison="treatment",
        method="compare_to_control",
        probability_positive=0.85,
        probability_better=0.70,
        probability_harmful=0.05,
        expected_loss_baseline=0.001,
        expected_loss_comparison=0.002,
        expected_loss_samples_baseline=np.array([0.001, 0.001, 0.001, 0.001, 0.001]),
        expected_loss_samples_comparison=np.array([0.002, 0.002, 0.002, 0.002, 0.002]),
        lift_samples=lift_samples,
        lift_unit="pct",
        lift_ci=lift_ci,
        lift_ci_level=0.80,
        decomposition=None,
    )


def _make_hurdle_comparison() -> ComparisonResult:
    """Hand-crafted ComparisonResult for revenue_per_visitor (hurdle metric)."""
    lift_samples = np.array([0.10, 0.12, 0.11, 0.13, 0.09])
    return ComparisonResult(
        baseline="control",
        comparison="treatment",
        method="compare_to_control",
        probability_positive=0.90,
        probability_better=0.75,
        probability_harmful=0.03,
        expected_loss_baseline=0.005,
        expected_loss_comparison=0.010,
        expected_loss_samples_baseline=np.array([0.005, 0.005, 0.005, 0.005, 0.005]),
        expected_loss_samples_comparison=np.array([0.010, 0.010, 0.010, 0.010, 0.010]),
        lift_samples=lift_samples,
        lift_unit="dollar",
        lift_ci=(0.09, 0.13),
        lift_ci_level=0.80,
        decomposition=DecompositionSamples(
            frequency_lift_samples=np.array([0.02, 0.02, 0.02, 0.02, 0.02]),
            severity_lift_samples=np.array([0.08, 0.10, 0.09, 0.11, 0.07]),
        ),
    )


def _make_binary_result(
    comparisons: list[ComparisonResult] | None = None,
    metric: str = "conversion_rate",
) -> AnalysisResult:
    """Hand-crafted AnalysisResult for conversion_rate."""
    if comparisons is None:
        comparisons = [_make_binary_comparison()]
    return AnalysisResult(
        experiment_id="exp-001",
        metric=metric,
        comparisons=comparisons,
        monitoring=_make_monitoring(),
        analyzed_at=datetime(2026, 1, 15, 12, 0, 0),
    )


def _make_hurdle_result() -> AnalysisResult:
    """Hand-crafted AnalysisResult for revenue_per_visitor."""
    return AnalysisResult(
        experiment_id="exp-002",
        metric="revenue_per_visitor",
        comparisons=[_make_hurdle_comparison()],
        monitoring=_make_monitoring(),
        analyzed_at=datetime(2026, 1, 15, 12, 0, 0),
    )


def _make_binary_truth() -> CalibrationTruth:
    """Hand-crafted CalibrationTruth for conversion_rate."""
    return CalibrationTruth(
        effect=0.02,
        metric_id="conversion_rate",
        metric_family=MetricFamily.BINARY,
        effect_components={},
        cate_per_visitor=AlignedVisitorArray(
            values=np.array([0.02, 0.02, 0.02]),
            n_visitors=3,
        ),
    )


def _make_hurdle_truth() -> CalibrationTruth:
    """Hand-crafted CalibrationTruth for revenue_per_visitor."""
    return CalibrationTruth(
        effect=0.12,
        metric_id="revenue_per_visitor",
        metric_family=MetricFamily.HURDLE_REAL,
        effect_components={"conv_effect": 0.02, "aov_effect": 0.10},
        cate_per_visitor=AlignedVisitorArray(
            values=np.array([0.12, 0.12, 0.12]),
            n_visitors=3,
        ),
    )


_DEFAULT_ORACLE = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)


# ---------------------------------------------------------------------------
# Task 3.1: Input validation — all 6 fail-closed checks
# ---------------------------------------------------------------------------


class TestInputValidation:
    """calibrate_v2 raises ValueError for all 6 fail-closed checks (8 tests)."""

    def test_multi_comparison_raises(self) -> None:
        # Check 1: len(result.comparisons) == 1 (2-arm contract)
        result = _make_binary_result(
            comparisons=[_make_binary_comparison(), _make_binary_comparison()]
        )
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="single.comparison|2-arm|one comparison"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

    def test_metric_mismatch_raises(self) -> None:
        # Check 2: result.metric == truth.metric_id
        result = _make_binary_result(metric="conversion_rate")
        truth = CalibrationTruth(
            effect=0.12,
            metric_id="revenue_per_visitor",
            metric_family=MetricFamily.HURDLE_REAL,
            effect_components={"conv_effect": 0.02, "aov_effect": 0.10},
            cate_per_visitor=AlignedVisitorArray(
                values=np.array([0.12, 0.12, 0.12]),
                n_visitors=3,
            ),
        )
        with pytest.raises(ValueError, match="metric"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

    def test_empty_lift_samples_raises(self) -> None:
        # Check 3: len(comparison.lift_samples) > 0
        result = _make_binary_result(
            comparisons=[_make_binary_comparison(lift_samples=np.array([]))]
        )
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="lift_samples|empty"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

    def test_invalid_ci_ordering_raises(self) -> None:
        # Check 4: comparison.lift_ci[0] <= comparison.lift_ci[1]
        result = _make_binary_result(
            comparisons=[_make_binary_comparison(lift_ci=(0.03, 0.01))]
        )
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="lift_ci|CI|interval"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

    def test_whitespace_only_scenario_id_raises(self) -> None:
        # Check 5: scenario_id.strip() is non-empty
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="scenario_id"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "   ", 42)

    def test_empty_scenario_id_raises(self) -> None:
        # Check 5 (empty string variant): scenario_id.strip() is non-empty
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="scenario_id"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "", 42)

    def test_float_seed_raises(self) -> None:
        # Check 6: isinstance(seed, int)
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="seed"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42.0)  # type: ignore[arg-type]

    def test_string_seed_raises(self) -> None:
        # Check 6 (string variant): isinstance(seed, int)
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="seed"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", "42")  # type: ignore[arg-type]

    def test_bool_seed_raises(self) -> None:
        # Check 6 (bool variant): bool is subclass of int but not a valid seed
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="seed"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", True)  # type: ignore[arg-type]

    def test_non_string_scenario_id_raises(self) -> None:
        # Check 5 (type variant): non-string scenario_id raises ValueError, not AttributeError
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="scenario_id"):
            calibrate_v2(result, truth, _DEFAULT_ORACLE, 123, 42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Task 3.2: Binary metric field mapping
# ---------------------------------------------------------------------------


class TestBinaryFieldMapping:
    """calibrate_v2 with conversion_rate — all CalibrationRecord fields mapped correctly."""

    def test_all_fields_from_expected_sources(self) -> None:
        comparison = _make_binary_comparison()
        result = _make_binary_result(comparisons=[comparison])
        truth = _make_binary_truth()
        oracle = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)

        record = calibrate_v2(result, truth, oracle, "binary-scenario", 123)

        # Parameters
        assert record.scenario_id == "binary-scenario"
        assert record.seed == 123

        # Hardcoded claim level
        assert record.analysis_mode == ClaimLevel.HONEST_ESTIMATE

        # From truth
        assert record.effect == truth.effect
        assert record.metric_id == truth.metric_id
        assert record.metric_family == truth.metric_family
        assert record.effect_components == truth.effect_components

        # From metric registry: conversion_rate → model_id="binary"
        assert record.estimator_id == "binary"

        # From comparison
        expected_lift = float(np.mean(comparison.lift_samples))
        assert abs(record.estimated_lift - expected_lift) < EXACT
        assert record.ci_low == comparison.lift_ci[0]
        assert record.ci_high == comparison.lift_ci[1]
        assert record.ci_level == comparison.lift_ci_level
        assert record.probability_positive == comparison.probability_positive
        assert record.expected_loss_baseline == comparison.expected_loss_baseline
        assert record.expected_loss_comparison == comparison.expected_loss_comparison

        # From monitoring
        assert record.decision == result.monitoring.decision

        # Oracle evaluation: effect=0.02 > ship_threshold=0.01 → oracle says SHIP
        # monitoring decision is also SHIP → correct
        assert record.decision_correct is True
        assert record.regret == 0.0


# ---------------------------------------------------------------------------
# Task 3.3: Hurdle metric field mapping
# ---------------------------------------------------------------------------


class TestHurdleFieldMapping:
    """calibrate_v2 with revenue_per_visitor — hurdle-specific fields."""

    def test_hurdle_specific_fields(self) -> None:
        result = _make_hurdle_result()
        truth = _make_hurdle_truth()
        oracle = OracleConfig(ship_threshold=0.10, null_epsilon=0.05)

        record = calibrate_v2(result, truth, oracle, "hurdle-scenario", 7)

        # Effect components decomposition preserved from truth
        assert record.effect_components == {"conv_effect": 0.02, "aov_effect": 0.10}

        # From metric registry: revenue_per_visitor → model_id="hurdle_lognormal"
        assert record.estimator_id == "hurdle_lognormal"

        # Metric identity from truth
        assert record.metric_id == "revenue_per_visitor"
        assert record.metric_family == MetricFamily.HURDLE_REAL


# ---------------------------------------------------------------------------
# Task 1.1: Posterior summary fields forwarded to CalibrationRecord
# ---------------------------------------------------------------------------


class TestPosteriorSummaryFields:
    """probability_better and probability_harmful are forwarded from ComparisonResult."""

    def test_probability_better_forwarded_from_comparison(self) -> None:
        # ComparisonResult with a known probability_better value
        comparison = ComparisonResult(
            baseline="control",
            comparison="treatment",
            method="compare_to_control",
            probability_positive=0.90,
            probability_better=0.85,
            probability_harmful=0.03,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.002,
            expected_loss_samples_baseline=np.array([0.001, 0.001, 0.001]),
            expected_loss_samples_comparison=np.array([0.002, 0.002, 0.002]),
            lift_samples=np.array([0.015, 0.020, 0.025]),
            lift_unit="pct",
            lift_ci=(0.01, 0.03),
            lift_ci_level=0.80,
            decomposition=None,
        )
        result = _make_binary_result(comparisons=[comparison])
        truth = _make_binary_truth()

        record = calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert record.probability_better == 0.85

    def test_probability_harmful_forwarded_from_comparison(self) -> None:
        # ComparisonResult with a known probability_harmful value
        comparison = ComparisonResult(
            baseline="control",
            comparison="treatment",
            method="compare_to_control",
            probability_positive=0.90,
            probability_better=0.85,
            probability_harmful=0.03,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.002,
            expected_loss_samples_baseline=np.array([0.001, 0.001, 0.001]),
            expected_loss_samples_comparison=np.array([0.002, 0.002, 0.002]),
            lift_samples=np.array([0.015, 0.020, 0.025]),
            lift_unit="pct",
            lift_ci=(0.01, 0.03),
            lift_ci_level=0.80,
            decomposition=None,
        )
        result = _make_binary_result(comparisons=[comparison])
        truth = _make_binary_truth()

        record = calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert record.probability_harmful == 0.03

    def test_probability_better_is_float(self) -> None:
        comparison = ComparisonResult(
            baseline="control",
            comparison="treatment",
            method="compare_to_control",
            probability_positive=0.90,
            probability_better=0.85,
            probability_harmful=0.03,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.002,
            expected_loss_samples_baseline=np.array([0.001, 0.001, 0.001]),
            expected_loss_samples_comparison=np.array([0.002, 0.002, 0.002]),
            lift_samples=np.array([0.015, 0.020, 0.025]),
            lift_unit="pct",
            lift_ci=(0.01, 0.03),
            lift_ci_level=0.80,
            decomposition=None,
        )
        result = _make_binary_result(comparisons=[comparison])
        truth = _make_binary_truth()

        record = calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert isinstance(record.probability_better, float)

    def test_probability_harmful_is_float(self) -> None:
        comparison = ComparisonResult(
            baseline="control",
            comparison="treatment",
            method="compare_to_control",
            probability_positive=0.90,
            probability_better=0.85,
            probability_harmful=0.03,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.002,
            expected_loss_samples_baseline=np.array([0.001, 0.001, 0.001]),
            expected_loss_samples_comparison=np.array([0.002, 0.002, 0.002]),
            lift_samples=np.array([0.015, 0.020, 0.025]),
            lift_unit="pct",
            lift_ci=(0.01, 0.03),
            lift_ci_level=0.80,
            decomposition=None,
        )
        result = _make_binary_result(comparisons=[comparison])
        truth = _make_binary_truth()

        record = calibrate_v2(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert isinstance(record.probability_harmful, float)
