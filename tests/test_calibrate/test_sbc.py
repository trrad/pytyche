"""Tests for v2 calibration evaluator — OracleConfig, oracle decisions, decision correctness.

calibrate() consumes the v0.2 AnalysisResult summary surface: a lean
Comparison (point estimates + probabilities, no sample arrays) plus the
RecommendationSummary decision-theoretic snapshot.

Pure unit tests: no MCMC, no statistical markers needed.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime

import numpy as np
import pytest

from pytyche.bcf.config import BinaryBCFResult
from pytyche.calibrate.sbc import (
    OracleConfig,
    _decision_correct,
    _oracle_decision,
    _regret,
    calibrate,
)
from pytyche.contracts import (
    AlignedVisitorArray,
    AnalysisResult,
    CalibrationTruth,
    ChannelLift,
    ClaimLevel,
    Comparison,
    Decision,
    Decomposition,
    MetricFamily,
    RecommendationSummary,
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


def _dummy_value_for_field(f: dataclasses.Field) -> object:  # type: ignore[type-arg]
    """Return a plausible placeholder for a required BinaryBCFResult field.

    Mirrors the helper in tests/test_bcf/test_result_type_renames.py.
    """
    type_str = str(f.type)
    if "ndarray" in type_str:
        return np.zeros(1, dtype=np.float32)
    if type_str == "float":
        return 0.0
    if type_str == "int":
        return 1
    if type_str == "bool":
        return False
    # For complex types (Any | None, etc.) return None
    return None


def _make_dummy_posterior() -> BinaryBCFResult:
    """Minimal BinaryBCFResult for AnalysisResult.posterior.

    calibrate() never reads the posterior's sample arrays — placeholder
    arrays are sufficient.
    """
    kwargs: dict = {}
    for f in dataclasses.fields(BinaryBCFResult):
        if (
            f.default is not dataclasses.MISSING
            or f.default_factory is not dataclasses.MISSING  # type: ignore[misc]
        ):
            continue
        kwargs[f.name] = _dummy_value_for_field(f)
    return BinaryBCFResult(**kwargs)


def _make_recommendation(
    decision: Decision = Decision.SHIP,
    *,
    probability_positive: float = 0.85,
    probability_better: float = 0.70,
    probability_harmful: float = 0.05,
    expected_loss_baseline: float = 0.001,
    expected_loss_comparison: float = 0.002,
) -> RecommendationSummary:
    """Minimal RecommendationSummary for test fixtures.

    On the v0.2 surface this is where calibrate() reads the
    decision-theoretic snapshot (probability_better / probability_harmful /
    expected losses) — on v1 these lived on the rich ComparisonResult.
    """
    return RecommendationSummary(
            treatment="treatment",
        decision=decision,
        expected_loss_baseline=expected_loss_baseline,
        expected_loss_comparison=expected_loss_comparison,
        probability_positive=probability_positive,
        probability_better=probability_better,
        probability_harmful=probability_harmful,
        thresholds={"expected_loss_tolerance": 0.005},
    )


def _make_binary_comparison(
    lift_estimate: float = 0.02,
    lift_ci: tuple[float, float] = (0.01, 0.03),
) -> Comparison:
    """Hand-crafted lean Comparison for conversion_rate (binary metric).

    lift_estimate is absolute (T - C) in metric-native units, matching
    CalibrationTruth.effect.
    """
    return Comparison(
        treatment="treatment",
        probability_positive=0.85,
        lift_estimate=lift_estimate,
        lift_ci=lift_ci,
        decomposition=None,
    )


def _make_hurdle_comparison() -> Comparison:
    """Hand-crafted lean Comparison for revenue_per_visitor (hurdle metric)."""
    return Comparison(
        treatment="treatment",
        probability_positive=0.90,
        lift_estimate=0.11,
        lift_ci=(0.09, 0.13),
        decomposition=Decomposition(
            conversion_lift=ChannelLift(point_estimate=0.02, ci=(0.015, 0.025)),
            severity_lift=ChannelLift(point_estimate=0.09, ci=(0.07, 0.11)),
        ),
    )


def _make_binary_result(
    comparisons: list[Comparison] | None = None,
    metric: str = "conversion_rate",
    recommendation: RecommendationSummary | None = None,
) -> AnalysisResult:
    """Hand-crafted v0.2 AnalysisResult for conversion_rate."""
    if comparisons is None:
        comparisons = [_make_binary_comparison()]
    if recommendation is None:
        recommendation = _make_recommendation()
    return AnalysisResult(
        experiment_id="exp-001",
        metric=metric,
        comparisons=comparisons,
        segments=[],
        recommendation=recommendation,
        cate_per_visitor=np.array([0.02, 0.02, 0.02]),
        analyzed_at=datetime(2026, 1, 15, 12, 0, 0),
        posterior=_make_dummy_posterior(),
    )


def _make_hurdle_result() -> AnalysisResult:
    """Hand-crafted v0.2 AnalysisResult for revenue_per_visitor."""
    return AnalysisResult(
        experiment_id="exp-002",
        metric="revenue_per_visitor",
        comparisons=[_make_hurdle_comparison()],
        segments=[],
        recommendation=_make_recommendation(
            probability_positive=0.90,
            probability_better=0.75,
            probability_harmful=0.03,
            expected_loss_baseline=0.005,
            expected_loss_comparison=0.010,
        ),
        cate_per_visitor=np.array([0.12, 0.12, 0.12]),
        analyzed_at=datetime(2026, 1, 15, 12, 0, 0),
        posterior=_make_dummy_posterior(),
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
# Task 3.1: Input validation — all 4 fail-closed checks
# ---------------------------------------------------------------------------


class TestInputValidation:
    """calibrate raises ValueError for all 4 fail-closed checks.

    The v1 check on non-empty lift_samples is dropped — vacuous against the
    v0.2 summary surface (no sample arrays on the lean Comparison).
    """

    def test_multi_comparison_raises(self) -> None:
        # Check 1: len(result.comparisons) == 1 (2-arm contract)
        result = _make_binary_result(
            comparisons=[_make_binary_comparison(), _make_binary_comparison()]
        )
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="single.comparison|2-arm|one comparison"):
            calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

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
            calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

    # NOTE: no CI-ordering test here — an inverted-CI Comparison is
    # unconstructible (Comparison.__post_init__ validates ordering at the
    # type level; pinned by tests/test_analysis/test_contract_types.py).
    # calibrate() therefore carries no redundant CI-ordering check.

    def test_whitespace_only_scenario_id_raises(self) -> None:
        # Check 3: scenario_id.strip() is non-empty
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="scenario_id"):
            calibrate(result, truth, _DEFAULT_ORACLE, "   ", 42)

    def test_empty_scenario_id_raises(self) -> None:
        # Check 3 (empty string variant): scenario_id.strip() is non-empty
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="scenario_id"):
            calibrate(result, truth, _DEFAULT_ORACLE, "", 42)

    def test_float_seed_raises(self) -> None:
        # Check 4: isinstance(seed, int)
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="seed"):
            calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", 42.0)  # type: ignore[arg-type]

    def test_string_seed_raises(self) -> None:
        # Check 4 (string variant): isinstance(seed, int)
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="seed"):
            calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", "42")  # type: ignore[arg-type]

    def test_bool_seed_raises(self) -> None:
        # Check 4 (bool variant): bool is subclass of int but not a valid seed
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="seed"):
            calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", True)  # type: ignore[arg-type]

    def test_non_string_scenario_id_raises(self) -> None:
        # Check 3 (type variant): non-string scenario_id raises ValueError, not AttributeError
        result = _make_binary_result()
        truth = _make_binary_truth()
        with pytest.raises(ValueError, match="scenario_id"):
            calibrate(result, truth, _DEFAULT_ORACLE, 123, 42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Task 3.2: Binary metric field mapping
# ---------------------------------------------------------------------------


class TestBinaryFieldMapping:
    """calibrate with conversion_rate — all CalibrationRecord fields mapped correctly."""

    def test_all_fields_from_expected_sources(self) -> None:
        comparison = _make_binary_comparison()
        result = _make_binary_result(comparisons=[comparison])
        truth = _make_binary_truth()
        oracle = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)

        record = calibrate(result, truth, oracle, "binary-scenario", 123)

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

        # From comparison (summary surface — lift_estimate is the point estimate)
        assert record.estimated_lift == comparison.lift_estimate
        assert record.ci_low == comparison.lift_ci[0]
        assert record.ci_high == comparison.lift_ci[1]
        assert record.ci_level == 0.80  # pinned convention; no per-comparison field
        assert record.probability_positive == comparison.probability_positive

        # From recommendation (the global decision-theoretic snapshot)
        assert record.probability_better == result.recommendation.probability_better
        assert record.probability_harmful == result.recommendation.probability_harmful
        assert record.expected_loss_baseline == result.recommendation.expected_loss_baseline
        assert (
            record.expected_loss_comparison
            == result.recommendation.expected_loss_comparison
        )
        assert record.decision == result.recommendation.decision

        # Oracle evaluation: effect=0.02 > ship_threshold=0.01 → oracle says SHIP
        # recommendation decision is also SHIP → correct
        assert record.decision_correct is True
        assert record.regret == 0.0


# ---------------------------------------------------------------------------
# Task 3.3: Hurdle metric field mapping
# ---------------------------------------------------------------------------


class TestHurdleFieldMapping:
    """calibrate with revenue_per_visitor — hurdle-specific fields."""

    def test_hurdle_specific_fields(self) -> None:
        result = _make_hurdle_result()
        truth = _make_hurdle_truth()
        oracle = OracleConfig(ship_threshold=0.10, null_epsilon=0.05)

        record = calibrate(result, truth, oracle, "hurdle-scenario", 7)

        # Effect components decomposition preserved from truth
        assert record.effect_components == {"conv_effect": 0.02, "aov_effect": 0.10}

        # From metric registry: revenue_per_visitor → model_id="hurdle_lognormal"
        assert record.estimator_id == "hurdle_lognormal"

        # Metric identity from truth
        assert record.metric_id == "revenue_per_visitor"
        assert record.metric_family == MetricFamily.HURDLE_REAL


# ---------------------------------------------------------------------------
# Delta scenario: Summary-surface field mapping holds
# ---------------------------------------------------------------------------


class TestSummarySurfaceFieldMapping:
    """Every mapped CalibrationRecord field equals its source on the v0.2 surface.

    All values on the Comparison and the RecommendationSummary are
    distinct, so a cross-wired mapping (e.g. probability_positive read from
    recommendation instead of the comparison) cannot pass.
    """

    def test_every_mapped_field_equals_its_source(self) -> None:
        comparison = Comparison(
            treatment="treatment",
            probability_positive=0.87,
            lift_estimate=0.0123,
            lift_ci=(0.004, 0.021),
            decomposition=None,
        )
        recommendation = RecommendationSummary(
            treatment="treatment",
            decision=Decision.CONTINUE,
            expected_loss_baseline=0.0031,
            expected_loss_comparison=0.0017,
            probability_positive=0.91,  # distinct from the comparison's 0.87
            probability_better=0.66,
            probability_harmful=0.07,
            thresholds={"expected_loss_tolerance": 0.005},
        )
        result = _make_binary_result(comparisons=[comparison], recommendation=recommendation)
        truth = _make_binary_truth()

        record = calibrate(result, truth, _DEFAULT_ORACLE, "mapping-scenario", 99)

        # From the single Comparison (summary surface)
        assert record.estimated_lift == 0.0123
        assert record.ci_low == 0.004
        assert record.ci_high == 0.021
        assert record.probability_positive == 0.87

        # From the recommendation snapshot
        assert record.probability_better == 0.66
        assert record.probability_harmful == 0.07
        assert record.expected_loss_baseline == 0.0031
        assert record.expected_loss_comparison == 0.0017
        assert record.decision == Decision.CONTINUE

        # Pinned CI convention — no per-comparison ci_level on the v0.2 surface
        assert record.ci_level == 0.80


# ---------------------------------------------------------------------------
# Task 1.1: Posterior summary fields forwarded to CalibrationRecord
# ---------------------------------------------------------------------------


class TestPosteriorSummaryFields:
    """probability_better and probability_harmful are forwarded from result.recommendation."""

    def test_probability_better_forwarded_from_recommendation(self) -> None:
        # RecommendationSummary with a known probability_better value
        recommendation = _make_recommendation(
            probability_better=0.85, probability_harmful=0.03
        )
        result = _make_binary_result(recommendation=recommendation)
        truth = _make_binary_truth()

        record = calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert record.probability_better == 0.85

    def test_probability_harmful_forwarded_from_recommendation(self) -> None:
        # RecommendationSummary with a known probability_harmful value
        recommendation = _make_recommendation(
            probability_better=0.85, probability_harmful=0.03
        )
        result = _make_binary_result(recommendation=recommendation)
        truth = _make_binary_truth()

        record = calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert record.probability_harmful == 0.03

    def test_probability_better_is_float(self) -> None:
        result = _make_binary_result(
            recommendation=_make_recommendation(probability_better=0.85)
        )
        truth = _make_binary_truth()

        record = calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert isinstance(record.probability_better, float)

    def test_probability_harmful_is_float(self) -> None:
        result = _make_binary_result(
            recommendation=_make_recommendation(probability_harmful=0.03)
        )
        truth = _make_binary_truth()

        record = calibrate(result, truth, _DEFAULT_ORACLE, "scenario-1", 42)

        assert isinstance(record.probability_harmful, float)
