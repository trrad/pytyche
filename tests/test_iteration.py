"""
Tests for pytyche.iteration — iteration-to-iteration config building utilities.

TDD: Tests were written before production code.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from pytyche.contracts import (
    AnalysisResult,
    ComparisonResult,
    ExperimentReport,
    IterationComparison,
    MonitoringRecommendation,
    SegmentComparison,
    SegmentResult,
)
from pytyche.iteration import match_segment_to_config_key

try:
    from pytyche.iteration import (
        build_iteration_config,
        compare_iterations,
        select_target_segment,
    )
    _ITERATION_FUNCTIONS_AVAILABLE = True
except ImportError:
    _ITERATION_FUNCTIONS_AVAILABLE = False


def _require_iteration_functions() -> None:
    """Fail the test with a clear message if new iteration functions are not yet implemented."""
    if not _ITERATION_FUNCTIONS_AVAILABLE:
        pytest.fail(
            "ImportError: build_iteration_config, compare_iterations, and "
            "select_target_segment are not yet implemented in pytyche.iteration. "
            "This is the expected RED phase — implement the functions to make these tests pass."
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_CONFIG_SEGMENTS = {
    "new_visitor": {"pct": 0.4, "treatment_effect": 0.05},
    "returning": {"pct": 0.6, "treatment_effect": -0.02},
}

_BASE_CONFIG = {
    "experiment_id": "sim-iter1",
    "n_visitors": 10000,
    "duration_days": 14,
    "segments": {
        "new_visitor": {"pct": 0.4, "treatment_effect": 0.05},
        "returning": {"pct": 0.6, "treatment_effect": -0.02},
    },
}

# Small numpy arrays — enough for mean/quantile assertions
_LIFT_SAMPLES_POSITIVE = np.array([8.0, 10.0, 12.0, 9.0, 11.0], dtype=float)
_LIFT_SAMPLES_SMALLER = np.array([3.0, 5.0, 4.0, 6.0, 5.0], dtype=float)
_LOSS_SAMPLES = np.zeros(5, dtype=float)


def _make_comparison(
    lift_dollar_samples: np.ndarray,
    lift_ci_low: float,
    lift_ci_high: float,
    probability_positive: float = 0.9,
) -> ComparisonResult:
    return ComparisonResult(
        variant_a="control",
        variant_b="treatment",
        method="compare_to_control",
        probability_positive=probability_positive,
        probability_meaningful=0.8,
        expected_loss_a=0.5,
        expected_loss_b=0.1,
        expected_loss_samples_a=_LOSS_SAMPLES,
        expected_loss_samples_b=_LOSS_SAMPLES,
        lift_ci_low=lift_ci_low,
        lift_ci_high=lift_ci_high,
        lift_pct_samples=np.zeros(5, dtype=float),
        lift_dollar_samples=lift_dollar_samples,
    )


def _make_monitoring(expected_loss_control: float = 0.5) -> MonitoringRecommendation:
    return MonitoringRecommendation(
        recommendation="continue",
        expected_loss_control=expected_loss_control,
        expected_loss_treatment=0.1,
        probability_positive=0.9,
        probability_meaningful=0.8,
        thresholds={"stop": 0.05, "ship": 0.95},
    )


def _make_segment_result(
    description: str,
    feature_rules: dict,
    gate_estimate: float,
    segment_pct: float,
    stability_score: float | None,
) -> SegmentResult:
    return SegmentResult(
        description=description,
        feature_rules=feature_rules,
        gate_estimate=gate_estimate,
        gate_ci_low=gate_estimate - 0.05,
        gate_ci_high=gate_estimate + 0.05,
        segment_size=int(segment_pct * 1000),
        segment_pct=segment_pct,
        stability_score=stability_score,
    )


def _make_experiment_report(segments: list[SegmentComparison]) -> ExperimentReport:
    return ExperimentReport(
        experiment_id="test-exp",
        metric="revenue",
        analyzed_at=datetime(2026, 1, 1),
        overall=[
            _make_comparison(
                _LIFT_SAMPLES_POSITIVE,
                lift_ci_low=6.0,
                lift_ci_high=14.0,
            )
        ],
        segments=segments,
        monitoring=_make_monitoring(),
    )


def _make_analysis_result(
    comparisons: list[ComparisonResult],
    monitoring: MonitoringRecommendation,
    experiment_id: str = "test-exp",
) -> AnalysisResult:
    return AnalysisResult(
        experiment_id=experiment_id,
        metric="revenue",
        inference_data=None,  # type: ignore[arg-type]
        comparisons=comparisons,
        monitoring=monitoring,
        analyzed_at=datetime(2026, 1, 1),
    )


# ---------------------------------------------------------------------------
# match_segment_to_config_key
# ---------------------------------------------------------------------------


class TestMatchSegmentToConfigKey:
    def test_string_rule_value_matching_config_key_returns_key(self) -> None:
        feature_rules = {"lifecycle_stage": "new_visitor"}
        result = match_segment_to_config_key(feature_rules, _CONFIG_SEGMENTS)
        assert result == "new_visitor"

    def test_missing_match_raises_value_error(self) -> None:
        feature_rules = {"lifecycle_stage": "unknown_segment"}
        with pytest.raises(ValueError):
            match_segment_to_config_key(feature_rules, _CONFIG_SEGMENTS)

    def test_numeric_rule_values_raise_value_error(self) -> None:
        feature_rules = {"sessions_count": {">": 10.0}}
        with pytest.raises(ValueError):
            match_segment_to_config_key(feature_rules, _CONFIG_SEGMENTS)


# ---------------------------------------------------------------------------
# select_target_segment
# ---------------------------------------------------------------------------


class TestSelectTargetSegment:
    def _make_report_with_two_stable_segments(self) -> ExperimentReport:
        seg_low = _make_segment_result(
            description="returning visitors",
            feature_rules={"lifecycle_stage": "returning"},
            gate_estimate=0.3,
            segment_pct=0.6,
            stability_score=0.8,
        )
        seg_high = _make_segment_result(
            description="new visitors",
            feature_rules={"lifecycle_stage": "new_visitor"},
            gate_estimate=0.7,
            segment_pct=0.4,
            stability_score=0.9,
        )
        comparison = _make_comparison(
            _LIFT_SAMPLES_POSITIVE,
            lift_ci_low=6.0,
            lift_ci_high=14.0,
        )
        segments = [
            SegmentComparison(segment=seg_low, comparison=comparison),
            SegmentComparison(segment=seg_high, comparison=comparison),
        ]
        return _make_experiment_report(segments)

    def test_highest_gate_strategy_returns_segment_with_max_gate_estimate(
        self,
    ) -> None:
        _require_iteration_functions()
        report = self._make_report_with_two_stable_segments()
        result = select_target_segment(report, strategy="highest_gate")
        assert result.gate_estimate == 0.7

    def test_highest_gate_strategy_ignores_unstable_segments(self) -> None:
        _require_iteration_functions()
        seg_unstable = _make_segment_result(
            description="unstable high gate",
            feature_rules={"lifecycle_stage": "new_visitor"},
            gate_estimate=0.95,
            segment_pct=0.2,
            stability_score=None,
        )
        seg_stable = _make_segment_result(
            description="stable lower gate",
            feature_rules={"lifecycle_stage": "returning"},
            gate_estimate=0.4,
            segment_pct=0.6,
            stability_score=0.75,
        )
        comparison = _make_comparison(
            _LIFT_SAMPLES_POSITIVE,
            lift_ci_low=6.0,
            lift_ci_high=14.0,
        )
        segments = [
            SegmentComparison(segment=seg_unstable, comparison=comparison),
            SegmentComparison(segment=seg_stable, comparison=comparison),
        ]
        report = _make_experiment_report(segments)
        result = select_target_segment(report, strategy="highest_gate")
        assert result.gate_estimate == 0.4

    def test_all_unstable_segments_raises_value_error(self) -> None:
        _require_iteration_functions()
        seg = _make_segment_result(
            description="unstable",
            feature_rules={"lifecycle_stage": "new_visitor"},
            gate_estimate=0.9,
            segment_pct=0.5,
            stability_score=None,
        )
        comparison = _make_comparison(
            _LIFT_SAMPLES_POSITIVE,
            lift_ci_low=6.0,
            lift_ci_high=14.0,
        )
        report = _make_experiment_report(
            [SegmentComparison(segment=seg, comparison=comparison)]
        )
        with pytest.raises(ValueError):
            select_target_segment(report, strategy="highest_gate")

    def test_empty_segments_raises_value_error(self) -> None:
        _require_iteration_functions()
        report = _make_experiment_report(segments=[])
        with pytest.raises(ValueError):
            select_target_segment(report, strategy="highest_gate")

    def test_largest_strategy_returns_segment_with_highest_segment_pct(
        self,
    ) -> None:
        _require_iteration_functions()
        report = self._make_report_with_two_stable_segments()
        result = select_target_segment(report, strategy="largest")
        assert result.segment_pct == 0.6


# ---------------------------------------------------------------------------
# build_iteration_config
# ---------------------------------------------------------------------------


class TestBuildIterationConfig:
    def _make_new_visitor_segment(self) -> SegmentResult:
        return _make_segment_result(
            description="new visitors",
            feature_rules={"lifecycle_stage": "new_visitor"},
            gate_estimate=0.7,
            segment_pct=0.4,
            stability_score=0.9,
        )

    def test_target_segment_treatment_effect_preserved_others_zeroed(
        self,
    ) -> None:
        _require_iteration_functions()
        target = self._make_new_visitor_segment()
        config = build_iteration_config(_BASE_CONFIG, target, "sim-iter2")
        segments = config["segments"]
        assert segments["new_visitor"]["treatment_effect"] == 0.05
        assert segments["returning"]["treatment_effect"] == 0.0

    def test_experiment_id_set_on_output_config(self) -> None:
        _require_iteration_functions()
        target = self._make_new_visitor_segment()
        config = build_iteration_config(_BASE_CONFIG, target, "sim-iter2")
        assert config["experiment_id"] == "sim-iter2"

    def test_n_visitors_carried_from_base_config(self) -> None:
        _require_iteration_functions()
        target = self._make_new_visitor_segment()
        config = build_iteration_config(_BASE_CONFIG, target, "sim-iter2")
        assert config["n_visitors"] == _BASE_CONFIG["n_visitors"]

    def test_duration_days_carried_from_base_config(self) -> None:
        _require_iteration_functions()
        target = self._make_new_visitor_segment()
        config = build_iteration_config(_BASE_CONFIG, target, "sim-iter2")
        assert config["duration_days"] == _BASE_CONFIG["duration_days"]

    def test_unmatchable_feature_rules_raises_value_error(self) -> None:
        _require_iteration_functions()
        target = _make_segment_result(
            description="unknown segment",
            feature_rules={"lifecycle_stage": "ghost_visitor"},
            gate_estimate=0.5,
            segment_pct=0.3,
            stability_score=0.8,
        )
        with pytest.raises(ValueError):
            build_iteration_config(_BASE_CONFIG, target, "sim-iter2")


# ---------------------------------------------------------------------------
# compare_iterations
# ---------------------------------------------------------------------------


class TestCompareIterations:
    def _make_result_1(self) -> AnalysisResult:
        # lift mean = 10.0, CI width = 14.0 - 6.0 = 8.0, expected_loss_control = 0.5
        comparison = _make_comparison(
            _LIFT_SAMPLES_POSITIVE,  # mean = 10.0
            lift_ci_low=6.0,
            lift_ci_high=14.0,
        )
        monitoring = _make_monitoring(expected_loss_control=0.5)
        return _make_analysis_result([comparison], monitoring, "sim-iter1")

    def _make_result_2_improved(self) -> AnalysisResult:
        # lift mean = 13.0 (> 10.0 from iter1), CI width = 17.0 - 9.0 = 8.0, expected_loss_control = 0.3
        samples_larger = np.array([12.0, 14.0, 13.0, 15.0, 11.0], dtype=float)  # mean = 13.0
        comparison = _make_comparison(
            samples_larger,
            lift_ci_low=9.0,
            lift_ci_high=17.0,
        )
        monitoring = _make_monitoring(expected_loss_control=0.3)
        return _make_analysis_result([comparison], monitoring, "sim-iter2")

    def _make_result_2_not_improved(self) -> AnalysisResult:
        # lift mean of _LIFT_SAMPLES_SMALLER = 4.6, less than 10.0 from iter1
        comparison = _make_comparison(
            _LIFT_SAMPLES_SMALLER,  # mean = 4.6
            lift_ci_low=1.0,
            lift_ci_high=8.0,
        )
        monitoring = _make_monitoring(expected_loss_control=0.8)
        return _make_analysis_result([comparison], monitoring, "sim-iter2")

    def test_returns_iteration_comparison_instance(self) -> None:
        _require_iteration_functions()
        result = compare_iterations(self._make_result_1(), self._make_result_2_improved())
        assert isinstance(result, IterationComparison)

    def test_lift_delta_is_lift_2_minus_lift_1(self) -> None:
        _require_iteration_functions()
        result = compare_iterations(self._make_result_1(), self._make_result_2_improved())
        # lift_1 = mean([8, 10, 12, 9, 11]) = 10.0
        # lift_2 = mean([12, 14, 13, 15, 11]) = 13.0
        assert abs(result.lift_1 - 10.0) < 1e-10
        assert abs(result.lift_2 - 13.0) < 1e-10
        assert abs(result.lift_delta - 3.0) < 1e-10

    def test_improved_true_when_lift_2_greater_than_lift_1(self) -> None:
        _require_iteration_functions()
        result = compare_iterations(self._make_result_1(), self._make_result_2_improved())
        assert result.improved is True

    def test_improved_false_when_lift_2_less_than_lift_1(self) -> None:
        _require_iteration_functions()
        result = compare_iterations(self._make_result_1(), self._make_result_2_not_improved())
        assert result.improved is False

    def test_ci_width_change_pct_computed_correctly(self) -> None:
        _require_iteration_functions()
        result = compare_iterations(self._make_result_1(), self._make_result_2_improved())
        # CI width 1 = 14.0 - 6.0 = 8.0
        # CI width 2 = 17.0 - 9.0 = 8.0
        # change pct = (8.0 - 8.0) / 8.0 * 100 = 0.0
        assert abs(result.ci_width_1 - 8.0) < 1e-10
        assert abs(result.ci_width_2 - 8.0) < 1e-10
        assert abs(result.ci_width_change_pct - 0.0) < 1e-10

    def test_expected_loss_values_from_monitoring(self) -> None:
        _require_iteration_functions()
        result = compare_iterations(self._make_result_1(), self._make_result_2_improved())
        assert abs(result.expected_loss_1 - 0.5) < 1e-10
        assert abs(result.expected_loss_2 - 0.3) < 1e-10
