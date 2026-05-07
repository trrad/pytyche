"""
Tests for pytyche.export — analysis result serialization.

TDD: Tests were written before production code.

Covers:
    - Task 37: JSON round-trip — export_report produces a JSON-serializable dict
    - Task 38: Numpy array conversion — ndarrays become lists, datetimes become ISO 8601
    - Task 39: Nested segment serialization — SegmentComparisons fully serialized
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from pytyche.contracts import (
    ComparisonResult,
    DecompositionSamples,
    ExperimentReport,
    MonitoringRecommendation,
    SegmentComparison,
    SegmentResult,
)
from pytyche.export import export_report


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_comparison(seed: int = 42, n_samples: int = 100) -> ComparisonResult:
    """Build a ComparisonResult with realistic synthetic data."""
    rng = np.random.default_rng(seed)
    return ComparisonResult(
        variant_a="treatment",
        variant_b="control",
        method="compare_to_control",
        probability_positive=0.85,
        probability_better=0.70,
        probability_harmful=0.05,
        expected_loss_a=0.01,
        expected_loss_b=0.02,
        expected_loss_samples_a=rng.exponential(0.01, size=n_samples),
        expected_loss_samples_b=rng.exponential(0.02, size=n_samples),
        lift_ci_low=-1.0,
        lift_ci_high=10.0,
        lift_pct_samples=rng.normal(5.0, 2.0, size=n_samples),
        lift_dollar_samples=rng.normal(0.05, 0.02, size=n_samples),
    )


def _make_segment_result(seed: int = 42) -> SegmentResult:
    """Build a minimal SegmentResult."""
    return SegmentResult(
        description="high-value segment",
        feature_rules={"sessions_count": {">": 5.0}},
        gate_estimate=0.12,
        gate_ci_low=0.08,
        gate_ci_high=0.16,
        segment_size=150,
        segment_pct=0.30,
        stability_score=0.85,
        sql_condition="sessions_count > 5",
        experiment_id="exp-001",
    )


def _make_monitoring() -> MonitoringRecommendation:
    """Build a MonitoringRecommendation."""
    return MonitoringRecommendation(
        recommendation="ship",
        expected_loss_control=0.02,
        expected_loss_treatment=0.01,
        probability_positive=0.85,
        probability_better=0.70,
        probability_harmful=0.05,
        thresholds={"meaningful_lift": 0.02, "max_loss": 0.05},
    )


def _make_report(n_segments: int = 0, seed: int = 42) -> ExperimentReport:
    """Build an ExperimentReport with n_segments SegmentComparisons."""
    rng = np.random.default_rng(seed)
    overall = [_make_comparison(seed=seed)]
    segments = []
    for i in range(n_segments):
        seg_rng = np.random.default_rng(seed + i + 1)
        decomp = DecompositionSamples(
            frequency_lift_samples=seg_rng.normal(0.02, 0.01, size=100),
            severity_lift_samples=seg_rng.normal(0.03, 0.01, size=100),
        )
        segments.append(
            SegmentComparison(
                segment=_make_segment_result(seed=seed + i + 1),
                comparison=_make_comparison(seed=seed + i + 1),
                decomposition=decomp,
                cate_distribution=seg_rng.normal(0.05, 0.02, size=50),
            )
        )
    return ExperimentReport(
        experiment_id="exp-001",
        metric="conversion_rate",
        analyzed_at=datetime(2026, 2, 24, 12, 0, 0, tzinfo=timezone.utc),
        overall=overall,
        segments=segments,
        monitoring=_make_monitoring(),
    )


# ---------------------------------------------------------------------------
# Task 37: JSON round-trip
# ---------------------------------------------------------------------------


class TestJsonRoundTrip:
    """export_report produces a dict that survives JSON round-trip."""

    def test_export_report_returns_dict(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert isinstance(result, dict)

    def test_json_dumps_succeeds(self) -> None:
        """json.dumps(export_report(report)) must not raise TypeError."""
        report = _make_report()
        result = export_report(report)
        # Should not raise
        json.dumps(result)

    def test_json_round_trip_preserves_top_level_keys(self) -> None:
        """All top-level keys survive json.dumps → json.loads."""
        report = _make_report()
        result = export_report(report)
        round_tripped = json.loads(json.dumps(result))
        assert set(round_tripped.keys()) == set(result.keys())

    def test_top_level_keys_include_experiment_id(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert "experiment_id" in result

    def test_top_level_keys_include_metric(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert "metric" in result

    def test_top_level_keys_include_analyzed_at(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert "analyzed_at" in result

    def test_top_level_keys_include_overall(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert "overall" in result

    def test_top_level_keys_include_segments(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert "segments" in result

    def test_top_level_keys_include_monitoring(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert "monitoring" in result

    def test_experiment_id_value_preserved(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert result["experiment_id"] == "exp-001"

    def test_metric_value_preserved(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert result["metric"] == "conversion_rate"

    def test_round_tripped_experiment_id_matches(self) -> None:
        report = _make_report()
        result = export_report(report)
        round_tripped = json.loads(json.dumps(result))
        assert round_tripped["experiment_id"] == result["experiment_id"]

    def test_round_tripped_metric_matches(self) -> None:
        report = _make_report()
        result = export_report(report)
        round_tripped = json.loads(json.dumps(result))
        assert round_tripped["metric"] == result["metric"]

    def test_overall_is_a_list(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert isinstance(result["overall"], list)

    def test_segments_is_a_list(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert isinstance(result["segments"], list)

    def test_monitoring_is_a_dict(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert isinstance(result["monitoring"], dict)


# ---------------------------------------------------------------------------
# Task 38: Numpy array conversion
# ---------------------------------------------------------------------------


class TestNumpyArrayConversion:
    """Numpy float64 arrays become Python float lists; datetimes become ISO 8601."""

    def test_lift_pct_samples_is_list_not_ndarray(self) -> None:
        report = _make_report()
        result = export_report(report)
        # overall[0] is the ComparisonResult
        assert isinstance(result["overall"][0]["lift_pct_samples"], list)

    def test_lift_dollar_samples_is_list(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert isinstance(result["overall"][0]["lift_dollar_samples"], list)

    def test_expected_loss_samples_a_is_list(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert isinstance(result["overall"][0]["expected_loss_samples_a"], list)

    def test_expected_loss_samples_b_is_list(self) -> None:
        report = _make_report()
        result = export_report(report)
        assert isinstance(result["overall"][0]["expected_loss_samples_b"], list)

    def test_lift_pct_samples_values_are_numerically_identical(self) -> None:
        """Values in exported list must match original ndarray element-wise."""
        report = _make_report()
        original_samples = report.overall[0].lift_pct_samples.tolist()
        result = export_report(report)
        exported_samples = result["overall"][0]["lift_pct_samples"]
        assert exported_samples == original_samples

    def test_lift_dollar_samples_values_are_numerically_identical(self) -> None:
        report = _make_report()
        original_samples = report.overall[0].lift_dollar_samples.tolist()
        result = export_report(report)
        exported_samples = result["overall"][0]["lift_dollar_samples"]
        assert exported_samples == original_samples

    def test_expected_loss_samples_a_values_numerically_identical(self) -> None:
        report = _make_report()
        original = report.overall[0].expected_loss_samples_a.tolist()
        result = export_report(report)
        assert result["overall"][0]["expected_loss_samples_a"] == original

    def test_analyzed_at_is_iso_8601_string(self) -> None:
        """analyzed_at datetime must be exported as an ISO 8601 string."""
        report = _make_report()
        result = export_report(report)
        analyzed_at = result["analyzed_at"]
        assert isinstance(analyzed_at, str)
        # Must be parseable as ISO 8601
        parsed = datetime.fromisoformat(analyzed_at)
        assert parsed.year == 2026
        assert parsed.month == 2
        assert parsed.day == 24

    def test_analyzed_at_round_trips_through_json(self) -> None:
        report = _make_report()
        result = export_report(report)
        round_tripped = json.loads(json.dumps(result))
        assert isinstance(round_tripped["analyzed_at"], str)

    def test_list_elements_are_python_floats_not_numpy_float64(self) -> None:
        """Each element in exported sample lists must be a plain Python float."""
        report = _make_report()
        result = export_report(report)
        samples = result["overall"][0]["lift_pct_samples"]
        for val in samples:
            assert isinstance(val, float), f"Expected float, got {type(val)}"

    def test_scalar_floats_are_python_floats(self) -> None:
        """Scalar fields like probability_positive must be Python float, not numpy."""
        report = _make_report()
        result = export_report(report)
        prob = result["overall"][0]["probability_positive"]
        # json.loads always returns float for JSON numbers, but the dict
        # before json encoding must also not contain numpy scalars
        assert isinstance(prob, (float, int))

    def test_json_serializable_no_numpy_types_remain(self) -> None:
        """All numpy types must be converted — json.dumps must not raise."""
        report = _make_report()
        result = export_report(report)
        # This is the primary contract: no TypeError from numpy types
        serialized = json.dumps(result)
        assert isinstance(serialized, str)


# ---------------------------------------------------------------------------
# Task 39: Nested segment serialization
# ---------------------------------------------------------------------------


class TestNestedSegmentSerialization:
    """SegmentComparisons are fully serialized in the segments list."""

    def test_three_segments_exports_segments_list_of_length_3(self) -> None:
        report = _make_report(n_segments=3)
        result = export_report(report)
        assert len(result["segments"]) == 3

    def test_zero_segments_exports_empty_list(self) -> None:
        report = _make_report(n_segments=0)
        result = export_report(report)
        assert result["segments"] == []

    def test_each_segment_dict_has_comparison_key(self) -> None:
        report = _make_report(n_segments=3)
        result = export_report(report)
        for seg_dict in result["segments"]:
            assert "comparison" in seg_dict

    def test_each_segment_dict_has_segment_key(self) -> None:
        report = _make_report(n_segments=3)
        result = export_report(report)
        for seg_dict in result["segments"]:
            assert "segment" in seg_dict

    def test_comparison_in_segment_is_dict(self) -> None:
        report = _make_report(n_segments=1)
        result = export_report(report)
        assert isinstance(result["segments"][0]["comparison"], dict)

    def test_segment_metadata_in_segment_is_dict(self) -> None:
        report = _make_report(n_segments=1)
        result = export_report(report)
        assert isinstance(result["segments"][0]["segment"], dict)

    def test_segment_with_decomposition_has_decomposition_key(self) -> None:
        """_make_report always includes decomposition; it must appear in export."""
        report = _make_report(n_segments=1)
        result = export_report(report)
        assert "decomposition" in result["segments"][0]

    def test_segment_decomposition_has_frequency_list(self) -> None:
        report = _make_report(n_segments=1)
        result = export_report(report)
        decomp = result["segments"][0]["decomposition"]
        assert "frequency_lift_samples" in decomp
        assert isinstance(decomp["frequency_lift_samples"], list)

    def test_segment_decomposition_has_severity_list(self) -> None:
        report = _make_report(n_segments=1)
        result = export_report(report)
        decomp = result["segments"][0]["decomposition"]
        assert "severity_lift_samples" in decomp
        assert isinstance(decomp["severity_lift_samples"], list)

    def test_segment_with_cate_distribution_has_cate_distribution_key(self) -> None:
        """_make_report always includes cate_distribution; it must appear in export."""
        report = _make_report(n_segments=1)
        result = export_report(report)
        assert "cate_distribution" in result["segments"][0]

    def test_cate_distribution_is_list(self) -> None:
        report = _make_report(n_segments=1)
        result = export_report(report)
        assert isinstance(result["segments"][0]["cate_distribution"], list)

    def test_segment_without_decomposition_omits_or_nulls_key(self) -> None:
        """A SegmentComparison with decomposition=None should not raise."""
        rng = np.random.default_rng(0)
        report = ExperimentReport(
            experiment_id="exp-no-decomp",
            metric="conversion_rate",
            analyzed_at=datetime(2026, 2, 24, 12, 0, 0, tzinfo=timezone.utc),
            overall=[_make_comparison()],
            segments=[
                SegmentComparison(
                    segment=_make_segment_result(),
                    comparison=_make_comparison(),
                    decomposition=None,
                    cate_distribution=None,
                )
            ],
            monitoring=_make_monitoring(),
        )
        result = export_report(report)
        # Must not raise; the key may be absent or None
        seg_dict = result["segments"][0]
        if "decomposition" in seg_dict:
            assert seg_dict["decomposition"] is None
        if "cate_distribution" in seg_dict:
            assert seg_dict["cate_distribution"] is None

    def test_segment_comparison_fields_are_json_serializable(self) -> None:
        """The full segments structure must survive json.dumps."""
        report = _make_report(n_segments=3)
        result = export_report(report)
        serialized = json.dumps(result)
        assert isinstance(serialized, str)

    def test_round_tripped_segments_preserve_count(self) -> None:
        report = _make_report(n_segments=3)
        result = export_report(report)
        round_tripped = json.loads(json.dumps(result))
        assert len(round_tripped["segments"]) == 3

    def test_segment_description_preserved(self) -> None:
        report = _make_report(n_segments=1)
        result = export_report(report)
        seg_meta = result["segments"][0]["segment"]
        assert seg_meta["description"] == "high-value segment"

    def test_comparison_variant_a_preserved(self) -> None:
        report = _make_report(n_segments=1)
        result = export_report(report)
        comp = result["segments"][0]["comparison"]
        assert comp["variant_a"] == "treatment"
