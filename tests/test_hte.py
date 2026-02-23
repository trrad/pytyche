"""
Tests for pytyche.hte — CATE estimation, segmentation, and stability validation.

Ground truth principles:
    - With planted heterogeneous effects, the CATE estimator recovers
      directional differences between segments (returning > new).
    - The feature driving heterogeneity should rank highest in importance.
    - Confidence intervals have the correct shape.
    - Average CATE is positive when all planted effects are positive.
    - Policy tree segmentation discovers segments with distinct GATE values.
    - Tree depth constrains maximum leaf count.
    - Min segment size filter removes small segments.
    - Strong planted segments have high bootstrap stability scores.
    - Stability validation preserves all segment fields except stability_score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.generators import make_hte_experiment
from pytyche.contracts import SegmentResult
from pytyche.hte.estimation import CATEResult, estimate_cates
from pytyche.hte.segmentation import extract_segments
from pytyche.hte.validation import validate_stability


# ---------------------------------------------------------------------------
# Shared data fixture
# ---------------------------------------------------------------------------

def _make_planted_data() -> tuple:
    """Generate HTE experiment with planted segment effects and fit CATE."""
    data = make_hte_experiment(
        n=4000,
        base_effect=0.05,
        hte_feature="customer_type",
        hte_map={"returning": 0.08, "new": 0.01},
        seed=42,
    )
    result = estimate_cates(data, feature_columns=["customer_type"])
    return data, result


class TestDirectionalEffectRecovery:
    """CausalForestDML recovers that returning visitors have higher CATE than new."""

    def test_returning_cate_exceeds_new(self) -> None:
        data, result = _make_planted_data()

        # Rebuild the combined DataFrame to identify segment membership
        import pandas as pd
        combined = pd.concat(
            [v.visitors for v in data.variants], ignore_index=True
        )

        returning_mask = combined["customer_type"] == "returning"
        new_mask = combined["customer_type"] == "new"

        mean_cate_returning = result.cate_predictions[returning_mask.values].mean()
        mean_cate_new = result.cate_predictions[new_mask.values].mean()

        assert mean_cate_returning > mean_cate_new, (
            f"Expected returning CATE ({mean_cate_returning:.4f}) > "
            f"new CATE ({mean_cate_new:.4f})"
        )


class TestFeatureImportance:
    """The planted HTE feature should dominate feature importance."""

    def test_customer_type_has_highest_importance(self) -> None:
        _data, result = _make_planted_data()

        assert len(result.feature_importances) == len(result.feature_names)
        # With a single feature (dummy-encoded via get_dummies), the encoded
        # column name starts with "customer_type". It should have the highest
        # importance (trivially, when it's the only feature).
        max_idx = int(np.argmax(result.feature_importances))
        assert result.feature_names[max_idx].startswith("customer_type")


class TestCATEConfidenceIntervals:
    """effect_inference produces correctly shaped confidence intervals."""

    def test_ci_shape(self) -> None:
        data, result = _make_planted_data()

        import pandas as pd
        combined = pd.concat(
            [v.visitors for v in data.variants], ignore_index=True
        )

        # Rebuild feature matrix the same way estimate_cates does
        features = pd.get_dummies(
            combined[["customer_type"]], drop_first=True
        ).values.astype(float)

        inference = result.estimator.effect_inference(features)
        ci = inference.conf_int(alpha=0.05)

        n_samples = len(combined)
        # ci is (lower, upper) tuple of arrays
        lower, upper = ci
        assert lower.shape[0] == n_samples
        assert upper.shape[0] == n_samples


class TestPositiveAverageCate:
    """With all-positive planted effects, average CATE should be positive."""

    def test_mean_cate_positive(self) -> None:
        _data, result = _make_planted_data()

        assert result.cate_predictions.mean() > 0, (
            f"Expected positive average CATE, got {result.cate_predictions.mean():.4f}"
        )


# ---------------------------------------------------------------------------
# Shared segmentation fixture
# ---------------------------------------------------------------------------

def _make_planted_segments() -> tuple:
    """Generate HTE data, fit CATE, extract segments. Returns (data, result, X, segments)."""
    data, result = _make_planted_data()

    combined = pd.concat(
        [v.visitors for v in data.variants], ignore_index=True
    )
    X = pd.get_dummies(
        combined[["customer_type"]], drop_first=True
    ).astype(float)

    segments = extract_segments(result, X)
    return data, result, X, segments


# ---------------------------------------------------------------------------
# Policy tree segmentation tests
# ---------------------------------------------------------------------------


class TestSegmentsReturned:
    """extract_segments returns at least one segment from planted HTE data."""

    def test_at_least_one_segment(self) -> None:
        _data, _result, _X, segments = _make_planted_segments()

        assert len(segments) >= 1, "Expected at least 1 segment"

    def test_segments_are_segment_results(self) -> None:
        from pytyche.contracts import SegmentResult

        _data, _result, _X, segments = _make_planted_segments()

        for seg in segments:
            assert isinstance(seg, SegmentResult)


class TestDepthConstraint:
    """max_depth=2 produces at most 4 leaf segments (2^2)."""

    def test_max_leaves_with_depth_2(self) -> None:
        data, result = _make_planted_data()

        combined = pd.concat(
            [v.visitors for v in data.variants], ignore_index=True
        )
        X = pd.get_dummies(
            combined[["customer_type"]], drop_first=True
        ).astype(float)

        segments = extract_segments(result, X, max_depth=2)
        assert len(segments) <= 4, (
            f"max_depth=2 should produce at most 4 segments, got {len(segments)}"
        )

    def test_max_leaves_with_depth_1(self) -> None:
        data, result = _make_planted_data()

        combined = pd.concat(
            [v.visitors for v in data.variants], ignore_index=True
        )
        X = pd.get_dummies(
            combined[["customer_type"]], drop_first=True
        ).astype(float)

        segments = extract_segments(result, X, max_depth=1)
        assert len(segments) <= 2, (
            f"max_depth=1 should produce at most 2 segments, got {len(segments)}"
        )


class TestMinSegmentSize:
    """min_segment_pct filters out segments smaller than the threshold."""

    def test_all_segments_above_min_pct(self) -> None:
        data, result = _make_planted_data()

        combined = pd.concat(
            [v.visitors for v in data.variants], ignore_index=True
        )
        X = pd.get_dummies(
            combined[["customer_type"]], drop_first=True
        ).astype(float)

        min_pct = 0.10
        segments = extract_segments(result, X, min_segment_pct=min_pct)

        for seg in segments:
            assert seg.segment_pct >= min_pct, (
                f"Segment pct {seg.segment_pct:.4f} below min {min_pct}"
            )


class TestGATESignMatchesPlantedEffect:
    """With planted positive effects, at least one segment has positive GATE."""

    def test_positive_gate_exists(self) -> None:
        _data, _result, _X, segments = _make_planted_segments()

        positive_gates = [seg for seg in segments if seg.gate_estimate > 0]
        assert len(positive_gates) >= 1, (
            "Expected at least one segment with positive GATE estimate"
        )

    def test_gate_ci_brackets_estimate(self) -> None:
        _data, _result, _X, segments = _make_planted_segments()

        for seg in segments:
            assert seg.gate_ci_low <= seg.gate_estimate <= seg.gate_ci_high, (
                f"CI [{seg.gate_ci_low:.4f}, {seg.gate_ci_high:.4f}] "
                f"does not bracket GATE {seg.gate_estimate:.4f}"
            )


class TestSegmentSizesSum:
    """Segment sizes should sum to at most total N (filtered segments may not cover all)."""

    def test_segment_sizes_le_total(self) -> None:
        data, result = _make_planted_data()

        combined = pd.concat(
            [v.visitors for v in data.variants], ignore_index=True
        )
        X = pd.get_dummies(
            combined[["customer_type"]], drop_first=True
        ).astype(float)

        total_n = len(X)
        segments = extract_segments(result, X)

        total_segment_size = sum(seg.segment_size for seg in segments)
        assert total_segment_size <= total_n, (
            f"Segment sizes sum ({total_segment_size}) exceeds total N ({total_n})"
        )

    def test_segment_pcts_le_one(self) -> None:
        _data, _result, _X, segments = _make_planted_segments()

        total_pct = sum(seg.segment_pct for seg in segments)
        assert total_pct <= 1.0 + 1e-9, (
            f"Segment pcts sum ({total_pct:.4f}) exceeds 1.0"
        )


# ---------------------------------------------------------------------------
# Stability validation tests
# ---------------------------------------------------------------------------


def _make_strong_segment() -> tuple:
    """Create data, fit CATE, and build a known-strong SegmentResult for 'returning'.

    Uses a large planted effect (0.08) for returning visitors so the segment
    direction should be highly reproducible across bootstrap resamples.
    """
    data = make_hte_experiment(
        n=4000,
        base_effect=0.05,
        hte_feature="customer_type",
        hte_map={"returning": 0.08, "new": 0.01},
        seed=42,
    )
    result = estimate_cates(data, feature_columns=["customer_type"])

    combined = pd.concat(
        [v.visitors for v in data.variants], ignore_index=True
    )
    returning_mask = combined["customer_type"] == "returning"
    mean_cate = result.cate_predictions[returning_mask.values].mean()

    segment = SegmentResult(
        description="customer_type = returning",
        feature_rules={"customer_type": "returning"},
        gate_estimate=mean_cate,
        gate_ci_low=mean_cate - 0.02,
        gate_ci_high=mean_cate + 0.02,
        segment_size=int(returning_mask.sum()),
        segment_pct=returning_mask.mean(),
    )
    return data, [segment]


class TestStrongSegmentIsStable:
    """A strong planted effect should be highly stable across bootstrap resamples."""

    def test_returning_segment_high_stability(self) -> None:
        data, segments = _make_strong_segment()

        validated = validate_stability(
            data, segments, n_bootstrap=10, random_state=42
        )

        assert len(validated) == 1
        assert validated[0].stability_score is not None
        assert validated[0].stability_score >= 0.70, (
            f"Expected stability >= 0.70 for strong segment, "
            f"got {validated[0].stability_score:.2f}"
        )


class TestStabilityScoreBounds:
    """All stability scores should be in [0.0, 1.0]."""

    def test_scores_between_zero_and_one(self) -> None:
        data, segments = _make_strong_segment()

        validated = validate_stability(
            data, segments, n_bootstrap=10, random_state=42
        )

        for seg in validated:
            assert seg.stability_score is not None
            assert 0.0 <= seg.stability_score <= 1.0, (
                f"Stability score {seg.stability_score} out of [0, 1] bounds"
            )


class TestStabilityPreservesFields:
    """Stability validation should only change stability_score, preserving all other fields."""

    def test_other_fields_unchanged(self) -> None:
        data, segments = _make_strong_segment()

        validated = validate_stability(
            data, segments, n_bootstrap=10, random_state=42
        )

        original = segments[0]
        updated = validated[0]

        assert updated.description == original.description
        assert updated.feature_rules == original.feature_rules
        assert updated.gate_estimate == original.gate_estimate
        assert updated.gate_ci_low == original.gate_ci_low
        assert updated.gate_ci_high == original.gate_ci_high
        assert updated.segment_size == original.segment_size
        assert updated.segment_pct == original.segment_pct
        assert updated.sql_condition == original.sql_condition
        assert updated.experiment_id == original.experiment_id
        # stability_score is the only field that should differ
        assert updated.stability_score != original.stability_score
