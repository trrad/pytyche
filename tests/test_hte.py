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

import math

import numpy as np
import pandas as pd
import pytest

from tests.generators import make_hte_experiment
from pytyche.contracts import ExperimentData, SegmentResult, VariantData
from pytyche.hte.estimation import CATEResult, estimate_cates
from pytyche.hte.segmentation import extract_segments
from pytyche.hte.validation import validate_stability
from pytyche.simulation.core import generate_segment_experiment

pytestmark = pytest.mark.statistical


# ---------------------------------------------------------------------------
# Module-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def planted_data() -> tuple:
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


@pytest.fixture(scope="module")
def planted_segments(planted_data: tuple) -> tuple:
    """Generate HTE data, fit CATE, extract segments. Returns (data, result, X, segments)."""
    data, result = planted_data

    combined = pd.concat(
        [v.visitors for v in data.variants], ignore_index=True
    )
    X = pd.get_dummies(
        combined[["customer_type"]], drop_first=True
    ).astype(float)

    segments = extract_segments(result, X)
    return data, result, X, segments


@pytest.fixture(scope="module")
def strong_segment(planted_data: tuple) -> tuple:
    """Build a known-strong SegmentResult for 'returning' from the shared planted_data fit.

    Uses a large planted effect (0.08) for returning visitors so the segment
    direction should be highly reproducible across bootstrap resamples.
    """
    data, result = planted_data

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


# ---------------------------------------------------------------------------
# CATE estimation tests
# ---------------------------------------------------------------------------


class TestCATEEstimation:
    """CausalForestDML CATE estimation: directional recovery, importance, CIs, sign."""

    def test_returning_cate_exceeds_new(self, planted_data: tuple) -> None:
        data, result = planted_data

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

    def test_customer_type_has_highest_importance(self, planted_data: tuple) -> None:
        _data, result = planted_data

        assert len(result.feature_importances) == len(result.feature_names)
        # With a single feature (dummy-encoded via get_dummies), the encoded
        # column name starts with "customer_type". It should have the highest
        # importance (trivially, when it's the only feature).
        max_idx = int(np.argmax(result.feature_importances))
        assert result.feature_names[max_idx].startswith("customer_type")

    def test_ci_shape(self, planted_data: tuple) -> None:
        data, result = planted_data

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

    def test_mean_cate_positive(self, planted_data: tuple) -> None:
        _data, result = planted_data

        assert result.cate_predictions.mean() > 0, (
            f"Expected positive average CATE, got {result.cate_predictions.mean():.4f}"
        )


# ---------------------------------------------------------------------------
# Policy tree segmentation tests
# ---------------------------------------------------------------------------


class TestSegmentation:
    """Policy tree segmentation: segments returned, depth constraint, size filter, GATE sign."""

    def test_at_least_one_segment(self, planted_segments: tuple) -> None:
        _data, _result, _X, segments = planted_segments

        assert len(segments) >= 1, "Expected at least 1 segment"

    def test_segments_are_segment_results(self, planted_segments: tuple) -> None:
        _data, _result, _X, segments = planted_segments

        for seg in segments:
            assert isinstance(seg, SegmentResult)

    def test_max_leaves_with_depth_2(self, planted_data: tuple) -> None:
        data, result = planted_data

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

    def test_max_leaves_with_depth_1(self, planted_data: tuple) -> None:
        data, result = planted_data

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

    def test_all_segments_above_min_pct(self, planted_data: tuple) -> None:
        data, result = planted_data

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

    def test_positive_gate_exists(self, planted_segments: tuple) -> None:
        _data, _result, _X, segments = planted_segments

        positive_gates = [seg for seg in segments if seg.gate_estimate > 0]
        assert len(positive_gates) >= 1, (
            "Expected at least one segment with positive GATE estimate"
        )

    def test_gate_ci_brackets_estimate(self, planted_segments: tuple) -> None:
        _data, _result, _X, segments = planted_segments

        for seg in segments:
            assert seg.gate_ci_low <= seg.gate_estimate <= seg.gate_ci_high, (
                f"CI [{seg.gate_ci_low:.4f}, {seg.gate_ci_high:.4f}] "
                f"does not bracket GATE {seg.gate_estimate:.4f}"
            )

    def test_segment_sizes_le_total(self, planted_data: tuple) -> None:
        data, result = planted_data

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

    def test_segment_pcts_le_one(self, planted_segments: tuple) -> None:
        _data, _result, _X, segments = planted_segments

        total_pct = sum(seg.segment_pct for seg in segments)
        assert total_pct <= 1.0 + 1e-9, (
            f"Segment pcts sum ({total_pct:.4f}) exceeds 1.0"
        )


# ---------------------------------------------------------------------------
# Stability validation tests
# ---------------------------------------------------------------------------


class TestStability:
    """Bootstrap stability validation: score magnitude, bounds, field preservation."""

    def test_returning_segment_high_stability(self, strong_segment: tuple) -> None:
        data, segments = strong_segment

        validated = validate_stability(
            data, segments, n_bootstrap=10, random_state=42
        )

        assert len(validated) == 1
        assert validated[0].stability_score is not None
        assert validated[0].stability_score >= 0.70, (
            f"Expected stability >= 0.70 for strong segment, "
            f"got {validated[0].stability_score:.2f}"
        )

    def test_scores_between_zero_and_one(self, strong_segment: tuple) -> None:
        data, segments = strong_segment

        validated = validate_stability(
            data, segments, n_bootstrap=10, random_state=42
        )

        for seg in validated:
            assert seg.stability_score is not None
            assert 0.0 <= seg.stability_score <= 1.0, (
                f"Stability score {seg.stability_score} out of [0, 1] bounds"
            )

    def test_other_fields_unchanged(self, strong_segment: tuple) -> None:
        data, segments = strong_segment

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


# ---------------------------------------------------------------------------
# Revenue metric HTE tests (MetricSpec integration)
# ---------------------------------------------------------------------------


class TestRevenueHTE:
    """estimate_cates on revenue metric uses revenue column and recovers planted effects."""

    @pytest.fixture(scope="class")
    def revenue_data_and_result(self) -> tuple:
        """Generate a revenue experiment with planted segment effects and fit CATE."""
        data = generate_segment_experiment(
            n_visitors=6000,
            segments={
                "high_value": {
                    "pct": 0.5,
                    "base_conv": 0.10,
                    "treatment_effect": 0.03,
                    "aov_mu": math.log(80.0),
                    "aov_sigma": 0.4,
                },
                "low_value": {
                    "pct": 0.5,
                    "base_conv": 0.10,
                    "treatment_effect": -0.01,
                    "aov_mu": math.log(30.0),
                    "aov_sigma": 0.4,
                },
            },
            metric="revenue_per_visitor",
            seed=42,
        )
        result = estimate_cates(data, feature_columns=["segment"])
        return data, result

    def test_revenue_cate_positive_for_high_value(self, revenue_data_and_result: tuple) -> None:
        """High-value segment with +3pp conversion effect has higher revenue CATEs."""
        data, result = revenue_data_and_result
        combined = pd.concat([v.visitors for v in data.variants], ignore_index=True)

        high_mask = combined["segment"] == "high_value"
        low_mask = combined["segment"] == "low_value"

        mean_cate_high = result.cate_predictions[high_mask.values].mean()
        mean_cate_low = result.cate_predictions[low_mask.values].mean()

        assert mean_cate_high > mean_cate_low, (
            f"Expected high_value CATE ({mean_cate_high:.4f}) > "
            f"low_value CATE ({mean_cate_low:.4f})"
        )


class TestHTESupportsGuard:
    """estimate_cates raises ValueError for metrics where supports_hte=False."""

    def test_aov_metric_raises(self) -> None:
        """average_order_value metric raises ValueError from supports_hte guard."""
        rng = np.random.default_rng(42)
        n = 200
        converted = rng.binomial(1, 0.5, size=n)
        revenue = np.where(converted, rng.lognormal(3.0, 0.5, size=n), 0.0)

        visitors_ctrl = pd.DataFrame({
            "visitor_id": [f"c-{i}" for i in range(n)],
            "experiment_id": "aov-test",
            "variant": "control",
            "converted": converted.astype(int),
            "revenue": revenue,
            "orders_count": converted.astype(int),
            "sessions_count": np.ones(n, dtype=int),
        })
        visitors_treat = pd.DataFrame({
            "visitor_id": [f"t-{i}" for i in range(n)],
            "experiment_id": "aov-test",
            "variant": "treatment",
            "converted": converted.astype(int),
            "revenue": revenue,
            "orders_count": converted.astype(int),
            "sessions_count": np.ones(n, dtype=int),
        })

        data = ExperimentData(
            experiment_id="aov-test",
            metric="average_order_value",
            variants=[
                VariantData(name="control", visitors=visitors_ctrl, n_visitors=n, n_conversions=int(converted.sum()), total_revenue=float(revenue.sum())),
                VariantData(name="treatment", visitors=visitors_treat, n_visitors=n, n_conversions=int(converted.sum()), total_revenue=float(revenue.sum())),
            ],
        )

        with pytest.raises(ValueError, match="does not support HTE"):
            estimate_cates(data)
