"""Tests for v2 comparison and monitoring.

Pure unit logic — hand-crafted numpy arrays, no MCMC.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import EXACT

from pytyche.v2.comparison import (
    MonitoringThresholds,
    compare_variants_v2,
    monitoring_recommendation_v2,
)
from pytyche.v2.contracts import (
    ComparisonResult,
    Decision,
    DecompositionSamples,
    MonitoringRecommendation,
)


# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------

# Known treatment > control: baseline ~0.10, comparison ~0.13
_BASELINE = np.array([0.09, 0.10, 0.10, 0.11, 0.10, 0.09, 0.11, 0.10, 0.10, 0.10])
_COMPARISON = np.array([0.12, 0.13, 0.14, 0.13, 0.12, 0.13, 0.14, 0.13, 0.12, 0.14])


class TestCompareVariantsV2:
    def test_returns_comparison_result(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert isinstance(result, ComparisonResult)

    def test_role_based_naming(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert result.baseline == "control"
        assert result.comparison == "treatment"

    def test_method_is_compare_to_control(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert result.method == "compare_to_control"

    def test_probability_positive_plausible(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert 0.5 < result.probability_positive <= 1.0

    def test_lift_samples_is_1d_finite(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert isinstance(result.lift_samples, np.ndarray)
        assert result.lift_samples.ndim == 1
        assert np.all(np.isfinite(result.lift_samples))

    def test_lift_unit_propagated(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "dollar"
        )
        assert result.lift_unit == "dollar"

    def test_lift_ci_is_tuple(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert isinstance(result.lift_ci, tuple)
        assert len(result.lift_ci) == 2
        low, high = result.lift_ci
        assert isinstance(low, float)
        assert isinstance(high, float)
        assert low <= high

    def test_expected_loss_naming(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        # Baseline loss: cost of choosing baseline when comparison better
        assert result.expected_loss_baseline >= 0.0
        # Comparison loss: cost of choosing comparison when baseline better
        assert result.expected_loss_comparison >= 0.0

    def test_identical_arrays_loss_near_zero(self) -> None:
        same = np.array([0.10, 0.10, 0.10, 0.10, 0.10])
        result = compare_variants_v2(same, same, "a", "b", "pct")
        assert abs(result.expected_loss_baseline) < EXACT
        assert abs(result.expected_loss_comparison) < EXACT

    def test_decomposition_none_when_not_provided(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert result.decomposition is None

    def test_decomposition_populated_when_passed(self) -> None:
        decomp = DecompositionSamples(
            frequency_lift_samples=np.array([0.1, 0.2, 0.3]),
            severity_lift_samples=np.array([0.05, 0.06, 0.07]),
        )
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "dollar",
            decomposition=decomp,
        )
        assert result.decomposition is decomp

    def test_frozen(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        with pytest.raises(AttributeError):
            result.baseline = "other"  # type: ignore[misc]

    def test_near_zero_baseline_probabilities_finite(self) -> None:
        near_zero = np.array([1e-15, 0.0, 1e-20, 0.0, 1e-12])
        comparison = np.array([0.01, 0.02, 0.01, 0.03, 0.02])
        result = compare_variants_v2(
            near_zero, comparison, "control", "treatment", "pct"
        )
        assert 0.0 <= result.probability_positive <= 1.0
        assert 0.0 <= result.probability_better <= 1.0
        assert 0.0 <= result.probability_harmful <= 1.0
        assert np.all(np.isfinite(result.lift_samples))

    def test_all_probabilities_in_valid_range(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        assert 0.0 <= result.probability_positive <= 1.0
        assert 0.0 <= result.probability_better <= 1.0
        assert 0.0 <= result.probability_harmful <= 1.0

    def test_dollar_lift_is_absolute(self) -> None:
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "dollar"
        )
        # Dollar lift = comparison - baseline, should be around +0.03
        assert np.mean(result.lift_samples) > 0.0

    def test_pct_lift_is_absolute(self) -> None:
        """lift_samples is always absolute (T - C), even when lift_unit='pct'.

        Before the fix, lift_unit='pct' stored (T-C)/|C| which inflated
        values relative to truth.effect (absolute).  Now both lift_units
        produce identical lift_samples.
        """
        result_pct = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        result_dollar = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "dollar"
        )
        # Both must produce identical lift_samples (T - C)
        np.testing.assert_array_equal(result_pct.lift_samples, result_dollar.lift_samples)

    def test_pct_lift_scale_matches_absolute_difference(self) -> None:
        """lift_samples for binary metrics should be ~0.03, not ~0.30."""
        result = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        mean_lift = float(np.mean(result.lift_samples))
        # Absolute difference is ~0.03 (0.13 - 0.10)
        # Old percentage lift would be ~0.30 ((0.13-0.10)/0.10)
        assert 0.01 < mean_lift < 0.06  # absolute scale
        assert mean_lift < 0.10  # definitely not percentage scale


class TestMonitoringRecommendationV2:
    def test_returns_monitoring_recommendation(self) -> None:
        comp = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        rec = monitoring_recommendation_v2(comp)
        assert isinstance(rec, MonitoringRecommendation)

    def test_decision_is_enum(self) -> None:
        comp = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        rec = monitoring_recommendation_v2(comp)
        assert isinstance(rec.decision, Decision)

    def test_ship_when_all_conditions_met(self) -> None:
        # Craft a comparison where treatment is overwhelmingly better
        baseline = np.full(1000, 0.10)
        comparison = np.full(1000, 0.15)
        comp = compare_variants_v2(
            baseline, comparison, "control", "treatment", "pct",
            min_practical_effect=0.02,
        )
        # Use lenient thresholds that the clear winner should pass
        thresholds = MonitoringThresholds(
            expected_loss_tolerance=0.10,
            p_positive_threshold=0.50,
            p_better_threshold=0.50,
        )
        rec = monitoring_recommendation_v2(comp, thresholds)
        assert rec.decision is Decision.SHIP

    def test_stop_harm(self) -> None:
        # Treatment much worse than baseline
        baseline = np.full(1000, 0.15)
        comparison = np.full(1000, 0.05)
        comp = compare_variants_v2(
            baseline, comparison, "control", "treatment", "pct",
            min_practical_effect=0.02,
        )
        rec = monitoring_recommendation_v2(comp)
        assert rec.decision is Decision.STOP

    def test_stop_futility(self) -> None:
        # Nearly identical — p_better should be very low
        rng = np.random.default_rng(42)
        baseline = rng.normal(0.10, 0.001, size=1000)
        comparison = rng.normal(0.10, 0.001, size=1000)
        comp = compare_variants_v2(
            baseline, comparison, "control", "treatment", "pct",
            min_practical_effect=0.10,  # very high bar
        )
        rec = monitoring_recommendation_v2(comp)
        assert rec.decision is Decision.STOP

    def test_continue_when_ambiguous(self) -> None:
        # Moderate advantage — not enough for ship, not enough for harm/futility
        rng = np.random.default_rng(42)
        baseline = rng.normal(0.10, 0.02, size=1000)
        comparison = rng.normal(0.11, 0.02, size=1000)
        comp = compare_variants_v2(
            baseline, comparison, "control", "treatment", "pct",
            min_practical_effect=0.02,
        )
        rec = monitoring_recommendation_v2(comp)
        assert rec.decision is Decision.CONTINUE

    def test_ship_priority_over_harm(self) -> None:
        # Edge case: thresholds overlap so both SHIP and harm could trigger.
        # SHIP is checked first and should win.
        baseline = np.full(1000, 0.10)
        comparison = np.full(1000, 0.15)
        comp = compare_variants_v2(
            baseline, comparison, "control", "treatment", "pct",
            min_practical_effect=0.02,
        )
        # Very lenient ship thresholds + very lenient harm threshold
        thresholds = MonitoringThresholds(
            expected_loss_tolerance=0.10,
            p_positive_threshold=0.50,
            p_better_threshold=0.50,
            harm_threshold=0.01,  # extremely low — would fire on anything
        )
        rec = monitoring_recommendation_v2(comp, thresholds)
        assert rec.decision is Decision.SHIP

    def test_custom_thresholds_used_and_stored(self) -> None:
        comp = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        custom = MonitoringThresholds(
            expected_loss_tolerance=0.005,
            p_positive_threshold=0.99,
            p_better_threshold=0.90,
            futility_threshold=0.10,
            harm_threshold=0.85,
        )
        rec = monitoring_recommendation_v2(comp, custom)
        assert rec.thresholds["expected_loss_tolerance"] == 0.005
        assert rec.thresholds["p_positive_threshold"] == 0.99

    def test_default_thresholds_when_none(self) -> None:
        comp = compare_variants_v2(
            _BASELINE, _COMPARISON, "control", "treatment", "pct"
        )
        rec = monitoring_recommendation_v2(comp)
        assert rec.thresholds["expected_loss_tolerance"] == 0.01
        assert rec.thresholds["p_positive_threshold"] == 0.95


class TestConfigValidation:
    def test_monitoring_thresholds_p_positive_above_one(self) -> None:
        with pytest.raises(ValueError, match="p_positive_threshold"):
            MonitoringThresholds(p_positive_threshold=1.5)

    def test_monitoring_thresholds_p_positive_zero(self) -> None:
        with pytest.raises(ValueError, match="p_positive_threshold"):
            MonitoringThresholds(p_positive_threshold=0.0)

    def test_monitoring_thresholds_negative_loss_tolerance(self) -> None:
        with pytest.raises(ValueError, match="expected_loss_tolerance"):
            MonitoringThresholds(expected_loss_tolerance=-0.01)

    def test_monitoring_thresholds_zero_loss_tolerance(self) -> None:
        with pytest.raises(ValueError, match="expected_loss_tolerance"):
            MonitoringThresholds(expected_loss_tolerance=0.0)

    def test_compare_invalid_lift_unit_raises(self) -> None:
        with pytest.raises(ValueError, match="lift_unit"):
            compare_variants_v2(
                _BASELINE, _COMPARISON, "a", "b", "bogus"
            )

    def test_compare_invalid_ci_level_raises(self) -> None:
        with pytest.raises(ValueError, match="ci_level"):
            compare_variants_v2(
                _BASELINE, _COMPARISON, "a", "b", "pct", ci_level=0.0
            )

    def test_compare_negative_min_practical_effect_raises(self) -> None:
        with pytest.raises(ValueError, match="min_practical_effect"):
            compare_variants_v2(
                _BASELINE, _COMPARISON, "a", "b", "pct",
                min_practical_effect=-0.01,
            )

    def test_compare_2d_samples_raises(self) -> None:
        with pytest.raises(ValueError, match="1-D"):
            compare_variants_v2(
                np.ones((5, 2)), np.ones((5, 2)), "a", "b", "pct"
            )

    def test_compare_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            compare_variants_v2(
                np.ones(5), np.ones(10), "a", "b", "pct"
            )
