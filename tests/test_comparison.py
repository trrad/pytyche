"""
Tests for pytyche.comparison — posterior sample comparison functions.

TDD: Tests written before production code.

Ground truth principles:
    - Identical arrays: expected_loss both 0, probability_positive = 0.5
    - A always greater than B: loss asymmetric (loss_b > loss_a)
    - CI width varies with ci_level
"""

from __future__ import annotations

import numpy as np
import pytest

from pytyche.comparison import (
    ComparisonResult,
    compare_variants,
    expected_loss,
    lift_ci,
    lift_dollar_ci,
    probability_better,
    probability_harmful,
    probability_positive,
)

# Shared RNG seed for reproducibility
RNG_SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_identical_samples(n: int = 10_000, seed: int = RNG_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Return two arrays drawn from the same distribution."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0.05, 0.01, size=n)
    b = a.copy()
    return a, b


def make_a_always_greater(n: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    """Return arrays where every element of A is strictly greater than every element of B."""
    a = np.full(n, 0.10)
    b = np.full(n, 0.05)
    return a, b


# ---------------------------------------------------------------------------
# expected_loss
# ---------------------------------------------------------------------------


class TestExpectedLoss:
    def test_identical_arrays_give_zero_loss(self) -> None:
        a, b = make_identical_samples()
        loss_a, loss_b, _, _ = expected_loss(a, b)
        assert loss_a == pytest.approx(0.0, abs=1e-10)
        assert loss_b == pytest.approx(0.0, abs=1e-10)

    def test_a_always_greater_loss_is_asymmetric(self) -> None:
        """When A > B always, choosing B (control) incurs all the loss."""
        a, b = make_a_always_greater()
        loss_a, loss_b, _, _ = expected_loss(a, b)
        # loss_a = E[max(b - a, 0)] = 0 because b < a always
        assert loss_a == pytest.approx(0.0, abs=1e-10)
        # loss_b = E[max(a - b, 0)] = 0.05 (the constant difference)
        assert loss_b == pytest.approx(0.05, abs=1e-10)

    def test_loss_values_are_non_negative(self) -> None:
        rng = np.random.default_rng(0)
        a = rng.normal(0.10, 0.02, size=5000)
        b = rng.normal(0.08, 0.02, size=5000)
        loss_a, loss_b, _, _ = expected_loss(a, b)
        assert loss_a >= 0.0
        assert loss_b >= 0.0

    def test_returns_tuple_of_two_floats(self) -> None:
        a, b = make_identical_samples(n=100)
        result = expected_loss(a, b)
        assert isinstance(result, tuple)
        assert len(result) == 4
        assert isinstance(result[0], float)
        assert isinstance(result[1], float)

    def test_returns_loss_sample_arrays(self) -> None:
        a, b = make_identical_samples(n=1000)
        loss_a, loss_b, loss_samples_a, loss_samples_b = expected_loss(a, b)
        assert isinstance(loss_samples_a, np.ndarray)
        assert isinstance(loss_samples_b, np.ndarray)

    def test_loss_samples_same_length_as_input(self) -> None:
        n = 500
        rng = np.random.default_rng(10)
        a = rng.normal(0.10, 0.02, size=n)
        b = rng.normal(0.08, 0.02, size=n)
        loss_a, loss_b, loss_samples_a, loss_samples_b = expected_loss(a, b)
        assert len(loss_samples_a) == n
        assert len(loss_samples_b) == n

    def test_mean_of_loss_samples_a_equals_scalar(self) -> None:
        a, b = make_identical_samples(n=1000)
        loss_a, loss_b, loss_samples_a, loss_samples_b = expected_loss(a, b)
        assert abs(float(np.mean(loss_samples_a)) - loss_a) < 1e-10

    def test_mean_of_loss_samples_b_equals_scalar(self) -> None:
        a, b = make_identical_samples(n=1000)
        loss_a, loss_b, loss_samples_a, loss_samples_b = expected_loss(a, b)
        assert abs(float(np.mean(loss_samples_b)) - loss_b) < 1e-10


# ---------------------------------------------------------------------------
# probability_positive
# ---------------------------------------------------------------------------


class TestProbabilityPositive:
    def test_identical_arrays_give_point_five(self) -> None:
        """P(a > b) for a == b is 0.5 (no ties expected with continuous dist)."""
        rng = np.random.default_rng(RNG_SEED)
        # Use distinct but same-distribution samples so there are no exact ties
        a = rng.normal(0.05, 0.01, size=10_000)
        b = rng.normal(0.05, 0.01, size=10_000)
        p = probability_positive(a, b)
        assert p == pytest.approx(0.5, abs=0.02)

    def test_a_always_greater_gives_one(self) -> None:
        a, b = make_a_always_greater()
        p = probability_positive(a, b)
        assert p == pytest.approx(1.0, abs=1e-10)

    def test_b_always_greater_gives_zero(self) -> None:
        a = np.full(1000, 0.05)
        b = np.full(1000, 0.10)
        p = probability_positive(a, b)
        assert p == pytest.approx(0.0, abs=1e-10)

    def test_result_in_zero_one_range(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.normal(0.10, 0.03, size=2000)
        b = rng.normal(0.08, 0.03, size=2000)
        p = probability_positive(a, b)
        assert 0.0 <= p <= 1.0


# ---------------------------------------------------------------------------
# probability_better
# ---------------------------------------------------------------------------


class TestProbabilityBetter:
    def test_a_always_much_greater_gives_one(self) -> None:
        """When A is far above B, all samples exceed any reasonable threshold."""
        a = np.full(1000, 0.20)
        b = np.full(1000, 0.10)
        # (a - b) / |b| = 1.0 >> 0.02
        p = probability_better(a, b, threshold=0.02)
        assert p == pytest.approx(1.0, abs=1e-10)

    def test_identical_arrays_give_zero(self) -> None:
        a = np.full(1000, 0.10)
        b = np.full(1000, 0.10)
        p = probability_better(a, b, threshold=0.02)
        assert p == pytest.approx(0.0, abs=1e-10)

    def test_result_in_zero_one_range(self) -> None:
        rng = np.random.default_rng(2)
        a = rng.normal(0.10, 0.03, size=2000)
        b = rng.normal(0.08, 0.03, size=2000)
        p = probability_better(a, b, threshold=0.02)
        assert 0.0 <= p <= 1.0

    def test_larger_threshold_reduces_probability(self) -> None:
        rng = np.random.default_rng(3)
        a = rng.normal(0.11, 0.02, size=5000)
        b = rng.normal(0.10, 0.02, size=5000)
        p_small = probability_better(a, b, threshold=0.01)
        p_large = probability_better(a, b, threshold=0.20)
        assert p_small >= p_large

    def test_harmful_treatment_gives_near_zero(self) -> None:
        """When A is worse than B, probability_better should be ~0."""
        a = np.full(1000, 0.05)
        b = np.full(1000, 0.10)
        # (a - b) / |b| = -0.5 < 0.02
        p = probability_better(a, b, threshold=0.02)
        assert p == pytest.approx(0.0, abs=1e-10)


# ---------------------------------------------------------------------------
# probability_harmful
# ---------------------------------------------------------------------------


class TestProbabilityHarmful:
    def test_harmful_treatment_gives_one(self) -> None:
        """When A is far below B, all samples show harm."""
        a = np.full(1000, 0.05)
        b = np.full(1000, 0.10)
        # (a - b) / |b| = -0.5 < -0.02
        p = probability_harmful(a, b, threshold=0.02)
        assert p == pytest.approx(1.0, abs=1e-10)

    def test_beneficial_treatment_gives_zero(self) -> None:
        """When A is better than B, probability_harmful should be 0."""
        a = np.full(1000, 0.20)
        b = np.full(1000, 0.10)
        p = probability_harmful(a, b, threshold=0.02)
        assert p == pytest.approx(0.0, abs=1e-10)

    def test_identical_arrays_give_zero(self) -> None:
        a = np.full(1000, 0.10)
        b = np.full(1000, 0.10)
        p = probability_harmful(a, b, threshold=0.02)
        assert p == pytest.approx(0.0, abs=1e-10)

    def test_result_in_zero_one_range(self) -> None:
        rng = np.random.default_rng(2)
        a = rng.normal(0.08, 0.03, size=2000)
        b = rng.normal(0.10, 0.03, size=2000)
        p = probability_harmful(a, b, threshold=0.02)
        assert 0.0 <= p <= 1.0


# ---------------------------------------------------------------------------
# lift_ci
# ---------------------------------------------------------------------------


class TestLiftCI:
    def test_a_always_greater_mean_positive(self) -> None:
        a, b = make_a_always_greater()
        mean, low, high = lift_ci(a, b)
        assert mean > 0.0

    def test_returns_tuple_of_three_floats(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = lift_ci(a, b)
        assert isinstance(result, tuple)
        assert len(result) == 3
        for v in result:
            assert isinstance(v, float)

    def test_low_less_than_mean_less_than_high(self) -> None:
        rng = np.random.default_rng(4)
        a = rng.normal(0.12, 0.03, size=5000)
        b = rng.normal(0.10, 0.03, size=5000)
        mean, low, high = lift_ci(a, b)
        assert low < mean < high

    def test_ci_width_increases_with_level(self) -> None:
        """80% CI should be narrower than 95% CI."""
        rng = np.random.default_rng(5)
        a = rng.normal(0.12, 0.03, size=10_000)
        b = rng.normal(0.10, 0.03, size=10_000)
        _, low_80, high_80 = lift_ci(a, b, ci_level=0.80)
        _, low_95, high_95 = lift_ci(a, b, ci_level=0.95)
        width_80 = high_80 - low_80
        width_95 = high_95 - low_95
        assert width_80 < width_95

    def test_identical_arrays_mean_near_zero(self) -> None:
        a, b = make_identical_samples()
        mean, _, _ = lift_ci(a, b)
        assert mean == pytest.approx(0.0, abs=0.001)


# ---------------------------------------------------------------------------
# lift_dollar_ci
# ---------------------------------------------------------------------------


class TestLiftDollarCI:
    def test_returns_tuple_of_three_floats(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = lift_dollar_ci(a, b)
        assert isinstance(result, tuple)
        assert len(result) == 3
        for v in result:
            assert isinstance(v, float)

    def test_absolute_lift_when_a_greater(self) -> None:
        """Absolute lift should reflect the actual difference."""
        a = np.full(1000, 0.10)
        b = np.full(1000, 0.05)
        mean, _, _ = lift_dollar_ci(a, b)
        assert mean == pytest.approx(0.05, abs=1e-10)

    def test_ci_width_increases_with_level(self) -> None:
        rng = np.random.default_rng(6)
        a = rng.normal(0.12, 0.03, size=10_000)
        b = rng.normal(0.10, 0.03, size=10_000)
        _, low_80, high_80 = lift_dollar_ci(a, b, ci_level=0.80)
        _, low_95, high_95 = lift_dollar_ci(a, b, ci_level=0.95)
        assert (high_80 - low_80) < (high_95 - low_95)


# ---------------------------------------------------------------------------
# compare_variants
# ---------------------------------------------------------------------------


class TestCompareVariants:
    def test_returns_comparison_result_instance(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.normal(0.11, 0.02, size=5000)
        b = rng.normal(0.10, 0.02, size=5000)
        result = compare_variants(a, b, "treatment", "control", "compare_to_control")
        assert isinstance(result, ComparisonResult)

    def test_variant_names_stored(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "variant_a", "variant_b", "compare_to_control")
        assert result.variant_a == "variant_a"
        assert result.variant_b == "variant_b"

    def test_method_stored(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "best_of_rest")
        assert result.method == "best_of_rest"

    def test_probability_positive_plausible(self) -> None:
        rng = np.random.default_rng(8)
        a = rng.normal(0.12, 0.02, size=5000)
        b = rng.normal(0.10, 0.02, size=5000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert 0.5 < result.probability_positive <= 1.0

    def test_ci_level_stored(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control", ci_level=0.95)
        assert result.lift_ci_level == 0.95

    def test_lift_dollar_samples_are_ndarray(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert isinstance(result.lift_dollar_samples, np.ndarray)

    def test_lift_pct_samples_scale(self) -> None:
        """lift_pct_samples should be expressed as percentage — verify same shape as lift_dollar_samples."""
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        # lift_pct = (a - b) / b * 100 — verify same shape as lift_dollar_samples
        assert result.lift_pct_samples.shape == result.lift_dollar_samples.shape

    def test_lift_dollar_samples_shape(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert isinstance(result.lift_dollar_samples, np.ndarray)
        assert len(result.lift_dollar_samples) == 1000

    def test_identical_arrays_loss_near_zero(self) -> None:
        a, b = make_identical_samples(n=10_000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert result.expected_loss_a == pytest.approx(0.0, abs=1e-10)
        assert result.expected_loss_b == pytest.approx(0.0, abs=1e-10)

    def test_expected_loss_samples_a_is_ndarray(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert isinstance(result.expected_loss_samples_a, np.ndarray)

    def test_expected_loss_samples_b_is_ndarray(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert isinstance(result.expected_loss_samples_b, np.ndarray)

    def test_expected_loss_samples_a_mean_equals_scalar(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert abs(float(np.mean(result.expected_loss_samples_a)) - result.expected_loss_a) < 1e-10

    def test_expected_loss_samples_b_mean_equals_scalar(self) -> None:
        a, b = make_identical_samples(n=1000)
        result = compare_variants(a, b, "a", "b", "compare_to_control")
        assert abs(float(np.mean(result.expected_loss_samples_b)) - result.expected_loss_b) < 1e-10
