"""Tests for V2 generator core — assignment and observed outcome sampling stage.

Task 6.1: Assignment sampling tests.
    - Assignment proportions roughly match configured allocation (RECOVERY tolerance).
    - All conversions are 0 or 1 (bool).
    - Revenue is non-negative for all rows.
    - Revenue = 0 when converted = False (hurdle invariant).

RED-phase tests.  ``assign_and_observe`` does not yet exist.
These MUST fail with ImportError or AttributeError — not test logic errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytyche.generators.core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    TruthResult,
    assign_and_observe,  # type: ignore[attr-defined]
    compute_potential_outcomes,
    sample_features,
)
from tests.conftest import RECOVERY

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_features(n: int = 1000) -> pd.DataFrame:
    """Return a deterministic feature DataFrame for assignment tests."""
    config = CopulaConfig(
        features=(FeatureSpec(name="x", kind="continuous"),),
        correlation=np.eye(1),
    )
    rng = np.random.default_rng(0)
    return sample_features(config, rng, n=n)


def _make_binary_metric_mode(p0: float = 0.2, p1: float = 0.3) -> MetricMode:
    """Return a simple binary (conversion_rate) MetricMode."""
    return MetricMode(
        metric_id="conversion_rate",
        p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p0)),
        p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p1)),
    )


def _make_hurdle_metric_mode(
    p0: float = 0.2,
    p1: float = 0.3,
    m0: float = 50.0,
    m1: float = 60.0,
    sigma: float = 0.5,
) -> MetricMode:
    """Return a simple hurdle (revenue_per_visitor) MetricMode."""
    return MetricMode(
        metric_id="revenue_per_visitor",
        p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p0)),
        p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p1)),
        m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), m0)),
        m1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), m1)),
        sigma0_surface=SurfaceConfig(fn=lambda X, s=sigma: np.full(len(X), s)),
        sigma1_surface=SurfaceConfig(fn=lambda X, s=sigma: np.full(len(X), s)),
    )


# ---------------------------------------------------------------------------
# Task 6.1 — Assignment proportion tests
# ---------------------------------------------------------------------------


class TestAssignmentProportions:
    """Assignment to treatment/control matches configured treatment_allocation."""

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=2000)

    @pytest.fixture(scope="class")
    def binary_truth(self, features: pd.DataFrame) -> TruthResult:
        return compute_potential_outcomes(features, _make_binary_metric_mode())

    def test_balanced_allocation_splits_visitors_roughly_half_half(
        self, features: pd.DataFrame, binary_truth: TruthResult
    ) -> None:
        """Default 50/50 allocation produces roughly equal arm sizes."""
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(42)
        control, treatment = assign_and_observe(
            features, binary_truth, assignment, "conversion_rate", rng
        )
        n_total = len(features)
        n_treat = treatment.n_visitors
        realized_allocation = n_treat / n_total
        assert abs(realized_allocation - 0.5) < RECOVERY, (
            f"Expected treatment allocation near 0.5 (within {RECOVERY}), "
            f"got {realized_allocation:.3f}"
        )

    def test_skewed_allocation_matches_configured_fraction(
        self, features: pd.DataFrame, binary_truth: TruthResult
    ) -> None:
        """30% treatment allocation produces roughly 30% treatment arm size."""
        assignment = AssignmentConfig(treatment_allocation=0.3)
        rng = np.random.default_rng(7)
        control, treatment = assign_and_observe(
            features, binary_truth, assignment, "conversion_rate", rng
        )
        n_total = len(features)
        n_treat = treatment.n_visitors
        realized_allocation = n_treat / n_total
        assert abs(realized_allocation - 0.3) < RECOVERY, (
            f"Expected treatment allocation near 0.3 (within {RECOVERY}), "
            f"got {realized_allocation:.3f}"
        )

    def test_control_and_treatment_visitor_counts_sum_to_total(
        self, features: pd.DataFrame, binary_truth: TruthResult
    ) -> None:
        """Control + treatment visitor counts equal total input visitors."""
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(99)
        control, treatment = assign_and_observe(
            features, binary_truth, assignment, "conversion_rate", rng
        )
        assert control.n_visitors + treatment.n_visitors == len(features)


# ---------------------------------------------------------------------------
# Task 6.1 — Conversion column invariants
# ---------------------------------------------------------------------------


class TestConversionInvariants:
    """Observed conversions are boolean with valid range."""

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=500)

    @pytest.fixture(scope="class")
    def control_and_treatment_binary(
        self, features: pd.DataFrame
    ) -> tuple[object, object]:
        metric_mode = _make_binary_metric_mode(p0=0.2, p1=0.4)
        truth = compute_potential_outcomes(features, metric_mode)
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(42)
        return assign_and_observe(
            features, truth, assignment, "conversion_rate", rng
        )

    def test_control_converted_column_is_bool(
        self, control_and_treatment_binary: tuple
    ) -> None:
        control, _ = control_and_treatment_binary
        assert control.visitors["converted"].dtype == np.dtype("bool"), (
            f"Expected bool dtype for 'converted', got {control.visitors['converted'].dtype}"
        )

    def test_treatment_converted_column_is_bool(
        self, control_and_treatment_binary: tuple
    ) -> None:
        _, treatment = control_and_treatment_binary
        assert treatment.visitors["converted"].dtype == np.dtype("bool"), (
            f"Expected bool dtype for 'converted', got {treatment.visitors['converted'].dtype}"
        )

    def test_control_converted_values_are_only_true_or_false(
        self, control_and_treatment_binary: tuple
    ) -> None:
        control, _ = control_and_treatment_binary
        unique_vals = set(control.visitors["converted"].unique())
        assert unique_vals <= {True, False}, (
            f"Converted column should only contain True/False, got {unique_vals}"
        )

    def test_treatment_converted_values_are_only_true_or_false(
        self, control_and_treatment_binary: tuple
    ) -> None:
        _, treatment = control_and_treatment_binary
        unique_vals = set(treatment.visitors["converted"].unique())
        assert unique_vals <= {True, False}, (
            f"Converted column should only contain True/False, got {unique_vals}"
        )


# ---------------------------------------------------------------------------
# Task 6.1 — Revenue non-negativity
# ---------------------------------------------------------------------------


class TestRevenueNonNegativity:
    """Revenue is non-negative for all observed rows."""

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=500)

    @pytest.fixture(scope="class")
    def control_and_treatment_hurdle(
        self, features: pd.DataFrame
    ) -> tuple[object, object]:
        metric_mode = _make_hurdle_metric_mode(p0=0.3, p1=0.4, m0=40.0, m1=55.0)
        truth = compute_potential_outcomes(features, metric_mode)
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(42)
        return assign_and_observe(
            features, truth, assignment, "revenue_per_visitor", rng
        )

    def test_control_revenue_is_non_negative(
        self, control_and_treatment_hurdle: tuple
    ) -> None:
        control, _ = control_and_treatment_hurdle
        assert (control.visitors["revenue"] >= 0).all(), (
            "Control revenue should be non-negative for all rows"
        )

    def test_treatment_revenue_is_non_negative(
        self, control_and_treatment_hurdle: tuple
    ) -> None:
        _, treatment = control_and_treatment_hurdle
        assert (treatment.visitors["revenue"] >= 0).all(), (
            "Treatment revenue should be non-negative for all rows"
        )


# ---------------------------------------------------------------------------
# Task 6.1 — Hurdle invariant: revenue = 0 when converted = False
# ---------------------------------------------------------------------------


class TestHurdleInvariant:
    """Non-converting visitors have zero revenue (the hurdle invariant)."""

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=1000)

    @pytest.fixture(scope="class")
    def control_and_treatment_hurdle(
        self, features: pd.DataFrame
    ) -> tuple[object, object]:
        metric_mode = _make_hurdle_metric_mode(p0=0.25, p1=0.35, m0=30.0, m1=45.0)
        truth = compute_potential_outcomes(features, metric_mode)
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(42)
        return assign_and_observe(
            features, truth, assignment, "revenue_per_visitor", rng
        )

    def test_control_non_converters_have_zero_revenue(
        self, control_and_treatment_hurdle: tuple
    ) -> None:
        """Control: every visitor with converted=False has revenue=0."""
        control, _ = control_and_treatment_hurdle
        df = control.visitors
        non_converters = df[~df["converted"]]
        assert (non_converters["revenue"] == 0.0).all(), (
            "All control non-converters must have revenue=0 (hurdle invariant)"
        )

    def test_treatment_non_converters_have_zero_revenue(
        self, control_and_treatment_hurdle: tuple
    ) -> None:
        """Treatment: every visitor with converted=False has revenue=0."""
        _, treatment = control_and_treatment_hurdle
        df = treatment.visitors
        non_converters = df[~df["converted"]]
        assert (non_converters["revenue"] == 0.0).all(), (
            "All treatment non-converters must have revenue=0 (hurdle invariant)"
        )

    def test_binary_metric_revenue_is_zero_everywhere(self) -> None:
        """Binary metric (conversion_rate) should produce zero revenue throughout."""
        features = _make_features(n=200)
        metric_mode = _make_binary_metric_mode(p0=0.2, p1=0.3)
        truth = compute_potential_outcomes(features, metric_mode)
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(0)
        control, treatment = assign_and_observe(
            features, truth, assignment, "conversion_rate", rng
        )
        assert (control.visitors["revenue"] == 0.0).all(), (
            "Binary metric control revenue should be all zeros"
        )
        assert (treatment.visitors["revenue"] == 0.0).all(), (
            "Binary metric treatment revenue should be all zeros"
        )


# ---------------------------------------------------------------------------
# Stochastic severity tests
# ---------------------------------------------------------------------------


class TestStochasticSeverity:
    """Converter revenue is sampled from LogNormal, not deterministic."""

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=2000)

    @pytest.fixture(scope="class")
    def hurdle_arms(self, features: pd.DataFrame) -> tuple[object, object]:
        metric_mode = _make_hurdle_metric_mode(p0=0.5, p1=0.5, m0=50.0, m1=50.0, sigma=0.5)
        truth = compute_potential_outcomes(features, metric_mode)
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(42)
        return assign_and_observe(features, truth, assignment, "revenue_per_visitor", rng)

    def test_revenue_is_stochastic(self, hurdle_arms: tuple) -> None:
        """Converter revenue should NOT all be identical (would indicate deterministic bug)."""
        control, _ = hurdle_arms
        df = control.visitors
        converters = df[df["converted"]]
        if len(converters) > 1:
            revenues = converters["revenue"].values
            assert np.std(revenues) > 0, (
                "Converter revenue has zero variance — still deterministic?"
            )

    def test_mean_revenue_near_expected(self, hurdle_arms: tuple) -> None:
        """Mean converter revenue should be near m (within RECOVERY tolerance)."""
        control, _ = hurdle_arms
        df = control.visitors
        converters = df[df["converted"]]
        if len(converters) > 10:
            mean_rev = converters["revenue"].mean()
            # m0 = 50.0, so expected mean for converters is ~50
            assert abs(mean_rev - 50.0) / 50.0 < RECOVERY, (
                f"Mean converter revenue {mean_rev:.2f} too far from expected 50.0"
            )

    def test_revenue_always_positive(self, hurdle_arms: tuple) -> None:
        """LogNormal always produces positive values."""
        control, treatment = hurdle_arms
        for arm in [control, treatment]:
            converters = arm.visitors[arm.visitors["converted"]]
            if len(converters) > 0:
                assert (converters["revenue"] > 0).all(), (
                    "LogNormal-sampled revenue must be positive"
                )

    def test_non_converter_zero(self, hurdle_arms: tuple) -> None:
        """Non-converters still have zero revenue (hurdle invariant)."""
        control, treatment = hurdle_arms
        for arm in [control, treatment]:
            non_converters = arm.visitors[~arm.visitors["converted"]]
            assert (non_converters["revenue"] == 0.0).all()


class TestSeveritySigmaEffect:
    """Sigma controls revenue variance without affecting truth."""

    def test_planted_effect_stable_across_sigma_levels(self) -> None:
        """Truth CATE is identical regardless of sigma (truth uses expectations only)."""
        from tests.conftest import EXACT
        features = _make_features(n=500)
        mode_low = _make_hurdle_metric_mode(p0=0.3, p1=0.4, m0=50.0, m1=55.0, sigma=0.3)
        mode_high = _make_hurdle_metric_mode(p0=0.3, p1=0.4, m0=50.0, m1=55.0, sigma=2.0)
        truth_low = compute_potential_outcomes(features, mode_low)
        truth_high = compute_potential_outcomes(features, mode_high)
        assert abs(truth_low.effect - truth_high.effect) < EXACT, (
            f"Truth effect differs across sigma: {truth_low.effect} vs {truth_high.effect}"
        )
        np.testing.assert_allclose(
            truth_low.cate_per_visitor.values,
            truth_high.cate_per_visitor.values,
            atol=EXACT,
        )

    def test_converter_revenue_variance_increases_with_sigma(self) -> None:
        """Higher sigma -> more spread in converter revenue."""
        features = _make_features(n=5000)

        mode_low = _make_hurdle_metric_mode(p0=0.5, p1=0.5, m0=50.0, m1=50.0, sigma=0.3)
        truth_low = compute_potential_outcomes(features, mode_low)
        rng_low = np.random.default_rng(42)
        ctrl_low, _ = assign_and_observe(
            features, truth_low, AssignmentConfig(treatment_allocation=0.5),
            "revenue_per_visitor", rng_low,
        )

        mode_high = _make_hurdle_metric_mode(p0=0.5, p1=0.5, m0=50.0, m1=50.0, sigma=1.5)
        truth_high = compute_potential_outcomes(features, mode_high)
        rng_high = np.random.default_rng(42)
        ctrl_high, _ = assign_and_observe(
            features, truth_high, AssignmentConfig(treatment_allocation=0.5),
            "revenue_per_visitor", rng_high,
        )

        converters_low = ctrl_low.visitors[ctrl_low.visitors["converted"]]["revenue"].values
        converters_high = ctrl_high.visitors[ctrl_high.visitors["converted"]]["revenue"].values

        assert np.var(converters_high) > np.var(converters_low), (
            f"High-sigma variance {np.var(converters_high):.2f} should exceed "
            f"low-sigma variance {np.var(converters_low):.2f}"
        )


# --- Phase 9.2: AssignmentConfig K-categorical ---


class TestAssignmentConfigKCategorical:
    """Phase 9.2 — AssignmentConfig K-categorical treatment_probabilities field and n_treatments property."""

    def test_assignment_config_k2_default_preserved(self) -> None:
        """Default AssignmentConfig: treatment_allocation==0.5, treatment_probabilities is None, n_treatments==2."""
        cfg = AssignmentConfig()
        assert cfg.treatment_allocation == 0.5
        assert cfg.treatment_probabilities is None
        assert cfg.n_treatments == 2

    def test_assignment_config_k2_validation_preserved(self) -> None:
        """Boundary values 0.0 and 1.0 for treatment_allocation still raise ValueError."""
        with pytest.raises(ValueError, match="allocation"):
            AssignmentConfig(treatment_allocation=0.0)
        with pytest.raises(ValueError, match="allocation"):
            AssignmentConfig(treatment_allocation=1.0)

    def test_assignment_config_k3_uniform(self) -> None:
        """K=3 uniform treatment_probabilities constructs successfully and n_treatments==3."""
        cfg = AssignmentConfig(treatment_probabilities=(1 / 3, 1 / 3, 1 / 3))
        assert cfg.n_treatments == 3

    def test_assignment_config_k10_uniform(self) -> None:
        """K=10 uniform treatment_probabilities constructs successfully and n_treatments==10."""
        cfg = AssignmentConfig(treatment_probabilities=tuple([0.1] * 10))
        assert cfg.n_treatments == 10

    def test_assignment_config_treatment_probabilities_must_sum_to_one(self) -> None:
        """treatment_probabilities that sums to 0.9 (not 1.0 within 1e-9) raises ValueError."""
        with pytest.raises(ValueError):
            AssignmentConfig(treatment_probabilities=(0.5, 0.4))

    def test_assignment_config_treatment_probabilities_entries_in_unit_interval(self) -> None:
        """treatment_probabilities with a zero entry raises ValueError (entries must be in (0, 1))."""
        with pytest.raises(ValueError):
            AssignmentConfig(treatment_probabilities=(0.0, 0.5, 0.5))
