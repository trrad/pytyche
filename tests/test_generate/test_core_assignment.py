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

from pytyche.contracts import VariantData
from pytyche.generators.core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    TruthResult,
    V2GeneratorConfig,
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
    ) -> list[VariantData]:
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
    ) -> list[VariantData]:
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
    ) -> list[VariantData]:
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
    def hurdle_arms(self, features: pd.DataFrame) -> list[VariantData]:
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

    def test_assignment_config_treatment_probabilities_min_length(self) -> None:
        """A single-entry treatment_probabilities raises ValueError (need >= 2 levels)."""
        with pytest.raises(ValueError, match=r"at least 2"):
            AssignmentConfig(treatment_probabilities=(1.0,))


# --- Phase 9.7: K-treatment assignment + observation ---


def _make_k3_config_and_truth(
    n: int = 1000,
    seed: int = 42,
) -> tuple[V2GeneratorConfig, TruthResult, pd.DataFrame]:
    """Build a K=3 config+truth via the clustered_realistic template.

    Returns (config, truth_result, features) — does NOT call assign_and_observe.
    ``features`` has cluster_id stripped (latent structure, not observable).
    """
    from pytyche.generators.scenarios import TEMPLATES

    config, _meta = TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor",
        effect_scale=1.0,
        n_visitors=n,
        seed=seed,
        K=3,
    )
    rng = np.random.default_rng(seed)
    features_raw = sample_features(config.feature_sampler, rng, n)
    # Compute truth BEFORE stripping cluster_id (surfaces use it internally).
    truth_result = compute_potential_outcomes(features_raw, config.metric_mode)
    # Strip cluster_id — not visible to the observation step.
    features = features_raw.drop(columns=["cluster_id"], errors="ignore")
    return config, truth_result, features


class TestKTreatmentAssignAndObserve:
    """Phase 9.7 — assign_and_observe generalised to K treatment levels."""

    def test_assign_and_observe_k3_returns_3_variants(self) -> None:
        """K=3 multi-treatment truth → result is a list of length 3."""
        N = 600
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        rng = np.random.default_rng(7)
        result = assign_and_observe(
            features, truth_result, config.assignment, "revenue_per_visitor", rng
        )
        assert isinstance(result, list), (
            f"assign_and_observe should return a list for K=3, got {type(result)}"
        )
        assert len(result) == 3, (
            f"Expected 3 variants for K=3, got {len(result)}"
        )

    def test_assign_and_observe_k3_variant_names(self) -> None:
        """K=3 result has names ['control', 'treatment_1', 'treatment_2']."""
        N = 300
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        rng = np.random.default_rng(11)
        result = assign_and_observe(
            features, truth_result, config.assignment, "revenue_per_visitor", rng
        )
        names = [v.name for v in result]
        assert names == ["control", "treatment_1", "treatment_2"], (
            f"Expected names ['control','treatment_1','treatment_2'], got {names}"
        )

    def test_assign_and_observe_k3_visitor_counts_sum_to_n(self) -> None:
        """K=3: sum of variant.n_visitors across all 3 levels == N."""
        N = 900
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        rng = np.random.default_rng(99)
        result = assign_and_observe(
            features, truth_result, config.assignment, "revenue_per_visitor", rng
        )
        total = sum(v.n_visitors for v in result)
        assert total == N, (
            f"Visitor counts across K=3 variants must sum to N={N}, got {total}"
        )

    def test_assign_and_observe_k2_returns_2_variant_list(self) -> None:
        """K=2 paired truth → result is a list of length 2; unpacks as control, treatment."""
        features = _make_features(n=400)
        metric_mode = _make_hurdle_metric_mode(p0=0.2, p1=0.3, m0=40.0, m1=55.0)
        truth = compute_potential_outcomes(features, metric_mode)
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(0)
        result = assign_and_observe(
            features, truth, assignment, "revenue_per_visitor", rng
        )
        # Must unpack transparently — list with 2 elements behaves like a tuple.
        assert len(result) == 2, (
            f"K=2 result must have 2 elements, got {len(result)}"
        )
        control, treatment = result  # must not raise
        assert control.name == "control"
        assert treatment.name == "treatment"

    def test_assign_and_observe_k3_balanced_uniform(self) -> None:
        """Spec scenario: K=3, N>=10000, default uniform treatment_probabilities
        → each treatment level's fraction v.n_visitors/N in [0.32, 0.35]."""
        N = 12000
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        rng = np.random.default_rng(42)
        result = assign_and_observe(
            features, truth_result, config.assignment, "revenue_per_visitor", rng
        )
        for v in result:
            frac = v.n_visitors / N
            assert 0.32 <= frac <= 0.35, (
                f"Variant '{v.name}' fraction {frac:.4f} outside [0.32, 0.35] "
                f"(expected ~1/3 uniform allocation for K=3)"
            )

    def test_assign_and_observe_k10_returns_10_variants(self) -> None:
        """K=10 multi-treatment truth → list of length 10."""
        from pytyche.generators.scenarios import TEMPLATES

        N = 500
        config, _meta = TEMPLATES["clustered_realistic"](
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=N,
            seed=7,
            K=10,
        )
        rng = np.random.default_rng(7)
        features_raw = sample_features(config.feature_sampler, rng, N)
        truth_result = compute_potential_outcomes(features_raw, config.metric_mode)
        features = features_raw.drop(columns=["cluster_id"], errors="ignore")
        rng2 = np.random.default_rng(13)
        result = assign_and_observe(
            features, truth_result, config.assignment, "revenue_per_visitor", rng2
        )
        assert len(result) == 10, (
            f"Expected 10 variants for K=10, got {len(result)}"
        )

    def test_assign_and_observe_k3_observation_respects_truth(self) -> None:
        """Spec scenario: per treatment level k, the empirical conversion rate
        among arm-k visitors matches the arm's truth within 5σ, and the
        empirical converter revenue matches the conversion-WEIGHTED severity
        mean E[m | convert] = Σ(p·m)/Σp within 5σ.

        Assignment is driven through the external `treatment_assignment` hook
        (deterministic cycling) so arm membership is exact and the empirical
        rate is compared against the REALIZED arm's truth (p_vals[k][Z==k])
        with a pure 5σ tolerance derived from the truth itself. Cross-arm
        conversion deltas in clustered_realistic are small (~0.005-0.015), so
        the tolerance must stay at sampling-noise scale to catch a variant
        observing the wrong arm's surfaces.

        NOTE: converters are NOT a uniform sample of assignees — a visitor
        enters the converter set with probability p_vals[k][i], so the expected
        converter severity is the p-weighted mean Σ(p·m)/Σp, not plain mean(m).
        In clustered_realistic, p and m correlate (corr≈0.38 on some
        treatments), so the plain mean is the wrong ground truth here."""
        N = 30000
        config, truth_result, features = _make_k3_config_and_truth(n=N, seed=0)
        assert truth_result.p_values is not None
        assert truth_result.m_values is not None
        assert truth_result.sigma_values is not None

        # Deterministic cycling assignment via the external hook: exact arm
        # membership, zero assignment-sampling variance.
        Z = np.arange(N) % 3

        rng = np.random.default_rng(1)
        result = assign_and_observe(
            features,
            truth_result,
            config.assignment,
            "revenue_per_visitor",
            rng,
            treatment_assignment=Z,
        )

        for k, v in enumerate(result):
            in_arm = Z == k
            n_k = v.n_visitors
            assert n_k == int(in_arm.sum())

            p_k = truth_result.p_values[k][in_arm]
            m_k = truth_result.m_values[k][in_arm]
            sigma_k = truth_result.sigma_values[k][in_arm]

            # Conversion: sum of independent Bernoulli(p_i) over the realized
            # arm — mean and SE computed exactly from truth, pure 5σ bound.
            p_ref = float(p_k.mean())
            se_conv = float(np.sqrt(np.sum(p_k * (1.0 - p_k))) / n_k)
            empirical_rate = float(v.visitors["converted"].to_numpy().mean())
            assert abs(empirical_rate - p_ref) < 5 * se_conv, (
                f"Level k={k} empirical conversion rate {empirical_rate:.4f} "
                f"deviates from the realized arm's truth mean {p_ref:.4f} by "
                f"more than 5σ (5σ={5 * se_conv:.4f}) — the observation step is "
                "not sampling from this arm's conversion surface."
            )

            # Converter revenue: converters are p-weighted, so
            # E[rev | convert] = Σ(p·m)/Σp; the SE comes from the truth second
            # moment (lognormal severity: E[rev² | convert, i] = m_i²·exp(σ_i²)).
            converters = v.visitors[v.visitors["converted"]]
            n_conv = len(converters)
            assert n_conv >= 50, (
                f"Level k={k}: only {n_conv} converters at n_k={n_k} — the DGP's "
                "conversion rate collapsed; revisit this test's sizing."
            )
            sum_p = float(np.sum(p_k))
            cond_mean_m = float(np.sum(p_k * m_k) / sum_p)
            second_moment = float(np.sum(p_k * (m_k**2) * np.exp(sigma_k**2)) / sum_p)
            se_rev = float(np.sqrt(max(second_moment - cond_mean_m**2, 0.0) / n_conv))
            empirical_mean_rev = float(np.asarray(converters["revenue"]).mean())
            assert abs(empirical_mean_rev - cond_mean_m) < 5 * se_rev, (
                f"Level k={k} empirical mean converter revenue "
                f"{empirical_mean_rev:.2f} deviates from the conversion-weighted "
                f"truth E[m|convert]={cond_mean_m:.2f} by more than 5σ "
                f"(5σ={5 * se_rev:.2f}) — the observation step is not sampling "
                "from this arm's severity surface."
            )

    def test_assign_and_observe_external_assignment_drives_groups(self) -> None:
        """Supplying treatment_assignment=Z drives group membership exactly
        (bypasses the random draw — each variant k gets exactly sum(Z==k) visitors)."""
        N = 900  # divisible by 3
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        # Deterministic cycling assignment: [0,1,2,0,1,2,...]
        Z = np.tile(np.array([0, 1, 2]), N // 3)
        assert len(Z) == N

        rng = np.random.default_rng(5)
        result = assign_and_observe(
            features,
            truth_result,
            config.assignment,
            "revenue_per_visitor",
            rng,
            treatment_assignment=Z,
        )
        for k, v in enumerate(result):
            expected_idx = np.where(Z == k)[0]
            assert v.n_visitors == len(expected_idx), (
                f"Variant k={k}: expected {len(expected_idx)} visitors "
                f"from external assignment, got {v.n_visitors}"
            )
            # Row-level identity, not just counts: variant k must contain
            # exactly the feature rows of visitors with Z == k, in order.
            # A permuted-assignment bug preserves counts; "which visitor got
            # which treatment" is the entire point of the external
            # (policy-routed) hook, so membership must be pinned.
            expected_rows = features.iloc[expected_idx]
            for col in features.columns:
                np.testing.assert_array_equal(
                    v.visitors[col].to_numpy(),
                    expected_rows[col].to_numpy(),
                    err_msg=(
                        f"Variant k={k}: feature column {col!r} does not match "
                        f"features[Z == {k}] row-for-row — the external "
                        "assignment must drive exact membership, not just counts."
                    ),
                )

    def test_assign_and_observe_external_hook_rejects_paired_truth(self) -> None:
        """Supplying treatment_assignment with K=2 paired truth raises the
        documented ValueError — the external hook requires multi-treatment
        truth (p_values populated)."""
        N = 200
        features = _make_features(n=N)
        metric_mode = _make_hurdle_metric_mode(p0=0.2, p1=0.3, m0=40.0, m1=55.0)
        paired_truth = compute_potential_outcomes(features, metric_mode)
        # Confirm this IS paired truth (p_values is None).
        assert paired_truth.p_values is None, (
            "Expected K=2 paired truth (p_values is None)"
        )
        assignment = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="treatment_assignment requires"):
            assign_and_observe(
                features,
                paired_truth,
                assignment,
                "revenue_per_visitor",
                rng,
                treatment_assignment=np.zeros(N, dtype=int),
            )

    def test_assign_and_observe_external_hook_rejects_wrong_length(self) -> None:
        """treatment_assignment shorter than n_visitors raises ValueError."""
        N = 300
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        rng = np.random.default_rng(3)
        with pytest.raises(ValueError, match=r"length"):
            assign_and_observe(
                features,
                truth_result,
                config.assignment,
                "revenue_per_visitor",
                rng,
                treatment_assignment=np.zeros(N - 1, dtype=int),
            )

    def test_assign_and_observe_external_hook_rejects_out_of_range(self) -> None:
        """treatment_assignment entries outside [0, K-1] raise ValueError."""
        N = 300
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        rng = np.random.default_rng(3)
        Z = np.zeros(N, dtype=int)
        Z[0] = 3  # K=3 → valid levels are {0, 1, 2}
        with pytest.raises(ValueError, match=r"must be in"):
            assign_and_observe(
                features,
                truth_result,
                config.assignment,
                "revenue_per_visitor",
                rng,
                treatment_assignment=Z,
            )

    def test_assign_and_observe_k3_requires_treatment_probabilities(self) -> None:
        """K>=3 truth with an AssignmentConfig lacking treatment_probabilities
        raises ValueError — this is the only guard against an assignment/truth
        K-mismatch on the internal-draw path."""
        N = 300
        _config, truth_result, features = _make_k3_config_and_truth(n=N)
        paired_only = AssignmentConfig(treatment_allocation=0.5)
        rng = np.random.default_rng(3)
        with pytest.raises(ValueError, match=r"treatment_probabilities"):
            assign_and_observe(
                features, truth_result, paired_only, "revenue_per_visitor", rng
            )

    def test_assign_and_observe_k3_cart_revenue_raises(self) -> None:
        """K>=3 with a non-None revenue_model raises NotImplementedError
        (cart revenue exists only on the paired path; lognormal only at K>=3)."""
        from pytyche.contracts import ProductCategory
        from pytyche.generators.core import CartRevenueConfig

        N = 300
        config, truth_result, features = _make_k3_config_and_truth(n=N)
        cart_cfg = CartRevenueConfig(
            categories=[
                ProductCategory(
                    name="widget",
                    base_price=20.0,
                    price_std=1.0,
                    base_purchase_prob=0.3,
                ),
            ]
        )
        rng = np.random.default_rng(3)
        with pytest.raises(NotImplementedError, match=r"cart"):
            assign_and_observe(
                features,
                truth_result,
                config.assignment,
                "revenue_per_visitor",
                rng,
                revenue_model=cart_cfg,
            )
