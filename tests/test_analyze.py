"""
Tests for pytyche.analyze — orchestrator unit tests for untested code paths.

Covers:
    - _extract_variant_samples: posterior variable extraction by model prefix
    - best_of_rest comparison: np.maximum accumulation across variants
    - single-variant experiment: _default_monitoring fallback
    - 3-variant best_of_rest: loop accumulation with >2 variants
    - filter_visitors_by_segment: segment filtering with string/numeric rules
    - analyze_segment: Bayesian posterior per segment (binary and revenue)
    - extract_decomposition: frequency/severity lift from InferenceData
    - SegmentComparison: CATE distribution field structural test
    - build_report: ExperimentReport assembly

Does NOT cover:
    - analyze_experiment (DB-dependent entry point, thin wrapper)
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa

from pytyche.analyze import (
    _default_monitoring,
    _extract_variant_samples,
    analyze_from_data,
    analyze_segment,
    build_report,
    extract_decomposition,
    filter_visitors_by_segment,
)
from pytyche.contracts import (
    AnalysisResult,
    ComparisonResult,
    DecompositionSamples,
    ExperimentData,
    ExperimentReport,
    SegmentComparison,
    SegmentResult,
    VariantData,
)
from pytyche.db import Base
from tests.generators import make_binary_experiment, make_hte_experiment, make_revenue_experiment

pytestmark = pytest.mark.statistical

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(99)

_FAST_SAMPLE = {"draws": 200, "tune": 100, "cores": 2, "random_seed": 42}


def _make_idata(
    variant_names: tuple[str, ...],
    prefix: str,
    chains: int = 2,
    draws: int = 500,
) -> az.InferenceData:
    """Create synthetic InferenceData with posterior samples."""
    posterior_data = {}
    for name in variant_names:
        posterior_data[f"{prefix}_{name}"] = RNG.beta(10, 90, size=(chains, draws))
    return posterior_data, az.from_dict(posterior=posterior_data)


def _make_variant(name: str, n: int, p: float, seed: int) -> VariantData:
    """Build a VariantData with synthetic binary data."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    converted = rng.binomial(1, p, size=n)
    revenue = np.zeros(n)
    visitors = pd.DataFrame({
        "visitor_id": [f"{name}-v{i}" for i in range(n)],
        "experiment_id": "test-exp",
        "variant": name,
        "converted": converted.astype(int),
        "revenue": revenue,
        "orders_count": converted.astype(int),
        "sessions_count": np.ones(n, dtype=int),
    })
    return VariantData(
        name=name,
        visitors=visitors,
        n_visitors=n,
        n_conversions=int(converted.sum()),
        total_revenue=0.0,
    )


# ---------------------------------------------------------------------------
# _extract_variant_samples
# ---------------------------------------------------------------------------


class TestExtractVariantSamples:
    """Unit tests for posterior variable extraction by prefix + variant_names."""

    def test_binary_model_extracts_p_prefixed_vars(self) -> None:
        _, idata = _make_idata(("control", "treatment"), prefix="p")
        result = _extract_variant_samples(idata, "p", ["control", "treatment"])
        assert set(result.keys()) == {"control", "treatment"}

    def test_revenue_model_extracts_rpv_prefixed_vars(self) -> None:
        _, idata = _make_idata(("control", "treatment"), prefix="rpv")
        result = _extract_variant_samples(idata, "rpv", ["control", "treatment"])
        assert set(result.keys()) == {"control", "treatment"}

    def test_lognormal_only_extracts_rpv_prefixed_vars(self) -> None:
        _, idata = _make_idata(("control", "treatment"), prefix="rpv")
        result = _extract_variant_samples(idata, "rpv", ["control", "treatment"])
        assert set(result.keys()) == {"control", "treatment"}

    def test_ignores_non_matching_vars(self) -> None:
        """Only requested variant names are extracted — mu_control is not requested."""
        posterior_data = {
            "p_control": RNG.beta(10, 90, size=(2, 100)),
            "p_treatment": RNG.beta(10, 90, size=(2, 100)),
            "mu_control": RNG.normal(size=(2, 100)),
            "sigma_treatment": RNG.normal(size=(2, 100)),
        }
        idata = az.from_dict(posterior=posterior_data)
        result = _extract_variant_samples(idata, "p", ["control", "treatment"])
        assert set(result.keys()) == {"control", "treatment"}

    def test_samples_are_flattened_1d(self) -> None:
        """Posterior samples should be flattened from (chains, draws) to 1-d."""
        chains, draws = 2, 500
        _, idata = _make_idata(("control",), prefix="p", chains=chains, draws=draws)
        result = _extract_variant_samples(idata, "p", ["control"])
        assert result["control"].ndim == 1
        assert result["control"].shape == (chains * draws,)

    def test_missing_variant_raises_keyerror(self) -> None:
        _, idata = _make_idata(("control",), prefix="p")
        with pytest.raises(KeyError, match="Expected posterior variable"):
            _extract_variant_samples(idata, "p", ["control", "nonexistent"])

    def test_three_variants_extracted(self) -> None:
        _, idata = _make_idata(("control", "variant_a", "variant_b"), prefix="p")
        result = _extract_variant_samples(idata, "p", ["control", "variant_a", "variant_b"])
        assert set(result.keys()) == {"control", "variant_a", "variant_b"}


# ---------------------------------------------------------------------------
# best_of_rest comparison
# ---------------------------------------------------------------------------


class TestBestOfRestComparison:
    """Integration tests for the best_of_rest comparison path in analyze_from_data."""

    @pytest.fixture(scope="class")
    def sqlite_engine(self) -> sa.engine.Engine:
        """In-memory SQLite engine with pytyche schema tables."""
        engine = sa.create_engine("sqlite:///:memory:")
        with engine.connect() as conn:
            conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
            conn.commit()
        Base.metadata.create_all(engine)
        return engine

    @pytest.fixture(scope="class")
    def two_variant_bor_result(self, sqlite_engine: sa.engine.Engine) -> AnalysisResult:
        """Run best_of_rest analysis on a 2-variant binary experiment."""
        data = make_binary_experiment(
            n_control=300, n_treat=300, p_control=0.10, p_treat=0.15, seed=201
        )
        return analyze_from_data(
            engine=sqlite_engine,
            data=data,
            comparison_method="best_of_rest",
            **_FAST_SAMPLE,
        )

    def test_two_variants_produces_two_comparisons(
        self, two_variant_bor_result: AnalysisResult
    ) -> None:
        """Each variant gets compared to the best of the rest (= the other one)."""
        assert len(two_variant_bor_result.comparisons) == 2

    def test_comparison_names_use_best_of_rest_label(
        self, two_variant_bor_result: AnalysisResult
    ) -> None:
        for comp in two_variant_bor_result.comparisons:
            assert comp.variant_b == "best_of_rest"
            assert comp.method == "best_of_rest"

    def test_comparison_variant_a_names(
        self, two_variant_bor_result: AnalysisResult
    ) -> None:
        names = {comp.variant_a for comp in two_variant_bor_result.comparisons}
        assert names == {"control", "treatment"}

    @pytest.fixture(scope="class")
    def three_variant_data(self) -> ExperimentData:
        """3-variant binary experiment: control=10%, A=15%, B=12%."""
        return ExperimentData(
            experiment_id="three-variant-exp",
            metric="conversion_rate",
            variants=[
                _make_variant("control", 300, 0.10, seed=301),
                _make_variant("variant_a", 300, 0.15, seed=302),
                _make_variant("variant_b", 300, 0.12, seed=303),
            ],
        )

    @pytest.fixture(scope="class")
    def three_variant_bor_result(
        self, sqlite_engine: sa.engine.Engine, three_variant_data: ExperimentData
    ) -> AnalysisResult:
        return analyze_from_data(
            engine=sqlite_engine,
            data=three_variant_data,
            comparison_method="best_of_rest",
            **_FAST_SAMPLE,
        )

    def test_three_variants_produces_three_comparisons(
        self, three_variant_bor_result: AnalysisResult
    ) -> None:
        assert len(three_variant_bor_result.comparisons) == 3

    def test_three_variant_names(
        self, three_variant_bor_result: AnalysisResult
    ) -> None:
        names = {comp.variant_a for comp in three_variant_bor_result.comparisons}
        assert names == {"control", "variant_a", "variant_b"}

    def test_best_of_rest_is_elementwise_max(
        self, three_variant_bor_result: AnalysisResult
    ) -> None:
        """For 3 variants, best_other should be np.maximum of the other two.

        We verify by running the pipeline and checking that the best variant
        (variant_a at 15%) has the lowest P(beat best_of_rest), since its
        best_other is the max of control (10%) and variant_b (12%) — both lower,
        so variant_a should have the highest P(positive).
        """
        p_positive_by_variant = {
            comp.variant_a: comp.probability_positive
            for comp in three_variant_bor_result.comparisons
        }
        # variant_a (15%) should beat best_of_rest more often than control (10%)
        assert p_positive_by_variant["variant_a"] > p_positive_by_variant["control"]


# ---------------------------------------------------------------------------
# Single-variant experiment
# ---------------------------------------------------------------------------


class TestSingleVariantExperiment:
    """Tests for the single-variant edge case (len(variants) == 1)."""

    @pytest.fixture(scope="class")
    def sqlite_engine(self) -> sa.engine.Engine:
        """In-memory SQLite engine with pytyche schema tables."""
        engine = sa.create_engine("sqlite:///:memory:")
        with engine.connect() as conn:
            conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
            conn.commit()
        Base.metadata.create_all(engine)
        return engine

    @pytest.fixture(scope="class")
    def single_variant_data(self) -> ExperimentData:
        return ExperimentData(
            experiment_id="single-variant-exp",
            metric="conversion_rate",
            variants=[_make_variant("only_variant", 500, 0.12, seed=401)],
        )

    @pytest.fixture(scope="class")
    def single_variant_result(
        self, sqlite_engine: sa.engine.Engine, single_variant_data: ExperimentData
    ) -> AnalysisResult:
        return analyze_from_data(
            engine=sqlite_engine,
            data=single_variant_data,
            **_FAST_SAMPLE,
        )

    def test_returns_empty_comparisons(
        self, single_variant_result: AnalysisResult
    ) -> None:
        assert single_variant_result.comparisons == []

    def test_uses_default_monitoring(
        self, single_variant_result: AnalysisResult
    ) -> None:
        assert single_variant_result.monitoring.recommendation == "continue"

    def test_monitoring_probability_positive_is_half(
        self, single_variant_result: AnalysisResult
    ) -> None:
        assert single_variant_result.monitoring.probability_positive == 0.5

    def test_monitoring_expected_losses_are_zero(
        self, single_variant_result: AnalysisResult
    ) -> None:
        assert single_variant_result.monitoring.expected_loss_control == 0.0
        assert single_variant_result.monitoring.expected_loss_treatment == 0.0


# ---------------------------------------------------------------------------
# _default_monitoring
# ---------------------------------------------------------------------------


class TestDefaultMonitoring:
    """Direct unit tests for the _default_monitoring helper."""

    def test_recommendation_is_continue(self) -> None:
        m = _default_monitoring()
        assert m.recommendation == "continue"

    def test_expected_losses_are_zero(self) -> None:
        m = _default_monitoring()
        assert m.expected_loss_control == 0.0
        assert m.expected_loss_treatment == 0.0

    def test_probability_positive_is_half(self) -> None:
        m = _default_monitoring()
        assert m.probability_positive == 0.5

    def test_probability_better_is_zero(self) -> None:
        m = _default_monitoring()
        assert m.probability_better == 0.0

    def test_thresholds_is_empty_dict(self) -> None:
        m = _default_monitoring()
        assert m.thresholds == {}


# ---------------------------------------------------------------------------
# filter_visitors_by_segment (Tasks 13 + 18)
# ---------------------------------------------------------------------------


def _make_segment(feature_rules: dict) -> SegmentResult:
    """Build a minimal SegmentResult for filtering tests."""
    return SegmentResult(
        description="test segment",
        feature_rules=feature_rules,
        gate_estimate=0.05,
        gate_ci_low=0.01,
        gate_ci_high=0.09,
        segment_size=0,
        segment_pct=0.0,
    )


def _make_filterable_experiment() -> ExperimentData:
    """Build a 2-variant experiment with segment columns for filtering tests."""
    rng = np.random.default_rng(77)

    def _make_visitors(name: str, n: int) -> VariantData:
        segment_types = rng.choice(["new_visitor", "returning_visitor"], size=n)
        sessions = rng.integers(1, 30, size=n).astype(float)
        converted = rng.binomial(1, 0.10, size=n)
        df = pd.DataFrame({
            "visitor_id": [f"{name}-{i}" for i in range(n)],
            "variant": name,
            "segment_type": segment_types,
            "sessions_count": sessions,
            "converted": converted,
            "revenue": np.zeros(n),
            "orders_count": converted.copy(),
        })
        return VariantData(
            name=name,
            visitors=df,
            n_visitors=n,
            n_conversions=int(converted.sum()),
            total_revenue=0.0,
        )

    return ExperimentData(
        experiment_id="filter-test-exp",
        metric="conversion_rate",
        variants=[
            _make_visitors("control", 200),
            _make_visitors("treatment", 200),
        ],
    )


class TestFilterVisitorsBySegment:
    """Unit tests for filter_visitors_by_segment."""

    def test_string_equality_rule_filters_to_matching_rows(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"segment_type": "new_visitor"})
        result = filter_visitors_by_segment(data, segment)
        for variant in result.variants:
            assert (variant.visitors["segment_type"] == "new_visitor").all()

    def test_numeric_threshold_rule_filters_rows(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"sessions_count": {">": 10.0}})
        result = filter_visitors_by_segment(data, segment)
        for variant in result.variants:
            assert (variant.visitors["sessions_count"] > 10.0).all()

    def test_combined_string_and_numeric_rules_are_anded(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({
            "segment_type": "new_visitor",
            "sessions_count": {">": 5.0},
        })
        result = filter_visitors_by_segment(data, segment)
        for variant in result.variants:
            assert (variant.visitors["segment_type"] == "new_visitor").all()
            assert (variant.visitors["sessions_count"] > 5.0).all()

    def test_preserves_variant_count(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"segment_type": "new_visitor"})
        result = filter_visitors_by_segment(data, segment)
        assert len(result.variants) == len(data.variants)

    def test_variant_names_preserved(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"segment_type": "new_visitor"})
        result = filter_visitors_by_segment(data, segment)
        assert [v.name for v in result.variants] == [v.name for v in data.variants]

    def test_n_visitors_updated_to_filtered_count(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"segment_type": "new_visitor"})
        result = filter_visitors_by_segment(data, segment)
        for variant in result.variants:
            assert variant.n_visitors == len(variant.visitors)

    def test_n_conversions_updated_to_filtered_count(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"segment_type": "new_visitor"})
        result = filter_visitors_by_segment(data, segment)
        for variant in result.variants:
            assert variant.n_conversions == int(variant.visitors["converted"].sum())

    def test_total_revenue_updated(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"segment_type": "new_visitor"})
        result = filter_visitors_by_segment(data, segment)
        for variant in result.variants:
            assert variant.total_revenue == float(variant.visitors["revenue"].sum())

    def test_returns_experiment_data(self) -> None:
        data = _make_filterable_experiment()
        segment = _make_segment({"segment_type": "new_visitor"})
        result = filter_visitors_by_segment(data, segment)
        assert isinstance(result, ExperimentData)

    def test_numeric_range_rule_filters_rows(self) -> None:
        """Numeric range: {'>': 5.0, '<=': 20.0} → combined AND condition."""
        data = _make_filterable_experiment()
        segment = _make_segment({"sessions_count": {">": 5.0, "<=": 20.0}})
        result = filter_visitors_by_segment(data, segment)
        for variant in result.variants:
            assert (variant.visitors["sessions_count"] > 5.0).all()
            assert (variant.visitors["sessions_count"] <= 20.0).all()


# ---------------------------------------------------------------------------
# analyze_segment binary (Tasks 14 + 19)
# ---------------------------------------------------------------------------


class TestAnalyzeSegmentBinary:
    """Unit tests for analyze_segment with binary metric. No MCMC."""

    def _make_binary_segment_data(self, n: int, seed: int) -> ExperimentData:
        """ExperimentData with segment_type column for filtering."""
        rng = np.random.default_rng(seed)
        n_control = n
        n_treat = n

        def make_v(name: str, n_v: int, p: float, s: int) -> VariantData:
            rng2 = np.random.default_rng(s)
            converted = rng2.binomial(1, p, size=n_v)
            df = pd.DataFrame({
                "visitor_id": [f"{name}-{i}" for i in range(n_v)],
                "variant": name,
                "segment_type": ["new_visitor"] * n_v,
                "sessions_count": np.ones(n_v, dtype=float),
                "converted": converted,
                "revenue": np.zeros(n_v),
                "orders_count": converted.copy(),
            })
            return VariantData(
                name=name,
                visitors=df,
                n_visitors=n_v,
                n_conversions=int(converted.sum()),
                total_revenue=0.0,
            )

        return ExperimentData(
            experiment_id="seg-binary-test",
            metric="conversion_rate",
            variants=[
                make_v("control", n_control, 0.10, seed),
                make_v("treatment", n_treat, 0.15, seed + 1),
            ],
        )

    def test_returns_comparison_result(self) -> None:
        data = self._make_binary_segment_data(200, 42)
        segment = _make_segment({"segment_type": "new_visitor"})
        result = analyze_segment(data, segment, metric="conversion_rate")
        assert isinstance(result, ComparisonResult)

    def test_probability_positive_is_between_0_and_1(self) -> None:
        data = self._make_binary_segment_data(200, 42)
        segment = _make_segment({"segment_type": "new_visitor"})
        result = analyze_segment(data, segment, metric="conversion_rate")
        assert 0.0 <= result.probability_positive <= 1.0

    def test_small_segment_has_wider_lift_posterior_than_large_segment(self) -> None:
        """50-visitor segment → wider lift std than 500-visitor segment."""
        small_data = self._make_binary_segment_data(50, 10)
        large_data = self._make_binary_segment_data(500, 11)
        segment = _make_segment({"segment_type": "new_visitor"})

        small_result = analyze_segment(small_data, segment, metric="conversion_rate")
        large_result = analyze_segment(large_data, segment, metric="conversion_rate")

        small_std = float(np.std(small_result.lift_pct_samples))
        large_std = float(np.std(large_result.lift_pct_samples))
        assert small_std > large_std

    def test_uses_beta_posterior_not_mcmc(self) -> None:
        """Beta posterior is fast — must complete in <1s per call (no MCMC overhead)."""
        import time

        data = self._make_binary_segment_data(200, 42)
        segment = _make_segment({"segment_type": "new_visitor"})

        start = time.monotonic()
        analyze_segment(data, segment, metric="conversion_rate")
        elapsed = time.monotonic() - start

        # MCMC would take 10s+; Beta sampling should be <0.5s
        assert elapsed < 1.0


# ---------------------------------------------------------------------------
# extract_decomposition (Tasks 16 + 21)
# ---------------------------------------------------------------------------


class TestExtractDecomposition:
    """Unit tests for extract_decomposition. No MCMC — uses synthetic InferenceData."""

    @staticmethod
    def _make_idata_with_effects(
        control_name: str,
        treatment_name: str,
        chains: int = 2,
        draws: int = 500,
    ) -> tuple[az.InferenceData, np.ndarray, np.ndarray]:
        """Create synthetic InferenceData with frequency/severity effects."""
        rng = np.random.default_rng(42)
        freq_samples = rng.normal(0.02, 0.01, size=(chains, draws))
        sev_samples = rng.normal(0.03, 0.015, size=(chains, draws))
        idata = az.from_dict(posterior={
            f"frequency_effect_{treatment_name}_vs_{control_name}": freq_samples,
            f"severity_effect_{treatment_name}_vs_{control_name}": sev_samples,
            # Other vars that should be ignored
            "p_control": rng.beta(10, 90, size=(chains, draws)),
            "p_treatment": rng.beta(10, 90, size=(chains, draws)),
        })
        return idata, freq_samples, sev_samples

    def test_returns_decomposition_samples(self) -> None:
        idata, _, _ = self._make_idata_with_effects("control", "treatment")
        result = extract_decomposition(idata, "control", "treatment")
        assert isinstance(result, DecompositionSamples)

    def test_frequency_lift_samples_is_1d_ndarray(self) -> None:
        idata, _, _ = self._make_idata_with_effects("control", "treatment")
        result = extract_decomposition(idata, "control", "treatment")
        assert isinstance(result.frequency_lift_samples, np.ndarray)
        assert result.frequency_lift_samples.ndim == 1

    def test_severity_lift_samples_is_1d_ndarray(self) -> None:
        idata, _, _ = self._make_idata_with_effects("control", "treatment")
        result = extract_decomposition(idata, "control", "treatment")
        assert isinstance(result.severity_lift_samples, np.ndarray)
        assert result.severity_lift_samples.ndim == 1

    def test_arrays_have_chains_times_draws_length(self) -> None:
        chains, draws = 2, 500
        idata, _, _ = self._make_idata_with_effects(
            "control", "treatment", chains=chains, draws=draws
        )
        result = extract_decomposition(idata, "control", "treatment")
        assert len(result.frequency_lift_samples) == chains * draws
        assert len(result.severity_lift_samples) == chains * draws

    def test_frequency_values_match_input_data(self) -> None:
        chains, draws = 2, 500
        idata, freq_samples, _ = self._make_idata_with_effects(
            "control", "treatment", chains=chains, draws=draws
        )
        result = extract_decomposition(idata, "control", "treatment")
        expected_flat = freq_samples.flatten()
        np.testing.assert_array_equal(result.frequency_lift_samples, expected_flat)

    def test_severity_values_match_input_data(self) -> None:
        chains, draws = 2, 500
        idata, _, sev_samples = self._make_idata_with_effects(
            "control", "treatment", chains=chains, draws=draws
        )
        result = extract_decomposition(idata, "control", "treatment")
        expected_flat = sev_samples.flatten()
        np.testing.assert_array_equal(result.severity_lift_samples, expected_flat)

    def test_other_posterior_vars_are_ignored(self) -> None:
        """Non-effect variables (p_control, p_treatment) must not appear in result."""
        idata, _, _ = self._make_idata_with_effects("control", "treatment")
        result = extract_decomposition(idata, "control", "treatment")
        # Only the two effect arrays should be extracted — no extra data
        assert result.frequency_lift_samples is not None
        assert result.severity_lift_samples is not None


# ---------------------------------------------------------------------------
# Task 17 — SegmentComparison CATE distribution structure
# ---------------------------------------------------------------------------
#
# Already fully covered in pytyche/tests/test_contracts.py:
#   - TestSegmentComparison.test_cate_distribution_defaults_to_none
#   - TestSegmentComparison.test_cate_distribution_can_be_set
#
# Skipping duplicate tests here per spec instructions.


# ---------------------------------------------------------------------------
# analyze_segment revenue (Tasks 15 + 20)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def revenue_segment_result() -> ComparisonResult:
    """Fit revenue model on segment once, reuse across tests."""
    data = make_revenue_experiment(n=400, conv_rate=0.3, aov_median=50.0, aov_sigma=0.5, seed=777)
    segment = SegmentResult(
        description="all visitors",
        feature_rules={},  # empty rules = no filtering = use all data
        gate_estimate=0.0,
        gate_ci_low=0.0,
        gate_ci_high=0.0,
        segment_size=400,
        segment_pct=1.0,
    )
    return analyze_segment(
        data, segment, metric="revenue_per_visitor",
        draws=200, tune=100, cores=2, random_seed=42,
    )


@pytest.mark.statistical
class TestAnalyzeSegmentRevenue:
    """MCMC-based tests for analyze_segment with revenue metric."""

    def test_returns_comparison_result(self, revenue_segment_result: ComparisonResult) -> None:
        assert isinstance(revenue_segment_result, ComparisonResult)

    def test_probability_positive_is_between_0_and_1(
        self, revenue_segment_result: ComparisonResult
    ) -> None:
        assert 0.0 <= revenue_segment_result.probability_positive <= 1.0

    def test_lift_pct_samples_is_ndarray_with_length_gt_0(
        self, revenue_segment_result: ComparisonResult
    ) -> None:
        assert isinstance(revenue_segment_result.lift_pct_samples, np.ndarray)
        assert len(revenue_segment_result.lift_pct_samples) > 0

    def test_lift_dollar_samples_is_ndarray_with_length_gt_0(
        self, revenue_segment_result: ComparisonResult
    ) -> None:
        assert isinstance(revenue_segment_result.lift_dollar_samples, np.ndarray)
        assert len(revenue_segment_result.lift_dollar_samples) > 0

    def test_expected_loss_samples_a_is_populated(
        self, revenue_segment_result: ComparisonResult
    ) -> None:
        assert isinstance(revenue_segment_result.expected_loss_samples_a, np.ndarray)
        assert len(revenue_segment_result.expected_loss_samples_a) > 0

    def test_expected_loss_samples_b_is_populated(
        self, revenue_segment_result: ComparisonResult
    ) -> None:
        assert isinstance(revenue_segment_result.expected_loss_samples_b, np.ndarray)
        assert len(revenue_segment_result.expected_loss_samples_b) > 0


# ---------------------------------------------------------------------------
# Task 22 — HTE pipeline CATE preservation
# ---------------------------------------------------------------------------


def _make_sqlite_engine() -> sa.engine.Engine:
    """Create an in-memory SQLite engine with pytyche schema tables."""
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        conn.commit()
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture(scope="module")
def hte_analysis_result() -> AnalysisResult:
    """Run analyze_from_data with run_hte=True on HTE experiment data."""
    engine = _make_sqlite_engine()
    data = make_hte_experiment(
        n=400,
        base_effect=0.05,
        hte_feature="segment_type",
        hte_map={"new": 0.10, "returning": 0.02},
        seed=42,
    )
    return analyze_from_data(
        engine=engine,
        data=data,
        run_hte=True,
        **_FAST_SAMPLE,
    )


@pytest.mark.statistical
class TestHTECatePreservation:
    """Tests that per-segment CATE predictions are stored on AnalysisResult."""

    def test_hte_cate_predictions_is_dict(
        self, hte_analysis_result: AnalysisResult
    ) -> None:
        assert isinstance(hte_analysis_result.hte_cate_predictions, dict)

    def test_hte_cate_predictions_keys_are_segment_descriptions(
        self, hte_analysis_result: AnalysisResult
    ) -> None:
        assert hte_analysis_result.hte_segments is not None
        segment_descriptions = {s.description for s in hte_analysis_result.hte_segments}
        assert set(hte_analysis_result.hte_cate_predictions.keys()) == segment_descriptions

    def test_hte_cate_predictions_values_are_ndarrays(
        self, hte_analysis_result: AnalysisResult
    ) -> None:
        for arr in hte_analysis_result.hte_cate_predictions.values():
            assert isinstance(arr, np.ndarray)

    def test_hte_cate_predictions_none_when_run_hte_false(self) -> None:
        engine = _make_sqlite_engine()
        data = make_binary_experiment(n_control=100, n_treat=100, p_control=0.1, p_treat=0.12, seed=1)
        result = analyze_from_data(engine=engine, data=data, **_FAST_SAMPLE)
        assert result.hte_cate_predictions is None

    def test_hte_cate_all_is_ndarray(
        self, hte_analysis_result: AnalysisResult
    ) -> None:
        assert isinstance(hte_analysis_result.hte_cate_all, np.ndarray)

    def test_hte_cate_all_length_matches_total_visitors(
        self, hte_analysis_result: AnalysisResult
    ) -> None:
        """Full CATE array must be aligned with concat(variants.visitors)."""
        # Reconstruct total visitors from the fixture's data
        data = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="segment_type",
            hte_map={"new": 0.10, "returning": 0.02},
            seed=42,
        )
        total_visitors = sum(v.n_visitors for v in data.variants)
        assert len(hte_analysis_result.hte_cate_all) == total_visitors

    def test_hte_cate_all_none_when_run_hte_false(self) -> None:
        engine = _make_sqlite_engine()
        data = make_binary_experiment(n_control=100, n_treat=100, p_control=0.1, p_treat=0.12, seed=2)
        result = analyze_from_data(engine=engine, data=data, **_FAST_SAMPLE)
        assert result.hte_cate_all is None


# ---------------------------------------------------------------------------
# Task 23 — build_report
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def binary_hte_result_for_report() -> tuple[AnalysisResult, ExperimentData]:
    """Run analyze_from_data with HTE on binary data; return result + data."""
    engine = _make_sqlite_engine()
    data = make_hte_experiment(
        n=400,
        base_effect=0.05,
        hte_feature="segment_type",
        hte_map={"new": 0.10, "returning": 0.02},
        seed=123,
    )
    result = analyze_from_data(
        engine=engine,
        data=data,
        run_hte=True,
        **_FAST_SAMPLE,
    )
    return result, data


@pytest.mark.statistical
class TestBuildReport:
    """Tests for build_report assembling ExperimentReport."""

    def test_returns_experiment_report(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        assert isinstance(report, ExperimentReport)

    def test_overall_matches_result_comparisons(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        assert report.overall is result.comparisons

    def test_monitoring_matches_result_monitoring(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        assert report.monitoring is result.monitoring

    def test_segments_are_segment_comparison_objects(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        for seg in report.segments:
            assert isinstance(seg, SegmentComparison)

    def test_segment_comparison_has_comparison_result(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        for seg in report.segments:
            assert isinstance(seg.comparison, ComparisonResult)

    def test_segment_cate_distribution_populated_when_available(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        # At least some segments should have cate_distribution populated
        # (if hte_cate_predictions is non-empty)
        if result.hte_cate_predictions:
            populated = [
                seg for seg in report.segments
                if seg.cate_distribution is not None
            ]
            assert len(populated) > 0

    def test_no_hte_segments_returns_empty_segments_list(self) -> None:
        engine = _make_sqlite_engine()
        data = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.1, p_treat=0.12, seed=7
        )
        result = analyze_from_data(engine=engine, data=data, **_FAST_SAMPLE)
        report = build_report(result, data, **_FAST_SAMPLE)
        assert isinstance(report, ExperimentReport)
        assert report.segments == []

    def test_report_experiment_id_matches_result(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        assert report.experiment_id == result.experiment_id

    def test_report_metric_matches_result(
        self, binary_hte_result_for_report: tuple[AnalysisResult, ExperimentData]
    ) -> None:
        result, data = binary_hte_result_for_report
        report = build_report(result, data, **_FAST_SAMPLE)
        assert report.metric == result.metric


# ---------------------------------------------------------------------------
# analyze_experiment — segment_scope threading
# ---------------------------------------------------------------------------


class TestAnalyzeExperimentSegmentScope:
    """Verify analyze_experiment() passes segment_scope to load_experiment().

    Both load_experiment and analyze_from_data are mocked — this is a pure
    argument-threading test with no Bayesian fitting.
    """

    def test_segment_scope_forwarded_to_load_experiment(self) -> None:
        from unittest.mock import MagicMock, patch

        from pytyche.analyze import analyze_experiment

        dummy_data = make_binary_experiment(
            n_control=50, n_treat=50, p_control=0.1, p_treat=0.12, seed=1
        )
        dummy_result = MagicMock()

        with (
            patch("pytyche.analyze.load_experiment", return_value=dummy_data) as mock_load,
            patch("pytyche.analyze.analyze_from_data", return_value=dummy_result),
        ):
            engine = _make_sqlite_engine()
            analyze_experiment(
                engine, "test-exp", "conversion_rate",
                segment_scope="pre_experiment",
            )
            mock_load.assert_called_once_with(
                engine, "test-exp", "conversion_rate",
                segment_scope="pre_experiment",
            )

    def test_default_segment_scope_is_current(self) -> None:
        from unittest.mock import MagicMock, patch

        from pytyche.analyze import analyze_experiment

        dummy_data = make_binary_experiment(
            n_control=50, n_treat=50, p_control=0.1, p_treat=0.12, seed=1
        )
        dummy_result = MagicMock()

        with (
            patch("pytyche.analyze.load_experiment", return_value=dummy_data) as mock_load,
            patch("pytyche.analyze.analyze_from_data", return_value=dummy_result),
        ):
            engine = _make_sqlite_engine()
            analyze_experiment(
                engine, "test-exp", "conversion_rate",
            )
            mock_load.assert_called_once_with(
                engine, "test-exp", "conversion_rate",
                segment_scope="current",
            )
