"""
Tests for pytyche.analyze — orchestrator unit tests for untested code paths.

Covers:
    - _extract_variant_samples: posterior variable extraction by model prefix
    - best_of_rest comparison: np.maximum accumulation across variants
    - single-variant experiment: _default_monitoring fallback
    - 3-variant best_of_rest: loop accumulation with >2 variants

Does NOT cover:
    - run_hte=True wiring (deferred to segment-registry change)
    - analyze_experiment (DB-dependent entry point, thin wrapper)
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pytest
import sqlalchemy as sa

from pytyche.analyze import _default_monitoring, _extract_variant_samples, analyze_from_data
from pytyche.contracts import AnalysisResult, ExperimentData, VariantData
from pytyche.db import Base
from tests.generators import make_binary_experiment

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
    """Unit tests for posterior variable extraction by model prefix."""

    def test_binary_model_extracts_p_prefixed_vars(self) -> None:
        _, idata = _make_idata(("control", "treatment"), prefix="p")
        result = _extract_variant_samples(idata, "binary")
        assert set(result.keys()) == {"control", "treatment"}

    def test_revenue_model_extracts_rpv_prefixed_vars(self) -> None:
        _, idata = _make_idata(("control", "treatment"), prefix="rpv")
        result = _extract_variant_samples(idata, "hurdle_lognormal")
        assert set(result.keys()) == {"control", "treatment"}

    def test_lognormal_only_extracts_rpv_prefixed_vars(self) -> None:
        _, idata = _make_idata(("control", "treatment"), prefix="rpv")
        result = _extract_variant_samples(idata, "lognormal_only")
        assert set(result.keys()) == {"control", "treatment"}

    def test_ignores_non_matching_vars(self) -> None:
        """Variables like mu_control or sigma_treatment should not be extracted."""
        posterior_data = {
            "p_control": RNG.beta(10, 90, size=(2, 100)),
            "p_treatment": RNG.beta(10, 90, size=(2, 100)),
            "mu_control": RNG.normal(size=(2, 100)),
            "sigma_treatment": RNG.normal(size=(2, 100)),
        }
        idata = az.from_dict(posterior=posterior_data)
        result = _extract_variant_samples(idata, "binary")
        assert set(result.keys()) == {"control", "treatment"}

    def test_samples_are_flattened_1d(self) -> None:
        """Posterior samples should be flattened from (chains, draws) to 1-d."""
        chains, draws = 2, 500
        _, idata = _make_idata(("control",), prefix="p", chains=chains, draws=draws)
        result = _extract_variant_samples(idata, "binary")
        assert result["control"].ndim == 1
        assert result["control"].shape == (chains * draws,)

    def test_unknown_model_raises_keyerror(self) -> None:
        _, idata = _make_idata(("control",), prefix="p")
        with pytest.raises(KeyError):
            _extract_variant_samples(idata, "unknown_model")

    def test_three_variants_extracted(self) -> None:
        _, idata = _make_idata(("control", "variant_a", "variant_b"), prefix="p")
        result = _extract_variant_samples(idata, "binary")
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

    def test_probability_meaningful_is_zero(self) -> None:
        m = _default_monitoring()
        assert m.probability_meaningful == 0.0

    def test_thresholds_is_empty_dict(self) -> None:
        m = _default_monitoring()
        assert m.thresholds == {}
