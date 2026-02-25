"""
Integration tests for pytyche.analyze — full pipeline orchestration.

Tests the complete analysis pipeline: data → model → compare → monitor → persist.
Uses synthetic data from generators (bypasses load_experiment which needs
schema-qualified PostgreSQL tables) and SQLite for persistence.
"""

from __future__ import annotations

import uuid

import numpy as np
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from pytyche.analyze import analyze_from_data
from pytyche.contracts import AnalysisResult
from pytyche.db import Base, ExperimentAnalysis, VariantComparison, VariantPosterior
from tests.generators import make_binary_experiment, make_revenue_experiment


pytestmark = [pytest.mark.statistical, pytest.mark.integration]


# Small sampler kwargs for fast tests
_FAST_SAMPLE = {"draws": 200, "tune": 100, "cores": 2, "random_seed": 42}


# ---------------------------------------------------------------------------
# Binary pipeline
# ---------------------------------------------------------------------------


class TestBinaryPipeline:
    """End-to-end pipeline with beta-binomial model."""

    @pytest.fixture(scope="class")
    def binary_result(self):
        """Run the binary pipeline once for the whole class."""
        engine = sa.create_engine("sqlite:///:memory:")
        with engine.connect() as conn:
            conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
            conn.commit()
        Base.metadata.create_all(engine)
        data = make_binary_experiment(
            n_control=500, n_treat=500, p_control=0.10, p_treat=0.15, seed=101
        )
        result = analyze_from_data(engine=engine, data=data, **_FAST_SAMPLE)
        return result, engine, data

    def test_returns_analysis_result(self, binary_result) -> None:
        result, engine, data = binary_result
        assert isinstance(result, AnalysisResult)

    def test_experiment_id_matches(self, binary_result) -> None:
        result, engine, data = binary_result
        assert result.experiment_id == data.experiment_id

    def test_metric_is_conversion_rate(self, binary_result) -> None:
        result, engine, data = binary_result
        assert result.metric == "conversion_rate"

    def test_has_one_comparison(self, binary_result) -> None:
        result, engine, data = binary_result
        assert len(result.comparisons) == 1

    def test_comparison_names(self, binary_result) -> None:
        result, engine, data = binary_result
        comp = result.comparisons[0]
        assert comp.variant_a == "treatment"
        assert comp.variant_b == "control"

    def test_probability_positive_above_chance(self, binary_result) -> None:
        """Treatment is 15% vs control 10%, so P(treat > control) should be high."""
        result, engine, data = binary_result
        assert result.comparisons[0].probability_positive > 0.80

    def test_monitoring_has_recommendation(self, binary_result) -> None:
        result, engine, data = binary_result
        assert result.monitoring.recommendation in ("ship", "stop", "continue")

    def test_inference_data_has_posterior(self, binary_result) -> None:
        result, engine, data = binary_result
        assert hasattr(result.inference_data, "posterior")
        assert "p_control" in result.inference_data.posterior.data_vars
        assert "p_treatment" in result.inference_data.posterior.data_vars

    def test_persists_analysis_row(self, binary_result) -> None:
        result, engine, data = binary_result
        with Session(engine) as session:
            rows = session.query(ExperimentAnalysis).all()
            assert len(rows) == 1
            assert rows[0].experiment_id == data.experiment_id

    def test_persists_variant_posteriors(self, binary_result) -> None:
        result, engine, data = binary_result
        with Session(engine) as session:
            posteriors = session.query(VariantPosterior).all()
            assert len(posteriors) == 2
            names = {p.variant_name for p in posteriors}
            assert names == {"control", "treatment"}

    def test_persists_comparison_row(self, binary_result) -> None:
        result, engine, data = binary_result
        with Session(engine) as session:
            comparisons = session.query(VariantComparison).all()
            assert len(comparisons) == 1


# ---------------------------------------------------------------------------
# Revenue pipeline
# ---------------------------------------------------------------------------


class TestRevenuePipeline:
    """End-to-end pipeline with hurdle log-normal model."""

    @pytest.fixture(scope="class")
    def revenue_result(self):
        """Run the revenue pipeline once for the whole class."""
        engine = sa.create_engine("sqlite:///:memory:")
        with engine.connect() as conn:
            conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
            conn.commit()
        Base.metadata.create_all(engine)
        data = make_revenue_experiment(
            n=600, conv_rate=0.30, aov_median=50.0, aov_sigma=0.8, seed=202
        )
        result = analyze_from_data(engine=engine, data=data, **_FAST_SAMPLE)
        return result, engine, data

    def test_returns_analysis_result(self, revenue_result) -> None:
        result, engine, data = revenue_result
        assert isinstance(result, AnalysisResult)

    def test_metric_is_revenue(self, revenue_result) -> None:
        result, engine, data = revenue_result
        assert result.metric == "revenue_per_visitor"

    def test_has_one_comparison(self, revenue_result) -> None:
        result, engine, data = revenue_result
        assert len(result.comparisons) == 1

    def test_inference_data_has_rpv_vars(self, revenue_result) -> None:
        result, engine, data = revenue_result
        posterior_vars = list(result.inference_data.posterior.data_vars)
        assert "rpv_control" in posterior_vars
        assert "rpv_treatment" in posterior_vars

    def test_persists_all_rows(self, revenue_result) -> None:
        result, engine, data = revenue_result
        with Session(engine) as session:
            assert session.query(ExperimentAnalysis).count() == 1
            assert session.query(VariantPosterior).count() == 2
            assert session.query(VariantComparison).count() == 1

    def test_posterior_mean_is_positive(self, revenue_result) -> None:
        """RPV posterior means should be positive (revenue can't be negative)."""
        result, engine, data = revenue_result
        with Session(engine) as session:
            posteriors = session.query(VariantPosterior).all()
            for p in posteriors:
                assert p.posterior_mean > 0


# ---------------------------------------------------------------------------
# Orchestrator edge cases
# ---------------------------------------------------------------------------


class TestOrchestratorEdgeCases:
    @pytest.fixture(scope="class")
    def binary_result(self):
        """Run the binary pipeline once for the whole class."""
        engine = sa.create_engine("sqlite:///:memory:")
        with engine.connect() as conn:
            conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
            conn.commit()
        Base.metadata.create_all(engine)
        data = make_binary_experiment(
            n_control=500, n_treat=500, p_control=0.10, p_treat=0.15, seed=101
        )
        result = analyze_from_data(engine=engine, data=data, **_FAST_SAMPLE)
        return result, engine, data

    def test_analyzed_at_is_populated(self, binary_result) -> None:
        result, engine, data = binary_result
        assert result.analyzed_at is not None

    def test_hte_segments_none_by_default(self, binary_result) -> None:
        result, engine, data = binary_result
        assert result.hte_segments is None

    def test_lift_dollar_samples_are_finite(self, binary_result) -> None:
        result, engine, data = binary_result
        for comp in result.comparisons:
            assert np.all(np.isfinite(comp.lift_dollar_samples))
