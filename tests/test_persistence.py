"""
Tests for pytyche.persistence — result writer for analysis output.

TDD: Tests written before production code.

Uses SQLite in-memory databases with ATTACH to match the pytyche schema
pattern established in test_data.py.
"""

from __future__ import annotations

import uuid
from datetime import datetime

import arviz as az
import numpy as np
import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from pytyche.contracts import (
    AnalysisResult,
    ComparisonResult,
    ExperimentData,
    MonitoringRecommendation,
    SegmentResult,
    VariantData,
)
from pytyche.db import (
    Base,
    ExperimentAnalysis,
    HTESegment,
    VariantComparison,
    VariantPosterior,
)
from pytyche.persistence import persist_analysis


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)


@pytest.fixture
def sqlite_engine() -> sa.engine.Engine:
    """In-memory SQLite engine with pytyche schema tables."""
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        conn.commit()

    Base.metadata.create_all(engine)
    return engine


def _make_idata(
    *,
    variant_names: tuple[str, ...] = ("control", "treatment"),
    prefix: str = "p",
    chains: int = 2,
    draws: int = 500,
) -> az.InferenceData:
    """Create synthetic InferenceData with posterior samples."""
    posterior_data = {}
    for name in variant_names:
        posterior_data[f"{prefix}_{name}"] = RNG.beta(10, 90, size=(chains, draws))
    return az.from_dict(posterior=posterior_data)


def _make_experiment_data(
    experiment_id: str = "test-exp",
    metric: str = "conversion_rate",
) -> ExperimentData:
    """Create a minimal ExperimentData for variant metadata."""
    import pandas as pd

    return ExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=[
            VariantData(
                name="control",
                visitors=pd.DataFrame({"visitor_id": ["v1", "v2", "v3"]}),
                n_visitors=3,
                n_conversions=2,
                total_revenue=125.0,
            ),
            VariantData(
                name="treatment",
                visitors=pd.DataFrame({"visitor_id": ["v4", "v5"]}),
                n_visitors=2,
                n_conversions=1,
                total_revenue=120.0,
            ),
        ],
    )


def _make_comparison() -> ComparisonResult:
    """Create a ComparisonResult with deterministic values."""
    return ComparisonResult(
        variant_a="treatment",
        variant_b="control",
        method="compare_to_control",
        probability_positive=0.92,
        probability_better=0.85,
        probability_harmful=0.03,
        expected_loss_a=0.005,
        expected_loss_b=0.015,
        expected_loss_samples_a=np.array([0.005, 0.005, 0.005]),
        expected_loss_samples_b=np.array([0.015, 0.015, 0.015]),
        lift_ci_low=0.02,
        lift_ci_high=0.08,
        lift_pct_samples=np.array([5.0, 6.0, 4.0]),
        lift_dollar_samples=np.array([0.05, 0.06, 0.04]),
    )


def _make_monitoring() -> MonitoringRecommendation:
    """Create a MonitoringRecommendation."""
    return MonitoringRecommendation(
        recommendation="ship",
        expected_loss_control=0.015,
        expected_loss_treatment=0.005,
        probability_positive=0.92,
        probability_better=0.85,
        probability_harmful=0.03,
        thresholds={"expected_loss_tolerance": 0.01, "p_positive_threshold": 0.95},
    )


def _make_result(
    *,
    experiment_id: str = "test-exp",
    metric: str = "conversion_rate",
    hte_segments: list[SegmentResult] | None = None,
    analyzed_at: datetime | None = None,
) -> AnalysisResult:
    """Create a full AnalysisResult for testing."""
    return AnalysisResult(
        experiment_id=experiment_id,
        metric=metric,
        inference_data=_make_idata(),
        comparisons=[_make_comparison()],
        monitoring=_make_monitoring(),
        analyzed_at=analyzed_at or datetime(2024, 6, 15, 12, 0, 0),
        hte_segments=hte_segments,
    )


# ---------------------------------------------------------------------------
# Test 1: Write and read back analysis
# ---------------------------------------------------------------------------


class TestPersistAnalysisRoundTrip:
    def test_returns_uuid(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)
        assert isinstance(analysis_id, uuid.UUID)

    def test_creates_experiment_analysis_row(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            row = session.get(ExperimentAnalysis, analysis_id)
            assert row is not None

    def test_experiment_id_matches(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result(experiment_id="my-experiment")
        experiment_data = _make_experiment_data(experiment_id="my-experiment")
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            row = session.get(ExperimentAnalysis, analysis_id)
            assert row is not None
            assert row.experiment_id == "my-experiment"

    def test_metric_matches(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result(metric="conversion_rate")
        experiment_data = _make_experiment_data(metric="conversion_rate")
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            row = session.get(ExperimentAnalysis, analysis_id)
            assert row is not None
            assert row.metric == "conversion_rate"

    def test_comparison_method_matches(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(
            sqlite_engine, result, experiment_data=experiment_data, comparison_method="best_of_rest"
        )

        with Session(sqlite_engine) as session:
            row = session.get(ExperimentAnalysis, analysis_id)
            assert row is not None
            assert row.comparison_method == "best_of_rest"

    def test_n_variants_matches_posterior(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            row = session.get(ExperimentAnalysis, analysis_id)
            assert row is not None
            assert row.n_variants == 2

    def test_total_visitors_from_experiment_data(
        self, sqlite_engine: sa.engine.Engine
    ) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            row = session.get(ExperimentAnalysis, analysis_id)
            assert row is not None
            assert row.total_visitors == 5  # 3 control + 2 treatment

    def test_analyzed_at_matches(self, sqlite_engine: sa.engine.Engine) -> None:
        ts = datetime(2024, 6, 15, 12, 0, 0)
        result = _make_result(analyzed_at=ts)
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            row = session.get(ExperimentAnalysis, analysis_id)
            assert row is not None
            assert row.analyzed_at == ts


# ---------------------------------------------------------------------------
# Test 2: Variant posteriors persisted
# ---------------------------------------------------------------------------


class TestVariantPosteriors:
    def test_one_posterior_per_variant(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            assert len(posteriors) == 2

    def test_variant_names(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            names = {p.variant_name for p in posteriors}
            assert names == {"control", "treatment"}

    def test_posterior_mean_is_finite(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            for p in posteriors:
                assert np.isfinite(p.posterior_mean)

    def test_posterior_median_is_finite(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            for p in posteriors:
                assert np.isfinite(p.posterior_median)

    def test_ci_low_less_than_ci_high(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            for p in posteriors:
                assert p.ci_low < p.ci_high

    def test_n_visitors_from_experiment_data(
        self, sqlite_engine: sa.engine.Engine
    ) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            by_name = {p.variant_name: p for p in posteriors}
            assert by_name["control"].n_visitors == 3
            assert by_name["treatment"].n_visitors == 2

    def test_n_conversions_from_experiment_data(
        self, sqlite_engine: sa.engine.Engine
    ) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            by_name = {p.variant_name: p for p in posteriors}
            assert by_name["control"].n_conversions == 2
            assert by_name["treatment"].n_conversions == 1

    def test_total_revenue_from_experiment_data(
        self, sqlite_engine: sa.engine.Engine
    ) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            by_name = {p.variant_name: p for p in posteriors}
            assert by_name["control"].total_revenue == pytest.approx(125.0)
            assert by_name["treatment"].total_revenue == pytest.approx(120.0)

    def test_ci_level_is_080(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == analysis_id)
                .all()
            )
            for p in posteriors:
                assert p.ci_level == pytest.approx(0.80)


# ---------------------------------------------------------------------------
# Test 3: Comparisons persisted
# ---------------------------------------------------------------------------


class TestComparisons:
    def test_one_comparison_row(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comparisons = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .all()
            )
            assert len(comparisons) == 1

    def test_comparison_variant_names(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.variant_a == "treatment"
            assert comp.variant_b == "control"

    def test_comparison_probability_positive(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.probability_positive == pytest.approx(0.92)

    def test_comparison_probability_better(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.probability_better == pytest.approx(0.85)

    def test_comparison_probability_harmful(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.probability_harmful == pytest.approx(0.03)

    def test_comparison_expected_loss(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.expected_loss_a == pytest.approx(0.005)
            assert comp.expected_loss_b == pytest.approx(0.015)

    def test_comparison_lift_mean(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            # lift_dollar_samples = [0.05, 0.06, 0.04] → mean = 0.05
            assert comp.lift_mean == pytest.approx(0.05)

    def test_comparison_lift_ci_dollar_denominated(self, sqlite_engine: sa.engine.Engine) -> None:
        """lift_ci_low/high should be dollar-denominated quantiles from lift_dollar_samples,
        not relative fraction CI bounds from the ComparisonResult."""
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            # lift_dollar_samples = [0.05, 0.06, 0.04], ci_level=0.80
            # → quantile(0.10) = 0.042, quantile(0.90) = 0.058
            assert comp.lift_ci_low == pytest.approx(0.042)
            assert comp.lift_ci_high == pytest.approx(0.058)

    def test_comparison_method(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.method == "compare_to_control"

    def test_comparison_recommendation(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.recommendation == "ship"

    def test_comparison_lift_ci_level(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result()
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            comp = (
                session.query(VariantComparison)
                .filter(VariantComparison.analysis_id == analysis_id)
                .one()
            )
            assert comp.lift_ci_level == pytest.approx(0.80)


# ---------------------------------------------------------------------------
# Test 4: HTE segments persisted (when present)
# ---------------------------------------------------------------------------


class TestHTESegmentsPresent:
    def test_hte_segments_written(self, sqlite_engine: sa.engine.Engine) -> None:
        segments = [
            SegmentResult(
                description="High-engagement users",
                feature_rules={"engagement_level": "high"},
                gate_estimate=0.12,
                gate_ci_low=0.05,
                gate_ci_high=0.19,
                segment_size=100,
                segment_pct=0.25,
                stability_score=0.88,
                sql_condition="engagement_level = 'high'",
                experiment_id="test-exp",
            ),
            SegmentResult(
                description="New users",
                feature_rules={"lifecycle_stage": "new"},
                gate_estimate=-0.03,
                gate_ci_low=-0.10,
                gate_ci_high=0.04,
                segment_size=50,
                segment_pct=0.12,
                stability_score=0.72,
                sql_condition="lifecycle_stage = 'new'",
                experiment_id="test-exp",
            ),
        ]
        result = _make_result(hte_segments=segments)
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            rows = (
                session.query(HTESegment)
                .filter(HTESegment.analysis_id == analysis_id)
                .all()
            )
            assert len(rows) == 2

    def test_hte_segment_fields(self, sqlite_engine: sa.engine.Engine) -> None:
        segments = [
            SegmentResult(
                description="High-engagement users",
                feature_rules={"engagement_level": "high"},
                gate_estimate=0.12,
                gate_ci_low=0.05,
                gate_ci_high=0.19,
                segment_size=100,
                segment_pct=0.25,
                stability_score=0.88,
                sql_condition="engagement_level = 'high'",
                experiment_id="test-exp",
            ),
        ]
        result = _make_result(hte_segments=segments)
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            row = (
                session.query(HTESegment)
                .filter(HTESegment.analysis_id == analysis_id)
                .one()
            )
            assert row.experiment_id == "test-exp"
            assert row.description == "High-engagement users"
            assert row.gate_estimate == pytest.approx(0.12)
            assert row.gate_ci_low == pytest.approx(0.05)
            assert row.gate_ci_high == pytest.approx(0.19)
            assert row.segment_size == 100
            assert row.segment_pct == pytest.approx(0.25)
            assert row.stability_score == pytest.approx(0.88)
            assert row.sql_condition == "engagement_level = 'high'"


# ---------------------------------------------------------------------------
# Test 5: HTE segments skipped (when None)
# ---------------------------------------------------------------------------


class TestHTESegmentsSkipped:
    def test_no_hte_rows_when_none(self, sqlite_engine: sa.engine.Engine) -> None:
        result = _make_result(hte_segments=None)
        experiment_data = _make_experiment_data()
        analysis_id = persist_analysis(sqlite_engine, result, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            rows = (
                session.query(HTESegment)
                .filter(HTESegment.analysis_id == analysis_id)
                .all()
            )
            assert len(rows) == 0


# ---------------------------------------------------------------------------
# Test 6: Two analyses for same experiment -> distinct rows
# ---------------------------------------------------------------------------


class TestMultipleAnalyses:
    def test_two_persists_create_distinct_analysis_rows(
        self, sqlite_engine: sa.engine.Engine
    ) -> None:
        result_1 = _make_result(analyzed_at=datetime(2024, 6, 15, 12, 0, 0))
        result_2 = _make_result(analyzed_at=datetime(2024, 6, 16, 12, 0, 0))
        experiment_data = _make_experiment_data()

        id_1 = persist_analysis(sqlite_engine, result_1, experiment_data=experiment_data)
        id_2 = persist_analysis(sqlite_engine, result_2, experiment_data=experiment_data)

        assert id_1 != id_2

        with Session(sqlite_engine) as session:
            rows = session.query(ExperimentAnalysis).all()
            assert len(rows) == 2

    def test_each_analysis_has_own_posteriors(
        self, sqlite_engine: sa.engine.Engine
    ) -> None:
        result_1 = _make_result(analyzed_at=datetime(2024, 6, 15, 12, 0, 0))
        result_2 = _make_result(analyzed_at=datetime(2024, 6, 16, 12, 0, 0))
        experiment_data = _make_experiment_data()

        id_1 = persist_analysis(sqlite_engine, result_1, experiment_data=experiment_data)
        id_2 = persist_analysis(sqlite_engine, result_2, experiment_data=experiment_data)

        with Session(sqlite_engine) as session:
            posteriors_1 = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == id_1)
                .all()
            )
            posteriors_2 = (
                session.query(VariantPosterior)
                .filter(VariantPosterior.analysis_id == id_2)
                .all()
            )
            assert len(posteriors_1) == 2
            assert len(posteriors_2) == 2
