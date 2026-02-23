"""
Tests for pytyche.contracts — typed dataclass contracts.

TDD: Tests were written before production code.
"""

import dataclasses
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pytyche.contracts import (
    AnalysisResult,
    BetaPrior,
    ComparisonResult,
    ExperimentData,
    MonitoringRecommendation,
    RevenuePrior,
    SegmentResult,
    VariantData,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_visitors_df(n: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "visitor_id": [f"v{i}" for i in range(n)],
            "converted": rng.integers(0, 2, size=n).astype(bool),
            "revenue": rng.uniform(0, 100, size=n),
        }
    )


def make_variant_data(name: str = "control", n: int = 100) -> VariantData:
    visitors = make_visitors_df(n)
    return VariantData(
        name=name,
        visitors=visitors,
        n_visitors=n,
        n_conversions=int(visitors["converted"].sum()),
        total_revenue=float(visitors["revenue"].sum()),
    )


def make_lift_samples() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(0.05, 0.02, size=4000)


def make_comparison_result(
    variant_a: str = "control",
    variant_b: str = "treatment",
) -> ComparisonResult:
    lift_samples = make_lift_samples()
    pct_samples = lift_samples * 100
    dollar_samples = lift_samples * 500
    return ComparisonResult(
        variant_a=variant_a,
        variant_b=variant_b,
        method="compare_to_control",
        probability_positive=0.95,
        probability_meaningful=0.72,
        expected_loss_a=0.001,
        expected_loss_b=0.003,
        lift_samples=lift_samples,
        lift_ci_low=-0.01,
        lift_ci_high=0.11,
        lift_pct_samples=pct_samples,
        lift_dollar_samples=dollar_samples,
    )


def make_monitoring_recommendation() -> MonitoringRecommendation:
    return MonitoringRecommendation(
        recommendation="continue",
        expected_loss_control=0.002,
        expected_loss_treatment=0.004,
        probability_positive=0.85,
        probability_meaningful=0.60,
        thresholds={"meaningful_lift": 0.02, "max_loss": 0.01},
    )


# ---------------------------------------------------------------------------
# VariantData
# ---------------------------------------------------------------------------


class TestVariantData:
    def test_stores_name(self) -> None:
        vd = make_variant_data("control")
        assert vd.name == "control"

    def test_visitors_is_dataframe(self) -> None:
        vd = make_variant_data()
        assert isinstance(vd.visitors, pd.DataFrame)

    def test_stores_n_visitors(self) -> None:
        vd = make_variant_data(n=50)
        assert vd.n_visitors == 50

    def test_stores_n_conversions(self) -> None:
        visitors = make_visitors_df(20)
        expected = int(visitors["converted"].sum())
        vd = VariantData(
            name="t",
            visitors=visitors,
            n_visitors=20,
            n_conversions=expected,
            total_revenue=0.0,
        )
        assert vd.n_conversions == expected

    def test_stores_total_revenue(self) -> None:
        vd = make_variant_data()
        assert isinstance(vd.total_revenue, float)


# ---------------------------------------------------------------------------
# ExperimentData
# ---------------------------------------------------------------------------


class TestExperimentData:
    def test_stores_experiment_id(self) -> None:
        ed = ExperimentData(
            experiment_id="exp-001",
            metric="conversion_rate",
            variants=[make_variant_data()],
        )
        assert ed.experiment_id == "exp-001"

    def test_stores_metric(self) -> None:
        ed = ExperimentData(
            experiment_id="exp-001",
            metric="revenue_per_visitor",
            variants=[make_variant_data()],
        )
        assert ed.metric == "revenue_per_visitor"

    def test_stores_multiple_variants(self) -> None:
        control = make_variant_data("control")
        treatment = make_variant_data("treatment")
        ed = ExperimentData(
            experiment_id="exp-001",
            metric="conversion_rate",
            variants=[control, treatment],
        )
        assert len(ed.variants) == 2
        assert ed.variants[0].name == "control"
        assert ed.variants[1].name == "treatment"

    def test_ground_truth_defaults_to_none(self) -> None:
        ed = ExperimentData(
            experiment_id="exp-001",
            metric="conversion_rate",
            variants=[make_variant_data()],
        )
        assert ed.ground_truth is None

    def test_ground_truth_can_be_attached(self) -> None:
        gt: dict[str, Any] = {"true_lift": 0.05, "source": "simulation"}
        ed = ExperimentData(
            experiment_id="exp-001",
            metric="conversion_rate",
            variants=[make_variant_data()],
            ground_truth=gt,
        )
        assert ed.ground_truth == gt
        assert ed.ground_truth["true_lift"] == 0.05

    def test_ground_truth_is_dict_or_none(self) -> None:
        """ground_truth accepts arbitrary key/value metadata."""
        gt: dict[str, Any] = {
            "true_lift": 0.1,
            "sim_seed": 42,
            "notes": "synthetic dataset",
        }
        ed = ExperimentData(
            experiment_id="e",
            metric="m",
            variants=[make_variant_data()],
            ground_truth=gt,
        )
        assert ed.ground_truth is not None
        assert ed.ground_truth["sim_seed"] == 42


# ---------------------------------------------------------------------------
# ComparisonResult
# ---------------------------------------------------------------------------


class TestComparisonResult:
    def test_stores_variant_names(self) -> None:
        cr = make_comparison_result("control", "treatment")
        assert cr.variant_a == "control"
        assert cr.variant_b == "treatment"

    def test_stores_method(self) -> None:
        cr = make_comparison_result()
        assert cr.method == "compare_to_control"

    def test_best_of_rest_method_accepted(self) -> None:
        cr = ComparisonResult(
            variant_a="a",
            variant_b="b",
            method="best_of_rest",
            probability_positive=0.5,
            probability_meaningful=0.3,
            expected_loss_a=0.01,
            expected_loss_b=0.01,
            lift_samples=make_lift_samples(),
            lift_ci_low=-0.05,
            lift_ci_high=0.10,
            lift_pct_samples=make_lift_samples() * 100,
            lift_dollar_samples=make_lift_samples() * 200,
        )
        assert cr.method == "best_of_rest"

    def test_lift_samples_is_ndarray(self) -> None:
        cr = make_comparison_result()
        assert isinstance(cr.lift_samples, np.ndarray)

    def test_lift_pct_samples_is_ndarray(self) -> None:
        cr = make_comparison_result()
        assert isinstance(cr.lift_pct_samples, np.ndarray)

    def test_lift_dollar_samples_is_ndarray(self) -> None:
        cr = make_comparison_result()
        assert isinstance(cr.lift_dollar_samples, np.ndarray)

    def test_lift_ci_level_defaults_to_0_80(self) -> None:
        cr = make_comparison_result()
        assert cr.lift_ci_level == 0.80

    def test_lift_ci_level_can_be_set(self) -> None:
        cr = ComparisonResult(
            variant_a="a",
            variant_b="b",
            method="compare_to_control",
            probability_positive=0.9,
            probability_meaningful=0.7,
            expected_loss_a=0.001,
            expected_loss_b=0.002,
            lift_samples=make_lift_samples(),
            lift_ci_low=0.0,
            lift_ci_high=0.1,
            lift_ci_level=0.95,
            lift_pct_samples=make_lift_samples() * 100,
            lift_dollar_samples=make_lift_samples() * 300,
        )
        assert cr.lift_ci_level == 0.95

    def test_stores_probability_fields(self) -> None:
        cr = make_comparison_result()
        assert cr.probability_positive == 0.95
        assert cr.probability_meaningful == 0.72

    def test_stores_expected_loss_fields(self) -> None:
        cr = make_comparison_result()
        assert cr.expected_loss_a == 0.001
        assert cr.expected_loss_b == 0.003


# ---------------------------------------------------------------------------
# SegmentResult
# ---------------------------------------------------------------------------


class TestSegmentResult:
    def make_segment(self, **kwargs: Any) -> SegmentResult:
        defaults: dict[str, Any] = dict(
            description="mobile users",
            feature_rules={"device_type": "mobile"},
            gate_estimate=0.08,
            gate_ci_low=0.04,
            gate_ci_high=0.12,
            segment_size=300,
            segment_pct=0.30,
        )
        defaults.update(kwargs)
        return SegmentResult(**defaults)

    def test_stores_description(self) -> None:
        sr = self.make_segment(description="desktop users")
        assert sr.description == "desktop users"

    def test_stores_feature_rules(self) -> None:
        rules = {"device_type": "desktop", "country": "US"}
        sr = self.make_segment(feature_rules=rules)
        assert sr.feature_rules == rules

    def test_stores_gate_estimate(self) -> None:
        sr = self.make_segment(gate_estimate=0.12)
        assert sr.gate_estimate == 0.12

    def test_stores_ci_bounds(self) -> None:
        sr = self.make_segment(gate_ci_low=0.05, gate_ci_high=0.15)
        assert sr.gate_ci_low == 0.05
        assert sr.gate_ci_high == 0.15

    def test_stores_segment_size_and_pct(self) -> None:
        sr = self.make_segment(segment_size=500, segment_pct=0.5)
        assert sr.segment_size == 500
        assert sr.segment_pct == 0.5

    def test_optional_fields_default_to_none(self) -> None:
        sr = self.make_segment()
        assert sr.stability_score is None
        assert sr.sql_condition is None
        assert sr.experiment_id is None

    def test_optional_fields_can_be_set(self) -> None:
        sr = self.make_segment(
            stability_score=0.87,
            sql_condition="device_type = 'mobile'",
            experiment_id="exp-001",
        )
        assert sr.stability_score == 0.87
        assert sr.sql_condition == "device_type = 'mobile'"
        assert sr.experiment_id == "exp-001"


# ---------------------------------------------------------------------------
# MonitoringRecommendation
# ---------------------------------------------------------------------------


class TestMonitoringRecommendation:
    def test_stores_ship_recommendation(self) -> None:
        mr = MonitoringRecommendation(
            recommendation="ship",
            expected_loss_control=0.001,
            expected_loss_treatment=0.002,
            probability_positive=0.97,
            probability_meaningful=0.90,
            thresholds={},
        )
        assert mr.recommendation == "ship"

    def test_stores_stop_recommendation(self) -> None:
        mr = MonitoringRecommendation(
            recommendation="stop",
            expected_loss_control=0.05,
            expected_loss_treatment=0.001,
            probability_positive=0.10,
            probability_meaningful=0.05,
            thresholds={"max_loss": 0.01},
        )
        assert mr.recommendation == "stop"

    def test_stores_continue_recommendation(self) -> None:
        mr = make_monitoring_recommendation()
        assert mr.recommendation == "continue"

    def test_stores_expected_loss_fields(self) -> None:
        mr = make_monitoring_recommendation()
        assert mr.expected_loss_control == 0.002
        assert mr.expected_loss_treatment == 0.004

    def test_stores_probability_fields(self) -> None:
        mr = make_monitoring_recommendation()
        assert mr.probability_positive == 0.85
        assert mr.probability_meaningful == 0.60

    def test_stores_thresholds_dict(self) -> None:
        thresholds = {"meaningful_lift": 0.02, "max_loss": 0.01}
        mr = make_monitoring_recommendation()
        assert mr.thresholds == thresholds


# ---------------------------------------------------------------------------
# AnalysisResult
# ---------------------------------------------------------------------------


class TestAnalysisResult:
    """
    AnalysisResult holds ArviZ InferenceData. We test field presence and
    defaults without importing ArviZ (which may not be installed in all
    environments). We use a sentinel object to represent InferenceData.
    """

    def make_result(self, **kwargs: Any) -> AnalysisResult:
        # Use a plain object as a stand-in for ArviZ InferenceData.
        # The dataclass must accept any value for the inference_data field
        # because we are not constraining it at runtime — only via annotation.
        sentinel = object()
        defaults: dict[str, Any] = dict(
            experiment_id="exp-001",
            metric="conversion_rate",
            inference_data=sentinel,
            comparisons=[make_comparison_result()],
            monitoring=make_monitoring_recommendation(),
            analyzed_at=datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc),
        )
        defaults.update(kwargs)
        return AnalysisResult(**defaults)

    def test_stores_experiment_id(self) -> None:
        ar = self.make_result(experiment_id="exp-007")
        assert ar.experiment_id == "exp-007"

    def test_stores_metric(self) -> None:
        ar = self.make_result(metric="revenue_per_visitor")
        assert ar.metric == "revenue_per_visitor"

    def test_stores_inference_data(self) -> None:
        sentinel = object()
        ar = self.make_result(inference_data=sentinel)
        assert ar.inference_data is sentinel

    def test_stores_comparisons_list(self) -> None:
        comps = [make_comparison_result("control", "t1"), make_comparison_result("control", "t2")]
        ar = self.make_result(comparisons=comps)
        assert len(ar.comparisons) == 2

    def test_stores_monitoring_recommendation(self) -> None:
        mr = make_monitoring_recommendation()
        ar = self.make_result(monitoring=mr)
        assert ar.monitoring is mr

    def test_hte_segments_defaults_to_none(self) -> None:
        ar = self.make_result()
        assert ar.hte_segments is None

    def test_hte_segments_can_be_set(self) -> None:
        seg = SegmentResult(
            description="mobile",
            feature_rules={"device": "mobile"},
            gate_estimate=0.05,
            gate_ci_low=0.02,
            gate_ci_high=0.08,
            segment_size=200,
            segment_pct=0.20,
        )
        ar = self.make_result(hte_segments=[seg])
        assert ar.hte_segments is not None
        assert len(ar.hte_segments) == 1
        assert ar.hte_segments[0].description == "mobile"

    def test_stores_analyzed_at_datetime(self) -> None:
        ts = datetime(2024, 6, 1, 9, 30, 0, tzinfo=timezone.utc)
        ar = self.make_result(analyzed_at=ts)
        assert ar.analyzed_at == ts


# ---------------------------------------------------------------------------
# BetaPrior
# ---------------------------------------------------------------------------


class TestBetaPrior:
    def test_stores_a_and_b(self) -> None:
        bp = BetaPrior(a=1.0, b=1.0)
        assert bp.a == 1.0
        assert bp.b == 1.0

    def test_fields_are_floats(self) -> None:
        bp = BetaPrior(a=2.5, b=3.7)
        assert isinstance(bp.a, float)
        assert isinstance(bp.b, float)

    def test_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(BetaPrior)


# ---------------------------------------------------------------------------
# RevenuePrior
# ---------------------------------------------------------------------------


class TestRevenuePrior:
    def test_stores_all_fields(self) -> None:
        rp = RevenuePrior(
            psi_a=5.0,
            psi_b=95.0,
            mu_mean=50.0,
            mu_sd=30.0,
            sigma_sd=20.0,
        )
        assert rp.psi_a == 5.0
        assert rp.psi_b == 95.0
        assert rp.mu_mean == 50.0
        assert rp.mu_sd == 30.0
        assert rp.sigma_sd == 20.0

    def test_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(RevenuePrior)


# ---------------------------------------------------------------------------
# Serialization round-trip (dataclass → dict → dataclass)
# ---------------------------------------------------------------------------


class TestSerializationRoundTrip:
    """
    Verify that all dataclasses can be converted to dicts and reconstructed.
    This validates that there are no non-serializable required fields hiding
    in the dataclass structure (aside from ndarray/DataFrame which need
    special handling — we verify field access, not JSON serialization).
    """

    def test_variant_data_roundtrip(self) -> None:
        original = make_variant_data("control", 30)
        as_dict = dataclasses.asdict(original, dict_factory=dict)
        # DataFrame is converted to a list-of-dicts by asdict — just verify
        # the key is present and name survived.
        assert as_dict["name"] == "control"
        assert as_dict["n_visitors"] == 30

    def test_experiment_data_roundtrip_without_ground_truth(self) -> None:
        original = ExperimentData(
            experiment_id="exp-rt-001",
            metric="conversion_rate",
            variants=[make_variant_data("control")],
        )
        as_dict = dataclasses.asdict(original, dict_factory=dict)
        reconstructed = ExperimentData(
            experiment_id=as_dict["experiment_id"],
            metric=as_dict["metric"],
            variants=[make_variant_data("control")],
            ground_truth=as_dict["ground_truth"],
        )
        assert reconstructed.experiment_id == original.experiment_id
        assert reconstructed.metric == original.metric
        assert reconstructed.ground_truth is None

    def test_experiment_data_roundtrip_with_ground_truth(self) -> None:
        gt: dict[str, Any] = {"true_lift": 0.05, "seed": 99}
        original = ExperimentData(
            experiment_id="exp-rt-002",
            metric="revenue",
            variants=[make_variant_data()],
            ground_truth=gt,
        )
        as_dict = dataclasses.asdict(original, dict_factory=dict)
        assert as_dict["ground_truth"] == gt

        reconstructed = ExperimentData(
            experiment_id=as_dict["experiment_id"],
            metric=as_dict["metric"],
            variants=[make_variant_data()],
            ground_truth=as_dict["ground_truth"],
        )
        assert reconstructed.ground_truth == gt
        assert reconstructed.ground_truth["true_lift"] == 0.05

    def test_beta_prior_roundtrip(self) -> None:
        original = BetaPrior(a=1.0, b=2.0)
        as_dict = dataclasses.asdict(original)
        reconstructed = BetaPrior(**as_dict)
        assert reconstructed.a == original.a
        assert reconstructed.b == original.b

    def test_revenue_prior_roundtrip(self) -> None:
        original = RevenuePrior(
            psi_a=3.0,
            psi_b=97.0,
            mu_mean=45.0,
            mu_sd=25.0,
            sigma_sd=15.0,
        )
        as_dict = dataclasses.asdict(original)
        reconstructed = RevenuePrior(**as_dict)
        assert reconstructed.psi_a == original.psi_a
        assert reconstructed.psi_b == original.psi_b
        assert reconstructed.mu_mean == original.mu_mean
        assert reconstructed.mu_sd == original.mu_sd
        assert reconstructed.sigma_sd == original.sigma_sd

    def test_monitoring_recommendation_roundtrip(self) -> None:
        original = make_monitoring_recommendation()
        as_dict = dataclasses.asdict(original)
        reconstructed = MonitoringRecommendation(**as_dict)
        assert reconstructed.recommendation == original.recommendation
        assert reconstructed.probability_positive == original.probability_positive
        assert reconstructed.thresholds == original.thresholds

    def test_segment_result_roundtrip(self) -> None:
        original = SegmentResult(
            description="new users",
            feature_rules={"user_age": "new"},
            gate_estimate=0.06,
            gate_ci_low=0.02,
            gate_ci_high=0.10,
            segment_size=150,
            segment_pct=0.15,
            stability_score=0.92,
            sql_condition="user_age = 'new'",
            experiment_id="exp-rt-003",
        )
        as_dict = dataclasses.asdict(original)
        reconstructed = SegmentResult(**as_dict)
        assert reconstructed.description == original.description
        assert reconstructed.feature_rules == original.feature_rules
        assert reconstructed.stability_score == original.stability_score
        assert reconstructed.sql_condition == original.sql_condition
        assert reconstructed.experiment_id == original.experiment_id
