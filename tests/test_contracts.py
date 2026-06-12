"""Tests for v2 contract types.

Pure unit logic — no MCMC, no ML, no statistical markers needed.
Tests verify frozen semantics, post_init validation, naming conventions,
and structural invariants.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from pytyche.contracts import (
    VISITOR_SCHEMA,
    AlignedVisitorArray,
    AnalysisResult,
    BetweenRule,
    CalibrationBundle,
    CalibrationRecord,
    CalibrationTruth,
    ClaimLevel,
    ComparisonResult,
    ComparisonRule,
    Decision,
    DiagnosticsBundle,
    DiscoveredSegment,
    DiscoveryProvenance,
    EqRule,
    InRule,
    MetricFamily,
    ObservedExperimentData,
    RecommendationSummary,
    RegisteredSegment,
    SegmentRule,
    VariantData,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_visitor_df(
    variant_name: str,
    n: int = 100,
    experiment_id: str = "exp-1",
    conversion_rate: float = 0.1,
    mean_revenue: float = 50.0,
) -> pd.DataFrame:
    """Create a valid visitor DataFrame conforming to VISITOR_SCHEMA."""
    rng = np.random.default_rng(42)
    converted = rng.random(n) < conversion_rate
    revenue = np.where(converted, rng.exponential(mean_revenue, n), 0.0)
    return pd.DataFrame({
        "visitor_id": [f"{variant_name}_v{i}" for i in range(n)],
        "experiment_id": experiment_id,
        "variant": variant_name,
        "converted": converted,
        "revenue": revenue,
        "orders_count": np.where(converted, 1, 0).astype(np.int64),
        "sessions_count": rng.integers(1, 5, size=n),
    })


def _make_variant(name: str = "control", n: int = 100) -> VariantData:
    """Create a valid VariantData."""
    df = _make_visitor_df(name, n=n)
    return VariantData(
        name=name,
        visitors=df,
        n_visitors=len(df),
        n_conversions=int(df["converted"].sum()),
        total_revenue=float(df["revenue"].sum()),
    )


def _make_observed(
    experiment_id: str = "exp-1",
    metric: str = "revenue_per_visitor",
) -> ObservedExperimentData:
    """Create a valid ObservedExperimentData with two variants."""
    return ObservedExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=[_make_variant("control"), _make_variant("treatment")],
    )


def _make_cate(n_visitors: int = 200, effect: float = 0.05) -> AlignedVisitorArray:
    """Create a uniform CATE array for test construction."""
    return AlignedVisitorArray(
        values=np.full(n_visitors, effect), n_visitors=n_visitors
    )


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------


class TestEnums:
    def test_metric_family_values(self):
        assert MetricFamily.BINARY.value == "binary"
        assert MetricFamily.HURDLE_REAL.value == "hurdle_real"
        assert MetricFamily.REAL.value == "real"

    def test_decision_values(self):
        assert Decision.SHIP.value == "ship"
        assert Decision.CONTINUE.value == "continue"
        assert Decision.STOP.value == "stop"

    def test_claim_level_values(self):
        assert ClaimLevel.EXPLORATORY.value == "exploratory"
        assert ClaimLevel.HONEST_ESTIMATE.value == "honest_estimate"
        assert ClaimLevel.CONFIRMED.value == "confirmed"

    def test_enums_are_str_enum(self):
        """str enums support string operations via .value."""
        assert ClaimLevel.EXPLORATORY.value == "exploratory"
        assert Decision.SHIP.value == "ship"
        # str() comparison works for equality checks
        assert ClaimLevel.EXPLORATORY == "exploratory"
        assert Decision.SHIP == "ship"


# ---------------------------------------------------------------------------
# Rule algebra tests
# ---------------------------------------------------------------------------


class TestRuleAlgebra:
    def test_eq_rule_frozen(self):
        rule = EqRule("segment", "loyal")
        assert rule.feature == "segment"
        assert rule.value == "loyal"
        with pytest.raises(AttributeError):
            rule.feature = "other"  # type: ignore[misc]

    def test_in_rule(self):
        rule = InRule("device", ("mobile", "tablet"))
        assert rule.feature == "device"
        assert rule.values == ("mobile", "tablet")

    def test_comparison_rule(self):
        rule = ComparisonRule("age", "gt", 35.0)
        assert rule.feature == "age"
        assert rule.operator == "gt"
        assert rule.threshold == 35.0

    def test_between_rule(self):
        rule = BetweenRule("spend", 10.0, 100.0)
        assert rule.feature == "spend"
        assert rule.low == 10.0
        assert rule.high == 100.0

    def test_between_rule_rejects_inverted_range(self):
        with pytest.raises(ValueError, match="low.*must be <= high"):
            BetweenRule("spend", 100.0, 10.0)

    def test_between_rule_equal_bounds(self):
        """Equal bounds are valid — represents a point value."""
        rule = BetweenRule("spend", 50.0, 50.0)
        assert rule.low == rule.high

    def test_rules_are_hashable(self):
        """Frozen dataclasses are hashable — needed for set operations."""
        rules = {
            EqRule("a", "x"),
            InRule("b", ("y",)),
            ComparisonRule("c", "gt", 1.0),
            BetweenRule("d", 0.0, 1.0),
        }
        assert len(rules) == 4


class TestSegmentRule:
    def test_basic_construction(self):
        rule = SegmentRule(
            description="Mobile users",
            clauses=(EqRule("device", "mobile"),),
        )
        assert rule.description == "Mobile users"
        assert len(rule.clauses) == 1

    def test_empty_clauses_is_the_catch_all_rule(self):
        """clauses=() is the catch-all rule matching every visitor —
        produced by fit_policy_tree for a root-only (single-leaf) tree.
        apply_rule's AND-fold over zero clauses is vacuously all-True."""
        rule = SegmentRule(description="all visitors", clauses=())
        assert rule.clauses == ()

    def test_canonical_sort_by_feature(self):
        """Clauses are sorted by feature name for deterministic equality."""
        rule = SegmentRule(
            description="test",
            clauses=(
                EqRule("device", "mobile"),
                ComparisonRule("age", "gt", 25.0),
            ),
        )
        # "age" sorts before "device"
        assert rule.clauses[0].feature == "age"
        assert rule.clauses[1].feature == "device"

    def test_already_sorted_clauses_unchanged(self):
        clauses = (
            ComparisonRule("age", "gt", 25.0),
            EqRule("device", "mobile"),
        )
        rule = SegmentRule(description="test", clauses=clauses)
        assert rule.clauses == clauses

    def test_same_feature_deterministic_sort(self):
        """Same-feature clauses get a stable secondary sort by type + repr."""
        rule = SegmentRule(
            description="test",
            clauses=(
                ComparisonRule("age", "lte", 65.0),
                ComparisonRule("age", "gt", 18.0),
            ),
        )
        # Both have feature="age", secondary sort by type (same) then repr.
        # ComparisonRule(..., 'gt', 18.0) < ComparisonRule(..., 'lte', 65.0)
        assert rule.clauses[0].operator == "gt"
        assert rule.clauses[1].operator == "lte"

    def test_segment_rule_hashable(self):
        rule1 = SegmentRule(
            description="test",
            clauses=(EqRule("device", "mobile"),),
        )
        rule2 = SegmentRule(
            description="test",
            clauses=(EqRule("device", "mobile"),),
        )
        assert rule1 == rule2
        assert hash(rule1) == hash(rule2)


# ---------------------------------------------------------------------------
# Segment lifecycle tests
# ---------------------------------------------------------------------------


class TestDiscoveredSegment:
    def test_construction(self):
        seg = DiscoveredSegment(
            id=3,
            rule=SegmentRule("High-value mobile", (EqRule("device", "mobile"),)),
            gate_estimate=0.05,
            gate_ci=(0.02, 0.08),
            population_share=0.25,
            stability_score=0.85,
            arm_best_probabilities={"control": 0.25, "treatment": 0.75},
        )
        assert seg.id == 3
        assert seg.gate_estimate == 0.05
        assert seg.population_share == 0.25
        assert seg.stability_score == 0.85
        assert seg.arm_best_probabilities == {"control": 0.25, "treatment": 0.75}

    def test_has_contract_version(self):
        assert DiscoveredSegment.CONTRACT_VERSION == 2


class TestRegisteredSegment:
    def test_with_provenance(self):
        prov = DiscoveryProvenance(
            gate_estimate=0.05,
            stability_score=0.85,
            population_share=0.25,
            discovered_at=datetime(2026, 1, 15),
        )
        seg = RegisteredSegment(
            key="high_value_mobile",
            rule=SegmentRule("High-value mobile", (EqRule("device", "mobile"),)),
            provenance=prov,
            lifecycle="registered",
        )
        assert seg.key == "high_value_mobile"
        assert seg.provenance is not None
        assert seg.lifecycle == "registered"

    def test_manual_segment_no_provenance(self):
        seg = RegisteredSegment(
            key="returning_customers",
            rule=SegmentRule("Returning", (EqRule("lifecycle", "returning"),)),
            provenance=None,
            lifecycle="deployed",
        )
        assert seg.provenance is None


# ---------------------------------------------------------------------------
# VariantData tests
# ---------------------------------------------------------------------------


class TestVariantData:
    def test_valid_construction(self):
        v = _make_variant("control", n=50)
        assert v.name == "control"
        assert v.n_visitors == 50

    def test_length_mismatch_rejected(self):
        df = _make_visitor_df("control", n=50)
        with pytest.raises(ValueError, match="len.*!= n_visitors"):
            VariantData(
                name="control",
                visitors=df,
                n_visitors=999,  # wrong
                n_conversions=0,
                total_revenue=0.0,
            )

    def test_frozen(self):
        v = _make_variant()
        with pytest.raises(AttributeError):
            v.name = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ObservedExperimentData tests
# ---------------------------------------------------------------------------


class TestObservedExperimentData:
    def test_valid_construction(self):
        data = _make_observed()
        assert data.experiment_id == "exp-1"
        assert len(data.variants) == 2

    def test_no_truth_field(self):
        """The whole point — observed data structurally cannot carry truth."""
        data = _make_observed()
        assert not hasattr(data, "ground_truth")
        assert not hasattr(data, "truth")

    def test_fewer_than_two_variants_rejected(self):
        with pytest.raises(ValueError, match="at least 2 variants"):
            ObservedExperimentData(
                experiment_id="exp-1",
                metric="conversion_rate",
                variants=[_make_variant("control")],
            )

    def test_duplicate_variant_names_rejected(self):
        with pytest.raises(ValueError, match="Duplicate variant names"):
            ObservedExperimentData(
                experiment_id="exp-1",
                metric="conversion_rate",
                variants=[_make_variant("control"), _make_variant("control")],
            )

    def test_has_contract_version(self):
        assert ObservedExperimentData.CONTRACT_VERSION == 1


# ---------------------------------------------------------------------------
# AlignedVisitorArray tests
# ---------------------------------------------------------------------------


class TestAlignedVisitorArray:
    def test_valid_construction(self):
        arr = AlignedVisitorArray(
            values=np.arange(100, dtype=float),
            n_visitors=100,
        )
        assert len(arr.values) == 100

    def test_misaligned_rejected(self):
        with pytest.raises(ValueError, match="len.*!= n_visitors"):
            AlignedVisitorArray(
                values=np.arange(50, dtype=float),
                n_visitors=100,
            )

    def test_non_1d_rejected(self):
        """Contract means scalar-per-visitor; 2-D arrays are invalid."""
        with pytest.raises(ValueError, match="must be 1-D"):
            AlignedVisitorArray(
                values=np.zeros((10, 3)),
                n_visitors=10,
            )

    def test_frozen(self):
        arr = AlignedVisitorArray(
            values=np.arange(10, dtype=float),
            n_visitors=10,
        )
        with pytest.raises(AttributeError):
            arr.n_visitors = 5  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ComparisonResult tests — agent-proof naming
# ---------------------------------------------------------------------------


class TestComparisonResult:
    def test_role_based_naming(self):
        """Verify baseline/comparison naming — NOT variant_a/variant_b."""
        cr = ComparisonResult(
            baseline="control",
            comparison="treatment",
            method="compare_to_control",
            probability_positive=0.95,
            probability_better=0.90,
            probability_harmful=0.01,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.05,
            expected_loss_samples_baseline=np.zeros(100),
            expected_loss_samples_comparison=np.zeros(100),
            lift_samples=np.random.default_rng(42).normal(0.05, 0.02, 100),
            lift_unit="dollar",
            lift_ci=(0.01, 0.09),
        )
        assert cr.baseline == "control"
        assert cr.comparison == "treatment"
        # No positional a/b fields
        assert not hasattr(cr, "variant_a")
        assert not hasattr(cr, "variant_b")
        assert not hasattr(cr, "expected_loss_a")
        assert not hasattr(cr, "expected_loss_b")

    def test_lift_unit_disambiguation(self):
        """Single lift_samples field (always absolute) + lift_unit display hint."""
        cr = ComparisonResult(
            baseline="control",
            comparison="treatment",
            method="compare_to_control",
            probability_positive=0.95,
            probability_better=0.90,
            probability_harmful=0.01,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.05,
            expected_loss_samples_baseline=np.zeros(10),
            expected_loss_samples_comparison=np.zeros(10),
            lift_samples=np.ones(10) * 5.0,
            lift_unit="pct",
            lift_ci=(2.0, 8.0),
        )
        assert cr.lift_unit == "pct"
        assert not hasattr(cr, "lift_pct_samples")
        assert not hasattr(cr, "lift_dollar_samples")


# ---------------------------------------------------------------------------
# RecommendationSummary tests
# ---------------------------------------------------------------------------


class TestRecommendationSummary:
    def test_uses_decision_enum(self):
        rec = RecommendationSummary(
            treatment="promo",
            decision=Decision.SHIP,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.05,
            probability_positive=0.95,
            probability_better=0.90,
            probability_harmful=0.01,
            thresholds={"expected_loss_tolerance": 0.005},
        )
        assert rec.decision == Decision.SHIP
        assert rec.decision.value == "ship"

    def test_expected_value_of_one_more_round_field_exists(self):
        """Extended shape (pytyche-l2-power-user-api): the decision-theoretic
        value-of-information field is part of the inventory."""
        names = {f.name for f in dataclasses.fields(RecommendationSummary)}
        assert "expected_value_of_one_more_round" in names


# ---------------------------------------------------------------------------
# AnalysisResult tests
# ---------------------------------------------------------------------------


class TestAnalysisResult:
    @staticmethod
    def _make_result(**overrides):
        """Build an AnalysisResult in the v0.2 pinned shape (lean Comparison
        entries, non-optional segments list, raw ndarray cate_per_visitor,
        posterior backing the is_calibrated property)."""
        from pytyche.bcf.config import BinaryBCFResult
        from pytyche.contracts import Comparison

        posterior = BinaryBCFResult(
            mu_samples=np.zeros((4, 8), dtype=np.float32),
            tau_samples=np.zeros((4, 8), dtype=np.float32),
            wall_clock_seconds=0.0,
        )
        kwargs = {
            "experiment_id": "exp-1",
            "metric": "revenue_per_visitor",
            "comparisons": [
                Comparison(
                    treatment="treatment",
                    probability_positive=0.95,
                    lift_estimate=0.05,
                    lift_ci=(0.01, 0.09),
                )
            ],
            "segments": [],
            "recommendation": RecommendationSummary(
            treatment="promo",
                decision=Decision.CONTINUE,
                expected_loss_baseline=0.01,
                expected_loss_comparison=0.02,
                probability_positive=0.6,
                probability_better=0.4,
                probability_harmful=0.05,
                thresholds={},
            ),
            "cate_per_visitor": np.zeros(4, dtype=np.float64),
            "analyzed_at": datetime(2026, 2, 26),
            "posterior": posterior,
        }
        kwargs.update(overrides)
        return AnalysisResult(**kwargs)

    def test_no_inference_data_field(self):
        """InferenceData lives in DiagnosticsBundle, not AnalysisResult."""
        result = self._make_result()
        assert not hasattr(result, "inference_data")

    def test_segments_is_required_and_may_be_empty(self):
        """segments is non-optional in the v0.2 shape — an empty list, never
        None."""
        result = self._make_result()
        assert result.segments == []

    def test_cate_per_visitor_is_raw_ndarray(self):
        result = self._make_result()
        assert isinstance(result.cate_per_visitor, np.ndarray)

    def test_has_contract_version(self):
        assert AnalysisResult.CONTRACT_VERSION == 2


# ---------------------------------------------------------------------------
# DiagnosticsBundle tests
# ---------------------------------------------------------------------------


class TestDiagnosticsBundle:
    def test_is_named_tuple(self):
        """DiagnosticsBundle should be a NamedTuple for transparent unpacking."""
        assert issubclass(DiagnosticsBundle, tuple)
        assert hasattr(DiagnosticsBundle, "_fields")
        assert DiagnosticsBundle._fields == ("inference_data",)


# ---------------------------------------------------------------------------
# Truth boundary tests
# ---------------------------------------------------------------------------


class TestCalibrationTruth:
    def test_construction(self):
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family=MetricFamily.HURDLE_REAL,
            effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            cate_per_visitor=_make_cate(effect=0.05),
        )
        assert truth.effect == 0.05
        assert truth.metric_family == MetricFamily.HURDLE_REAL

    def test_metric_family_is_typed_enum(self):
        """metric_family is MetricFamily, not bare string."""
        truth = CalibrationTruth(
            effect=0.01,
            metric_id="conversion_rate",
            metric_family=MetricFamily.BINARY,
            effect_components={"conv_effect": 0.01},
            cate_per_visitor=_make_cate(effect=0.01),
        )
        assert isinstance(truth.metric_family, MetricFamily)

    def test_has_contract_version(self):
        assert CalibrationTruth.CONTRACT_VERSION == 2

    def test_calibration_truth_k2_legacy_fields_unchanged(self) -> None:
        """K=2 hurdle CalibrationTruth with legacy paired fields still constructs;
        the three new K-arm list fields default to None."""
        n = 200
        cate = _make_cate(n_visitors=n, effect=0.05)
        arm_field = AlignedVisitorArray(values=np.full(n, 0.3), n_visitors=n)
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family=MetricFamily.HURDLE_REAL,
            effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            cate_per_visitor=cate,
            p0_per_visitor=arm_field,
            p1_per_visitor=arm_field,
            m0_per_visitor=arm_field,
            m1_per_visitor=arm_field,
        )
        assert truth.contrast_cate_per_visitor is None
        assert truth.p_per_visitor is None
        assert truth.m_per_visitor is None

    def test_calibration_truth_k3_per_contrast_and_per_arm_lists(self) -> None:
        """K=3 CalibrationTruth: cate_per_visitor=None, contrast_cate_per_visitor
        has length K-1=2, p_per_visitor/m_per_visitor have length K=3;
        all legacy 1-D paired arm fields are None."""
        n = 4
        arr = AlignedVisitorArray(values=np.array([0.1, 0.2, 0.3, 0.4]), n_visitors=n)

        truth = CalibrationTruth(
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family=MetricFamily.HURDLE_REAL,
            effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            cate_per_visitor=None,
            contrast_cate_per_visitor=[arr, arr],
            p_per_visitor=[arr, arr, arr],
            m_per_visitor=[arr, arr, arr],
        )
        assert len(truth.contrast_cate_per_visitor) == 2  # type: ignore[arg-type]
        assert len(truth.p_per_visitor) == 3  # type: ignore[arg-type]
        assert len(truth.m_per_visitor) == 3  # type: ignore[arg-type]
        # Legacy paired arm fields default to None at K≥3
        assert truth.p0_per_visitor is None
        assert truth.p1_per_visitor is None
        assert truth.m0_per_visitor is None
        assert truth.m1_per_visitor is None

    def test_calibration_truth_new_fields_are_keyword_only(self) -> None:
        """contrast_cate_per_visitor, p_per_visitor, and m_per_visitor
        are keyword-only parameters on CalibrationTruth."""
        import inspect
        sig = inspect.signature(CalibrationTruth)
        for field_name in ("contrast_cate_per_visitor", "p_per_visitor", "m_per_visitor"):
            assert field_name in sig.parameters, (
                f"Expected field {field_name!r} in CalibrationTruth signature"
            )
            param = sig.parameters[field_name]
            assert param.kind == inspect.Parameter.KEYWORD_ONLY, (
                f"Expected {field_name!r} to be KEYWORD_ONLY, "
                f"got {param.kind!r}"
            )


class TestCalibrationBundle:
    def test_unpackable(self):
        observed = _make_observed()
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family=MetricFamily.HURDLE_REAL,
            effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            cate_per_visitor=_make_cate(effect=0.05),
        )
        bundle = CalibrationBundle(observed=observed, truth=truth)

        # Unpack like a tuple
        obs, tru = bundle
        assert obs is observed
        assert tru is truth

    def test_is_named_tuple(self):
        assert issubclass(CalibrationBundle, tuple)
        assert CalibrationBundle._fields == ("observed", "truth")


# ---------------------------------------------------------------------------
# CalibrationRecord tests
# ---------------------------------------------------------------------------


class TestCalibrationRecord:
    def test_uses_typed_enums(self):
        """All enum fields use typed enums, not bare strings."""
        record = CalibrationRecord(
            scenario_id="scenario-1",
            seed=42,
            analysis_mode=ClaimLevel.HONEST_ESTIMATE,
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family=MetricFamily.HURDLE_REAL,
            effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            estimator_id="hurdle_lognormal",
            estimated_lift=0.048,
            ci_low=0.01,
            ci_high=0.09,
            ci_level=0.80,
            probability_positive=0.95,
            probability_better=0.90,
            probability_harmful=0.02,
            expected_loss_baseline=0.001,
            expected_loss_comparison=0.05,
            decision=Decision.SHIP,
            oracle_decision=Decision.SHIP,
            decision_correct=True,
            regret=None,
        )
        assert isinstance(record.analysis_mode, ClaimLevel)
        assert isinstance(record.metric_family, MetricFamily)
        assert isinstance(record.decision, Decision)

    def test_no_positional_naming(self):
        """No _a/_b fields — uses baseline/comparison role names."""
        record = CalibrationRecord(
            scenario_id="s1",
            seed=1,
            analysis_mode=ClaimLevel.EXPLORATORY,
            effect=0.01,
            metric_id="conversion_rate",
            metric_family=MetricFamily.BINARY,
            effect_components={"conv_effect": 0.01},
            estimator_id="binary",
            estimated_lift=0.012,
            ci_low=-0.005,
            ci_high=0.03,
            ci_level=0.80,
            probability_positive=0.8,
            probability_better=0.6,
            probability_harmful=0.1,
            expected_loss_baseline=0.002,
            expected_loss_comparison=0.008,
            decision=Decision.CONTINUE,
            oracle_decision=Decision.CONTINUE,
            decision_correct=None,
            regret=None,
        )
        assert not hasattr(record, "expected_loss")  # ambiguous scalar
        assert hasattr(record, "expected_loss_baseline")
        assert hasattr(record, "expected_loss_comparison")

    def test_has_contract_version(self):
        assert CalibrationRecord.CONTRACT_VERSION == 1


# ---------------------------------------------------------------------------
# VISITOR_SCHEMA tests
# ---------------------------------------------------------------------------


class TestVisitorSchema:
    def test_required_columns(self):
        assert "visitor_id" in VISITOR_SCHEMA
        assert "experiment_id" in VISITOR_SCHEMA
        assert "variant" in VISITOR_SCHEMA
        assert "converted" in VISITOR_SCHEMA
        assert "revenue" in VISITOR_SCHEMA
        assert "orders_count" in VISITOR_SCHEMA
        assert "sessions_count" in VISITOR_SCHEMA

    def test_column_count(self):
        assert len(VISITOR_SCHEMA) == 7
