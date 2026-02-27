"""Tests for v2 summarizer.

Pure unit logic — no MCMC, no ML.  Uses hand-constructed
ObservedExperimentData with known values for exact assertions.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from tests.conftest import EXACT, TIGHT

from pytyche.v2.contracts import (
    BetweenRule,
    ComparisonRule,
    EqRule,
    InRule,
    ObservedExperimentData,
    SegmentRule,
    VariantData,
)
from pytyche.v2.summarize import (
    EmpiricalSummary,
    LiftSummary,
    SegmentSummary,
    VariantSummary,
    apply_rule,
    summarize_hurdle_components,
    summarize_v2,
)
from pytyche.v2.validation import SchemaViolation


# ---------------------------------------------------------------------------
# Helpers — hand-constructed data
# ---------------------------------------------------------------------------


def _make_df(
    variant_name: str,
    converted: list[bool],
    revenue: list[float],
    experiment_id: str = "test-exp",
    extra_cols: dict | None = None,
) -> pd.DataFrame:
    """Build a visitor DataFrame from explicit values."""
    n = len(converted)
    data: dict = {
        "visitor_id": [f"{variant_name}-v{i}" for i in range(n)],
        "experiment_id": experiment_id,
        "variant": variant_name,
        "converted": pd.array(converted, dtype="bool"),
        "revenue": pd.array(revenue, dtype="float64"),
        "orders_count": pd.array(
            [int(c) for c in converted], dtype="int64"
        ),
        "sessions_count": pd.array([1] * n, dtype="int64"),
    }
    if extra_cols:
        data.update(extra_cols)
    return pd.DataFrame(data)


def _make_variant(
    name: str,
    converted: list[bool],
    revenue: list[float],
    extra_cols: dict | None = None,
) -> VariantData:
    df = _make_df(name, converted, revenue, extra_cols=extra_cols)
    return VariantData(
        name=name,
        visitors=df,
        n_visitors=len(df),
        n_conversions=int(df["converted"].sum()),
        total_revenue=float(df["revenue"].sum()),
    )


def _make_observed(
    control_converted: list[bool],
    control_revenue: list[float],
    treatment_converted: list[bool],
    treatment_revenue: list[float],
    metric: str = "conversion_rate",
    extra_cols: dict | None = None,
) -> ObservedExperimentData:
    return ObservedExperimentData(
        experiment_id="test-exp",
        metric=metric,
        variants=[
            _make_variant("control", control_converted, control_revenue, extra_cols),
            _make_variant("treatment", treatment_converted, treatment_revenue, extra_cols),
        ],
    )


# ---------------------------------------------------------------------------
# apply_rule tests
# ---------------------------------------------------------------------------


class TestApplyRuleEq:
    def test_eq_match(self):
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"segment": ["a", "b"]})
        rule = SegmentRule("Seg A", (EqRule("segment", "a"),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False]

    def test_eq_no_match(self):
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"segment": ["a", "b"]})
        rule = SegmentRule("Seg C", (EqRule("segment", "c"),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [False, False]


class TestApplyRuleIn:
    def test_in_match(self):
        df = _make_df("control", [True, False, True], [10.0, 0.0, 5.0],
                       extra_cols={"device": ["mobile", "desktop", "tablet"]})
        rule = SegmentRule("Mobile/tablet", (InRule("device", ("mobile", "tablet")),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False, True]


class TestApplyRuleComparison:
    def test_gt(self):
        df = _make_df("control", [True, False, True], [10.0, 0.0, 5.0],
                       extra_cols={"score": pd.array([1.0, 5.0, 10.0], dtype="float64")})
        rule = SegmentRule("High score", (ComparisonRule("score", "gt", 5.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [False, False, True]

    def test_gte(self):
        df = _make_df("control", [True, False, True], [10.0, 0.0, 5.0],
                       extra_cols={"score": pd.array([1.0, 5.0, 10.0], dtype="float64")})
        rule = SegmentRule("Score >= 5", (ComparisonRule("score", "gte", 5.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [False, True, True]

    def test_lt(self):
        df = _make_df("control", [True, False, True], [10.0, 0.0, 5.0],
                       extra_cols={"score": pd.array([1.0, 5.0, 10.0], dtype="float64")})
        rule = SegmentRule("Score < 5", (ComparisonRule("score", "lt", 5.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False, False]

    def test_lte(self):
        df = _make_df("control", [True, False, True], [10.0, 0.0, 5.0],
                       extra_cols={"score": pd.array([1.0, 5.0, 10.0], dtype="float64")})
        rule = SegmentRule("Score <= 5", (ComparisonRule("score", "lte", 5.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, True, False]


class TestApplyRuleBetween:
    def test_between_inclusive(self):
        df = _make_df("control", [True, False, True], [10.0, 0.0, 5.0],
                       extra_cols={"score": pd.array([1.0, 5.0, 10.0], dtype="float64")})
        rule = SegmentRule("Mid score", (BetweenRule("score", 5.0, 10.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [False, True, True]

    def test_between_boundary(self):
        """Both endpoints are inclusive."""
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"score": pd.array([5.0, 10.0], dtype="float64")})
        rule = SegmentRule("Exact", (BetweenRule("score", 5.0, 10.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, True]


class TestApplyRuleMultiClause:
    def test_and_logic(self):
        """Multiple clauses are AND-combined."""
        df = _make_df(
            "control",
            [True, False, True, False],
            [10.0, 0.0, 5.0, 0.0],
            extra_cols={
                "segment": ["a", "a", "b", "b"],
                "score": pd.array([10.0, 2.0, 8.0, 1.0], dtype="float64"),
            },
        )
        rule = SegmentRule(
            "Seg A + high score",
            (
                EqRule("segment", "a"),
                ComparisonRule("score", "gte", 5.0),
            ),
        )
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False, False, False]

    def test_contradictory_clauses(self):
        """Contradictory clauses produce all-False."""
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"segment": ["a", "b"]})
        rule = SegmentRule(
            "Impossible",
            (EqRule("segment", "a"), EqRule("segment", "b")),
        )
        mask = apply_rule(df, rule)
        assert mask.tolist() == [False, False]


class TestApplyRuleNaN:
    """NaN in feature column → False (no match)."""

    def test_nan_eq(self):
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"segment": ["a", None]})
        rule = SegmentRule("Seg A", (EqRule("segment", "a"),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False]

    def test_nan_in_rule(self):
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"device": ["mobile", None]})
        rule = SegmentRule("Devices", (InRule("device", ("mobile", "desktop")),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False]

    def test_nan_comparison(self):
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"score": pd.array([5.0, float("nan")], dtype="float64")})
        rule = SegmentRule("Score > 3", (ComparisonRule("score", "gt", 3.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False]

    def test_nan_between(self):
        df = _make_df("control", [True, False], [10.0, 0.0],
                       extra_cols={"score": pd.array([5.0, float("nan")], dtype="float64")})
        rule = SegmentRule("Score range", (BetweenRule("score", 1.0, 10.0),))
        mask = apply_rule(df, rule)
        assert mask.tolist() == [True, False]


# ---------------------------------------------------------------------------
# VariantSummary math tests
# ---------------------------------------------------------------------------


class TestVariantSummaryMath:
    def test_conversion_rate(self):
        """conversion_rate = n_conversions / n_visitors."""
        observed = _make_observed(
            control_converted=[True, True, False, False, False],
            control_revenue=[10.0, 20.0, 0.0, 0.0, 0.0],
            treatment_converted=[True, False, False, False, False],
            treatment_revenue=[15.0, 0.0, 0.0, 0.0, 0.0],
        )
        summary = summarize_v2(observed)
        ctrl = summary.variants[0]
        assert ctrl.n_visitors == 5
        assert ctrl.n_conversions == 2
        assert abs(ctrl.conversion_rate - 0.4) < TIGHT

    def test_revenue_per_visitor(self):
        """revenue_per_visitor = total_revenue / n_visitors."""
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[100.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[50.0, 50.0],
            metric="revenue_per_visitor",
        )
        summary = summarize_v2(observed)
        ctrl = summary.variants[0]
        assert abs(ctrl.revenue_per_visitor - 50.0) < TIGHT
        treat = summary.variants[1]
        assert abs(treat.revenue_per_visitor - 50.0) < TIGHT


# ---------------------------------------------------------------------------
# LiftSummary math tests
# ---------------------------------------------------------------------------


class TestLiftSummaryMath:
    def test_absolute_lift(self):
        """absolute_lift = comparison - baseline."""
        observed = _make_observed(
            control_converted=[True, False, False, False, False],
            control_revenue=[0.0, 0.0, 0.0, 0.0, 0.0],
            treatment_converted=[True, True, False, False, False],
            treatment_revenue=[0.0, 0.0, 0.0, 0.0, 0.0],
        )
        summary = summarize_v2(observed)
        # Control: 1/5 = 0.2, Treatment: 2/5 = 0.4
        assert abs(summary.lift.absolute_lift - 0.2) < TIGHT

    def test_relative_lift(self):
        """relative_lift = absolute / baseline."""
        observed = _make_observed(
            control_converted=[True, False, False, False, False],
            control_revenue=[0.0, 0.0, 0.0, 0.0, 0.0],
            treatment_converted=[True, True, False, False, False],
            treatment_revenue=[0.0, 0.0, 0.0, 0.0, 0.0],
        )
        summary = summarize_v2(observed)
        # 0.2 / 0.2 = 1.0 (100% lift)
        assert summary.lift.relative_lift is not None
        assert abs(summary.lift.relative_lift - 1.0) < TIGHT

    def test_relative_lift_none_when_baseline_zero(self):
        """relative_lift is None when baseline value is 0."""
        observed = _make_observed(
            control_converted=[False, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, False],
            treatment_revenue=[0.0, 0.0],
        )
        summary = summarize_v2(observed)
        assert summary.lift.relative_lift is None

    def test_lift_carries_variant_names(self):
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
        )
        summary = summarize_v2(observed)
        assert summary.lift.baseline == "control"
        assert summary.lift.comparison == "treatment"

    def test_lift_uses_primary_metric(self):
        """Lift metric matches the experiment's primary metric."""
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[50.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[30.0, 20.0],
            metric="revenue_per_visitor",
        )
        summary = summarize_v2(observed)
        assert summary.lift.metric == "revenue_per_visitor"
        # Control RPV: 25.0, Treatment RPV: 25.0
        assert abs(summary.lift.absolute_lift - 0.0) < TIGHT


# ---------------------------------------------------------------------------
# Zero-visitor edge case (segment-level)
# ---------------------------------------------------------------------------


class TestZeroVisitorSegment:
    def test_zero_visitors_in_segment_variant(self):
        """A segment rule that excludes all visitors of one variant."""
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, False],
            treatment_revenue=[0.0, 0.0],
            extra_cols={"segment": ["a", "b"]},
        )
        # Rule matches "a" only — if control-v0 is "a" but treatment-v0
        # is also "a", both will have visitors.  So use a rule that isolates
        # one arm.  Let's make control have ["a", "a"] and treatment ["b", "b"].
        ctrl = _make_variant("control", [True, False], [0.0, 0.0],
                             extra_cols={"segment": ["a", "a"]})
        treat = _make_variant("treatment", [True, False], [0.0, 0.0],
                              extra_cols={"segment": ["b", "b"]})
        observed = ObservedExperimentData(
            experiment_id="test-exp", metric="conversion_rate",
            variants=[ctrl, treat],
        )
        rule = SegmentRule("Seg A", (EqRule("segment", "a"),))
        summary = summarize_v2(observed, segments=[rule])
        seg = summary.segments[0]
        # Treatment has 0 visitors in segment "a".
        assert seg.variants[1].n_visitors == 0
        assert seg.variants[1].conversion_rate == 0.0
        assert seg.variants[1].revenue_per_visitor == 0.0


# ---------------------------------------------------------------------------
# summarize_v2 integration tests
# ---------------------------------------------------------------------------


class TestSummarizeV2:
    def test_returns_empirical_summary(self):
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
        )
        result = summarize_v2(observed)
        assert isinstance(result, EmpiricalSummary)

    def test_experiment_id_propagated(self):
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
        )
        result = summarize_v2(observed)
        assert result.experiment_id == "test-exp"

    def test_metric_propagated(self):
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
            metric="conversion_rate",
        )
        result = summarize_v2(observed)
        assert result.metric == "conversion_rate"

    def test_two_variant_summaries(self):
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
        )
        result = summarize_v2(observed)
        assert len(result.variants) == 2
        assert result.variants[0].name == "control"
        assert result.variants[1].name == "treatment"

    def test_segments_empty_when_no_rules(self):
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
        )
        result = summarize_v2(observed)
        assert result.segments == []

    def test_segments_populated_with_rules(self):
        ctrl = _make_variant("control", [True, False, True, False],
                             [0.0, 0.0, 0.0, 0.0],
                             extra_cols={"segment": ["a", "a", "b", "b"]})
        treat = _make_variant("treatment", [True, True, False, False],
                              [0.0, 0.0, 0.0, 0.0],
                              extra_cols={"segment": ["a", "a", "b", "b"]})
        observed = ObservedExperimentData(
            experiment_id="test-exp", metric="conversion_rate",
            variants=[ctrl, treat],
        )
        rules = [
            SegmentRule("Seg A", (EqRule("segment", "a"),)),
            SegmentRule("Seg B", (EqRule("segment", "b"),)),
        ]
        result = summarize_v2(observed, segments=rules)
        assert len(result.segments) == 2
        assert result.segments[0].rule == rules[0]
        assert result.segments[1].rule == rules[1]


# ---------------------------------------------------------------------------
# Segment pct_of_total correctness
# ---------------------------------------------------------------------------


class TestSegmentPctOfTotal:
    def test_pct_per_segment(self):
        """pct_of_total = n_segment / n_total."""
        ctrl = _make_variant("control", [True, False, True],
                             [0.0, 0.0, 0.0],
                             extra_cols={"segment": ["a", "a", "b"]})
        treat = _make_variant("treatment", [True, False, True],
                              [0.0, 0.0, 0.0],
                              extra_cols={"segment": ["a", "b", "b"]})
        observed = ObservedExperimentData(
            experiment_id="test-exp", metric="conversion_rate",
            variants=[ctrl, treat],
        )
        rules = [
            SegmentRule("Seg A", (EqRule("segment", "a"),)),
            SegmentRule("Seg B", (EqRule("segment", "b"),)),
        ]
        result = summarize_v2(observed, segments=rules)
        total = 6
        # Seg A: ctrl has 2, treat has 1 = 3 visitors
        assert result.segments[0].n_visitors == 3
        assert abs(result.segments[0].pct_of_total - 3 / total) < TIGHT
        # Seg B: ctrl has 1, treat has 2 = 3 visitors
        assert result.segments[1].n_visitors == 3
        assert abs(result.segments[1].pct_of_total - 3 / total) < TIGHT

    def test_overlapping_rules_sum_exceeds_one(self):
        """Overlapping rules: sum of pct_of_total can exceed 1.0."""
        ctrl = _make_variant(
            "control",
            [True, False, True],
            [0.0, 0.0, 0.0],
            extra_cols={"score": pd.array([1.0, 5.0, 10.0], dtype="float64")},
        )
        treat = _make_variant(
            "treatment",
            [True, True, False],
            [0.0, 0.0, 0.0],
            extra_cols={"score": pd.array([3.0, 7.0, 9.0], dtype="float64")},
        )
        observed = ObservedExperimentData(
            experiment_id="test-exp", metric="conversion_rate",
            variants=[ctrl, treat],
        )
        # These rules overlap: score <= 8 and score >= 2
        rules = [
            SegmentRule("Low score", (ComparisonRule("score", "lte", 8.0),)),
            SegmentRule("High score", (ComparisonRule("score", "gte", 2.0),)),
        ]
        result = summarize_v2(observed, segments=rules)
        total_pct = sum(s.pct_of_total for s in result.segments)
        assert total_pct > 1.0


# ---------------------------------------------------------------------------
# 2-arm guard
# ---------------------------------------------------------------------------


class TestTwoArmGuard:
    def test_one_variant_raises(self):
        ctrl = _make_variant("control", [True, False], [0.0, 0.0])
        treat = _make_variant("treatment", [True, True], [0.0, 0.0])
        # Create a 1-variant ObservedExperimentData by bypassing post_init
        # (which already rejects <2) — we need to test summarize_v2's guard,
        # not the contract's.  Actually, ObservedExperimentData rejects <2,
        # so we can only test >2.
        # For <2, confirm that construction itself rejects it:
        with pytest.raises(ValueError, match="at least 2 variants"):
            ObservedExperimentData(
                experiment_id="test-exp", metric="conversion_rate",
                variants=[ctrl],
            )

    def test_three_variants_raises(self):
        v1 = _make_variant("control", [True, False], [0.0, 0.0])
        v2 = _make_variant("treatment_a", [True, True], [0.0, 0.0])
        v3 = _make_variant("treatment_b", [False, True], [0.0, 0.0])
        observed = ObservedExperimentData(
            experiment_id="test-exp", metric="conversion_rate",
            variants=[v1, v2, v3],
        )
        with pytest.raises(ValueError, match="exactly 2 variants"):
            summarize_v2(observed)


# ---------------------------------------------------------------------------
# Validation wiring
# ---------------------------------------------------------------------------


class TestValidationWiring:
    def test_invalid_data_raises_schema_violation(self):
        """summarize_v2 calls validate_observed_data at entry."""
        df = _make_df("control", [True, False], [10.0, 0.0])
        df["revenue"] = df["revenue"].astype(str)  # break dtype
        variant_bad = VariantData(
            name="control", visitors=df, n_visitors=2,
            n_conversions=1, total_revenue=10.0,
        )
        variant_good = _make_variant("treatment", [True, True], [5.0, 5.0])
        observed = ObservedExperimentData(
            experiment_id="test-exp", metric="conversion_rate",
            variants=[variant_bad, variant_good],
        )
        with pytest.raises(SchemaViolation):
            summarize_v2(observed)

    def test_strict_false_passthrough(self):
        """strict=False is forwarded to validate_observed_data."""
        # Control has extra column, treatment does not — strict would reject.
        df_c = _make_df("control", [True, False], [10.0, 0.0],
                         extra_cols={"device": ["mobile", "desktop"]})
        ctrl = VariantData(
            name="control", visitors=df_c, n_visitors=2,
            n_conversions=1, total_revenue=10.0,
        )
        treat = _make_variant("treatment", [True, True], [5.0, 5.0])
        observed = ObservedExperimentData(
            experiment_id="test-exp", metric="conversion_rate",
            variants=[ctrl, treat],
        )
        # strict=True (default) should fail.
        with pytest.raises(SchemaViolation, match="Feature columns differ"):
            summarize_v2(observed)
        # strict=False should succeed.
        result = summarize_v2(observed, strict=False)
        assert len(result.variants) == 2


# ---------------------------------------------------------------------------
# Frozen payload types
# ---------------------------------------------------------------------------


class TestFrozenTypes:
    def test_variant_summary_frozen(self):
        vs = VariantSummary(
            name="control", n_visitors=10, n_conversions=3,
            conversion_rate=0.3, total_revenue=100.0, revenue_per_visitor=10.0,
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            vs.name = "other"  # type: ignore[misc]

    def test_lift_summary_frozen(self):
        ls = LiftSummary(
            baseline="control", comparison="treatment", metric="conversion_rate",
            baseline_value=0.2, comparison_value=0.3,
            absolute_lift=0.1, relative_lift=0.5,
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            ls.metric = "other"  # type: ignore[misc]

    def test_segment_summary_frozen(self):
        rule = SegmentRule("test", (EqRule("segment", "a"),))
        vs = VariantSummary(
            name="control", n_visitors=5, n_conversions=1,
            conversion_rate=0.2, total_revenue=0.0, revenue_per_visitor=0.0,
        )
        ss = SegmentSummary(
            rule=rule, n_visitors=5, pct_of_total=0.5,
            variants=[vs], lift=LiftSummary(
                baseline="control", comparison="treatment",
                metric="conversion_rate",
                baseline_value=0.2, comparison_value=0.3,
                absolute_lift=0.1, relative_lift=0.5,
            ),
        )
        with pytest.raises(dataclasses.FrozenInstanceError):
            ss.n_visitors = 99  # type: ignore[misc]

    def test_empirical_summary_frozen(self):
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
        )
        result = summarize_v2(observed)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.metric = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Hurdle component decomposition tests
# ---------------------------------------------------------------------------


class TestHurdleComponentSummary:
    """Tests for summarize_hurdle_components()."""

    def test_hurdle_components_present_for_revenue_metric(self):
        """All 3 expected keys exist in the result."""
        observed = _make_observed(
            control_converted=[True, True, False, False],
            control_revenue=[40.0, 60.0, 0.0, 0.0],
            treatment_converted=[True, True, True, False],
            treatment_revenue=[30.0, 50.0, 40.0, 0.0],
            metric="revenue_per_visitor",
        )
        result = summarize_hurdle_components(observed)
        assert set(result.keys()) == {
            "empirical_conv_effect",
            "empirical_aov_effect",
            "empirical_total_effect",
        }

    def test_hurdle_components_sum_to_total(self):
        """conv_effect + aov_effect == total_effect within EXACT tolerance."""
        observed = _make_observed(
            control_converted=[True, True, False, False],
            control_revenue=[40.0, 60.0, 0.0, 0.0],
            treatment_converted=[True, True, True, False],
            treatment_revenue=[30.0, 50.0, 40.0, 0.0],
            metric="revenue_per_visitor",
        )
        result = summarize_hurdle_components(observed)
        assert abs(
            result["empirical_conv_effect"]
            + result["empirical_aov_effect"]
            - result["empirical_total_effect"]
        ) < EXACT

    def test_binary_metric_raises_value_error(self):
        """ValueError for non-hurdle metrics."""
        observed = _make_observed(
            control_converted=[True, False],
            control_revenue=[0.0, 0.0],
            treatment_converted=[True, True],
            treatment_revenue=[0.0, 0.0],
            metric="conversion_rate",
        )
        with pytest.raises(ValueError, match="revenue_per_visitor"):
            summarize_hurdle_components(observed)

    def test_zero_converter_arm_returns_zero_aov(self):
        """When one arm has no converters, m_hat=0 and no div-by-zero."""
        observed = _make_observed(
            control_converted=[False, False, False, False],
            control_revenue=[0.0, 0.0, 0.0, 0.0],
            treatment_converted=[True, True, False, False],
            treatment_revenue=[30.0, 50.0, 0.0, 0.0],
            metric="revenue_per_visitor",
        )
        result = summarize_hurdle_components(observed)
        # m0=0, so conv_effect = (p1-p0)*m0 = 0.
        assert abs(result["empirical_conv_effect"]) < EXACT
        # Total should still be finite and equal to conv + aov.
        assert abs(
            result["empirical_conv_effect"]
            + result["empirical_aov_effect"]
            - result["empirical_total_effect"]
        ) < EXACT

    def test_total_matches_summarize_v2_lift(self):
        """empirical_total_effect == summarize_v2 absolute_lift within EXACT.

        Cross-module consistency: the decomposition total must agree with
        the independently-computed RPV lift from summarize_v2.
        """
        observed = _make_observed(
            control_converted=[True, True, False, False, False],
            control_revenue=[40.0, 60.0, 0.0, 0.0, 0.0],
            treatment_converted=[True, True, True, False, False],
            treatment_revenue=[30.0, 50.0, 40.0, 0.0, 0.0],
            metric="revenue_per_visitor",
        )
        components = summarize_hurdle_components(observed)
        summary = summarize_v2(observed)
        assert abs(
            components["empirical_total_effect"] - summary.lift.absolute_lift
        ) < EXACT
