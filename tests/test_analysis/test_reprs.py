"""Contract tests for the result-type reprs + the RecommendationSummary.treatment field.

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
    "RecommendationSummary field set is pinned (... extended with treatment
    and expected_value_of_one_more_round)"

Reprs are presentation, not contract: assertions check KEY CONTENT and
shape (multi-line vs row), never exact formatting — the format may be
polished without breaking these tests.  NaN tolerance is pinned (a
skipped-stability segment must repr without raising).

Correct initial red state: TypeError on the missing ``treatment`` field
and default-dataclass-repr content failures.
"""

from __future__ import annotations

import dataclasses

import pytest

from pytyche.contracts import (
    ChannelLift,
    Comparison,
    Decision,
    Decomposition,
    DiscoveredSegment,
    EqRule,
    RecommendationSummary,
    SegmentRule,
)
from tests.test_analysis._builders import make_k2_device_posterior


def make_summary(**overrides) -> RecommendationSummary:
    kwargs: dict = {
        "treatment": "free_shipping",
        "decision": Decision.CONTINUE,
        "expected_loss_baseline": 0.0145,
        "expected_loss_comparison": 0.0021,
        "probability_positive": 0.84,
        "probability_better": 0.71,
        "probability_harmful": 0.04,
        "thresholds": {"expected_loss_tolerance": 0.001},
        "expected_value_of_one_more_round": 0.0083,
    }
    kwargs.update(overrides)
    return RecommendationSummary(**kwargs)


def make_segment(stability: float = 0.96) -> DiscoveredSegment:
    return DiscoveredSegment(
        id=3,
        rule=SegmentRule(
            description="device = mobile",
            clauses=(EqRule(feature="device", value="mobile"),),
        ),
        gate_estimate=0.41,
        gate_ci=(0.32, 0.50),
        population_share=0.5,
        stability_score=stability,
        arm_best_probabilities={"control": 0.07, "treatment": 0.93},
    )


def make_comparison(with_decomposition: bool = True) -> Comparison:
    decomposition = None
    if with_decomposition:
        decomposition = Decomposition(
            conversion_lift=ChannelLift(point_estimate=0.0045, ci=(0.001, 0.008)),
            severity_lift=ChannelLift(point_estimate=0.021, ci=(0.01, 0.032)),
        )
    return Comparison(
        treatment="free_shipping",
        probability_positive=0.84,
        lift_estimate=0.0312,
        lift_ci=(0.0125, 0.0499),
        decomposition=decomposition,
    )


class TestTreatmentField:
    def test_field_present_and_required(self):
        field_map = {
            f.name: f for f in dataclasses.fields(RecommendationSummary)
        }
        assert "treatment" in field_map
        assert field_map["treatment"].default is dataclasses.MISSING

    def test_method_populates_treatment(self):
        posterior = make_k2_device_posterior()
        summary = posterior.recommendation_summary("treatment")
        assert summary.treatment == "treatment"


class TestRecommendationSummaryRepr:
    def test_carries_the_decision_story(self):
        text = repr(make_summary())
        assert "free_shipping" in text
        assert "CONTINUE" in text
        assert "0.0021" in text and "0.0145" in text
        assert "0.84" in text
        assert "0.0083" in text
        assert text.count("\n") >= 2

    def test_thresholds_dict_not_dumped(self):
        assert "expected_loss_tolerance" not in repr(make_summary())


class TestComparisonRepr:
    def test_lift_ci_probability(self):
        text = repr(make_comparison(with_decomposition=False))
        assert "free_shipping" in text
        assert "+0.0312" in text
        assert "+0.0125" in text and "+0.0499" in text
        assert "0.84" in text
        assert "conversion" not in text

    def test_decomposition_line_when_present(self):
        text = repr(make_comparison(with_decomposition=True))
        assert "conversion" in text and "severity" in text
        assert "+0.0045" in text and "+0.0210" in text


class TestDiscoveredSegmentRepr:
    def test_row_carries_rule_gate_share_leader(self):
        text = repr(make_segment())
        assert "device = mobile" in text
        assert "+0.4100" in text
        assert "50%" in text
        assert "0.96" in text
        assert "treatment" in text and "0.93" in text
        assert "\n" not in text

    def test_nan_stability_reprs_without_raising(self):
        text = repr(make_segment(stability=float("nan")))
        assert "nan" in text


class TestDerivedReprs:
    @pytest.fixture(scope="class")
    def analysis(self):
        return make_k2_device_posterior().analyze(max_depth=2, n_bootstrap=5)

    def test_analysis_result_repr_summarizes_all_sections(self, analysis):
        text = repr(analysis)
        assert "AnalysisResult" in text
        assert analysis.experiment_id in text
        assert "revenue_per_visitor" in text
        assert "treatment" in text
        for segment in analysis.segments:
            assert segment.rule.description in text
        assert analysis.recommendation.decision.name in text
        # sample arrays never dumped
        assert "array(" not in text

    def test_policy_tree_result_repr(self, analysis):
        tree = analysis.posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        text = repr(tree)
        assert "PolicyTreeResult" in text
        for segment in tree.segments:
            assert segment.rule.description in text

    def test_truth_comparison_repr(self):
        from pytyche.analysis import TruthComparison

        comparison = TruthComparison(
            cate_rmse=0.12,
            policy_accuracy=0.85,
            rpv_policy=3.4,
            rpv_uniform=3.1,
            rpv_oracle=3.6,
            oracle_gap_rpv=0.2,
        )
        text = repr(comparison)
        assert "0.12" in text and "85" in text and "3.4" in text
        assert text.count("\n") >= 2
