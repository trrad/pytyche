"""Contract tests for the section-6 type batch of pytyche-l2-power-user-api.

Pins the frozen dataclasses of the L2 analysis surface:

- ``pytyche.contracts``: ``ChannelLift``, ``Decomposition``, ``Comparison``
  (new lean types — the rich ``ComparisonResult`` stays untouched),
  ``DiscoveredSegment`` (migrated, CONTRACT_VERSION 1 -> 2),
  ``DiscoveryProvenance`` (``segment_size`` -> ``population_share``),
  ``RecommendationSummary`` (extended with
  ``expected_value_of_one_more_round``), ``AnalysisResult`` (migrated to
  the v0.2 pinned shape, CONTRACT_VERSION 1 -> 2).
- ``pytyche.analysis``: ``PolicyTreeResult`` (new package + module).
- ``pytyche.calibrate``: ``Calibration`` (new artifact module).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
    "AnalysisResult field inventory pinned"
    "RecommendationSummary field set extends with
     expected_value_of_one_more_round"
  openspec/changes/pytyche-l2-power-user-api/specs/l2-result-types/spec.md
    "PolicyTreeResult carries the documented field inventory"
    "DiscoveredSegment field shape is pinned"
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Calibration artifact carries the v0.2 minimal contract"

These tests define "done" for the implementer. The new types do NOT exist
yet (or carry their pre-migration shapes), so a per-test ImportError /
AttributeError / TypeError is the correct initial red state. Symbols that
do not exist today are imported inside the tests/builders so the module
still collects and each failure is attributed to its own contract.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from pytyche.bcf.config import BinaryBCFResult
from pytyche.calibrate.layered import (
    CoverageCorrection,
    LayeredCalibrationCorrection,
)
from pytyche.contracts import (
    AnalysisResult,
    Decision,
    DiscoveredSegment,
    DiscoveryProvenance,
    EqRule,
    ObservedExperimentData,
    RecommendationSummary,
    SegmentRule,
    VariantData,
)

# ---------------------------------------------------------------------------
# Builders — observed data (pattern from tests/test_bcf/test_extraction.py)
# ---------------------------------------------------------------------------

_VARIANT_NAMES = ["control", "treatment", "treatment_2", "treatment_3"]


def _make_visitor_df(variant_name: str, n: int = 4) -> pd.DataFrame:
    """Build a minimal VISITOR_SCHEMA-conforming DataFrame."""
    return pd.DataFrame({
        "visitor_id": [f"{variant_name}_v{i}" for i in range(n)],
        "experiment_id": "exp-l2",
        "variant": variant_name,
        "converted": np.zeros(n, dtype=bool),
        "revenue": np.zeros(n, dtype=np.float64),
        "orders_count": np.zeros(n, dtype=np.int64),
        "sessions_count": np.ones(n, dtype=np.int64),
    })


def _make_variant(name: str, n: int = 4) -> VariantData:
    df = _make_visitor_df(name, n)
    return VariantData(
        name=name,
        visitors=df,
        n_visitors=n,
        n_conversions=0,
        total_revenue=0.0,
    )


def _make_observed(
    n_variants: int = 2,
    metric: str = "revenue_per_visitor",
) -> ObservedExperimentData:
    return ObservedExperimentData(
        experiment_id="exp-l2",
        metric=metric,
        variants=[_make_variant(name) for name in _VARIANT_NAMES[:n_variants]],
    )


# ---------------------------------------------------------------------------
# Builders — dummy posterior
# (pattern from tests/test_bcf/test_result_type_renames.py)
# ---------------------------------------------------------------------------


def _dummy_value_for_field(f: dataclasses.Field) -> object:  # type: ignore[type-arg]
    """Return a plausible dummy value for a required BCF-result field."""
    type_str = str(f.type)
    if "ndarray" in type_str:
        return np.zeros((4, 8), dtype=np.float32)
    if type_str == "float":
        return 0.0
    if type_str == "int":
        return 1
    if type_str == "bool":
        return False
    return None


def _make_dummy_posterior() -> BinaryBCFResult:
    """Construct a BinaryBCFResult with dummy arrays (required fields only)."""
    required: dict[str, Any] = {
        f.name: _dummy_value_for_field(f)
        for f in dataclasses.fields(BinaryBCFResult)
        if f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    }
    return BinaryBCFResult(**required)


# ---------------------------------------------------------------------------
# Builders — new contract types (imported inside so the module collects today)
# ---------------------------------------------------------------------------


def _make_channel_lift(**overrides: Any):
    from pytyche.contracts import ChannelLift

    kwargs: dict[str, Any] = {"point_estimate": 0.02, "ci": (0.01, 0.03)}
    kwargs.update(overrides)
    return ChannelLift(**kwargs)


def _make_comparison(**overrides: Any):
    from pytyche.contracts import Comparison

    kwargs: dict[str, Any] = {
        "treatment": "treatment",
        "probability_positive": 0.95,
        "lift_estimate": 0.05,
        "lift_ci": (0.01, 0.09),
    }
    kwargs.update(overrides)
    return Comparison(**kwargs)


def _make_segment(**overrides: Any) -> DiscoveredSegment:
    kwargs: dict[str, Any] = {
        "id": 0,
        "rule": SegmentRule("Mobile users", (EqRule("device", "mobile"),)),
        "gate_estimate": 0.05,
        "gate_ci": (0.02, 0.08),
        "population_share": 0.25,
        "stability_score": 0.85,
        "arm_best_probabilities": {"control": 0.25, "treatment": 0.75},
    }
    kwargs.update(overrides)
    return DiscoveredSegment(**kwargs)


def _make_recommendation(**overrides: Any) -> RecommendationSummary:
    kwargs: dict[str, Any] = {
        "treatment": "treatment",
        "decision": Decision.CONTINUE,
        "expected_loss_baseline": 0.01,
        "expected_loss_comparison": 0.02,
        "probability_positive": 0.6,
        "probability_better": 0.4,
        "probability_harmful": 0.05,
        "thresholds": {"expected_loss_tolerance": 0.005},
    }
    kwargs.update(overrides)
    return RecommendationSummary(**kwargs)


def _make_analysis_result(**overrides: Any) -> AnalysisResult:
    kwargs: dict[str, Any] = {
        "experiment_id": "exp-l2",
        "metric": "revenue_per_visitor",
        "comparisons": [_make_comparison()],
        "segments": [],
        "recommendation": _make_recommendation(),
        "cate_per_visitor": np.zeros(4, dtype=np.float64),
        "analyzed_at": datetime(2026, 6, 11),
        "posterior": _make_dummy_posterior(),
    }
    kwargs.update(overrides)
    return AnalysisResult(**kwargs)


_TOY_X = np.array([[0.0], [0.0], [1.0], [1.0]])
_TOY_Y = np.array([0, 0, 1, 1])


def _policy_tree_kwargs() -> dict[str, Any]:
    """Consistent PolicyTreeResult kwargs over a real tiny two-leaf tree."""
    tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(
        _TOY_X, _TOY_Y
    )
    leaf_ids = sorted(int(i) for i in np.unique(tree.apply(_TOY_X)))
    assert len(leaf_ids) == 2, "toy tree must have exactly two leaves"
    low, high = leaf_ids
    return {
        "tree": tree,
        "segments": [
            _make_segment(
                id=low,
                arm_best_probabilities={"control": 0.75, "treatment": 0.25},
            ),
            _make_segment(
                id=high,
                arm_best_probabilities={"control": 0.125, "treatment": 0.875},
            ),
        ],
        "allocation_map": {
            low: {"control": 0.75, "treatment": 0.25},
            high: {"control": 0.125, "treatment": 0.875},
        },
        "stability_scores": {low: 0.9, high: 0.8},
        "observed": _make_observed(),
    }


def _make_policy_tree_result(**overrides: Any):
    from pytyche.analysis import PolicyTreeResult

    kwargs = _policy_tree_kwargs()
    kwargs.update(overrides)
    return PolicyTreeResult(**kwargs)


def _make_calibration(
    metric: str = "revenue_per_visitor",
    n_treatments: int = 2,
):
    from pytyche.calibrate import Calibration

    correction = LayeredCalibrationCorrection(
        mode="r_of_p_only",
        coverage_correction=CoverageCorrection(
            x_thresholds=(0.5, 0.8, 0.95),
            y_values=(0.45, 0.7, 0.9),
        ),
        scale_family=None,
    )
    return Calibration(
        correction=correction,
        metric=metric,
        n_treatments=n_treatments,
        pooling="joint",
    )


# ---------------------------------------------------------------------------
# ChannelLift
# ---------------------------------------------------------------------------


class TestChannelLift:
    def test_is_frozen(self):
        lift = _make_channel_lift()
        assert lift.point_estimate == 0.02
        assert lift.ci == (0.01, 0.03)
        with pytest.raises(dataclasses.FrozenInstanceError):
            lift.point_estimate = 0.5  # type: ignore[misc]

    def test_rejects_inverted_ci(self):
        with pytest.raises(ValueError, match="ci"):
            _make_channel_lift(ci=(0.03, 0.01))


# ---------------------------------------------------------------------------
# Comparison (lean — the rich ComparisonResult stays untouched)
# ---------------------------------------------------------------------------


class TestComparison:
    def test_carries_lean_fields(self):
        from pytyche.contracts import Decomposition

        decomposition = Decomposition(
            conversion_lift=_make_channel_lift(),
            severity_lift=_make_channel_lift(point_estimate=0.04),
        )
        comparison = _make_comparison(decomposition=decomposition)
        assert comparison.treatment == "treatment"
        assert comparison.probability_positive == 0.95
        assert comparison.lift_estimate == 0.05
        assert comparison.lift_ci == (0.01, 0.09)
        assert comparison.decomposition is decomposition

    def test_decomposition_defaults_to_none(self):
        comparison = _make_comparison()
        assert comparison.decomposition is None

    def test_is_frozen(self):
        comparison = _make_comparison()
        with pytest.raises(dataclasses.FrozenInstanceError):
            comparison.treatment = "other"  # type: ignore[misc]

    def test_rejects_inverted_lift_ci(self):
        with pytest.raises(ValueError, match="lift_ci"):
            _make_comparison(lift_ci=(0.09, 0.01))


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


class TestDecomposition:
    def test_carries_the_two_channel_lifts(self):
        from pytyche.contracts import ChannelLift, Decomposition

        conversion = _make_channel_lift(point_estimate=0.01)
        severity = _make_channel_lift(point_estimate=0.04)
        decomposition = Decomposition(
            conversion_lift=conversion,
            severity_lift=severity,
        )
        assert decomposition.conversion_lift is conversion
        assert decomposition.severity_lift is severity
        assert isinstance(decomposition.conversion_lift, ChannelLift)
        assert isinstance(decomposition.severity_lift, ChannelLift)


# ---------------------------------------------------------------------------
# DiscoveredSegment — migrated shape (CONTRACT_VERSION 1 -> 2)
# ---------------------------------------------------------------------------


class TestDiscoveredSegment:
    def test_full_field_construction(self):
        seg = _make_segment(id=3)
        assert seg.id == 3
        assert isinstance(seg.rule, SegmentRule)
        assert seg.gate_estimate == 0.05
        assert seg.gate_ci == (0.02, 0.08)
        assert seg.population_share == 0.25
        assert seg.stability_score == 0.85
        assert seg.arm_best_probabilities == {"control": 0.25, "treatment": 0.75}

    def test_contract_version_is_2(self):
        assert DiscoveredSegment.CONTRACT_VERSION == 2

    def test_is_frozen(self):
        seg = _make_segment()
        with pytest.raises(dataclasses.FrozenInstanceError):
            seg.gate_estimate = 0.1  # type: ignore[misc]

    def test_rejects_inverted_gate_ci(self):
        with pytest.raises(ValueError, match="gate_ci"):
            _make_segment(gate_ci=(0.08, 0.02))

    def test_rejects_population_share_above_one(self):
        with pytest.raises(ValueError, match="population_share"):
            _make_segment(population_share=1.5)

    def test_rejects_negative_population_share(self):
        with pytest.raises(ValueError, match="population_share"):
            _make_segment(population_share=-0.1)

    def test_rejects_stability_score_above_one(self):
        with pytest.raises(ValueError, match="stability_score"):
            _make_segment(stability_score=1.5)

    def test_accepts_nan_stability_score_as_not_computed_sentinel(self):
        seg = _make_segment(stability_score=float("nan"))
        assert math.isnan(seg.stability_score)

    def test_rejects_arm_best_probabilities_not_summing_to_one(self):
        with pytest.raises(ValueError, match="arm_best_probabilities"):
            _make_segment(
                arm_best_probabilities={"control": 0.45, "treatment": 0.45}
            )

    def test_rejects_empty_arm_best_probabilities(self):
        with pytest.raises(ValueError, match="arm_best_probabilities"):
            _make_segment(arm_best_probabilities={})

    def test_rejects_negative_arm_best_probability_value(self):
        # Sums to exactly 1.0 — isolates the per-value [0, 1] check from
        # the sum check.
        with pytest.raises(ValueError, match="arm_best_probabilities"):
            _make_segment(
                arm_best_probabilities={
                    "control": -0.25,
                    "treatment": 0.625,
                    "treatment_2": 0.625,
                }
            )

    def test_accepts_arm_best_probabilities_sum_within_tolerance(self):
        # Off by ~1e-7 — inside the 1e-6 tolerance boundary.
        seg = _make_segment(
            arm_best_probabilities={"control": 0.5, "treatment": 0.5 + 1e-7}
        )
        assert abs(sum(seg.arm_best_probabilities.values()) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# DiscoveryProvenance — segment_size replaced by population_share
# ---------------------------------------------------------------------------


class TestDiscoveryProvenance:
    def test_constructs_with_population_share_and_no_segment_size_field(self):
        prov = DiscoveryProvenance(
            gate_estimate=0.05,
            stability_score=0.85,
            population_share=0.25,
            discovered_at=datetime(2026, 6, 11),
        )
        assert prov.population_share == 0.25
        field_names = {f.name for f in dataclasses.fields(DiscoveryProvenance)}
        assert "population_share" in field_names
        assert "segment_size" not in field_names


# ---------------------------------------------------------------------------
# RecommendationSummary — extended with expected_value_of_one_more_round
# ---------------------------------------------------------------------------

_LEGACY_RECOMMENDATION_FIELDS = {
    "decision",
    "expected_loss_baseline",
    "expected_loss_comparison",
    "probability_positive",
    "probability_better",
    "probability_harmful",
    "thresholds",
}


class TestRecommendationSummary:
    def test_expected_value_of_one_more_round_defaults_to_nan(self):
        rec = _make_recommendation()
        assert math.isnan(rec.expected_value_of_one_more_round)

    def test_expected_value_of_one_more_round_explicit_value_carried(self):
        rec = _make_recommendation(expected_value_of_one_more_round=0.0042)
        assert rec.expected_value_of_one_more_round == 0.0042

    def test_expected_value_of_one_more_round_is_kw_only(self):
        fields_by_name = {
            f.name: f for f in dataclasses.fields(RecommendationSummary)
        }
        assert "expected_value_of_one_more_round" in fields_by_name
        assert fields_by_name["expected_value_of_one_more_round"].kw_only is True

    def test_field_set_is_legacy_seven_plus_new(self):
        names = {f.name for f in dataclasses.fields(RecommendationSummary)}
        assert names == _LEGACY_RECOMMENDATION_FIELDS | {
            "treatment",
            "expected_value_of_one_more_round",
        }


# ---------------------------------------------------------------------------
# AnalysisResult — migrated to the v0.2 pinned shape (CONTRACT_VERSION 1 -> 2)
# ---------------------------------------------------------------------------


class TestAnalysisResult:
    def test_constructs_with_dummy_posterior(self):
        from pytyche.contracts import Comparison

        posterior = _make_dummy_posterior()
        result = _make_analysis_result(
            posterior=posterior,
            segments=[_make_segment()],
        )
        assert result.experiment_id == "exp-l2"
        assert result.metric == "revenue_per_visitor"
        assert isinstance(result.comparisons[0], Comparison)
        assert isinstance(result.segments[0], DiscoveredSegment)
        assert isinstance(result.recommendation, RecommendationSummary)
        assert isinstance(result.cate_per_visitor, np.ndarray)
        assert result.analyzed_at == datetime(2026, 6, 11)
        assert result.posterior is posterior

    def test_is_calibrated_delegates_to_posterior(self):
        uncalibrated = _make_dummy_posterior()
        assert uncalibrated.is_calibrated is False
        assert _make_analysis_result(posterior=uncalibrated).is_calibrated is False

        calibrated = dataclasses.replace(uncalibrated, is_calibrated=True)
        assert _make_analysis_result(posterior=calibrated).is_calibrated is True

    def test_is_calibrated_is_property_not_field(self):
        descriptor = inspect.getattr_static(AnalysisResult, "is_calibrated")
        assert isinstance(descriptor, property)
        field_names = {f.name for f in dataclasses.fields(AnalysisResult)}
        assert "is_calibrated" not in field_names

    def test_contract_version_is_2(self):
        assert AnalysisResult.CONTRACT_VERSION == 2

    def test_is_frozen(self):
        result = _make_analysis_result()
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.metric = "other"  # type: ignore[misc]

    def test_posterior_field_has_repr_false(self):
        fields_by_name = {f.name: f for f in dataclasses.fields(AnalysisResult)}
        assert "posterior" in fields_by_name
        assert fields_by_name["posterior"].repr is False


# ---------------------------------------------------------------------------
# PolicyTreeResult — pytyche.analysis (new package)
# ---------------------------------------------------------------------------


class TestPolicyTreeResult:
    def test_constructs_with_consistent_two_leaf_inventory(self):
        observed = _make_observed()
        result = _make_policy_tree_result(observed=observed)
        assert isinstance(result.tree, DecisionTreeClassifier)
        assert len(result.segments) == 2
        assert [s.id for s in result.segments] == sorted(
            result.allocation_map.keys()
        )
        for weights in result.allocation_map.values():
            assert abs(sum(weights.values()) - 1.0) <= 1e-6
        assert set(result.stability_scores.keys()) == set(
            result.allocation_map.keys()
        )
        assert result.observed is observed

    def test_is_frozen_on_tree(self):
        result = _make_policy_tree_result()
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.tree = DecisionTreeClassifier()  # type: ignore[misc]

    def test_rejects_allocation_row_not_summing_to_one(self):
        kwargs = _policy_tree_kwargs()
        bad_map = dict(kwargs["allocation_map"])
        low = sorted(bad_map.keys())[0]
        bad_map[low] = {"control": 0.6, "treatment": 0.3}  # sums to 0.9
        with pytest.raises(ValueError, match="allocation_map"):
            _make_policy_tree_result(allocation_map=bad_map)

    def test_rejects_segment_ids_not_matching_sorted_allocation_keys(self):
        kwargs = _policy_tree_kwargs()
        reversed_segments = list(reversed(kwargs["segments"]))
        with pytest.raises(ValueError, match="segments"):
            _make_policy_tree_result(segments=reversed_segments)

    def test_rejects_stability_scores_keys_differing_from_allocation_keys(self):
        kwargs = _policy_tree_kwargs()
        leaf_ids = sorted(kwargs["allocation_map"].keys())
        bad_scores = {leaf_ids[0]: 0.9, leaf_ids[1] + 999: 0.8}
        with pytest.raises(ValueError, match="stability_scores"):
            _make_policy_tree_result(stability_scores=bad_scores)


# ---------------------------------------------------------------------------
# Calibration — pytyche.calibrate.artifact (new module)
# ---------------------------------------------------------------------------


class TestCalibration:
    def test_canonical_and_top_level_import_are_same_object(self):
        from pytyche import Calibration as top_level_calibration
        from pytyche.calibrate import Calibration as canonical_calibration

        assert top_level_calibration is canonical_calibration

    def test_is_frozen(self):
        calibration = _make_calibration()
        with pytest.raises(dataclasses.FrozenInstanceError):
            calibration.metric = "other"  # type: ignore[misc]

    def test_applies_to_true_on_matching_metric_and_arm_count(self):
        calibration = _make_calibration(
            metric="revenue_per_visitor", n_treatments=2
        )
        observed = _make_observed(n_variants=2, metric="revenue_per_visitor")
        assert calibration.applies_to(observed) is True

    def test_applies_to_false_on_metric_mismatch(self):
        calibration = _make_calibration(
            metric="revenue_per_visitor", n_treatments=2
        )
        observed = _make_observed(n_variants=2, metric="conversion_rate")
        assert calibration.applies_to(observed) is False

    def test_applies_to_false_on_arm_count_mismatch(self):
        calibration = _make_calibration(
            metric="revenue_per_visitor", n_treatments=2
        )
        observed = _make_observed(n_variants=3, metric="revenue_per_visitor")
        assert calibration.applies_to(observed) is False


# ---------------------------------------------------------------------------
# Top-level export smoke
# ---------------------------------------------------------------------------


class TestTopLevelExports:
    def test_new_type_names_resolve_from_pytyche(self):
        from pytyche import (  # noqa: F401
            Calibration,
            ChannelLift,
            Comparison,
            Decomposition,
            PolicyTreeResult,
        )

        for symbol in (
            Comparison,
            Decomposition,
            ChannelLift,
            PolicyTreeResult,
            Calibration,
        ):
            assert symbol is not None
