"""Contract tests for ``posterior.fit_policy_tree`` (6-II batch).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Posterior result types expose canonical analysis methods"
      (fit_policy_tree scenarios, incl. signature defaults)
    "K >= 3 analysis primitives share one best-arm rule"
      (policy-tree-labels scenario)
  openspec/changes/pytyche-l2-power-user-api/specs/l2-result-types/spec.md
    "PolicyTreeResult carries the documented field inventory"
    "DiscoveredSegment field shape is pinned"
    "stability_score is bootstrap-replicability with documented formula"
    "Observed stashing propagates through derived results"
  Design: "PolicyTreeResult and the tree data model",
    "K >= 3 semantics: one best-arm rule, shared everywhere"

These tests define "done". The analysis methods do NOT exist yet, so the
correct initial red state is AttributeError (no ``fit_policy_tree`` /
``thompson_allocation`` on the result types) or ImportError on the new
``pytyche.analysis`` helpers — NOT fixture or builder bugs.

Mechanics pinned here (the implementer builds exactly this):
- Arrays come from the extraction adapter + the metric-native contrast
  tensor (hurdle: rpv_cate_samples as-is; continuous: tau * y_std;
  binary: probability-scale CATE via the +/-0.5 adaptive-basis probit
  difference).
- Labels are the shared best-arm rule applied to per-visitor
  posterior-MEAN contrast vectors; multiclass sklearn tree.
- Rules: numeric splits -> ComparisonRule (tightest bound per direction);
  one-hot right branch -> EqRule; left branch -> InRule over the OTHER
  observed levels including the get_dummies-dropped first level;
  root-only tree -> one catch-all segment with ``clauses == ()``.
- Gate: per-draw in-segment mean contrast of the recommended arm
  (strongest challenger for control-recommended leaves); gate_estimate
  is the mean, gate_ci the (10th, 90th) percentiles of those S values.
- Stability: bootstrap-replicability (resample rows, refit tree, Jaccard
  >= 0.5 leaf match), deterministic given bootstrap_seed; n_bootstrap=0
  -> NaN sentinel + UserWarning.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from pytyche._internal.extraction import extract_fit_arrays
from pytyche.analysis import PolicyTreeResult
from pytyche.bcf.config import (
    BinaryBCFResult,
    ContinuousBCFResult,
    HurdleBCFResult,
)
from pytyche.contracts import ComparisonRule, EqRule, InRule
from pytyche.summarize import apply_rule
from tests.test_analysis._builders import (
    K2_DRAW_OFFSETS,
    K2_MOBILE_EFFECT,
    K2_VARIANT_NAMES,
    K3_VARIANT_NAMES,
    concat_visitors,
    k2_device_cate,
    make_age_posterior,
    make_binary_posterior,
    make_continuous_posterior,
    make_homogeneous_k2_posterior,
    make_hurdle_posterior,
    make_k2_device_posterior,
    make_k3_region_posterior,
    make_observed,
    make_rare_group_posterior,
    make_uniform_k3_posterior,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_segment(segments, df: pd.DataFrame, member_mask: np.ndarray):
    """Return the segment whose rule selects exactly *member_mask* rows."""
    for seg in segments:
        if np.array_equal(apply_rule(df, seg.rule).to_numpy(), member_mask):
            return seg
    raise AssertionError(
        f"no segment matches the expected member mask "
        f"({int(member_mask.sum())} rows); segment rules: "
        f"{[s.rule for s in segments]}"
    )


def _recommended_arm(seg) -> str:
    return max(seg.arm_best_probabilities, key=seg.arm_best_probabilities.get)


# ---------------------------------------------------------------------------
# Best-arm labels (shared rule)
# ---------------------------------------------------------------------------


class TestBestArmLabels:
    def test_k3_groups_land_in_segments_recommending_the_rule_arm(self):
        """Spec groups a/b/c -> control / arm 1 / arm 2 segments."""
        posterior = make_k3_region_posterior()
        result = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        df = concat_visitors(posterior.observed)

        assert len(result.segments) == 3
        expected_arm = {"a": "control", "b": "treatment", "c": "treatment_2"}
        seen_regions: set[str] = set()
        for seg in result.segments:
            mask = apply_rule(df, seg.rule)
            regions = set(df.loc[mask, "region"])
            assert len(regions) == 1, (
                f"leaf should isolate one group, got {regions}"
            )
            region = regions.pop()
            seen_regions.add(region)
            assert _recommended_arm(seg) == expected_arm[region]
        assert seen_regions == {"a", "b", "c"}

    def test_k2_depth1_recovers_the_device_split_with_signed_gates(self):
        posterior = make_k2_device_posterior()
        result = posterior.fit_policy_tree(max_depth=1, n_bootstrap=5)
        df = concat_visitors(posterior.observed)
        mobile_mask = (df["device"] == "mobile").to_numpy()

        assert len(result.segments) == 2
        mobile_seg = _find_segment(result.segments, df, mobile_mask)
        other_seg = _find_segment(result.segments, df, ~mobile_mask)
        assert mobile_seg.gate_estimate > 0
        assert other_seg.gate_estimate < 0


# ---------------------------------------------------------------------------
# Rule extraction (tree paths -> contracts rule clauses)
# ---------------------------------------------------------------------------


class TestRuleExtraction:
    def test_one_hot_split_yields_eq_rule_and_in_rule_with_dropped_level(self):
        """Right branch of device_mobile -> EqRule; left branch -> InRule
        over the other observed levels INCLUDING the get_dummies-dropped
        first level (desktop)."""
        posterior = make_k2_device_posterior()
        result = posterior.fit_policy_tree(max_depth=1, n_bootstrap=5)

        eq_segments = [
            s
            for s in result.segments
            if EqRule("device", "mobile") in s.rule.clauses
        ]
        assert len(eq_segments) == 1
        mobile_seg = eq_segments[0]
        assert len(mobile_seg.rule.clauses) == 1

        other_seg = next(s for s in result.segments if s is not mobile_seg)
        assert len(other_seg.rule.clauses) == 1
        clause = other_seg.rule.clauses[0]
        assert isinstance(clause, InRule)
        assert clause.feature == "device"
        assert set(clause.values) == {"desktop", "tablet"}

    def test_numeric_split_yields_comparison_rules_with_straddled_threshold(self):
        posterior = make_age_posterior()
        result = posterior.fit_policy_tree(max_depth=1, n_bootstrap=5)

        assert len(result.segments) == 2
        clauses_by_op = {}
        for seg in result.segments:
            assert len(seg.rule.clauses) == 1
            clause = seg.rule.clauses[0]
            assert isinstance(clause, ComparisonRule)
            assert clause.feature == "age"
            clauses_by_op[clause.operator] = clause
        assert set(clauses_by_op) == {"gt", "lte"}
        # Both sides carry the same threshold, between the straddling
        # data values (38 and 42).
        assert (
            clauses_by_op["gt"].threshold == clauses_by_op["lte"].threshold
        )
        assert 38.0 < clauses_by_op["gt"].threshold < 42.0

    def test_rule_membership_matches_tree_leaf_membership_exactly(self):
        """apply_rule(concat visitors, seg.rule) == tree-leaf member rows."""
        posterior = make_k3_region_posterior()
        result = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        df = concat_visitors(posterior.observed)
        arrays = extract_fit_arrays(posterior.observed)
        leaf_of_row = result.tree.apply(arrays.X)

        assert len(result.segments) >= 2
        for seg in result.segments:
            rule_mask = apply_rule(df, seg.rule).to_numpy()
            leaf_mask = leaf_of_row == seg.id
            np.testing.assert_array_equal(rule_mask, leaf_mask)

    def test_homogeneous_cate_yields_single_catch_all_segment(self):
        """Root-only tree -> ONE segment with empty clauses; apply_rule
        returns all-True for it (SegmentRule relaxed to permit ())."""
        posterior = make_homogeneous_k2_posterior(effect=0.5)
        result = posterior.fit_policy_tree(n_bootstrap=5)

        assert len(result.segments) == 1
        seg = result.segments[0]
        assert seg.population_share == 1.0
        assert seg.rule.clauses == ()
        mask = apply_rule(concat_visitors(posterior.observed), seg.rule)
        assert bool(mask.all())


# ---------------------------------------------------------------------------
# Gate computation (estimate, CI, metric-native contrasts)
# ---------------------------------------------------------------------------


class TestGateComputation:
    def test_gate_ci_is_10_90_percentiles_and_gate_estimate_is_mean(self):
        posterior = make_k2_device_posterior()
        result = posterior.fit_policy_tree(max_depth=1, n_bootstrap=5)
        df = concat_visitors(posterior.observed)
        mobile_mask = (df["device"] == "mobile").to_numpy()
        mobile_seg = _find_segment(result.segments, df, mobile_mask)

        # Hand-compute: per-draw segment-mean contrast. Every mobile row
        # carries identical draws, so the segment mean per draw is the
        # row value itself.
        seg_draws = k2_device_cate()[mobile_mask].mean(axis=0)  # (S,)
        expected = (K2_MOBILE_EFFECT + K2_DRAW_OFFSETS).mean()
        assert seg_draws.mean() == pytest.approx(expected, abs=1e-12)

        assert mobile_seg.gate_estimate == pytest.approx(
            seg_draws.mean(), abs=1e-9
        )
        assert mobile_seg.gate_ci[0] == pytest.approx(
            np.percentile(seg_draws, 10), abs=1e-6
        )
        assert mobile_seg.gate_ci[1] == pytest.approx(
            np.percentile(seg_draws, 90), abs=1e-6
        )

    def test_control_recommended_segment_gates_on_strongest_challenger(self):
        """Group a (contrasts -0.3 / -0.1) gates on the max-mean contrast
        (-0.1) — non-positive by construction."""
        posterior = make_k3_region_posterior()
        result = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        df = concat_visitors(posterior.observed)
        a_mask = (df["region"] == "a").to_numpy()
        seg_a = _find_segment(result.segments, df, a_mask)

        assert _recommended_arm(seg_a) == "control"
        assert seg_a.gate_estimate == pytest.approx(-0.1, abs=1e-6)
        assert seg_a.gate_estimate <= 0

    def test_continuous_gate_is_destandardized_to_outcome_units(self):
        """tau constant c (standardized), y_std=2.0 -> gate == 2c."""
        features = pd.DataFrame({"device": ["mobile", "desktop"] * 5})
        observed = make_observed(features, K2_VARIANT_NAMES)
        n = len(features) * len(K2_VARIANT_NAMES)
        posterior = make_continuous_posterior(
            observed, np.full((n, 8), 0.25, dtype=np.float64), y_std=2.0
        )

        result = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        assert len(result.segments) == 1
        assert result.segments[0].gate_estimate == pytest.approx(
            0.5, abs=1e-6
        )

    def test_binary_gate_is_probability_scale_cate(self):
        """mu=0, tau constant c -> gate == norm.cdf(c/2) - norm.cdf(-c/2)."""
        features = pd.DataFrame({"device": ["mobile", "desktop"] * 5})
        observed = make_observed(features, K2_VARIANT_NAMES)
        n = len(features) * len(K2_VARIANT_NAMES)
        c = 0.8
        posterior = make_binary_posterior(
            observed, np.full((n, 8), c, dtype=np.float64)
        )

        result = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        assert len(result.segments) == 1
        expected = norm.cdf(c / 2) - norm.cdf(-c / 2)
        assert result.segments[0].gate_estimate == pytest.approx(
            expected, abs=1e-6
        )


# ---------------------------------------------------------------------------
# arm_best_probabilities and allocation_map
# ---------------------------------------------------------------------------


class TestArmProbabilitiesAndAllocation:
    def test_arm_best_probabilities_keys_and_exact_draw_frequencies(self):
        """Arm 1 wins 7 of 10 draws, control the other 3 -> frequencies
        {0.3, 0.7, 0.0} exactly, keyed control-first in variant order."""
        posterior = make_uniform_k3_posterior(winners=[1] * 7 + [0] * 3)
        result = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)

        assert len(result.segments) == 1
        seg = result.segments[0]
        observed = posterior.observed
        assert list(seg.arm_best_probabilities) == [
            observed.control_name,
            *observed.treatment_names,
        ]
        assert seg.arm_best_probabilities == {
            "control": 0.3,
            "treatment": 0.7,
            "treatment_2": 0.0,
        }
        assert len(seg.arm_best_probabilities) == 3
        assert sum(seg.arm_best_probabilities.values()) == pytest.approx(
            1.0, abs=1e-6
        )

    def test_allocation_map_rows_sum_to_one_and_match_segment_ordering(self):
        posterior = make_k3_region_posterior()
        result = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)

        assert [s.id for s in result.segments] == sorted(
            result.allocation_map.keys()
        )
        for weights in result.allocation_map.values():
            assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
            assert set(weights.keys()) == set(K3_VARIANT_NAMES)


# ---------------------------------------------------------------------------
# Signature and hyperparameters
# ---------------------------------------------------------------------------


class TestSignatureAndHyperparameters:
    def test_signature_defaults_match_the_l1_surface(self):
        params = inspect.signature(
            HurdleBCFResult.fit_policy_tree
        ).parameters
        assert params["max_depth"].default == 3
        assert params["min_segment_share"].default == 0.10
        assert params["n_bootstrap"].default == 50
        assert params["bootstrap_seed"].default == 0

    def test_min_segment_share_floors_leaf_population(self):
        """A ~5% feature-defined group does NOT get its own leaf at the
        default min_segment_share=0.10."""
        posterior = make_rare_group_posterior()
        result = posterior.fit_policy_tree(
            max_depth=3, min_segment_share=0.10, n_bootstrap=5
        )
        for seg in result.segments:
            assert seg.population_share >= 0.10 - 1e-9


# ---------------------------------------------------------------------------
# Stability (bootstrap-replicability)
# ---------------------------------------------------------------------------


class TestStability:
    def test_stability_scores_deterministic_given_bootstrap_seed(self):
        posterior = make_k2_device_posterior()
        first = posterior.fit_policy_tree(
            max_depth=1, n_bootstrap=25, bootstrap_seed=42
        )
        second = posterior.fit_policy_tree(
            max_depth=1, n_bootstrap=25, bootstrap_seed=42
        )

        assert set(first.stability_scores) == set(second.stability_scores)
        for leaf_id, score in first.stability_scores.items():
            assert score == pytest.approx(
                second.stability_scores[leaf_id], abs=1e-9
            )

    def test_n_bootstrap_zero_gives_nan_scores_and_user_warning(self):
        posterior = make_k2_device_posterior()
        with pytest.warns(UserWarning):
            result = posterior.fit_policy_tree(max_depth=1, n_bootstrap=0)

        assert result.stability_scores  # non-empty
        assert all(
            math.isnan(v) for v in result.stability_scores.values()
        )
        assert all(math.isnan(s.stability_score) for s in result.segments)

    def test_cleanly_separated_groups_replicate_with_high_stability(self):
        posterior = make_k2_device_posterior()
        result = posterior.fit_policy_tree(
            max_depth=1, n_bootstrap=50, bootstrap_seed=7
        )
        assert result.stability_scores
        for score in result.stability_scores.values():
            assert score >= 0.9

    def test_stability_scores_within_unit_interval_or_nan(self):
        posterior = make_k3_region_posterior()
        result = posterior.fit_policy_tree(
            max_depth=2, n_bootstrap=10, bootstrap_seed=3
        )
        for score in result.stability_scores.values():
            assert math.isnan(score) or 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Plumbing (observed propagation, method presence, guards)
# ---------------------------------------------------------------------------


class TestPlumbing:
    def test_result_observed_is_posterior_observed(self):
        posterior = make_k2_device_posterior()
        result = posterior.fit_policy_tree(max_depth=1, n_bootstrap=5)
        assert isinstance(result, PolicyTreeResult)
        assert result.observed is posterior.observed

    @pytest.mark.parametrize(
        "result_cls",
        [HurdleBCFResult, ContinuousBCFResult, BinaryBCFResult],
        ids=["hurdle", "continuous", "binary"],
    )
    @pytest.mark.parametrize(
        "method_name", ["fit_policy_tree", "thompson_allocation"]
    )
    def test_analysis_methods_defined_on_result_type(
        self, result_cls, method_name
    ):
        assert callable(inspect.getattr_static(result_cls, method_name))

    def test_observed_none_raises_value_error_naming_the_problem(self):
        """Private-helper-constructed posteriors (observed=None) cannot
        be analyzed — the error names the missing observed data."""
        posterior = make_hurdle_posterior(None, k2_device_cate())
        with pytest.raises(ValueError, match="observed"):
            posterior.fit_policy_tree()

    def test_negative_n_bootstrap_raises(self):
        """n_bootstrap=0 is the documented skip; negative is nonsense and
        must fail loud (not silently divide by a negative count)."""
        posterior = make_k2_device_posterior()
        with pytest.raises(ValueError, match="n_bootstrap"):
            posterior.fit_policy_tree(n_bootstrap=-1)
