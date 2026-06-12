"""Contract tests for ``posterior.thompson_allocation`` (6-II batch).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Posterior result types expose canonical analysis methods"
      (thompson_allocation epsilon-clip scenario, signature default)
    "K >= 3 analysis primitives share one best-arm rule"
      (thompson includes control under the best-arm rule)
  Design: "PolicyTreeResult and the tree data model" — the
    "thompson_allocation's epsilon kwarg vs L1's controls-retention
    story" subsection (epsilon is the within-Thompson safety-net floor,
    NOT the operator-facing controls-retention dial).

These tests define "done". The method does NOT exist yet, so the correct
initial red state is AttributeError (no ``thompson_allocation`` on the
result types) or ImportError on ``pytyche.analysis._thompson``.

Mechanics pinned here (the implementer builds exactly this):
- Segment membership via ``apply_rule(concatenated visitors, seg.rule)``.
- Raw frequencies: per draw, the mean contrast vector over members is
  reduced by the shared best-arm rule; each arm's raw allocation is its
  win frequency over draws — control included.
- The epsilon floor is an EXACT ITERATIVE FLOOR-CLIP, not a mixture:
  arms below epsilon/K are raised to exactly epsilon/K, the rest are
  rescaled to preserve sum 1, iterating until stable. When no raw
  frequency is below epsilon/K, the floor is INERT — raw frequencies
  are returned unchanged.
- Return shape: ``dict[int, dict[str, float]]`` keyed by segment id;
  inner dicts keyed by VARIANT NAMES, control included.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from pytyche.bcf.config import HurdleBCFResult
from pytyche.contracts import EqRule, InRule, SegmentRule
from tests.test_analysis._builders import (
    K2_VARIANT_NAMES,
    K3_VARIANT_NAMES,
    k2_device_cate,
    make_binary_posterior,
    make_continuous_posterior,
    make_hurdle_posterior,
    make_k2_device_posterior,
    make_k3_region_posterior,
    make_observed,
    make_segment,
    make_uniform_k3_posterior,
)

# ---------------------------------------------------------------------------
# Segment helpers (rules must carry clauses — the empty-clause catch-all
# relaxation is fit_policy_tree's output shape, not an input requirement)
# ---------------------------------------------------------------------------


def _all_regions_segment(seg_id: int = 0):
    return make_segment(
        seg_id,
        SegmentRule("everyone", (InRule("region", ("a", "b", "c")),)),
        K3_VARIANT_NAMES,
    )


def _all_devices_segment(seg_id: int, arm_names):
    return make_segment(
        seg_id,
        SegmentRule(
            "everyone", (InRule("device", ("desktop", "mobile", "tablet")),)
        ),
        arm_names,
    )


# ---------------------------------------------------------------------------
# Epsilon floor
# ---------------------------------------------------------------------------


class TestEpsilonFloor:
    def test_epsilon_floor_holds_and_rows_sum_to_one(self):
        """Degenerate raw frequencies {0, 1, 0} at epsilon=0.05: every
        allocation >= 0.05/K and the segment sums to 1 within 1e-6."""
        posterior = make_uniform_k3_posterior(winners=[1] * 10)
        seg = _all_regions_segment()

        allocation = posterior.thompson_allocation(
            segments=[seg], epsilon=0.05
        )

        k = len(K3_VARIANT_NAMES)
        weights = allocation[seg.id]
        assert set(weights) == set(K3_VARIANT_NAMES)
        for value in weights.values():
            assert value >= 0.05 / k - 1e-12
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)

    def test_control_sweeps_all_negative_contrasts_at_epsilon_zero(self):
        """Every draw has both contrasts negative -> control gets 1.0."""
        posterior = make_uniform_k3_posterior(winners=[0] * 10)
        seg = _all_regions_segment()

        allocation = posterior.thompson_allocation(
            segments=[seg], epsilon=0.0
        )

        weights = allocation[seg.id]
        assert weights["control"] == pytest.approx(1.0, abs=1e-9)
        assert weights["treatment"] == pytest.approx(0.0, abs=1e-9)
        assert weights["treatment_2"] == pytest.approx(0.0, abs=1e-9)

    def test_control_sweep_with_epsilon_floor_is_exact(self):
        """Same control sweep at epsilon=0.06: floored treatments get
        exactly 0.02 each and control rescales to 0.96."""
        posterior = make_uniform_k3_posterior(winners=[0] * 10)
        seg = _all_regions_segment()

        allocation = posterior.thompson_allocation(
            segments=[seg], epsilon=0.06
        )

        weights = allocation[seg.id]
        for value in weights.values():
            assert value >= 0.02 - 1e-12
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        assert weights["control"] == pytest.approx(0.96, abs=1e-9)
        assert weights["treatment"] == pytest.approx(0.02, abs=1e-9)
        assert weights["treatment_2"] == pytest.approx(0.02, abs=1e-9)

    def test_epsilon_floor_is_inert_when_not_binding(self):
        """epsilon is the within-Thompson safety-net floor, NOT an
        exploration mixer.

        When every raw best-arm frequency already clears epsilon/K, the
        returned allocation EQUALS the raw frequencies (within 1e-9) —
        no mixing toward uniform. Exploration is the L1 Explore cell's
        job (design.md three-layer controls-retention subsection); a
        mixture here would double-count it.
        """
        # Raw frequencies 0.3 control / 0.5 arm1 / 0.2 arm2 — all well
        # above 0.02/3.
        posterior = make_uniform_k3_posterior(
            winners=[0] * 3 + [1] * 5 + [2] * 2
        )
        seg = _all_regions_segment()

        allocation = posterior.thompson_allocation(
            segments=[seg], epsilon=0.02
        )

        weights = allocation[seg.id]
        assert weights["control"] == pytest.approx(0.3, abs=1e-9)
        assert weights["treatment"] == pytest.approx(0.5, abs=1e-9)
        assert weights["treatment_2"] == pytest.approx(0.2, abs=1e-9)

    def test_raw_frequencies_recovered_exactly_at_epsilon_zero(self):
        """Crafted 70/30 draw winners -> {0.3, 0.7, 0.0}."""
        posterior = make_uniform_k3_posterior(winners=[1] * 7 + [0] * 3)
        seg = _all_regions_segment()

        allocation = posterior.thompson_allocation(
            segments=[seg], epsilon=0.0
        )

        weights = allocation[seg.id]
        assert weights["control"] == pytest.approx(0.3, abs=1e-9)
        assert weights["treatment"] == pytest.approx(0.7, abs=1e-9)
        assert weights["treatment_2"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Keys, signature, membership
# ---------------------------------------------------------------------------


class TestKeysAndMembership:
    def test_outer_keys_are_segment_ids_inner_keys_are_variant_names(self):
        posterior = make_k3_region_posterior()
        seg_a = make_segment(
            5,
            SegmentRule("region a", (EqRule("region", "a"),)),
            K3_VARIANT_NAMES,
        )
        seg_bc = make_segment(
            9,
            SegmentRule("regions b+c", (InRule("region", ("b", "c")),)),
            K3_VARIANT_NAMES,
        )

        allocation = posterior.thompson_allocation(
            segments=[seg_a, seg_bc], epsilon=0.02
        )

        assert sorted(allocation.keys()) == [5, 9]
        for weights in allocation.values():
            assert set(weights.keys()) == set(K3_VARIANT_NAMES)

    def test_epsilon_default_is_0_02(self):
        params = inspect.signature(
            HurdleBCFResult.thompson_allocation
        ).parameters
        assert params["epsilon"].default == 0.02

    def test_membership_respects_segment_rules(self):
        """Two segments partitioning visitors by device see only their
        own members' draws: mobile CATEs are strictly positive (arm 1
        wins every draw), the rest strictly negative (control wins)."""
        posterior = make_k2_device_posterior()
        seg_mobile = make_segment(
            1,
            SegmentRule("mobile", (EqRule("device", "mobile"),)),
            K2_VARIANT_NAMES,
        )
        seg_other = make_segment(
            2,
            SegmentRule(
                "not mobile", (InRule("device", ("desktop", "tablet")),)
            ),
            K2_VARIANT_NAMES,
        )

        allocation = posterior.thompson_allocation(
            segments=[seg_mobile, seg_other], epsilon=0.0
        )

        assert allocation[1]["treatment"] == pytest.approx(1.0, abs=1e-9)
        assert allocation[1]["control"] == pytest.approx(0.0, abs=1e-9)
        assert allocation[2]["control"] == pytest.approx(1.0, abs=1e-9)
        assert allocation[2]["treatment"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Polymorphism and guards
# ---------------------------------------------------------------------------


class TestPolymorphismAndGuards:
    def test_method_form_returns_same_shape_dict_on_all_three_types(self):
        features = pd.DataFrame({"device": ["mobile", "desktop"] * 5})
        observed = make_observed(features, K2_VARIANT_NAMES)
        n = len(features) * len(K2_VARIANT_NAMES)

        posteriors = [
            make_k2_device_posterior(),
            make_continuous_posterior(
                observed, np.full((n, 8), 0.2, dtype=np.float64), y_std=2.0
            ),
            make_binary_posterior(
                observed, np.full((n, 8), 0.6, dtype=np.float64)
            ),
        ]
        seg = _all_devices_segment(0, K2_VARIANT_NAMES)

        for posterior in posteriors:
            allocation = posterior.thompson_allocation(
                segments=[seg], epsilon=0.02
            )
            assert set(allocation.keys()) == {0}
            weights = allocation[0]
            assert set(weights.keys()) == set(K2_VARIANT_NAMES)
            assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)

    def test_observed_none_raises_value_error_naming_the_problem(self):
        posterior = make_hurdle_posterior(None, k2_device_cate())
        seg = _all_devices_segment(0, K2_VARIANT_NAMES)
        with pytest.raises(ValueError, match="observed"):
            posterior.thompson_allocation(segments=[seg], epsilon=0.02)

    @pytest.mark.parametrize("epsilon", [-0.01, 1.01, 1.5])
    def test_epsilon_outside_unit_interval_raises(self, epsilon):
        """epsilon > 1 would demand per-arm floors that cannot sum to 1;
        negative epsilon is nonsense. Fail loud, not a silent bad dict."""
        posterior = make_k2_device_posterior()
        seg = _all_devices_segment(0, K2_VARIANT_NAMES)
        with pytest.raises(ValueError, match="epsilon"):
            posterior.thompson_allocation(segments=[seg], epsilon=epsilon)

    def test_zero_member_segment_raises(self):
        """A segment whose rule matches no visitors raises ValueError —
        NaN weights from an empty mean must never reach a caller (the
        6-II carry-forward, closed by the 6-III recommendation batch)."""
        posterior = make_k2_device_posterior()
        seg = make_segment(
            7,
            SegmentRule("nobody", (EqRule("device", "tv"),)),
            K2_VARIANT_NAMES,
        )
        with pytest.raises(ValueError, match="segment"):
            posterior.thompson_allocation(segments=[seg], epsilon=0.02)
