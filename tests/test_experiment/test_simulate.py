"""Contract tests for the sim-mode generator adapter (§8) — generation level.

Fast tier: the adapter samples features and outcomes (no MCMC). Pins the
`sequential-experiment-loop` sim-adapter scenarios at the adapter surface:
the one-call API shape (D19), the K ≥ 3 scope (D18), cell-weight
allocation, policy-driven assignment through the `treatment_assignment`
hook (no fixed-probabilities fallback), blended-propensity recording,
D17 cell-column recording, K ≥ 3 truth fields, and determinism. The
TreePolicy *feature-routing* frequencies are pinned at the loop level in
``test_simulate_e2e.py`` (they need a real engine tree).

The blend fixture uses a ROOT-ONLY tree with a hand-built allocation map,
so every visitor shares one hand-computable blend — the propensity pin is
exact arithmetic, not a mirror of the adapter's implementation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import pytyche as pt
from pytyche.contracts import CalibrationTruth, ObservedExperimentData
from pytyche.experiment import (
    BaselinePolicy,
    Cell,
    TreePolicy,
    UniformPolicy,
)
from pytyche.experiment.recommendation import cold_start_plan
from tests.test_analysis._builders import make_uniform_k3_posterior

K3 = ["control", "treatment_1", "treatment_2"]


def _adapter(K: int = 3, seed: int = 42, **kwargs):
    return pt.simulated_experiment_generator(
        template="clustered_realistic",
        metric="revenue_per_visitor",
        effect_scale=0.3,
        K=K,
        seed=seed,
        **kwargs,
    )


def _cold_plan(n: int = 600):
    return cold_start_plan(K3, n_visitors=n)


def _blend_plan(n: int = 600):
    """Three cells whose blended propensities are constant and exact.

    Root-only tree (routes every visitor to one leaf) with a hand-built
    allocation map keyed by the template's arm names:
      P(treatment_1) = 0.2*0 + 0.3*(1/3) + 0.5*0.8 = 0.5
      P(treatment_2) = 0.2*0 + 0.3*(1/3) + 0.5*0.1 = 0.15
    """
    tree_result = make_uniform_k3_posterior([1] * 16).fit_policy_tree(
        bootstrap_seed=0
    )
    leaf_id = sorted(tree_result.allocation_map)[0]
    allocation = {
        leaf_id: {"control": 0.1, "treatment_1": 0.8, "treatment_2": 0.1}
    }
    cells = [
        Cell(id="control", policy=BaselinePolicy(), weight=0.2),
        Cell(
            id="explore",
            policy=UniformPolicy(over=K3, treatments=K3),
            weight=0.3,
        ),
        Cell(
            id="optimized",
            policy=TreePolicy(tree_result.tree, allocation, treatments=K3),
            weight=0.5,
        ),
    ]
    plan = cold_start_plan(K3, n_visitors=n)
    return dataclasses.replace(plan, cells=cells, tree=tree_result)


def _concat(observed: ObservedExperimentData) -> pd.DataFrame:
    return pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )


EXPECTED_BLEND = {"treatment_1": 0.5, "treatment_2": 0.15}
EXPECTED_CONTROL = 0.2 + 0.3 / 3 + 0.5 * 0.1  # 0.35


# ---------------------------------------------------------------------------
# API shape (D19) + scope (D18)
# ---------------------------------------------------------------------------


class TestAdapterApi:
    def test_one_call_returns_generator_conforming_callable(self):
        generator = _adapter()
        data, truth = generator(0, _cold_plan())
        assert isinstance(data, ObservedExperimentData)
        assert isinstance(truth, CalibrationTruth)

    def test_rejects_k2_pointing_at_custom_generator(self):
        with pytest.raises(ValueError, match="custom generator"):
            _adapter(K=2)

    def test_unknown_template_names_the_registered_ones(self):
        with pytest.raises(ValueError, match="clustered_realistic"):
            pt.simulated_experiment_generator(
                template="not_a_template",
                metric="revenue_per_visitor",
                effect_scale=0.3,
                K=3,
                seed=0,
            )

    def test_template_silently_ignoring_k_is_rejected_at_construction(self):
        # Most templates absorb K via **kwargs and build a K=2 paired
        # config; that must fail loudly at construction, not rounds later
        # inside assign_and_observe.
        with pytest.raises(ValueError, match="did not honor K"):
            pt.simulated_experiment_generator(
                template="constant",
                metric="revenue_per_visitor",
                effect_scale=0.3,
                K=3,
                seed=0,
            )

    def test_plan_without_n_visitors_raises(self):
        generator = _adapter()
        plan = dataclasses.replace(_cold_plan(), n_visitors=None)
        with pytest.raises(ValueError, match="n_visitors"):
            generator(0, plan)

    def test_tree_policy_cells_require_plan_tree(self):
        generator = _adapter()
        plan = dataclasses.replace(_blend_plan(), tree=None)
        with pytest.raises(ValueError, match="tree"):
            generator(0, plan)

    def test_reexports(self):
        from pytyche.experiment import sequential as sequential_mod
        from pytyche.experiment import simulate as simulate_mod

        assert (
            pt.simulated_experiment_generator
            is simulate_mod.simulated_experiment_generator
        )
        assert "simulated_experiment_generator" in pt.__all__
        assert pt.Generator is sequential_mod.Generator
        assert "Generator" in pt.__all__


# ---------------------------------------------------------------------------
# Round data shape
# ---------------------------------------------------------------------------


class TestRoundData:
    def test_round_matches_plan_size_names_and_metric(self):
        data, truth = _adapter()(0, _cold_plan(600))
        assert [v.name for v in data.variants] == K3
        assert data.metric == "revenue_per_visitor"
        assert sum(len(v.visitors) for v in data.variants) == 600
        assert truth is not None

    def test_truth_carries_k3_fields(self):
        _, truth = _adapter()(0, _cold_plan(600))
        assert truth is not None
        assert truth.cate_per_visitor is None
        assert truth.contrast_cate_per_visitor is not None
        assert len(truth.contrast_cate_per_visitor) == 2
        assert truth.p_per_visitor is not None
        assert len(truth.p_per_visitor) == 3
        assert truth.m_per_visitor is not None
        assert len(truth.m_per_visitor) == 3

    def test_cell_column_recorded_with_plan_ids(self):
        plan = _blend_plan(600)
        data, _ = _adapter()(0, plan)
        combined = _concat(data)
        assert "cell" in combined.columns
        plan_ids = {c.id for c in plan.cells}
        assert set(combined["cell"].unique()) <= plan_ids

        # Cell shares follow the weights (binomial tolerance at n=600).
        shares = combined["cell"].value_counts(normalize=True)
        for cell in plan.cells:
            assert shares.get(cell.id, 0.0) == pytest.approx(
                cell.weight, abs=0.10
            )


# ---------------------------------------------------------------------------
# Assignment + propensity recording
# ---------------------------------------------------------------------------


class TestAssignmentAndPropensities:
    def test_propensity_columns_equal_constant_blend(self):
        data, _ = _adapter()(0, _blend_plan(600))
        combined = _concat(data)
        assert "propensity" not in combined.columns
        for arm, expected in (
            ("propensity_1", EXPECTED_BLEND["treatment_1"]),
            ("propensity_2", EXPECTED_BLEND["treatment_2"]),
        ):
            values = combined[arm].to_numpy(dtype=np.float64)
            assert values.min() >= 0.0 and values.max() <= 1.0
            np.testing.assert_allclose(values, expected, atol=1e-9)

    def test_arm_shares_follow_the_blend(self):
        data, _ = _adapter()(0, _blend_plan(600))
        total = sum(len(v.visitors) for v in data.variants)
        shares = {v.name: len(v.visitors) / total for v in data.variants}
        assert shares["control"] == pytest.approx(EXPECTED_CONTROL, abs=0.10)
        assert shares["treatment_1"] == pytest.approx(
            EXPECTED_BLEND["treatment_1"], abs=0.10
        )
        assert shares["treatment_2"] == pytest.approx(
            EXPECTED_BLEND["treatment_2"], abs=0.10
        )

    def test_cells_drive_assignment_not_template_probabilities(self):
        # Baseline 0.7 + Uniform 0.3 → arm0 share ≈ 0.8; the template's
        # internal randomization would spread arms ~evenly. A wide margin
        # separates the two decisively.
        cells = [
            Cell(id="control", policy=BaselinePolicy(), weight=0.7),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K3, treatments=K3),
                weight=0.3,
            ),
        ]
        plan = dataclasses.replace(_cold_plan(600), cells=cells)
        data, _ = _adapter()(0, plan)
        total = sum(len(v.visitors) for v in data.variants)
        control_share = len(data.variants[0].visitors) / total
        assert control_share == pytest.approx(0.8, abs=0.10)


# ---------------------------------------------------------------------------
# treatment_names renaming (D21 — presentation-only)
# ---------------------------------------------------------------------------

NARRATIVE_NAMES = ["control", "low_promo", "free_ship"]


class TestTreatmentNames:
    def test_renames_variants_in_template_arm_order(self):
        generator = _adapter(treatment_names=NARRATIVE_NAMES)
        data, truth = generator(0, cold_start_plan(NARRATIVE_NAMES, n_visitors=300))
        assert [v.name for v in data.variants] == NARRATIVE_NAMES
        assert truth is not None

    def test_renaming_leaves_truth_untouched(self):
        plan_default = cold_start_plan(K3, n_visitors=300)
        plan_renamed = cold_start_plan(NARRATIVE_NAMES, n_visitors=300)
        _, truth_default = _adapter(seed=5)(0, plan_default)
        _, truth_renamed = _adapter(seed=5, treatment_names=NARRATIVE_NAMES)(
            0, plan_renamed
        )
        assert truth_default is not None and truth_renamed is not None
        assert truth_default.m_per_visitor is not None
        assert truth_renamed.m_per_visitor is not None
        for default_arm, renamed_arm in zip(
            truth_default.m_per_visitor,
            truth_renamed.m_per_visitor,
            strict=True,
        ):
            np.testing.assert_array_equal(
                default_arm.values, renamed_arm.values
            )

    def test_wrong_length_raises_naming_k(self):
        with pytest.raises(ValueError, match="3"):
            _adapter(treatment_names=["control", "low_promo"])

    def test_duplicate_names_raise(self):
        with pytest.raises(ValueError, match="unique"):
            _adapter(treatment_names=["control", "promo", "promo"])


# ---------------------------------------------------------------------------
# Truth alignment (reviewer-found CRITICAL: generation-order truth)
# ---------------------------------------------------------------------------


class TestTruthAlignment:
    def test_truth_arrays_ride_with_their_visitors(self):
        # With a near-degenerate severity, a converter's observed revenue
        # IS its true per-arm severity mean — so each concatenated row's
        # revenue must match truth.m_per_visitor[its realized arm] at the
        # SAME position. Truth left in generation order pairs rows with
        # other visitors' surfaces and fails on most converted rows.
        generator = _adapter(seed=3, severity_sigma=1e-9, baseline_rate=0.4)
        data, truth = generator(0, _cold_plan(600))
        assert truth is not None and truth.m_per_visitor is not None

        combined = _concat(data)
        arm_of_row = np.concatenate(
            [np.full(len(v.visitors), j) for j, v in enumerate(data.variants)]
        )
        revenue = combined["revenue"].to_numpy(dtype=np.float64)
        converted = combined["converted"].to_numpy(dtype=bool)
        assert converted.sum() >= 100

        m_at_arm = np.stack(
            [m.values for m in truth.m_per_visitor], axis=1
        )[np.arange(len(combined)), arm_of_row]
        np.testing.assert_allclose(
            revenue[converted], m_at_arm[converted], rtol=1e-3
        )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_round_and_plan_reproduce_exactly(self):
        plan = _blend_plan(300)
        data_a, truth_a = _adapter(seed=7)(1, plan)
        data_b, truth_b = _adapter(seed=7)(1, plan)
        for va, vb in zip(data_a.variants, data_b.variants, strict=True):
            pd.testing.assert_frame_equal(va.visitors, vb.visitors)
        assert truth_a is not None and truth_b is not None
        assert truth_a.contrast_cate_per_visitor is not None
        assert truth_b.contrast_cate_per_visitor is not None
        for ca, cb in zip(
            truth_a.contrast_cate_per_visitor,
            truth_b.contrast_cate_per_visitor,
            strict=True,
        ):
            np.testing.assert_array_equal(ca.values, cb.values)

    def test_rounds_draw_fresh_visitors(self):
        generator = _adapter(seed=7)
        plan = _cold_plan(300)
        data_0, _ = generator(0, plan)
        data_1, _ = generator(1, plan)
        # Continuous feature draws are a.s. distinct across rounds; equal
        # sorted values would mean the round seed never advanced.
        float_col = next(
            c
            for c in _concat(data_0).columns
            if _concat(data_0)[c].dtype.kind == "f" and c != "revenue"
        )
        values_0 = np.sort(_concat(data_0)[float_col].to_numpy())
        values_1 = np.sort(_concat(data_1)[float_col].to_numpy())
        assert not np.array_equal(values_0, values_1)
