"""Edge-case tests for the recommendation engine internals (§6).

Supplements the locked contract suite (``test_recommendation.py``) with
boundary behavior the contracts don't pin: short histories, missing
level draws, validation messages, schedule-exhausted cold starts. All
array math on hand-built posteriors — no MCMC.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytyche.bcf.config import compute_num_trees_tau
from pytyche.experiment.cells import BaselinePolicy, Cell, UniformPolicy
from pytyche.experiment.experiment import Experiment, compute_cell_observations
from pytyche.experiment.recommendation import (
    ExpectedLossRule,
    NextRoundPlan,
    cold_start_plan,
    detect_dropped_treatments,
    next_fit_num_trees_tau,
    recommend,
)
from pytyche.experiment.schedule import FixedSchedule
from tests.test_analysis._builders import (
    K2_VARIANT_NAMES,
    make_homogeneous_k2_posterior,
)

K2_TREATMENTS = list(K2_VARIANT_NAMES)


def _experiment(round_idx: int, posterior) -> Experiment:
    return Experiment(
        round_idx=round_idx,
        posterior=posterior,
        analysis=posterior.analyze(bootstrap_seed=0),
        cells_shipped=[],
        cell_observations=[],
        next_recommendation=None,
        truth_comparison=None,
    )


class TestExpectedLossRuleEdges:
    def test_history_shorter_than_sustained_rounds_is_not_a_candidate(self):
        passing = make_homogeneous_k2_posterior(0.5)
        history = [_experiment(0, passing)]
        segment = passing.fit_policy_tree(bootstrap_seed=0).segments[0]

        assert (
            ExpectedLossRule().is_candidate("treatment", segment, history)
            is False
        )


class TestNextRoundPlanValidationMessages:
    def test_weight_sum_error_names_the_sum(self):
        with pytest.raises(ValueError, match="0.8"):
            NextRoundPlan(
                n_visitors=1_000,
                cells=[
                    Cell(id="control", policy=BaselinePolicy(), weight=0.5),
                    Cell(
                        id="explore",
                        policy=UniformPolicy(over=K2_TREATMENTS),
                        weight=0.3,
                    ),
                ],
                treatments=K2_TREATMENTS,
                dropped_treatments=[],
                graduation_candidates=[],
                prose_summary="plan",
            )


class TestDetectDroppedTreatmentsEdges:
    def test_history_shorter_than_sustained_rounds_drops_nothing(self):
        starved = {0: {"control": 0.99, "a": 0.005, "b": 0.005}}

        dropped = detect_dropped_treatments(
            [starved], treatments=["control", "a", "b"],
            epsilon=0.02, sustained_rounds=2,
        )
        assert dropped == []

    def test_missing_treatment_key_counts_as_zero_allocation(self):
        starved = {0: {"control": 0.99, "a": 0.01}}  # no "b" key at all

        dropped = detect_dropped_treatments(
            [starved, starved], treatments=["control", "a", "b"],
            epsilon=0.02, sustained_rounds=2,
        )
        assert dropped == ["a", "b"]

    def test_returns_names_in_treatments_order(self):
        starved = {0: {"control": 0.99, "a": 0.005, "b": 0.005}}

        dropped = detect_dropped_treatments(
            [starved, starved], treatments=["control", "b", "a"],
            epsilon=0.02, sustained_rounds=2,
        )
        assert dropped == ["b", "a"]


class TestComputeCellObservationsGuards:
    def test_missing_level_draws_raises(self):
        # The builder leaves p_samples / sev_samples at None.
        posterior = make_homogeneous_k2_posterior(0.5)
        observed = posterior.observed
        assert observed is not None
        n_rows = sum(len(v.visitors) for v in observed.variants)
        cells = [
            Cell(id="control", policy=BaselinePolicy(), weight=0.5),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K2_TREATMENTS),
                weight=0.5,
            ),
        ]
        assignment = np.array(
            ["control", "explore"] * (n_rows // 2), dtype=object
        )

        with pytest.raises(ValueError, match="p_samples"):
            compute_cell_observations(posterior, cells, assignment)


class TestColdStartEdges:
    def test_none_n_visitors_passes_through(self):
        plan = cold_start_plan(K2_TREATMENTS, n_visitors=None)
        assert plan.n_visitors is None
        assert plan.prose_summary.strip()


class TestRecommendValidation:
    def test_floor_error_names_both_parameters(self):
        analysis = make_homogeneous_k2_posterior(0.5).analyze(bootstrap_seed=0)
        with pytest.raises(
            ValueError, match="min_control_weight.*min_explore_weight"
        ):
            recommend(
                analysis,
                history=[],
                treatments=K2_TREATMENTS,
                schedule=FixedSchedule(per_round=1_000, n_rounds=3),
                min_control_weight=0.7,
                min_explore_weight=0.3,
            )


def test_next_fit_num_trees_tau_root_only_tree_floors_d_tau():
    # Homogeneous CATE: every label identical, the tree never splits, and
    # the posterior-mean CATEs are constant — d_tau floors at 1, sigma at 0.
    posterior = make_homogeneous_k2_posterior(0.5)
    tree = posterior.fit_policy_tree(bootstrap_seed=0)

    result = next_fit_num_trees_tau(posterior, tree, cumulative_n=10_000)

    assert result == compute_num_trees_tau(10_000, d_tau=1, sigma_tau=0.0)
