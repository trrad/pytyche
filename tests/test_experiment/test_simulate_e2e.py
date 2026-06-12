"""K=3 end-to-end: the sim adapter drives pt.sequential_experiment (§8).

Statistical tier — real hurdle fits. This is the tutorial's exact path
(`simulated_experiment_generator` over `clustered_realistic` at K=3 →
`pt.sequential_experiment` → iterate) and it closes the §7-deferred loop
scenario "experiment.posterior carries K-arm shapes when treatments has
K >= 3". The TreePolicy feature-routing scenario is pinned here too: the
round-1 data is regenerated deterministically from the round-0 plan, and
the Optimized cell's aggregate arm shares are compared against the
allocation-map expectation under the tree's own leaf routing.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import pytyche as pt
from pytyche._internal.extraction import extract_fit_arrays
from pytyche.analysis import TruthComparison
from pytyche.bcf.config import HurdleBCFResult
from pytyche.experiment import FixedSchedule, UncalibratedWarning

pytestmark = pytest.mark.statistical

K3 = ["control", "treatment_1", "treatment_2"]
N_PER_ROUND = 270
N_ROUNDS = 2


@pytest.fixture(scope="module")
def k3_run():
    """One shared two-round K=3 run through the adapter."""
    generator = pt.simulated_experiment_generator(
        template="clustered_realistic",
        metric="revenue_per_visitor",
        effect_scale=1.0,
        K=3,
        seed=7,
    )
    exp = pt.sequential_experiment(
        generator=generator,
        schedule=FixedSchedule(per_round=N_PER_ROUND, n_rounds=N_ROUNDS),
        treatments=K3,
        seed=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UncalibratedWarning)
        exp.run_to_completion()
    return exp, generator


class TestKArmLoop:
    def test_posterior_carries_k_arm_shapes(self, k3_run):
        exp, _ = k3_run
        r = exp.history[-1]
        posterior = r.posterior
        assert isinstance(posterior, HurdleBCFResult)
        p = np.asarray(posterior.p_samples)
        sev = np.asarray(posterior.sev_samples)
        assert p.ndim == 3 and p.shape[2] == 3
        assert sev.shape == p.shape
        assert posterior.rpv_cate_samples.shape[2] == 2  # (n, S, K-1)

    def test_tree_and_thompson_have_k_entries(self, k3_run):
        exp, _ = k3_run
        r = exp.history[-1]
        plan = r.next_recommendation
        assert plan is not None and plan.tree is not None
        for weights in plan.tree.allocation_map.values():
            assert set(weights) == set(K3)
        thompson = r.posterior.thompson_allocation(
            segments=plan.tree.segments
        )
        for weights in thompson.values():
            assert set(weights) == set(K3)

    def test_rounds_complete_with_cells_and_truth(self, k3_run):
        exp, _ = k3_run
        assert len(exp.history) <= N_ROUNDS
        for r in exp.history:
            assert isinstance(r.truth_comparison, TruthComparison)
            assert [o.id for o in r.cell_observations] == [
                c.id for c in r.cells_shipped
            ]
        round_1 = exp.history[-1]
        if round_1.round_idx >= 1:
            assert any(
                c.id.startswith("optimized") for c in round_1.cells_shipped
            )

    def test_optimized_cell_routes_per_the_allocation_map(self, k3_run):
        exp, generator = k3_run
        if len(exp.history) < 2:
            pytest.skip("graduated before round 1; no engine-routed round")
        plan = exp.history[0].next_recommendation
        assert plan is not None and plan.tree is not None

        # The adapter is deterministic given (round_idx, plan): this is
        # byte-for-byte the data the loop saw in round 1.
        data, _ = generator(1, plan)
        combined = pd.concat(
            [v.visitors for v in data.variants], ignore_index=True
        )
        arm_of_row = np.concatenate(
            [
                np.full(len(v.visitors), j)
                for j, v in enumerate(data.variants)
            ]
        )
        optimized = combined["cell"].to_numpy() == "optimized"
        assert optimized.sum() >= 50

        # Expected aggregate arm shares = mean over optimized rows of the
        # allocation at each row's leaf, under the tree's own routing.
        feature_names = extract_fit_arrays(plan.tree.observed).feature_names
        features = combined.drop(
            columns=[
                c
                for c in combined.columns
                if c
                in {
                    "visitor_id",
                    "experiment_id",
                    "variant",
                    "converted",
                    "revenue",
                    "orders_count",
                    "sessions_count",
                    "cell",
                }
                or c.startswith("propensity")
            ]
        )
        encoded = pd.get_dummies(features, drop_first=True).reindex(
            columns=list(feature_names), fill_value=0
        )
        leaves = plan.tree.tree.apply(
            encoded.to_numpy(dtype=np.float64)[optimized]
        )
        expected = np.zeros(3)
        for leaf in leaves:
            weights = plan.tree.allocation_map[int(leaf)]
            expected += np.array([weights[name] for name in K3])
        expected /= len(leaves)

        observed_counts = np.bincount(arm_of_row[optimized], minlength=3)
        observed_shares = observed_counts / optimized.sum()
        np.testing.assert_allclose(observed_shares, expected, atol=0.17)
