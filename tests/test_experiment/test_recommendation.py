"""Contract tests for the recommendation engine (§6).

Specs (authoritative):
  openspec/changes/sequential-experiment-api/specs/experiment-recommendation/spec.md
    NextRoundPlan / GraduationRule + ExpectedLossRule / GraduationCandidate
  openspec/changes/sequential-experiment-api/specs/experiment-cells/spec.md
    CellObservation fields + conventions (80% CIs — D6)
  design.md §Recommendation engine, §Cell-construction algorithm

All tests are fast-tier: posteriors are hand-built over real
ObservedExperimentData (tests/test_analysis/_builders) — analysis methods
on stored draws are array math, no MCMC.

Composition is the point: the engine consumes the shipped L2 primitives
(fit_policy_tree carries the tree + Thompson allocation_map;
recommendation_summary carries the graduation evidence). Tests pin
equality with direct L2 calls on the same posterior — never a parallel
implementation.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from pytyche.analysis import PolicyTreeResult
from pytyche.contracts import RecommendationSummary
from pytyche.experiment.cells import (
    BaselinePolicy,
    Cell,
    TreePolicy,
    UniformPolicy,
)
from pytyche.experiment.experiment import (
    CellObservation,
    Experiment,
    compute_cell_observations,
)
from pytyche.experiment.recommendation import (
    ExpectedLossRule,
    GraduationCandidate,
    GraduationRule,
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
    make_k2_device_posterior,
)

K2_TREATMENTS = list(K2_VARIANT_NAMES)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_plan(
    treatments: list[str] | None = None,
    dropped: list[str] | None = None,
    weights: tuple[float, float] = (0.5, 0.5),
) -> NextRoundPlan:
    treatments = treatments if treatments is not None else K2_TREATMENTS
    return NextRoundPlan(
        n_visitors=5_000,
        cells=[
            Cell(id="control", policy=BaselinePolicy(), weight=weights[0]),
            Cell(
                id="explore",
                policy=UniformPolicy(over=treatments),
                weight=weights[1],
            ),
        ],
        treatments=treatments,
        dropped_treatments=dropped if dropped is not None else [],
        graduation_candidates=[],
        prose_summary="plan",
    )


def _experiment(round_idx: int, posterior) -> Experiment:
    """A history entry: real analysis on a hand-built posterior."""
    return Experiment(
        round_idx=round_idx,
        posterior=posterior,
        analysis=posterior.analyze(bootstrap_seed=0),
        cells_shipped=[],
        cell_observations=[],
        next_recommendation=_valid_plan(),
        truth_comparison=None,
    )


def _recommend(analysis, history, **overrides):
    kwargs = {
        "history": history,
        "treatments": K2_TREATMENTS,
        "schedule": FixedSchedule(per_round=5_000, n_rounds=3),
        "min_control_weight": 0.05,
        "min_explore_weight": 0.05,
        "max_segment_depth": 3,
        "min_segment_share": 0.10,
        "graduation_rule": None,
        "seed": 0,
    }
    kwargs.update(overrides)
    return recommend(analysis, **kwargs)


# ---------------------------------------------------------------------------
# NextRoundPlan dataclass contract
# ---------------------------------------------------------------------------


class TestNextRoundPlan:
    def test_frozen(self):
        plan = _valid_plan()
        with pytest.raises(dataclasses.FrozenInstanceError):
            plan.treatments = []  # type: ignore[misc]

    def test_cell_weights_must_sum_to_one(self):
        with pytest.raises(ValueError):
            _valid_plan(weights=(0.5, 0.3))

    def test_dropped_must_be_disjoint_from_treatments(self):
        with pytest.raises(ValueError):
            _valid_plan(dropped=[K2_TREATMENTS[1]])


# ---------------------------------------------------------------------------
# GraduationCandidate dataclass contract
# ---------------------------------------------------------------------------


class TestGraduationCandidate:
    def _candidate(self) -> GraduationCandidate:
        posterior = make_homogeneous_k2_posterior(0.5)
        tree = posterior.fit_policy_tree(bootstrap_seed=0)
        summary = posterior.recommendation_summary(
            "treatment", segment=tree.segments[0]
        )
        return GraduationCandidate(
            treatment="treatment",
            segment=tree.segments[0],
            sustained_rounds=2,
            latest_recommendation=summary,
        )

    def test_fields(self):
        cand = self._candidate()
        assert cand.treatment == "treatment"
        assert cand.sustained_rounds == 2
        assert isinstance(cand.latest_recommendation, RecommendationSummary)

    def test_frozen(self):
        cand = self._candidate()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cand.sustained_rounds = 3  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Experiment / CellObservation dataclass contracts
# ---------------------------------------------------------------------------


class TestExperimentDataclass:
    def test_frozen_and_posterior_identity(self):
        exp = _experiment(0, make_k2_device_posterior())
        with pytest.raises(dataclasses.FrozenInstanceError):
            exp.round_idx = 1  # type: ignore[misc]
        assert exp.analysis.posterior is exp.posterior

    def test_observed_is_property_aliasing_posterior_observed(self):
        exp = _experiment(0, make_k2_device_posterior())
        assert exp.observed is exp.posterior.observed
        with pytest.raises(AttributeError):
            exp.observed = None  # type: ignore[misc]

    def test_summary_one_line_nonempty(self):
        exp = _experiment(0, make_k2_device_posterior())
        line = exp.summary_one_line()
        assert isinstance(line, str) and line.strip()
        assert "\n" not in line


# ---------------------------------------------------------------------------
# ExpectedLossRule
# ---------------------------------------------------------------------------


class TestExpectedLossRule:
    def test_defaults_match_canonical_thresholds(self):
        rule = ExpectedLossRule()
        assert rule.expected_loss_max == 0.005
        assert rule.p_positive_threshold == 0.95
        assert rule.p_better_threshold == 0.80
        assert rule.sustained_rounds == 2

    def test_satisfies_protocol(self):
        assert isinstance(ExpectedLossRule(), GraduationRule)

    def _segment_for(self, posterior):
        return posterior.fit_policy_tree(bootstrap_seed=0).segments[0]

    def test_single_round_firing_does_not_graduate(self):
        # Round 0 clearly fails the thresholds (negative effect); round 1
        # clearly passes (constant +0.5 effect) — one consecutive round.
        failing = make_homogeneous_k2_posterior(-0.5)
        passing = make_homogeneous_k2_posterior(0.5)
        history = [_experiment(0, failing), _experiment(1, passing)]
        segment = self._segment_for(passing)

        assert (
            ExpectedLossRule().is_candidate("treatment", segment, history)
            is False
        )

    def test_fires_after_two_consecutive_rounds(self):
        passing = make_homogeneous_k2_posterior(0.5)
        history = [_experiment(0, passing), _experiment(1, passing)]
        segment = self._segment_for(passing)

        assert (
            ExpectedLossRule().is_candidate("treatment", segment, history)
            is True
        )


# ---------------------------------------------------------------------------
# Cold start + cell construction
# ---------------------------------------------------------------------------


class TestCellConstruction:
    def test_cold_start_is_control_explore_5050(self):
        plan = cold_start_plan(K2_TREATMENTS, n_visitors=10_000)
        assert [c.id for c in plan.cells] == ["control", "explore"]
        assert [c.weight for c in plan.cells] == [0.5, 0.5]
        assert isinstance(plan.cells[0].policy, BaselinePolicy)
        assert isinstance(plan.cells[1].policy, UniformPolicy)
        assert plan.n_visitors == 10_000
        assert plan.treatments == K2_TREATMENTS
        assert plan.graduation_candidates == []
        assert plan.dropped_treatments == []
        assert plan.prose_summary.strip()
        assert plan.tree is None

    def test_engine_emits_control_explore_optimized_triple(self):
        analysis = make_k2_device_posterior().analyze(bootstrap_seed=0)
        plan = _recommend(
            analysis, [], min_control_weight=0.10, min_explore_weight=0.15
        )

        ids = [c.id for c in plan.cells]
        assert ids[0] == "control" and ids[1] == "explore"
        assert ids[2].startswith("optimized")
        weights = [c.weight for c in plan.cells]
        assert weights == pytest.approx([0.10, 0.15, 0.75])
        assert isinstance(plan.cells[2].policy, TreePolicy)

    def test_floor_sum_at_or_above_one_raises(self):
        analysis = make_k2_device_posterior().analyze(bootstrap_seed=0)
        with pytest.raises(ValueError):
            _recommend(
                analysis, [], min_control_weight=0.6, min_explore_weight=0.4
            )


# ---------------------------------------------------------------------------
# Engine composition over the L2 primitives
# ---------------------------------------------------------------------------


class TestEngineComposition:
    def test_optimized_policy_is_the_l2_tree_fit(self):
        posterior = make_k2_device_posterior()
        analysis = posterior.analyze(bootstrap_seed=0)
        plan = _recommend(analysis, [], seed=0)

        direct = posterior.fit_policy_tree(
            max_depth=3, min_segment_share=0.10, bootstrap_seed=0
        )
        policy = plan.cells[2].policy
        assert isinstance(policy, TreePolicy)
        assert policy.allocation_map == direct.allocation_map

    def test_plan_tree_is_the_round_policy_tree_fit(self):
        analysis = make_k2_device_posterior().analyze(bootstrap_seed=0)
        plan = _recommend(analysis, [], seed=0)

        assert isinstance(plan.tree, PolicyTreeResult)
        policy = plan.cells[2].policy
        assert isinstance(policy, TreePolicy)
        # One tree fit per round: the plan exposes the same PolicyTreeResult
        # the Optimized cell's TreePolicy was built from.
        assert plan.tree.tree is policy.tree
        assert plan.tree.allocation_map == policy.allocation_map

    def test_n_visitors_follows_schedule(self):
        analysis = make_k2_device_posterior().analyze(bootstrap_seed=0)
        schedule = FixedSchedule(per_round=7_000, n_rounds=3)

        plan = _recommend(analysis, [], schedule=schedule)
        assert plan.n_visitors == schedule.next_round_size(1) == 7_000

    def test_n_visitors_none_when_schedule_exhausted(self):
        posterior = make_k2_device_posterior()
        analysis = posterior.analyze(bootstrap_seed=0)
        schedule = FixedSchedule(per_round=7_000, n_rounds=2)
        history = [_experiment(0, posterior), _experiment(1, posterior)]

        plan = _recommend(analysis, history, schedule=schedule)
        assert plan.n_visitors is None

    def test_deterministic_given_state(self):
        posterior = make_k2_device_posterior()
        analysis = posterior.analyze(bootstrap_seed=0)
        a = _recommend(analysis, [], seed=3)
        b = _recommend(analysis, [], seed=3)
        assert a.prose_summary == b.prose_summary
        assert a.treatments == b.treatments
        assert [c.weight for c in a.cells] == [c.weight for c in b.cells]

    def test_prose_summary_is_multi_paragraph(self):
        analysis = make_k2_device_posterior().analyze(bootstrap_seed=0)
        plan = _recommend(analysis, [])
        assert plan.prose_summary.strip()
        assert "\n" in plan.prose_summary

    def test_custom_graduation_rule_is_consulted_with_current_round_last(self):
        posterior = make_homogeneous_k2_posterior(0.5)
        analysis = posterior.analyze(bootstrap_seed=0)
        prior = _experiment(0, posterior)
        seen: list[list] = []

        class RecordingRule:
            def is_candidate(self, treatment, segment, history) -> bool:
                seen.append(list(history))
                return False

        plan = _recommend(analysis, [prior], graduation_rule=RecordingRule())

        assert plan.graduation_candidates == []
        assert seen, "the engine never consulted the graduation rule"
        history_seen = seen[0]
        assert len(history_seen) == 2
        assert history_seen[0] is prior
        assert history_seen[-1].posterior is analysis.posterior

    def test_graduation_candidates_surface_with_sustained_history(self):
        passing = make_homogeneous_k2_posterior(0.5)
        analysis = passing.analyze(bootstrap_seed=0)
        history = [_experiment(0, passing)]

        plan = _recommend(analysis, history)

        assert plan.graduation_candidates, "expected a sustained candidate"
        cand = plan.graduation_candidates[0]
        assert cand.treatment == "treatment"
        assert cand.sustained_rounds >= 2
        assert isinstance(cand.latest_recommendation, RecommendationSummary)
        # Library does not auto-graduate: the treatment stays active.
        assert "treatment" in plan.treatments


# ---------------------------------------------------------------------------
# Adaptive tau-tree count (6.2.1)
# ---------------------------------------------------------------------------


def test_next_fit_num_trees_tau_matches_direct_computation():
    from pytyche.bcf.config import compute_num_trees_tau

    posterior = make_k2_device_posterior()
    tree = posterior.fit_policy_tree(bootstrap_seed=0)
    n = 4_321

    result = next_fit_num_trees_tau(posterior, tree, cumulative_n=n)

    # d_tau = unique split-feature count of the fitted tree; sigma_tau =
    # std of the posterior-mean CATEs (the validated legacy mechanic).
    sklearn_tree = tree.tree
    split_features = sklearn_tree.tree_.feature
    d_tau = len(set(split_features[split_features >= 0])) or 1
    cate_mean = np.asarray(posterior.rpv_cate_samples).mean(axis=1)
    sigma_tau = float(np.std(cate_mean))
    assert result == compute_num_trees_tau(n, d_tau=d_tau, sigma_tau=sigma_tau)


# ---------------------------------------------------------------------------
# Dropped-treatments detection (6.7)
# ---------------------------------------------------------------------------


class TestDroppedTreatments:
    def test_dropped_when_below_epsilon_everywhere_for_sustained_rounds(self):
        starved = {0: {"control": 0.99, "a": 0.005, "b": 0.005},
                   1: {"control": 0.99, "a": 0.005, "b": 0.005}}
        history = [starved, starved]

        dropped = detect_dropped_treatments(
            history, treatments=["control", "a", "b"],
            epsilon=0.02, sustained_rounds=2,
        )
        assert set(dropped) == {"a", "b"}

    def test_retained_when_above_epsilon_in_any_segment(self):
        mixed = {0: {"control": 0.99, "a": 0.005, "b": 0.005},
                 1: {"control": 0.5, "a": 0.45, "b": 0.05}}
        history = [mixed, mixed]

        dropped = detect_dropped_treatments(
            history, treatments=["control", "a", "b"],
            epsilon=0.02, sustained_rounds=2,
        )
        assert dropped == []

    def test_single_starved_round_is_not_enough(self):
        starved = {0: {"control": 0.99, "a": 0.005, "b": 0.005}}
        healthy = {0: {"control": 0.4, "a": 0.3, "b": 0.3}}
        history = [healthy, starved]

        dropped = detect_dropped_treatments(
            history, treatments=["control", "a", "b"],
            epsilon=0.02, sustained_rounds=2,
        )
        assert dropped == []


# ---------------------------------------------------------------------------
# CellObservation computation (6.5) — 80% CIs per D6
# ---------------------------------------------------------------------------


class TestCellObservations:
    def _setup(self):
        """K=2 posterior with crafted revenue + constant channel draws.

        The level draws live in the K=2 contract shape — `p0/p1_samples`
        × `sev0/sev1_samples` with `p_samples`/`sev_samples` None — so
        the computation must work on what real K=2 fits produce. Both
        arms carry identical constant draws, making any sane realized-arm
        conditioning degenerate (CI collapses to a point): the contract
        pins conventions, not the estimator's internals.
        """
        posterior = make_k2_device_posterior()
        observed = posterior.observed
        assert observed is not None
        n_rows = sum(len(v.visitors) for v in observed.variants)
        rng = np.random.default_rng(5)
        revenues = rng.uniform(1.0, 9.0, size=n_rows)
        offset = 0
        for variant in observed.variants:
            m = len(variant.visitors)
            variant.visitors["revenue"] = revenues[offset:offset + m]
            offset += m
        s = posterior.rpv_cate_samples.shape[1]
        level = np.tile(revenues[:, None], (1, s))
        posterior = dataclasses.replace(
            posterior,
            p0_samples=np.ones((n_rows, s), dtype=np.float64),
            p1_samples=np.ones((n_rows, s), dtype=np.float64),
            sev0_samples=level,
            sev1_samples=level.copy(),
        )
        assert posterior.p_samples is None and posterior.sev_samples is None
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
        return posterior, cells, assignment, revenues

    def test_observations_match_cells_order_and_fields(self):
        posterior, cells, assignment, revenues = self._setup()
        obs = compute_cell_observations(posterior, cells, assignment)

        assert [o.id for o in obs] == [c.id for c in cells]
        for o in obs:
            assert isinstance(o, CellObservation)
            assert o.n_visitors > 0
            assert np.isfinite(o.observed_rpv)
            lo, hi = o.observed_rpv_ci
            assert lo <= hi
            assert isinstance(o.policy_summary, str) and o.policy_summary

    def test_observed_rpv_is_empirical_mean_of_members(self):
        posterior, cells, assignment, revenues = self._setup()
        obs = compute_cell_observations(posterior, cells, assignment)

        members = assignment == "explore"
        expected = float(revenues[members].mean())
        explore_obs = obs[1]
        assert explore_obs.observed_rpv == pytest.approx(expected)
        assert explore_obs.n_visitors == int(members.sum())

    def test_control_cell_self_lift_is_zero(self):
        posterior, cells, assignment, _ = self._setup()
        obs = compute_cell_observations(posterior, cells, assignment)

        control_obs = obs[0]
        assert control_obs.lift_vs_control == 0.0
        assert control_obs.lift_vs_control_ci == (0.0, 0.0)
        assert control_obs.lift_vs_other_cells == {}

    def test_lift_vs_other_cells_key_conventions(self):
        posterior, cells, assignment, revenues = self._setup()
        obs = compute_cell_observations(posterior, cells, assignment)

        explore_obs = obs[1]
        # No self-lift key, no control key (covered by lift_vs_control).
        assert "explore" not in explore_obs.lift_vs_other_cells
        assert "control" not in explore_obs.lift_vs_other_cells
        # Point estimate of lift vs control is the empirical difference.
        expected = float(
            revenues[assignment == "explore"].mean()
            - revenues[assignment == "control"].mean()
        )
        assert explore_obs.lift_vs_control == pytest.approx(expected)
