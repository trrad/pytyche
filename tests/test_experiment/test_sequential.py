"""Contract tests for ``SequentialExperiment`` — state-machine semantics (§7).

Fast tier: every test replaces the ``_fit_round`` seam
(``(self, cumulative, round_idx) -> AnalysisResult``) with the
builder-backed :func:`tests.test_experiment._loop_builders.fake_fit_round`,
which constructs its posterior FROM the loop's actual cumulative data — the
loop's concatenation, alignment, and row-count invariants run for real;
only the MCMC is skipped. Real-fit coverage (calibration on-path, NoCuda
warning through the loop, num_trees_tau adaptation) lives in
``test_sequential_e2e.py`` at statistical tier.

Pins the `sequential-experiment-loop` and `experiment-recommendation`
delta scenarios for: constructor/iteration semantics, history append-only
accessors, advance overrides, capability methods, series summary and
confidence, the uncalibrated warn-once, the reserved cell column
requirement, and the 7.8 top-level re-exports.
"""

from __future__ import annotations

import inspect
import warnings

import pytest

import pytyche as pt
from pytyche.analysis import PolicyTreeResult, TruthComparison
from pytyche.calibrate import Calibration
from pytyche.calibrate.layered import (
    CoverageCorrection,
    LayeredCalibrationCorrection,
)
from pytyche.contracts import AnalysisResult, ObservedExperimentData
from pytyche.experiment import (
    BaselinePolicy,
    Cell,
    FixedSchedule,
    GeometricSchedule,
    SequentialExperiment,
    UncalibratedWarning,
    UniformPolicy,
    sequential_experiment,
)
from pytyche.experiment.experiment import Experiment
from pytyche.experiment.recommendation import NextRoundPlan
from tests.test_experiment._loop_builders import (
    K2_NAMES,
    K3_NAMES,
    RecordingGenerator,
    fake_fit_round,
    k2_rounds,
    make_round_data,
)

K2_TREATMENTS = list(K2_NAMES)
K3_TREATMENTS = list(K3_NAMES)


@pytest.fixture(autouse=True)
def _stub_fit(monkeypatch):
    """Replace the fit seam for every test in this module."""
    monkeypatch.setattr(SequentialExperiment, "_fit_round", fake_fit_round)


def _make_exp(generator, *, n_rounds=3, per_round=12, **overrides):
    kwargs = {
        "generator": generator,
        "schedule": FixedSchedule(per_round=per_round, n_rounds=n_rounds),
        "treatments": K2_TREATMENTS,
        "seed": 0,
    }
    kwargs.update(overrides)
    return sequential_experiment(**kwargs)


def _k2_exp(n_rounds=3, *, sim=False, round_sizes=None, **overrides):
    gen = RecordingGenerator(
        k2_rounds(n_rounds, sim=sim, round_sizes=round_sizes)
    )
    return _make_exp(gen, n_rounds=n_rounds, **overrides), gen


# ---------------------------------------------------------------------------
# Constructor + function form
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_function_form_returns_instance_iter_identity_empty_history(self):
        exp, _ = _k2_exp()
        assert isinstance(exp, SequentialExperiment)
        assert iter(exp) is exp
        assert exp.history == []

    def test_function_form_is_the_pm_entry_point(self):
        assert pt.sequential_experiment is sequential_experiment
        exp = SequentialExperiment(
            generator=RecordingGenerator(k2_rounds(1)),
            schedule=FixedSchedule(per_round=12, n_rounds=1),
            treatments=K2_TREATMENTS,
        )
        assert isinstance(exp, SequentialExperiment)

    def test_constructor_signature_locked(self):
        for callee in (SequentialExperiment, sequential_experiment):
            params = inspect.signature(callee).parameters
            names = [n for n in params if n != "self"]
            assert names == [
                "generator",
                "schedule",
                "treatments",
                "cells",
                "min_control_weight",
                "min_explore_weight",
                "max_segment_depth",
                "min_segment_share",
                "calibration",
                "graduation_rule",
                "seed",
                "progress",
            ]
            for name in names:
                assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert params["cells"].default is None
            assert params["min_control_weight"].default == 0.05
            assert params["min_explore_weight"].default == 0.05
            assert params["max_segment_depth"].default == 3
            assert params["min_segment_share"].default == 0.10
            assert params["calibration"].default is None
            assert params["graduation_rule"].default is None
            assert params["seed"].default == 0
            assert params["progress"].default is False

    def test_floor_sum_validated_at_construction(self):
        with pytest.raises(ValueError):
            _k2_exp(min_control_weight=0.6, min_explore_weight=0.4)

    def test_constructor_cells_weights_validated_at_construction(self):
        bad = [
            Cell(id="control", policy=BaselinePolicy(), weight=0.4),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K2_TREATMENTS),
                weight=0.4,
            ),
        ]
        with pytest.raises(ValueError):
            _k2_exp(cells=bad)

    def test_reserved_past_sentinel_rejected_as_cell_id(self):
        exp, _ = _k2_exp()
        sentinel_cells = [
            Cell(id="__past__", policy=BaselinePolicy(), weight=0.5),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K2_TREATMENTS),
                weight=0.5,
            ),
        ]
        with pytest.raises(ValueError, match="__past__"):
            exp.advance(cells=sentinel_cells)
        assert exp.history == []

    def test_constructor_cells_override_round_zero(self):
        cells = [
            Cell(id="control", policy=BaselinePolicy(), weight=0.3),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K2_TREATMENTS),
                weight=0.7,
            ),
        ]
        exp, gen = _k2_exp(cells=cells)
        r = next(exp)
        assert r.cells_shipped == cells
        assert gen.calls[0][1].cells == cells


# ---------------------------------------------------------------------------
# Iteration semantics
# ---------------------------------------------------------------------------


class TestIteration:
    def test_next_advances_one_round(self):
        exp, _ = _k2_exp()
        r = next(exp)
        assert isinstance(r, Experiment)
        assert exp.history == [r]
        assert exp.current_round_idx == 1
        assert r.round_idx == 0

    def test_stops_when_schedule_exhausted(self):
        exp, _ = _k2_exp(n_rounds=3)
        for _ in range(3):
            next(exp)
        with pytest.raises(StopIteration):
            next(exp)
        assert len(exp.history) == 3

    def test_open_ended_schedule_keeps_advancing(self):
        gen = RecordingGenerator(k2_rounds(4))
        exp = _make_exp(
            gen, schedule=GeometricSchedule(initial=12, growth=2.0)
        )
        for _ in range(4):
            next(exp)
        assert len(exp.history) == 4

    def test_custom_schedule_protocol_honored(self):
        class CountingSchedule:
            n_rounds = None

            def next_round_size(self, rounds_completed: int) -> int | None:
                return 10 + rounds_completed

        gen = RecordingGenerator(k2_rounds(2))
        exp = _make_exp(gen, schedule=CountingSchedule())
        next(exp)
        assert gen.calls[0][1].n_visitors == 10
        next(exp)
        plan = exp.history[0].next_recommendation
        assert plan is not None
        assert plan.n_visitors == 11


# ---------------------------------------------------------------------------
# The Experiment snapshot
# ---------------------------------------------------------------------------


class TestExperimentSnapshot:
    def test_experiment_carries_documented_fields(self):
        exp, _ = _k2_exp()
        r = next(exp)

        assert r.round_idx == 0
        assert isinstance(r.observed, ObservedExperimentData)
        assert isinstance(r.analysis, AnalysisResult)
        assert r.analysis.posterior is r.posterior
        assert r.observed is r.posterior.observed
        with pytest.raises(AttributeError):
            r.observed = None  # type: ignore[misc] — property without a setter
        assert sum(c.weight for c in r.cells_shipped) == pytest.approx(1.0)
        assert [o.id for o in r.cell_observations] == [
            c.id for c in r.cells_shipped
        ]
        assert isinstance(r.next_recommendation, NextRoundPlan)
        assert r.truth_comparison is None  # real-data rounds
        assert r.summary_one_line()

    def test_posterior_is_fit_on_cumulative_rows(self):
        exp, _ = _k2_exp(2, round_sizes=[4, 6])
        r0 = next(exp)
        r1 = next(exp)

        def n_rows(obs):
            return sum(len(v.visitors) for v in obs.variants)

        assert n_rows(r0.posterior.observed) == 4 * 2
        assert n_rows(r1.posterior.observed) == (4 + 6) * 2

    def test_cell_observations_reflect_current_round_members_only(self):
        # Round revenues are position-coded (round 1 values are 100+),
        # so a cumulative mask that leaked round-0 rows into round-1
        # cells would drag the empirical means below 100.
        exp, _ = _k2_exp()
        next(exp)
        r1 = next(exp)
        for obs in r1.cell_observations:
            assert obs.observed_rpv >= 100.0
        n_round1_rows = 6 * 2
        assert (
            sum(o.n_visitors for o in r1.cell_observations) == n_round1_rows
        )

    def test_min_segment_share_and_depth_thread_to_engine_tree(self):
        exp, _ = _k2_exp(min_segment_share=0.15, max_segment_depth=2)
        r = next(exp)
        plan = r.next_recommendation
        assert plan is not None
        assert isinstance(plan.tree, PolicyTreeResult)
        assert all(
            seg.population_share >= 0.15 for seg in plan.tree.segments
        )
        direct = r.posterior.fit_policy_tree(
            max_depth=2, min_segment_share=0.15, bootstrap_seed=0
        )
        assert plan.tree.allocation_map == direct.allocation_map


# ---------------------------------------------------------------------------
# Generator contract
# ---------------------------------------------------------------------------


class TestGeneratorContract:
    def test_invoked_with_round_idx_and_prior_plan(self):
        exp, gen = _k2_exp()
        next(exp)
        assert len(gen.calls) == 1
        round_idx, plan = gen.calls[0]
        assert round_idx == 0
        assert isinstance(plan, NextRoundPlan)
        assert [c.id for c in plan.cells] == ["control", "explore"]
        assert [c.weight for c in plan.cells] == [0.5, 0.5]

        next(exp)
        round_idx, plan = gen.calls[1]
        assert round_idx == 1
        assert plan is exp.history[0].next_recommendation

    def test_missing_cell_column_raises_with_no_partial_round(self):
        data = make_round_data(0, n_per_variant=6, include_cell_column=False)
        exp = _make_exp(RecordingGenerator([(data, None)]))
        with pytest.raises(ValueError, match="cell"):
            next(exp)
        assert exp.history == []
        assert exp.current_round_idx == 0

    def test_unknown_cell_ids_raise_with_no_partial_round(self):
        # Round 0's cold-start plan ships control/explore; a typo'd label
        # must be loud, not silently excluded from the scoreboard.
        data = make_round_data(
            0, n_per_variant=6, cell_pattern=("control", "explorr")
        )
        exp = _make_exp(RecordingGenerator([(data, None)]))
        with pytest.raises(ValueError, match="explorr"):
            next(exp)
        assert exp.history == []

    def test_out_of_universe_variant_raises(self):
        data = make_round_data(
            0,
            n_per_variant=6,
            variant_names=("control", "treatment", "rogue_arm"),
        )
        exp = _make_exp(RecordingGenerator([(data, None)]))
        with pytest.raises(ValueError, match="rogue_arm"):
            next(exp)
        assert exp.history == []

    def test_inconsistent_round_identity_raises(self):
        rounds = k2_rounds(2)
        other = make_round_data(
            1,
            n_per_variant=6,
            cell_pattern=("control", "explore", "optimized"),
            experiment_id="some-other-experiment",
        )
        exp = _make_exp(RecordingGenerator([rounds[0], (other, None)]))
        next(exp)
        with pytest.raises(ValueError):
            next(exp)


# ---------------------------------------------------------------------------
# History + state accessors
# ---------------------------------------------------------------------------


class TestAccessors:
    def test_history_append_only(self):
        exp, _ = _k2_exp()
        next(exp)
        first = exp.history[0]
        next(exp)
        assert exp.history[0] is first
        assert len(exp.history) == 2

    def test_history_accessor_is_defensive(self):
        exp, _ = _k2_exp()
        next(exp)
        snapshot = exp.history
        snapshot.append("sentinel")  # type: ignore[arg-type] — mutating the returned list must not affect the loop
        assert len(exp.history) == 1

    def test_accessors_consistent(self):
        exp, _ = _k2_exp()
        assert exp.latest is None
        assert exp.next_recommendation is None
        assert exp.current_round_idx == 0

        for _ in range(3):
            next(exp)
        latest = exp.latest
        assert latest is not None
        assert latest is exp.history[-1]
        assert exp.current_round_idx == len(exp.history) == 3
        assert exp.next_recommendation is latest.next_recommendation


# ---------------------------------------------------------------------------
# advance() and overrides
# ---------------------------------------------------------------------------


class TestAdvance:
    def test_advance_equivalent_to_next(self):
        rounds = k2_rounds(1)
        exp_a = _make_exp(RecordingGenerator(rounds))
        exp_b = _make_exp(RecordingGenerator(rounds))

        r_a = exp_a.advance()
        r_b = next(exp_b)
        assert r_a.round_idx == r_b.round_idx
        assert r_a.summary_one_line() == r_b.summary_one_line()
        assert [c.id for c in r_a.cells_shipped] == [
            c.id for c in r_b.cells_shipped
        ]
        plan_a, plan_b = r_a.next_recommendation, r_b.next_recommendation
        assert plan_a is not None and plan_b is not None
        assert plan_a.prose_summary == plan_b.prose_summary

    def test_advance_cells_override_applies_then_reverts(self):
        rounds = [
            k2_rounds(1)[0],
            (make_round_data(1, n_per_variant=6), None),
            (
                make_round_data(
                    2,
                    n_per_variant=6,
                    cell_pattern=("control", "explore", "optimized"),
                ),
                None,
            ),
        ]
        exp = _make_exp(RecordingGenerator(rounds))
        next(exp)

        override = [
            Cell(id="control", policy=BaselinePolicy(), weight=0.4),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K2_TREATMENTS),
                weight=0.6,
            ),
        ]
        r1 = exp.advance(cells=override)
        assert r1.cells_shipped == override

        r2 = exp.advance()
        engine_plan = exp.history[1].next_recommendation
        assert engine_plan is not None
        assert r2.cells_shipped == engine_plan.cells

    def test_override_weight_sum_validated(self):
        exp, _ = _k2_exp()
        next(exp)
        bad = [
            Cell(id="control", policy=BaselinePolicy(), weight=0.4),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K2_TREATMENTS),
                weight=0.4,
            ),
        ]
        with pytest.raises(ValueError, match="0.8"):
            exp.advance(cells=bad)
        assert len(exp.history) == 1

    def test_override_not_subject_to_engine_floors(self):
        rounds = [k2_rounds(1)[0], (make_round_data(1, n_per_variant=6), None)]
        exp = _make_exp(
            RecordingGenerator(rounds),
            min_control_weight=0.05,
            min_explore_weight=0.05,
        )
        next(exp)
        below_floor = [
            Cell(id="control", policy=BaselinePolicy(), weight=0.01),
            Cell(
                id="explore",
                policy=UniformPolicy(over=K2_TREATMENTS),
                weight=0.99,
            ),
        ]
        r1 = exp.advance(cells=below_floor)
        assert r1.cells_shipped == below_floor


# ---------------------------------------------------------------------------
# run_to_completion
# ---------------------------------------------------------------------------


class _AlwaysRule:
    def is_candidate(self, treatment, segment, history) -> bool:
        return True


class TestRunToCompletion:
    def test_completes_bounded_schedule_and_returns_self(self):
        exp, _ = _k2_exp(n_rounds=3)
        result = exp.run_to_completion()
        assert result is exp
        assert len(exp.history) == 3

    def test_open_ended_schedule_raises(self):
        gen = RecordingGenerator(k2_rounds(1))
        exp = _make_exp(
            gen, schedule=GeometricSchedule(initial=12, growth=2.0)
        )
        with pytest.raises(ValueError, match="n_rounds"):
            exp.run_to_completion()

    def test_stops_early_on_graduation_candidate(self):
        # The always-firing rule reaches the default sustained-rounds
        # threshold (2) at round 2; the run stops there, short of the
        # 5-round schedule.
        exp, _ = _k2_exp(n_rounds=5, graduation_rule=_AlwaysRule())
        exp.run_to_completion()
        assert len(exp.history) == 2
        assert exp.has_graduation_candidate()


# ---------------------------------------------------------------------------
# Capability methods
# ---------------------------------------------------------------------------


class TestCapabilities:
    def test_graduation_candidates_filter_by_sustained_rounds(self):
        exp, _ = _k2_exp(graduation_rule=_AlwaysRule())
        next(exp)
        next(exp)
        at_two = exp.graduation_candidates(sustained_rounds=2)
        assert at_two
        assert all(c.sustained_rounds >= 2 for c in at_two)
        assert exp.graduation_candidates(sustained_rounds=3) == []
        assert exp.has_graduation_candidate() is True

    def test_default_rule_quiet_on_sign_flipping_draws(self):
        exp, _ = _k2_exp()
        next(exp)
        next(exp)
        assert exp.graduation_candidates() == []
        assert exp.has_graduation_candidate() is False

    def test_has_credible_segments_threshold_semantics(self):
        exp, _ = _k2_exp()
        next(exp)
        latest = exp.latest
        assert latest is not None
        scores = [seg.stability_score for seg in latest.analysis.segments]
        assert scores
        top = max(scores)
        assert exp.has_credible_segments(stability_threshold=0.0) is True
        assert exp.has_credible_segments(
            stability_threshold=top + 0.01
        ) is False
        assert exp.has_credible_segments(stability_threshold=0.80) == any(
            s >= 0.80 for s in scores
        )

    def test_dropped_treatments_from_engine_drops(self):
        # K=3 with the Thompson draw concentrated on treatment_1:
        # treatment_2 starves below the clip floor after renormalization
        # and drops once sustained; control is never droppable.
        rounds = []
        for r in range(2):
            pattern = (
                ("control", "explore")
                if r == 0
                else ("control", "explore", "optimized")
            )
            rounds.append(
                (
                    make_round_data(
                        r,
                        n_per_variant=6,
                        variant_names=K3_NAMES,
                        cell_pattern=pattern,
                    ),
                    None,
                )
            )
        exp = _make_exp(
            RecordingGenerator(rounds), treatments=K3_TREATMENTS
        )
        next(exp)
        assert exp.dropped_treatments() == []
        next(exp)
        assert exp.dropped_treatments() == ["treatment_2"]
        plan = exp.next_recommendation
        assert plan is not None
        assert "treatment_2" not in plan.treatments

    def test_capability_methods_do_not_mutate_state(self):
        exp, _ = _k2_exp()
        next(exp)
        next(exp)
        before = (
            list(exp.history),
            exp.current_round_idx,
            exp.latest,
            exp.next_recommendation,
        )
        exp.has_graduation_candidate()
        exp.has_credible_segments()
        exp.dropped_treatments()
        exp.graduation_candidates()
        after = (
            list(exp.history),
            exp.current_round_idx,
            exp.latest,
            exp.next_recommendation,
        )
        assert before == after


# ---------------------------------------------------------------------------
# Series-level summary + confidence
# ---------------------------------------------------------------------------


class TestSummaryAndConfidence:
    def test_summary_nonempty_multiparagraph(self):
        exp, _ = _k2_exp()
        next(exp)
        assert isinstance(exp.summary, str)
        assert exp.summary.strip()
        assert "\n" in exp.summary

    def test_confidence_follows_documented_rule(self):
        exp, _ = _k2_exp(graduation_rule=_AlwaysRule())
        next(exp)
        next(exp)
        credible = exp.has_credible_segments(0.80)
        graduating = exp.has_graduation_candidate()
        if credible and graduating:
            expected = "high"
        elif credible:
            expected = "medium"
        else:
            expected = "low"
        assert exp.confidence == expected

    def test_low_confidence_without_credible_segments(self):
        exp, _ = _k2_exp()
        if not exp.has_credible_segments(0.80):
            assert exp.confidence == "low"

    def test_summary_deterministic_given_state(self):
        rounds = k2_rounds(2)
        exp_a = _make_exp(RecordingGenerator(rounds), n_rounds=2)
        exp_b = _make_exp(RecordingGenerator(rounds), n_rounds=2)
        exp_a.run_to_completion()
        exp_b.run_to_completion()
        assert exp_a.summary == exp_b.summary


# ---------------------------------------------------------------------------
# Calibration choice (loop-level; artifact application is e2e-tier)
# ---------------------------------------------------------------------------


def _tiny_artifact() -> Calibration:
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
        metric="revenue_per_visitor",
        n_treatments=2,
        pooling="joint",
    )


class TestUncalibratedWarning:
    def _advance_capturing(self, exp):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            next(exp)
        return [
            w for w in caught if issubclass(w.category, UncalibratedWarning)
        ]

    def test_warns_once_per_instance_when_none(self):
        assert issubclass(UncalibratedWarning, UserWarning)
        exp, _ = _k2_exp()
        assert len(self._advance_capturing(exp)) == 1
        assert len(self._advance_capturing(exp)) == 0

        fresh, _ = _k2_exp()
        assert len(self._advance_capturing(fresh)) == 1

    def test_artifact_choice_does_not_warn(self):
        # The warn decision is loop-level configuration; with the fit
        # seam stubbed, a supplied artifact must still suppress it.
        exp, _ = _k2_exp(calibration=_tiny_artifact())
        assert self._advance_capturing(exp) == []


# ---------------------------------------------------------------------------
# Truth comparison (fast alignment pin; sim-mode values are e2e-tier)
# ---------------------------------------------------------------------------


class TestTruthComparison:
    def test_real_data_mode_is_none(self):
        exp, _ = _k2_exp(sim=False)
        r = next(exp)
        assert r.truth_comparison is None

    def test_sim_mode_cumulative_truth_alignment(self):
        # Rounds of unequal size with position-coded revenues: the truth
        # arrays follow the same revenue->CATE pattern the fake posterior
        # uses, so a correctly re-aligned cumulative truth gives
        # cate_rmse == 0 exactly; any mis-ordering pairs different
        # revenues and the RMSE goes strictly positive.
        exp, _ = _k2_exp(2, sim=True, round_sizes=[4, 6])
        next(exp)
        r1 = next(exp)
        assert isinstance(r1.truth_comparison, TruthComparison)
        assert r1.truth_comparison.cate_rmse == pytest.approx(0.0, abs=1e-12)
        assert 0.0 <= r1.truth_comparison.policy_accuracy <= 1.0
        assert r1.truth_comparison.oracle_gap_rpv >= -1e-9


# ---------------------------------------------------------------------------
# Top-level re-exports (task 7.8)
# ---------------------------------------------------------------------------


class TestReExports:
    def test_top_level_surface(self):
        import pytyche.analysis
        import pytyche.calibrate
        from pytyche.experiment import (
            experiment as experiment_mod,
        )
        from pytyche.experiment import (
            recommendation as recommendation_mod,
        )
        from pytyche.experiment import (
            sequential as sequential_mod,
        )

        pins = {
            "SequentialExperiment": sequential_mod.SequentialExperiment,
            "sequential_experiment": sequential_mod.sequential_experiment,
            "Experiment": experiment_mod.Experiment,
            "CellObservation": experiment_mod.CellObservation,
            "NextRoundPlan": recommendation_mod.NextRoundPlan,
            "GraduationCandidate": recommendation_mod.GraduationCandidate,
            "GraduationRule": recommendation_mod.GraduationRule,
            "ExpectedLossRule": recommendation_mod.ExpectedLossRule,
            "TruthComparison": pytyche.analysis.TruthComparison,
            "Calibration": pytyche.calibrate.Calibration,
        }
        for name, target in pins.items():
            assert getattr(pt, name) is target, name
            assert name in pt.__all__, name
