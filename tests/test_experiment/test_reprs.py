"""Repr contracts for the sequential summary surface (9a.3, D23).

Fast tier — instances come from the fake-fit loop seam (no MCMC).
Content-not-format: each test pins that the load-bearing fields are
present and that no raw posterior/array state leaks into the rendering;
exact layout is free to evolve. ``_repr_html_`` is what notebooks and
the executed-tutorial HTML build render; the text ``__repr__`` is what
terminals and doctest-style output show.
"""

from __future__ import annotations

import dataclasses

import pytest

import pytyche as pt
from pytyche.experiment import (
    FixedSchedule,
    SequentialExperiment,
    UncalibratedWarning,
    sequential_experiment,
)
from pytyche.experiment.recommendation import (
    GraduationCandidate,
    cold_start_plan,
)
from tests.test_experiment._loop_builders import (
    RecordingGenerator,
    fake_fit_round,
    k2_rounds,
)

K2_TREATMENTS = ["control", "treatment"]


@pytest.fixture(autouse=True)
def _stub_fit(monkeypatch):
    monkeypatch.setattr(SequentialExperiment, "_fit_round", fake_fit_round)


@pytest.fixture(scope="function")
def run():
    """A completed two-round sim-mode run (fake fit seam)."""
    exp = sequential_experiment(
        generator=RecordingGenerator(k2_rounds(2, sim=True)),
        schedule=FixedSchedule(per_round=12, n_rounds=2),
        treatments=K2_TREATMENTS,
        seed=0,
    )
    with pytest.warns(UncalibratedWarning):
        exp.run_to_completion()
    return exp


def _assert_no_state_dump(rendered: str) -> None:
    """A summary rendering never embeds raw posterior/array state."""
    assert "array(" not in rendered
    assert "posterior=" not in rendered


def _assert_html(rendered: str) -> None:
    assert isinstance(rendered, str)
    assert rendered.lstrip().startswith("<")
    assert rendered.rstrip().endswith(">")


class TestExperimentRepr:
    def test_text_repr_is_a_round_dashboard(self, run):
        first = run.history[0]
        text = repr(first)
        assert "round 0" in text
        assert first.analysis.metric in text
        for cell in first.cells_shipped:
            assert cell.id in text
        _assert_no_state_dump(text)

    def test_html_repr_carries_the_same_dashboard(self, run):
        first = run.history[0]
        html = first._repr_html_()
        _assert_html(html)
        assert "round 0" in html
        for cell in first.cells_shipped:
            assert cell.id in html
        _assert_no_state_dump(html)


class TestNextRoundPlanRepr:
    def test_text_repr_names_cells_weights_and_size(self, run):
        # history[0]'s plan sizes round 1, so n_visitors is populated.
        plan = run.history[0].next_recommendation
        assert plan is not None and plan.n_visitors is not None
        text = repr(plan)
        for cell in plan.cells:
            assert cell.id in text
            assert cell.policy.describe() in text
        assert f"{plan.n_visitors:,}" in text or str(plan.n_visitors) in text
        _assert_no_state_dump(text)

    def test_exhausted_plan_renders_without_a_size(self, run):
        # The final round's plan has no next round to size.
        plan = run.history[-1].next_recommendation
        assert plan is not None and plan.n_visitors is None
        assert "None" not in repr(plan)

    def test_cold_start_plan_renders(self):
        plan = cold_start_plan(K2_TREATMENTS, n_visitors=100)
        assert plan.tree is None
        text = repr(plan)
        assert "control" in text and "explore" in text
        html = plan._repr_html_()
        _assert_html(html)
        assert "explore" in html

    def test_html_repr(self, run):
        plan = run.history[-1].next_recommendation
        assert plan is not None
        html = plan._repr_html_()
        _assert_html(html)
        for cell in plan.cells:
            assert cell.id in html
        _assert_no_state_dump(html)


class TestCellObservationRepr:
    def test_text_repr_names_cell_size_and_value(self, run):
        obs = run.history[0].cell_observations[0]
        text = repr(obs)
        assert obs.id in text
        assert str(obs.n_visitors) in text or f"{obs.n_visitors:,}" in text
        _assert_no_state_dump(text)

    def test_html_repr(self, run):
        obs = run.history[0].cell_observations[0]
        html = obs._repr_html_()
        _assert_html(html)
        assert obs.id in html

    def test_equal_observations_render_equally(self, run):
        obs = run.history[0].cell_observations[0]
        twin = dataclasses.replace(obs)
        assert repr(obs) == repr(twin)
        assert obs._repr_html_() == twin._repr_html_()


class TestGraduationCandidateRepr:
    def test_text_repr_names_treatment_segment_and_streak(self, run):
        analysis = run.history[0].analysis
        candidate = GraduationCandidate(
            treatment=analysis.recommendation.treatment,
            segment=analysis.segments[0],
            sustained_rounds=2,
            latest_recommendation=analysis.recommendation,
        )
        text = repr(candidate)
        assert candidate.treatment in text
        # The compact rule description — never the nested dataclass repr
        # (owner review finding 2026-06-12).
        assert candidate.segment.rule.description in text
        assert "clauses=" not in text
        assert "2" in text
        _assert_no_state_dump(text)


class TestAnalysisResultRepr:
    def test_html_repr_structures_comparisons_and_segments(self, run):
        analysis = run.history[0].analysis
        html = analysis._repr_html_()
        _assert_html(html)
        for comparison in analysis.comparisons:
            assert comparison.treatment in html
        for seg in analysis.segments:
            assert seg.rule.description in html
        assert "clauses=" not in html
        assert analysis.recommendation.decision.name in html
        _assert_no_state_dump(html)


class TestSetupReportRepr:
    def test_repr_carries_the_printed_summary_content(self, capsys):
        report = pt.check_setup()
        printed = capsys.readouterr().out
        assert printed.strip() == repr(report).strip()

    def test_html_repr(self, capsys):
        report = pt.check_setup()
        capsys.readouterr()
        html = report._repr_html_()
        _assert_html(html)
        assert report.pytyche_version in html


class TestDeterminism:
    def test_reprs_are_stable_across_calls(self, run):
        first = run.history[0]
        assert repr(first) == repr(first)
        assert first._repr_html_() == first._repr_html_()
        plan = run.history[-1].next_recommendation
        assert plan is not None
        assert repr(plan) == repr(plan)
