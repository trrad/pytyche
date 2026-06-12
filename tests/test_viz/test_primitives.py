"""Contract tests for the ``pt.viz`` primitives (section 8).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-visualization/spec.md
    "pt.viz namespace exposes five canonical primitives"
    "Viz dependencies are declared" (pyproject scenarios — checked by
    inspection, not here)

Stand-in dataclasses play the L1 ``Cell`` / ``Experiment`` roles: those
concrete types ship with sequential-experiment-api, and the primitives
consume duck-typed shapes — ``.id``/``.weight`` on cells,
``.cells_shipped``/``.next_recommendation.tree`` on history rounds.

Render assertions are structural (axes returned, artists present), not
pixel-level: the contract is "renders without error and puts the right
KIND of artists on the axes".

Correct initial red state: ImportError on ``pytyche.viz``.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from matplotlib.patches import Rectangle

import pytyche.viz as viz
from pytyche.calibrate.artifact import Calibration
from pytyche.calibrate.layered import (
    CoverageCorrection,
    LayeredCalibrationCorrection,
)
from tests.test_analysis._builders import make_k2_device_posterior


@dataclasses.dataclass
class FakeCell:
    """The L1 ``Cell`` duck shape the cells primitives consume."""

    id: str
    weight: float


@dataclasses.dataclass
class FakePlan:
    """The L1 ``NextRoundPlan`` duck shape the GIF reads ``tree`` from."""

    tree: Any = None


@dataclasses.dataclass
class FakeRound:
    """The L1 per-round ``Experiment`` duck shape the GIF consumes."""

    cells_shipped: list[FakeCell]
    next_recommendation: Any = None


def make_cells() -> list[FakeCell]:
    return [
        FakeCell("control", 0.2),
        FakeCell("explore", 0.2),
        FakeCell("optimized", 0.6),
    ]


def make_calibration() -> Calibration:
    """Minimal r_of_p_only artifact (pattern from test_apply_calibration)."""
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


@pytest.fixture(scope="module")
def tree_result():
    return make_k2_device_posterior().fit_policy_tree(
        max_depth=2, n_bootstrap=5
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Static primitives
# ---------------------------------------------------------------------------


class TestPlotCells:
    def test_returns_axes_with_patches(self):
        ax = viz.plot_cells(make_cells())
        assert isinstance(ax, Axes)
        assert len(ax.patches) == 3

    def test_explicit_ax_is_used_directly(self):
        _, existing_ax = plt.subplots()
        n_figures = len(plt.get_fignums())
        returned = viz.plot_cells(make_cells(), ax=existing_ax)
        assert returned is existing_ax
        assert len(plt.get_fignums()) == n_figures
        assert len(existing_ax.patches) == 3

    def test_accepts_the_shipped_cell_type(self):
        # Bridge to the real L1 type — the duck stubs alone let a field
        # rename slip through (the shipped Cell carries `id`, and the
        # executed tutorial caught plot_cells still reading `name`).
        from pytyche.experiment import BaselinePolicy, Cell

        ax = viz.plot_cells(
            [Cell(id="control", policy=BaselinePolicy(), weight=1.0)]
        )
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
        assert labels == ["control"]


class TestPlotPolicyTree:
    def test_renders_tree_node_annotations(self, tree_result):
        ax = viz.plot_policy_tree(tree_result)
        assert isinstance(ax, Axes)
        assert len(ax.texts) >= tree_result.tree.tree_.node_count

    def test_node_labels_use_feature_and_variant_names(self, tree_result):
        """Splits show extraction-adapter feature names; leaves show
        variant names — not x[i] / class indices."""
        ax = viz.plot_policy_tree(tree_result)
        rendered = " ".join(t.get_text() for t in ax.texts)
        assert "device" in rendered
        assert "treatment" in rendered

    def test_leaves_render_policy_not_classifier_internals(self, tree_result):
        """Leaves carry the Thompson allocation, segment share, and
        stability; sklearn's classifier annotations never appear (owner
        viz-polish ruling, 2026-06-12). The negative pins target
        sklearn's exact emission format — bare words like "value" are
        legitimate feature-name content."""
        ax = viz.plot_policy_tree(tree_result)
        rendered = " ".join(t.get_text() for t in ax.texts)
        assert "%" in rendered
        assert "of visitors" in rendered
        assert "stability" in rendered
        assert "value = [" not in rendered
        assert "samples = " not in rendered
        assert "class = " not in rendered

    def test_leaves_fill_as_stacked_allocation_bars(self, tree_result):
        """Each leaf box is tiled by one band per positive-weight arm,
        widths proportional to the Thompson shares (owner viz ruling,
        2026-06-12: the leaf IS the bar graph). Bands land on
        ``ax.patches`` in leaf-node order, leader first — the same
        order the leaf text lists arms."""
        ax = viz.plot_policy_tree(tree_result)
        bands = [p for p in ax.patches if isinstance(p, Rectangle)]
        idx = 0
        for leaf_id in sorted(tree_result.allocation_map):
            weights = sorted(
                (
                    w
                    for w in tree_result.allocation_map[leaf_id].values()
                    if w > 0
                ),
                reverse=True,
            )
            leaf_bands = bands[idx : idx + len(weights)]
            idx += len(weights)
            total = sum(b.get_width() for b in leaf_bands)
            shares = [b.get_width() / total for b in leaf_bands]
            assert shares == pytest.approx(
                [w / sum(weights) for w in weights]
            )
        assert idx == len(bands)

    def test_legend_maps_every_arm(self, tree_result):
        ax = viz.plot_policy_tree(tree_result)
        legend = ax.get_legend()
        assert legend is not None
        observed = tree_result.observed
        labels = [t.get_text() for t in legend.get_texts()]
        assert labels == [observed.control_name, *observed.treatment_names]


class TestPlotSegmentIntervals:
    def test_renders_errorbar_artists(self, tree_result):
        ax = viz.plot_segment_intervals(tree_result.segments)
        assert isinstance(ax, Axes)
        assert any(
            isinstance(c, ErrorbarContainer) for c in ax.containers
        )

    def test_one_tick_per_segment(self, tree_result):
        ax = viz.plot_segment_intervals(tree_result.segments)
        assert len(ax.get_yticks()) == len(tree_result.segments)


class TestPlotCalibration:
    def test_calibrated_plus_reference_renders_two_lines(self):
        raw = make_k2_device_posterior()
        calibrated = raw.apply_calibration(make_calibration())
        ax = viz.plot_calibration(calibrated, reference=raw)
        assert isinstance(ax, Axes)
        assert len(ax.lines) == 2

    def test_no_reference_renders_one_line(self):
        calibrated = make_k2_device_posterior().apply_calibration(
            make_calibration()
        )
        ax = viz.plot_calibration(calibrated)
        assert len(ax.lines) == 1

    def test_uncalibrated_posterior_raises(self):
        with pytest.raises(ValueError, match="apply_calibration"):
            viz.plot_calibration(make_k2_device_posterior())


class TestAxHandling:
    def test_ax_none_creates_new_figure(self, tree_result):
        calibrated = make_k2_device_posterior().apply_calibration(
            make_calibration()
        )
        calls = [
            lambda: viz.plot_cells(make_cells()),
            lambda: viz.plot_policy_tree(tree_result),
            lambda: viz.plot_segment_intervals(tree_result.segments),
            lambda: viz.plot_calibration(calibrated),
        ]
        for call in calls:
            n_figures = len(plt.get_fignums())
            ax = call()
            assert len(plt.get_fignums()) == n_figures + 1
            assert any(
                ax.figure is plt.figure(num) for num in plt.get_fignums()
            )


# ---------------------------------------------------------------------------
# GIF
# ---------------------------------------------------------------------------


class TestEvolutionGif:
    def test_writes_valid_gif(self, tree_result, tmp_path):
        history = [
            FakeRound(cells_shipped=make_cells()),
            FakeRound(
                cells_shipped=make_cells(),
                next_recommendation=FakePlan(tree=tree_result),
            ),
        ]
        out = viz.experiment_evolution_gif(
            history, tmp_path / "evolution.gif", fps=2
        )
        assert isinstance(out, Path)
        assert out.exists()
        assert out.read_bytes()[:4] == b"GIF8"

    def test_empty_history_raises(self, tmp_path):
        with pytest.raises(ValueError, match="history"):
            viz.experiment_evolution_gif([], tmp_path / "empty.gif")


# ---------------------------------------------------------------------------
# Namespace + lazy import
# ---------------------------------------------------------------------------


class TestNamespace:
    def test_five_primitives_importable(self):
        from pytyche.viz import (
            experiment_evolution_gif,
            plot_calibration,
            plot_cells,
            plot_policy_tree,
            plot_segment_intervals,
        )

        for fn in (
            experiment_evolution_gif,
            plot_calibration,
            plot_cells,
            plot_policy_tree,
            plot_segment_intervals,
        ):
            assert callable(fn)

    def test_viz_reachable_from_top_level(self):
        import pytyche

        assert pytyche.viz is viz

    def test_bare_import_pytyche_does_not_pull_matplotlib(self):
        """Spec invariant, checked in a fresh interpreter: matplotlib is
        deferred until a pt.viz primitive is touched."""
        code = (
            "import sys; import pytyche; import pytyche.viz; "
            "assert 'matplotlib' not in sys.modules, 'matplotlib leaked'; "
            "pytyche.viz.plot_cells; "
            "assert 'matplotlib' in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
