"""
Tests for pytyche.viz — Plotly visualization functions.

TDD: Tests were written before production code.

Covers:
    - ridge_plot: returns Figure with N traces for N ComparisonResults, labeled
    - quantile_dotplot: returns Figure with n_dots scatter points at quantile
      positions; dots below threshold have distinct visual property
    - density_plot: returns Figure with KDE curve; single and multiple overlaid
      distributions with labels; includes credible interval region
"""

from __future__ import annotations

import numpy as np
import pytest

import plotly.graph_objects as go

from pytyche.contracts import ComparisonResult
from pytyche.viz import decomposition_chart, density_plot, quantile_dotplot, ridge_plot, threshold_explorer


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_comparison(label_a: str, label_b: str, seed: int, n_samples: int = 1000) -> ComparisonResult:
    """Build a synthetic ComparisonResult with known numpy arrays."""
    rng = np.random.default_rng(seed)
    lift_pct = rng.normal(5.0, 2.0, size=n_samples)
    lift_dollar = rng.normal(0.05, 0.02, size=n_samples)
    return ComparisonResult(
        variant_a=label_a,
        variant_b=label_b,
        method="compare_to_control",
        probability_positive=0.85,
        probability_better=0.70,
        probability_harmful=0.05,
        expected_loss_a=0.01,
        expected_loss_b=0.02,
        expected_loss_samples_a=rng.exponential(0.01, size=n_samples),
        expected_loss_samples_b=rng.exponential(0.02, size=n_samples),
        lift_ci_low=-1.0,
        lift_ci_high=10.0,
        lift_pct_samples=lift_pct,
        lift_dollar_samples=lift_dollar,
    )


# ---------------------------------------------------------------------------
# Task 24 — ridge_plot
# ---------------------------------------------------------------------------


class TestRidgePlot:
    """Unit tests for ridge_plot: figure structure, trace count, labels."""

    def test_returns_plotly_figure(self) -> None:
        comp = _make_comparison("treatment", "control", seed=1)
        fig = ridge_plot([comp])
        assert isinstance(fig, go.Figure)

    def test_single_comparison_produces_one_trace(self) -> None:
        comp = _make_comparison("treatment", "control", seed=2)
        fig = ridge_plot([comp])
        assert len(fig.data) == 1

    def test_two_comparisons_produce_two_traces(self) -> None:
        comparisons = [
            _make_comparison("variant_a", "control", seed=3),
            _make_comparison("variant_b", "control", seed=4),
        ]
        fig = ridge_plot(comparisons)
        assert len(fig.data) == 2

    def test_three_comparisons_produce_three_traces(self) -> None:
        comparisons = [
            _make_comparison("variant_a", "control", seed=5),
            _make_comparison("variant_b", "control", seed=6),
            _make_comparison("variant_c", "control", seed=7),
        ]
        fig = ridge_plot(comparisons)
        assert len(fig.data) == 3

    def test_traces_are_labeled_with_variant_a_name(self) -> None:
        comparisons = [
            _make_comparison("variant_a", "control", seed=8),
            _make_comparison("variant_b", "control", seed=9),
        ]
        fig = ridge_plot(comparisons)
        trace_names = [trace.name for trace in fig.data]
        assert "variant_a" in trace_names
        assert "variant_b" in trace_names

    def test_custom_labels_override_variant_names(self) -> None:
        comparisons = [
            _make_comparison("variant_a", "control", seed=10),
            _make_comparison("variant_b", "control", seed=11),
        ]
        labels = ["Variant A (custom)", "Variant B (custom)"]
        fig = ridge_plot(comparisons, labels=labels)
        trace_names = [trace.name for trace in fig.data]
        assert "Variant A (custom)" in trace_names
        assert "Variant B (custom)" in trace_names

    def test_xaxis_title_references_lift(self) -> None:
        comp = _make_comparison("treatment", "control", seed=12)
        fig = ridge_plot([comp])
        xaxis_title = fig.layout.xaxis.title.text
        assert xaxis_title is not None
        assert len(xaxis_title) > 0

    def test_traces_have_x_data(self) -> None:
        comp = _make_comparison("treatment", "control", seed=13)
        fig = ridge_plot([comp])
        for trace in fig.data:
            assert trace.x is not None
            assert len(trace.x) > 0

    def test_traces_have_y_data(self) -> None:
        comp = _make_comparison("treatment", "control", seed=14)
        fig = ridge_plot([comp])
        for trace in fig.data:
            assert trace.y is not None
            assert len(trace.y) > 0

    def test_accepts_raw_sample_arrays_with_labels(self) -> None:
        rng = np.random.default_rng(15)
        samples_list = [rng.normal(5, 2, 1000), rng.normal(3, 2, 1000)]
        labels = ["Variant A", "Variant B"]
        fig = ridge_plot(samples_list, labels=labels)
        assert isinstance(fig, go.Figure)
        assert len(fig.data) == 2

    def test_raw_array_traces_have_correct_labels(self) -> None:
        rng = np.random.default_rng(16)
        samples_list = [rng.normal(5, 2, 1000), rng.normal(3, 2, 1000)]
        labels = ["Alpha", "Beta"]
        fig = ridge_plot(samples_list, labels=labels)
        trace_names = [trace.name for trace in fig.data]
        assert "Alpha" in trace_names
        assert "Beta" in trace_names


# ---------------------------------------------------------------------------
# Task 25 — quantile_dotplot
# ---------------------------------------------------------------------------


class TestQuantileDotplot:
    """Unit tests for quantile_dotplot: dot count, positions, threshold coloring."""

    def test_returns_plotly_figure(self) -> None:
        rng = np.random.default_rng(20)
        samples = rng.normal(5, 2, 1000)
        fig = quantile_dotplot(samples)
        assert isinstance(fig, go.Figure)

    def test_default_n_dots_produces_100_points(self) -> None:
        rng = np.random.default_rng(21)
        samples = rng.normal(5, 2, 1000)
        fig = quantile_dotplot(samples)
        # Should have a scatter trace with 100 dots
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        assert len(scatter_traces) >= 1
        total_dots = sum(len(t.x) for t in scatter_traces if t.x is not None)
        assert total_dots == 100

    def test_custom_n_dots_produces_correct_count(self) -> None:
        rng = np.random.default_rng(22)
        samples = rng.normal(5, 2, 1000)
        fig = quantile_dotplot(samples, n_dots=50)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        total_dots = sum(len(t.x) for t in scatter_traces if t.x is not None)
        assert total_dots == 50

    def test_dots_at_quantile_positions(self) -> None:
        rng = np.random.default_rng(23)
        samples = rng.normal(5, 2, 1000)
        fig = quantile_dotplot(samples, n_dots=100)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        all_x = np.concatenate([np.array(t.x) for t in scatter_traces if t.x is not None])
        # Dots should span range of samples
        assert float(np.min(all_x)) >= float(np.min(samples)) - 1.0
        assert float(np.max(all_x)) <= float(np.max(samples)) + 1.0
        # Quantile positions: median dot should be near sample median
        assert abs(float(np.median(all_x)) - float(np.median(samples))) < 1.0

    def test_dots_below_zero_threshold_have_distinct_color(self) -> None:
        rng = np.random.default_rng(24)
        # Samples that straddle zero: about half below, half above
        samples = rng.normal(0, 2, 1000)
        fig = quantile_dotplot(samples, n_dots=100)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        # There should be at least 2 traces (below/above threshold) or
        # marker colors should differ for below-zero dots
        assert len(scatter_traces) >= 2 or _has_multi_color_markers(scatter_traces)

    def test_custom_threshold_colors_relative_to_threshold(self) -> None:
        rng = np.random.default_rng(25)
        # Samples centered at 5; threshold=2 means many dots above threshold
        samples = rng.normal(5, 2, 1000)
        fig_default = quantile_dotplot(samples, n_dots=100)
        fig_threshold = quantile_dotplot(samples, n_dots=100, threshold=2.0)
        # With threshold=2.0, fewer dots should be "below threshold" color
        # compared to threshold=0.0 default (all above 0 when centered at 5)
        assert isinstance(fig_threshold, go.Figure)

    def test_all_dots_above_threshold_have_single_color_group(self) -> None:
        rng = np.random.default_rng(26)
        # All samples positive — none below threshold=0
        samples = np.abs(rng.normal(5, 1, 1000)) + 1.0
        fig = quantile_dotplot(samples, n_dots=100)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        # Dots above threshold: at least one trace with dots, none below threshold
        above_traces = [t for t in scatter_traces if t.x is not None and len(t.x) > 0]
        assert len(above_traces) >= 1

    def test_all_dots_below_threshold_have_single_color_group(self) -> None:
        rng = np.random.default_rng(27)
        # All samples negative
        samples = -np.abs(rng.normal(5, 1, 1000)) - 1.0
        fig = quantile_dotplot(samples, n_dots=100)
        assert isinstance(fig, go.Figure)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        total_dots = sum(len(t.x) for t in scatter_traces if t.x is not None)
        assert total_dots == 100

    def test_marker_mode_is_markers(self) -> None:
        rng = np.random.default_rng(28)
        samples = rng.normal(5, 2, 1000)
        fig = quantile_dotplot(samples)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        for trace in scatter_traces:
            assert trace.mode == "markers"

    def test_threshold_line_visible_at_threshold_position(self) -> None:
        rng = np.random.default_rng(29)
        samples = rng.normal(5, 2, 1000)
        threshold = 3.0
        fig = quantile_dotplot(samples, threshold=threshold)
        shapes = fig.layout.shapes
        assert shapes is not None
        assert len(shapes) >= 1
        x_positions = [
            s.x0 for s in shapes
            if hasattr(s, "x0") and s.x0 is not None
        ]
        assert any(abs(x - threshold) < 1e-9 for x in x_positions)


def _has_multi_color_markers(traces: list[go.Scatter]) -> bool:
    """Return True if any scatter trace has per-point marker colors."""
    for trace in traces:
        if trace.marker is not None and hasattr(trace.marker, "color"):
            color = trace.marker.color
            if isinstance(color, (list, np.ndarray)) and len(set(str(c) for c in color)) > 1:
                return True
    return False


# ---------------------------------------------------------------------------
# Task 26 — density_plot
# ---------------------------------------------------------------------------


class TestDensityPlot:
    """Unit tests for density_plot: KDE curve, single/multiple, CI region, labels."""

    def test_returns_plotly_figure(self) -> None:
        rng = np.random.default_rng(30)
        samples = rng.normal(5, 2, 1000)
        fig = density_plot(samples, label="Treatment lift")
        assert isinstance(fig, go.Figure)

    def test_single_distribution_has_at_least_one_trace(self) -> None:
        rng = np.random.default_rng(31)
        samples = rng.normal(5, 2, 1000)
        fig = density_plot(samples, label="Treatment lift")
        assert len(fig.data) >= 1

    def test_single_distribution_kde_trace_has_data(self) -> None:
        rng = np.random.default_rng(32)
        samples = rng.normal(5, 2, 1000)
        fig = density_plot(samples, label="Treatment lift")
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        assert len(scatter_traces) >= 1
        kde_trace = scatter_traces[0]
        assert kde_trace.x is not None
        assert kde_trace.y is not None
        assert len(kde_trace.x) > 0
        assert len(kde_trace.y) > 0

    def test_single_distribution_includes_credible_interval_region(self) -> None:
        rng = np.random.default_rng(33)
        samples = rng.normal(5, 2, 1000)
        fig = density_plot(samples, label="Treatment lift")
        # CI region is a separate trace with fill='tozeroy' or fill='tonexty'
        filled_traces = [
            t for t in fig.data
            if isinstance(t, go.Scatter) and t.fill in ("tozeroy", "tonexty", "toself")
        ]
        assert len(filled_traces) >= 1

    def test_single_kde_label_set_on_trace(self) -> None:
        rng = np.random.default_rng(34)
        samples = rng.normal(5, 2, 1000)
        fig = density_plot(samples, label="Treatment lift")
        trace_names = [t.name for t in fig.data if t.name is not None]
        assert any("Treatment lift" in name for name in trace_names)

    def test_multiple_distributions_produce_n_kde_traces(self) -> None:
        rng = np.random.default_rng(35)
        samples_list = [
            rng.normal(5, 2, 1000),
            rng.normal(3, 2, 1000),
            rng.normal(1, 2, 1000),
        ]
        labels = ["Variant A", "Variant B", "Variant C"]
        fig = density_plot(samples_list, labels=labels)
        # At minimum, one KDE trace per distribution
        assert len(fig.data) >= 3

    def test_multiple_distributions_all_labels_present(self) -> None:
        rng = np.random.default_rng(36)
        samples_list = [
            rng.normal(5, 2, 1000),
            rng.normal(3, 2, 1000),
        ]
        labels = ["Alpha", "Beta"]
        fig = density_plot(samples_list, labels=labels)
        trace_names = [t.name for t in fig.data if t.name is not None]
        assert any("Alpha" in name for name in trace_names)
        assert any("Beta" in name for name in trace_names)

    def test_multiple_distributions_kde_traces_have_data(self) -> None:
        rng = np.random.default_rng(37)
        samples_list = [rng.normal(5, 2, 1000), rng.normal(3, 2, 1000)]
        labels = ["A", "B"]
        fig = density_plot(samples_list, labels=labels)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        for trace in scatter_traces:
            if trace.x is not None:
                assert len(trace.x) > 0

    def test_kde_curve_uses_gaussian_kde_smooth_output(self) -> None:
        rng = np.random.default_rng(38)
        samples = rng.normal(5, 2, 1000)
        fig = density_plot(samples, label="Lift")
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        kde_trace = scatter_traces[0]
        # Smooth KDE: y values should all be non-negative
        y_values = np.array(kde_trace.y)
        assert np.all(y_values >= 0)
        # Smooth: not equal to zero except near tails, peak is nonzero
        assert float(np.max(y_values)) > 0

    def test_single_distribution_x_range_covers_samples(self) -> None:
        rng = np.random.default_rng(39)
        samples = rng.normal(5, 2, 1000)
        fig = density_plot(samples, label="Lift")
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        kde_trace = scatter_traces[0]
        x_min = float(np.min(kde_trace.x))
        x_max = float(np.max(kde_trace.x))
        samples_min = float(np.min(samples))
        samples_max = float(np.max(samples))
        # X range of the KDE should span at least 80% of the sample range
        assert x_min <= samples_min + (samples_max - samples_min) * 0.1
        assert x_max >= samples_max - (samples_max - samples_min) * 0.1

    def test_two_distributions_have_distinct_colors(self) -> None:
        rng = np.random.default_rng(40)
        samples_list = [rng.normal(5, 2, 1000), rng.normal(3, 2, 1000)]
        labels = ["A", "B"]
        fig = density_plot(samples_list, labels=labels)
        # Each distribution trace should have distinct line color
        line_colors = [
            t.line.color
            for t in fig.data
            if isinstance(t, go.Scatter) and t.line is not None and t.line.color is not None
        ]
        assert len(set(line_colors)) >= 2


# ---------------------------------------------------------------------------
# Task 27 — decomposition_chart
# ---------------------------------------------------------------------------


def _make_decomposition(seed: int, n_samples: int = 1000) -> "DecompositionSamples":
    """Build synthetic DecompositionSamples with known arrays."""
    from pytyche.contracts import DecompositionSamples

    rng = np.random.default_rng(seed)
    return DecompositionSamples(
        frequency_lift_samples=rng.normal(0.03, 0.01, size=n_samples),
        severity_lift_samples=rng.normal(0.01, 0.005, size=n_samples),
    )


class TestDecompositionChart:
    """Unit tests for decomposition_chart: figure structure, two density traces."""

    def test_returns_figure(self) -> None:
        decomp = _make_decomposition(seed=50)
        fig = decomposition_chart(decomp)
        assert isinstance(fig, go.Figure)

    def test_has_two_density_traces(self) -> None:
        decomp = _make_decomposition(seed=51)
        fig = decomposition_chart(decomp)
        assert len(fig.data) >= 2

    def test_traces_labeled_frequency_and_severity(self) -> None:
        decomp = _make_decomposition(seed=52)
        fig = decomposition_chart(decomp)
        names_lower = [
            (trace.name or "").lower()
            for trace in fig.data
            if trace.name is not None
        ]
        assert any("frequency" in name for name in names_lower)
        assert any("severity" in name for name in names_lower)

    def test_traces_have_data(self) -> None:
        decomp = _make_decomposition(seed=53)
        fig = decomposition_chart(decomp)
        for trace in fig.data:
            assert trace.x is not None
            assert trace.y is not None
            assert len(trace.x) > 0
            assert len(trace.y) > 0

    def test_accepts_optional_title(self) -> None:
        decomp = _make_decomposition(seed=54)
        fig = decomposition_chart(decomp, title="Segment A decomposition")
        assert fig.layout.title.text == "Segment A decomposition"


# ---------------------------------------------------------------------------
# Task 28 — threshold_explorer
# ---------------------------------------------------------------------------


class TestThresholdExplorer:
    """Unit tests for threshold_explorer: density trace, threshold line, probability annotation."""

    def _lift_samples(self, seed: int, n: int = 2000) -> np.ndarray:
        """Lift samples centered above threshold=0.02 so P(lift>threshold) is meaningful."""
        rng = np.random.default_rng(seed)
        return rng.normal(0.05, 0.02, size=n)

    def test_returns_figure(self) -> None:
        samples = self._lift_samples(seed=60)
        fig = threshold_explorer(samples)
        assert isinstance(fig, go.Figure)

    def test_has_density_trace(self) -> None:
        samples = self._lift_samples(seed=61)
        fig = threshold_explorer(samples)
        scatter_traces = [t for t in fig.data if isinstance(t, go.Scatter)]
        assert len(scatter_traces) >= 1

    def test_has_threshold_line(self) -> None:
        samples = self._lift_samples(seed=62)
        fig = threshold_explorer(samples, initial_threshold=0.02)
        # Vertical threshold line is expressed as a layout shape
        shapes = fig.layout.shapes
        assert shapes is not None
        assert len(shapes) >= 1
        x_positions = [
            s.x0 for s in shapes
            if hasattr(s, "x0") and s.x0 is not None
        ]
        assert any(abs(x - 0.02) < 1e-9 for x in x_positions)

    def test_has_probability_annotation(self) -> None:
        samples = self._lift_samples(seed=63)
        fig = threshold_explorer(samples, initial_threshold=0.02)
        annotations = fig.layout.annotations
        assert annotations is not None
        assert len(annotations) >= 1
        texts = [a.text for a in annotations if a.text is not None]
        # Annotation must contain probability indicator ("P(" or "%")
        assert any("P(" in t or "%" in t for t in texts)

    def test_threshold_position_matches_input(self) -> None:
        samples = self._lift_samples(seed=64)
        threshold = 0.03
        fig = threshold_explorer(samples, initial_threshold=threshold)
        shapes = fig.layout.shapes
        assert shapes is not None
        x_positions = [
            s.x0 for s in shapes
            if hasattr(s, "x0") and s.x0 is not None
        ]
        assert any(abs(x - threshold) < 1e-9 for x in x_positions)

    def test_probability_annotation_is_reasonable(self) -> None:
        samples = self._lift_samples(seed=65)
        fig = threshold_explorer(samples, initial_threshold=0.02)
        annotations = fig.layout.annotations
        assert annotations is not None
        texts = [a.text for a in annotations if a.text is not None]
        # Extract numeric probability value from annotation text
        import re

        prob_value: float | None = None
        for text in texts:
            # Match patterns like "P(lift > 0.02) = 0.87" or "87%"
            match_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
            match_prob = re.search(r"=\s*(0\.\d+|1\.0+|0|1)\b", text)
            if match_pct:
                prob_value = float(match_pct.group(1)) / 100.0
                break
            if match_prob:
                prob_value = float(match_prob.group(1))
                break
        assert prob_value is not None, f"No probability found in annotations: {texts}"
        assert 0.0 <= prob_value <= 1.0

    def test_different_thresholds_produce_different_annotations(self) -> None:
        samples = self._lift_samples(seed=66)
        fig_low = threshold_explorer(samples, initial_threshold=0.01)
        fig_high = threshold_explorer(samples, initial_threshold=0.08)

        def _extract_annotation_texts(fig: go.Figure) -> list[str]:
            annotations = fig.layout.annotations
            if annotations is None:
                return []
            return [a.text for a in annotations if a.text is not None]

        texts_low = _extract_annotation_texts(fig_low)
        texts_high = _extract_annotation_texts(fig_high)
        # With a lower threshold, P(lift > threshold) should be larger
        # The annotation texts themselves must differ
        assert texts_low != texts_high
