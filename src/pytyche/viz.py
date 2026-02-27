"""
Visualization functions for pytyche experiment analysis results.

Produces Plotly figures from AnalysisResult and related contracts for use
in Marimo notebooks and exported HTML reports.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from pytyche.contracts import ComparisonResult, DecompositionSamples


# Colour palette for multi-distribution overlays.
_PALETTE = [
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
]


def ridge_plot(
    comparisons: list[ComparisonResult] | list[np.ndarray] | None = None,
    samples: list[np.ndarray] | None = None,
    labels: list[str] | None = None,
) -> go.Figure:
    """Stacked density plots for comparing distributions.

    Accepts EITHER a list of ComparisonResult objects (positional first arg) OR
    a list of raw numpy arrays passed as the first positional arg together with
    labels.  Alternatively, raw arrays may be passed via the ``samples`` keyword.

    Each distribution is rendered as a single filled KDE trace on a shared
    figure (shared x-axis, traces offset via yaxis domains or simply overlaid).
    """
    # Resolve (sample_arrays, trace_labels) from the flexible input forms.
    if comparisons is not None and len(comparisons) > 0 and isinstance(comparisons[0], ComparisonResult):
        # comparisons is actually a list[ComparisonResult]
        comp_list: list[ComparisonResult] = comparisons  # type: ignore[assignment]
        sample_arrays = [c.lift_pct_samples for c in comp_list]
        trace_labels = labels if labels is not None else [c.variant_a for c in comp_list]
    elif comparisons is not None:
        # comparisons is a list[np.ndarray] passed positionally
        sample_arrays = list(comparisons)  # type: ignore[arg-type]
        trace_labels = labels if labels is not None else [f"Series {i}" for i in range(len(sample_arrays))]
    else:
        # samples keyword path
        if samples is None:
            raise ValueError("Provide either comparisons or samples.")
        sample_arrays = list(samples)
        trace_labels = labels if labels is not None else [f"Series {i}" for i in range(len(sample_arrays))]

    fig = go.Figure()

    for arr, label in zip(sample_arrays, trace_labels):
        kde = gaussian_kde(arr)
        x_min = float(np.min(arr))
        x_max = float(np.max(arr))
        margin = (x_max - x_min) * 0.1
        x_grid = np.linspace(x_min - margin, x_max + margin, 200)
        y_kde = kde(x_grid)

        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_kde,
                mode="lines",
                fill="tozeroy",
                name=label,
            )
        )

    fig.update_layout(
        xaxis_title="Lift (%)",
        yaxis_title="Density",
    )

    return fig


def quantile_dotplot(
    samples: np.ndarray,
    n_dots: int = 100,
    threshold: float = 0.0,
) -> go.Figure:
    """Dot-based quantile visualization.

    Each dot represents an equal-probability quantile of the sample
    distribution.  Dots are coloured by whether they fall below or above
    ``threshold``.
    """
    quantile_positions = np.quantile(
        samples,
        np.linspace(0.5 / n_dots, 1 - 0.5 / n_dots, n_dots),
    )

    below_mask = quantile_positions < threshold
    above_mask = ~below_mask

    fig = go.Figure()

    # Below-threshold dots (rendered even if empty to keep two-trace structure).
    below_x = quantile_positions[below_mask]
    below_y = np.zeros(len(below_x))
    fig.add_trace(
        go.Scatter(
            x=below_x,
            y=below_y,
            mode="markers",
            name="Below threshold",
            marker={"color": "#EF553B"},
        )
    )

    # Above-threshold dots.
    above_x = quantile_positions[above_mask]
    above_y = np.zeros(len(above_x))
    fig.add_trace(
        go.Scatter(
            x=above_x,
            y=above_y,
            mode="markers",
            name="Above threshold",
            marker={"color": "#636EFA"},
        )
    )

    fig.update_layout(
        xaxis_title="Value",
        yaxis_title="",
        showlegend=True,
        shapes=[
            {
                "type": "line",
                "x0": threshold,
                "x1": threshold,
                "y0": 0,
                "y1": 1,
                "yref": "paper",
                "line": {"color": "black", "dash": "dash"},
            }
        ],
    )

    return fig


def density_plot(
    samples: np.ndarray | list[np.ndarray],
    labels: str | list[str] | None = None,
    ci_level: float = 0.80,
    label: str | None = None,
) -> go.Figure:
    """KDE density curve(s) with optional credible interval shading.

    For a single distribution a shaded credible-interval region is added.
    For multiple distributions the curves are overlaid with distinct colours;
    each distribution's CI is shaded in the matching colour (low opacity).
    """
    # Normalise to list form.
    if isinstance(samples, np.ndarray):
        samples_list: list[np.ndarray] = [samples]
        # Accept both `label=` (singular) and `labels=` (plural/list) kwargs.
        if label is not None:
            labels_list: list[str] = [label]
        elif labels is not None:
            labels_list = [labels] if isinstance(labels, str) else list(labels)
        else:
            labels_list = ["Distribution"]
    else:
        samples_list = list(samples)
        if labels is not None:
            labels_list = [labels] if isinstance(labels, str) else list(labels)
        elif label is not None:
            labels_list = [label] * len(samples_list)
        else:
            labels_list = [f"Distribution {i}" for i in range(len(samples_list))]

    fig = go.Figure()
    ci_alpha = (1.0 - ci_level) / 2.0

    for i, (arr, lbl) in enumerate(zip(samples_list, labels_list)):
        colour = _PALETTE[i % len(_PALETTE)]

        kde = gaussian_kde(arr)
        x_min = float(np.min(arr))
        x_max = float(np.max(arr))
        margin = (x_max - x_min) * 0.1
        x_grid = np.linspace(x_min - margin, x_max + margin, 300)
        y_kde = kde(x_grid)

        # Main KDE curve.
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_kde,
                mode="lines",
                name=lbl,
                line={"color": colour},
            )
        )

        # Credible interval shaded region.
        ci_low = float(np.quantile(arr, ci_alpha))
        ci_high = float(np.quantile(arr, 1.0 - ci_alpha))

        # Restrict grid to CI bounds.
        ci_mask = (x_grid >= ci_low) & (x_grid <= ci_high)
        x_ci = x_grid[ci_mask]
        y_ci = y_kde[ci_mask]

        if len(x_ci) > 1:
            # Build a closed polygon: trace the KDE top, then close at zero.
            x_fill = np.concatenate([x_ci, x_ci[::-1]])
            y_fill = np.concatenate([y_ci, np.zeros(len(y_ci))])
            fig.add_trace(
                go.Scatter(
                    x=x_fill,
                    y=y_fill,
                    mode="lines",
                    fill="toself",
                    name=f"{lbl} {int(ci_level * 100)}% CI",
                    line={"color": colour, "width": 0},
                    fillcolor=colour,
                    opacity=0.25,
                    showlegend=False,
                )
            )

    fig.update_layout(
        xaxis_title="Value",
        yaxis_title="Density",
    )

    return fig


def decomposition_chart(
    decomposition: DecompositionSamples,
    title: str | None = None,
) -> go.Figure:
    """Overlaid density plot for frequency and severity lift components.

    Visualises the posterior decomposition of revenue lift into its
    frequency (conversion rate) and severity (order value) components.
    """
    samples_list = [
        decomposition.frequency_lift_samples,
        decomposition.severity_lift_samples,
    ]
    labels_list = ["Frequency lift", "Severity lift"]

    fig = density_plot(samples_list, labels=labels_list)

    if title is not None:
        fig.update_layout(title={"text": title})

    return fig


def threshold_explorer(
    samples: np.ndarray,
    initial_threshold: float = 0.0,
) -> go.Figure:
    """Density plot with a vertical threshold line and probability annotation.

    Displays the posterior distribution of lift alongside a moveable threshold
    line.  Annotates the figure with P(lift > threshold).
    """
    colour = _PALETTE[0]

    kde = gaussian_kde(samples)
    x_min = float(np.min(samples))
    x_max = float(np.max(samples))
    margin = (x_max - x_min) * 0.1
    x_grid = np.linspace(x_min - margin, x_max + margin, 300)
    y_kde = kde(x_grid)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=y_kde,
            mode="lines",
            fill="tozeroy",
            name="Posterior lift",
            line={"color": colour},
        )
    )

    prob_above = float(np.mean(samples > initial_threshold))

    fig.update_layout(
        xaxis_title="Lift",
        yaxis_title="Density",
        shapes=[
            {
                "type": "line",
                "x0": initial_threshold,
                "x1": initial_threshold,
                "y0": 0,
                "y1": 1,
                "yref": "paper",
                "line": {"color": "black", "dash": "dash"},
            }
        ],
        annotations=[
            {
                "x": initial_threshold,
                "y": 1.0,
                "yref": "paper",
                "text": f"P(lift > {initial_threshold:.4g}) = {prob_above:.2f}",
                "showarrow": False,
            }
        ],
    )

    return fig
