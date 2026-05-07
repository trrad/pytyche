"""Scenario catalog visual validation.

High-level knob-level validation: generate scenarios across sweep values,
display truth + empirical summaries confirming each control is wired correctly.

Run:
    python pytyche/scripts/viz_scenarios.py                # full overview
    python pytyche/scripts/viz_scenarios.py overview        # template overview only
    python pytyche/scripts/viz_scenarios.py sweep           # knob sweeps only
    python pytyche/scripts/viz_scenarios.py sweep effect_scale  # single knob
"""

from __future__ import annotations

import sys
import time
from typing import Any

import numpy as np
import plotext as plt
from rich.console import Console
from rich.table import Table
from rich.text import Text

from pytyche.v2.contracts import CalibrationTruth, ObservedExperimentData, VariantData
from pytyche.v2.generate_core import V2GeneratorConfig, generate_v2_core
from pytyche.v2.generate_scenarios import TEMPLATES, CartRevenueConfig

console = Console(width=120)
DIVIDER = "─" * 100
SEED = 42
N_VIS = 2000  # enough for stable empirical rates


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate(
    template: str, metric_id: str, seed: int = SEED, **kwargs: Any
) -> tuple[ObservedExperimentData, CalibrationTruth, dict]:
    """Generate a scenario and return (observed, truth, metadata)."""
    fn = TEMPLATES[template]
    config, meta = fn(metric_id=metric_id, seed=seed, **kwargs)
    bundle = generate_v2_core(config)
    return bundle.observed, bundle.truth, meta


def _empirical_stats(
    observed: ObservedExperimentData,
) -> dict[str, float]:
    """Compute empirical summary stats from observed data."""
    ctrl, treat = observed.variants[0], observed.variants[1]
    ctrl_rate = ctrl.n_conversions / ctrl.n_visitors
    treat_rate = treat.n_conversions / treat.n_visitors
    ctrl_rpv = ctrl.total_revenue / ctrl.n_visitors
    treat_rpv = treat.total_revenue / treat.n_visitors
    return {
        "ctrl_rate": ctrl_rate,
        "treat_rate": treat_rate,
        "emp_conv_ate": treat_rate - ctrl_rate,
        "ctrl_rpv": ctrl_rpv,
        "treat_rpv": treat_rpv,
        "emp_rpv_ate": treat_rpv - ctrl_rpv,
        "n_ctrl": ctrl.n_visitors,
        "n_treat": treat.n_visitors,
    }


def _truth_stats(truth: CalibrationTruth) -> dict[str, Any]:
    """Extract summary from CalibrationTruth."""
    stats: dict[str, Any] = {
        "truth_ate": truth.effect,
        "metric_id": truth.metric_id,
        "metric_family": str(truth.metric_family),
        "components": truth.effect_components,
    }
    if truth.p0_per_visitor is not None:
        stats["truth_p0_mean"] = float(np.mean(truth.p0_per_visitor.values))
        stats["truth_p1_mean"] = float(np.mean(truth.p1_per_visitor.values))
    if truth.m0_per_visitor is not None:
        stats["truth_m0_mean"] = float(np.mean(truth.m0_per_visitor.values))
        stats["truth_m1_mean"] = float(np.mean(truth.m1_per_visitor.values))
    return stats


def _fmt(v: float, decimals: int = 4) -> str:
    """Format a float, right-aligned."""
    return f"{v:>{8}.{decimals}f}"


def _pct(v: float) -> str:
    """Format as percentage."""
    return f"{v:>7.2%}"


def _color_delta(truth: float, emp: float, tol: float = 0.3) -> str:
    """Color the empirical value based on how close it is to truth."""
    if truth == 0:
        return _fmt(emp)
    ratio = abs(emp - truth) / max(abs(truth), 1e-6)
    if ratio < tol:
        return f"[green]{_fmt(emp)}[/]"
    elif ratio < tol * 2:
        return f"[yellow]{_fmt(emp)}[/]"
    else:
        return f"[red]{_fmt(emp)}[/]"


# ---------------------------------------------------------------------------
# Section 1: Template Overview
# ---------------------------------------------------------------------------


def show_overview() -> None:
    """Show all 7 templates × both metrics at default params."""
    console.print()
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print("[bold cyan]  TEMPLATE OVERVIEW — default params, n=2000[/]")
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print()

    for metric_id in ("conversion_rate", "revenue_per_visitor"):
        is_hurdle = metric_id == "revenue_per_visitor"
        family = "hurdle" if is_hurdle else "binary"

        table = Table(
            title=f"{metric_id} ({family})",
            show_lines=True,
            title_style="bold",
        )
        table.add_column("Template", style="bold", width=20)
        table.add_column("Truth ATE", justify="right", width=10)
        table.add_column("Emp ATE", justify="right", width=10)
        if is_hurdle:
            table.add_column("conv_eff", justify="right", width=10)
            table.add_column("aov_eff", justify="right", width=10)
        table.add_column("Ctrl Rate", justify="right", width=9)
        table.add_column("Treat Rate", justify="right", width=9)
        if is_hurdle:
            table.add_column("Ctrl RPV", justify="right", width=10)
            table.add_column("Treat RPV", justify="right", width=10)
        table.add_column("Time", justify="right", width=7)

        for tmpl_name in TEMPLATES:
            t0 = time.perf_counter()
            obs, truth, meta = _generate(
                tmpl_name, metric_id, n_visitors=N_VIS, effect_scale=1.0
            )
            dt = time.perf_counter() - t0
            emp = _empirical_stats(obs)
            ts = _truth_stats(truth)

            ate_key = "emp_rpv_ate" if is_hurdle else "emp_conv_ate"
            row: list[str] = [
                tmpl_name,
                _fmt(ts["truth_ate"]),
                _color_delta(ts["truth_ate"], emp[ate_key]),
            ]
            if is_hurdle:
                comps = ts["components"]
                row.append(_fmt(comps.get("conv_effect", 0.0)))
                row.append(_fmt(comps.get("aov_effect", 0.0)))
            row.append(_pct(emp["ctrl_rate"]))
            row.append(_pct(emp["treat_rate"]))
            if is_hurdle:
                row.append(_fmt(emp["ctrl_rpv"], 2))
                row.append(_fmt(emp["treat_rpv"], 2))
            row.append(f"{dt:.1f}s")

            table.add_row(*row)

        console.print(table)
        console.print()


# ---------------------------------------------------------------------------
# Section 2: Knob Sweeps
# ---------------------------------------------------------------------------

# Each sweep: (knob_name, sweep_values, reference_template, reference_metric,
#              description, expected_behavior)
SWEEPS: list[dict[str, Any]] = [
    {
        "knob": "effect_scale",
        "values": [0.0, 0.5, 1.0, 2.0],
        "template": "constant",
        "metrics": ["conversion_rate", "revenue_per_visitor"],
        "desc": "ATE should scale proportionally. ES=0 → A/A (zero effect).",
    },
    {
        "knob": "effect_scale",
        "values": [0.0, 0.5, 1.0, 2.0],
        "template": "reversal",
        "metrics": ["conversion_rate"],
        "desc": "ATE ≈ 0 at all scales (positive/negative regions cancel). CATE spread grows.",
    },
    {
        "knob": "baseline_rate",
        "values": [0.02, 0.05, 0.10, 0.30],
        "template": "constant",
        "metrics": ["conversion_rate"],
        "desc": "Ctrl rate tracks baseline. ATE changes (logit-additive → nonlinear in p-space).",
    },
    {
        "knob": "n_visitors",
        "values": [200, 500, 2000, 10000],
        "template": "constant",
        "metrics": ["conversion_rate"],
        "desc": "Truth ATE constant. Empirical variance shrinks with N.",
    },
    {
        "knob": "n_nuisance",
        "values": [0, 5, 20, 50],
        "template": "sparse_benefit",
        "metrics": ["conversion_rate"],
        "desc": "ATE unaffected by nuisance features. Generation time may increase.",
    },
    {
        "knob": "treatment_allocation",
        "values": [0.2, 0.5, 0.8],
        "template": "constant",
        "metrics": ["conversion_rate"],
        "desc": "Group sizes change. Truth ATE unchanged. Empirical precision varies.",
    },
    {
        "knob": "severity_sigma",
        "values": [0.1, 0.5, 1.0, 2.0],
        "template": "constant",
        "metrics": ["revenue_per_visitor"],
        "desc": "Revenue spread increases. ATE may shift (lognormal mean = exp(mu + σ²/2)).",
    },
    {
        "knob": "channel_mode",
        "values": ["mirror", "opposing", "conversion_only", "severity_only"],
        "template": "constant",
        "metrics": ["revenue_per_visitor"],
        "desc": "Decomposition changes: mirror=both, opposing=cancel, conv_only=no AOV, sev_only=no conv.",
    },
    {
        "knob": "revenue_model",
        "values": ["lognormal", "cart"],
        "template": "constant",
        "metrics": ["revenue_per_visitor"],
        "desc": "Cart model changes revenue distribution shape. ATE direction preserved.",
    },
]


def _make_cart_config() -> CartRevenueConfig:
    """Default cart config for sweep testing."""
    from pytyche.v2.contracts import ProductCategory

    return CartRevenueConfig(
        categories=[
            ProductCategory(name="basic", price=25.0, weight=0.6),
            ProductCategory(name="mid", price=75.0, weight=0.3),
            ProductCategory(name="premium", price=200.0, weight=0.1),
        ],
        base_quantity_mu=1.5,
        base_quantity_sigma=0.3,
    )


def _run_sweep(sweep: dict[str, Any]) -> None:
    """Run one knob sweep and display results."""
    knob = sweep["knob"]
    values = sweep["values"]
    template = sweep["template"]
    desc = sweep["desc"]

    console.print(f"  [dim]{desc}[/]")
    console.print()

    for metric_id in sweep["metrics"]:
        is_hurdle = metric_id == "revenue_per_visitor"

        table = Table(show_lines=True)
        table.add_column(knob, style="bold", width=16)
        table.add_column("Truth ATE", justify="right", width=10)
        table.add_column("Emp ATE", justify="right", width=10)
        if is_hurdle:
            table.add_column("conv_eff", justify="right", width=10)
            table.add_column("aov_eff", justify="right", width=10)
        table.add_column("Ctrl Rate", justify="right", width=9)
        table.add_column("Treat Rate", justify="right", width=9)
        if is_hurdle:
            table.add_column("Ctrl RPV", justify="right", width=10)
            table.add_column("Treat RPV", justify="right", width=10)
        table.add_column("N ctrl", justify="right", width=7)
        table.add_column("N treat", justify="right", width=7)

        truth_ates: list[float] = []
        emp_ates: list[float] = []

        for val in values:
            kwargs: dict[str, Any] = {"n_visitors": N_VIS, "effect_scale": 1.0}

            # Map knob values to kwargs
            if knob == "revenue_model" and val == "cart":
                kwargs[knob] = _make_cart_config()
            elif knob == "channel_mode":
                kwargs[knob] = val
            else:
                kwargs[knob] = val

            obs, truth, meta = _generate(template, metric_id, **kwargs)
            emp = _empirical_stats(obs)
            ts = _truth_stats(truth)

            ate_key = "emp_rpv_ate" if is_hurdle else "emp_conv_ate"
            truth_ates.append(ts["truth_ate"])
            emp_ates.append(emp[ate_key])

            val_str = str(val)
            row: list[str] = [
                val_str,
                _fmt(ts["truth_ate"]),
                _color_delta(ts["truth_ate"], emp[ate_key]),
            ]
            if is_hurdle:
                comps = ts["components"]
                row.append(_fmt(comps.get("conv_effect", 0.0)))
                row.append(_fmt(comps.get("aov_effect", 0.0)))
            row.append(_pct(emp["ctrl_rate"]))
            row.append(_pct(emp["treat_rate"]))
            if is_hurdle:
                row.append(_fmt(emp["ctrl_rpv"], 2))
                row.append(_fmt(emp["treat_rpv"], 2))
            row.append(str(emp["n_ctrl"]))
            row.append(str(emp["n_treat"]))

            table.add_row(*row)

        console.print(f"  [bold]{template}[/] × [bold]{metric_id}[/]")
        console.print(table)

        # Inline bar chart if we have numeric sweep values and >2 points
        if len(values) >= 3 and all(isinstance(v, (int, float)) for v in values):
            _plot_sweep_bars(knob, values, truth_ates, emp_ates, template, metric_id)

        console.print()


def _plot_sweep_bars(
    knob: str,
    values: list,
    truth_ates: list[float],
    emp_ates: list[float],
    template: str,
    metric_id: str,
) -> None:
    """Render a plotext bar chart comparing truth vs empirical ATE across sweep."""
    plt.clear_figure()
    plt.theme("dark")
    labels = [str(v) for v in values]
    plt.multiple_bar(
        labels,
        [truth_ates, emp_ates],
        labels=["truth", "empirical"],
    )
    plt.title(f"ATE: {template} × {metric_id} by {knob}")
    plt.plotsize(70, 15)
    # Capture plotext output and print via console so it doesn't get lost
    plt.show()


def show_sweeps(only_knob: str | None = None) -> None:
    """Run all knob sweeps (or a single one)."""
    console.print()
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print("[bold cyan]  KNOB SWEEPS — one dimension at a time[/]")
    console.print(f"[bold cyan]{DIVIDER}[/]")

    for i, sweep in enumerate(SWEEPS, 1):
        if only_knob and sweep["knob"] != only_knob:
            continue

        console.print()
        console.print(
            f"[bold cyan]  {i}. {sweep['knob']}[/]"
            f"  [dim](template: {sweep['template']})[/]"
        )
        console.print()
        _run_sweep(sweep)


# ---------------------------------------------------------------------------
# Section 3: CATE distribution summary (per-template shape fingerprint)
# ---------------------------------------------------------------------------


def show_cate_fingerprints() -> None:
    """Show CATE distribution summary for each template — the qualitative shape."""
    console.print()
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print("[bold cyan]  CATE FINGERPRINTS — per-visitor CATE distribution shape[/]")
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print()
    console.print("  [dim]Each template should have a distinctive CATE distribution:[/]")
    console.print("  [dim]constant=spike, reversal=bimodal, sparse_benefit=many-zero+some-positive, etc.[/]")
    console.print()

    table = Table(show_lines=True, title="CATE Distribution (conversion_rate, ES=1.0)")
    table.add_column("Template", style="bold", width=20)
    table.add_column("Mean", justify="right", width=9)
    table.add_column("Std", justify="right", width=9)
    table.add_column("Min", justify="right", width=9)
    table.add_column("P25", justify="right", width=9)
    table.add_column("Median", justify="right", width=9)
    table.add_column("P75", justify="right", width=9)
    table.add_column("Max", justify="right", width=9)
    table.add_column("% Negative", justify="right", width=9)

    for tmpl_name in TEMPLATES:
        obs, truth, meta = _generate(
            tmpl_name, "conversion_rate", n_visitors=N_VIS, effect_scale=1.0
        )
        cates = truth.cate_per_visitor.values
        pcts = np.percentile(cates, [25, 50, 75])
        pct_neg = float(np.mean(cates < 0) * 100)

        table.add_row(
            tmpl_name,
            _fmt(float(np.mean(cates))),
            _fmt(float(np.std(cates))),
            _fmt(float(np.min(cates))),
            _fmt(pcts[0]),
            _fmt(pcts[1]),
            _fmt(pcts[2]),
            _fmt(float(np.max(cates))),
            f"{pct_neg:>7.1f}%",
        )

    console.print(table)
    console.print()

    # Histogram overlay for selected templates
    console.print("  [bold]CATE histograms (selected templates):[/]")
    console.print()

    for tmpl_name in ["constant", "reversal", "sparse_benefit", "nonlinear"]:
        obs, truth, meta = _generate(
            tmpl_name, "conversion_rate", n_visitors=N_VIS, effect_scale=1.0
        )
        cates = truth.cate_per_visitor.values

        plt.clear_figure()
        plt.theme("dark")
        plt.hist(cates.tolist(), bins=40)
        plt.title(f"CATE distribution: {tmpl_name}")
        plt.plotsize(70, 12)
        plt.show()
        console.print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = sys.argv[1:]

    if not args or args[0] == "all":
        show_overview()
        show_cate_fingerprints()
        show_sweeps()
    elif args[0] == "overview":
        show_overview()
    elif args[0] == "fingerprints":
        show_cate_fingerprints()
    elif args[0] == "sweep":
        only_knob = args[1] if len(args) > 1 else None
        show_sweeps(only_knob)
    else:
        console.print(f"[red]Unknown command: {args[0]}[/]")
        console.print("Usage: viz_scenarios.py [all|overview|fingerprints|sweep [knob_name]]")
        sys.exit(1)


if __name__ == "__main__":
    main()
