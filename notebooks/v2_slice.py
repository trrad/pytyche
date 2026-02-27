"""v2 Vertical Slice — generate, summarize, render.

Proves the v2 contract types work end-to-end: generate typed data with
known ground truth, compute empirical stats, and render a dashboard.
No Bayesian inference — just counts, rates, and lifts.

Run headless:  python v2_slice.py
"""

import marimo

__generated_with = "0.20.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    mo.callout(
        mo.md("""
    ## v2 Vertical Slice — Generate → Summarize → Render

    This notebook exercises the two most important v2 contract boundaries:

    - **Observed ↔ truth**: `generate_v2()` produces a `CalibrationBundle`,
      and the summarizer only sees `ObservedExperimentData` — truth stays
      separate.
    - **VISITOR_SCHEMA enforcement**: generator output passes
      `validate_observed_data()` at construction — fail-closed.

    All data is simulated with planted ground-truth effects so we can compare
    empirical stats against the analytical truth.
    """),
        kind="info",
    )
    return (mo,)


@app.cell
def _(mo):
    segments_config = {
        "new_visitor": {
            "pct": 0.55,
            "base_conv": 0.08,
            "treatment_effect": 0.02,
            "aov_mu": 3.8,
            "aov_sigma": 0.5,
            "treatment_aov_mu_shift": 0.1,
        },
        "returning": {
            "pct": 0.30,
            "base_conv": 0.12,
            "treatment_effect": -0.01,
            "aov_mu": 4.2,
            "aov_sigma": 0.4,
            "treatment_aov_mu_shift": 0.0,
        },
        "lapsed": {
            "pct": 0.15,
            "base_conv": 0.03,
            "treatment_effect": 0.005,
            "aov_mu": 3.5,
            "aov_sigma": 0.6,
            "treatment_aov_mu_shift": 0.0,
        },
    }

    config_form = (
        mo.md("""
    ### Scenario Configuration

    **Metric:** Revenue per visitor (RPV) — the hurdle model decomposes lift
    into frequency (conversion rate) and severity (AOV).

    **Segments:** 3 planted populations with distinct treatment effects:

    | Segment | % | Base conv | Treatment Δ conv | AOV μ shift |
    |---------|---|-----------|------------------|-------------|
    | new_visitor | 55% | 8% | +2pp | +0.10 |
    | returning | 30% | 12% | −1pp | 0.00 |
    | lapsed | 15% | 3% | +0.5pp | 0.00 |

    **Seed:** {seed} · **Visitors:** {n_visitors}
    """)
        .batch(
            seed=mo.ui.slider(start=1, stop=200, step=1, value=42),
            n_visitors=mo.ui.slider(start=1000, stop=20000, step=1000, value=10000),
        )
        .form(submit_button_label="Generate")
    )
    config_form
    return config_form, segments_config


@app.cell
def _(config_form, mo, segments_config):
    from pytyche.v2.contracts import EqRule, SegmentRule
    from pytyche.v2.generate import generate_v2
    from pytyche.v2.summarize import summarize_v2

    # In interactive mode, form.value is None until submitted.
    # Fall back to defaults so headless mode (`python v2_slice.py`) works.
    _params = config_form.value or {"seed": 42, "n_visitors": 10000}

    bundle = generate_v2(
        n_visitors=_params["n_visitors"],
        segments=segments_config,
        metric="revenue_per_visitor",
        seed=_params["seed"],
        experiment_id="v2-slice-demo",
    )
    observed, truth = bundle

    _rules = [
        SegmentRule(name, (EqRule("segment", name),))
        for name in segments_config
    ]
    summary = summarize_v2(observed, segments=_rules)

    mo.md(f"""
    ### Results — seed={_params["seed"]}, n={_params["n_visitors"]:,}

    - **Experiment:** `{summary.experiment_id}`
    - **Metric:** `{summary.metric}`
    - **Total visitors:** {sum(v.n_visitors for v in summary.variants):,}
    """)
    return bundle, observed, summary, truth


@app.cell
def _(mo, summary):
    mo.vstack([
        mo.md("### Per-Variant Summary"),
        mo.ui.table(
            [
                {
                    "Variant": _v.name,
                    "Visitors": _v.n_visitors,
                    "Conversions": _v.n_conversions,
                    "Conv Rate": _v.conversion_rate,
                    "Total Revenue": _v.total_revenue,
                    "RPV": _v.revenue_per_visitor,
                }
                for _v in summary.variants
            ],
            format_mapping={
                "Visitors": "{:,}".format,
                "Conversions": "{:,}".format,
                "Conv Rate": "{:.2%}".format,
                "Total Revenue": "${:,.2f}".format,
                "RPV": "${:.4f}".format,
            },
            selection=None,
            label="Per-variant empirical stats",
        ),
    ])
    return


@app.cell
def _(mo, summary):
    _lift = summary.lift
    _rel = f"{_lift.relative_lift:.1%}" if _lift.relative_lift is not None else "N/A"

    mo.callout(
        mo.vstack([
            mo.md(f"**Lift: {_lift.baseline} → {_lift.comparison}** ({_lift.metric})"),
            mo.ui.table(
                [
                    {"Measure": f"{_lift.baseline} RPV", "Value": f"${_lift.baseline_value:.4f}"},
                    {"Measure": f"{_lift.comparison} RPV", "Value": f"${_lift.comparison_value:.4f}"},
                    {"Measure": "Absolute lift", "Value": f"${_lift.absolute_lift:+.4f}"},
                    {"Measure": "Relative lift", "Value": _rel},
                ],
                selection=None,
                show_column_summaries=False,
                show_data_types=False,
            ),
        ]),
        kind="success" if _lift.absolute_lift > 0 else "warn",
    )
    return


@app.cell
def _(mo, summary):
    mo.stop(
        not summary.segments,
        mo.md("_No segment rules provided — segment breakdown skipped._"),
    )

    _parts = []
    for _seg in summary.segments:
        _seg_lift = _seg.lift
        _seg_rel = (
            f"{_seg_lift.relative_lift:.1%}"
            if _seg_lift.relative_lift is not None
            else "N/A"
        )
        _parts.append(
            mo.vstack([
                mo.md(
                    f"**{_seg.rule.description}** — "
                    f"{_seg.n_visitors:,} visitors "
                    f"({_seg.pct_of_total:.1%} of total) · "
                    f"Lift: ${_seg_lift.absolute_lift:+.4f} ({_seg_rel})"
                ),
                mo.ui.table(
                    [
                        {
                            "Variant": _v.name,
                            "Visitors": _v.n_visitors,
                            "Conv Rate": _v.conversion_rate,
                            "RPV": _v.revenue_per_visitor,
                        }
                        for _v in _seg.variants
                    ],
                    format_mapping={
                        "Visitors": "{:,}".format,
                        "Conv Rate": "{:.2%}".format,
                        "RPV": "${:.4f}".format,
                    },
                    selection=None,
                    show_column_summaries=False,
                    show_data_types=False,
                ),
            ])
        )

    mo.vstack([mo.md("### Segment Breakdown"), *_parts])
    return


@app.cell
def _(mo, truth):
    mo.accordion(
        {
            "Ground Truth (from CalibrationTruth)": mo.vstack([
                mo.ui.table(
                    [
                        {"Field": "effect", "Value": f"{truth.effect:.6f}"},
                        {"Field": "metric_id", "Value": truth.metric_id},
                        {
                            "Field": "metric_family",
                            "Value": f"{truth.metric_family.value} ({truth.metric_family.name})",
                        },
                        {
                            "Field": "effect_components",
                            "Value": ", ".join(
                                f"{k}: {v:.6f}"
                                for k, v in truth.effect_components.items()
                            ),
                        },
                        {"Field": "cate_per_visitor", "Value": str(truth.cate_per_visitor)},
                    ],
                    selection=None,
                    show_column_summaries=False,
                    show_data_types=False,
                ),
                mo.md(
                    "Compare `effect` against the empirical lift above — the "
                    "difference is sampling noise. With more visitors, the "
                    "empirical lift converges to the planted truth."
                ),
            ])
        }
    )
    return


if __name__ == "__main__":
    app.run()
