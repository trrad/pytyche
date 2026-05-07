"""PyTyche Prove Loop — curated narrative through the virtuous experimentation loop.

Walks through a concrete hypothetical experiment — "Smart upsell widget" on product
pages — to demonstrate the full revenue model: RPV in dollars, frequency/severity
decomposition, heterogeneous treatment effects, and targeted follow-up.

Run headless:  python prove_loop.py
"""

import marimo

__generated_with = "0.20.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import sqlalchemy as sa

    mo.callout(
        mo.md("""
    ## Smart Upsell Widget — A/B Test Walkthrough

    Your team wants to test a **smart upsell widget** on product pages. Today,
    customers see a generic "You might also like" section (*Standard recs*).
    The proposed treatment replaces it with a **dynamic upsell widget** —
    complementary products plus bundle pricing (*Smart upsell*).

    **Primary metric:** Revenue per visitor (RPV). Not just conversion rate —
    the revenue model decomposes RPV lift into *frequency* (do more people buy?)
    and *severity* (do they spend more per order?).

    This notebook walks the full experimentation loop:

    1. **Discover** — run a broad experiment, discover where effects concentrate
    2. **Target** — design a focused follow-up for the responsive segment
    3. **Measure** — collect concentrated data, tighter posteriors
    4. **Decide** — make a confident, dollar-denominated call

    All data is simulated with planted ground-truth effects, so we can verify
    the framework recovers what we planted.
    """),
        kind="info",
    )
    return mo, np, sa


@app.cell
def _(mo, np):
    SCENARIO_PRESETS = {
        "Smart upsell: HTE reversal": {
            "n_visitors": 4000,
            "duration_days": 14,
            "segments": {
                "new_visitor": {
                    "pct": 0.55,
                    "base_conv": 0.06,
                    "treatment_effect": 0.02,
                    "aov_mu": 3.8,
                    "aov_sigma": 0.5,
                    "session_propensity": 1.0,
                    "browse_depth": 3.0,
                },
                "returning": {
                    "pct": 0.30,
                    "base_conv": 0.10,
                    "treatment_effect": -0.012,
                    "aov_mu": 4.2,
                    "aov_sigma": 0.4,
                    "session_propensity": 1.5,
                    "browse_depth": 4.0,
                },
                "lapsed": {
                    "pct": 0.15,
                    "base_conv": 0.03,
                    "treatment_effect": 0.001,
                    "aov_mu": 3.5,
                    "aov_sigma": 0.6,
                    "session_propensity": 1.0,
                    "browse_depth": 2.0,
                },
            },
            "experiment_id": "sim-prove-loop",
        },
        "Demo: Realistic": {
            "n_visitors": 5000,
            "duration_days": 14,
            "segments": {
                "new": {
                    "pct": 0.70,
                    "base_conv": 0.04,
                    "treatment_effect": 0.005,
                    "aov_mu": 4.0,
                    "aov_sigma": 0.6,
                    "session_propensity": 1.2,
                    "browse_depth": 3.0,
                },
                "returning": {
                    "pct": 0.30,
                    "base_conv": 0.08,
                    "treatment_effect": 0.008,
                    "aov_mu": 4.0,
                    "aov_sigma": 0.6,
                    "session_propensity": 1.5,
                    "browse_depth": 4.0,
                },
            },
            "experiment_id": "sim-prove-loop-realistic",
        },
    }

    VARIANT_LABELS = {"control": "Standard recs", "treatment": "Smart upsell"}

    scenario_dropdown = mo.ui.dropdown(
        options=list(SCENARIO_PRESETS.keys()) + ["Custom"],
        value="Smart upsell: HTE reversal",
        label="Scenario",
    )
    seed_slider = mo.ui.slider(
        start=0, stop=100, step=1, value=42,
        label="Random seed",
    )

    # Custom fields
    custom_n = mo.ui.number(value=2000, start=500, stop=20000, step=500, label="n_visitors")
    custom_days = mo.ui.number(value=14, start=7, stop=60, step=1, label="duration_days")

    # Preset config table with computed RPV columns
    _preset_table_rows = []
    for _pname, _pcfg in SCENARIO_PRESETS.items():
        for _sname, _scfg in _pcfg["segments"].items():
            _base_conv = _scfg["base_conv"]
            _treat_conv = _base_conv + _scfg["treatment_effect"]
            _aov_mu = _scfg["aov_mu"]
            _aov_sigma = _scfg["aov_sigma"]
            # Lognormal mean: exp(mu + sigma^2/2)
            _expected_aov = float(np.exp(_aov_mu + _aov_sigma**2 / 2))
            _base_rpv = _base_conv * _expected_aov
            _treat_rpv = _treat_conv * _expected_aov
            _rpv_delta = _treat_rpv - _base_rpv
            _preset_table_rows.append(
                f"| {_pname} | {_sname} | {_scfg['pct']:.0%} | "
                f"{_base_conv:.1%} | {_scfg['treatment_effect']:+.3f} | "
                f"${_expected_aov:.2f} | ${_base_rpv:.2f} | "
                f"${_treat_rpv:.2f} ({_rpv_delta:+.2f}) |"
            )
    _preset_table = (
        "| Preset | Segment | Mix % | Base Conv | Effect | E[AOV] | Base RPV | Treat RPV |\n"
        "|--------|---------|-------|-----------|--------|--------|----------|-----------|\n"
        + "\n".join(_preset_table_rows)
    )

    mo.hstack([
        mo.vstack([scenario_dropdown, seed_slider]),
        mo.accordion({
            "Scenario Details": mo.md(_preset_table),
            "Custom Configuration": mo.vstack([custom_n, custom_days]),
        }),
    ])
    return (
        SCENARIO_PRESETS,
        VARIANT_LABELS,
        custom_days,
        custom_n,
        scenario_dropdown,
        seed_slider,
    )


@app.cell
def _(
    SCENARIO_PRESETS,
    VARIANT_LABELS,
    custom_days,
    custom_n,
    mo,
    scenario_dropdown,
    seed_slider,
):
    from pytyche.db import (
        Base as _Base,
        get_engine as _get_engine,
        get_simulation_engine as _get_sim_engine,
    )
    from pytyche.simulation.scenarios import run_simulation_pipeline as _run_sim

    mo.stop(scenario_dropdown.value is None, mo.md("_Select a scenario above._"))

    iter1_seed = seed_slider.value

    if scenario_dropdown.value == "Custom":
        iter1_cfg = {
            "n_visitors": int(custom_n.value),
            "duration_days": int(custom_days.value),
            "segments": {
                "new_visitor": {
                    "pct": 0.55,
                    "base_conv": 0.06,
                    "treatment_effect": 0.02,
                    "aov_mu": 3.8,
                    "aov_sigma": 0.5,
                    "session_propensity": 1.0,
                    "browse_depth": 3.0,
                },
                "returning": {
                    "pct": 0.45,
                    "base_conv": 0.10,
                    "treatment_effect": -0.01,
                    "aov_mu": 4.2,
                    "aov_sigma": 0.5,
                    "session_propensity": 1.5,
                    "browse_depth": 4.0,
                },
            },
            "experiment_id": "sim-prove-loop-custom",
        }
    else:
        iter1_cfg = SCENARIO_PRESETS[scenario_dropdown.value]

    analytics_engine = _get_engine()
    umami_engine = _get_sim_engine()

    print(f"Iter 1 simulation: experiment_id={iter1_cfg['experiment_id']}, "
          f"n={iter1_cfg['n_visitors']}, seed={iter1_seed}")

    experiment_data = _run_sim(
        engine=analytics_engine,
        write_engine=umami_engine,
        experiment_id=iter1_cfg["experiment_id"],
        n_visitors=iter1_cfg["n_visitors"],
        duration_days=iter1_cfg["duration_days"],
        segments=iter1_cfg["segments"],
        seed=iter1_seed,
        cleanup_after=False,
    )

    _total_visitors = sum(v.n_visitors for v in experiment_data.variants)
    _total_rev = sum(v.total_revenue for v in experiment_data.variants if v.total_revenue)
    _overall_rpv = _total_rev / _total_visitors if _total_visitors else 0.0

    print(f"Total visitors: {_total_visitors:,}")
    print(f"Total revenue: ${_total_rev:,.2f}")
    print(f"Overall RPV: ${_overall_rpv:.4f}")

    _variant_rows = []
    for _v in experiment_data.variants:
        _label = VARIANT_LABELS.get(_v.name, _v.name)
        _cr = _v.n_conversions / _v.n_visitors if _v.n_visitors else 0.0
        _rev = _v.total_revenue if _v.total_revenue else 0.0
        _rpv = _rev / _v.n_visitors if _v.n_visitors else 0.0
        _variant_rows.append(
            f"| {_label} | {_v.n_visitors:,} | ${_rpv:.4f} | "
            f"${_rev:,.2f} | {_cr:.2%} |"
        )
        print(f"  {_label} ({_v.name}): {_v.n_visitors} visitors, "
              f"RPV=${_rpv:.4f}, conv={_cr:.2%}")
    _variant_table = "\n".join(_variant_rows)

    # Ground truth accordion
    _gt_rows = []
    if experiment_data.ground_truth:
        for _seg_name, _seg_gt in experiment_data.ground_truth.items():
            if isinstance(_seg_gt, dict) and "treatment_effect" in _seg_gt:
                _gt_rows.append(
                    f"| {_seg_name} | {_seg_gt.get('base_conv', '—')} | "
                    f"{_seg_gt.get('treatment_effect', '—')} |"
                )
    _gt_table = (
        "| Segment | Base Conv | Planted Effect |\n"
        "|---------|-----------|----------------|\n"
        + ("\n".join(_gt_rows) if _gt_rows else "| — | — | — |")
    )

    mo.vstack([
        mo.hstack([
            mo.stat(label="Total Visitors", value=f"{_total_visitors:,}"),
            mo.stat(label="Total Revenue", value=f"${_total_rev:,.2f}"),
            mo.stat(label="Overall RPV", value=f"${_overall_rpv:.4f}"),
        ]),
        mo.md(f"""
    ### Variant Summary

    | Variant | Visitors | RPV | Revenue | Conv Rate |
    |---------|----------|-----|---------|-----------|
    {_variant_table}
        """),
        mo.accordion({"Ground Truth (Planted Effects)": mo.md(_gt_table)}),
    ])
    return analytics_engine, experiment_data, iter1_cfg, iter1_seed, umami_engine


@app.cell
def _(VARIANT_LABELS, experiment_data, mo, np, sa, seed_slider):
    from pytyche.analyze import (
        analyze_from_data as _analyze,
        build_report as _build_report,
        extract_decomposition as _extract_decomposition,
    )
    from pytyche.db import Base as _Base2

    _mem = sa.create_engine("sqlite:///:memory:")
    with _mem.connect() as _conn:
        _conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        _conn.commit()
    _Base2.metadata.create_all(_mem)

    result = _analyze(
        engine=_mem,
        data=experiment_data,
        draws=500,
        tune=300,
        cores=1,
        random_seed=seed_slider.value,
        run_hte=True,
    )
    report = _build_report(result, experiment_data)

    _comp = result.comparisons[0] if result.comparisons else None
    _rec = result.monitoring.recommendation.upper()
    _rec_kind = {"SHIP": "success", "STOP": "danger", "CONTINUE": "warn"}.get(_rec, "info")
    _p_pos = result.monitoring.probability_positive

    # Both % and $ lift
    _lift_pct = float(np.mean(_comp.lift_pct_samples)) if _comp is not None else 0.0
    _lift_dollar = float(np.mean(_comp.lift_dollar_samples)) if _comp is not None else 0.0

    # Overall decomposition: frequency (conversion) vs severity (AOV)
    # Show signed contributions — don't use abs(), which hides cancellation
    _decomp = _extract_decomposition(result.inference_data, "control", "treatment")
    _freq_mean = float(np.mean(_decomp.frequency_lift_samples))
    _sev_mean = float(np.mean(_decomp.severity_lift_samples))
    _freq_label = "lift" if _freq_mean >= 0 else "drag"
    _sev_label = "lift" if _sev_mean >= 0 else "drag"

    print(f"\nIter 1 analysis complete")
    print(f"P(positive): {_p_pos:.1%}")
    print(f"RPV lift: {_lift_pct:+.2f}% (${_lift_dollar:+.4f}/visitor)")
    print(f"Decomposition: conversion {_freq_mean:+.4f} ({_freq_label}), "
          f"AOV {_sev_mean:+.4f} ({_sev_label})")
    print(f"Recommendation: {_rec}")

    # Decomposition narrative — signed contributions reveal cancellation
    _decomp_parts = []
    if _freq_mean >= 0:
        _decomp_parts.append(f"conversion {_freq_label}: **+${_freq_mean:.4f}/visitor**")
    else:
        _decomp_parts.append(f"conversion {_freq_label}: **${_freq_mean:.4f}/visitor**")
    if _sev_mean >= 0:
        _decomp_parts.append(f"AOV {_sev_label}: **+${_sev_mean:.4f}/visitor**")
    else:
        _decomp_parts.append(f"AOV {_sev_label}: **${_sev_mean:.4f}/visitor**")
    _decomp_narrative = (
        f"RPV decomposes into {_decomp_parts[0]} and {_decomp_parts[1]}."
    )

    # Recommendation narrative
    if _rec == "SHIP":
        _rec_narrative = "The evidence supports shipping. Expected loss is minimal."
    elif _rec == "STOP":
        _rec_narrative = "The treatment appears to hurt revenue. Consider stopping."
    else:
        _rec_narrative = (
            "The overall signal is ambiguous — the posterior straddles zero. "
            "But this mixes multiple segments. **Check HTE below** for hidden heterogeneity."
        )

    _detail_rows = []
    for _c in result.comparisons:
        _c_dollar = float(np.mean(_c.lift_dollar_samples))
        _c_pct = float(np.mean(_c.lift_pct_samples))
        _detail_rows.append(
            f"| {VARIANT_LABELS.get(_c.variant_a, _c.variant_a)} vs "
            f"{VARIANT_LABELS.get(_c.variant_b, _c.variant_b)} | "
            f"{_c_pct:+.2f}% | ${_c_dollar:+.4f} | "
            f"[{_c.lift_ci_low:+.4f}, {_c.lift_ci_high:+.4f}] | "
            f"{_c.probability_positive:.1%} |"
        )
    _detail_table = (
        "| Comparison | RPV Lift (%) | RPV Lift ($) | 80% CI | P(positive) |\n"
        "|-----------|-------------|-------------|--------|-------------|\n"
        + "\n".join(_detail_rows)
    )

    mo.vstack([
        mo.hstack([
            mo.stat(label="RPV Lift (%)", value=f"{_lift_pct:+.2f}%"),
            mo.stat(label="RPV Lift ($)", value=f"${_lift_dollar:+.4f}"),
            mo.stat(label="Recommendation", value=_rec),
        ]),
        mo.callout(mo.md(f"**{_rec}** — {_rec_narrative}"), kind=_rec_kind),
        mo.md(f"""
    ### Revenue Decomposition

    {_decomp_narrative}

    ### Overall Comparison Detail

    {_detail_table}
        """),
    ])
    return report, result


@app.cell
def _(mo, result):
    _comp0 = result.comparisons[0] if result.comparisons else None
    mo.stop(_comp0 is None, mo.md("_No comparisons available._"))

    threshold_slider = mo.ui.slider(
        start=-0.50, stop=2.00, step=0.05, value=0.0,
        label="RPV lift threshold ($)",
    )
    threshold_slider
    return (threshold_slider,)


@app.cell
def _(mo, result, threshold_slider):
    from pytyche.viz import ridge_plot as _ridge_plot, threshold_explorer as _threshold_explorer

    _comp0 = result.comparisons[0]

    _ridge_fig = _ridge_plot(
        samples=[_comp0.lift_dollar_samples],
        labels=["Overall RPV Lift ($)"],
    )
    _ridge_fig.update_layout(xaxis_title="RPV Lift ($)")

    _thresh_fig = _threshold_explorer(
        _comp0.lift_dollar_samples,
        initial_threshold=threshold_slider.value,
    )
    _thresh_fig.update_layout(xaxis_title="RPV Lift ($)")

    mo.vstack([
        mo.md("### Overall Posterior — RPV Lift Distribution ($)"),
        mo.hstack([
            mo.ui.plotly(_ridge_fig),
            mo.ui.plotly(_thresh_fig),
        ]),
    ])
    return


@app.cell
def _(experiment_data, mo, np, report, result):
    from pytyche.viz import (
        ridge_plot as _ridge_plot2,
        density_plot as _density_plot,
        decomposition_chart as _decomp_chart,
    )

    mo.stop(
        not report.segments,
        mo.md("_No HTE segments discovered. Try the 'Smart upsell: HTE reversal' scenario._"),
    )

    _comp0 = result.comparisons[0] if result.comparisons else None
    _total_n = sum(v.n_visitors for v in experiment_data.variants)

    # Stacked ridge: overall + per-segment, dollar-denominated
    _all_samples = [_comp0.lift_dollar_samples] if _comp0 else []
    _all_labels = [f"Overall (n={_total_n:,})"]
    for _sc in report.segments:
        _all_samples.append(_sc.comparison.lift_dollar_samples)
        _pct_label = f", {_sc.segment.segment_pct:.0%} of traffic" if _sc.segment.segment_pct else ""
        _all_labels.append(
            f"{_sc.segment.description} (n={_sc.segment.segment_size:,}{_pct_label})"
        )

    _stacked_fig = _ridge_plot2(samples=_all_samples, labels=_all_labels)
    _stacked_fig.update_layout(xaxis_title="RPV Lift ($)")

    # Segment summary table + headless output
    print("\nSegment Posterior Summary:")
    print(f"{'Segment':<20} {'Traffic%':>8} {'n':>6} {'$ Lift':>10} "
          f"{'GATE':>8} {'Stability':>10} {'P(+)':>8}")
    print("-" * 80)

    _seg_rows = []
    for _sc in report.segments:
        _c = _sc.comparison
        _seg = _sc.segment
        _dollar_lift = float(np.mean(_c.lift_dollar_samples))
        _pct_lift = float(np.mean(_c.lift_pct_samples))
        _stab = f"{_seg.stability_score:.2f}" if _seg.stability_score is not None else "—"
        _gate = f"{_seg.gate_estimate:+.4f}" if _seg.gate_estimate else "—"
        _traf = f"{_seg.segment_pct:.0%}" if _seg.segment_pct else "—"

        print(
            f"{_seg.description:<20} {_traf:>8} {_seg.segment_size:>6,} "
            f"${_dollar_lift:>+9.4f} "
            f"{_gate:>8} {_stab:>10} "
            f"{_c.probability_positive:>8.1%}"
        )
        _seg_rows.append(
            f"| {_seg.description} | {_traf} | {_seg.segment_size:,} | "
            f"${_dollar_lift:+.4f} | {_pct_lift:+.2f}% | "
            f"{_gate} | "
            f"[{_c.lift_ci_low:+.4f}, {_c.lift_ci_high:+.4f}] | "
            f"{_c.probability_positive:.1%} | {_stab} |"
        )
    _seg_table = (
        "| Segment | Traffic % | n | Dollar Lift | % Lift | GATE | 80% CI | P(+) | Stability |\n"
        "|---------|-----------|---|-------------|--------|------|--------|------|-----------|\n"
        + "\n".join(_seg_rows)
    )

    # Per-segment drill-down with decomposition narratives
    _sections = {}
    for _sc in report.segments:
        _c = _sc.comparison
        _seg = _sc.segment
        _dfig = _density_plot(
            _c.lift_dollar_samples, label=_seg.description, ci_level=0.80,
        )
        _dfig.update_layout(xaxis_title="RPV Lift ($)")

        _content = [
            mo.md(f"**Feature rules:** `{_seg.feature_rules}`"),
            mo.md(f"**SQL condition:** `{_seg.sql_condition or 'N/A'}`"),
        ]

        # Per-segment decomposition narrative
        if _sc.decomposition is not None:
            _sf = float(np.mean(_sc.decomposition.frequency_lift_samples))
            _ss = float(np.mean(_sc.decomposition.severity_lift_samples))
            _st = abs(_sf) + abs(_ss)
            _sfp = abs(_sf) / _st * 100 if _st > 0 else 50.0
            _ssp = abs(_ss) / _st * 100 if _st > 0 else 50.0
            _content.append(
                mo.md(f"**Decomposition:** ~{_sfp:.0f}% from conversion, ~{_ssp:.0f}% from AOV")
            )
            _dcomp_fig = _decomp_chart(
                _sc.decomposition, title=f"{_seg.description} — Decomposition"
            )
            _content.append(mo.ui.plotly(_dcomp_fig))

        if _seg.stability_score is not None:
            _content.append(
                mo.md(f"**Stability score:** {_seg.stability_score:.2f} (bootstrap consistency)")
            )

        _content.append(mo.ui.plotly(_dfig))
        _sections[_seg.description] = mo.vstack(_content)

    mo.vstack([
        mo.md("### HTE Discovery — Segment Posteriors ($)"),
        mo.ui.plotly(_stacked_fig),
        mo.md(f"""
    ### Segment Posterior Summary

    {_seg_table}
        """),
        mo.md("### Per-Segment Drill-Down"),
        mo.accordion(_sections),
    ])
    return


@app.cell
def _(mo, np, report, result):
    mo.stop(not report.segments, mo.md("_No segments to summarize._"))

    # Best segment: highest expected dollar lift (not P(positive) — E[lift] is what
    # matters for long-run decision-making; P(positive)=99% with E[lift]=$0.01 is worse
    # than P(positive)=85% with E[lift]=$5.00)
    best_segment = max(
        report.segments,
        key=lambda s: float(np.mean(s.comparison.lift_dollar_samples)),
    )
    _best_dollar = float(np.mean(best_segment.comparison.lift_dollar_samples))
    _best_n = best_segment.segment.segment_size
    _best_pp = best_segment.comparison.probability_positive
    _best_traf = f"{best_segment.segment.segment_pct:.0%}" if best_segment.segment.segment_pct else "—"
    _best_sql = best_segment.segment.sql_condition or f"segment_type = '{best_segment.segment.description}'"

    # Worst segment: lowest expected dollar lift
    _worst = min(
        report.segments,
        key=lambda s: float(np.mean(s.comparison.lift_dollar_samples)),
    )
    _worst_dollar = float(np.mean(_worst.comparison.lift_dollar_samples))
    _worst_pp = _worst.comparison.probability_positive
    _worst_name = _worst.segment.description

    # Overall recommendation
    _rec_iter1 = result.monitoring.recommendation.upper()

    print(f"\nIter 1 Conclusions:")
    print(f"  Highest expected lift: {best_segment.segment.description} (n={_best_n:,}, "
          f"E[lift]=${_best_dollar:+.4f}/visitor, P(+)={_best_pp:.1%})")
    print(f"  Lowest expected lift: {_worst_name} (E[lift]=${_worst_dollar:+.4f}/visitor, "
          f"P(+)={_worst_pp:.1%})")
    print(f"  SQL: {_best_sql}")

    # --- Data-conditional narratives ---

    # Headline: characterize the spread across segments
    if _worst_dollar < 0 and _best_dollar > 0:
        _headline = "**Effects reverse across segments** — treatment helps some visitors and hurts others."
    elif _worst_dollar >= 0 and _best_dollar > 0:
        _headline = "**Treatment is positive across segments**, but effect strength varies."
    else:
        _headline = "**Mixed or negative effects across segments.**"

    # Best segment narrative (selected by highest expected dollar lift)
    _best_narrative = (
        f"**Highest expected lift:** `{best_segment.segment.description}` ({_best_traf} of traffic) — "
        f"E[lift] = **${_best_dollar:+.2f}/visitor**, P(positive) = {_best_pp:.1%}."
    )

    # Worst segment narrative — conditional on sign
    if _worst_dollar < 0:
        _worst_label = "Negative signal"
        _worst_detail = "Treatment hurts this segment."
    elif _worst_pp < 0.5:
        _worst_label = "Uncertain segment"
        _worst_detail = "Posterior leans negative despite positive mean lift."
    else:
        _worst_label = "Weakest segment"
        _worst_detail = "Effect is positive but weaker than best segment."

    _worst_narrative = (
        f"**{_worst_label}:** `{_worst_name}` — **${_worst_dollar:+.2f}/visitor**, "
        f"P(positive) = {_worst_pp:.1%}. {_worst_detail}"
    )

    # Recommendation: conditional on whether there's a real negative segment to suppress
    if _worst_dollar < 0:
        _rec_narrative = (
            f"**Recommendation:** Run a focused follow-up — suppress Smart upsell for `{_worst_name}` "
            f"(where it hurts), keep it for all other segments."
        )
    else:
        _rec_narrative = (
            f"**Recommendation:** All segments benefit. Consider shipping to all, "
            f"or run a replication to confirm."
        )

    mo.callout(
        mo.md(f"""
    ### Iteration 1 Conclusions

    {_headline}

    {_best_narrative}

    {_worst_narrative}

    {_rec_narrative}

    **Targeting SQL:**
    ```sql
    {_best_sql}
    ```
    """),
        kind="success",
    )
    return (best_segment,)


@app.cell
def _(best_segment, experiment_data, mo):
    import tempfile as _tempfile
    from pathlib import Path as _Path
    from pytyche.segments.register import (
        register_segment as _register_seg,
        SegmentRegistryConflictError as _ConflictError,
    )

    _tmp_dir = _tempfile.mkdtemp(prefix="prove_loop_reg_")

    try:
        _yaml_path = _register_seg(
            best_segment.segment,
            experiment_data.experiment_id,
            _Path(_tmp_dir),
        )
        _yaml_contents = _yaml_path.read_text()

        print(f"\nRegistered segment: {_yaml_path}")
        print(_yaml_contents)

        mo.callout(
            mo.md(f"""
### Segment Registration

The best segment has been written to the registry:

**Path:** `{_yaml_path.name}`

```yaml
{_yaml_contents}
```

In production, this YAML file would be committed to the `segments/definitions/`
directory in git. The dbt publish pipeline picks it up automatically on the next
`dbt run` — no manual wiring required.
"""),
            kind="info",
        )
    except _ConflictError as _e:
        mo.callout(
            mo.md(f"**Segment already registered:** {_e}"),
            kind="warn",
        )
    return ()


@app.cell
def _(experiment_data, iter1_cfg, mo, np, report, result):
    import pandas as pd
    from pytyche.iteration import build_iteration_config as _build_iter_cfg

    # Decide suppression from per-config-segment CATE means.
    # In production, leaf-level suppression is possible via the segment registry
    # (feature_rules → SQL → assignable_attributes). But this simulation's iteration
    # mechanism (build_iteration_config + generate_segment_experiment) operates at
    # the config-segment level, so per-segment mean CATE is the right statistic here.
    _combined = pd.concat([v.visitors for v in experiment_data.variants], ignore_index=True)
    _cate_all = result.hte_cate_all
    assert _cate_all is not None, "HTE was not run — no CATE predictions available"
    assert len(_cate_all) == len(_combined), "CATE array / visitor DataFrame alignment mismatch"
    assert "segment" in _combined.columns, "experiment data must have 'segment' column"

    _suppress_keys = []
    _posterior_by_key: dict[str, float] = {}
    for _name in iter1_cfg["segments"]:
        _mask = (_combined["segment"] == _name).values
        if _mask.any():
            _seg_cate_mean = float(np.mean(_cate_all[_mask]))
            _posterior_by_key[_name] = _seg_cate_mean
            if _seg_cate_mean < 0:
                _suppress_keys.append(_name)

    iter2_config = _build_iter_cfg(iter1_cfg, _suppress_keys, "sim-prove-loop-iter2")

    _total_n = iter2_config["n_visitors"]
    _suppressed = _suppress_keys

    # Check for planted negatives that the posterior missed
    _config_negative = [
        name for name, seg in iter1_cfg["segments"].items()
        if seg["treatment_effect"] < 0
    ]
    _missed_negative = [
        name for name in _config_negative
        if name not in _suppress_keys
    ]

    if _suppressed:
        _suppressed_str = ", ".join(f"`{s}`" for s in _suppressed)
        print(f"\nPivot: fresh {_total_n:,}-visitor sample from the same population. "
              f"Treatment suppressed for {_suppressed_str}; "
              f"they see Standard recs in both arms.")
    elif _missed_negative:
        _missed_str = ", ".join(f"`{s}`" for s in _missed_negative)
        print(f"\nPosterior did not detect negative effects for {_missed_str} "
              f"(true effect is negative). No suppression triggered — "
              f"iteration 2 replicates iteration 1.")
    else:
        print(f"\nAll segments estimated positive — no suppression needed. "
              f"Iteration 2 replicates iteration 1 as confirmation.")

    # Build segment mix table with posterior estimates for transparency
    _mix_rows = []
    for _name, _seg in iter1_cfg["segments"].items():
        _te_true = _seg["treatment_effect"]
        _te_iter2 = iter2_config["segments"][_name]["treatment_effect"]
        _post_est = _posterior_by_key.get(_name)
        _post_str = f"{_post_est:+.4f}" if _post_est is not None else "—"
        _mix_rows.append(
            f"| `{_name}` | {_seg['pct']:.0%} | {_te_true:+.3f} | {_post_str} | {_te_iter2:+.3f} |"
        )
    _mix_table = "\n".join(_mix_rows)

    if _suppressed:
        _suppressed_str = ", ".join(f"`{s}`" for s in _suppressed)
        _iter2_headline = (
            f"The posterior analysis estimated **negative lift** for {_suppressed_str}. "
            f"The smart move isn't to ship or kill — it's to **suppress the drag**."
        )
        _iter2_mechanism = (
            "**Why this works:** The loop doesn't create signal — it removes drag. By suppressing "
            "the treatment for segments where the posterior estimates harm, the overall lift should "
            "improve because positive and negative effects no longer cancel out."
        )
        _iter2_prediction = (
            "**Prediction:** Overall RPV lift will increase. The negative drag that pulled iter 1's "
            "lift toward zero will be eliminated, and the decision will become confident."
        )
    elif _missed_negative:
        _missed_str = ", ".join(f"`{s}`" for s in _missed_negative)
        _iter2_headline = (
            f"The posterior **failed to detect** the planted negative effects for {_missed_str}. "
            f"With this sample size, the signal was too small relative to noise. "
            f"Iteration 2 is an exact replication — no treatment strategy change."
        )
        _iter2_mechanism = (
            "**Why this happened:** Small negative effects (e.g., −1.2pp on conversion) require "
            "large samples to detect reliably. The per-segment posterior was too wide to confidently "
            "estimate the sign. This is the analysis being honest about its uncertainty — not a bug."
        )
        _iter2_prediction = (
            "**Prediction:** Iteration 2 results will closely match iteration 1. "
            "To demonstrate the full suppression loop, increase `n_visitors` or "
            "widen the planted negative effect."
        )
    else:
        _iter2_headline = (
            "All posterior estimates are positive — no drag to suppress. "
            "Iteration 2 delivers the same treatment to all segments as confirmation."
        )
        _iter2_mechanism = (
            "**Why this is still useful:** When the analysis finds no harm, the right business "
            "decision is to ship to everyone. Iteration 2 serves as independent confirmation "
            "with the same traffic budget."
        )
        _iter2_prediction = (
            "**Prediction:** Iteration 2 results should closely match iteration 1. "
            "The posterior will be similar — this is expected, not a failure."
        )

    _act3_title = "Act 3: Targeted Treatment Delivery" if _suppressed else "Act 3: Replication Run"

    mo.callout(
        mo.md(f"""
    ### {_act3_title}

    {_iter2_headline}

    **Same population distribution. Independent sample. {"Different treatment strategy." if _suppressed else "Same treatment strategy."}**
    {"Negatively-affected segments see Standard recs in both arms." if _suppressed else ""}

    | Parameter | Iteration 1 | Iteration 2 |
    |-----------|-------------|-------------|
    | n_visitors | {_total_n:,} | {_total_n:,} |
    | Segment mix | Same | Same |
    | Treatment in control arm | Standard recs | Standard recs |
    | Treatment in treatment arm | Smart upsell (all) | {"Smart upsell (excl. " + ", ".join(f"`{s}`" for s in _suppressed) + ")" if _suppressed else "Smart upsell (all)"} |
    | experiment_id | `sim-prove-loop` | `sim-prove-loop-iter2` |

    **Per-segment effects (true vs. discovered):**

    | Segment | Mix | True effect | Posterior E[lift] | Iter 2 effect |
    |---------|-----|-------------|-------------------|---------------|
    {_mix_table}

    {_iter2_mechanism}

    {_iter2_prediction}
    """),
        kind="warn",
    )
    return (iter2_config, _suppressed)


@app.cell
def _(VARIANT_LABELS, analytics_engine, iter1_seed, iter2_config, mo, umami_engine):
    from pytyche.simulation.scenarios import run_simulation_pipeline as _run_sim2

    print(f"\nIter 2 simulation: {iter2_config['experiment_id']}")

    experiment_data_2 = _run_sim2(
        engine=analytics_engine,
        write_engine=umami_engine,
        experiment_id=iter2_config["experiment_id"],
        n_visitors=iter2_config["n_visitors"],
        duration_days=iter2_config["duration_days"],
        segments=iter2_config["segments"],
        seed=iter1_seed + 1,
        cleanup_after=False,
    )

    _total2 = sum(v.n_visitors for v in experiment_data_2.variants)
    _rev2 = sum(v.total_revenue for v in experiment_data_2.variants if v.total_revenue)
    _rpv2 = _rev2 / _total2 if _total2 else 0.0

    print(f"Total visitors: {_total2:,}")
    print(f"Total revenue: ${_rev2:,.2f}")
    print(f"Overall RPV: ${_rpv2:.4f}")

    _v2_rows = []
    for _v in experiment_data_2.variants:
        _label = VARIANT_LABELS.get(_v.name, _v.name)
        _cr = _v.n_conversions / _v.n_visitors if _v.n_visitors else 0.0
        _rev = _v.total_revenue if _v.total_revenue else 0.0
        _rpv = _rev / _v.n_visitors if _v.n_visitors else 0.0
        _v2_rows.append(
            f"| {_label} | {_v.n_visitors:,} | ${_rpv:.4f} | "
            f"${_rev:,.2f} | {_cr:.2%} |"
        )
        print(f"  {_label} ({_v.name}): {_v.n_visitors} visitors, "
              f"RPV=${_rpv:.4f}, conv={_cr:.2%}")
    _v2_table = "\n".join(_v2_rows)

    mo.vstack([
        mo.md("### Iteration 2 — Targeted Simulation"),
        mo.hstack([
            mo.stat(label="Total Visitors", value=f"{_total2:,}"),
            mo.stat(label="Total Revenue", value=f"${_rev2:,.2f}"),
            mo.stat(label="Overall RPV", value=f"${_rpv2:.4f}"),
        ]),
        mo.md(f"""
    | Variant | Visitors | RPV | Revenue | Conv Rate |
    |---------|----------|-----|---------|-----------|
    {_v2_table}
        """),
    ])
    return (experiment_data_2,)


@app.cell
def _(VARIANT_LABELS, experiment_data_2, iter1_seed, mo, np, sa):
    from pytyche.analyze import (
        analyze_from_data as _analyze2,
        build_report as _build_report2,
        extract_decomposition as _extract_decomp2,
    )
    from pytyche.db import Base as _Base3

    _mem2 = sa.create_engine("sqlite:///:memory:")
    with _mem2.connect() as _conn2:
        _conn2.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        _conn2.commit()
    _Base3.metadata.create_all(_mem2)

    result_2 = _analyze2(
        engine=_mem2,
        data=experiment_data_2,
        draws=500,
        tune=300,
        cores=1,
        random_seed=iter1_seed + 1,
        run_hte=True,
    )

    _comp2 = result_2.comparisons[0] if result_2.comparisons else None
    _rec2 = result_2.monitoring.recommendation.upper()
    _rec2_kind = {"SHIP": "success", "STOP": "danger", "CONTINUE": "warn"}.get(_rec2, "info")
    _p_pos2 = result_2.monitoring.probability_positive
    _lift_pct2 = float(np.mean(_comp2.lift_pct_samples)) if _comp2 is not None else 0.0
    _lift_dollar2 = float(np.mean(_comp2.lift_dollar_samples)) if _comp2 is not None else 0.0

    # Decomposition
    _decomp2 = _extract_decomp2(result_2.inference_data, "control", "treatment")
    _freq2 = float(np.mean(_decomp2.frequency_lift_samples))
    _sev2 = float(np.mean(_decomp2.severity_lift_samples))
    _total_d2 = abs(_freq2) + abs(_sev2)
    _freq_pct2 = abs(_freq2) / _total_d2 * 100 if _total_d2 > 0 else 50.0
    _sev_pct2 = abs(_sev2) / _total_d2 * 100 if _total_d2 > 0 else 50.0

    print(f"\nIter 2 analysis complete")
    print(f"P(positive): {_p_pos2:.1%}")
    print(f"RPV lift: {_lift_pct2:+.2f}% (${_lift_dollar2:+.4f}/visitor)")
    print(f"Decomposition: ~{_freq_pct2:.0f}% conversion, ~{_sev_pct2:.0f}% AOV")
    print(f"Recommendation: {_rec2}")

    _d2_rows = []
    for _c in result_2.comparisons:
        _c_dollar = float(np.mean(_c.lift_dollar_samples))
        _c_pct = float(np.mean(_c.lift_pct_samples))
        _d2_rows.append(
            f"| {VARIANT_LABELS.get(_c.variant_a, _c.variant_a)} vs "
            f"{VARIANT_LABELS.get(_c.variant_b, _c.variant_b)} | "
            f"{_c_pct:+.2f}% | ${_c_dollar:+.4f} | "
            f"[{_c.lift_ci_low:+.4f}, {_c.lift_ci_high:+.4f}] | "
            f"{_c.probability_positive:.1%} |"
        )
    _d2_table = (
        "| Comparison | RPV Lift (%) | RPV Lift ($) | 80% CI | P(positive) |\n"
        "|-----------|-------------|-------------|--------|-------------|\n"
        + "\n".join(_d2_rows)
    )

    mo.vstack([
        mo.md("### Iteration 2 — Analysis"),
        mo.hstack([
            mo.stat(label="RPV Lift (%)", value=f"{_lift_pct2:+.2f}%"),
            mo.stat(label="RPV Lift ($)", value=f"${_lift_dollar2:+.4f}"),
            mo.stat(label="Recommendation", value=_rec2),
        ]),
        mo.callout(
            mo.md(f"**{_rec2}** — ~{_freq_pct2:.0f}% from conversion, ~{_sev_pct2:.0f}% from AOV"),
            kind=_rec2_kind,
        ),
        mo.md(f"""
    ### Iteration 2 Comparison Detail

    {_d2_table}
        """),
    ])
    return (result_2,)


@app.cell
def _(experiment_data, experiment_data_2, mo, np, result, result_2):
    from pytyche.iteration import compare_iterations as _compare_iterations
    from pytyche.viz import (
        ridge_plot as _ridge_plot3,
        quantile_dotplot as _qdotplot,
    )

    # Apples-to-apples: both are overall (full population) comparisons
    _comp1_overall = result.comparisons[0] if result.comparisons else None
    _comp2_overall = result_2.comparisons[0] if result_2.comparisons else None
    mo.stop(
        _comp1_overall is None or _comp2_overall is None,
        mo.md("_Comparisons not available._"),
    )

    _iter1_total_n = sum(v.n_visitors for v in experiment_data.variants)
    _iter2_total_n = sum(v.n_visitors for v in experiment_data_2.variants)

    # Structured comparison via iteration module
    iteration_comparison = _compare_iterations(result, result_2)

    el_change_pct = (
        (iteration_comparison.expected_loss_2 - iteration_comparison.expected_loss_1)
        / iteration_comparison.expected_loss_1 * 100
        if iteration_comparison.expected_loss_1 > 0 else 0.0
    )

    print(f"\nIteration comparison (both on full population):")
    print(f"  Iter 1 (all visitors, n={_iter1_total_n:,}): "
          f"$ lift=${iteration_comparison.lift_1:+.4f}, "
          f"$ CI=[${_comp1_overall.lift_ci_low:+.4f}, ${_comp1_overall.lift_ci_high:+.4f}]")
    print(f"  Iter 2 (targeted treatment, n={_iter2_total_n:,}): "
          f"$ lift=${iteration_comparison.lift_2:+.4f}, "
          f"$ CI=[${_comp2_overall.lift_ci_low:+.4f}, ${_comp2_overall.lift_ci_high:+.4f}]")
    print(f"  Lift improvement: ${iteration_comparison.lift_delta:+.4f}/visitor")
    print(f"  Dollar CI width change: {iteration_comparison.ci_width_change_pct:+.1f}%")
    print(f"  Expected loss change: {el_change_pct:+.1f}%")

    # Side-by-side ridge plot — dollar-denominated, both on full population
    _compare_fig = _ridge_plot3(
        samples=[_comp1_overall.lift_dollar_samples, _comp2_overall.lift_dollar_samples],
        labels=[
            f"Iter 1: all visitors (n={_iter1_total_n:,})",
            f"Iter 2: targeted treatment (n={_iter2_total_n:,})",
        ],
    )
    _compare_fig.update_layout(xaxis_title="RPV Lift ($)")

    # Quantile dotplot for iter 2 — dollar threshold
    n_above_iter2 = int(
        np.sum(_comp2_overall.lift_dollar_samples > 0)
        / len(_comp2_overall.lift_dollar_samples) * 100
    )
    _dot_fig = _qdotplot(_comp2_overall.lift_dollar_samples, n_dots=100, threshold=0.0)
    _dot_fig.update_layout(xaxis_title="RPV Lift ($)")

    print(f"  Quantile dotplot iter 2: ~{n_above_iter2} of 100 dots above zero")

    _cmp_table = f"""
    | Metric | Iter 1: all visitors | Iter 2: targeted treatment | Change |
    |--------|---------------------|---------------------------|--------|
    | Sample size | {_iter1_total_n:,} | {_iter2_total_n:,} | same |
    | Population | Full | Full | same |
    | RPV Lift ($) | ${iteration_comparison.lift_1:+.4f} | ${iteration_comparison.lift_2:+.4f} | **${iteration_comparison.lift_delta:+.4f}** |
    | P(positive) | {_comp1_overall.probability_positive:.1%} | {_comp2_overall.probability_positive:.1%} | — |
    | Dollar 80% CI | [${_comp1_overall.lift_ci_low:+.4f}, ${_comp1_overall.lift_ci_high:+.4f}] | [${_comp2_overall.lift_ci_low:+.4f}, ${_comp2_overall.lift_ci_high:+.4f}] | — |
    | Dollar CI width | ${iteration_comparison.ci_width_1:.4f} | ${iteration_comparison.ci_width_2:.4f} | **{iteration_comparison.ci_width_change_pct:+.1f}%** |
    | Expected loss | {iteration_comparison.expected_loss_1:.4f} | {iteration_comparison.expected_loss_2:.4f} | **{el_change_pct:+.1f}%** |
    """

    mo.vstack([
        mo.md("### The Loop Proof — Iteration Comparison"),
        mo.ui.plotly(_compare_fig),
        mo.md(f"### Quantile Dotplot — Iteration 2\n\n**~{n_above_iter2} of 100 dots above zero**"),
        mo.ui.plotly(_dot_fig),
        mo.md(f"### Quantitative Comparison\n{_cmp_table}"),
    ])
    return (
        el_change_pct,
        iteration_comparison,
        n_above_iter2,
    )


@app.cell
def _(
    _suppressed,
    el_change_pct,
    experiment_data_2,
    iteration_comparison,
    mo,
    n_above_iter2,
    result_2,
):
    _rec_final = result_2.monitoring.recommendation.upper()
    _iter2_n = sum(v.n_visitors for v in experiment_data_2.variants)

    # Business projection: monthly revenue impact based on cleaner lift estimate
    _monthly_visitors = 10000
    _monthly_revenue_impact = iteration_comparison.lift_2 * _monthly_visitors

    # Narrative must be conditioned on whether suppression actually occurred,
    # not on whether lift happened to improve (which can be noise).
    _did_suppress = len(_suppressed) > 0
    _improved = iteration_comparison.lift_delta > 0

    if _did_suppress and _improved:
        _suppressed_str = ", ".join(f"`{s}`" for s in _suppressed)
        _dynamics = (
            f"Iteration 1's overall lift was **${iteration_comparison.lift_1:+.2f}/visitor** — "
            f"positive and negative effects partially cancelling. By suppressing the treatment "
            f"for {_suppressed_str}, iteration 2 achieves "
            f"**${iteration_comparison.lift_2:+.2f}/visitor** — a "
            f"**${iteration_comparison.lift_delta:+.2f}/visitor improvement** from the same traffic budget."
        )
        _mechanism = (
            f"**The mechanism:** The loop removes drag by targeting treatment where it helps. "
            f"In iteration 1, negative segments diluted the overall lift. "
            f"In iteration 2, {_iter2_n:,} independently sampled visitors arrive, but suppressed "
            f"segments see Standard recs in both arms — dilution is eliminated."
        )
    elif _did_suppress and not _improved:
        _suppressed_str = ", ".join(f"`{s}`" for s in _suppressed)
        _dynamics = (
            f"Iteration 1's overall lift was **${iteration_comparison.lift_1:+.2f}/visitor**. "
            f"After suppressing {_suppressed_str}, iteration 2 achieved "
            f"**${iteration_comparison.lift_2:+.2f}/visitor** "
            f"(**${iteration_comparison.lift_delta:+.2f}/visitor** change)."
        )
        _mechanism = (
            f"**Note:** Suppression was applied but did not improve lift in this run. "
            f"This can happen when the suppressed segment's negative effect was small "
            f"relative to sampling noise, or when iteration 2's independent sample "
            f"happened to draw less favorable visitors."
        )
    else:
        # No suppression — replication run. Any difference is sampling noise.
        _dynamics = (
            f"Iteration 1's overall lift was **${iteration_comparison.lift_1:+.2f}/visitor**. "
            f"Iteration 2 (same treatment strategy) achieved "
            f"**${iteration_comparison.lift_2:+.2f}/visitor** "
            f"(**${iteration_comparison.lift_delta:+.2f}/visitor** change). "
            f"No segments were suppressed, so this difference is sampling variability."
        )
        _mechanism = (
            f"**Note:** No suppression was triggered — all posterior estimates were positive "
            f"(or negative effects were too small to detect). Iteration 2 is an independent "
            f"replication with the same treatment strategy. Any lift difference reflects "
            f"sampling noise, not a strategy change."
        )

    _strategy_label = "Different treatment strategy." if _did_suppress else "Same treatment strategy."
    _iter2_col_header = "Iter 2: targeted treatment" if _did_suppress else "Iter 2: replication"

    mo.callout(
        mo.md(f"""
    ### Loop Proof Complete

    **Same population distribution. Same traffic budget. {_strategy_label}**

    {_dynamics}

    | Metric | Iter 1: all visitors | {_iter2_col_header} | {"Improvement" if _did_suppress else "Change"} |
    |--------|---------------------|--------------------------|-------------|
    | RPV Lift ($) | ${iteration_comparison.lift_1:+.4f} | ${iteration_comparison.lift_2:+.4f} | **${iteration_comparison.lift_delta:+.4f}** |
    | Dollar CI width | ${iteration_comparison.ci_width_1:.4f} | ${iteration_comparison.ci_width_2:.4f} | **{iteration_comparison.ci_width_change_pct:+.1f}%** |
    | Expected loss | {iteration_comparison.expected_loss_1:.4f} | {iteration_comparison.expected_loss_2:.4f} | **{el_change_pct:+.1f}%** |
    | Dots above zero | — | {n_above_iter2}/100 | — |

    {_mechanism}

    **Dollar impact:** At {_monthly_visitors:,} visitors/month,
    the ${iteration_comparison.lift_2:+.2f}/visitor lift translates to
    **${_monthly_revenue_impact:+,.0f}/month** in incremental revenue.

    **Final decision:** {_rec_final}
    """),
        kind="success",
    )
    return


# ---------------------------------------------------------------------------
# Cell: JSON summary (machine-readable output for headless validation)
# ---------------------------------------------------------------------------


@app.cell
def _(iteration_comparison, experiment_data, experiment_data_2):
    import dataclasses as _dc
    import json as _json
    from pathlib import Path as _JsonPath

    _summary = {
        "version": 1,
        "experiment_id_1": experiment_data.experiment_id,
        "experiment_id_2": experiment_data_2.experiment_id,
        "comparison": _dc.asdict(iteration_comparison),
    }

    _out = _JsonPath("/tmp/prove_loop_summary.json")
    _out.write_text(_json.dumps(_summary, indent=2))
    print(f"Loop summary written to {_out}")
    return


@app.cell
def _(mo, np, sa):
    from pytyche.analyze import analyze_from_data as _analyze3
    from pytyche.db import (
        Base as _Base4,
        get_engine as _get_engine3,
        get_simulation_engine as _get_sim3,
    )
    from pytyche.simulation.scenarios import run_simulation_pipeline as _run_sim3

    _real_segs = {
        "new": {
            "pct": 0.70,
            "base_conv": 0.04,
            "treatment_effect": 0.005,
            "aov_mu": 4.0,
            "aov_sigma": 0.6,
            "session_propensity": 1.2,
            "browse_depth": 3.0,
        },
        "returning": {
            "pct": 0.30,
            "base_conv": 0.08,
            "treatment_effect": 0.008,
            "aov_mu": 4.0,
            "aov_sigma": 0.6,
            "session_propensity": 1.5,
            "browse_depth": 4.0,
        },
    }

    _real_engine = _get_engine3()
    _real_umami = _get_sim3()

    print(f"\n{'=' * 60}")
    print("ACT 5: HONEST UNCERTAINTY")
    print(f"{'=' * 60}")
    print("n=5000, effects: +0.5pp (new), +0.8pp (returning)")

    realistic_data = _run_sim3(
        engine=_real_engine,
        write_engine=_real_umami,
        experiment_id="sim-prove-loop-realistic-v2",
        n_visitors=5000,
        duration_days=14,
        segments=_real_segs,
        seed=99,
        cleanup_after=False,
    )

    for _v in realistic_data.variants:
        _cr = _v.n_conversions / _v.n_visitors if _v.n_visitors else 0.0
        _rpv = _v.total_revenue / _v.n_visitors if _v.n_visitors and _v.total_revenue else 0.0
        print(f"  {_v.name}: {_v.n_visitors} visitors, conv={_cr:.2%}, RPV=${_rpv:.4f}")

    _rmem = sa.create_engine("sqlite:///:memory:")
    with _rmem.connect() as _rc:
        _rc.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        _rc.commit()
    _Base4.metadata.create_all(_rmem)

    realistic_result = _analyze3(
        engine=_rmem,
        data=realistic_data,
        draws=1000,
        tune=500,
        cores=1,
        random_seed=99,
    )

    _real_comp = realistic_result.comparisons[0] if realistic_result.comparisons else None
    _real_pp = realistic_result.monitoring.probability_positive
    _real_rec = realistic_result.monitoring.recommendation.upper()
    _real_lift_pct = float(np.mean(_real_comp.lift_pct_samples)) if _real_comp is not None else 0.0
    _real_lift_dollar = float(np.mean(_real_comp.lift_dollar_samples)) if _real_comp is not None else 0.0

    print(f"\nRealistic result:")
    print(f"  P(positive): {_real_pp:.1%}")
    print(f"  RPV lift: {_real_lift_pct:+.2f}% (${_real_lift_dollar:+.4f}/visitor)")
    if _real_comp:
        _real_dollar_ci_low = float(np.quantile(_real_comp.lift_dollar_samples, 0.10))
        _real_dollar_ci_high = float(np.quantile(_real_comp.lift_dollar_samples, 0.90))
        print(f"  Dollar 80% CI: [${_real_dollar_ci_low:+.4f}, ${_real_dollar_ci_high:+.4f}]")
    print(f"  Recommendation: {_real_rec}")
    if _real_pp > 0.99:
        print(f"  WARNING: P(positive)={_real_pp:.1%} unexpectedly high for a small effect.")
    else:
        print(f"  OK: P(positive)={_real_pp:.1%} — appropriate uncertainty.")

    _real_kind = {"SHIP": "success", "STOP": "danger", "CONTINUE": "warn"}.get(_real_rec, "info")

    _real_rows = []
    for _rc2 in realistic_result.comparisons:
        _rc2_dollar = float(np.mean(_rc2.lift_dollar_samples))
        _rc2_pct = float(np.mean(_rc2.lift_pct_samples))
        _real_rows.append(
            f"| {_rc2.variant_a} vs {_rc2.variant_b} | "
            f"{_rc2_pct:+.2f}% | ${_rc2_dollar:+.4f} | "
            f"[{_rc2.lift_ci_low:+.4f}, {_rc2.lift_ci_high:+.4f}] | "
            f"{_rc2.probability_positive:.1%} |"
        )
    _real_table = (
        "| Comparison | RPV Lift (%) | RPV Lift ($) | 80% CI | P(positive) |\n"
        "|-----------|-------------|-------------|--------|-------------|\n"
        + "\n".join(_real_rows)
    )

    mo.vstack([
        mo.callout(
            mo.md("""
    ### Act 5: Honest Uncertainty

    The demo above uses **planted effects of 25-40%** relative lift — far larger
    than real e-commerce experiments. Real A/B tests typically see **+0.5-2
    percentage points** of absolute lift on conversion rates.

    This section shows what the framework looks like when it **doesn't have
    a clear answer**. The simulation uses n=5,000 visitors with small additive
    effects (+0.005 and +0.008 on conversion rate).
            """),
            kind="warn",
        ),
        mo.hstack([
            mo.stat(label="P(positive)", value=f"{_real_pp:.1%}"),
            mo.stat(label="RPV Lift ($)", value=f"${_real_lift_dollar:+.4f}"),
            mo.stat(label="Recommendation", value=_real_rec),
        ]),
        mo.callout(mo.md(f"**{_real_rec}**"), kind=_real_kind),
        mo.md(f"\n{_real_table}"),
    ])
    return (realistic_result,)


@app.cell
def _(mo, np, realistic_result):
    from pytyche.viz import (
        ridge_plot as _ridge_plot4,
        quantile_dotplot as _qdotplot2,
    )

    _real_comp = realistic_result.comparisons[0] if realistic_result.comparisons else None
    mo.stop(_real_comp is None, mo.md("_No realistic comparison available._"))

    # Dollar-denominated
    _dollar_ci_low = float(np.quantile(_real_comp.lift_dollar_samples, 0.10))
    _dollar_ci_high = float(np.quantile(_real_comp.lift_dollar_samples, 0.90))

    n_above_realistic = int(
        np.sum(_real_comp.lift_dollar_samples > 0) / len(_real_comp.lift_dollar_samples) * 100
    )

    print(f"\nRealistic viz: ~{n_above_realistic} of 100 dots above zero")
    print(f"  Dollar 80% CI: [${_dollar_ci_low:+.4f}, ${_dollar_ci_high:+.4f}]")

    _real_ridge = _ridge_plot4(
        samples=[_real_comp.lift_dollar_samples],
        labels=["Realistic scenario (n=5,000)"],
    )
    _real_ridge.update_layout(xaxis_title="RPV Lift ($)")

    _real_dots = _qdotplot2(_real_comp.lift_dollar_samples, n_dots=100, threshold=0.0)
    _real_dots.update_layout(xaxis_title="RPV Lift ($)")

    mo.vstack([
        mo.md("### Realistic Scenario — Posterior Visualization ($)"),
        mo.md(
            f"**{n_above_realistic} of 100 dots above zero** — "
            f"the 80% CI is [${_dollar_ci_low:.2f}, ${_dollar_ci_high:.2f}] — "
            f"that spans zero"
        ),
        mo.hstack([
            mo.ui.plotly(_real_ridge),
            mo.ui.plotly(_real_dots),
        ]),
    ])
    return (n_above_realistic,)


@app.cell
def _(mo, n_above_realistic, np, realistic_result):
    _real_pp = realistic_result.monitoring.probability_positive
    _real_rec = realistic_result.monitoring.recommendation

    _real_comp = realistic_result.comparisons[0] if realistic_result.comparisons else None
    _real_dollar_lift = float(np.mean(_real_comp.lift_dollar_samples)) if _real_comp else 0.0
    _dollar_ci_low = float(np.quantile(_real_comp.lift_dollar_samples, 0.10)) if _real_comp else 0.0
    _dollar_ci_high = float(np.quantile(_real_comp.lift_dollar_samples, 0.90)) if _real_comp else 0.0

    mo.callout(
        mo.md(f"""
    ### What You Just Saw

    **P(positive) = {_real_pp:.1%}. Recommendation: {_real_rec.upper()}.**
    The 80% CI is [${_dollar_ci_low:.2f}, ${_dollar_ci_high:.2f}] — that spans zero.
    Approximately {n_above_realistic} of 100 probability mass units sit above zero.
    That's not a confident shipping decision.

    **This is what honest uncertainty looks like.** The framework did not false-positive.
    It did not force a decision where none was warranted. It said "{_real_rec}" because
    the evidence is genuinely ambiguous.

    ### The Big Picture

    The virtuous loop compounds this honest uncertainty into confident decisions:

    1. **Discover** — broad experiment reveals *where* effects concentrate (HTE)
    2. **Target** — suppress treatment for non-responsive segments
    3. **Measure** — same visitors, cleaner signal, higher overall lift
    4. **Decide** — from ambiguous to confident, without inflating Type I error

    A single large experiment with mixed effects produces wide posteriors.
    A sequence of targeted experiments — each informed by the last — produces
    actionable decisions with the same total sample size.

    **The loop doesn't create signal that isn't there.
    It removes drag by suppressing treatment where it hurts.**
    """),
        kind="info",
    )
    return


if __name__ == "__main__":
    app.run()
