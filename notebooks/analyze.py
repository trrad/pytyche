"""PyTyche Analysis Workbench — operator notebook for experiment diagnostics."""

import marimo

__generated_with = "0.20.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import arviz as az
    import sqlalchemy as sa

    from pytyche.analyze import analyze_from_data
    from pytyche.comparison import compare_variants
    from pytyche.contracts import AnalysisResult, ExperimentData
    from pytyche.data import load_experiment
    from pytyche.db import get_engine, get_simulation_engine
    from pytyche.messaging import (
        describe_confidence,
        describe_lift,
        describe_recommendation,
        format_ci,
    )
    from pytyche.models.router import select_model
    from pytyche.sequential import monitoring_recommendation
    from pytyche.generators import make_binary_experiment, make_revenue_experiment
    from pytyche.simulation.scenarios import run_simulation_pipeline

    return (
        analyze_from_data,
        az,
        describe_confidence,
        describe_lift,
        describe_recommendation,
        format_ci,
        get_engine,
        get_simulation_engine,
        load_experiment,
        make_binary_experiment,
        make_revenue_experiment,
        mo,
        monitoring_recommendation,
        np,
        run_simulation_pipeline,
        sa,
        select_model,
    )


@app.cell
def _(mo):
    data_source = mo.ui.dropdown(
        options=["synthetic_binary", "synthetic_revenue", "simulated_pipeline", "live"],
        value="synthetic_binary",
        label="Data source",
    )
    experiment_id_input = mo.ui.text(
        value="cta-copy-v1",
        label="Experiment ID (live mode)",
    )
    mo.md(f"""
    ## Data Source

    {data_source}

    {experiment_id_input}

    **Synthetic modes** generate data locally for exploration.
    **Live mode** queries the analytics database for a real experiment.
    """)
    return data_source, experiment_id_input


@app.cell
def _(mo):
    draws_slider = mo.ui.slider(
        start=200, stop=2000, step=200, value=500, label="Draws"
    )
    tune_slider = mo.ui.slider(
        start=100, stop=1000, step=100, value=300, label="Tune"
    )
    ci_width = mo.ui.dropdown(
        options=["0.80", "0.90", "0.95"],
        value="0.80",
        label="CI width",
    )
    mo.md(f"""
    ## Sampler Configuration

    {draws_slider} {tune_slider} {ci_width}
    """)
    return draws_slider, tune_slider


@app.cell
def _(
    data_source,
    experiment_id_input,
    get_engine,
    get_simulation_engine,
    load_experiment,
    make_binary_experiment,
    make_revenue_experiment,
    mo,
    run_simulation_pipeline,
):
    mo.stop(data_source.value is None, "Select a data source above.")

    if data_source.value == "synthetic_binary":
        experiment_data = make_binary_experiment(
            n_control=1000, n_treat=1000, p_control=0.10, p_treat=0.14, seed=42
        )
    elif data_source.value == "synthetic_revenue":
        experiment_data = make_revenue_experiment(
            n=2000, conv_rate=0.25, aov_median=55.0, aov_sigma=0.7, seed=42
        )
    elif data_source.value == "simulated_pipeline":
        experiment_data = run_simulation_pipeline(
            engine=get_engine(),
            write_engine=get_simulation_engine(),
            n_visitors=500,
            duration_days=7,
            segments={
                "new_visitor": {
                    "pct": 0.60,
                    "base_conv": 0.10,
                    "treatment_effect": 0.40,
                    "aov_mu": 4.0,
                    "aov_sigma": 0.5,
                    "session_propensity": 1.0,
                    "browse_depth": 3.0,
                },
                "returning": {
                    "pct": 0.40,
                    "base_conv": 0.18,
                    "treatment_effect": 0.25,
                    "aov_mu": 4.3,
                    "aov_sigma": 0.4,
                    "session_propensity": 1.5,
                    "browse_depth": 4.0,
                },
            },
            seed=42,
            dbt_command="dbt run --project-dir /workspace/dbt",
        )
    else:
        engine = get_engine()
        experiment_data = load_experiment(
            engine, experiment_id_input.value, metric="revenue_per_visitor",
            segment_scope="pre_experiment",
        )

    variant_names = [v.name for v in experiment_data.variants]
    total_visitors = sum(v.n_visitors for v in experiment_data.variants)
    total_conversions = sum(v.n_conversions for v in experiment_data.variants)

    variant_rows = []
    for v in experiment_data.variants:
        conv_rate = v.n_conversions / v.n_visitors if v.n_visitors else 0
        rev_str = f"${v.total_revenue:,.2f}" if v.total_revenue else "—"
        rpv = v.total_revenue / v.n_visitors if v.n_visitors and v.total_revenue else 0
        rpv_str = f"${rpv:.4f}" if v.total_revenue else "—"
        variant_rows.append(
            f"| {v.name} | {v.n_visitors:,} | {v.n_conversions:,} | {conv_rate:.2%} | {rev_str} | {rpv_str} |"
        )
    variant_table = "\n".join(variant_rows)

    mo.md(f"""
    ## Data Summary

    | Field | Value |
    |-------|-------|
    | Experiment | `{experiment_data.experiment_id}` |
    | Metric | `{experiment_data.metric}` |
    | Total visitors | {total_visitors:,} |
    | Total conversions | {total_conversions:,} |
    | Overall conv rate | {total_conversions / total_visitors:.2%} |

    ### Per-Variant Breakdown

    | Variant | Visitors | Conversions | Conv Rate | Revenue | RPV |
    |---------|----------|-------------|-----------|---------|-----|
    {variant_table}
    """)
    return (experiment_data,)


@app.cell
def _(analyze_from_data, draws_slider, experiment_data, sa, tune_slider):
    # Use in-memory SQLite for synthetic, real engine for live
    _mem_engine = sa.create_engine("sqlite:///:memory:")
    from pytyche.db import Base as _Base

    with _mem_engine.connect() as _conn:
        _conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        _conn.commit()
    _Base.metadata.create_all(_mem_engine)

    result = analyze_from_data(
        engine=_mem_engine,
        data=experiment_data,
        draws=draws_slider.value,
        tune=tune_slider.value,
        cores=1,
        random_seed=42,
    )
    return (result,)


@app.cell
def _(describe_recommendation, mo, np, result):
    rec = result.monitoring
    comp = result.comparisons[0] if result.comparisons else None

    summary_parts = [f"## Decision Summary\n"]
    summary_parts.append(f"**Recommendation:** {rec.recommendation.upper()}\n")
    summary_parts.append(describe_recommendation(rec))

    if comp:
        _median_lift_pct = float(np.median(comp.lift_pct_samples))
        _median_lift_dollar = float(np.median(comp.lift_dollar_samples))
        _ci_low_pct = float(np.percentile(comp.lift_pct_samples, (1 - comp.lift_ci_level) / 2 * 100))
        _ci_high_pct = float(np.percentile(comp.lift_pct_samples, (1 + comp.lift_ci_level) / 2 * 100))

        summary_parts.append(f"\n\n**Comparison:** {comp.variant_a} vs {comp.variant_b}")
        summary_parts.append(f"- Median lift: {_median_lift_pct:+.2f}% ({_median_lift_dollar:+.4f} $/visitor)")
        summary_parts.append(f"- Lift CI ({comp.lift_ci_level:.0%}): [{comp.lift_ci_low:+.4f} $/visitor, {comp.lift_ci_high:+.4f} $/visitor]")
        summary_parts.append(f"- Lift CI ({comp.lift_ci_level:.0%}): [{_ci_low_pct:+.2f}%, {_ci_high_pct:+.2f}%]")
        summary_parts.append(f"- P(treatment better): {comp.probability_positive:.1%}")
        summary_parts.append(f"- P(meaningfully better): {comp.probability_better:.1%}")
        summary_parts.append(f"- P(treatment harmful): {comp.probability_harmful:.1%}")

    mo.md("\n".join(summary_parts))
    return (comp,)


@app.cell
def _(
    comp,
    describe_confidence,
    describe_lift,
    format_ci,
    mo,
    np,
    result,
):
    if comp is not None:
        _confidence = describe_confidence(comp.probability_positive)
        _lift_mean_pct = float(np.mean(comp.lift_pct_samples))
        _lift_ci_low_pct = float(np.percentile(comp.lift_pct_samples, 10))
        _lift_ci_high_pct = float(np.percentile(comp.lift_pct_samples, 90))
        _lift_mean_dollar = float(np.mean(comp.lift_dollar_samples))
        _lift_ci_low_dollar = float(np.percentile(comp.lift_dollar_samples, 10))
        _lift_ci_high_dollar = float(np.percentile(comp.lift_dollar_samples, 90))

        _lift_pct_str = describe_lift(
            _lift_mean_pct / 100.0,
            _lift_ci_low_pct / 100.0,
            _lift_ci_high_pct / 100.0,
            fmt_pct=True,
        )
        _lift_dollar_str = describe_lift(
            _lift_mean_dollar,
            _lift_ci_low_dollar,
            _lift_ci_high_dollar,
            fmt_pct=False,
        )
        _ci_str = format_ci(comp.lift_ci_low, comp.lift_ci_high, fmt=".4f")

        _el_delta = comp.expected_loss_b - comp.expected_loss_a
        _el_samples_delta = comp.expected_loss_samples_b - comp.expected_loss_samples_a
        _el_delta_ci_low = float(np.percentile(_el_samples_delta, 10))
        _el_delta_ci_high = float(np.percentile(_el_samples_delta, 90))

        _t = result.monitoring.thresholds

        _narrative = f"""
    ## Decision Narrative

    We are **{_confidence}** ({comp.probability_positive:.1%}) that the treatment outperforms control.

    - **Lift (% terms):** {_lift_pct_str}
    - **Lift ($ terms):** {_lift_dollar_str}
    - **P(meaningfully better):** {comp.probability_better:.1%}
    - **Lift credible interval ({comp.lift_ci_level:.0%}):** {_ci_str} $/visitor

    ### Stopping Rule Internals

    Expected regret = E[max(other_arm − this_arm, 0)] — the per-visitor cost of
    committing to an arm, averaged over posterior uncertainty. Both values are always
    non-negative. The stopping rule ships when expected regret is below tolerance.

    **Thresholds used:**

    | Parameter | Value |
    |-----------|-------|
    | Expected regret tolerance | {_t['expected_loss_tolerance']:.4f} $/visitor |
    | P(positive) threshold | {_t['p_positive_threshold']:.0%} |
    | P(meaningfully better) threshold | {_t['p_better_threshold']:.0%} |
    | P(harmful) threshold | {_t['harm_threshold']:.0%} |
    | Practical effect cutoff | 2% relative lift |
    | Futility threshold | {_t['futility_threshold']:.0%} |

    **Expected regret by arm:**

    | Arm | Expected regret | 80% CI |
    |-----|----------------|--------|
    | Ship {comp.variant_a} | {comp.expected_loss_a:.4f} $/visitor | [{float(np.percentile(comp.expected_loss_samples_a, 10)):.4f}, {float(np.percentile(comp.expected_loss_samples_a, 90)):.4f}] $/visitor |
    | Keep {comp.variant_b} | {comp.expected_loss_b:.4f} $/visitor | [{float(np.percentile(comp.expected_loss_samples_b, 10)):.4f}, {float(np.percentile(comp.expected_loss_samples_b, 90)):.4f}] $/visitor |

    **Regret advantage** = regret(keep {comp.variant_b}) − regret(ship {comp.variant_a}): **{_el_delta:+.4f} $/visitor** [{_el_delta_ci_low:+.4f}, {_el_delta_ci_high:+.4f}]
    _(positive favors {comp.variant_a})_
    """
    else:
        _narrative = "## Decision Narrative\n\nNo comparison available (single variant)."
    mo.md(_narrative)
    return


@app.cell
def _(mo, result):
    idata = result.inference_data

    mo.md("## Model Diagnostics\n\n**ArviZ summary** (R-hat, ESS, posterior stats):")
    return (idata,)


@app.cell
def _(az, idata, mo):
    summary_df = az.summary(idata, round_to=4)
    mo.ui.table(summary_df.reset_index(), label="Posterior Summary")
    return


@app.cell
def _(mo):
    mo.md("""
    ## Trace Plots

    Sampler chain traces — verify convergence (chains should overlap and mix well).
    """)
    return


@app.cell
def _(az, idata):
    az.plot_trace(idata)
    return


@app.cell
def _(idata, mo):
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        _diverging = idata.sample_stats["diverging"].values
        _n_divergences = int(_diverging.sum())
        _total_draws = int(_diverging.size)
        if _n_divergences == 0:
            _div_content = f"**Divergences:** 0 / {_total_draws:,} draws — no divergences detected."
        else:
            _div_content = (
                f"**Divergences:** {_n_divergences:,} / {_total_draws:,} draws "
                f"({_n_divergences / _total_draws:.2%}). "
                "Divergences indicate the sampler had difficulty exploring the posterior — "
                "consider reparameterising or increasing `tune`."
            )
    else:
        _div_content = "_Divergence information not available in sample_stats._"
    mo.md(f"## Divergence Counts\n\n{_div_content}")
    return


@app.cell
def _(idata, mo, result, select_model):
    model_name = select_model(result.metric)
    prefix = "p" if model_name == "binary" else "rpv"

    var_names = [
        v for v in idata.posterior.data_vars if v.startswith(f"{prefix}_")
    ]

    mo.md(f"""
    ## Posterior Distributions

    Model: **{model_name}** | Primary variables: `{', '.join(var_names)}`
    """)
    return model_name, var_names


@app.cell
def _(az, idata, var_names):
    az.plot_posterior(idata, var_names=var_names)
    return


@app.cell
def _(idata, mo):
    if hasattr(idata, "prior_predictive") and idata.prior_predictive is not None:
        _prior_note = "Showing prior vs posterior overlay using ArviZ."
    else:
        _prior_note = "_Prior predictive samples were not collected — run with `prior_predictive=True` to enable this plot._"
    mo.md(f"## Prior vs Posterior\n\n{_prior_note}")
    return


@app.cell
def _(az, idata):
    if hasattr(idata, "prior_predictive") and idata.prior_predictive is not None:
        az.plot_dist_comparison(idata)
    return


@app.cell
def _(az, experiment_data, idata, mo, model_name, np):
    _posterior = idata.posterior
    _rng = np.random.default_rng(seed=42)

    if model_name == "binary":
        _ppc_rows = []
        for _v in experiment_data.variants:
            _p_var = f"p_{_v.name}"
            if _p_var in _posterior.data_vars:
                _p_samples = _posterior[_p_var].values.flatten()
                _pred_conversions = _rng.binomial(_v.n_visitors, _p_samples)
                _pred_rate_mean = float(_pred_conversions.mean()) / _v.n_visitors
                _obs_rate = _v.n_conversions / _v.n_visitors if _v.n_visitors else 0.0
                _ppc_rows.append(
                    f"| {_v.name} | {_obs_rate:.4f} | {_pred_rate_mean:.4f} | {abs(_obs_rate - _pred_rate_mean):.4f} |"
                )
        if _ppc_rows:
            _ppc_table = (
                "| Variant | Observed Conv Rate | Predicted Conv Rate | Residual |\n"
                "|---------|-------------------|---------------------|----------|\n"
                + "\n".join(_ppc_rows)
            )
        else:
            _ppc_table = "_No matching posterior variables found._"
        _ppc_content = f"## Posterior Predictive Checks\n\nBinary model — simulated conversion rates from posterior `p` samples vs observed.\n\n{_ppc_table}"
    else:
        _ppc_rows = []
        for _v in experiment_data.variants:
            _rpv_var = f"rpv_{_v.name}"
            if _rpv_var in _posterior.data_vars:
                _rpv_samples = _posterior[_rpv_var].values.flatten()
                _pred_rpv = float(_rpv_samples.mean())
                _obs_rpv = _v.total_revenue / _v.n_visitors if _v.n_visitors and _v.total_revenue else 0.0
                _ppc_rows.append(
                    f"| {_v.name} | ${_obs_rpv:.4f} | ${_pred_rpv:.4f} | ${abs(_obs_rpv - _pred_rpv):.4f} |"
                )
        if _ppc_rows:
            _ppc_table = (
                "| Variant | Observed RPV | Predicted RPV | Residual |\n"
                "|---------|-------------|---------------|----------|\n"
                + "\n".join(_ppc_rows)
            )
        else:
            _ppc_table = "_No matching posterior variables found._"
        _ppc_content = f"## Posterior Predictive Checks\n\nRevenue model — posterior mean RPV vs observed RPV per variant.\n\n{_ppc_table}"

    if hasattr(idata, "posterior_predictive") and idata.posterior_predictive is not None:
        az.plot_ppc(idata)

    mo.md(_ppc_content)
    return


@app.cell
def _():
    return


@app.cell
def _(experiment_data, idata, mo, model_name):
    _posterior = idata.posterior
    _residual_rows = []

    if model_name == "binary":
        for _v in experiment_data.variants:
            _p_var = f"p_{_v.name}"
            if _p_var in _posterior.data_vars:
                _p_mean = float(_posterior[_p_var].values.flatten().mean())
                _obs_rate = _v.n_conversions / _v.n_visitors if _v.n_visitors else 0.0
                _residual = _obs_rate - _p_mean
                _residual_rows.append(
                    f"| {_v.name} | {_obs_rate:.4f} | {_p_mean:.4f} | {_residual:+.4f} |"
                )
        if _residual_rows:
            _header = (
                "| Variant | Observed Conv Rate | Posterior Mean p | Residual |\n"
                "|---------|-------------------|-----------------|----------|\n"
            )
        else:
            _header = ""
    else:
        for _v in experiment_data.variants:
            _rpv_var = f"rpv_{_v.name}"
            if _rpv_var in _posterior.data_vars:
                _rpv_mean = float(_posterior[_rpv_var].values.flatten().mean())
                _obs_rpv = _v.total_revenue / _v.n_visitors if _v.n_visitors and _v.total_revenue else 0.0
                _residual = _obs_rpv - _rpv_mean
                _residual_rows.append(
                    f"| {_v.name} | ${_obs_rpv:.4f} | ${_rpv_mean:.4f} | ${_residual:+.4f} |"
                )
        if _residual_rows:
            _header = (
                "| Variant | Observed RPV | Posterior Mean RPV | Residual |\n"
                "|---------|-------------|-------------------|----------|\n"
            )
        else:
            _header = ""

    if _residual_rows:
        _residual_table = _header + "\n".join(_residual_rows)
        _residual_content = f"## Residual Analysis\n\nObserved vs posterior mean per variant.\n\n{_residual_table}"
    else:
        _residual_content = "## Residual Analysis\n\n_No matching posterior variables found._"
    mo.md(_residual_content)
    return


@app.cell
def _(comp, mo, np):
    if comp is not None:
        _lift_mean = float(np.mean(comp.lift_pct_samples))
        _lift_median = float(np.median(comp.lift_pct_samples))
        _lift_ci_low = float(np.percentile(comp.lift_pct_samples, 10))
        _lift_ci_high = float(np.percentile(comp.lift_pct_samples, 90))
        _content = f"""
    ## Lift Analysis

    | Statistic | Value |
    |-----------|-------|
    | Mean lift | {_lift_mean:+.2f}% |
    | Median lift | {_lift_median:+.2f}% |
    | 80% CI | [{_lift_ci_low:+.2f}%, {_lift_ci_high:+.2f}%] |
    """
    else:
        _content = "## Lift Analysis\n\nNo comparisons available (single variant)."
    mo.md(_content)
    return


@app.cell
def _(idata, mo, model_name, np):
    if model_name in ("hurdle_lognormal", "lognormal_only"):
        _posterior = idata.posterior
        _psi_vars = [v for v in _posterior.data_vars if v.startswith("psi_")]

        _rows = []
        for _pv in _psi_vars:
            _name = _pv.replace("psi_", "")
            _psi_samples = _posterior[_pv].values.flatten()
            _sev_var = f"severity_{_name}"
            if _sev_var in _posterior.data_vars:
                _sev_samples = _posterior[_sev_var].values.flatten()
                _rows.append(
                    f"| {_name} | {float(np.mean(_psi_samples)):.3f} | ${float(np.mean(_sev_samples)):.2f} |"
                )

        if _rows:
            _table = "| Variant | Conv Rate (psi) | AOV (severity) |\n|---------|----------------|----------------|\n"
            _table += "\n".join(_rows)
            _content = f"## Revenue Decomposition\n\n{_table}"
        else:
            _content = "## Revenue Decomposition\n\nNo psi/severity variables found."
    else:
        _content = "_Revenue decomposition not applicable for binary model._"
    mo.md(_content)
    return


@app.cell
def _(mo):
    loss_tol = mo.ui.slider(
        start=0.001, stop=0.05, step=0.001, value=0.01, label="Loss tolerance"
    )
    p_pos_thresh = mo.ui.slider(
        start=0.80, stop=0.99, step=0.01, value=0.95, label="P(positive) threshold"
    )
    p_mean_thresh = mo.ui.slider(
        start=0.50, stop=0.95, step=0.05, value=0.80, label="P(meaningful) threshold"
    )
    fut_thresh = mo.ui.slider(
        start=0.01, stop=0.20, step=0.01, value=0.05, label="Futility threshold"
    )
    mo.md(f"""
    ## Threshold Explorer

    {loss_tol} {p_pos_thresh}
    {p_mean_thresh} {fut_thresh}
    """)
    return fut_thresh, loss_tol, p_mean_thresh, p_pos_thresh


@app.cell
def _(
    comp,
    fut_thresh,
    loss_tol,
    mo,
    monitoring_recommendation,
    p_mean_thresh,
    p_pos_thresh,
):
    if comp is not None:
        _custom_rec = monitoring_recommendation(comp, thresholds={
            "expected_loss_tolerance": loss_tol.value,
            "p_positive_threshold": p_pos_thresh.value,
            "p_better_threshold": p_mean_thresh.value,
            "futility_threshold": fut_thresh.value,
        })
        _content = f"**With these thresholds:** {_custom_rec.recommendation.upper()}"
    else:
        _content = "_No comparison available for threshold exploration._"
    mo.md(_content)
    return


@app.cell
def _(comp, experiment_data, mo, p_mean_thresh, p_pos_thresh):
    if comp is not None:
        _p_pos = comp.probability_positive
        _p_mean = comp.probability_better
        _pos_thresh = p_pos_thresh.value
        _mean_thresh = p_mean_thresh.value

        _total_n = sum(v.n_visitors for v in experiment_data.variants)
        _n_variants = len(experiment_data.variants)

        _gaps = []
        if _p_pos < _pos_thresh:
            _gaps.append((_pos_thresh - _p_pos) / _pos_thresh)
        if _p_mean < _mean_thresh:
            _gaps.append((_mean_thresh - _p_mean) / _mean_thresh)

        if _gaps:
            _gap = max(_gaps)
            _est_additional = int(_total_n * _gap * 2)
            _est_per_variant = _est_additional // max(_n_variants, 1)
            _sample_content = (
                f"**Estimated additional visitors needed:** ~{_est_additional:,} total "
                f"(~{_est_per_variant:,} per variant).\n\n"
                f"Heuristic based on largest gap to threshold "
                f"(P(positive) gap: {max(0.0, _pos_thresh - _p_pos):.3f}, "
                f"P(meaningful) gap: {max(0.0, _mean_thresh - _p_mean):.3f})."
            )
        else:
            _sample_content = "Thresholds already met — no additional sample needed."
    else:
        _sample_content = "_No comparison available._"
    mo.md(f"## Expected Remaining Sample\n\n{_sample_content}")
    return


@app.cell
def _(mo):
    hte_toggle = mo.ui.switch(label="Run HTE discovery")
    mo.md(f"""
    ## HTE Discovery

    {hte_toggle}

    Enable to run heterogeneous treatment effect analysis and build a full ExperimentReport.
    """)
    return (hte_toggle,)


@app.cell
def _(analyze_from_data, draws_slider, experiment_data, hte_toggle, mo, sa, tune_slider):
    from pytyche.analyze import build_report as _build_report
    from pytyche.db import Base as _HteBase

    mo.stop(
        not hte_toggle.value,
        mo.md("_HTE discovery is disabled. Enable the toggle above to run._"),
    )

    _hte_engine = sa.create_engine("sqlite:///:memory:")
    with _hte_engine.connect() as _hte_conn:
        _hte_conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        _hte_conn.commit()
    _HteBase.metadata.create_all(_hte_engine)

    hte_result = analyze_from_data(
        engine=_hte_engine,
        data=experiment_data,
        draws=draws_slider.value,
        tune=tune_slider.value,
        cores=1,
        random_seed=42,
        run_hte=True,
    )
    report = _build_report(hte_result, experiment_data)
    return hte_result, report


@app.cell
def _(mo, report):
    from pytyche.viz import ridge_plot as _ridge_plot

    _samples = [c.lift_pct_samples for c in report.overall]
    _labels = [f"{c.variant_a} vs {c.variant_b}" for c in report.overall]

    if report.segments:
        _samples += [s.comparison.lift_pct_samples for s in report.segments]
        _labels += [s.segment.description for s in report.segments]

    _fig = _ridge_plot(samples=_samples, labels=_labels)
    mo.ui.plotly(_fig)
    return


@app.cell
def _(mo, report):
    from pytyche.viz import density_plot as _density_plot, decomposition_chart as _decomposition_chart

    _sorted_segments = sorted(
        report.segments,
        key=lambda s: abs(s.segment.gate_estimate),
        reverse=True,
    )

    _sections = {}
    for _s in _sorted_segments:
        _comp = _s.comparison
        _rows = [
            f"| Median lift | {float(__import__('numpy').median(_comp.lift_pct_samples)):+.2f}% |",
            f"| 80% CI | [{_comp.lift_ci_low:+.4f}, {_comp.lift_ci_high:+.4f}] |",
            f"| P(positive) | {_comp.probability_positive:.1%} |",
            f"| P(meaningfully better) | {_comp.probability_better:.1%} |",
            f"| P(harmful) | {_comp.probability_harmful:.1%} |",
        ]
        _table = "| Metric | Value |\n|--------|-------|\n" + "\n".join(_rows)
        _density_fig = _density_plot(
            _comp.lift_pct_samples,
            label=_s.segment.description,
            ci_level=0.80,
        )
        _content = [mo.md(_table), mo.ui.plotly(_density_fig)]
        if _s.decomposition is not None:
            _decomp_fig = _decomposition_chart(_s.decomposition)
            _content.append(mo.ui.plotly(_decomp_fig))
        _sections[_s.segment.description] = mo.vstack(_content)

    if _sections:
        mo.accordion(_sections)
    else:
        mo.md("_No segments discovered._")
    return


@app.cell
def _(comp, mo):
    mo.stop(
        comp is None,
        mo.md("_No comparison available for threshold exploration._"),
    )

    threshold_slider = mo.ui.slider(
        start=-10, stop=30, step=0.5, value=0.0, label="Lift threshold (%)"
    )
    threshold_slider
    return (threshold_slider,)


@app.cell
def _(comp, mo, threshold_slider):
    from pytyche.viz import threshold_explorer as _threshold_explorer

    mo.stop(
        comp is None,
        mo.md("_No comparison available for threshold exploration._"),
    )

    _fig = _threshold_explorer(comp.lift_pct_samples, initial_threshold=threshold_slider.value)
    mo.ui.plotly(_fig)
    return


@app.cell
def _(mo, report):
    import json as _json
    from pytyche.export import export_report as _export_report

    _exported = _export_report(report)
    mo.download(
        _json.dumps(_exported, indent=2).encode(),
        filename="experiment_report.json",
        label="Download Report",
    )
    return


if __name__ == "__main__":
    app.run()
