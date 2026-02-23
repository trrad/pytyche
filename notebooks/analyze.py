"""PyTyche Analysis Workbench — operator notebook for experiment diagnostics."""

import marimo

__generated_with = "0.12.0"
app = marimo.App(width="full")


# ---------------------------------------------------------------------------
# Cell: Imports
# ---------------------------------------------------------------------------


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
    from pytyche.db import get_engine
    from pytyche.messaging import (
        describe_confidence,
        describe_expected_loss,
        describe_lift,
        describe_recommendation,
        format_ci,
    )
    from pytyche.models.router import select_model
    from pytyche.sequential import monitoring_recommendation
    from pytyche.generators import make_binary_experiment, make_revenue_experiment

    return (
        AnalysisResult,
        ExperimentData,
        analyze_from_data,
        az,
        compare_variants,
        describe_confidence,
        describe_expected_loss,
        describe_lift,
        describe_recommendation,
        format_ci,
        get_engine,
        load_experiment,
        make_binary_experiment,
        make_revenue_experiment,
        mo,
        monitoring_recommendation,
        np,
        pd,
        sa,
        select_model,
    )


# ---------------------------------------------------------------------------
# Cell: Data source selector
# ---------------------------------------------------------------------------


@app.cell
def _(mo):
    data_source = mo.ui.dropdown(
        options=["synthetic_binary", "synthetic_revenue", "live"],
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


# ---------------------------------------------------------------------------
# Cell: Sampler config
# ---------------------------------------------------------------------------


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
    return ci_width, draws_slider, tune_slider


# ---------------------------------------------------------------------------
# Cell: Load data
# ---------------------------------------------------------------------------


@app.cell
def _(
    data_source,
    experiment_id_input,
    get_engine,
    load_experiment,
    make_binary_experiment,
    make_revenue_experiment,
    mo,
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
    else:
        engine = get_engine()
        experiment_data = load_experiment(
            engine, experiment_id_input.value, metric="revenue_per_visitor"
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
    return experiment_data, total_conversions, total_visitors, variant_names


# ---------------------------------------------------------------------------
# Cell: Run analysis
# ---------------------------------------------------------------------------


@app.cell
def _(
    analyze_from_data,
    draws_slider,
    experiment_data,
    sa,
    tune_slider,
):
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


# ---------------------------------------------------------------------------
# Cell: Decision summary
# ---------------------------------------------------------------------------


@app.cell
def _(describe_recommendation, mo, result):
    rec = result.monitoring
    comp = result.comparisons[0] if result.comparisons else None

    summary_parts = [f"## Decision Summary\n"]
    summary_parts.append(f"**Recommendation:** {rec.recommendation.upper()}\n")
    summary_parts.append(describe_recommendation(rec))

    if comp:
        summary_parts.append(f"\n\n**Comparison:** {comp.variant_a} vs {comp.variant_b}")
        summary_parts.append(f"- P(treatment better): {comp.probability_positive:.1%}")
        summary_parts.append(f"- P(meaningful effect): {comp.probability_meaningful:.1%}")
        summary_parts.append(f"- Expected loss (treatment): {comp.expected_loss_a:.4f}")
        summary_parts.append(f"- Expected loss (control): {comp.expected_loss_b:.4f}")
        summary_parts.append(f"- Lift CI ({comp.lift_ci_level:.0%}): [{comp.lift_ci_low:.4f}, {comp.lift_ci_high:.4f}]")

    mo.md("\n".join(summary_parts))
    return (comp,)


# ---------------------------------------------------------------------------
# Cell: Decision narrative (plain English messaging)
# ---------------------------------------------------------------------------


@app.cell
def _(
    comp,
    describe_confidence,
    describe_expected_loss,
    describe_lift,
    format_ci,
    mo,
    np,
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
        _loss_str = describe_expected_loss(comp.expected_loss_b)
        _ci_str = format_ci(comp.lift_ci_low, comp.lift_ci_high, fmt=".4f")

        _narrative = f"""
## Decision Narrative

We are **{_confidence}** ({comp.probability_positive:.1%}) that the treatment outperforms control.

- **Lift (% terms):** {_lift_pct_str}
- **Lift (dollar terms):** {_lift_dollar_str}
- **Expected loss if we keep control:** {_loss_str}
- **P(meaningful effect):** {comp.probability_meaningful:.1%}
- **Lift credible interval ({comp.lift_ci_level:.0%}):** {_ci_str}
"""
    else:
        _narrative = "## Decision Narrative\n\nNo comparison available (single variant)."
    mo.md(_narrative)
    return


# ---------------------------------------------------------------------------
# Cell: Model diagnostics
# ---------------------------------------------------------------------------


@app.cell
def _(az, mo, result):
    idata = result.inference_data

    mo.md("## Model Diagnostics\n\n**ArviZ summary** (R-hat, ESS, posterior stats):")
    return (idata,)


@app.cell
def _(az, idata, mo, pd):
    summary_df = az.summary(idata, round_to=4)
    mo.ui.table(summary_df.reset_index(), label="Posterior Summary")
    return (summary_df,)


# ---------------------------------------------------------------------------
# Cell: Trace plots
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Cell: Divergence counts
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Cell: Posterior distributions
# ---------------------------------------------------------------------------


@app.cell
def _(az, idata, mo, result, select_model):
    model_name = select_model(result.metric)
    prefix = "p" if model_name == "binary" else "rpv"

    var_names = [
        v for v in idata.posterior.data_vars if v.startswith(f"{prefix}_")
    ]

    mo.md(f"""
    ## Posterior Distributions

    Model: **{model_name}** | Primary variables: `{', '.join(var_names)}`
    """)
    return model_name, prefix, var_names


@app.cell
def _(az, idata, var_names):
    az.plot_posterior(idata, var_names=var_names)
    return


# ---------------------------------------------------------------------------
# Cell: Prior vs posterior comparison
# ---------------------------------------------------------------------------


@app.cell
def _(az, idata, mo):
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


# ---------------------------------------------------------------------------
# Cell: Posterior predictive checks
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Cell: Residual analysis
# ---------------------------------------------------------------------------


@app.cell
def _(experiment_data, idata, mo, model_name, np):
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


# ---------------------------------------------------------------------------
# Cell: Lift distribution
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Cell: Revenue decomposition (revenue models only)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Cell: Monitoring threshold explorer — controls
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Cell: Monitoring threshold explorer — result
# ---------------------------------------------------------------------------


@app.cell
def _(comp, fut_thresh, loss_tol, mo, monitoring_recommendation, p_mean_thresh, p_pos_thresh):
    if comp is not None:
        _custom_rec = monitoring_recommendation(comp, thresholds={
            "expected_loss_tolerance": loss_tol.value,
            "p_positive_threshold": p_pos_thresh.value,
            "p_meaningful_threshold": p_mean_thresh.value,
            "futility_threshold": fut_thresh.value,
        })
        _content = f"**With these thresholds:** {_custom_rec.recommendation.upper()}"
    else:
        _content = "_No comparison available for threshold exploration._"
    mo.md(_content)
    return


# ---------------------------------------------------------------------------
# Cell: Expected remaining sample
# ---------------------------------------------------------------------------


@app.cell
def _(comp, experiment_data, mo, p_mean_thresh, p_pos_thresh):
    if comp is not None:
        _p_pos = comp.probability_positive
        _p_mean = comp.probability_meaningful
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


if __name__ == "__main__":
    app.run()
