"""PyTyche HTE Discovery — operator notebook for heterogeneous treatment effects."""

import marimo

__generated_with = "0.12.0"
app = marimo.App(width="full")


# ---------------------------------------------------------------------------
# Cell: Imports
# ---------------------------------------------------------------------------


@app.cell
def _():
    import dataclasses

    import marimo as mo
    import numpy as np
    import pandas as pd
    import sqlalchemy as sa

    from pytyche.contracts import ExperimentData
    from pytyche.data import load_experiment
    from pytyche.db import get_engine
    from pytyche.hte.estimation import CATEResult, EXCLUDED_COLUMNS, estimate_cates
    from pytyche.hte.feedback import segment_to_sql_condition
    from pytyche.hte.segmentation import extract_segments
    from pytyche.hte.validation import validate_stability
    from pytyche.generators import make_hte_experiment

    return (
        CATEResult,
        ExperimentData,
        EXCLUDED_COLUMNS,
        dataclasses,
        estimate_cates,
        extract_segments,
        get_engine,
        load_experiment,
        make_hte_experiment,
        mo,
        np,
        pd,
        sa,
        segment_to_sql_condition,
        validate_stability,
    )


# ---------------------------------------------------------------------------
# Cell: Data source selector
# ---------------------------------------------------------------------------


@app.cell
def _(mo):
    data_source = mo.ui.dropdown(
        options=["synthetic_hte", "live"],
        value="synthetic_hte",
        label="Data source",
    )
    experiment_id_input = mo.ui.text(
        value="cta-copy-v1",
        label="Experiment ID (live mode)",
    )
    mo.md(f"""
    ## Data Source

    {data_source} {experiment_id_input}

    **Synthetic** generates data with planted heterogeneous effects across
    a `customer_type` feature (new=+0.15, returning=+0.05, churned=-0.02).
    """)
    return data_source, experiment_id_input


# ---------------------------------------------------------------------------
# Cell: Load data
# ---------------------------------------------------------------------------


@app.cell
def _(
    data_source,
    experiment_id_input,
    get_engine,
    load_experiment,
    make_hte_experiment,
    mo,
):
    mo.stop(data_source.value is None, "Select a data source above.")

    if data_source.value == "synthetic_hte":
        experiment_data = make_hte_experiment(
            n=4000,
            base_effect=0.06,
            hte_feature="customer_type",
            hte_map={"new": 0.15, "returning": 0.05, "churned": -0.02},
            seed=42,
        )
    else:
        engine = get_engine()
        experiment_data = load_experiment(
            engine, experiment_id_input.value, metric="conversion_rate",
            segment_scope="pre_experiment",
        )

    variant_names = [v.name for v in experiment_data.variants]
    total_n = sum(v.n_visitors for v in experiment_data.variants)

    variant_rows = []
    for v in experiment_data.variants:
        conv_rate = v.n_conversions / v.n_visitors if v.n_visitors else 0
        variant_rows.append(
            f"| {v.name} | {v.n_visitors:,} | {v.n_conversions:,} | {conv_rate:.2%} |"
        )
    variant_table = "\n".join(variant_rows)

    mo.md(f"""
    ## Data Summary

    | Field | Value |
    |-------|-------|
    | Experiment | `{experiment_data.experiment_id}` |
    | Total N | {total_n:,} |

    ### Per-Variant Breakdown

    | Variant | Visitors | Conversions | Conv Rate |
    |---------|----------|-------------|-----------|
    {variant_table}
    """)
    return experiment_data, total_n, variant_names


# ---------------------------------------------------------------------------
# Cell: Feature overview
# ---------------------------------------------------------------------------


@app.cell
def _(EXCLUDED_COLUMNS, experiment_data, mo, pd):
    combined = pd.concat(
        [v.visitors for v in experiment_data.variants], ignore_index=True
    )
    feature_cols = [c for c in combined.columns if c not in EXCLUDED_COLUMNS]

    feature_info = []
    for col in feature_cols:
        dtype = str(combined[col].dtype)
        n_unique = combined[col].nunique()
        feature_info.append({"Feature": col, "dtype": dtype, "Unique values": n_unique})

    feature_df = pd.DataFrame(feature_info)

    mo.md(f"## Features\n\n{len(feature_cols)} feature columns available for HTE estimation:")
    return combined, feature_cols, feature_df


@app.cell
def _(feature_df, mo):
    mo.ui.table(feature_df, label="Feature overview")
    return


# ---------------------------------------------------------------------------
# Cell: CATE estimation config
# ---------------------------------------------------------------------------


@app.cell
def _(mo):
    depth_slider = mo.ui.slider(
        start=1, stop=4, step=1, value=2, label="Policy tree max depth"
    )
    min_seg_slider = mo.ui.slider(
        start=0.01, stop=0.20, step=0.01, value=0.05, label="Min segment %"
    )
    n_bootstrap_slider = mo.ui.slider(
        start=3, stop=20, step=1, value=5, label="Bootstrap iterations"
    )
    mo.md(f"""
    ## HTE Configuration

    {depth_slider} {min_seg_slider} {n_bootstrap_slider}
    """)
    return depth_slider, min_seg_slider, n_bootstrap_slider


# ---------------------------------------------------------------------------
# Cell: Feature subset selector
# ---------------------------------------------------------------------------


@app.cell
def _(feature_cols, mo):
    selected_features = mo.ui.multiselect(
        options=feature_cols,
        value=feature_cols,
        label="Features for HTE estimation",
    )
    mo.md(f"""
    ## Feature Selection

    {selected_features}
    """)
    return (selected_features,)


# ---------------------------------------------------------------------------
# Cell: Run CATE estimation
# ---------------------------------------------------------------------------


@app.cell
def _(
    combined,
    estimate_cates,
    experiment_data,
    mo,
    pd,
    selected_features,
):
    mo.stop(not selected_features.value, "Select at least one feature above.")

    _active_features = selected_features.value

    cate_result = estimate_cates(experiment_data, feature_columns=_active_features)

    X_encoded = pd.get_dummies(combined[_active_features], drop_first=True)

    mo.md(f"""
    ## CATE Estimation

    - **Model:** CausalForestDML (100 trees)
    - **Features used:** {len(cate_result.feature_names)}
    - **Observations:** {len(cate_result.cate_predictions):,}
    """)
    return X_encoded, cate_result


# ---------------------------------------------------------------------------
# Cell: CATE distribution
# ---------------------------------------------------------------------------


@app.cell
def _(cate_result, mo, np):
    _preds = cate_result.cate_predictions
    _mean = float(np.mean(_preds))
    _median = float(np.median(_preds))
    _std = float(np.std(_preds))
    _min = float(np.min(_preds))
    _max = float(np.max(_preds))

    mo.md(f"""
    ## CATE Distribution

    Distribution of individual-level treatment effect estimates across all observations.
    The mean CATE is **{_mean:+.4f}**.

    | Statistic | Value |
    |-----------|-------|
    | Mean | {_mean:+.4f} |
    | Median | {_median:+.4f} |
    | Std Dev | {_std:.4f} |
    | Min | {_min:+.4f} |
    | Max | {_max:+.4f} |
    """)
    return


# ---------------------------------------------------------------------------
# Cell: Feature importance
# ---------------------------------------------------------------------------


@app.cell
def _(cate_result, mo, np, pd):
    importance_df = pd.DataFrame({
        "Feature": cate_result.feature_names,
        "Importance": cate_result.feature_importances,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    top_features = importance_df.head(10)

    mo.md("## Feature Importance\n\nTop features driving treatment effect heterogeneity:")
    return importance_df, top_features


@app.cell
def _(mo, top_features):
    mo.ui.table(top_features, label="Feature importance (top 10)")
    return


# ---------------------------------------------------------------------------
# Cell: Segmentation
# ---------------------------------------------------------------------------


@app.cell
def _(
    X_encoded,
    cate_result,
    depth_slider,
    extract_segments,
    min_seg_slider,
    mo,
):
    segments = extract_segments(
        cate_result,
        X_encoded,
        max_depth=depth_slider.value,
        min_segment_pct=min_seg_slider.value,
    )

    mo.md(f"## Segments\n\nDiscovered **{len(segments)}** segments (depth={depth_slider.value}, min_pct={min_seg_slider.value:.0%}):")
    return (segments,)


@app.cell
def _(mo, pd, segments):
    if segments:
        _seg_rows = []
        for _i, _seg in enumerate(segments):
            _seg_rows.append({
                "#": _i + 1,
                "Description": _seg.description,
                "GATE": f"{_seg.gate_estimate:+.4f}",
                "CI": f"[{_seg.gate_ci_low:+.4f}, {_seg.gate_ci_high:+.4f}]",
                "N": _seg.segment_size,
                "% of total": f"{_seg.segment_pct:.1%}",
                "Stability": f"{_seg.stability_score:.2f}" if _seg.stability_score is not None else "—",
            })
        _seg_df = pd.DataFrame(_seg_rows)
        _output = mo.ui.table(_seg_df, label="Segment results")
    else:
        _output = mo.md("_No segments found with current settings. Try increasing depth or decreasing min segment %._")
    _output
    return


# ---------------------------------------------------------------------------
# Cell: Stability validation
# ---------------------------------------------------------------------------


@app.cell
def _(
    experiment_data,
    mo,
    n_bootstrap_slider,
    segments,
    validate_stability,
):
    if segments:
        validated_segments = validate_stability(
            experiment_data,
            segments,
            n_bootstrap=n_bootstrap_slider.value,
        )

        _stable = [s for s in validated_segments if s.stability_score and s.stability_score >= 0.70]
        _content = f"""
## Stability Validation

- **Bootstrap iterations:** {n_bootstrap_slider.value}
- **Stable segments** (score >= 0.70): {len(_stable)} / {len(validated_segments)}
"""
    else:
        validated_segments = []
        _content = "_No segments to validate._"
    mo.md(_content)
    return (validated_segments,)


# ---------------------------------------------------------------------------
# Cell: Segment posterior computation
# ---------------------------------------------------------------------------


@app.cell
def _(experiment_data, mo, validated_segments):
    from pytyche.analyze import analyze_segment as _analyze_segment

    mo.stop(not validated_segments, "No validated segments available.")

    segment_posteriors = []
    for _seg in validated_segments:
        _comp = _analyze_segment(
            experiment_data,
            _seg,
            experiment_data.metric,
            random_seed=42,
            n_samples=10_000,
        )
        segment_posteriors.append((_seg, _comp))

    mo.md(f"## Segment Posteriors\n\nComputed Bayesian posteriors for {len(segment_posteriors)} segments.")
    return (segment_posteriors,)


# ---------------------------------------------------------------------------
# Cell: Per-segment density plots
# ---------------------------------------------------------------------------


@app.cell
def _(mo, np, segment_posteriors):
    from pytyche.viz import density_plot as _density_plot

    mo.stop(not segment_posteriors, "No segment posteriors computed.")

    _accordion_items = {}
    for _seg, _comp in segment_posteriors:
        _lift_mean = float(np.mean(_comp.lift_pct_samples))
        _ci_low = float(np.percentile(_comp.lift_pct_samples, 10))
        _ci_high = float(np.percentile(_comp.lift_pct_samples, 90))

        _fig = _density_plot(_comp.lift_pct_samples, label=_seg.description, ci_level=0.80)

        _summary = f"""
**{_seg.description}** (n={_seg.segment_size})

| Metric | Value |
|--------|-------|
| Lift (mean) | {_lift_mean:+.2f}% |
| 80% CI | [{_ci_low:+.2f}%, {_ci_high:+.2f}%] |
| P(positive) | {_comp.probability_positive:.1%} |
| Expected loss | {_comp.expected_loss_b:.4f} |
| GATE estimate | {_seg.gate_estimate:+.4f} |
"""
        _accordion_items[_seg.description] = mo.vstack([
            mo.md(_summary),
            mo.ui.plotly(_fig),
        ])

    mo.accordion(_accordion_items)
    return


# ---------------------------------------------------------------------------
# Cell: Per-segment CATE distribution
# ---------------------------------------------------------------------------


@app.cell
def _(cate_result, combined, mo, np, validated_segments):
    from pytyche.analyze import _apply_feature_rules
    from pytyche.viz import density_plot as _density_plot_cate

    mo.stop(not validated_segments, "No validated segments for CATE visualization.")

    _cate_items = {}
    for _seg in validated_segments:
        _mask = _apply_feature_rules(combined, _seg.feature_rules)
        _seg_cates = cate_result.cate_predictions[_mask.values]
        _mean = float(np.mean(_seg_cates))
        _std = float(np.std(_seg_cates))

        _content = [mo.md(f"**CATE distribution** — mean: {_mean:+.4f}, std: {_std:.4f}, n={len(_seg_cates)}")]

        # KDE requires non-constant data; skip density plot if variance is negligible
        if _std > 1e-10 and len(_seg_cates) > 1:
            _fig = _density_plot_cate(_seg_cates, label=f"CATE: {_seg.description}", ci_level=0.80)
            _content.append(mo.ui.plotly(_fig))
        else:
            _content.append(mo.md(f"_Constant CATE values ({_mean:+.4f}) — density plot not applicable._"))

        _cate_items[f"{_seg.description} (n={len(_seg_cates)}, mean={_mean:+.4f})"] = mo.vstack(_content)

    mo.vstack([
        mo.md("## Per-Segment CATE Distributions\n\nIndividual-level treatment effect estimates within each segment."),
        mo.accordion(_cate_items),
    ])
    return


# ---------------------------------------------------------------------------
# Cell: SQL + posterior context
# ---------------------------------------------------------------------------


@app.cell
def _(mo, np, segment_posteriors, segment_to_sql_condition):
    from pytyche.viz import density_plot as _density_plot2

    mo.stop(not segment_posteriors, "No segment posteriors for SQL context.")

    _viz_items = {}

    for _seg, _comp in segment_posteriors:
        if _seg.feature_rules:
            _sql = segment_to_sql_condition(_seg)
            _p_pos = _comp.probability_positive
            _lift_mean = float(np.mean(_comp.lift_pct_samples))

            _fig = _density_plot2(_comp.lift_pct_samples, label=_seg.description, ci_level=0.80)

            _viz_items[f"{_seg.description} — P(positive)={_p_pos:.1%}"] = mo.vstack([
                mo.md(f"```sql\nWHERE {_sql}\n```\nMean lift: {_lift_mean:+.2f}% | P(positive): {_p_pos:.1%}"),
                mo.ui.plotly(_fig),
            ])

    mo.vstack([
        mo.md("## SQL Conditions with Posterior Context\n"),
        mo.accordion(_viz_items),
    ])
    return


# ---------------------------------------------------------------------------
# Cell: SQL condition preview
# ---------------------------------------------------------------------------


@app.cell
def _(dataclasses, mo, segment_to_sql_condition, validated_segments):
    if validated_segments:
        _sql_parts = ["## SQL Condition Preview\n"]
        _sql_parts.append("These conditions can be fed back to the segment cache for targeting:\n")

        for _i, _seg in enumerate(validated_segments):
            if _seg.feature_rules:
                _sql = segment_to_sql_condition(_seg)
                _sql_parts.append(f"**Segment {_i + 1}:** {_seg.description}")
                _sql_parts.append(f"```sql\nWHERE {_sql}\n```")
                _stability = f"(stability: {_seg.stability_score:.2f})" if _seg.stability_score is not None else ""
                _sql_parts.append(f"GATE: {_seg.gate_estimate:+.4f} {_stability}\n")

        _content = "\n".join(_sql_parts)
    else:
        _content = "_No segments available for SQL generation._"
    mo.md(_content)
    return


# ---------------------------------------------------------------------------
# Cell: Segment registration
# ---------------------------------------------------------------------------


@app.cell
def _(mo, validated_segments):
    mo.stop(not validated_segments, mo.callout(mo.md("No validated segments to register."), kind="warn"))

    segment_options = {
        f"{_s.description} (GATE {_s.gate_estimate:+.4f})": _s
        for _s in validated_segments
    }
    segment_selector = mo.ui.dropdown(
        options=list(segment_options.keys()),
        label="Select segment to register",
    )
    register_button = mo.ui.run_button(label="Register this segment")

    mo.vstack([
        mo.md("## Register Segment\n\nSelect a validated segment and click **Register this segment** to generate a YAML definition file. Review the file and commit it via git."),
        segment_selector,
        register_button,
    ])
    return register_button, segment_options, segment_selector


@app.cell
def _(experiment_data, mo, register_button, segment_options, segment_selector):
    from pathlib import Path as _Path
    from pytyche.segments.register import (
        register_segment as _register_segment,
        SegmentRegistryConflictError as _SegmentRegistryConflictError,
    )

    mo.stop(not register_button.value, "Click **Register this segment** to generate a YAML definition file.")
    mo.stop(segment_selector.value is None, "Select a segment above before registering.")

    _selected_segment = segment_options[segment_selector.value]
    _registry_path = _Path(__file__).resolve().parents[2] / "segments" / "definitions"

    try:
        _yaml_path = _register_segment(_selected_segment, experiment_data.experiment_id, _registry_path)
        _yaml_contents = _yaml_path.read_text()
        _output = mo.vstack([
            mo.callout(mo.md(f"Segment registered at `{_yaml_path}`. Review the file below and commit via git."), kind="success"),
            mo.md(f"```yaml\n{_yaml_contents}\n```"),
        ])
    except _SegmentRegistryConflictError as _err:
        _output = mo.callout(mo.md(f"**Conflict:** {_err}\n\nA definition for this segment already exists. Delete the existing file or choose a different segment."), kind="warn")

    _output
    return


if __name__ == "__main__":
    app.run()
