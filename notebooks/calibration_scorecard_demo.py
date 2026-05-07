"""Calibration Scorecard Demo — visual walkthrough of Phase 2 calibration outputs.

Run interactive:
    marimo edit calibration_scorecard_demo.py

Run headless smoke:
    python calibration_scorecard_demo.py
"""

import marimo

__generated_with = "0.20.2"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import tempfile
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import sqlalchemy as sa

    from pytyche.analyze import analyze_from_data
    from pytyche.calibration.record import CalibrationRecord
    from pytyche.calibration.runner import run_calibration
    from pytyche.calibration.scenarios import (
        CANNIBALIZATION,
        NEAR_NULL,
        REVERSAL,
        SMALL_POSITIVE,
        SMALL_POSITIVE_SEMANTIC,
    )
    from pytyche.calibration.scorecard import write_scorecard
    from pytyche.contracts import ExperimentData
    from pytyche.db import Base
    from pytyche.simulation.core import generate_custom_hte_experiment

    _scenario_rows = "\n".join([
        "| near_null | +0.1pp conv | continue | False-positive guard |",
        "| small_positive | +1.5pp conv | ship | Hard-but-real win |",
        "| cannibalization | +2pp conv, -8% AOV | continue | Revenue tradeoff |",
        "| reversal | +3pp target, -2pp others | stop | Hidden harm detection |",
    ])
    mo.callout(
        mo.md(f"""
    ## Calibration Scorecard Demo

    This notebook runs the calibration pipeline across the 4 Phase 2 presets,
    writes scorecard artifacts, and visualizes decision quality.

    | Preset | Truth Shape | Oracle | What It Tests |
    |---|---|---|---|
    {_scenario_rows}
    """),
        kind="info",
    )
    return (
        Base,
        CANNIBALIZATION,
        ExperimentData,
        NEAR_NULL,
        Path,
        REVERSAL,
        SMALL_POSITIVE,
        SMALL_POSITIVE_SEMANTIC,
        analyze_from_data,
        go,
        json,
        mo,
        pd,
        run_calibration,
        sa,
        tempfile,
        write_scorecard,
        generate_custom_hte_experiment,
    )


@app.cell
def _(mo):
    n_visitors = mo.ui.slider(start=200, stop=20000, step=200, value=400, label="Visitors per scenario")
    n_seeds = mo.ui.slider(start=3, stop=20, step=1, value=5, label="Seeds per scenario")
    run_button = mo.ui.run_button(label="Run Calibration")

    mo.vstack([
        mo.md("## Configuration"),
        mo.hstack([n_visitors, n_seeds, run_button]),
        mo.callout(
            mo.md("Runtime scales with `seeds × scenarios`. Default (5 seeds) is the recommended demo setting."),
            kind="neutral",
        ),
    ])
    return n_seeds, n_visitors, run_button


@app.cell
def _(
    Base,
    CANNIBALIZATION,
    ExperimentData,
    NEAR_NULL,
    Path,
    REVERSAL,
    SMALL_POSITIVE,
    analyze_from_data,
    json,
    mo,
    n_seeds,
    n_visitors,
    run_button,
    run_calibration,
    sa,
    tempfile,
    write_scorecard,
):
    mo.stop(
        not run_button.value,
        mo.callout(mo.md("Click **Run Calibration** to execute the pipeline."), kind="warn"),
    )

    _engine = sa.create_engine("sqlite://", echo=False)
    with _engine.connect() as _conn:
        _conn.execute(sa.text("ATTACH ':memory:' AS pytyche"))
        _conn.commit()
    Base.metadata.create_all(_engine)

    sampler_config = dict(draws=200, tune=100, chains=2, cores=2, random_seed=42)

    def _analyze_fn(_data: ExperimentData):
        return analyze_from_data(engine=_engine, data=_data, run_hte=False, **sampler_config)

    scenarios = [NEAR_NULL, SMALL_POSITIVE, CANNIBALIZATION, REVERSAL]
    _oracle_configs = {cfg["id"]: cfg["oracle"] for cfg in scenarios}
    _seeds = list(range(1, n_seeds.value + 1))

    all_records = []
    for _cfg in scenarios:
        print(f"[calibration] running scenario={_cfg['id']} seeds={len(_seeds)} visitors={n_visitors.value}")
        all_records.extend(
            run_calibration(
                scenario_config=_cfg,
                seeds=_seeds,
                analyze_fn=_analyze_fn,
                n_visitors=n_visitors.value,
                split_ratio=0.5,
            )
        )

    output_dir = Path(tempfile.mkdtemp(prefix="calibration_scorecard_"))
    _summary_path = write_scorecard(all_records, output_dir, oracle_configs=_oracle_configs)
    summary = json.loads(_summary_path.read_text())
    print(f"[calibration] wrote summary: {_summary_path}")

    summary_path = _summary_path
    return (
        all_records,
        output_dir,
        sampler_config,
        scenarios,
        summary,
        summary_path,
    )


@app.cell
def _(all_records, mo, n_seeds, scenarios, summary):
    _n_scenarios = len(scenarios)
    _expected_total = _n_scenarios * n_seeds.value * 2
    _actual_total = len(all_records)

    _honest = [r for r in all_records if r.analysis_mode == "honest_estimate"]
    _record_counts = {}
    for _cfg in scenarios:
        _sid = _cfg["id"]
        _record_counts[_sid] = sum(1 for r in _honest if r.scenario_id == _sid)

    _confusion_counts = {}
    _decisions = ["ship", "continue", "stop"]
    for _sid in _record_counts:
        _table = summary["scenarios"][_sid]["confusion_table"]
        _confusion_counts[_sid] = sum(
            _table[_r][_c]["count"] for _r in _decisions for _c in _decisions
        )

    _records_ok = _actual_total == _expected_total and all(
        v == n_seeds.value for v in _record_counts.values()
    )
    _confusion_ok = all(v == n_seeds.value for v in _confusion_counts.values())

    if _records_ok and _confusion_ok:
        _counts_str = ", ".join(f"{k}={v}" for k, v in _record_counts.items())
        mo.callout(
            mo.md(
                f"**Sanity check passed.** {_actual_total} total records "
                f"({_n_scenarios} scenarios \u00d7 {n_seeds.value} seeds \u00d7 2 modes). "
                f"Honest records per scenario: {_counts_str}. "
                f"Confusion table totals match ({n_seeds.value} per scenario)."
            ),
            kind="success",
        )
    else:
        _details = []
        if not _records_ok:
            _details.append(f"Record counts: expected {_expected_total}, got {_actual_total}. Per-scenario: {_record_counts}.")
        if not _confusion_ok:
            _details.append(f"Confusion table totals: {_confusion_counts} (expected {n_seeds.value} each).")
        mo.callout(
            mo.md(f"**Sanity check failed.** {' '.join(_details)}"),
            kind="warn",
        )
    return


@app.cell
def _(mo, summary):
    _scenario_order = ["near_null", "small_positive", "cannibalization", "reversal"]
    _metric_rows = [
        ("false_ship_rate", True),
        ("missed_win_rate", True),
        ("coverage_rate", True),
        ("mean_regret", False),
        ("mean_regret_cpm", False),
        ("mean_selection_gap", False),
        ("harm_detection_rate", True),
        ("bias", False),
        ("rmse", False),
    ]

    def _fmt(_v, _pct):
        if _v is None:
            return "\u2014"
        return f"{_v:.1%}" if _pct else f"{_v:.4f}"

    _header = "| Metric | " + " | ".join(_scenario_order) + " |"
    _sep = "|" + "---|" * (len(_scenario_order) + 1)
    _lines = [_header, _sep]
    for _metric, _pct in _metric_rows:
        _vals = []
        for _sid in _scenario_order:
            _m = summary["scenarios"][_sid]["metrics"][_metric]
            _vals.append(_fmt(_m, _pct))
        _lines.append("| " + _metric + " | " + " | ".join(_vals) + " |")

    mo.md("## Per-Scenario Metrics\n\n" + "\n".join(_lines))
    return


@app.cell
def _(SMALL_POSITIVE_SEMANTIC, generate_custom_hte_experiment, mo):
    _semantic_scenarios = [SMALL_POSITIVE_SEMANTIC]
    _tables = []

    for _cfg in _semantic_scenarios:
        _ce = _cfg.get("conv_effect")
        _ae = _cfg.get("aov_effect")

        if isinstance(_ce, dict):
            _conv_effect_fn = lambda f, _spec=_ce: sum(
                _spec[_fname][f[_fname]] for _fname in _spec
            )
        else:
            _conv_effect_fn = lambda _f, _ce=_ce: _ce

        if isinstance(_ae, dict):
            _aov_effect_fn = lambda f, _spec=_ae: sum(
                _spec[_fname][f[_fname]] for _fname in _spec
            )
        elif _ae is not None:
            _aov_effect_fn = lambda _f, _ae=_ae: _ae
        else:
            _aov_effect_fn = None

        _data = generate_custom_hte_experiment(
            n_visitors=100,
            base_conv=_cfg["base_conv"],
            feature_config=_cfg["feature_config"],
            conv_effect_fn=_conv_effect_fn,
            aov_effect_fn=_aov_effect_fn,
            base_aov_mu=_cfg.get("base_aov_mu"),
            base_aov_sigma=_cfg.get("base_aov_sigma"),
            metric=_cfg["metric"],
            seed=0,
            experiment_id=f"{_cfg['id']}-semantic-preview",
        )
        _gt = _data.ground_truth or {}
        _labels_by_feature = _gt.get("feature_value_labels") or {}
        _effects_by_feature = _gt.get("expected_effects_by_feature_value") or {}
        _truth_conv = _gt.get("truth_conv_effect")

        for _fname, _labels in _labels_by_feature.items():
            if _fname not in _effects_by_feature:
                continue

            _rows = []
            for _val, _label in _labels.items():
                _entry = _effects_by_feature[_fname].get(_val, {})
                _effect = _entry.get("conv_effect", 0.0)
                _rows.append(f"| {_label} | {_effect:+.1%} |")

            _truth_conv_text = (
                f"{float(_truth_conv):+.4f}" if _truth_conv is not None else "n/a"
            )
            _table_md = "\n".join([
                f"### {_cfg['id']} — {_fname}",
                "",
                "| Group | True Conv Effect |",
                "|---|---|",
                *_rows,
                "",
                f"**Truth conv effect:** {_truth_conv_text}",
            ])
            _tables.append(_table_md)

    if _tables:
        mo.md("## Semantic Group Effects\n\n" + "\n\n".join(_tables))
    else:
        mo.md("## Semantic Group Effects\n\n*No scenarios with semantic labels.*")
    return


@app.cell
def _(go, mo, summary):
    _decision_order = ["ship", "continue", "stop"]
    _scenario_order = ["near_null", "small_positive", "cannibalization", "reversal"]
    _plots = []

    for _sid in _scenario_order:
        _table = summary["scenarios"][_sid]["confusion_table"]
        _z = [[_table[_r][_c]["count"] for _c in _decision_order] for _r in _decision_order]
        _text = [
            [f"{_table[_r][_c]['count']}<br>{_table[_r][_c]['regret_cpm']:.1f} cpm" for _c in _decision_order]
            for _r in _decision_order
        ]
        _fig = go.Figure(
            data=go.Heatmap(
                z=_z,
                x=[f"oracle:{_c}" for _c in _decision_order],
                y=[f"pipe:{_r}" for _r in _decision_order],
                text=_text,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        _fig.update_layout(title=_sid, width=340, height=300, margin=dict(l=10, r=10, t=40, b=10))
        _plots.append(mo.ui.plotly(_fig))

    mo.vstack([
        mo.md("## Decision Confusion Heatmaps"),
        mo.hstack(_plots[:2]),
        mo.hstack(_plots[2:]),
    ])
    return


@app.cell
def _(all_records, go, mo):
    _scenario_order = ["near_null", "small_positive", "cannibalization", "reversal"]
    _decision_order = ["ship", "continue", "stop"]
    _counts = {s: {d: 0 for d in _decision_order} for s in _scenario_order}
    for _r in all_records:
        if _r.analysis_mode == "honest_estimate":
            _counts[_r.scenario_id][_r.decision] += 1

    _fig = go.Figure()
    for _d, _color in [("ship", "#1f77b4"), ("continue", "#ff7f0e"), ("stop", "#d62728")]:
        _fig.add_trace(
            go.Bar(
                name=_d,
                x=_scenario_order,
                y=[_counts[_s][_d] for _s in _scenario_order],
                marker_color=_color,
            )
        )
    _fig.update_layout(
        barmode="stack",
        title="Honest-Estimate Decision Distribution by Scenario",
        yaxis_title="Count",
        height=360,
    )
    mo.vstack([
        mo.md("## Pipeline Decision Distribution"),
        mo.ui.plotly(_fig),
        mo.md("Oracle expectations: near_null=continue, small_positive=ship, cannibalization=continue, reversal=stop."),
    ])
    return


@app.cell
def _(all_records, go, mo):
    _scenario_order = ["near_null", "small_positive", "cannibalization", "reversal"]
    _fig = go.Figure()
    for _sid in _scenario_order:
        _vals = [
            _r.selection_gap
            for _r in all_records
            if _r.analysis_mode == "honest_estimate" and _r.scenario_id == _sid and _r.selection_gap is not None
        ]
        if _vals:
            _fig.add_trace(
                go.Box(name=_sid, y=_vals, boxpoints="all", jitter=0.35, pointpos=0.0)
            )
    _fig.add_hline(y=0.0, line_dash="dash", line_color="gray")
    _fig.update_layout(
        title="Selection-Gap Distribution (Honest Records)",
        yaxis_title="selection_gap",
        height=360,
    )
    mo.vstack([
        mo.md("## Selection Gap"),
        mo.ui.plotly(_fig),
        mo.callout(
            mo.md(
                "Expected only for reversal-like scenarios with HTE segments; "
                "other scenarios produce None. Positive gap implies discovery-sample "
                "inflation relative to held-out estimation."
            ),
            kind="neutral",
        ),
    ])
    return


@app.cell
def _(all_records, go, mo):
    _rev = [
        _r for _r in all_records
        if _r.analysis_mode == "honest_estimate" and _r.scenario_id == "reversal"
    ]
    _detected = sum(1 for _r in _rev if _r.harmful_segment_detected is True)
    _missed = sum(1 for _r in _rev if _r.harmful_segment_detected is False)
    _rate = (_detected / len(_rev)) if _rev else 0.0

    _fig = go.Figure(
        data=[
            go.Bar(x=["detected", "missed"], y=[_detected, _missed], marker_color=["#2ca02c", "#d62728"])
        ]
    )
    _fig.update_layout(
        title=f"REVERSAL Harm Detection Rate: {_rate:.1%}",
        yaxis_title="Count",
        height=320,
    )
    mo.vstack([
        mo.md("## Harm Detection (REVERSAL)"),
        mo.ui.plotly(_fig),
        mo.callout(
            mo.md(
                "The reversal scenario plants Simpson's paradox: treatment helps a target segment "
                "(+3pp, 30%) but harms others (-2pp, 70%). The harm detection test checks whether "
                "the HTE discovery pipeline surfaces the harmed segment."
            ),
            kind="neutral",
        ),
    ])
    return


@app.cell
def _(all_records, mo, pd):
    _rows = []
    for _r in all_records:
        if _r.analysis_mode == "honest_estimate":
            _rows.append({
                "scenario_id": _r.scenario_id,
                "seed": _r.seed,
                "truth_lift": _r.truth_lift,
                "est_lift_mean": _r.est_lift_mean,
                "ci_low": _r.ci_low,
                "ci_high": _r.ci_high,
                "decision": _r.decision,
                "decision_correct": _r.decision_correct,
                "regret_cpm": _r.regret_cpm,
                "selection_gap": _r.selection_gap,
            })
    _df = pd.DataFrame(_rows).sort_values(["scenario_id", "seed"]).reset_index(drop=True)

    mo.vstack([
        mo.md("## Honest Records"),
        mo.accordion({"Rows (honest_estimate only)": mo.ui.table(_df)}),
    ])
    return


@app.cell
def _(mo, n_seeds, output_dir, sampler_config, summary, summary_path):
    _seeds_str = ", ".join(str(i) for i in range(1, n_seeds.value + 1))
    _sampler_str = ", ".join(f"{k}={v}" for k, v in sampler_config.items())
    mo.callout(
        mo.md(f"""
    ## Artifacts

    - `summary.json`: `{summary_path}`
    - `records.jsonl`: `{summary_path.parent / "records.jsonl"}`
    - `output_dir`: `{output_dir}`

    Traceability:
    - `schema_version`: `{summary["schema_version"]}`
    - `oracle_policy_hash`: `{summary["oracle_policy_hash"]}`
    - `git_sha`: `{summary["git_sha"]}`
    - `split_ratio`: `{summary["split_ratio"]}`

    Reproducibility:
    - Sampler: `{_sampler_str}`
    - Seeds: `[{_seeds_str}]`
    """),
        kind="neutral",
    )
    return


if __name__ == "__main__":
    app.run()
