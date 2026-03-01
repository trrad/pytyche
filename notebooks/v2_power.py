"""Calibration Quality Dashboard — v2 pipeline.

Four-section dashboard: Recovery, Error Shape, Decision Quality, Per-Scenario Deep Dive.

Run interactive:
    marimo edit v2_power.py

Run headless validation:
    PYTYCHE_VALIDATE=1 python v2_power.py

Run headless smoke (parse only):
    python v2_power.py
"""

import marimo

__generated_with = "0.20.2"
app = marimo.App(width="full")


# ---------------------------------------------------------------------------
# Cell 1: Imports and banner
# ---------------------------------------------------------------------------


@app.cell
def _():
    import os
    import re

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    from pytyche.v2.calibrate import OracleConfig
    from pytyche.v2.generate_scenarios import (
        heavy_tail_scenario,
        nonlinear_scenario,
        nuisance_inflation_scenario,
        reversal_scenario,
        sparse_benefit_scenario,
    )
    from pytyche.v2.runner import run_suite_parallel

    mo.callout(
        mo.md(
            """
## Calibration Quality Dashboard

Primary questions:
1. Are estimated effects calibrated against truth? (**Recovery**)
2. How does estimation error distribute across decision quadrants? (**Error Shape**)
3. Are power and false-positive rates acceptable? (**Decision Quality**)
4. Which scenarios are worst — and why? (**Per-Scenario Deep Dive**)
"""
        ),
        kind="info",
    )
    return (
        OracleConfig,
        go,
        heavy_tail_scenario,
        mo,
        nonlinear_scenario,
        np,
        nuisance_inflation_scenario,
        os,
        pd,
        px,
        re,
        reversal_scenario,
        run_suite_parallel,
        sparse_benefit_scenario,
    )


# ---------------------------------------------------------------------------
# Cell 2: Validate mode detection
# ---------------------------------------------------------------------------


@app.cell
def _(os):
    validate_mode = bool(os.environ.get("PYTYCHE_VALIDATE"))
    if validate_mode:
        print("[validate] mode=on — running minimal scenario set")
    return (validate_mode,)


# ---------------------------------------------------------------------------
# Cell 3: Label mappings
# ---------------------------------------------------------------------------


@app.cell
def _():
    CONTROL_LABELS: dict[str, str] = {
        # Simulation controls
        "n_visitors": "Visitors per experiment",
        "n_seeds": "Simulation runs",
        "ci_level": "Credible interval level",
        "treatment_allocation": "% traffic to treatment",
        # Oracle thresholds
        "ship_threshold": "Minimum effect to ship",
        "null_epsilon": "Harm detection threshold",
        # Monitoring thresholds
        "expected_loss_tolerance": "Maximum acceptable risk",
        "p_positive_threshold": "Required confidence",
        "p_better_threshold": "Required improvement confidence",
        "harm_threshold": "Harm evidence threshold",
        "futility_threshold": "Futility evidence threshold",
    }

    METRIC_FAMILY_LABELS: dict[str, str] = {
        "binary": "Conversion Rate",
        "hurdle_real": "Revenue per Visitor",
    }

    return CONTROL_LABELS, METRIC_FAMILY_LABELS


# ---------------------------------------------------------------------------
# Cell 4: Simulation controls (changing these triggers re-simulation)
# ---------------------------------------------------------------------------


@app.cell
def _(CONTROL_LABELS, mo):
    n_visitors = mo.ui.slider(
        start=500,
        stop=50000,
        step=500,
        value=5000,
        label=CONTROL_LABELS["n_visitors"],
    )
    n_seeds = mo.ui.slider(
        start=5,
        stop=100,
        step=5,
        value=20,
        label=CONTROL_LABELS["n_seeds"],
    )
    ci_level = mo.ui.slider(
        start=0.50,
        stop=0.99,
        step=0.01,
        value=0.80,
        label=CONTROL_LABELS["ci_level"],
    )
    treatment_allocation = mo.ui.slider(
        start=0.1,
        stop=0.9,
        step=0.05,
        value=0.5,
        label=CONTROL_LABELS["treatment_allocation"],
    )

    run_button = mo.ui.run_button(label="Run simulation")

    simulation_controls = mo.vstack(
        [
            mo.md("### Simulation Controls"),
            mo.md("_Changing these will trigger a full re-simulation._"),
            n_visitors,
            n_seeds,
            ci_level,
            treatment_allocation,
            run_button,
        ]
    )
    return (
        ci_level,
        n_seeds,
        n_visitors,
        run_button,
        simulation_controls,
        treatment_allocation,
    )


# ---------------------------------------------------------------------------
# Cell 5: Threshold controls (instant re-evaluation, no re-simulation)
# ---------------------------------------------------------------------------


@app.cell
def _(CONTROL_LABELS, mo):
    ship_threshold = mo.ui.slider(
        start=0.0,
        stop=0.10,
        step=0.005,
        value=0.01,
        label=CONTROL_LABELS["ship_threshold"],
    )
    null_epsilon = mo.ui.slider(
        start=0.0,
        stop=0.10,
        step=0.005,
        value=0.005,
        label=CONTROL_LABELS["null_epsilon"],
    )
    expected_loss_tolerance = mo.ui.slider(
        start=0.001,
        stop=0.05,
        step=0.001,
        value=0.01,
        label=CONTROL_LABELS["expected_loss_tolerance"],
    )
    p_positive_threshold = mo.ui.slider(
        start=0.5,
        stop=0.99,
        step=0.01,
        value=0.90,
        label=CONTROL_LABELS["p_positive_threshold"],
    )
    p_better_threshold = mo.ui.slider(
        start=0.5,
        stop=0.99,
        step=0.01,
        value=0.80,
        label=CONTROL_LABELS["p_better_threshold"],
    )
    harm_threshold = mo.ui.slider(
        start=0.5,
        stop=0.99,
        step=0.01,
        value=0.95,
        label=CONTROL_LABELS["harm_threshold"],
    )
    futility_threshold = mo.ui.slider(
        start=0.5,
        stop=0.99,
        step=0.01,
        value=0.95,
        label=CONTROL_LABELS["futility_threshold"],
    )

    oracle_controls = mo.vstack(
        [
            mo.md("**Oracle thresholds** (define what the correct decision is)"),
            ship_threshold,
            null_epsilon,
        ]
    )
    monitoring_controls = mo.vstack(
        [
            mo.md("**Monitoring thresholds** (define what decision the system makes)"),
            expected_loss_tolerance,
            p_positive_threshold,
            p_better_threshold,
            harm_threshold,
            futility_threshold,
        ]
    )

    threshold_controls = mo.vstack(
        [
            mo.md("### Threshold Controls"),
            mo.md("_Changing these triggers instant re-evaluation — no re-simulation needed._"),
            oracle_controls,
            monitoring_controls,
        ]
    )
    return (
        expected_loss_tolerance,
        futility_threshold,
        harm_threshold,
        monitoring_controls,
        null_epsilon,
        oracle_controls,
        p_better_threshold,
        p_positive_threshold,
        ship_threshold,
        threshold_controls,
    )


# ---------------------------------------------------------------------------
# Cell 6: Control panel layout
# ---------------------------------------------------------------------------


@app.cell
def _(mo, simulation_controls, threshold_controls):
    mo.hstack([simulation_controls, threshold_controls], gap=4, align="start")
    return


# ---------------------------------------------------------------------------
# Cell 7: Simulation — run_suite_parallel
# ---------------------------------------------------------------------------


@app.cell
def _(
    OracleConfig,
    ci_level,
    heavy_tail_scenario,
    mo,
    n_seeds,
    n_visitors,
    nonlinear_scenario,
    nuisance_inflation_scenario,
    null_epsilon,
    reversal_scenario,
    run_button,
    run_suite_parallel,
    ship_threshold,
    sparse_benefit_scenario,
    treatment_allocation,
    validate_mode,
):
    if not validate_mode:
        mo.stop(
            not run_button.value,
            mo.callout(mo.md("Click **Run simulation** to execute."), kind="warn"),
        )

    if validate_mode:
        _n_visitors = 500
        _n_seeds = 2
        _ci_level = 0.80
        _treatment_allocation = 0.5
        _ship_threshold = 0.01
        _null_epsilon = 0.005
        _max_workers = 1
    else:
        _n_visitors = int(n_visitors.value)
        _n_seeds = int(n_seeds.value)
        _ci_level = float(ci_level.value)
        _treatment_allocation = float(treatment_allocation.value)
        _ship_threshold = float(ship_threshold.value)
        _null_epsilon = float(null_epsilon.value)
        _max_workers = 8

    _oracle = OracleConfig(
        ship_threshold=_ship_threshold,
        null_epsilon=_null_epsilon,
    )

    _seeds = list(range(42, 42 + _n_seeds))

    _scenario_builders = [
        (reversal_scenario, {"n_visitors": _n_visitors, "treatment_allocation": _treatment_allocation}),
        (sparse_benefit_scenario, {"n_visitors": _n_visitors, "treatment_allocation": _treatment_allocation}),
        (nonlinear_scenario, {"n_visitors": _n_visitors, "treatment_allocation": _treatment_allocation}),
        (nuisance_inflation_scenario, {"n_visitors": _n_visitors, "treatment_allocation": _treatment_allocation}),
        (heavy_tail_scenario, {"n_visitors": _n_visitors, "treatment_allocation": _treatment_allocation}),
    ]

    all_records = run_suite_parallel(
        scenarios=_scenario_builders,
        seeds=_seeds,
        oracle=_oracle,
        sampling=None,
        ci_level=_ci_level,
        max_workers=_max_workers,
    )

    if validate_mode:
        assert len(all_records) > 0, "[validate] expected at least one CalibrationRecord"
        print(f"[validate] records={len(all_records)}, scenarios={len(_scenario_builders)}, seeds={len(_seeds)}")
        mo.stop(True)

    mo.callout(
        mo.md(
            f"Completed **{len(all_records)}** runs across **{len(_scenario_builders)}** scenarios "
            f"({_n_seeds} seeds each)."
        ),
        kind="success",
    )
    return (all_records,)


# ---------------------------------------------------------------------------
# Cell 8: Records DataFrame construction
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, all_records, np, pd, re):
    METRIC_FAMILY_LABELS_LOCAL = METRIC_FAMILY_LABELS

    def _parse_value(raw: str):
        if re.fullmatch(r"-?\d+", raw):
            return int(raw)
        try:
            return float(raw)
        except ValueError:
            return raw

    def _parse_scenario_id(sid: str) -> tuple[str, dict[str, object]]:
        parts = sid.split("|")
        scenario_class = parts[0]
        knobs: dict[str, object] = {}
        for token in parts[1:]:
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            knobs[key] = _parse_value(value)
        return scenario_class, knobs

    def _decision_quadrant(oracle_decision: str, decision: str) -> str:
        return f"{oracle_decision.upper()}\u2192{decision.upper()}"

    rows = []
    for _record in all_records:
        _scenario_class, _knobs = _parse_scenario_id(_record.scenario_id)
        _metric_family_raw = _record.metric_family.value
        rows.append(
            {
                # Core CalibrationRecord fields
                "scenario_id": _record.scenario_id,
                "seed": _record.seed,
                "analysis_mode": _record.analysis_mode.value,
                "effect": _record.effect,
                "metric_id": _record.metric_id,
                "metric_family": _metric_family_raw,
                "metric_family_label": METRIC_FAMILY_LABELS_LOCAL.get(
                    _metric_family_raw, _metric_family_raw
                ),
                "effect_components": _record.effect_components,
                "estimator_id": _record.estimator_id,
                "estimated_lift": _record.estimated_lift,
                "ci_low": _record.ci_low,
                "ci_high": _record.ci_high,
                "ci_level": _record.ci_level,
                "probability_positive": _record.probability_positive,
                "probability_better": _record.probability_better,
                "probability_harmful": _record.probability_harmful,
                "expected_loss_baseline": _record.expected_loss_baseline,
                "expected_loss_comparison": _record.expected_loss_comparison,
                "decision": _record.decision.value,
                "oracle_decision": _record.oracle_decision.value,
                "decision_correct": bool(_record.decision_correct)
                if _record.decision_correct is not None
                else None,
                "regret": _record.regret,
                # Parsed from scenario_id
                "scenario_class": _scenario_class,
                "n_visitors": _knobs.get("n_visitors"),
                "treatment_allocation": _knobs.get("treatment_allocation"),
                "benefit_prevalence": _knobs.get("benefit_prevalence"),
                "n_nuisance": _knobs.get("n_nuisance"),
                "severity_sigma": _knobs.get("severity_sigma"),
                # Derived columns
                "error": _record.estimated_lift - _record.effect,
                "decision_quadrant": _decision_quadrant(
                    _record.oracle_decision.value, _record.decision.value
                ),
                # Convenience booleans
                "covered": _record.ci_low <= _record.effect <= _record.ci_high,
                "conv_effect": _record.effect_components.get("conv_effect"),
                "aov_effect": _record.effect_components.get("aov_effect"),
            }
        )

    records_df = pd.DataFrame(rows)

    _overall_coverage = float(records_df["covered"].mean()) if len(records_df) else float("nan")
    _overall_rmse = (
        float(np.sqrt(np.mean(np.square(records_df["error"])))) if len(records_df) else float("nan")
    )

    print(
        f"[records_df] rows={len(records_df)}, "
        f"scenarios={records_df['scenario_id'].nunique()}, "
        f"coverage={_overall_coverage:.3f}, "
        f"rmse={_overall_rmse:.4f}"
    )

    return records_df, _decision_quadrant, _parse_scenario_id


# ---------------------------------------------------------------------------
# Cells 9+: Visualization sections (Tasks 8–11)
# ---------------------------------------------------------------------------

# TODO Task 9: Error Shape section
#   - Conditional error distributions per decision_quadrant (4 panels)
#   - Metric-native units
#   - Plain-English narration per quadrant

# TODO Task 10: Decision Quality section
#   - Power curve: P(ship | oracle=ship) vs n_visitors
#   - FPR curve: P(ship | oracle≠ship) vs n_visitors
#   - Confusion matrix 2×2 (Ship vs Hold) with per-cell counts and mean regret
#   - Expand toggle for full 3×3 breakdown
#   - Threshold sensitivity from sliders (re-evaluates stored posterior summaries)

# TODO Task 11: Per-Scenario Deep Dive section
#   - Scenario ranking table sorted by mean regret (worst-first)
#   - Expandable panels: recovery scatter, error distribution, confusion matrix per scenario
#   - Hurdle decomposition: conv_effect vs aov_effect breakdown


# ---------------------------------------------------------------------------
# Cell 9: Summary scorecard (Task 8.1)
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, mo, np, pd, records_df):
    def _compute_scorecard(df: pd.DataFrame) -> pd.DataFrame:
        """Compute per-metric_family summary statistics from records DataFrame."""
        rows = []
        for family_raw, group in df.groupby("metric_family"):
            label = METRIC_FAMILY_LABELS.get(family_raw, family_raw)
            coverage = float(group["covered"].mean()) if len(group) else float("nan")
            bias = float(group["error"].mean()) if len(group) else float("nan")
            rmse = (
                float(np.sqrt(np.mean(np.square(group["error"]))))
                if len(group)
                else float("nan")
            )
            false_ship_mask = (group["decision"] == "ship") & (group["oracle_decision"] != "ship")
            false_ship_rate = float(false_ship_mask.mean()) if len(group) else float("nan")
            missed_win_mask = (group["decision"] != "ship") & (group["oracle_decision"] == "ship")
            missed_win_rate = float(missed_win_mask.mean()) if len(group) else float("nan")
            regret_values = group["regret"].dropna()
            mean_regret = float(regret_values.mean()) if len(regret_values) else float("nan")
            median_regret = float(regret_values.median()) if len(regret_values) else float("nan")
            rows.append(
                {
                    "Metric Family": label,
                    "Coverage": f"{coverage:.1%}",
                    "Bias": f"{bias:+.4f}",
                    "RMSE": f"{rmse:.4f}",
                    "False Ship Rate": f"{false_ship_rate:.1%}",
                    "Missed Win Rate": f"{missed_win_rate:.1%}",
                    "Mean Regret": f"{mean_regret:.4f}" if not np.isnan(mean_regret) else "—",
                    "Median Regret": f"{median_regret:.4f}" if not np.isnan(median_regret) else "—",
                }
            )
        return pd.DataFrame(rows)

    _scorecard_df = _compute_scorecard(records_df)

    scorecard_table = mo.vstack(
        [
            mo.md("### Summary Scorecard"),
            mo.ui.table(_scorecard_df, selection=None),
        ]
    )
    return (scorecard_table,)


# ---------------------------------------------------------------------------
# Cell 10: Recovery — estimated vs true lift scatter (Task 8.2, part 1)
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, mo, pd, px, records_df):
    def _make_recovery_scatter(df: pd.DataFrame):
        """Render estimated vs true lift scatter, faceted by metric family."""
        # Apply plain-English labels for facet titles
        _df = df.copy()
        _df["Metric Family"] = _df["metric_family"].map(
            lambda v: METRIC_FAMILY_LABELS.get(v, v)
        )

        # Compute a common range for the identity line across all data
        _all_values = pd.concat([_df["effect"], _df["estimated_lift"]])
        _vmin = float(_all_values.min())
        _vmax = float(_all_values.max())

        fig = px.scatter(
            _df,
            x="effect",
            y="estimated_lift",
            color="scenario_class",
            facet_col="Metric Family",
            opacity=0.5,
            labels={
                "effect": "True Lift",
                "estimated_lift": "Estimated Lift",
                "scenario_class": "Scenario",
            },
            title="Estimated vs True Lift by Metric Family",
        )

        # Add identity line (y = x) to each facet
        fig.add_shape(
            type="line",
            x0=_vmin,
            y0=_vmin,
            x1=_vmax,
            y1=_vmax,
            line=dict(color="black", width=1, dash="dash"),
            row="all",
            col="all",
        )

        fig.update_layout(height=450)
        return fig

    recovery_scatter = _make_recovery_scatter(records_df)
    return (recovery_scatter,)


# ---------------------------------------------------------------------------
# Cell 11: Recovery — coverage rate vs nominal CI level (Task 8.2, part 2)
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, ci_level, mo, pd, px, records_df):
    def _make_coverage_chart(df: pd.DataFrame, nominal_level: float):
        """Show actual coverage vs nominal CI level by scenario × metric family."""
        _df = df.copy()
        _df["Metric Family"] = _df["metric_family"].map(
            lambda v: METRIC_FAMILY_LABELS.get(v, v)
        )

        _grouped = (
            _df.groupby(["scenario_class", "Metric Family"])["covered"]
            .mean()
            .reset_index()
            .rename(columns={"covered": "Actual Coverage", "scenario_class": "Scenario"})
        )

        fig = px.bar(
            _grouped,
            x="Scenario",
            y="Actual Coverage",
            color="Metric Family",
            barmode="group",
            title=f"Coverage Rate vs Nominal {nominal_level:.0%} CI Level",
            labels={"Actual Coverage": "Actual Coverage Rate"},
        )

        # Reference line at nominal level
        fig.add_hline(
            y=nominal_level,
            line_dash="dash",
            line_color="black",
            annotation_text=f"Nominal {nominal_level:.0%}",
            annotation_position="top right",
        )

        fig.update_yaxes(range=[0, 1])
        fig.update_layout(height=400)
        return fig

    _nominal = float(ci_level.value)
    coverage_chart = _make_coverage_chart(records_df, _nominal)
    return (coverage_chart,)


# ---------------------------------------------------------------------------
# Cell 12: Threshold re-evaluation (Task 9.3)
# ---------------------------------------------------------------------------


@app.cell
def _(
    expected_loss_tolerance,
    futility_threshold,
    harm_threshold,
    null_epsilon,
    p_better_threshold,
    p_positive_threshold,
    pd,
    records_df,
    ship_threshold,
):
    from pytyche.v2.calibrate import (
        OracleConfig as _OracleConfig,
        _decision_correct,
        _oracle_decision,
        _regret,
    )
    from pytyche.v2.contracts import Decision as _Decision

    def _monitoring_decision(
        probability_positive: float,
        probability_better: float,
        probability_harmful: float,
        expected_loss_comparison: float,
        expected_loss_tolerance_val: float,
        p_positive_threshold_val: float,
        p_better_threshold_val: float,
        harm_threshold_val: float,
        futility_threshold_val: float,
    ) -> str:
        """Re-apply monitoring cutoff equations from comparison.py:262-277.

        Priority order:
        1. SHIP: expected_loss < tolerance AND p_positive > threshold AND p_better > threshold
        2. STOP (harm): probability_harmful > harm_threshold
        3. STOP (futility): probability_better < futility_threshold
        4. CONTINUE: otherwise
        """
        if (
            expected_loss_comparison < expected_loss_tolerance_val
            and probability_positive > p_positive_threshold_val
            and probability_better > p_better_threshold_val
        ):
            return _Decision.SHIP.value
        if probability_harmful > harm_threshold_val:
            return _Decision.STOP.value
        if probability_better < futility_threshold_val:
            return _Decision.STOP.value
        return _Decision.CONTINUE.value

    def _reevaluate_thresholds(
        df: pd.DataFrame,
        ship_threshold_val: float,
        null_epsilon_val: float,
        expected_loss_tolerance_val: float,
        p_positive_threshold_val: float,
        p_better_threshold_val: float,
        harm_threshold_val: float,
        futility_threshold_val: float,
    ) -> pd.DataFrame:
        """Re-evaluate oracle and monitoring decisions using current threshold slider values.

        Returns a new DataFrame with updated oracle_decision, decision, decision_correct,
        regret, and decision_quadrant columns. Does not re-run MCMC.

        The Recovery section uses the original records_df — it depends on estimation
        accuracy, not threshold choices — so only call this for Error Shape, Decision
        Quality, and Per-Scenario sections.
        """
        _oracle_cfg = _OracleConfig(
            ship_threshold=ship_threshold_val,
            null_epsilon=null_epsilon_val,
        )
        result = df.copy()

        new_oracle = result["effect"].apply(
            lambda e: _oracle_decision(float(e), _oracle_cfg).value
        )
        new_decision = result.apply(
            lambda row: _monitoring_decision(
                float(row["probability_positive"]),
                float(row["probability_better"]),
                float(row["probability_harmful"]),
                float(row["expected_loss_comparison"]),
                expected_loss_tolerance_val,
                p_positive_threshold_val,
                p_better_threshold_val,
                harm_threshold_val,
                futility_threshold_val,
            ),
            axis=1,
        )

        result["oracle_decision"] = new_oracle
        result["decision"] = new_decision
        result["decision_correct"] = result.apply(
            lambda row: bool(
                _decision_correct(
                    _Decision(row["oracle_decision"]),
                    _Decision(row["decision"]),
                )
            ),
            axis=1,
        )
        result["regret"] = result.apply(
            lambda row: _regret(
                float(row["effect"]),
                _Decision(row["oracle_decision"]),
                _Decision(row["decision"]),
            ),
            axis=1,
        )
        result["decision_quadrant"] = result.apply(
            lambda row: f"{row['oracle_decision'].upper()}\u2192{row['decision'].upper()}",
            axis=1,
        )
        return result

    eval_df = _reevaluate_thresholds(
        records_df,
        ship_threshold_val=float(ship_threshold.value),
        null_epsilon_val=float(null_epsilon.value),
        expected_loss_tolerance_val=float(expected_loss_tolerance.value),
        p_positive_threshold_val=float(p_positive_threshold.value),
        p_better_threshold_val=float(p_better_threshold.value),
        harm_threshold_val=float(harm_threshold.value),
        futility_threshold_val=float(futility_threshold.value),
    )
    return (eval_df,)


# ---------------------------------------------------------------------------
# Cell 13: Error shape section (Task 9.1)
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, eval_df, go, mo, np, pd):
    # Quadrant narrations — plain English for each decision quadrant
    _QUADRANT_NARRATIONS: dict[str, str] = {
        "SHIP→SHIP": (
            "True Positive: We shipped a genuinely beneficial treatment. "
            "Estimation errors here are the gap between what we thought we'd gain and what truth delivered."
        ),
        "CONTINUE→SHIP": (
            "False Ship: We shipped a treatment that the oracle would have held. "
            "These errors reveal how far off our estimates were when we overcalled a winner."
        ),
        "STOP→SHIP": (
            "False Ship (from STOP): We shipped a treatment the oracle flagged as harmful or futile. "
            "The rarest and most dangerous quadrant."
        ),
        "SHIP→CONTINUE": (
            "Missed Win (CONTINUE): We kept collecting data on a winner. "
            "Estimation errors here often cluster near zero — the treatment looked borderline."
        ),
        "SHIP→STOP": (
            "Missed Win (STOP): We incorrectly stopped a genuinely beneficial treatment. "
            "High regret: we not only failed to ship, we actively abandoned it."
        ),
        "CONTINUE→CONTINUE": (
            "True Negative (CONTINUE): We waited on a treatment the oracle agrees should wait. "
            "Low-stakes correct decisions; estimation error is noise around the null."
        ),
        "STOP→CONTINUE": (
            "True Negative (CONTINUE on oracle STOP): Oracle says stop, we continued. "
            "Correct in ship-is-irreversible semantics — neither shipped."
        ),
        "CONTINUE→STOP": (
            "True Negative (STOP on oracle CONTINUE): Oracle says continue, we stopped. "
            "Correct in ship-is-irreversible semantics — neither shipped."
        ),
        "STOP→STOP": (
            "True Negative: We correctly stopped a harmful or futile treatment. "
            "Estimation errors cluster on the negative side."
        ),
    }

    def _make_error_shape_fig(df: pd.DataFrame) -> go.Figure:
        """Render conditional error distributions, one subplot per decision quadrant.

        Faceted by metric_family — binary and hurdle_real are never mixed.
        Each subplot shows a histogram of error (estimated_lift - effect) in
        metric-native units for records in that decision quadrant.
        """
        families = sorted(df["metric_family"].unique())
        quadrants = sorted(df["decision_quadrant"].unique())
        n_quadrants = len(quadrants)
        n_families = len(families)

        if n_quadrants == 0 or n_families == 0:
            fig = go.Figure()
            fig.update_layout(title="No data available")
            return fig

        # One row per metric family, one column per decision quadrant
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=n_families,
            cols=n_quadrants,
            subplot_titles=[
                f"{METRIC_FAMILY_LABELS.get(f, f)} | {q}"
                for f in families
                for q in quadrants
            ],
            shared_xaxes=False,
            shared_yaxes=False,
            vertical_spacing=0.15,
            horizontal_spacing=0.08,
        )

        for row_idx, family in enumerate(families, start=1):
            family_df = df[df["metric_family"] == family]
            for col_idx, quadrant in enumerate(quadrants, start=1):
                q_df = family_df[family_df["decision_quadrant"] == quadrant]
                errors = q_df["error"].dropna()

                if len(errors) == 0:
                    # Add invisible trace so subplot axes still render
                    fig.add_trace(
                        go.Scatter(x=[], y=[], mode="markers", showlegend=False),
                        row=row_idx,
                        col=col_idx,
                    )
                    continue

                median_err = float(np.median(errors))
                count = len(errors)

                fig.add_trace(
                    go.Histogram(
                        x=list(errors),
                        name=quadrant,
                        showlegend=(row_idx == 1 and col_idx == 1),
                        marker_color="#636EFA",
                        opacity=0.75,
                        hovertemplate=(
                            f"<b>{quadrant}</b><br>"
                            f"Error: %{{x:.4f}}<br>"
                            f"Count: %{{y}}<br>"
                            f"n={count}, median={median_err:+.4f}"
                            "<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=col_idx,
                )

                # Zero reference line
                fig.add_vline(
                    x=0,
                    line_dash="dash",
                    line_color="red",
                    line_width=1,
                    row=row_idx,
                    col=col_idx,
                )

        # Axis labels: x-axis label depends on metric family
        _family_units = {
            "binary": "Error (rate)",
            "hurdle_real": "Error ($/visitor)",
        }
        for row_idx, family in enumerate(families, start=1):
            unit_label = _family_units.get(family, "Error (metric-native units)")
            for col_idx in range(1, n_quadrants + 1):
                axis_key = f"xaxis{(row_idx - 1) * n_quadrants + col_idx}"
                if axis_key == "xaxis1":
                    axis_key = "xaxis"
                fig.update_layout(
                    **{axis_key: {"title_text": unit_label}}
                )

        fig.update_layout(
            height=350 * n_families,
            title_text="Error Distribution by Decision Quadrant",
            showlegend=False,
        )
        return fig

    def _make_narration_table(df: pd.DataFrame) -> str:
        """Build a markdown narration table for each observed decision quadrant."""
        quadrants = sorted(df["decision_quadrant"].unique())
        lines = ["| Quadrant | n | Median Error | Interpretation |", "|---|---|---|---|"]
        for q in quadrants:
            q_df = df[df["decision_quadrant"] == q]
            errors = q_df["error"].dropna()
            n = len(q_df)
            if len(errors) > 0:
                median_err = float(np.median(errors))
                median_str = f"{median_err:+.4f}"
            else:
                median_str = "—"
            narration = _QUADRANT_NARRATIONS.get(q, f"Decision quadrant {q}.")
            lines.append(f"| **{q}** | {n} | {median_str} | {narration} |")
        return "\n".join(lines)

    _error_fig = _make_error_shape_fig(eval_df)
    _narration_md = _make_narration_table(eval_df)

    error_shape_fig = mo.vstack(
        [
            mo.md(
                "Estimation error (estimated lift − true lift) in metric-native units, "
                "conditioned on the decision quadrant. The red dashed line marks zero error. "
                "Faceted by metric family — binary and revenue are never mixed."
            ),
            mo.ui.plotly(_error_fig),
            mo.md("#### Quadrant Narrations"),
            mo.md(_narration_md),
        ]
    )
    return (error_shape_fig,)


# ---------------------------------------------------------------------------
# Cell 14: Decision quality section (Task 9.2)
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, eval_df, go, mo, np, pd):
    from plotly.subplots import make_subplots as _make_subplots

    def _compute_power_fpr(df: pd.DataFrame) -> pd.DataFrame:
        """Compute power and FPR per metric family.

        Power  = P(ship | oracle=ship)
        FPR    = P(ship | oracle!=ship)
        """
        rows = []
        for family_raw, group in df.groupby("metric_family"):
            label = METRIC_FAMILY_LABELS.get(family_raw, family_raw)

            oracle_ship = group[group["oracle_decision"] == "ship"]
            oracle_not_ship = group[group["oracle_decision"] != "ship"]

            power = float((oracle_ship["decision"] == "ship").mean()) if len(oracle_ship) > 0 else float("nan")
            fpr = float((oracle_not_ship["decision"] == "ship").mean()) if len(oracle_not_ship) > 0 else float("nan")

            rows.append(
                {
                    "Metric Family": label,
                    "metric_family": family_raw,
                    "Power P(ship|oracle=ship)": power,
                    "FPR P(ship|oracle≠ship)": fpr,
                    "n_oracle_ship": len(oracle_ship),
                    "n_oracle_not_ship": len(oracle_not_ship),
                }
            )
        return pd.DataFrame(rows)

    def _make_power_fpr_fig(stats_df: pd.DataFrame) -> go.Figure:
        """Render power and FPR as side-by-side bar charts per metric family."""
        if len(stats_df) == 0:
            fig = go.Figure()
            fig.update_layout(title="No data available")
            return fig

        fig = _make_subplots(
            rows=1,
            cols=2,
            subplot_titles=["Power: P(ship | oracle=ship)", "FPR: P(ship | oracle≠ship)"],
            shared_yaxes=True,
        )

        colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]

        for i, row in stats_df.iterrows():
            color = colors[int(i) % len(colors)]
            label = row["Metric Family"]
            n_power = int(row["n_oracle_ship"])
            n_fpr = int(row["n_oracle_not_ship"])

            power_val = row["Power P(ship|oracle=ship)"]
            fpr_val = row["FPR P(ship|oracle≠ship)"]

            # Power bar
            fig.add_trace(
                go.Bar(
                    x=[label],
                    y=[power_val if not np.isnan(power_val) else 0],
                    name=label,
                    marker_color=color,
                    showlegend=(i == 0),
                    hovertemplate=(
                        f"<b>{label}</b><br>"
                        f"Power: {power_val:.1%}<br>"
                        f"n (oracle=ship): {n_power}"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

            # FPR bar
            fig.add_trace(
                go.Bar(
                    x=[label],
                    y=[fpr_val if not np.isnan(fpr_val) else 0],
                    name=label,
                    marker_color=color,
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{label}</b><br>"
                        f"FPR: {fpr_val:.1%}<br>"
                        f"n (oracle≠ship): {n_fpr}"
                        "<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )

        fig.update_yaxes(range=[0, 1], title_text="Rate", row=1, col=1)
        fig.update_yaxes(range=[0, 1], row=1, col=2)
        fig.update_layout(
            height=400,
            title_text="Decision Quality: Power and False Positive Rate",
            barmode="group",
        )
        return fig

    def _make_confusion_matrix(df: pd.DataFrame, expanded: bool = False) -> go.Figure:
        """Render a confusion matrix (oracle_decision vs actual decision) with counts and mean regret.

        Default (expanded=False): 2x2 — Ship vs Hold (CONTINUE+STOP merged).
        Expanded (expanded=True): 3x3 — SHIP, CONTINUE, STOP.
        """
        if expanded:
            _decisions = ["ship", "continue", "stop"]
            _labels = ["SHIP", "CONTINUE", "STOP"]
        else:
            # Collapse CONTINUE and STOP → Hold
            _decisions = ["ship", "hold"]
            _labels = ["Ship", "Hold"]
            df = df.copy()
            df["oracle_decision_2x2"] = df["oracle_decision"].apply(
                lambda d: "ship" if d == "ship" else "hold"
            )
            df["decision_2x2"] = df["decision"].apply(
                lambda d: "ship" if d == "ship" else "hold"
            )

        oracle_col = "oracle_decision_2x2" if not expanded else "oracle_decision"
        actual_col = "decision_2x2" if not expanded else "decision"

        # Build count and regret matrices (rows = oracle, cols = actual)
        count_matrix = np.zeros((len(_decisions), len(_decisions)), dtype=int)
        regret_matrix = np.full((len(_decisions), len(_decisions)), float("nan"))

        for r_idx, oracle_d in enumerate(_decisions):
            for c_idx, actual_d in enumerate(_decisions):
                mask = (df[oracle_col] == oracle_d) & (df[actual_col] == actual_d)
                cell_df = df[mask]
                count_matrix[r_idx, c_idx] = len(cell_df)
                regret_vals = cell_df["regret"].dropna()
                if len(regret_vals) > 0:
                    regret_matrix[r_idx, c_idx] = float(regret_vals.mean())

        # Build annotation text: "count\nregret=X.XXXX"
        annotations = []
        for r_idx in range(len(_decisions)):
            for c_idx in range(len(_decisions)):
                count = count_matrix[r_idx, c_idx]
                regret = regret_matrix[r_idx, c_idx]
                if np.isnan(regret):
                    ann = f"n={count}<br>regret=—"
                else:
                    ann = f"n={count}<br>regret={regret:.4f}"
                annotations.append(
                    dict(
                        text=ann,
                        x=c_idx,
                        y=r_idx,
                        xref="x",
                        yref="y",
                        showarrow=False,
                        font=dict(size=12),
                    )
                )

        title = (
            "Confusion Matrix (3×3: SHIP / CONTINUE / STOP)"
            if expanded
            else "Confusion Matrix (2×2: Ship vs Hold)"
        )

        fig = go.Figure(
            go.Heatmap(
                z=count_matrix.tolist(),
                x=_labels,
                y=_labels,
                colorscale="Blues",
                showscale=True,
                colorbar=dict(title="Count"),
                hovertemplate="Oracle: %{y}<br>Actual: %{x}<br>Count: %{z}<extra></extra>",
            )
        )
        fig.update_layout(
            title=title,
            xaxis_title="Actual Decision",
            yaxis_title="Oracle Decision",
            annotations=annotations,
            height=420,
        )
        return fig

    _power_fpr_stats = _compute_power_fpr(eval_df)
    _power_fpr_fig = _make_power_fpr_fig(_power_fpr_stats)
    _confusion_2x2 = _make_confusion_matrix(eval_df, expanded=False)
    _confusion_3x3 = _make_confusion_matrix(eval_df, expanded=True)

    # Power/FPR summary as text metrics
    _metric_lines = []
    for _, _row in _power_fpr_stats.iterrows():
        _fam = _row["Metric Family"]
        _pw = _row["Power P(ship|oracle=ship)"]
        _fp = _row["FPR P(ship|oracle≠ship)"]
        _pw_str = f"{_pw:.1%}" if not np.isnan(_pw) else "—"
        _fp_str = f"{_fp:.1%}" if not np.isnan(_fp) else "—"
        _metric_lines.append(f"**{_fam}**: Power = {_pw_str} | FPR = {_fp_str}")

    _metrics_md = "  \n".join(_metric_lines)

    decision_quality_parts = {
        "power_fpr_fig": _power_fpr_fig,
        "metrics_md": _metrics_md,
        "confusion_2x2": _confusion_2x2,
        "confusion_3x3": _confusion_3x3,
    }
    return (decision_quality_parts,)


# ---------------------------------------------------------------------------
# Cell 14b: Confusion toggle (must be separate — Marimo can't read UIElement.value in the cell that creates it)
# ---------------------------------------------------------------------------


@app.cell
def _(mo):
    confusion_toggle = mo.ui.switch(label="Show full 3×3 breakdown", value=False)
    return (confusion_toggle,)


# ---------------------------------------------------------------------------
# Cell 14c: Decision quality assembly (reads toggle value from upstream cell)
# ---------------------------------------------------------------------------


@app.cell
def _(confusion_toggle, decision_quality_parts, mo):
    decision_quality_content = mo.vstack(
        [
            mo.md("### Decision Quality — Power and False Positive Rate"),
            mo.md(
                "Power = P(ship | oracle=ship): rate at which we ship genuinely beneficial treatments.  \n"
                "FPR = P(ship | oracle≠ship): rate at which we ship treatments that should be held.  \n"
                "_Current n_visitors level — sweep requires re-simulation._"
            ),
            mo.md(decision_quality_parts["metrics_md"]),
            mo.ui.plotly(decision_quality_parts["power_fpr_fig"]),
            mo.md("### Confusion Matrix"),
            mo.md(
                "Rows = oracle decision (ground truth). Columns = actual decision (system output).  \n"
                "Default: 2×2 with CONTINUE and STOP merged into Hold  \n"
                "(ship-is-irreversible: the key distinction is ship vs not-ship).  \n"
                "Per-cell mean regret shown in metric-native units."
            ),
            confusion_toggle,
            mo.ui.plotly(
                decision_quality_parts["confusion_3x3"]
                if confusion_toggle.value
                else decision_quality_parts["confusion_2x2"]
            ),
        ]
    )
    return (decision_quality_content,)


# ---------------------------------------------------------------------------
# Cell 15: Scenario ranking table (Task 10.1)
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, eval_df, mo, np, pd):
    def _compute_scenario_ranking(df: pd.DataFrame) -> pd.DataFrame:
        """Compute per-(scenario_id, metric_family) summary stats sorted by mean_regret desc."""
        rows = []
        for (sid, family_raw), group in df.groupby(["scenario_id", "metric_family"]):
            label = METRIC_FAMILY_LABELS.get(family_raw, family_raw)
            regret_vals = group["regret"].dropna()
            mean_regret = float(regret_vals.mean()) if len(regret_vals) > 0 else float("nan")

            false_ship_mask = (group["decision"] == "ship") & (group["oracle_decision"] != "ship")
            false_ship_rate = float(false_ship_mask.mean()) if len(group) > 0 else float("nan")

            missed_win_mask = (group["decision"] != "ship") & (group["oracle_decision"] == "ship")
            missed_win_rate = float(missed_win_mask.mean()) if len(group) > 0 else float("nan")

            coverage = float(group["covered"].mean()) if len(group) > 0 else float("nan")

            rows.append(
                {
                    "scenario_id": sid,
                    "metric_family": label,
                    "mean_regret": mean_regret,
                    "false_ship_rate": false_ship_rate,
                    "missed_win_rate": missed_win_rate,
                    "coverage": coverage,
                }
            )

        ranking_df = pd.DataFrame(rows)
        ranking_df = ranking_df.sort_values("mean_regret", ascending=False).reset_index(drop=True)
        return ranking_df

    _ranking_df = _compute_scenario_ranking(eval_df)

    # Format for display
    _display_df = _ranking_df.copy()
    _display_df["mean_regret"] = _display_df["mean_regret"].apply(
        lambda v: f"{v:.4f}" if not np.isnan(v) else "—"
    )
    _display_df["false_ship_rate"] = _display_df["false_ship_rate"].apply(
        lambda v: f"{v:.1%}" if not np.isnan(v) else "—"
    )
    _display_df["missed_win_rate"] = _display_df["missed_win_rate"].apply(
        lambda v: f"{v:.1%}" if not np.isnan(v) else "—"
    )
    _display_df["coverage"] = _display_df["coverage"].apply(
        lambda v: f"{v:.1%}" if not np.isnan(v) else "—"
    )
    _display_df = _display_df.rename(
        columns={
            "scenario_id": "Scenario",
            "metric_family": "Metric Family",
            "mean_regret": "Mean Regret",
            "false_ship_rate": "False Ship Rate",
            "missed_win_rate": "Missed Win Rate",
            "coverage": "Coverage",
        }
    )

    scenario_ranking = mo.vstack(
        [
            mo.md("#### Scenario Ranking — Worst First by Mean Regret"),
            mo.ui.table(_display_df, selection=None),
        ]
    )
    return (scenario_ranking,)


# ---------------------------------------------------------------------------
# Cell 16: Per-scenario expandable panels (Task 10.2)
# ---------------------------------------------------------------------------


@app.cell
def _(METRIC_FAMILY_LABELS, eval_df, go, mo, np, pd, px, records_df):
    def _per_scenario_recovery_scatter(df: pd.DataFrame, scenario_id: str) -> go.Figure:
        """Single-facet recovery scatter for one scenario."""
        s_df = df[df["scenario_id"] == scenario_id].copy()
        if len(s_df) == 0:
            fig = go.Figure()
            fig.update_layout(title="No data")
            return fig

        _all_values = pd.concat([s_df["effect"], s_df["estimated_lift"]])
        _vmin = float(_all_values.min())
        _vmax = float(_all_values.max())

        fig = px.scatter(
            s_df,
            x="effect",
            y="estimated_lift",
            opacity=0.6,
            labels={"effect": "True Lift", "estimated_lift": "Estimated Lift"},
            title="Recovery: Estimated vs True Lift",
        )
        fig.add_shape(
            type="line",
            x0=_vmin,
            y0=_vmin,
            x1=_vmax,
            y1=_vmax,
            line=dict(color="black", width=1, dash="dash"),
        )
        fig.update_layout(height=350)
        return fig

    def _per_scenario_error_hist(df: pd.DataFrame, scenario_id: str) -> go.Figure:
        """Error distribution histogram for one scenario."""
        s_df = df[df["scenario_id"] == scenario_id]
        errors = s_df["error"].dropna()
        if len(errors) == 0:
            fig = go.Figure()
            fig.update_layout(title="No data")
            return fig

        fig = go.Figure(
            go.Histogram(
                x=list(errors),
                marker_color="#636EFA",
                opacity=0.75,
            )
        )
        fig.add_vline(x=0, line_dash="dash", line_color="red", line_width=1)
        fig.update_layout(
            title="Error Distribution",
            xaxis_title="Error (estimated − true)",
            yaxis_title="Count",
            height=300,
        )
        return fig

    def _per_scenario_confusion(df: pd.DataFrame, scenario_id: str) -> go.Figure:
        """2×2 confusion matrix for one scenario."""
        s_df = df[df["scenario_id"] == scenario_id].copy()
        if len(s_df) == 0:
            fig = go.Figure()
            fig.update_layout(title="No data")
            return fig

        s_df["oracle_2x2"] = s_df["oracle_decision"].apply(lambda d: "ship" if d == "ship" else "hold")
        s_df["actual_2x2"] = s_df["decision"].apply(lambda d: "ship" if d == "ship" else "hold")

        _decisions = ["ship", "hold"]
        _labels = ["Ship", "Hold"]
        count_matrix = np.zeros((2, 2), dtype=int)
        regret_matrix = np.full((2, 2), float("nan"))

        for r_idx, oracle_d in enumerate(_decisions):
            for c_idx, actual_d in enumerate(_decisions):
                mask = (s_df["oracle_2x2"] == oracle_d) & (s_df["actual_2x2"] == actual_d)
                cell_df = s_df[mask]
                count_matrix[r_idx, c_idx] = len(cell_df)
                regret_vals = cell_df["regret"].dropna()
                if len(regret_vals) > 0:
                    regret_matrix[r_idx, c_idx] = float(regret_vals.mean())

        annotations = []
        for r_idx in range(2):
            for c_idx in range(2):
                count = count_matrix[r_idx, c_idx]
                regret = regret_matrix[r_idx, c_idx]
                ann = f"n={count}<br>regret={'—' if np.isnan(regret) else f'{regret:.4f}'}"
                annotations.append(
                    dict(
                        text=ann,
                        x=c_idx,
                        y=r_idx,
                        xref="x",
                        yref="y",
                        showarrow=False,
                        font=dict(size=11),
                    )
                )

        fig = go.Figure(
            go.Heatmap(
                z=count_matrix.tolist(),
                x=_labels,
                y=_labels,
                colorscale="Blues",
                showscale=False,
                hovertemplate="Oracle: %{y}<br>Actual: %{x}<br>Count: %{z}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Confusion Matrix (Ship vs Hold)",
            xaxis_title="Actual Decision",
            yaxis_title="Oracle Decision",
            annotations=annotations,
            height=300,
        )
        return fig

    def _per_scenario_hurdle_scatter(df: pd.DataFrame, scenario_id: str) -> go.Figure:
        """Conversion effect vs AOV effect error breakdown for hurdle scenarios."""
        s_df = df[(df["scenario_id"] == scenario_id) & (df["metric_family"] == "hurdle_real")].copy()
        s_df = s_df.dropna(subset=["conv_effect", "aov_effect"])
        if len(s_df) == 0:
            fig = go.Figure()
            fig.update_layout(title="No hurdle data available")
            return fig

        fig = px.scatter(
            s_df,
            x="conv_effect",
            y="aov_effect",
            color="decision_quadrant",
            opacity=0.6,
            labels={
                "conv_effect": "True Conversion Effect",
                "aov_effect": "True AOV Effect",
                "decision_quadrant": "Decision Quadrant",
            },
            title="Hurdle Decomposition: Conv Effect vs AOV Effect",
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1)
        fig.add_vline(x=0, line_dash="dash", line_color="gray", line_width=1)
        fig.update_layout(height=350)
        return fig

    # Build accordion panels — one per (scenario_id, metric_family) combination
    _panel_dict: dict[str, object] = {}

    _combos = (
        eval_df[["scenario_id", "metric_family"]]
        .drop_duplicates()
        .sort_values(["scenario_id", "metric_family"])
        .itertuples(index=False)
    )

    for _combo in _combos:
        _sid = _combo.scenario_id
        _family_raw = _combo.metric_family
        _family_label = METRIC_FAMILY_LABELS.get(_family_raw, _family_raw)
        _panel_title = f"{_sid} — {_family_label}"

        _charts = [
            mo.ui.plotly(_per_scenario_recovery_scatter(records_df, _sid)),
            mo.ui.plotly(_per_scenario_error_hist(eval_df, _sid)),
            mo.ui.plotly(_per_scenario_confusion(eval_df, _sid)),
        ]

        if _family_raw == "hurdle_real":
            _charts.append(mo.ui.plotly(_per_scenario_hurdle_scatter(eval_df, _sid)))

        _panel_dict[_panel_title] = mo.vstack(_charts)

    per_scenario_panels = mo.accordion(_panel_dict, multiple=True)
    return (per_scenario_panels,)


# ---------------------------------------------------------------------------
# Cell 17: Tab layout (Task 11.1)
# ---------------------------------------------------------------------------


@app.cell
def _(
    coverage_chart,
    decision_quality_content,
    error_shape_fig,
    mo,
    per_scenario_panels,
    recovery_scatter,
    scenario_ranking,
    scorecard_table,
):
    mo.vstack(
        [
            scorecard_table,
            mo.tabs(
                {
                    "Recovery": mo.vstack(
                        [
                            mo.ui.plotly(recovery_scatter),
                            mo.ui.plotly(coverage_chart),
                        ]
                    ),
                    "Error Shape": error_shape_fig,
                    "Decision Quality": decision_quality_content,
                    "Per-Scenario Deep Dive": mo.vstack(
                        [
                            scenario_ranking,
                            mo.md("---"),
                            mo.md("#### Expandable Scenario Detail Panels"),
                            per_scenario_panels,
                        ]
                    ),
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
