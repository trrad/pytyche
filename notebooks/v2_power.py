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
# Cells 9+: Visualization sections (Tasks 8–11 — placeholders below)
# ---------------------------------------------------------------------------

# TODO Task 8: Recovery section
#   - Estimated vs true lift scatter, per metric_family (facet_col)
#   - Identity line (y = x)
#   - Coverage rate vs nominal CI level
#   - Marginal distributions on both axes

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


if __name__ == "__main__":
    app.run()
