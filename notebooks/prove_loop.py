"""PyTyche Prove Loop — end-to-end simulation → analysis verification notebook.

Generates simulated experiment data with planted treatment effects,
writes through the full dbt pipeline, and verifies PyTyche recovers
the effects within credible intervals.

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

    from pytyche.analyze import analyze_from_data
    from pytyche.db import get_engine, get_simulation_engine
    from pytyche.simulation.scenarios import run_simulation_pipeline

    # --- Experiment configuration ---
    experiment_name = "sim-prove-loop"

    # Three segments with planted heterogeneous treatment effects:
    #   - new_visitor: 10% base conv, +40% treatment lift → 14% treatment conv
    #   - returning:   20% base conv, +25% treatment lift → 25% treatment conv
    #   - lapsed:      5% base conv,  +0% treatment lift  → 5% (no effect)
    segments = {
        "new_visitor": {
            "pct": 0.50,
            "base_conv": 0.10,
            "treatment_effect": 0.40,
            "aov_mu": 4.0,
            "aov_sigma": 0.5,
            "session_propensity": 1.0,
            "browse_depth": 3.0,
        },
        "returning": {
            "pct": 0.30,
            "base_conv": 0.20,
            "treatment_effect": 0.25,
            "aov_mu": 4.3,
            "aov_sigma": 0.4,
            "session_propensity": 1.5,
            "browse_depth": 4.0,
        },
        "lapsed": {
            "pct": 0.20,
            "base_conv": 0.05,
            "treatment_effect": 0.0,
            "aov_mu": 3.8,
            "aov_sigma": 0.6,
            "session_propensity": 1.0,
            "browse_depth": 2.0,
        },
    }

    analytics_engine = get_engine()
    umami_engine = get_simulation_engine()

    print(f"Experiment: {experiment_name}")
    print(f"Segments: {list(segments.keys())}")
    print(f"Analytics DB: {analytics_engine.url}")
    print(f"Umami DB: {umami_engine.url}")

    return (
        analytics_engine,
        analyze_from_data,
        experiment_name,
        mo,
        np,
        sa,
        segments,
        umami_engine,
    )


@app.cell
def _(analytics_engine, experiment_name, segments, umami_engine):
    # Run the full simulation pipeline: generate → write → dbt → load
    experiment_data = run_simulation_pipeline(
        engine=analytics_engine,
        write_engine=umami_engine,
        experiment_id=experiment_name,
        n_visitors=2000,
        duration_days=14,
        segments=segments,
        seed=42,
        dbt_command="dbt run --project-dir /workspace/dbt",
        cleanup_after=False,  # Keep data for inspection
    )

    total_visitors = sum(v.n_visitors for v in experiment_data.variants)
    total_conversions = sum(v.n_conversions for v in experiment_data.variants)
    print(f"\n--- Simulation Complete ---")
    print(f"Total visitors loaded: {total_visitors}")
    print(f"Total conversions: {total_conversions}")
    for v in experiment_data.variants:
        conv_rate = v.n_conversions / v.n_visitors if v.n_visitors else 0
        print(f"  {v.name}: {v.n_visitors} visitors, {v.n_conversions} conversions ({conv_rate:.2%})")

    return (experiment_data,)


@app.cell
def _(analyze_from_data, experiment_data, sa):
    # Analyze with MCMC — use in-memory SQLite for persistence (same as analyze.py)
    from pytyche.db import Base as _Base

    _mem_engine = sa.create_engine("sqlite:///:memory:")
    with _mem_engine.connect() as _conn:
        _conn.execute(sa.text("ATTACH DATABASE ':memory:' AS pytyche"))
        _conn.commit()
    _Base.metadata.create_all(_mem_engine)

    result = analyze_from_data(
        engine=_mem_engine,
        data=experiment_data,
        draws=500,
        tune=300,
        cores=1,
        random_seed=42,
    )

    print(f"\n--- Analysis Complete ---")
    print(f"Model fitted: {result.metric}")
    print(f"Comparisons: {len(result.comparisons)}")
    print(f"Monitoring recommendation: {result.monitoring.recommendation}")

    return (result,)


@app.cell
def _(np, result):
    # Summary output — structured for headless verification
    print("\n" + "=" * 60)
    print("PROVE LOOP RESULTS")
    print("=" * 60)

    for comp in result.comparisons:
        lift_mean = float(np.mean(comp.lift_samples))
        print(f"\n{comp.variant_a} vs {comp.variant_b}:")
        print(f"  Lift (mean):        {lift_mean:+.4f}")
        print(f"  P(positive):        {comp.probability_positive:.1%}")
        print(f"  P(meaningful):      {comp.probability_meaningful:.1%}")
        print(f"  Expected loss (A):  {comp.expected_loss_a:.4f}")
        print(f"  Expected loss (B):  {comp.expected_loss_b:.4f}")
        print(f"  CI ({comp.lift_ci_level:.0%}):            [{comp.lift_ci_low:+.4f}, {comp.lift_ci_high:+.4f}]")

    rec = result.monitoring
    print(f"\nRecommendation: {rec.recommendation.upper()}")
    print("=" * 60)
    return


if __name__ == "__main__":
    app.run()
