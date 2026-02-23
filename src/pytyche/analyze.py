"""
Analysis orchestrator — wires the full pytyche pipeline.

analyze_experiment(engine, experiment_id, metric, ...) -> AnalysisResult

Pipeline:
    load_experiment -> select_model -> fit -> compare -> monitor -> (optional HTE) -> persist
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import sqlalchemy as sa

from pytyche.comparison import compare_variants
from pytyche.contracts import AnalysisResult, ExperimentData
from pytyche.data import load_experiment
from pytyche.models.binary import fit_binary
from pytyche.models.revenue import fit_revenue
from pytyche.models.router import select_model
from pytyche.persistence import persist_analysis
from pytyche.sequential import monitoring_recommendation


# Primary posterior variable prefix per model type.
_MODEL_PREFIXES: dict[str, str] = {
    "binary": "p",
    "hurdle_lognormal": "rpv",
    "lognormal_only": "rpv",
}


def _extract_variant_samples(
    idata: Any,
    model_name: str,
) -> dict[str, np.ndarray]:
    """Extract flattened posterior samples per variant from InferenceData.

    Returns:
        Dict mapping variant name to 1-d numpy array of posterior draws.
    """
    prefix = _MODEL_PREFIXES[model_name]
    posterior = idata.posterior
    result: dict[str, np.ndarray] = {}
    for var_name in posterior.data_vars:
        if var_name.startswith(f"{prefix}_"):
            variant_name = var_name[len(prefix) + 1 :]
            result[variant_name] = posterior[var_name].values.flatten()
    return result


def analyze_experiment(
    engine: sa.engine.Engine,
    experiment_id: str,
    metric: str,
    comparison_method: str = "compare_to_control",
    run_hte: bool = False,
    **sample_kwargs: Any,
) -> AnalysisResult:
    """Run the full analysis pipeline for an experiment.

    Args:
        engine: SQLAlchemy engine connected to the analytics database.
        experiment_id: The experiment to analyze.
        metric: Metric name (determines which model to use).
        comparison_method: ``"compare_to_control"`` or ``"best_of_rest"``.
        run_hte: If True, run heterogeneous treatment effect discovery.
        **sample_kwargs: Passed through to the PyMC sampler (draws, tune, etc.).

    Returns:
        A fully populated AnalysisResult, also persisted to the database.
    """
    # 1. Load data
    data = load_experiment(engine, experiment_id, metric)

    return analyze_from_data(
        engine=engine,
        data=data,
        comparison_method=comparison_method,
        run_hte=run_hte,
        **sample_kwargs,
    )


def analyze_from_data(
    engine: sa.engine.Engine,
    data: ExperimentData,
    comparison_method: str = "compare_to_control",
    run_hte: bool = False,
    **sample_kwargs: Any,
) -> AnalysisResult:
    """Run analysis from pre-loaded ExperimentData (enables testing without DB).

    This is the core pipeline logic, factored out so tests can inject
    synthetic data directly.
    """
    # 2. Route to model
    model_name = select_model(data.metric)

    # 3. Fit model
    if model_name == "binary":
        idata = fit_binary(data, comparison_method, **sample_kwargs)
    else:
        idata = fit_revenue(data, comparison_method, **sample_kwargs)

    # 4. Extract posterior samples per variant
    variant_samples = _extract_variant_samples(idata, model_name)
    variant_names = [v.name for v in data.variants]

    # 5. Compare variants
    comparisons = []
    if comparison_method == "compare_to_control" and len(variant_names) >= 2:
        control_name = variant_names[0]
        control_samples = variant_samples[control_name]
        for name in variant_names[1:]:
            comp = compare_variants(
                samples_a=variant_samples[name],
                samples_b=control_samples,
                name_a=name,
                name_b=control_name,
                method=comparison_method,
            )
            comparisons.append(comp)
    elif comparison_method == "best_of_rest" and len(variant_names) >= 2:
        for name in variant_names:
            others = [variant_samples[n] for n in variant_names if n != name]
            best_other = others[0].copy()
            for other in others[1:]:
                best_other = np.maximum(best_other, other)
            comp = compare_variants(
                samples_a=variant_samples[name],
                samples_b=best_other,
                name_a=name,
                name_b="best_of_rest",
                method=comparison_method,
            )
            comparisons.append(comp)

    # 6. Monitoring recommendation (from first comparison, or a default)
    if comparisons:
        monitoring = monitoring_recommendation(comparisons[0])
    else:
        # Single variant — no comparison possible, continue monitoring
        monitoring = monitoring_recommendation(comparisons[0]) if comparisons else _default_monitoring()

    # 7. Optional HTE discovery
    hte_segments = None
    if run_hte and len(variant_names) >= 2:
        hte_segments = _run_hte_pipeline(data)

    # 8. Build result
    result = AnalysisResult(
        experiment_id=data.experiment_id,
        metric=data.metric,
        inference_data=idata,
        comparisons=comparisons,
        monitoring=monitoring,
        analyzed_at=datetime.now(timezone.utc),
        hte_segments=hte_segments,
    )

    # 9. Persist
    persist_analysis(
        engine, result,
        comparison_method=comparison_method,
        experiment_data=data,
    )

    return result


def _run_hte_pipeline(data: ExperimentData) -> list:
    """Run the full HTE discovery pipeline: estimate -> segment -> validate -> SQL."""
    from pytyche.hte.estimation import estimate_cates
    from pytyche.hte.feedback import segment_to_sql_condition
    from pytyche.hte.segmentation import extract_segments
    from pytyche.hte.validation import validate_stability

    import dataclasses
    import pandas as pd

    # Estimate CATEs
    cate_result = estimate_cates(data)

    # Build the encoded feature matrix (same as estimation does internally)
    from pytyche.hte.estimation import EXCLUDED_COLUMNS
    combined = pd.concat([v.visitors for v in data.variants], ignore_index=True)
    feature_columns = [c for c in combined.columns if c not in EXCLUDED_COLUMNS]
    X_encoded = pd.get_dummies(combined[feature_columns], drop_first=True)

    # Extract segments
    segments = extract_segments(cate_result, X_encoded)

    # Validate stability
    segments = validate_stability(data, segments, n_bootstrap=5)

    # Add SQL conditions
    enriched = []
    for seg in segments:
        if seg.feature_rules:
            sql = segment_to_sql_condition(seg)
            seg = dataclasses.replace(seg, sql_condition=sql, experiment_id=data.experiment_id)
        enriched.append(seg)

    return enriched


def _default_monitoring():
    """Return a default 'continue' monitoring recommendation for single-variant cases."""
    from pytyche.contracts import MonitoringRecommendation

    return MonitoringRecommendation(
        recommendation="continue",
        expected_loss_control=0.0,
        expected_loss_treatment=0.0,
        probability_positive=0.5,
        probability_meaningful=0.0,
        thresholds={},
    )
