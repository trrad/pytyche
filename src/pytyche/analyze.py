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
from pytyche.contracts import (
    AnalysisResult,
    ComparisonResult,
    DecompositionSamples,
    ExperimentData,
    ExperimentReport,
    SegmentComparison,
    SegmentResult,
    VariantData,
)
from pytyche.data import load_experiment
from pytyche.models.binary import fit_binary
from pytyche.models.metrics import get_metric_spec
from pytyche.models.revenue import fit_revenue
from pytyche.persistence import persist_analysis
from pytyche.sequential import monitoring_recommendation


def _extract_variant_samples(
    idata: Any,
    prefix: str,
    variant_names: list[str],
) -> dict[str, np.ndarray]:
    """Extract flattened posterior samples per variant from InferenceData.

    Args:
        idata: ArviZ InferenceData with a fitted posterior.
        prefix: Canonical posterior prefix (e.g. "p", "rpv").
        variant_names: Expected variant names to extract.

    Returns:
        Dict mapping variant name to 1-d numpy array of posterior draws.

    Raises:
        KeyError: If an expected posterior variable is not found.
    """
    posterior = idata.posterior
    result: dict[str, np.ndarray] = {}
    for name in variant_names:
        var_name = f"{prefix}_{name}"
        if var_name not in posterior.data_vars:
            raise KeyError(f"Expected posterior variable {var_name!r} not found.")
        result[name] = posterior[var_name].values.flatten()
    return result


def analyze_experiment(
    engine: sa.engine.Engine,
    experiment_id: str,
    metric: str,
    comparison_method: str = "compare_to_control",
    run_hte: bool = False,
    segment_scope: str = "current",
    **sample_kwargs: Any,
) -> AnalysisResult:
    """Run the full analysis pipeline for an experiment.

    Args:
        engine: SQLAlchemy engine connected to the analytics database.
        experiment_id: The experiment to analyze.
        metric: Metric name (determines which model to use).
        comparison_method: ``"compare_to_control"`` or ``"best_of_rest"``.
        run_hte: If True, run heterogeneous treatment effect discovery.
        segment_scope: Which segment table to join for enrichment.
            ``'current'`` (default) joins ``analytics.segment_cache``.
            ``'pre_experiment'`` joins ``intermediate.experiment_pre_segments``.
        **sample_kwargs: Passed through to the PyMC sampler (draws, tune, etc.).

    Returns:
        A fully populated AnalysisResult, also persisted to the database.
    """
    # 1. Load data
    data = load_experiment(engine, experiment_id, metric, segment_scope=segment_scope)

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
    spec = get_metric_spec(data.metric)
    model_name = spec.model_id

    # 3. Fit model
    if model_name == "binary":
        idata = fit_binary(data, comparison_method, **sample_kwargs)
    else:
        idata = fit_revenue(data, comparison_method, **sample_kwargs)

    # 4. Extract posterior samples per variant
    variant_names = [v.name for v in data.variants]
    variant_samples = _extract_variant_samples(
        idata, spec.canonical_posterior_prefix, variant_names
    )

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
        monitoring = _default_monitoring()

    # 7. Optional HTE discovery
    hte_segments = None
    hte_cate_predictions = None
    hte_cate_all = None
    if run_hte and len(variant_names) >= 2:
        hte_segments, hte_cate_predictions, hte_cate_all = _run_hte_pipeline(data)

    # 8. Build result
    result = AnalysisResult(
        experiment_id=data.experiment_id,
        metric=data.metric,
        inference_data=idata,
        comparisons=comparisons,
        monitoring=monitoring,
        analyzed_at=datetime.now(timezone.utc),
        hte_segments=hte_segments,
        hte_cate_predictions=hte_cate_predictions,
        hte_cate_all=hte_cate_all,
    )

    # 9. Persist
    persist_analysis(
        engine, result,
        comparison_method=comparison_method,
        experiment_data=data,
    )

    return result


def _apply_feature_rules(
    df: "pd.DataFrame",
    feature_rules: dict[str, Any],
) -> "pd.Series":
    """Apply feature_rules to a DataFrame and return a boolean mask.

    Supports the same rule format as filter_visitors_by_segment:
    - String equality: ``{"segment_type": "new_visitor"}``
    - Numeric threshold: ``{"sessions_count": {">": 10.0}}``
    - Numeric range: ``{"sessions_count": {">": 5.0, "<=": 20.0}}``

    Args:
        df: DataFrame to filter.
        feature_rules: Mapping of feature name to rule specification.

    Returns:
        Boolean Series of the same index as df.
    """
    import pandas as pd

    _NUMERIC_OPS: dict[str, Any] = {
        ">": lambda col, val: col > val,
        ">=": lambda col, val: col >= val,
        "<": lambda col, val: col < val,
        "<=": lambda col, val: col <= val,
        "==": lambda col, val: col == val,
    }

    mask = pd.Series(True, index=df.index)
    for feature, rule in feature_rules.items():
        if isinstance(rule, str):
            mask &= df[feature] == rule
        elif isinstance(rule, dict):
            for op, threshold in rule.items():
                mask &= _NUMERIC_OPS[op](df[feature], threshold)
        else:
            mask &= df[feature] == rule
    return mask


def _run_hte_pipeline(
    data: ExperimentData,
) -> tuple[list[SegmentResult], dict[str, np.ndarray], np.ndarray]:
    """Run the full HTE discovery pipeline: estimate -> segment -> validate -> SQL.

    Returns:
        A tuple of (enriched_segments, cate_per_segment, cate_all) where
        cate_per_segment maps segment description to the CATE predictions array
        for visitors in that segment, and cate_all is the full per-observation
        CATE array aligned with concat(variants.visitors).
    """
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

    # Compute per-segment CATE predictions
    cate_per_segment: dict[str, np.ndarray] = {}
    for seg in enriched:
        mask = _apply_feature_rules(combined, seg.feature_rules)
        cate_per_segment[seg.description] = cate_result.cate_predictions[mask.values]

    return enriched, cate_per_segment, cate_result.cate_predictions


def _default_monitoring():
    """Return a default 'continue' monitoring recommendation for single-variant cases."""
    from pytyche.contracts import MonitoringRecommendation

    return MonitoringRecommendation(
        recommendation="continue",
        expected_loss_control=0.0,
        expected_loss_treatment=0.0,
        probability_positive=0.5,
        probability_better=0.0,
        probability_harmful=0.0,
        thresholds={},
    )


def filter_visitors_by_segment(
    data: ExperimentData,
    segment: SegmentResult,
) -> ExperimentData:
    """Subset an ExperimentData's visitor DataFrames using SegmentResult.feature_rules.

    Applies feature_rules as an AND of all conditions:
    - String equality: ``{"segment_type": "new_visitor"}`` → ``df["segment_type"] == "new_visitor"``
    - Numeric threshold: ``{"sessions_count": {">": 10.0}}`` → ``df["sessions_count"] > 10.0``
    - Numeric range: ``{"sessions_count": {">": 5.0, "<=": 20.0}}`` → combined AND

    Args:
        data: The full experiment data.
        segment: A SegmentResult whose feature_rules define the filter.

    Returns:
        A new ExperimentData with filtered variants. n_visitors, n_conversions,
        and total_revenue are updated to reflect the filtered rows.
    """
    filtered_variants: list[VariantData] = []
    for variant in data.variants:
        mask = _apply_feature_rules(variant.visitors, segment.feature_rules)
        filtered_df = variant.visitors[mask].reset_index(drop=True)
        filtered_variants.append(
            VariantData(
                name=variant.name,
                visitors=filtered_df,
                n_visitors=len(filtered_df),
                n_conversions=int(filtered_df["converted"].sum()),
                total_revenue=float(filtered_df["revenue"].sum()),
            )
        )

    return ExperimentData(
        experiment_id=data.experiment_id,
        metric=data.metric,
        variants=filtered_variants,
        ground_truth=data.ground_truth,
    )


def analyze_segment(
    data: ExperimentData,
    segment: SegmentResult,
    metric: str,
    random_seed: int = 42,
    n_samples: int = 10_000,
    **sample_kwargs: Any,
) -> ComparisonResult:
    """Run a Bayesian posterior comparison for a discovered segment.

    For binary metrics: filters visitors to the segment, computes analytical
    Beta(1 + conversions, 1 + non_conversions) posteriors per variant using
    ``numpy.random.Generator.beta()``, then calls ``compare_variants()``.

    For revenue metrics: filters visitors to the segment, fits a HurdleLogNormal
    model via MCMC, extracts per-variant RPV samples, then calls
    ``compare_variants()``. ``sample_kwargs`` are forwarded to the MCMC sampler.

    Args:
        data: Full experiment data (will be filtered by segment rules).
        segment: The segment to analyze (provides feature_rules for filtering).
        metric: Metric name — determines model (binary or revenue).
        random_seed: Seed for the numpy RNG (binary path) or MCMC sampler (revenue path).
        n_samples: Number of posterior samples to draw from the Beta distribution
            (binary path only; ignored for MCMC path).
        **sample_kwargs: For revenue path, forwarded to PyMC sampler (draws, tune, etc.).

    Returns:
        A ComparisonResult comparing treatment vs control within the segment.
    """
    spec = get_metric_spec(metric)
    model_name = spec.model_id

    filtered = filter_visitors_by_segment(data, segment)

    if model_name == "binary":
        rng = np.random.default_rng(random_seed)

        # Assume 2-variant: [control, treatment]
        control = filtered.variants[0]
        treatment = filtered.variants[1]

        control_samples = rng.beta(
            1 + control.n_conversions,
            1 + (control.n_visitors - control.n_conversions),
            size=n_samples,
        )
        treatment_samples = rng.beta(
            1 + treatment.n_conversions,
            1 + (treatment.n_visitors - treatment.n_conversions),
            size=n_samples,
        )

        return compare_variants(
            samples_a=treatment_samples,
            samples_b=control_samples,
            name_a=treatment.name,
            name_b=control.name,
            method="compare_to_control",
        )
    else:
        # Revenue path: use MCMC via fit_revenue
        mcmc_kwargs = {"random_seed": random_seed}
        mcmc_kwargs.update(sample_kwargs)

        idata = fit_revenue(filtered, "compare_to_control", **mcmc_kwargs)
        filtered_variant_names = [v.name for v in filtered.variants]
        variant_samples = _extract_variant_samples(
            idata, spec.canonical_posterior_prefix, filtered_variant_names
        )

        control_name = filtered.variants[0].name
        treatment_name = filtered.variants[1].name

        return compare_variants(
            samples_a=variant_samples[treatment_name],
            samples_b=variant_samples[control_name],
            name_a=treatment_name,
            name_b=control_name,
            method="compare_to_control",
        )


def build_report(
    result: AnalysisResult,
    data: ExperimentData,
    **sample_kwargs: Any,
) -> ExperimentReport:
    """Assemble an ExperimentReport from an AnalysisResult.

    For each HTE segment, computes a Bayesian posterior comparison:
    - Binary metrics: analytical Beta posterior (fast, no MCMC).
    - Revenue metrics: MCMC via fit_revenue; also extracts decomposition.

    Each segment's CATE distribution is populated from
    ``result.hte_cate_predictions`` when available.

    Args:
        result: Completed AnalysisResult from analyze_from_data or analyze_experiment.
        data: The ExperimentData used to produce result (needed for segment filtering).
        **sample_kwargs: Forwarded to the MCMC sampler for revenue segments.

    Returns:
        A fully populated ExperimentReport.
    """
    spec = get_metric_spec(result.metric)
    model_name = spec.model_id
    segments: list[SegmentComparison] = []

    if result.hte_segments:
        for seg in result.hte_segments:
            decomposition = None

            if model_name == "binary":
                comp = analyze_segment(data, seg, result.metric, **sample_kwargs)
            else:
                # Revenue: single MCMC fit gives both comparison and decomposition
                filtered = filter_visitors_by_segment(data, seg)
                idata = fit_revenue(filtered, "compare_to_control", **sample_kwargs)
                filtered_variant_names = [v.name for v in filtered.variants]
                variant_samples = _extract_variant_samples(
                    idata, spec.canonical_posterior_prefix, filtered_variant_names
                )

                control_name = filtered.variants[0].name
                treatment_name = filtered.variants[1].name

                comp = compare_variants(
                    samples_a=variant_samples[treatment_name],
                    samples_b=variant_samples[control_name],
                    name_a=treatment_name,
                    name_b=control_name,
                    method="compare_to_control",
                )
                decomposition = extract_decomposition(idata, control_name, treatment_name)

            cate_dist = None
            if result.hte_cate_predictions and seg.description in result.hte_cate_predictions:
                cate_dist = result.hte_cate_predictions[seg.description]

            segments.append(SegmentComparison(
                segment=seg,
                comparison=comp,
                decomposition=decomposition,
                cate_distribution=cate_dist,
            ))

    return ExperimentReport(
        experiment_id=result.experiment_id,
        metric=result.metric,
        analyzed_at=result.analyzed_at,
        overall=result.comparisons,
        segments=segments,
        monitoring=result.monitoring,
    )


def extract_decomposition(
    idata: Any,
    control_name: str,
    treatment_name: str,
) -> DecompositionSamples:
    """Extract frequency and severity lift samples from an InferenceData posterior.

    Looks for variables named:
    - ``frequency_effect_{treatment_name}_vs_{control_name}``
    - ``severity_effect_{treatment_name}_vs_{control_name}``

    Both are flattened from (chains, draws) to 1-d arrays.

    Args:
        idata: ArviZ InferenceData with a fitted posterior.
        control_name: Name of the control variant.
        treatment_name: Name of the treatment variant.

    Returns:
        DecompositionSamples with flattened 1-d arrays for frequency and severity lift.
    """
    posterior = idata.posterior
    freq_key = f"frequency_effect_{treatment_name}_vs_{control_name}"
    sev_key = f"severity_effect_{treatment_name}_vs_{control_name}"

    frequency_lift_samples = posterior[freq_key].values.flatten()
    severity_lift_samples = posterior[sev_key].values.flatten()

    return DecompositionSamples(
        frequency_lift_samples=frequency_lift_samples,
        severity_lift_samples=severity_lift_samples,
    )
