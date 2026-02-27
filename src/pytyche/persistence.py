"""
Persist analysis results to the pytyche database tables.

Writes ExperimentAnalysis, VariantPosterior, VariantComparison, and
HTESegment rows from an AnalysisResult and optional ExperimentData.
"""

from __future__ import annotations

import uuid

import arviz as az
import numpy as np
import sqlalchemy as sa
from sqlalchemy.orm import Session

from pytyche.contracts import AnalysisResult, ExperimentData
from pytyche.db import (
    ExperimentAnalysis,
    HTESegment,
    VariantComparison,
    VariantPosterior,
)
from pytyche.models.metrics import get_metric_spec


def _resolve_variant_names(
    result: AnalysisResult,
    experiment_data: ExperimentData | None,
    prefix: str,
) -> list[str]:
    """Resolve expected variant names for posterior extraction.

    Priority:
    1) experiment_data variant order (most reliable),
    2) comparison result names (excluding synthetic labels),
    3) canonical-prefix parse fallback from posterior vars.
    """
    if experiment_data is not None:
        return [v.name for v in experiment_data.variants]

    names: list[str] = []
    seen: set[str] = set()
    for comp in result.comparisons:
        for name in (comp.variant_a, comp.variant_b):
            if name == "best_of_rest" or name in seen:
                continue
            seen.add(name)
            names.append(name)
    if names:
        return names

    parsed: list[str] = []
    for var_name in result.inference_data.posterior.data_vars:
        if var_name.startswith(f"{prefix}_"):
            parsed.append(var_name[len(prefix) + 1 :])
    return parsed


def persist_analysis(
    engine: sa.engine.Engine,
    result: AnalysisResult,
    *,
    comparison_method: str = "compare_to_control",
    experiment_data: ExperimentData | None = None,
) -> uuid.UUID:
    """Persist an AnalysisResult to the pytyche database tables.

    Args:
        engine: SQLAlchemy engine connected to the analytics database.
        result: The full analysis result to persist.
        comparison_method: Method label for the ExperimentAnalysis row.
        experiment_data: Optional ExperimentData providing per-variant
            visitor/conversion/revenue counts. When None, variant metadata
            fields default to zero.

    Returns:
        The generated ``analysis_id`` UUID for the persisted analysis.
    """
    spec = get_metric_spec(result.metric)
    prefix = spec.canonical_posterior_prefix
    posterior = result.inference_data.posterior
    variant_names = _resolve_variant_names(result, experiment_data, prefix)
    variant_vars: dict[str, str] = {}
    for variant_name in variant_names:
        var_name = f"{prefix}_{variant_name}"
        if var_name not in posterior.data_vars:
            raise KeyError(
                f"Expected posterior variable {var_name!r} not found for metric "
                f"{result.metric!r}."
            )
        variant_vars[variant_name] = var_name

    # Build lookup for experiment_data variant metadata
    variant_meta: dict[str, dict[str, int | float]] = {}
    if experiment_data is not None:
        for vd in experiment_data.variants:
            variant_meta[vd.name] = {
                "n_visitors": vd.n_visitors,
                "n_conversions": vd.n_conversions,
                "total_revenue": vd.total_revenue,
            }

    total_visitors = sum(m["n_visitors"] for m in variant_meta.values()) if variant_meta else 0

    analysis_id = uuid.uuid4()

    with Session(engine) as session:
        # 1. ExperimentAnalysis row
        analysis = ExperimentAnalysis(
            analysis_id=analysis_id,
            experiment_id=result.experiment_id,
            metric=result.metric,
            comparison_method=comparison_method,
            n_variants=len(variant_vars),
            total_visitors=total_visitors,
            analyzed_at=result.analyzed_at,
            model_params=None,
        )
        session.add(analysis)

        # 2. VariantPosterior rows
        posterior = result.inference_data.posterior
        for variant_name, var_name in variant_vars.items():
            samples = posterior[var_name].values.flatten()
            hdi = az.hdi(result.inference_data, var_names=[var_name], hdi_prob=0.80)
            hdi_vals = hdi[var_name].values

            meta = variant_meta.get(variant_name, {})

            session.add(
                VariantPosterior(
                    analysis_id=analysis_id,
                    variant_name=variant_name,
                    posterior_mean=float(np.mean(samples)),
                    posterior_median=float(np.median(samples)),
                    ci_low=float(hdi_vals[0]),
                    ci_high=float(hdi_vals[1]),
                    ci_level=0.80,
                    n_visitors=int(meta.get("n_visitors", 0)),
                    n_conversions=int(meta.get("n_conversions", 0)),
                    total_revenue=float(meta.get("total_revenue", 0.0)),
                )
            )

        # 3. VariantComparison rows
        for comp in result.comparisons:
            session.add(
                VariantComparison(
                    analysis_id=analysis_id,
                    variant_a=comp.variant_a,
                    variant_b=comp.variant_b,
                    method=comp.method,
                    probability_positive=comp.probability_positive,
                    probability_better=comp.probability_better,
                    probability_harmful=comp.probability_harmful,
                    expected_loss_a=comp.expected_loss_a,
                    expected_loss_b=comp.expected_loss_b,
                    lift_mean=float(np.mean(comp.lift_dollar_samples)),
                    lift_ci_low=float(np.quantile(comp.lift_dollar_samples, (1.0 - comp.lift_ci_level) / 2.0)),
                    lift_ci_high=float(np.quantile(comp.lift_dollar_samples, 1.0 - (1.0 - comp.lift_ci_level) / 2.0)),
                    lift_ci_level=comp.lift_ci_level,
                    recommendation=result.monitoring.recommendation,
                )
            )

        # 4. HTESegment rows (if present)
        if result.hte_segments is not None:
            for seg in result.hte_segments:
                session.add(
                    HTESegment(
                        analysis_id=analysis_id,
                        experiment_id=seg.experiment_id or result.experiment_id,
                        description=seg.description,
                        feature_rules=seg.feature_rules,
                        gate_estimate=seg.gate_estimate,
                        gate_ci_low=seg.gate_ci_low,
                        gate_ci_high=seg.gate_ci_high,
                        segment_size=seg.segment_size,
                        segment_pct=seg.segment_pct,
                        stability_score=seg.stability_score,
                        sql_condition=seg.sql_condition,
                    )
                )

        session.commit()

    return analysis_id
