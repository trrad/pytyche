"""
Persist analysis results to the pytyche database tables.

Writes ExperimentAnalysis, VariantPosterior, VariantComparison, and
HTESegment rows from an AnalysisResult and optional ExperimentData.
"""

from __future__ import annotations

import re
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


# Posterior variable prefixes by metric type.
# For binary metrics (conversion_rate, etc.) the prefix is "p".
# For revenue metrics the prefix is "rpv".
# The revenue model also produces "psi" (purchase probability) variables.
_REVENUE_KEYWORDS = ("revenue",)
_PREFIXES_BINARY = ("p",)
_PREFIXES_REVENUE = ("rpv", "psi")


def _detect_prefixes(metric: str) -> tuple[str, ...]:
    """Return the posterior variable prefixes for the given metric."""
    if any(kw in metric.lower() for kw in _REVENUE_KEYWORDS):
        return _PREFIXES_REVENUE
    return _PREFIXES_BINARY


def _extract_variant_vars(
    idata: az.InferenceData,
    prefixes: tuple[str, ...],
) -> dict[str, str]:
    """Map variant names to their posterior variable names.

    Returns:
        Dict of {variant_name: var_name} — e.g. {"control": "p_control"}.
        Only the first matching prefix is used per variant to avoid duplication.
    """
    posterior = idata.posterior
    all_vars = list(posterior.data_vars)

    # Build pattern for any of the prefixes: ^(p|rpv|psi)_(.+)$
    prefix_pattern = "|".join(re.escape(p) for p in prefixes)
    pattern = re.compile(rf"^({prefix_pattern})_(.+)$")

    # Collect unique variant names, keeping first match per variant
    variant_map: dict[str, str] = {}
    for var_name in all_vars:
        m = pattern.match(var_name)
        if m:
            variant_name = m.group(2)
            if variant_name not in variant_map:
                variant_map[variant_name] = var_name

    return variant_map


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
    prefixes = _detect_prefixes(result.metric)
    variant_vars = _extract_variant_vars(result.inference_data, prefixes)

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
                    probability_meaningful=comp.probability_meaningful,
                    expected_loss_a=comp.expected_loss_a,
                    expected_loss_b=comp.expected_loss_b,
                    lift_mean=float(np.mean(comp.lift_dollar_samples)),
                    lift_ci_low=comp.lift_ci_low,
                    lift_ci_high=comp.lift_ci_high,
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
