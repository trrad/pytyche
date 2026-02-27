"""
Shared helpers for the calibration pipeline.

Extracted from runner.py for reuse in loop calibration.

    split_experiment_data(data, split_ratio, split_seed) -> (discovery, estimation)
    discover_segments(data) -> list[SegmentResult]
    compute_raw_gate(data, segment) -> float | None
"""

from __future__ import annotations

import numpy as np

from pytyche.contracts import ExperimentData, SegmentResult, VariantData


def split_experiment_data(
    data: ExperimentData,
    split_ratio: float,
    split_seed: int,
) -> tuple[ExperimentData, ExperimentData]:
    """Split ExperimentData into discovery and estimation samples per variant.

    Each variant is shuffled using a fresh np.random.default_rng(split_seed).
    Because every variant gets the same seed, equal-length variants receive
    the same permutation — this produces balanced splits across arms.

    Args:
        data: Full experiment data.
        split_ratio: Fraction of rows to assign to the discovery sample.
        split_seed: Seed for the numpy RNG controlling the shuffle.

    Returns:
        A (discovery, estimation) tuple of ExperimentData objects preserving
        experiment_id, metric, and ground_truth.
    """
    discovery_variants: list[VariantData] = []
    estimation_variants: list[VariantData] = []

    for variant in data.variants:
        n = len(variant.visitors)
        # Fresh RNG per variant — same seed for determinism regardless of variant count.
        rng = np.random.default_rng(split_seed)
        indices = rng.permutation(n)

        n_discovery = int(n * split_ratio)
        disc_idx = indices[:n_discovery]
        est_idx = indices[n_discovery:]

        disc_df = variant.visitors.iloc[disc_idx].reset_index(drop=True)
        est_df = variant.visitors.iloc[est_idx].reset_index(drop=True)

        discovery_variants.append(
            VariantData(
                name=variant.name,
                visitors=disc_df,
                n_visitors=len(disc_df),
                n_conversions=int(disc_df["converted"].sum()),
                total_revenue=float(disc_df["revenue"].sum()),
            )
        )
        estimation_variants.append(
            VariantData(
                name=variant.name,
                visitors=est_df,
                n_visitors=len(est_df),
                n_conversions=int(est_df["converted"].sum()),
                total_revenue=float(est_df["revenue"].sum()),
            )
        )

    discovery = ExperimentData(
        experiment_id=data.experiment_id,
        metric=data.metric,
        variants=discovery_variants,
        ground_truth=data.ground_truth,
    )
    estimation = ExperimentData(
        experiment_id=data.experiment_id,
        metric=data.metric,
        variants=estimation_variants,
        ground_truth=data.ground_truth,
    )
    return discovery, estimation


def discover_segments(data: ExperimentData) -> tuple[list[SegmentResult], np.ndarray]:
    """Run the HTE discovery pipeline on data.

    Runs: estimate_cates -> extract_segments -> validate_stability.
    Does not generate SQL conditions (runner does not need them).

    Returns:
        A tuple of (segments, cate_all) where cate_all is the full
        per-observation CATE array aligned with concat(variants.visitors).
        segments may be empty if no segments are found.
    """
    import pandas as pd

    from pytyche.hte.estimation import EXCLUDED_COLUMNS, estimate_cates
    from pytyche.hte.segmentation import extract_segments
    from pytyche.hte.validation import validate_stability

    cate_result = estimate_cates(data)

    combined = pd.concat([v.visitors for v in data.variants], ignore_index=True)
    feature_columns = [c for c in combined.columns if c not in EXCLUDED_COLUMNS]
    X_encoded = pd.get_dummies(combined[feature_columns], drop_first=True)

    segments = extract_segments(cate_result, X_encoded)
    segments = validate_stability(data, segments, n_bootstrap=5)

    return segments, cate_result.cate_predictions


def compute_raw_gate(data: ExperimentData, segment: SegmentResult) -> float | None:
    """Compute raw segment GATE as treatment - control difference-in-means.

    Uses conversion rates for conversion_rate metric,
    revenue per visitor for revenue_per_visitor metric.

    Returns None if either variant has zero visitors in the segment
    (low-support state — 0.0 would mask the support failure).

    Raises ValueError if data does not have exactly 2 variants.
    """
    if len(data.variants) != 2:
        raise ValueError(
            f"compute_raw_gate requires exactly 2 variants, got {len(data.variants)}"
        )

    from pytyche.analyze import filter_visitors_by_segment

    filtered = filter_visitors_by_segment(data, segment)
    control = filtered.variants[0]
    treatment = filtered.variants[1]

    if control.n_visitors == 0 or treatment.n_visitors == 0:
        return None

    if data.metric == "revenue_per_visitor":
        ctrl_metric = control.total_revenue / control.n_visitors
        treat_metric = treatment.total_revenue / treatment.n_visitors
    else:
        ctrl_metric = control.n_conversions / control.n_visitors
        treat_metric = treatment.n_conversions / treatment.n_visitors

    return treat_metric - ctrl_metric
