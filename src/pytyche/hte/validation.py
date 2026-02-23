"""
Bootstrap stability validation for HTE segments.

validate_stability(data, segments, n_bootstrap, random_state) -> list[SegmentResult]

For each bootstrap resample, refits CATE estimation and checks whether each
segment's directional effect (positive vs negative) is reproduced. The
stability_score is the fraction of bootstrap iterations where the sign was
consistent.
"""

from __future__ import annotations

import dataclasses
import operator
from typing import Any

import numpy as np
import pandas as pd

from pytyche.contracts import ExperimentData, SegmentResult, VariantData
from pytyche.hte.estimation import EXCLUDED_COLUMNS, estimate_cates

# Comparison operators for numeric range rules (same as feedback.py)
_OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def validate_stability(
    data: ExperimentData,
    segments: list[SegmentResult],
    n_bootstrap: int = 10,
    random_state: int = 42,
) -> list[SegmentResult]:
    """Validate segment stability via bootstrap sign-consistency.

    For each bootstrap iteration, resamples the combined visitor data with
    replacement, refits CausalForestDML, and checks whether each segment's
    directional CATE effect is reproduced.

    Args:
        data: Original experiment data with at least two variants.
        segments: Discovered segments with gate_estimate values.
        n_bootstrap: Number of bootstrap iterations.
        random_state: RNG seed for reproducibility.

    Returns:
        Updated segments with stability_score populated (fraction of bootstrap
        iterations where the segment's directional effect was reproduced).
    """
    rng = np.random.default_rng(random_state)

    # Combine all variant DataFrames
    combined = pd.concat(
        [v.visitors for v in data.variants], ignore_index=True
    )
    control_name = data.variants[0].name

    # Auto-detect feature columns (same logic as estimation.py)
    feature_columns = [
        c for c in combined.columns if c not in EXCLUDED_COLUMNS
    ]

    reproduced_counts = {i: 0 for i in range(len(segments))}

    for _boot_idx in range(n_bootstrap):
        seed = int(rng.integers(0, 2**31))

        # Resample with replacement
        boot_df = combined.sample(
            n=len(combined), replace=True, random_state=seed
        ).reset_index(drop=True)

        # Rebuild ExperimentData from the resampled DataFrame
        boot_data = _rebuild_experiment_data(boot_df, data, control_name)

        # Fit CATE model on bootstrap sample
        boot_result = estimate_cates(boot_data, feature_columns=feature_columns)

        # For each segment, check sign consistency
        for seg_idx, segment in enumerate(segments):
            mask = _apply_rules(boot_df, segment.feature_rules)
            if mask.sum() == 0:
                continue

            # CATE predictions are aligned with boot_df rows
            seg_mean_cate = boot_result.cate_predictions[mask.values].mean()

            # Check sign consistency with original gate_estimate
            if (seg_mean_cate > 0) == (segment.gate_estimate > 0):
                reproduced_counts[seg_idx] += 1

    # Build updated segments with stability scores
    updated = []
    for i, seg in enumerate(segments):
        updated.append(
            dataclasses.replace(
                seg,
                stability_score=reproduced_counts[i] / n_bootstrap,
            )
        )
    return updated


def _rebuild_experiment_data(
    boot_df: pd.DataFrame,
    original: ExperimentData,
    control_name: str,
) -> ExperimentData:
    """Reconstruct ExperimentData from a resampled combined DataFrame.

    Splits the resampled data by variant name, preserving the same variant
    order as the original ExperimentData.
    """
    variants: list[VariantData] = []
    for orig_variant in original.variants:
        vname = orig_variant.name
        vdf = boot_df[boot_df["variant"] == vname].reset_index(drop=True)
        variants.append(
            VariantData(
                name=vname,
                visitors=vdf,
                n_visitors=len(vdf),
                n_conversions=int(vdf["converted"].sum()),
                total_revenue=float(vdf["revenue"].sum()),
            )
        )
    return ExperimentData(
        experiment_id=original.experiment_id,
        metric=original.metric,
        variants=variants,
        ground_truth=original.ground_truth,
    )


def _apply_rules(df: pd.DataFrame, feature_rules: dict[str, Any]) -> pd.Series:
    """Apply feature_rules dict as a DataFrame boolean mask.

    Handles:
        - String equality: {"customer_type": "returning"} -> df["customer_type"] == "returning"
        - Numeric equality: {"age": 25} -> df["age"] == 25
        - Comparison dicts: {"age": {">=": 18, "<": 30}} -> (df["age"] >= 18) & (df["age"] < 30)
    """
    mask = pd.Series(True, index=df.index)
    for feature, value in feature_rules.items():
        if isinstance(value, dict):
            for op_str, threshold in value.items():
                op_fn = _OPS.get(op_str)
                if op_fn is None:
                    raise ValueError(
                        f"Unsupported operator '{op_str}' for feature '{feature}'"
                    )
                mask = mask & op_fn(df[feature], threshold)
        elif isinstance(value, str):
            mask = mask & (df[feature] == value)
        elif isinstance(value, (int, float)):
            mask = mask & (df[feature] == value)
        else:
            raise TypeError(
                f"Unsupported rule type for feature '{feature}': {type(value)}"
            )
    return mask
