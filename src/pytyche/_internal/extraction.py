"""Fit-boundary extraction adapter.

Single internal path from :class:`~pytyche.contracts.ObservedExperimentData`
to the raw arrays consumed by BCF kernels.  Every fit entry point and every
analysis method that needs arrays reaches them through this adapter so that
fit-time and analysis-time encodings cannot drift.

Extraction contract (pinned by the ``bcf-public-api`` delta requirement
"Observed-data extraction at the fit boundary is deterministic and pinned"):

- **Row order**: ``pd.concat([v.visitors for v in observed.variants],
  ignore_index=True)`` — variant-list order.
- **Z encoding**: ``Z[i] = j`` for rows contributed by ``variants[j]``.
- **Outcome**: selected by ``observed.metric`` through an explicit registry;
  unknown metrics raise :class:`ValueError`.
- **Features**: visitor columns minus :data:`~pytyche.contracts.VISITOR_SCHEMA`
  columns minus the reserved per-visitor columns (propensity columns and
  ``cell``), one-hot encoded (``pd.get_dummies(drop_first=True)``), cast to
  float, sorted lexicographically.
- **Propensity**: at K=2 the ``propensity`` column is forwarded verbatim when
  present; otherwise the constant empirical arm-1 share ``n_1 / n`` is used.
  At K≥3 the returned array is a constant ``1/K`` placeholder (reserved/unused
  until an estimator consumes true multi-arm propensities).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from pytyche.contracts import (
    RESERVED_CELL_COLUMN,
    VISITOR_SCHEMA,
    ObservedExperimentData,
    is_reserved_propensity_column,
)

# Metric registry: maps ``observed.metric`` → extraction logic.
# Keys are the registered metric names surfaced in error messages.
_METRIC_REGISTRY: dict[str, str] = {
    "revenue_per_visitor": "revenue",
    "conversion_rate": "converted",
}

_PROPENSITY_COLUMN = "propensity"


@dataclasses.dataclass(frozen=True)
class ExtractedArrays:
    """Arrays extracted from an :class:`~pytyche.contracts.ObservedExperimentData`.

    Produced by :func:`extract_fit_arrays`.  All arrays are aligned 1:1 with
    the concatenated visitor rows in variant-list order.

    Fields:
        X: Feature matrix, shape ``(n, p)``, floating dtype.  Columns are
            one-hot encoded (``drop_first=True``) for categorical/object
            features and float-cast for numeric/bool features.  Column order
            is lexicographic.
        Z: Treatment assignment vector, shape ``(n,)``, integer dtype.
            ``Z[i] = j`` for rows from ``observed.variants[j]``.
        Y: Outcome vector, shape ``(n,)``, floating dtype.  Column selected by
            ``observed.metric`` through the metric registry.
        propensity: Propensity score vector, shape ``(n,)``.  At K=2 this is
            the verbatim ``propensity`` column when present, else the constant
            empirical arm-1 share ``n_1 / n``.  At K≥3 this is a constant
            ``1/K`` placeholder.
        feature_names: Tuple of feature column names in lexicographic order,
            corresponding to the columns of ``X``.
    """

    X: np.ndarray
    Z: np.ndarray
    Y: np.ndarray
    propensity: np.ndarray
    feature_names: tuple[str, ...]


def extract_fit_arrays(observed: ObservedExperimentData) -> ExtractedArrays:
    """Extract BCF-ready arrays from *observed*.

    This is the single adapter between :class:`~pytyche.contracts.ObservedExperimentData`
    and the array-consuming BCF kernels.  The extraction is deterministic:
    the same *observed* input always produces the same output regardless of
    column insertion order in the visitor DataFrames.

    Args:
        observed: Observed experiment data.  Must have at least two variants.

    Returns:
        :class:`ExtractedArrays` with ``X``, ``Z``, ``Y``, ``propensity``, and
        ``feature_names``.

    Raises:
        ValueError: When ``observed.metric`` is not in the metric registry.
    """
    # --- Concatenate visitors in variant-list order ---
    frames = [v.visitors for v in observed.variants]
    combined = pd.concat(frames, ignore_index=True)
    n = len(combined)

    # --- Build Z: variant-list position for each row ---
    z_values: list[int] = []
    for j, v in enumerate(observed.variants):
        z_values.extend([j] * len(v.visitors))
    Z = np.array(z_values, dtype=int)

    # --- Build Y: outcome from metric registry ---
    metric = observed.metric
    if metric not in _METRIC_REGISTRY:
        registered = ", ".join(sorted(_METRIC_REGISTRY.keys()))
        raise ValueError(
            f"Unknown metric {metric!r}. Registered metrics: {registered}"
        )
    outcome_col = _METRIC_REGISTRY[metric]
    Y = combined[outcome_col].to_numpy(dtype=float)

    # --- Build X: feature columns, encoded deterministically ---
    schema_cols = set(VISITOR_SCHEMA.keys())
    feature_cols = [
        col for col in combined.columns
        if col not in schema_cols
        and not is_reserved_propensity_column(col)
        and col != RESERVED_CELL_COLUMN
    ]
    features = combined[feature_cols]

    if feature_cols:
        # One-hot encode categorical/object columns (drop_first for identifiability)
        dummies = pd.get_dummies(features, drop_first=True)

        # Cast all columns to float (get_dummies leaves numeric/bool untouched)
        dummies = dummies.astype(float)

        # Reindex columns in lexicographic order for determinism
        sorted_cols = sorted(dummies.columns)
        dummies = dummies.reindex(columns=sorted_cols)

        X = dummies.to_numpy(dtype=float)
        feature_names = tuple(sorted_cols)
    else:
        X = np.empty((n, 0), dtype=float)
        feature_names = ()

    # --- Build propensity ---
    K = len(observed.variants)
    if K == 2:
        if _PROPENSITY_COLUMN in combined.columns:
            propensity = combined[_PROPENSITY_COLUMN].to_numpy(dtype=float)
        else:
            n_1 = len(observed.variants[1].visitors)
            propensity = np.full(n, n_1 / n, dtype=float)
    else:
        # K≥3: constant 1/K placeholder (reserved/unused until a multi-arm
        # estimator consumes true propensities)
        propensity = np.full(n, 1.0 / K, dtype=float)

    return ExtractedArrays(
        X=X,
        Z=Z,
        Y=Y,
        propensity=propensity,
        feature_names=feature_names,
    )


def require_feature_columns(arrays: ExtractedArrays) -> None:
    """Raise when the extracted feature matrix has no columns.

    The extraction adapter itself permits ``p = 0`` (its contract is pure
    plumbing), but the BCF fit entry points require at least one covariate —
    the forests have nothing to split on otherwise, and bartz's binner
    rejects an empty feature matrix deep in the kernel. Failing loudly here
    beats both the obscure kernel crash and any silent dummy-column shim
    (a synthetic column correlated with row order would let the prognostic
    forest absorb treatment effect — never do that).

    Raises:
        ValueError: When ``arrays.X`` has zero feature columns.
    """
    if arrays.X.shape[1] == 0:
        raise ValueError(
            "observed data carries no feature columns beyond the visitor "
            "schema (and reserved propensity columns). BCF requires at "
            "least one covariate column on the visitors DataFrames."
        )
