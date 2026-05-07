"""
CATE estimation via CausalForestDML.

estimate_cates(data, feature_columns) -> CATEResult

Fits a CausalForestDML (from econml) to estimate conditional average treatment
effects. The first variant is treated as control (treatment indicator = 0);
all other variants are treatment (indicator = 1).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.linear_model import LassoCV, LogisticRegressionCV

from pytyche.contracts import ExperimentData
from pytyche.models.metrics import get_metric_spec

# Columns that are structural (not features for HTE estimation)
EXCLUDED_COLUMNS = frozenset({
    "visitor_id",
    "experiment_id",
    "variant",
    "converted",
    "revenue",
    "orders_count",
    "sessions_count",
    "assigned_at",
    "surface",
})


@dataclasses.dataclass
class CATEResult:
    """Output of CATE estimation via CausalForestDML."""

    estimator: CausalForestDML
    cate_predictions: np.ndarray  # shape (n_samples,)
    feature_names: list[str]
    feature_importances: np.ndarray
    # Maps encoded column name -> (original_column, category_value)
    # Only populated for columns created by get_dummies; numeric pass-throughs excluded.
    encoding_map: dict[str, tuple[str, str]] = dataclasses.field(default_factory=dict)
    # Maps original categorical column -> list of all observed category values
    category_values: dict[str, list[str]] = dataclasses.field(default_factory=dict)


def estimate_cates(
    data: ExperimentData,
    feature_columns: list[str] | None = None,
) -> CATEResult:
    """Estimate conditional average treatment effects using CausalForestDML.

    Args:
        data: Experiment data with at least two variants. The first variant
            is treated as control.
        feature_columns: Columns to use as features for HTE estimation.
            If None, auto-detects numeric and categorical columns (excluding
            structural columns like visitor_id, variant, converted, etc.).

    Returns:
        CATEResult with fitted estimator, per-observation CATE predictions,
        feature names, and feature importances.

    Raises:
        ValueError: If fewer than two variants are provided.
        ValueError: If no feature columns are found.
    """
    if len(data.variants) < 2:
        raise ValueError("Need at least two variants for CATE estimation.")

    spec = get_metric_spec(data.metric)
    if not spec.supports_hte:
        raise ValueError(
            f"Metric {data.metric!r} does not support HTE (supports_hte=False)."
        )

    # 1. Combine all variant DataFrames
    combined = pd.concat(
        [v.visitors for v in data.variants], ignore_index=True
    )

    # 2. Treatment indicator: 0 for first variant (control), 1 for rest
    control_name = data.variants[0].name
    treatment = (combined["variant"] != control_name).astype(int).values

    # 3. Outcome vector: metric-aware column
    outcome = combined[spec.hte_outcome_column].values.astype(float)

    # 4. Feature matrix
    if feature_columns is None:
        feature_columns = [
            col for col in combined.columns
            if col not in EXCLUDED_COLUMNS
        ]

    if not feature_columns:
        raise ValueError("No feature columns found for CATE estimation.")

    # Encode features: use get_dummies for categorical, passthrough for numeric.
    # Build encoding_map so downstream can reverse one-hot rules to semantic form.
    features_df = combined[feature_columns].copy()

    encoding_map: dict[str, tuple[str, str]] = {}
    category_values: dict[str, list[str]] = {}
    for col in feature_columns:
        if features_df[col].dtype.kind == "O" or isinstance(
            features_df[col].dtype, pd.CategoricalDtype
        ):
            cats = sorted(features_df[col].dropna().unique().tolist())
            category_values[col] = cats
            # get_dummies(drop_first=True) drops the first alphabetical value
            for cat in cats[1:]:
                encoding_map[f"{col}_{cat}"] = (col, str(cat))

    # Drop any datetime columns that slipped through (cannot be encoded as floats).
    datetime_cols = [
        col for col in features_df.columns
        if hasattr(features_df[col], "dtype") and pd.api.types.is_datetime64_any_dtype(features_df[col])
    ]
    if datetime_cols:
        features_df = features_df.drop(columns=datetime_cols)

    features_encoded = pd.get_dummies(features_df, drop_first=True)
    feature_names = list(features_encoded.columns)
    features = features_encoded.values.astype(float)

    # 5. Fit CausalForestDML
    # model_y must be a regressor — econml treats Y as continuous in DML first stage.
    # model_t is a classifier because treatment is discrete (binary).
    estimator = CausalForestDML(
        model_y=LassoCV(cv=3, max_iter=1000),
        model_t=LogisticRegressionCV(cv=3, max_iter=1000),
        discrete_treatment=True,
        random_state=42,
        n_estimators=100,
    )
    estimator.fit(Y=outcome, T=treatment, X=features)

    # 6. CATE predictions
    cate_raw = estimator.effect(features)
    cate_predictions = np.asarray(cate_raw).flatten()

    # 7. Feature importances
    feature_importances = np.asarray(estimator.feature_importances_)

    return CATEResult(
        estimator=estimator,
        cate_predictions=cate_predictions,
        feature_names=feature_names,
        feature_importances=feature_importances,
        encoding_map=encoding_map,
        category_values=category_values,
    )
