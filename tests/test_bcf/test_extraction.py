"""Contract tests for the fit-boundary extraction adapter.

Pins the interface defined in:
  - src/pytyche/_internal/extraction.py  (does not exist yet)
  - pytyche.contracts additions: RESERVED_PROPENSITY_COLUMN,
    RESERVED_PROPENSITY_PREFIX, is_reserved_propensity_column,
    ObservedExperimentData.control_name, ObservedExperimentData.treatment_names

Spec: openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
Requirement: "Observed-data extraction at the fit boundary is deterministic and pinned"

These tests define "done" for the implementer. The module under test does NOT
exist yet — collection-time ImportError is the correct initial red state.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from pytyche._internal.extraction import ExtractedArrays, extract_fit_arrays
from pytyche.contracts import (
    RESERVED_PROPENSITY_COLUMN,
    RESERVED_PROPENSITY_PREFIX,
    VISITOR_SCHEMA,
    ObservedExperimentData,
    VariantData,
    is_reserved_propensity_column,
)

# ---------------------------------------------------------------------------
# Local fixture builder
# ---------------------------------------------------------------------------


def _make_visitor_df(
    variant_name: str,
    n: int,
    revenue_values: list[float] | None = None,
    converted_values: list[bool] | None = None,
    extra_cols: dict | None = None,
    experiment_id: str = "exp-x",
) -> pd.DataFrame:
    """Build a minimal VISITOR_SCHEMA-conforming DataFrame.

    Args:
        variant_name: String for the 'variant' column.
        n: Number of rows.
        revenue_values: If given, used as the revenue column; else 0.0.
        converted_values: If given, used as the converted column; else False.
        extra_cols: Additional feature columns to include (name -> list/array).
        experiment_id: Experiment identifier string.
    """
    revenue = revenue_values if revenue_values is not None else [0.0] * n
    converted = converted_values if converted_values is not None else [False] * n
    base = {
        "visitor_id": [f"{variant_name}_v{i}" for i in range(n)],
        "experiment_id": experiment_id,
        "variant": variant_name,
        "converted": np.array(converted, dtype=bool),
        "revenue": np.array(revenue, dtype=np.float64),
        "orders_count": np.zeros(n, dtype=np.int64),
        "sessions_count": np.ones(n, dtype=np.int64),
    }
    df = pd.DataFrame(base)
    if extra_cols:
        for col, values in extra_cols.items():
            df[col] = values
    return df


def _make_variant_from_df(name: str, df: pd.DataFrame) -> VariantData:
    """Wrap a DataFrame in a VariantData, computing the summary stats."""
    return VariantData(
        name=name,
        visitors=df,
        n_visitors=len(df),
        n_conversions=int(np.count_nonzero(df["converted"].to_numpy())),
        total_revenue=float(df["revenue"].to_numpy().sum()),
    )


def _make_observed(
    variant_specs: list[tuple[str, int, dict | None]],
    metric: str = "revenue_per_visitor",
    experiment_id: str = "exp-x",
    revenue_per_variant: list[list[float]] | None = None,
    converted_per_variant: list[list[bool]] | None = None,
) -> ObservedExperimentData:
    """Construct an ObservedExperimentData from a list of (name, n, extra_cols) specs.

    Args:
        variant_specs: List of (variant_name, n_rows, extra_cols_dict_or_None).
        metric: Metric name for the experiment.
        experiment_id: Experiment identifier.
        revenue_per_variant: Optional per-variant revenue lists; index-matched to variant_specs.
        converted_per_variant: Optional per-variant converted lists; index-matched.
    """
    variants = []
    for i, (name, n, extra_cols) in enumerate(variant_specs):
        rev = revenue_per_variant[i] if revenue_per_variant is not None else None
        conv = converted_per_variant[i] if converted_per_variant is not None else None
        df = _make_visitor_df(
            name, n,
            revenue_values=rev,
            converted_values=conv,
            extra_cols=extra_cols,
            experiment_id=experiment_id,
        )
        variants.append(_make_variant_from_df(name, df))
    return ObservedExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=variants,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_z_follows_variant_list_order_not_names():
    """Pins: bcf-public-api 'Z follows variant-list order, not variant names'.

    Three variants in a deliberately non-alphabetical order; none named
    "control".  Z must reflect list position, not alphabetical ordering.
    """
    observed = _make_observed(
        variant_specs=[
            ("holdout", 3, None),
            ("aggressive_promo", 2, None),
            ("baseline_promo", 2, None),
        ]
    )
    result = extract_fit_arrays(observed)

    expected_z = np.array([0, 0, 0, 1, 1, 2, 2], dtype=int)
    assert np.array_equal(result.Z, expected_z), f"Z mismatch: {result.Z}"
    assert np.issubdtype(result.Z.dtype, np.integer), f"Z dtype not integer: {result.Z.dtype}"
    assert set(result.Z.tolist()) == {0, 1, 2}


def test_row_order_is_variant_concat_order():
    """Pins: bcf-public-api 'Row order follows variant-list concat order'.

    Each variant has distinguishable revenue values. Y must equal the
    concatenation of per-variant revenue columns in variant-list order.
    """
    observed = _make_observed(
        variant_specs=[
            ("ctrl", 3, None),
            ("treat_a", 2, None),
            ("treat_b", 2, None),
        ],
        metric="revenue_per_visitor",
        revenue_per_variant=[
            [1.0, 2.0, 3.0],
            [10.0, 20.0],
            [100.0, 200.0],
        ],
    )
    result = extract_fit_arrays(observed)

    expected_y = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 100.0, 200.0])
    np.testing.assert_array_equal(result.Y, expected_y)


def test_control_name_and_treatment_names_properties():
    """Pins: bcf-public-api 'Derived name accessors on ObservedExperimentData'.

    control_name == variants[0].name; treatment_names == tuple of variants[1:] names.
    Both are read-only (frozen dataclass blocks setattr).
    """
    observed = _make_observed(
        variant_specs=[
            ("holdout", 3, None),
            ("aggressive_promo", 2, None),
            ("baseline_promo", 2, None),
        ]
    )
    assert observed.control_name == "holdout"
    assert observed.treatment_names == ("aggressive_promo", "baseline_promo")

    # ObservedExperimentData is frozen — setattr raises FrozenInstanceError
    with pytest.raises((AttributeError, TypeError)):
        object.__setattr__(observed, "control_name", "other")  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        object.__setattr__(observed, "treatment_names", ())  # type: ignore[misc]


def test_properties_do_not_change_field_inventory():
    """Pins: bcf-public-api 'ObservedExperimentData field inventory and CONTRACT_VERSION unchanged'.

    Properties are not dataclass fields; the field inventory must stay exactly
    {experiment_id, metric, variants} with CONTRACT_VERSION == 1.
    """
    field_names = {f.name for f in dataclasses.fields(ObservedExperimentData)}
    assert field_names == {"experiment_id", "metric", "variants"}
    assert ObservedExperimentData.CONTRACT_VERSION == 1


def test_feature_columns_exclude_schema_and_reserved_columns():
    """Pins: bcf-public-api 'Feature columns exclude schema and reserved columns'.

    Variants carry schema columns + device (object dtype) + past_purchases (numeric)
    + propensity (float) + cell (str — the sequential-experiment membership label).
    feature_names must contain only get_dummies encodings of device
    (drop_first=True) and past_purchases — never a VISITOR_SCHEMA column name,
    never "propensity", never "cell".  X.shape[1] == len(feature_names) and
    X dtype is floating.
    """
    devices = ["mobile", "desktop", "tablet", "mobile", "desktop"]
    past_purchases = [0.0, 5.0, 2.0, 1.0, 3.0]
    propensity_vals = [0.3, 0.4, 0.5, 0.6, 0.4]
    cell_vals = ["control", "explore", "control", "explore", "control"]

    extra = {
        "device": devices,
        "past_purchases": past_purchases,
        "propensity": propensity_vals,
        "cell": cell_vals,
    }
    observed = _make_observed(
        variant_specs=[
            ("ctrl", 3, {k: v[:3] for k, v in extra.items()}),
            ("treat", 2, {k: v[3:] for k, v in extra.items()}),
        ]
    )
    result = extract_fit_arrays(observed)

    # Exact expected set: device one-hot encoded drop_first=True over the
    # lexicographic category order (desktop dropped), past_purchases float-cast.
    # The cell label must NOT leak in as one-hot columns.
    assert result.feature_names == ("device_mobile", "device_tablet", "past_purchases")

    schema_cols = set(VISITOR_SCHEMA.keys())
    assert "propensity" not in result.feature_names
    assert not any(name.startswith("cell") for name in result.feature_names)
    for schema_col in schema_cols:
        assert schema_col not in result.feature_names

    assert result.X.shape[1] == len(result.feature_names)
    assert np.issubdtype(result.X.dtype, np.floating)


def test_feature_encoding_is_sorted_lexicographically():
    """Pins: bcf-public-api 'Feature column order is lexicographic'.

    feature_names must equal tuple(sorted(feature_names)).
    """
    extra = {
        "zebra_col": [1.0, 2.0, 3.0, 4.0, 5.0],
        "alpha_col": [0.1, 0.2, 0.3, 0.4, 0.5],
        "mid_col": [5.0, 4.0, 3.0, 2.0, 1.0],
    }
    observed = _make_observed(
        variant_specs=[
            ("ctrl", 3, {k: v[:3] for k, v in extra.items()}),
            ("treat", 2, {k: v[3:] for k, v in extra.items()}),
        ]
    )
    result = extract_fit_arrays(observed)

    assert result.feature_names == tuple(sorted(result.feature_names))


def test_feature_encoding_invariant_to_column_insertion_order():
    """Pins: bcf-public-api 'Same columns in different insertion order produce identical X'.

    Two ObservedExperimentData fixtures whose visitor DataFrames have the same
    columns and values but different column insertion order.  extract_fit_arrays
    must produce identical X arrays and feature_names.
    """
    n_ctrl, n_treat = 4, 3
    rev_c = [1.0, 2.0, 3.0, 4.0]
    rev_t = [5.0, 6.0, 7.0]

    def _build_df_order1(name, n, rev):
        df = _make_visitor_df(name, n, revenue_values=rev)
        df["feat_a"] = np.arange(n, dtype=float)
        df["feat_b"] = np.arange(n, dtype=float) * 2.0
        return df

    def _build_df_order2(name, n, rev):
        df = _make_visitor_df(name, n, revenue_values=rev)
        df["feat_b"] = np.arange(n, dtype=float) * 2.0  # inserted first this time
        df["feat_a"] = np.arange(n, dtype=float)
        return df

    def _obs_from_dfs(ctrl_df, treat_df):
        return ObservedExperimentData(
            experiment_id="exp-x",
            metric="revenue_per_visitor",
            variants=[
                _make_variant_from_df("ctrl", ctrl_df),
                _make_variant_from_df("treat", treat_df),
            ],
        )

    obs1 = _obs_from_dfs(
        _build_df_order1("ctrl", n_ctrl, rev_c),
        _build_df_order1("treat", n_treat, rev_t),
    )
    obs2 = _obs_from_dfs(
        _build_df_order2("ctrl", n_ctrl, rev_c),
        _build_df_order2("treat", n_treat, rev_t),
    )

    r1 = extract_fit_arrays(obs1)
    r2 = extract_fit_arrays(obs2)

    assert r1.feature_names == r2.feature_names
    assert np.array_equal(r1.X, r2.X)


def test_outcome_revenue_per_visitor():
    """Pins: bcf-public-api 'Outcome column follows the metric registry — revenue_per_visitor'.

    metric='revenue_per_visitor' -> Y equals concatenated revenue column.
    """
    observed = _make_observed(
        variant_specs=[("ctrl", 3, None), ("treat", 2, None)],
        metric="revenue_per_visitor",
        revenue_per_variant=[[1.1, 2.2, 3.3], [4.4, 5.5]],
    )
    result = extract_fit_arrays(observed)

    expected = np.array([1.1, 2.2, 3.3, 4.4, 5.5])
    np.testing.assert_array_almost_equal(result.Y, expected)


def test_outcome_conversion_rate():
    """Pins: bcf-public-api 'Outcome column follows the metric registry — conversion_rate'.

    metric='conversion_rate' -> Y equals concatenated converted column cast to float.
    Y dtype must be floating.
    """
    observed = _make_observed(
        variant_specs=[("ctrl", 3, None), ("treat", 2, None)],
        metric="conversion_rate",
        converted_per_variant=[[True, False, True], [False, True]],
    )
    result = extract_fit_arrays(observed)

    expected = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    np.testing.assert_array_equal(result.Y, expected)
    assert np.issubdtype(result.Y.dtype, np.floating)


def test_unknown_metric_raises():
    """Pins: bcf-public-api 'Unregistered metric raises ValueError naming registered metrics'.

    metric='bounce_rate' is not in the registry; ValueError message must name
    both 'revenue_per_visitor' and 'conversion_rate'.
    """
    observed = _make_observed(
        variant_specs=[("ctrl", 3, None), ("treat", 2, None)],
        metric="bounce_rate",
    )
    with pytest.raises(ValueError, match="revenue_per_visitor") as exc_info:
        extract_fit_arrays(observed)
    assert "conversion_rate" in str(exc_info.value)


def test_propensity_defaults_to_empirical_share_k2():
    """Pins: bcf-public-api 'Missing propensity column defaults to empirical arm-1 share at K=2'.

    6 control rows, 4 treatment rows, no propensity column.
    propensity array must be constant 0.4 with shape (10,).
    """
    observed = _make_observed(
        variant_specs=[("ctrl", 6, None), ("treat", 4, None)],
    )
    result = extract_fit_arrays(observed)

    expected = np.full(10, 0.4)
    np.testing.assert_array_almost_equal(result.propensity, expected)
    assert result.propensity.shape == (10,)


def test_propensity_column_passthrough_k2():
    """Pins: bcf-public-api 'Present propensity column forwarded verbatim at K=2'.

    Per-row propensity values of distinct floats must be forwarded in concat order,
    not replaced by the empirical share.
    """
    ctrl_prop = [0.3, 0.35, 0.4]
    treat_prop = [0.45, 0.5]
    observed = _make_observed(
        variant_specs=[
            ("ctrl", 3, {"propensity": ctrl_prop}),
            ("treat", 2, {"propensity": treat_prop}),
        ]
    )
    result = extract_fit_arrays(observed)

    expected = np.array(ctrl_prop + treat_prop)
    np.testing.assert_array_almost_equal(result.propensity, expected)


def test_propensity_columns_excluded_from_features_k3():
    """Pins: bcf-public-api 'Reserved propensity columns excluded from feature matrix at all K'.

    K=3 experiment with propensity_1 and propensity_2 columns plus one real feature.
    feature_names must not include any propensity column; propensity return has
    shape (n,) and is finite.  Values at K>=3 are deliberately NOT pinned by spec.
    """
    n = 6
    prop1 = [0.3] * n
    prop2 = [0.2] * n
    real_feat = list(range(n))

    observed = _make_observed(
        variant_specs=[
            ("ctrl", 2, {"propensity_1": prop1[:2], "propensity_2": prop2[:2], "score": real_feat[:2]}),
            ("treat_a", 2, {"propensity_1": prop1[2:4], "propensity_2": prop2[2:4], "score": real_feat[2:4]}),
            ("treat_b", 2, {"propensity_1": prop1[4:], "propensity_2": prop2[4:], "score": real_feat[4:]}),
        ]
    )
    result = extract_fit_arrays(observed)

    assert "propensity_1" not in result.feature_names
    assert "propensity_2" not in result.feature_names
    assert "score" in result.feature_names
    assert result.propensity.shape == (n,)
    assert np.all(np.isfinite(result.propensity))


def test_is_reserved_propensity_column_predicate():
    """Pins: bcf-public-api 'is_reserved_propensity_column predicate'.

    True for 'propensity', 'propensity_0', 'propensity_1', 'propensity_12'.
    False for 'propensity_x', 'propensityX', 'prop', 'my_propensity'.
    """
    assert RESERVED_PROPENSITY_COLUMN == "propensity"
    assert RESERVED_PROPENSITY_PREFIX == "propensity_"

    assert is_reserved_propensity_column("propensity") is True
    assert is_reserved_propensity_column("propensity_0") is True
    assert is_reserved_propensity_column("propensity_1") is True
    assert is_reserved_propensity_column("propensity_12") is True

    assert is_reserved_propensity_column("propensity_x") is False
    assert is_reserved_propensity_column("propensityX") is False
    assert is_reserved_propensity_column("prop") is False
    assert is_reserved_propensity_column("my_propensity") is False


def test_extracted_arrays_is_frozen_dataclass():
    """Pins: bcf-public-api 'ExtractedArrays is a frozen dataclass'.

    dataclasses.is_dataclass is True; __dataclass_params__.frozen is True;
    field names are exactly {X, Z, Y, propensity, feature_names}.
    """
    assert dataclasses.is_dataclass(ExtractedArrays)
    assert ExtractedArrays.__dataclass_params__.frozen is True  # type: ignore[attr-defined]

    field_names = {f.name for f in dataclasses.fields(ExtractedArrays)}
    assert field_names == {"X", "Z", "Y", "propensity", "feature_names"}


def test_extraction_is_deterministic():
    """Pins: bcf-public-api 'Extraction is deterministic — two calls produce identical arrays'.

    Two calls on the same ObservedExperimentData must return identical X, Z, Y,
    propensity (np.array_equal) and equal feature_names.
    """
    observed = _make_observed(
        variant_specs=[
            ("ctrl", 4, {"device": ["mobile", "desktop", "tablet", "mobile"]}),
            ("treat", 3, {"device": ["desktop", "mobile", "tablet"]}),
        ]
    )
    r1 = extract_fit_arrays(observed)
    r2 = extract_fit_arrays(observed)

    assert np.array_equal(r1.X, r2.X)
    assert np.array_equal(r1.Z, r2.Z)
    assert np.array_equal(r1.Y, r2.Y)
    assert np.array_equal(r1.propensity, r2.propensity)
    assert r1.feature_names == r2.feature_names
