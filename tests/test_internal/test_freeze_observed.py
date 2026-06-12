"""Contract tests for freeze_observed — the helper that stashes observed data on posteriors.

Pins the interface defined in:
  - src/pytyche/_internal/observed.py  (does not exist yet)

Spec: openspec/changes/pytyche-l2-power-user-api/specs/l2-result-types/spec.md
Requirement: "Posterior result types stash observed data"

These tests pin the freeze_observed HELPER semantics — the view/deep/ref modes,
the read-only enforcement, the zero-copy buffer sharing, and the error path for
invalid modes.  Posterior-level wiring (pt.fit_hurdle_bcf etc.) is covered
separately when fits are wired.

The module under test does NOT exist yet — collection-time ImportError is the
correct initial red state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytyche._internal.observed import freeze_observed
from pytyche.contracts import (
    ObservedExperimentData,
    VariantData,
)

# ---------------------------------------------------------------------------
# Local fixture builders (copied from test_extraction.py idiom; tests do not
# import from sibling test modules in this repo)
# ---------------------------------------------------------------------------


def _make_visitor_df(
    variant_name: str,
    n: int,
    revenue_values: list[float] | None = None,
    converted_values: list[bool] | None = None,
    extra_cols: dict | None = None,
    experiment_id: str = "exp-freeze",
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
    experiment_id: str = "exp-freeze",
    revenue_per_variant: list[list[float]] | None = None,
    converted_per_variant: list[list[bool]] | None = None,
) -> ObservedExperimentData:
    """Construct an ObservedExperimentData from a list of (name, n, extra_cols) specs.

    Args:
        variant_specs: List of (variant_name, n_rows, extra_cols_dict_or_None).
        metric: Metric name for the experiment.
        experiment_id: Experiment identifier.
        revenue_per_variant: Optional per-variant revenue lists; index-matched.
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
# Shared small fixture: 2 variants, float feature (score), int feature
# (past_orders), plus all VISITOR_SCHEMA columns.  n=4/3 rows.
# ---------------------------------------------------------------------------

_NUMERIC_EXTRA_COLS_CTRL = {
    "score": [0.1, 0.2, 0.3, 0.4],   # float extra
    "past_orders": [1, 2, 3, 4],      # int extra
}
_NUMERIC_EXTRA_COLS_TREAT = {
    "score": [0.5, 0.6, 0.7],
    "past_orders": [5, 6, 7],
}

# Numeric column names that should be present in every variant's visitors df.
# VISITOR_SCHEMA numeric cols + our two extras.
_NUMERIC_COLS = ["revenue", "orders_count", "sessions_count", "score", "past_orders"]


def _make_two_variant_obs() -> ObservedExperimentData:
    """Two-variant fixture with float and int extra columns."""
    return _make_observed(
        variant_specs=[
            ("control", 4, _NUMERIC_EXTRA_COLS_CTRL),
            ("treatment_1", 3, _NUMERIC_EXTRA_COLS_TREAT),
        ],
        revenue_per_variant=[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0]],
        converted_per_variant=[[True, False, True, False], [True, True, False]],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_view_returns_distinct_instances_with_scalars_preserved():
    """Pins: "Default observed_copy is 'view'" (helper level).

    default mode=view: result is not the input object; each VariantData is a
    new instance; each visitors DataFrame is a new object; scalar fields
    experiment_id / metric / variant names / n_visitors / n_conversions /
    total_revenue all equal the originals.
    """
    obs = _make_two_variant_obs()
    frozen = freeze_observed(obs)

    # The top-level object is a distinct instance.
    assert frozen is not obs

    for j, (orig_v, frozen_v) in enumerate(zip(obs.variants, frozen.variants, strict=True)):
        # Each VariantData is a new instance.
        assert frozen_v is not orig_v, f"variant {j}: same VariantData instance"
        # Each visitors DataFrame is a new object.
        assert frozen_v.visitors is not orig_v.visitors, (
            f"variant {j}: same visitors DataFrame object"
        )
        # Scalar fields are preserved.
        assert frozen_v.name == orig_v.name
        assert frozen_v.n_visitors == orig_v.n_visitors
        assert frozen_v.n_conversions == orig_v.n_conversions
        assert frozen_v.total_revenue == orig_v.total_revenue

    # Top-level scalar fields preserved.
    assert frozen.experiment_id == obs.experiment_id
    assert frozen.metric == obs.metric


def test_view_numeric_columns_are_readonly():
    """Pins: "View mode raises on mutation attempt".

    For every variant and every numeric column: the backing array has
    flags.writeable is False; an in-place .iloc assignment raises ValueError
    matching 'read-only'.
    """
    obs = _make_two_variant_obs()
    frozen = freeze_observed(obs)  # default mode="view"

    for j, variant in enumerate(frozen.variants):
        for col in _NUMERIC_COLS:
            arr = variant.visitors[col].to_numpy(copy=False)
            assert arr.flags.writeable is False, (
                f"variant {j}, col '{col}': expected read-only array, got writeable"
            )

        # In-place assignment via .iloc raises ValueError about read-only.
        col_pos = list(variant.visitors.columns).index("revenue")
        with pytest.raises(ValueError, match="read-only"):
            variant.visitors.iloc[0, col_pos] = 999.0


def test_view_shares_buffers_with_original():
    """Pins: "View mode shares buffer with original".

    For every numeric column: np.shares_memory holds between the frozen clone's
    column array and the original's column array.  Then: mutating a cell
    through the ORIGINAL handle (which is not read-only) causes the frozen
    clone to read the mutated value (shared buffer).
    """
    obs = _make_two_variant_obs()

    # Capture original arrays BEFORE calling freeze_observed.
    orig_arrs: list[dict[str, np.ndarray]] = []
    for variant in obs.variants:
        orig_arrs.append(
            {col: variant.visitors[col].to_numpy(copy=False) for col in _NUMERIC_COLS}
        )

    frozen = freeze_observed(obs)  # default mode="view"

    for j, variant in enumerate(frozen.variants):
        for col in _NUMERIC_COLS:
            frozen_arr = variant.visitors[col].to_numpy(copy=False)
            orig_arr = orig_arrs[j][col]
            assert np.shares_memory(frozen_arr, orig_arr), (
                f"variant {j}, col '{col}': expected shared buffer but "
                f"np.shares_memory returned False. "
                f"If this dtype legitimately cannot be zero-copy, report as ambiguity."
            )

    # Mutate via the ORIGINAL handle (not read-only) and confirm the frozen
    # clone reads the mutated value through the shared buffer.
    col_pos = list(obs.variants[0].visitors.columns).index("revenue")
    sentinel = -999.0
    obs.variants[0].visitors.iloc[0, col_pos] = sentinel
    assert frozen.variants[0].visitors["revenue"].iloc[0] == sentinel, (
        "frozen clone did not reflect mutation made through the original handle"
    )


def test_deep_mode_is_bit_independent():
    """Pins: "Deep copy mode is bit-independent".

    mode="deep": after mutating a cell through the original handle, the
    frozen clone's corresponding cell is unchanged.
    """
    obs = _make_two_variant_obs()
    frozen = freeze_observed(obs, mode="deep")

    # Record the original value before mutation.
    original_val = obs.variants[0].visitors["revenue"].iloc[0]
    sentinel = -777.0
    assert original_val != sentinel, "sentinel must differ from original value"

    col_pos = list(obs.variants[0].visitors.columns).index("revenue")
    obs.variants[0].visitors.iloc[0, col_pos] = sentinel

    # The frozen clone must be unaffected.
    cloned_val = frozen.variants[0].visitors["revenue"].iloc[0]
    assert cloned_val == original_val, (
        f"deep-copy clone was affected by original mutation: "
        f"expected {original_val!r}, got {cloned_val!r}"
    )
    assert cloned_val != sentinel


def test_ref_mode_is_identity():
    """Pins: "Ref mode is identity".

    mode="ref": freeze_observed returns the exact same object (is-identity).
    """
    obs = _make_two_variant_obs()
    result = freeze_observed(obs, mode="ref")
    assert result is obs


def test_invalid_mode_raises_valueerror():
    """Pins: "Invalid observed_copy raises ValueError".

    mode="invalid": ValueError is raised with a message naming all three valid
    modes.  The message must contain "view", "deep", and "ref".
    """
    obs = _make_two_variant_obs()
    with pytest.raises(ValueError, match="view") as exc_info:
        freeze_observed(obs, mode="invalid")  # type: ignore[arg-type]
    msg = str(exc_info.value)
    assert "deep" in msg, f"'deep' not in error message: {msg!r}"
    assert "ref" in msg, f"'ref' not in error message: {msg!r}"
