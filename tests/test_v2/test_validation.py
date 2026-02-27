"""Tests for v2 validation module.

Pure unit logic — no MCMC, no ML.  Tests verify that validators correctly
accept valid data and reject invalid data with clear error messages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytyche.v2.contracts import (
    AlignedVisitorArray,
    BetweenRule,
    ComparisonRule,
    EqRule,
    InRule,
    ObservedExperimentData,
    SegmentRule,
    VariantData,
)
from pytyche.v2.validation import (
    AlignmentViolation,
    RuleViolation,
    SchemaViolation,
    validate_alignment,
    validate_observed_data,
    validate_rule,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_visitor_df(
    variant_name: str,
    n: int = 100,
    experiment_id: str = "exp-1",
    extra_columns: dict | None = None,
) -> pd.DataFrame:
    """Create a valid visitor DataFrame.

    Visitor IDs are prefixed with the variant name to ensure global
    uniqueness across variants (matching real-world data where a visitor
    can only be in one arm).
    """
    rng = np.random.default_rng(42)
    converted = rng.random(n) < 0.1
    revenue = np.where(converted, rng.exponential(50.0, n), 0.0)
    data = {
        "visitor_id": [f"{variant_name}_v{i}" for i in range(n)],
        "experiment_id": experiment_id,
        "variant": variant_name,
        "converted": converted,
        "revenue": revenue,
        "orders_count": np.where(converted, 1, 0).astype(np.int64),
        "sessions_count": rng.integers(1, 5, size=n),
    }
    if extra_columns:
        data.update(extra_columns)
    return pd.DataFrame(data)


def _make_variant(
    name: str = "control",
    n: int = 100,
    extra_columns: dict | None = None,
) -> VariantData:
    df = _make_visitor_df(name, n=n, extra_columns=extra_columns)
    return VariantData(
        name=name,
        visitors=df,
        n_visitors=len(df),
        n_conversions=int(df["converted"].sum()),
        total_revenue=float(df["revenue"].sum()),
    )


def _make_observed(
    extra_columns: dict | None = None,
) -> ObservedExperimentData:
    return ObservedExperimentData(
        experiment_id="exp-1",
        metric="revenue_per_visitor",
        variants=[
            _make_variant("control", extra_columns=extra_columns),
            _make_variant("treatment", extra_columns=extra_columns),
        ],
    )


# ---------------------------------------------------------------------------
# validate_observed_data tests
# ---------------------------------------------------------------------------


class TestValidateObservedData:
    def test_valid_data_passes(self):
        data = _make_observed()
        validate_observed_data(data)  # should not raise

    def test_missing_column_raises(self):
        df = _make_visitor_df("control", n=10)
        df = df.drop(columns=["revenue"])
        variant = VariantData(
            name="control",
            visitors=df,
            n_visitors=10,
            n_conversions=int(df["converted"].sum()),
            total_revenue=0.0,
        )
        data = ObservedExperimentData(
            experiment_id="exp-1",
            metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="missing required columns.*revenue"):
            validate_observed_data(data)

    def test_wrong_dtype_raises(self):
        df = _make_visitor_df("control", n=10)
        df["revenue"] = df["revenue"].astype(str)  # string instead of float
        variant = VariantData(
            name="control",
            visitors=df,
            n_visitors=10,
            n_conversions=int(df["converted"].astype(bool).sum()),
            total_revenue=0.0,
        )
        data = ObservedExperimentData(
            experiment_id="exp-1",
            metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="should be float"):
            validate_observed_data(data)

    def test_negative_revenue_raises(self):
        df = _make_visitor_df("control", n=10)
        df.loc[0, "revenue"] = -5.0
        variant = VariantData(
            name="control",
            visitors=df,
            n_visitors=10,
            n_conversions=int(df["converted"].sum()),
            total_revenue=float(df["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1",
            metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="negative revenue"):
            validate_observed_data(data)

    def test_duplicate_visitor_id_raises(self):
        df = _make_visitor_df("control", n=10)
        df.loc[1, "visitor_id"] = df.loc[0, "visitor_id"]  # duplicate
        variant = VariantData(
            name="control",
            visitors=df,
            n_visitors=10,
            n_conversions=int(df["converted"].sum()),
            total_revenue=float(df["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1",
            metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="duplicate visitor_id"):
            validate_observed_data(data)

    def test_n_conversions_mismatch_raises(self):
        df = _make_visitor_df("control", n=10)
        variant = VariantData(
            name="control",
            visitors=df,
            n_visitors=10,
            n_conversions=999,  # wrong
            total_revenue=float(df["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1",
            metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="n_conversions=999"):
            validate_observed_data(data)

    def test_total_revenue_mismatch_raises(self):
        df = _make_visitor_df("control", n=10)
        variant = VariantData(
            name="control",
            visitors=df,
            n_visitors=10,
            n_conversions=int(df["converted"].sum()),
            total_revenue=999999.0,  # wrong
        )
        data = ObservedExperimentData(
            experiment_id="exp-1",
            metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="total_revenue"):
            validate_observed_data(data)

    def test_extra_columns_permitted(self):
        """Feature columns beyond VISITOR_SCHEMA are allowed."""
        data = _make_observed(
            extra_columns={"device": ["mobile"] * 100, "country": ["US"] * 100}
        )
        validate_observed_data(data)  # should not raise

    def test_int32_accepted_for_int64(self):
        """Compatible integer types should pass."""
        df = _make_visitor_df("control", n=10)
        df["orders_count"] = df["orders_count"].astype(np.int32)
        variant = VariantData(
            name="control",
            visitors=df,
            n_visitors=10,
            n_conversions=int(df["converted"].sum()),
            total_revenue=float(df["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1",
            metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        validate_observed_data(data)  # should not raise

    # --- Finding 1: Cross-variant visitor_id uniqueness ---

    def test_visitor_id_across_variants_raises(self):
        """A visitor_id appearing in two variants is a data corruption bug."""
        df_c = _make_visitor_df("control", n=10)
        df_t = _make_visitor_df("treatment", n=10)
        # Plant a duplicate: copy control's first visitor_id into treatment.
        shared_id = df_c.loc[0, "visitor_id"]
        df_t.loc[0, "visitor_id"] = shared_id
        c = VariantData(
            name="control", visitors=df_c, n_visitors=10,
            n_conversions=int(df_c["converted"].sum()),
            total_revenue=float(df_c["revenue"].sum()),
        )
        t = VariantData(
            name="treatment", visitors=df_t, n_visitors=10,
            n_conversions=int(df_t["converted"].sum()),
            total_revenue=float(df_t["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1", metric="revenue_per_visitor",
            variants=[c, t],
        )
        with pytest.raises(SchemaViolation, match="appears in both"):
            validate_observed_data(data)

    # --- Finding 2: Row-level variant / experiment_id consistency ---

    def test_row_variant_mismatch_raises(self):
        """Every row's variant column must match VariantData.name."""
        df = _make_visitor_df("control", n=10)
        df.loc[0, "variant"] = "WRONG"
        variant = VariantData(
            name="control", visitors=df, n_visitors=10,
            n_conversions=int(df["converted"].sum()),
            total_revenue=float(df["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1", metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="mismatched variant"):
            validate_observed_data(data)

    def test_row_experiment_id_mismatch_raises(self):
        """Every row's experiment_id must match the experiment's."""
        df = _make_visitor_df("control", n=10, experiment_id="WRONG")
        variant = VariantData(
            name="control", visitors=df, n_visitors=10,
            n_conversions=int(df["converted"].sum()),
            total_revenue=float(df["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1", metric="revenue_per_visitor",
            variants=[variant, _make_variant("treatment", n=10)],
        )
        with pytest.raises(SchemaViolation, match="experiment_id.*WRONG.*exp-1"):
            validate_observed_data(data)

    # --- Finding 3: Strict vs relaxed feature column consistency ---

    def test_strict_catches_column_asymmetry(self):
        """Default strict mode rejects differing feature columns."""
        df_c = _make_visitor_df("control", n=10)
        df_c["device"] = "mobile"
        df_t = _make_visitor_df("treatment", n=10)
        # treatment is missing the 'device' column → strict fails
        c = VariantData(
            name="control", visitors=df_c, n_visitors=10,
            n_conversions=int(df_c["converted"].sum()),
            total_revenue=float(df_c["revenue"].sum()),
        )
        t = VariantData(
            name="treatment", visitors=df_t, n_visitors=10,
            n_conversions=int(df_t["converted"].sum()),
            total_revenue=float(df_t["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1", metric="revenue_per_visitor",
            variants=[c, t],
        )
        with pytest.raises(SchemaViolation, match="Feature columns differ"):
            validate_observed_data(data, strict=True)

    def test_relaxed_allows_column_asymmetry(self):
        """strict=False skips the cross-variant column check."""
        df_c = _make_visitor_df("control", n=10)
        df_c["device"] = "mobile"
        df_t = _make_visitor_df("treatment", n=10)
        c = VariantData(
            name="control", visitors=df_c, n_visitors=10,
            n_conversions=int(df_c["converted"].sum()),
            total_revenue=float(df_c["revenue"].sum()),
        )
        t = VariantData(
            name="treatment", visitors=df_t, n_visitors=10,
            n_conversions=int(df_t["converted"].sum()),
            total_revenue=float(df_t["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1", metric="revenue_per_visitor",
            variants=[c, t],
        )
        validate_observed_data(data, strict=False)  # should not raise

    def test_strict_catches_dtype_mismatch(self):
        """Strict mode catches same column name with different dtypes."""
        df_c = _make_visitor_df("control", n=10)
        df_c["score"] = np.arange(10, dtype=np.float64)
        df_t = _make_visitor_df("treatment", n=10)
        df_t["score"] = np.arange(10, dtype=np.int32)
        c = VariantData(
            name="control", visitors=df_c, n_visitors=10,
            n_conversions=int(df_c["converted"].sum()),
            total_revenue=float(df_c["revenue"].sum()),
        )
        t = VariantData(
            name="treatment", visitors=df_t, n_visitors=10,
            n_conversions=int(df_t["converted"].sum()),
            total_revenue=float(df_t["revenue"].sum()),
        )
        data = ObservedExperimentData(
            experiment_id="exp-1", metric="revenue_per_visitor",
            variants=[c, t],
        )
        with pytest.raises(SchemaViolation, match="dtype mismatch"):
            validate_observed_data(data, strict=True)

    def test_consistent_extra_columns_pass_strict(self):
        """Same extra columns with same dtypes pass strict mode."""
        data = _make_observed(
            extra_columns={"device": ["mobile"] * 100}
        )
        validate_observed_data(data, strict=True)  # should not raise


# ---------------------------------------------------------------------------
# validate_alignment tests
# ---------------------------------------------------------------------------


class TestValidateAlignment:
    def test_valid_alignment(self):
        data = _make_observed()
        total = sum(v.n_visitors for v in data.variants)
        arr = AlignedVisitorArray(
            values=np.zeros(total),
            n_visitors=total,
        )
        validate_alignment(arr, data)  # should not raise

    def test_misaligned_raises(self):
        data = _make_observed()
        arr = AlignedVisitorArray(
            values=np.zeros(5),
            n_visitors=5,
        )
        with pytest.raises(AlignmentViolation, match="n_visitors=5"):
            validate_alignment(arr, data)


# ---------------------------------------------------------------------------
# validate_rule tests
# ---------------------------------------------------------------------------


class TestValidateRule:
    def test_valid_eq_rule(self):
        data = _make_observed(extra_columns={"device": ["mobile"] * 100})
        rule = SegmentRule("Mobile", (EqRule("device", "mobile"),))
        validate_rule(rule, data)  # should not raise

    def test_valid_comparison_rule(self):
        data = _make_observed()
        # sessions_count is numeric
        rule = SegmentRule("High sessions", (ComparisonRule("sessions_count", "gt", 3.0),))
        validate_rule(rule, data)  # should not raise

    def test_missing_feature_raises(self):
        data = _make_observed()
        rule = SegmentRule("Missing", (EqRule("nonexistent_column", "x"),))
        with pytest.raises(RuleViolation, match="does not exist"):
            validate_rule(rule, data)

    def test_numeric_rule_on_categorical_raises(self):
        data = _make_observed(extra_columns={"device": ["mobile"] * 100})
        rule = SegmentRule(
            "Bad rule",
            (ComparisonRule("device", "gt", 5.0),),
        )
        with pytest.raises(RuleViolation, match="requires a numeric column"):
            validate_rule(rule, data)

    def test_categorical_rule_on_numeric_raises(self):
        data = _make_observed()
        rule = SegmentRule(
            "Bad rule",
            (EqRule("sessions_count", "3"),),
        )
        with pytest.raises(RuleViolation, match="requires a categorical column"):
            validate_rule(rule, data)

    def test_between_rule_on_numeric_valid(self):
        data = _make_observed()
        rule = SegmentRule(
            "Mid revenue",
            (BetweenRule("revenue", 0.0, 100.0),),
        )
        validate_rule(rule, data)  # should not raise

    def test_in_rule_on_categorical_valid(self):
        data = _make_observed(extra_columns={"device": ["mobile"] * 100})
        rule = SegmentRule(
            "Mobile/tablet",
            (InRule("device", ("mobile", "tablet")),),
        )
        validate_rule(rule, data)  # should not raise

    def test_multi_clause_rule_all_validated(self):
        """All clauses in a multi-clause rule are checked."""
        data = _make_observed(extra_columns={"device": ["mobile"] * 100})
        rule = SegmentRule(
            "High-session mobile",
            (
                ComparisonRule("sessions_count", "gte", 2.0),
                EqRule("device", "mobile"),
            ),
        )
        validate_rule(rule, data)  # should not raise

    def test_multi_clause_one_invalid_raises(self):
        """If any clause fails, the whole rule validation fails."""
        data = _make_observed(extra_columns={"device": ["mobile"] * 100})
        rule = SegmentRule(
            "Bad multi-clause",
            (
                EqRule("device", "mobile"),     # valid
                EqRule("missing_col", "x"),      # invalid
            ),
        )
        with pytest.raises(RuleViolation, match="does not exist"):
            validate_rule(rule, data)
