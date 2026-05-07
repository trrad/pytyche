"""
Tests for pytyche.data — load_experiment data loading function.

TDD: Tests were written before production code.

Uses SQLite in-memory databases to avoid requiring a live PostgreSQL
connection. The SQL in the production code is written to work with both
PostgreSQL and SQLite.
"""

from __future__ import annotations

import sqlalchemy as sa
import pandas as pd
import pytest

from pytyche.contracts import CausalGateError, ExperimentData, VariantData
from pytyche.data import load_experiment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sqlite_engine() -> sa.engine.Engine:
    """In-memory SQLite engine with experiment and segment tables populated."""
    engine = sa.create_engine("sqlite:///:memory:")

    with engine.connect() as conn:
        # Attach in-memory databases as schemas to match production SQL
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS intermediate"))
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS analytics"))

        conn.execute(sa.text("""
            CREATE TABLE intermediate.experiment_visitor_outcomes (
                visitor_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                assigned_at TEXT,
                surface TEXT,
                converted INTEGER,
                revenue REAL,
                orders_count INTEGER,
                sessions_count INTEGER,
                viewed_product INTEGER,
                added_to_cart INTEGER,
                started_checkout INTEGER,
                submitted_review INTEGER,
                review_rating REAL,
                shared_product INTEGER
            )
        """))
        conn.execute(sa.text("""
            CREATE TABLE analytics.segment_cache (
                visitor_id TEXT NOT NULL,
                lifecycle_stage TEXT,
                engagement_level TEXT,
                order_count_30d TEXT,
                refreshed_at TEXT
            )
        """))

        # Experiment exp-001: control (3 visitors) and treatment (2 visitors)
        conn.execute(sa.text("""
            INSERT INTO intermediate.experiment_visitor_outcomes VALUES
            ('v1', 'exp-001', 'control', '2024-01-01', 'homepage', 1, 50.0,  1, 2, 1, 1, 1, 0, NULL, 0),
            ('v2', 'exp-001', 'control', '2024-01-01', 'homepage', 0, 0.0,   0, 1, 1, 0, 0, 0, NULL, 0),
            ('v3', 'exp-001', 'control', '2024-01-01', 'homepage', 1, 75.0,  2, 3, 1, 1, 1, 1, 4.5, 0),
            ('v4', 'exp-001', 'treatment', '2024-01-01', 'homepage', 1, 120.0, 3, 4, 1, 1, 1, 0, NULL, 0),
            ('v5', 'exp-001', 'treatment', '2024-01-01', 'homepage', 0, 0.0,   0, 1, 0, 0, 0, 0, NULL, 0)
        """))

        # Segment data for most visitors (v3 has no segment row — tests LEFT JOIN)
        conn.execute(sa.text("""
            INSERT INTO analytics.segment_cache VALUES
            ('v1', 'active',   'high',   '5',  '2024-01-01'),
            ('v2', 'new',      'low',    '0',  '2024-01-01'),
            ('v4', 'active',   'medium', '2',  '2024-01-01'),
            ('v5', 'inactive', 'low',    NULL, '2024-01-01')
        """))

        conn.commit()

    return engine


@pytest.fixture
def engine_exp002() -> sa.engine.Engine:
    """Engine for a second experiment with a single variant, to test edge cases."""
    engine = sa.create_engine("sqlite:///:memory:")

    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS intermediate"))
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS analytics"))

        conn.execute(sa.text("""
            CREATE TABLE intermediate.experiment_visitor_outcomes (
                visitor_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                assigned_at TEXT,
                surface TEXT,
                converted INTEGER,
                revenue REAL,
                orders_count INTEGER,
                sessions_count INTEGER,
                viewed_product INTEGER,
                added_to_cart INTEGER,
                started_checkout INTEGER,
                submitted_review INTEGER,
                review_rating REAL,
                shared_product INTEGER
            )
        """))
        conn.execute(sa.text("""
            CREATE TABLE analytics.segment_cache (
                visitor_id TEXT NOT NULL,
                lifecycle_stage TEXT,
                engagement_level TEXT,
                order_count_30d TEXT,
                refreshed_at TEXT
            )
        """))

        conn.execute(sa.text("""
            INSERT INTO intermediate.experiment_visitor_outcomes VALUES
            ('u1', 'exp-002', 'control', '2024-02-01', 'pdp', 1, 30.0, 1, 1, 1, 1, 1, 0, NULL, 0)
        """))
        conn.execute(sa.text("""
            INSERT INTO analytics.segment_cache VALUES
            ('u1', 'new', 'low', '1', '2024-02-01')
        """))

        conn.commit()

    return engine


# ---------------------------------------------------------------------------
# Return type structure
# ---------------------------------------------------------------------------


class TestLoadExperimentReturnType:
    def test_returns_experiment_data(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        assert isinstance(result, ExperimentData)

    def test_experiment_id_matches_requested(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        assert result.experiment_id == "exp-001"

    def test_default_metric_is_revenue_per_visitor(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        assert result.metric == "revenue_per_visitor"

    def test_custom_metric_is_preserved(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001", metric="conversion_rate")
        assert result.metric == "conversion_rate"

    def test_ground_truth_is_none_by_default(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        assert result.ground_truth is None


# ---------------------------------------------------------------------------
# Variant structure
# ---------------------------------------------------------------------------


class TestLoadExperimentVariants:
    def test_returns_two_variants_for_exp001(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        assert len(result.variants) == 2

    def test_variant_names_present(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        names = {v.name for v in result.variants}
        assert names == {"control", "treatment"}

    def test_each_variant_is_variant_data(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert isinstance(variant, VariantData)

    def test_control_has_three_visitors(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        control = next(v for v in result.variants if v.name == "control")
        assert control.n_visitors == 3

    def test_treatment_has_two_visitors(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        treatment = next(v for v in result.variants if v.name == "treatment")
        assert treatment.n_visitors == 2

    def test_visitors_is_dataframe(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert isinstance(variant.visitors, pd.DataFrame)

    def test_visitors_dataframe_has_visitor_id_column(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert "visitor_id" in variant.visitors.columns

    def test_visitors_dataframe_has_converted_column(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert "converted" in variant.visitors.columns

    def test_visitors_dataframe_has_revenue_column(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert "revenue" in variant.visitors.columns


# ---------------------------------------------------------------------------
# Conversion and revenue aggregates
# ---------------------------------------------------------------------------


class TestLoadExperimentAggregates:
    def test_control_n_conversions(self, sqlite_engine) -> None:
        # v1 converted=1, v2 converted=0, v3 converted=1 → 2 conversions
        result = load_experiment(sqlite_engine, "exp-001")
        control = next(v for v in result.variants if v.name == "control")
        assert control.n_conversions == 2

    def test_treatment_n_conversions(self, sqlite_engine) -> None:
        # v4 converted=1, v5 converted=0 → 1 conversion
        result = load_experiment(sqlite_engine, "exp-001")
        treatment = next(v for v in result.variants if v.name == "treatment")
        assert treatment.n_conversions == 1

    def test_control_total_revenue(self, sqlite_engine) -> None:
        # v1=50.0, v2=0.0, v3=75.0 → 125.0
        result = load_experiment(sqlite_engine, "exp-001")
        control = next(v for v in result.variants if v.name == "control")
        assert control.total_revenue == pytest.approx(125.0)

    def test_treatment_total_revenue(self, sqlite_engine) -> None:
        # v4=120.0, v5=0.0 → 120.0
        result = load_experiment(sqlite_engine, "exp-001")
        treatment = next(v for v in result.variants if v.name == "treatment")
        assert treatment.total_revenue == pytest.approx(120.0)

    def test_total_revenue_is_float(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert isinstance(variant.total_revenue, float)


# ---------------------------------------------------------------------------
# Segment join
# ---------------------------------------------------------------------------


class TestLoadExperimentSegmentJoin:
    def test_visitors_dataframe_has_lifecycle_stage_column(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert "lifecycle_stage" in variant.visitors.columns

    def test_visitors_dataframe_has_engagement_level_column(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert "engagement_level" in variant.visitors.columns

    def test_visitors_dataframe_has_order_count_30d_column(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            assert "order_count_30d" in variant.visitors.columns

    def test_left_join_visitor_without_segment_has_null_lifecycle_stage(
        self, sqlite_engine
    ) -> None:
        # v3 has no segment row; lifecycle_stage should be None/NaN
        result = load_experiment(sqlite_engine, "exp-001")
        control = next(v for v in result.variants if v.name == "control")
        v3_row = control.visitors[control.visitors["visitor_id"] == "v3"]
        assert len(v3_row) == 1
        assert pd.isna(v3_row.iloc[0]["lifecycle_stage"])

    def test_segment_attributes_populated_for_joined_visitors(
        self, sqlite_engine
    ) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        control = next(v for v in result.variants if v.name == "control")
        v1_row = control.visitors[control.visitors["visitor_id"] == "v1"]
        assert len(v1_row) == 1
        assert v1_row.iloc[0]["lifecycle_stage"] == "active"
        assert v1_row.iloc[0]["engagement_level"] == "high"


# ---------------------------------------------------------------------------
# Type casting: order_count_30d text → int
# ---------------------------------------------------------------------------


class TestLoadExperimentTypeCasting:
    def test_order_count_30d_is_integer_type(self, sqlite_engine) -> None:
        result = load_experiment(sqlite_engine, "exp-001")
        for variant in result.variants:
            dtype = variant.visitors["order_count_30d"].dtype
            assert pd.api.types.is_integer_dtype(dtype), (
                f"Expected integer dtype, got {dtype} for variant {variant.name!r}"
            )

    def test_order_count_30d_null_becomes_zero(self, sqlite_engine) -> None:
        # v5 has order_count_30d=NULL; should be cast to 0
        result = load_experiment(sqlite_engine, "exp-001")
        treatment = next(v for v in result.variants if v.name == "treatment")
        v5_row = treatment.visitors[treatment.visitors["visitor_id"] == "v5"]
        assert len(v5_row) == 1
        assert v5_row.iloc[0]["order_count_30d"] == 0

    def test_order_count_30d_text_value_cast_to_int(self, sqlite_engine) -> None:
        # v1 has order_count_30d='5'; should be cast to integer 5
        result = load_experiment(sqlite_engine, "exp-001")
        control = next(v for v in result.variants if v.name == "control")
        v1_row = control.visitors[control.visitors["visitor_id"] == "v1"]
        assert len(v1_row) == 1
        assert v1_row.iloc[0]["order_count_30d"] == 5

    def test_order_count_30d_unjoined_visitor_is_zero(self, sqlite_engine) -> None:
        # v3 has no segment row; COALESCE(NULL, 0) → 0
        result = load_experiment(sqlite_engine, "exp-001")
        control = next(v for v in result.variants if v.name == "control")
        v3_row = control.visitors[control.visitors["visitor_id"] == "v3"]
        assert len(v3_row) == 1
        assert v3_row.iloc[0]["order_count_30d"] == 0


# ---------------------------------------------------------------------------
# Missing experiment error
# ---------------------------------------------------------------------------


class TestLoadExperimentMissingError:
    def test_missing_experiment_raises_value_error(self, sqlite_engine) -> None:
        with pytest.raises(ValueError):
            load_experiment(sqlite_engine, "nonexistent-experiment")

    def test_missing_experiment_error_contains_experiment_id(
        self, sqlite_engine
    ) -> None:
        with pytest.raises(ValueError, match="nonexistent-experiment"):
            load_experiment(sqlite_engine, "nonexistent-experiment")


# ---------------------------------------------------------------------------
# Fixture: pre-experiment segment scope
# ---------------------------------------------------------------------------


@pytest.fixture
def engine_with_pre_segments() -> sa.engine.Engine:
    """Engine with both segment_cache (current-state) and experiment_pre_segments (long format).

    Designed to prove the correct table is joined: v1 is "active" in segment_cache
    (current state) but was "new" at experiment assignment time (pre-experiment state).
    The pre-experiment scope must return "new", not "active".

    v2 has no row in experiment_pre_segments to test LEFT JOIN semantics.
    """
    engine = sa.create_engine("sqlite:///:memory:")

    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS intermediate"))
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS analytics"))

        conn.execute(sa.text("""
            CREATE TABLE intermediate.experiment_visitor_outcomes (
                visitor_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                assigned_at TEXT,
                surface TEXT,
                converted INTEGER,
                revenue REAL,
                orders_count INTEGER,
                sessions_count INTEGER,
                viewed_product INTEGER,
                added_to_cart INTEGER,
                started_checkout INTEGER,
                submitted_review INTEGER,
                review_rating REAL,
                shared_product INTEGER
            )
        """))
        conn.execute(sa.text("""
            CREATE TABLE analytics.segment_cache (
                visitor_id TEXT NOT NULL,
                lifecycle_stage TEXT,
                engagement_level TEXT,
                order_count_30d TEXT,
                refreshed_at TEXT
            )
        """))
        conn.execute(sa.text("""
            CREATE TABLE intermediate.experiment_pre_segments (
                visitor_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                attribute_key TEXT NOT NULL,
                attribute_value TEXT,
                computed_at TEXT
            )
        """))

        # Two control visitors for exp-001
        conn.execute(sa.text("""
            INSERT INTO intermediate.experiment_visitor_outcomes VALUES
            ('v1', 'exp-001', 'control', '2024-01-01', 'homepage', 1, 50.0, 1, 2, 1, 1, 1, 0, NULL, 0),
            ('v2', 'exp-001', 'control', '2024-01-01', 'homepage', 0, 0.0,  0, 1, 1, 0, 0, 0, NULL, 0)
        """))

        # Current-state segment_cache: v1 is now "active"/"high"/5 orders
        # These are deliberately different from pre-experiment values to detect wrong-table joins
        conn.execute(sa.text("""
            INSERT INTO analytics.segment_cache VALUES
            ('v1', 'active', 'high', '5', '2024-01-15'),
            ('v2', 'active', 'medium', '3', '2024-01-15')
        """))

        # Pre-experiment segments in long format: v1 was "new"/"low"/0 orders at assignment
        # v2 has NO pre-segment rows (tests LEFT JOIN — must return NULL, not error)
        conn.execute(sa.text("""
            INSERT INTO intermediate.experiment_pre_segments VALUES
            ('v1', 'exp-001', 'lifecycle_stage',  'new',  '2024-01-01'),
            ('v1', 'exp-001', 'engagement_level', 'low',  '2024-01-01'),
            ('v1', 'exp-001', 'order_count_30d',  '0',    '2024-01-01')
        """))

        conn.commit()

    return engine


@pytest.fixture
def engine_empty_pre_segments() -> sa.engine.Engine:
    """Engine where experiment_pre_segments exists but has no rows for the experiment."""
    engine = sa.create_engine("sqlite:///:memory:")

    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS intermediate"))
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS analytics"))

        conn.execute(sa.text("""
            CREATE TABLE intermediate.experiment_visitor_outcomes (
                visitor_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                assigned_at TEXT,
                surface TEXT,
                converted INTEGER,
                revenue REAL,
                orders_count INTEGER,
                sessions_count INTEGER,
                viewed_product INTEGER,
                added_to_cart INTEGER,
                started_checkout INTEGER,
                submitted_review INTEGER,
                review_rating REAL,
                shared_product INTEGER
            )
        """))
        conn.execute(sa.text("""
            CREATE TABLE analytics.segment_cache (
                visitor_id TEXT NOT NULL,
                lifecycle_stage TEXT,
                engagement_level TEXT,
                order_count_30d TEXT,
                refreshed_at TEXT
            )
        """))
        conn.execute(sa.text("""
            CREATE TABLE intermediate.experiment_pre_segments (
                visitor_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                attribute_key TEXT NOT NULL,
                attribute_value TEXT,
                computed_at TEXT
            )
        """))

        conn.execute(sa.text("""
            INSERT INTO intermediate.experiment_visitor_outcomes VALUES
            ('v1', 'exp-001', 'control', '2024-01-01', 'homepage', 1, 50.0, 1, 2, 1, 1, 1, 0, NULL, 0)
        """))
        conn.execute(sa.text("""
            INSERT INTO analytics.segment_cache VALUES
            ('v1', 'active', 'high', '5', '2024-01-15')
        """))
        # experiment_pre_segments is intentionally left empty

        conn.commit()

    return engine


# ---------------------------------------------------------------------------
# Pre-experiment segment scope
# ---------------------------------------------------------------------------


class TestLoadExperimentPreExperimentScope:
    def test_returns_pre_experiment_lifecycle_stage_not_current_state(
        self, engine_with_pre_segments
    ) -> None:
        # v1 is "active" in segment_cache but was "new" at assignment — must get "new"
        result = load_experiment(
            engine_with_pre_segments, "exp-001", segment_scope="pre_experiment"
        )
        control = next(v for v in result.variants if v.name == "control")
        v1_row = control.visitors[control.visitors["visitor_id"] == "v1"]
        assert len(v1_row) == 1
        assert v1_row.iloc[0]["lifecycle_stage"] == "new"

    def test_returns_pre_experiment_engagement_level_not_current_state(
        self, engine_with_pre_segments
    ) -> None:
        # v1 is "high" in segment_cache but was "low" at assignment — must get "low"
        result = load_experiment(
            engine_with_pre_segments, "exp-001", segment_scope="pre_experiment"
        )
        control = next(v for v in result.variants if v.name == "control")
        v1_row = control.visitors[control.visitors["visitor_id"] == "v1"]
        assert len(v1_row) == 1
        assert v1_row.iloc[0]["engagement_level"] == "low"

    def test_returns_pre_experiment_order_count_not_current_state(
        self, engine_with_pre_segments
    ) -> None:
        # v1 has order_count_30d=5 in segment_cache but was 0 at assignment — must get 0
        result = load_experiment(
            engine_with_pre_segments, "exp-001", segment_scope="pre_experiment"
        )
        control = next(v for v in result.variants if v.name == "control")
        v1_row = control.visitors[control.visitors["visitor_id"] == "v1"]
        assert len(v1_row) == 1
        assert v1_row.iloc[0]["order_count_30d"] == 0

    def test_outcome_columns_still_present_with_pre_experiment_scope(
        self, engine_with_pre_segments
    ) -> None:
        result = load_experiment(
            engine_with_pre_segments, "exp-001", segment_scope="pre_experiment"
        )
        control = next(v for v in result.variants if v.name == "control")
        for col in ("visitor_id", "converted", "revenue", "variant"):
            assert col in control.visitors.columns, f"Missing column: {col}"

    def test_order_count_30d_cast_to_integer_with_pre_experiment_scope(
        self, engine_with_pre_segments
    ) -> None:
        result = load_experiment(
            engine_with_pre_segments, "exp-001", segment_scope="pre_experiment"
        )
        for variant in result.variants:
            dtype = variant.visitors["order_count_30d"].dtype
            assert pd.api.types.is_integer_dtype(dtype), (
                f"Expected integer dtype, got {dtype} for variant {variant.name!r}"
            )

    def test_visitor_without_pre_segments_row_gets_null_lifecycle_stage(
        self, engine_with_pre_segments
    ) -> None:
        # v2 has no rows in experiment_pre_segments — LEFT JOIN must yield NULL
        result = load_experiment(
            engine_with_pre_segments, "exp-001", segment_scope="pre_experiment"
        )
        control = next(v for v in result.variants if v.name == "control")
        v2_row = control.visitors[control.visitors["visitor_id"] == "v2"]
        assert len(v2_row) == 1
        assert pd.isna(v2_row.iloc[0]["lifecycle_stage"])


# ---------------------------------------------------------------------------
# CausalGateError on missing pre-experiment data
# ---------------------------------------------------------------------------


class TestLoadExperimentCausalGateError:
    def test_empty_pre_segments_table_raises_causal_gate_error(
        self, engine_empty_pre_segments
    ) -> None:
        with pytest.raises(CausalGateError):
            load_experiment(
                engine_empty_pre_segments, "exp-001", segment_scope="pre_experiment"
            )

    def test_causal_gate_error_message_contains_experiment_id(
        self, engine_empty_pre_segments
    ) -> None:
        with pytest.raises(CausalGateError, match="exp-001"):
            load_experiment(
                engine_empty_pre_segments, "exp-001", segment_scope="pre_experiment"
            )

    def test_causal_gate_error_message_instructs_dbt_pipeline(
        self, engine_empty_pre_segments
    ) -> None:
        with pytest.raises(CausalGateError, match="dbt"):
            load_experiment(
                engine_empty_pre_segments, "exp-001", segment_scope="pre_experiment"
            )

    def test_default_scope_still_works_without_pre_segments_table(
        self, sqlite_engine
    ) -> None:
        # sqlite_engine has no experiment_pre_segments table at all —
        # default scope must not attempt to use it (backwards compatible)
        result = load_experiment(sqlite_engine, "exp-001")
        assert isinstance(result, ExperimentData)

    def test_nonexistent_experiment_with_pre_experiment_scope_raises_value_error(
        self, engine_empty_pre_segments
    ) -> None:
        # A nonexistent experiment should raise ValueError, not CausalGateError,
        # even when pre_experiment scope is requested
        with pytest.raises(ValueError, match="nonexistent-experiment"):
            load_experiment(
                engine_empty_pre_segments, "nonexistent-experiment",
                segment_scope="pre_experiment",
            )


# ---------------------------------------------------------------------------
# Missing experiment_pre_segments table → CausalGateError
# ---------------------------------------------------------------------------


@pytest.fixture
def engine_no_pre_segments_table() -> sa.engine.Engine:
    """Engine with outcomes data but NO experiment_pre_segments table at all.

    Unlike engine_empty_pre_segments (table exists, no rows), this engine
    lacks the table entirely — simulating a state before dbt has ever run
    the pre-segment materialization.
    """
    engine = sa.create_engine("sqlite:///:memory:")

    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS intermediate"))
        conn.execute(sa.text("ATTACH DATABASE ':memory:' AS analytics"))

        conn.execute(sa.text("""
            CREATE TABLE intermediate.experiment_visitor_outcomes (
                visitor_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                assigned_at TEXT,
                surface TEXT,
                converted INTEGER,
                revenue REAL,
                orders_count INTEGER,
                sessions_count INTEGER,
                viewed_product INTEGER,
                added_to_cart INTEGER,
                started_checkout INTEGER,
                submitted_review INTEGER,
                review_rating REAL,
                shared_product INTEGER
            )
        """))
        conn.execute(sa.text("""
            CREATE TABLE analytics.segment_cache (
                visitor_id TEXT NOT NULL,
                lifecycle_stage TEXT,
                engagement_level TEXT,
                order_count_30d TEXT,
                refreshed_at TEXT
            )
        """))
        # NOTE: intermediate.experiment_pre_segments is NOT created

        conn.execute(sa.text("""
            INSERT INTO intermediate.experiment_visitor_outcomes VALUES
            ('v1', 'exp-001', 'control', '2024-01-01', 'homepage', 1, 50.0, 1, 2, 1, 1, 1, 0, NULL, 0)
        """))
        conn.execute(sa.text("""
            INSERT INTO analytics.segment_cache VALUES
            ('v1', 'active', 'high', '5', '2024-01-15')
        """))

        conn.commit()

    return engine


class TestLoadExperimentMissingPreSegmentsTable:
    def test_missing_table_raises_causal_gate_error(
        self, engine_no_pre_segments_table
    ) -> None:
        with pytest.raises(CausalGateError):
            load_experiment(
                engine_no_pre_segments_table, "exp-001",
                segment_scope="pre_experiment",
            )

    def test_missing_table_error_mentions_dbt(
        self, engine_no_pre_segments_table
    ) -> None:
        with pytest.raises(CausalGateError, match="dbt"):
            load_experiment(
                engine_no_pre_segments_table, "exp-001",
                segment_scope="pre_experiment",
            )

    def test_missing_table_does_not_raise_raw_database_error(
        self, engine_no_pre_segments_table
    ) -> None:
        # Must raise CausalGateError, not the raw DatabaseError/OperationalError
        with pytest.raises(CausalGateError) as exc_info:
            load_experiment(
                engine_no_pre_segments_table, "exp-001",
                segment_scope="pre_experiment",
            )
        # The original DB error should be chained (for debugging), not the raised type
        assert exc_info.value.__cause__ is not None

    def test_default_scope_unaffected_by_missing_pre_segments_table(
        self, engine_no_pre_segments_table
    ) -> None:
        # Default scope uses segment_cache, not experiment_pre_segments
        result = load_experiment(engine_no_pre_segments_table, "exp-001")
        assert isinstance(result, ExperimentData)


# ---------------------------------------------------------------------------
# Invalid segment_scope parameter
# ---------------------------------------------------------------------------


class TestLoadExperimentInvalidScope:
    def test_invalid_segment_scope_raises_value_error(self, sqlite_engine) -> None:
        with pytest.raises(ValueError, match="Invalid segment_scope"):
            load_experiment(sqlite_engine, "exp-001", segment_scope="invalid")

    def test_typo_segment_scope_raises_value_error(self, sqlite_engine) -> None:
        with pytest.raises(ValueError, match="Invalid segment_scope"):
            load_experiment(sqlite_engine, "exp-001", segment_scope="preexperiment")
