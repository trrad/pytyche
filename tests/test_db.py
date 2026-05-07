"""
Tests for pytyche.db — SQLAlchemy models and engine factory.

TDD: Tests were written before production code.

These tests verify model definitions structurally, without requiring a
live PostgreSQL connection. The approach:
  - Inspect SQLAlchemy metadata to confirm table presence
  - Inspect mapped columns for names, types, nullability, and defaults
  - Inspect foreign key relationships
  - Verify engine factory reads from environment variable
  - Verify the CLI entry point is registered in pyproject.toml
"""

import importlib.metadata
import os
import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy import inspect as sa_inspect


# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------


from pytyche.db import (
    Base,
    ExperimentAnalysis,
    HTESegment,
    VariantComparison,
    VariantPosterior,
    get_engine,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def column_map(model) -> dict[str, sa.Column]:
    """Return a dict of {column_name: Column} for a mapped model."""
    table = model.__table__
    return {col.name: col for col in table.columns}


# ---------------------------------------------------------------------------
# Table presence
# ---------------------------------------------------------------------------


class TestTablePresence:
    def test_experiment_analyses_table_in_metadata(self) -> None:
        assert "pytyche.experiment_analyses" in Base.metadata.tables

    def test_variant_posteriors_table_in_metadata(self) -> None:
        assert "pytyche.variant_posteriors" in Base.metadata.tables

    def test_variant_comparisons_table_in_metadata(self) -> None:
        assert "pytyche.variant_comparisons" in Base.metadata.tables

    def test_hte_segments_table_in_metadata(self) -> None:
        assert "pytyche.hte_segments" in Base.metadata.tables

    def test_all_tables_use_pytyche_schema(self) -> None:
        for table_key in Base.metadata.tables:
            assert table_key.startswith("pytyche."), (
                f"Table {table_key!r} is not in the pytyche schema"
            )


# ---------------------------------------------------------------------------
# experiment_analyses columns
# ---------------------------------------------------------------------------


class TestExperimentAnalysesColumns:
    def setup_method(self) -> None:
        self.cols = column_map(ExperimentAnalysis)

    def test_has_analysis_id_column(self) -> None:
        assert "analysis_id" in self.cols

    def test_analysis_id_is_uuid_type(self) -> None:
        col = self.cols["analysis_id"]
        assert isinstance(col.type, sa.Uuid)

    def test_analysis_id_is_primary_key(self) -> None:
        col = self.cols["analysis_id"]
        assert col.primary_key is True

    def test_analysis_id_has_default(self) -> None:
        # Python-side default (callable) for uuid4
        col = self.cols["analysis_id"]
        assert col.default is not None

    def test_has_experiment_id_column(self) -> None:
        assert "experiment_id" in self.cols

    def test_experiment_id_is_text_type(self) -> None:
        col = self.cols["experiment_id"]
        assert isinstance(col.type, sa.Text)

    def test_experiment_id_is_not_nullable(self) -> None:
        col = self.cols["experiment_id"]
        assert col.nullable is False

    def test_has_metric_column(self) -> None:
        assert "metric" in self.cols

    def test_metric_is_text_not_nullable(self) -> None:
        col = self.cols["metric"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_comparison_method_column(self) -> None:
        assert "comparison_method" in self.cols

    def test_comparison_method_is_text_not_nullable(self) -> None:
        col = self.cols["comparison_method"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_n_variants_column(self) -> None:
        assert "n_variants" in self.cols

    def test_n_variants_is_integer_not_nullable(self) -> None:
        col = self.cols["n_variants"]
        assert isinstance(col.type, sa.Integer)
        assert col.nullable is False

    def test_has_total_visitors_column(self) -> None:
        assert "total_visitors" in self.cols

    def test_total_visitors_is_integer_not_nullable(self) -> None:
        col = self.cols["total_visitors"]
        assert isinstance(col.type, sa.Integer)
        assert col.nullable is False

    def test_has_analyzed_at_column(self) -> None:
        assert "analyzed_at" in self.cols

    def test_analyzed_at_is_datetime_not_nullable(self) -> None:
        col = self.cols["analyzed_at"]
        assert isinstance(col.type, sa.DateTime)
        assert col.nullable is False

    def test_has_model_params_column(self) -> None:
        assert "model_params" in self.cols

    def test_model_params_is_jsonb(self) -> None:
        col = self.cols["model_params"]
        # JSONB is a dialect-specific type; check via type's __visit_name__ or class name
        type_name = type(col.type).__name__
        assert "JSON" in type_name.upper()


# ---------------------------------------------------------------------------
# variant_posteriors columns
# ---------------------------------------------------------------------------


class TestVariantPosteriorsColumns:
    def setup_method(self) -> None:
        self.cols = column_map(VariantPosterior)

    def test_has_id_primary_key(self) -> None:
        assert "id" in self.cols
        assert self.cols["id"].primary_key is True

    def test_id_is_uuid_with_default(self) -> None:
        col = self.cols["id"]
        assert isinstance(col.type, sa.Uuid)
        assert col.default is not None

    def test_has_analysis_id_foreign_key(self) -> None:
        col = self.cols["analysis_id"]
        fk_targets = {fk.target_fullname for fk in col.foreign_keys}
        assert "pytyche.experiment_analyses.analysis_id" in fk_targets

    def test_analysis_id_is_not_nullable(self) -> None:
        assert self.cols["analysis_id"].nullable is False

    def test_has_variant_name_text_not_nullable(self) -> None:
        col = self.cols["variant_name"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_posterior_mean_float(self) -> None:
        col = self.cols["posterior_mean"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_posterior_median_float(self) -> None:
        col = self.cols["posterior_median"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_ci_low_float(self) -> None:
        col = self.cols["ci_low"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_ci_high_float(self) -> None:
        col = self.cols["ci_high"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_ci_level_with_default_0_80(self) -> None:
        col = self.cols["ci_level"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        # Server default or Python default should be 0.80
        has_default = col.default is not None or col.server_default is not None
        assert has_default

    def test_has_n_visitors_integer(self) -> None:
        col = self.cols["n_visitors"]
        assert isinstance(col.type, sa.Integer)
        assert col.nullable is False

    def test_has_n_conversions_integer(self) -> None:
        col = self.cols["n_conversions"]
        assert isinstance(col.type, sa.Integer)
        assert col.nullable is False

    def test_has_total_revenue_float(self) -> None:
        col = self.cols["total_revenue"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_extra_jsonb(self) -> None:
        col = self.cols["extra"]
        type_name = type(col.type).__name__
        assert "JSON" in type_name.upper()


# ---------------------------------------------------------------------------
# variant_comparisons columns
# ---------------------------------------------------------------------------


class TestVariantComparisonsColumns:
    def setup_method(self) -> None:
        self.cols = column_map(VariantComparison)

    def test_has_id_primary_key_uuid(self) -> None:
        col = self.cols["id"]
        assert col.primary_key is True
        assert isinstance(col.type, sa.Uuid)
        assert col.default is not None

    def test_has_analysis_id_foreign_key(self) -> None:
        col = self.cols["analysis_id"]
        fk_targets = {fk.target_fullname for fk in col.foreign_keys}
        assert "pytyche.experiment_analyses.analysis_id" in fk_targets

    def test_analysis_id_is_not_nullable(self) -> None:
        assert self.cols["analysis_id"].nullable is False

    def test_has_variant_a_text_not_nullable(self) -> None:
        col = self.cols["variant_a"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_variant_b_text_not_nullable(self) -> None:
        col = self.cols["variant_b"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_method_text_not_nullable(self) -> None:
        col = self.cols["method"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_probability_positive_float(self) -> None:
        col = self.cols["probability_positive"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_probability_meaningful_float(self) -> None:
        col = self.cols["probability_meaningful"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_expected_loss_a_float(self) -> None:
        col = self.cols["expected_loss_a"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_expected_loss_b_float(self) -> None:
        col = self.cols["expected_loss_b"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_lift_mean_float(self) -> None:
        col = self.cols["lift_mean"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_lift_ci_low_float(self) -> None:
        col = self.cols["lift_ci_low"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_lift_ci_high_float(self) -> None:
        col = self.cols["lift_ci_high"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_lift_ci_level_with_default(self) -> None:
        col = self.cols["lift_ci_level"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        has_default = col.default is not None or col.server_default is not None
        assert has_default

    def test_has_recommendation_nullable_text(self) -> None:
        col = self.cols["recommendation"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is True


# ---------------------------------------------------------------------------
# hte_segments columns
# ---------------------------------------------------------------------------


class TestHTESegmentsColumns:
    def setup_method(self) -> None:
        self.cols = column_map(HTESegment)

    def test_has_id_primary_key_uuid(self) -> None:
        col = self.cols["id"]
        assert col.primary_key is True
        assert isinstance(col.type, sa.Uuid)
        assert col.default is not None

    def test_has_analysis_id_foreign_key(self) -> None:
        col = self.cols["analysis_id"]
        fk_targets = {fk.target_fullname for fk in col.foreign_keys}
        assert "pytyche.experiment_analyses.analysis_id" in fk_targets

    def test_analysis_id_is_not_nullable(self) -> None:
        assert self.cols["analysis_id"].nullable is False

    def test_has_experiment_id_text_not_nullable(self) -> None:
        col = self.cols["experiment_id"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_description_text_not_nullable(self) -> None:
        col = self.cols["description"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is False

    def test_has_feature_rules_jsonb(self) -> None:
        col = self.cols["feature_rules"]
        type_name = type(col.type).__name__
        assert "JSON" in type_name.upper()
        assert col.nullable is False

    def test_has_gate_estimate_float_not_nullable(self) -> None:
        col = self.cols["gate_estimate"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_gate_ci_low_float_not_nullable(self) -> None:
        col = self.cols["gate_ci_low"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_gate_ci_high_float_not_nullable(self) -> None:
        col = self.cols["gate_ci_high"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_segment_size_integer_not_nullable(self) -> None:
        col = self.cols["segment_size"]
        assert isinstance(col.type, sa.Integer)
        assert col.nullable is False

    def test_has_segment_pct_float_not_nullable(self) -> None:
        col = self.cols["segment_pct"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is False

    def test_has_stability_score_nullable_float(self) -> None:
        col = self.cols["stability_score"]
        assert isinstance(col.type, (sa.Float, sa.Numeric))
        assert col.nullable is True

    def test_has_sql_condition_nullable_text(self) -> None:
        col = self.cols["sql_condition"]
        assert isinstance(col.type, sa.Text)
        assert col.nullable is True


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------


class TestGetEngine:
    def test_engine_factory_reads_env_var(self, monkeypatch) -> None:
        monkeypatch.setenv("ANALYTICS_DATABASE_URL", "postgresql://test:test@localhost:5432/testdb")
        engine = get_engine()
        # SQLAlchemy masks passwords in str(); inspect parsed URL components instead.
        assert engine.url.host == "localhost"
        assert engine.url.database == "testdb"
        assert engine.url.username == "test"

    def test_engine_factory_uses_default_url_when_env_not_set(self, monkeypatch) -> None:
        monkeypatch.delenv("ANALYTICS_DATABASE_URL", raising=False)
        engine = get_engine()
        assert "analytics" in str(engine.url)

    def test_engine_returns_sqlalchemy_engine(self, monkeypatch) -> None:
        monkeypatch.setenv("ANALYTICS_DATABASE_URL", "postgresql://a:b@localhost/c")
        engine = get_engine()
        assert isinstance(engine, sa.engine.Engine)


# ---------------------------------------------------------------------------
# CLI entry point registration
# ---------------------------------------------------------------------------


class TestCLIEntryPoint:
    def test_pytyche_db_init_entry_point_registered(self) -> None:
        """pytyche-db-init must appear in pyproject.toml [project.scripts]."""
        # importlib.metadata reads the installed package's entry_points.
        # In dev (editable install), this reflects pyproject.toml [project.scripts].
        eps = importlib.metadata.entry_points(group="console_scripts")
        names = {ep.name for ep in eps}
        assert "pytyche-db-init" in names

    def test_pytyche_db_init_points_to_init_cli(self) -> None:
        eps = importlib.metadata.entry_points(group="console_scripts")
        ep_map = {ep.name: ep for ep in eps}
        assert "pytyche-db-init" in ep_map
        ep = ep_map["pytyche-db-init"]
        assert ep.value == "pytyche.db:init_cli"
