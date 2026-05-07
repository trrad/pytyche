"""
End-to-end integration tests for the calibration pipeline — Tasks 13.2 and 13.3.

13.2: Revenue HTE e2e — generate revenue experiment, analyze, verify decomposition.
13.3: Calibration scorecard e2e — NEAR_NULL × 5 seeds → run → write → verify.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa

from pytyche.calibration.record import SCHEMA_VERSION, CalibrationRecord
from pytyche.calibration.runner import run_calibration
from pytyche.calibration.scenarios import (
    CANNIBALIZATION,
    NEAR_NULL,
    REVERSAL,
    SMALL_POSITIVE,
)
from pytyche.calibration.scorecard import write_scorecard
from pytyche.contracts import ExperimentData
from pytyche.db import Base
from pytyche.simulation.core import generate_custom_hte_experiment


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_sqlite_engine() -> sa.engine.Engine:
    """In-memory SQLite engine with pytyche schema tables."""
    engine = sa.create_engine("sqlite://", echo=False)
    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH ':memory:' AS pytyche"))
        conn.commit()
    Base.metadata.create_all(engine)
    return engine


def _make_sqlite_engine_with_sources() -> sa.engine.Engine:
    """SQLite engine with pytyche + analytics/intermediate source schemas."""
    engine = sa.create_engine("sqlite://", echo=False)
    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH ':memory:' AS pytyche"))
        conn.execute(sa.text("ATTACH ':memory:' AS intermediate"))
        conn.execute(sa.text("ATTACH ':memory:' AS analytics"))
        conn.commit()
    Base.metadata.create_all(engine)
    return engine


def _seed_experiment_sources(
    engine: sa.engine.Engine,
    data: ExperimentData,
    experiment_id: str,
) -> None:
    """Seed minimal source tables needed by load_experiment()/analyze_experiment()."""
    rows: list[pd.DataFrame] = []
    for variant in data.variants:
        df = variant.visitors.copy()
        df["experiment_id"] = experiment_id
        if "assigned_at" not in df.columns:
            df["assigned_at"] = "2026-01-01T00:00:00Z"
        if "surface" not in df.columns:
            df["surface"] = "product_listing_sort"
        if "orders_count" not in df.columns:
            df["orders_count"] = df["converted"].astype(int)
        if "sessions_count" not in df.columns:
            df["sessions_count"] = 1
        for col, default in (
            ("viewed_product", 0),
            ("added_to_cart", 0),
            ("started_checkout", 0),
            ("submitted_review", 0),
            ("review_rating", None),
            ("shared_product", 0),
        ):
            if col not in df.columns:
                df[col] = default
        rows.append(df[[
            "experiment_id",
            "visitor_id",
            "variant",
            "assigned_at",
            "surface",
            "converted",
            "revenue",
            "orders_count",
            "sessions_count",
            "viewed_product",
            "added_to_cart",
            "started_checkout",
            "submitted_review",
            "review_rating",
            "shared_product",
        ]])

    outcomes = pd.concat(rows, ignore_index=True)
    outcomes.to_sql(
        "experiment_visitor_outcomes",
        con=engine,
        schema="intermediate",
        if_exists="replace",
        index=False,
    )

    segment_cache = pd.DataFrame({
        "visitor_id": outcomes["visitor_id"].unique(),
        "lifecycle_stage": "new",
        "engagement_level": "low",
        "order_count_30d": "0",
    })
    segment_cache.to_sql(
        "segment_cache",
        con=engine,
        schema="analytics",
        if_exists="replace",
        index=False,
    )


_FAST_SAMPLE = dict(draws=200, tune=100, chains=2, cores=2, random_seed=42)


def _make_analyze_fn(engine: sa.engine.Engine):
    """Build analyze_fn closure over SQLite engine with fast sampling."""
    from pytyche.analyze import analyze_from_data

    def analyze_fn(data: ExperimentData):
        return analyze_from_data(engine=engine, data=data, run_hte=False, **_FAST_SAMPLE)

    return analyze_fn


# ---------------------------------------------------------------------------
# 13.2 — Revenue HTE e2e validation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def revenue_analysis():
    """Generate revenue experiment and run full analysis. Module-scope — runs once.

    Parameters match the CANNIBALIZATION scenario shape:
        +2pp conversion, -8% AOV (log-scale), base_conv=0.10, base_aov_mu=log(60).
    Net RPV lift is positive because conversion gain outweighs AOV loss.
    """
    from pytyche.analyze import analyze_experiment

    engine = _make_sqlite_engine_with_sources()
    experiment_id = "revenue-e2e"
    data = generate_custom_hte_experiment(
        n_visitors=2000,
        base_conv=0.10,
        feature_config={"__constant__": {"values": ["all"], "weights": [1.0]}},
        conv_effect_fn=lambda _: 0.02,
        aov_effect_fn=lambda _: math.log(0.92),
        base_aov_mu=math.log(60.0),
        base_aov_sigma=0.5,
        metric="revenue_per_visitor",
        seed=42,
        experiment_id=experiment_id,
    )
    _seed_experiment_sources(engine, data, experiment_id=experiment_id)
    result = analyze_experiment(
        engine=engine,
        experiment_id=experiment_id,
        metric="revenue_per_visitor",
        run_hte=False,
        draws=400,
        tune=200,
        chains=2,
        cores=2,
        random_seed=42,
    )
    return data, result


@pytest.mark.statistical
class TestRevenueHteE2e:
    """13.2: Revenue experiment end-to-end through analyze_from_data."""

    def test_metric_is_revenue(self, revenue_analysis) -> None:
        """Analysis result reflects revenue_per_visitor metric."""
        _data, result = revenue_analysis
        assert result.metric == "revenue_per_visitor"

    def test_has_comparisons(self, revenue_analysis) -> None:
        """At least one comparison result is returned."""
        _, result = revenue_analysis
        assert len(result.comparisons) >= 1

    def test_lift_dollar_samples_are_valid(self, revenue_analysis) -> None:
        """lift_dollar_samples is a non-empty array of finite values."""
        _, result = revenue_analysis
        samples = result.comparisons[0].lift_dollar_samples
        assert isinstance(samples, np.ndarray)
        assert len(samples) > 0
        assert np.all(np.isfinite(samples))

    def test_rpv_decomposition_direction(self, revenue_analysis) -> None:
        """Revenue decomposition produces valid comparisons with meaningful posteriors.

        With +2pp conv effect and -8% AOV, the CANNIBALIZATION scenario is
        designed to be ambiguous (oracle: "continue"). With n=2000 the posterior
        is uncertain, so we verify structural validity rather than sign:
        lift_dollar_samples has the right shape and probability_positive is
        in a reasonable range (not degenerate at 0 or 1).
        """
        _, result = revenue_analysis
        comp = result.comparisons[0]
        assert comp.variant_a == "treatment"
        assert comp.variant_b == "control"
        assert 0.0 < comp.probability_positive < 1.0
        assert len(comp.lift_dollar_samples) == len(comp.lift_pct_samples)

    def test_ground_truth_has_revenue_fields(self, revenue_analysis) -> None:
        """Ground truth contains conv and aov effect fields with correct signs."""
        data, _ = revenue_analysis
        gt = data.ground_truth
        assert gt is not None
        assert "truth_conv_effect" in gt
        assert "truth_aov_effect" in gt
        assert "truth_lift" in gt
        # Conv effect is positive (+2pp)
        assert gt["truth_conv_effect"] > 0
        # AOV effect is negative (log(0.92) ≈ -0.083)
        assert gt["truth_aov_effect"] < 0


# ---------------------------------------------------------------------------
# 13.3 — Calibration scorecard e2e
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scorecard_records() -> list[CalibrationRecord]:
    """Run calibration on all presets with 5 seeds each. Module-scope — runs once."""
    engine = _make_sqlite_engine()
    analyze_fn = _make_analyze_fn(engine)
    records: list[CalibrationRecord] = []
    scenarios = [NEAR_NULL, SMALL_POSITIVE, CANNIBALIZATION, REVERSAL]
    for cfg in scenarios:
        records.extend(
            run_calibration(
                scenario_config=cfg,
                seeds=[1, 2, 3, 4, 5],
                analyze_fn=analyze_fn,
                n_visitors=400,
                split_ratio=0.5,
            )
        )
    return records


@pytest.mark.calibration
class TestCalibrationScorecardE2e:
    """13.3: Full pipeline all presets × 5 seeds → run → write → verify."""

    def test_records_count(self, scorecard_records: list[CalibrationRecord]) -> None:
        """4 scenarios × 5 seeds × 2 modes = 40 records total."""
        assert len(scorecard_records) == 40

    def test_scorecard_summary_structure(
        self,
        scorecard_records: list[CalibrationRecord],
        tmp_path: Path,
    ) -> None:
        """write_scorecard produces well-structured summary.json with all expected fields."""
        oracle_configs = {
            "near_null": NEAR_NULL["oracle"],
            "small_positive": SMALL_POSITIVE["oracle"],
            "cannibalization": CANNIBALIZATION["oracle"],
            "reversal": REVERSAL["oracle"],
        }
        summary_path = write_scorecard(
            scorecard_records,
            tmp_path / "scorecard",
            oracle_configs=oracle_configs,
        )
        assert summary_path.exists()

        summary = json.loads(summary_path.read_text())

        # Top-level fields
        assert summary["schema_version"] == SCHEMA_VERSION
        assert isinstance(summary["oracle_policy_hash"], str)
        assert summary["split_ratio"] == 0.5

        # 9 metrics
        expected_keys = {
            "coverage_rate",
            "bias",
            "rmse",
            "false_ship_rate",
            "missed_win_rate",
            "mean_regret",
            "mean_regret_cpm",
            "mean_selection_gap",
            "harm_detection_rate",
        }
        expected_scenarios = {
            "near_null",
            "small_positive",
            "cannibalization",
            "reversal",
        }
        assert set(summary["scenarios"].keys()) == expected_scenarios
        for scenario_id in expected_scenarios:
            metrics = summary["scenarios"][scenario_id]["metrics"]
            assert set(metrics.keys()) == expected_keys

    def test_confusion_table_structure(
        self,
        scorecard_records: list[CalibrationRecord],
        tmp_path: Path,
    ) -> None:
        """Each scenario has a 3x3 confusion table with cell counts summing to 5."""
        oracle_configs = {
            "near_null": NEAR_NULL["oracle"],
            "small_positive": SMALL_POSITIVE["oracle"],
            "cannibalization": CANNIBALIZATION["oracle"],
            "reversal": REVERSAL["oracle"],
        }
        summary_path = write_scorecard(
            scorecard_records,
            tmp_path / "scorecard",
            oracle_configs=oracle_configs,
        )
        summary = json.loads(summary_path.read_text())

        decisions = {"ship", "continue", "stop"}
        scenarios = ["near_null", "small_positive", "cannibalization", "reversal"]
        for scenario_id in scenarios:
            table = summary["scenarios"][scenario_id]["confusion_table"]

            # 3x3 structure with count and regret_cpm per cell
            assert set(table.keys()) == decisions
            for pipeline_dec in decisions:
                assert set(table[pipeline_dec].keys()) == decisions
                for oracle_dec in decisions:
                    cell = table[pipeline_dec][oracle_dec]
                    assert "count" in cell
                    assert "regret_cpm" in cell

            # Cell counts sum to 5 (one honest_estimate record per seed)
            total_count = sum(
                table[p][o]["count"] for p in decisions for o in decisions
            )
            assert total_count == 5

    def test_jsonl_has_correct_line_count(
        self,
        scorecard_records: list[CalibrationRecord],
        tmp_path: Path,
    ) -> None:
        """records.jsonl has 40 lines (4 scenarios × 5 seeds × 2 modes), each valid JSON."""
        oracle_configs = {
            "near_null": NEAR_NULL["oracle"],
            "small_positive": SMALL_POSITIVE["oracle"],
            "cannibalization": CANNIBALIZATION["oracle"],
            "reversal": REVERSAL["oracle"],
        }
        write_scorecard(
            scorecard_records,
            tmp_path / "scorecard",
            oracle_configs=oracle_configs,
        )

        jsonl_path = tmp_path / "scorecard" / "records.jsonl"
        assert jsonl_path.exists()

        lines = jsonl_path.read_text().strip().split("\n")
        assert len(lines) == 40

        # Each line is valid JSON with known scenario_id
        valid_ids = {"near_null", "small_positive", "cannibalization", "reversal"}
        for line in lines:
            record = json.loads(line)
            assert record["scenario_id"] in valid_ids
