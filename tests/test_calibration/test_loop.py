"""
Tests for pytyche.calibration.loop — loop calibration (12.4).

REVENUE_REVERSAL scenario with 3 seeds, n=5000.
Verifies the full iteration-1 → segment discovery → iteration-2 pipeline.
"""

from __future__ import annotations

import json

import pytest
import sqlalchemy as sa

from pytyche.calibration.loop import (
    LoopCalibrationRecord,
    compute_loop_summary,
    run_loop_calibration,
)
from pytyche.calibration.scenarios import REVENUE_REVERSAL
from pytyche.contracts import ExperimentData
from pytyche.db import Base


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


_FAST_SAMPLE = dict(draws=200, tune=100, chains=2, cores=2, random_seed=42)


def _make_analyze_fn(engine: sa.engine.Engine):
    """Build analyze_fn closure over SQLite engine with fast sampling."""
    from pytyche.analyze import analyze_from_data

    def analyze_fn(data: ExperimentData):
        return analyze_from_data(engine=engine, data=data, run_hte=False, **_FAST_SAMPLE)

    return analyze_fn


# ---------------------------------------------------------------------------
# Fixture: run loop calibration once (module-scoped)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loop_records() -> list[LoopCalibrationRecord]:
    """Run loop calibration on REVENUE_REVERSAL with 3 seeds. Module-scope — runs once."""
    engine = _make_sqlite_engine()
    analyze_fn = _make_analyze_fn(engine)
    records = run_loop_calibration(
        scenario_config=REVENUE_REVERSAL,
        seeds=[1, 2, 3],
        analyze_fn=analyze_fn,
        n_visitors=5000,
        split_ratio=0.5,
    )
    return records


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.calibration
class TestLoopCalibration:
    """Integration tests for loop calibration using REVENUE_REVERSAL (3 seeds)."""

    def test_returns_list_of_records(self, loop_records: list[LoopCalibrationRecord]) -> None:
        assert isinstance(loop_records, list)
        assert all(isinstance(r, LoopCalibrationRecord) for r in loop_records)

    def test_emits_one_record_per_seed(self, loop_records: list[LoopCalibrationRecord]) -> None:
        assert len(loop_records) == 3

    def test_scenario_id_matches(self, loop_records: list[LoopCalibrationRecord]) -> None:
        for r in loop_records:
            assert r.scenario_id == REVENUE_REVERSAL["id"]

    def test_iter1_truth_lift_is_set(self, loop_records: list[LoopCalibrationRecord]) -> None:
        for r in loop_records:
            assert isinstance(r.iter1_truth_lift, float)

    def test_iter1_est_lift_mean_is_set(self, loop_records: list[LoopCalibrationRecord]) -> None:
        for r in loop_records:
            assert isinstance(r.iter1_est_lift_mean, float)

    def test_iter1_decision_is_valid(self, loop_records: list[LoopCalibrationRecord]) -> None:
        valid = {"ship", "continue", "stop"}
        for r in loop_records:
            assert r.iter1_decision in valid

    def test_segment_discovered_in_at_least_one_seed(
        self, loop_records: list[LoopCalibrationRecord]
    ) -> None:
        """At least one seed should discover a target segment."""
        found = [r for r in loop_records if r.target_segment_description is not None]
        assert len(found) >= 1, (
            "No seeds discovered a target segment — HTE discovery may have failed"
        )

    def test_iter2_fields_set_when_segment_found(
        self, loop_records: list[LoopCalibrationRecord]
    ) -> None:
        """When a segment is found, iter2 fields are populated."""
        found = [r for r in loop_records if r.target_segment_description is not None]
        for r in found:
            assert r.target_segment_key is not None
            assert r.iter2_truth_lift is not None
            assert r.iter2_est_lift_mean is not None
            assert r.iter2_decision is not None
            assert r.iter2_decision_correct is not None
            assert r.lift_improved is not None
            assert r.lift_delta is not None
            if r.beneficial_segment_name is not None:
                assert r.correct_targeting is not None

    def test_iter2_fields_none_when_no_segment(
        self, loop_records: list[LoopCalibrationRecord]
    ) -> None:
        """When no segment is found, iter2 fields are None."""
        not_found = [r for r in loop_records if r.target_segment_description is None]
        for r in not_found:
            assert r.iter2_truth_lift is None
            assert r.iter2_est_lift_mean is None
            assert r.iter2_decision is None

    def test_records_are_json_serializable(
        self, loop_records: list[LoopCalibrationRecord]
    ) -> None:
        for r in loop_records:
            serialized = json.dumps(r.to_dict())
            assert isinstance(serialized, str)

    def test_compute_loop_summary_returns_dict(
        self, loop_records: list[LoopCalibrationRecord]
    ) -> None:
        summary = compute_loop_summary(loop_records)
        assert isinstance(summary, dict)
        assert summary["n_seeds"] == 3
        assert "segment_discovery_rate" in summary
        assert "mean_selection_gap" in summary
        assert "lift_improvement_rate" in summary
        assert "correct_targeting_rate" in summary

    def test_summary_discovery_rate_is_fraction(
        self, loop_records: list[LoopCalibrationRecord]
    ) -> None:
        summary = compute_loop_summary(loop_records)
        rate = summary["segment_discovery_rate"]
        assert 0.0 <= rate <= 1.0
