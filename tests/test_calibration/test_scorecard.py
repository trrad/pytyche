"""
Tests for pytyche.calibration.scorecard — write_scorecard function.

TDD: Tests were written before production code.
Fast tier — no MCMC, no @calibration markers. Uses fixture records with known values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pytyche.calibration.record import SCHEMA_VERSION, CalibrationRecord
from pytyche.calibration.scorecard import write_scorecard
from pytyche.calibration.scenarios import NEAR_NULL


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(
    scenario_id: str = "near_null",
    seed: int = 1,
    analysis_mode: str = "honest_estimate",
    decision: str = "continue",
    decision_correct: bool = True,
    effect: float = 0.001,
    regret: float = 0.0,
    regret_cpm: float = 0.0,
    selection_gap: float | None = None,
    **kwargs,
) -> CalibrationRecord:
    """Minimal valid CalibrationRecord for scorecard tests."""
    defaults = dict(
        scenario_id=scenario_id,
        seed=seed,
        analysis_mode=analysis_mode,
        split_seed=42,
        split_ratio=0.5,
        effect=effect,
        metric_id="conversion_rate",
        metric_family="binary",
        effect_components={"conv_effect": effect},
        estimator_id="causal_forest_dml",
        estimator_config_hash=None,
        est_lift_mean=0.001,
        ci_low=-0.002,
        ci_high=0.004,
        p_positive=0.55,
        expected_loss=0.001,
        decision=decision,
        decision_correct=decision_correct,
        regret=regret,
        regret_cpm=regret_cpm,
        selection_gap=selection_gap,
        harmful_segment_detected=False,
        segment_deployable=True,
    )
    defaults.update(kwargs)
    return CalibrationRecord(**defaults)  # type: ignore[arg-type]


def _make_oracle_configs() -> dict[str, dict]:
    """Oracle configs for near_null scenario."""
    return {"near_null": NEAR_NULL["oracle"]}


def _make_minimal_records() -> list[CalibrationRecord]:
    """A small set of fixture records across both modes."""
    return [
        _make_record(seed=1, analysis_mode="explore", decision="continue"),
        _make_record(seed=2, analysis_mode="honest_estimate", decision="continue"),
        _make_record(seed=3, analysis_mode="honest_estimate", decision="continue"),
    ]


# ---------------------------------------------------------------------------
# TestWriteScorecard
# ---------------------------------------------------------------------------


class TestWriteScorecard:
    def test_creates_output_directory(self, tmp_path: Path) -> None:
        output_dir = tmp_path / "new_subdir" / "nested"
        records = _make_minimal_records()
        write_scorecard(records, output_dir, _make_oracle_configs())
        assert output_dir.is_dir()

    def test_writes_jsonl_file(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        jsonl_path = tmp_path / "records.jsonl"
        assert jsonl_path.exists()

    def test_jsonl_has_one_line_per_record(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        jsonl_path = tmp_path / "records.jsonl"
        lines = [line for line in jsonl_path.read_text().splitlines() if line.strip()]
        assert len(lines) == len(records)

    def test_jsonl_lines_are_valid_json(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        jsonl_path = tmp_path / "records.jsonl"
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                parsed = json.loads(line)
                assert isinstance(parsed, dict)

    def test_writes_summary_json(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary_path = tmp_path / "summary.json"
        assert summary_path.exists()

    def test_summary_is_valid_json(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary_path = tmp_path / "summary.json"
        parsed = json.loads(summary_path.read_text())
        assert isinstance(parsed, dict)

    def test_summary_has_schema_version(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["schema_version"] == SCHEMA_VERSION

    def test_summary_has_oracle_policy_hash_when_configs_provided(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert isinstance(summary["oracle_policy_hash"], str)
        assert len(summary["oracle_policy_hash"]) == 12

    def test_summary_has_git_sha(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        # git_sha is str (in a git repo) or None (not in a git repo)
        assert summary["git_sha"] is None or isinstance(summary["git_sha"], str)

    def test_summary_has_split_ratio_matching_records(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["split_ratio"] == records[0].split_ratio

    def test_summary_has_mean_selection_gap_none_when_all_none(self, tmp_path: Path) -> None:
        records = _make_minimal_records()  # selection_gap defaults to None
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["mean_selection_gap"] is None

    def test_summary_mean_selection_gap_computed_from_honest_estimate(self, tmp_path: Path) -> None:
        records = [
            _make_record(seed=1, analysis_mode="explore", selection_gap=0.99),  # excluded
            _make_record(seed=2, analysis_mode="honest_estimate", selection_gap=0.04),
            _make_record(seed=3, analysis_mode="honest_estimate", selection_gap=0.06),
        ]
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        # Mean of 0.04 and 0.06 = 0.05; explore record excluded
        assert abs(summary["mean_selection_gap"] - 0.05) < 1e-10

    def test_summary_has_per_scenario_metrics_with_all_nine_keys(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        metrics = summary["scenarios"]["near_null"]["metrics"]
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
        assert set(metrics.keys()) == expected_keys

    def test_summary_has_confusion_table_with_3x3_structure(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        table = summary["scenarios"]["near_null"]["confusion_table"]
        decisions = {"ship", "continue", "stop"}
        assert set(table.keys()) == decisions
        for pipeline_decision, inner in table.items():
            assert set(inner.keys()) == decisions, (
                f"Row '{pipeline_decision}' missing columns: {set(inner.keys())} != {decisions}"
            )

    def test_confusion_table_cells_have_count_and_regret_cpm(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        table = summary["scenarios"]["near_null"]["confusion_table"]
        for row in table.values():
            for cell in row.values():
                assert "count" in cell
                assert "regret_cpm" in cell
                assert isinstance(cell["count"], int)
                assert isinstance(cell["regret_cpm"], float)

    def test_confusion_table_counts_sum_to_honest_estimate_records(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        # 2 honest_estimate records for near_null
        honest_count = sum(
            1 for r in records
            if r.scenario_id == "near_null" and r.analysis_mode == "honest_estimate"
        )
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        table = summary["scenarios"]["near_null"]["confusion_table"]
        total_count = sum(
            cell["count"]
            for row in table.values()
            for cell in row.values()
        )
        assert total_count == honest_count

    def test_confusion_table_cell_regret_cpm_is_mean_not_sum(self, tmp_path: Path) -> None:
        # Two records in the same (pipeline=continue, oracle=continue) cell with different regret_cpm.
        # Use non-zero values so mean != sum (mean=3.0 vs sum=6.0).
        records = [
            _make_record(
                seed=1, analysis_mode="honest_estimate",
                decision="continue", decision_correct=True,
                effect=0.001,  # oracle: continue (below ship_threshold=0.005)
                regret=0.002, regret_cpm=2.0,
            ),
            _make_record(
                seed=2, analysis_mode="honest_estimate",
                decision="continue", decision_correct=True,
                effect=0.001,
                regret=0.004, regret_cpm=4.0,
            ),
        ]
        write_scorecard(records, tmp_path, _make_oracle_configs())
        summary = json.loads((tmp_path / "summary.json").read_text())
        cell = summary["scenarios"]["near_null"]["confusion_table"]["continue"]["continue"]
        assert cell["count"] == 2
        # Mean of 2.0 and 4.0 is 3.0; sum would be 6.0
        assert abs(cell["regret_cpm"] - 3.0) < 1e-10

    def test_prints_human_readable_summary(self, tmp_path: Path, capsys) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, _make_oracle_configs())
        captured = capsys.readouterr()
        # Should print scenario names and some metrics
        assert "near_null" in captured.out

    def test_returns_path_to_summary_json(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        result = write_scorecard(records, tmp_path, _make_oracle_configs())
        assert isinstance(result, Path)
        assert result.name == "summary.json"
        assert result.exists()

    def test_oracle_policy_hash_none_when_no_oracle_configs(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, oracle_configs=None)
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["oracle_policy_hash"] is None

    def test_oracle_policy_hash_none_when_empty_oracle_configs(self, tmp_path: Path) -> None:
        records = _make_minimal_records()
        write_scorecard(records, tmp_path, oracle_configs={})
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["oracle_policy_hash"] is None
