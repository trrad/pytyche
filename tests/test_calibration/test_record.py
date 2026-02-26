"""
Tests for pytyche.calibration.record — CalibrationRecord dataclass and utilities.

TDD: Tests were written before production code.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from pytyche.calibration.record import (
    SCHEMA_VERSION,
    CalibrationRecord,
    compute_oracle_policy_hash,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_record(**kwargs) -> CalibrationRecord:
    """Minimal valid CalibrationRecord with sensible defaults."""
    defaults = dict(
        scenario_id="scenario-001",
        seed=42,
        analysis_mode="honest_estimate",
        split_seed=7,
        split_ratio=0.5,
        truth_lift=0.05,
        truth_metric="conversion_rate",
        truth_conv_effect=0.02,
        truth_aov_effect=0.03,
        est_lift_mean=0.048,
        ci_low=0.01,
        ci_high=0.09,
        p_positive=0.92,
        expected_loss=0.003,
        decision="ship",
        decision_correct=True,
        regret=0.0,
        regret_cpm=0.0,
        selection_gap=0.002,
        harmful_segment_detected=False,
        segment_deployable=True,
    )
    defaults.update(kwargs)
    return CalibrationRecord(**defaults)


# ---------------------------------------------------------------------------
# CalibrationRecord — field storage
# ---------------------------------------------------------------------------


class TestCalibrationRecordFields:
    def test_stores_scenario_id(self) -> None:
        rec = make_record(scenario_id="my-scenario")
        assert rec.scenario_id == "my-scenario"

    def test_stores_seed(self) -> None:
        rec = make_record(seed=99)
        assert rec.seed == 99

    def test_stores_analysis_mode_honest_estimate(self) -> None:
        rec = make_record(analysis_mode="honest_estimate")
        assert rec.analysis_mode == "honest_estimate"

    def test_stores_analysis_mode_explore(self) -> None:
        rec = make_record(analysis_mode="explore")
        assert rec.analysis_mode == "explore"

    def test_stores_split_seed(self) -> None:
        rec = make_record(split_seed=123)
        assert rec.split_seed == 123

    def test_stores_split_ratio(self) -> None:
        rec = make_record(split_ratio=0.8)
        assert rec.split_ratio == 0.8

    def test_stores_truth_lift(self) -> None:
        rec = make_record(truth_lift=0.10)
        assert rec.truth_lift == 0.10

    def test_stores_truth_metric(self) -> None:
        rec = make_record(truth_metric="revenue_per_visitor")
        assert rec.truth_metric == "revenue_per_visitor"

    def test_stores_truth_conv_effect(self) -> None:
        rec = make_record(truth_conv_effect=0.03)
        assert rec.truth_conv_effect == 0.03

    def test_stores_truth_aov_effect(self) -> None:
        rec = make_record(truth_aov_effect=0.07)
        assert rec.truth_aov_effect == 0.07

    def test_stores_est_lift_mean(self) -> None:
        rec = make_record(est_lift_mean=0.055)
        assert rec.est_lift_mean == 0.055

    def test_stores_ci_low(self) -> None:
        rec = make_record(ci_low=-0.01)
        assert rec.ci_low == -0.01

    def test_stores_ci_high(self) -> None:
        rec = make_record(ci_high=0.12)
        assert rec.ci_high == 0.12

    def test_stores_p_positive(self) -> None:
        rec = make_record(p_positive=0.87)
        assert rec.p_positive == 0.87

    def test_stores_expected_loss(self) -> None:
        rec = make_record(expected_loss=0.005)
        assert rec.expected_loss == 0.005

    def test_stores_decision_ship(self) -> None:
        rec = make_record(decision="ship")
        assert rec.decision == "ship"

    def test_stores_decision_continue(self) -> None:
        rec = make_record(decision="continue")
        assert rec.decision == "continue"

    def test_stores_decision_stop(self) -> None:
        rec = make_record(decision="stop")
        assert rec.decision == "stop"

    def test_stores_decision_correct_true(self) -> None:
        rec = make_record(decision_correct=True)
        assert rec.decision_correct is True

    def test_stores_decision_correct_false(self) -> None:
        rec = make_record(decision_correct=False)
        assert rec.decision_correct is False

    def test_stores_decision_correct_none(self) -> None:
        rec = make_record(decision_correct=None)
        assert rec.decision_correct is None

    def test_stores_regret(self) -> None:
        rec = make_record(regret=0.01)
        assert rec.regret == 0.01

    def test_stores_regret_none(self) -> None:
        rec = make_record(regret=None)
        assert rec.regret is None

    def test_stores_regret_cpm(self) -> None:
        rec = make_record(regret=0.01, regret_cpm=10.0)
        assert rec.regret_cpm == 10.0

    def test_stores_regret_cpm_none(self) -> None:
        rec = make_record(regret=None, regret_cpm=None)
        assert rec.regret_cpm is None

    def test_stores_selection_gap(self) -> None:
        rec = make_record(selection_gap=0.007)
        assert rec.selection_gap == 0.007

    def test_stores_selection_gap_none(self) -> None:
        rec = make_record(selection_gap=None)
        assert rec.selection_gap is None

    def test_stores_harmful_segment_detected_false(self) -> None:
        rec = make_record(harmful_segment_detected=False)
        assert rec.harmful_segment_detected is False

    def test_stores_harmful_segment_detected_true(self) -> None:
        rec = make_record(harmful_segment_detected=True)
        assert rec.harmful_segment_detected is True

    def test_stores_harmful_segment_detected_none(self) -> None:
        rec = make_record(harmful_segment_detected=None)
        assert rec.harmful_segment_detected is None

    def test_stores_segment_deployable_true(self) -> None:
        rec = make_record(segment_deployable=True)
        assert rec.segment_deployable is True

    def test_stores_segment_deployable_false(self) -> None:
        rec = make_record(segment_deployable=False)
        assert rec.segment_deployable is False

    def test_stores_segment_deployable_none(self) -> None:
        rec = make_record(segment_deployable=None)
        assert rec.segment_deployable is None

    def test_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(CalibrationRecord)


# ---------------------------------------------------------------------------
# CalibrationRecord.to_dict() — serialization
# ---------------------------------------------------------------------------


class TestCalibrationRecordToDict:
    def test_to_dict_returns_dict(self) -> None:
        rec = make_record()
        result = rec.to_dict()
        assert isinstance(result, dict)

    def test_to_dict_contains_scenario_id(self) -> None:
        rec = make_record(scenario_id="s-42")
        result = rec.to_dict()
        assert result["scenario_id"] == "s-42"

    def test_to_dict_contains_all_required_keys(self) -> None:
        rec = make_record()
        result = rec.to_dict()
        required_keys = {
            "scenario_id",
            "seed",
            "analysis_mode",
            "split_seed",
            "split_ratio",
            "truth_lift",
            "truth_metric",
            "truth_conv_effect",
            "truth_aov_effect",
            "est_lift_mean",
            "ci_low",
            "ci_high",
            "p_positive",
            "expected_loss",
            "decision",
            "decision_correct",
            "regret",
            "regret_cpm",
            "selection_gap",
            "harmful_segment_detected",
            "segment_deployable",
        }
        assert required_keys.issubset(result.keys())

    def test_to_dict_is_json_serializable(self) -> None:
        rec = make_record()
        result = rec.to_dict()
        # Should not raise
        serialized = json.dumps(result)
        assert isinstance(serialized, str)

    def test_to_dict_handles_none_fields(self) -> None:
        rec = make_record(
            decision_correct=None,
            regret=None,
            regret_cpm=None,
            selection_gap=None,
            harmful_segment_detected=None,
            segment_deployable=None,
        )
        result = rec.to_dict()
        serialized = json.dumps(result)
        assert isinstance(serialized, str)
        assert result["decision_correct"] is None
        assert result["regret"] is None
        assert result["regret_cpm"] is None
        assert result["selection_gap"] is None
        assert result["harmful_segment_detected"] is None
        assert result["segment_deployable"] is None

    def test_to_dict_preserves_numeric_types(self) -> None:
        rec = make_record(
            truth_lift=0.05,
            p_positive=0.92,
            regret_cpm=5.0,
        )
        result = rec.to_dict()
        assert isinstance(result["truth_lift"], float)
        assert isinstance(result["p_positive"], float)
        assert isinstance(result["regret_cpm"], float)

    def test_to_dict_preserves_bool_fields(self) -> None:
        rec = make_record(decision_correct=True, harmful_segment_detected=False)
        result = rec.to_dict()
        assert result["decision_correct"] is True
        assert result["harmful_segment_detected"] is False


# ---------------------------------------------------------------------------
# SCHEMA_VERSION constant
# ---------------------------------------------------------------------------


class TestSchemaVersion:
    def test_schema_version_is_integer(self) -> None:
        assert isinstance(SCHEMA_VERSION, int)

    def test_schema_version_is_positive(self) -> None:
        assert SCHEMA_VERSION >= 1


# ---------------------------------------------------------------------------
# compute_oracle_policy_hash
# ---------------------------------------------------------------------------


class TestComputeOraclePolicyHash:
    def test_returns_string(self) -> None:
        config = {"epsilon": 0.05, "ship_threshold": 0.95}
        result = compute_oracle_policy_hash(config)
        assert isinstance(result, str)

    def test_returns_12_character_string(self) -> None:
        config = {"epsilon": 0.05}
        result = compute_oracle_policy_hash(config)
        assert len(result) == 12

    def test_deterministic_for_same_config(self) -> None:
        config = {"epsilon": 0.05, "ship_threshold": 0.95}
        hash1 = compute_oracle_policy_hash(config)
        hash2 = compute_oracle_policy_hash(config)
        assert hash1 == hash2

    def test_different_configs_produce_different_hashes(self) -> None:
        config_a = {"epsilon": 0.05, "ship_threshold": 0.95}
        config_b = {"epsilon": 0.10, "ship_threshold": 0.95}
        assert compute_oracle_policy_hash(config_a) != compute_oracle_policy_hash(config_b)

    def test_key_order_does_not_affect_hash(self) -> None:
        config_a = {"epsilon": 0.05, "ship_threshold": 0.95}
        config_b = {"ship_threshold": 0.95, "epsilon": 0.05}
        assert compute_oracle_policy_hash(config_a) == compute_oracle_policy_hash(config_b)

    def test_accepts_empty_config(self) -> None:
        result = compute_oracle_policy_hash({})
        assert isinstance(result, str)
        assert len(result) == 12
