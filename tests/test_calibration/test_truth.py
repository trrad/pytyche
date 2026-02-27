"""
Tests for pytyche.calibration.truth — CalibrationTruth dataclass,
MetricFamily enum, and extract_calibration_truth().

TDD: Tests were written before production code. These tests drive the
implementation of pytyche/src/pytyche/calibration/truth.py.
"""

from __future__ import annotations

import dataclasses

import pytest

from pytyche.calibration.truth import (
    CalibrationTruth,
    MetricFamily,
    extract_calibration_truth,
)
from pytyche.contracts import ExperimentData


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_experiment_data(
    ground_truth: dict | None = None,
    metric: str = "conversion_rate",
) -> ExperimentData:
    """Minimal ExperimentData with the given ground_truth dict."""
    return ExperimentData(
        experiment_id="exp-001",
        metric=metric,
        variants=[],
        ground_truth=ground_truth,
    )


def make_ground_truth(**kwargs) -> dict:
    """Minimal valid ground_truth dict with sensible defaults.

    Defaults are consistent: conversion_rate / binary / {"conv_effect": 0.05}.
    """
    defaults = {
        "effect": 0.05,
        "metric_id": "conversion_rate",
        "metric_family": "binary",
        "effect_components": {"conv_effect": 0.05},
    }
    defaults.update(kwargs)
    return defaults


# ---------------------------------------------------------------------------
# Task 1.1: CalibrationTruth — field storage and dataclass contract
# ---------------------------------------------------------------------------


class TestCalibrationTruthFields:
    def test_stores_effect(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        assert truth.effect == 0.05

    def test_stores_metric_id(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family="hurdle_real",
            effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
        )
        assert truth.metric_id == "revenue_per_visitor"

    def test_stores_metric_family(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="average_order_value",
            metric_family="real",
            effect_components={"aov_effect": 0.05},
        )
        assert truth.metric_family == "real"

    def test_stores_effect_components(self) -> None:
        components = {"conv_effect": 0.02, "aov_effect": 0.03}
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family="hurdle_real",
            effect_components=components,
        )
        assert truth.effect_components == components

    def test_is_dataclass(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        assert dataclasses.is_dataclass(truth)

    def test_is_frozen_assignment_raises(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            truth.effect = 0.10  # type: ignore[misc]

    def test_frozen_metric_id_assignment_raises(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            truth.metric_id = "revenue_per_visitor"  # type: ignore[misc]

    def test_effect_can_be_negative(self) -> None:
        truth = CalibrationTruth(
            effect=-0.02,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": -0.02},
        )
        assert truth.effect == -0.02

    def test_effect_components_correct_keys_for_conversion_rate(self) -> None:
        """CalibrationTruth stores the correct components for conversion_rate."""
        truth = CalibrationTruth(
            effect=0.0,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.0},
        )
        assert truth.effect_components == {"conv_effect": 0.0}


# ---------------------------------------------------------------------------
# Task 1.1: CalibrationTruth — serialization
# ---------------------------------------------------------------------------


class TestCalibrationTruthSerialization:
    def test_asdict_returns_dict(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        result = dataclasses.asdict(truth)
        assert isinstance(result, dict)

    def test_asdict_contains_effect(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        result = dataclasses.asdict(truth)
        assert result["effect"] == 0.05

    def test_asdict_contains_metric_id(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        result = dataclasses.asdict(truth)
        assert result["metric_id"] == "conversion_rate"

    def test_asdict_contains_metric_family(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        result = dataclasses.asdict(truth)
        assert result["metric_family"] == "binary"

    def test_asdict_contains_effect_components(self) -> None:
        components = {"conv_effect": 0.02, "aov_effect": 0.03}
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="revenue_per_visitor",
            metric_family="hurdle_real",
            effect_components=components,
        )
        result = dataclasses.asdict(truth)
        assert result["effect_components"] == components

    def test_asdict_contains_all_four_keys(self) -> None:
        truth = CalibrationTruth(
            effect=0.05,
            metric_id="conversion_rate",
            metric_family="binary",
            effect_components={"conv_effect": 0.05},
        )
        result = dataclasses.asdict(truth)
        assert set(result.keys()) == {"effect", "metric_id", "metric_family", "effect_components"}


# ---------------------------------------------------------------------------
# Task 1.1: MetricFamily enum
# ---------------------------------------------------------------------------


class TestMetricFamily:
    def test_binary_value_is_string_binary(self) -> None:
        assert MetricFamily.BINARY == "binary"

    def test_hurdle_real_value_is_string_hurdle_real(self) -> None:
        assert MetricFamily.HURDLE_REAL == "hurdle_real"

    def test_real_value_is_string_real(self) -> None:
        assert MetricFamily.REAL == "real"

    def test_binary_is_string_enum(self) -> None:
        assert isinstance(MetricFamily.BINARY, str)

    def test_hurdle_real_is_string_enum(self) -> None:
        assert isinstance(MetricFamily.HURDLE_REAL, str)

    def test_real_is_string_enum(self) -> None:
        assert isinstance(MetricFamily.REAL, str)

    def test_has_exactly_three_members(self) -> None:
        assert len(MetricFamily) == 3

    def test_can_look_up_by_value(self) -> None:
        assert MetricFamily("binary") is MetricFamily.BINARY
        assert MetricFamily("hurdle_real") is MetricFamily.HURDLE_REAL
        assert MetricFamily("real") is MetricFamily.REAL


# ---------------------------------------------------------------------------
# Task 1.2: extract_calibration_truth — valid extraction
# ---------------------------------------------------------------------------


class TestExtractCalibrationTruthValid:
    def test_returns_calibration_truth(self) -> None:
        data = make_experiment_data(make_ground_truth())
        result = extract_calibration_truth(data)
        assert isinstance(result, CalibrationTruth)

    def test_extracts_effect(self) -> None:
        data = make_experiment_data(make_ground_truth(effect=0.07))
        result = extract_calibration_truth(data)
        assert result.effect == 0.07

    def test_extracts_metric_id(self) -> None:
        data = make_experiment_data(
            make_ground_truth(
                metric_id="revenue_per_visitor",
                metric_family="hurdle_real",
                effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            ),
            metric="revenue_per_visitor",
        )
        result = extract_calibration_truth(data)
        assert result.metric_id == "revenue_per_visitor"

    def test_extracts_metric_family(self) -> None:
        data = make_experiment_data(
            make_ground_truth(
                metric_id="revenue_per_visitor",
                metric_family="hurdle_real",
                effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            ),
            metric="revenue_per_visitor",
        )
        result = extract_calibration_truth(data)
        assert result.metric_family == "hurdle_real"

    def test_extracts_effect_components(self) -> None:
        components = {"conv_effect": 0.02, "aov_effect": 0.03}
        data = make_experiment_data(
            make_ground_truth(
                metric_id="revenue_per_visitor",
                metric_family="hurdle_real",
                effect_components=components,
            ),
            metric="revenue_per_visitor",
        )
        result = extract_calibration_truth(data)
        assert result.effect_components == components

    def test_conversion_rate_single_component(self) -> None:
        """conversion_rate: effect_components = {"conv_effect": 0.02}."""
        data = make_experiment_data(
            make_ground_truth(
                effect=0.02,
                metric_id="conversion_rate",
                metric_family="binary",
                effect_components={"conv_effect": 0.02},
            )
        )
        result = extract_calibration_truth(data)
        assert result.metric_id == "conversion_rate"
        assert result.effect_components == {"conv_effect": 0.02}

    def test_revenue_per_visitor_two_components(self) -> None:
        """revenue_per_visitor: effect_components = {"conv_effect": 0.02, "aov_effect": 0.03}."""
        data = make_experiment_data(
            make_ground_truth(
                effect=0.05,
                metric_id="revenue_per_visitor",
                metric_family="hurdle_real",
                effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            ),
            metric="revenue_per_visitor",
        )
        result = extract_calibration_truth(data)
        assert result.metric_id == "revenue_per_visitor"
        assert result.effect_components["conv_effect"] == 0.02
        assert result.effect_components["aov_effect"] == 0.03

    def test_average_order_value_single_aov_component(self) -> None:
        """average_order_value: effect_components = {"aov_effect": 0.05}."""
        data = make_experiment_data(
            make_ground_truth(
                effect=0.05,
                metric_id="average_order_value",
                metric_family="real",
                effect_components={"aov_effect": 0.05},
            ),
            metric="average_order_value",
        )
        result = extract_calibration_truth(data)
        assert result.metric_id == "average_order_value"
        assert result.effect_components == {"aov_effect": 0.05}

    def test_negative_effect_is_extracted_correctly(self) -> None:
        data = make_experiment_data(
            make_ground_truth(effect=-0.03, effect_components={"conv_effect": -0.03})
        )
        result = extract_calibration_truth(data)
        assert result.effect == -0.03

    def test_zero_effect_is_extracted_correctly(self) -> None:
        data = make_experiment_data(
            make_ground_truth(effect=0.0, effect_components={"conv_effect": 0.0})
        )
        result = extract_calibration_truth(data)
        assert result.effect == 0.0

    def test_integer_effect_is_accepted(self) -> None:
        """Effect as int (numeric) should be accepted."""
        data = make_experiment_data(
            make_ground_truth(effect=1, effect_components={"conv_effect": 1})
        )
        result = extract_calibration_truth(data)
        assert result.effect == 1


# ---------------------------------------------------------------------------
# Task 1.3: extract_calibration_truth — fail-closed behavior
# ---------------------------------------------------------------------------


class TestExtractCalibrationTruthFailClosed:
    def test_raises_when_ground_truth_is_none(self) -> None:
        data = make_experiment_data(None)
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_error_message_mentions_ground_truth_when_none(self) -> None:
        data = make_experiment_data(None)
        with pytest.raises(ValueError, match="ground_truth"):
            extract_calibration_truth(data)

    def test_raises_when_effect_missing(self) -> None:
        gt = make_ground_truth()
        del gt["effect"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_error_message_mentions_effect_when_missing(self) -> None:
        gt = make_ground_truth()
        del gt["effect"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError, match="effect"):
            extract_calibration_truth(data)

    def test_raises_when_metric_id_missing(self) -> None:
        gt = make_ground_truth()
        del gt["metric_id"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_error_message_mentions_metric_id_when_missing(self) -> None:
        gt = make_ground_truth()
        del gt["metric_id"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError, match="metric_id"):
            extract_calibration_truth(data)

    def test_raises_when_metric_family_missing(self) -> None:
        gt = make_ground_truth()
        del gt["metric_family"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_error_message_mentions_metric_family_when_missing(self) -> None:
        gt = make_ground_truth()
        del gt["metric_family"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError, match="metric_family"):
            extract_calibration_truth(data)

    def test_raises_when_effect_components_missing(self) -> None:
        gt = make_ground_truth()
        del gt["effect_components"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_error_message_mentions_effect_components_when_missing(self) -> None:
        gt = make_ground_truth()
        del gt["effect_components"]
        data = make_experiment_data(gt)
        with pytest.raises(ValueError, match="effect_components"):
            extract_calibration_truth(data)

    def test_raises_when_effect_is_string(self) -> None:
        data = make_experiment_data(make_ground_truth(effect="big"))
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_raises_when_effect_is_none(self) -> None:
        data = make_experiment_data(make_ground_truth(effect=None))
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_raises_when_effect_is_list(self) -> None:
        data = make_experiment_data(make_ground_truth(effect=[0.05]))
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_raises_when_effect_components_is_not_dict(self) -> None:
        data = make_experiment_data(make_ground_truth(effect_components=[0.05]))
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_raises_when_effect_components_is_string(self) -> None:
        data = make_experiment_data(make_ground_truth(effect_components="conv_effect=0.05"))
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_raises_when_effect_components_contains_string_value(self) -> None:
        data = make_experiment_data(
            make_ground_truth(effect_components={"conv_effect": "large"})
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_raises_when_effect_components_contains_none_value(self) -> None:
        data = make_experiment_data(
            make_ground_truth(effect_components={"conv_effect": None})
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_error_message_identifies_bad_key_in_effect_components(self) -> None:
        data = make_experiment_data(
            make_ground_truth(effect_components={"conv_effect": "bad"})
        )
        with pytest.raises(ValueError, match="conv_effect"):
            extract_calibration_truth(data)

    def test_raises_when_effect_components_contains_list_value(self) -> None:
        data = make_experiment_data(
            make_ground_truth(effect_components={"conv_effect": [0.05]})
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_no_silent_defaulting_for_missing_effect(self) -> None:
        """Ensure no .get('effect', 0.0) style defaulting — missing key must raise."""
        gt = {"metric_id": "conversion_rate", "metric_family": "binary", "effect_components": {}}
        data = make_experiment_data(gt)
        with pytest.raises(ValueError):
            extract_calibration_truth(data)


# ---------------------------------------------------------------------------
# Task 1.4: extract_calibration_truth — component registry validation
# ---------------------------------------------------------------------------


class TestComponentValidation:
    def test_conversion_rate_correct_components_passes(self) -> None:
        """conversion_rate with {"conv_effect": 0.02} is the exact set — passes."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="conversion_rate",
                metric_family="binary",
                effect_components={"conv_effect": 0.02},
            )
        )
        result = extract_calibration_truth(data)
        assert result.metric_id == "conversion_rate"

    def test_conversion_rate_extra_key_raises(self) -> None:
        """conversion_rate with extra aov_effect key — raises ValueError."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="conversion_rate",
                metric_family="binary",
                effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            )
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_conversion_rate_empty_dict_raises(self) -> None:
        """conversion_rate with empty effect_components — raises ValueError (missing key)."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="conversion_rate",
                metric_family="binary",
                effect_components={},
            )
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_revenue_per_visitor_correct_components_passes(self) -> None:
        """revenue_per_visitor with {"conv_effect", "aov_effect"} — passes."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="revenue_per_visitor",
                metric_family="hurdle_real",
                effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            ),
            metric="revenue_per_visitor",
        )
        result = extract_calibration_truth(data)
        assert result.metric_id == "revenue_per_visitor"

    def test_revenue_per_visitor_missing_aov_effect_raises(self) -> None:
        """revenue_per_visitor with only conv_effect — raises ValueError (missing aov_effect)."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="revenue_per_visitor",
                metric_family="hurdle_real",
                effect_components={"conv_effect": 0.02},
            ),
            metric="revenue_per_visitor",
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_average_order_value_correct_components_passes(self) -> None:
        """average_order_value with {"aov_effect": 0.05} — passes."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="average_order_value",
                metric_family="real",
                effect_components={"aov_effect": 0.05},
            ),
            metric="average_order_value",
        )
        result = extract_calibration_truth(data)
        assert result.metric_id == "average_order_value"

    def test_average_order_value_wrong_key_raises(self) -> None:
        """average_order_value with conv_effect instead of aov_effect — raises ValueError."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="average_order_value",
                metric_family="real",
                effect_components={"conv_effect": 0.05},
            ),
            metric="average_order_value",
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_unknown_metric_id_raises(self) -> None:
        """Unknown metric_id — raises ValueError."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="unknown_metric",
                metric_family="binary",
                effect_components={"conv_effect": 0.05},
            )
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_error_message_contains_expected_and_actual_keys(self) -> None:
        """Error message for key mismatch includes both expected and actual key sets."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="conversion_rate",
                metric_family="binary",
                effect_components={"conv_effect": 0.02, "aov_effect": 0.03},
            )
        )
        with pytest.raises(ValueError, match="aov_effect"):
            extract_calibration_truth(data)


# ---------------------------------------------------------------------------
# Task 2.3: extract_calibration_truth — metric_family cross-check
# ---------------------------------------------------------------------------


class TestMetricFamilyCrossCheck:
    def test_valid_consistent_payload_passes(self) -> None:
        """Consistent metric_id + metric_family + components — passes."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="conversion_rate",
                metric_family="binary",
                effect_components={"conv_effect": 0.05},
            )
        )
        result = extract_calibration_truth(data)
        assert result.metric_family == "binary"

    def test_metric_family_mismatch_raises(self) -> None:
        """conversion_rate with metric_family="hurdle_real" — raises ValueError (mismatch)."""
        data = make_experiment_data(
            make_ground_truth(
                metric_id="conversion_rate",
                metric_family="hurdle_real",
                effect_components={"conv_effect": 0.05},
            )
        )
        with pytest.raises(ValueError):
            extract_calibration_truth(data)

    def test_metric_id_vs_data_metric_mismatch_raises(self) -> None:
        """ground_truth metric_id must match ExperimentData.metric."""
        data = ExperimentData(
            experiment_id="exp-001",
            metric="revenue_per_visitor",
            variants=[],
            ground_truth=make_ground_truth(
                metric_id="conversion_rate",
                metric_family="binary",
                effect_components={"conv_effect": 0.05},
            ),
        )
        with pytest.raises(ValueError, match="does not match"):
            extract_calibration_truth(data)
