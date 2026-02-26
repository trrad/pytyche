"""
Tests for calibration scenario presets (Task 9.2).

Verifies that NEAR_NULL, SMALL_POSITIVE, CANNIBALIZATION, and REVERSAL
scenario configs exist, have required structure, and can generate experiment
data via the simulation core.
"""

from __future__ import annotations

import math

import pytest

from pytyche.calibration.scenarios import (
    CANNIBALIZATION,
    NEAR_NULL,
    REVERSAL,
    SMALL_POSITIVE,
    SMALL_POSITIVE_SEMANTIC,
)
from pytyche.simulation.core import (
    generate_custom_hte_experiment,
    generate_segment_experiment,
)

_ALL_PRESETS = [NEAR_NULL, SMALL_POSITIVE, CANNIBALIZATION, REVERSAL]
_REQUIRED_KEYS = {"id", "description", "metric", "segments", "feature_config", "base_conv", "conv_effect", "aov_effect", "oracle"}
_REQUIRED_ORACLE_KEYS = {"ship_threshold", "null_epsilon", "expected_decision"}


# ---------------------------------------------------------------------------
# Task 9.2.1: All four presets exist and are importable
# ---------------------------------------------------------------------------


class TestPresetsExist:
    """All four presets are importable and are dicts."""

    def test_near_null_is_dict(self) -> None:
        assert isinstance(NEAR_NULL, dict)

    def test_small_positive_is_dict(self) -> None:
        assert isinstance(SMALL_POSITIVE, dict)

    def test_cannibalization_is_dict(self) -> None:
        assert isinstance(CANNIBALIZATION, dict)

    def test_reversal_is_dict(self) -> None:
        assert isinstance(REVERSAL, dict)


# ---------------------------------------------------------------------------
# Task 9.2.2: Required keys present in each preset
# ---------------------------------------------------------------------------


class TestRequiredKeys:
    """Each preset has the required top-level and oracle keys."""

    @pytest.mark.parametrize("preset", _ALL_PRESETS, ids=["near_null", "small_positive", "cannibalization", "reversal"])
    def test_required_top_level_keys(self, preset: dict) -> None:
        missing = _REQUIRED_KEYS - preset.keys()
        assert not missing, f"Missing keys: {missing}"

    @pytest.mark.parametrize("preset", _ALL_PRESETS, ids=["near_null", "small_positive", "cannibalization", "reversal"])
    def test_required_oracle_keys(self, preset: dict) -> None:
        oracle = preset["oracle"]
        missing = _REQUIRED_ORACLE_KEYS - oracle.keys()
        assert not missing, f"Missing oracle keys: {missing}"


# ---------------------------------------------------------------------------
# Task 9.2.3: Cannibalization has revenue metric and AOV params
# ---------------------------------------------------------------------------


class TestCannibalizationRevenue:
    """Cannibalization preset uses revenue metric and includes AOV params."""

    def test_cannibalization_metric_is_revenue(self) -> None:
        assert CANNIBALIZATION["metric"] == "revenue_per_visitor"

    def test_cannibalization_has_base_aov_mu(self) -> None:
        assert CANNIBALIZATION["base_aov_mu"] is not None
        assert isinstance(CANNIBALIZATION["base_aov_mu"], float)

    def test_cannibalization_has_base_aov_sigma(self) -> None:
        assert CANNIBALIZATION["base_aov_sigma"] is not None
        assert isinstance(CANNIBALIZATION["base_aov_sigma"], float)


# ---------------------------------------------------------------------------
# Task 9.2.4: Oracle thresholds are positive floats
# ---------------------------------------------------------------------------


class TestOracleThresholds:
    """Oracle thresholds are positive floats in all presets."""

    @pytest.mark.parametrize("preset", _ALL_PRESETS, ids=["near_null", "small_positive", "cannibalization", "reversal"])
    def test_ship_threshold_is_positive_float(self, preset: dict) -> None:
        val = preset["oracle"]["ship_threshold"]
        assert isinstance(val, float)
        assert val > 0.0

    @pytest.mark.parametrize("preset", _ALL_PRESETS, ids=["near_null", "small_positive", "cannibalization", "reversal"])
    def test_null_epsilon_is_positive_float(self, preset: dict) -> None:
        val = preset["oracle"]["null_epsilon"]
        assert isinstance(val, float)
        assert val > 0.0


# ---------------------------------------------------------------------------
# Task 9.2.5: near_null expected_decision is "continue" or "stop" (NOT "ship")
# ---------------------------------------------------------------------------


class TestExpectedDecisions:
    """Expected decision values are correct per scenario."""

    def test_near_null_continues(self) -> None:
        assert NEAR_NULL["oracle"]["expected_decision"] == "continue"

    def test_small_positive_ships(self) -> None:
        assert SMALL_POSITIVE["oracle"]["expected_decision"] == "ship"

    def test_cannibalization_continues(self) -> None:
        assert CANNIBALIZATION["oracle"]["expected_decision"] == "continue"

    def test_reversal_stops(self) -> None:
        assert REVERSAL["oracle"]["expected_decision"] == "stop"


# ---------------------------------------------------------------------------
# Task 9.2.6: Preset IDs are correct
# ---------------------------------------------------------------------------


class TestPresetIds:
    """Each preset has the correct id string."""

    def test_near_null_id(self) -> None:
        assert NEAR_NULL["id"] == "near_null"

    def test_small_positive_id(self) -> None:
        assert SMALL_POSITIVE["id"] == "small_positive"

    def test_cannibalization_id(self) -> None:
        assert CANNIBALIZATION["id"] == "cannibalization"

    def test_reversal_id(self) -> None:
        assert REVERSAL["id"] == "reversal"


# ---------------------------------------------------------------------------
# Task 9.2.7: Smoke test — each preset can generate experiment data
# ---------------------------------------------------------------------------

_SMALL_N = 200  # minimal n for a quick smoke test


class TestPresetSmokeGeneration:
    """Each preset can be used to generate experiment data (quick smoke test)."""

    def test_near_null_generates_experiment(self) -> None:
        """NEAR_NULL config can produce experiment data via generate_custom_hte_experiment."""
        cfg = NEAR_NULL
        ce = cfg["conv_effect"]
        exp = generate_custom_hte_experiment(
            n_visitors=_SMALL_N,
            base_conv=cfg["base_conv"],
            feature_config=cfg["feature_config"],
            conv_effect_fn=lambda _f: ce,
            metric="conversion_rate",
            seed=42,
        )
        assert exp is not None
        assert len(exp.variants) == 2

    def test_small_positive_generates_experiment(self) -> None:
        """SMALL_POSITIVE config can produce experiment data via generate_custom_hte_experiment."""
        cfg = SMALL_POSITIVE
        ce = cfg["conv_effect"]
        exp = generate_custom_hte_experiment(
            n_visitors=_SMALL_N,
            base_conv=cfg["base_conv"],
            feature_config=cfg["feature_config"],
            conv_effect_fn=lambda _f: ce,
            metric="conversion_rate",
            seed=42,
        )
        assert exp is not None
        assert len(exp.variants) == 2

    def test_cannibalization_generates_experiment(self) -> None:
        """CANNIBALIZATION config can produce experiment data via generate_custom_hte_experiment."""
        cfg = CANNIBALIZATION
        ce = cfg["conv_effect"]
        ae = cfg["aov_effect"]
        exp = generate_custom_hte_experiment(
            n_visitors=_SMALL_N,
            base_conv=cfg["base_conv"],
            feature_config=cfg["feature_config"],
            conv_effect_fn=lambda _f: ce,
            aov_effect_fn=lambda _f: ae,
            base_aov_mu=cfg["base_aov_mu"],
            base_aov_sigma=cfg["base_aov_sigma"],
            metric="revenue_per_visitor",
            seed=42,
        )
        assert exp is not None
        assert len(exp.variants) == 2

    def test_reversal_generates_experiment(self) -> None:
        """REVERSAL config can produce experiment data via generate_segment_experiment."""
        cfg = REVERSAL
        exp = generate_segment_experiment(
            n_visitors=_SMALL_N,
            segments=cfg["segments"],
            metric="conversion_rate",
            seed=42,
        )
        assert exp is not None
        assert len(exp.variants) == 2

    def test_reversal_generates_truth_lift(self) -> None:
        """REVERSAL ground truth must contain truth_lift = sum(pct * effect)."""
        cfg = REVERSAL
        exp = generate_segment_experiment(
            n_visitors=_SMALL_N,
            segments=cfg["segments"],
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        assert "truth_lift" in gt
        # truth_lift = 0.3 * 0.03 + 0.7 * (-0.02) = 0.009 - 0.014 = -0.005
        expected = 0.3 * 0.03 + 0.7 * (-0.02)
        assert abs(gt["truth_lift"] - expected) < 1e-10


# ---------------------------------------------------------------------------
# Task 14.x: SMALL_POSITIVE_SEMANTIC preset
# ---------------------------------------------------------------------------


class TestSmallPositiveSemanticPreset:
    """SMALL_POSITIVE_SEMANTIC preset has correct structure and generates valid data."""

    def test_is_dict(self) -> None:
        assert isinstance(SMALL_POSITIVE_SEMANTIC, dict)

    def test_has_required_keys(self) -> None:
        missing = _REQUIRED_KEYS - SMALL_POSITIVE_SEMANTIC.keys()
        assert not missing, f"Missing keys: {missing}"

    def test_has_required_oracle_keys(self) -> None:
        oracle = SMALL_POSITIVE_SEMANTIC["oracle"]
        missing = _REQUIRED_ORACLE_KEYS - oracle.keys()
        assert not missing, f"Missing oracle keys: {missing}"

    def test_id(self) -> None:
        assert SMALL_POSITIVE_SEMANTIC["id"] == "small_positive_semantic"

    def test_expected_decision_is_ship(self) -> None:
        assert SMALL_POSITIVE_SEMANTIC["oracle"]["expected_decision"] == "ship"

    def test_conv_effect_is_dict(self) -> None:
        """conv_effect is dict-shaped (per-country), not scalar."""
        ce = SMALL_POSITIVE_SEMANTIC["conv_effect"]
        assert isinstance(ce, dict)
        assert "country" in ce

    def test_feature_config_has_labels(self) -> None:
        """feature_config must include labels for semantic rendering."""
        fc = SMALL_POSITIVE_SEMANTIC["feature_config"]
        assert "country" in fc
        assert "labels" in fc["country"]
        labels = fc["country"]["labels"]
        assert labels["CA"] == "Canadian visitors"
        assert labels["US"] == "U.S. visitors"

    def test_generates_experiment_via_runner_callable(self) -> None:
        """Dict-shaped conv_effect can be converted to callable and generate data."""
        cfg = SMALL_POSITIVE_SEMANTIC
        ce = cfg["conv_effect"]
        # Build callable the same way runner.py does
        conv_effect_fn = lambda f, _spec=ce: sum(
            _spec[fname][f[fname]] for fname in _spec
        )
        exp = generate_custom_hte_experiment(
            n_visitors=_SMALL_N,
            base_conv=cfg["base_conv"],
            feature_config=cfg["feature_config"],
            conv_effect_fn=conv_effect_fn,
            metric="conversion_rate",
            seed=42,
        )
        assert exp is not None
        assert len(exp.variants) == 2

    def test_truth_lift_matches_weighted_expectation(self) -> None:
        """truth_lift = 0.3 * 0.03 + 0.7 * 0.01 = 0.016."""
        cfg = SMALL_POSITIVE_SEMANTIC
        ce = cfg["conv_effect"]
        conv_effect_fn = lambda f, _spec=ce: sum(
            _spec[fname][f[fname]] for fname in _spec
        )
        exp = generate_custom_hte_experiment(
            n_visitors=_SMALL_N,
            base_conv=cfg["base_conv"],
            feature_config=cfg["feature_config"],
            conv_effect_fn=conv_effect_fn,
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        # 0.3 * 0.03 + 0.7 * 0.01 = 0.009 + 0.007 = 0.016
        expected = 0.3 * 0.03 + 0.7 * 0.01
        assert abs(gt["truth_lift"] - expected) < 1e-10

    def test_ground_truth_has_semantic_metadata(self) -> None:
        """Ground truth must include feature_value_labels and expected_effects_by_feature_value."""
        cfg = SMALL_POSITIVE_SEMANTIC
        ce = cfg["conv_effect"]
        conv_effect_fn = lambda f, _spec=ce: sum(
            _spec[fname][f[fname]] for fname in _spec
        )
        exp = generate_custom_hte_experiment(
            n_visitors=_SMALL_N,
            base_conv=cfg["base_conv"],
            feature_config=cfg["feature_config"],
            conv_effect_fn=conv_effect_fn,
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        assert gt["feature_value_labels"] is not None
        assert gt["feature_value_labels"]["country"]["CA"] == "Canadian visitors"
        assert gt["expected_effects_by_feature_value"] is not None
        assert abs(gt["expected_effects_by_feature_value"]["country"]["CA"]["conv_effect"] - 0.03) < 1e-10
        assert abs(gt["expected_effects_by_feature_value"]["country"]["US"]["conv_effect"] - 0.01) < 1e-10
