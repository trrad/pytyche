"""
Tests for pytyche.iteration — iteration-to-iteration config building utilities.

TDD: Tests were written before production code.
"""

from __future__ import annotations

import pytest

from pytyche.iteration import match_segment_to_config_key


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_CONFIG_SEGMENTS = {
    "new_visitor": {"pct": 0.4, "treatment_effect": 0.05},
    "returning": {"pct": 0.6, "treatment_effect": -0.02},
}


# ---------------------------------------------------------------------------
# match_segment_to_config_key
# ---------------------------------------------------------------------------


class TestMatchSegmentToConfigKey:
    def test_string_rule_value_matching_config_key_returns_key(self) -> None:
        feature_rules = {"lifecycle_stage": "new_visitor"}
        result = match_segment_to_config_key(feature_rules, _CONFIG_SEGMENTS)
        assert result == "new_visitor"

    def test_missing_match_raises_value_error(self) -> None:
        feature_rules = {"lifecycle_stage": "unknown_segment"}
        with pytest.raises(ValueError):
            match_segment_to_config_key(feature_rules, _CONFIG_SEGMENTS)

    def test_numeric_rule_values_raise_value_error(self) -> None:
        feature_rules = {"sessions_count": {">": 10.0}}
        with pytest.raises(ValueError):
            match_segment_to_config_key(feature_rules, _CONFIG_SEGMENTS)
