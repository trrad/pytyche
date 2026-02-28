"""Tests for v2 calibration evaluator — OracleConfig, oracle decisions, decision correctness.

Pure unit tests: no MCMC, no statistical markers needed.
"""

from __future__ import annotations

import dataclasses

import pytest

from pytyche.v2.calibrate import OracleConfig, _decision_correct, _oracle_decision, _regret
from pytyche.v2.contracts import Decision


# ---------------------------------------------------------------------------
# Task 1.1: OracleConfig validation
# ---------------------------------------------------------------------------


class TestOracleConfigValidation:
    def test_valid_config_constructs(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)
        assert config.ship_threshold == 0.01
        assert config.null_epsilon == 0.005

    def test_zero_thresholds_valid(self) -> None:
        config = OracleConfig(ship_threshold=0.0, null_epsilon=0.0)
        assert config.ship_threshold == 0.0
        assert config.null_epsilon == 0.0

    def test_negative_ship_threshold_raises(self) -> None:
        with pytest.raises(ValueError):
            OracleConfig(ship_threshold=-0.01, null_epsilon=0.005)

    def test_negative_null_epsilon_raises(self) -> None:
        with pytest.raises(ValueError):
            OracleConfig(ship_threshold=0.01, null_epsilon=-0.005)

    def test_both_negative_raises(self) -> None:
        with pytest.raises(ValueError):
            OracleConfig(ship_threshold=-0.01, null_epsilon=-0.005)

    def test_frozen_immutability(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            config.ship_threshold = 0.99  # type: ignore[misc]

    def test_null_epsilon_greater_than_ship_threshold_is_valid(self) -> None:
        # Regression lock: no ordering constraint between the two fields.
        # Quick-to-flag-harm, moderate-bar-to-ship policy should construct fine.
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert config.ship_threshold == 0.01
        assert config.null_epsilon == 0.02


# ---------------------------------------------------------------------------
# Task 1.2: Oracle decision boundary tests
# ---------------------------------------------------------------------------


class TestOracleDecision:
    _CONFIG = OracleConfig(ship_threshold=0.01, null_epsilon=0.005)

    def test_effect_above_ship_threshold_returns_ship(self) -> None:
        assert _oracle_decision(0.02, self._CONFIG) == Decision.SHIP

    def test_effect_below_neg_null_epsilon_returns_stop(self) -> None:
        assert _oracle_decision(-0.01, self._CONFIG) == Decision.STOP

    def test_effect_between_thresholds_returns_continue(self) -> None:
        assert _oracle_decision(0.005, self._CONFIG) == Decision.CONTINUE

    def test_effect_exactly_at_ship_threshold_returns_continue(self) -> None:
        # Strict inequality: effect == ship_threshold → CONTINUE, not SHIP
        assert _oracle_decision(0.01, self._CONFIG) == Decision.CONTINUE

    def test_effect_exactly_at_neg_null_epsilon_returns_continue(self) -> None:
        # Strict inequality: effect == -null_epsilon → CONTINUE, not STOP
        assert _oracle_decision(-0.005, self._CONFIG) == Decision.CONTINUE

    def test_negative_effect_above_neg_null_epsilon_returns_continue(self) -> None:
        # Small negative effect, not harmful enough to STOP
        assert _oracle_decision(-0.001, self._CONFIG) == Decision.CONTINUE

    def test_zero_effect_returns_continue(self) -> None:
        assert _oracle_decision(0.0, self._CONFIG) == Decision.CONTINUE

    def test_null_epsilon_gt_ship_threshold_effect_between_returns_continue(
        self,
    ) -> None:
        # OracleConfig where null_epsilon > ship_threshold is valid (regression lock).
        # effect=-0.01 is between -null_epsilon (-0.02) and ship_threshold (0.01)
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert _oracle_decision(-0.01, config) == Decision.CONTINUE

    def test_null_epsilon_gt_ship_threshold_above_ship_returns_ship(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert _oracle_decision(0.015, config) == Decision.SHIP

    def test_null_epsilon_gt_ship_threshold_below_neg_returns_stop(self) -> None:
        config = OracleConfig(ship_threshold=0.01, null_epsilon=0.02)
        assert _oracle_decision(-0.03, config) == Decision.STOP


# ---------------------------------------------------------------------------
# Task 1.3: Decision correctness — all 9 combinations
# ---------------------------------------------------------------------------


class TestDecisionCorrectness:
    # Ship-is-irreversible semantics:
    #   oracle SHIP → only SHIP is correct
    #   oracle STOP or CONTINUE → any non-SHIP is correct

    def test_oracle_ship_actual_ship_is_correct(self) -> None:
        assert _decision_correct(Decision.SHIP, Decision.SHIP) is True

    def test_oracle_ship_actual_continue_is_incorrect(self) -> None:
        assert _decision_correct(Decision.SHIP, Decision.CONTINUE) is False

    def test_oracle_ship_actual_stop_is_incorrect(self) -> None:
        assert _decision_correct(Decision.SHIP, Decision.STOP) is False

    def test_oracle_stop_actual_stop_is_correct(self) -> None:
        assert _decision_correct(Decision.STOP, Decision.STOP) is True

    def test_oracle_stop_actual_continue_is_correct(self) -> None:
        # Conservative action when oracle says STOP — still non-SHIP, so correct
        assert _decision_correct(Decision.STOP, Decision.CONTINUE) is True

    def test_oracle_stop_actual_ship_is_incorrect(self) -> None:
        assert _decision_correct(Decision.STOP, Decision.SHIP) is False

    def test_oracle_continue_actual_continue_is_correct(self) -> None:
        assert _decision_correct(Decision.CONTINUE, Decision.CONTINUE) is True

    def test_oracle_continue_actual_stop_is_correct(self) -> None:
        # Conservative action when oracle says CONTINUE — still non-SHIP, so correct
        assert _decision_correct(Decision.CONTINUE, Decision.STOP) is True

    def test_oracle_continue_actual_ship_is_incorrect(self) -> None:
        assert _decision_correct(Decision.CONTINUE, Decision.SHIP) is False


# ---------------------------------------------------------------------------
# Task 1.4: Regret formula
# ---------------------------------------------------------------------------


class TestRegret:
    # Correct decision → 0.0
    def test_correct_decision_ship_returns_zero(self) -> None:
        # Oracle says SHIP, actual is SHIP → correct → 0.0
        assert _regret(0.05, Decision.SHIP, Decision.SHIP) == 0.0

    def test_correct_decision_stop_returns_zero(self) -> None:
        # Oracle says STOP, actual is STOP → correct → 0.0
        assert _regret(-0.03, Decision.STOP, Decision.STOP) == 0.0

    def test_correct_decision_continue_returns_zero(self) -> None:
        # Oracle says CONTINUE, actual is CONTINUE → correct → 0.0
        assert _regret(0.005, Decision.CONTINUE, Decision.CONTINUE) == 0.0

    # False ship (actual=SHIP, oracle!=SHIP) → max(-effect, 0.0)
    def test_false_ship_negative_effect_returns_harm_magnitude(self) -> None:
        # Shipped when oracle said stop — harmed users by -effect=0.03
        assert _regret(-0.03, Decision.STOP, Decision.SHIP) == 0.03

    def test_false_ship_zero_effect_returns_zero(self) -> None:
        # No harm if effect is exactly 0.0
        assert _regret(0.0, Decision.STOP, Decision.SHIP) == 0.0

    def test_false_ship_positive_effect_returns_zero(self) -> None:
        # Formula edge case: max(-0.05, 0.0) = 0.0. Oracle said CONTINUE,
        # actual shipped — no regret because the positive effect means no harm.
        assert _regret(0.05, Decision.CONTINUE, Decision.SHIP) == 0.0

    # Missed win (actual!=SHIP, oracle=SHIP) → max(effect, 0.0)
    def test_missed_win_positive_effect_returns_gain_magnitude(self) -> None:
        # Didn't ship when oracle said ship — missed gain of 0.05
        assert _regret(0.05, Decision.SHIP, Decision.CONTINUE) == 0.05

    def test_missed_win_stop_actual_returns_gain_magnitude(self) -> None:
        # Stopped when oracle said ship — missed gain of 0.05
        assert _regret(0.05, Decision.SHIP, Decision.STOP) == 0.05

    def test_missed_win_zero_effect_returns_zero(self) -> None:
        # No gain missed if effect is exactly 0.0
        assert _regret(0.0, Decision.SHIP, Decision.CONTINUE) == 0.0
