"""v2 calibration evaluator.

OracleConfig, oracle decision logic, and the ``calibrate_v2`` function
that bridges analysis output to calibration records.
"""

from __future__ import annotations

import dataclasses

from pytyche.v2.contracts import Decision


@dataclasses.dataclass(frozen=True)
class OracleConfig:
    """Oracle decision thresholds for calibration evaluation.

    Fields:
        ship_threshold: effect > ship_threshold → SHIP.
        null_epsilon: effect < -null_epsilon → STOP.

    Both must be non-negative.  No ordering constraint between them.
    """

    ship_threshold: float
    null_epsilon: float

    def __post_init__(self) -> None:
        if self.ship_threshold < 0:
            raise ValueError(
                f"OracleConfig: ship_threshold must be non-negative, got {self.ship_threshold}"
            )
        if self.null_epsilon < 0:
            raise ValueError(
                f"OracleConfig: null_epsilon must be non-negative, got {self.null_epsilon}"
            )


def _oracle_decision(effect: float, config: OracleConfig) -> Decision:
    """Return the oracle decision for a given effect and config."""
    if effect > config.ship_threshold:
        return Decision.SHIP
    if effect < -config.null_epsilon:
        return Decision.STOP
    return Decision.CONTINUE


def _decision_correct(oracle: Decision, actual: Decision) -> bool:
    """Return whether the actual decision is correct given the oracle decision.

    Ship-is-irreversible semantics:
    - oracle SHIP → only SHIP is correct
    - oracle STOP or CONTINUE → any non-SHIP decision is correct

    Args:
        oracle: What the oracle says should happen (ground-truth decision).
        actual: What the monitoring system actually decided.
    """
    if oracle == Decision.SHIP:
        return actual == Decision.SHIP
    return actual != Decision.SHIP


def _regret(effect: float, oracle: Decision, actual: Decision) -> float:
    """Return regret for a decision given the true effect and oracle decision.

    Regret is always non-negative and in metric-native units.

    - Correct decision → 0.0
    - False ship (shipped when shouldn't) → max(-effect, 0.0)
    - Missed win (didn't ship when should) → max(effect, 0.0)

    Args:
        effect: True treatment effect in metric-native units.
        oracle: What the oracle says should have happened.
        actual: The decision that was actually made.
    """
    if _decision_correct(oracle, actual):
        return 0.0
    if actual == Decision.SHIP:
        # False ship: shipped when shouldn't have
        return max(-effect, 0.0)
    # Missed win: only reachable when oracle == SHIP and actual != SHIP.
    assert oracle == Decision.SHIP, (
        f"_regret invariant violated: incorrect non-SHIP decision "
        f"with oracle={oracle!r}, actual={actual!r}"
    )
    return max(effect, 0.0)
