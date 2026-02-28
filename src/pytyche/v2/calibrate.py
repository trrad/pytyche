"""v2 calibration evaluator — stub.

OracleConfig and oracle evaluation functions.  Logic not yet implemented.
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


def _oracle_decision(effect: float, config: OracleConfig) -> Decision:
    """Return the oracle decision for a given effect and config."""
    raise NotImplementedError


def _decision_correct(oracle: Decision, actual: Decision) -> bool:
    """Return whether the actual decision is correct given the oracle decision.

    Args:
        oracle: What the oracle says should happen (ground-truth decision).
        actual: What the monitoring system actually decided.
    """
    raise NotImplementedError
