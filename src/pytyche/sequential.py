"""
Sequential monitoring — compound stopping rules for experiment decisions.

monitoring_recommendation(comparison, thresholds) -> MonitoringRecommendation

Stopping rules
--------------
Ship
    expected_loss_b > tolerance
    AND probability_positive > p_positive_threshold
    AND probability_meaningful > p_meaningful_threshold

Stop (futility)
    probability_meaningful < futility_threshold

Continue
    Neither condition met.

Default thresholds
------------------
    expected_loss_tolerance = 0.01
    p_positive_threshold    = 0.95
    p_meaningful_threshold  = 0.80
    futility_threshold      = 0.05
"""

from __future__ import annotations

from pytyche.contracts import ComparisonResult, MonitoringRecommendation

_DEFAULT_THRESHOLDS: dict[str, float] = {
    "expected_loss_tolerance": 0.01,
    "p_positive_threshold": 0.95,
    "p_meaningful_threshold": 0.80,
    "futility_threshold": 0.05,
}


def monitoring_recommendation(
    comparison: ComparisonResult,
    thresholds: dict[str, float] | None = None,
) -> MonitoringRecommendation:
    """Evaluate compound stopping rules and return a monitoring decision.

    Args:
        comparison: Populated :class:`~pytyche.contracts.ComparisonResult`.
        thresholds: Optional override for decision thresholds. Any keys not
            provided fall back to defaults.

    Returns:
        A :class:`~pytyche.contracts.MonitoringRecommendation` with
        ``recommendation`` set to ``"ship"``, ``"stop"``, or ``"continue"``.
    """
    t = dict(_DEFAULT_THRESHOLDS)
    if thresholds is not None:
        t.update(thresholds)

    loss_b = comparison.expected_loss_b
    p_positive = comparison.probability_positive
    p_meaningful = comparison.probability_meaningful

    if (
        loss_b > t["expected_loss_tolerance"]
        and p_positive > t["p_positive_threshold"]
        and p_meaningful > t["p_meaningful_threshold"]
    ):
        rec = "ship"
    elif p_meaningful < t["futility_threshold"]:
        rec = "stop"
    else:
        rec = "continue"

    return MonitoringRecommendation(
        recommendation=rec,
        expected_loss_control=loss_b,
        expected_loss_treatment=comparison.expected_loss_a,
        probability_positive=p_positive,
        probability_meaningful=p_meaningful,
        thresholds=t,
    )
