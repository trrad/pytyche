"""
Sequential monitoring — compound stopping rules for experiment decisions.

monitoring_recommendation(comparison, thresholds) -> MonitoringRecommendation

Stopping rules (priority order)
-------------------------------
Ship
    expected_loss_a < tolerance  (Stucchio's rule: risk of shipping is bounded)
    AND probability_positive > p_positive_threshold
    AND probability_better > p_better_threshold

Harm-stop
    probability_harmful > harm_threshold
    (treatment is meaningfully worse — stop to protect users)

Stop (futility)
    probability_better < futility_threshold
    (no detectable positive effect)

Continue
    None of the above conditions met.

Default thresholds
------------------
    expected_loss_tolerance = 0.01
    p_positive_threshold    = 0.95
    p_better_threshold      = 0.80
    futility_threshold      = 0.05
    harm_threshold          = 0.90

Note: the practical-effect boundary for probability_better and
probability_harmful is set at comparison time via compare_variants(
min_practical_effect=...), not here.  Monitoring thresholds control
*decision gates*, not *probability computations*.
"""

from __future__ import annotations

from pytyche.contracts import ComparisonResult, MonitoringRecommendation

_DEFAULT_THRESHOLDS: dict[str, float] = {
    "expected_loss_tolerance": 0.01,
    "p_positive_threshold": 0.95,
    "p_better_threshold": 0.80,
    "futility_threshold": 0.05,
    "harm_threshold": 0.90,
}


def monitoring_recommendation(
    comparison: ComparisonResult,
    thresholds: dict[str, float] | None = None,
) -> MonitoringRecommendation:
    """Evaluate compound stopping rules and return a monitoring decision.

    Priority order: ship → harm-stop → futility → continue.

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

    loss_a = comparison.expected_loss_a
    loss_b = comparison.expected_loss_b
    p_positive = comparison.probability_positive
    p_better = comparison.probability_better
    p_harmful = comparison.probability_harmful

    if (
        loss_a < t["expected_loss_tolerance"]
        and p_positive > t["p_positive_threshold"]
        and p_better > t["p_better_threshold"]
    ):
        rec = "ship"
    elif p_harmful > t["harm_threshold"]:
        rec = "stop"
    elif p_better < t["futility_threshold"]:
        rec = "stop"
    else:
        rec = "continue"

    return MonitoringRecommendation(
        recommendation=rec,
        expected_loss_control=loss_b,
        expected_loss_treatment=loss_a,
        probability_positive=p_positive,
        probability_better=p_better,
        probability_harmful=p_harmful,
        thresholds=t,
    )
