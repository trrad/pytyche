"""
Plain English messaging functions for pytyche analysis output.

All functions are pure — no side effects, no I/O.

Functions:
    describe_confidence(probability) -> str
    format_ci(low, high, fmt='.2f') -> str
    describe_lift(lift_mean, lift_ci_low, lift_ci_high, fmt_pct=True) -> str
    describe_expected_loss(loss) -> str
    describe_recommendation(rec) -> str
"""

from __future__ import annotations

from pytyche.contracts import MonitoringRecommendation


def describe_confidence(probability: float) -> str:
    """Translate a probability into a plain English confidence phrase.

    Args:
        probability: A value in [0, 1].

    Returns:
        One of: ``"very confident"``, ``"confident"``, ``"fairly confident"``,
        ``"somewhat confident"``, ``"uncertain"``.
    """
    if probability > 0.95:
        return "very confident"
    if probability > 0.90:
        return "confident"
    if probability > 0.80:
        return "fairly confident"
    if probability > 0.70:
        return "somewhat confident"
    return "uncertain"


def format_ci(low: float, high: float, fmt: str = ".2f") -> str:
    """Format a credible interval as a bracketed string.

    Args:
        low: Lower bound.
        high: Upper bound.
        fmt: Python format spec for each number (default ``'.2f'``).

    Returns:
        A string of the form ``"[low, high]"``, e.g. ``"[0.12, 0.45]"``.
    """
    return f"[{low:{fmt}}, {high:{fmt}}]"


def _fmt_pct_value(v: float) -> str:
    """Format a fractional lift as a signed percentage string, e.g. '+5.2%' or '-3.0%'."""
    pct = v * 100.0
    sign = "+" if pct >= 0.0 else "-"
    return f"{sign}{abs(pct):.1f}%"


def _fmt_dollar_value(v: float) -> str:
    """Format an absolute lift as a signed dollar string, e.g. '+$0.12' or '-$0.08'."""
    sign = "+" if v >= 0.0 else "-"
    return f"{sign}${abs(v):.2f}"


def describe_lift(
    lift_mean: float,
    lift_ci_low: float,
    lift_ci_high: float,
    fmt_pct: bool = True,
) -> str:
    """Format a lift estimate with credible interval in plain English.

    Args:
        lift_mean: Central estimate of the lift.
        lift_ci_low: Lower bound of the credible interval.
        lift_ci_high: Upper bound of the credible interval.
        fmt_pct: If ``True``, format as percentage (``"+5.2% [...]"``).
            If ``False``, format as dollar amount (``"+$0.12 [...]"``).

    Returns:
        A formatted lift string, e.g. ``"+5.2% [+2.1%, +8.3%]"``
        or ``"+$0.12 [+$0.05, +$0.19]"``.
    """
    fmt_val = _fmt_pct_value if fmt_pct else _fmt_dollar_value
    mean_str = fmt_val(lift_mean)
    low_str = fmt_val(lift_ci_low)
    high_str = fmt_val(lift_ci_high)
    return f"{mean_str} [{low_str}, {high_str}]"


def describe_expected_loss(loss: float) -> str:
    """Format an expected loss as a dollar-per-visitor string.

    Args:
        loss: Expected loss value.

    Returns:
        A string of the form ``"$0.12/visitor"``.
    """
    return f"${loss:.2f}/visitor"


def describe_recommendation(rec: MonitoringRecommendation) -> str:
    """Produce a plain English summary of a monitoring recommendation.

    Args:
        rec: A :class:`~pytyche.contracts.MonitoringRecommendation`.

    Returns:
        A human-readable sentence describing the recommendation and its evidence.
    """
    confidence = describe_confidence(rec.probability_positive)
    pct_positive = rec.probability_positive * 100.0
    pct_meaningful = rec.probability_meaningful * 100.0

    if rec.recommendation == "ship":
        return (
            f"Ship the treatment. We are {confidence} ({pct_positive:.0f}%) that it outperforms "
            f"control, with {pct_meaningful:.0f}% of posterior samples showing a meaningful effect. "
            f"Expected loss of keeping control: {describe_expected_loss(rec.expected_loss_control)}."
        )

    if rec.recommendation == "stop":
        return (
            f"Stop the experiment (futility). Only {pct_meaningful:.0f}% of posterior samples show a "
            f"meaningful effect — it is unlikely this experiment will reach a conclusive result."
        )

    # continue
    return (
        f"Continue collecting data. We are {confidence} ({pct_positive:.0f}%) that the treatment "
        f"is better, but {pct_meaningful:.0f}% of samples show a meaningful effect — more data needed."
    )
