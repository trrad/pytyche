"""
Model router — deterministic mapping from metric name to model identifier.

select_model(metric) -> str

Supported metrics:
    conversion_rate       -> 'binary'
    revenue_per_visitor   -> 'hurdle_lognormal'
    average_order_value   -> 'lognormal_only'

Raises ValueError for any unrecognised metric.
"""

from __future__ import annotations

_METRIC_TO_MODEL: dict[str, str] = {
    "conversion_rate": "binary",
    "revenue_per_visitor": "hurdle_lognormal",
    "average_order_value": "lognormal_only",
}


def select_model(metric: str) -> str:
    """Return the model identifier for *metric*.

    Args:
        metric: Metric name string.

    Returns:
        One of ``'binary'``, ``'hurdle_lognormal'``, or ``'lognormal_only'``.

    Raises:
        ValueError: If *metric* is not a recognised metric name.
    """
    try:
        return _METRIC_TO_MODEL[metric]
    except KeyError:
        known = ", ".join(sorted(_METRIC_TO_MODEL))
        raise ValueError(f"Unknown metric {metric!r}. Known metrics: {known}") from None
