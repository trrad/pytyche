"""
Model router — deterministic mapping from metric name to model identifier.

select_model(metric) -> str

Delegates to the MetricSpec registry. See ``models.metrics`` for the
full metric specification.

Supported metrics:
    conversion_rate       -> 'binary'
    revenue_per_visitor   -> 'hurdle_lognormal'
    average_order_value   -> 'lognormal_only'

Raises ValueError for any unrecognised metric.
"""

from __future__ import annotations

from pytyche.models.metrics import get_metric_spec


def select_model(metric: str) -> str:
    """Return the model identifier for *metric*.

    Args:
        metric: Metric name string.

    Returns:
        One of ``'binary'``, ``'hurdle_lognormal'``, or ``'lognormal_only'``.

    Raises:
        ValueError: If *metric* is not a recognised metric name.
    """
    return get_metric_spec(metric).model_id
