"""
MetricSpec registry — single source of truth for metric behavior routing.

Every metric-specific decision (model selection, HTE outcome column,
posterior variable prefix, decomposition prefixes, HTE support) is
encoded in a frozen MetricSpec dataclass and looked up from a single
registry.

get_metric_spec(metric) -> MetricSpec
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class MetricSpec:
    """Immutable specification for a single analysis metric.

    Fields:
        metric_id: Canonical metric name (e.g. "conversion_rate").
        model_id: PyMC model identifier ("binary", "hurdle_lognormal", "lognormal_only").
        metric_family: Abstract family taxonomy — one of "binary", "hurdle_real", or "real".
        hte_outcome_column: Column in visitor DataFrame used as Y in CATE estimation.
        canonical_posterior_prefix: Prefix for per-variant posterior deterministics
            (e.g. "p" -> "p_control", "rpv" -> "rpv_treatment").
        component_prefixes: Additional prefixes for decomposition variables
            (e.g. ("psi",) for purchase probability in hurdle model).
        supports_hte: Whether this metric supports heterogeneous treatment effect
            estimation via CausalForestDML.
    """

    metric_id: str
    model_id: str
    metric_family: str
    hte_outcome_column: str
    canonical_posterior_prefix: str
    component_prefixes: tuple[str, ...]
    supports_hte: bool


_REGISTRY: dict[str, MetricSpec] = {
    "conversion_rate": MetricSpec(
        metric_id="conversion_rate",
        model_id="binary",
        metric_family="binary",
        hte_outcome_column="converted",
        canonical_posterior_prefix="p",
        component_prefixes=(),
        supports_hte=True,
    ),
    "revenue_per_visitor": MetricSpec(
        metric_id="revenue_per_visitor",
        model_id="hurdle_lognormal",
        metric_family="hurdle_real",
        hte_outcome_column="revenue",
        canonical_posterior_prefix="rpv",
        component_prefixes=("psi",),
        supports_hte=True,
    ),
    "average_order_value": MetricSpec(
        metric_id="average_order_value",
        model_id="lognormal_only",
        metric_family="real",
        hte_outcome_column="revenue",
        canonical_posterior_prefix="rpv",
        component_prefixes=(),
        supports_hte=False,
    ),
}


def get_metric_spec(metric: str) -> MetricSpec:
    """Return the MetricSpec for *metric*.

    Args:
        metric: Metric name string.

    Returns:
        The frozen MetricSpec for the given metric.

    Raises:
        ValueError: If *metric* is not a recognised metric name.
    """
    try:
        return _REGISTRY[metric]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown metric {metric!r}. Known metrics: {known}") from None
