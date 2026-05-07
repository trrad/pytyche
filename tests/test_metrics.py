"""
Tests for pytyche.models.metrics — MetricSpec registry.

Covers:
    - Lookup for all three registered metrics
    - Unknown metric raises ValueError
    - Frozen immutability
    - Canonical prefix contract (non-empty for all specs)
    - AOV canonical prefix is explicitly "rpv"
"""

from __future__ import annotations

import pytest

from pytyche.models.metrics import MetricSpec, get_metric_spec


class TestMetricSpecLookup:
    """Registry lookup returns correct MetricSpec for each known metric."""

    def test_conversion_rate(self) -> None:
        spec = get_metric_spec("conversion_rate")
        assert isinstance(spec, MetricSpec)
        assert spec.metric_id == "conversion_rate"
        assert spec.model_id == "binary"
        assert spec.hte_outcome_column == "converted"
        assert spec.canonical_posterior_prefix == "p"
        assert spec.supports_hte is True

    def test_revenue_per_visitor(self) -> None:
        spec = get_metric_spec("revenue_per_visitor")
        assert isinstance(spec, MetricSpec)
        assert spec.metric_id == "revenue_per_visitor"
        assert spec.model_id == "hurdle_lognormal"
        assert spec.hte_outcome_column == "revenue"
        assert spec.canonical_posterior_prefix == "rpv"
        assert spec.component_prefixes == ("psi",)
        assert spec.supports_hte is True

    def test_average_order_value(self) -> None:
        spec = get_metric_spec("average_order_value")
        assert isinstance(spec, MetricSpec)
        assert spec.metric_id == "average_order_value"
        assert spec.model_id == "lognormal_only"
        assert spec.hte_outcome_column == "revenue"
        assert spec.supports_hte is False

    def test_unknown_metric_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown metric"):
            get_metric_spec("nonexistent_metric")


class TestMetricSpecImmutability:
    """MetricSpec is frozen — assignment raises."""

    def test_cannot_mutate_field(self) -> None:
        spec = get_metric_spec("conversion_rate")
        with pytest.raises(AttributeError):
            spec.model_id = "something_else"  # type: ignore[misc]


class TestCanonicalPrefixContract:
    """Every registered spec has a non-empty canonical_posterior_prefix."""

    @pytest.mark.parametrize(
        "metric",
        ["conversion_rate", "revenue_per_visitor", "average_order_value"],
    )
    def test_prefix_is_nonempty(self, metric: str) -> None:
        spec = get_metric_spec(metric)
        assert spec.canonical_posterior_prefix, (
            f"{metric} has empty canonical_posterior_prefix"
        )


class TestAOVPrefix:
    """AOV canonical prefix is explicitly "rpv" — fit_revenue creates rpv_<variant>."""

    def test_aov_prefix_is_rpv(self) -> None:
        spec = get_metric_spec("average_order_value")
        assert spec.canonical_posterior_prefix == "rpv"


_VALID_METRIC_FAMILIES = {"binary", "hurdle_real", "real"}


class TestMetricFamilyTaxonomy:
    """MetricSpec exposes metric_family in the canonical three-value taxonomy."""

    def test_conversion_rate_family_is_binary(self) -> None:
        spec = get_metric_spec("conversion_rate")
        assert spec.metric_family == "binary"

    def test_revenue_per_visitor_family_is_hurdle_real(self) -> None:
        spec = get_metric_spec("revenue_per_visitor")
        assert spec.metric_family == "hurdle_real"

    def test_average_order_value_family_is_real(self) -> None:
        spec = get_metric_spec("average_order_value")
        assert spec.metric_family == "real"

    @pytest.mark.parametrize(
        "metric",
        ["conversion_rate", "revenue_per_visitor", "average_order_value"],
    )
    def test_all_registry_metrics_have_valid_family(self, metric: str) -> None:
        spec = get_metric_spec(metric)
        assert spec.metric_family in _VALID_METRIC_FAMILIES, (
            f"{metric} has metric_family {spec.metric_family!r},"
            f" expected one of {_VALID_METRIC_FAMILIES}"
        )
