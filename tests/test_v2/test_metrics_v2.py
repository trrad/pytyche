"""Tests for v2 metric registry.

Pure unit logic — no MCMC, no ML.
"""

from __future__ import annotations

import pytest

from pytyche.v2.contracts import MetricFamily
from pytyche.v2.metrics import MetricConfig, get_metric_config


class TestGetMetricConfig:
    def test_conversion_rate(self) -> None:
        cfg = get_metric_config("conversion_rate")
        assert cfg.metric_id == "conversion_rate"
        assert cfg.metric_family is MetricFamily.BINARY
        assert cfg.model_id == "binary"
        assert cfg.posterior_prefix == "p"
        assert cfg.lift_unit == "pct"
        assert cfg.component_prefixes == ()

    def test_revenue_per_visitor(self) -> None:
        cfg = get_metric_config("revenue_per_visitor")
        assert cfg.metric_id == "revenue_per_visitor"
        assert cfg.metric_family is MetricFamily.HURDLE_REAL
        assert cfg.model_id == "hurdle_lognormal"
        assert cfg.posterior_prefix == "rpv"
        assert cfg.lift_unit == "dollar"
        assert cfg.component_prefixes == ("frequency", "severity")

    def test_unknown_metric_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown metric 'bogus'"):
            get_metric_config("bogus")

    def test_metric_family_is_enum(self) -> None:
        cfg = get_metric_config("conversion_rate")
        assert isinstance(cfg.metric_family, MetricFamily)

    def test_frozen(self) -> None:
        cfg = get_metric_config("conversion_rate")
        with pytest.raises(AttributeError):
            cfg.metric_id = "something_else"  # type: ignore[misc]
