"""
Tests for pytyche.models.router — deterministic metric-to-model routing.

TDD: Tests written before production code.
"""

from __future__ import annotations

import pytest

from pytyche.models.router import select_model


class TestSelectModel:
    def test_conversion_rate_routes_to_binary(self) -> None:
        result = select_model("conversion_rate")
        assert result == "binary"

    def test_revenue_per_visitor_routes_to_hurdle_lognormal(self) -> None:
        result = select_model("revenue_per_visitor")
        assert result == "hurdle_lognormal"

    def test_average_order_value_routes_to_lognormal_only(self) -> None:
        result = select_model("average_order_value")
        assert result == "lognormal_only"

    def test_unknown_metric_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown metric"):
            select_model("unknown_metric")

    def test_routing_is_deterministic(self) -> None:
        """Same metric always returns same model identifier."""
        assert select_model("conversion_rate") == select_model("conversion_rate")
        assert select_model("revenue_per_visitor") == select_model("revenue_per_visitor")
        assert select_model("average_order_value") == select_model("average_order_value")

    def test_empty_string_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown metric"):
            select_model("")

    def test_case_sensitive(self) -> None:
        """Routing is case-sensitive — uppercase does not match."""
        with pytest.raises(ValueError, match="Unknown metric"):
            select_model("Conversion_Rate")
