"""
Tests for conftest tolerance constants.

TDD: Tests were written before production code.
Verifies the tolerance hierarchy values match the spec.
"""

import pytest


class TestToleranceConstants:
    def test_exact_value(self, exact_tol: float) -> None:
        assert exact_tol == 1e-10

    def test_tight_value(self, tight_tol: float) -> None:
        assert tight_tol == 1e-6

    def test_numerical_value(self, numerical_tol: float) -> None:
        assert numerical_tol == 1e-4

    def test_statistical_value(self, statistical_tol: float) -> None:
        assert statistical_tol == 0.01

    def test_recovery_value(self, recovery_tol: float) -> None:
        assert recovery_tol == 0.1

    def test_business_value(self, business_tol: float) -> None:
        assert business_tol == 0.2

    def test_hierarchy_ordering(
        self,
        exact_tol: float,
        tight_tol: float,
        numerical_tol: float,
        statistical_tol: float,
        recovery_tol: float,
        business_tol: float,
    ) -> None:
        """Tolerances must be strictly ordered from tightest to loosest."""
        assert exact_tol < tight_tol < numerical_tol < statistical_tol < recovery_tol < business_tol
