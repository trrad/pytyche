"""
Shared pytest fixtures and tolerance constants for pytyche tests.

Tolerance hierarchy (ported from TypeScript Tyche):

    EXACT       = 1e-10   Mathematical identities
    TIGHT       = 1e-6    Numerical computations
    NUMERICAL   = 1e-4    Floating point operations
    STATISTICAL = 0.01    Statistical estimates (posterior means with large n)
    RECOVERY    = 0.1     Parameter recovery (posterior covers true value)
    BUSINESS    = 0.2     High-level metrics (expected loss ordering)
"""

from __future__ import annotations

import pytest

# ---------------------------------------------------------------------------
# Tolerance constants
# ---------------------------------------------------------------------------

EXACT: float = 1e-10
TIGHT: float = 1e-6
NUMERICAL: float = 1e-4
STATISTICAL: float = 0.01
RECOVERY: float = 0.1
BUSINESS: float = 0.2


# ---------------------------------------------------------------------------
# Tolerance fixtures — expose constants as pytest fixtures so tests can
# declare them as parameters and use them without importing this module.
# ---------------------------------------------------------------------------


@pytest.fixture
def exact_tol() -> float:
    return EXACT


@pytest.fixture
def tight_tol() -> float:
    return TIGHT


@pytest.fixture
def numerical_tol() -> float:
    return NUMERICAL


@pytest.fixture
def statistical_tol() -> float:
    return STATISTICAL


@pytest.fixture
def recovery_tol() -> float:
    return RECOVERY


@pytest.fixture
def business_tol() -> float:
    return BUSINESS
