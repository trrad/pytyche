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


# ---------------------------------------------------------------------------
# GPU collection skip hook — tests carrying `@pytest.mark.gpu` are skipped at
# collection time when JAX has no CUDA-capable backend (e.g., distrobox host,
# CI without a GPU). On GPU-equipped hosts the marker is a no-op and the tests
# run normally. JAX is imported lazily so the fast tier — which does not
# collect any `gpu` tests — pays no JAX import cost.
# ---------------------------------------------------------------------------

_GPU_AVAILABLE: bool | None = None


def _gpu_backend_available() -> bool:
    """Detect a CUDA-capable JAX backend, cached at module level."""
    global _GPU_AVAILABLE
    if _GPU_AVAILABLE is not None:
        return _GPU_AVAILABLE
    try:
        import jax

        _GPU_AVAILABLE = bool(jax.devices("gpu"))
    except Exception:
        _GPU_AVAILABLE = False
    return _GPU_AVAILABLE


def pytest_collection_modifyitems(items):
    # Marker-taxonomy enforcement: pyproject defines `integration` as a subset
    # of `statistical`, but a bare @pytest.mark.integration would slip MCMC
    # work past the fast tier's `-m "not statistical"` filter. Make the
    # implication mechanical.
    for item in items:
        if "integration" in item.keywords and "statistical" not in item.keywords:
            item.add_marker(pytest.mark.statistical)

    if _gpu_backend_available():
        return

    skip_marker = pytest.mark.skip(
        reason="skipped: no CUDA-capable JAX backend available"
    )
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_marker)
