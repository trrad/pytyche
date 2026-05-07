"""Shared pytest fixtures and collection hooks for the pytyche test suite.

GPU collection skip hook — tests carrying `@pytest.mark.gpu` are skipped at
collection time when no CUDA-capable JAX backend is present. Probe is cached
in a module-level singleton so it runs once per session.
"""

from __future__ import annotations

import pytest

_GPU_AVAILABLE: bool | None = None


def _gpu_backend_available() -> bool:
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
    if _gpu_backend_available():
        return
    skip_marker = pytest.mark.skip(reason="no CUDA-capable JAX backend available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_marker)
