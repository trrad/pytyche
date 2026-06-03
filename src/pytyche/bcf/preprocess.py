"""Covariate preprocessing for GPU BCF.

Extracted from ``pytyche.v2.gpu_bcf`` to break the circular-import dance:
the continuous and binary BCF modules need these utilities, but they used
to live in the orchestrator module that imports them — forcing
function-level lazy imports inside ``fit_continuous_bcf`` /
``fit_binary_bcf``. Hosting them here lets siblings under
``pytyche.bcf.*`` import at module top.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from bartz import prepcovars


def _preprocess_covariates(
    X: np.ndarray, num_cuts: int = 100
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Quantilize and bin covariates for bartz.

    Returns (X_binned, max_split, splits) with X_binned shape (p, n).
    The splits array is needed for CPU GFR → GPU threshold mapping.
    """
    X_t = jnp.asarray(X.T, dtype=jnp.float32)  # bartz wants (p, n)
    binner = prepcovars.UniqueQuantileBinner(X_t, max_bins=num_cuts, max_subsample=None)
    X_binned = binner.bin(X_t)
    return X_binned, binner.max_split, binner._splits


def _compute_basis(Z: np.ndarray) -> np.ndarray:
    """Adaptive coding basis: b0=-0.5 (control), b1=+0.5 (treated)."""
    b0, b1 = -0.5, 0.5
    return np.where(Z > 0.5, b1, b0).astype(np.float32)
