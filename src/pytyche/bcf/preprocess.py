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
    """Compute the treatment-arm basis encoding for BCF.

    Dispatches on K = int(Z.max()) + 1 (the number of arms including control):

    - **K == 2** (binary arm): returns a ``(n,)`` float32 array using adaptive
      coding — ``+0.5`` where ``Z > 0.5`` (treated), ``-0.5`` otherwise (control).
    - **K >= 3** (multi-arm): returns a ``(n, K-1)`` float32 matrix using
      treatment-vs-control reference coding.  Column ``j`` encodes arm ``j+1``
      against control: ``+0.5`` if ``Z == j+1``, ``-0.5`` if ``Z == 0``
      (control), and ``0`` for all other arms.

    Raises ``ValueError`` when ``Z`` carries fewer than two treatment levels
    (a constant-``Z`` causal fit is meaningless and would otherwise propagate
    a degenerate ``(n, 0)`` basis into shape errors deep in the kernels).
    """
    K = int(Z.max()) + 1
    if K < 2:
        raise ValueError(
            "Z must contain at least two treatment levels "
            f"(control = 0 plus >= 1 treatment); got max(Z) = {K - 1}."
        )
    if K == 2:
        b0, b1 = -0.5, 0.5
        return np.where(Z > 0.5, b1, b0).astype(np.float32)
    # K >= 3: (n, K-1) reference-contrast matrix.
    n = len(Z)
    basis = np.zeros((n, K - 1), dtype=np.float32)
    treated_mask = Z > 0
    treated_arms = Z[treated_mask].astype(int)
    basis[treated_mask, treated_arms - 1] = 0.5
    basis[Z == 0, :] = -0.5
    return basis
