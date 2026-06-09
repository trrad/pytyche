"""Low-level GPU primitives shared across the GPU BCF modules.

This module sits at the bottom of the import graph for ``pytyche.v2.gpu_bcf*``:
it imports only from JAX and numpy. Sibling ``gpu_bcf_*`` modules (lml, gfr,
the orchestrator, etc.) import FROM this module, never the other way around.
Keeping these primitives here breaks the otherwise-circular relationship
between the log-marginal/GFR modules and the orchestrator's MCMC kernel,
both of which call the same scatter-add and dual-forest evaluation routines.

Contents
--------
``_DEFAULT_NUM_BATCHES`` — bartz-matched default for contention-reduction batches.
``_fused_scatter_add`` — single scatter-add over K stacked value arrays sharing one index.
``_hurdle_evaluate_dual_forest`` — forest evaluation for the conversion+severity dual-leaf forests.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Batched scatter-add (reduce GPU atomic contention)
# ---------------------------------------------------------------------------

_DEFAULT_NUM_BATCHES = 1024  # matches bartz GPU default


def _fused_scatter_add(
    indices: jax.Array,
    values_stack: jax.Array,
    size: int,
    num_batches: int = _DEFAULT_NUM_BATCHES,
) -> jax.Array:
    """Scatter-add K value arrays sharing the same index in one operation.

    Instead of K separate scatter-adds into K (size, num_batches) buffers,
    scatters into a single (K, size, num_batches) buffer with one ``.at[].add()``
    call, then sums along the batch axis.

    Parameters
    ----------
    indices : (n,) int — destination bin for each observation
    values_stack : (K, n) float32 — K value arrays to scatter
    size : number of output bins
    num_batches : contention-reduction batches

    Returns
    -------
    (K, size) float32 — per-quantity scatter-add results
    """
    k = values_stack.shape[0]
    n = indices.shape[0]
    batch_idx = jnp.arange(n) % num_batches
    k_idx = jnp.arange(k)[:, jnp.newaxis]  # (K, 1) for broadcast
    # indices and batch_idx broadcast to (K, n)
    return (
        jnp.zeros((k, size, num_batches), jnp.float32)
        .at[k_idx, indices, batch_idx]
        .add(values_stack)
        .sum(axis=2)
    )


# ---------------------------------------------------------------------------
# Joint hurdle: dual-forest evaluation
# ---------------------------------------------------------------------------


def _contract_tau_basis(tau_pred: jax.Array, basis: jax.Array) -> jax.Array:
    """Per-visitor tau-forest residual contribution, basis.ndim-aware.

    At K=2 (basis.ndim==1) returns the elementwise ``tau_pred * basis`` ``(n,)``
    (byte-identical to the pre-multi-arm code). At K>=3 (basis.ndim==2,
    ``tau_pred`` and ``basis`` are ``(n, K-1)``) returns the per-visitor dot
    product ``jnp.sum(tau_pred * basis, axis=-1)`` ``(n,)`` — the contrast axis is
    contracted because each visitor occupies exactly one arm and sees one outcome.

    basis.ndim is static at trace time, so the K=2 branch traces to exactly
    ``tau_pred * basis`` (no XLA cond) — preserving the binary-arm fingerprint.
    """
    return tau_pred * basis if basis.ndim == 1 else jnp.sum(tau_pred * basis, axis=-1)


def _hurdle_evaluate_dual_forest(
    leaf_indices: jax.Array,
    alpha_trees: jax.Array,
    beta_trees: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate conversion and severity predictions from dual-leaf forests.

    Parameters
    ----------
    leaf_indices : (num_trees, n) leaf node for each obs in each tree
    alpha_trees : (num_trees, tree_size) conversion leaf values
    beta_trees : (num_trees, tree_size) severity leaf values

    Returns
    -------
    (conv_pred, sev_pred) each of shape (n,)
    """
    conv_pred = jax.vmap(lambda at, li: at[li])(alpha_trees, leaf_indices).sum(axis=0)
    sev_pred = jax.vmap(lambda bt, li: bt[li])(beta_trees, leaf_indices).sum(axis=0)
    return conv_pred, sev_pred
