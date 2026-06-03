"""Monkey-patch ``bartz.grove.traverse_tree`` to use ``unroll=1``.

Bartz's ``traverse_tree`` uses ``lax.scan(..., unroll=16)`` which fully
unrolls the depth-5 loop on default ``max_depth=6``. Full unrolling means
XLA's buffer-assignment pass keeps ALL 5 iterations' gather outputs alive
simultaneously, because the cascading ``leaf_found |= split == 0`` chain
creates dataflow that prevents reuse.

This produces 5 simultaneous buffers of shape ``u8[chains, num_trees, n, 3]``
(the 3 = three gathers per iter: split_tree[index], var_tree[index], x[var])
inside ``_hurdle_step_forest``. At ``n=750k × 4 chains × 200 trees`` that's
**~9 GiB single allocation** — the OOM-causing event on a 16 GB P5000.

Setting ``unroll=1`` turns the scan into a runtime loop with one reused
buffer per scan-local SSA value. Expected memory drop: ~5×.
Expected wallclock cost: a few extra kernel launches per traversal call;
empirically <5% on full MCMC step (gathers are not the dominant compute).

Apply this patch BEFORE ``fit_joint_hurdle_bcf`` (or any other consumer of
``bartz.grove.traverse_forest``) is called. The patch is idempotent.

References:
- bartz/src/bartz/grove.py traverse_tree
- pytyche bench investigation, May 2026
- JAX issue #16611 (scan vs unrolled wallclock on GPU)
- JAX issue #26618 (unrolled scan peak memory)
"""

from __future__ import annotations

import functools
from typing import Any

import bartz.grove as _grove
import jax
import jax.numpy as jnp
from jax import lax

_PATCHED: bool = False


def _traverse_tree_unroll1(
    x: Any, var_tree: Any, split_tree: Any,
) -> Any:
    """Drop-in replacement for ``bartz.grove.traverse_tree`` with ``unroll=1``.

    Bit-identical to the original modulo the unroll factor — same carry,
    same loop body, same termination condition.
    """
    # _bartz_patch intentionally uses bartz internals; not part of public API
    _dtype = _grove.minimal_unsigned_dtype(2 * var_tree.size - 1)  # pyright: ignore[reportAttributeAccessIssue]
    carry = (
        jnp.zeros((), bool),
        jnp.ones((), _dtype),
    )

    def loop(carry, _):
        leaf_found, index = carry
        split = split_tree[index]
        var = var_tree[index]
        leaf_found |= split == 0
        child_index = (index << 1) + (x[var] >= split)
        index = jnp.where(leaf_found, index, child_index)
        return (leaf_found, index), None

    depth = _grove.tree_depth(var_tree)
    (_, index), _ = lax.scan(loop, carry, None, depth, unroll=1)
    return index


def apply_patch() -> None:
    """Monkey-patch bartz to use unroll=1 in tree traversal.

    Idempotent: calling twice is a no-op. Replaces both ``traverse_tree``
    and ``traverse_forest`` (the JIT'd vmapped wrapper) so any new tracing
    of ``traverse_forest`` sees the patched version. Existing JIT-compiled
    references in already-imported pytyche modules are also updated where
    they appear at module scope.
    """
    global _PATCHED
    if _PATCHED:
        return

    # Replace bartz.grove.traverse_tree.
    _grove.traverse_tree = _traverse_tree_unroll1

    # Replace bartz.grove.traverse_forest with a fresh JIT'd version that
    # references the patched _traverse_tree_unroll1 in its trace.
    @jax.jit
    @functools.partial(
        jnp.vectorize, excluded=(0,), signature='(hts),(hts)->(n)',
    )
    @functools.partial(_grove.vmap_nodoc, in_axes=(1, None, None))  # pyright: ignore[reportAttributeAccessIssue] — bartz internal
    def _traverse_forest_unroll1(X, var_trees, split_trees):
        return _traverse_tree_unroll1(X, var_trees, split_trees)

    _grove.traverse_forest = _traverse_forest_unroll1

    # pytyche.bcf.hurdle.proposals imported traverse_forest by name at
    # module load — update that reference in-place.
    try:
        from pytyche.bcf.hurdle import proposals as _proposals
        if hasattr(_proposals, "_traverse_forest"):
            _proposals._traverse_forest = _traverse_forest_unroll1
    except ImportError:
        pass

    _PATCHED = True
