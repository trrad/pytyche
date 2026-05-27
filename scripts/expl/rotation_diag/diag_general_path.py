"""Bartz side of general-path rotation comparison vs OpenBT shim.

Same fixture as openbt/shim/rot_one.cpp 'general':
  pos 1: (v=1, c=5)  root
  pos 2: (v=2, c=3)  pivot   ← v_pivot=2, v_parent=1, general path
  pos 3: (v=3, c=5)  sibling
  pos 4: leaf
  pos 5: leaf
  pos 6: (v=2, c=2)  sibling.left
  pos 7: leaf

Pivot=2. d=4, hts=8.

Run from /var/home/tim/projects/bartz-ref:
    PYTHONPATH=src python /tmp/diag_general_path.py
"""
from __future__ import annotations

import sys

import jax.numpy as jnp
import numpy as np
from jax import random

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")

from bartz.mcmcstep._rotate import (  # noqa: E402
    _rotate_at_pivot,
    _rotate_general_path,
)


HTS = 8


def fmt(var, split):
    var_np = np.asarray(var)
    split_np = np.asarray(split)
    out = []
    for i in range(1, len(var_np)):
        if split_np[i]:
            out.append(f"  pos {i}: (v={int(var_np[i])}, c={int(split_np[i])})")
        else:
            out.append(f"  pos {i}: leaf")
    return "\n".join(out)


def main():
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1], split[1] = 1, 5
    var[2], split[2] = 2, 3
    var[3], split[3] = 3, 5
    var[6], split[6] = 2, 2

    var_j = jnp.asarray(var)
    split_j = jnp.asarray(split)
    max_split = jnp.full(4, 10, dtype=jnp.uint8)

    print("Pre-rotation tree:")
    print(fmt(var_j, split_j))

    pivot = jnp.int32(2)
    key = random.key(42)

    # General path direct
    g_var, g_split, g_lr, g_allowed = _rotate_general_path(
        var_j, split_j, pivot, HTS, key
    )
    print()
    print(f"_rotate_general_path: allowed={bool(g_allowed)}, log_ratio={float(g_lr):+.6f}")
    print(fmt(g_var, g_split))

    # Orchestrator (should dispatch to general path since v_pivot != v_parent)
    n_var, n_split, lr, allowed, pivot_node = _rotate_at_pivot(
        var_j, split_j, 2, max_split, rng_seed=42,
    )
    print()
    print(f"_rotate_at_pivot (orchestrator): allowed={bool(allowed)}, log_ratio={float(lr):+.6f}")
    print(fmt(n_var, n_split))


if __name__ == "__main__":
    main()
