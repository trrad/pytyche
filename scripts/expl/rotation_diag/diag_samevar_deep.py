"""Test bartz's same-var paths on a d=5 fixture where pivot.right (B)
is a non-trivial subtree.

Hand-built tree:
  pos 1 (depth 1) root      (v1, c5)
  pos 2 (depth 2) parent    (v2, c5)            ← parent of pivot
  pos 4 (depth 3) pivot     (v2, c3)            ← SAME-VAR (v_pivot = v_parent = v2)
  pos 5 (depth 3) sibling   (v3, c5)
  pos 8 (depth 4) A         (v4, c2)  internal  ← pivot.left, has substructure
  pos 9 (depth 4) B         (v5, c3)  internal  ← pivot.right, has substructure — gets DROPPED by bartz
  pos 10,11 (d4) sibling's children: leaves
  pos 16-19 (d5) A's children, B's children: leaves (in leaf_tree)

Per Pratola §4.1 / OpenBT same-var fast path for pivot=4 (LEFT child of parent=2):
  After rotation:
    pos 1 (v1, c5) — unchanged
    pos 2 (v2, c3) — pivot's rule promoted here
    pos 4 = A subtree (v4, c2) lifted to parent.l    ← rotation_node collapsed, A takes its place
    pos 5 = newt (v2, c5) ← NEW NODE preserving parent's old rule
    pos 10 = B subtree (v5, c3) becomes newt.l       ← B is preserved
    pos 11 = sibling subtree (v3, c5) becomes newt.r

i.e., A goes to parent.l, newt holds (B, sibling) at parent.r.

Run from /var/home/tim/projects/bartz-ref:
    PYTHONPATH=src python /tmp/diag_samevar_deep.py
"""
from __future__ import annotations

import sys

import jax.numpy as jnp
import numpy as np
from jax import random

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")

from bartz.mcmcstep._rotate import (  # noqa: E402
    _rotate_general_path,
    _rotate_same_var_path,
)


HTS = 16  # d=5


def fmt(var, split):
    var_np = np.asarray(var)
    split_np = np.asarray(split)
    out = []
    for i in range(1, len(var_np)):
        if split_np[i]:
            out.append(f"{i}=(v{int(var_np[i])},c{int(split_np[i])})")
        else:
            out.append(f"{i}=leaf")
    return "\n  ".join(out)


def main():
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)

    # Build the fixture.
    var[1], split[1] = 1, 5     # root
    var[2], split[2] = 2, 5     # parent
    var[4], split[4] = 2, 3     # pivot — SAME-VAR with parent (both v=2)
    var[5], split[5] = 3, 5     # sibling
    var[8], split[8] = 4, 2     # A = pivot.left, INTERNAL
    var[9], split[9] = 5, 3     # B = pivot.right, INTERNAL — would be dropped
    # sibling's children at pos 10, 11: leave as leaves (split=0)
    # A's children at pos 16, 17: leaves (in leaf_tree, out of var_tree's range for hts=16)
    # B's children at pos 18, 19: leaves (in leaf_tree)

    var_j = jnp.asarray(var)
    split_j = jnp.asarray(split)

    print("Pre-rotation tree:")
    print("  " + fmt(var_j, split_j))

    pivot = jnp.int32(4)  # same-var pivot
    key = random.key(0)

    # Run BOTH paths
    g_var, g_split, g_lr, g_allowed = _rotate_general_path(
        var_j, split_j, pivot, HTS, key
    )
    s_var, s_split, s_lr, s_allowed = _rotate_same_var_path(
        var_j, split_j, pivot, HTS
    )

    print()
    print(f"general_path: allowed={bool(g_allowed)}, log_ratio={float(g_lr):+.6f}")
    print("  " + fmt(g_var, g_split))

    print()
    print(f"same_var_path: allowed={bool(s_allowed)}, log_ratio={float(s_lr):+.6f}")
    print("  " + fmt(s_var, s_split))

    print()
    print("Expected per Pratola §4.1 / OpenBT same-var fast path:")
    print("  1=(v1,c5)")
    print("  2=(v2,c3)      ← parent gets pivot's rule")
    print("  4=(v4,c2)      ← A (subtree at pos 4 of new tree)")
    print("  5=(v2,c5)      ← newt: NEW node with parent's old rule")
    print("  10=(v5,c3)     ← B becomes newt.l")
    print("  11=(v3,c5)     ← sibling becomes newt.r")
    print()

    # Check whether B's information (v5, c3) survives in either path's output
    g_var_np = np.asarray(g_var)
    g_split_np = np.asarray(g_split)
    s_var_np = np.asarray(s_var)
    s_split_np = np.asarray(s_split)

    def b_survives(var_arr, split_arr):
        """Does B's rule (v5, c3) appear anywhere in the post-rotation tree?"""
        for i in range(1, HTS):
            if var_arr[i] == 5 and split_arr[i] == 3:
                return i
        return None

    g_b_pos = b_survives(g_var_np, g_split_np)
    s_b_pos = b_survives(s_var_np, s_split_np)
    print(f"B's rule (v5, c3) survives in general_path: at position {g_b_pos}")
    print(f"B's rule (v5, c3) survives in same_var_path: at position {s_b_pos}")

    # Check if A survives
    def a_survives(var_arr, split_arr):
        for i in range(1, HTS):
            if var_arr[i] == 4 and split_arr[i] == 2:
                return i
        return None
    g_a_pos = a_survives(g_var_np, g_split_np)
    s_a_pos = a_survives(s_var_np, s_split_np)
    print(f"A's rule (v4, c2) survives in general_path: at position {g_a_pos}")
    print(f"A's rule (v4, c2) survives in same_var_path: at position {s_a_pos}")


if __name__ == "__main__":
    main()
