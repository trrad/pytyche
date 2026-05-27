"""Compare `_rotate_general_path` and `_rotate_same_var_path` outputs on
d3_24's same-var pivots. Determine whether the general path alone produces
correct rotations (reversibility holds at 1e-5) so we can drop the fast
path entirely.

Run from /var/home/tim/projects/bartz-ref:
    PYTHONPATH=src python /tmp/diag_samevar_general_path.py
"""
from __future__ import annotations

import itertools
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")

from bartz.mcmcstep._rotate import (  # noqa: E402
    _rotate_general_path,
    _rotate_same_var_path,
    _rotate_at_pivot_jax,
)


HTS_D3 = 8


def _enumerate_topologies(hts):
    max_node = hts - 1
    valid = []
    for bits in itertools.product([0, 1], repeat=max_node):
        topo = [0] + list(bits)
        if topo[1] == 0:
            continue
        ok = True
        for i in range(1, hts):
            if topo[i] == 0:
                if 2*i <= max_node and topo[2*i] != 0:
                    ok = False; break
                if 2*i+1 <= max_node and topo[2*i+1] != 0:
                    ok = False; break
        if ok:
            valid.append(tuple(topo))
    return valid


def _topo_to_trees(topo, p=4, split_val=5):
    hts = len(topo)
    var_tree = np.zeros(hts, dtype=np.uint8)
    split_tree = np.zeros(hts, dtype=np.uint8)
    var_cycle = itertools.cycle(range(1, p+1))
    for i in range(1, hts):
        if topo[i] == 1:
            var_tree[i] = next(var_cycle)
            split_tree[i] = split_val
    return jnp.array(var_tree), jnp.array(split_tree)


def fmt_tree(var, split):
    out = []
    var_np = np.asarray(var)
    split_np = np.asarray(split)
    for i in range(1, len(var_np)):
        out.append(f"{i}=(v{int(var_np[i])},c{int(split_np[i])})" if split_np[i] else f"{i}=leaf")
    return " ".join(out)


def main():
    topos = _enumerate_topologies(HTS_D3)
    d3_24 = topos[24]
    print(f"d3_24 topology: {d3_24}")
    var_tree, split_tree = _topo_to_trees(d3_24, p=4, split_val=5)
    print(f"d3_24 trees: {fmt_tree(var_tree, split_tree)}")

    # Find same-var pivots (pivot.v == parent.v, pivot is non-root internal)
    same_var_pivots = []
    for i in range(2, HTS_D3):
        if split_tree[i] == 0:
            continue
        parent = i // 2
        if split_tree[parent] == 0:
            continue
        if var_tree[i] == var_tree[parent]:
            same_var_pivots.append(i)
    print(f"same-var pivots: {same_var_pivots}")

    key = random.key(0)
    hts = HTS_D3

    for pivot in same_var_pivots:
        pivot_j = jnp.int32(pivot)
        print(f"\n--- pivot={pivot} (parent={pivot//2})")

        # Run both paths
        g_var, g_split, g_lr, g_allowed = _rotate_general_path(
            var_tree, split_tree, pivot_j, hts, key
        )
        s_var, s_split, s_lr, s_allowed = _rotate_same_var_path(
            var_tree, split_tree, pivot_j, hts
        )

        print(f"  general_path: allowed={bool(g_allowed)}, log_ratio={float(g_lr):+.6f}")
        print(f"    structure: {fmt_tree(g_var, g_split)}")
        print(f"  same_var_path: allowed={bool(s_allowed)}, log_ratio={float(s_lr):+.6f}")
        print(f"    structure: {fmt_tree(s_var, s_split)}")

        structures_match = (
            np.array_equal(np.asarray(g_var), np.asarray(s_var))
            and np.array_equal(np.asarray(g_split), np.asarray(s_split))
        )
        print(f"  structures match: {structures_match}")

    # Now: try reversibility using GENERAL PATH for both fwd and inv,
    # bypassing _rotate_at_pivot_jax's same_var select.
    print("\n===== Reversibility with general path only (no fast-path branch) =====")
    for pivot in same_var_pivots:
        parent_idx = pivot // 2
        inverse_pivot = (2 * parent_idx + 1 if pivot == 2 * parent_idx else 2 * parent_idx)

        # Forward using general path
        new_var, new_split, log_fwd, ok_fwd = _rotate_general_path(
            var_tree, split_tree, jnp.int32(pivot), hts, key
        )
        if not bool(ok_fwd):
            print(f"  pivot={pivot}: forward not allowed (skip)")
            continue

        # Inverse using general path
        _, _, log_inv, ok_inv = _rotate_general_path(
            new_var, new_split, jnp.int32(inverse_pivot), hts, key
        )
        if not bool(ok_inv):
            print(f"  pivot={pivot}: inverse not allowed (skip)")
            continue

        total = float(log_fwd) + float(log_inv)
        marker = "✓" if abs(total) < 1e-5 else "✗"
        print(f"  pivot={pivot}, inv={inverse_pivot}: "
              f"fwd={float(log_fwd):+.6f}, inv={float(log_inv):+.6f}, "
              f"sum={total:+.6e}  {marker}")

    # Same with a small seed-pair search
    print("\n===== Reversibility with general path + seed-pair search =====")
    for pivot in same_var_pivots:
        parent_idx = pivot // 2
        inverse_pivot = (2 * parent_idx + 1 if pivot == 2 * parent_idx else 2 * parent_idx)
        best = (None, None, float("inf"))
        for kf in range(8):
            kkf = random.fold_in(key, kf)
            nv, ns, lf, of = _rotate_general_path(
                var_tree, split_tree, jnp.int32(pivot), hts, kkf
            )
            if not bool(of):
                continue
            for ki in range(8):
                kki = random.fold_in(key, ki + 100)
                tppv, tpps, li, oi = _rotate_general_path(
                    nv, ns, jnp.int32(inverse_pivot), hts, kki
                )
                if not bool(oi):
                    continue
                if (np.array_equal(np.asarray(tppv), np.asarray(var_tree))
                        and np.array_equal(np.asarray(tpps), np.asarray(split_tree))):
                    total = float(lf) + float(li)
                    if abs(total) < abs(best[2]):
                        best = (kf, ki, total)
        if best[0] is not None:
            marker = "✓" if abs(best[2]) < 1e-5 else "✗"
            print(f"  pivot={pivot}: best (kf={best[0]}, ki={best[1]}) sum={best[2]:+.6e}  {marker}")
        else:
            print(f"  pivot={pivot}: no reversible pair found in 8x8")


if __name__ == "__main__":
    main()
