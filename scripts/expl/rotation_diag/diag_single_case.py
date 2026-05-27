"""Run ONE fixture+pivot through bartz and OpenBT shim with full per-step
detail, side-by-side. Used to drill into specific sweep disagreements.

Pick a fixture by seeding the same random fixture generator used in the
production sweep, then pull (var, split) at the indicated index. Or
override with hand-built fixture below.
"""
from __future__ import annotations

import random as pyrand
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._rotate import (
    _rotate_at_pivot_jax,
    _rotate_general_path,
    _mergecount_table,
)

SHIM = "/var/home/tim/projects/openbt/shim/rot_compare"
HTS = 32
P = 4


def gen_random_fixture(rng, n_internals):
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.randint(1, P)
    split[1] = rng.randint(1, 9)
    internal_count = 1
    while internal_count < n_internals:
        leaves_pos = []
        for i in range(2, HTS):
            parent = i // 2
            if split[parent] != 0 and split[i] == 0:
                leaves_pos.append(i)
        if not leaves_pos:
            break
        pos = rng.choice(leaves_pos)
        var[pos] = rng.randint(1, P)
        split[pos] = rng.randint(1, 9)
        internal_count += 1
    return var, split


def topo_to_spec(var, split, pivot, rng_seed):
    internals = []
    for id_ in range(1, HTS):
        if split[id_] != 0:
            internals.append((int(var[id_]), int(split[id_]), id_))
    internals.sort(key=lambda x: x[2])
    parts = [str(len(internals)), str(pivot), str(rng_seed)]
    for v, c, id_ in internals:
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def tree_to_str(var, split):
    out = []
    for i in range(1, len(var)):
        if split[i]:
            out.append(f"{i}:v{int(var[i])}c{int(split[i])}")
    return ",".join(out)


def normalize_tree_str(s):
    parts = s.split(",")
    keep = [p for p in parts if ":leaf" not in p]
    return ",".join(keep)


def parse_shim_line(line):
    out = {}
    for p in line.strip().split():
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        if k == "tree" or k == "path" or k == "reason":
            out[k] = v
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def call_shim(spec):
    res = subprocess.run(
        [SHIM], input=spec + "\n", capture_output=True, text=True,
        check=False, timeout=10,
    )
    return parse_shim_line(res.stdout.strip())


def print_tree(var, split, name):
    print(f"  {name}:")
    for i in range(1, HTS):
        if split[i]:
            depth = int(np.log2(i))
            indent = "  " * (depth + 1)
            print(f"    {indent}[{i}] v={int(var[i])} c={int(split[i])}")


def diagnose(fixture_idx, pivot, seed, n_internals=None):
    rng = pyrand.Random(20260515)
    # Skip to the chosen fixture
    fixtures_seen = 0
    while True:
        n_int = rng.randint(2, 12) if n_internals is None else n_internals
        var, split = gen_random_fixture(rng, n_int)
        if fixtures_seen == fixture_idx:
            break
        fixtures_seen += 1
        if fixtures_seen > 20000:
            print(f"fixture {fixture_idx} not reached")
            return

    n_internals_actual = int((split != 0).sum())

    print(f"=== fixture={fixture_idx} pivot={pivot} seed={seed} n_internals={n_internals_actual} ===")
    print()
    print("INPUT TREE (heap positions):")
    print_tree(var, split, "T")

    parent = pivot // 2
    is_left_child = (pivot == 2 * parent)
    v_p = int(var[parent])
    c_p = int(split[parent])
    v_i = int(var[pivot])
    c_i = int(split[pivot])
    print(f"\nPivot info:")
    print(f"  parent_pos={parent}, parent rule=(v={v_p},c={c_p})")
    print(f"  pivot_pos={pivot}, pivot rule=(v={v_i},c={c_i})")
    print(f"  is_left_child={is_left_child}")
    print(f"  same_var={v_i == v_p}")

    # Run OpenBT
    spec = topo_to_spec(var, split, pivot, seed)
    print(f"\nshim spec: {spec}")
    o = call_shim(spec)
    print(f"\nOpenBT result:")
    for k, v in o.items():
        print(f"  {k} = {v}")

    # Run bartz general path (directly, not the wrapper) to see internal state
    key = jax.random.key(seed)
    nv, ns, lr, ok = _rotate_general_path(
        jnp.asarray(var), jnp.asarray(split), jnp.int32(pivot), HTS, key,
    )
    nv_np = np.asarray(nv)
    ns_np = np.asarray(ns)
    print(f"\nBartz result (general path direct):")
    print(f"  allowed = {bool(ok)}")
    print(f"  log_proposal = {float(lr):.6f}")
    print(f"  tree = {normalize_tree_str(tree_to_str(nv_np, ns_np))}")

    # Also run via the public entrypoint (which adds tmp-heap wrapping etc.)
    nv2, ns2, lr2, ok2, _ = _rotate_at_pivot_jax(
        jnp.asarray(var), jnp.asarray(split), jnp.int32(pivot),
        jnp.full(P, 10, dtype=jnp.uint8), key,
    )
    nv2_np = np.asarray(nv2)
    ns2_np = np.asarray(ns2)
    print(f"\nBartz result (_rotate_at_pivot_jax):")
    print(f"  allowed = {bool(ok2)}")
    print(f"  log_proposal = {float(lr2):.6f}")
    print(f"  tree = {normalize_tree_str(tree_to_str(nv2_np, ns2_np))}")

    print("\nBARTZ OUTPUT TREE:")
    print_tree(nv2_np, ns2_np, "T'")

    # Compare
    print("\n=== SUMMARY ===")
    bartz_allow = bool(ok2)
    openbt_allow = bool(o.get("allowed", 0))
    print(f"  allowed:       bartz={bartz_allow}  openbt={openbt_allow}  {'AGREE' if bartz_allow == openbt_allow else 'DISAGREE'}")
    if bartz_allow and openbt_allow:
        bartz_lp = round(float(lr2), 4)
        openbt_lp = round(float(o.get("log_proposal", 0)), 4)
        print(f"  log_proposal:  bartz={bartz_lp}  openbt={openbt_lp}  {'AGREE' if abs(bartz_lp - openbt_lp) < 1e-3 else 'DISAGREE'}")
        bartz_tree = normalize_tree_str(tree_to_str(nv2_np, ns2_np))
        openbt_tree = normalize_tree_str(o.get("tree", ""))
        print(f"  tree:          bartz={bartz_tree}")
        print(f"                 openbt={openbt_tree}")
        print(f"                 {'AGREE' if bartz_tree == openbt_tree else 'DISAGREE'}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", type=int, default=0)
    p.add_argument("--pivot", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    diagnose(a.fixture, a.pivot, a.seed)
