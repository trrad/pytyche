"""Empirical test: is bartz's merge sampler uniform over nways alternatives?

For a fixed fixture + pivot, run rotation with 5000 different RNG seeds
through both bartz and OpenBT. Tally the empirical frequency of each
distinct post-rotation tree. If bartz is uniform over nways, all
realized trees should have equal frequencies (within Monte Carlo noise).
Compare bartz's distribution to OpenBT's distribution — they should
MATCH (both are uniform Monte Carlo realizations of the same proposal).

Picks: fixture=0 pivot=5 (where we saw 1245 bartz_allowed openbt_rejected
cases — strong RNG-driven disagreement).
"""
from __future__ import annotations

import collections
import random as pyrand
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._rotate import _rotate_at_pivot_jax

SHIM = "/var/home/tim/projects/openbt/shim/rot_compare"
HTS = 32
P = 4


def gen_random_fixture(rng, n_internals):
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.randint(1, P)
    split[1] = rng.randint(1, 9)
    cnt = 1
    while cnt < n_internals:
        leaves = [i for i in range(2, HTS)
                  if split[i // 2] != 0 and split[i] == 0]
        if not leaves:
            break
        pos = rng.choice(leaves)
        var[pos] = rng.randint(1, P)
        split[pos] = rng.randint(1, 9)
        cnt += 1
    return var, split


def topo_to_spec(var, split, pivot, seed):
    internals = sorted(
        [(int(var[i]), int(split[i]), i) for i in range(1, HTS) if split[i]],
        key=lambda x: x[2],
    )
    parts = [str(len(internals)), str(pivot), str(seed)]
    for v, c, id_ in internals:
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def parse_shim_line(line):
    out = {}
    for p in line.strip().split():
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        if k in ("tree", "path", "reason"):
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


def call_shim_batch(specs):
    res = subprocess.run(
        [SHIM], input="\n".join(specs) + "\n",
        capture_output=True, text=True, check=False, timeout=600,
    )
    lines = res.stdout.strip().splitlines()
    return [parse_shim_line(line) for line in lines]


def normalize_tree(s):
    parts = s.split(",")
    keep = [p for p in parts if ":leaf" not in p]
    return ",".join(keep)


def main():
    rng = pyrand.Random(20260515)
    n_int = rng.randint(2, 12)
    var, split = gen_random_fixture(rng, n_int)
    pivot = 5
    parent = pivot // 2
    v_p = int(var[parent]); c_p = int(split[parent])
    v_i = int(var[pivot]); c_i = int(split[pivot])

    print(f"Fixture: pivot={pivot} parent={parent}")
    print(f"  v_p,c_p = ({v_p},{c_p}); v_i,c_i = ({v_i},{c_i})")
    print(f"  pivot is_left_child = {pivot == 2*parent}")
    print(f"  var = {var.tolist()}")
    print(f"  split = {split.tolist()}")

    N_SEEDS = 5000
    seeds = list(range(N_SEEDS))

    # OpenBT
    print(f"\nRunning OpenBT {N_SEEDS} seeds...")
    specs = [topo_to_spec(var, split, pivot, s) for s in seeds]
    o_results = call_shim_batch(specs)

    o_tree_counts = collections.Counter()
    o_allowed = 0
    o_rejected = 0
    o_lp_counts = collections.Counter()
    for o in o_results:
        if "reason" in o:
            continue
        allowed = bool(o.get("allowed", 0))
        if not allowed:
            o_rejected += 1
            continue
        o_allowed += 1
        t = normalize_tree(o.get("tree", ""))
        o_tree_counts[t] += 1
        lp = round(float(o.get("log_proposal", 0)), 4)
        o_lp_counts[lp] += 1

    # Bartz
    print(f"Running bartz {N_SEEDS} seeds (vmapped)...")
    var_batch = np.broadcast_to(var, (N_SEEDS, HTS))
    split_batch = np.broadcast_to(split, (N_SEEDS, HTS))
    pivot_batch = np.full(N_SEEDS, pivot, dtype=np.int32)
    seed_batch = np.array(seeds, dtype=np.uint32)
    max_split = jnp.full(P, 10, dtype=jnp.uint8)
    keys = jax.vmap(jax.random.key)(jnp.asarray(seed_batch))
    rotate_vmap = jax.jit(jax.vmap(
        _rotate_at_pivot_jax, in_axes=(0, 0, 0, None, 0),
    ))
    nv, ns, lr, ok, _ = rotate_vmap(
        jnp.asarray(var_batch), jnp.asarray(split_batch),
        pivot_batch, max_split, keys,
    )
    nv_np = np.asarray(nv); ns_np = np.asarray(ns)
    lr_np = np.asarray(lr); ok_np = np.asarray(ok)

    b_tree_counts = collections.Counter()
    b_allowed = 0
    b_rejected = 0
    b_lp_counts = collections.Counter()
    for i in range(N_SEEDS):
        if not bool(ok_np[i]):
            b_rejected += 1
            continue
        b_allowed += 1
        # Build tree string from heap
        parts = []
        for j in range(1, HTS):
            if ns_np[i, j]:
                parts.append(f"{j}:v{int(nv_np[i,j])}c{int(ns_np[i,j])}")
        t = ",".join(parts)
        b_tree_counts[t] += 1
        lp = round(float(lr_np[i]), 4)
        b_lp_counts[lp] += 1

    print(f"\n=== ALLOWED RATES ===")
    print(f"  OpenBT: {o_allowed}/{N_SEEDS} = {o_allowed/N_SEEDS:.3%}")
    print(f"  Bartz:  {b_allowed}/{N_SEEDS} = {b_allowed/N_SEEDS:.3%}")

    print(f"\n=== DISTINCT POST-ROTATION TREES ===")
    print(f"  OpenBT: {len(o_tree_counts)} distinct trees")
    print(f"  Bartz:  {len(b_tree_counts)} distinct trees")

    print(f"\n=== OPENBT TREE DISTRIBUTION ===")
    for t, c in o_tree_counts.most_common(10):
        print(f"  {c}  ({c/o_allowed:.3%})  {t[:80]}")

    print(f"\n=== BARTZ TREE DISTRIBUTION ===")
    for t, c in b_tree_counts.most_common(10):
        print(f"  {c}  ({c/max(b_allowed,1):.3%})  {t[:80]}")

    print(f"\n=== OPENBT LOG_PROPOSAL DISTRIBUTION ===")
    for lp, c in sorted(o_lp_counts.items()):
        print(f"  {c}  ({c/o_allowed:.3%})  lp={lp}")

    print(f"\n=== BARTZ LOG_PROPOSAL DISTRIBUTION ===")
    for lp, c in sorted(b_lp_counts.items()):
        print(f"  {c}  ({c/max(b_allowed,1):.3%})  lp={lp}")

    # Compare tree sets
    o_trees = set(o_tree_counts.keys())
    b_trees = set(b_tree_counts.keys())
    only_o = o_trees - b_trees
    only_b = b_trees - o_trees
    both = o_trees & b_trees

    print(f"\n=== TREE-SET DIFF ===")
    print(f"  in both:   {len(both)}")
    print(f"  only OpenBT: {len(only_o)}")
    print(f"  only Bartz:  {len(only_b)}")

    if only_b:
        print(f"\n  Trees ONLY bartz produces:")
        for t in list(only_b)[:5]:
            print(f"    {b_tree_counts[t]:>4}  {t[:80]}")
    if only_o:
        print(f"\n  Trees ONLY openbt produces:")
        for t in list(only_o)[:5]:
            print(f"    {o_tree_counts[t]:>4}  {t[:80]}")


if __name__ == "__main__":
    main()
