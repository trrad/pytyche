"""Targeted test: type-4 merge with mismatched tnwl, tnwr.

Find a fixture whose post-cut merge state stresses type-4 (identical
subtree merges) with tnwl != tnwr. Verify bartz vs openbt distribution.

Build a tree where:
- pivot's right (B) is internal with rule X != (v_p, c_p), with deep
  asymmetric children.
- sibling (post-cut) has identical structure to B with different child
  depths.
After R_cut and copy at heap positions, the merge at one of the arms
becomes type 4 with mismatched sub-counts.

Actually, easier: scan many small fixtures, identify ones where the
post-rotation merge has type 4 with tnwl != tnwr, then verify the
sampled distribution against expected.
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


def find_high_nway_fixture():
    """Sweep fixtures looking for one with HIGH nwm1 or nwm2 (indicates
    rich merge type)."""
    rng = pyrand.Random(20260520)
    best_fixture = None
    best_pivot = None
    best_nwm = 0
    for _ in range(2000):
        n_int = rng.randint(6, 14)
        var, split = gen_random_fixture(rng, n_int)
        pivots = [i for i in range(2, HTS) if split[i] != 0
                  and var[i] != var[i // 2]]
        if not pivots:
            continue
        # Test each pivot via shim with seed 0
        for pivot in pivots:
            spec = topo_to_spec(var, split, pivot, 0)
            res = call_shim_batch([spec])
            if not res or "reason" in res[0]:
                continue
            o = res[0]
            nwm1 = int(o.get("nwm1", 0))
            nwm2 = int(o.get("nwm2", 0))
            nws1 = int(o.get("nws1", 0))
            nws2 = int(o.get("nws2", 0))
            score = max(nwm1, nwm2, nws1, nws2)
            if score > best_nwm and int(o.get("allowed", 0)) == 1:
                best_nwm = score
                best_fixture = (var.copy(), split.copy())
                best_pivot = pivot
                print(f"  better: pivot={pivot}, nws=({nws1},{nws2}) "
                      f"nwm=({nwm1},{nwm2}) score={score}")
            if best_nwm >= 10:
                return best_fixture, best_pivot, best_nwm
    return best_fixture, best_pivot, best_nwm


def main():
    print("Finding high-nways fixture...")
    fixture, pivot, score = find_high_nway_fixture()
    if not fixture or score < 4:
        print(f"No fixture with high nways found (best={score})")
        return
    var, split = fixture
    print(f"\nSelected: pivot={pivot}, best_nway_score={score}")
    print(f"  var = {var.tolist()}")
    print(f"  split = {split.tolist()}")
    parent = pivot // 2
    print(f"  v_p,c_p = ({int(var[parent])},{int(split[parent])})")
    print(f"  v_i,c_i = ({int(var[pivot])},{int(split[pivot])})")

    N_SEEDS = 5000
    seeds = list(range(N_SEEDS))

    print(f"\nRunning OpenBT {N_SEEDS} seeds...")
    specs = [topo_to_spec(var, split, pivot, s) for s in seeds]
    o_results = call_shim_batch(specs)

    o_tree_counts = collections.Counter()
    o_allowed = 0
    o_lp_counts = collections.Counter()
    nws1_obs = None; nws2_obs = None; nwm1_obs = None; nwm2_obs = None
    for o in o_results:
        if "reason" in o:
            continue
        if not bool(o.get("allowed", 0)):
            continue
        if nws1_obs is None:
            nws1_obs = int(o.get("nws1", 0))
            nws2_obs = int(o.get("nws2", 0))
            nwm1_obs = int(o.get("nwm1", 0))
            nwm2_obs = int(o.get("nwm2", 0))
        o_allowed += 1
        t = normalize_tree(o.get("tree", ""))
        o_tree_counts[t] += 1
        lp = round(float(o.get("log_proposal", 0)), 4)
        o_lp_counts[lp] += 1
    print(f"  nws=({nws1_obs},{nws2_obs}) nwm=({nwm1_obs},{nwm2_obs}) "
          f"allowed={o_allowed}/{N_SEEDS}")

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
    b_lp_counts = collections.Counter()
    for i in range(N_SEEDS):
        if not bool(ok_np[i]):
            continue
        b_allowed += 1
        parts = []
        for j in range(1, HTS):
            if ns_np[i, j]:
                parts.append(f"{j}:v{int(nv_np[i,j])}c{int(ns_np[i,j])}")
        t = ",".join(parts)
        b_tree_counts[t] += 1
        lp = round(float(lr_np[i]), 4)
        b_lp_counts[lp] += 1

    print(f"\n=== ALLOWED ===")
    print(f"  OpenBT: {o_allowed}/{N_SEEDS} = {o_allowed/N_SEEDS:.3%}")
    print(f"  Bartz:  {b_allowed}/{N_SEEDS} = {b_allowed/N_SEEDS:.3%}")

    print(f"\n=== DISTINCT POST-ROTATION TREES ===")
    print(f"  OpenBT: {len(o_tree_counts)}")
    print(f"  Bartz:  {len(b_tree_counts)}")

    # Compare
    o_trees = set(o_tree_counts.keys())
    b_trees = set(b_tree_counts.keys())
    only_o = o_trees - b_trees
    only_b = b_trees - o_trees
    both = o_trees & b_trees
    print(f"  in both:     {len(both)}")
    print(f"  only OpenBT: {len(only_o)}")
    print(f"  only Bartz:  {len(only_b)}")

    print(f"\n=== TOP 15 OPENBT TREES ===")
    for t, c in o_tree_counts.most_common(15):
        b_c = b_tree_counts.get(t, 0)
        print(f"  o={c:>4}({c/o_allowed:.2%})  b={b_c:>4}({b_c/max(b_allowed,1):.2%})  "
              f"{t[:70]}")

    if only_b:
        print(f"\n=== TREES ONLY BARTZ PRODUCES ({len(only_b)}) — TOP 5 ===")
        for t in sorted(only_b, key=lambda x: -b_tree_counts[x])[:5]:
            print(f"  b={b_tree_counts[t]:>4}({b_tree_counts[t]/b_allowed:.2%})  {t[:70]}")
    if only_o:
        print(f"\n=== TREES ONLY OPENBT PRODUCES ({len(only_o)}) — TOP 5 ===")
        for t in sorted(only_o, key=lambda x: -o_tree_counts[x])[:5]:
            print(f"  o={o_tree_counts[t]:>4}({o_tree_counts[t]/o_allowed:.2%})  {t[:70]}")


if __name__ == "__main__":
    main()
