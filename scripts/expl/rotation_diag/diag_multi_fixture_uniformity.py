"""Multi-fixture uniformity test: for N random fixtures, run bartz vs
OpenBT across many seeds and quantify how well bartz's empirical
distribution matches OpenBT's.

For each fixture × pivot pair, run M seeds through both. Compute:
- (a) the marginal allowed-rate per implementation.
- (b) the set of post-rotation trees produced.
- (c) the empirical probability of each tree.
- (d) Total Variation (TV) distance between bartz's distribution and
  OpenBT's distribution.

Report aggregate stats: TV distance summary, # of fixtures where
bartz produces same tree set as OpenBT, allowed-rate agreement.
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
N_FIXTURES = 10
N_SEEDS = 5000
MAX_PIVOTS_PER_FIXTURE = 3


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
    if not specs:
        return []
    res = subprocess.run(
        [SHIM], input="\n".join(specs) + "\n",
        capture_output=True, text=True, check=False, timeout=600,
    )
    lines = res.stdout.strip().splitlines()
    out = [parse_shim_line(line) for line in lines]
    out += [{"reason": "no_output"}] * (len(specs) - len(lines))
    return out


def normalize_tree(s):
    parts = s.split(",")
    keep = [p for p in parts if ":leaf" not in p]
    return ",".join(keep)


def tv_distance(dist_a, dist_b):
    """Total variation distance between two empirical distributions
    (Counter objects)."""
    keys = set(dist_a) | set(dist_b)
    n_a = sum(dist_a.values())
    n_b = sum(dist_b.values())
    if n_a == 0 or n_b == 0:
        return 1.0 if (n_a != n_b) else 0.0
    tv = 0.0
    for k in keys:
        pa = dist_a.get(k, 0) / n_a
        pb = dist_b.get(k, 0) / n_b
        tv += abs(pa - pb)
    return tv / 2.0


def main():
    rng = pyrand.Random(20260515)
    fixtures = []
    while len(fixtures) < N_FIXTURES:
        n_int = rng.randint(3, 10)
        var, split = gen_random_fixture(rng, n_int)
        # ensure at least one non-root non-leaf
        pivots = [i for i in range(2, HTS) if split[i] != 0]
        if pivots:
            fixtures.append((var, split, pivots))

    work_items = []  # (fixture_idx, pivot)
    for fi, (var, split, pivots) in enumerate(fixtures):
        chosen = pivots
        if len(chosen) > MAX_PIVOTS_PER_FIXTURE:
            chosen = rng.sample(chosen, MAX_PIVOTS_PER_FIXTURE)
        for p in chosen:
            work_items.append((fi, p))

    print(f"Fixtures: {N_FIXTURES}, pivots total: {len(work_items)}, "
          f"seeds: {N_SEEDS}")

    results = []
    high_tv_cases = []  # save details for cases with significant TV

    for wi_idx, (fi, pivot) in enumerate(work_items):
        var, split, _ = fixtures[fi]
        print(f"\n[{wi_idx+1}/{len(work_items)}] fixture {fi} pivot {pivot}", flush=True)

        # OpenBT — collect both tree AND log_proposal distributions
        specs = [topo_to_spec(var, split, pivot, s) for s in range(N_SEEDS)]
        o_results = call_shim_batch(specs)

        o_tree_dist = collections.Counter()
        o_lp_dist = collections.Counter()
        o_allowed = 0
        for o in o_results:
            if "reason" in o:
                continue
            if not bool(o.get("allowed", 0)):
                continue
            o_allowed += 1
            o_tree_dist[normalize_tree(o.get("tree", ""))] += 1
            o_lp_dist[round(float(o.get("log_proposal", 0)), 4)] += 1

        # Bartz
        var_batch = np.broadcast_to(var, (N_SEEDS, HTS))
        split_batch = np.broadcast_to(split, (N_SEEDS, HTS))
        pivot_batch = np.full(N_SEEDS, pivot, dtype=np.int32)
        seed_batch = np.arange(N_SEEDS, dtype=np.uint32)
        keys = jax.vmap(jax.random.key)(jnp.asarray(seed_batch))
        max_split = jnp.full(P, 10, dtype=jnp.uint8)
        rotate_vmap = jax.jit(jax.vmap(
            _rotate_at_pivot_jax, in_axes=(0, 0, 0, None, 0),
        ))
        nv, ns, lr, ok, _ = rotate_vmap(
            jnp.asarray(var_batch), jnp.asarray(split_batch),
            pivot_batch, max_split, keys,
        )
        nv_np = np.asarray(nv); ns_np = np.asarray(ns)
        lr_np = np.asarray(lr); ok_np = np.asarray(ok)

        b_tree_dist = collections.Counter()
        b_lp_dist = collections.Counter()
        b_allowed = 0
        for i in range(N_SEEDS):
            if not bool(ok_np[i]):
                continue
            b_allowed += 1
            parts = []
            for j in range(1, HTS):
                if ns_np[i, j]:
                    parts.append(f"{j}:v{int(nv_np[i,j])}c{int(ns_np[i,j])}")
            b_tree_dist[",".join(parts)] += 1
            b_lp_dist[round(float(lr_np[i]), 4)] += 1

        # Stats — decompose disagreement into structural vs frequency
        o_rate = o_allowed / N_SEEDS
        b_rate = b_allowed / N_SEEDS
        rate_diff = abs(o_rate - b_rate)
        o_trees = set(o_tree_dist)
        b_trees = set(b_tree_dist)
        n_shared = len(o_trees & b_trees)
        n_o_only = len(o_trees - b_trees)
        n_b_only = len(b_trees - o_trees)
        tv_tree = tv_distance(o_tree_dist, b_tree_dist)
        tv_lp = tv_distance(o_lp_dist, b_lp_dist)

        # TV decomposition: "structural" vs "frequency on shared"
        # tv_struct = total prob mass in trees only one side produces
        o_struct_mass = sum(o_tree_dist[t] for t in (o_trees - b_trees)) / max(o_allowed, 1)
        b_struct_mass = sum(b_tree_dist[t] for t in (b_trees - o_trees)) / max(b_allowed, 1)
        tv_structural = (o_struct_mass + b_struct_mass) / 2.0

        results.append({
            "fi": fi, "pivot": pivot,
            "o_rate": o_rate, "b_rate": b_rate, "rate_diff": rate_diff,
            "n_o_trees": len(o_trees), "n_b_trees": len(b_trees),
            "n_shared": n_shared, "n_o_only": n_o_only, "n_b_only": n_b_only,
            "tv_tree": tv_tree, "tv_lp": tv_lp, "tv_structural": tv_structural,
        })

        print(f"  allowed:  o={o_rate:.3%} b={b_rate:.3%} (Δ={rate_diff:.4f})")
        print(f"  trees:    o={len(o_trees)} b={len(b_trees)} shared={n_shared} "
              f"o_only={n_o_only} b_only={n_b_only}")
        print(f"  TV(tree)={tv_tree:.4f}  TV(lp)={tv_lp:.4f}  "
              f"TV_struct={tv_structural:.4f}")

        # Save details for high-TV cases
        sqrt_n = (1.0 / N_SEEDS) ** 0.5
        if tv_tree > 5 * sqrt_n:
            high_tv_cases.append({
                "fi": fi, "pivot": pivot, "tv_tree": tv_tree,
                "tv_lp": tv_lp, "tv_structural": tv_structural,
                "o_tree_dist": dict(o_tree_dist.most_common(15)),
                "b_tree_dist": dict(b_tree_dist.most_common(15)),
                "o_lp_dist": dict(o_lp_dist),
                "b_lp_dist": dict(b_lp_dist),
                "rate_diff": rate_diff,
            })

    print("\n\n========== AGGREGATE ==========")
    print(f"  cases analyzed: {len(results)}")
    rate_diffs = [r["rate_diff"] for r in results]
    tvs = [r["tv_tree"] for r in results]
    tvs_lp = [r["tv_lp"] for r in results]
    tvs_struct = [r["tv_structural"] for r in results]
    print(f"  rate_diff:    mean={np.mean(rate_diffs):.4f} max={max(rate_diffs):.4f}")
    print(f"  TV(tree):     mean={np.mean(tvs):.4f} max={max(tvs):.4f}")
    print(f"  TV(lp):       mean={np.mean(tvs_lp):.4f} max={max(tvs_lp):.4f}")
    print(f"  TV_structural mean={np.mean(tvs_struct):.4f} max={max(tvs_struct):.4f}")
    print(f"  tree-set perfect match: "
          f"{sum(1 for r in results if r['n_o_only']==0 and r['n_b_only']==0)}"
          f"/{len(results)}")

    sqrt_n = (1.0 / N_SEEDS) ** 0.5
    print(f"  MC-noise floor (1/√N): {sqrt_n:.4f}")
    print(f"  cases TV(tree) > 5× MC floor ({5*sqrt_n:.3f}): "
          f"{sum(1 for tv in tvs if tv > 5*sqrt_n)}/{len(tvs)}")
    print(f"  cases TV(tree) > 10× MC floor ({10*sqrt_n:.3f}): "
          f"{sum(1 for tv in tvs if tv > 10*sqrt_n)}/{len(tvs)}")

    # Detail: show top disagreement cases
    if high_tv_cases:
        print("\n========== HIGH-TV CASES (TV > 5× MC floor) ==========")
        high_tv_cases.sort(key=lambda x: -x["tv_tree"])
        for case in high_tv_cases[:5]:
            print(f"\n--- fi={case['fi']} pivot={case['pivot']} "
                  f"TV(tree)={case['tv_tree']:.4f} "
                  f"TV(lp)={case['tv_lp']:.4f} "
                  f"TV_struct={case['tv_structural']:.4f} ---")
            print(f"  OpenBT lp distribution:")
            for lp, n in sorted(case['o_lp_dist'].items()):
                print(f"    {lp:>8.4f}: {n}")
            print(f"  Bartz lp distribution:")
            for lp, n in sorted(case['b_lp_dist'].items()):
                print(f"    {lp:>8.4f}: {n}")
            o_keys = set(case['o_tree_dist'])
            b_keys = set(case['b_tree_dist'])
            print(f"  Trees in OpenBT but NOT bartz: {len(o_keys - b_keys)}")
            for t in sorted(o_keys - b_keys)[:3]:
                print(f"    o={case['o_tree_dist'][t]:>4}  {t[:70]}")
            print(f"  Trees in bartz but NOT OpenBT: {len(b_keys - o_keys)}")
            for t in sorted(b_keys - o_keys)[:3]:
                print(f"    b={case['b_tree_dist'][t]:>4}  {t[:70]}")


if __name__ == "__main__":
    main()
