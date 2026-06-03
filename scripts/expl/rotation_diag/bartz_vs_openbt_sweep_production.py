"""Per-rotation bartz vs OpenBT sweep at PRODUCTION hts=32 (d=6).

Samples random fixtures at production scale. For each fixture × each
rotatable pivot × multiple seeds, runs both implementations and
compares output structurally + numerically. Goal: quantify production-
relevant disagreements (i.e., not constrained to tiny-hts overflow
regime artifacts).
"""
from __future__ import annotations

import itertools
import math
import random as pyrand
import subprocess
import sys
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._rotate import _rotate_at_pivot  # noqa: E402

SHIM = "/var/home/tim/projects/openbt/shim/rot_compare"
HTS = 32  # d=6 production
P = 4    # number of variables (matches earlier sweep)


def gen_random_fixture(rng, n_internals):
    """Generate a random heap-encoded tree with n_internals internal nodes.

    Process: start with root, grow by random selection from the current
    set of leaves, repeat until n_internals reached. Ensures valid heap
    topology (no internal node with leaf parent).
    """
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.randint(1, P)
    split[1] = rng.randint(1, 9)
    internal_count = 1

    while internal_count < n_internals:
        # Find leaves that have a parent within hts and could be made internal
        # (parent must be internal already, and pos must be < hts).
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
    """Build shim input spec for a heap-encoded tree. Internals listed
    in BFS order so birth() works."""
    parts = []
    internals = []
    for id_ in range(1, HTS):
        if split[id_] != 0:
            internals.append((int(var[id_]), int(split[id_]), id_))
    # Sort by id (BFS) so parent before child
    internals.sort(key=lambda x: x[2])
    parts.append(str(len(internals)))
    parts.append(str(pivot))
    parts.append(str(rng_seed))
    for v, c, id_ in internals:
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def tree_to_str(var, split):
    """Internals-only tree representation."""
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
    if "reason=" in line:
        for p in line.strip().split():
            if "=" in p:
                k, v = p.split("=", 1)
                out[k] = v
        return out
    for p in line.strip().split():
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        if k == "tree":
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
        check=False, timeout=60,
    )
    if res.returncode != 0:
        return {"reason": f"shim_err_{res.returncode}"}
    out = res.stdout.strip()
    if not out:
        return {"reason": "empty"}
    return parse_shim_line(out)


def call_shim_batch(specs):
    """Send all specs in one subprocess call, parse all outputs."""
    if not specs:
        return []
    res = subprocess.run(
        [SHIM], input="\n".join(specs) + "\n",
        capture_output=True, text=True, check=False, timeout=600,
    )
    if res.returncode != 0:
        return [{"reason": f"shim_err_{res.returncode}"}] * len(specs)
    lines = res.stdout.strip().splitlines()
    if len(lines) != len(specs):
        # Some specs errored without output; pad with reason markers
        return [parse_shim_line(line) for line in lines] + [
            {"reason": "no_output"}
        ] * (len(specs) - len(lines))
    return [parse_shim_line(line) for line in lines]


def internal_positions(split):
    return [i for i in range(2, HTS) if split[i] != 0]


@dataclass
class Disagreement:
    fixture_idx: int
    pivot: int
    field: str
    bartz: object
    openbt: object


def main():
    rng = pyrand.Random(20260515)
    N_FIXTURES = 10000
    N_SEEDS = 4
    MAX_SAMPLES_PER_FIXTURE = 6

    print(f"Production-scale sweep: hts={HTS}, p={P}, "
          f"fixtures={N_FIXTURES}, seeds={N_SEEDS}")

    fixtures = []
    for _ in range(N_FIXTURES):
        n_internals = rng.randint(2, 12)
        var, split = gen_random_fixture(rng, n_internals)
        fixtures.append((var, split))

    # Build the full list of (fixture_idx, pivot, seed) work units
    work = []  # (fi, pivot, seed)
    for fi, (var, split) in enumerate(fixtures):
        pivots = internal_positions(split)
        if not pivots:
            continue
        if len(pivots) > MAX_SAMPLES_PER_FIXTURE:
            pivots = rng.sample(pivots, MAX_SAMPLES_PER_FIXTURE)
        for pivot in pivots:
            for seed in range(N_SEEDS):
                work.append((fi, pivot, seed))
    print(f"  total work units: {len(work)}")

    # Batch shim calls: send all specs in chunks of 1000
    print(f"  running OpenBT shim in batches...")
    openbt_results = []
    BATCH = 5000
    for batch_start in range(0, len(work), BATCH):
        batch = work[batch_start:batch_start + BATCH]
        specs = [topo_to_spec(fixtures[fi][0], fixtures[fi][1], pivot, seed)
                 for (fi, pivot, seed) in batch]
        outs = call_shim_batch(specs)
        openbt_results.extend(outs)
        print(f"    {batch_start + len(batch)}/{len(work)}")

    # Run bartz for all work units — VMAPPED so we do ONE batched GPU
    # kernel launch instead of 184k Python-side dispatches.
    import jax
    from bartz.mcmcstep._rotate import _rotate_at_pivot_jax
    print(f"  running bartz JAX rotation kernel (vmapped)...")
    max_split = jnp.full(P, 10, dtype=jnp.uint8)

    # Build batched inputs.
    n_work = len(work)
    var_batch = np.stack([fixtures[fi][0] for (fi, _, _) in work])
    split_batch = np.stack([fixtures[fi][1] for (fi, _, _) in work])
    pivot_batch = np.array([p for (_, p, _) in work], dtype=np.int32)
    seed_batch = np.array([s for (_, _, s) in work], dtype=np.uint32)

    from jax import random as jrand
    keys = jax.vmap(jrand.key)(jnp.asarray(seed_batch))

    rotate_vmap = jax.jit(jax.vmap(
        _rotate_at_pivot_jax,
        in_axes=(0, 0, 0, None, 0),
    ))

    print(f"    compiling + dispatching {n_work} rotations as one call...")
    nv, ns, lrs, oks, _ = rotate_vmap(
        jnp.asarray(var_batch),
        jnp.asarray(split_batch),
        jnp.asarray(pivot_batch),
        max_split,
        keys,
    )
    # Materialize back to numpy in one go
    nv_np = np.asarray(nv)
    ns_np = np.asarray(ns)
    lrs_np = np.asarray(lrs)
    oks_np = np.asarray(oks)
    print(f"    bartz vmap done.")

    bartz_results = []
    for i in range(n_work):
        bartz_results.append({
            "allowed": int(bool(oks_np[i])),
            "lp": round(float(lrs_np[i]), 4),
            "tree": normalize_tree_str(tree_to_str(nv_np[i], ns_np[i])),
        })

    # Aggregate per (fi, pivot)
    by_key = {}
    for (fi, pivot, seed), b, o in zip(work, bartz_results, openbt_results):
        key = (fi, pivot)
        if "reason" in o:
            by_key.setdefault(key, {"skip": True})
            continue
        by_key.setdefault(key, {"bartz": [], "openbt": []})
        if "skip" in by_key[key]:
            continue
        by_key[key]["bartz"].append(b)
        by_key[key]["openbt"].append({
            "allowed": int(o.get("allowed", 0)),
            "lp": round(float(o.get("log_proposal", 0)), 4),
            "tree": normalize_tree_str(o.get("tree", "")),
        })

    stats = {
        "total_calls": 0,
        "skipped_shim": 0,
        "allowed_agree": 0,
        "allowed_disagree": 0,
        "lp_disagree_when_both_allowed": 0,
        "tree_disagree_when_both_allowed": 0,
    }
    disagreements = []

    for (fi, pivot), d in by_key.items():
        if "skip" in d:
            stats["skipped_shim"] += 1
            continue
        stats["total_calls"] += 1
        b_allow = np.mean([o["allowed"] for o in d["bartz"]])
        o_allow = np.mean([o["allowed"] for o in d["openbt"]])
        if abs(b_allow - o_allow) <= 1.0 / N_SEEDS / 2:
            stats["allowed_agree"] += 1
        else:
            stats["allowed_disagree"] += 1
            disagreements.append(Disagreement(
                fi, pivot, "allowed_rate", b_allow, o_allow))

        b_lp = {o["lp"] for o in d["bartz"] if o["allowed"]}
        o_lp = {o["lp"] for o in d["openbt"] if o["allowed"]}
        b_trees = {o["tree"] for o in d["bartz"] if o["allowed"]}
        o_trees = {o["tree"] for o in d["openbt"] if o["allowed"]}
        if b_lp and o_lp:
            if b_lp != o_lp:
                stats["lp_disagree_when_both_allowed"] += 1
                disagreements.append(Disagreement(
                    fi, pivot, "lp_set",
                    sorted(b_lp), sorted(o_lp)))
            if b_trees != o_trees:
                stats["tree_disagree_when_both_allowed"] += 1
                disagreements.append(Disagreement(
                    fi, pivot, "tree_set",
                    sorted(b_trees)[0] if b_trees else "",
                    sorted(o_trees)[0] if o_trees else ""))

    print(f"\n=== Stats ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    n = stats["total_calls"]
    if n > 0:
        print(f"\n  allowed-rate agreement:    "
              f"{stats['allowed_agree']/n:.1%}")
        print(f"  allowed-rate disagreement: "
              f"{stats['allowed_disagree']/n:.1%}")
        print(f"  lp-disagree (both ok):     "
              f"{stats['lp_disagree_when_both_allowed']/n:.1%}")
        print(f"  tree-disagree (both ok):   "
              f"{stats['tree_disagree_when_both_allowed']/n:.1%}")

    # Show top disagreements by field
    by_field = {}
    for d in disagreements:
        by_field.setdefault(d.field, []).append(d)
    for f, ds in by_field.items():
        print(f"\n--- {f} ({len(ds)} cases) — first 5 ---")
        for d in ds[:5]:
            print(f"  fixture={d.fixture_idx}, pivot={d.pivot}")
            print(f"    bartz:  {d.bartz}")
            print(f"    openbt: {d.openbt}")


if __name__ == "__main__":
    main()
