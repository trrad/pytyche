"""Search for cases where OpenBT rejects but bartz allows.

Per Pratola §4 (lines 1159-1163), the rotation has an extra hardreject
when BOTH merge outputs are "non-trivial" — that is, both children of the
new root have rules differing from (v_p, c_p) in BOTH var AND cut.
OpenBT enforces this at brtmoves.cpp:418. Bartz currently doesn't.

We sweep random fixtures and seeds, run both implementations, and report
cases where bartz=allowed but openbt=rejected. For each, classify why
OpenBT rejected (which of: both-leaves, ancestor-inadmissible, overflow).
"""
from __future__ import annotations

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
N_FIXTURES = 500
N_SEEDS = 16
MAX_PIVOTS = 4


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
    return [parse_shim_line(line) for line in lines] + [
        {"reason": "no_output"}
    ] * (len(specs) - len(lines))


def main():
    rng = pyrand.Random(20260515)
    fixtures = []
    for _ in range(N_FIXTURES):
        n_int = rng.randint(2, 12)
        var, split = gen_random_fixture(rng, n_int)
        fixtures.append((var, split))

    work = []
    for fi, (var, split) in enumerate(fixtures):
        pivots = [i for i in range(2, HTS) if split[i] != 0]
        if not pivots:
            continue
        if len(pivots) > MAX_PIVOTS:
            pivots = rng.sample(pivots, MAX_PIVOTS)
        for pivot in pivots:
            for seed in range(N_SEEDS):
                work.append((fi, pivot, seed))
    print(f"total work units: {len(work)}")

    # Run OpenBT in batches
    print("running OpenBT shim...")
    openbt_results = []
    BATCH = 5000
    for start in range(0, len(work), BATCH):
        batch = work[start:start + BATCH]
        specs = [topo_to_spec(fixtures[fi][0], fixtures[fi][1], pivot, seed)
                 for (fi, pivot, seed) in batch]
        outs = call_shim_batch(specs)
        openbt_results.extend(outs)
        print(f"  {start + len(batch)}/{len(work)}")

    # Run bartz vmapped
    print("running bartz...")
    max_split = jnp.full(P, 10, dtype=jnp.uint8)
    var_batch = np.stack([fixtures[fi][0] for (fi, _, _) in work])
    split_batch = np.stack([fixtures[fi][1] for (fi, _, _) in work])
    pivot_batch = np.array([p for (_, p, _) in work], dtype=np.int32)
    seed_batch = np.array([s for (_, _, s) in work], dtype=np.uint32)
    keys = jax.vmap(jax.random.key)(jnp.asarray(seed_batch))
    rotate_vmap = jax.jit(jax.vmap(
        _rotate_at_pivot_jax, in_axes=(0, 0, 0, None, 0),
    ))
    nv, ns, lr, ok, _ = rotate_vmap(
        jnp.asarray(var_batch), jnp.asarray(split_batch),
        jnp.asarray(pivot_batch), max_split, keys,
    )
    nv_np = np.asarray(nv)
    ns_np = np.asarray(ns)
    ok_np = np.asarray(ok)

    # Find cases: bartz allowed=True, openbt allowed=False
    bartz_extra = []
    openbt_extra = []
    for i, ((fi, pivot, seed), o) in enumerate(zip(work, openbt_results)):
        bartz_ok = bool(ok_np[i])
        openbt_ok = bool(o.get("allowed", 0)) if "reason" not in o else False
        if bartz_ok and not openbt_ok and "reason" not in o:
            bartz_extra.append((i, fi, pivot, seed, o))
        elif not bartz_ok and openbt_ok:
            openbt_extra.append((i, fi, pivot, seed, o))

    print(f"\nbartz_allowed AND openbt_rejected:  {len(bartz_extra)}/{len(work)}")
    print(f"bartz_rejected AND openbt_allowed:  {len(openbt_extra)}/{len(work)}")

    # For each bartz_extra, classify why openbt rejected
    print(f"\n=== Cases where bartz allows but openbt rejects (first 20) ===")
    for (i, fi, pivot, seed, o) in bartz_extra[:20]:
        var, split = fixtures[fi]
        parent = pivot // 2
        v_p = int(var[parent]); c_p = int(split[parent])
        v_i = int(var[pivot]); c_i = int(split[pivot])

        # Inspect bartz post-rotation tree
        b_nv = nv_np[i]
        b_ns = ns_np[i]
        n_pos = 2 * parent if (pivot == 2 * parent) else 2 * parent + 1
        newt_pos = 2 * parent + 1 if (pivot == 2 * parent) else 2 * parent
        np_var = int(b_nv[n_pos]); np_split = int(b_ns[n_pos])
        nt_var = int(b_nv[newt_pos]); nt_split = int(b_ns[newt_pos])

        np_internal = np_split != 0
        nt_internal = nt_split != 0
        np_v_diff = (np_var != v_p) and (np_split != c_p)
        nt_v_diff = (nt_var != v_p) and (nt_split != c_p)
        anc_inadm = np_internal and nt_internal and np_v_diff and nt_v_diff

        print(f"\n  case fi={fi} pivot={pivot} seed={seed}")
        print(f"    v_p,c_p = ({v_p},{c_p}); v_i,c_i = ({v_i},{c_i})")
        print(f"    bartz post: pos[{n_pos}]={np_var},{np_split}  pos[{newt_pos}]={nt_var},{nt_split}")
        print(f"    is_internal: n_pos={np_internal} newt_pos={nt_internal}")
        print(f"    v_diff:      n_pos={np_v_diff}   newt_pos={nt_v_diff}")
        print(f"    ancestor_inadmissible_HARDREJECT_FIRES: {anc_inadm}")
        print(f"    openbt: allowed={o.get('allowed')} n_rot_T={o.get('n_rot_T')} "
              f"n_rot_Tp={o.get('n_rot_Tp')} nws=({o.get('nws1')},{o.get('nws2')}) "
              f"nwm=({o.get('nwm1')},{o.get('nwm2')}) tree={o.get('tree','')[:60]}...")


if __name__ == "__main__":
    main()
