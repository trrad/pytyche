"""Systematic bartz-vs-OpenBT rotation comparison sweep.

For each valid d=3 / d=4 topology and each rotatable pivot, run rotation
through both implementations on the SAME input. Catalog disagreements:

  - allowed flag (does either reject for reasons the other doesn't?)
  - n_rot_T, n_rot_Tp (do they count rotatable nodes the same?)
  - nws / nwm mergecount values (do they enumerate merge alternatives
    the same way?)
  - log_proposal (the proposal ratio, including merge-count terms)
  - Post-rotation tree structure (do they end up with structurally
    equivalent trees, modulo RNG-protocol-driven specific merge choice?)

Run from /var/home/tim/projects/bartz-ref:
    PYTHONPATH=src python /tmp/bartz_vs_openbt_sweep.py
"""
from __future__ import annotations

import itertools
import math
import subprocess
import sys
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._rotate import _rotate_at_pivot  # noqa: E402


SHIM = "/var/home/tim/projects/openbt/shim/rot_compare"


def enumerate_topologies(hts: int):
    """Yield valid binary-tree topologies as tuples of (length hts) 0/1."""
    max_node = hts - 1
    for bits in itertools.product([0, 1], repeat=max_node):
        topo = [0] + list(bits)
        if topo[1] == 0:
            continue
        ok = True
        for i in range(1, hts):
            if topo[i] == 0:
                if 2 * i <= max_node and topo[2 * i] != 0:
                    ok = False
                    break
                if 2 * i + 1 <= max_node and topo[2 * i + 1] != 0:
                    ok = False
                    break
        if ok:
            yield tuple(topo)


def topo_to_arrays(topo, p: int = 4, split_val: int = 5):
    """Convert a topology bitmask to (var_tree, split_tree) arrays.
    Cycles var index from 1..p; uses constant split_val.
    """
    hts = len(topo)
    var = np.zeros(hts, dtype=np.uint8)
    split = np.zeros(hts, dtype=np.uint8)
    counter = itertools.cycle(range(1, p + 1))
    for i in range(1, hts):
        if topo[i]:
            var[i] = next(counter)
            split[i] = split_val
    return var, split


def topo_internal_positions(topo):
    """Heap positions where topo[i]=1, i>=2 (non-root internals)."""
    return [i for i in range(2, len(topo)) if topo[i]]


def normalize_tree_str(tree_str: str) -> str:
    """Drop `:leaf` entries from a tree-string. Internals only."""
    parts = tree_str.split(",")
    keep = [p for p in parts if ":leaf" not in p]
    return ",".join(keep)


def parse_shim_line(line: str) -> dict:
    """Parse a shim output line `k1=v1 k2=v2 ... tree=1:..,2:..`.
    Returns a dict; numeric values parsed as int or float."""
    out = {}
    if "reason=" in line:
        # error case (birth_failed, no_pivot, root)
        parts = line.strip().split()
        for p in parts:
            if "=" in p:
                k, v = p.split("=", 1)
                out[k] = v
        return out
    parts = line.strip().split()
    for p in parts:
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


def call_shim_batch(specs: list) -> list:
    """Send N fixture specs to shim, parse output."""
    stdin = "\n".join(specs) + "\n"
    res = subprocess.run([SHIM], input=stdin, capture_output=True,
                         text=True, check=False, timeout=60)
    if res.returncode != 0:
        print(f"shim exit {res.returncode}\n{res.stderr}", file=sys.stderr)
        sys.exit(1)
    return [parse_shim_line(line) for line in res.stdout.strip().splitlines()]


def topo_to_spec(topo, pivot: int, rng_seed: int = 0) -> str:
    """Build a single-line spec for the shim.
    Format: N pivot seed v1 c1 id1 v2 c2 id2 ...
    Internals listed in BFS order so birth() works.
    """
    parts = []
    counter = itertools.cycle(range(1, 5))
    internals = []
    for id_ in range(1, len(topo)):
        if topo[id_]:
            v = next(counter)
            internals.append((v, 5, id_))
    parts.append(str(len(internals)))
    parts.append(str(pivot))
    parts.append(str(rng_seed))
    for v, c, id_ in internals:
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def bartz_to_dict(new_var, new_split, log_ratio, allowed, n_rot_T, n_rot_Tp):
    """Build a comparable dict from bartz outputs."""
    return {
        "allowed": int(bool(allowed)),
        "log_proposal": float(log_ratio),
        "n_rot_T": n_rot_T,
        "n_rot_Tp": n_rot_Tp,
        "tree": tree_to_str(new_var, new_split),
    }


def tree_to_str(var, split):
    """Format heap-encoded tree as `1:v1c5,2:v2c3,...` — INTERNALS ONLY.
    Leaves are implicit. Normalizes rendering so bartz's heap (which has
    leaf slots at all depths) matches OpenBT's pointer view (which only
    has actual nodes).
    """
    var_np = np.asarray(var)
    split_np = np.asarray(split)
    out = []
    for i in range(1, len(var_np)):
        if split_np[i]:
            out.append(f"{i}:v{int(var_np[i])}c{int(split_np[i])}")
    return ",".join(out)


@dataclass
class Disagreement:
    fixture: str
    field: str
    bartz_val: object
    openbt_val: object


def compare_fixture(topo, pivot, hts, p=4, split_val=5, rng_seed=0):
    """Run one (topo, pivot, seed) through both implementations.
    Return list of Disagreement entries (empty if they agree)."""
    var, split = topo_to_arrays(topo, p=p, split_val=split_val)
    # Use the SAME var/split mapping for both. shim uses cycling, bartz too.
    max_split = jnp.full(p, 10, dtype=jnp.uint8)
    new_var_b, new_split_b, log_ratio_b, allowed_b, _ = _rotate_at_pivot(
        jnp.asarray(var), jnp.asarray(split), pivot, max_split, rng_seed=rng_seed,
    )
    n_rot_T = int(np.sum((split[1:] != 0) & (np.arange(1, hts) >= 2)))
    new_split_b_np = np.asarray(new_split_b)
    n_rot_Tp = int(np.sum((new_split_b_np[1:] != 0) & (np.arange(1, hts) >= 2)))

    bartz_out = bartz_to_dict(new_var_b, new_split_b, log_ratio_b, allowed_b,
                              n_rot_T, n_rot_Tp)

    spec = topo_to_spec(topo, pivot, rng_seed)
    openbt = call_shim_batch([spec])[0]

    diffs = []
    fixture_id = f"topo={topo}, pivot={pivot}"
    # Allowed comparison
    if "reason" in openbt:
        # OpenBT errored — usually due to invalid spec. Skip.
        return None
    if int(openbt.get("allowed", 0)) != bartz_out["allowed"]:
        diffs.append(Disagreement(
            fixture_id, "allowed", bartz_out["allowed"], openbt["allowed"]))
    # only check numbers if both allowed
    if openbt.get("allowed") == 1 and bartz_out["allowed"] == 1:
        for field in ("n_rot_T", "n_rot_Tp"):
            if int(openbt.get(field, -1)) != bartz_out[field]:
                diffs.append(Disagreement(
                    fixture_id, field, bartz_out[field], openbt[field]))
        # log_proposal comparison with tolerance
        lpb = bartz_out["log_proposal"]
        lpo = float(openbt.get("log_proposal", 0.0))
        if not math.isclose(lpb, lpo, abs_tol=1e-4):
            diffs.append(Disagreement(
                fixture_id, "log_proposal", round(lpb, 4), round(lpo, 4)))
        # tree comparison — internals only, leaves implicit
        bt_internals = normalize_tree_str(bartz_out["tree"])
        ot_internals = normalize_tree_str(openbt.get("tree", ""))
        if bt_internals != ot_internals:
            # Trees differ — could be RNG-protocol or real
            diffs.append(Disagreement(
                fixture_id, "tree",
                bt_internals[:120],
                ot_internals[:120]))
    return diffs


def main():
    N_SEEDS = 8
    seeds = list(range(N_SEEDS))

    # Aggregated per-(topo, pivot) stats
    fixture_stats = []  # list of dicts: bartz_allow_rate, openbt_allow_rate, ...
    n_skip = 0
    structural_disagree = []  # cases where n_rot_Tp differs (RNG-independent)

    for hts in (8,):
        topos = list(enumerate_topologies(hts))
        n_fixtures = 0
        for topo in topos:
            for pivot in topo_internal_positions(topo):
                if sum(topo) < 2:
                    continue
                n_fixtures += 1
                bartz_results = []
                openbt_results = []
                for seed in seeds:
                    try:
                        # Reuse compare_fixture for consistency
                        var, split = topo_to_arrays(topo)
                        max_split = jnp.full(4, 10, dtype=jnp.uint8)
                        new_var_b, new_split_b, lr_b, ok_b, _ = _rotate_at_pivot(
                            jnp.asarray(var), jnp.asarray(split), pivot,
                            max_split, rng_seed=seed,
                        )
                        bartz_results.append({
                            "allowed": int(bool(ok_b)),
                            "log_proposal": float(lr_b),
                            "tree": normalize_tree_str(tree_to_str(new_var_b, new_split_b)),
                        })
                        spec = topo_to_spec(topo, pivot, seed)
                        out = call_shim_batch([spec])[0]
                        if "reason" in out:
                            openbt_results.append(None)
                            continue
                        openbt_results.append({
                            "allowed": int(out.get("allowed", 0)),
                            "log_proposal": float(out.get("log_proposal", 0.0)),
                            "tree": normalize_tree_str(out.get("tree", "")),
                            "n_rot_T": int(out.get("n_rot_T", 0)),
                            "n_rot_Tp": int(out.get("n_rot_Tp", 0)),
                        })
                    except subprocess.TimeoutExpired:
                        bartz_results.append(None)
                        openbt_results.append(None)
                if any(o is None for o in openbt_results):
                    n_skip += 1
                    continue
                fixture_id = f"topo={topo}, pivot={pivot}"
                # Aggregate
                bartz_allow_rate = np.mean([r["allowed"] for r in bartz_results])
                openbt_allow_rate = np.mean([r["allowed"] for r in openbt_results])
                # Set of distinct trees over seeds (when allowed)
                bartz_trees = {r["tree"] for r, b in zip(bartz_results, bartz_results)
                               if r["allowed"]}
                openbt_trees = {r["tree"] for r in openbt_results if r["allowed"]}
                # log_proposal value when allowed
                bartz_lp = {round(r["log_proposal"], 4) for r in bartz_results
                            if r["allowed"]}
                openbt_lp = {round(r["log_proposal"], 4) for r in openbt_results
                             if r["allowed"]}
                # n_rot_Tp varies with RNG too, since merge outcomes change topology
                openbt_n_rot_tp = {r["n_rot_Tp"] for r in openbt_results
                                   if r["allowed"]}
                fixture_stats.append({
                    "id": fixture_id,
                    "n_internals": sum(topo),
                    "bartz_allow_rate": bartz_allow_rate,
                    "openbt_allow_rate": openbt_allow_rate,
                    "allow_rate_delta": bartz_allow_rate - openbt_allow_rate,
                    "bartz_n_distinct_trees": len(bartz_trees),
                    "openbt_n_distinct_trees": len(openbt_trees),
                    "bartz_trees": bartz_trees,
                    "openbt_trees": openbt_trees,
                    "bartz_lp_values": bartz_lp,
                    "openbt_lp_values": openbt_lp,
                    "openbt_n_rot_tp_values": openbt_n_rot_tp,
                })

    print(f"\nTotal fixtures: {n_fixtures}, skipped: {n_skip}, "
          f"analyzed: {len(fixture_stats)}, seeds per fixture: {N_SEEDS}")

    # Classify
    allow_match = []          # allow rate matches within tolerance
    allow_mismatch = []        # allow rate diverges
    for f in fixture_stats:
        d = abs(f["allow_rate_delta"])
        if d <= 1.0 / N_SEEDS / 2:    # within ½ a seed of each other
            allow_match.append(f)
        else:
            allow_mismatch.append(f)
    print(f"\nallowed-rate match (within 1/(2N) tolerance): {len(allow_match)}")
    print(f"allowed-rate MISMATCH (real bug suspect):       {len(allow_mismatch)}")

    print("\n--- top 10 allowed-rate mismatches (biggest delta) ---")
    allow_mismatch.sort(key=lambda f: -abs(f["allow_rate_delta"]))
    for f in allow_mismatch[:10]:
        print(f"  {f['id']}")
        print(f"    bartz allow: {f['bartz_allow_rate']:.3f}, "
              f"openbt allow: {f['openbt_allow_rate']:.3f}, "
              f"delta: {f['allow_rate_delta']:+.3f}")

    # Classify each mismatch: overflow (bartz strict due to hts), or other.
    # Heuristic: for left-child pivots, overflow when sibling has internal
    # substructure that would need a heap slot at depth pivot_depth+1+k
    # exceeding hts.
    def pivot_depth(p):
        d = 1
        while (1 << d) <= p:
            d += 1
        return d

    def sibling_internal_depth(topo, sib_pos, hts):
        """Internal-depth k of subtree rooted at sib_pos. 0 if leaf."""
        max_k = 0
        # BFS over descendants of sib_pos within hts
        queue = [(sib_pos, 0)]
        while queue:
            pos, dist = queue.pop(0)
            if pos >= hts or topo[pos] == 0:
                continue
            max_k = max(max_k, dist)
            queue.append((2 * pos, dist + 1))
            queue.append((2 * pos + 1, dist + 1))
        return max_k

    def is_overflow_regime(topo, pivot, hts):
        """Return True if bartz's overflow check would fire on this fixture."""
        # d such that hts = 2**(d-1)
        d_max = 0
        while (1 << d_max) < hts:
            d_max += 1
        # d_max satisfies hts = 2**d_max, so internal max depth = d_max.
        # (var_tree positions 1..hts-1 are at depths 1..d_max.)
        pd = pivot_depth(pivot)
        parent = pivot // 2
        if pivot == 2 * parent:
            sib_pos = 2 * parent + 1
        else:
            sib_pos = 2 * parent
        # sibling's internal-depth: distance from sib_pos to its deepest
        # internal descendant.
        k = sibling_internal_depth(topo, sib_pos, hts)
        # Overflow when pivot_depth > d_max - k - 1 (intermediate at depth
        # pivot_depth + 1 + k must fit; positions at depth d_max are leaves
        # only — internal slots are at depths 1..d_max-1).
        # Actually with hts=2**(d-1), internal slots are positions 1..hts-1
        # at depths 1..d-1. Sibling-copy at depth pivot_depth+1, its
        # descendants at depth pivot_depth+1+i for i=0..k. For internal
        # storage, need pivot_depth+1+k <= d-1, i.e., pd > d-k-2 → overflow.
        return pd > d_max - k - 1

    # Classify each mismatch
    overflow_count = 0
    nonoverflow_mismatches = []
    for f in allow_mismatch:
        topo = eval(f["id"].split(", pivot=")[0].replace("topo=", ""))
        pivot = int(f["id"].split("pivot=")[1])
        if is_overflow_regime(topo, pivot, 8):
            overflow_count += 1
        else:
            nonoverflow_mismatches.append(f)

    print(f"\n=== Mismatch classification ===")
    print(f"  Total mismatches:                       {len(allow_mismatch)}")
    print(f"  Predicted overflow regime (bartz strict): {overflow_count}")
    print(f"  NOT overflow regime (other cause):        {len(nonoverflow_mismatches)}")

    if nonoverflow_mismatches:
        print(f"\n=== Non-overflow mismatches (need investigation) ===")
        nonoverflow_mismatches.sort(key=lambda f: -abs(f["allow_rate_delta"]))
        for f in nonoverflow_mismatches[:20]:
            print(f"  {f['id']}: bartz={f['bartz_allow_rate']:.2f}, "
                  f"openbt={f['openbt_allow_rate']:.2f}, "
                  f"delta={f['allow_rate_delta']:+.2f}")

    # tree-set comparison: do bartz and openbt produce the SAME SET of trees
    # across seeds? If they sample the same distribution uniformly, the sets
    # should match (modulo seed coverage of the alternatives).
    tree_set_mismatch = []
    for f in fixture_stats:
        if f["bartz_trees"] != f["openbt_trees"]:
            tree_set_mismatch.append(f)
    print(f"\ntree-set mismatch (allowed-output set differs): {len(tree_set_mismatch)} fixtures")

    # log_proposal value set comparison
    lp_mismatch = []
    for f in fixture_stats:
        if f["bartz_lp_values"] != f["openbt_lp_values"]:
            lp_mismatch.append(f)
    print(f"log_proposal value-set mismatch:                {len(lp_mismatch)} fixtures")
    print("\n--- top 10 log_proposal mismatches ---")
    for f in lp_mismatch[:10]:
        print(f"  {f['id']}")
        print(f"    bartz lp values:  {sorted(f['bartz_lp_values'])}")
        print(f"    openbt lp values: {sorted(f['openbt_lp_values'])}")


if __name__ == "__main__":
    main()
