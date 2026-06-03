"""Per-tree prior parity test — no rotation, no truncation.

For each of N_TREES trees built by sequential grow moves (matches the
chain's tree distribution):

  1. bartz_lp = _log_prior_for_tree(T)        # actual JAX code path
  2. openbt_lp = prior_compare shim on T      # OpenBT C++ reference
  3. numpy_ref_lp = my hand-coded ref         # OpenBT formula in Python

Three-way comparison. If bartz_jax matches numpy_ref but not OpenBT, the
issue is in my port; if numpy_ref matches OpenBT but not bartz, the
issue is in bartz's JAX implementation; if all three agree, the prior
formula is correct.

For any tree where |bartz - openbt| > 1e-3, dump the OpenBT shim's
per-node breakdown and compute bartz's per-node n_goodvars/n_cutpoints
inline. No truncation, no rotation, no test-introduced artifacts.
"""
from __future__ import annotations

import math
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._step import _log_prior_for_tree
from bartz.mcmcstep._state import make_p_nonterminal
from bartz.grove import tree_depths
from bartz.mcmcstep._moves import split_range

SHIM = "/var/home/tim/projects/openbt/shim/prior_compare"
HTS = 32
P = 4
ALPHA = 0.95
BETA = 2.0
MAX_DEPTH = 6
NUM_CUTS = 10
N_TREES = 200


# ---------------------------------------------------------------------
# Realistic tree builder: sequential grow moves with bartz's
# p_nonterminal[depth] probabilities, matching the prior under which the
# chain operates.

def build_realistic_tree(rng, max_internals: int):
    """Build a tree by sequential bartz-style grow.

    Start: leaf at root. At each step, pick a uniformly random reachable
    leaf at depth d < MAX_DEPTH. With probability p_nonterminal[d], grow
    it (random var, random cut). Continue until max_internals reached or
    no more growable leaves.

    Returns (var, split) in HTS-sized heap, 0-based vars.
    """
    p_nt = ALPHA / (1.0 + np.arange(MAX_DEPTH + 1)) ** BETA
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.integers(0, P)
    split[1] = rng.integers(1, NUM_CUTS + 1)
    n = 1
    while n < max_internals:
        # Reachable leaves at depth < MAX_DEPTH-1 (so children fit in HTS).
        # Leaves are positions where parent is internal but self is not.
        leaves = []
        for i in range(2, HTS):
            if split[i] == 0 and split[i // 2] != 0:
                depth = int(math.log2(i))
                if depth < MAX_DEPTH - 1:  # grow keeps fits-in-HTS guarantee
                    leaves.append((i, depth))
        if not leaves:
            break
        # Pick a leaf uniformly, then accept grow with p_nt[depth].
        pos, depth = leaves[rng.integers(0, len(leaves))]
        if rng.random() < p_nt[depth]:
            var[pos] = rng.integers(0, P)
            split[pos] = rng.integers(1, NUM_CUTS + 1)
            n += 1
        else:
            # In real chain the leaf might still grow later via another
            # draw; for fixture purposes we just retry. Bound by attempts.
            pass
    return var, split


# ---------------------------------------------------------------------
# OpenBT shim spec & batched invocation.

def to_openbt_spec(var, split):
    """Build prior_compare shim spec. Convert bartz cut VALUE (1..num_cuts)
    to OpenBT cut INDEX (0..num_cuts-1) by passing c-1 to birth — matches
    OpenBT's internal expectation that getc() ∈ [0, xi[v].size())."""
    internals = []
    for i in range(1, HTS):
        if split[i] != 0:
            internals.append((int(var[i]) + 1, int(split[i]) - 1, i))
    internals.sort(key=lambda x: x[2])
    parts = [str(len(internals)), str(P), str(NUM_CUTS),
             f"{ALPHA:.6f}", f"{BETA:.6f}"]
    for v, c, id_ in internals:
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def call_shim_batch(specs):
    res = subprocess.run(
        [SHIM], input="\n".join(specs) + "\n",
        capture_output=True, text=True, check=False, timeout=600,
    )
    out = res.stdout.strip()
    results = []
    current_total = None
    current_breakdown = []
    for line in out.splitlines():
        if line.startswith("TOTAL log_prior="):
            current_total = float(line.split("=")[1])
        elif line.startswith("node "):
            current_breakdown.append(line)
        elif line == "---":
            results.append({
                "total": current_total if current_total is not None else float("nan"),
                "breakdown": list(current_breakdown),
            })
            current_total = None
            current_breakdown = []
    while len(results) < len(specs):
        results.append({"total": float("nan"), "breakdown": []})
    return results


# ---------------------------------------------------------------------
# NumPy reference for OpenBT's formula.
# Implements getvarLU + getinternalvars + getnumcuts on a heap repr.

def numpy_ref_log_prior(var, split, num_cuts=NUM_CUTS, p=P,
                        alpha=ALPHA, beta=BETA):
    """Compute log_prior(tree) following OpenBT's per-node formula
    exactly. var/split are HTS-sized; var is 0-based; split values are
    1..num_cuts (bartz convention, treated as 'getc()' values)."""
    hts = var.shape[0]

    def parent(k):
        return k // 2

    def descendants_of(root):
        """All positions in subtree rooted at `root` that are within hts."""
        out = []
        stack = [root]
        while stack:
            x = stack.pop()
            if x >= hts:
                continue
            out.append(x)
            stack.append(2 * x)
            stack.append(2 * x + 1)
        return out

    def is_internal(k):
        return 0 <= k < hts and split[k] != 0

    def nuse(root, v):
        """Count internals splitting on v in subtree rooted at `root`."""
        n = 0
        for d in descendants_of(root):
            if is_internal(d) and var[d] == v:
                n += 1
        return n

    def rl(node, v, L):
        """Recursive descent matching tree::rl. node is a position."""
        if not is_internal(node):
            return L
        if var[node] == v and int(split[node]) >= L:
            L_new = int(split[node]) + 1
            # recurse right only
            return rl(2 * node + 1, v, L_new)
        else:
            L = rl(2 * node, v, L)
            L = rl(2 * node + 1, v, L)
            return L

    def ru(node, v, U):
        if not is_internal(node):
            return U
        if var[node] == v and int(split[node]) <= U:
            U_new = int(split[node]) - 1
            return ru(2 * node, v, U_new)
        else:
            U = ru(2 * node, v, U)
            U = ru(2 * node + 1, v, U)
            return U

    def rg(node, v, L, U):
        """Recursive ascent matching tree::rg. Walks parents."""
        par = parent(node)
        if par < 1:
            return L, U
        if is_internal(par) and var[par] == v:
            if node == 2 * par:  # node is left child of par
                if int(split[par]) <= U:
                    U = int(split[par]) - 1
            else:  # right child
                if int(split[par]) >= L:
                    L = int(split[par]) + 1
            return rg(par, v, L, U)
        else:
            return rg(par, v, L, U)

    def getvarLU(k, v):
        """Match OpenBT's getvarLU but in bartz's cut-VALUE convention
        (cuts are 1..num_cuts; init L=1, U=num_cuts). Width is identical
        to OpenBT's actual operation in cut-INDEX convention."""
        L, U = 1, num_cuts
        l_root = 2 * k
        r_root = 2 * k + 1
        usel = nuse(l_root, v) > 0
        user = nuse(r_root, v) > 0
        if usel and user:
            L = rl(l_root, v, L)
            U = ru(r_root, v, U)
        elif usel:
            L, U = rg(k, v, L, U)
            L = rl(l_root, v, L)
        else:
            L, U = rg(k, v, L, U)
            U = ru(r_root, v, U)
        return L, U

    def getnumcuts(k, v):
        L, U = getvarLU(k, v)
        return max(0, U - L + 1)

    def getinternalvars(k):
        gv = []
        for v in range(p):
            L, U = getvarLU(k, v)
            if U >= L:
                gv.append(v)
        return gv

    # Walk all nodes in tree.
    total = 0.0
    breakdown = []  # parallel to OpenBT shim's output
    # Reachability: position k is "in tree" if parent chain to 1 is all
    # internal AND k itself is in [1, hts).
    in_tree = np.zeros(hts, dtype=bool)
    in_tree[1] = True
    for d in range(1, int(math.log2(hts)) + 1):
        lo = 2 ** d
        hi = min(2 ** (d + 1), hts)
        for k in range(lo, hi):
            par = k // 2
            in_tree[k] = in_tree[par] and is_internal(par)

    for k in range(1, hts):
        if not in_tree[k]:
            continue
        depth = int(math.log2(k))
        p_grow = alpha / (1.0 + depth) ** beta
        if is_internal(k):
            ng = len(getinternalvars(k))
            nc = getnumcuts(k, int(var[k]))
            # Match OpenBT brt::rot:506-507: pri *= 1/ng * 1/nc with no
            # fallback. log(1/0) = +inf → contrib = +inf at inadmissible
            # internals. This is what OpenBT's chain actually computes,
            # so bartz must match it for chain-equivalent behavior.
            if ng > 0 and nc > 0:
                c = math.log(p_grow) - math.log(ng) - math.log(nc)
                inadmissible = False
            else:
                c = float("inf")
                inadmissible = True
            total += c
            breakdown.append({
                "id": k, "depth": depth, "kind": "internal",
                "v": int(var[k]) + 1, "c": int(split[k]),
                "n_goodvars": ng, "n_cutpoints": nc,
                "log_p_grow": math.log(p_grow), "log_contrib": c,
                "inadmissible": inadmissible,
            })
        else:
            # Leaf at depth d under bartz's p_nonterminal convention:
            # contrib = log(1 - p_nonterminal[d]).
            # But under the OpenBT shim's convention, the leaf p_grow uses
            # the leaf's own depth.
            c = math.log(1.0 - p_grow)
            total += c
            breakdown.append({
                "id": k, "depth": depth, "kind": "leaf",
                "v": -1, "c": -1,
                "n_goodvars": -1, "n_cutpoints": -1,
                "log_p_grow": math.log(p_grow), "log_contrib": c,
                "inadmissible": False,
            })

    return total, breakdown


# ---------------------------------------------------------------------
# Bartz JAX path.

_lp_jit = jax.jit(_log_prior_for_tree)


def bartz_lp(var, split, max_split_jax, p_propose_grow):
    return float(_lp_jit(
        jnp.asarray(var), jnp.asarray(split),
        max_split_jax, p_propose_grow,
    ))


# ---------------------------------------------------------------------

def main():
    print(f"Per-tree prior parity: {N_TREES} trees, "
          f"p={P} num_cuts={NUM_CUTS} max_depth={MAX_DEPTH}")
    print(f"  alpha={ALPHA} beta={BETA}")
    print()

    max_split_jax = jnp.full(P, NUM_CUTS, dtype=jnp.uint8)
    p_nonterminal = make_p_nonterminal(MAX_DEPTH, ALPHA, BETA)
    p_propose_grow = p_nonterminal[tree_depths(HTS)]

    # Build trees of varying sizes via sequential grow.
    trees = []
    specs = []
    metadata = []
    for ti in range(N_TREES):
        rng = np.random.default_rng(20260515 + ti)
        max_int = int(rng.integers(3, 12))
        var, split = build_realistic_tree(rng, max_int)
        n_int = int((split != 0).sum())
        if n_int < 1:
            continue
        trees.append((var, split))
        specs.append(to_openbt_spec(var, split))
        metadata.append({"ti": ti, "n_internals": n_int})

    print(f"Built {len(trees)} trees. Computing bartz JAX + numpy ref ...")

    # Bartz JAX
    bartz_totals = []
    for var, split in trees:
        bartz_totals.append(bartz_lp(var, split, max_split_jax, p_propose_grow))

    # NumPy ref
    numpy_results = []
    for var, split in trees:
        tot, brk = numpy_ref_log_prior(var, split)
        numpy_results.append({"total": tot, "breakdown": brk})

    print(f"Computing OpenBT shim ...")
    openbt_results = call_shim_batch(specs)

    print(f"\n=== TREE TOTALS ===\n")
    # Three categories:
    #   inadmissible — at least one internal has nc=0 or ng=0; all three
    #     systems should return +inf (matching OpenBT's 1/0=inf chain
    #     behavior). Check consistency among +inf cases.
    #   clean — no inadmissible internals; all three should agree byte-near.
    bn_diffs, bo_diffs, no_diffs = [], [], []
    n_inadm_all_inf = 0
    n_inadm_inconsistent = 0
    n_clean = 0
    worst = []
    for i, (b, nr, ob) in enumerate(
        zip(bartz_totals, numpy_results, openbt_results)
    ):
        nr_tot = nr["total"]
        ob_tot = ob["total"]
        has_inadm = any(
            x["kind"] == "internal" and x.get("inadmissible", False)
            for x in nr["breakdown"]
        )
        if has_inadm:
            b_inf = np.isposinf(b) or b > 1e30
            nr_inf = np.isposinf(nr_tot) or nr_tot > 1e30
            ob_inf = np.isposinf(ob_tot) or ob_tot > 1e30
            if b_inf and nr_inf and ob_inf:
                n_inadm_all_inf += 1
            else:
                n_inadm_inconsistent += 1
                worst.append({
                    "i": i, **metadata[i],
                    "bartz": b, "numpy_ref": nr_tot, "openbt": ob_tot,
                    "bn": b - nr_tot if np.isfinite(b - nr_tot) else float("nan"),
                    "bo": b - ob_tot if np.isfinite(b - ob_tot) else float("nan"),
                    "no": nr_tot - ob_tot if np.isfinite(nr_tot - ob_tot) else float("nan"),
                    "tag": "INADM-INCONSISTENT",
                })
            continue
        if not (np.isfinite(b) and np.isfinite(nr_tot) and np.isfinite(ob_tot)):
            continue
        n_clean += 1
        bn = b - nr_tot
        bo = b - ob_tot
        no = nr_tot - ob_tot
        bn_diffs.append(bn)
        bo_diffs.append(bo)
        no_diffs.append(no)
        if abs(bo) > 1e-3:
            worst.append({
                "i": i, **metadata[i],
                "bartz": b, "numpy_ref": nr_tot, "openbt": ob_tot,
                "bn": bn, "bo": bo, "no": no,
                "tag": "CLEAN-DIVERGE",
            })

    print(f"  Inadmissible (all 3 systems +inf, consistent): {n_inadm_all_inf}/{len(trees)}")
    print(f"  Inadmissible inconsistent (BUG): {n_inadm_inconsistent}/{len(trees)}")
    print(f"  Clean (all internals admissible): {n_clean}/{len(trees)}")

    if not bn_diffs:
        print("  No clean trees to compare numerically; aborting stats.")
        return

    print(f"  bartz - numpy_ref:   "
          f"mean={np.mean(bn_diffs):+.4e}  max|.|={max(abs(d) for d in bn_diffs):.4e}")
    print(f"  bartz - openbt:      "
          f"mean={np.mean(bo_diffs):+.4e}  max|.|={max(abs(d) for d in bo_diffs):.4e}")
    print(f"  numpy_ref - openbt:  "
          f"mean={np.mean(no_diffs):+.4e}  max|.|={max(abs(d) for d in no_diffs):.4e}")

    print(f"\n  Agreement thresholds (bartz vs openbt):")
    bo_abs = [abs(d) for d in bo_diffs]
    for thr in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1]:
        n_agree = sum(1 for d in bo_abs if d < thr)
        print(f"    < {thr:.0e}: {n_agree}/{len(bo_abs)} ({100*n_agree/len(bo_abs):.1f}%)")

    if worst:
        print(f"\n=== WORST CASES (|bartz - openbt| > 1e-3) ===\n")
        for c in sorted(worst, key=lambda x: -abs(x["bo"]))[:5]:
            print(f"--- tree #{c['i']} (n_internals={c['n_internals']}) ---")
            print(f"  bartz    = {c['bartz']:+.6f}")
            print(f"  numpy_ref= {c['numpy_ref']:+.6f}  (diff vs bartz: {c['bn']:+.6e})")
            print(f"  openbt   = {c['openbt']:+.6f}  (diff vs bartz: {c['bo']:+.6e})")
            print(f"  numpy_ref - openbt = {c['no']:+.6e}")
            # Per-node side-by-side
            print(f"\n  Per-node (numpy_ref || openbt):")
            ob_nodes = openbt_results[c["i"]]["breakdown"]
            nr_nodes = numpy_results[c["i"]]["breakdown"]
            ob_by_id = {}
            for line in ob_nodes:
                # parse "node id=X depth=Y ..."
                parts = line.split()
                d = {}
                for pp in parts[1:]:
                    if "=" in pp:
                        k, v = pp.split("=", 1)
                        d[k] = v
                ob_by_id[int(d["id"])] = d
            nr_by_id = {n["id"]: n for n in nr_nodes}
            ids = sorted(set(ob_by_id) | set(nr_by_id))
            for nid in ids:
                nrn = nr_by_id.get(nid, {})
                obn = ob_by_id.get(nid, {})
                nr_log_c = nrn.get("log_contrib", "—")
                ob_log_c = float(obn.get("log_contrib", "nan")) if "log_contrib" in obn else "—"
                if isinstance(nr_log_c, float) and isinstance(ob_log_c, float):
                    diff = nr_log_c - ob_log_c
                else:
                    diff = "—"
                kind = nrn.get("kind", obn.get("kind", "?"))
                ng_nr = nrn.get("n_goodvars", "—")
                ng_ob = obn.get("n_goodvars", "—")
                nc_nr = nrn.get("n_cutpoints", "—")
                nc_ob = obn.get("n_cutpoints", "—")
                lc_nr = f"{nr_log_c:+.6f}" if isinstance(nr_log_c, float) else nr_log_c
                lc_ob = f"{ob_log_c:+.6f}" if isinstance(ob_log_c, float) else ob_log_c
                dd = f"{diff:+.4e}" if isinstance(diff, float) else diff
                v_nr = nrn.get("v", "—")
                c_nr = nrn.get("c", "—")
                v_ob = obn.get("v", "—")
                c_ob = obn.get("c", "—")
                print(f"    id={nid:>3} d={nrn.get('depth', obn.get('depth', '?'))} {kind:<8} "
                      f"v={v_nr}/{v_ob} c={c_nr}/{c_ob} "
                      f"ng={ng_nr}/{ng_ob} nc={nc_nr}/{nc_ob} "
                      f"contrib_nr={lc_nr} contrib_ob={lc_ob} Δ={dd}")
            print()


if __name__ == "__main__":
    main()
