"""Hand-built parity test: bartz _log_prior_for_tree vs OpenBT priold.

Test cases:
1. Simple root + two leaves (sanity baseline).
2. Root with descendant on same var (the suspected discrepancy case).
3. Root with descendant on DIFFERENT var (should agree).
4. Deeper tree with multiple same-var descendants.
"""
from __future__ import annotations

import subprocess
import sys

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._state import make_p_nonterminal
from bartz.mcmcstep._step import _log_prior_for_tree

SHIM = "/var/home/tim/projects/openbt/shim/prior_compare"
NUM_VARS = 3
NUM_CUTS = 10
ALPHA = 0.95
BETA = 2.0
MAX_DEPTH = 5
HTS = 2 ** (MAX_DEPTH - 1)  # 16


def to_spec(internals):
    """internals: list of (v, c, id) tuples (1-based v, 1-based c).
    OpenBT shim subtracts 1 from v internally."""
    parts = [str(len(internals)), str(NUM_VARS), str(NUM_CUTS),
             str(ALPHA), str(BETA)]
    for v, c, id_ in sorted(internals, key=lambda x: x[2]):
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def to_heap(internals):
    """internals: list of (v, c, id) → (var_tree, split_tree) arrays.
    Convert 1-based spec v to 0-based bartz var_tree."""
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    for v, c, id_ in internals:
        var[id_] = v - 1  # 1-based spec → 0-based bartz
        split[id_] = c
    return var, split


def call_openbt(spec):
    res = subprocess.run(
        [SHIM], input=spec + "\n", capture_output=True, text=True,
        check=False, timeout=10,
    )
    out = res.stdout.strip().splitlines()
    total = None
    nodes = []
    for line in out:
        if line.startswith("TOTAL"):
            total = float(line.split("=")[1])
        elif line.startswith("node"):
            d = {}
            for part in line.split():
                if "=" in part:
                    k, v = part.split("=", 1)
                    try: d[k] = int(v)
                    except ValueError:
                        try: d[k] = float(v)
                        except ValueError: d[k] = v
            nodes.append(d)
    return total, nodes


def call_bartz(internals):
    var, split = to_heap(internals)
    max_split = jnp.full(NUM_VARS, NUM_CUTS, dtype=jnp.uint8)
    p_nonterminal = make_p_nonterminal(MAX_DEPTH, ALPHA, BETA)
    # p_propose_grow has length tree_size_split = HTS
    from bartz.grove import tree_depths
    p_propose_grow = p_nonterminal[tree_depths(HTS)]
    val = _log_prior_for_tree(
        jnp.asarray(var), jnp.asarray(split), max_split, p_propose_grow,
    )
    return float(val)


def run_case(name, internals):
    print(f"\n=== {name} ===")
    print(f"  internals: {internals}")
    spec = to_spec(internals)
    openbt_total, openbt_nodes = call_openbt(spec)
    bartz_total = call_bartz(internals)
    diff = bartz_total - openbt_total
    print(f"  OpenBT log_prior = {openbt_total:.6f}")
    print(f"  Bartz  log_prior = {bartz_total:.6f}")
    print(f"  diff (bartz - openbt) = {diff:+.6f}")
    if abs(diff) < 1e-4:
        print(f"  ✓ AGREE")
    else:
        print(f"  ✗ DISAGREE")
    print(f"  OpenBT per-node breakdown:")
    for n in openbt_nodes:
        print(f"    id={n['id']:>2} depth={n['depth']} kind={n['kind']:<8} "
              f"v={n['v']:<3} c={n['c']:<3} n_goodvars={n['n_goodvars']:<3} "
              f"n_cutpoints={n['n_cutpoints']:<3} contrib={n['log_contrib']:+.4f}")


# Case 1: simple root + two leaves, no descendants on same var
# Tree: 1 (v=1, c=5, depth 0); leaves at 2, 3
run_case("Case 1 — root with two leaves (no descendants)",
         [(1, 5, 1)])

# Case 2: root + child on SAME var (descendant constraint matters)
# Tree:
#   1 (v=1, c=5, depth 0)
#   2 (v=1, c=3, depth 1) — left child, SAME VAR as root
#   3 leaf
#   4, 5 leaves
run_case("Case 2 — root + LEFT child on SAME var",
         [(1, 5, 1), (1, 3, 2)])

# Case 3: root + child on DIFFERENT var (should agree)
# Tree:
#   1 (v=1, c=5, depth 0)
#   2 (v=2, c=3, depth 1) — left child, DIFFERENT var
#   ...
run_case("Case 3 — root + LEFT child on DIFFERENT var",
         [(1, 5, 1), (2, 3, 2)])

# Case 4: root + same-var descendants on BOTH sides
# Tree:
#   1 (v=1, c=5, depth 0)
#   2 (v=1, c=3, depth 1)
#   3 (v=1, c=7, depth 1)
run_case("Case 4 — root + BOTH children on SAME var (descendants on both sides)",
         [(1, 5, 1), (1, 3, 2), (1, 7, 3)])

# Case 5: deeper tree with mixed same-var descendants
run_case("Case 5 — deeper mixed tree",
         [(1, 5, 1), (1, 3, 2), (2, 4, 3), (1, 2, 4), (3, 6, 5)])
