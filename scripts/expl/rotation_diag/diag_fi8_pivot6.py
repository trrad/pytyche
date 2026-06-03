"""Drill into the worst prior-disagreement case: fi=8 pivot=6.

Print pre and post trees in full, and per-node breakdown of bartz vs
openbt log_prior contributions. Identify where the +3.5 disagreement
comes from."""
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
from bartz.mcmcstep._rotate import _rotate_at_pivot_jax
from bartz.grove import tree_depths
from bartz.mcmcstep._moves import split_range

SHIM = "/var/home/tim/projects/openbt/shim/prior_compare"
HTS = 32
P = 4
ALPHA = 0.95
BETA = 2.0
MAX_DEPTH = 6
NUM_CUTS = 10


def gen_random_tree(rng, n_internals):
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.integers(0, P)
    split[1] = rng.integers(1, NUM_CUTS + 1)
    cnt = 1
    while cnt < n_internals:
        leaves = [i for i in range(2, HTS)
                  if split[i // 2] != 0 and split[i] == 0]
        if not leaves:
            break
        pos = rng.choice(leaves)
        var[pos] = rng.integers(0, P)
        split[pos] = rng.integers(1, NUM_CUTS + 1)
        cnt += 1
    return var, split


def print_tree(var, split, name):
    print(f"  {name}:")
    for i in range(1, HTS):
        if split[i]:
            depth = int(math.log2(i))
            indent = "  " * (depth + 1)
            print(f"    {indent}[{i}] depth={depth} v={int(var[i])} c={int(split[i])}")


def to_openbt_spec(var, split):
    internals = []
    for i in range(1, HTS):
        if split[i] != 0:
            internals.append((int(var[i]) + 1, int(split[i]), i))  # 0-based → 1-based
    internals.sort(key=lambda x: x[2])
    parts = [str(len(internals)), str(P), str(NUM_CUTS),
             str(ALPHA), str(BETA)]
    for v, c, id_ in internals:
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def call_shim(spec):
    res = subprocess.run([SHIM], input=spec + "\n",
                         capture_output=True, text=True, check=False, timeout=30)
    return res.stdout.strip()


# Reproduce fi=8 pivot=6 fixture
fi = 8
rng = np.random.default_rng(20260515 + fi)
n_int = int(rng.integers(3, 11))
print(f"=== Fixture fi={fi} (n_int={n_int}) ===")
var, split = gen_random_tree(rng, n_int)
print_tree(var, split, "PRE-rotation tree")

pivots = [i for i in range(2, HTS) if split[i] != 0]
pivot = int(rng.choice(pivots))
print(f"\nPivot from random: {pivot} (expected: 6)")

# Force pivot=6 if random gives something else
pivot = 6
print(f"\nUsing pivot={pivot}")

# Apply rotation, seed=0
key = jax.random.key(0)
max_split_jax = jnp.full(P, NUM_CUTS, dtype=jnp.uint8)
nv, ns, lr, ok, _ = _rotate_at_pivot_jax(
    jnp.asarray(var), jnp.asarray(split), jnp.int32(pivot),
    max_split_jax, key,
)
print(f"Rotation: allowed={bool(ok)}, log_ratio_proposal={float(lr):+.4f}")
nv_np = np.asarray(nv)[:HTS]
ns_np = np.asarray(ns)[:HTS]
print_tree(nv_np, ns_np, "POST-rotation tree")

# Bartz log_prior on both trees
p_nonterminal = make_p_nonterminal(MAX_DEPTH, ALPHA, BETA)
p_propose_grow = p_nonterminal[tree_depths(HTS)]

bartz_pre = float(_log_prior_for_tree(
    jnp.asarray(var), jnp.asarray(split), max_split_jax, p_propose_grow,
))
bartz_post = float(_log_prior_for_tree(
    jnp.asarray(nv_np), jnp.asarray(ns_np), max_split_jax, p_propose_grow,
))
print(f"\nBartz log_prior: pre={bartz_pre:.4f} post={bartz_post:.4f} "
      f"ratio={bartz_post-bartz_pre:+.4f}")

# OpenBT log_prior via shim
pre_spec = to_openbt_spec(var, split)
post_spec = to_openbt_spec(nv_np, ns_np)
pre_out = call_shim(pre_spec)
post_out = call_shim(post_spec)

print(f"\n=== OpenBT pre-rotation breakdown ===")
print(pre_out)
print(f"\n=== OpenBT post-rotation breakdown ===")
print(post_out)

# Parse openbt totals
openbt_pre = float([line for line in pre_out.splitlines()
                     if line.startswith("TOTAL")][0].split("=")[1])
openbt_post = float([line for line in post_out.splitlines()
                      if line.startswith("TOTAL")][0].split("=")[1])
print(f"\nOpenBT log_prior: pre={openbt_pre:.4f} post={openbt_post:.4f} "
      f"ratio={openbt_post-openbt_pre:+.4f}")

print(f"\n=== RATIO DISAGREEMENT ===")
print(f"  bartz_ratio = {bartz_post - bartz_pre:+.4f}")
print(f"  openbt_ratio = {openbt_post - openbt_pre:+.4f}")
print(f"  diff = {(bartz_post - bartz_pre) - (openbt_post - openbt_pre):+.4f}")

# Per-node breakdown — show n_goodvars, n_cutpoints for each internal
print(f"\n=== Bartz per-node n_goodvars and n_cutpoints (POST tree) ===")
nv_j = jnp.asarray(nv_np)
ns_j = jnp.asarray(ns_np)
for k in range(1, HTS):
    if ns_np[k] == 0:
        continue
    depth = int(math.log2(k))
    actual_var = int(nv_np[k])
    widths = []
    for v in range(P):
        # split_range gives ancestor-only width
        lo_anc, hi_anc = split_range(nv_j, ns_j, max_split_jax,
                                      jnp.int32(k), jnp.int32(v))
        ancestor_width = max(0, int(hi_anc) - int(lo_anc))
        widths.append(ancestor_width)
    print(f"  pos {k} (depth {depth}) v={actual_var} c={int(ns_np[k])}: "
          f"widths_per_var={widths}")
