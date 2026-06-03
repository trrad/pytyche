"""Parse OpenBT model.fit to extract per-iteration max tree depth.

File format (from cli.cpp:773-797):
  Line 1: nd (num draws)
  Line 2: m (num mu trees)
  Line 3: mh (num sigma trees)
  Line 4: e_ots->size() = nd × m (one entry per draw/tree pair)
  Next nd*m lines: ots[i] = number of nodes in tree (i//m, i%m)
  Next line: e_oid->size() = sum(ots)
  Next sum(ots) lines: oid (concatenated node IDs across all (draw, tree))
  ... (similar for ovar, oc, otheta, then sigma tree counterparts)

Node IDs use heap convention: root = 1, children of k = 2k, 2k+1.
Depth of node k = floor(log2(k)).
Max tree depth = max(floor(log2(id))) over all node IDs in the tree.
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def parse_int_block(it, n):
    """Read n integers from iterator `it`."""
    return [int(next(it)) for _ in range(n)]


def main():
    path = Path("/var/home/tim/projects/pytyche/runs/openbt-golden/cell_b_pratola_n1500/model.fit")
    print(f"Parsing {path} ({path.stat().st_size / 1e6:.1f} MB)...")

    with open(path) as f:
        lines = iter(f)

        nd = int(next(lines))      # num draws
        m = int(next(lines))       # num mu trees
        mh = int(next(lines))      # num sigma trees
        print(f"  nd={nd}, m={m}, mh={mh}")

        # e_ots: number of nodes per (draw, tree)
        ots_size = int(next(lines))
        print(f"  ots_size={ots_size} (expected {nd*m})")
        ots = parse_int_block(lines, ots_size)

        # e_oid: concatenated node IDs across all (draw, tree)
        oid_size = int(next(lines))
        print(f"  oid_size={oid_size}")
        oid = parse_int_block(lines, oid_size)

    # Group node IDs by (draw, tree) using ots offsets
    print(f"\nComputing per-(draw, tree) max depth...")
    offset = 0
    per_draw_max_depth = np.zeros(nd, dtype=np.int32)
    per_draw_mean_depth = np.zeros(nd, dtype=np.float32)
    all_max_depths = []  # per (draw, tree)

    for draw in range(nd):
        per_tree_max = []
        for t in range(m):
            n_nodes = ots[draw * m + t]
            tree_ids = oid[offset:offset + n_nodes]
            offset += n_nodes
            if n_nodes == 0:
                continue
            max_depth = max(int(math.log2(node_id)) for node_id in tree_ids)
            per_tree_max.append(max_depth)
            all_max_depths.append(max_depth)
        if per_tree_max:
            per_draw_max_depth[draw] = max(per_tree_max)
            per_draw_mean_depth[draw] = np.mean(per_tree_max)

    print(f"  total trees analyzed: {len(all_max_depths)}")
    print(f"\n=== Per-tree max depth distribution ===")
    depth_counts = Counter(all_max_depths)
    for d in sorted(depth_counts):
        n = depth_counts[d]
        frac = n / len(all_max_depths)
        bar = "#" * int(frac * 60)
        print(f"  depth {d}: {n:>7} trees ({frac:7.3%})  {bar}")

    print(f"\n=== Per-iteration MAX-tree-depth (over all 200 trees) ===")
    iter_max_counts = Counter(per_draw_max_depth.tolist())
    for d in sorted(iter_max_counts):
        n = iter_max_counts[d]
        frac = n / nd
        bar = "#" * int(frac * 60)
        print(f"  iter max depth = {d}: {n:>5} iters ({frac:7.3%})  {bar}")

    print(f"\n=== Summary ===")
    print(f"  per-tree max depth: mean={np.mean(all_max_depths):.2f}, "
          f"median={np.median(all_max_depths):.0f}, "
          f"95th pct={np.percentile(all_max_depths, 95):.0f}, "
          f"99th pct={np.percentile(all_max_depths, 99):.0f}, "
          f"max={max(all_max_depths)}")
    print(f"  per-iter max depth: mean={np.mean(per_draw_max_depth):.2f}, "
          f"median={np.median(per_draw_max_depth):.0f}, "
          f"95th pct={np.percentile(per_draw_max_depth, 95):.0f}, "
          f"99th pct={np.percentile(per_draw_max_depth, 99):.0f}, "
          f"max={max(per_draw_max_depth)}")

    bartz_cap = 4  # max_depth=6 → hts=32 → internal depth ≤ 4
    over_cap = sum(1 for d in all_max_depths if d > bartz_cap)
    print(f"\n  Bartz's internal-depth cap at max_depth=6: {bartz_cap}")
    print(f"  OpenBT trees exceeding cap (depth > {bartz_cap}): "
          f"{over_cap}/{len(all_max_depths)} ({over_cap/len(all_max_depths):.3%})")
    iters_with_overcap = sum(1 for d in per_draw_max_depth if d > bartz_cap)
    print(f"  Iterations with at least one over-cap tree: "
          f"{iters_with_overcap}/{nd} ({iters_with_overcap/nd:.3%})")


if __name__ == "__main__":
    main()
