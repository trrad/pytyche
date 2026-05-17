# Perturb performance redesign

**Date:** 2026-05-17
**Scope:** `bartz.mcmcstep` — `step_perturb` / `_perturb_one_tree`.
**Status:** plan, reviewed (Plan-agent review folded in). Pure performance
refactor — no behaviour/spec change, no OpenSpec delta.

## Why

`step_perturb` works (n=5000 matched run recovered cov90 0.640 → 0.884) but
is far too slow: ~0.30 s/sweep at n=5000, ~53 min for that fit. It must run
at pytyche production scale: n=250k–750k, 4 chains, 200(μ)/50(τ) trees,
depth 6, burn 100 + mcmc 200 + adapt. Bar: a perturb sweep within **~2–3× a
grow/prune sweep**, built to the same standard as the surrounding bartz
grow/prune machinery (incremental updates, fused scatter-add, the 3-stage
parallel/sequential idiom) — not custom kernels, not naive recompute.

## Current cost — the diagnosis

`_perturb_one_tree` is `O(n · depth · heap_size)` per tree:

- A `lax.scan` over 200 trees × a `lax.scan` over 31 heap positions — a
  ~6,200-deep serial dependency chain of tiny kernels.
- Each of the 31 internal positions calls `_lml` twice (old + proposed
  cutpoint); each `_lml` does a **full** `traverse_forest` over all n points
  and sums the marginal over all 64 leaves. `_min_count_ok` does **another**
  full `traverse_forest` + scatter. ~12,400+ full-forest traversals/sweep.
- Per node it recomputes the **whole forest** marginal — but perturbing
  node k only re-partitions k's own subtree.

## Design — perturb in bartz's grow/prune idiom

There is **one** target (the earlier "Tier 1 naive / Tier 2 incremental"
split was wrong — the "naive" intermediate was a non-idiomatic invention).
Implement perturb the way bartz already implements grow/prune.

bartz already maintains the live per-point→leaf map `Forest.leaf_indices`
and derives per-leaf `(Σresid, count)` on demand via `sum_resid` /
`_scatter_add`. The redesign reuses that — no new bookkeeping.

**Structure (3-stage, mirroring grow/prune):**

1. **Precompute (parallel, residual-independent).** For all trees / all
   nodes: draw the per-node cutpoint proposals and the ancestor+descendant
   `[L,U]` valid ranges (`_perturb_get_lu_inclusive`). vmap across trees and
   nodes.
2. **Accept (sequential over trees; depth-by-depth within a tree).** The
   residual-dependent part. Per tree, per depth d (~5 depths for maxdepth
   6): vmap the per-node MH across the depth's nodes (disjoint subtrees);
   compute the **subtree-scoped** lml ratio; accept/reject; **patch**
   `leaf_indices` for displaced points.
3. **Finalise.** Redraw leaf values from the conjugate posterior; update
   `resid`.

**Subtree-scoped lml.** Perturbing node k changes only leaves under k;
every other leaf marginal is bit-identical pre/post and cancels in the
ratio (`_full_marginal_lml_uv` is a plain `jnp.sum` over leaves). So the
lml ratio is computed over k's subtree leaves only, via the existing
scatter primitives — not the whole forest.

**Incremental `leaf_indices` patch.** `step_perturb` currently rebuilds
`leaf_indices` with a full `traverse_forest` each sweep. Instead, patch it:
on an accepted perturb of node k, re-route only the displaced points (those
whose `x_v` crossed the moved cutpoint) — analogous to grow/prune's
`apply_grow_to_indices`.

**Caveat — the one place perturb exceeds the grow/prune idiom.** grow
re-routes points *one level* (leaf → 2 children). Perturbing node k
re-routes displaced points through k's *whole subtree* to new leaves — so
the patch is a small-but-deeper traversal: "re-traverse the displaced
points from node k down to their leaves." Same kind of op (traverse +
scatter), bounded by the displaced-point count (window-bounded, tiny once
α adapts down), just not single-level.

**Trees stay sequential** (backfitting Gibbs). vmapping trees updates every
tree's leaf draw against a stale start-of-sweep residual — the wrong Gibbs
conditional; tried before, failed. Matches `accept_moves_sequential_stage`
("all and only the parts that cannot be parallelized across trees").

## Proof obligations (must hold; state them in code comments)

1. `node_of_point` (which depth-d node each point is in) is a
   **precondition** of the subtree-scoped lml, not an independent
   optimization — a wrong `node_of_point` ⇒ wrong lml.
2. Depth-by-depth visit order ≡ heap-index order, which is what preserves
   `getLU`'s `[L,U]` semantics: when node k is visited, its descendants
   still hold pre-this-sweep cutpoints — same as the current heap scan.
3. Same-depth nodes are disjoint subtrees → their `_perturb_get_lu_inclusive`
   walks read disjoint heap regions → vmapping the per-node perturb across
   a depth is safe.

## Review fixes folded in

- **B2 (bug).** The `node_of_point` incremental descend
  (`node_of_point = 2k + (x_v≥c)`) is wrong for points that stopped at a
  **shallow leaf** (trees are rarely full). Carry a `leaf_found` flag and
  freeze such points — mirror `traverse_tree`'s pattern. The
  depth d→d+1 descend must run **after** the depth-d accept/reject
  reduction and read the post-accept `split_tree` — do **not** fuse the
  descend into the per-node vmap body.
- **M1.** `_min_count_ok` also does a full `traverse_forest` — it must be
  subtree-scoped too, or it silently dominates.
- **Cost, honestly (revised 2026-05-17).** The "incremental `leaf_indices`
  patch — re-route only the O(window) displaced points" is a C++/pointer
  optimization; in dense JAX (static shapes, no dynamic-size gather) a
  masked patch over the displaced points still costs O(n), so it gives
  **no asymptotic win** over the plain depth-by-depth subtree-scoped
  version. And the plain version is already close to target: per depth d
  it traverses O(n·(D−d)) (from depth d, not the root); summed that is
  O(n·D²/2); ÷ grow/prune's O(n·D) gives **D/2 ≈ 3×**, not ~5–6×. So the
  separate "incremental window-patch" sub-stage is **dropped** — Stage B
  is the plain depth-by-depth subtree-scoped version, expected ~3–4×. If
  the benchmark still misses, Pallas (a real kernel *can* do sparse work).
- **M3.** Trees sequential — confirmed correct.

## Staging (risk isolation)

- **Stage A — byte-identical loop restructure.** Heap-scan → depth-scan +
  `node_of_point` (with `leaf_found`). Preserve the exact PRNG stream by
  precomputing the per-heap-position key chain (a cheap 31-deep `split`
  chain) and indexing it by heap position. lml stays whole-forest. Output
  byte-identical to current `step_perturb` ⇒ pinned exactly by existing
  tests. ~No speedup; its job is to isolate structural-refactor bugs.
- **Stage B — depth-by-depth subtree-scoped numerics.** Per depth, carry
  `node_of_point` (the depth-d node of each point, with `leaf_found`
  freeze) and `leaf_actual` (the live full-depth leaf of each point under
  the accepted tree). One traversal per depth — from `node_of_point`, only
  `D−d` levels — under the depth's proposed cutpoints gives the proposed
  per-leaf stats; the *old*-config stats come free from the maintained
  `leaf_actual` (no second traversal). Per-node subtree lml is a segmented
  sum over the node's contiguous block of leaves; `_min_count_ok` likewise
  segmented. After accept/reject, `leaf_actual` is patched and
  `node_of_point` descends one level. No separate incremental window-patch
  (see the cost note — a no-op in dense JAX). FP-divergent from Stage A
  (subtree summation reassociates) ⇒ pinned by the chain-regression test
  relaxed to tolerance and the n=5000 cov90 ≈ 0.88 integration check.

## Tests & verification

- **Chain-regression test (write FIRST, before any refactor).** Record a
  `(split_tree, perturb accept-count)` trace from the *current*
  `step_perturb` on a fixed fixture over many steps. Stage A must reproduce
  it exactly; Stage B within tolerance. This is the regression net the
  review (B3) flagged as missing.
- Existing tests stay green: `TestStepPerturbStateInvariant`,
  `TestPerturbGetLU`, `TestStepPerturbAdaptiveState`,
  `TestStepPerturbDefaultByteIdentity`.
- `TestStepPerturbDetailedBalance` stays `xfail` — verify the redesign
  neither fixes nor worsens the documented detailed-balance defect.
- Add `TestStepPerturbAcceptParity` (per-call MH-probability parity vs the
  OpenBT formula; OpenSpec task 25.4).
- **Benchmark gate:** measure a perturb sweep vs a grow/prune sweep at
  n=250k and n=750k. Target ~2–3×. Pallas / bit-hacks only if short.

## Deferred

- Pallas / CUTE / bit-packed-path kernels — not needed; revisit only if the
  benchmark misses.
- perturb-CV (change-of-variable) — still out of scope; the subtree-scoping
  + incremental machinery is the foundation for it later.
