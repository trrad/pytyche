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

- **Chain-regression test (already landed for Stage A).**
  `TestStepPerturbChainRegression` pins the *byte-exact*
  3-cutpoint-trajectory + cumulative-accept-cadence from the pre-refactor
  heap scan. Stage A reproduces it exactly (verified). Stage B is
  FP-divergent (subtree summation reassociates → razor-edge `log_alpha` flips
  → cascading trajectory divergence after the first flipped accept), so
  per-step element-wise equality cannot survive. **For Stage B, mark the
  byte-exact test as Stage-A-only and add a distributional sibling**
  `TestStepPerturbStageBStatistical`: run a long perturb-only chain on the
  same fixture, compute the empirical histogram of the root cutpoint over
  the last N samples, assert KS distance vs the recorded pre-refactor
  empirical distribution < some ε (calibrated from MC noise — burn a few
  recorded chains at different seeds to set ε). Per-call MH accept-probability
  parity (`TestStepPerturbAcceptParity`, OpenSpec task 25.4) supplements it.
- Existing tests stay green: `TestStepPerturbStateInvariant`,
  `TestPerturbGetLU`, `TestStepPerturbAdaptiveState`,
  `TestStepPerturbDefaultByteIdentity`.
- `TestStepPerturbDetailedBalance` stays `xfail` — verify the redesign
  neither fixes nor worsens the documented detailed-balance defect.
- **Benchmark gate:** measure a perturb sweep vs a grow/prune sweep at
  n=250k and n=750k. Realistic target ~5–6× (see cost-model correction
  below); Pallas / sparse-kernel work only if the production budget demands
  closer to 2–3×.

## Cost model — corrected (2026-05-17)

The earlier "~D/2 ≈ 3×" target undercounted **per-depth additive O(n) work**
that is paid every depth regardless of `D−d`:
- 2× `sum_resid` over n (old + prop per-leaf stats) — dense O(n) scatter-add
  each, regardless of mask. `_scatter_add_impl` in `_step.py:1572-1589` is
  `jnp.zeros(size).at[indices].add(values)` over n elements; XLA processes
  the full array dense.
- 1× `_scatter_add(1, leaf_prop)` for `C_prop` counts (minperbot) — another
  O(n) per depth.
- The `node_of_point` descend — O(n) gather + compare per depth.

Total ≈ `4·n·D` additive on top of the `n·D²/2` traversal. For D=6: ~24n
additive + ~15n traversal ≈ `~6.5×` a grow/prune sweep, not 3–4×. (The
"old-config stats come free from `leaf_actual`" line in Staging above is
misleading: no *second traversal* is needed, but the scatter-add cost is
paid in full.) Honest expectation: **Stage B lands ~5–6× a grow/prune
sweep — still a ~5–10× improvement over the current implementation, and
fast enough to enable the large-n perturb experiment, but above the 2–3×
sweep-friendly target.** Path-B (heap-optimized hybrid Gibbs) and/or
Pallas earn their place if the production SBC budget demands closer to 2×
after the experiment confirms perturb actually fixes coverage at scale.

## Canonical-algorithm provenance (2026-05-17 lit review)

Earlier I framed "all internal nodes per sweep" as OpenBT folklore not in
Pratola's paper. That was wrong: the **2021 Chipman / George / Hahn /
McCulloch / Pratola / Sparapani survey "BART: Computational Approaches"**
publishes the canonical algorithm explicitly (Algorithm 1, p. 12):

```
Draw T |σ², y via BIRTH, DEATH or ROTATE at one random eligible internal node
Set num_internal = number of internal nodes of tree T
for j in 1 to num_internal do
    Draw rule (vj, cj) |T, σ², y via PERTURB
for j in 1 to num_terminal do
    Draw µj |T, y via Gibbs
```

So perturb-every-internal-node-per-sweep IS the published canonical
algorithm (just published in the survey, not the 2016 paper). And the same
survey explicitly flags the depth-level parallelism opportunity that Stage A
+ Stage B implement:

> "both variants of PE[R]TURB can simultaneously update all internal nodes
> that are at the same tree depth, thereby exploiting parallelism to make
> such computations more efficient."

Pratola identified the gap in 2021; nobody has built it. Stage A + Stage B
is the implementation.

XBART (He / Yalov / Hahn 2019, AISTATS) is the closest validated
Gibbs-categorical cutpoint sampler in the literature — but only at
*grow-from-root*, with no descendants. Using a Gibbs draw for an *existing*
internal node's cutpoint (with descendants held fixed) is original
methodology; the cost in dense JAX is ~100× MH-per-candidate for shallow
nodes since each candidate needs subtree suff-stat recomputation. Hybrid
Gibbs (deepest internal level only) + MH (shallower) is the Path B sketch.

## Implementation checklist for the fresh session

Ordered to minimize backtracking. File paths assume `/var/home/tim/projects/bartz-ref`.

### Pre-flight
1. `git log --oneline -5` — verify branch is at `4253a6a` (Stage A
   committed) or later.
2. Skim `src/bartz/mcmcstep/_step.py:2730-2918` (current `_perturb_one_tree`
   after Stage A) and `src/bartz/grove/_grove.py:106-180` (traverse helpers).
3. Re-read this doc's "Design" + "Proof obligations" sections.

### Helpers (lowest risk, do first)
4. `_step.py`: extract `_per_leaf_marginal_uv(sum_per_leaf, prec_per_leaf,
   error_cov_inv, leaf_prior_cov_inv)` returning the un-summed
   `log_det_term + data_term` array. Refactor `_full_marginal_lml_uv` to
   `jnp.sum(_per_leaf_marginal_uv(...))` — byte-identical (same ops, same
   reduction order); rotation lml path stays safe.
5. `_step.py`: add `_traverse_subtree(x, var_tree, split_tree, start_node,
   n_steps)` — mirror `traverse_tree` (`_grove.py:106-146`) but with
   `index = start_node` init, carry `leaf_found = split_tree[start_node] == 0`,
   run `n_steps` scan steps. `n_steps` is a Python static int (depth-loop
   `d` is static).
6. `_step.py`: add `_heap_subtree_reduce(arr, op_kind: Literal['sum','and'])`
   — bottom-up `ss[k] = own[k] ⊕ ss[2k] ⊕ ss[2k+1]`. Python loop over
   depths from `tree_size_split-1` down to 1; `ss[2k], ss[2k+1]` for `2k+1
   ≥ tree_size` use the neutral element (0 for sum, True for and). One
   shared `_heap_subtree_reduce` with an op selector beats two
   near-duplicates.

### Rewrite the depth loop in `_perturb_one_tree`
7. Split the current `_perturb_one_node` into a *propose-only* vmapped
   piece: returns `(propc, log_prop_ratio, is_internal)`. Drop the inline
   lml / min-count / accept (those move to the depth-loop body).
8. Add carries: `node_of_point` (init `jnp.ones(n)`), `leaf_actual` (init
   `pre_leaf_indices`), `acc_count`. Drop the `_lml` / `_min_count_ok`
   closures.
9. Rewrite the depth loop body (per `d in range(1, n_depths+1)`):
   a. vmap propose over `positions = arange(2**(d-1), 2**d)`.
   b. **`st_prop = split_tree.at[positions].set(jnp.where(is_internal,
      propc, split_tree[positions]))`** — keep leaf slots 0 so the shared
      traversal doesn't mis-route (the subtle bug that doesn't bite Stage
      A's per-node st_prop).
   c. `leaf_prop = vmap(_traverse_subtree, in_axes=(1, None, None, 0, None))
      (X, var_tree, st_prop, node_of_point, max_depth - d)`.
   d. `S_prop, P_prop` via `sum_resid`; `S_old, P_old` via `sum_resid` over
      `leaf_actual`; `C_prop` via `_scatter_add(1, leaf_prop, tree_size)`.
   e. `marg_old = _per_leaf_marginal_uv(...)`, `marg_prop = ...`.
   f. `ss_old = _heap_subtree_reduce(marg_old, 'sum')`,
      `ss_prop = ...`; `lml_old = ss_old[positions]`,
      `lml_prop = ss_prop[positions]`.
   g. `leaf_ok = (C_prop == 0) | (C_prop >= min)`;
      `ss_ok = _heap_subtree_reduce(leaf_ok, 'and')`;
      `count_ok = ss_ok[positions]`.
   h. `log_alpha = log_prop_ratio + lml_prop - lml_old`;
      `accept = is_internal & count_ok & (logu < log_alpha)`.
   i. Merge: `split_tree = split_tree.at[positions].set(jnp.where(accept,
      propc, split_tree[positions]))`.
   j. Build `accepted_full: bool[tree_size_split]` with `positions` set; OR
      it into a running cross-depth `accept_global` (since `leaf_actual`
      reads `accept_global[node_of_point]` and frozen points' nodes are at
      shallow depths the current depth doesn't touch — make the
      cross-depth accumulation explicit per the Plan-agent review's
      sequencing note).
   k. `leaf_actual = jnp.where(accept_global[node_of_point], leaf_prop,
      leaf_actual)`.
   l. Descend `node_of_point` using post-accept `split_tree`, with
      `leaf_found` semantics.
   m. `acc_count += jnp.sum(accept)`.
10. Replace the closing leaf redraw to use `leaf_actual` (no closing
    `traverse_forest`).
11. Add inline comments for the three proof obligations
    (`node_of_point`-precondition, depth≡heap order, same-depth
    disjointness) and the `st_prop` leaf-position guard.

### Tests
12. `tests/test_step_nonlocal.py`: mark `TestStepPerturbChainRegression` as
    Stage-A-only (rename comment + add a note that Stage B uses the
    distributional sibling).
13. Add `TestStepPerturbStageBStatistical`: long perturb-only chain,
    empirical cutpoint histogram, KS vs recorded reference. Calibrate ε
    from a couple of recorded chains at different seeds.
14. Add `TestStepPerturbAcceptParity` (OpenSpec task 25.4): per-call MH
    accept-probability parity vs the OpenBT formula at a hand-picked
    fixture, within 1e-5 (subtree summation reassociates so 1e-6 is too
    tight).

### Verify
15. `JAX_PLATFORMS=cpu pytest tests/test_step_nonlocal.py -k "Perturb or
    perturb" -p no:randomly` — expect all perturb tests green (incl. the
    new Stage B statistical test); DB stays xfail; `ChainRegression`
    runs Stage A's pin (still byte-exact for the depth restructure).
16. Smoke: `JAX_PLATFORMS=cpu python /tmp/smoke_adapt.py` (the existing
    smoke; pertalpha should still adapt off 0.1; cov90 should still bump
    vs baseline).
17. The deciding experiment: bartz perturb + adaptive-α at n=5000 matched
    config (`scripts/expl/pratola_n5000_perturb.py`) — cov90 must stay
    ≈0.88. If it shifts substantially, Stage B has a subtle bug to debug
    against the Stage A oracle (re-run Stage A code on the same fixture
    via a temporary `git checkout`).

### Commit
18. bartz-ref: one commit "mcmcstep: Stage B — subtree-scoped depth-by-depth
    perturb (FP-divergent from Stage A)". pytyche: any doc updates if the
    measured cost differs materially from this doc's ~5–6× expectation
    (note actual numbers in the plan doc).

## Deferred

- Pallas / CUTE / bit-packed-path kernels — not needed; revisit only if the
  benchmark misses.
- perturb-CV (change-of-variable) — still out of scope; the subtree-scoping
  + incremental machinery is the foundation for it later.
