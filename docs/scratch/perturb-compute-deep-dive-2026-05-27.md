# bartz plain-perturb — deep compute analysis

**Date:** 2026-05-27
**Scope:** Stage A perturb (`bartz-ref` @ `4253a6a`+, depth-by-depth restructure).
**Baseline:** 0.946 s/sweep at n=500k (Stage A), vs ~0.011 s/sweep for grow/prune → **87×**.
**Floor (FLOP):** ~6× at depth=6 (derived below).
**Headroom assessed in this doc:** 3–5× over Stage A is realistic without leaving dense XLA; 8–15× requires Pallas.

This document is a code-first analysis. Citations are to
`bartz-ref/src/bartz/mcmcstep/_step.py` (referred to as `_step.py:N`),
`bartz-ref/src/bartz/grove/_grove.py` (`_grove.py:N`),
`bartz-ref/src/bartz/mcmcstep/_state.py` (`_state.py:N`),
`openbt/src/brt.cpp`, `openbt/src/brtmoves.cpp`.

---

## 1. The actual required computation (first principles)

### 1.1 Single proposal at internal node N

Perturb proposes a new cutpoint `propc` for node `N`'s split rule, holding the
variable `v` and the entire tree structure (which nodes exist, what variable
each splits on) fixed. Only `split_tree[N]` changes (`brtmoves.cpp:225-226`,
`_step.py:2859`).

What changes:

- The partitioning of observations among the **leaves descended from N**
  (call this set `L_N`, size at most `2^(D - depth(N))`).
- Specifically, only observations `i` with `x_v(i) ∈ [min(oldc, propc), max(oldc, propc))`
  are re-routed — they cross the moved boundary inside N's subtree. Call this
  set `X_N := {i : i routed through N AND x_v(i) in crossing-window}`.

What is invariant:

- Every leaf outside `L_N` (i.e., not in N's subtree) has identical
  membership and identical sufficient stats — its log-marginal contribution
  cancels in the MH ratio.
- All non-N internal nodes are unchanged; their valid-range `[L, U]` is
  unaffected for nodes outside N's subtree, and is changeable but unused
  for this proposal for nodes inside the subtree (descendants).

### 1.2 What must be computed for the MH log-acceptance

The MH ratio (`brtmoves.cpp:267-268`, `_step.py:2887-2889`):

```
log_alpha = log(fwd_w) - log(rev_w) + lml(st_prop) - lml(st_old)
```

where `fwd_w`, `rev_w` are integer window widths (O(1) work each), and
`lml(st)` is a sum of per-leaf normal-normal log-marginals
(`_step.py:1689-1722`):

```
lml(st) = Σ_{j in leaves} [ -0.5 log(σ² + n_j σ_μ²) + 0.5 (σ_μ²/σ²) s_j² / (σ² + n_j σ_μ²) ]
```

Since leaves outside `L_N` contribute identical terms pre and post, the
ratio reduces to:

```
lml(st_prop) - lml(st_old) = Σ_{j in L_N} [ marg_prop(j) - marg_old(j) ]
```

Each per-leaf marginal needs `(s_j, n_j)` for the leaf — `s_j =
Σ scaled_partial_i over i routed to j`, `n_j = Σ prec_per_obs_i`. These
sums need recomputing for the post-move leaves in `L_N`, and the pre-move
leaves in `L_N` need to be known too (but those equal the pre-step
`leaf_indices` projected to `L_N`).

### 1.3 Theoretical minimum work per proposal

Let `R(N) = n_routed(N)` (observations routed through N's subtree under
the current tree). Then:

- **Subtree re-traverse for proposed config:** O(`R(N)` × (D − depth(N)))
  read+compare ops.
- **Scatter-add for `(s_prop, n_prop)`:** O(`R(N)`) over the at-most-2^(D−depth(N)) leaves of `L_N`.
- **Per-leaf marginal sum:** O(2^(D − depth(N))) cheap arithmetic ops.
- **Min-count veto:** O(`R(N)`) (same scatter, count instead of sum) +
  O(2^(D − depth(N))) reduce.
- **`[L, U]` valid-range:** O(D) walks up + O(`subtree_size`) walks down
  (`_step.py:2592-2727` — pure structural, residual-independent, **per-tree
  and per-sweep invariant under the sweep's order**).

A genuinely sparse implementation could shave `R(N)` to `|X_N|` (only
re-route the crossing observations and incrementally patch
`(s, n)`-per-leaf) plus an O(2^(D-depth(N))) leaf-stat read of the pre-move
side, but the dominant scale is `R(N)` either way for the proposed-config
recompute (since the pre-move stats can be carried, only proposed must be
freshly summed).

### 1.4 Aggregated per-tree, per-sweep cost (floor)

Sum over all internal nodes. At depth `d`, a balanced tree has 2^d
internal nodes, each routing `n / 2^d` observations:

```
per-tree subtree work
  = Σ_{d=0}^{D-1} 2^d nodes × (n / 2^d) routed obs × (D − d) levels
  = n × Σ_{d=0}^{D-1} (D − d)
  = n × D (D + 1) / 2
```

For D=6: `n × 21`. Plus O(`n × D`) for scatter-adds per depth (one
per-leaf sum per depth per side of the ratio, vmapped across same-depth
nodes — see §1.5), so the per-tree floor is **~2 × n × D² / 2** = `n × D²`
traversal-equivalents, ≈ **`36n`** at D=6.

A grow/prune sweep does one `traverse_forest` (O(n × D)) per tree plus
O(n) scatter for the single affected node's parent and children
(`_step.py:431-432, 520-521`); call this **`~7n`** at D=6 (one
full-traversal cost + small constants).

**Floor ratio per sweep:** `36n / 7n ≈ 5.1×`. Round to `~5-6×` for D=6 —
this is the canonical Pratola-2021 number (cited in
`perturb-perf-redesign.md:181`).

### 1.5 Expected `n_routed` and `n_crossing` at production scale

At n=500k, depth-6 trees built from stumps and grown by Pratola-style
priors are typically far from balanced — but bartz's `tree_actual_depth`
metric on production fits shows mean ~4-5. For arithmetic let's assume
balanced D=6:

| depth `d` | nodes at d | mean R(N) | mean (D−d) | per-node FLOPs | depth total |
|---|---|---|---|---|---|
| 0 (root) | 1 | 500,000 | 6 | 3,000,000 | 3.0M |
| 1 | 2 | 250,000 | 5 | 1,250,000 | 2.5M |
| 2 | 4 | 125,000 | 4 | 500,000 | 2.0M |
| 3 | 8 | 62,500 | 3 | 187,500 | 1.5M |
| 4 | 16 | 31,250 | 2 | 62,500 | 1.0M |
| 5 | 32 | 15,625 | 1 | 15,625 | 0.5M |

Sum: ~10.5M traverse-ops per tree per sweep. At 200 trees: 2.1B per sweep.
At RTX 5000 Ada's ~30 TFLOPS FP32 → **70 μs/sweep arithmetic floor** if
fully fused. (Memory bandwidth — the actual binding resource — gives a
slacker floor; see §3.)

For `n_crossing`: under adapt-controlled `pertalpha` (target accept ~0.5,
empirically `pertalpha ≈ 0.05–0.15` after adapt at production scale),
window width is `pertalpha × range_w`. At max_split = 100 quantile bins,
`range_w ≈ 10–30` bins typical → window of 1–4 bins → expected
`n_crossing(N) ≈ R(N) × (window / range_w) × pertalpha` ≈ **R(N) ×
0.005 to 0.02**, i.e., 0.5–2% of routed obs. **This is the gap a real
sparse implementation could exploit (×50 vs dense), but dense JAX can't
reach it without leaving XLA — see §4.**

---

## 2. The actual current implementation

### 2.1 Call graph per sweep

`step_perturb` (`_step.py:2956-3074`):

- One `random.split(key, num_trees=200)` (cheap).
- `lax.scan(tree_loop, ...)` over 200 trees (sequential — Gibbs requires this; see `_step.py:3007-3011`).
  - For each tree, `_perturb_one_tree` (`_step.py:2730-2952`).
- One closing `traverse_forest` over all 200 trees (`_step.py:3061`) — a
  full O(n × D × num_trees) op outside the per-tree loop. **This alone is
  one grow/prune-sweep's worth of work paid once per perturb sweep.**

Per `_perturb_one_tree` (`_step.py:2730-2952`):

- One opening `traverse_forest` (`_step.py:2781`) — **per-tree**, builds
  `pre_leaf_indices` of shape `[n]`. ~O(n × D) ops.
- For each depth `d ∈ 1..n_depths`:
  - vmap `_perturb_one_node` over the `2^(d-1)` positions at that depth
    (`_step.py:2924-2926`).
  - One `split_tree.at[positions].set(jnp.where(accept, propc, ...))` —
    O(tree_size) negligible.
- One closing `traverse_forest` (`_step.py:2938`) on the per-tree
  post-perturb structure — **another O(n × D) per tree**.
- Two `sum_resid` for the leaf re-draw (`_step.py:2939-2943`) — O(n) each.

Per `_perturb_one_node` (`_step.py:2820-2896`), per node, per depth:

| op | shape | XLA work | n=500k cost |
|---|---|---|---|
| `_perturb_get_lu_inclusive` | scalar in, scalar out | 2× O(`tree_size^2`) `in_subtree_mat` (`_step.py:2625-2630`), 4× `_walk_descendants` BFS (`d_max_levels+1` iters each, all over arrays of size `tree_size=32`) | **tiny per node**, but **per-position vmapped** so it's reproduced 31 times per tree per sweep. Heap size 32 → ~1024-element matrices, BFS 6 iters × 32 ops × 4 walks ≈ 800 ops per node, ×31 nodes × 200 trees = ~5M ops/sweep — negligible |
| `_lml(st_prop)` | `[n]` X-rows + `[tree_size_split]` `st_prop` → scalar | `traverse_forest` (O(n × D) read+compare) + 2× `sum_resid` (O(n) scatter-add) + `_full_marginal_lml_uv` (O(tree_size) reduce) | **~3.0M FLOPs + 4n memory reads** per call |
| `_lml(split_tree)` | same | same | same |
| `_min_count_ok(st_prop)` | same | `traverse_forest` (O(n × D)) + `_scatter_add` (O(n) int adds) + `jnp.all` reduce | **~3.0M FLOPs + 2n memory reads** per call |
| MH arithmetic | scalars | trivial | nil |

**Per-node total per sweep: 5 full `traverse_forest`-equivalents over n**
(2× lml × 2 traversals + 1 min_count traversal). Each is O(n × D = 6n) =
~3M ops, plus 4 scatter-adds per node.

Per tree: 31 internal nodes × (5 traversals + 4 scatters) =
~155 traversals + 124 scatters, **plus** the opening and closing
`traverse_forest` (2 more). At n=500k: 157 × 3M = 471M ops per tree
just for traversal, + ~62M for scatters. **~530M ops per tree per
sweep**, vs the 10.5M FLOP floor — **a 50× excess from the per-node
full-forest pattern alone**.

Per sweep (200 trees): ~106G ops. At 30 TFLOPS this is 3.5 ms compute-floor
if perfectly fused. The observed 946 ms is **270× above compute-floor**, so
the binding constraint is memory bandwidth (and kernel-launch latency for
the small per-node ops), not raw arithmetic. RTX 5000 Ada has ~640 GB/s
HBM; 200 trees × 31 nodes × (n=500k float32 X-read for `var_tree[node]`
dispatch + 2× resid read per lml = ~3 reads × 4B × 500k) = ~37 GB/tree,
×200 trees = 7.4 TB/sweep. At 640 GB/s: **11.6 s bandwidth-floor if every
read missed L2.** The fact that the observed 0.946s is well below that
indicates X-data and partial residuals are L2-resident across vmapped
same-depth nodes (XLA fuses the X-read across positions); the per-node
work that does fuse is the bulk of the cost-savings vs the unfused
worst-case.

### 2.2 What fuses inside the vmap-over-positions

The vmap at `_step.py:2924-2926` makes `_perturb_one_node` operate on a
per-position batch dimension. Inside the body:

- `_lml(st_prop)` — `st_prop` is per-position (each node's own `at[node].set`),
  so `traverse_forest(X, var_tree, st_prop)` must traverse n points
  independently per position. **The X-read can be shared by XLA across
  positions** (X is `in_axes=None` at the outer vmap), so X memory
  traffic is paid once per depth, not once per position. **`var_tree`
  is also shared (positions don't mutate it).** What's per-position is
  `st_prop` (a small 32-entry array), the resulting `leaf_idx[n]`
  per position, and the `sum_per_leaf` / `prec_per_leaf` scatter outputs
  (each `[2^d]` = 64 entries).
- The scatter `jnp.zeros(64).at[leaf_idx_per_pos].add(resid)` per position
  means the scatter destination is per-position but the **source `resid`
  is shared**. XLA *should* fuse these into a single batched scatter
  kernel — one read of resid, multiple-destination writes.

What does NOT fuse: **the `_min_count_ok` traversal is a separate kernel
launch from `_lml`**, even though both traverse the same `st_prop`. There's
no algebraic dependency between them in the source, but they both build
`leaf_idx` from scratch. **XLA likely CSEs this**, but if it doesn't,
that's a doubled traversal cost. (A measurement question — but
algebraically the redundancy is obvious from `_step.py:2812` vs
`_step.py:2794`.)

### 2.3 Kernel-launch count per sweep, estimated

Per depth, per tree, the vmap'd body compiles to roughly:

1. Build `st_prop` (small scatter, fused with neighbours).
2. Batched `traverse_forest` over positions — **1 kernel**, depth-D inner
   loop unrolled by `unroll=16` (`_grove.py:147`), so it's actually
   "1 traversal kernel" returning a `[positions, n]` leaf_idx tensor.
3. Batched `sum_resid` (2× — sum + prec) and scatter for `_lml(st_prop)`.
4. Same for `_lml(split_tree)` (`st_prop` and `split_tree` differ only at
   one slot per position; XLA might not realize this so it's a separate
   traversal).
5. `_min_count_ok` traversal + scatter.
6. Per-position MH arithmetic — fused with the marginal sums in the
   same kernel.

That's ~6-10 kernels per depth per tree. With 6 depths and 200 trees:
**7,200-12,000 kernel launches per sweep**. Plus opening+closing
traversals: 200 × 2 = 400. Plus 200 × `_perturb_get_lu_inclusive`
sub-launches (the BFS loops are `for _ in range(d_max_levels+1)` Python
loops at `_step.py:2652`, which unroll into the IR but produce a chain
of small XLA ops — maybe 50 kernels per call → 200 × 31 × 50 = ~300k
small ops, almost certainly fused by XLA into a few large ones).

Realistic per-sweep kernel-launch budget: **8k-15k launches**, dominated
by the per-depth per-tree lml/min-count traversals.

Grow/prune is comparatively: 1 traversal+scatter per tree =
~400 launches per sweep. So perturb has **20-40× the launch count** —
each launch is ~10-50 μs of fixed cost on the GPU, giving an
**~0.2-0.6 s "launch tax"** for perturb. Observed Stage A is 0.946 s; if
~0.4 s is launches, ~0.5 s is the actual arithmetic+memory — placing
the implementation at **5-10× compute-floor and 20-50× launch-tax-floor**,
which is consistent with "Stage A is reasonable but not great" given
dense XLA constraints.

---

## 3. The gap between (1) and (2)

Decomposing the observed 87× over grow/prune at n=500k:

| source of overhead | factor contribution | confidence |
|---|---|---|
| Per-tree-per-depth traversal redundancy (5× full-forest traversals per node instead of subtree-only) | ~3-4× | high (algebraic, see §1.4 vs §2.1 row totals) |
| Static-shape scatter forces O(n) work even when O(n_subtree) is needed | ~2× | medium (n_subtree/n averages ~0.25 across depths) |
| Per-node `_perturb_get_lu_inclusive` recomputed in every vmap call — hoistable | ~1.1× | medium (its per-node cost is small but vmapped, so re-runs are wasted) |
| Opening + closing `traverse_forest` (forest-level redundant rebuild of `leaf_indices`) | ~1.3× | high (`_step.py:2781, 2938, 3061` are all O(n × D × num_trees), three of them per sweep when one would do) |
| Kernel-launch tax (8-15k launches × 30 μs vs grow/prune's ~400) | ~3× | medium-low (range 2-5× based on launch-count and observed sub-bandwidth-floor) |
| Multiplicative interaction of the above | — | the listed factors aren't strictly multiplicative since XLA fusion couples them — see note below |

**Rough decomposition:** `3.5 × 1.8 × 1.1 × 1.3 × 2.5 ≈ 22×`. Floor is
~6×. `6 × 22 = 132`. Observed 87×. Within a factor of 1.5 of the
model — the model overstates somewhat, which is expected because XLA
fusion subsumes some of the listed factors (e.g., the per-tree opening
traversal at `_step.py:2781` is L2-cached for the first `_lml` of the
sweep, so it's not pure additive overhead).

**Honest summary:** the dominant overhead is the 5×-per-node
full-forest-traversal pattern (~3-4× of the 14× headroom over floor),
the kernel-launch tax for the per-depth depth-by-depth pipeline (~3×),
and the static-shape inability to do `R(N)` instead of `n` scatters
(~2×). These three together account for ~80% of the 14× headroom.

---

## 4. Optimization paths (code-based reasoning)

### 4.1 Stage B done right — subtree-scoped lml without de-fusion

**The Stage-B-as-shipped failure mode:** the 2026-05-17 redesign
introduced 10 separate sub-stages per depth (propose vmap → build st_prop
→ traverse_subtree vmap → 4× sum_resid → per-leaf marginal × 2 → heap
reduce × 2 → minperbot → MH → patch leaf_actual → descend node_of_point)
— each a separate XLA op. The launch-count went **up**, despite each op
being algebraically smaller. Net: 23% slower (`perturb-investigation-2026-05-26.md:80-86`).

**The fix:** use `lax.scan` over depths with a carry, so the entire
depth-loop body is **one fused kernel chain**. The carry holds
`node_of_point` (size n) and `leaf_actual` (size n) and a small accumulator
for accept counts. Inside one scan step:

- All 10 sub-stages remain semantically distinct but fuse at the XLA
  level because they share the carry — XLA's loop-fusion heuristics
  treat them as a single scan body.
- Crucially, **drop the redundant `_min_count_ok` traversal**: when you
  already have `leaf_prop` from the subtree traversal, the count comes
  from the same scatter that builds `prec_per_leaf` (count = scatter-add
  of `1`s on the same indices). One scatter per side, not two.

**Mechanism:** the subtree traversal at depth d traverses only
`D − d` levels instead of `D` (~3-4× saved at deep nodes, ~1× saved at
shallow). The carry of `leaf_actual` means the pre-move stats are
read off, not retraversed.

**Expected speedup:** the cost-model derivation in
`perturb-perf-redesign.md:163-185` gives `~5-6×` improvement over the
heap scan, which translates to **`~2×` over Stage A** (Stage A is already
~2.9× over heap scan). The 23% regression of the shipped Stage B is
the launch-tax dominating the FLOP savings; `lax.scan` over depths
addresses precisely that.

**Engineering cost:** mostly rewriting `_perturb_one_tree`'s depth loop
(`_step.py:2898-2932`) as a `lax.scan` body with explicit carries. The
helpers `_per_leaf_marginal_uv`, `_traverse_subtree`,
`_heap_subtree_reduce` already exist on the reverted branch — they're
correct, they just lived inside the wrong control-flow structure.
Estimate: **a few hundred lines of careful refactor + retest against
the chain-regression and statistical-parity tests**.

**Detailed-balance implications:** none — same MH formula, same
acceptance distribution.

**Confidence:** medium-high that ~2× lands, medium that 3× lands.
Risk: XLA's scan fusion might still emit many kernels per iter; if it
does, we're back to the launch-tax problem and Stage B at-scan still
loses. Mitigation: prototype the scan version and measure
**before** writing the full refactor — single afternoon experiment.

### 4.2 Hoisting `_perturb_get_lu_inclusive`

`_perturb_get_lu_inclusive` (`_step.py:2592-2727`) depends only on
`(var_tree, split_tree, max_split, node)` — it has **zero dependence on
residuals or X**. Within one perturb sweep, it's called once per node, but
the split_tree changes after each accepted move. So strict per-call
recomputation is necessary in the heap-scan formulation.

**But** in the depth-by-depth (Stage A) formulation, `split_tree` at a
node N depends only on accepts at depths shallower than N's depth.
At the start of depth d, `split_tree` is fixed — so `[L, U]` for
**every node at depth d** can be computed in one vmapped call at the
top of the depth iteration. Currently it's inside `_perturb_one_node`,
which is fine for vmapping (same depth → same fixed split_tree → vmap
sees a per-position node argument with shared split_tree), so it's
**already mostly hoisted by accident**.

**Saving:** ~5% of sweep wall (small constants over the per-node body).
**Not worth a refactor unless combined with §4.1.**

### 4.3 Cached `leaf_indices`

`Forest.leaf_indices` (`_state.py:197-198`) is maintained across grow/prune
steps. `step_perturb` currently **ignores this cache** — it traverses
fresh at `_step.py:2781` because the previous step's `leaf_indices`
might be stale relative to the start-of-sweep split_tree only if some
intervening step mutated split_tree without updating leaf_indices, which
is not the case in the standard pipeline (`step_trees` at
`_step.py:431-446` updates `leaf_indices` via `apply_grow_to_indices` +
non-local path).

**Action:** pass `bart.forest.leaf_indices[tree_idx]` into
`_perturb_one_tree` and use it as `pre_leaf_indices` instead of
re-traversing at `_step.py:2781`. **Cost: small refactor.** **Saving:
one full per-tree traversal per sweep = 200 traversals/sweep = ~25%
of the opening-traversal cost ≈ ~3% of total sweep.** Negligible alone,
useful in aggregate.

### 4.4 Sufficient-stat caching at sweep start

Compute `(s_j, n_j)` for all leaves once at sweep start (one
`sum_resid` per tree). Then for each perturb proposal at node N,
*incrementally* patch only the leaves in `L_N` by computing the
crossing observations' contribution and subtracting/adding.

In dense JAX with static shapes, the "incremental patch" must still
mask over all `n` observations per proposal (you can't gather just the
crossing obs and scatter them — gather output shape would be data-dependent).
So this collapses to: precompute leaf stats once (cheap, O(n) per tree),
but then per proposal still pay O(n) to compute the delta. **No
asymptotic win in dense JAX** — confirmed by `perturb-perf-redesign.md:104-113`.

The only way this becomes a real win is if the **delta computation can
be done sparsely** — i.e., in Pallas, where dynamic shapes are fine.
See §4.7.

### 4.5 Depth-stratified node subsampling

Subsample which internal nodes to perturb per sweep instead of all of
them. The cost concentrates at shallow depths (depth 0 has R(N) = n;
depth 5 has R(N) = n/32). So subsampling shallow nodes saves the most.

From §1.5's table, the per-depth cost breakdown for **traversal** is
roughly proportional to (depth-total column). Skipping depth 0 with
probability 0.5 → saves `0.5 × 3.0M / 10.5M ≈ 14%` of traversal cost per
tree. Skipping depths 0-1 with prob 0.5 → saves `0.5 × 5.5 / 10.5 ≈ 26%`.

**Detailed-balance implications:** Per Pratola 2021 survey (Algorithm 1,
quoted in `perturb-perf-redesign.md:194-200`), all internal nodes
perturbed per sweep is canonical. **Subsampling is still valid MH** if
the proposal kernel is symmetric and the choice of which node to perturb
is independent of the data — just a different chain that mixes slower
per sweep but cheaper per sweep. Trade-off is empirical.

**Expected wall savings:** 15-30% with depth-1-and-shallower
50%-subsampling. **Mixing cost: unknown.** Worth a quick experiment.

### 4.6 Multi-try MH (K candidates per node)

Per node, sample K cutpoint candidates, compute lml for each, accept by
Barker / MTM weighting. The `traverse_forest` X-read **is independent
of cutpoint value** — so K candidates share one traversal at the expense
of K scatter-adds.

At K=3: ~1.4× per-node cost (1 traversal + 3 scatters vs 1 + 1),
~3× chance of any candidate being accepted per node, so accept rate
goes up substantially. Net mixing improvement per sweep at ~1.4×
wall cost → potentially **2× mixing per second**.

**Detailed-balance:** MTM weights are well-known and benign.

**Engineering cost:** moderate — change `_perturb_one_node` to vmap
internally over K candidates, change MH ratio to MTM form. Maybe 2 days.

**Confidence:** medium. The mixing improvement is real per the MTM
literature; whether it actually closes the production cov90 gap is
empirical.

### 4.7 Single Pallas kernel per depth

**Why Pallas:** the algorithm-implementation impedance mismatch comes from
two specific dense-XLA constraints: (1) static shapes prevent
`R(N)`-sized scatters, (2) per-position vmap launches separate kernels
(even if XLA fuses some, the per-depth dispatch loop is python and
launches at least one kernel boundary per depth). Pallas removes both.

**Kernel design (depth-d kernel, n=500k, RTX 5000 Ada):**

- Grid: one block per (tree, depth-position) pair. 200 × max(2^(d-1))
  = up to 200 × 16 = 3,200 blocks at depth 5 — comfortable for 48-SM
  scheduling.
- Each block:
  - Reads X[:, observation_chunk] for its routed observations (use the
    cached `node_of_point` to know which observations are routed through
    this position's subtree).
  - Reads partial residuals for the same chunk.
  - Traverses subtree (D − d levels, ~6 reads per obs).
  - Accumulates per-leaf (sum_resid, count) into shared mem
    (`2^(D-d)` leaves × 12 bytes = up to 768 bytes/block at d=0,
    24 bytes at d=5).
  - Block-reduces (cross-warp) into per-position (sum, count) per leaf.
  - Computes per-leaf marginal locally, sums, emits scalar `lml_prop`.
- Shared mem: ~1KB/block — trivial vs 100KB/SM.
- Registers: ~32/thread — trivial vs 64KB/SM (allows ~1024 threads/block).
- Block size: 256 threads/block × R(N)/256 chunks per block.

**Saving:** kernel-launch count drops to **6 launches per tree per
sweep** (one per depth) instead of ~30-50. At 200 trees: **1,200
launches/sweep** vs current ~10k. Launch-tax drops from ~0.3 s to
~0.04 s. Plus the dense-XLA → sparse-scatter conversion eliminates the
~2× static-shape waste from §3. Combined estimate: **5-8× over Stage A**.

**Engineering cost:** Pallas is non-trivial. Writing, testing, debugging
a correct multi-depth perturb kernel against the Stage A reference is
a multi-week commitment (kernel correctness debugging on GPU is
notoriously painful). Plus: depth and `R(N)` are dynamic per-fit, so
the kernel must handle the `2^d` block-dimension variation either by
re-compilation per depth or by a single kernel with conditional logic.

**Detailed-balance:** identical math; just a different execution
substrate.

**Confidence:** the 5-8× speedup estimate has wide error bars (low
confidence on the 8× end, high confidence on the 3× end). The
engineering-cost estimate is high-confidence-painful.

### 4.8 Hybrid CPU offload (sanity baseline)

OpenBT's `subsuff` (`brt.cpp:499-521`) walks the tree pointer structure
and per-thread accumulates suff-stats — O(`R(N)`) naturally because
pointer-tree traversal doesn't materialize anything. On CPU, this is
~50 ns per observation × 500k = 25 ms per `subsuff` call, × 31 nodes =
**~775 ms per tree per sweep**, ×200 trees = **~155 s/sweep on CPU**.
Vs GPU's 0.946 s. **CPU is 165× slower.** Not a sanity baseline that
points anywhere useful — confirms GPU is the right platform but not
a path to faster.

### 4.9 Approximate lml via downsampled observations

Sample 10% of observations per proposal, scale stats up by 10×. Variance
of `s_j` estimate increases by 10×, so MH ratio noise increases. At
500k that's 50k per proposal — `s_j` is a sum of ~50k/64 = ~780
draws per leaf, plenty of CLT precision. **Detailed balance: BROKEN**
unless the same sample is used for forward and reverse proposals
(which still biases the chain — same observations appear in many
proposals across the sweep).

**Wall savings:** 10× per scatter. ~5× sweep overall (dominated by
traversal which is also 10× faster on subsample).

**Cost:** wrong chain. Sweep-quality unknown. Not recommended unless as
a pre-fit warm-up.

---

## 5. Recommended path

Ranked by (expected speedup × probability of working) / engineering cost:

1. **Stage-B-via-`lax.scan` prototype** (§4.1) — single afternoon to
   prototype the depth-loop as a `lax.scan` carry and measure kernel
   counts via JAX's HLO dump. If launch count drops by 3-5× (the
   expected outcome), proceed to full refactor. **Expected: 2× over
   Stage A, ~3 days to land.** Highest priority.

2. **Cached `leaf_indices` + drop redundant `_min_count_ok` traversal**
   (§4.3, §2.2) — drop both redundant ops. Tiny refactor, ~1 day,
   ~10-15% wall savings. Do this **as part of** the Stage-B refactor
   above (free win once you're touching the code).

3. **Multi-try MH at K=3** (§4.6) — orthogonal to (1), addresses
   **mixing-per-sweep** not wall-per-sweep. ~2 days. Worth doing
   *after* (1) if cov90 at production scale still doesn't close.

4. **Pallas single-depth kernel** (§4.7) — multi-week commitment;
   probable 3-8× over Stage A on top of (1)+(2). Only justified if
   the production SBC budget actually demands < 0.2 s/sweep at n=500k
   *and* the cov90 gap is shown to be solvable by more perturb sweeps
   per unit wall.

5. **Depth-stratified subsampling** (§4.5) — easy to try (~half day),
   chain-quality unclear. Worth a quick test.

NOT recommended: hybrid CPU (§4.8), downsampling (§4.9), per-node lu
hoisting alone (§4.2 — combine with §4.1 or skip).

### What next, after the n=500k longchain finishes

Two diagnostic experiments that constrain the decision tree:

1. **Dump HLO from the current Stage A `_perturb_one_tree`** at
   n=500k and count kernel launches. This tells us whether we're
   launch-tax-limited (favours §4.1 and §4.7) or memory-bandwidth-limited
   (favours §4.7 alone). One-hour experiment.

2. **Prototype the `lax.scan`-over-depth Stage B** without subtree
   scoping — keep the full-forest lml, just restructure the depth loop.
   Measures whether `lax.scan` alone closes the launch-tax gap. If
   it does, the subtree-scope work becomes a smaller incremental win
   on top.

The order matters: do (1) before deciding whether Pallas is even
worth scoping. If launches are <2k/sweep, Pallas's main benefit
evaporates and Stage-B-done-right is the entire optimization budget.
If launches are >5k/sweep, Pallas is the eventual destination and
Stage-B-via-scan is the bridge.

---

## Appendix: arithmetic checks

- Floor ratio at D=6: `n × D² / (n × D + small) = 36 / 7 ≈ 5.1×`. ✓
- Observed Stage A / grow/prune at n=500k: `0.946 / 0.011 = 86×`. ✓
- Per-tree per-node lml calls: 31 internal × 2 (old+prop) = 62 per
  sweep per tree. ✓ (`_step.py:2862`)
- Per-tree `traverse_forest` calls in the sweep:
  - 1 opening (`_step.py:2781`)
  - 2 per node × 31 nodes = 62 in `_lml` (`_step.py:2794`, called
    from `_step.py:2862` for both pre and post)
  - 1 per node = 31 in `_min_count_ok` (`_step.py:2812`)
  - 1 closing per-tree (`_step.py:2938`)
  - = 95 per tree
- Plus 1 closing across all trees (`_step.py:3061`)
- Total per sweep: `200 × 95 + 1 ≈ 19,000` traversal-equivalents (each
  is O(n × D) read-compare). At n=500k, D=6: `19,000 × 3M = 57 G ops`.
  At memory bandwidth 640 GB/s and 4B/read: `57G reads × 4B / 640 GB/s =
  0.36 s` if every read missed L2. Observed 0.946 s suggests ~40% cache
  hit + launch overhead — consistent with the 8-15k launch-count estimate
  in §2.3.
