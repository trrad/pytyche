## Context

The proposal motivates *why* we need topology-level observability: every local-MH
sampler knob we've tested leaves cov90 stuck at ~0.66 at n=250k×4ch, and
sigma²-level diagnostics (R-hat, ESS) are healthy in the same runs. Pratola
(2016) identifies tree-structure stagnation as a BART failure mode that
traditional convergence diagnostics miss. We need an instrumentation layer
that surfaces tree-mobility before we commit to building a new MH proposal kernel
(rotation, perturb-CV, particle Gibbs) on a guess.

The change is **purely additive observability**: no sampler change, no PRNG
consumption change when the flag is off, no fingerprint change for existing
callers. New surface is opt-in via a `retain_topology_history` flag on
`GPUBCFConfig` and an optional `topology_history` field on
`JointGPUBCFResult`.

Architecture context the design must respect:
- `fit_joint_hurdle_bcf` (`pytyche.bcf.hurdle.model`) drives the multi-chain
  vmap; the per-iter MCMC kernel runs inside `_hurdle_step_forest`
  (`pytyche.bcf.hurdle.step`) which itself wraps a `lax.scan` over trees.
- `_hurdle_step_forest` already returns per-tree `accepted_all` booleans from
  its Stage-2 scan. The retention pipeline extends the scan output channels.
- The recent `gpu-hurdle-parallel-lml` work hoisted likelihood factors into
  Stage 1's parallel pre-compute. Topology retention plugs into Stage 2
  (sequential scan) outputs, not Stage 1, so the new addition does not affect
  the parallel-LML fast path.
- Diagnostics live in `pytyche.bcf.diagnostics`. Adding a topology module
  there keeps the import graph clean (diagnostics already imports nothing
  from `pytyche.bcf.hurdle`).

## Goals / Non-Goals

**Goals:**

- Define a **stable, vmap-friendly per-tree topology hash** with explicit
  invariants: deterministic given (var_tree, split_tree); identical hashes
  imply structurally identical trees up to negligible collision probability;
  insensitive to leaf parameter values (alpha/beta/gamma).
- Provide an **opt-in retention path** that records per-iter (chain, tree)
  hashes plus the move metadata needed to compute aggregate metrics, with
  zero PRNG / numerical effect when off, **and that works uniformly across
  both `per_leaf_gamma=False` (Normal-Normal severity, default) and
  `per_leaf_gamma=True` (Normal-Gamma severity, legacy opt-in) paths**.
  See D11 for the consolidation move that enables this.
- Provide aggregate metric helpers (`compute_topology_metrics`) and surface
  them through `compute_slim_diagnostics` so the existing
  `calibration_sweep_v2.py` pipeline emits topology metrics automatically.
- Make the data structures testable in isolation: `topology_hash`,
  `TopologyHistory` aggregation, and metric computation are pure functions
  exercisable without a real BCF fit.

**Non-Goals:**

- Any change to the sampler, proposal kernel, or PRNG consumption.
- Any change to existing result fields or fingerprints when
  `retain_topology_history=False` (the default).
- Per-leaf-value tracking (we hash *structure only*; leaf values can vary
  freely without affecting the topology identity).
- Hash function fidelity beyond "negligibly small collision rate at our
  scales" — this is observability, not cryptography. A 64-bit polynomial
  hash is sufficient.

## Decisions

### D1. Hash is a pair of uint32 lanes (~64 bits of entropy) over the canonicalized (var, split) integer arrays.

JAX defaults disable x64 dtypes — `jnp.int64` silently truncates to `int32`
unless `jax_enable_x64=True` is set globally. We deliberately do NOT flip
that flag (memory + downstream-dtype implications across the entire
library). Instead, the JAX-side hash returns two uint32 lanes (`hash_lo`,
`hash_hi`) computed by two independent polynomial hashes with different
(P, modulus) parameters. Combined entropy is ~2^64: per-pair collision
probability is ~2^-64 (≈ 5×10^-20), and the birthday bound for any
collision across N distinct trees is ≈ N² / 2^65. At our scales
(N ≤ 10^6 distinct trees per fit across all chains), birthday probability
is ≈ 3×10^-8 — well below detection. Sufficient for diagnostics; not a
correctness boundary.

Canonical input pre-processing: bartz uses `split_tree[k] == 0` as the
leaf flag (predictor index 0 is a valid internal split variable per
`bartz-ref/src/bartz/grove.py:237`). The hash MUST zero out `var_tree[k]`
wherever `split_tree[k] == 0` before hashing, so two structurally-identical
trees with stale `var_tree` values at leaf positions produce the same hash.

```python
# pseudocode
canonical_var = jnp.where(split_tree != 0, var_tree, 0)
# combine var (8 bits effective, ≤ num_features) and split (8 bits, ≤ num_cuts)
combined = canonical_var.astype(jnp.uint32) * (2**8) + split_tree.astype(jnp.uint32)
# Prime-power table is sized from input length (not pre-computed at module
# load with a hard-coded length). `GPUBCFConfig.max_depth` is configurable
# (`src/pytyche/bcf/config.py:100`), so the tree_size dimension is dynamic
# at trace time. We compute the power sequence once per JIT-trace via
# jnp.cumprod, which JAX folds into the kernel as a constant table.
positions = jnp.arange(combined.shape[-1], dtype=jnp.uint32)
powers_lo = jnp.cumprod(jnp.full_like(positions, P_LO))  # length tree_size
powers_hi = jnp.cumprod(jnp.full_like(positions, P_HI))
hash_lo = jnp.sum(combined * powers_lo, dtype=jnp.uint32)
hash_hi = jnp.sum(combined * powers_hi, dtype=jnp.uint32)
```

Storage on the host: post-fit, the two lanes are combined to a NumPy
`uint64` for ergonomic comparison (`np.uint64((hi << 32) | lo)`). NumPy
supports uint64 freely; only the JAX runtime has the x64 constraint.
`TopologyHistory.hashes` is therefore a NumPy `uint64` array.

Alternatives considered:
- *Enable `jax_enable_x64`*: global side effect on every downstream JAX
  computation in the library. Rejected.
- *Python `hash(tuple(...))`*: not vmap-friendly; cannot be used inside JIT.
- *xxhash-style construction*: better collision properties but more code for
  negligible benefit at our scale; defer if collision rate ever matters.

### D2. Retention pipeline is extra output channels on the existing Stage-2 scan, with the JIT-cache flag living at the chunk-function level.

`_hurdle_step_forest` already returns `accepted_all` from its `lax.scan`.
We add per-tree-per-iter outputs: `hash_lo`, `hash_hi` (uint32 each),
`move_type` (uint8: 0=grow, 1=prune), and `internal_node_count` (int32).
Memory per (chain, iter, tree) entry: 4 + 4 + 1 + 1 + 4 = 14 bytes. At
production defaults (4 chains × 300 iters × 250 trees): ~4.2 MB per fit
— small enough to retain by default if we wanted, kept opt-in for
predictability.

The JIT cache boundary in our codebase is NOT `_hurdle_step_forest` itself
but the **per-chunk functions assembled by `_make_chunk_fn`** in
`pytyche.bcf.hurdle.orchestration` (around `orchestration.py:163`). These
chunk functions are `jax.jit`-decorated with `static_argnums` and the
results are cached in `_chunk_fn_cache` keyed by shape + behavioural flags.
The retention flag must therefore:
- Be added to the chunk-function cache key
- Be a static argument of the chunk function (so XLA-codegen branches on it)
- Propagate the same flag into `_single_chain_step` and `_hurdle_step_forest`
  so the inner scan body emits or omits the extra retention channels

When `retain_topology_history=False`, the cached chunk function compiles to
bitwise-identical XLA codegen to current HEAD (the retention path is dead
code under the static-false branch). When `True`, a second cache entry
compiles. **Cost: one extra compile on first opt-in per chunk-length.**

Alternatives considered:
- *Always retain, discard if flag off*: unnecessary memory for the common
  case and clouds the contract.
- *Post-hoc re-traversal of accepted moves*: complex and fragile;
  reconstructs information the scan already has at sample time.

### D3. Move-type tracking via existing proposal output.

`_propose_single_tree_with_move` already returns a `HurdleMove` pytree
containing `grow: bool` per tree. We thread this through the scan as one of
the new output channels (**uint8: 0 if grow, 1 if prune** — single
canonical encoding used uniformly across spec, design, and tasks).
Acceptance is already tracked.

The combination `(accepted, move_type)` lets us compute four counts per
slice of interest: `grow_proposal_count`, `grow_accepted_count`,
`prune_proposal_count`, `prune_accepted_count`. Rates are derived from
the counts (see D9 for empty-denominator handling).

The `move_type` field uses uint8 specifically to leave room for future move
types (rotate=2, perturb-cv=3, etc.) without a schema break.

### D4. Aggregation is in NumPy on the host, not JAX.

Aggregate metrics (distinct hash count, transition rate, rotatable-node
count) are computed post-fit in NumPy. Reasons:
- `jnp.unique` returns dynamic-shape arrays — awkward in JIT.
- Aggregation runs once per fit, not per iter; no perf concern.
- NumPy code is easier to test in isolation.

The retained `TopologyHistory` is therefore returned as NumPy arrays (copied
off-device once at end-of-fit). This matches the pattern of existing result
fields like `tau_samples`.

### D5. `TopologyHistory` is a frozen dataclass with explicit shape contracts.

```python
@dataclass(frozen=True)
class TopologyHistory:
    hashes:                np.ndarray  # uint64, shape (n_chains, n_iters_total, n_trees_total)
    move_type:             np.ndarray  # uint8,  shape (n_chains, n_iters_total, n_trees_total)
    accepted:              np.ndarray  # bool,   shape (n_chains, n_iters_total, n_trees_total)
    internal_node_count:   np.ndarray  # int32,  shape (n_chains, n_iters_total, n_trees_total)
    burnin_iters:          int         # number of leading iters that are burn-in
    num_trees_mu:          int         # split between mu (prognostic) and tau (treatment) forests
```

`n_iters_total = num_burnin + num_mcmc` (the full chain length, including
burn-in — useful for trace plots showing the burn-in transient).
`n_trees_total = num_trees_mu + num_trees_tau`. The first `num_trees_mu`
columns of the trees axis are the prognostic forest; the remaining
`num_trees_tau` columns are the treatment forest. The `num_trees_mu` int
field is retained so post-hoc forest-aware aggregation doesn't depend on
re-fetching the original `GPUBCFConfig`.

Hash storage is NumPy `uint64` (combined from the two `uint32` lanes
emitted by the JAX hash kernel; see D1).

`internal_node_count` is the count of non-root heap positions where
`split_tree != 0`. This is an **upper bound on the number of rotatable
internal edges** per Pratola §4 — not every internal node has a valid
rotation under split-rule constraints, but the count is cheap, monotone,
and sufficient as a structural-density indicator. We do not call it
"rotatable count" to avoid implying we account for all rotation
admissibility constraints (which would require min_samples_leaf + split
re-validation, deferred).

Aggregation helpers compute metrics from this structure post-fit.

### D6. `compute_slim_diagnostics` is extended, not replaced.

Existing callers of `compute_slim_diagnostics` (which today returns a
`dict[str, Any]`) keep working — the function silently adds `topology.*`
keys when `diag.topology_history is not None`, and emits nothing otherwise.
The change is backwards-compatible by construction. Existing keys are
unchanged.

### D7. Internal-node count is computed at-scan-time, not post-hoc.

For each tree at each iter, count the non-root heap positions where
`split_tree[k] != 0` (bartz's leaf flag is `split_tree == 0`, not
`var_tree == 0` — predictor index 0 is a valid split variable per
`bartz-ref/src/bartz/grove.py:237`). This is a one-line `jnp.sum` per
tree, vmap-trivial, emitted as a retention channel. Computing post-hoc
would require re-traversing the trees, which is silly when we have the
heaps in hand.

### D8. Aggregate metrics emit pooled + per-forest variants.

BCF separates the prognostic (mu) and treatment (tau) forests precisely
because they have different prior calibration (Hahn-Murray-Carvalho 2020).
With production defaults of 200 mu trees vs 50 tau trees, a pooled metric
weights the mu forest 4× more than tau — which would mask tau-forest
stagnation in the metric we actually care about (the tau forest is what
expresses CATE). `compute_topology_metrics` emits each metric three times:
- pooled (over all `n_trees_total` trees) — keys `topology.<name>`
- mu-only (over the first `num_trees_mu` trees) — keys `topology.mu.<name>`
- tau-only (over the remaining `num_trees_tau` trees) — keys `topology.tau.<name>`

The pooled variants are retained for back-compat with downstream tooling
and because some metrics (overall accept-rate sanity) don't care about
forest. The forest-specific variants are the load-bearing ones for the
coverage-vs-mobility analysis.

### D9. Counts and rates emitted together; rate is NaN when denominator is zero.

`compute_topology_metrics` emits raw counts (`grow_proposal_count`,
`grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count`) per
slice (pooled, mu, tau) alongside the derived rates. When a denominator is
zero (e.g., no prune proposals in the post-burn-in window for the tau
forest), the rate is reported as `float('nan')` rather than `0.0` —
explicit signal that the rate is undefined, not zero.

This guards against the pathology where empty-denominator rates would
otherwise silently look indistinguishable from "all proposals rejected".

### D10. Topology lifetime / run-length is reported alongside transition rate.

In the current grow/prune-only sampler, an accepted structural move IS a
topology transition. So `transition_rate_mean ≈ structural_accept_rate` —
they carry largely the same information. To get an additional signal about
*how long* the chain stays on a topology (which is the actually-useful
quantity for the rotation hypothesis), we also emit `mean_run_length`: the
mean length of constant-hash runs in each (chain, tree)'s iter trace,
averaged across (chain, tree). A frozen chain has `mean_run_length =
n_iters_post_burnin`; a maximally mobile chain has `mean_run_length ≈ 1`.

Computed in NumPy post-fit (one `np.diff` + run-length-encoding per chain
trace); cheap.

### D11. Consolidate the NG and NN paths on `_propose_single_tree_with_move`.

`_hurdle_step_forest` has two sequential-body variants in
`src/pytyche/bcf/hurdle/step.py`: `sequential_body_ng` (legacy Normal-Gamma
severity, called when `per_leaf_gamma=True`) and `sequential_body_nn` (the
NN fast path, called when `per_leaf_gamma=False`). The NG path currently
calls `_propose_single_tree` (`step.py:91`), which discards move metadata;
the NN path calls `_propose_single_tree_with_move` (`step.py:105`). The
wrapper at `src/pytyche/bcf/hurdle/proposals.py:193` computes the move
information **even in the NG path** and then drops it on the floor.

For topology retention, both paths need the move type (grow vs prune).
Rather than maintain a "retention works on NN only" restriction, **this
change switches the NG path to also call `_propose_single_tree_with_move`**
and propagates `(hash_lo, hash_hi, move_type, internal_node_count)` as
additional scan outputs from `sequential_body_ng` symmetric to
`sequential_body_nn`. Net code change: small (~60 LOC of mirroring); net
effect on parallel-paths maintenance: **negative** (one fewer divergence
between the two bodies, since they now share the proposal interface and
retention contract).

The NG path does NOT use the move metadata for its log-likelihood ratio
(it does full recompute, not the O(1) move-aware ratio from
`gpu-hurdle-parallel-lml`). So the move tuple is purely a retention input
on the NG side, while still serving as the O(1) ratio's input on the NN
side. No NG sampler behaviour changes; only the discard of `_move` from
the wrapper goes away.

Alternative considered: keep the NG path on the move-discarding
`_propose_single_tree` and reconstruct move type post-hoc from
old-vs-new tree comparison. Rejected: the existing wrapper already
returns the move; rebuilding it elsewhere is strictly more code.

## Key Type Contracts

| Spec requirement | Type signature |
|------------------|----------------|
| Topology hash invariants (capability `bcf-topology-diagnostics`) | `topology_hash_lanes(var_tree: Int32[Array, "tree_size"], split_tree: Int32[Array, "tree_size"]) -> tuple[UInt32[Array, ""], UInt32[Array, ""]]`. Pure, deterministic, vmap-trivial. Canonicalizes inputs by zeroing `var_tree` where `split_tree == 0`. Host-side helper `combine_lanes(lo: np.uint32, hi: np.uint32) -> np.uint64` produces NumPy uint64 for storage. |
| Per-iter retention (capability `bcf-topology-diagnostics`) | When `retain_topology_history=True`, the per-chunk JIT'd function emits four additional per-tree-per-iter scan outputs: `hash_lo: UInt32[..., num_trees]`, `hash_hi: UInt32[..., num_trees]`, `move_type: UInt8[..., num_trees]` (0=grow, 1=prune), `internal_node_count: Int32[..., num_trees]`. |
| `TopologyHistory` shape (capability `bcf-topology-diagnostics`) | Frozen dataclass with `hashes: uint64 ndarray`, `move_type: uint8 ndarray`, `accepted: bool ndarray`, `internal_node_count: int32 ndarray` all of shape `(n_chains, n_iters_total, n_trees_total)`, plus `burnin_iters: int`, `num_trees_mu: int`. |
| Aggregate metrics (capability `bcf-topology-diagnostics`) | `compute_topology_metrics(history: TopologyHistory) -> dict[str, float \| int]`. Float values for rates/means/medians (NaN allowed for empty-denominator rates); int values for the four raw count fields. For each of the base metrics (`n_distinct_per_chain_tree_median`, `transition_rate_mean`, `mean_run_length`, `grow_accept_rate`, `prune_accept_rate`, `internal_node_count_mean`), emit pooled `topology.<base>`, mu-only `topology.mu.<base>`, and tau-only `topology.tau.<base>`. Plus raw counts (`grow_proposal_count`, `grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count`) per slice. |
| `GPUBCFConfig` extension (capability `bcf-public-api`, modified) | New field `retain_topology_history: bool = False` appended. Current dataclass has **26 fields** (per `tests/test_bcf/test_contract.py:113` `CONFIG_FIELDS_SNAPSHOT`, including `per_leaf_gamma` added in `gpu-hurdle-parallel-lml`); this change makes it **27**. The standing `openspec/specs/bcf-public-api/spec.md` is stale at "25 fields" and will be synced via `/opsx:sync` after this change archives. |
| `JointGPUBCFResult` extension (capability `bcf-public-api`, modified) | New optional field `topology_history: TopologyHistory \| None = None`. Position appended; `RESULT_FIELDS_SNAPSHOTS["JointGPUBCFResult"]` must be updated. |
| `compute_slim_diagnostics` extension (capability `bcf-topology-diagnostics`) | When `diag.topology_history is not None`, output dict gains `topology.*`, `topology.mu.*`, and `topology.tau.*` keys per the aggregate-metrics row above. Keys absent otherwise. |
| `calibration_sweep_v2.py` CLI extension | New `--retain-topology` argparse flag forwarded to `GPUBCFConfig.retain_topology_history`. `summary.json` rows pick up the new keys automatically via the slim-diagnostics integration. |

## Risks / Trade-offs

- **JIT cache miss on first opt-in.** When `retain_topology_history=True` is
  passed, JAX compiles a second variant of `_hurdle_step_forest`. ~10s extra
  startup on first fit with the flag set. → Mitigation: documented as expected;
  no impact on default code path.

- **Snapshot-test maintenance.** `bcf-public-api` keeps `CONFIG_FIELDS_SNAPSHOT`
  and `RESULT_FIELDS_SNAPSHOTS` to detect drift. Adding a field requires
  updating those snapshots, and a misconfigured snapshot becomes a layer-0
  contract failure. → Mitigation: tasks include explicit snapshot updates.

- **Hash collisions in pathological cases.** The combined 64-bit polynomial
  hash has per-pair collision probability ≈ 2^-64 (≈ 5×10^-20). The
  birthday bound for any collision across N distinct trees is ≈ N² / 2^65.
  At our scales (N ≤ 10^6 distinct trees per fit across all chains),
  birthday probability is ≈ 3×10^-8 — well below detection. → Mitigation:
  acceptable for diagnostic use; not a correctness boundary. If a future
  use case needs collision-free comparison, swap to a wider hash without
  breaking the contract.

- **Memory cost at very large `num_mcmc`.** Retention scales linearly in
  iters. Per-entry cost is 14 bytes (8-byte uint64 hash + 1-byte move_type
  + 1-byte accepted + 4-byte internal_node_count). At production defaults
  (4 chains × 300 iters × 250 trees): ~4.2 MB per fit. At 10,000 iters
  with the same shape: ~140 MB per fit (~35 MB per chain). → Mitigation:
  documented in the flag's docstring; pragmatic ceiling enforced by
  typical sweep config rather than code.

- **Topology hash is not invariant under symmetric tree relabelings.** Two
  trees that produce identical predictions but have different (var, split)
  arrangements get different hashes. → Mitigation: for our purpose (measuring
  whether the chain visits multiple structures), this is correct behaviour —
  we WANT to count distinct sample-time topologies. If a future use case
  needs prediction-equivalence-class hashing, that's a separate capability.

- **Diagnostic sweep result is the bottleneck on the broader decision.**
  Implementing this change is cheap (~3 days). But the *decision* it
  unblocks depends on running the actual diagnostic sweep and interpreting
  results, which requires GPU time + judgement. → Mitigation: ship the
  capability and the documented diagnostic sweep together as part of this
  change so the decision-input is materialized, not deferred.

## Open Questions

- **Should we record per-iter sigma² alongside topology hashes?** Existing
  result fields already carry sigma2_samples for the MCMC iters but not
  for burn-in. If we're recording per-iter topology anyway, including the
  matching per-iter sigma² lets us correlate topology stagnation with
  sigma² mixing. Cheap to add, but expands the data structure. **Lean: no
  for v1, keep the data structure tight; add later if useful.**
