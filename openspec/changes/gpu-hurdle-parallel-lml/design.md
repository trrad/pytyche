## Context

GPU hurdle BCF, the primary use case for SBC sweeps and zero-inflated revenue
inference, achieves ~4× speedup over CPU stochtree at the bench's production
sizes (`bench/results.csv` 2026-05-08). Continuous and binary BCF — which
delegate to bartz's `step_trees` unchanged — achieve 17–63× speedup on the
same hardware, growing strongly with `n`.

A focused `jax.profiler.trace()` at n=250k 1ch (script:
`bench/runs/run_gpu_profile.py`, traces in `bench/runs/gpu_profile_2026-05-08/`)
shows the kernel-launch counts and per-iter GPU compute are nearly identical
between continuous and hurdle for the SAME number of iterations:

- continuous `while.13`: 6.4s for 300 iters → 21 ms/iter on GPU
- hurdle `while.13`: 6.7s for 50 iters (one chunk) → 134 ms/iter on GPU
- both: ~245k–249k small kernel launches per `while`

Hurdle does ~6× more work per iteration. Reading `bartz-ref/src/bartz/mcmcstep/_step.py`:

- bartz's `accept_moves_parallel_stage` (lines 285-386) pre-computes
  `prelkv` (per-tree likelihood-ratio factors) and `prelf` (per-tree
  leaf-posterior factors with pre-sampled noise) ONCE per iteration via vmap
  across trees. These depend only on proposal structure and current
  hyperparameters, not on residuals.
- bartz's per-tree sequential `lax.scan` body (`accept_move_and_sample_leaves`,
  lines 977-1068) is then ~50 lines: one `sum_resid` scatter-add, one
  element-wise likelihood ratio against pre-computed factors, one leaf
  posterior sample (einsum), one residual update.
- bartz's `compute_likelihood_ratio` (lines 1187-1259) operates only on the
  3 leaves whose count/structure changed (`move.left`, `move.right`,
  `move.node`) — O(1) per tree, not O(`tree_size`).

Our `_hurdle_step_forest` (`src/pytyche/bcf/hurdle/step.py:21-206`) instead
recomputes `_log_marginal_hurdle_tree_ng` twice per tree (current + proposed),
each call doing 2× scatter-adds (`_hurdle_sufficient_stats`
+ `_hurdle_sufficient_stats_ng`) and full-tree lml summation —
~4–6× more scatter-adds and O(`tree_size`) lml work per tree.

The CPU comparison rules out "hurdle is harder": CPU hurdle and CPU continuous
have the same per-visitor wallclock (3.02 vs 3.10 ms at 250k 1ch). The 4×
ceiling is implementation-specific to our GPU code path.

## Goals / Non-Goals

**Goals:**
- Hurdle GPU per-iter wallclock ≤ 2× continuous GPU per-iter at n=250k 1ch
  (currently 6×). Validated by `bench/runs/run_gpu_profile.py` re-run.
- Hurdle 4ch GPU speedup ≥ 12× at n=750k (currently 4.5×). Validated by
  bench re-run after the change.
- Layer 0–3 contract suite passes (`tests/test_bcf/test_contract.py`).
  Fingerprints may change for the default path if we change behaviour;
  document expected delta.
- Hurdle SBC R(p) calibration unchanged within MC noise vs pre-refactor
  baseline (validated via 50-seed smoke sweep on `clustered_realistic`).
- Internal restructure only — no public API change beyond an optional
  `per_leaf_gamma` flag on `GPUBCFConfig`.

**Non-Goals:**
- Pallas-level kernel rewrite. Skipped because bartz operates at standard
  JAX level and algorithmic restructure recovers most of the gap.
- C++/CUDA extension to bartz. Long-term option; not justified for a
  one-off optimization.
- Removing chunked execution in `orchestration.py`. The chunking overhead
  is ~25% of hurdle wall, secondary to the 6× per-iter GPU compute gap
  this change addresses. A separate change (`gpu-hurdle-chunking`) can
  address it later.
- Changing the joint hurdle statistical model itself (Linero 2020 + BCF
  mu/tau is preserved). Only the GPU compute schedule changes.

## Decisions

### D1: Per-leaf gamma → `GPUBCFConfig.per_leaf_gamma: bool = False`

The current implementation samples a per-leaf gamma multiplier per tree per
iteration in the sequential scan body (`step.py:154-166`), with per-obs
precision `tau_0 * tau_hat` updated multiplicatively after each tree. Per
`docs/concepts/hurdle-bcf-research.md:308-309`, this contributes +2.2%
coverage at 90% nominal but doesn't fix the structural BART coverage gap
(SBC R(p) recalibration handles the rest).

The sequential dependency (each tree's precision depends on prior trees'
sampled gammas) blocks the severity-channel parallelization we want.

**Decision: introduce a new opt-in flag, default off.**

```python
@dataclass
class GPUBCFConfig:
    ...
    per_leaf_gamma: bool = False  # NEW
```

- `False` (new default): drop per-leaf gamma entirely. `tau_hat` is fixed
  at 1.0; severity sufficient stats become plain Normal-Normal (no
  precision weighting), enabling full parallel pre-compute. Severity
  per-leaf prior reverts to the pre-NG conjugate Normal-Normal form.
- `True`: fall back to the sequential-aware path that mirrors current
  behaviour, preserving the +2.2% coverage benefit. Useful for SBC sweeps
  where the marginal coverage matters and the slowdown is acceptable.

**Alternatives considered:**
- *Keep gamma always-on, just hoist what we can*: rejected. The severity
  channel is half the per-tree work; parallelizing only conversion gets
  us partway. The user's framing — "the entire point of the GPU is
  parallel lml" — argues for the full optimization.
- *Remove gamma entirely*: rejected. Lose access to the +2.2% coverage
  benefit even for users who want to pay for it. SBC users may want it.
- *Stale-gamma approximation* (sample gamma once per iteration based on
  iter-start residuals): rejected. Statistically NOT identical; would
  need its own SBC validation to justify.

### D2: Three-stage restructure mirroring bartz

`_hurdle_step_forest` is restructured into:

```
Stage 1 — parallel-vmap-across-trees (run ONCE per iteration):
  - propose grow/prune  (already vmap'd, unchanged)
  - count_trees, prec_trees per leaf  (NEW: hoisted from inside lml)
  - precompute_likelihood_terms_hurdle → (prelkv_conv, prelkv_sev)
      Per-tree likelihood-ratio factors. Conv channel always; sev channel
      only if per_leaf_gamma=False (no precision dependency).
  - precompute_leaf_terms_hurdle → (prelf_alpha, prelf_beta[, prelf_gamma])
      Per-tree leaf posterior factors with pre-sampled noise.

Stage 2 — sequential lax.scan over trees:
  Per tree:
    - sum_resid_conv (1 scatter-add)
    - sum_resid_sev  (1 scatter-add; uses precision if per_leaf_gamma=True)
    - log_lk_ratio = lml_hurdle_ratio(move, sum_resid, prelkv_conv, prelkv_sev)
        O(1): only touches move.{node, left, right} leaves, not all 64
    - accept = (log_u <= log_lk_ratio)
    - sample alpha, beta leaves using prelf_*
    - if per_leaf_gamma: sample gamma, update tau_hat (sequential)
    - backfit residuals
    - leaf_indices, alpha_trees, beta_trees, gamma_trees update

Stage 3 — parallel-vmap-across-trees (already exists, unchanged):
  - apply accepted structural moves to var_tree, split_tree
```

Per-iter scatter-add count drops from ~1500 (current) to ~500 (3× reduction).
Per-tree lml work drops from O(tree_size) full-tree sums to O(1)
move-leaf-only sums (~64× reduction on this term).

**Reference:** `bartz-ref/src/bartz/mcmcstep/_step.py:285-386` (parallel stage),
`:859-924` (sequential scan), `:976-1068` (per-tree body), `:1187-1259`
(likelihood ratio).

### D3: lml ratio, not full lml current+proposed

Replace dual `_log_marginal_hurdle_tree_ng` calls (one for current, one for
proposed, subtracted) with `_log_marginal_hurdle_ratio(move, sum_resid_left,
sum_resid_right, prelkv_conv, prelkv_sev)` that operates only on the
3 leaves whose sufficient stats actually change.

Mathematically equivalent to `lml(proposed) - lml(current)` because all
unchanged leaves' lml contributions cancel. Concrete saving: instead of
2 × O(tree_size) per-tree lml work, we do 2 × O(1) per-tree.

### D4: Sufficient-stats infrastructure

`_hurdle_sufficient_stats` and `_hurdle_sufficient_stats_ng` (`lml.py:47-244`)
remain — they're the residual-dependent scatter-add primitives that must
stay in the sequential scan. But they'll be called once per channel per
tree (not 4–6× per tree as today). With `per_leaf_gamma=False` the NG
variant is unused entirely and can be lazy-imported only when the flag
is on.

`_fused_scatter_add` (`kernels.py:30`) batched contention-reduction
already matches bartz's pattern — no change needed there.

### D5: JIT compilation boundaries

The change preserves the existing JIT boundary structure:
- `_make_chunk_fn` (`orchestration.py:120`) JITs `run_burnin_chunk` and
  `run_sampling_chunk` with `chunk_length` as `static_argnums`.
- Inside, the inner `one_iter` body calls `_single_chain_step` which
  calls `_hurdle_step_forest`. None of these are independently JIT'd.
- `_hurdle_step_forest` becomes structurally simpler but its callable
  signature is unchanged. Existing JIT cache keys are preserved.

The new `_precompute_likelihood_terms_hurdle` and
`_precompute_leaf_terms_hurdle` functions are pure JAX primitives called
inside the existing JIT boundary — they do not need their own `@jit`.

### D6: Default-path behavioural change → fingerprint update strategy

Setting `per_leaf_gamma=False` changes the posterior (no per-leaf precision
heteroscedasticity → small but real change in tau_hat distribution → small
change in resulting CATE samples). Layer 2/3 contract tests
(`tests/test_bcf/test_contract.py`) include fingerprints captured against
the gamma-on path.

Two ways to handle:

(a) **Update fingerprints to the new default** and add explicit
    `per_leaf_gamma=True` test cases that match the old fingerprints.
(b) **Keep contract tests on `per_leaf_gamma=True`** (set explicitly in
    test config), no fingerprint changes.

**Decision: (a).** The contract suite should reflect the production default.
Old behaviour stays accessible via opt-in test cases. Fingerprint updates
are a one-time cost; ongoing test maintenance reflects the actual default.

## Key Type Contracts

```python
# config.py — additive non-breaking
@dataclass
class GPUBCFConfig:
    per_leaf_gamma: bool = False

# lml.py — new
def _precompute_likelihood_terms_hurdle(
    count_trees: jax.Array,           # (num_trees, tree_size) — leaf counts
    move_counts: Counts,              # per-tree move (left/right/total counts)
    tau_conv_prior: jax.Array,        # (,) scalar — conv leaf prior cov_inv
    tau_sev_prior: jax.Array,         # (,) scalar — sev leaf prior cov_inv
    a_tau_ng: jax.Array, b_tau_ng: jax.Array, kappa_ng: jax.Array,
    per_leaf_gamma: bool,             # static
) -> tuple[PreLkHurdleConv, PreLkHurdleSev]:
    ...

def _precompute_leaf_terms_hurdle(
    key: jax.Array,
    count_trees: jax.Array, prec_trees: jax.Array | None,
    tau_conv_prior: jax.Array, tau_sev_prior: jax.Array,
    per_leaf_gamma: bool,             # static
) -> tuple[PreLfAlpha, PreLfBeta, PreLfGamma | None]:
    ...

def _log_marginal_hurdle_ratio(
    move: Moves,                      # bartz-style move struct
    sum_resid_conv: jax.Array,        # (tree_size,) — already scattered
    sum_resid_sev: jax.Array,         # (tree_size,) — already scattered
    prelkv_conv: PreLkHurdleConv,
    prelkv_sev: PreLkHurdleSev,
) -> jax.Array:                       # scalar log ratio
    ...

# step.py — restructured signature unchanged
def _hurdle_step_forest(...) -> tuple[..., accepted_all]:
    ...  # 3-stage as in D2
```

## Risks / Trade-offs

[**Statistical regression on default path**] Removing per-leaf gamma changes
the posterior. Empirical evidence (`hurdle-bcf-research.md`) says it costs
2.2% coverage at 90% nominal, but that was measured on `clustered_realistic`
specifically. → **Mitigation**: 50-seed SBC smoke sweep on the same fixture
during validation. If R(p) regresses by more than 5% at 90% nominal,
reconsider default. Users who need the +2.2% can opt in.

[**Contract fingerprint churn**] Default-path fingerprints will change.
→ **Mitigation**: D6 strategy — update fingerprints once, add explicit
gamma-on test cases for the old behaviour. Document the change in test
file headers so future-us understands why fingerprints moved.

[**XLA fusion may not deliver**] Even with the right algorithmic structure,
XLA's fusion heuristic is opaque and the gain isn't guaranteed.
→ **Mitigation**: profile after each implementation step (parallel stage
hoisting, lml ratio swap, gamma-flag), not just at the end. If profile
doesn't show ≥3× per-iter improvement after restructure, investigate before
proceeding to bench re-run.

[**Per-leaf-gamma=True path may bitrot**] Once default is False, the True
path becomes the seldom-tested branch. → **Mitigation**: include
`per_leaf_gamma=True` in at least one contract Layer 2 fingerprint test
to keep the path covered.

[**`_hurdle_sufficient_stats_ng` complexity not worth keeping**] If the
True path is rarely used, maintaining the NG suff stats path is overhead.
→ **Mitigation**: keep it for now; revisit after one SBC publication
cycle. If nobody uses it, remove in a follow-up change with a clear
research note.

[**Bench numbers in `bench/results.csv` become stale**] The published 4ch
hurdle GPU numbers (181s at 50k → 748s at 750k) reflect pre-restructure
behaviour. → **Mitigation**: re-run hurdle GPU rows after restructure;
keep the 2026-05-08 baseline as a comparison point in
`bench/SESSION_NOTES_2026-05-08.md`. The README headline numbers update
to reflect the new default.

## Migration Plan

1. **Add flag** (no behaviour change yet): `per_leaf_gamma: bool = True`
   default initially in `GPUBCFConfig`. Plumb through to
   `_hurdle_step_forest`. Layer 0–3 tests still pass.
2. **Implement parallel pre-compute (Stage 1)**: add
   `_precompute_likelihood_terms_hurdle` + `_precompute_leaf_terms_hurdle`
   in `lml.py`. Wire into `_hurdle_step_forest` but keep current sequential
   logic alongside (use pre-computed values where they match current behaviour).
3. **Swap lml-current-+-proposed for lml-ratio**: implement
   `_log_marginal_hurdle_ratio`. Replace the dual lml call. Layer 2 fingerprints
   stay (mathematically equivalent).
4. **Implement parallel severity channel** behind `per_leaf_gamma=False`:
   when flag is False, severity sufficient stats use unit precision
   (no tau_hat), enabling full parallelization. Add gpu-tier test that
   per-iter GPU compute drops vs main.
5. **Flip default to `per_leaf_gamma=False`**. Update Layer 2/3 fingerprints
   for the new default path. Add explicit `per_leaf_gamma=True` test cases
   that preserve the old fingerprints.
6. **Profile validation**: re-run `bench/runs/run_gpu_profile.py`. Hurdle
   per-iter ≤ 2× continuous per-iter at 250k 1ch. Document in
   `bench/SESSION_NOTES_<date>.md`.
7. **Bench re-run**: re-run hurdle GPU rows in `bench/results.csv`. Update
   headline numbers in `bench/README.md`. Note in commit message and
   `ROADMAP.md` that hurdle 4ch speedup target ≥ 12× achieved.
8. **SBC smoke**: 50 seeds on `clustered_realistic`, compare R(p) at 90%
   nominal vs pre-refactor 4-chain SBC sweep result. Within MC noise
   (±2 percentage points) is acceptable.

**Rollback**: revert the change. Pre-existing `bench/results.csv` and
fingerprints serve as the rollback baseline.

## Open Questions

1. **Geometric recentering** (`model.py:142-150`) absorbs `tau_hat` mean
   into `tau_0`. With `per_leaf_gamma=False` this code path is dead.
   Decision deferred to implementation — likely guard with `if config.per_leaf_gamma:`.
2. **`tau_hat` carry**: with `per_leaf_gamma=False` the carry can drop
   `tau_hat` and `gamma_trees` for the default path. Avoiding the carry
   reduces memory transfer per chunk. Decision deferred — measure in
   step 4.
3. **Default `diagnostic_interval` for the parallel path**: chunking
   overhead matters less when each chunk runs faster. May want to lower
   `diagnostic_interval` from 50 to 25 to keep mid-run progress info
   responsive. Decision deferred to migration step 6.
