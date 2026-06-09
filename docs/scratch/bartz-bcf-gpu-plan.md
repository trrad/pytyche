# GPU Hurdle BCF via bartz — Exploration & Implementation Plan

> **Historical (2026-06-03) — retired to scratch, not on the doc site.**
> A point-in-time exploration/plan from early GPU-BCF work, kept for
> history. The shipped architecture diverged: the joint hurdle BCF
> home-rolls its MCMC (grow/prune proposals, the joint conversion+severity
> LML acceptance, dual-leaf sampling, the precision and latent-`z` draws)
> and uses bartz only as tree-array utilities — it does **not** call bartz's
> `step_trees` / `step_error_cov_inv` twice-per-iteration as this plan
> envisioned. The scalar continuous/binary BCF paths *do* drive bartz that
> way. Do not treat the body below as current architecture.

## Context

### Why GPU BCF?

Multi-chain MCMC is the dominant lever for posterior coverage (8ch → 86.1% at 95% CI). Chains already run in parallel on CPU, and at current scale (50k visitors, ~1.25GB/chain) this works. But memory **bandwidth** becomes the constraint at scale — the data fits in RAM fine, but 8+ chains doing memory-bound tree traversal and suff stats accumulation simultaneously saturate DDR4 bandwidth. This bottleneck gets worse as we scale to 500k+ visitors and explore longer chains.

GPU addresses both compute and memory scaling:
- **Memory bandwidth** — A100 HBM delivers ~30× more bandwidth than our DDR4. Tree traversal and suff stats accumulation are memory-bound; this directly translates to per-iteration speedup.
- **Vectorized tree operations** — grow/prune proposals, suff stats, and leaf sampling JIT-compiled to GPU kernels operating over all observations simultaneously.
- **Cheap chain-length sweeps** — GPU makes it practical to explore chain lengths (500, 1000, 2000) at 500k+ visitors, informing the mixing/coverage tradeoff.
- **Multi-GPU scaling** — `jax.pmap` distributes chains or data across GPUs naturally, for when we need millions of visitors × many chains.

### Why bartz?

**No GPU BCF implementation exists anywhere.** This is novel work with publication potential.

bartz (Petrillo 2024, arXiv:2410.23244) is the only GPU BART implementation. It already has:
- Multivariate leaves (k=2 in v0.8) — maps directly to hurdle (alpha, beta) leaf parameters
- Albert-Chib probit — same data augmentation strategy we use
- Full MCMC loop in `jax.lax.scan` — no Python callbacks, everything JIT-compiled
- Struct-of-arrays tree representation — flat arrays `split_var[node_id]`, `split_val[node_id]`, etc.
- MIT license, actively maintained

**Main gap:** BCF requires two-forest backfitting (mu + tau with basis weighting). bartz has a single forest.

### What we already know

- Built `hurdle_proto.py` (pure Python shared-tree BCF) — deep understanding of backfitting loop, suff stats, grow/prune
- Built StochTree `hurdle_bcf.py` (C++ backend) — production-grade, validated at 86% coverage
- Identified StochTree's sampler limitation (grow/prune only) causing ESS variability
- bartz confirmed same limitation: grow/prune only, explicitly dropped SWAP/CHANGE for GPU branchlessness. PG-BART (Particle Gibbs) is a separate algorithm (PyMC-BART, bart-rs) — not in bartz

## What bartz Already Provides (verified from source)

| Component | bartz Status | BCF Approach |
|-----------|-------------|-------------|
| Tree representation (heap arrays) | ✓ 3 arrays per tree, max depth D=6 | Reuse directly |
| Grow/prune proposals (JIT) | ✓ Branchless, both computed | Reuse directly |
| Leaf sampling (conjugate Normal) | ✓ Univariate + multivariate (k=2) | Reuse directly |
| Albert-Chib probit (`step_z`) | ✓ `y.dtype == bool` triggers it | Reuse for binary component |
| σ² sampling (`step_error_cov_inv`) | ✓ Univariate + multivariate | Reuse for severity variance |
| Per-obs precision (`prec_scale`) | ✓ Weights suff stats per observation | **= BCF basis weighting** (set `prec_scale = Z` for tau forest) |
| Multi-chain | ✓ `num_chains` in `init()` | Reuse directly |
| Sequential tree scan | `lax.scan` over trees, O(n) per tree | 250 trees × 50k obs = fine on GPU |
| Callbacks in MCMC loop | ✓ `Callback` protocol in `run_mcmc` | Could use for forest swapping |

**Key finding: basis weighting is already built in.** The `prec_scale` field on `State` weights observations in suff stats. For binary treatment Z ∈ {0,1}, setting `prec_scale = Z` for the tau forest zeroes control observations in suff stats and leaf posteriors — exactly BCF behavior. No new suff stats code needed.

**Key finding: sequential bottleneck is not a concern.** The `lax.scan` in `accept_moves_sequential_stage` iterates one tree at a time, but each tree's `sum_resid` is O(n) fully parallelized over observations. For 250 trees on 50k-500k visitors, this is well within GPU sweet spot. The paper reports 200 trees on 1M obs in ~1s/iteration on A100.

## Architecture Approach

**Extend bartz, don't fork it.** Write a thin BCF orchestration layer that calls bartz's existing `step_trees()` function twice per MCMC iteration (once for each forest). All tree operations, proposals, leaf sampling, and residual management stay in bartz unchanged.

### Core Mechanism

Each MCMC iteration:
1. Construct temp `State` with `forest=mu_forest, resid=y - tau_pred*Z, prec_scale=None`
2. Call `step_trees()` → get updated mu forest + residuals
3. Construct temp `State` with `forest=tau_forest, resid=y - mu_pred, prec_scale=Z`
4. Call `step_trees()` → get updated tau forest + residuals
5. Call `step_error_cov_inv()` → sample σ²
6. (If probit) Call `step_z()` → sample latent variables

This reuses ~95% of bartz code unchanged. The only new code is the BCF wrapper that manages two forests and computes cross-forest residuals.

### Key Design Decisions

1. **Two `step_trees()` calls per iteration** with temporary State objects. Each forest has its own `num_trees`, `leaf_prior_cov_inv`, and `p_nonterminal` (structure prior). The sequential scan within each call uses `lax.scan` as-is.

2. **`prec_scale = Z` for tau forest basis weighting.** Set directly via `replace(state, prec_scale=Z)` — don't go through `init()`'s `error_scale` path (which computes `1/error_scale^2`).

3. **Hurdle via k=2 multivariate leaves** (Phase 3). Component 0 = probit, component 1 = severity. Non-converter severity observations masked via per-component precision (may need a small bartz extension for component-wise prec_scale).

4. **Phased approach:** Start with continuous BCF (k=1), then add probit, then add hurdle joint model. Each phase validates incrementally.

## Implementation Phases

### Phase 0: Setup & Spike (Day 1)

1. `pip install bartz` + verify GPU access (RunPod or local)
2. Run bartz on regression: `bartz.BART.gbart(X, y)` — verify it works, measure speed
3. Run bartz with `y.dtype = bool` — verify probit (Albert-Chib via `step_z`)
4. Run bartz with k=2 multivariate: `y.shape = (2, n)` — verify bivariate leaves
5. Test `prec_scale` manually: create State, set `prec_scale = Z`, run `step_trees` — verify zero-weighted observations are excluded from suff stats
6. Confirm `step_trees()`, `step_z()`, `step_error_cov_inv()` can be called independently (not just through `run_mcmc`)

**Files:** `pytyche/scripts/spike_bartz.py`

### Phase 1: Continuous BCF (k=1) (Days 2-5)

Two-forest BCF with continuous outcome only (no probit, no hurdle). This validates the core architecture.

**Implementation:**
```python
# BCF MCMC step (pseudocode)
def bcf_step(key, mu_state, tau_state, y, Z):
    # Mu sweep: residuals = y - tau_predictions * Z
    mu_resid = y - evaluate_forest(X, tau_state.forest) * Z
    mu_state = replace(mu_state, resid=mu_resid)
    mu_state = step_trees(key1, mu_state)

    # Tau sweep: residuals = y - mu_predictions, prec_scale = Z
    tau_resid = y - evaluate_forest(X, mu_state.forest)
    tau_state = replace(tau_state, resid=tau_resid, prec_scale=Z)
    tau_state = step_trees(key2, tau_state)

    # Sigma^2
    combined_state = step_error_cov_inv(key3, combined_state)
    return mu_state, tau_state
```

Two `init()` calls with different `num_trees` and `leaf_prior_cov_inv`. Share `X`, `max_split`, `error_cov_df/scale`. The tau state gets `prec_scale = Z` (set directly, not via `error_scale`).

**Open question:** Can we call `step_trees()` on a State where we've manually replaced `resid`? Need to verify residual consistency (bartz tracks `resid = y - forest_predictions` incrementally; replacing it externally might break the incremental update in `accept_move_and_sample_leaves` line 1066: `resid += (old_leaf - new_leaf)[leaf_indices]`).

**Mitigation:** If direct residual replacement breaks incremental tracking, we can reconstruct residuals from scratch each iteration (compute `mu_pred = evaluate_forest(X, mu_forest)`, `tau_pred = evaluate_forest(X, tau_forest)`, then `resid = y - mu_pred - tau_pred * Z`). This costs an extra O(n × num_trees) per iteration but is correct. Evaluate whether this matters for performance.

**Validation:**
- CATE recovery on 50k simulation: RMSE within 10% of StochTree, rank correlation ≥ 0.95
- Coverage at 95% CI should be comparable to StochTree single-chain

### Phase 2: BCF + Probit (Days 6-8)

Add binary outcome support (probit via Albert-Chib).

**Key change:** After both forest sweeps, call `step_z()` to update latent variables. The latent `z` values become the "observed" y for the next iteration's residual computation.

Need to verify that `step_z()` works with the two-forest residual structure (it expects `bart.z - bart.resid` to equal the forest predictions).

**Validation:** Binary CATE recovery on simulation with binary outcome.

### Phase 3: Hurdle BCF (k=2) (Days 9-12)

Joint binary + continuous model via multivariate leaves.

**Challenge:** Component 1 (severity) only observed for converters. bartz's multivariate model assumes all k components observed for all n points. Need to handle the partial observation.

**Approach options:**
- (a) Mask: set severity residuals = 0 for non-converters, adjust prec_scale per-component
- (b) Two separate single-output BCF models (binary + continuous), shared tree structure
- (c) Extend bartz's multivariate suff stats to handle per-component observation masks

Evaluate in Phase 0 spike which approach is feasible. Option (a) is simplest if bartz supports per-component prec_scale. Option (b) loses the shared-tree advantage. Option (c) requires bartz modification.

**Validation:** RPV CATE recovery matching StochTree hurdle_bcf at 50k.

### Phase 4: Multi-Chain, Diagnostics & Benchmark (Days 13-14)

1. **Multi-chain via `num_chains`** — already built into `init()`. Verify chains run in parallel on GPU.
2. **Diagnostics** — compute R-hat, ESS, coverage from multi-chain posteriors (numpy, not JAX — diagnostics are post-hoc)
3. **Benchmark:** CPU (StochTree) vs GPU (bartz-BCF) across n=50k, 100k, 500k
4. **Speed targets** on A100: 8ch × 50k × 500mcmc < 30s; 8ch × 500k × 500mcmc < 5min

## Key Risks

1. **Residual consistency in two-forest mode.** bartz tracks residuals incrementally (`resid += old_leaf - new_leaf`). Replacing `resid` externally between forest sweeps may break this. Phase 0 spike tests this. Fallback: recompute residuals from scratch each iteration.

2. **Hurdle partial observation (Phase 3).** bartz's multivariate model assumes all k components observed for all n points. Our hurdle has severity only for converters. May need per-component prec_scale (small bartz extension) or masking.

3. **GPU memory at scale.** 8 chains × 500k visitors × 500 samples: posterior storage alone is large. bartz's compact representation (n(p+n_trees) bytes for tree state) helps, but trace storage grows with n_save.

All risks are addressable. Phase 0 spike answers #1 and #2 on Day 1.

## Files

### bartz source (cloned to /tmp/bartz, key files reviewed)
- `src/bartz/mcmcloop.py` — `run_mcmc()` outer loop, `lax.while_loop`, callbacks, trace management
- `src/bartz/mcmcstep/_step.py` — `step()`, `step_trees()`, `step_z()`, `step_error_cov_inv()`, parallel + sequential stages
- `src/bartz/mcmcstep/_state.py` — `State`, `init()`, `prec_scale`, multi-chain support
- `src/bartz/mcmcstep/_moves.py` — `propose_moves()`, grow/prune proposals
- `src/bartz/grove.py` — `evaluate_forest()`, tree heap operations

### New files (in pytyche)
- `pytyche/scripts/spike_bartz.py` — Phase 0 exploration
- `pytyche/src/pytyche/v2/gpu_bcf.py` — BCF wrapper (Phases 1-3)
- `pytyche/tests/test_v2/test_gpu_bcf.py` — Validation tests

### Existing files to reuse
- `pytyche/src/pytyche/v2/hurdle_proto.py` — reference for suff stats, log-marginal (Phase 3 comparison)
- `pytyche/src/pytyche/v2/bcf_diagnostics.py` — diagnostics (Phase 4, stays numpy)
- `pytyche/src/pytyche/v2/generate_core.py` — simulation data generator

## Verification

1. **Phase 0:** bartz runs, probit works, prec_scale=Z excludes control obs, residual replacement works
2. **Phase 1:** Continuous BCF CATE matches StochTree (RMSE within 10%, ρ ≥ 0.95)
3. **Phase 2:** Probit BCF matches StochTree binary CATE recovery
4. **Phase 3:** Hurdle RPV CATE recovery matches StochTree hurdle_bcf at 50k
5. **Phase 4:** 8-chain GPU coverage ≥ 86% at 95% CI; 8ch × 50k × 500mcmc < 30s on A100

## Parallel Track: Overnight Sweep Analysis

The overnight sweep (PID 1509605) is running 6 configurations. Results go to `runs/sweep_*.pkl`. Analysis scripts and next steps documented in `memory/overnight-sweep-handoff.md`. Analyze tomorrow morning before starting bartz work — the sweep results inform whether multi-chain coverage saturates (diminishing returns from chains) which affects the GPU multi-chain value proposition.
