## Why

GPU hurdle BCF achieves only ~4× speedup over CPU stochtree at production sample
sizes, while GPU continuous and binary BCF — which use bartz's `step_trees`
unchanged — achieve 17–63× speedup growing with `n` (per `bench/results.csv`,
2026-05-08). A focused `jax.profiler` trace at n=250k 1ch (see
`bench/runs/run_gpu_profile.py`) shows that:

- **Per-iteration GPU compute is ~6× higher for hurdle than continuous** (134
  ms/iter vs 21 ms/iter for the same lax.scan body). Both run the same number
  of host-dispatched kernel launches per iteration, so the cost is on-GPU
  compute, not Python overhead.
- The mechanism: our custom `_hurdle_step_forest` (`src/pytyche/bcf/hurdle/step.py`)
  computes sufficient statistics and joint log-marginal likelihoods **inside**
  the per-tree sequential `lax.scan`, recomputing `_log_marginal_hurdle_tree_ng`
  twice per tree (current vs proposed). bartz's `step_trees` instead uses a
  parallel pre-compute stage (`accept_moves_parallel_stage`,
  `bartz-ref/src/bartz/mcmcstep/_step.py:285-386`) that hoists the
  structure-dependent likelihood factors out of the sequential scan, so the
  per-tree body only does the residual scatter-add and an element-wise
  likelihood ratio against pre-computed terms.

The **whole point of the GPU is parallel lml computation across trees**; we are
currently leaving that performance on the table on the workload (joint hurdle)
that is the primary use case for SBC sweeps and zero-inflated revenue inference.

This blocks publication-grade SBC sweeps for joint hurdle: 1000-seed × 4-DGP at
250k 1ch is ~7 days at current speed and ~2–3 days if we close the gap.

## What Changes

- Restructure `pytyche.bcf.hurdle.step._hurdle_step_forest` to follow bartz's
  three-stage pattern (parallel pre-compute → sequential scan → parallel
  finalize), specifically:
  - **New parallel stage** (vmap across all trees, runs once per iteration):
    pre-compute joint hurdle structure-dependent likelihood factors
    (`prelkv_conv`, `prelkv_sev`) and leaf-posterior factors (`prelf_alpha`,
    `prelf_beta`, optionally `prelf_gamma`) using counts and prior factors —
    quantities that depend ONLY on the proposal structure and current
    hyperparameters, NOT on residuals or precision-weighted residuals.
  - **Modified sequential stage** (per-tree `lax.scan`): becomes element-wise
    arithmetic. Per tree: one `_hurdle_sufficient_stats` scatter-add for
    conversion, one `_hurdle_sufficient_stats_ng` scatter-add for severity
    (using the up-to-date precision), one **likelihood ratio** computation
    (current vs proposed, using pre-computed factors) — replacing two full
    `_log_marginal_hurdle_tree_ng` calls. Then accept/reject, sample leaves
    using pre-computed posterior factors, sample gamma (if kept), backfit
    residuals.
- Add `pytyche.bcf.lml._precompute_likelihood_terms_hurdle` and
  `_precompute_leaf_terms_hurdle` helpers analogous to bartz's
  `precompute_likelihood_terms` / `precompute_leaf_terms`
  (`bartz-ref/src/bartz/mcmcstep/_step.py:695-857`), adapted for the joint
  hurdle (Normal-Normal conversion + Normal-Gamma severity) leaf model.
- Replace the dual-`_log_marginal_hurdle_tree_ng` pattern (compute lml for full
  tree current and proposed, subtract) with a `_log_marginal_hurdle_ratio`
  function that operates only on the leaves whose count/structure changed
  (`move.left`, `move.right`, `move.node`) — analogous to bartz's
  `compute_likelihood_ratio` (`_step.py:1220-1259`). This drops per-tree work
  from O(`tree_size`) to O(1).
- **Decision: per-leaf gamma sampling policy.** Three options to evaluate during
  the design phase:
  1. *Keep, sequential-aware*: per-leaf gamma stays inside the sequential scan
     (`step.py:154-166`). Severity sufficient stats use updated precision per
     tree. Preserves current statistical behaviour. Limits parallel pre-compute
     to the conversion channel.
  2. *Opt-in flag* (recommended): introduce `GPUBCFConfig.per_leaf_gamma:
     bool = False`. When `False` (new default), gamma is fixed at 1.0 and
     dropped from sufficient stats — full parallelization unblocked. When
     `True`, fall back to the sequential-aware path for the +2.2% coverage
     benefit (per `docs/concepts/hurdle-bcf-research.md:308-309`). SBC
     calibration handles the residual coverage gap regardless.
  3. *Remove entirely*: simpler code, statistically equivalent to opt-in flag
     defaulting to off forever. Reverts to standard Linero hurdle (no NG
     leaf precision).
- Add a GPU-profile regression test in `tests/test_bench/test_gpu_profile_smoke.py`
  (gpu tier) that asserts hurdle GPU per-iter ≤ 2× continuous GPU per-iter at
  n=250k 1ch on the bench's `pytyche_clustered_realistic` fixture.

## Capabilities

### New Capabilities

(none — this is an internal restructure of existing GPU BCF inference,
not a new public capability.)

### Modified Capabilities

- `bcf-public-api`: add an optional `per_leaf_gamma: bool = False` field to
  `GPUBCFConfig` (only if option 2 is selected). The change is non-breaking —
  the default is `False`, so callers that don't set it get the parallelized
  fast path. Callers that want the +2.2% coverage benefit set it explicitly.
  Public function signatures (`fit_joint_hurdle_bcf`) are unchanged.

## Impact

**Code**:
- `src/pytyche/bcf/hurdle/step.py`: restructure `_hurdle_step_forest` to 3-stage pattern.
- `src/pytyche/bcf/lml.py`: add `_precompute_likelihood_terms_hurdle`,
  `_precompute_leaf_terms_hurdle`, `_log_marginal_hurdle_ratio`.
- `src/pytyche/bcf/hurdle/model.py::_single_chain_step`: simplify (delegates more to step.py).
- `src/pytyche/bcf/config.py::GPUBCFConfig`: optional `per_leaf_gamma` field (if option 2).
- `bench/results.csv`: re-run hurdle GPU rows after the change to update the
  publication numbers. The existing CSV stays for the 2026-05-08 baseline.

**Performance targets** (validated by GPU profile re-run + bench re-run):
- Hurdle GPU per-iter wallclock ≤ 2× continuous GPU per-iter at n=250k 1ch
  (currently 6×).
- Hurdle 4ch GPU speedup ≥ 12× at n=750k (currently 4.5×).
- Hurdle 1ch GPU speedup ≥ 25× at n=750k (currently 8.6×).

**Validation**:
- `tests/test_bcf/test_contract.py` Layer 0/1/2/3 must pass with the same
  fingerprint tolerances (1e-3 vs pre-refactor baseline). Note: if `per_leaf_gamma`
  flag is added with default `False`, fingerprints for the default path WILL
  change (gamma is no longer sampled). Need to either (a) update Layer 2/3
  fingerprints, OR (b) set `per_leaf_gamma=True` in the contract tests to
  preserve historical behaviour.
- `bench.runs.run_gpu_profile` re-run shows continuous-comparable per-iter cost.
- `tests/test_bench/test_*` 45 fast tests still pass.
- A small hurdle SBC smoke (e.g., 50 seeds × `clustered_realistic`) shows
  unchanged R(p) calibration vs the pre-refactor baseline (within MC noise).
  Ensures the optimization didn't introduce a posterior-quality regression.

**Out of scope**:
- Pallas-level kernel rewrite (Path #1b in the bench-suite session notes).
  Considered but skipped: bartz operates at standard JAX level too, and
  algorithmic restructure recovers most of the gap.
- C++/CUDA extension to bartz (Path #1c). Long-term option if hurdle becomes
  a core kernel; not justified for a one-off optimization.
- Removing the chunked execution model (`orchestration.py`). The chunking
  overhead is ~25% of hurdle wall, secondary to the 6× per-iter GPU compute
  gap addressed here. A separate change (`gpu-hurdle-chunking`) can address
  it later if needed; alternatively, the published bench can run with
  `diagnostic_interval=300` to skip chunking entirely.
