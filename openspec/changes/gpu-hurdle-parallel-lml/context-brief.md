# Context Brief: gpu-hurdle-parallel-lml

## Purpose

GPU joint hurdle BCF achieves ~4× speedup over CPU stochtree at production sizes
while continuous/binary BCF (using bartz's `step_trees` directly) achieve 17–63×
speedup growing strongly with `n`. The cause is per-iteration GPU compute being
~6× higher for hurdle: our custom `_hurdle_step_forest` recomputes lml twice per
tree inside the sequential scan, while bartz's mature pattern hoists
likelihood-ratio factors into a parallel pre-compute stage. Closing this gap
unblocks publication-grade SBC sweeps for joint hurdle (~7 days → ~2-3 days).

## Key Decisions

- **D1: `GPUBCFConfig.per_leaf_gamma: bool = False` — opt-in flag, default off.**
  Removes the +2.2% coverage benefit by default in exchange for full
  parallelization of the severity channel. The `True` path is preserved as
  opt-in for users who need the marginal coverage benefit. SBC R(p)
  recalibration handles the residual gap regardless.
- **D2: Three-stage restructure of `_hurdle_step_forest` mirroring bartz**
  (`_step.py:285-386,859-924,976-1068,1187-1259`): parallel-vmap pre-compute
  of `prelkv` + `prelf` factors, sequential per-tree scan does only residual
  scatter-adds + element-wise lml ratio, parallel-vmap structural finalize.
- **D3: `_log_marginal_hurdle_ratio` replaces dual full-tree lml calls** —
  operates only on `move.{node, left, right}` leaves (O(1) per tree, not
  O(`tree_size`)). Mathematically equivalent.
- **D6: Update Layer 2/3 fingerprints to the new default**, preserve old
  `per_leaf_gamma=True` fingerprints under `BASELINE_JOINT_*_NG` constants.

## Tasks

1. Setup
2. Config flag — Tests
3. Config flag — Implementation
4. Likelihood-ratio primitive — Tests
5. Likelihood-ratio primitive — Implementation
6. Parallel pre-compute stage — Tests
7. Parallel pre-compute stage — Implementation
8. Parallel severity channel — Tests
9. Parallel severity channel — Implementation
10. Profile validation
11. Default flip + fingerprint update
12. Bench re-run
13. SBC calibration smoke
14. Verification

## Files Affected

- `src/pytyche/bcf/config.py` — add `per_leaf_gamma` field to `GPUBCFConfig`
- `src/pytyche/bcf/lml.py` — add `_precompute_likelihood_terms_hurdle`,
  `_precompute_leaf_terms_hurdle`, `_log_marginal_hurdle_ratio`
- `src/pytyche/bcf/hurdle/step.py` — restructure `_hurdle_step_forest` (3-stage)
- `src/pytyche/bcf/hurdle/model.py` — guard `geometric_recentering` behind flag
- `src/pytyche/bcf/hurdle/orchestration.py` — thread flag through chunk fns
- `tests/test_bcf/test_contract.py` — Layer 0/1/2/3 fingerprint updates
- `bench/results.csv` + `bench/results/chart.png` — re-run hurdle GPU rows
- `bench/README.md`, `ROADMAP.md` — headline number updates

## Reference Implementation

`bartz-ref/src/bartz/mcmcstep/_step.py`:
- `:285-386` — `accept_moves_parallel_stage` (pre-compute pattern)
- `:695-737` — `precompute_likelihood_terms`
- `:812-857` — `precompute_leaf_terms`
- `:859-924` — `accept_moves_sequential_stage` (per-tree scan)
- `:976-1068` — `accept_move_and_sample_leaves` (per-tree body)
- `:1187-1259` — `compute_likelihood_ratio` (O(1) ratio computation)

## Spec Pointers

- `bcf-public-api` → MODIFIED Requirements: GPUBCFConfig dataclass shape (adds `per_leaf_gamma` field, 25→26 fields), End-to-end BCF fits match locked numerical fingerprints (joint hurdle baselines updated, `_NG` baselines preserved as opt-in)
- File: `openspec/changes/gpu-hurdle-parallel-lml/specs/bcf-public-api/spec.md`

## Performance Targets

- Hurdle GPU per-iter wallclock ≤ 2× continuous GPU per-iter at n=250k 1ch
  (currently 6×). Validated by `bench/runs/run_gpu_profile.py`.
- Hurdle 4ch GPU speedup ≥ 12× at n=750k (currently 4.5×).
- SBC R(p) at 90% nominal: regression ≤ 5 percentage points vs pre-refactor
  baseline on `clustered_realistic`.
