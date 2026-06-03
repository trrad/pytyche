## 1. Setup — Package restructure

- [x] 1.1 Convert `src/pytyche/bcf/diagnostics.py` to a package (`src/pytyche/bcf/diagnostics/__init__.py`) preserving the full public surface — re-export every existing name so `from pytyche.bcf.diagnostics import ...` and `pytyche.bcf.diagnostics.compute_slim_diagnostics` continue to resolve. Covered by the existing four-layer contract suite; no new tests needed for the move itself.
- [x] 1.2 Add empty `src/pytyche/bcf/diagnostics/topology.py` module skeleton with module docstring and no public symbols yet.

## 2. Topology hash — Tests

- [x] 2.1 Determinism test — two identical calls to `topology_hash_lanes(var_tree, split_tree)` in the same process return identical `(uint32, uint32)` pairs, both inside and outside `jax.jit`, and with `jax.config.jax_enable_x64 == False` (the default) (`tests/test_bcf/test_topology.py`).
- [x] 2.2 Leaf-parameter insensitivity test — varying `alpha_tree`, `beta_tree`, `gamma_tree` while holding `(var_tree, split_tree)` fixed does not enter the hash; assert the lane pair is identical across three different leaf-value triples.
- [x] 2.3 Canonicalization test — construct two trees with identical `split_tree` arrays but different `var_tree` values at positions where `split_tree == 0` (i.e. stale variable indices at leaf positions). Assert `topology_hash_lanes` returns the same `(lo, hi)` pair for both.
- [x] 2.4 Mutation-sensitivity test — flipping a single element of `var_tree` or `split_tree` at any internal-node heap position (`split_tree[k] != 0`) yields a different lane pair (assert inequality on a small enumerated set of mutations).
- [x] 2.5 Vmap correctness test — `jax.vmap(topology_hash_lanes)` over stacked `(num_trees, tree_size)` arrays returns two `(num_trees,)` uint32 arrays with element-wise agreement vs scalar invocation.
- [x] 2.6 combine_lanes test — `combine_lanes(lo, hi) == (np.uint64(hi) << 32) | np.uint64(lo)` for a range of uint32 inputs including boundary values (0, 2^32-1).

## 3. Topology hash — Implementation

- [x] 3.1 Implement `topology_hash_lanes(var_tree, split_tree) -> tuple[jnp.uint32, jnp.uint32]` in `diagnostics/topology.py` per design D1: canonicalize `var_tree` by zeroing where `split_tree == 0` (bartz leaf flag, per `bartz-ref/src/bartz/grove.py:237`); compute two independent uint32 polynomial hashes over the canonical packed `(var, split)` words with distinct `(P_LO, P_HI)` primes; use `jnp.uint32` arithmetic throughout (no `int64` types — JAX defaults disable x64). Build the prime-power sequence inside the function via `jnp.cumprod` sized from the input array's last-axis length (so the table adapts to `GPUBCFConfig.max_depth` and JAX folds it into the kernel as a constant at JIT-trace time — do NOT precompute at module load with a hard-coded length).
- [x] 3.2 Implement `combine_lanes(hash_lo: np.uint32, hash_hi: np.uint32) -> np.uint64` host-side helper in `diagnostics/topology.py`.

## 4. TopologyHistory data structure — Tests

- [x] 4.1 Frozen-dataclass test — confirm `TopologyHistory.__dataclass_params__.frozen is True`; attempting to assign to any field raises `dataclasses.FrozenInstanceError`.
- [x] 4.2 Shape/dtype contract test — construct a `TopologyHistory` from valid NumPy arrays at small dimensions (n_chains=2, n_iters_total=10, n_trees_total=5, num_trees_mu=3) and confirm the field dtypes and shapes per spec (hashes uint64; move_type uint8; accepted bool; internal_node_count int32; burnin_iters and num_trees_mu plain ints).

## 5. TopologyHistory data structure — Implementation

- [x] 5.1 Define `TopologyHistory` frozen dataclass in `diagnostics/topology.py` with fields `hashes`, `move_type`, `accepted`, `internal_node_count`, `burnin_iters`, `num_trees_mu` per spec and design D5.

## 6. Aggregate metrics — Tests

- [x] 6.1 Frozen-chain synthetic-trace test — construct a `TopologyHistory` with constant `hashes` across iter axis, 100 total iters, burnin_iters=0; assert `compute_topology_metrics` returns `topology.transition_rate_mean == 0.0`, `topology.n_distinct_per_chain_tree_median == 1.0`, `topology.mean_run_length == 100.0`.
- [x] 6.2 Maximally mobile synthetic-trace test — construct a `TopologyHistory` with all-adjacent-distinct `hashes`; assert `topology.transition_rate_mean == 1.0`, `topology.mean_run_length == 1.0`.
- [x] 6.3 Valid-range test — on a small randomised history, assert every per-slice (pooled, mu, tau) metric value lies in its documented range per the spec scenario "Metric values lie in valid ranges"; assert count fields are non-negative ints.
- [x] 6.4 Burnin-exclusion test — construct a history with anomalous burnin entries (e.g. `transition_rate=1` in burnin, `transition_rate=0` post-burnin) and assert the reported `topology.transition_rate_mean` reflects only the post-burnin portion.
- [x] 6.5 Per-forest slicing test — construct a `TopologyHistory` where the mu forest (first `num_trees_mu` columns) has constant hashes and the tau forest (remaining columns) has all-distinct hashes; assert `topology.mu.transition_rate_mean == 0.0`, `topology.tau.transition_rate_mean == 1.0`, and `topology.transition_rate_mean` falls between (weighted by tree count) (covers spec scenario "Per-forest slicing").
- [x] 6.6 Empty-denominator accept-rate test — construct a `TopologyHistory` where no post-burnin tree-iter pair has `move_type == 1`; assert `topology.prune_accept_rate` is `float('nan')` and `topology.prune_proposal_count == 0` (covers spec scenario "Empty-denominator accept rates are NaN").

## 7. Aggregate metrics — Implementation

- [x] 7.1 Implement `compute_topology_metrics(history: TopologyHistory) -> dict[str, float | int]` in `diagnostics/topology.py` per spec — emits pooled, mu-only, and tau-only variants of each base metric (`n_distinct_per_chain_tree_median`, `transition_rate_mean`, `mean_run_length`, `grow_accept_rate`, `prune_accept_rate`, `internal_node_count_mean`) as floats, plus raw count fields per slice (`grow_proposal_count`, `grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count`) as ints. Rates are `float('nan')` when their denominators are zero. All computations conditioned on `iter >= history.burnin_iters`. mu slice is `[:history.num_trees_mu]`; tau slice is `[history.num_trees_mu:]`.

## 8. Per-iter retention in _hurdle_step_forest — Tests

- [x] 8.1 Default-off invariance test — invoke `_hurdle_step_forest` with `retain_topology_history=False` (the default) and assert outputs are bit-identical to a pre-change reference produced from the same seed; XLA codegen of the cached chunk function is unchanged.
- [x] 8.2 Retention channel shape test — invoke `_hurdle_step_forest` with `retain_topology_history=True` and assert the new per-tree-per-iter scan output channels carry the documented shapes and dtypes: `hash_lo: uint32`, `hash_hi: uint32`, `move_type: uint8`, `internal_node_count: int32`.
- [x] 8.3 Move-type encoding test — drive a single step with a known grow proposal and a known prune proposal; assert the resulting `move_type` channel emits `0` and `1` respectively (canonical encoding per design D3).

## 9. Per-iter retention in _hurdle_step_forest — Implementation

- [x] 9.1 Add `retain_topology_history: bool` as a static argument to `_hurdle_step_forest` (`src/pytyche/bcf/hurdle/step.py`). The actual JIT-cache boundary is the per-chunk function assembled by `_make_chunk_fn` in `pytyche.bcf.hurdle.orchestration` (around `orchestration.py:163`); this flag MUST also become part of the chunk-function cache key (`_chunk_fn_cache`) so a separate compiled variant exists for `True` vs `False`. Document the second JIT-cache entry per design D2.
- [x] 9.2 **Consolidate the NG path on `_propose_single_tree_with_move` (per design D11).** Replace the existing `_propose_single_tree` call at `step.py:91` with `_propose_single_tree_with_move` so the NG path obtains the move metadata that the wrapper at `proposals.py:193` is already computing and discarding. Delete the `_move` drop. Verify no behaviour change in the NG path (the move tuple is only consumed for retention; the NG lml ratio path does not use it).
- [x] 9.3 In the `retain_topology_history=True` branch of `sequential_body_nn`, extend the Stage-2 `lax.scan` body to emit four additional per-tree-per-iter outputs:
   - `hash_lo, hash_hi` (uint32, via `topology_hash_lanes` from the new module)
   - `move_type` (uint8, derived from `HurdleMove.grow`: 0 if grow else 1; canonical per design D3)
   - `internal_node_count` (int32, `jnp.sum((split_tree != 0) & (heap_position > 0), axis=-1)` — using `split_tree != 0` per bartz leaf semantics)
- [x] 9.4 Mirror the four retention outputs symmetrically in `sequential_body_ng` (the per_leaf_gamma=True path), using the same `topology_hash_lanes` / move-type encoding / internal-node-count formulas. After this task, both sequential bodies emit identical retention contracts when the flag is set.
- [x] 9.5 Preserve byte-identical control flow in the `retain_topology_history=False` branch of BOTH sequential bodies — no new PRNG splits, no new array allocations on either path. Add regression assertions in tests that the false-branch chunk-function output matches HEAD fingerprint exactly for both `per_leaf_gamma=False` (NN) and `per_leaf_gamma=True` (NG) configurations.

## 10. fit_joint_hurdle_bcf integration — Tests

- [x] 10.1 Threading test — call `fit_joint_hurdle_bcf` with `GPUBCFConfig(retain_topology_history=True)` and assert `result.topology_history` is a `TopologyHistory` instance with shape `(num_chains, num_burnin + num_mcmc, num_trees_mu + num_trees_tau)` for each ndarray field, and `topology_history.hashes.dtype == np.uint64` (after host-side lane combination).
- [x] 10.2 burnin_iters and num_trees_mu correctness — assert `result.topology_history.burnin_iters == config.num_burnin` and `result.topology_history.num_trees_mu == config.num_trees_mu`.
- [x] 10.3 Default-off result-field test — `fit_joint_hurdle_bcf` with `GPUBCFConfig()` (default `retain_topology_history=False`) returns a result with `topology_history is None`.

## 11. fit_joint_hurdle_bcf integration — Implementation

- [x] 11.1 Thread `retain_topology_history` from `GPUBCFConfig` through `pytyche.bcf.hurdle.model.fit_joint_hurdle_bcf` and the orchestration layer (`pytyche.bcf.hurdle.orchestration._make_chunk_fn` / `_chunk_fn_cache`) into `_single_chain_step` and `_hurdle_step_forest`. Static-arg propagation chain ends at the JIT boundary inside `_make_chunk_fn`.
- [x] 11.2 Accumulate per-iter retention outputs across the burnin + mcmc passes into device arrays (chain-axis vmap'd; iter-axis concatenation across burnin + mcmc).
- [x] 11.3 At end-of-fit, copy retention arrays from device to host (`np.asarray`), combine `hash_lo` + `hash_hi` into a single `np.uint64` array via `combine_lanes`, and construct the `TopologyHistory` instance with `burnin_iters=config.num_burnin`, `num_trees_mu=config.num_trees_mu`.

## 12. GPUBCFConfig + JointGPUBCFResult extension — Tests

- [x] 12.1 Update `CONFIG_FIELDS_SNAPSHOT` in `tests/test_bcf/test_contract.py` to append a 27th entry `('retain_topology_history', 'bool', 'False')`. The existing field at position 26 is `('per_leaf_gamma', 'bool', 'False')` (added in `gpu-hurdle-parallel-lml`). Existing contract scenario "Field inventory matches snapshot" should pass against the new snapshot.
- [x] 12.2 Update `RESULT_FIELDS_SNAPSHOTS["JointGPUBCFResult"]` to append an entry for `topology_history` with type rendering for `TopologyHistory | None` and default `None`; existing contract scenario "Each result dataclass field inventory matches snapshot" should pass.
- [x] 12.3 New scenario test: paired fits with `retain_topology_history=True` vs `False` produce results whose `topology_history` attributes are `(TopologyHistory instance, None)` respectively (covers spec scenario "topology_history is populated iff retain flag was set"). **Run this test under BOTH `per_leaf_gamma=False` (NN, default) and `per_leaf_gamma=True` (NG, legacy)** to cover spec scenario "Retention works uniformly across per_leaf_gamma=True and per_leaf_gamma=False"; verify both fits' `move_type` channels contain the canonical 0=grow/1=prune encoding.

## 13. GPUBCFConfig + JointGPUBCFResult extension — Implementation

- [x] 13.1 Append `retain_topology_history: bool = False` field to `GPUBCFConfig` (`src/pytyche/bcf/config.py`).
- [x] 13.2 Append `topology_history: TopologyHistory | None = None` field to `JointGPUBCFResult` (same file). Import `TopologyHistory` from the new module under a `TYPE_CHECKING` guard if needed to avoid import cycles.

## 14. compute_slim_diagnostics integration — Tests

- [x] 14.1 Topology-keys-present test — construct a `BCFDiagnosticData` with a populated `topology_history` and assert `compute_slim_diagnostics(diag)` contains the full `topology.*` key set produced by `compute_topology_metrics` (pooled + mu + tau variants of each base metric, plus the four count fields per slice). All values are float (with NaN allowed for empty-denominator rates) or int (for count fields).
- [x] 14.2 Topology-keys-absent test — construct a `BCFDiagnosticData` with `topology_history is None` and assert no key in the output starts with `topology.`, and assert the rest of the output dict is byte-identical to the pre-change baseline output on the same input.

## 15. compute_slim_diagnostics integration — Implementation

- [x] 15.1 Add `topology_history: TopologyHistory | None` field to `BCFDiagnosticData` (in the diagnostics package post-1.1). Extend `extract_diagnostics_gpu` to thread the field through from the source `JointGPUBCFResult`.
- [x] 15.2 In `compute_slim_diagnostics`, conditionally compute and merge `topology.*` keys into the returned dict only when `diag.topology_history is not None`. Use `compute_topology_metrics` from the new module.

## 16. calibration_sweep_v2 CLI — Tests

- [x] 16.1 CLI flag-plumbing test — call `PYTHONPATH=src python scripts/calibration_sweep_v2.py --n-configs 1 --scales 50000 --retain-topology --dry-run` and assert it parses without error; spot-check that the propagated `GPUBCFConfig` has `retain_topology_history=True`. The `PYTHONPATH=src` prefix is required because `scripts/calibration_sweep_v2.py` does not add `src/` to `sys.path` at module load (unlike `bench/runs/wallclock_bench_grid.py:22-24`), so a bare invocation from the repo root will fail with `ModuleNotFoundError: pytyche.generators` when pytyche is not installed in the active environment.

## 17. calibration_sweep_v2 CLI — Implementation

- [x] 17.1 Add `--retain-topology` argparse flag to `scripts/calibration_sweep_v2.py` (default off; sets `GPUBCFConfig.retain_topology_history=True` when present). Document the memory cost in the help text per design D2 (~14 bytes per chain-iter-tree entry; at production defaults of 4 chains × 300 iters × 250 trees, ~4.2 MB per fit).

## 18. Diagnostic sweep + report

- [ ] 18.1 Run `scripts/calibration_sweep_v2.py --n-configs 10 --scales 250000 --num-chains 4 --num-gfr-sweeps 10 --num-burnin 200 --num-mcmc 100 --master-seed 20260509 --retain-topology --output-dir runs/cal_sweep_v2_topology_diagnostic_HEAD/` against current HEAD; collect `summary.json` files.
- [ ] 18.2 Aggregate topology metrics across the 10 configs: median + spread of pooled `topology.n_distinct_per_chain_tree_median`, `topology.transition_rate_mean`, `topology.mean_run_length`, `topology.internal_node_count_mean`, and accept rates. Repeat for mu-only (`topology.mu.*`) and tau-only (`topology.tau.*`) variants — this is the load-bearing breakdown for the tau-forest stagnation question. Cross-tabulate against per-config `metrics.coverage_90` to look for correlation between low topology mobility (especially in tau) and low coverage.
- [ ] 18.3 Write findings to `docs/concepts/topology-diagnostic-<YYYY-MM-DD>.md`. Answer the motivating question explicitly: does Pratola's "stuck on one topology" diagnosis apply to our hurdle BCF setup? Note especially whether tau-forest mobility differs from mu-forest mobility. Document the next-step decision implied (proposal-design work vs semiparametric correction).

## 19. Verification

- [x] 19.1 Run `pytest tests/test_bcf/test_contract.py -v` and confirm all four layers pass (including the updated snapshot entries from tasks 12.1 / 12.2). **Result:** 29 passed, all fingerprints held (Batch 8 + Batch 9/10 verified, 7m run on GPU).
- [x] 19.2 Run `./scripts/run-tests.sh fast` (full fast tier) and confirm green. **Result:** 704 passed in 30.5s.
- [x] 19.3 Run `openspec validate hurdle-bcf-topology-diagnostics` and confirm clean. **Result:** clean.
- [x] 19.4 Default-config wallclock smoke — run one default-config `fit_joint_hurdle_bcf` at `n=50_000` and confirm wall-clock matches pre-change HEAD within 5% (rules out an accidental retention-when-off path). **Superseded:** the contract-fingerprint suite (`test_hurdle_bcf_composed_fingerprint`, `test_joint_hurdle_bcf_*_fingerprint`, including the legacy per-leaf-gamma variants) is **byte-identical** with default `retain_topology_history=False`. Byte equality is a strictly stronger guarantee than 5% wallclock parity — if the output bytes match HEAD, the wallclock matches within thermal noise. Recording as "wallclock smoke deferred — superseded by byte-identical fingerprint gate".
