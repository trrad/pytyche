# Context Brief: hurdle-bcf-topology-diagnostics

## Purpose

Add per-tree topology-hash observability to hurdle BCF so we can empirically test whether Pratola 2016's "chain stuck on a single tree topology" diagnosis applies to our under-coverage problem before committing weeks of sampler work. Pure additive observability — no sampler change, no fingerprint shift when the new flag is off.

## Key Decisions

- **D1 (hash scheme)**: Two `uint32` polynomial-hash lanes (~64 bits of combined entropy) over a *canonicalized* `(var_tree, split_tree)` pair. JAX defaults disable x64 (verified: `jnp.int64` silently truncates to int32), so we use two `uint32` lanes rather than flipping `jax_enable_x64` globally. Host-side `combine_lanes` yields `np.uint64` for storage. Canonicalization zeros `var_tree` where `split_tree == 0` because bartz uses `split_tree == 0` as the leaf flag (`bartz-ref/src/bartz/grove.py:237`) — predictor index 0 is a valid internal split variable.
- **D2 (retention path / JIT boundary)**: Four extra per-tree-per-iter output channels on the existing Stage-2 `lax.scan` in `_hurdle_step_forest`. The actual JIT-cache boundary is the per-chunk function in `pytyche.bcf.hurdle.orchestration._make_chunk_fn` / `_chunk_fn_cache` (around `orchestration.py:163`), not `_hurdle_step_forest` directly. The static `retain_topology_history` flag must be part of the chunk-function cache key; `False` produces byte-identical XLA codegen, `True` triggers one extra compile per chunk-length.
- **D3 (move-type encoding)**: uint8 channel, **canonical convention 0=grow, 1=prune**, used uniformly across spec/design/tasks. Derived from `HurdleMove.grow` (`1 - grow`). uint8 leaves room for future move types (rotate=2, perturb-cv=3).
- **D5 (TopologyHistory shape)**: Frozen dataclass with `hashes (uint64) / move_type (uint8) / accepted (bool) / internal_node_count (int32)` all of shape `(n_chains, n_iters_total, n_trees_total)` plus `burnin_iters: int` and `num_trees_mu: int`. Trees axis is `mu trees [: num_trees_mu] || tau trees [num_trees_mu:]`.
- **D7 (internal-node count)**: Count non-root heap positions where `split_tree != 0` (NOT `var_tree != 0`; bartz leaf flag is on split, not var). Field is named `internal_node_count` (not `rotatable_count`) — it is an upper bound on rotation candidates, doesn't account for split-rule constraints or min_samples_leaf.
- **D8 (per-forest metric emission)**: Each base metric emitted three times — pooled `topology.<base>`, mu-only `topology.mu.<base>`, tau-only `topology.tau.<base>`. Pooled would weight mu's 200 trees 4× more than tau's 50; per BCF's mu/tau separation philosophy (Hahn-Murray-Carvalho 2020), the forest-specific variants are load-bearing for the coverage analysis.
- **D9 (count + rate emission; NaN denominators)**: Raw counts (`grow_proposal_count`, `grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count`) emitted alongside derived rates. Rates are `float('nan')` when denominator is zero (e.g., no prune proposals in the post-burnin window) — explicit signal vs silent collapse to 0.
- **D10 (run-length metric)**: `mean_run_length` (mean length of constant-hash runs per (chain, tree)) emitted alongside `transition_rate_mean`, which in the current grow/prune-only sampler is roughly redundant with structural-accept-rate. Run-length carries the actual lifetime-on-topology signal relevant to the rotation hypothesis.
- **D11 (NG/NN consolidation)**: Both `sequential_body_ng` (per_leaf_gamma=True) and `sequential_body_nn` (per_leaf_gamma=False) emit the same retention contract. NG path now calls `_propose_single_tree_with_move` instead of the move-discarding `_propose_single_tree`, consuming move metadata the wrapper at `proposals.py:193` was already computing and dropping on the floor. Net effect: one fewer divergence between the two paths (they now share the proposal interface), not more. NG sampler behaviour is unchanged — the move tuple is purely a retention input on the NG side.

## Field count note for bcf-public-api delta

Current `GPUBCFConfig` has **26 fields** (per `tests/test_bcf/test_contract.py:113`, including `per_leaf_gamma` added in `gpu-hurdle-parallel-lml`). After this change: **27 fields**. The standing `openspec/specs/bcf-public-api/spec.md` is stale at "25 fields" — that gets sync'd via `/opsx:sync` after archive. Don't be confused if you read the standing spec first.

## Tasks

- Setup — package restructure (diagnostics.py → diagnostics/__init__.py + diagnostics/topology.py)
- Topology hash — tests + impl (two uint32 lanes; canonicalize-by-split-tree; combine_lanes helper)
- TopologyHistory data structure — tests + impl
- Aggregate metrics (compute_topology_metrics) — tests + impl (pooled + mu + tau slices; counts + NaN-rate semantics; run-length)
- Per-iter retention in _hurdle_step_forest — tests + impl (static flag flows through `_chunk_fn_cache`; four new scan channels: hash_lo, hash_hi, move_type, internal_node_count)
- fit_joint_hurdle_bcf integration — tests + impl (thread flag through `_make_chunk_fn`; accumulate channels across burnin+mcmc; combine lanes → uint64 on host)
- GPUBCFConfig + JointGPUBCFResult extension — tests + impl (26 → 27 field count; new field appended after per_leaf_gamma)
- compute_slim_diagnostics integration — tests + impl (conditional `topology.*`, `topology.mu.*`, `topology.tau.*` keys when history present)
- calibration_sweep_v2 CLI — tests + impl (--retain-topology flag plumbing)
- Diagnostic sweep + report (run 10 paired DGPs at 250k×4ch with retention; write findings to docs)
- Verification (contract suite, fast tier, openspec validate, default-off wallclock smoke)

## Files Affected

- `src/pytyche/bcf/diagnostics.py` → split into `diagnostics/__init__.py` (existing surface) + `diagnostics/topology.py` (new module)
- `src/pytyche/bcf/config.py` — append `retain_topology_history: bool = False` to `GPUBCFConfig`; append `topology_history: TopologyHistory | None = None` to `JointGPUBCFResult`
- `src/pytyche/bcf/hurdle/step.py` — `_hurdle_step_forest` gains static `retain_topology_history` argument and four new Stage-2 scan output channels when set
- `src/pytyche/bcf/hurdle/orchestration.py` — `_make_chunk_fn` cache key gains the static flag; per-chunk function emits retention channels when set; multi-chain dispatch accumulates retention arrays
- `src/pytyche/bcf/hurdle/model.py` — `fit_joint_hurdle_bcf` threads flag through and constructs `TopologyHistory` from retained channels (host-side lane combination via `combine_lanes`)
- `tests/test_bcf/test_topology.py` (new) — hash + history + metrics tests (including canonicalization, two-lane uint32, per-forest slicing, NaN-rate, run-length)
- `tests/test_bcf/test_contract.py` — append `retain_topology_history` to `CONFIG_FIELDS_SNAPSHOT` (position 27) and `topology_history` to `RESULT_FIELDS_SNAPSHOTS["JointGPUBCFResult"]`; new scenario for retention-flag round-trip
- `scripts/calibration_sweep_v2.py` — add `--retain-topology` flag
- `docs/concepts/topology-diagnostic-<YYYY-MM-DD>.md` (new) — diagnostic sweep findings report

## Spec Pointers

- `bcf-topology-diagnostics` (new capability) → Requirement: Topology hash is stable, deterministic, and structure-sensitive (with canonicalization-by-split-tree scenario); Requirement: TopologyHistory captures per-iter retention with explicit shape (with move-type encoding scenario); Requirement: Aggregate topology metrics are computed from a TopologyHistory (with per-forest-slicing scenario, empty-denominator NaN scenario, run-length scenario); Requirement: compute_slim_diagnostics exposes topology metrics when history is present. File: `openspec/changes/hurdle-bcf-topology-diagnostics/specs/bcf-topology-diagnostics/spec.md`
- `bcf-public-api` (modified) → Requirement: GPUBCFConfig dataclass shape is locked (modified: 26 → 27 fields, adds `retain_topology_history`); Requirement: BCF result dataclasses preserve shape and derived properties (modified: `JointGPUBCFResult` gains `topology_history` field). File: `openspec/changes/hurdle-bcf-topology-diagnostics/specs/bcf-public-api/spec.md`
