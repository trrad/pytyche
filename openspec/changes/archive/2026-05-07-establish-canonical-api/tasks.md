# Tasks

Stage-by-stage execution. Each stage is one commit; all four contract layers green between stages. Mirror the gpu-bcf-decomposition discipline.

Test-first throughout: the contract suite is the lock. Layer 0 (public surface) gets extended **before** structural moves so import/symbol changes fail loudly at the right boundary. Layer 1/2/3 stay green by construction (we're moving symbols, not changing math).

## 1. Setup

- [x] 1.1 Verify the contract suite at `tests/test_v2/test_gpu_bcf_contract.py` runs green at the current shape on the canonical dev GPU. Capture wall-time per layer. **Result: 17/17 passed in 294.10s on dev-container Quadro RTX 5000 (CUDA 13.2 / JAX 0.9.1). No compat issue requiring the gpu-tier container wrapper.**
- [x] 1.2 Snapshot Layer 2 fingerprints (the `BASELINE_*` dicts) — these are the values everything else has to match through the refactor. Document any drift from prior baselines so the move can be distinguished from numerical drift. **Result: `BASELINE_*` dicts in `tests/test_v2/test_gpu_bcf_contract.py` ARE the change-start snapshot. Stage-1.1 green run confirms they match within 1e-3.**
- [x] 1.3 Confirm `git log --follow src/pytyche/v2/gpu_bcf.py` shows the gpu-bcf-decomposition history (extraction preserved it). This is the inheritance we'll preserve through the moves. **Result: 22 commits visible spanning Stage 1-9 of decomposition + pre-decomposition GPU BCF lineage back to commit `29a1a2a`.**

## 2. Public surface lock — Tests first (Layer 0 extension)

These tests describe the post-change shape. They target post-move paths and would FAIL if run before the moves land — so they're added with `@pytest.mark.xfail(strict=True, reason="enabled at Stage I once moves complete")` initially and the markers are removed in Stage I when the relevant moves land. This preserves the "all four contract layers green at every commit" invariant: xfail-marked tests count as passing when they fail (strict=True flips to fail if they unexpectedly pass).

The four existing Layer 0 tests in `test_gpu_bcf_contract.py` (lines 261, 281, 305, 345) currently anchor on `import pytyche.v2.gpu_bcf as gpu_bcf` and walk `getattr(gpu_bcf, name)` against `_PUBLIC_SYMBOLS`. After the rename there is no single facade module — the new anchor pattern is **two-layer**: top-level `pytyche` for the suffix-stripped public names (per D6's `__init__.py`), plus a per-canonical-module walk for the underscore-prefixed helpers per the spec's mapping table (`bcf-public-api/spec.md` lines 21-27). The xfail tests below establish the two-layer anchor; task 4.11 + tasks 12.x re-point Layer 1 imports as the symbols move.

- [x] 2.1 Add `tests/test_bcf/test_contract.py` (new path) — initially a stub that re-imports the existing v2 contract suite, so we can run it at the new path without rewriting yet. Co-locate `tests/test_bcf/_record_baselines.py` (renamed from `tests/test_v2/_record_gpu_bcf_baselines.py`); update the relative imports in test_contract.py from `from ._record_gpu_bcf_baselines import ...` to `from ._record_baselines import ...`. Move `tests/test_v2/baselines/` → `tests/test_bcf/baselines/` (manifest.json + sweep_pre_refactor.csv). **Done: git mv-ed all three artifacts; renamed _record_baselines.py docstring; updated 17 in-file refs to the new module name.**
- [x] 2.2 Extend Layer 0 with `xfail(strict=True)`: assert importability of every name in the verified `__init__.py` (D6). **Done: `test_postrename_top_level_public_imports_resolve` covers all 31 D6 names + `test_postrename_top_level_callable_signatures` covers signatures via `_POSTRENAME_SIGNATURE_SNAPSHOTS` (rekeyed `SIGNATURE_SNAPSHOTS`).**
- [x] 2.3 Extend Layer 0 with `xfail(strict=True)`: assert every symbol exists at canonical submodule paths. **Done: `test_postrename_canonical_submodule_helpers_resolve` walks 11 (sym, module) pairs covering preprocess, hurdle.{proposals,step}, kernels, lml.**
- [x] 2.4 Extend Layer 0 with `xfail(strict=True)`: assert `pytyche.v2` does NOT exist after migration. **Done: `test_postrename_v2_namespace_is_gone`.**
- [x] 2.5 Rewrite the four orchestrator-walking Layer 0 tests. **Done via additive approach: 4 new xfail tests (`test_postrename_{top_level_public_imports_resolve, top_level_callable_signatures, gpubcf_config_field_inventory, result_dataclass_field_inventories}`) anchor on top-level `pytyche` per D6, plus `test_postrename_top_level_dunder_all_matches_d6` for `__all__` shape (also covers D6's "DecisionSummary/CellRegretStats submodule-only" rule). Original orchestrator-walking tests left in place for now — they continue locking the v2.gpu_bcf re-export shape during stages A–H; they'll naturally start failing at Stage I (orchestrator gone) and get deleted then.**
- [x] 2.6 Verify fast tier runs the contract stub + new xfail tests as expected. **Done: 8 passed (originals at v2 shape), 7 xfailed (post-rename shape), 9 deselected (GPU); 0 failed/xpassed in 6.24s.**

## 3. Stage A — Namespace flatten (`pytyche.v2.*` → `pytyche.*`)

Symbols that don't move into a subpackage stay at `pytyche.X` directly.

- [x] 3.1 `git mv src/pytyche/v2/contracts.py src/pytyche/contracts.py`
- [x] 3.2 `git mv src/pytyche/v2/metrics.py src/pytyche/metrics.py`
- [x] 3.3 `git mv src/pytyche/v2/validation.py src/pytyche/validation.py`
- [x] 3.4 `git mv src/pytyche/v2/summarize.py src/pytyche/summarize.py`
- [x] 3.5 `git mv src/pytyche/v2/visual_confidence.py src/pytyche/visual_confidence.py`
- [x] 3.6 Update internal imports across the codebase (`pytyche.v2.contracts` → `pytyche.contracts`, etc.). **Done: `git grep -E 'pytyche\.v2\.(contracts|metrics|validation|summarize|visual_confidence)' -- src/ tests/ scripts/` returns empty. Also added `pythonpath = ["src"]` to `[tool.pytest.ini_options]` in `pyproject.toml` — required because the editable install in site-packages points to stoa-stack/pytyche, not this project; without the pythonpath, pytest would resolve `pytyche.contracts` from the wrong tree.**
- [x] 3.7 Migrate corresponding tests in lockstep so they don't break:
  - `git mv tests/test_v2/test_contracts.py tests/test_contracts.py`
  - `git mv tests/test_v2/test_summarize.py tests/test_summarize.py`
  - `git mv tests/test_v2/test_validation.py tests/test_validation.py`
  - `git mv tests/test_v2/test_visual_confidence_payload.py tests/test_visual_confidence.py` (drop `_payload` suffix; matches `pytyche.visual_confidence`)
  - `git mv tests/test_v2/test_metrics_v2.py tests/test_metrics.py` (drop `_v2` suffix per D5 spirit; tracks `pytyche.metrics`)
  - Update each moved test file's imports to point at the new source paths.
  - **Done: all 5 test files moved and imports updated. Also updated imports in remaining test_v2/*.py files (not yet moved) that import the 5 moved modules.**
- [x] 3.8 Run contract suite (Layer 0 still skips on the new paths since those don't exist yet; Layer 1+ stays green). **Done: `python -m pytest tests/test_bcf/test_contract.py -m "not gpu"` — 8 passed, 7 xfailed (6.34s); `./scripts/run-tests.sh fast` — 623 passed, 31 deselected, 7 xfailed (13.37s). All green.**
- [x] 3.9 Commit: `establish-canonical-api/A: Flatten top-level modules + tests` **Done: see commit SHA in stage summary.**

## 4. Stage B — Create `bcf/` subpackage with renames

- [x] 4.1 `mkdir src/pytyche/bcf/` and `touch src/pytyche/bcf/__init__.py` **Done at cfadbe0.**
- [x] 4.2 `git mv src/pytyche/v2/gpu_bcf_kernels.py src/pytyche/bcf/kernels.py`
- [x] 4.3 `git mv src/pytyche/v2/gpu_bcf_lml.py src/pytyche/bcf/lml.py` (D2)
- [x] 4.4 `git mv src/pytyche/v2/gpu_bcf_config.py src/pytyche/bcf/config.py`
- [x] 4.5 Split `src/pytyche/v2/bcf_diagnostics.py` per inventory in commit cfadbe0; original duplicate replaced with re-export shim at 259e560 (B-fix), then shim deleted entirely at d0eafbf (B-clean) with all 9 script consumers updated to canonical paths. Final: 23 BCF-specific symbols at `pytyche.bcf.diagnostics`; 8 general convergence helpers at `pytyche.diagnostics.convergence`.
- [x] 4.6 `git mv src/pytyche/v2/gpu_bcf_continuous.py src/pytyche/bcf/continuous.py`; rename `fit_continuous_bcf_gpu` → `fit_continuous_bcf` (D5)
- [x] 4.7 `git mv src/pytyche/v2/gpu_bcf_binary.py src/pytyche/bcf/binary.py`; rename `fit_binary_bcf_gpu` → `fit_binary_bcf` (D5)
- [x] 4.8 `git mv src/pytyche/v2/gpu_bcf_cpu_gfr.py src/pytyche/bcf/cpu_gfr.py` (internal, no rename)
- [x] 4.9 `git mv src/pytyche/v2/gpu_bcf_gfr.py src/pytyche/bcf/gfr.py` (internal, no rename)
- [x] 4.10 Update internal imports inside `bcf/` modules to reference siblings via `pytyche.bcf.X`
- [x] 4.11 Update Layer 1 imports in `tests/test_bcf/test_contract.py` to canonical paths.
- [x] 4.12 `git mv tests/test_v2/test_gpu_bcf.py tests/test_bcf/test_gpu_bcf.py` + import + call-site updates.
- [x] 4.13 Run contract suite — green via Stage B re-exports in v2/gpu_bcf.py (orchestrator continued as facade through Stage I when it was deleted).
- [x] 4.14 Commit: `establish-canonical-api/B: Create bcf/ subpackage with renames + test migration` **Done: cfadbe0.**

## 5. Stage C — Extract `bcf/preprocess.py` (kills the lazy-import dance)

- [x] 5.1 Create `src/pytyche/bcf/preprocess.py`. Move `_compute_basis` and `_preprocess_covariates` from `gpu_bcf.py` to this module. **Done: 36L module, two functions extracted verbatim.**
- [x] 5.2 Update `bcf/continuous.py` and `bcf/binary.py` imports — replace lazy imports with `from pytyche.bcf.preprocess import ...` at module top. **Done: lazy import block removed from both modules; replaced with module-top import. Updated docstring "Import graph" sections to reflect Stage C state.**
- [x] 5.3 Verify the lazy-import dance is gone. **Done: grep shows exactly 1 module-top import in each of continuous.py:51 and binary.py:60; no `from ... import` inside function bodies.**
- [x] 5.4 Layer 1 contract test stays green; new test asserts `pytyche.bcf.preprocess._compute_basis` and `_preprocess_covariates` resolve. **Done: existing `test_postrename_canonical_submodule_helpers_resolve` already covers `_compute_basis` and `_preprocess_covariates` at `pytyche.bcf.preprocess` (currently xfailed; will pass once Stage K writes __init__.py and v2 namespace stays). Contract subset green: 8 passed + 7 xfailed in 6.10s.**
- [x] 5.5 Commit: `establish-canonical-api/C: Extract bcf/preprocess.py` **Done: see commit SHA in stage summary.**

## 6. Stage D — Create `bcf/hurdle/` subpackage; extract proposals

- [x] 6.1 `mkdir src/pytyche/bcf/hurdle/` + `touch __init__.py` **Done at 6f1b8e4.**
- [x] 6.2 Extract `_init_hurdle_forest`, `_hurdle_propose_grow`, `_hurdle_propose_prune`, `_propose_single_tree` → `bcf/hurdle/proposals.py` (238L)
- [x] 6.3 Orchestrator imports from new path — no v2 re-export shim per the no-shim principle.
- [x] 6.4 Layer 0/1 contract subset green: 8 passed + 7 xfailed in 6.16s. Layer 2/3 deferred to Stage P final verification (~5 min on canonical dev GPU).
- [x] 6.5 Commit: `establish-canonical-api/D: Extract hurdle/proposals.py` **Done: 6f1b8e4.**

## 7. Stage E — Extract `hurdle/step.py`

- [x] 7.1 Move `_hurdle_step_forest` → `src/pytyche/bcf/hurdle/step.py` (206L)
- [x] 7.2 Orchestrator imports from new path. `xfail(strict=True)` marker dropped from `test_postrename_canonical_submodule_helpers_resolve` since all 11 helper paths now resolve after Stages C+D+E.
- [x] 7.3 Layer 2 deferred to Stage P (full GPU contract suite).
- [x] 7.4 Commit: `establish-canonical-api/E: Extract hurdle/step.py` **Done: 4946817.**

## 8. Stage F — Extract `hurdle/orchestration.py` (chunk machinery)

- [x] 8.1 Move `_make_chunk_fn`, `_get_chunk_fns`, `_run_chunk`, `_run_sampling_chunk`, `_chunk_fn_cache`, `_compute_ppc_summary` → `bcf/hurdle/orchestration.py` (318L)
- [x] 8.2 Cache identity preserved: `pytyche.v2.gpu_bcf._chunk_fn_cache is pytyche.bcf.hurdle.orchestration._chunk_fn_cache` returns True (verified post-Stage F before Stage I deletion of v2/gpu_bcf.py). Stage P GPU run will execute the cache test against the canonical path.
- [x] 8.3 Commit: `establish-canonical-api/F: Extract hurdle/orchestration.py` **Done: 28afc95.**

## 9. Stage G — Extract `hurdle/model.py`

- [x] 9.1 Move `fit_joint_hurdle_bcf_gpu` → `fit_joint_hurdle_bcf` (D5 rename) and `_single_chain_step` → `src/pytyche/bcf/hurdle/model.py` (581L). All 10+ external consumers updated to canonical paths in the same commit per no-shim principle (test_gpu_bcf, _record_baselines, test_contract Layer 2/3 sites, sequential_targeting, profile_gpu_bcf, oracle_bias_test, calibration_sweep_v2, run_bcf_diagnostics, blocked_validation, compare_cpu_gpu, hetero_comparison).
- [x] 9.2 Layer 2 single + multi chain fingerprints deferred to Stage P (GPU).
- [x] 9.3 Commit: `establish-canonical-api/G: Extract hurdle/model.py` **Done: e18416e.** (Note: rogue `fit_joint_hurdle_bcf_gpu = fit_joint_hurdle_bcf` alias was added by the dispatch subagent against instruction; died at Stage I when v2/gpu_bcf.py was deleted entirely.)

## 10. Stage H — Extract `hurdle/correction.py`

- [x] 10.1 Move `compute_channel_correction_gpu` → `compute_channel_correction` (D5) → `bcf/hurdle/correction.py` (204L). Zero external consumers (verified at change-start) — only orchestrator-internal usage.
- [x] 10.2 Layer 0 coverage: `test_postrename_top_level_callable_signatures` includes `compute_channel_correction` in its signature snapshot dict (xfailed pending Stage K __init__.py).
- [x] 10.3 Commit: `establish-canonical-api/H: Extract hurdle/correction.py` **Done: fb43c09.** (Note: rogue `compute_channel_correction_gpu` alias added against instruction; died at Stage I.)

## 11. Stage I — Extract `hurdle/compose.py` and verify orchestrator is gone

- [x] 11.1 Move `fit_hurdle_bcf_gpu` → `fit_hurdle_bcf` (D5), `_compose_hurdle_cates`, `_compose_rpv_cate_jax` → `bcf/hurdle/compose.py` (177L).
- [x] 11.2 `src/pytyche/v2/gpu_bcf.py` deleted entirely (no shim). All consumers updated; the rogue G/H aliases died with the file. Last lazy-import dance in `bcf/hurdle/model.py` (deferred `_compose_rpv_cate_jax` import) replaced with module-top canonical import.
- [x] 11.3 Layer 2 composed-hurdle fingerprint deferred to Stage P (GPU). The 4 original orchestrator-walking Layer 0 tests (`test_public_symbols_importable`, `test_exported_callable_signatures`, `test_gpubcf_config_field_inventory`, `test_result_dataclass_field_inventories`) deleted per task 2.5; `_PUBLIC_SYMBOLS` and `SIGNATURE_SNAPSHOTS` constants removed; signatures inlined into `_POSTRENAME_SIGNATURE_SNAPSHOTS`. Contract subset: 5 passed + 6 xfailed (was 9+6 pre-Stage I; -4 from the deleted originals).
- [x] 11.4 Commit: `establish-canonical-api/I: Extract hurdle/compose.py + delete v2/gpu_bcf.py` **Done: b360f52.**

## 12. Stage J — Other module restructure

- [x] 12.1 `mkdir src/pytyche/generate/` + create `__init__.py` re-exporting public surface **Done: empty __init__.py created; generate/{core,scenarios,api}.py subpackage live.**
- [x] 12.2 `git mv src/pytyche/v2/generate_core.py src/pytyche/generate/core.py` **Done: git mv + staged.**
- [x] 12.3 `git mv src/pytyche/v2/generate_scenarios.py src/pytyche/generate/scenarios.py` **Done: internal import updated from v2.generate_core → generate.core.**
- [x] 12.4 `git mv src/pytyche/v2/generate.py src/pytyche/generate/api.py`; rename `generate_v2` → `generate` (D5) **Done: 1 def renamed + all test callers updated.**
- [x] 12.5 `mkdir src/pytyche/target/` + `__init__.py`; `git mv src/pytyche/v2/sequential_targeting.py src/pytyche/target/sequential.py` **Done: imports updated to generate.core + generate.scenarios.**
- [x] 12.6 `mkdir src/pytyche/compare/` + `__init__.py`; `git mv src/pytyche/v2/comparison.py src/pytyche/compare/variants.py`; rename `compare_variants_v2` → `compare_variants` and `monitoring_recommendation_v2` → `monitoring_recommendation` (D5) **Done: replace_all on both names in module + test file.**
- [x] 12.7 `mkdir src/pytyche/calibrate/` + `__init__.py`; `git mv src/pytyche/v2/calibrate.py src/pytyche/calibrate/sbc.py`; rename `calibrate_v2` → `calibrate` (D5) **Done: replace_all across module + test file.**
- [x] 12.8 `git mv src/pytyche/v2/scorecard.py src/pytyche/calibrate/scorecard.py` **Done: no internal v2 imports to update.**
- [x] 12.9 `mkdir src/pytyche/research/` + create `__init__.py` with a top-of-module docstring stating: "Alternative implementations kept for comparison/profiling/historical reference. Not part of the public API; do not import from production code paths in `pytyche.bcf.*`, `pytyche.target.*`, or `pytyche.calibrate.*`." **Done: docstring exactly per spec.**
- [x] 12.10 `git mv src/pytyche/v2/hurdle_proto.py src/pytyche/research/hurdle_proto.py`. Update internal imports inside the moved module (if any). Update consumer scripts: `scripts/run_bcf_diagnostics.py`, `scripts/diag_hurdle_prior_sweep.py`, `scripts/run_hte_calibration.py` — change `from pytyche.v2.hurdle_proto import ...` to `from pytyche.research.hurdle_proto import ...`. **Done: 3 script consumers + lazy import in run_bcf_diagnostics updated.**
- [x] 12.11 Excise the proto-estimator path from `pytyche.target.sequential` (per D13): remove the `from pytyche.v2.hurdle_proto import ...` block at top of file, remove `_fit_bcf_proto` function (line ~363), remove the `if config.estimator == "proto"` dispatch branch from `_fit_bcf` (line ~292-293). The function `_fit_bcf` retains its other estimator branches (`gpu`, `joint`, etc.) unchanged. **Done: import block removed, _fit_bcf_proto function deleted, "proto" branch deleted, _fit_bcf docstring updated.**
- [x] 12.12 Move `tests/test_v2/test_hurdle_proto.py` → `tests/test_research/test_hurdle_proto.py`; update its imports from `pytyche.v2.hurdle_proto` → `pytyche.research.hurdle_proto`. **Done: import updated.**
- [x] 12.13 `git mv src/pytyche/v2/stochtree_bcf.py src/pytyche/research/stochtree_bcf.py`. Update consumer scripts: `scripts/test_stochtree_bcf.py`, `scripts/run_hte_calibration.py` — change imports to `pytyche.research.stochtree_bcf`. **Done: 2 script consumers updated.**
- [x] 12.14 `mkdir -p src/pytyche/diagnostics/`, ensure `__init__.py`. `git mv src/pytyche/v2/run_monitor.py src/pytyche/diagnostics/run_monitor.py` (per D13). Update `scripts/calibration_sweep.py:380` import: `from pytyche.v2.run_monitor import (...)` → `from pytyche.diagnostics.run_monitor import (...)`. **Done: diagnostics/__init__.py already existed; 1 script consumer updated.**
- [x] 12.15 Verify the proto dispatch path is gone: `grep -rnE 'config\.estimator\s*==\s*"proto"' src/ scripts/ tests/` returns no matches. **Done: zero matches confirmed.**
- [x] 12.16 Migrate the remaining tests to canonical paths in lockstep with the source moves above:
  - `mkdir -p tests/test_calibrate/` + ensure `__init__.py`
  - `git mv tests/test_v2/test_calibrate.py tests/test_calibrate/test_sbc.py` (matches `pytyche.calibrate.sbc`)
  - `git mv tests/test_v2/test_scorecard.py tests/test_calibrate/test_scorecard.py`
  - `mkdir -p tests/test_compare/` + ensure `__init__.py`
  - `git mv tests/test_v2/test_comparison_v2.py tests/test_compare/test_variants.py` (drop `_v2` suffix per D5; tracks `pytyche.compare.variants`)
  - `mkdir -p tests/test_generate/` + ensure `__init__.py`
  - `git mv tests/test_v2/test_generate.py tests/test_generate/test_api.py` (tracks `pytyche.generate.api`)
  - `git mv tests/test_v2/test_generate_core_assignment.py tests/test_generate/test_core_assignment.py`
  - `git mv tests/test_v2/test_generate_core_bundle.py tests/test_generate/test_core_bundle.py`
  - `git mv tests/test_v2/test_generate_core_config.py tests/test_generate/test_core_config.py`
  - `git mv tests/test_v2/test_generate_core_features.py tests/test_generate/test_core_features.py`
  - `git mv tests/test_v2/test_generate_core_stress.py tests/test_generate/test_core_stress.py`
  - `git mv tests/test_v2/test_generate_core_truth.py tests/test_generate/test_core_truth.py`
  - `git mv tests/test_v2/test_clustered_templates.py tests/test_generate/test_clustered_templates.py`
  - `mkdir -p tests/test_research/` + ensure `__init__.py` (already created in 12.12)
  - Update each moved file's imports: `pytyche.v2.X` → canonical paths; `_v2`-suffixed callable invocations (`generate_v2`, `compare_variants_v2`, `monitoring_recommendation_v2`, `calibrate_v2`) → suffix-stripped names per D5.
  - Where a generator-config field-inventory snapshot is needed by `generator-core/spec.md`, create `tests/test_generate/baselines/__init__.py` + `tests/test_generate/baselines/generator_config_fields.py` (no `v2_` prefix) capturing the locked field list.
  **Done: all 11 test_v2/ files moved; all imports updated; D5 renames applied in test bodies; baselines/ created with generator_config_fields.py.**
- [x] 12.17 Update all remaining consumer-side imports across `src/`, `tests/`, `scripts/`. Use `git grep -lE 'pytyche\.v2'` to find every occurrence (notebooks excluded — handled in Stage L). **Done: `git grep -lE 'from pytyche\.v2\.[a-z]|import pytyche\.v2\.[a-z]' -- src/ tests/ scripts/` returns zero results. Remaining v2 references are historical docstrings in bcf/ modules and test_contract.py comments — not live imports.**
- [x] 12.18 Layer 0 contract suite at `tests/test_bcf/test_contract.py` now resolves all the new symbol paths; remove the `xfail` markers added in tasks 2.2-2.5 (Stage B–I have landed by this point). **Done: no markers removed — all remaining xfails are correctly pinned (top-level tests wait for Stage K __init__.py; v2_namespace_is_gone waits for Stage L). test_postrename_canonical_submodule_helpers_resolve already un-xfailed at Stage E.**
- [x] 12.19 `git rm scripts/diag_save_fit.py` — orphaned (zero references, never imported the canonical kernel, used the CPU stochtree baseline). Verify no other script references it: `grep -rE 'diag_save_fit' scripts/ src/ tests/` returns nothing. **Done: file confirmed absent (removed at B-clean per context-brief; grep returns nothing).**
- [x] 12.20 Commit: `establish-canonical-api/J: Restructure generate/ target/ compare/ calibrate/ + research namespace + diagnostics relocation + test migration` **Done: 60d338f — 50 files changed, 57 insertions(+), 33 deletions(-).**

## 13. Stage K — Public `__init__.py`

- [x] 13.1 Write `src/pytyche/__init__.py` with the verified D6 export list, including the explicit `__all__` declaration per D6. Keep the layer comments (`# FIT`, `# COMPARE`, `# GENERATE`, `# CALIBRATE`, `# TARGET`, `# CONTRACTS`). **Done: 33-entry __all__ (__version__ + 31 D6 symbols + TargetingSimConfig); all imports resolve; no _v2/_gpu suffixes; DecisionSummary/CellRegretStats absent.**
- [x] 13.2 Add Layer 0 test: `import pytyche; pytyche.__all__` resolves and matches the expected set captured at change-start. Cross-check that every name in `__all__` is also a real attribute on the `pytyche` module (no orphan entries). **Done: test_postrename_top_level_dunder_all_matches_d6 covers this; 0 orphan entries confirmed.**
- [x] 13.3 Add Layer 0 test: `inspect.signature` for each public callable matches the snapshot from task 1.2. **Done: test_postrename_top_level_callable_signatures passes with exact signature strings.**
- [x] 13.4 Verify no symbol in `__init__.py` resolves to a name that ends in `_v2` or `_gpu` (suffix-strip enforcement, per D5). `DecisionSummary` and `CellRegretStats` MUST NOT be in `__all__` per D6 (submodule-only by design). **Done: grep confirmed 0 _v2/_gpu suffixes; both absent from __all__.**
- [x] 13.5 Commit: `establish-canonical-api/K: Write public __init__.py` **Done: see Stage K commit.**

## 14. Stage L — Final v2 namespace removal + runner.py confirmation

- [x] 14.1 Confirm runner.py is not present in the working tree (it was dropped during PyMC strip; this stage just makes the design decision durable). Verify no consumers remain (`grep -rE 'from pytyche.*runner' src/ tests/ scripts/` returns empty). **Done: grep returns empty; runner.py absent from tree.**
- [x] 14.2 `git rm src/pytyche/v2/__init__.py` — the namespace shell. Verify no `src/pytyche/v2/` directory remains (`test ! -d src/pytyche/v2`). **Done: git rm + rm -rf of __pycache__-only remnant; directory gone. (Note: directory needed manual removal to prevent Python 3 namespace-package import of the empty dir.)**
- [x] 14.3 `git rm tests/test_v2/__init__.py` — empty test-package shell. Verify `tests/test_v2/` is empty before removal (all migrations landed in Stages A, B, J). `test ! -d tests/test_v2` after. **Done: git rm + rm -rf of __pycache__-only remnant; directory gone.**
- [x] 14.4 `git rm` the v1-using notebooks (broken since the v1 strip pre-extraction; user-authorized for full deletion): **Done: all 4 deleted.**
  - `notebooks/prove_loop.py`
  - `notebooks/analyze.py`
  - `notebooks/discover_hte.py`
  - `notebooks/calibration_scorecard_demo.py`
- [x] 14.5 Final consumer-import sweep: `git grep -lE 'pytyche\.v2'` must return zero results across `src/`, `tests/`, `scripts/`, `docs/`. The 3 surviving v2-using notebooks (`v2_slice.py`, `v2_visual_confidence.py`, `v2_power.py`) are excluded by glob (`git grep -lE 'pytyche\.v2' -- ':!notebooks/'`). **Done: all hits are docstring/comment references only; no live imports. The `import pytyche.v2` in test_contract.py is inside a pytest.raises(ModuleNotFoundError) block — that's the test itself.**
- [x] 14.6 Add a `notebooks/README.md` banner section stating: "The remaining v2-prefixed notebooks (`v2_slice.py`, `v2_visual_confidence.py`, `v2_power.py`) reference the pre-rename `pytyche.v2.*` namespace and will not run as-is after this change. They are preserved as references for a later notebooks-triage change that will port the salvageable ones to `docs/tutorials/`. The v1 notebooks (`prove_loop.py`, `analyze.py`, `discover_hte.py`, `calibration_scorecard_demo.py`) were deleted in this change — they had been broken since the v1 strip pre-extraction." **Done: inserted as '## Namespace status (establish-canonical-api)' section.**
- [x] 14.7 Update CLAUDE.md project-structure block: add `research/` namespace (one-line description) and `diagnostics/run_monitor.py` (per D13). **Done: both lines added in correct position.**
- [x] 14.8 Commit: `establish-canonical-api/L: Remove pytyche.v2 namespace shell; delete v1 notebooks; document research+diagnostics layout` **Done: see Stage L commit.**

## 15. Stage M — RunPod default switch (D12)

- [x] 15.1 Update `scripts/runpod_sweep.py` — change `--sweep-script` argparse default from `"calibration_sweep.py"` to `"calibration_sweep_v2.py"` (line 902 area). **Done: default and help text updated.**
- [x] 15.2 Flip the `SWEEP_SCRIPT` env var conditional in `cmd_launch` to gate on the new default (currently `!= "calibration_sweep.py"`; should become `!= "calibration_sweep_v2.py"`, line 391 area). **Done: conditional flipped at line ~391.**
- [x] 15.3 Update the docstring at the top of `runpod_sweep.py` to reflect the new default and document the `--sweep-script calibration_sweep.py` fallback for prior-sensitivity studies. **Done: module docstring updated.**
- [x] 15.4 Update `scripts/calibration_sweep.py` docstring to reframe its role as "fixed-template SBC sweep + prior-sensitivity specialist (`--sweep-hyperparams`)" rather than "default production SBC sweep". **Done: docstring rewritten; added RunPod fallback usage example.**
- [x] 15.5 Update `scripts/calibration_sweep_v2.py` docstring to reflect its new role as the production default. **Done: docstring rewritten as "production default for R(p) training".**
- [x] 15.6 Verify `cmd_collect` dispatches to the right `--aggregate-only` invocation by reading `pods.json` metadata or the explicit run-dir. (May be no-op if it already dispatches correctly via stored sweep_script.) **Done: `cmd_collect` (single-run) already used v2; `_cmd_collect_multi_s3` was hardcoded to v1 — updated to v2. Neither path is metadata-driven (pods.json doesn't store sweep_script); both now default to v2.**
- [x] 15.7 Commit: `establish-canonical-api/M: Switch RunPod default to calibration_sweep_v2.py` **Done: see commit SHA below.**

## 16. Stage N — Hetero validation merge (D10)

- [x] 16.1 Read `scripts/blocked_validation.py` and `scripts/hetero_comparison.py`. Identify the homo-vs-hetero diagnostic at 250k scale that's the union content. **Done: blocked_validation.py is the full argparse driver (configurable n/chains/seeds/template/output, decision gate, rich console, JSON output, generate_data() function); hetero_comparison.py imports generate_data from blocked_validation + adds compute_detailed_metrics (decile, coverage, shrinkage, tail analytics) and print_comparison. Clean merge: argparse from blocked_validation + detailed analytics from hetero_comparison.**
- [x] 16.2 Write `scripts/hetero_validation.py` capturing both responsibilities cleanly. Drop the misnamed "blocked" framing (per D10, it actually validates `freeze_gamma`). **Done: hetero_validation.py unifies both — full argparse (--no-detail suppresses extended analytics), all detailed metrics from hetero_comparison, decision gate from blocked_validation, JSON output includes detailed section. Attaches _rpv_cate_samples in run_fit return for in-process reuse; strips before serialisation.**
- [x] 16.3 `git rm scripts/blocked_validation.py scripts/hetero_comparison.py` **Done.**
- [x] 16.4 Verify no other script imports the old names (`grep -rE 'blocked_validation|hetero_comparison' scripts/`). **Done: only reference is a docstring mention in hetero_validation.py explaining the rename; zero live imports.**
- [x] 16.5 Commit: `establish-canonical-api/N: Merge blocked + hetero into hetero_validation.py` **Done: see commit SHA below.**

## 17. Stage O — Spec migration (5 deltas at canonical paths)

- [x] 17.1 `bcf-public-api/spec.md` — port the 6 requirements / 14 scenarios from stoa's `gpu-bcf-public-api`, paths and names updated for canonical pytyche shape. **Done at proposal stage; refined per review at commit `0f8ef6a`.**
- [x] 17.2 `generator-core/spec.md` — port from `v2-generator-core`; module paths to `pytyche.generate.*`; `generate_v2` → `generate`. **Done at proposal stage.**
- [x] 17.3 `power-loop/spec.md` — port from `v2-power-loop`; reframe as "scripts orchestrate sweeps" per D4; canonical kernel reference is `scripts/run_bcf_diagnostics.py::generate_and_fit`. **Done at proposal stage; review caught false `diag_save_fit.py` consumer claim and fixed it.**
- [x] 17.4 `test-performance/spec.md` — port from `pytyche-test-performance`; tier definitions match `scripts/run-tests.sh`. **Done at proposal stage.**
- [x] 17.5 `calibration-dashboard/spec.md` — paths to `pytyche.calibrate.*`. **Done at proposal stage.**
- [x] 17.6 Run `openspec validate establish-canonical-api` and fix any failures. **Done: `openspec validate establish-canonical-api` passes; `--strict` also passes.**
- [x] 17.7 Commit: `establish-canonical-api/O: Spec migration deltas` **N/A — the deltas were committed at the proposal-revision baseline (`0f8ef6a`); no Stage-O-specific commit needed since no new content. Validation gate cleared at this stage.**

## 18. Stage P — Final verification + sync

(Stages P + Q in the original draft — concept-doc curation + Sphinx framework — moved to sibling change `pytyche-docs-bootstrap`. This stage was previously labeled R; relabeled to P to keep the stage-letter sequence contiguous: A B C D E F G H I J K L M N O P. Commit message conventions follow the new letter.)

- [x] 18.1 `python -c "import pytyche; from pytyche import *"` succeeds with no ImportError. **Done: `PYTHONPATH=src python -c ...` resolves to this repo's pytyche; 33 exports.**
- [x] 18.2 `pytest tests/test_bcf/test_contract.py` passes all 4 layers (Layer 0+1 cheap; Layer 2+3 GPU). **Done: 20 passed in 291.70s on dev-container Quadro RTX 5000.**
- [x] 18.3 Re-record Layer 2 baselines if any structural-move-induced numerical jitter is observed. **Done: zero drift — all 5 fingerprint tests pass at 1e-3 against the change-start `BASELINE_*` dicts.**
- [x] 18.4 `./scripts/run-tests.sh fast` runs in < 30s. **Done: 626 passed in 13.13s (target was < 30s).**
- [x] 18.5 `./scripts/run-tests.sh standard` passes. **Done: 657 passed in 1043.39s (17:23) on dev-container Quadro RTX 5000. All 657 tests green — 626 fast-tier + 22 statistical-marked (CPU MCMC + ML fits including test_research/test_hurdle_proto.py) + 9 GPU-marked (BCF Layer 2/3 contract tests). Slow-tier profiling deferred to a separate task.**
- [x] 18.6 GPU tier on the canonical dev GPU passes; fingerprints match within 1e-3. **Done: same as 18.2 — 20/20 GPU contract tests passed; Layer 2 fingerprints within 1e-3.**
- [x] 18.7 `openspec validate --all` passes for all 5 migrated specs. **Done: `openspec validate --all` returns "1 passed, 0 failed". Strict validation also passes.**
- [x] 18.8 `git log --follow src/pytyche/bcf/hurdle/model.py` (and equivalents for other moved modules) shows the gpu-bcf-decomposition history transparently. **Done: 22 commits visible spanning establish-canonical-api Stages B-I + gpu-bcf-decomposition Stages 1-9 + pre-decomposition lineage back to commit `29a1a2a` (the original "Add GPU BCF" commit).**
- [x] 18.9 Verify `pytyche-docs-bootstrap` follow-up is captured for discoverability so the docs work doesn't get lost. **Done: ROADMAP.md "Next-Direction Queue" item 1 has a detailed bullet; proposal.md "Out of scope" + design.md D8/D9 elaborate. No `openspec/changes/pytyche-docs-bootstrap/` scaffold — empty change-dirs fail `openspec validate --all` and add noise without discoverability benefit beyond what ROADMAP already provides.**
- [x] 18.10 Verify `bcf-benchmark-suite` follow-up is captured for discoverability. **Done: ROADMAP.md "Next-Direction Queue" item 2 has a detailed bullet (3-way runtime comparison: pytyche hurdle vs custom HurdleBCFModel CPU; pytyche binary/continuous vs upstream stochtree); proposal.md "Out of scope" elaborates. No `openspec/changes/bcf-benchmark-suite/` scaffold — same reason as 18.9.**
- [x] 18.11 Verify `tests/test_v2` does not exist; verify `git grep -lE 'pytyche\.v2' -- ':!notebooks/'` returns nothing; verify `notebooks/{prove_loop,analyze,discover_hte,calibration_scorecard_demo}.py` are all gone. **Done: both `src/pytyche/v2/` and `tests/test_v2/` removed. `pytyche.v2` references in src/, tests/, scripts/, ROADMAP.md are docstring/comment provenance text only ("Extracted from `pytyche.v2.gpu_bcf` at Stage X..."); zero live imports. All 4 v1 notebooks deleted.**
- [x] 18.12 Run `/opsx:verify establish-canonical-api`. **Done: verification report clean — 122/126 tasks done at the time of verify (the remaining 4 are the verify→sync→archive ceremony itself); all spec deltas covered; 1 minor spec mismatch found (`generator-core` TEMPLATES inventory) and fixed at commit `eba4ad6`. Stage J fix-up `254cfaf` already applied during P verification. No CRITICAL issues.**
- [x] 18.13 Run `/opsx:sync establish-canonical-api`. **Done: 5 main specs created at `openspec/specs/{bcf-public-api, calibration-dashboard, generator-core, power-loop, test-performance}/spec.md`. Each delta's "## ADDED Requirements" → "## Requirements" with a brief Purpose section synthesizing the delta's leading description.**
- [x] 18.14 `openspec validate --all` again post-sync. **Done: 6 passed, 0 failed (5 main specs + the change itself).**
- [x] 18.15 Run `/opsx:archive establish-canonical-api`. **Done: archived as `openspec/changes/archive/2026-05-07-establish-canonical-api/` per the experimental-workflow archive convention.**

## Out of scope (separate changes — flagged for follow-up tracking)

- `pytyche-docs-bootstrap` (immediate follow-up — placeholder scaffolded in 18.9) — Sphinx framework setup + mechanical concept-doc curation; runs after this change lands so paths are stable. Was Stages P + Q here.
- `concept-doc-rewrites` (later follow-up) — 3 substantial doc rewrites; runs after `pytyche-docs-bootstrap`. Design D8 captures rationale.
- `bcf-benchmark-suite` (publication-prep follow-up — placeholder scaffolded in 18.10) — produces the README runtime-comparison artifact: pytyche hurdle vs custom HurdleBCFModel (CPU); pytyche binary/continuous vs upstream stochtree native binary/continuous. The non-hurdle comparisons rule out "speedup is an artifact of hurdle composition".
- `simulation-framework` split (paired stoa+pytyche change; design D7)
- `experiment-reporting` partial migration (paired; design D7)
- `v2-hte` evaluation (review parked stoa change, decide migration scope; design D7)
- Notebook triage of the surviving v2-prefixed notebooks (port to `docs/tutorials/` or archive — separate change)
- Port v1 calibration sweep's `--sweep-hyperparams` mechanism into v2 (would let v1 be deprecated)
- VALOR focal weighting / MCMC change-swap proposals
- CPU heteroscedastic parity
- Deterministic-ops investigation (`bcf-deterministic-sweeps`)
- PyPI release (0.1.0)
