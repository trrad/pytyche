# establish-canonical-api — context brief

Compressed reference for stage-by-stage subagent dispatch. Read the full proposal/design/tasks/specs in `openspec/changes/establish-canonical-api/` for any details below that need expansion.

## What this change does

Post-extraction structural refactor: pytyche was filter-repo-extracted from stoa-stack; code lives at `pytyche.v2.*` with `_v2`/`_gpu` disambiguator suffixes that don't disambiguate against anything in pytyche-as-published. This change establishes the canonical 0.1.0 public API:

- **Namespace flatten**: `pytyche.v2.*` → `pytyche.*` (or sub-package equivalent)
- **Orchestrator decomposition**: 1738-line `gpu_bcf.py` splits into `bcf/preprocess.py` + `bcf/hurdle/{compose, correction, model, orchestration, proposals, step}.py`
- **Suffix-strip on public callables** (D5): `fit_continuous_bcf_gpu` → `fit_continuous_bcf`, `compare_variants_v2` → `compare_variants`, etc. Result/config dataclasses retain `GPU` (snapshot types — `GPUBCFConfig`, `JointGPUBCFResult`).
- **Public `__init__.py`** with explicit `__all__` (D6, ~31 exports across FIT/COMPARE/GENERATE/CALIBRATE/TARGET/CONTRACTS tiers)
- **`pytyche.research/` namespace** (D13) for `hurdle_proto.py` + `stochtree_bcf.py` (alternative impls); `run_monitor.py` → `pytyche.diagnostics.run_monitor`
- **Excise proto-estimator dispatch path** from `pytyche.target.sequential` (D13)
- **5 specs migrated** from stoa with paths/names updated: `bcf-public-api`, `generator-core`, `power-loop`, `test-performance`, `calibration-dashboard`

Out of scope: Sphinx framework + concept-doc curation (`pytyche-docs-bootstrap` follow-up); benchmark suite (`bcf-benchmark-suite` follow-up).

## Status (as of HEAD = 3b98e53)

**Done: 9/126 tasks. Stages 1 + 2 complete + 2 commits.**

- Stage 1 (pre-flight): contract suite green at v2 shape (17/17 GPU tests in 294s on dev-container Quadro RTX 5000, no CUDA compat issue); BASELINE_* fingerprints locked; gpu_bcf.py history (22 commits) intact via filter-repo
- Stage 2 (test-first scaffolding): `tests/test_v2/test_gpu_bcf_contract.py` → `tests/test_bcf/test_contract.py`; 7 xfail tests added describing post-rename canonical shape

**Remaining: Stages A → P**

## Stage protocol (for every stage)

1. Do the moves / edits per the tasks
2. **No-shim principle**: when a stage extracts code that consumers import from a v2 path, the SAME stage commit updates those consumers to canonical paths. Do NOT introduce re-export shims at v2 paths as a "transitional" workaround. The end-state has zero `pytyche.v2.*` references; pulling consumer updates forward, stage by stage, is what gets us there cleanly. Stage J's "update all consumer imports" task becomes a residual cleanup, not a bulk dump. Exception: `v2/gpu_bcf.py` itself stays as the orchestrator with hurdle code through Stages D-I; at Stage I when it's empty, the same commit updates its consumers and `git rm`s it.
3. Run fast-tier tests (`./scripts/run-tests.sh fast`) — must stay green between stages
4. (When stage touches BCF code) run Layer 1 contract subset: `python -m pytest tests/test_bcf/test_contract.py -m "not gpu"` — 8 passed + 7 xfailed expected
5. Commit with message `establish-canonical-api/<Stage>: <description>`. DO NOT bundle unrelated working-tree state (e.g., `.claude/settings.json` modifications) into stage commits — `git add` only files this stage actually touches.

GPU Layer 2/3 contract verification happens at Stage P (full suite) — running it at every stage costs ~5 min/run × 10 stages = too much wall-clock. Layer 1 (CPU JAX) catches symbol-resolution + math regressions.

## Key architectural decisions (cheat sheet)

- **D2**: `bcf/lml.py` (matches symbol names like `_log_marginal_leaves`); `bcf/preprocess.py` extracted to kill the lazy-import dance in `bcf/{continuous,binary}.py`
- **D4**: `runner.py` dropped (was already gone in extraction; design decision durable)
- **D5**: function names lose `_v2`/`_gpu`; result/config dataclasses retain `GPU`
- **D6**: explicit `__all__` in `pytyche/__init__.py`; `DecisionSummary` + `CellRegretStats` are submodule-only (consumers needing the type import from `pytyche.calibrate.scorecard`)
- **D11**: 4 sweep runners stay (each answers a different question); `calibration_sweep_v2.py` keeps `_v2` (script-level disambiguator vs prior-sensitivity `calibration_sweep.py`)
- **D12**: RunPod default switches to `calibration_sweep_v2.py` (variable-DGP)
- **D13**: `research/` namespace created for `hurdle_proto`, `stochtree_bcf`; `run_monitor.py` → `pytyche.diagnostics.run_monitor`; proto-estimator dispatch path EXCISED from `target.sequential` (the diagnostics tag string `estimator="proto"` set by `extract_diagnostics_proto` is unrelated and stays)

## Hot files / pitfalls

- `src/pytyche/v2/gpu_bcf.py` (1738L) — orchestrator. Re-exports from gpu_bcf_kernels/lml/config/diagnostics/cpu_gfr/gfr/continuous/binary at top. Splits across stages B/C/D/E/F/G/H/I.
- `src/pytyche/v2/bcf_diagnostics.py` (1478L) — MIXED. Stage B (task 4.5) splits: BCF-specific symbols (between-chunk, tau quantiles, `compute_segment_diagnostics`, `compute_slim_diagnostics`, `extract_diagnostics_gpu`, `compute_channel_attribution`) → `pytyche/bcf/diagnostics.py`; general convergence/coverage utilities → `pytyche/diagnostics/{convergence,coverage}.py`. Inventory each function before split.
- `src/pytyche/v2/sequential_targeting.py` (1061L) — Stage J task 12.11 excises the proto-estimator path: drop `_fit_bcf_proto` (line 363), drop `if config.estimator == "proto"` branch (lines 292-293), drop `from pytyche.v2.hurdle_proto import ...` block at top of file. Verify with `grep -rnE 'config\.estimator\s*==\s*"proto"' src/ scripts/ tests/` returns zero (the `estimator="proto"` string tag in `bcf_diagnostics.py::extract_diagnostics_proto` is a different concern — it's metadata on `BCFDiagnosticData`, not a dispatch path).
- Lazy imports of `_compute_basis` / `_preprocess_covariates` in `gpu_bcf_continuous.py` and `gpu_bcf_binary.py` (avoid circular import with gpu_bcf). Stage C extracts these into `bcf/preprocess.py` and removes the lazy-import dance — replace with module-top imports `from pytyche.bcf.preprocess import ...`.
- 154 import sites across 58 files in `src/`, `tests/`, `scripts/` need `pytyche.v2.X` → canonical-path updates. Use `git grep -lE 'pytyche\.v2'` to find them.
- Notebooks: 4 v1 notebooks (`prove_loop.py`, `analyze.py`, `discover_hte.py`, `calibration_scorecard_demo.py`) get `git rm`-ed at Stage L (broken since v1 strip pre-extraction). 3 v2 notebooks (`v2_slice.py`, `v2_visual_confidence.py`, `v2_power.py`) get a banner in `notebooks/README.md`.
- `scripts/diag_save_fit.py` gets `git rm`-ed at Stage J (orphan, used CPU stochtree baseline, never imported the canonical kernel).

## Test layout (post-migration, per test-performance spec)

- `tests/test_bcf/` — already exists post Stage 2; will gain `test_gpu_bcf.py` at Stage B
- `tests/test_calibrate/` — created at Stage J (test_sbc.py from test_calibrate.py + test_scorecard.py)
- `tests/test_compare/` — created at Stage J (test_variants.py from test_comparison_v2.py)
- `tests/test_generate/` — created at Stage J (test_api.py + test_core_*.py + test_clustered_templates.py + baselines/generator_config_fields.py)
- `tests/test_research/` — created at Stage J (test_hurdle_proto.py)
- Top-level `tests/test_<module>.py` files (test_contracts.py, test_summarize.py, test_validation.py, test_visual_confidence.py, test_metrics.py) — moved at Stage A

`tests/test_v2/` MUST NOT exist after Stage L. Verify with `test ! -d tests/test_v2`.

## Spec migration verification (Stage P)

Each migrated spec is at `openspec/changes/establish-canonical-api/specs/<spec-name>/spec.md`. Validate via `openspec validate establish-canonical-api`. After all stages land + sync, the deltas become standing specs at `openspec/specs/<spec-name>/spec.md`.

## Per-stage subagent contract

When dispatched for a stage:
1. Read this brief + the relevant `tasks.md` section for the stage
2. Execute the tasks mechanically — `git mv` for moves, `Edit` for import updates
3. Run `python -m pytest tests/test_bcf/test_contract.py -m "not gpu"` after the changes — must report 8 passed + 7 xfailed (until Stage I when the orchestrator goes; then expect originals to start failing — that's where to escalate to the orchestrator). Also run `./scripts/run-tests.sh fast` if scope is broader than BCF.
4. Mark the corresponding tasks `[x]` with one-line `**Done: <verification>**` annotation
5. Commit: `establish-canonical-api/<Stage>: <description>`
6. Return summary: tasks completed, files changed (count), tests run + outcome, any flagged issues

If anything is ambiguous or any test goes red unexpectedly, STOP and emit `---QUESTION---` block to the orchestrator. Do not proceed past unexpected red.
