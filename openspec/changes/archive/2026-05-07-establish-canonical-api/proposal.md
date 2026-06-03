## Why

Pytyche was just extracted from stoa-stack via filter-repo + merge, preserving the development history of every shipped module. The repo sits in an interim state: code lives at `pytyche.v2.*` (the namespace it had in stoa), the orchestrator (`gpu_bcf.py`, 1,738 lines) wasn't sub-decomposed during the prior gpu-bcf-decomposition refactor (it was deliberately deferred to "after extraction"), and several public symbols still carry `_v2` suffixes that were disambiguators relative to v1 (which doesn't ship to pytyche).

This change establishes the canonical public API of pytyche-as-published-library:

- **Single canonical namespace** — drop `pytyche.v2.*` to `pytyche.*`. v1 doesn't ship; v2 doesn't need to disambiguate from anything.
- **Sub-decompose the orchestrator** per the destination shape we documented in the gpu-bcf-decomposition design but deferred: pull `_compute_basis` / `_preprocess_covariates` into `bcf/preprocess.py` (kills the lazy-import dance), introduce a `bcf/hurdle/` subpackage with `compose / correction / model / orchestration / proposals / step` siblings.
- **Drop disambiguator suffixes (`_v2` AND `_gpu`) from public API** — `compare_variants_v2` → `compare_variants`, `monitoring_recommendation_v2` → `monitoring_recommendation`, `generate_v2` → `generate`, `calibrate_v2` → `calibrate`, `fit_*_bcf_gpu` → `fit_*_bcf`, `compute_channel_correction_gpu` → `compute_channel_correction`. Internal CPU/PyMC paths aren't public surface; backend selection (if ever needed) belongs at the backend layer, not function names. (Snapshot dataclass names like `GPUBCFConfig` retain `GPU` to disambiguate from future variants.)
- **Drop `runner.py`** — was orphaned during PyMC strip; survey confirms zero consumers. Parallel orchestration was solving PyMC compiledir-lock contention that doesn't apply to JAX/GPU; sweep scripts each have their own `run_one()` shape because each records different metrics. YAGNI on extraction until 3+ sweeps converge.
- **Define the public `__init__.py`** — five tiers from the extraction doc (FIT / COMPARE / GENERATE / CALIBRATE / TARGET), exporting only symbols that verifiably exist today. Aspirational APIs stay out until they're real.
- **Migrate the inherited specs** — 5 specs from stoa-side need module-path updates and (in two cases) name updates: `gpu-bcf-public-api` → `bcf-public-api`, `v2-generator-core` → `generator-core`, `v2-power-loop` → `power-loop` (reframed for scripts-as-orchestrators per D4), `pytyche-test-performance` → `test-performance`, `calibration-dashboard`. Three other specs (`simulation-framework`, `experiment-reporting`, `v2-hte`) are partial migrations — paired stoa+pytyche follow-up changes; verdict captured in design D7.
- **Concept doc curation deferred to `pytyche-docs-bootstrap`** — concept-doc relocations + light/medium cleanup move to a sibling change focused on the docs framework, so this change stays focused on structural rename + spec migration. The substantial rewrites stay even further out (`concept-doc-rewrites` after docs framework lands). Concept docs are *not* on the critical path of any consumer at v0.1.0; they survive intact (just at their stoa-ported locations) until the docs-bootstrap change handles them.
- **Sphinx docs framework deferred to `pytyche-docs-bootstrap`** — Sphinx setup, autodoc on the public surface, and the docs-framework scaffolding move to a sibling change. CLAUDE.md's "Reference (auto-generated)" requirement is honored on the same release timeline; the split is purely about scope manageability for this structural change.

This change is **largely structural with one algorithmic gate** — the four-layer contract suite (public surface, pure-math, end-to-end fingerprint, module invariants) must stay green at every commit, just like during the original `gpu-bcf-decomposition`. The 17-test contract suite from stoa is preserved in `tests/test_v2/test_gpu_bcf_contract.py`; baselines are locked in `tests/test_v2/baselines/`. Tests get migrated to the new module paths during the change, and the fingerprint baselines get re-captured once.

## What Changes

- **Namespace flatten**: every `pytyche.v2.X` → `pytyche.X` (or sub-package equivalent like `pytyche.bcf.X`). All internal imports updated. Tests updated to import from the new paths.
- **Orchestrator sub-decomposition** (the deferred work from gpu-bcf-decomposition):
  - `gpu_bcf_kernels.py` → `bcf/kernels.py`
  - `gpu_bcf_lml.py` → `bcf/lml.py` (matches function names like `_log_marginal_leaves`; module is internal)
  - `gpu_bcf_config.py` → `bcf/config.py`
  - `gpu_bcf_diagnostics.py` → `bcf/diagnostics.py`
  - `gpu_bcf_continuous.py` → `bcf/continuous.py`
  - `gpu_bcf_binary.py` → `bcf/binary.py`
  - `gpu_bcf_cpu_gfr.py` → `bcf/cpu_gfr.py`
  - `gpu_bcf_gfr.py` → `bcf/gfr.py`
  - `gpu_bcf.py` (1,738 lines) split into:
    - `bcf/preprocess.py` (~30 L) — `_compute_basis`, `_preprocess_covariates`
    - `bcf/hurdle/compose.py` — `fit_hurdle_bcf` + `_compose_hurdle_cates` + `_compose_rpv_cate_jax`
    - `bcf/hurdle/correction.py` — `compute_channel_correction`
    - `bcf/hurdle/model.py` — `fit_joint_hurdle_bcf` + `_single_chain_step`
    - `bcf/hurdle/orchestration.py` — chunk machinery
    - `bcf/hurdle/proposals.py` — `_init_hurdle_forest`, `_hurdle_propose_grow/prune`
    - `bcf/hurdle/step.py` — `_hurdle_step_forest`
- **Other module restructure**:
  - `generate_core.py` + `generate_scenarios.py` + `generate.py` → `generate/{core,scenarios,api}.py` (drop `_v2` from `generate_v2`)
  - `sequential_targeting.py` → `target/sequential.py`
  - `comparison.py` (drop `_v2` suffixes) → `compare/variants.py`
  - `bcf_diagnostics.py` → split: `bcf/diagnostics.py` (BCF-specific: between-chunk, tau quantiles) + `diagnostics/{convergence,coverage}.py` (general: R-hat, ESS, calibration bins)
  - `calibrate.py` → `calibrate/sbc.py` (drop `_v2` from `calibrate_v2`); `scorecard.py` → `calibrate/scorecard.py`
  - `contracts.py`, `metrics.py`, `validation.py`, `summarize.py` stay near top-level
- **Public `__init__.py`** with the 5-tier export structure from the extraction doc, naming only what verifiably exists. Aspirational APIs (e.g. parts that need rebuilding) stay out.
- **Sphinx docs setup** at `docs/conf.py` + `docs/index.rst`. Autodoc on the public surface. `myst-parser` so we can write docs in markdown alongside the existing concept docs.
- **Spec migration** — 5 specs ported from stoa with paths updated, names updated where applicable. The contract suite (which is the spec for `bcf-public-api`) must stay green throughout. Out-of-scope partial migrations (`simulation-framework` split, `experiment-reporting` partial, `v2-hte` evaluation) are paired stoa+pytyche follow-up changes — see design D7.
- **Concept doc curation — mechanical only.** Light cleanup on 2 ship-as-is docs; relocate 2 to `docs/research/` and 1 to `docs/vision/`; 1 medium cleanup. **3 substantial rewrites are deferred** to follow-up `concept-doc-rewrites` change so they get reviewed substantively rather than alongside path-update mechanics.
- **Hetero validation script merge** — `scripts/blocked_validation.py` + `scripts/hetero_comparison.py` → `scripts/hetero_validation.py` (small).
- **Switch RunPod default sweep script to v2 (variable-DGP)** — `scripts/runpod_sweep.py` defaults `--sweep-script` to `calibration_sweep_v2.py` (was `calibration_sweep.py`). Rationale: variable-DGP topology sampling is methodologically correct for SBC R(p) training; v1 stays as the prior-sensitivity specialist (kept via the explicit `--sweep-script calibration_sweep.py` flag).
- **Drop orphaned `scripts/diag_save_fit.py`** — single-author pickling utility for the CPU stochtree baseline (`stochtree.hurdle_bcf.HurdleBCFModel`); zero references anywhere; defined its own local `generate_and_fit` rather than reusing the canonical kernel. Drop alongside the structural rename so the script set is honest.
- **Delete v1 notebooks** — `notebooks/{prove_loop,analyze,discover_hte,calibration_scorecard_demo}.py` import from v1 paths (`pytyche.analyze`, `pytyche.comparison`, `pytyche.viz`, etc.) that were dropped pre-extraction. They've been broken since the v1 strip; deleting now keeps the repo honest about what works. The 3 v2-using notebooks (`v2_slice.py`, `v2_visual_confidence.py`, `v2_power.py`) stay with a banner — triage to working tutorials lands in a separate notebooks-triage change.

### Resolved during this change
- D2 `bcf/lml.py` vs `bcf/marginals.py` → **`bcf/lml.py`** (matches symbol names like `_log_marginal_leaves`)
- D4 `runner.py` fate → **drop** (no consumers; PyMC-shaped parallel orchestration not applicable to JAX/GPU)
- D5 widened: drop `_v2` AND `_gpu` suffixes from public API (function names; result/config dataclasses retain `GPU`)
- D6 corrected export list: `Scorecard` doesn't exist — surface is `ScenarioScorecard` + `compute_scorecard`
- D8 trimmed: mechanical doc work in this change; 3 substantial rewrites deferred to `concept-doc-rewrites` follow-up
- D12 added: switch RunPod default to `calibration_sweep_v2.py` (variable-DGP)

### Out of scope
- `pytyche-docs-bootstrap` (NEW follow-up) — Sphinx framework setup, concept-doc curation (mechanical relocations + light cleanup), `docs/research/` and `docs/vision/` tier scaffolds. Run after structural rename lands so paths are stable.
- `concept-doc-rewrites` (later follow-up) — 3 substantial rewrites (`statistical-honesty.md`, `hurdle-bcf-research.md`, `bartz-bcf-gpu-plan.md`); runs after `pytyche-docs-bootstrap`.
- `simulation-framework` split — separate paired change (stoa-side + pytyche-side; see design D7)
- `experiment-reporting` partial migration — paired change (see design D7)
- `v2-hte` evaluation — review parked stoa change, decide migration scope (see design D7)
- `bcf-benchmark-suite` (publication-prep follow-up) — produces the runtime-comparison artifact for the README/docs. Stronger claim is against BOTH layers, side-by-side:
  1. Pytyche hurdle (joint, GPU) vs custom `stochtree.hurdle_bcf.HurdleBCFModel` (the user's CPU implementation of the same algorithmic shape)
  2. Pytyche binary (`fit_binary_bcf`) vs upstream stochtree's native binary BCF
  3. Pytyche continuous (`fit_continuous_bcf`) vs upstream stochtree's native continuous BCF
  The non-hurdle comparisons rule out "speedup is an artifact of hurdle composition" and demonstrate the GPU advantage propagates through the simpler BCF kernel too. This benchmark is README-tier positioning material alongside the SBC calibration graph and e2e sequential-scenario proof-of-function plots.
- Notebooks triage — separate small change (banner-only mitigation in this change; see Stage L)
- Algorithmic work: VALOR focal weighting, MCMC change/swap, CPU heteroscedastic parity, deterministic-ops investigation
- Porting v1 calibration sweep's `--sweep-hyperparams` mechanism into v2 — separate change
- Publishing to PyPI — that's the 0.1.0 release decision, separate

## Capabilities

### New / migrated specs
- `bcf-public-api` (migrated from `gpu-bcf-public-api` in stoa, paths updated for `pytyche.bcf.*`, names per D5 suffix-strip)
- `generator-core` (migrated from `v2-generator-core`, paths to `pytyche.generate.*`, `generate_v2` → `generate`)
- `power-loop` (migrated from `v2-power-loop`, scripts-as-orchestrators per D4 — canonical kernel is `scripts/run_bcf_diagnostics.py::generate_and_fit`)
- `test-performance` (migrated from `pytyche-test-performance`, paths to `tests/`)
- `calibration-dashboard` (paths updated to `pytyche.calibrate.*`)

### Modified capabilities
- (none algorithmically — structural restructure only)

## Impact

- **All consumer-side code** in pytyche updates from `pytyche.v2.*` to `pytyche.*` (or sub-package equivalents). Tests, dev scripts, all internal imports.
- **External consumers in stoa** are unaffected by this change — stoa's in-tree `pytyche/` is the frozen mirror; stoa adopts the new shape only when it migrates to consume the published package (separate change in stoa).
- **Documentation surface** — Sphinx framework added; concept docs curated; tutorials and how-to guides remain emergent (per the docs philosophy in `CLAUDE.md`).
- **Public API stable from this point** — 0.1.0 ships with the canonical shape this change establishes. Future API changes go through proper deprecation cycles.
- **Unblocks** — the OSS-readiness story (clean module surface), 0.1.0 PyPI release, and downstream changes that target the canonical paths (deterministic-sweeps, CPU heteroscedastic parity, SBC R(p) production wiring).
