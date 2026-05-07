## Why

Pytyche was just extracted from stoa-stack via filter-repo + merge, preserving the development history of every shipped module. The repo sits in an interim state: code lives at `pytyche.v2.*` (the namespace it had in stoa), the orchestrator (`gpu_bcf.py`, 1,738 lines) wasn't sub-decomposed during the prior gpu-bcf-decomposition refactor (it was deliberately deferred to "after extraction"), and several public symbols still carry `_v2` suffixes that were disambiguators relative to v1 (which doesn't ship to pytyche).

This change establishes the canonical public API of pytyche-as-published-library:

- **Single canonical namespace** — drop `pytyche.v2.*` to `pytyche.*`. v1 doesn't ship; v2 doesn't need to disambiguate from anything.
- **Sub-decompose the orchestrator** per the destination shape we documented in the gpu-bcf-decomposition design but deferred: pull `_compute_basis` / `_preprocess_covariates` into `bcf/preprocess.py` (kills the lazy-import dance), introduce a `bcf/hurdle/` subpackage with `compose / correction / model / orchestration / proposals / step` siblings.
- **Drop `_v2` suffixes** from `compare_variants_v2` → `compare_variants` and `monitoring_recommendation_v2` → `monitoring_recommendation`. Same reasoning — no v1 to disambiguate from.
- **Resolve `runner.py`** — currently dropped from the port because it imports the PyMC-bound `v2/analyze.py`. Decision needed: refactor to consume `pytyche.bcf` directly, or drop.
- **Define the public `__init__.py`** — five tiers from the extraction doc (FIT / COMPARE / GENERATE / CALIBRATE / TARGET), exporting only symbols that verifiably exist today. Aspirational APIs stay out until they're real.
- **Migrate the inherited specs** — 5 specs from stoa-side need module-path updates and (in two cases) name updates: `gpu-bcf-public-api`, `v2-generator-core` → `generator-core`, `v2-power-loop` → `power-loop`, `pytyche-test-performance`, `calibration-dashboard`. (`simulation-framework` requires a coordinated stoa-side split — out of scope here, separate paired change.)
- **Curate the inherited concept docs** — substantive review found 7 of 9 docs need adaptation: `statistical-honesty.md` describes BCF as "future direction" (now historical), `bartz-bcf-gpu-plan.md` reads as pre-implementation planning, `sharedforest-research-agent.md` is a raw research-process artifact (not explanation tier), etc.
- **Set up Sphinx docs framework** — `conf.py`, `index.rst`, `myst-parser` config, autodoc on the public surface.

This change is **largely structural with one algorithmic gate** — the four-layer contract suite (public surface, pure-math, end-to-end fingerprint, module invariants) must stay green at every commit, just like during the original `gpu-bcf-decomposition`. The 17-test contract suite from stoa is preserved in `tests/test_v2/test_gpu_bcf_contract.py`; baselines are locked in `tests/test_v2/baselines/`. Tests get migrated to the new module paths during the change, and the fingerprint baselines get re-captured once.

## What Changes

- **Namespace flatten**: every `pytyche.v2.X` → `pytyche.X` (or sub-package equivalent like `pytyche.bcf.X`). All internal imports updated. Tests updated to import from the new paths.
- **Orchestrator sub-decomposition** (the deferred work from gpu-bcf-decomposition):
  - `gpu_bcf_kernels.py` → `bcf/kernels.py`
  - `gpu_bcf_lml.py` → `bcf/lml.py` (or `bcf/marginals.py` — naming decision in design)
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
  - `generate_core.py` + `generate_scenarios.py` + `generate.py` → `generate/{core,scenarios,api}.py`
  - `sequential_targeting.py` → `target/sequential.py`
  - `comparison.py` (drop `_v2` suffixes) → `compare/variants.py`
  - `bcf_diagnostics.py` → split: `bcf/diagnostics.py` (BCF-specific: between-chunk, tau quantiles) + `diagnostics/{convergence,coverage}.py` (general: R-hat, ESS, calibration bins)
  - `calibrate.py` → `calibrate/sbc.py`; `scorecard.py` → `calibrate/scorecard.py`
  - `contracts.py`, `metrics.py`, `validation.py`, `summarize.py` stay near top-level
- **Public `__init__.py`** with the 5-tier export structure from the extraction doc, naming only what verifiably exists. Aspirational APIs (e.g. parts that need rebuilding) stay out.
- **Sphinx docs setup** at `docs/conf.py` + `docs/index.rst`. Autodoc on the public surface. `myst-parser` so we can write docs in markdown alongside the existing concept docs.
- **Spec migration** — 5 specs ported from stoa with paths updated, names updated where applicable. The contract suite (which is the spec for `bcf-public-api`) must stay green throughout.
- **Concept doc curation** per the substantive review — 7 docs need adaptation work; 2 ship as-is.
- **Hetero validation script merge** — `scripts/blocked_validation.py` + `scripts/hetero_comparison.py` → `scripts/hetero_validation.py` (small).

### Resolved during this change
- `runner.py` fate (refactor or drop) — decision in design D4
- The naming question: `bcf/lml.py` vs `bcf/marginals.py` — design D2

### Out of scope
- `simulation-framework` split — separate paired change (stoa-side + pytyche-side)
- Notebooks triage — separate small change
- Algorithmic work: VALOR focal weighting, MCMC change/swap, CPU heteroscedastic parity, deterministic-ops investigation
- Publishing to PyPI — that's the 0.1.0 release decision, separate

## Capabilities

### New / migrated specs
- `bcf-public-api` (migrated from `gpu-bcf-public-api` in stoa, with paths updated for the new module structure)
- `generator-core` (migrated from `v2-generator-core`)
- `power-loop` (migrated from `v2-power-loop`)
- `pytyche-test-performance` (migrated, paths updated)
- `calibration-dashboard` (migrated, paths updated)

### Modified capabilities
- (none algorithmically — structural restructure only)

## Impact

- **All consumer-side code** in pytyche updates from `pytyche.v2.*` to `pytyche.*` (or sub-package equivalents). Tests, dev scripts, all internal imports.
- **External consumers in stoa** are unaffected by this change — stoa's in-tree `pytyche/` is the frozen mirror; stoa adopts the new shape only when it migrates to consume the published package (separate change in stoa).
- **Documentation surface** — Sphinx framework added; concept docs curated; tutorials and how-to guides remain emergent (per the docs philosophy in `CLAUDE.md`).
- **Public API stable from this point** — 0.1.0 ships with the canonical shape this change establishes. Future API changes go through proper deprecation cycles.
- **Unblocks** — the OSS-readiness story (clean module surface), 0.1.0 PyPI release, and downstream changes that target the canonical paths (deterministic-sweeps, CPU heteroscedastic parity, SBC R(p) production wiring).
