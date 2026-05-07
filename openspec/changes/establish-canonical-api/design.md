## Context

Pytyche was extracted from stoa-stack via `git filter-repo --subdirectory-filter pytyche` followed by merge with the bootstrap commits. The extraction preserved the full development history of every shipped module — `git log --follow src/pytyche/v2/gpu_bcf.py` shows the gpu-bcf-decomposition stages and earlier development.

The repo currently sits at an interim state:
- Source code at `src/pytyche/v2/*` (26 modules; v1 + PyMC bridges already dropped)
- Tests at `tests/test_v2/*` (21 files including the 17-test four-layer contract suite)
- Dev scripts triaged from 45 → 30 (10 dropped, 2 broken-but-keepable archived to `scripts/archive/`)
- Concept docs ported from stoa with light cleanup (`thorium` references genericized)
- Toolchain inherited (`.claude/skills/opsx:*`, `.githooks/pre-push`, etc.)
- `runner.py` dropped (PyMC chain via `v2/analyze.py`); `test_runner.py` + `test_generate_scenarios.py` (which depended on runner) also dropped

The contract suite from gpu-bcf-decomposition is the **invariant gate** for this change: all behavioral guarantees (public symbol surface, pure-math fingerprints, end-to-end numerical fingerprints at 1e-3 tolerance, module invariants like JIT cache hit + RPV identity + probability bounds + variance positivity) must stay green at every commit.

## Goals

- Single canonical namespace at `pytyche.*` (drop `v2/`)
- Orchestrator sub-decomposed per the shape sketched in `gpu-bcf-decomposition` design D1 but deferred (preprocess split + hurdle subpackage)
- `_v2` suffixes dropped on public APIs (no v1 to disambiguate from)
- Public `__init__.py` exporting only verifiably-existing symbols
- 5 inherited specs migrated with paths updated
- Concept docs curated to current state per substantive review
- Sphinx docs framework set up
- All four contract test layers green throughout

## Non-Goals

- **No algorithmic changes.** Same MCMC, same priors, same generators, same calibration math. Behavior locked by the contract suite at every commit.
- **No simulation-framework split.** That's a coordinated stoa+pytyche change with its own decisions about which scenarios go where.
- **No notebook port.** Notebooks are mixed v1+v2 and need separate triage.
- **No PyPI release.** This change establishes the shape; releasing is a separate decision.
- **No new public API.** Set of exports is exactly what exists today, just at canonical paths.

## Decisions

### D1: Single namespace `pytyche.*`, no `v2/`

Drop the `v2/` subpackage entirely. Every consumer import becomes `from pytyche.X import Y` instead of `from pytyche.v2.X import Y`. There's no `pytyche.v1` (legacy stayed in stoa); the disambiguator was structural debt from when both coexisted.

**Mechanism:** structural — directory rename + import update. Filter-repo preserves history of the move via `--follow`.

**Alternatives considered:** keep `v2/` namespace for "stability" — rejected because it commits to a v3 someday, makes import paths ugly forever, and signals "we're still figuring this out" to library consumers.

### D2: `bcf/` subpackage with `hurdle/` substructure; preprocess extraction

Extracts the work deferred from gpu-bcf-decomposition (whose D1 explicitly noted "preprocess and hurdle decomposition stay in the orchestrator for this change; sub-decomposition is post-extraction").

```
src/pytyche/bcf/
├── kernels.py           # _fused_scatter_add, _hurdle_evaluate_dual_forest
├── lml.py               # sufficient stats, log-marginals, gamma prior
├── config.py            # GPUBCFConfig + result dataclasses + compute_num_trees_tau
├── preprocess.py        # NEW: _compute_basis, _preprocess_covariates
├── diagnostics.py       # BCF-specific: between-chunk, tau quantiles
├── continuous.py        # fit_continuous_bcf
├── binary.py            # fit_binary_bcf
├── cpu_gfr.py           # StochTree CPU GFR fallback
├── gfr.py               # GPU GFR warm-start
└── hurdle/
    ├── compose.py       # fit_hurdle_bcf + _compose_hurdle_cates + _compose_rpv_cate_jax
    ├── correction.py    # compute_channel_correction
    ├── model.py         # fit_joint_hurdle_bcf + _single_chain_step
    ├── orchestration.py # chunk machinery (_make_chunk_fn, _chunk_fn_cache, _run_chunk)
    ├── proposals.py     # _init_hurdle_forest, _hurdle_propose_grow/prune
    └── step.py          # _hurdle_step_forest
```

**Naming decision** for what's currently `gpu_bcf_lml.py`: stay `bcf/lml.py` (matches function names like `_log_marginal_leaves`) or rename to `bcf/marginals.py` (more readable). **Recommend `bcf/lml.py`** for continuity with the function names; module is internal anyway.

**Why hurdle subpackage matters:** the orchestrator at 1,738 lines was the largest single file in the gpu-bcf-decomposition output. Splitting it into 6 single-concern siblings under `bcf/hurdle/` makes each file ~200-400 lines and keeps the "this is the joint hurdle BCF" mental grouping intact.

**Why preprocess.py:** in stoa, `_compute_basis` and `_preprocess_covariates` lived in the orchestrator and continuous + binary modules used **lazy imports** to avoid the cycle. That dance disappears once preprocess is its own module siblings can import from cleanly.

### D3: Other module restructure

- `generate_core.py` + `generate_scenarios.py` + `generate.py` → `generate/{core,scenarios,api}.py` (subpackage; matches the `bcf/` pattern)
- `sequential_targeting.py` → `target/sequential.py`
- `comparison.py` → `compare/variants.py` (and drop `_v2` suffixes — see D5)
- `calibrate.py` → `calibrate/sbc.py`; `scorecard.py` → `calibrate/scorecard.py`
- `bcf_diagnostics.py` is mixed (BCF-specific between-chunk + general R-hat/ESS). Split: BCF-specific → `bcf/diagnostics.py`; general → `diagnostics/{convergence,coverage}.py`
- `contracts.py`, `metrics.py`, `validation.py`, `summarize.py` stay at `pytyche/` top level (they're cross-concern utilities)
- `hurdle_proto.py` — keep at `pytyche/hurdle_proto.py` for now as readable reference impl. **Open question for the fresh session:** whether to move to `research/` or drop entirely. Per pytyche-extraction.md it's listed as "research artifact, archive"; we kept it through the port. Decide here based on whether validate_hurdle_proto is being refactored or already dropped.
- `visual_confidence.py` → `pytyche/visual_confidence.py` (top-level utility)
- `run_monitor.py` → `pytyche/runner.py` if we revive runner concept, or drop

### D4: `runner.py` resolution — refactor to depend on bcf, OR drop

The dropped `v2/runner.py` imported `SamplingConfig` and `analyze_v2` from `v2/analyze.py` (PyMC). It also imported `OracleConfig + calibrate_v2` (kept) and `V2GeneratorConfig + generate_v2_core` (kept). Its job was orchestrating "generate → fit → calibrate → record" cycles for sweep-style work.

Three paths:
- **A. Refactor runner to consume `pytyche.bcf.gpu`** instead of `analyze` (PyMC). Replaces `analyze_v2` calls with direct `fit_joint_hurdle_bcf` invocations + result-shape adaptation. Preserves the runner concept as a library-level utility for sweep orchestration.
- **B. Drop runner entirely.** The dev scripts (`calibration_sweep_v2.py`, `run_dgp_sweep.py`) already orchestrate generate → fit → record without runner. The library doesn't owe an orchestration helper to consumers.
- **C. Resurrect runner as a generator-only utility.** Keep `OracleConfig` and the `CalibrationRecord` writer but drop the model-fitting orchestration. Useful for users who want to feed pytyche outputs into their own analysis.

**Recommend A** — refactoring is small (the runner shell is structural, only the `analyze_v2` call needs to become `fit_joint_hurdle_bcf` + result mapping) and preserves a useful library entry point. But this is a real decision the fresh session can revisit if the refactor turns out to be larger than expected.

**If A:** restore `runner.py` from filter-repo history (`git show <hash>:pytyche/src/pytyche/v2/runner.py`), then refactor.

### D5: Drop `_v2` suffixes from public API

In stoa's `comparison.py`, the public API was suffixed: `compare_variants_v2`, `monitoring_recommendation_v2`, `MonitoringThresholds`. The `_v2` was disambiguator from v1 (`compare_variants` in v1's `comparison.py`).

Drop the suffix. New names: `compare_variants`, `monitoring_recommendation`. `MonitoringThresholds` is unchanged (no v1 conflict).

**Backward compatibility:** none. This is a 0.1.0 library — no published consumers exist. Stoa's frozen mirror still uses `_v2` names; stoa migrates when it consumes the published package (separate change in stoa).

### D6: Public `__init__.py` exports — only what verifiably exists

Per the extraction doc's 5-tier sketch:

```python
# pytyche/__init__.py
from pytyche.bcf.continuous import fit_continuous_bcf
from pytyche.bcf.binary import fit_binary_bcf
from pytyche.bcf.hurdle.compose import fit_hurdle_bcf
from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf
from pytyche.bcf.config import GPUBCFConfig, ContinuousGPUBCFResult, BinaryGPUBCFResult, JointGPUBCFResult, compute_num_trees_tau
from pytyche.bcf.hurdle.correction import compute_channel_correction

from pytyche.compare.variants import compare_variants, monitoring_recommendation, MonitoringThresholds

from pytyche.generate.api import generate, build_catalog
from pytyche.generate.scenarios import TEMPLATES, PROFILES

from pytyche.calibrate.sbc import calibrate
from pytyche.calibrate.scorecard import Scorecard
# fit_sbc_correction stays as a script; not exported as library

from pytyche.target.sequential import run_sequential_targeting, TargetingSimConfig

from pytyche.contracts import ClaimLevel, ObservedExperimentData, AnalysisResult  # selected from contracts.py
```

`__version__` stays at `0.1.0.dev0` until the release decision.

**Verification step:** before committing the `__init__.py`, grep that every imported symbol exists. The extraction doc's 5-tier sketch was aspirational; some entries may not be real today.

### D7: Spec migration

5 specs port from stoa with path/name updates. Each becomes a delta spec under `openspec/changes/establish-canonical-api/specs/<capability>/spec.md` (ADDED Requirements at the new shape).

| Stoa name | Pytyche name | Adaptation |
|---|---|---|
| `gpu-bcf-public-api` | `bcf-public-api` | Module paths: `pytyche.v2.gpu_bcf` → `pytyche.bcf.*`; underscore-prefixed helpers move (`_compute_basis` → `pytyche.bcf.preprocess._compute_basis`, etc.); test path: `pytyche/tests/test_v2/test_gpu_bcf_contract.py` → `tests/test_bcf/test_contract.py` |
| `v2-generator-core` | `generator-core` | Drop `v2-` prefix; module paths to `pytyche.generate.*` |
| `v2-power-loop` | `power-loop` | Drop `v2-` prefix; paths updated |
| `pytyche-test-performance` | `test-performance` | Paths to `tests/` from `pytyche/tests/` |
| `calibration-dashboard` | `calibration-dashboard` | Paths to `pytyche/calibrate/` |

**Why delta specs in the change rather than verbatim port + immediate edit:** the change's delta IS the new contract. The stoa specs are reference material for writing the delta, not files to copy then modify in place. (Per discussion in the bootstrap session.)

### D8: Concept doc curation

Per substantive review (in stoa's bootstrap conversation), the 9 ported docs split:
- **2 ship as-is**: `bcf-calibration-at-scale.md`, `sequential-targeting.md`
- **2 move to `docs/research/`**: `sharedforest-research-agent.md` (raw agent output), `severity-calibration-research.md` (research-process artifact with corrected-after-the-fact framing)
- **1 reframe + relocate**: `synthetic-pre-optimization.md` → `docs/vision/` (it's aspirational; LLM session generator not built)
- **3 substantial rewrites in `docs/concepts/`**: `statistical-honesty.md` (BCF is current, not future), `hurdle-bcf-research.md` (drop publication strategy + obsolete StochTree path; integrate prototype validation findings), `bartz-bcf-gpu-plan.md` (rewrite as "why bartz + what we built")
- **1 medium cleanup**: `severity-calibration-decision-framework.md` (resolve open questions or archive them)

After curation, `docs/concepts/` ends up with maybe 4-5 high-quality docs. `docs/research/` and `docs/vision/` collect the historical/aspirational material with proper framing.

Light cleanup also drops the file:line-style code references (`gpu_bcf.py:2512-2520`) and stoa script references (`run_dgp_sweep.py:424`) that won't survive the path/name changes.

### D9: Sphinx docs framework

- `docs/conf.py` — Sphinx config with myst-parser (markdown support), sphinx-autodoc-typehints, furo theme
- `docs/index.rst` — top-level navigation: tutorials / how-to / reference / concepts
- `docs/reference/` — auto-generated from docstrings on the public surface
- Markdown files (existing concepts) consumed via myst-parser
- Build target: `sphinx-build docs docs/_build`
- CI: not yet — defer to GitLab Pages / RTD setup, separate change

### D10: Hetero validation script merge (small)

`scripts/blocked_validation.py` (misnamed — actually validates `freeze_gamma`, NOT the rejected blocked tree updates) + `scripts/hetero_comparison.py` → `scripts/hetero_validation.py`. Merge captures the homo-vs-hetero diagnostic at 250k scale; old name was a confusion-generator.

### D11: Keep all four sweep runners (revised from initial triage)

After content-driven triage, the 4 sweep runners answer different questions:
- `calibration_sweep.py` — fixed-template SBC sweep (R(p) on known DGP shapes)
- `calibration_sweep_v2.py` — variable-DGP SBC sweep (R(p) on unknown DGP shapes)
- `run_targeting_sweep.py` — Thompson on fixed templates
- `run_dgp_sweep.py` — Thompson on variable DGPs

Plus `run_bcf_sweep.py` — raw BCF capability probe with 50/50 assignment (different question).
Plus `run_hte_calibration.py` — single-shot scenario catalog comparison.

Keep all of them. Module path updates only — no code change beyond imports.

## Risks and Trade-offs

| Risk | Mitigation |
|---|---|
| Contract suite re-baseline on new module paths could mask drift | Re-capture happens once after structural moves are done; baselines committed atomically with the move |
| `__init__.py` exports refer to symbols that don't exist | Pre-commit grep verifies every exported name resolves before merging |
| Stage-by-stage moves invalidate intermediate test runs | Mirror the gpu-bcf-decomposition stage pattern — each stage is one commit, all four contract layers green between commits |
| Sphinx setup adds a dep + build step but isn't ready to publish | Defer publishing target; build locally to verify; CI integration is a separate change |
| Notebook triage left for later means notebooks/ has stale v1 code | Add a banner README in `notebooks/` flagging "needs triage; many use v1"; future change resolves |

## Verification

- All four contract test layers green at every commit
- `python -c "from pytyche import *"` imports cleanly without errors
- Every name in `__init__.py` is verifiably importable
- `openspec validate --all` passes for the 5 migrated specs
- `sphinx-build docs docs/_build` succeeds
- Fast tier (`./scripts/run-tests.sh fast`) runs in < 30s
- Standard tier (`./scripts/run-tests.sh standard`) passes
- GPU tier runs the contract suite at the new paths and matches baselines (1e-3 tolerance)
- `git log --follow src/pytyche/bcf/gpu_bcf.py` (or destination shape equivalent) preserves history of the moves
