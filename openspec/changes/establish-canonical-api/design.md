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

### D2: `bcf/` subpackage with `hurdle/` substructure; preprocess extraction — RESOLVED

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

**Naming for `gpu_bcf_lml.py`**: `bcf/lml.py` (resolved). Matches function names like `_log_marginal_leaves`; module is internal so the abbreviation matters less than symbol-name continuity.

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

### D4: `runner.py` resolution — DROP (resolved)

`v2/runner.py` was dropped during extraction because it imported the PyMC-bound `analyze_v2` (PyMC posterior sampler). Its job was orchestrating "generate → fit → calibrate → record" cycles, with two layers: per-run helpers (`run_single`, `run_scenario`, `run_suite`) and a `run_suite_parallel` ProcessPoolExecutor with PyTensor-compiledir + XLA-thread isolation per worker.

**Survey of consumers (verified at change-start):**

- `grep` across `scripts/`, `tests/`, `src/` for `run_suite`, `run_single`, `run_scenario`, `make_scenario_id` returns **zero hits**. The runner was orphaned content.
- The `run_suite_parallel` ProcessPoolExecutor design solves **PyMC-specific** problems (PyTensor compiledir lock contention across workers, XLA thread caps for cgroup pids_limit). **Pytyche has no PyMC**: BCF runs on JAX/GPU in a single process with chain parallelism via `vmap`/`scan`. The parallel orchestrator's premise doesn't transfer.
- The `run_single` shape (generate→fit→calibrate one seed) is reinvented in each sweep script (`run_dgp_sweep.run_one`, `run_bcf_diagnostics.generate_and_fit`, `calibration_sweep_v2.py` inline) because each sweep records a different metric set. There is no extraction screaming to be made.
- `make_scenario_id` (deterministic ID from metadata dict) is a pure utility nobody currently uses.

**Sweep landscape (also surveyed):** three distinct sweep families, each canonical for its own question — raw BCF capability probe (`run_bcf_sweep.py`), SBC calibration training (`calibration_sweep_v2.py` / `calibration_sweep.py`), targeting policy evaluation (`run_dgp_sweep.py` / `run_targeting_sweep.py`). No single "canonical sweep runner" exists — and the right shape isn't a generic library helper because each family records different metrics.

**Resolution: drop entirely.** No restoration from filter-repo history. The `power-loop` capability spec (D7) reflects "scripts orchestrate sweeps; library provides primitives" rather than "library provides a runner". `OracleConfig` stays at `pytyche.calibrate.sbc`, `CalibrationRecord` stays at `pytyche.contracts`. If 3+ sweep scripts later converge on a shared shape — or `make_scenario_id` becomes useful — extracting helpers is a future change, not this one. YAGNI / three-uses-before-abstraction.

### D5: Drop disambiguator suffixes from public API (`_v2` AND `_gpu`)

Pytyche's public surface inherited two flavors of disambiguator from stoa: `_v2` (vs. v1 PyMC modules that don't ship to pytyche) and `_gpu` (vs. internal CPU paths like `cpu_gfr.py` or `stochtree_bcf.py`). Neither disambiguates against another **public** symbol in pytyche, so both are noise on the public surface.

**Resolution: strip both suffixes from public API.**

| Old | New |
|---|---|
| `compare_variants_v2` | `compare_variants` |
| `monitoring_recommendation_v2` | `monitoring_recommendation` |
| `generate_v2` | `generate` |
| `calibrate_v2` | `calibrate` |
| `fit_continuous_bcf_gpu` | `fit_continuous_bcf` |
| `fit_binary_bcf_gpu` | `fit_binary_bcf` |
| `fit_hurdle_bcf_gpu` | `fit_hurdle_bcf` |
| `fit_joint_hurdle_bcf_gpu` | `fit_joint_hurdle_bcf` |
| `compute_channel_correction_gpu` | `compute_channel_correction` |

`GPUBCFConfig`, `ContinuousGPUBCFResult`, `BinaryGPUBCFResult`, `JointGPUBCFResult` keep `GPU` in their names — they're snapshot types tied to the GPU code path, and `Config`/`Result` without a qualifier would clash with future variants. `MonitoringThresholds` is unchanged (no conflict).

**Asymmetry note (for the docs):** the function names hide `GPU` while the result/config dataclass names retain it. Sphinx autodoc on `pytyche.bcf.config.GPUBCFConfig` will surface `GPU` prominently while the function entry points won't. This isn't inconsistency — it's principled (functions are dispatchable surfaces; dataclasses are concrete snapshots) — but it should be called out in the public API docs index so it doesn't read as an oversight.

**Backend-selection note:** the CPU path (StochTree-backed) is substantially faster than GPU for very small `n` but scales poorly at large `n`. If a public CPU/GPU dispatch ever lands, it belongs at the backend layer (e.g. a `backend=` keyword on the `fit_*` calls or a `pytyche.set_backend(...)` runtime selector), **not** at the function-name level. Function-name-level dispatch would force a stable two-API surface forever; backend selection is a private implementation detail that can evolve.

**Backward compatibility:** none. This is a 0.1.0 library — no published consumers exist. Stoa's frozen mirror still uses `_v2` names; stoa migrates when it consumes the published package (separate change in stoa).

### D6: Public `__init__.py` exports — verified shape

Verified against current source (`grep -E "^(def |class )"` over each candidate module). The export list below names symbols that exist after the renames in D5 land. `Scorecard` was on the original sketch but does not exist — actual surface is `ScenarioScorecard` (frozen dataclass) and `compute_scorecard` (function returning a list of them).

```python
# pytyche/__init__.py
__version__ = "0.1.0.dev0"

# FIT — BCF entry points (suffix-stripped per D5)
from pytyche.bcf.continuous import fit_continuous_bcf
from pytyche.bcf.binary import fit_binary_bcf
from pytyche.bcf.hurdle.compose import fit_hurdle_bcf
from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf
from pytyche.bcf.config import (
    GPUBCFConfig,
    ContinuousGPUBCFResult,
    BinaryGPUBCFResult,
    JointGPUBCFResult,
    compute_num_trees_tau,
)
from pytyche.bcf.hurdle.correction import compute_channel_correction

# COMPARE — variant comparison & monitoring (suffix-stripped per D5)
from pytyche.compare.variants import (
    compare_variants,
    monitoring_recommendation,
    MonitoringThresholds,
)

# GENERATE — DGP generators (suffix-stripped per D5)
from pytyche.generate.api import generate
from pytyche.generate.scenarios import TEMPLATES, PROFILES, build_catalog

# CALIBRATE — SBC + scorecard (suffix-stripped per D5)
from pytyche.calibrate.sbc import calibrate, OracleConfig
from pytyche.calibrate.scorecard import ScenarioScorecard, compute_scorecard
# fit_sbc_correction stays as a script; not exported as library

# TARGET — sequential allocation
from pytyche.target.sequential import run_sequential_targeting, TargetingSimConfig

# CONTRACTS — typed inputs/outputs (curated subset of contracts.py)
from pytyche.contracts import (
    ClaimLevel,
    Decision,
    ObservedExperimentData,
    AnalysisResult,
    CalibrationRecord,
    CalibrationTruth,
    CalibrationBundle,
    ComparisonResult,
    MonitoringRecommendation,
)

__all__ = [
    "__version__",
    # FIT
    "fit_continuous_bcf", "fit_binary_bcf", "fit_hurdle_bcf", "fit_joint_hurdle_bcf",
    "GPUBCFConfig", "ContinuousGPUBCFResult", "BinaryGPUBCFResult", "JointGPUBCFResult",
    "compute_num_trees_tau", "compute_channel_correction",
    # COMPARE
    "compare_variants", "monitoring_recommendation", "MonitoringThresholds",
    # GENERATE
    "generate", "TEMPLATES", "PROFILES", "build_catalog",
    # CALIBRATE
    "calibrate", "OracleConfig", "ScenarioScorecard", "compute_scorecard",
    # TARGET
    "run_sequential_targeting", "TargetingSimConfig",
    # CONTRACTS
    "ClaimLevel", "Decision", "ObservedExperimentData", "AnalysisResult",
    "CalibrationRecord", "CalibrationTruth", "CalibrationBundle",
    "ComparisonResult", "MonitoringRecommendation",
]
```

**Notes:**
- `OracleConfig` exported because users running `calibrate(...)` need to construct one. Same for `CalibrationRecord` / `CalibrationBundle` (input/output types).
- `MetricFamily`, `EqRule`, `InRule`, `ComparisonRule`, `BetweenRule`, etc. stay un-exported — they're internal contract types not on the user's path.
- `DecisionSummary` and `CellRegretStats` (the nested types accessed via `ScenarioScorecard.decision_summary` and `DecisionSummary.cell_regret`) are NOT re-exported at top level — they're submodule-only. Consumers needing the types for type checking import from `pytyche.calibrate.scorecard`. Keeps the top-level surface focused on entry points; nested-shape types stay close to their producer.
- `build_catalog`, `TEMPLATES`, `PROFILES` re-exported from `generate.scenarios` for convenience; `pytyche.generate.api.generate` is the single-call entry point.
- `__version__` stays at `0.1.0.dev0` until the release decision.
- `__all__` is declared explicitly so `from pytyche import *` is well-defined and Sphinx autodoc has an unambiguous import surface (consumed by `pytyche-docs-bootstrap`).

**Verification step:** before committing the `__init__.py`, a Layer 0 contract test asserts every imported symbol resolves. Re-export drift is caught on every test run, not just at change-time.

### D7: Spec migration — full audit (this change + follow-ups)

The full pytyche/stoa spec migration question is broader than this change. Verdicts captured here so the boundary is durable, even though only the wholesale-port subset lands in this change.

**The split principle:** pytyche owns **methodology contracts** (BCF behavior, generator output, sequential targeting policy, calibration math). Stoa owns **integration contracts** (event vocabulary, metric registry, dbt pipeline shape, segment cache, assignment engine). The boundary is data shapes that cross — pytyche produces them, stoa consumes them — which become partial-migration candidates.

**Wholesale ports (5) — IN this change**

| Stoa name | Pytyche name | Adaptation |
|---|---|---|
| `gpu-bcf-public-api` | `bcf-public-api` | Module paths: `pytyche.v2.gpu_bcf` → `pytyche.bcf.*`; underscore-prefixed helpers move (`_compute_basis` → `pytyche.bcf.preprocess._compute_basis`, etc.); test path: `pytyche/tests/test_v2/test_gpu_bcf_contract.py` → `tests/test_bcf/test_contract.py`; suffix-stripped names per D5 |
| `v2-generator-core` | `generator-core` | Drop `v2-` prefix; module paths to `pytyche.generate.*`; `generate_v2` → `generate` per D5 |
| `v2-power-loop` | `power-loop` | Drop `v2-` prefix; reflects "scripts orchestrate sweeps" rather than "library runner" per D4; canonical kernel is `scripts/run_bcf_diagnostics.py::generate_and_fit` |
| `pytyche-test-performance` | `test-performance` | Paths to `tests/` from `pytyche/tests/`; tier definitions match `scripts/run-tests.sh` |
| `calibration-dashboard` | `calibration-dashboard` | Paths to `pytyche/calibrate/` |

**Partial migrations — separate paired changes (out of scope here)**

| Stoa spec | Status | Pytyche-side scope | Stoa-side scope |
|---|---|---|---|
| `simulation-framework` | Coordinated split | Statistical-core scenarios (binary with segments, revenue with lognormal AOV, reproducibility-via-seed, CausalML integration, revenue HTE via dual effect functions, semantic-label invariants) | "Umami-shaped event rows that flow through the full dbt pipeline" — the integration adapter contract |
| `experiment-reporting` | Partial | `ExperimentReport` dataclass contract (numpy arrays, `ComparisonResult`, `SegmentComparison`, `DecompositionSamples`, `cate_distribution`, monitoring metadata), `export_report()` JSON serialization, data-shape invariants — what pytyche **produces** | Plotly visualizations, marimo notebook integration patterns specific to stoa flows |
| `v2-hte` (parked) | Partial likely | `BcfEstimator` wrapper concept, HTE-discovery contract | Integration glue (analyze → persist) |

**Stays in stoa entirely (NOT migrating)**
- `tyche-analysis` — v1 PyMC contract; deprecates when stoa drops in-tree pytyche
- `outcome-metrics` — metric taxonomy tied to stoa's source-event vocabulary; pytyche consumes per-visitor outcome vectors and is event-agnostic
- `session-identity`, `experiment-assignment`, `customer-segmentation`, `analytics-pipeline`, `event-taxonomy` — stoa integration concerns
- All commerce specs (`storefront`, `medusa-application`, `course-domain`, etc.) — irrelevant to pytyche

**Why delta specs in the change rather than verbatim port + immediate edit:** the change's delta IS the new contract. The stoa specs are reference material for writing the delta, not files to copy then modify in place. (Per discussion in the bootstrap session.)

**Follow-up changes that the partial-migration items become:**
- `simulation-framework-split` — paired stoa+pytyche
- `migrate-experiment-reporting` — partial port, paired with stoa-side
- `evaluate-v2-hte-migration` — review the parked v2-hte change, decide migration scope

### D8: Concept doc curation — fully deferred to `pytyche-docs-bootstrap` (revised)

Originally scoped as mechanical-only in this change. Per the proposal-stage code review, even the mechanical concept-doc work (relocations to `docs/research/`, `docs/vision/`, light/medium cleanup) is independent of the structural rename and adds scope-creep risk. **Revised resolution: defer ALL concept-doc work to a sibling change.**

**Two follow-up changes:**

1. **`pytyche-docs-bootstrap`** — covers Sphinx framework setup (was D9 here) AND the mechanical concept-doc curation:
   - Sphinx + myst-parser + autodoc + furo theme; `docs/conf.py`, `docs/index.rst`, `docs/reference/`
   - `docs/research/` + `docs/vision/` tier creation with READMEs
   - Mechanical relocations (5 docs): the 2 ship-as-is light cleanups, 2 moves to `docs/research/`, 1 move to `docs/vision/`, 1 medium cleanup
2. **`concept-doc-rewrites`** (after docs-bootstrap lands) — the 3 substantial rewrites: `statistical-honesty.md`, `hurdle-bcf-research.md`, `bartz-bcf-gpu-plan.md`

**Why defer all docs work:** establish-canonical-api is structural rename + spec migration + research/diagnostics relocation + RunPod default switch. Adding doc-framework setup + content curation pushes the 18-stage scope past the point where the change reads as a single coherent unit of work. The structural moves don't depend on docs being curated; doc curation does benefit from the structural moves being stable. Splitting lets each change ship faster and review more cleanly.

**What this change does NOT do for docs:**
- No Sphinx setup
- No `docs/research/` or `docs/vision/` directories
- No relocations of stoa-ported concept docs (they stay where they were ported, at `docs/concepts/*.md`)
- No light cleanup of file:line refs in concept docs (those refs become dead links after the rename, but the docs are reference material for humans, not consumer-facing API surface — the link rot is acceptable until docs-bootstrap)

**What this change still does:**
- Layer 0 contract test invariants ARE the operational spec for the BCF surface (per design)
- Public docstrings on every exported `__init__.py` symbol are required (per CLAUDE.md), readable in REPL via `help(pytyche.fit_joint_hurdle_bcf)`. Sphinx renders them in docs-bootstrap; correctness is enforced now.

### D9: Sphinx docs framework — deferred to `pytyche-docs-bootstrap` (revised)

Originally scoped to land in this change. Per the proposal-stage code review and D8 revision, deferred to the sibling `pytyche-docs-bootstrap` change. The Sphinx config, `docs/index.rst`, autodoc on the public surface, and the `docs/_build` target all live there.

**What this change preserves for the docs follow-up:** every exported symbol in `pytyche.__init__.py` MUST have a public docstring (required by CLAUDE.md and reflected in stage K's tasks). Sphinx in `pytyche-docs-bootstrap` consumes those docstrings via autodoc; the public-surface contract is locked here, the rendering target lives there.

**Sphinx dep is added in `pytyche-docs-bootstrap`, not here.** This change does not touch `pyproject.toml` for docs extras.

### D10: Hetero validation script merge (small)

`scripts/blocked_validation.py` (misnamed — actually validates `freeze_gamma`, NOT the rejected blocked tree updates) + `scripts/hetero_comparison.py` → `scripts/hetero_validation.py`. Merge captures the homo-vs-hetero diagnostic at 250k scale; old name was a confusion-generator.

### D11: Keep all four sweep runners (revised from initial triage)

After content-driven triage, the 4 sweep runners answer different questions:
- `calibration_sweep.py` — fixed-template SBC sweep (R(p) on known DGP shapes; supports `--sweep-hyperparams` for joint DGP × prior sensitivity)
- `calibration_sweep_v2.py` — variable-DGP SBC sweep (R(p) on unknown DGP shapes; adds segment-level diagnostics)
- `run_targeting_sweep.py` — Thompson on fixed templates
- `run_dgp_sweep.py` — Thompson on variable DGPs

Plus `run_bcf_sweep.py` — raw BCF capability probe with 50/50 assignment (different question).
Plus `run_hte_calibration.py` — single-shot scenario catalog comparison.

Plus `run_bcf_diagnostics.py::generate_and_fit()` — the canonical GPU BCF inference kernel for sweep-style work; reused as a sibling import by `run_bcf_sweep.py` and `calibration_sweep.py`. (`diag_save_fit.py` was a single-author pickling utility for the CPU stochtree baseline — orphaned, deleted in this change per Stage L.)

Plus `runpod_sweep.py` — cloud orchestration wrapper that launches `calibration_sweep[_v2].py` across RunPod GPU pods (S3-compatible volume for collect/aggregate; auto-stop on completion).

Keep all of them. Module path updates only — no code change beyond imports.

### D12: Switch RunPod default sweep script to v2 (variable-DGP)

`runpod_sweep.py` currently defaults `--sweep-script` to `calibration_sweep.py` (fixed-template). For 0.1.0, switch the default to `calibration_sweep_v2.py` (variable-DGP).

**Why:** the production purpose of these sweeps is training the SBC R(p) artifact that `fit_sbc_correction.py` produces and `pytyche.target.sequential` consumes at deployment time via `TargetingSimConfig.sbc_correction_path`. Fixed-template R(p) overfits to the known DGP shapes used during sweep — it's optimistic about deployment-time DGP novelty. Variable-DGP topology sampling (cluster count, positive fraction, effect contrast, signal complexity, cluster weights) is the methodologically correct sampling for SBC theory. Plus v2 adds segment-level diagnostics on top of individual-level — relevant for Thompson allocation gates.

**What v1 still uniquely covers (kept as a specialist):**
- `--sweep-hyperparams` joint DGP × BCF prior sweep (`alpha_tau`, `beta_tau`, `num_trees_*`, `focal_severity` per config) for prior-sensitivity research
- LHS sampling (rarely used; "backward compat" per the v1 docstring)
- VRAM model + GPU detection (`estimate_vram_gb`, `detect_gpu_vram_gb`)
- Variable `num_chains` per config across the manifest
- Manifest sort by `(n_visitors, num_chains)` for JIT cache reuse on heterogeneous sweeps

**Mechanism:** change two values in `scripts/runpod_sweep.py`:
- `--sweep-script` argparse default: `"calibration_sweep.py"` → `"calibration_sweep_v2.py"`
- The `SWEEP_SCRIPT` env var conditional in `cmd_launch` (`!= "calibration_sweep.py"`) flips its sense to gate on the new default

`cmd_collect` already has both code paths (line 597 for v2, line 656 for v1 aggregate-only invocations) — no code change needed there beyond verifying the dispatch picks the right one based on stored `pods.json` metadata or the explicit run-dir.

**Operator-facing change:** docstring updated to reflect new default. The `--sweep-script calibration_sweep.py` flag still works for prior-sensitivity studies; explicit fallback documented.

**Out of scope here (follow-up considerations):**
- Renaming `calibration_sweep_v2.py` → `calibration_sweep.py` (would need to rename current `calibration_sweep.py` → `calibration_sweep_fixed.py` or similar). Not done because: (a) it's a meaningful operator-facing rename that breaks existing `--sweep-args` muscle memory, (b) the `_v2` here is a script-level disambiguator between two living scripts with different purposes — different rationale than D5's library-API suffix drop. Reconsider when v2 absorbs v1's `--sweep-hyperparams` capability and v1 has no unique role.
- Porting v1's `--sweep-hyperparams` mechanism into v2 — separate change. Real work, not 0.1.0 scope.

### D13: Module residuals — research namespace, monitoring relocation, proto-estimator excision

Three modules that survived the PyMC-strip extraction don't have an obvious home in the canonical structure: `hurdle_proto.py`, `stochtree_bcf.py`, and `run_monitor.py`. Each gets a specific resolution here so they don't linger as "decide later".

**`pytyche.research/` — new namespace**

Create a top-level `src/pytyche/research/` package for **alternative implementations kept for comparison/diagnostic value, not part of the public API surface**. Distinct from `pytyche.bcf.cpu_gfr` (which IS production — the GFR warm-start fallback inside the GPU flow). The research namespace signals to consumers: "this exists for comparison/profiling/historical reference; don't depend on it from production code paths".

| Module | Resolution | Rationale |
|---|---|---|
| `hurdle_proto.py` | Move to `pytyche.research.hurdle_proto`; **excise the `estimator == "proto"` path from `pytyche.target.sequential`** (drop the `_fit_bcf_proto` function and its dispatch branch in `_fit_bcf`) | The Python-only shared-tree reference (Linero et al. 2020) was 20-50x slower than the GPU path. The proto-estimator code path in sequential targeting is a historical artifact — not a live production flow. With the path removed from `target.sequential`, the module's only remaining consumers are 3 diagnostic scripts (`run_bcf_diagnostics.py`, `diag_hurdle_prior_sweep.py`, `run_hte_calibration.py`) which is exactly the research-namespace use case. Test (`tests/test_v2/test_hurdle_proto.py`) moves to `tests/test_research/test_hurdle_proto.py`. |
| `stochtree_bcf.py` | Move to `pytyche.research.stochtree_bcf` | Independent hurdle decomposition via StochTree's XBART/MCMC. 2 script consumers (`scripts/test_stochtree_bcf.py`, `scripts/run_hte_calibration.py`). Useful as a CPU performance baseline (the previously-fastest BCF implementation; pytyche's GPU path measures 60-100x faster at large n against it). No library-level dependency. Pure research/comparison value. |
| `run_monitor.py` | Move to `pytyche.diagnostics.run_monitor` | NOT a runner — it's resource-monitoring primitives (`RunLog` JSONL event accumulator, `HWMonitor` nvidia-smi + `/proc/stat` sampler, `ResourceSummary` aggregator). Design D3 mislabeled it as part of the runner concept; the survey clarifies it's general operational tooling. One consumer (`scripts/calibration_sweep.py`); kept for the production sweep instrumentation path. The `pytyche.diagnostics.*` namespace already houses general-purpose convergence/coverage utilities — `run_monitor` is the operational sibling. |

**Why not `pytyche.experimental/` instead of `research/`:** "experimental" implies "in development for production" — it's a graduation path. "Research" is honest about purpose: comparison, profiling, historical reference. Some of these may stay there indefinitely; some may be dropped if their consumers go away.

**Why removing the proto-estimator path is a net positive:**
- One fewer code path in `pytyche.target.sequential` (per CLAUDE.md "One correct path. No fallback chains")
- `pytyche.research.hurdle_proto` keeps its diagnostic value without polluting the production targeting surface
- Failure modes during the removal: any sweep config that was passing `estimator="proto"` will get an explicit error instead of silent dispatch — visibility per CLAUDE.md "Errors must be visible"
- Verified zero current usages of `estimator="proto"` in the live sweep scripts (search: `grep -rn "estimator.*proto" scripts/` returns only the proto-named diagnostic scripts, which use `pytyche.v2.hurdle_proto` directly, not via `target.sequential`)

**Updates required in CLAUDE.md** (small follow-up patch in this change):
- Add `research/` to the project-structure block with one-line description
- Add `diagnostics/run_monitor.py` to the canonical structure (currently CLAUDE.md only mentions `diagnostics/{convergence,coverage}.py`)

## Risks and Trade-offs

| Risk | Mitigation |
|---|---|
| Contract suite re-baseline on new module paths could mask drift | Re-capture happens once after structural moves are done; baselines committed atomically with the move |
| `__init__.py` exports refer to symbols that don't exist | Pre-commit grep verifies every exported name resolves before merging |
| Stage-by-stage moves invalidate intermediate test runs | Mirror the gpu-bcf-decomposition stage pattern — each stage is one commit, all four contract layers green between commits |
| Notebook triage left for later means notebooks/ has stale v1 code | Banner `notebooks/README.md` flags "many use v1; triage in a separate change". 3 v2-using files: `v2_slice.py`, `v2_visual_confidence.py`, `v2_power.py`. |
| Public docstrings get written but no Sphinx renders them yet | docstrings still readable via `help(...)`; `pytyche-docs-bootstrap` follow-up adds the rendering. CLAUDE.md "first-class output" honored on same release timeline. |

## Verification

- All four contract test layers green at every commit
- `python -c "from pytyche import *"` imports cleanly without errors
- Every name in `__init__.py` is verifiably importable
- `openspec validate --all` passes for the 5 migrated specs
- Fast tier (`./scripts/run-tests.sh fast`) runs in < 30s
- Standard tier (`./scripts/run-tests.sh standard`) passes
- GPU tier runs the contract suite at the new paths and matches baselines (1e-3 tolerance)
- `git log --follow src/pytyche/bcf/gpu_bcf.py` (or destination shape equivalent) preserves history of the moves
- `pytyche-docs-bootstrap` follow-up change is scaffolded with a stub proposal (so the deferred docs work doesn't get lost in the OS-level kanban)
