## Why

Pytyche's single-shot analysis surface (`pt.analyze(observed) → AnalysisResult`) is public and documented. The sequential adaptive-enrichment loop is not. `src/pytyche/target/sequential.py` exists as a research script for validating that the assign → observe → fit → segment → reallocate methodology works against simulated ground truth — designed for the maintainer's own validation work, not as a public API.

Growth teams running real adaptive experimentation need a documented public surface that iterates round by round, handles cell-level controls retention (Control + Explore + Optimized cells), exposes per-round inspection and intervention points, and surfaces graduation signals for shipping decisions. The same surface needs to work in sim mode (DGP-driven, with truth comparison) and in real-data mode (operator-platform-driven, no truth), distinguished only by what the generator callable returns.

The forcing function is the canonical tutorial — "Running your first adaptive, sequential experiment," already drafted at `docs/tutorials/first-adaptive-experiment.md`. If the tutorial's code cells execute end-to-end against the new surface and produce honest outputs, the API is done. The tutorial is the acceptance criterion; the spec scenarios derive from "make those cells work."

## What Changes

**New public entry point.**

- **NEW** `pt.sequential_experiment(...)` — top-level function constructing a stateful, iterable sequential experiment from a generator, schedule, treatments universe, cell-minimum guarantees, calibration source, and graduation rule
- **NEW** `pt.GeometricSchedule(initial, growth, n_rounds)`, `pt.FixedSchedule(per_round, n_rounds)`, `pt.ExplicitSchedule([sizes])` schedule constructors
- **NEW** `pt.Calibration.from_sweep(name_or_path)` and `pt.Calibration.skip()` calibration entry-class
- **NEW** `pt.check_setup()` returning `SetupReport` — runtime-environment introspection (pytyche version, JAX devices, CUDA availability, bartz version, calibration registry state, recommended install command when GPU is absent). Tutorial cell 1 uses it.

**New types.**

- **NEW** `SequentialExperiment` — the iterable stateful object returned by `pt.sequential_experiment(...)`. Supports `__next__` / `__iter__` for sim-mode iteration and `observe(observed_data, ...)` for explicit advance in real-data mode. Carries history, cumulative posterior, and the recommendation engine state.
- **NEW** `Experiment` — per-round snapshot composing `ObservedExperimentData` (existing) + `AnalysisResult` (existing) + cells shipped + per-cell observations + recommendation for the next round + truth comparison (sim-only)
- **NEW** `Cell(id, policy, weight)` — assignment cohort within a single round
- **NEW** `Policy` protocol + `BaselinePolicy()`, `UniformPolicy(over=[...])`, `TreePolicy(tree, allocation_map)` shipped variants
- **NEW** `Schedule` protocol + shipped variants above
- **NEW** `Generator` callable type alias for sim and real-data data sources
- **NEW** `NextRoundPlan` — recommended cells, active treatments, dropped treatments, graduation candidates, prose summary
- **NEW** `GraduationRule` protocol + `ExpectedLossRule` default (compound 5-threshold rule from existing `monitoring_recommendation` + sustained-rounds modifier)
- **NEW** `GraduationCandidate` — (treatment, segment) pair sustained over N rounds
- **NEW** `CellObservation` — per-cell observed performance with cross-cell lift comparisons
- **NEW** `TruthComparison` — sim-only per-round truth-vs-estimate metrics (cate_rmse, policy_accuracy, oracle_gap_rpv, rpv_policy/uniform/oracle)
- **NEW** `min_control_weight` and `min_explore_weight` parameters on `pt.sequential_experiment(...)` as the operator-facing controls-retention floors (replacing the legacy `epsilon` exposure — see design.md for the cell-level vs Thompson-floor reconciliation)

**Install + runtime introspection.**

- **NEW** `pyproject.toml` reshape: base dependencies include `jax` (CPU wheel) + `bartz` + `numpyro` so `pip install pytyche` / `uv add pytyche` produces a fully functional CPU library. The `[gpu]` extra upgrades JAX to `jax[cuda12]` for production-scale runs.
- **NEW** Auto-warn-once on first call to any public fit entry when `jax.devices()` shows no CUDA device. `UserWarning`, `stacklevel=2`. Suppressible via `PYTYCHE_SUPPRESS_GPU_WARNING=1` or `warnings.filterwarnings`. No size-gate heuristic.
- **UPDATED** install copy in Getting Started + README leads with `uv add 'pytyche[gpu]'` as the canonical command; `pip` is documented as the alternative.

**Calibration registry seed.**

- **NEW** `pytyche/_data/calibration/clustered_realistic_v1.json` — shipped reference artifact for the canonical demo DGP, packaged with the wheel. The registry is a registry of one in v0.2; more artifacts can be added in later releases.

**Documentation surface.**

- **NEW** `docs/tutorials/first-adaptive-experiment.md` (canonical tutorial; already drafted)
- **NEW** `docs/concepts/glossary.md` (already drafted with all new terms)
- **NEW** Reference pages under `docs/reference/` for the new types (autodoc-driven)
- Reserved-slot stubs for `docs/tutorials/injecting-your-own-treatment-hypotheses.md` (operator-hypothesis tutorial) and `docs/how-to/advanced-experimental-design.md` (statistical/budget tuning guide) — these are referenced from the canonical tutorial but populated by follow-up changes

**Deprecation.**

- **MIGRATED** `src/pytyche/target/sequential.py` becomes internal scaffolding consumed by the new `pytyche.experiment.*` module. Public uses of `run_sequential_targeting`, `TargetingSimConfig`, and friends become deprecated with a one-version warning; the validation tool's behaviors are subsumed into the public API plus a thin SBC sweep wrapper.

**Dependencies.**

This change depends on:

- `bartz-interface-migration` (separate change, planned). Pytyche's BCF code currently consumes the older bartz function-by-function interface (`bartz.mcmcstep._step.step_trees`, `bartz.mcmcstep.init`, `bartz.grove.evaluate_forest`, etc.). The migration switches pytyche to the `OutcomeType` / `PredictKind` enum interface that `vendor/bartz` already exposes at `feat/hurdle-bcf-nonlocal-mh-moves`. No behavior change at binary-arm; prerequisite for multi-arm.
- `multi-arm-joint-hurdle-bcf` (separate change, implemented). The joint multivariate hurdle BCF estimator the recommendation engine fits each round. Option 3 (joint multivariate with K-vector leaves, shared prognostic μ); no scope hedge. The work landed entirely pytyche-side with `jnp.linalg` — no bartz step/State primitive is reached (an earlier draft of this paragraph claimed bartz mixed-primitive consumption; the multi-arm change's design corrected that): the tau forest's **Stage 1b** leaf draws generalize to multivariate Normal-Normal conjugates, **Stage 2 stays the scalar Gamma severity-precision draw at every K**, `_compute_basis(Z)` extends from `(n,)` to `(n, K-1)`, and `compute_channel_correction` was **removed** (failed prototype), not extended. The bcf-public-api spec delta carries the K-arm result shape (`p_samples`/`sev_samples (n, S_total, K)`, `rpv_cate_samples (n, S_total, K-1)`, scalar `tau0_samples`).

Both dependencies land before this change finishes. The proposal here documents the interface contract from this change's side; the implementing changes deliver against it.

## Capabilities

### New Capabilities

- `sequential-experiment-loop`: the stateful iterating `SequentialExperiment` object, its iteration protocol, the per-round `Experiment` snapshot, history, the `Generator` data-source contract, the `Schedule` protocol and variants, the `pt.sequential_experiment(...)` entry point, and the `pt.check_setup()` /  `SetupReport` runtime helpers.

- `experiment-cells`: the `Cell` type, the `Policy` protocol with `BaselinePolicy` / `UniformPolicy` / `TreePolicy` shipped variants, the cell-as-blend assignment-cohort model, segment-level Thompson allocation with internal ε-clip safety net, and the cell-minimum controls-retention floors (`min_control_weight`, `min_explore_weight`).

- `experiment-recommendation`: the `NextRoundPlan` carrying recommended cells + active treatments + dropped treatments + graduation candidates + prose summary, the `GraduationRule` protocol with `ExpectedLossRule` default, the `GraduationCandidate` type, the `CellObservation` cross-cell scoreboard, the `TruthComparison` sim-only fields, and the cross-round capability methods (`has_credible_segments`, `has_graduation_candidate`, `dropped_treatments`, etc.) on the `SequentialExperiment` object.

### Modified Capabilities

- `bcf-public-api`: the existing locked spec for `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf` (post-`pytyche-l2-power-user-api` archive, the prior `fit_joint_hurdle_bcf` is folded into `fit_hurdle_bcf(pooling="joint")`). The interface stays as-is at the function level for this change. The `multi-arm-joint-hurdle-bcf` change modifies it for K-arm support; the `pytyche-l2-power-user-api` change unifies the hurdle entry point and renames the result types. This change consumes the post-rename interface but does not itself add requirements to `bcf-public-api`. Listing here for traceability; the actual deltas live in the upstream changes.

## Documentation Impact

- docs/tutorials/first-adaptive-experiment.md: create — the canonical end-to-end tutorial; serves as the acceptance criterion for the API. Currently at `drafting` review state; bumps to `reviewed` then `polished` as the change matures.
- docs/concepts/glossary.md: update — entries for the new terms (sequential experiment, experiment, round, schedule, generator, cell, policy, Thompson allocation, ε-clip, min_control_weight, min_explore_weight, segment, stability score, CATE, joint posterior, BCF, joint hurdle BCF, hurdle outcomes, calibration, calibration truth, truth comparison, decision, monitoring recommendation, graduation candidate, next round plan, setup report) are already drafted; `last-human-review` bump as the spec matures.
- docs/concepts/sequential-targeting.md: update — existing concept doc describes the research-script approach; needs updating to reflect the public API as the canonical surface.
- docs/concepts/overview.md: update — high-level pytyche framing references the experimentation surface; current copy will need adjustment as the L1 API takes shape.
- docs/tutorials/index.md: update — link to the new tutorial.
- docs/tutorials/injecting-your-own-treatment-hypotheses.md: create — operator-hypothesis injection follow-up tutorial. Stub during this change; populated by a follow-up.
- docs/how-to/advanced-experimental-design.md: create — statistical and budget controls tuning guide. Stub during this change; populated by a follow-up.
- docs/reference/sequential_experiment.md and friends: create — autodoc-generated reference pages for the new types.
- docs/getting-started/install.md (or equivalent): update — lead with `uv add 'pytyche[gpu]'`; describe the auto-warn-once-on-no-CUDA behavior and the suppression env var; document the CPU-fallback path.
- README.md: update — install command in the quick-start aligns with the docs.

## Impact

**Code.**

- New module `src/pytyche/experiment/` containing `sequential.py` (SequentialExperiment, sequential_experiment), `cells.py` (Cell, Policy + variants), `schedule.py` (Schedule + variants), `recommendation.py` (NextRoundPlan, GraduationCandidate, GraduationRule + variants, recommendation engine), `experiment.py` (Experiment, RoundSnapshot, CellObservation, TruthComparison), and `calibration.py` (Calibration entry-class)
- New `src/pytyche/setup.py` containing `check_setup()` and `SetupReport`; warn-once-on-no-CUDA hook installed at first call to any public fit entry
- `src/pytyche/__init__.py` re-exports the new top-level entries (`sequential_experiment`, `GeometricSchedule`, `FixedSchedule`, `ExplicitSchedule`, `Cell`, `BaselinePolicy`, `UniformPolicy`, `TreePolicy`, `Calibration`, `check_setup`, `SetupReport`, etc.)
- `src/pytyche/target/sequential.py` reduced to internal scaffolding consumed by the new module; public symbols issue deprecation warnings
- `pyproject.toml` reshape: base extras (`jax`, `bartz`, `numpyro`) form a fully functional CPU library; `[gpu]` extra upgrades JAX to `jax[cuda12]`
- New SBC sweep wrapper to fit the shipped `clustered_realistic_v1` calibration artifact during release prep

**Tests.**

- New `tests/test_experiment/` package with:
  - Contract tests: each public type has a fingerprint test asserting the public surface (fields, methods, return types) matches the spec
  - Behavioral tests: the canonical tutorial's code cells run end-to-end on a small DGP (CPU-JAX small-scale variant) producing expected per-round structure
  - Round-by-round invariant tests: cell weights sum to 1, ε-clip floors hold, graduation candidates emerge only after sustained rounds, history is append-only
  - Sim-vs-real mode parity tests: same `data_source` callable shape works in both modes; truth-comparison fields populate only when truth is non-None

**Documentation.**

- Tutorial executes end-to-end (notebook execution mode flips from `off` to `auto` as part of this change's verification)
- Glossary entries' `last-human-review` bumps to the change's archive date once verified
- Frontmatter validator runs against every modified / created doc
- Drift detector pre-vs-post on the polished tier (per `opsx:verify`)

**Dependencies.**

- Depends on `bartz-interface-migration` and `multi-arm-joint-hurdle-bcf` landing first. The interface contracts those changes ship to are documented in this change's design.md as consumed-from dependencies; the implementation lands when both upstream changes are verified.

**Out of scope (for this change).**

- Operator-hypothesis injection workflow beyond the API stub. The follow-up tutorial covers the actual demonstration.
- Power simulation / design-space sweep surface (`pt.power(...)`, `pt.design.sweep(...)`). Captured as v0.3+ in the api-design-notes synthesis.
- Platform handoff JSON schema (`NextRoundPlan.to_json()`). Deferred to a follow-up; v0.2 ships the structured Python dataclass as the canonical output.
- Multi-variant recommendation (the recommendation engine proposing multiple Optimized cells). v0.2 emits one recommended tree per round; operator splits if they want head-to-head variants.
