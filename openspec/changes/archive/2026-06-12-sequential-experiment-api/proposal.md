## Why

Pytyche's single-shot analysis surface (`pt.analyze(observed) → AnalysisResult`) is public and documented. The sequential adaptive-enrichment loop is not. `src/pytyche/target/sequential.py` exists as a research script for validating that the assign → observe → fit → segment → reallocate methodology works against simulated ground truth — designed for the maintainer's own validation work, not as a public API.

Growth teams running real adaptive experimentation need a documented public surface that iterates round by round, handles cell-level controls retention (Control + Explore + Optimized cells), exposes per-round inspection and intervention points, and surfaces graduation signals for shipping decisions. The same surface needs to work in sim mode (DGP-driven, with truth comparison) and in real-data mode (operator-platform-driven, no truth), distinguished only by what the generator callable returns.

The forcing function is the canonical tutorial — "Running your first adaptive, sequential experiment," already drafted at `docs/tutorials/first-adaptive-experiment.md`. If the tutorial's code cells execute end-to-end against the new surface and produce honest outputs, the API is done. The tutorial is the acceptance criterion; the spec scenarios derive from "make those cells work."

## What Changes

**New public entry point.**

- **NEW** `pt.sequential_experiment(...)` — top-level function constructing a stateful, iterable sequential experiment from a generator, schedule, treatments universe, cell-minimum guarantees, calibration source, and graduation rule
- **NEW** `pt.GeometricSchedule(initial, growth, n_rounds)`, `pt.FixedSchedule(per_round, n_rounds)`, `pt.ExplicitSchedule([sizes])` schedule constructors
- **NEW** on-path calibration choice: `calibration=None` (the default, uncalibrated — a drafted `Calibration.skip()` sentinel was dropped, owner ruling 2026-06-11) or an EXISTING `pytyche.calibrate.Calibration` artifact (shipped by `pytyche-l2-power-user-api`; this change defines no new calibration type) applied by the engine via `apply_calibration`. The `from_sweep(name_or_path)` registry constructor, artifact schema, and shipped `clustered_realistic_v1` artifact are owned by the parallel calibration-track change (owner decision 2026-06-11).
- **MODIFIED** fit entry points: the vestigial `calibration=` NotImplementedError stub on `fit` / `fit_*_bcf` is wired as sugar over the same post-fit `apply_calibration` path (one implementation, two API doors — owner decision 2026-06-11)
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
- **NEW** `CellObservation` — per-cell observed performance with cross-cell lift comparisons (80% credible intervals per the library convention)
- **CONSUMED** `TruthComparison` — shipped by `pytyche-l2-power-user-api` at `pytyche.analysis` with exactly the drafted fields (cate_rmse, policy_accuracy, oracle_gap_rpv, rpv_policy/uniform/oracle); the per-round computation is a call to `posterior.evaluate_against_truth(tree, truth)`, not a new type or new logic
- **NEW** `min_control_weight` and `min_explore_weight` parameters on `pt.sequential_experiment(...)` as the operator-facing controls-retention floors (replacing the legacy `epsilon` exposure — see design.md for the cell-level vs Thompson-floor reconciliation)

**Install + runtime introspection.**

- **NEW** `pyproject.toml` reshape: base dependencies gain `jax` (CPU wheel) + `bartz` + `numpyro` (today they live only in the `[gpu]` extra) so a base install produces a fully functional CPU library. The `[gpu]` extra upgrades JAX to `jax[cuda12]` for production-scale runs. NOTE the install-from-PyPI claim is explicitly deferred: pytyche builds on an editable bartz fork (`[tool.uv.sources]`) that is not publishable as-is (PyPI bartz lacks `UniqueQuantileBinner`); bartz release engineering is a release-prep follow-up (owner decision 2026-06-11). The reshape structures the dependency tree correctly for source/editable installs and the eventual wheel.
- **NEW** Auto-warn-once on first call to any public fit entry when `jax.devices()` shows no CUDA device. `UserWarning`, `stacklevel=2`. Suppressible via `PYTYCHE_SUPPRESS_GPU_WARNING=1` or `warnings.filterwarnings`. No size-gate heuristic.
- **UPDATED** install copy in Getting Started + README leads with `uv add 'pytyche[gpu]'` as the canonical command; `pip` is documented as the alternative.

**Calibration registry plumbing.**

- **NEW** `pytyche/_data/calibration/` package-data directory + the `SetupReport.calibration_registry` listing. The directory ships EMPTY from this change: the `clustered_realistic_v1` reference artifact requires per-contrast (K ≥ 3) SBC machinery and a fresh post-migration sweep, both owned by the parallel calibration-track change (owner decision 2026-06-11). The registry lists whatever artifacts are bundled, so the calibration track's artifact lands without further plumbing here.

**Documentation surface.**

- **NEW** `docs/tutorials/first-adaptive-experiment.md` (canonical tutorial; already drafted)
- **NEW** `docs/concepts/glossary.md` (already drafted with all new terms)
- **NEW** Reference pages under `docs/reference/` for the new types (autodoc-driven)
- Reserved-slot stubs for `docs/tutorials/injecting-your-own-treatment-hypotheses.md` (operator-hypothesis tutorial) and `docs/how-to/advanced-experimental-design.md` (statistical/budget tuning guide) — these are referenced from the canonical tutorial but populated by follow-up changes

**Deletion (no shims).**

- **REMOVED** `src/pytyche/target/sequential.py` and its top-level re-exports (`run_sequential_targeting`, `TargetingSimConfig`) — deleted outright, not shimmed (owner decision 2026-06-11: pre-1.0, no external consumers, the no-aliases precedent from L2 applies). The legacy loop's validation role is concluded; the public surface plus the sim-mode generator subsume its behaviors. Its consumer scripts (`scripts/run_sequential_targeting.py`, `scripts/run_targeting_sweep.py`, `scripts/run_dgp_sweep.py`) retire with it after their shared sweep-config helpers are relocated to the surviving SBC sweep (`calibration_sweep_v2.py` imports `SweepConfig` / `build_generator_config` from `run_dgp_sweep.py` today). The public-vs-legacy parity smoke (task 13.2) runs BEFORE the deletion lands.

**Dependencies.**

All three upstream gates are ARCHIVED — implementation is unblocked:

- `bartz-interface-migration` (archived 2026-06-06). Switched pytyche to the `OutcomeType` / `PredictKind` enum interface; no behavior change at binary-arm.
- `multi-arm-joint-hurdle-bcf` (archived 2026-06-10). The joint multivariate hurdle BCF estimator the recommendation engine fits each round — joint multivariate with K-vector leaves, shared prognostic μ. Landed entirely pytyche-side with `jnp.linalg`; no bartz step/State primitive is reached: the tau forest's **Stage 1b** leaf draws generalize to multivariate Normal-Normal conjugates, **Stage 2 stays the scalar Gamma severity-precision draw at every K**, `_compute_basis(Z)` extends from `(n,)` to `(n, K-1)`, and `compute_channel_correction` was **removed** (failed prototype), not extended. The standing `bcf-public-api` spec carries the K-arm result shape (`p_samples`/`sev_samples (n, S_total, K)`, `rpv_cate_samples (n, S_total, K-1)`, scalar `tau0_samples`).
- `pytyche-l2-power-user-api` (archived 2026-06-11). The analysis surface this change composes per round: `pt.fit` dispatch, `fit_hurdle_bcf(pooling=)`, observed stashing, the analysis/capability methods on result types, `pytyche.calibrate.Calibration`, `pt.viz`. Standing specs `l2-analysis-primitives` / `l2-result-types` / `l2-visualization` pin it.

This change runs in PARALLEL with the calibration-track change (per-contrast SBC machinery, artifact schema + shipped `clustered_realistic_v1`, K ≥ 3 `apply_calibration` lift, p-curve, adaptive-regime SBC-through-the-loop sweep — owner decision 2026-06-11). Nothing here blocks on it: the engine's calibration wiring is exercised at K = 2 with a locally constructed artifact, and the K = 3 tutorial runs `Calibration.skip()` until the track delivers.

## Capabilities

### New Capabilities

- `sequential-experiment-loop`: the stateful iterating `SequentialExperiment` object, its iteration protocol, the per-round `Experiment` snapshot, history, the `Generator` data-source contract, the `Schedule` protocol and variants, the `pt.sequential_experiment(...)` entry point, and the `pt.check_setup()` /  `SetupReport` runtime helpers.

- `experiment-cells`: the `Cell` type, the `Policy` protocol with `BaselinePolicy` / `UniformPolicy` / `TreePolicy` shipped variants, the cell-as-blend assignment-cohort model, segment-level Thompson allocation with internal ε-clip safety net, and the cell-minimum controls-retention floors (`min_control_weight`, `min_explore_weight`).

- `experiment-recommendation`: the `NextRoundPlan` carrying recommended cells + active treatments + dropped treatments + graduation candidates + prose summary, the `GraduationRule` protocol with `ExpectedLossRule` default, the `GraduationCandidate` type, the `CellObservation` cross-cell scoreboard, the `TruthComparison` sim-only fields, and the cross-round capability methods (`has_credible_segments`, `has_graduation_candidate`, `dropped_treatments`, etc.) on the `SequentialExperiment` object.

### Modified Capabilities

- `bcf-public-api`: (1) ADDED — the fit entry points' `calibration=` kwarg is wired as sugar over the post-fit `apply_calibration` path, replacing the NotImplementedError stub; (2) MODIFIED — the pooling requirement's `target/sequential.py` private-helper-consumer pin is removed (the module is deleted by this change).
- `l2-analysis-primitives`: MODIFIED — the no-calibration choice is pinned as `None` (`apply_calibration(None)` raises TypeError; no skip constructor — owner ruling 2026-06-11; `from_sweep` stays with the calibration track); the analyze requirement's hypothesized-segments pointer is updated to reflect the drop from the v0.2 L1 constructor (owner decision 2026-06-11).
- `power-loop`: MODIFIED — the targeting-policy-evaluation sweep family migrates from the retired `target/sequential.py` script harness to the public sim-mode loop; the `sweep → corrections → apply` stage-3 consumption moves to the L2 calibration surface (`LayeredCalibrationCorrection.from_directory` → `Calibration` → `apply_calibration`).
- `calibration-dashboard`: REMOVED + ADDED — the "corrections consumed by sequential targeting" requirement is replaced by "correction artifacts feed the calibration artifact surface" (legacy `_load_sbc_corrections` / `_apply_*` consumers die with `target/sequential.py`; `ptau_correction.json` stays produced for the calibration track's p-curve work).

## Documentation Impact

- docs/tutorials/first-adaptive-experiment.md: create — the canonical end-to-end tutorial; serves as the acceptance criterion for the API. Currently at `drafting` review state (pre-L2 draft: 15 cells, print-style output, stale `depends-on` — task 2.1 re-audits); bumps to `reviewed` then `polished` as the change matures.
- Tutorial assets + interactive UX (L2 handoff items (e)/(f)/(g)/(h)): the experiment-evolution GIF rendered via `pt.viz.experiment_evolution_gif` and committed with the tutorial; the Colab companion notebook at real GPU scale (replaces the literal `TODO` link); `_repr_html_` notebook rendering + tqdm-style MCMC progress + honest GFR phase timing; a viz polish pass (policy-tree rendering especially — L2 docs are held at `drafting` partly on this).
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

- New module `src/pytyche/experiment/` containing `sequential.py` (SequentialExperiment, sequential_experiment), `cells.py` (Cell, Policy + variants), `schedule.py` (Schedule + variants), `recommendation.py` (NextRoundPlan, GraduationCandidate, GraduationRule + variants, recommendation engine), and `experiment.py` (Experiment, CellObservation). The `Calibration` type stays at `pytyche.calibrate` unchanged; `TruthComparison` is consumed from `pytyche.analysis`
- `DecisionThresholds` relocates from `compare.variants` to `pytyche.contracts` (early task — the dependency currently points the wrong way; the engine consumes it via `recommendation_summary`)
- New `src/pytyche/setup.py` containing `check_setup()` and `SetupReport`; warn-once-on-no-CUDA hook installed at first call to any public fit entry
- Fit entry points: the `calibration=` NotImplementedError guard is replaced by post-fit `apply_calibration` delegation
- `src/pytyche/__init__.py` re-exports the new top-level entries (`sequential_experiment`, `GeometricSchedule`, `FixedSchedule`, `ExplicitSchedule`, `Cell`, `BaselinePolicy`, `UniformPolicy`, `TreePolicy`, `check_setup`, `SetupReport`, etc.) and drops the legacy `run_sequential_targeting` / `TargetingSimConfig` exports
- `src/pytyche/target/sequential.py` DELETED (no shims); consumer scripts (`run_sequential_targeting.py`, `run_targeting_sweep.py`, `run_dgp_sweep.py`) retired after their shared sweep-config helpers relocate to the surviving SBC sweep
- `pyproject.toml` reshape: base dependencies gain `jax` (CPU) + `bartz` + `numpyro`; `[gpu]` extra upgrades JAX to `jax[cuda12]`; PyPI publication remains gated on bartz release engineering (deferred)
- `pytyche/_data/calibration/` package-data plumbing ships empty; the shipped artifact and its fitting sweep are the calibration-track change's deliverables

**Tests.**

- New `tests/test_experiment/` package with:
  - Contract tests: each public type has a fingerprint test asserting the public surface (fields, methods, return types) matches the spec
  - Behavioral tests: the canonical tutorial's code cells run end-to-end on a small DGP (CPU-JAX small-scale variant) producing expected per-round structure
  - Round-by-round invariant tests: cell weights sum to 1, ε-clip floors hold, graduation candidates emerge only after sustained rounds, history is append-only
  - Sim-vs-real mode parity tests: same `data_source` callable shape works in both modes; truth-comparison fields populate only when truth is non-None

**Documentation.**

- Tutorial executes end-to-end at docs-build time (removed from `nb_execution_excludepatterns` in `docs/conf.py`; the global `nb_execution_mode = "cache"` then executes it on cell changes — mirrors the L2 executed-tutorial conventions: CPU-pinned build execution at honest-but-modest sizes, Colab companion at GPU scale)
- Glossary entries' `last-human-review` bumps to the change's archive date once verified
- Frontmatter validator runs against every modified / created doc
- Drift detector pre-vs-post on the polished tier (per `opsx:verify`)

**Dependencies.**

- All upstream gates archived (`bartz-interface-migration` 2026-06-06, `multi-arm-joint-hurdle-bcf` 2026-06-10, `pytyche-l2-power-user-api` 2026-06-11); implementation is unblocked. Runs in parallel with the calibration-track change (see Dependencies above).

**Out of scope (for this change).**

- Per-contrast (K ≥ 3) SBC machinery, the calibration artifact JSON schema, `Calibration.from_sweep` + the shipped `clustered_realistic_v1` artifact, the K ≥ 3 `apply_calibration` lift, the ptau p-curve extension, and the adaptive-regime SBC-through-the-loop sweep — all owned by the parallel calibration-track change (owner decision 2026-06-11).
- `hypothesized_segments` on the constructor — dropped from the v0.2 signature (owner decision 2026-06-11); ships as a follow-up building on the declared level-partition design recorded in the archived L2 design.md.
- bartz release engineering for PyPI publication — explicitly deferred to release prep; this change's pyproject reshape makes no install-from-PyPI claim.
- Operator-hypothesis injection workflow beyond the API stub. The follow-up tutorial covers the actual demonstration.
- Power simulation / design-space sweep surface (`pt.power(...)`, `pt.design.sweep(...)`). Captured as v0.3+ in the api-design-notes synthesis.
- Platform handoff JSON schema (`NextRoundPlan.to_json()`). Deferred to a follow-up; v0.2 ships the structured Python dataclass as the canonical output.
- Multi-variant recommendation (the recommendation engine proposing multiple Optimized cells). v0.2 emits one recommended tree per round; operator splits if they want head-to-head variants.
