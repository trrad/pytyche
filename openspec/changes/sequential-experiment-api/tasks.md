## 1. Upstream prerequisites + pre-implementation moves

All three upstream gates are archived; implementation is unblocked. The parallel calibration-track change (per-contrast SBC, artifact schema + shipped artifact, K ≥ 3 lift, p-curve, adaptive-regime sweep) is created separately via `/opsx:new`; nothing below blocks on it.

- [x] 1.1 Confirm `bartz-interface-migration` is archived (the enum-based `Bart` / `OutcomeType` / `PredictKind` interface is the consumed API) — archived 2026-06-06; verified at refresh 2026-06-11
- [x] 1.2 Confirm `multi-arm-joint-hurdle-bcf` is archived (the K-arm `_compute_basis`, multi-arm generators, and the external `treatment_assignment` hook on `assign_and_observe` are available. Note: `compute_channel_correction` was REMOVED by that change, not extended — nothing here consumes it) — archived 2026-06-10; verified at refresh 2026-06-11; `treatment_assignment` hook confirmed on `assign_and_observe` (generators/core.py)
- [x] 1.2a Confirm `pytyche-l2-power-user-api` is archived (the unified `fit_hurdle_bcf(pooling=...)` entry point and `HurdleBCFResult` type are in place; observed stashing and analysis methods on result types are available) — archived 2026-06-11 (commit ecc0136); verified at refresh 2026-06-11
- [x] 1.3 Sanity-check the K-arm fit path on a K = 3 toy input from `clustered_realistic(seed=42, K=3)` — verify the per-arm shapes match what this change's recommendation engine consumes [run 2026-06-11 on dev GPU, n=900, 2 chains × 150 mcmc: `p_samples`/`sev_samples` (900, 300, 3), `rpv_cate_samples` (900, 300, 2), `tau0` (300,) all-positive; `fit_policy_tree` 4 leaves × 3-arm allocation maps summing to 1; `thompson_allocation` 3 arms/segment; `recommendation_summary('treatment_1')` → ship; `evaluate_against_truth` oracle_gap ≥ 0. One-off script, not committed.]
- [x] 1.4 Relocate `DecisionThresholds` from `compare.variants` to `pytyche.contracts` (the dependency currently points the wrong way; `analysis/_recommendation.py` consumes it). Update all importers — no compatibility alias in `compare.variants` (no-aliases precedent). The rest of the `compare.variants` fold stays a post-L1 cleanup. [Class moved verbatim (incl. `__post_init__` validation) to contracts.py before `RecommendationSummary`; importers updated: variants.py (internal use, imports from contracts now), analysis/_recommendation.py, bcf/config.py TYPE_CHECKING, `__init__` lazy map + TYPE_CHECKING block, 2 test files. Evidence: 58 passed (test_variants + test_recommendation_summary), 3 symbol-reachability contract tests passed, CLI pyright 0 errors, ruff clean. Name-surface move — provably no numerics; no fingerprint run needed.]

## 2. Documentation + type stubs (doc-first workflow per api-design-notes §10)

The canonical tutorial at `docs/tutorials/first-adaptive-experiment.md` and the type stubs at `docs/scratch/v0.2-type-stubs.py` are already drafted (drafting review state, captured in the change proposal). This section reviews them against the spec scenarios and lands them as the implementation's leading edge.

- [ ] 2.1 Review the canonical tutorial against the three spec deltas (`sequential-experiment-loop`, `experiment-cells`, `experiment-recommendation`). The draft is pre-L2 era: 15 `{code-cell}` blocks vs the design's 12-cell mapping, 27 `print(` calls (convert to bare-expression reprs per the L2 executed-tutorial conventions), a `Calibration.from_sweep` cell (switch to `Calibration.skip()` + forward pointer to `calibrate-then-trust.md` until the calibration track delivers), and stale frontmatter `depends-on` (`target/sequential.py`, `compare/variants.py` — both dying; repoint at `src/pytyche/experiment/` + `contracts.py`). Confirm every cell maps to at least one spec scenario; flag any cell with no scenario coverage as either (a) a scenario gap to fill or (b) prose-only content to leave unbound.
- [ ] 2.2 Move `docs/scratch/v0.2-type-stubs.py` into the change folder as the binding type-surface reference: `openspec/changes/sequential-experiment-api/v0.2-type-stubs.py`. Per `opsx:apply` discipline, the implementation reads from the change folder, not from `docs/scratch/`.
- [ ] 2.3 Update the type stubs to reflect any spec-derived corrections (e.g., `Generator` is the documented type alias name — confirm consistency between the proposal's `Generator` and the stub's `DataSource`; if `Generator` is canonical, rename in the stub).
- [ ] 2.4 Draft the reference pages under `docs/reference/` for the new types via autodoc. Pages: `pytyche.SequentialExperiment`, `pytyche.Experiment`, `pytyche.Cell`, `pytyche.Policy` + variants, `pytyche.Schedule` + variants, `pytyche.NextRoundPlan`, `pytyche.GraduationRule` + `pytyche.ExpectedLossRule`, `pytyche.GraduationCandidate`, `pytyche.CellObservation`, `pytyche.TruthComparison`, `pytyche.Calibration`, `pytyche.SetupReport`, `pytyche.check_setup`, `pytyche.sequential_experiment`.
- [ ] 2.5 Update `docs/tutorials/index.md` to link to `first-adaptive-experiment.md` as the canonical tutorial.
- [ ] 2.6 Update `docs/concepts/sequential-targeting.md` — existing concept doc describes the research-script flow; rewrite to describe the new L1 surface as canonical with cross-references to the tutorial + glossary.
- [ ] 2.7 Update `docs/concepts/overview.md` — high-level pytyche framing references the experimentation surface; align the language with the new L1 surface naming.
- [ ] 2.8 Stub `docs/tutorials/injecting-your-own-treatment-hypotheses.md` (reserved-slot for follow-up). Stub-only during this change; full content is a separate follow-up.
- [ ] 2.9 Stub `docs/how-to/advanced-experimental-design.md` (reserved-slot for follow-up). Stub-only.
- [ ] 2.10 Update `docs/getting-started/install.md` — lead with `uv add 'pytyche[gpu]'`; describe the auto-warn-once-on-no-CUDA behavior + suppression env var; document the CPU-fallback path.
- [ ] 2.11 Update `README.md` — install command in the quick-start aligns with the docs.
- [ ] 2.12 Draft and ship the "Scope and assumptions" paragraph per design.md §`Scope and assumptions surfacing`. Three landing sites: (a) the `pt.sequential_experiment` docstring (operator surface; ~150 words); (b) the README "what pytyche is and isn't" section (~100 words; lighter prose); (c) `docs/concepts/overview.md` scope subsection (deeper treatment with cross-references to the SBC + Garden-2 concept docs). Enumerate firm-out-of-scope items (SUTVA, regulated, large-catalog, real-time, heavy-tailed revenue, calibration-scale-mismatch), the drift roadmap candidate, and the designed-experiment-vs-observational distinction.

## 3. Install + runtime detection (the parallel-shippable foundation)

- [x] 3.1 Update `pyproject.toml` per design.md §`pyproject.toml dependency reshape`: move `jax` (CPU wheel) + `bartz` + `numpyro` from the `[gpu]` extra into base `dependencies` (matplotlib/pillow/pandas/pyyaml are already base); `[gpu]` extra becomes the `jax[cuda12]` upgrade only. The editable `[tool.uv.sources]` forks stay; make NO PyPI-installability claim (bartz release engineering is explicitly deferred — owner decision 2026-06-11). [Done: `uv sync --all-extras` clean (only pytyche reinstalled; CUDA jax + editable bartz fork intact); uv.lock updated. Owner re-confirmed the [gpu]-extra pattern 2026-06-11 after a pattern discussion (PyMC/JAX/PyTorch landscape) — see context-brief.]
- [x] 3.2 Create `src/pytyche/_data/calibration/` directory and register it as `package-data` in `pyproject.toml` so the wheel ships any calibration artifacts placed there. The directory ships EMPTY from this change — the `clustered_realistic_v1` artifact is the calibration track's deliverable. [Done: `.gitkeep` placeholder; `[tool.setuptools.package-data]` globs `_data/calibration/*.json` + `**/*.json`; registry lists json stems, excludes non-json.]
- [x] 3.3 Implement `src/pytyche/setup.py` carrying `SetupReport` (frozen dataclass) and `check_setup()` (returns SetupReport, prints summary). Idempotent.
- [x] 3.4 Re-export `check_setup` and `SetupReport` from `src/pytyche/__init__.py`.
- [x] 3.5 Implement the auto-warn-once-on-no-CUDA hook. Install it at the entry to each public fit function (`fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, and the L1 internal `_fit_round`). Hook checks `jax.devices()`; emits `UserWarning` with `stacklevel=2`; tracks state via a module-level `_warned` flag. [Done for the three public entries; emits `NoCudaWarning(UserWarning)` (precise filtering, satisfies the UserWarning contract) via stacklevel=3-from-helper = spec's stacklevel-2-from-entry. `_fit_round` wiring lands with §7 — carry-forward.]
- [x] 3.6 Honor `PYTYCHE_SUPPRESS_GPU_WARNING=1` env var and standard `warnings.filterwarnings(...)` rules.
- [x] 3.7 Tests for `pt.check_setup()` per `sequential-experiment-loop` SetupReport scenarios. Tests for auto-warn-once per Auto-warn scenarios. [Done: tests/test_setup.py — 12 tests red-first then green (11 fast + 1 statistical tiny-fit wiring test through fit_continuous_bcf on clustered_realistic n=200). Content-not-format: category/once/suppression pinned, no message substrings. Fast tier 1057 passed 21s; docs gates 68 passed; pyright 0; ruff clean. Not numerics-adjacent: no GPU fingerprint re-run.]

## 4. Calibration choice + fit-kwarg wiring (track split per owner decision 2026-06-11)

The `from_sweep` constructor, JSON artifact schema, shipped `clustered_realistic_v1` fit, per-contrast SBC machinery, and K ≥ 3 `apply_calibration` lift are all the parallel calibration-track change's scope — formerly tasks 4.1–4.3 here. What remains is the skip sentinel, the engine wiring, and the fit-kwarg sugar.

- [ ] 4.1 Implement `Calibration.skip()` on the existing `pytyche.calibrate.Calibration` type per design.md §`Calibration.skip() design`: classmethod returning a module-level singleton sentinel (not a `Calibration` instance with dummy fields); `posterior.apply_calibration(sentinel)` raises `TypeError` ("skip is a calibration choice, not an artifact").
- [ ] 4.2 Wire the fit entry points' `calibration=` kwarg as sugar over `apply_calibration`: replace the `NotImplementedError` guard in `fit_hurdle_bcf` / `fit_continuous_bcf` / `fit_binary_bcf` / `pt.fit` with post-fit delegation (`result.apply_calibration(calibration)` when non-None). Per the `bcf-public-api` delta: equivalence test (kwarg path vs fit-then-apply produce identical sample arrays), `None` default unchanged, `apply_calibration` guards propagate.
- [ ] 4.3 Wire the calibration choice into the engine's per-round pipeline (design.md step 2): artifact supplied → applied via the same `apply_calibration` path before `AnalysisResult` construction, regime-mismatch `ValueError` propagates uncaught; skip sentinel → no application, `UserWarning` once on the first fit, `is_calibrated == False` labeling (the accessor chain `AnalysisResult.is_calibrated → posterior.is_calibrated` already shipped in L2 — verify, don't reimplement).
- [ ] 4.4 Tests per the `experiment-recommendation` calibration scenarios: skip warn + label; K = 2 on-path application with a locally constructed artifact (`LayeredCalibrationCorrection.from_directory` over a small sweep's corrections, wrapped with matching regime metadata); regime-mismatch propagation; plus the `l2-analysis-primitives` sentinel scenarios (singleton identity, `apply_calibration` TypeError).

## 5. Schedule + Cell + Policy implementations

- [x] 5.1 Implement `src/pytyche/experiment/schedule.py:Schedule` protocol + `GeometricSchedule`, `FixedSchedule`, `ExplicitSchedule` shipped variants. All frozen dataclasses; `next_round_size(rounds_completed)` returns int or None. [runtime_checkable Protocol with read-only `n_rounds` property member; ExplicitSchedule normalizes sizes to tuple in `__post_init__`; positive-value validation on all three]
- [x] 5.2 Implement `src/pytyche/experiment/cells.py:Cell` (frozen dataclass) + cell-weight sum-to-1 validation utility. [`validate_cell_weights` raises ValueError naming the sum; tolerance pinned at 1e-6; Cell `__post_init__` rejects weight outside [0,1]]
- [x] 5.3 Implement `src/pytyche/experiment/cells.py:Policy` protocol + `BaselinePolicy`, `UniformPolicy(over=[...])`, `TreePolicy(tree, allocation_map)` shipped variants. [Name→index resolution via optional kw `treatments=` universe (owner-approved design 2026-06-11): Uniform defaults to `over`-as-universe; TreePolicy derives universe from allocation-map key order (engine emits in universe order), explicit `treatments=` overrides; both validate names against the universe; TreePolicy validates per-leaf sums]
- [x] 5.4 `TreePolicy.assign(features, rng)` implementation: feature vector → leaf id via tree → sample from `allocation_map[leaf_id]` keyed on treatment name. [`tree.apply` on reshaped single row; rng.choice over normalized leaf weights]
- [x] 5.5 `UniformPolicy.assign(features, rng)` implementation: uniform sample from `over` treatments. [rng.integers over `over`, index resolved against universe]
- [x] 5.6 `BaselinePolicy.assign(features, rng)` implementation: always returns the control index (0 by convention).
- [x] 5.7 Re-export `Cell`, `BaselinePolicy`, `UniformPolicy`, `TreePolicy`, `GeometricSchedule`, `FixedSchedule`, `ExplicitSchedule` from `src/pytyche/__init__.py`. [lazy map + TYPE_CHECKING + `__all__`; identity-pinned in tests]
- [x] 5.8 Layer 0 / Layer 1 tests per `experiment-cells` Cell and Policy scenarios. [tests/test_experiment/{test_schedule,test_cells}.py — 32 tests, written red-first (ModuleNotFoundError), all pass; CLI pyright 0 errors; ruff clean; full fast tier green (1212 passed, 11:21 — see progress.md note on the unmarked-MCMC tier regression discovered during this gate). Pure-Python batch — no numerics, no fingerprint run needed.]

## 6. Recommendation engine (the analytic heart)

The recommendation engine produces the `NextRoundPlan` consumed by the next round. Implements the per-round pipeline per design.md §`Recommendation engine`.

- [ ] 6.1 Implement `src/pytyche/experiment/recommendation.py` containing the recommendation engine entry point: `recommend(analysis: AnalysisResult, history, min_control_weight, min_explore_weight, treatments, schedule, graduation_rule, seed) -> NextRoundPlan`. The posterior rides on `analysis.posterior` (one joint posterior per round — no separate parameter); the calibration choice was already applied upstream in the per-round pipeline.
- [ ] 6.2 Tree-fit step: invoke `posterior.fit_policy_tree(max_depth=max_segment_depth, min_segment_share=min_segment_share)` on the cumulative-data posterior. The recommendation engine consumes the L2 public surface here; no current-round slicing.
- [ ] 6.2.1 Adaptive tau-tree count: before the next round's BCF fit, invoke `pt.bcf.compute_num_trees_tau(n=cumulative_n, d_tau=current_d_tau, sigma_tau=current_sigma_tau, ceiling=GPUBCFConfig defaults)` and propagate the result into the next round's `GPUBCFConfig.num_trees_tau`. `d_tau` updates from the unique split feature count in the latest tree; `sigma_tau` updates from the std of posterior mean CATEs. Validated mechanic per `target/sequential.py:947-956` — surface explicitly in the recommendation engine rather than silently dropping.
- [ ] 6.2.2 Thompson allocation uses `segment_mean` basis (the validated default per `sequential-targeting.md:219-242`). The alternative `individual` basis from the research script is not exposed as a public knob in v0.2 — operators don't have a well-formed question that maps to it, and the per-visitor-then-average-probabilities path produces mushy values.
- [ ] 6.3 Per-leaf Thompson allocation: for each leaf `l`, compute `allocation[t] = P(treatment t best in segment l | joint posterior)` then ε-clip to floor `0.02 / K` per active treatment, then renormalize.
- [ ] 6.4 Cell construction per design.md §`Cell-construction algorithm` — Control + Explore + Optimized triple at the engine-proposed weights respecting the min-weight floors.
- [ ] 6.5 Cell-observation computation: per-cell observed RPV + 90% credible CI from the joint posterior conditioned on cell assignment, lift_vs_control + CI, lift_vs_other_cells dict, policy.describe() into policy_summary.
- [ ] 6.6 Truth comparison (sim-only): a call to `posterior.evaluate_against_truth(tree, truth)` — the shipped `pytyche.analysis.TruthComparison` (exact field match with the drafted type); consume-and-wire, no new computation.
- [ ] 6.7 Dropped-treatments detection: treatment dropped when its allocation is `< ε` (the clip floor) in every segment for `sustained_rounds` consecutive rounds.
- [ ] 6.8 GraduationRule integration: implement the default `ExpectedLossRule` over the shipped per-round decision evidence — `posterior.recommendation_summary(treatment, segment=...)` fields `expected_loss_comparison` / `probability_positive` / `probability_better` (`DecisionThresholds` from `pytyche.contracts` post-1.4) — plus the sustained-rounds modifier. Document graduation-on-raw-probabilities (v0.2 intervals-only calibration scope) in the rule's docstring per design.md §`Graduation runs on raw probabilities`.
- [ ] 6.9 Graduation candidate surfacing: each fired rule produces a `GraduationCandidate(treatment, segment, sustained_rounds, latest_recommendation)` (field renamed from the drafted `latest_monitoring` — owner decision 2026-06-11).
- [ ] 6.10 Prose summary templates: confidence-aware phrase fragments keyed on `confidence` label and `monitoring.decision`. Single template-definitions source file.
- [ ] 6.11 Layer 0 / Layer 1 / Layer 3 tests per `experiment-recommendation` scenarios (NextRoundPlan, GraduationCandidate, TruthComparison, dropped_treatments, prose-summary determinism).

## 7. SequentialExperiment state machine

- [ ] 7.1 Implement `src/pytyche/experiment/sequential.py:SequentialExperiment` per design.md §`State machine and iteration`. Constructor signature matches the proposal + type stubs.
- [ ] 7.2 Implement `__init__(*, generator, schedule, treatments, cells=None, min_control_weight=0.05, min_explore_weight=0.05, max_segment_depth=3, min_segment_share=0.10, calibration=Calibration.skip(), graduation_rule=None, seed=0)` (`hypothesized_segments` dropped from v0.2 — owner decision 2026-06-11). Validate the min-weight sum (`min_control_weight + min_explore_weight < 1.0`) at construction.
- [ ] 7.3 Implement `__next__`, `__iter__`, `advance(cells=None)`, `run_to_completion()`. Iteration raises `StopIteration` when schedule exhausted; open-ended schedules in `run_to_completion()` raise `ValueError`.
- [ ] 7.4 Implement `history`, `latest`, `current_round_idx`, `next_recommendation` accessors. History is append-only.
- [ ] 7.5 Implement capability methods: `graduation_candidates(sustained_rounds=2)`, `has_graduation_candidate()`, `has_credible_segments(stability_threshold=0.80)`, `dropped_treatments()`.
- [ ] 7.6 Implement series-level `summary` (multi-paragraph prose, deterministic) and `confidence` (one-word label derived from credibility + graduation state).
- [ ] 7.7 Implement the function-form alias `pt.sequential_experiment(...) -> SequentialExperiment` so the PM-ergonomic verb form is the entry point.
- [ ] 7.8 Re-export `SequentialExperiment`, `Experiment`, `sequential_experiment`, `NextRoundPlan`, `GraduationCandidate`, `CellObservation`, `TruthComparison`, `GraduationRule`, `ExpectedLossRule`, `Calibration` from `src/pytyche/__init__.py`.
- [ ] 7.9 Layer 0 / Layer 1 / Layer 3 tests per `sequential-experiment-loop` scenarios (constructor returns SequentialExperiment, iteration semantics, history append-only, capability methods, advance overrides, run_to_completion).

## 8. Generator integration

- [ ] 8.1 Confirm `Generator` is the canonical type-alias name (rename `DataSource` in the type stub if needed) per design.md §`Generator contract`. Re-export from `pytyche.__init__`.
- [ ] 8.2 Sim-mode adapter: wrapper exposing `pytyche.generators.scenarios.TEMPLATES[name](...)` as a Generator-conforming callable. This is REAL WORK, not a thin wrapper (refresh ledger #17): the adapter must assign per the PLAN's cell structure — allocate visitors to cells by weight, draw treatments from each cell's `policy.assign(features, rng)` (TreePolicy routing at data-generation time), and drive `assign_and_observe` through its external `treatment_assignment` hook; no fallback to fixed `treatment_probabilities` when the plan carries policy-routed cells. Verify the K-arm `clustered_realistic(K=3, ...)` template drives the L1 surface end-to-end.
- [ ] 8.2a Propensity recording (refresh ledger #18; design.md §Generator contract): the adapter computes each visitor's blended assignment propensities `Σ_c w_c · P_policy_c(k | x)` and writes them into the reserved propensity columns (`propensity` at K = 2; `propensity_1..propensity_{K−1}` at K ≥ 3). Estimators keep ignoring the columns — recording only, continuity with the legacy loop's `pi_all`.
- [ ] 8.3 Document the Generator contract on the reference page; show both sim-mode and real-data-mode shapes (the tutorial cell 3 + the follow-up tutorial's real-data example). Real-data guidance: operators should record platform-reported propensities into the same reserved columns.
- [ ] 8.4 Tests: sim-mode generator populates TruthComparison; real-data-mode generator (truth=None) leaves TruthComparison None; generator invoked with `(round_idx, NextRoundPlan)` at round start; TreePolicy-routed assignment frequencies match the allocation_map (sampling tolerance); propensity columns populated with the cell-weight blend (fp tolerance) per the `sequential-experiment-loop` sim-adapter scenarios.

## 9. Tutorial verification gate

Execution strategy per owner decision 2026-06-11 (design.md §Tutorial as acceptance criterion): build-time execution under the global `nb_execution_mode = "cache"`, CPU-pinned (the L2 stopgap; GPU CI runner is post-L1 plan of record), at real-but-modest sizes. The drafted "≤ 5 min CPU standard tier" target is dropped — never shrink a tutorial to uselessness for CI.

- [ ] 9.1 Calibrate honest-but-modest round sizes for the build-time execution (L2 precedent: n ≈ 2k scale; e.g. 2k → 4k → 8k geometric rounds). Measure the cumulative K = 3 CPU fit cost at the chosen sizes; record it as the docs-build budget (the jupyter-cache makes unchanged rebuilds free).
- [ ] 9.2 Keep the tutorial's narrative at the chosen build sizes; the Colab companion (task 9a.2) carries the GPU-scale 10_000 → 20_000 → 40_000 numbers. The prose stays reader-facing (what the reader experiences, never internal CI rationale).
- [ ] 9.3 Wire each tutorial code cell into the docs-coverage test suite. Each `{code-cell}` runs against the implemented surface; output shape matches the documented expectations.
- [ ] 9.4 Remove `tutorials/first-adaptive-experiment*` from `nb_execution_excludepatterns` in `docs/conf.py` — the contract closure; the global `cache` mode then executes the tutorial whenever cells change. (The drafted off→auto flip predates the L2 execution mechanics.)
- [ ] 9.5 Replace the `TODO` placeholders in the tutorial with real URLs (the Colab URL from 9a.2, the cross-tutorial links).
- [ ] 9.6 Bump the tutorial's `review-state` from `drafting` to `reviewed` once cells execute cleanly and outputs match (owner reviews via the tailscale-served build; hold-at-drafting is a valid outcome).

## 9a. Tutorial assets + interactive UX (L2 handoff (e)/(f)/(g)/(h))

- [ ] 9a.1 Render and commit the experiment-evolution GIF via `pt.viz.experiment_evolution_gif(history, ...)` (duck-types rounds as `.cells` / `.tree`) from the tutorial's seeded run; embed it in the tutorial (handoff (e)).
- [ ] 9a.2 Author the Colab companion notebook at real GPU scale (hundreds of thousands of visitors; the 10k/20k/40k rounds at minimum) via the jupytext MyST→ipynb path; link it from the tutorial (handoff (g)).
- [ ] 9a.3 Interactive-UX bundle (handoff (f)): `_repr_html_` notebook rendering on the summary surface (Experiment, NextRoundPlan, CellObservation, SetupReport at minimum); tqdm-style MCMC progress reporting; replace the GFR per-sweep timing prints with honest phase timing (current prints measure async dispatch only — block before timestamping).
- [ ] 9a.4 Viz polish pass (handoff (h)): policy-tree rendering especially (owner review 2026-06-11 flagged it); L2 docs are held at `drafting` partly on this — coordinate the bump with the L2 doc polish.

## 10. Deletion of `src/pytyche/target/sequential.py` (no shims — owner decision 2026-06-11)

Sequencing constraint: the parity smoke (task 13.2) needs both paths alive — run it BEFORE 10.2 lands.

- [ ] 10.1 Disentangle the survivors: relocate `SweepConfig` / `build_generator_config` out of `scripts/run_dgp_sweep.py` into the surviving `scripts/calibration_sweep_v2.py` (its only remaining consumer) or a small shared scripts module; audit `scripts/analyze_sweep.py` for target-coupled paths (retire or trim them). `calibration_sweep_v2.py` itself already runs the public observed-based fit — no fit-path migration needed.
- [ ] 10.2 Delete `src/pytyche/target/sequential.py` (and the `target/` package if empty), remove the `run_sequential_targeting` / `TargetingSimConfig` re-exports from `src/pytyche/__init__.py`, and retire `scripts/run_sequential_targeting.py`, `scripts/run_targeting_sweep.py`, `scripts/run_dgp_sweep.py`. Update `tests/test_bcf/test_contract.py`'s pooling-consumer scenario test and `tests/test_docs/test_public_api_coverage.py`'s module list (the `SimulationResult` docstring gap retires with the module).
- [ ] 10.3 Tests: `from pytyche import run_sequential_targeting` raises `ImportError`; `pytyche.target` is not importable; no module under `src/` or script under `scripts/` imports `pytyche.target` (the `power-loop` delta scenario).
- [ ] 10.4 Confirm `dvc.yaml` / `params.yaml` are untouched by the retirement (the four DVC stages run `calibration_sweep_v2.py` / `fit_sbc_correction.py` / `evaluate_layered_calibration.py` only); update if 10.1's relocation changes any import or CLI surface.

## 11. Documentation publishing + cross-references

- [ ] 11.1 Run `sphinx-build` locally on `docs/`. Confirm the new reference pages render cleanly with no broken cross-references.
- [ ] 11.2 Run the docs frontmatter validator on every modified / created doc; confirm clean.
- [ ] 11.3 Run the docs coverage test suite on every modified `src/` module; confirm public-symbol docstring coverage stays at or above the `docs/coverage-baseline.json` target.
- [ ] 11.4 Run the docs drift detector against the polished tier; confirm no warnings for the modified concept docs.
- [ ] 11.5 Bump `last-human-review` on `docs/concepts/glossary.md` once entries are confirmed accurate against the implemented surface.

## 12. Performance + scale characterization

- [ ] 12.1 Run the tutorial-scale benchmark (K=3, n_visitors=[10_000, 20_000, 40_000], num_chains=4, num_mcmc=2000) on the canonical dev GPU. Capture wall-clock + GPU memory per round. Expectation from the L2 bench record: all three rounds sit in the GPU flat region (flat below n ≈ 50k, ≈ 0.15 s/sweep floor), so the multi-arm ~1.5× K-multiplier is the main term — confirm. Standing rule: never run GPU fits concurrently with other JAX processes.
- [ ] 12.2 Document the per-round wall-clock numbers in `docs/concepts/sequential-targeting.md`'s performance section. (The SBC-sweep-scale baseline formerly budgeted here rides the calibration track's sweep harness work.)

## 13. End-to-end integration verification

- [ ] 13.1 Run the full canonical tutorial end-to-end with `Calibration.skip()` (the v0.2 tutorial path until the calibration track delivers). Verify cell outputs match the documented shapes.
- [ ] 13.2 Public-vs-legacy parity smoke (redefined per owner decision 2026-06-11 — adaptive-regime COVERAGE measurement is the calibration track's SBC-through-the-loop sweep, not this task): run the legacy `target/sequential.py` loop and the new public loop on the same small-n seeded DGP (a handful of seeds, K = 2) and verify the decision-quality metrics (CATE RMSE, policy accuracy, rpv trio) land in the same range. MUST run before the 10.2 deletion — the one task needing both paths alive.
- [ ] 13.3 Run a real-data-mode integration test: synthesize a real-data-shaped Generator (returns `(data, None)`) from a fixed seed; verify the SequentialExperiment runs end-to-end with no truth comparison and no calibration warnings (when calibration is supplied) or one calibration warning (when skipped).
- [ ] 13.4 Run the four-layer contract suite for the L1 surface. Layer 0 (public symbols), Layer 1 (pure-math helpers — cell-weight validation, schedule sizing), Layer 2 (fingerprint snapshots on small seeded runs), Layer 3 (round-by-round invariants — history append-only, weights sum to 1, capability-method determinism).

## 14. Pre-archive cleanup

- [ ] 14.1 Run `openspec validate sequential-experiment-api` — confirm clean.
- [ ] 14.2 Run `/opsx:verify sequential-experiment-api` (or the verify skill manually) — frontmatter validator + drift detector pre-vs-post on the polished tier.
- [ ] 14.3 Confirm the `pytyche/_data/calibration/` package-data plumbing survives the wheel build (`uv build` and inspect the resulting `*.whl` for the directory; the artifact itself lands via the calibration track).
- [ ] 14.4 Confirm `pyproject.toml` reshape passes `uv sync --all-extras` on a fresh environment (no extras-loss footgun per the CLAUDE.md note).
- [ ] 14.5 Confirm the deletion is total: no `pytyche.target` import anywhere in `src/`, `scripts/`, `tests/`, `docs/` (including doc frontmatter `depends-on`); top-level `pytyche` namespace carries no legacy targeting symbols.
- [ ] 14.6 Bump the canonical tutorial's `review-state` from `drafting`/`reviewed` to `polished` per the docs-as-SDLC discipline once cell outputs are pinned and hand-reviewed (owner decides; hold is valid).
