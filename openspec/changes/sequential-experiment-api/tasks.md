## 1. Upstream prerequisites

This change cannot begin implementation until both prerequisite changes archive. Doc-first tasks in §2 can proceed in parallel with upstream implementation work.

- [ ] 1.1 Confirm `bartz-interface-migration` is archived (the enum-based `Bart` / `OutcomeType` / `PredictKind` interface is the consumed API)
- [ ] 1.2 Confirm `multi-arm-joint-hurdle-bcf` is archived (the K-arm `_compute_basis`, multi-arm generators, and the external `treatment_assignment` hook on `assign_and_observe` are available; multi-arm-extended `JointGPUBCFResult` is in place — `pytyche-l2-power-user-api` then folds + renames to `HurdleBCFResult`. Note: `compute_channel_correction` was REMOVED by that change, not extended — nothing here consumes it)
- [ ] 1.2a Confirm `pytyche-l2-power-user-api` is archived (the unified `fit_hurdle_bcf(pooling=...)` entry point and `HurdleBCFResult` type are in place; observed stashing and analysis methods on result types are available)
- [ ] 1.3 Sanity-check the K-arm fit path on a K = 3 toy input from `clustered_realistic(seed=42, K=3)` — verify the per-arm shapes match what this change's recommendation engine consumes

## 2. Documentation + type stubs (doc-first workflow per api-design-notes §10)

The canonical tutorial at `docs/tutorials/first-adaptive-experiment.md` and the type stubs at `docs/scratch/v0.2-type-stubs.py` are already drafted (drafting review state, captured in the change proposal). This section reviews them against the spec scenarios and lands them as the implementation's leading edge.

- [ ] 2.1 Review the canonical tutorial against the three spec deltas (`sequential-experiment-loop`, `experiment-cells`, `experiment-recommendation`). Confirm every tutorial code cell maps to at least one spec scenario; flag any cell that has no scenario coverage as either (a) a scenario gap to fill or (b) prose-only content to leave unbound.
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

- [ ] 3.1 Update `pyproject.toml` per design.md §`pyproject.toml dependency reshape`. Base extras: `jax>=0.4` (CPU wheel) + `bartz>=0.8` + `numpyro>=0.15` + supporting libs. `[gpu]` extra upgrades to `jax[cuda12]`. `[cpu-bcf]` extra for the StochTree comparator (bench-only).
- [ ] 3.2 Create `src/pytyche/_data/calibration/` directory and register it as `package-data` in `pyproject.toml` so the wheel ships any calibration artifacts placed there.
- [ ] 3.3 Implement `src/pytyche/setup.py` carrying `SetupReport` (frozen dataclass) and `check_setup()` (returns SetupReport, prints summary). Idempotent.
- [ ] 3.4 Re-export `check_setup` and `SetupReport` from `src/pytyche/__init__.py`.
- [ ] 3.5 Implement the auto-warn-once-on-no-CUDA hook. Install it at the entry to each public fit function (`fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, and the L1 internal `_fit_round`). Hook checks `jax.devices()`; emits `UserWarning` with `stacklevel=2`; tracks state via a module-level `_warned` flag.
- [ ] 3.6 Honor `PYTYCHE_SUPPRESS_GPU_WARNING=1` env var and standard `warnings.filterwarnings(...)` rules.
- [ ] 3.7 Tests for `pt.check_setup()` per `sequential-experiment-loop` SetupReport scenarios. Tests for auto-warn-once per Auto-warn scenarios.

## 4. Calibration entry-class + shipped artifact

- [ ] 4.1 Implement `src/pytyche/experiment/calibration.py:Calibration` entry-class with `from_sweep(name_or_path)` and `skip()` constructors per the design.md resolution-order rules.
- [ ] 4.2 Implement the calibration loader: parse the JSON artifact shape (per-segment isotonic R(p) curves + scale-family correction parameters), surface as an internal `_CalibrationState` object the recommendation engine consumes.
- [ ] 4.3 Fit the `clustered_realistic_v1` shipped calibration artifact by running the canonical SBC sweep against `clustered_realistic` at `n = 50k–2M`. Pin the result to `src/pytyche/_data/calibration/clustered_realistic_v1.json`. Document the sweep config used. **CRITICAL-PATH NOTE (from the multi-arm change):** the canonical tutorial runs K = 3, and the artifact must be fitted at the K it is applied to — which requires the PER-CONTRAST SBC decision/regret machinery that the multi-arm change explicitly deferred (its task 12.4: `calibrate/sbc.py` is K=2-single-effect-only; the K ≥ 3 SBC runs one record per treatment-vs-control contrast). Budget that machinery as part of this task or as an explicit prerequisite task.
- [ ] 4.4 Wire the calibration application into the BCF post-fit pipeline: when `Calibration.from_sweep(...)` is supplied, the recalibration is applied to the joint posterior before `AnalysisResult` construction. When `Calibration.skip()`, the result is labeled uncalibrated.
- [ ] 4.5 Implement the `is_calibrated` accessor (or equivalent) on `AnalysisResult` for the uncalibrated-label requirement.
- [ ] 4.6 Tests per `experiment-recommendation` Calibration scenarios.

## 5. Schedule + Cell + Policy implementations

- [ ] 5.1 Implement `src/pytyche/experiment/schedule.py:Schedule` protocol + `GeometricSchedule`, `FixedSchedule`, `ExplicitSchedule` shipped variants. All frozen dataclasses; `next_round_size(rounds_completed)` returns int or None.
- [ ] 5.2 Implement `src/pytyche/experiment/cells.py:Cell` (frozen dataclass) + cell-weight sum-to-1 validation utility.
- [ ] 5.3 Implement `src/pytyche/experiment/cells.py:Policy` protocol + `BaselinePolicy`, `UniformPolicy(over=[...])`, `TreePolicy(tree, allocation_map)` shipped variants.
- [ ] 5.4 `TreePolicy.assign(features, rng)` implementation: feature vector → leaf id via tree → sample from `allocation_map[leaf_id]` keyed on treatment name.
- [ ] 5.5 `UniformPolicy.assign(features, rng)` implementation: uniform sample from `over` treatments.
- [ ] 5.6 `BaselinePolicy.assign(features, rng)` implementation: always returns the control index (0 by convention).
- [ ] 5.7 Re-export `Cell`, `BaselinePolicy`, `UniformPolicy`, `TreePolicy`, `GeometricSchedule`, `FixedSchedule`, `ExplicitSchedule` from `src/pytyche/__init__.py`.
- [ ] 5.8 Layer 0 / Layer 1 tests per `experiment-cells` Cell and Policy scenarios.

## 6. Recommendation engine (the analytic heart)

The recommendation engine produces the `NextRoundPlan` consumed by the next round. Implements the per-round pipeline per design.md §`Recommendation engine`.

- [ ] 6.1 Implement `src/pytyche/experiment/recommendation.py` containing the recommendation engine entry point: `recommend(analysis: AnalysisResult, posterior, history, min_control_weight, min_explore_weight, treatments, schedule, graduation_rule, calibration_state, seed) -> NextRoundPlan`.
- [ ] 6.2 Tree-fit step: invoke `posterior.fit_policy_tree(max_depth=max_segment_depth, min_segment_share=min_segment_share)` on the cumulative-data posterior. The recommendation engine consumes the L2 public surface here; no current-round slicing.
- [ ] 6.2.1 Adaptive tau-tree count: before the next round's BCF fit, invoke `pt.bcf.compute_num_trees_tau(n=cumulative_n, d_tau=current_d_tau, sigma_tau=current_sigma_tau, ceiling=GPUBCFConfig defaults)` and propagate the result into the next round's `GPUBCFConfig.num_trees_tau`. `d_tau` updates from the unique split feature count in the latest tree; `sigma_tau` updates from the std of posterior mean CATEs. Validated mechanic per `target/sequential.py:947-956` — surface explicitly in the recommendation engine rather than silently dropping.
- [ ] 6.2.2 Thompson allocation uses `segment_mean` basis (the validated default per `sequential-targeting.md:219-242`). The alternative `individual` basis from the research script is not exposed as a public knob in v0.2 — operators don't have a well-formed question that maps to it, and the per-visitor-then-average-probabilities path produces mushy values.
- [ ] 6.3 Per-leaf Thompson allocation: for each leaf `l`, compute `allocation[t] = P(treatment t best in segment l | joint posterior)` then ε-clip to floor `0.02 / K` per active treatment, then renormalize.
- [ ] 6.4 Cell construction per design.md §`Cell-construction algorithm` — Control + Explore + Optimized triple at the engine-proposed weights respecting the min-weight floors.
- [ ] 6.5 Cell-observation computation: per-cell observed RPV + 90% credible CI from the joint posterior conditioned on cell assignment, lift_vs_control + CI, lift_vs_other_cells dict, policy.describe() into policy_summary.
- [ ] 6.6 Truth comparison computation (sim-only): cate_rmse, policy_accuracy, oracle_gap_rpv, rpv_policy/uniform/oracle.
- [ ] 6.7 Dropped-treatments detection: treatment dropped when its allocation is `< ε` (the clip floor) in every segment for `sustained_rounds` consecutive rounds.
- [ ] 6.8 GraduationRule integration: implement the default `ExpectedLossRule` with the 5-threshold compound rule from `compare.variants` + sustained-rounds modifier.
- [ ] 6.9 Graduation candidate surfacing: each fired rule produces a `GraduationCandidate(treatment, segment, sustained_rounds, latest_monitoring)`.
- [ ] 6.10 Prose summary templates: confidence-aware phrase fragments keyed on `confidence` label and `monitoring.decision`. Single template-definitions source file.
- [ ] 6.11 Layer 0 / Layer 1 / Layer 3 tests per `experiment-recommendation` scenarios (NextRoundPlan, GraduationCandidate, TruthComparison, dropped_treatments, prose-summary determinism).

## 7. SequentialExperiment state machine

- [ ] 7.1 Implement `src/pytyche/experiment/sequential.py:SequentialExperiment` per design.md §`State machine and iteration`. Constructor signature matches the proposal + type stubs.
- [ ] 7.2 Implement `__init__(*, generator, schedule, treatments, cells=None, hypothesized_segments=None, min_control_weight=0.05, min_explore_weight=0.05, max_segment_depth=3, calibration=Calibration.skip(), graduation_rule=None, seed=0)`. Validate the min-weight sum (`min_control_weight + min_explore_weight < 1.0`) at construction.
- [ ] 7.3 Implement `__next__`, `__iter__`, `advance(cells=None)`, `run_to_completion()`. Iteration raises `StopIteration` when schedule exhausted; open-ended schedules in `run_to_completion()` raise `ValueError`.
- [ ] 7.4 Implement `history`, `latest`, `current_round_idx`, `next_recommendation` accessors. History is append-only.
- [ ] 7.5 Implement capability methods: `graduation_candidates(sustained_rounds=2)`, `has_graduation_candidate()`, `has_credible_segments(stability_threshold=0.80)`, `dropped_treatments()`.
- [ ] 7.6 Implement series-level `summary` (multi-paragraph prose, deterministic) and `confidence` (one-word label derived from credibility + graduation state).
- [ ] 7.7 Implement the function-form alias `pt.sequential_experiment(...) -> SequentialExperiment` so the PM-ergonomic verb form is the entry point.
- [ ] 7.8 Re-export `SequentialExperiment`, `Experiment`, `sequential_experiment`, `NextRoundPlan`, `GraduationCandidate`, `CellObservation`, `TruthComparison`, `GraduationRule`, `ExpectedLossRule`, `Calibration` from `src/pytyche/__init__.py`.
- [ ] 7.9 Layer 0 / Layer 1 / Layer 3 tests per `sequential-experiment-loop` scenarios (constructor returns SequentialExperiment, iteration semantics, history append-only, capability methods, advance overrides, run_to_completion).

## 8. Generator integration

- [ ] 8.1 Confirm `Generator` is the canonical type-alias name (rename `DataSource` in the type stub if needed) per design.md §`Generator contract`. Re-export from `pytyche.__init__`.
- [ ] 8.2 Sim-mode adapter: thin wrapper exposing `pytyche.generators.scenarios.TEMPLATES[name](...)` as a Generator-conforming callable. Verify the K-arm `clustered_realistic(K=3, ...)` template (from `multi-arm-joint-hurdle-bcf`) drives the L1 surface end-to-end.
- [ ] 8.3 Document the Generator contract on the reference page; show both sim-mode and real-data-mode shapes (the tutorial cell 3 + the follow-up tutorial's real-data example).
- [ ] 8.4 Tests: sim-mode generator populates TruthComparison; real-data-mode generator (truth=None) leaves TruthComparison None; generator invoked with `(round_idx, NextRoundPlan)` at round start.

## 9. Tutorial verification gate

- [ ] 9.1 Identify a CPU-small variant of `clustered_realistic` that runs the tutorial end-to-end within the standard-tier CI budget (target ≤ 5 min). Calibrate the per-round n_visitors to keep BCF fits feasible on CPU.
- [ ] 9.2 Adjust the tutorial's `n_visitors` and `num_chains` if the GPU-scale numbers (10_000 → 20_000 → 40_000) are too slow for CPU CI. Note that the tutorial's Colab-hosted version uses the GPU-scale numbers; the CI variant may use smaller `n`.
- [ ] 9.3 Wire each tutorial code cell into the docs-coverage test suite. Each `{code-cell}` runs against the implemented surface; output shape matches the documented expectations.
- [ ] 9.4 Flip the tutorial's `nb_execution_mode` from `off` to `auto` in `docs/conf.py` (or the equivalent jupytext frontmatter) so the tutorial executes on every docs build.
- [ ] 9.5 Replace the `TODO` placeholders in the tutorial with real URLs (the Colab URL, the cross-tutorial links).
- [ ] 9.6 Bump the tutorial's `review-state` from `drafting` to `reviewed` once cells execute cleanly and outputs match.

## 10. Deprecation of `src/pytyche/target/sequential.py` public surface

- [ ] 10.1 Migrate `run_sequential_targeting`, `TargetingSimConfig`, `RoundMetrics`, and related public symbols into deprecated-shim wrappers around the new L1 surface. The shims emit `DeprecationWarning` on use with a redirect message to `pt.sequential_experiment`.
- [ ] 10.2 Migrate the SBC sweep harness (`scripts/calibration_sweep_v2.py`) to use the public API with `Calibration.skip()` + a sim-mode generator that returns truth. Verify the resulting sweep produces equivalent outputs to the legacy harness on a small seeded run.
- [ ] 10.3 Tests: importing the deprecated symbols still works; using them emits exactly one `DeprecationWarning` per process; the redirect message names `pt.sequential_experiment`.
- [ ] 10.4 Update `dvc.yaml` and `params.yaml` if the SBC sweep migration changes any CLI argument names.

## 11. Documentation publishing + cross-references

- [ ] 11.1 Run `sphinx-build` locally on `docs/`. Confirm the new reference pages render cleanly with no broken cross-references.
- [ ] 11.2 Run the docs frontmatter validator on every modified / created doc; confirm clean.
- [ ] 11.3 Run the docs coverage test suite on every modified `src/` module; confirm public-symbol docstring coverage stays at or above the `docs/coverage-baseline.json` target.
- [ ] 11.4 Run the docs drift detector against the polished tier; confirm no warnings for the modified concept docs.
- [ ] 11.5 Bump `last-human-review` on `docs/concepts/glossary.md` once entries are confirmed accurate against the implemented surface.

## 12. Performance + scale characterization

- [ ] 12.1 Run the tutorial-scale benchmark (K=3, n_visitors=[10_000, 20_000, 40_000], num_chains=4, num_mcmc=2000) on the canonical dev GPU. Capture wall-clock + GPU memory per round. Compare against the expected K-scale-up from `multi-arm-joint-hurdle-bcf`'s benchmark (~1.5× the K=2 wall-clock).
- [ ] 12.2 Capture a sweep harness baseline at the canonical SBC sweep scale (n_seeds=100, n_visitors_per_seed=70_000) to characterize end-to-end SBC sweep cost under the new public-API path.
- [ ] 12.3 Document the per-round wall-clock numbers in `docs/concepts/sequential-targeting.md`'s performance section.

## 13. End-to-end integration verification

- [ ] 13.1 Run the full canonical tutorial end-to-end against `clustered_realistic_v1` calibration. Verify cell outputs match the documented shapes.
- [ ] 13.2 Run an SBC smoke at n_seeds=50 on `clustered_realistic` to verify the new public-API path produces coverage consistent with the legacy `target/sequential.py` path (within sampling tolerance).
- [ ] 13.3 Run a real-data-mode integration test: synthesize a real-data-shaped Generator (returns `(data, None)`) from a fixed seed; verify the SequentialExperiment runs end-to-end with no truth comparison and no calibration warnings (when calibration is supplied) or one calibration warning (when skipped).
- [ ] 13.4 Run the four-layer contract suite for the L1 surface. Layer 0 (public symbols), Layer 1 (pure-math helpers — cell-weight validation, schedule sizing), Layer 2 (fingerprint snapshots on small seeded runs), Layer 3 (round-by-round invariants — history append-only, weights sum to 1, capability-method determinism).

## 14. Pre-archive cleanup

- [ ] 14.1 Run `openspec validate sequential-experiment-api` — confirm clean.
- [ ] 14.2 Run `/opsx:verify sequential-experiment-api` (or the verify skill manually) — frontmatter validator + drift detector pre-vs-post on the polished tier.
- [ ] 14.3 Confirm the bundled `clustered_realistic_v1.json` calibration artifact is present in the wheel build (`uv build` and inspect the resulting `*.whl`).
- [ ] 14.4 Confirm `pyproject.toml` reshape passes `uv sync --all-extras` on a fresh environment (no extras-loss footgun per the CLAUDE.md note).
- [ ] 14.5 Confirm `src/pytyche/target/sequential.py` public symbols still issue deprecation warnings post-archive; document the v0.3 removal target in the deprecation message.
- [ ] 14.6 Update the `clustered_realistic_v1.json` fit's sweep config and seed into `docs/concepts/bcf-calibration-at-scale.md`'s reproducibility section so future re-fits start from the same shape.
- [ ] 14.7 Bump the canonical tutorial's `review-state` from `reviewed` to `polished` per the docs-as-SDLC discipline once cell outputs are pinned and hand-reviewed.
