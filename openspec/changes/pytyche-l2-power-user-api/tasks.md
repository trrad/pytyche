## 1. Upstream prerequisites

- [x] 1.1 Confirm `bartz-interface-migration` is archived (BCF kernels consume bartz via the OutcomeType / PredictKind enum interface) [Archived 2026-06-06 to `openspec/changes/archive/2026-06-06-bartz-interface-migration`.]
- [x] 1.2 Confirm `multi-arm-joint-hurdle-bcf` is archived (K-arm `HurdleBCFResult` shape is in place; the analysis methods operate on this shape) [Archived 2026-06-10 to `openspec/changes/archive/2026-06-10-multi-arm-joint-hurdle-bcf`; standing specs synced.]
- [x] 1.3 Sanity-check that `fit_hurdle_bcf(observed, pooling="joint")` produces a posterior with the expected K-arm field inventory before drafting the L2 method implementations [Verified pre-rename via `test_fit_joint_hurdle_bcf_k3_end_to_end` (68s, green): K-arm inventory present — `rpv_cate_samples (n,S,K-1)`, `p_samples`/`sev_samples (n,S,K)`, paired fields None, scalar `tau0_samples`.]

## 2. Documentation + type stubs (doc-first per `api-design-notes-2026-06-03` §10)

Forcing-function docs are drafted (`docs/concepts/result-objects.md`, `docs/tutorials/working-with-the-posterior.md`); this section reviews them against the spec scenarios and lands the supporting reference + how-to pages.

- [x] 2.1 Review `docs/concepts/result-objects.md` against the three new spec deltas. Confirm every documented behavior maps to at least one spec scenario; flag any gap.
- [x] 2.2 Review `docs/tutorials/working-with-the-posterior.md` against the spec deltas. Every executable cell maps to scenarios in `l2-analysis-primitives` / `l2-result-types` / `l2-visualization`.
- [x] 2.3 Stub `docs/how-to/build-your-own-decision-rule.md` (reserved slot for follow-up). Documents the `GraduationRule` protocol extension contract; full content is a follow-up.
- [x] 2.4 Stub `docs/how-to/single-round-analysis.md` (reserved slot). Documents the `pt.analyze(observed)` polymorphic one-shot path for users with observed data and no sequential machinery.
- [x] 2.5 Update `docs/concepts/glossary.md` with entries for: `pt.fit`, `PolicyTreeResult`, observed data stashing, the `observed_copy` parameter, the `pt.viz` namespace, capability methods on result types. Add cross-references from existing entries.
- [x] 2.6 Update `docs/concepts/sequential-targeting.md` to describe the recommendation engine as a composition of the now-public analysis primitives, with cross-references to `result-objects.md` and `working-with-the-posterior.md`.
- [ ] 2.7 Draft autodoc reference pages: `docs/reference/pytyche.fit.md`, `docs/reference/pytyche.HurdleBCFResult.md`, `docs/reference/pytyche.ContinuousBCFResult.md`, `docs/reference/pytyche.BinaryBCFResult.md`, `docs/reference/pytyche.PolicyTreeResult.md`, `docs/reference/pytyche.viz.md`, `docs/reference/pytyche.analyze.md` and friends.
- [ ] 2.8 Extend `docs/reference/pytyche.bcf.{continuous,binary,hurdle.compose,hurdle.model}.md` docstrings to cover the `observed_copy` parameter and the analysis methods now living on the result types.
- [ ] 2.9 Update `docs/coverage-baseline.json` with the new public-symbol coverage targets (new methods + functions); confirm baseline holds or increases.

## 3. Type stubs and dataclass extensions

- [x] 3.1 Move `docs/scratch/v0.2-type-stubs.py` into the change folder; rename `DataSource` → `Generator`; remove references to `pt.discover_segments` (superseded by `pt.analyze` polymorphic dispatch).
- [x] 3.2 Add `observed: ObservedExperimentData` field to `HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult` in `src/pytyche/bcf/config.py`. Update `RESULT_FIELDS_SNAPSHOTS_V3` baseline.
- [x] 3.3 Add `observed_copy: Literal["view", "deep", "ref"] = "view"` keyword-only parameter to all four fit functions (`fit`, `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`). [All four: hurdle/binary/continuous wrappers + `fit` (which forwards to the dispatched wrapper); Literal annotations; contract tests across three suites.]

## 3a. Hurdle-fit unification

- [x] 3a.1 Rename internal `fit_joint_hurdle_bcf` (in `pytyche.bcf.hurdle.model`) to `_fit_joint_hurdle_bcf` (private). Move the prior `fit_hurdle_bcf` (in `pytyche.bcf.hurdle.compose`) implementation to `_fit_independent_hurdle_bcf` (private). Both become private helpers.
- [x] 3a.2 Add public `fit_hurdle_bcf(observed, *, pooling: Literal["joint", "independent"] = "joint", observed_copy="view", calibration=None, seed=0, **kwargs)` in `pytyche.bcf.hurdle/__init__.py` (or `pytyche.bcf.hurdle.fit`). Dispatches on `pooling` to the private helpers. Returns `HurdleBCFResult` carrying `pooling` field.
- [x] 3a.3 Extend `HurdleBCFResult` (the renamed `JointGPUBCFResult`) with `pooling: Literal["joint", "independent"]` field (no default; caller-set per dispatch). For the independent path, populate channel-specific fields from the composed results.
- [x] 3a.4 Migrate `src/pytyche/target/sequential.py:377` from `fit_joint_hurdle_bcf` to the PRIVATE `_fit_joint_hurdle_bcf` with a pre-L1-internal-consumer comment (owner decision 2026-06-10; spec scenario amended — the script builds raw arrays in its loop and is rebuilt by sequential-experiment-api). Verify the fingerprint is preserved (same code path — trivial).
- [x] 3a.5 Migrate `scripts/calibration_sweep_v2.py:127` from `fit_joint_hurdle_bcf` import to `fit_hurdle_bcf`. Verify pipeline runs unchanged. [Migrated to the public observed-based fit: `_build_observed` splits the generated rows into control/treatment `VariantData` (constant-0.5 reserved `propensity` column → adapter verbatim pass-through preserves pi); all row-aligned arrays permuted into the adapter's variant-block order (stable sort; same row multiset — fits statistically equivalent but not bit-identical to prior interleaved-row sweeps); `gpu_config` remains the single config construction (manifest reads it; fit consumes `asdict(gpu_config)` so the two cannot drift). Verified: `--dry-run --n-configs 2` smoke + real GPU run (`--n-configs 1 --scales 2000`, exit 0, cov90=0.927, summary.json config fields + manifest.json + aggregate.csv intact).]
- [x] 3a.6 Migrate all diagnostic / comparison scripts (`compare_cpu_gpu.py`, `hetero_validation.py`, `profile_gpu_bcf.py`, `run_bcf_diagnostics.py`) from `fit_joint_hurdle_bcf` to `fit_hurdle_bcf`. Their default kwargs preserve behavior.
- [x] 3a.7 Update `src/pytyche/__init__.py` to remove the `fit_joint_hurdle_bcf` re-export. Add an `__getattr__` that raises `ImportError` on `fit_joint_hurdle_bcf` access with a message pointing at `fit_hurdle_bcf(pooling="joint")`.
- [x] 3a.8 Rename `BinaryGPUBCFResult` → `BinaryBCFResult`, `ContinuousGPUBCFResult` → `ContinuousBCFResult`, `JointGPUBCFResult` → `HurdleBCFResult` in `src/pytyche/bcf/config.py`. Update all imports across `src/pytyche/`. Keep aliases (`JointGPUBCFResult = HurdleBCFResult`) for the duration of this change (delete the aliases pre-archive); add deprecation warnings on alias access.
- [x] 3a.9 Parameterize hurdle test suite (`tests/test_bcf/test_gpu_bcf.py`, `tests/test_bcf/test_contract.py`) over the two pooling modes. The `BASELINE_HURDLE` fingerprint validates `pooling="independent"`; `BASELINE_JOINT_SINGLE` validates `pooling="joint"`. [CLOSED via the transitive chain rather than literal re-parameterization (brief-staged "close after B2"): each GPU fingerprint pins its PRIVATE core (`BASELINE_HURDLE` → `_fit_independent_hurdle_bcf`, `BASELINE_JOINT_SINGLE` → `_fit_joint_hurdle_bcf`), and the per-mode bridge tests in `test_public_fit_hurdle.py` pin `fit_hurdle_bcf(pooling=…)` bit-identical to its core — so both public pooling modes are fingerprint-validated transitively. Rewriting the fingerprint tests onto the wrapper would duplicate what the bridges prove.]
- [ ] 3a.10 Delete `JointGPUBCFResult` / `BinaryGPUBCFResult` / `ContinuousGPUBCFResult` aliases before archive — names are fully renamed at archive time.
- [x] 3.4 Draft `PolicyTreeResult` frozen dataclass in `src/pytyche/analysis/policy_tree.py` (or similar). Fields per `l2-result-types/spec.md` `PolicyTreeResult carries the documented field inventory` scenario. [Landed at `src/pytyche/analysis/_policy_tree.py` (new `pytyche.analysis` package); three fail-closed `__post_init__` validations; top-level export.]
- [x] 3.5 Pin `DiscoveredSegment` field shape per `l2-result-types/spec.md`. The fields are already in `pytyche.contracts`; verify the existing definition matches the pinned shape, update if drift exists. [Migrated: +id, +arm_best_probabilities, segment_pct→population_share, segment_size dropped, CONTRACT_VERSION 2, bootstrap-replicability docstring; DiscoveryProvenance migrated alongside.]

## 3b. Observed→arrays extraction adapter

- [x] 3b.1 Implement the fit-boundary extraction adapter (e.g. `src/pytyche/_internal/extraction.py`) per the `bcf-public-api` delta requirement "Observed-data extraction at the fit boundary is deterministic and pinned": variant-order row concat, `Z` by variant-list position, outcome-column metric registry (`revenue_per_visitor` → `revenue`, `conversion_rate` → `converted`, else `ValueError`), feature columns = schema complement minus reserved propensity columns, `pd.get_dummies(drop_first=True)` + lexicographic sort encoding, propensity column pass-through with empirical-share default at K = 2.
- [x] 3b.2 `pytyche.contracts`: document the reserved propensity column names (`propensity`, `propensity_1..propensity_{K-1}`) alongside `VISITOR_SCHEMA` (a module-level reserved-names constant + docstring note that they are NOT feature columns); add `control_name` / `treatment_names` read-only properties to `ObservedExperimentData` (properties, not fields — field inventory and `CONTRACT_VERSION` unchanged).
- [x] 3b.3 Wire every fit entry point (`fit`, `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`) and every analysis method that needs arrays through this single adapter — no second extraction path. [Complete: all four fits + fit_policy_tree/evaluate_against_truth (extract_fit_arrays) + thompson/recommendation membership (concat_visitors helper) route through the one adapter; the rule-membership invariant test pins encoding non-drift.]
- [x] 3b.4 Layer 0/1 tests per the extraction scenarios: Z follows variant-list order (non-alphabetical names), feature exclusion of schema + propensity columns, deterministic `(X, feature_names)` for a fixed column set, metric registry + unknown-metric raise, empirical-share propensity default vs column pass-through, `control_name`/`treatment_names` properties.

## 4. Observed stashing implementation

- [x] 4.1 Implement `src/pytyche/_internal/observed.py:freeze_observed(observed, mode)` per design.md §`Stash-observed-on-posterior — Implementation` (DataFrame-aware: rebuilds each `VariantData.visitors` over read-only column views). Three modes: `"view"`, `"deep"`, `"ref"`.
- [x] 4.2 Wire the call into every fit entry point as the last step before assembling the result dataclass. The `observed_copy` kwarg flows through. [Satisfied by the wrapper batches (3a/3.3/5); stash semantics asserted per-wrapper in the three fit contract suites.]
- [x] 4.3 Layer 0 tests per `l2-result-types/spec.md` scenarios: default observed_copy is "view"; view mode raises on mutation; view mode shares buffer with original; deep copy is bit-independent; ref mode is identity; invalid mode raises ValueError. [Helper-level: `tests/test_internal/test_freeze_observed.py` (6 tests). The fit-entry-point GIVEN/WHEN forms are asserted when 4.2 wiring lands (sections 3a/5 tests).]
- [x] 4.4 Verify JAX arrays pass through unchanged in all three modes. [Closed as vacuous (owner-approved): no `ObservedExperimentData` field can carry a JAX array (pandas DataFrames + scalars only); docstring note in `_internal/observed.py` records the immutability argument.]
- [x] 4.5 Confirm `posterior.observed` propagates by `is`-identity through `apply_calibration` and `fit_policy_tree` (Layer 3 invariant tests per `l2-result-types/spec.md` `Observed stashing propagates through derived results` scenarios). [Pinned: tree.observed/calibrated.observed is-identity + the chained calibrate→tree scenario in test_apply_calibration/test_policy_tree.]

## 5. `pt.fit(observed)` auto-select implementation

- [x] 5.1 Implement `src/pytyche/bcf/dispatch.py:fit(observed, *, observed_copy="view", calibration=None, seed=0, **kwargs)` per design.md §`pt.fit(observed, ...) auto-select`.
- [x] 5.2 Internal helper `_dispatch_fit(observed) -> Callable` inspects the EXTRACTED outcome array (per the 3b adapter and `observed.metric`) and `K = len(observed.variants)`, returns the appropriate `fit_*` function reference.
- [x] 5.3 Edge case handling: all-zero Y → `ValueError`; mixed int+float Y → coerce + dispatch; multi-arm Z with binary or continuous Y → `NotImplementedError`.
- [x] 5.4 Re-export `pt.fit` from `src/pytyche/__init__.py`.
- [x] 5.5 Layer 0 / Layer 1 / Layer 3 tests per `l2-analysis-primitives/spec.md` `pt.fit auto-selects the BCF entry point from data shape` scenarios. [15 tests in tests/test_bcf/test_fit_dispatch.py — Layer 0/1 hit `_dispatch_fit` (pure, no MCMC); end-to-end fits assert type-per-shape + pt.fit≡fit_hurdle_bcf bit-identity + pooling pass-through.]

## 6. Analysis methods on result types

- [x] 6.0 Migrate the `pytyche.contracts` analysis types to the v0.2 pinned shapes (new lean `Comparison`/`Decomposition`/`ChannelLift`; `AnalysisResult` to the pinned field set + `posterior` field + `is_calibrated` property, CONTRACT_VERSION 2; `RecommendationSummary` + kw-only NaN-default `expected_value_of_one_more_round`) and rewire `pytyche.calibrate.sbc.calibrate` onto the summary surface per the `calibration-dashboard` MODIFIED delta (field mapping, fixed `ci_level=0.80`, drop the vacuous lift_samples check). [Done; CI-ordering check ALSO dropped from calibrate() — type-level enforcement in `Comparison.__post_init__`; delta amended accordingly. Reviewer: conforms.]
- [x] 6.1 Implement `src/pytyche/analysis/_analyze.py` with the underlying `analyze_joint`, `analyze_continuous`, `analyze_binary` functions. Each takes the posterior + kwargs and returns an `AnalysisResult`. [Landed as ONE `analyze(posterior, ...)` over the metric-native contrast accessor (established 6-II precedent); kwargs = embedded-tree hyperparameters (hypothesized_segments DROPPED, owner decision); decomposition from channel draws w/ opt-out warning; calibrated lift/channel CIs via analysis/_intervals.py.]
- [x] 6.2 Add `analyze` method to each of `HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`. Each delegates to its corresponding `analyze_*` function. [Lazy in-method delegates to the single implementation.]
- [x] 6.3 Implement `src/pytyche/analysis/_policy_tree.py:fit_policy_tree_joint(posterior, **kwargs) -> PolicyTreeResult` and friends. Method on result delegates. K ≥ 3: multiclass labels via the shared best-arm rule on posterior-mean contrasts; control-recommended segments gate on the strongest challenger (per `l2-analysis-primitives` "K ≥ 3 analysis primitives share one best-arm rule"). [Landed as ONE `fit_policy_tree(posterior, ...)` over the metric-native contrast accessor (`analysis/_contrasts.py`) instead of per-type variants — spec-conformant simplification. Rule extraction with fail-loud membership invariant; bootstrap-replicability stability; methods on all three result types.]
- [x] 6.4 Implement `src/pytyche/analysis/_thompson.py:thompson_allocation(posterior, segments, epsilon) -> dict`. Method on result delegates. Per-draw best-arm frequencies with control included; allocation keys are variant names. [Inert iterative floor-clip (owner decision — mixture rejected as exploration leakage); epsilon validated to [0,1]; shared win-frequency + clip pipeline with fit_policy_tree's allocation_map.]
- [x] 6.5 Implement `src/pytyche/analysis/_calibrate.py:apply_calibration(posterior, calibration) -> <same posterior type>`. Method on result delegates. K = 2 only: raise `NotImplementedError` at K ≥ 3 (per-contrast R(p) machinery lands with the L1 calibration-artifact work). [Attach-not-transform: new `calibration` field (V4 snapshot), dataclasses.replace success path, guard cascade observed→regime(metric/n_treatments/pooling)→K≥3; pooling check on hurdle posteriors added (no silent cross-regime reuse); v0.2 correction scope = intervals only, consumed at analyze (6-IV).]
- [x] 6.5a Define `pytyche.calibrate.Calibration` — frozen dataclass wrapping `LayeredCalibrationCorrection` + regime metadata (`metric`, `n_treatments`, `pooling`) + `applies_to(observed)`; re-export as `pt.Calibration`; `apply_calibration` raises `ValueError` on regime mismatch (fires before the K ≥ 3 guard). Per the `l2-analysis-primitives` "Calibration artifact carries the v0.2 minimal contract" requirement. (`from_sweep`/`skip` constructors are L1 scope — NOT here.) [Type + applies_to landed at `src/pytyche/calibrate/artifact.py`; the apply_calibration regime-mismatch ValueError is the method side — asserted when 6.5 lands.]
- [x] 6.6 Reposition `recommendation_summary` from `compare.variants` to `posterior.recommendation_summary()` method while preserving the existing `compare.variants.recommendation_summary` function for backwards compatibility.
- [x] 6.7 Implement `evaluate_against_truth` method per `l2-analysis-primitives/spec.md` `evaluate_against_truth populates sim-mode metrics` scenario. Raises `RuntimeError` in real-data mode (truth is None). [analysis/_truth.py + frozen TruthComparison (exported pytyche.analysis); pooled n×(K−1) RMSE; tree-policy accuracy vs truth best arm; realized-RPV trio from consistent potential-outcome surfaces; missing surfaces → ValueError naming fields.]
- [x] 6.8 Implement capability methods: `has_credible_segments(threshold)`, `has_decomposition()`. `has_decomposition` returns `True` for `HurdleBCFResult`, `False` for binary/continuous. [has_credible_segments = fit_policy_tree(defaults) stability check — deterministic via default bootstrap_seed.]
- [x] 6.9 Layer 0 / Layer 1 / Layer 3 tests per `l2-analysis-primitives/spec.md` `Posterior result types expose canonical analysis methods` scenarios. [Section-6 cumulative: test_contract_types 41 + test_policy_tree 28 + test_thompson 14 + test_apply_calibration 21 + test_recommendation_summary 22 + test_analyze/test_truth_and_capabilities 36 — all red-first.]

## 7. Function-form wrappers + polymorphic `pt.analyze`

- [x] 7.1 Implement top-level wrappers in `src/pytyche/analysis/_functions.py`: `fit_policy_tree(posterior, **kwargs)`, `thompson_allocation(posterior, **kwargs)`, `apply_calibration(posterior, calibration)`, `recommendation_summary(posterior, **kwargs)`, `evaluate_against_truth(posterior, **kwargs)`. Each delegates to the underlying method on `posterior`. [Landed as re-exports of the `pytyche.analysis` impls (the methods are lazy delegates to the SAME objects — function≡method by construction; no third signature copy). Wrong-type TypeError moved into the shared `require_observed` guard, so all five primitives reject non-posteriors uniformly. `_functions.py` hosts only the polymorphic `analyze`.]
- [x] 7.2 Implement `pt.analyze(data, **kwargs)` polymorphic wrapper. `isinstance(data, ObservedExperimentData)` → fit + analyze; otherwise delegate to `data.analyze(**kwargs)`. [`analysis/_functions.py`: observed → lazy-import `bcf.dispatch.fit` (defaults, no kwargs leak), then `.analyze(**kwargs)`; posterior → method; else TypeError naming the four accepted types. Explicit tree-hyperparameter signature.]
- [x] 7.3 Re-export all wrappers from `src/pytyche/__init__.py`. [Six lazy-map rows → `pytyche.analysis`; `recommendation_summary` REPOINTED from the legacy compare.variants producer (stays importable at its module path); `__all__` + TYPE_CHECKING updated.]
- [x] 7.4 Layer 0 tests per `l2-analysis-primitives/spec.md` `Function-form wrappers for analysis primitives` and `pt.analyze is polymorphic over data type` scenarios. [tests/test_analysis/test_functions.py — 11 tests, red-first; delegation pinned by IDENTITY (same function object) + one behavioral smoke, per owner trim of redundant output-equality suites; repoint pin; fresh-interpreter import smoke run manually.]

## 8. Visualization primitives implementation

- [ ] 8.1 Add `matplotlib >= 3.7` and `imageio >= 2.31` (or `Pillow >= 10.0` if using `matplotlib.animation.PillowWriter`) to `pyproject.toml` base dependencies.
- [ ] 8.2 Implement `src/pytyche/viz/__init__.py` with lazy matplotlib import via `__getattr__`.
- [ ] 8.3 Implement `src/pytyche/viz/_cells.py:plot_cells(cells, ax=None) -> Axes`.
- [ ] 8.4 Implement `src/pytyche/viz/_policy_tree.py:plot_policy_tree(tree_policy, ax=None) -> Axes`.
- [ ] 8.5 Implement `src/pytyche/viz/_segments.py:plot_segment_intervals(segments, ax=None) -> Axes`.
- [ ] 8.6 Implement `src/pytyche/viz/_calibration.py:plot_calibration(calibrated_posterior, reference=None, ax=None) -> Axes`.
- [ ] 8.7 Implement `src/pytyche/viz/_gif.py:experiment_evolution_gif(history, output_path, fps=1) -> Path`.
- [ ] 8.8 Layer 0 / smoke render tests per `l2-visualization/spec.md` scenarios. GIF test verifies the produced file is a valid GIF (magic bytes).
- [ ] 8.9 Layer 3 invariant: `pt.viz` is lazily imported — `import pytyche` does not pull `matplotlib` into `sys.modules`.

## 9. L1 tutorial GIF asset commit

- [ ] 9.1 Run `pt.viz.experiment_evolution_gif(exp.history, "docs/_static/evolution.gif")` on the canonical L1 tutorial's three-round demo.
- [ ] 9.2 Commit the GIF as a docs static asset.
- [ ] 9.3 Embed `![evolution](../_static/evolution.gif)` inline in `docs/tutorials/first-adaptive-experiment.md` at the appropriate round-by-round narrative section.

## 10. Verification gate

- [ ] 10.1 Run the canonical four-layer contract suite for `bcf-public-api`. All baselines (binary-arm + K-arm) preserved bit-for-bit. The new MODIFIED requirements (observed field on result types, observed_copy parameter, analysis methods) add new scenarios; all pass.
- [ ] 10.2 Run the L2 analysis-primitives tests (`tests/test_analysis/`). All scenarios from `l2-analysis-primitives/spec.md`, `l2-result-types/spec.md`, `l2-visualization/spec.md` pass.
- [ ] 10.3 Run the canonical L2 tutorial (`docs/tutorials/working-with-the-posterior.md`) end-to-end. Every executable cell produces output of the documented shape.
- [ ] 10.4 Run the L1 tutorial (`docs/tutorials/first-adaptive-experiment.md`) end-to-end with the embedded GIF asset. The GIF renders inline in the docs build.
- [ ] 10.5 Run the standard-tier test suite (`./scripts/run-tests.sh standard`). No regressions outside the L2 surface.

## 11. Documentation publishing

- [ ] 11.1 Run `sphinx-build` locally on `docs/`. Confirm new reference pages render cleanly with no broken cross-references.
- [ ] 11.2 Run the docs frontmatter validator on every modified / created doc; confirm clean.
- [ ] 11.3 Run the docs drift detector against the polished tier; confirm no regressions.
- [ ] 11.4 Bump `last-human-review` on `docs/concepts/result-objects.md`, `docs/tutorials/working-with-the-posterior.md`, and `docs/concepts/glossary.md` once content is hand-reviewed.

## 12. Pre-archive cleanup

- [ ] 12.1 Run `openspec validate pytyche-l2-power-user-api` — confirm clean.
- [ ] 12.2 Run `/opsx:verify pytyche-l2-power-user-api` (or the verify skill manually) — frontmatter validator + drift detector pre-vs-post on the polished tier.
- [ ] 12.3 Confirm Documentation Impact's `unchanged-confirmed` bullets in the proposal still hold post-implementation.
- [ ] 12.4 Update `sequential-experiment-api` design.md and tasks.md to reference the L2 surface by archived-standing-spec name (no longer "pending L2 change"). Include the two handoff notes: (a) restore the L2 tutorial's §4–5 calibration/decision sections to the K = 3 posterior once per-contrast calibration ships (owner-confirmed follow-up; the K = 2 detour is temporary); (b) L2 resolved most of seq-exp-api's "§9.5 decision-theoretic inputs" pending item (`expected_value_of_one_more_round` on RecommendationSummary, `arm_best_probabilities` on DiscoveredSegment) — and L1's `Calibration.from_sweep`/`skip` constructors now build on the L2-shipped `pytyche.calibrate.Calibration` type; (c) propagate the `RecommendationSummary` rename (was `MonitoringRecommendation`; field `AnalysisResult.recommendation`, method `recommendation_summary`, `DecisionThresholds`) into the seq-exp-api artifacts (4 references); (d) hypothesized_segments was DROPPED from L2 analyze (owner decision 2026-06-11) — L1's own hypothesized_segments parameter should build on the declared level-partition design recorded in L2 design.md §"hypothesized_segments dropped".
- [ ] 12.5 Verify the bartz vendor pin is unchanged from the start of this change.
- [ ] 12.6 Bump tutorial `review-state` from `drafting` → `reviewed` once L2 tutorial cells execute cleanly and outputs are pinned.
