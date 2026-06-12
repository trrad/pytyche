## Why

The sequential adaptive-experiment surface (`pt.sequential_experiment`, shipping in the parallel `sequential-experiment-api` change) is the babysat operator workflow — operators iterate rounds and ship the recommendation engine's proposals. Internally the engine fits the BCF, builds a policy tree, computes per-segment Thompson allocations, applies calibration, and runs the graduation rule. As drafted, those analysis steps are internal to the recommendation engine; the only public way to reach a posterior fit is `pt.fit_joint_hurdle_bcf`, and what you can do with the result downstream is "nothing exposed."

Power users — data scientists doing post-hoc analysis on a finished experiment, methodology researchers comparing alternative segmentations or decision rules, custom integrations whose experiment platform doesn't match the cell pattern — need the analysis primitives as public surface. This change publishes them.

Two forcing-function docs anchor the design:

- `docs/concepts/result-objects.md` — the three result types (`HurdleBCFResult` raw posterior, `AnalysisResult` derived analysis, `Experiment` sequential-round wrapper), their access patterns, and the stash-observed-on-posterior semantics
- `docs/tutorials/working-with-the-posterior.md` — a scenario-driven walkthrough where a data scientist re-derives segmentation, allocation, and decision-rule outputs from a finished experiment's posterior fit (calibration cut at owner review 2026-06-11 — its walkthrough lives in `calibrate-then-trust.md` once K≥3 calibration ships e2e)

The change also lands closely related additions that the doc-first drafting surfaced:

- `pt.fit(observed, ...)` — auto-selecting fit entry point that dispatches on data shape (Y dtype + values, Z cardinality) to the appropriate BCF flavor. Removes the need to know whether your outcome is binary, continuous, or hurdle before calling.
- Stash-observed-on-posterior: `HurdleBCFResult.observed: ObservedExperimentData` field carrying the input data the posterior was fit on, with `observed_copy: Literal["view", "deep", "ref"]` parameter controlling stash semantics. Downstream analysis methods reach into `posterior.observed` for what they need.
- Method-canonical analysis surface: each result type carries methods (`posterior.analyze`, `posterior.fit_policy_tree`, etc.); top-level `pt.*` functions are thin delegates. Polymorphism through Python's standard method dispatch means `ContinuousBCFResult.analyze` / `BinaryBCFResult.analyze` / `HurdleBCFResult.analyze` each do the right thing for their posterior shape.
- A `pt.viz.*` namespace for the canonical visualization primitives (cells, policy trees, segment intervals, calibration overlays, experiment-evolution GIFs).

## What Changes

**New auto-selecting fit entry point.**

- **NEW** `pt.fit(observed, *, observed_copy="view", calibration=None, seed=0, **kwargs)` — dispatches on data shape to return the appropriate posterior result type. Binary Y → `BinaryBCFResult`. Continuous Y → `ContinuousBCFResult`. Zero-inflated Y (`> 0` density + zero mass) → `HurdleBCFResult`. Z cardinality is carried through to the dispatched hurdle fit (K=2 binary-arm and K≥3 multi-arm are both handled by the unified `fit_hurdle_bcf`). Existing explicit `pt.fit_continuous_bcf` / `pt.fit_binary_bcf` / `pt.fit_hurdle_bcf` entry points stay as the explicit forms.

**Hurdle-fit unification.**

- **MODIFIED** `pt.fit_hurdle_bcf(observed, *, pooling: Literal["joint", "independent"] = "joint", ...)` — folds the prior `fit_joint_hurdle_bcf` (now `pooling="joint"`, the canonical shared-tree fit) and the prior `fit_hurdle_bcf` independent two-stage composer (now `pooling="independent"`, for cases where conversion and severity have genuinely different drivers) under one signature. Both modes return a `HurdleBCFResult` with a `pooling: Literal["joint", "independent"]` field. The previously-public `pt.fit_joint_hurdle_bcf` is removed from the public surface; internal call sites (`target/sequential.py`, `scripts/calibration_sweep_v2.py`) migrate to `fit_hurdle_bcf` (default pooling="joint"). The `BASELINE_JOINT_SINGLE` and `BASELINE_HURDLE` regression fingerprints are preserved bit-for-bit under their respective pooling modes.

- **MODIFIED** Result type renames (drop the `GPU` qualifier — implementation detail, not contract):
  - `JointGPUBCFResult` → `HurdleBCFResult` (also carries both pooling modes)
  - `BinaryGPUBCFResult` → `BinaryBCFResult`
  - `ContinuousGPUBCFResult` → `ContinuousBCFResult`

**Method-canonical analysis surface on result types.**

- **NEW** `posterior.analyze(...) -> AnalysisResult` — derives comparisons, the recommendation summary, discovered segments, per-visitor CATEs. Available on `HurdleBCFResult` / `ContinuousBCFResult` / `BinaryBCFResult` with shape-appropriate behavior.
- **NEW** `posterior.fit_policy_tree(max_depth=3, min_segment_share=0.10, ...) -> PolicyTreeResult` — sklearn-backed segmentation fit on the per-visitor CATEs, with per-leaf Thompson allocation and stability scoring.
- **NEW** `posterior.thompson_allocation(segments, epsilon=0.02) -> dict[int, dict[str, float]]` — per-segment per-treatment allocation from the joint posterior with ε-clip floor.
- **NEW** `posterior.apply_calibration(calibration) -> <same posterior type>` — returns a new posterior with the per-segment R(p) recalibration and scale-family correction applied.
- **NEW** `posterior.recommendation_summary(treatment, segment) -> RecommendationSummary` — the 5-threshold SHIP/STOP/CONTINUE decision for a single (treatment, segment) pair. Repositioned from `compare.variants` as a method on the posterior; the `compare.variants.recommendation_summary` function remains importable.
- **NEW** `posterior.evaluate_against_truth(tree, truth) -> TruthComparison` — sim-mode evaluation (CATE RMSE, policy accuracy, oracle gap RPV). Raises `RuntimeError` in real-data mode (no truth available).
- **NEW** Capability methods on result types: `posterior.has_credible_segments(threshold=0.80) -> bool`, `posterior.has_decomposition() -> bool`. Pure getters; no state mutation.

**Function-form wrappers (thin delegates).**

- **NEW** `pt.fit_policy_tree(posterior, ...)`, `pt.thompson_allocation(posterior, ...)`, `pt.apply_calibration(posterior, calibration)`, `pt.recommendation_summary(posterior, ...)`, `pt.evaluate_against_truth(posterior, ...)` — top-level wrappers delegating to the result-type methods. Documented as alternates to the canonical method form for callers who prefer functional style. Posterior-only — these primitives are for re-derivation from an existing fit; implicit re-fit on every call would be a footgun for the canonical sweep-over-alternatives workflow.

- **NEW** `pt.analyze(data, ...)` — polymorphic entry point. Dispatches on the first argument's type. Given `ObservedExperimentData`, runs `pt.fit(observed)` then calls `.analyze()` on the result and returns the `AnalysisResult` (one-shot fit-and-analyze for users who haven't fit yet). Given a posterior result type (`HurdleBCFResult`, `BinaryBCFResult`, `ContinuousBCFResult`), delegates to `posterior.analyze()` (function-form wrapper for callers who prefer functional style). Either form returns the same `AnalysisResult` shape.

**Stash-observed-on-posterior.**

- **MODIFIED** `HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult` gain `observed: ObservedExperimentData` field carrying the input data the fit consumed. Downstream analysis methods reach into `posterior.observed` for X, treatments, propensity, etc. — the caller passes observed once at fit time and never again.
- **MODIFIED** All shipped fit entry points (`pt.fit`, `pt.fit_continuous_bcf`, `pt.fit_binary_bcf`, `pt.fit_hurdle_bcf`) gain `observed_copy: Literal["view", "deep", "ref"] = "view"` parameter:
  - `"view"` (default): shallow dataclass clone with numpy arrays as read-only views; cheap; protects against pytyche-side mutation; doesn't shield from caller-side mutation of the original `observed` handle
  - `"deep"`: full deep copy; doubles memory for input data; bit-stable forever
  - `"ref"`: holds `posterior.observed is observed` directly with no view wrappers; rarely worth using

**New result types.**

- **NEW** `PolicyTreeResult` — frozen dataclass returned by `fit_policy_tree`. Carries the fitted sklearn `DecisionTreeClassifier`, the list of `DiscoveredSegment` instances per leaf, the per-leaf `allocation_map`, and stability scores. Tree data model details (sklearn wrapper vs framework-agnostic rule-list export, serialization format) are pinned in design.md.

**Modified types.**

- **MODIFIED** `DiscoveredSegment` (in `pytyche.contracts`) — shape pinned by spec scenarios: `rule: SegmentRule`, `gate_estimate: float`, `gate_ci: tuple[float, float]`, `stability_score: float`, `population_share: float`, `id: int`. Current contracts.py definition is implicit; this change pins the contract via the bcf-public-api delta.

**Visualization primitives.**

- **NEW** `pt.viz.plot_cells(cells, ax=None)` — single-round cell-structure stacked-bar showing per-cell weight share.
- **NEW** `pt.viz.plot_policy_tree(tree_policy, ax=None)` — sklearn tree visualization with per-leaf Thompson allocation overlay.
- **NEW** `pt.viz.plot_segment_intervals(segments, ax=None)` — forest plot of segment-level GATE point estimates with 90% credible intervals.
- **NEW** `pt.viz.plot_calibration(calibrated_posterior, reference=None, ax=None)` — R(p) curve before-and-after the calibration correction.
- **NEW** `pt.viz.experiment_evolution_gif(history, output_path, fps=1)` — bakes a multi-round GIF of cell-structure and policy-tree evolution; embedded in the L1 tutorial as a static asset.

**Documentation surface.**

- **NEW** `docs/concepts/result-objects.md` (already drafted) — type hierarchy, access patterns, observed-stashing semantics
- **NEW** `docs/tutorials/working-with-the-posterior.md` (already drafted) — scenario-driven analysis-primitives walkthrough
- **NEW** `docs/how-to/build-your-own-decision-rule.md` — extended `GraduationRule` protocol how-to (stub during this change; populated by a follow-up)
- **NEW** `docs/how-to/single-round-analysis.md` — observed-data-without-sequential-machinery how-to (stub during this change)
- **NEW** Reference pages under `docs/reference/` for the new types and viz primitives (autodoc-driven)

## Capabilities

### New Capabilities

- `l2-analysis-primitives`: the method-canonical analysis surface on result types (`.analyze`, `.fit_policy_tree`, `.thompson_allocation`, `.apply_calibration`, `.recommendation_summary`, `.evaluate_against_truth`), the capability-detection methods (`.has_credible_segments`, `.has_decomposition`), the polymorphism contract across result types, the function-form wrappers (`pt.analyze` etc.), and the `pt.fit(observed, ...)` auto-selecting entry point.

- `l2-result-types`: the `PolicyTreeResult` shape and tree data model, the stash-observed-on-posterior contract (`posterior.observed` field semantics, `observed_copy` parameter behavior, propagation through `apply_calibration` and other derivations), and the `DiscoveredSegment` field-shape pinning.

- `l2-visualization`: the `pt.viz.*` namespace with the five canonical primitives (cells, policy trees, segment intervals, calibration overlays, experiment-evolution GIFs), matplotlib + imageio dependencies, and the tutorial GIF asset commit workflow.

### Modified Capabilities

- `bcf-public-api`: the existing locked spec for `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, `fit_joint_hurdle_bcf`. This change:
  - Folds `fit_joint_hurdle_bcf` into `fit_hurdle_bcf` via the `pooling` kwarg (default `"joint"`)
  - Renames the three result types to drop the `GPU` qualifier (HurdleBCFResult, BinaryBCFResult, ContinuousBCFResult)
  - Adds:
  - The `pt.fit(observed, ...)` auto-selecting entry point and the `pooling` kwarg on `fit_hurdle_bcf`
  - The `observed: ObservedExperimentData` field on all three result types
  - The `observed_copy` parameter on every fit entry point
  - The analysis-method contracts on each result type (so `posterior.analyze` is part of the locked surface, not just a convenience)
  - The `DiscoveredSegment` field-shape pinning
  - The `RecommendationSummary` repositioning as a method on result types

## Documentation Impact

- docs/concepts/result-objects.md: create — load-bearing concept doc; type hierarchy + access patterns + observed-stashing semantics. Already drafted; `last-human-review` bumps as the spec matures.
- docs/tutorials/working-with-the-posterior.md: create — scenario-driven analysis-primitives walkthrough. Already drafted; verification flips `nb_execution_mode` from `off` to `auto` as part of this change's tasks.
- docs/concepts/glossary.md: update — entries for new terms (`pt.fit`, `PolicyTreeResult`, observed stashing, analysis methods on result types, viz primitives). Existing entries reference these implicitly via the L1 surface; this change pins the canonical definitions.
- docs/concepts/sequential-targeting.md: update — describes the sequential machinery in terms of the analysis primitives it composes. Cross-reference to result-objects.md.
- docs/how-to/build-your-own-decision-rule.md: create (stub) — `GraduationRule` protocol extension how-to; full content is a follow-up.
- docs/how-to/single-round-analysis.md: create (stub) — observed-data-without-sequential-machinery how-to; full content is a follow-up.
- docs/reference/pytyche.fit.md, docs/reference/pytyche.HurdleBCFResult.md, docs/reference/pytyche.PolicyTreeResult.md, docs/reference/pytyche.viz.md: create — autodoc-driven reference pages for the new public surface.
- docs/reference/pytyche.bcf.{continuous,binary,hurdle.compose,hurdle.model}.md: update — extend docstrings to cover `observed_copy` parameter and the analysis-method contracts on result types.

## Impact

**Code.**

- New module `src/pytyche/analysis/` containing the analysis primitives (`fit_policy_tree`, `thompson_allocation`, `apply_calibration`, `analyze`, `evaluate_against_truth`). Method implementations on `HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult` delegate to these.
- New module `src/pytyche/viz/` containing the five viz primitives. Matplotlib + imageio dependencies added to `pyproject.toml` base.
- `src/pytyche/__init__.py` re-exports `pt.fit`, `pt.analyze`, `pt.fit_policy_tree`, `pt.thompson_allocation`, `pt.apply_calibration`, `pt.recommendation_summary`, `pt.evaluate_against_truth`, `pt.viz` (namespace), `PolicyTreeResult`, and the function-form wrappers.
- `src/pytyche/bcf/config.py` result dataclasses gain `observed: ObservedExperimentData` field; existing field inventory preserved.
- `src/pytyche/bcf/{continuous,binary,hurdle/{compose,model}}.py` fit functions gain `observed_copy` parameter; the stash-on-posterior logic implemented as a small `_freeze_observed` helper.
- `src/pytyche/contracts.py` — `DiscoveredSegment` docstring updated; field set unchanged.

**Tests.**

- New `tests/test_analysis/` package with:
  - Layer 0 contract tests: each public method has a signature scenario; each new top-level function has a signature scenario; viz primitives have signature + smoke-render tests
  - Layer 1 pure-math tests: `fit_policy_tree` on a hand-constructed CATE array; `thompson_allocation` ε-clip floor and normalization invariants; `apply_calibration` R(p) inversion
  - Layer 3 invariant tests: method polymorphism across result types; observed-stashing read-only-view enforcement (every visitors-DataFrame column's backing array on `posterior.observed` is non-writeable)
  - Polymorphism smoke: `ContinuousBCFResult.analyze`, `BinaryBCFResult.analyze`, `HurdleBCFResult.analyze` each return AnalysisResult of correct shape
- Tutorial cell tests: `docs/tutorials/working-with-the-posterior.md` runs end-to-end on the standard-tier CI variant of `clustered_realistic`; each tutorial cell maps to at least one spec scenario

**Dependencies.**

- Depends on `bartz-interface-migration` (archived first; the BCF kernels use the enum interface).
- Depends on `multi-arm-joint-hurdle-bcf` (archived first; ships the K-arm `HurdleBCFResult` shape that the methods operate on).
- Required-alongside `sequential-experiment-api`: the L1 surface consumes these primitives via the recommendation engine. Implementation order: this change before the L1 implementation begins.

**Out of scope.**

- L1 sequential surface (`pt.sequential_experiment`, `Cell`, `Policy`, etc.). Provided by `sequential-experiment-api`.
- Power simulation / design-space sweep (`pt.power`, `pt.design.sweep`). v0.2.x or v0.3+.
- Interactive d3 visualization port from tyche-old. Static matplotlib + GIF only in v0.2; interactive layer is v0.3+.
- Sister libraries / SDKs for serving-platform integration (feature-repository, segment-repository, assignment-engine surfaces). v1 territory.
- Smart `Calibration.auto()` default resolution. Tracked separately in `sequential-experiment-api` design.md; revisit once production sweeps and sampler-stack maturation land.
- Variance-forest heteroscedasticity extension. v0.3+ candidate.
- Custom tree implementations beyond sklearn `DecisionTreeClassifier`. Framework-agnostic rule-list export and pytyche-wrapper alternatives discussed in design.md; v0.2 ships sklearn-backed.
- Persistence / serialization of posterior + observed. Affects observed-stashing strategy if shipped (would need a "strip-observed-on-save" path); v0.2 has no persistence surface.
