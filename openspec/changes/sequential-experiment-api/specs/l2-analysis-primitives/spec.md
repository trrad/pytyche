## MODIFIED Requirements

### Requirement: Calibration artifact carries the v0.2 minimal contract

`apply_calibration(calibration)` consumes a `Calibration` instance; this capability SHALL own the type's v0.2 minimal shape. (Constructor split per owner decision 2026-06-11: the `sequential-experiment-api` change adds only the `skip()` sentinel constructor below; the `from_sweep(name_or_path)` registry constructor, the artifact JSON schema, and the shipped artifact are owned by the parallel calibration-track change.)

`Calibration` SHALL be a frozen dataclass at canonical home `pytyche.calibrate.Calibration`, re-exported as `pt.Calibration`, carrying:

- `correction: LayeredCalibrationCorrection` — the existing layered R(p) + scale-family correction payload (`pytyche.calibrate.layered`)
- Regime metadata identifying what the correction was fitted on: `metric: str`, `n_treatments: int` (the K of the fitted sweep), `pooling: Literal["joint", "independent"]`
- `applies_to(observed: ObservedExperimentData) -> bool` — `True` iff the observed data's regime matches the artifact's metadata (`observed.metric` equals `metric` and `len(observed.variants)` equals `n_treatments`)

`posterior.apply_calibration(calibration)` SHALL raise `ValueError` naming the mismatched dimension(s) when `calibration.applies_to(posterior.observed)` is `False`. The regime check fires before the K ≥ 3 `NotImplementedError` guard is relevant (a K = 2 artifact applied to a K = 3 posterior fails the regime check first).

`Calibration.skip()` SHALL be a classmethod returning the module-level skip sentinel — a singleton signifying "no calibration on-path," consumed by the L1 `pt.sequential_experiment(calibration=...)` parameter (see the `experiment-recommendation` capability for the engine semantics: warn-once + `is_calibrated == False` labeling). The sentinel is NOT a calibration artifact: it carries no correction payload and no regime metadata, and `posterior.apply_calibration(<sentinel>)` SHALL raise `TypeError` stating that skip is a calibration choice, not an artifact. One enforcement point — the fit entry points' `calibration=` kwarg delegates to `apply_calibration`, so the same `TypeError` propagates there.

#### Scenario: Calibration is importable at the canonical path
- **WHEN** `from pytyche.calibrate import Calibration` and `from pytyche import Calibration` are executed in a fresh interpreter
- **THEN** both names resolve to the same frozen dataclass

#### Scenario: applies_to rejects a regime mismatch
- **GIVEN** a `Calibration` fitted at `n_treatments=2` on `metric="revenue_per_visitor"`
- **WHEN** `calibration.applies_to(observed)` is evaluated against a K = 3 `ObservedExperimentData` with the same metric
- **THEN** the return value is `False`
- **AND** against a K = 2 `ObservedExperimentData` with the same metric, the return value is `True`

#### Scenario: apply_calibration raises ValueError on regime mismatch
- **GIVEN** a K = 2 posterior fit on `metric="conversion_rate"` and a `Calibration` fitted on `metric="revenue_per_visitor"` at `n_treatments=2`
- **WHEN** `posterior.apply_calibration(calibration)` is called
- **THEN** `ValueError` is raised naming the mismatched metric

#### Scenario: skip returns the singleton sentinel
- **WHEN** `a = pt.Calibration.skip()` and `b = pt.Calibration.skip()` are evaluated
- **THEN** `a is b` (one module-level sentinel, stable across calls)
- **AND** the sentinel carries no `correction` payload and no regime metadata

#### Scenario: apply_calibration rejects the skip sentinel
- **GIVEN** any posterior result type
- **WHEN** `posterior.apply_calibration(pt.Calibration.skip())` is called
- **THEN** `TypeError` is raised stating that skip is a calibration choice, not an artifact

### Requirement: Posterior result types expose canonical analysis methods

Every posterior result type (`HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`) SHALL expose the following analysis methods:

- `analyze(**kwargs) -> AnalysisResult` — kwargs forward to the embedded policy-tree fit (`max_depth`, `min_segment_share`, `n_bootstrap`, `bootstrap_seed`). Hypothesis-declared segmentation is NOT an L2 `analyze` parameter: declared segments are analyzed compositionally via `recommendation_summary(treatment, segment=...)` / `thompson_allocation(segments=[...])` with caller-constructed rules. The PM-facing hypothesized-segments convenience was subsequently dropped from the L1 v0.2 constructor as well (owner decision 2026-06-11) — it ships as a follow-up change building on the declared level-partition design recorded in the archived `pytyche-l2-power-user-api` design.md.
- `fit_policy_tree(max_depth=3, min_segment_share=0.10, **kwargs) -> PolicyTreeResult`
- `thompson_allocation(segments, epsilon=0.02) -> dict[int, dict[str, float]]` — `epsilon` is the internal Thompson safety-net floor (`ε/K` per active treatment in the per-leaf allocation). It is NOT the user-facing controls-retention dial; controls retention is `min_control_weight` / `min_explore_weight` at the L1 `pt.sequential_experiment` surface. Documented here for transparency; rarely worth overriding. See `api-design-notes` §11 three-layer reconciliation.
- `apply_calibration(calibration: Calibration) -> <same result type>` (returns new instance with calibration applied)
- `recommendation_summary(treatment: str, segment: DiscoveredSegment | None = None) -> RecommendationSummary` — `segment=None` computes the global (all-visitors) snapshot for that treatment's contrast; passing a `DiscoveredSegment` restricts the computation to the segment's members
- `evaluate_against_truth(tree: PolicyTreeResult, truth: CalibrationTruth) -> TruthComparison` (sim-mode only)

These methods SHALL be polymorphic across the three result types — each implementation does the right thing for its posterior shape (continuous, binary, hurdle), returning the same return-type contract.

The methods SHALL reach into `self.observed` for the inputs they need, through the same extraction adapter the fit entry points use (`bcf-public-api`: "Observed-data extraction at the fit boundary is deterministic and pinned") — `X`/`feature_names` for tree routing, variant order for treatment naming, the reserved propensity columns where applicable — so fit-time and analysis-time encodings cannot drift. No method takes `observed` as an explicit argument.

#### Scenario: analyze returns AnalysisResult from any posterior type
- **GIVEN** a posterior of any of the three result types (`HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`)
- **WHEN** `posterior.analyze()` is called
- **THEN** the returned object is an `AnalysisResult` instance
- **AND** `analysis.segments` is a `list[DiscoveredSegment]`
- **AND** `analysis.recommendation` is a `RecommendationSummary`
- **AND** `analysis.cate_per_visitor` is populated when HTE estimation ran

#### Scenario: fit_policy_tree defaults match the L1 surface
- **WHEN** `inspect.signature(HurdleBCFResult.fit_policy_tree).parameters` is inspected
- **THEN** `max_depth` has default `3` (matches L1's `pt.sequential_experiment(max_segment_depth=3)`)
- **AND** `min_segment_share` has default `0.10` (matches L1's `pt.sequential_experiment(min_segment_share=0.10)`)
- **AND** `n_bootstrap` has default `50` (matches the `stability_score` bootstrap default in `l2-result-types`)

#### Scenario: fit_policy_tree returns PolicyTreeResult
- **GIVEN** a `HurdleBCFResult` posterior
- **WHEN** `posterior.fit_policy_tree(max_depth=3, min_segment_share=0.10)` is called
- **THEN** the returned object is a `PolicyTreeResult` instance
- **AND** `result.tree` is a `sklearn.tree.DecisionTreeClassifier`
- **AND** `result.segments` is a non-empty `list[DiscoveredSegment]`
- **AND** `result.allocation_map` is a dict mapping each leaf id to a per-treatment weight dict
- **AND** every leaf's weight dict sums to 1.0 within `1e-6`

#### Scenario: thompson_allocation ε-clip floor holds
- **GIVEN** a posterior + segment list + `epsilon=0.05`
- **WHEN** `posterior.thompson_allocation(segments=segments, epsilon=0.05)` is called
- **THEN** the returned dict's per-segment per-treatment allocations are all ≥ `0.05 / K` where K is the count of active treatments
- **AND** each segment's allocations sum to 1.0 within `1e-6`

#### Scenario: apply_calibration returns new posterior of same type
- **GIVEN** a `HurdleBCFResult` posterior + a `Calibration` instance
- **WHEN** `posterior.apply_calibration(calibration)` is called
- **THEN** the returned object is a `HurdleBCFResult` instance distinct from the original (`returned is not posterior`)
- **AND** `returned.observed is posterior.observed` (shared view; no re-cloning)
- **AND** the calibrated posterior carries the same observed-stashing semantics as the original

#### Scenario: recommendation_summary returns RecommendationSummary
- **GIVEN** a posterior + a treatment name + a `DiscoveredSegment`
- **WHEN** `posterior.recommendation_summary(treatment="low_promo", segment=seg)` is called
- **THEN** the returned object is a `RecommendationSummary` with fields `decision`, `expected_loss_comparison`, `probability_positive`, `probability_better`, `probability_harmful`, `expected_loss_baseline`, `thresholds`

#### Scenario: recommendation_summary with segment=None is the global snapshot
- **GIVEN** a posterior and a treatment name
- **WHEN** `posterior.recommendation_summary(treatment="low_promo")` is called (segment omitted, default `None`)
- **THEN** the returned `RecommendationSummary` is computed over ALL visitors' contrast samples for that treatment (no segment restriction)
- **AND** for the best challenger (largest global posterior-mean contrast), the result equals `posterior.analyze().recommendation` field-for-field (the `AnalysisResult` global snapshot is this same computation)

#### Scenario: evaluate_against_truth populates sim-mode metrics
- **GIVEN** a posterior + a `PolicyTreeResult` + a `CalibrationTruth`
- **WHEN** `posterior.evaluate_against_truth(tree=tree, truth=truth)` is called
- **THEN** the returned object is a `TruthComparison` with non-None `cate_rmse`, `policy_accuracy`, `oracle_gap_rpv`, `rpv_policy`, `rpv_uniform`, `rpv_oracle` fields
