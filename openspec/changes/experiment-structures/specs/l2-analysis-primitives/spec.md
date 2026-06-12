# l2-analysis-primitives (delta)

## ADDED Requirements

### Requirement: segment_evor prices the per-segment value of one more round

The library SHALL expose `segment_evor(posterior, segments, n_next) ->
dict[int, float]`: for each segment, the closed-form preposterior EVSI
of the segment's leader-vs-runner-up contrast — the same
`s·(φ(z) − z·Φ(−z))` form as `recommendation_summary`'s
`expected_value_of_one_more_round`, applied to the top-2 arms by
posterior-mean contrast within the segment — expressed per visitor at a
hypothesized next-round segment size (`n_next` as a scalar applied to
every segment, or a per-segment-id dict). Values are ≥ 0 and keyed by
segment id. The function SHALL raise on `posterior.observed is None`
and on segments whose rules match zero visitors, matching
`recommendation_summary`'s contract. Single-arm segments (K = 1 after
drops) price at 0.0.

#### Scenario: near-tie over a negligible margin prices near zero

- **GIVEN** a posterior where a segment's top-2 arms have
  posterior-mean contrasts differing by far less than the metric's
  decision tolerance and small contrast spread
- **WHEN** `segment_evor(posterior, segments, n_next=50_000)` is called
- **THEN** that segment's value is below the spread-scaled tolerance
  (resolving the tie is worth ≈ nothing)

#### Scenario: wide uncertain margin prices high

- **GIVEN** a segment whose top-2 contrast difference is large relative
  to tolerance but with posterior spread of the same order
- **WHEN** `segment_evor` is called
- **THEN** that segment's value strictly exceeds the near-tie
  segment's value from the prior scenario

#### Scenario: keyed and validated like the sibling primitives

- **GIVEN** a posterior with observed data and a fitted tree's segments
- **WHEN** `segment_evor(posterior, tree.segments, n_next=10_000)` is
  called
- **THEN** the returned dict's keys equal `{seg.id for seg in
  tree.segments}` and every value is ≥ 0.0
- **AND** calling with a posterior lacking observed data raises
  `ValueError`

## MODIFIED Requirements

### Requirement: Posterior result types expose canonical analysis methods

Every posterior result type (`HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`) SHALL expose the following analysis methods:

- `analyze(**kwargs) -> AnalysisResult` — kwargs forward to the embedded policy-tree fit (`max_depth`, `min_segment_share`, `n_bootstrap`, `bootstrap_seed`). Hypothesis-declared segmentation is NOT an L2 `analyze` parameter: declared segments are analyzed compositionally via `recommendation_summary(treatment, segment=...)` / `thompson_allocation(segments=[...])` with caller-constructed rules; the PM-facing hypothesized-segments convenience ships with the L1 surface (owner decision, 2026-06-11 — see design.md).
- `fit_policy_tree(max_depth=3, min_segment_share=0.10, allocation_epsilon=0.02, **kwargs) -> PolicyTreeResult` — `allocation_epsilon` is the ε-clip floor baked into the returned `allocation_map`'s per-leaf Thompson weights (formerly a module constant; exposed so experiment structures for which the floor is load-bearing — e.g. single-cell batched Thompson, where it is the identification/drift guarantee — can set it; default unchanged).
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
- **AND** `allocation_epsilon` has default `0.02` (matches `thompson_allocation`'s `epsilon` default)

#### Scenario: fit_policy_tree returns PolicyTreeResult
- **GIVEN** a `HurdleBCFResult` posterior
- **WHEN** `posterior.fit_policy_tree(max_depth=3, min_segment_share=0.10)` is called
- **THEN** the returned object is a `PolicyTreeResult` instance
- **AND** `result.tree` is a `sklearn.tree.DecisionTreeClassifier`
- **AND** `result.segments` is a non-empty `list[DiscoveredSegment]`
- **AND** `result.allocation_map` is a dict mapping each leaf id to a per-treatment weight dict
- **AND** every leaf's weight dict sums to 1.0 within `1e-6`

#### Scenario: fit_policy_tree allocation_epsilon flows into the allocation map
- **GIVEN** a `HurdleBCFResult` posterior
- **WHEN** `posterior.fit_policy_tree(allocation_epsilon=0.10)` is called
- **THEN** every leaf's allocation weights are all ≥ `0.10 / K` (K = arm count, control included)
- **AND** calling with `allocation_epsilon=0.0` returns raw win frequencies verbatim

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
