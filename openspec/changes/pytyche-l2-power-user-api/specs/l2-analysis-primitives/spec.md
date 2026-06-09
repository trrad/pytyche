## ADDED Requirements

### Requirement: pt.fit auto-selects the BCF entry point from data shape

`pt.fit(observed, *, observed_copy="view", calibration=None, seed=0, **kwargs)` SHALL inspect `observed.Y` dtype + value distribution and `observed.Z` cardinality, dispatch to one of three underlying BCF fit functions (`fit_binary_bcf`, `fit_continuous_bcf`, or `fit_hurdle_bcf`), and return the corresponding posterior result type (`BinaryBCFResult`, `ContinuousBCFResult`, or `HurdleBCFResult`). The dispatch SHALL be deterministic: the same `observed` always selects the same fit function.

Selection rules:

- `observed.Y` consists entirely of values in `{0, 1}` → binary outcome → `fit_binary_bcf`
- `observed.Y` is continuous (float dtype, fewer than 30% zero entries) → continuous outcome → `fit_continuous_bcf`
- `observed.Y` is zero-inflated (float dtype, at least 30% zero entries with positive density on the non-zero tail) → hurdle outcome → `fit_hurdle_bcf` (at any K, including K=2; pooling defaults to `"joint"` — the canonical shared-tree fit)

The hurdle dispatch passes through `pooling="joint"` by default. Users who want the independent two-stage variant call `pt.fit_hurdle_bcf(observed, pooling="independent")` directly, OR pass `pooling="independent"` as a `**kwargs` argument to `pt.fit(observed, pooling="independent")` (the kwarg forwards verbatim per the kwargs-forwarding requirement below). See `bcf-public-api` capability — "fit_hurdle_bcf accepts pooling kwarg with default 'joint'" — for the unified signature and when each mode is appropriate.

Edge cases:

- All-zero `Y` SHALL raise `ValueError` with a message naming both binary and hurdle interpretations.
- Mixed int + float in `Y` SHALL be coerced to float and dispatched as continuous unless the zero-inflation threshold (≥ 30% zeros) triggers hurdle dispatch.
- Multi-arm `Z` with binary or continuous `Y` SHALL raise `NotImplementedError` referencing `multi-arm-joint-hurdle-bcf` (which ships only multi-arm joint hurdle BCF for v0.2).

The 30% zero-density threshold is a semi-reasonable starting point pending empirical tuning — generous enough to capture e-commerce revenue distributions, conservative enough to keep non-hurdle continuous data on the continuous path. Roadmap candidate: expose as a `hurdle_threshold` kwarg if user feedback warrants tunability.

#### Scenario: Binary outcome dispatches to fit_binary_bcf
- **GIVEN** an `ObservedExperimentData` with `Y` containing only `0` and `1` values, `Z` binary
- **WHEN** `pt.fit(observed)` is called
- **THEN** the returned object is a `BinaryBCFResult` instance
- **AND** the underlying call was equivalent to `pt.fit_binary_bcf(observed, ...)`

#### Scenario: Continuous outcome dispatches to fit_continuous_bcf
- **GIVEN** an `ObservedExperimentData` with `Y` of float dtype, < 30% zero entries, `Z` binary
- **WHEN** `pt.fit(observed)` is called
- **THEN** the returned object is a `ContinuousBCFResult` instance

#### Scenario: Zero-inflated outcome at K=2 dispatches to fit_hurdle_bcf with pooling="joint"
- **GIVEN** an `ObservedExperimentData` with `Y` of float dtype, ≥ 30% zero entries + positive non-zero tail, `Z` binary
- **WHEN** `pt.fit(observed)` is called
- **THEN** the returned object is a `HurdleBCFResult` instance
- **AND** the underlying call was equivalent to `pt.fit_hurdle_bcf(observed, pooling="joint", ...)` (the default `pooling` kwarg)
- **AND** the returned `HurdleBCFResult.pooling` is `"joint"`

#### Scenario: pooling kwarg flows through pt.fit to fit_hurdle_bcf
- **GIVEN** an `ObservedExperimentData` that dispatches to `fit_hurdle_bcf`
- **WHEN** `pt.fit(observed, pooling="independent")` is called
- **THEN** the underlying call is `fit_hurdle_bcf(observed, pooling="independent", ...)` (kwarg forwards verbatim per the kwargs-forwarding requirement)
- **AND** the returned `HurdleBCFResult.pooling` is `"independent"`

#### Scenario: Multi-arm zero-inflated outcome dispatches to fit_hurdle_bcf with pooling="joint"
- **GIVEN** an `ObservedExperimentData` with hurdle-shape `Y` and `Z` cardinality K=3
- **WHEN** `pt.fit(observed)` is called
- **THEN** the returned object is a `HurdleBCFResult` instance with K-arm shapes
- **AND** the underlying call was equivalent to `pt.fit_hurdle_bcf(observed, pooling="joint", ...)`

#### Scenario: All-zero Y raises ValueError
- **GIVEN** an `ObservedExperimentData` with `Y` all-zero
- **WHEN** `pt.fit(observed)` is called
- **THEN** `ValueError` is raised with a message mentioning both `binary` and `hurdle`

#### Scenario: Multi-arm with binary Y raises NotImplementedError
- **GIVEN** an `ObservedExperimentData` with `Y` binary and `Z` cardinality K=3
- **WHEN** `pt.fit(observed)` is called
- **THEN** `NotImplementedError` is raised with a message referencing `multi-arm-joint-hurdle-bcf`

#### Scenario: kwargs forward verbatim to the dispatched fit function
- **GIVEN** an `ObservedExperimentData` that dispatches to `fit_hurdle_bcf` per the rules above
- **WHEN** `pt.fit(observed, num_chains=4, num_mcmc=2000)` is called
- **THEN** the underlying call is `fit_hurdle_bcf(observed, observed_copy="view", calibration=None, seed=0, num_chains=4, num_mcmc=2000)`
- **AND** the returned posterior reflects the four-chain, 2000-iteration fit

#### Scenario: kwargs collisions with pt.fit's own arguments raise TypeError
- **WHEN** `pt.fit(observed, observed_copy="deep", seed=0)` is called and the caller passes any of `observed_copy`, `calibration`, or `seed` a second time via `**kwargs` (e.g., `pt.fit(observed, observed_copy="deep", **{"observed_copy": "ref"})`)
- **THEN** `TypeError` is raised with a message naming the conflicting parameter (the standard Python TypeError for duplicate keyword arguments)

#### Scenario: Empty kwargs uses defaults
- **WHEN** `pt.fit(observed)` is called with no kwargs beyond the keyword-only contract args
- **THEN** the underlying fit function is invoked with `observed_copy="view"`, `calibration=None`, `seed=0` and no further kwargs (the dispatched fit's own defaults apply throughout)

### Requirement: Posterior result types expose canonical analysis methods

Every posterior result type (`HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`) SHALL expose the following analysis methods:

- `analyze(hypothesized_segments=None, **kwargs) -> AnalysisResult`
- `fit_policy_tree(max_depth=3, min_segment_share=0.10, **kwargs) -> PolicyTreeResult`
- `thompson_allocation(segments, epsilon=0.02) -> dict[int, dict[str, float]]` — `epsilon` is the internal Thompson safety-net floor (`ε/K` per active treatment in the per-leaf allocation). It is NOT the user-facing controls-retention dial; controls retention is `min_control_weight` / `min_explore_weight` at the L1 `pt.sequential_experiment` surface. Documented here for transparency; rarely worth overriding. See `api-design-notes` §11 three-layer reconciliation.
- `apply_calibration(calibration: Calibration) -> <same result type>` (returns new instance with calibration applied)
- `monitoring_recommendation(treatment: str, segment: DiscoveredSegment) -> MonitoringRecommendation`
- `evaluate_against_truth(tree: PolicyTreeResult, truth: CalibrationTruth) -> TruthComparison` (sim-mode only)

These methods SHALL be polymorphic across the three result types — each implementation does the right thing for its posterior shape (continuous, binary, hurdle), returning the same return-type contract.

The methods SHALL reach into `self.observed` for the input arrays they need (X for tree routing, treatments / propensity for IPW where applicable). No method takes `observed` as an explicit argument.

#### Scenario: analyze returns AnalysisResult from any posterior type
- **GIVEN** a posterior of any of the three result types (`HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`)
- **WHEN** `posterior.analyze(hypothesized_segments=["device_type"])` is called
- **THEN** the returned object is an `AnalysisResult` instance
- **AND** `analysis.segments` is a `list[DiscoveredSegment]`
- **AND** `analysis.monitoring` is a `MonitoringRecommendation`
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

#### Scenario: monitoring_recommendation returns MonitoringRecommendation
- **GIVEN** a posterior + a treatment name + a `DiscoveredSegment`
- **WHEN** `posterior.monitoring_recommendation(treatment="low_promo", segment=seg)` is called
- **THEN** the returned object is a `MonitoringRecommendation` with fields `decision`, `expected_loss_comparison`, `probability_positive`, `probability_better`, `probability_harmful`, `expected_loss_baseline`, `thresholds`

#### Scenario: evaluate_against_truth populates sim-mode metrics
- **GIVEN** a posterior + a `PolicyTreeResult` + a `CalibrationTruth`
- **WHEN** `posterior.evaluate_against_truth(tree=tree, truth=truth)` is called
- **THEN** the returned object is a `TruthComparison` with non-None `cate_rmse`, `policy_accuracy`, `oracle_gap_rpv`, `rpv_policy`, `rpv_uniform`, `rpv_oracle` fields

### Requirement: Capability detection methods on posterior result types

Every posterior result type SHALL expose the following capability-detection methods:

- `has_credible_segments(threshold: float = 0.80) -> bool`
- `has_decomposition() -> bool`

These methods SHALL be pure getters: no state mutation, no side effects, deterministic given the posterior state.

`has_credible_segments(threshold)` SHALL return `True` iff there exists at least one discovered segment from `posterior.analyze().segments` with `stability_score >= threshold`. The default threshold matches `ExpectedLossRule`'s SHIP-gate stability threshold.

`has_decomposition()` SHALL return `True` for `HurdleBCFResult` (the hurdle decomposition into conversion + severity channels) and `False` for `ContinuousBCFResult` and `BinaryBCFResult`.

#### Scenario: has_credible_segments respects threshold
- **GIVEN** a posterior whose `analyze().segments` includes at least one segment with `stability_score=0.85` and at least one with `stability_score=0.50`
- **WHEN** `posterior.has_credible_segments(threshold=0.80)` is called
- **THEN** the return value is `True`
- **AND** `posterior.has_credible_segments(threshold=0.90)` returns `False`

#### Scenario: has_decomposition is True for joint hurdle BCF
- **GIVEN** a `HurdleBCFResult` posterior
- **WHEN** `posterior.has_decomposition()` is called
- **THEN** the return value is `True`

#### Scenario: has_decomposition is False for non-hurdle posteriors
- **GIVEN** a `ContinuousBCFResult` or `BinaryBCFResult` posterior
- **WHEN** `posterior.has_decomposition()` is called
- **THEN** the return value is `False`

#### Scenario: Capability methods do not mutate state
- **GIVEN** a posterior with `dataclasses.asdict(posterior)` captured before
- **WHEN** `posterior.has_credible_segments()` and `posterior.has_decomposition()` are called
- **THEN** `dataclasses.asdict(posterior)` is unchanged after the calls

### Requirement: Function-form wrappers for analysis primitives

Top-level function-form wrappers SHALL exist for each analysis method as thin delegates. The function form takes the posterior as the first positional argument; the underlying method is called with the remaining kwargs:

- `pt.analyze(data, **kwargs)` — polymorphic, see separate requirement below
- `pt.fit_policy_tree(posterior, **kwargs)` → `posterior.fit_policy_tree(**kwargs)`
- `pt.thompson_allocation(posterior, **kwargs)` → `posterior.thompson_allocation(**kwargs)`
- `pt.apply_calibration(posterior, calibration)` → `posterior.apply_calibration(calibration)`
- `pt.monitoring_recommendation(posterior, **kwargs)` → `posterior.monitoring_recommendation(**kwargs)`
- `pt.evaluate_against_truth(posterior, **kwargs)` → `posterior.evaluate_against_truth(**kwargs)`

Function-form wrappers SHALL be re-exported at the top-level `pytyche` namespace. The function form SHALL return identical results to the method form when both are called with equivalent arguments.

#### Scenario: pt.fit_policy_tree delegates to method
- **GIVEN** a `HurdleBCFResult` posterior
- **WHEN** `result_via_function = pt.fit_policy_tree(posterior, max_depth=3)` and `result_via_method = posterior.fit_policy_tree(max_depth=3)` are called with the same RNG state
- **THEN** the two `PolicyTreeResult` outputs are equal (same `.tree.tree_` structure, same `.segments` list, same `.allocation_map`)

#### Scenario: pt.thompson_allocation delegates to method
- **WHEN** `pt.thompson_allocation(posterior, segments=segs, epsilon=0.02)` and `posterior.thompson_allocation(segments=segs, epsilon=0.02)` are called
- **THEN** the two returned dicts are equal (same per-segment per-treatment weights within `1e-9`)

#### Scenario: All function-form wrappers are re-exported at top level
- **WHEN** `from pytyche import analyze, fit_policy_tree, thompson_allocation, apply_calibration, monitoring_recommendation, evaluate_against_truth` is executed in a fresh interpreter
- **THEN** all six names resolve without ImportError

### Requirement: pt.analyze is polymorphic over data type

`pt.analyze(data, **kwargs)` SHALL dispatch on the type of `data`:

- If `data` is an `ObservedExperimentData` instance, the function SHALL call `pt.fit(data)` to fit the posterior, then call `.analyze(**kwargs)` on the resulting posterior, and return the `AnalysisResult`. This is the one-shot fit-and-analyze path.
- If `data` is a posterior result type (`HurdleBCFResult`, `BinaryBCFResult`, or `ContinuousBCFResult`), the function SHALL delegate to `data.analyze(**kwargs)` directly.

Both branches SHALL return the same `AnalysisResult` shape.

The polymorphism SHALL be implemented via `isinstance` check or `functools.singledispatch` — implementation detail; the contract is the input-type-to-output-shape mapping.

The other function-form wrappers (`pt.fit_policy_tree`, `pt.thompson_allocation`, etc.) SHALL NOT be polymorphic — they accept only a posterior, not observed data. Implicit re-fit on every call would be a footgun for the sweep-over-alternatives workflow.

#### Scenario: pt.analyze given observed data fits and analyzes
- **GIVEN** an `ObservedExperimentData` instance
- **WHEN** `pt.analyze(observed, hypothesized_segments=["device_type"])` is called
- **THEN** the returned object is an `AnalysisResult` instance
- **AND** the function internally invoked `pt.fit(observed)` followed by `.analyze(hypothesized_segments=["device_type"])`

#### Scenario: pt.analyze given a posterior delegates to method
- **GIVEN** a `HurdleBCFResult` posterior
- **WHEN** `pt.analyze(posterior, hypothesized_segments=["device_type"])` is called
- **THEN** the returned object equals `posterior.analyze(hypothesized_segments=["device_type"])`

#### Scenario: pt.fit_policy_tree rejects observed data
- **GIVEN** an `ObservedExperimentData` instance
- **WHEN** `pt.fit_policy_tree(observed, max_depth=3)` is called
- **THEN** `TypeError` is raised with a message naming the expected posterior result types
