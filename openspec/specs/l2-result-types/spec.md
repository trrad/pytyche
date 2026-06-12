# L2 Result Types

## Purpose

The L2 result-type semantics: observed-data stashing on posterior result types (`observed_copy` view/deep/ref) and its propagation through derived results, the `PolicyTreeResult` field inventory, the pinned `DiscoveredSegment` shape, and the bootstrap-replicability `stability_score` contract.

Tests live under `tests/test_analysis/` and `tests/test_contracts/`.

## Requirements

### Requirement: PolicyTreeResult carries the documented field inventory

`PolicyTreeResult` SHALL be a frozen dataclass returned by `posterior.fit_policy_tree(...)` with the following field inventory:

- `tree: sklearn.tree.DecisionTreeClassifier` — the fitted policy tree partitioning feature space
- `segments: list[DiscoveredSegment]` — one DiscoveredSegment per leaf, populated with `rule`, `gate_estimate`, `gate_ci`, `stability_score`, `population_share`, `id`
- `allocation_map: dict[int, dict[str, float]]` — leaf id → per-treatment weight dict; each leaf's dict sums to 1.0 within `1e-6`
- `stability_scores: dict[int, float]` — leaf id → bootstrap-replicability stability score in `[0, 1]` (formula pinned in the `stability_score is bootstrap-replicability` requirement below; NOT credible-interval width)
- `observed: ObservedExperimentData` — reference to the observed data the underlying posterior was fit on

The `tree` field SHALL be a `sklearn.tree.DecisionTreeClassifier` for v0.2. The dataclass is frozen; attempts to assign to its fields SHALL raise `dataclasses.FrozenInstanceError`.

The `segments` list ordering SHALL correspond to leaf id ordering in `allocation_map.keys()` — i.e., `segments[i].id == sorted(allocation_map.keys())[i]`.

#### Scenario: PolicyTreeResult carries the documented fields
- **GIVEN** a `PolicyTreeResult` from `posterior.fit_policy_tree(max_depth=3)`
- **WHEN** the result is inspected
- **THEN** `result.tree` is a `sklearn.tree.DecisionTreeClassifier`
- **AND** `result.segments` is a non-empty `list[DiscoveredSegment]`
- **AND** `result.allocation_map` is a `dict[int, dict[str, float]]`
- **AND** every leaf's allocation dict sums to 1.0 within `1e-6`
- **AND** `result.stability_scores` is a `dict[int, float]` with values in `[0, 1]`
- **AND** `result.observed` references an `ObservedExperimentData` instance

#### Scenario: PolicyTreeResult is frozen
- **WHEN** an attempt is made to assign to `result.tree` or `result.segments`
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: PolicyTreeResult segment ordering corresponds to allocation_map
- **GIVEN** a `PolicyTreeResult` with multiple leaves
- **WHEN** the segment list and allocation_map key order are inspected
- **THEN** `[s.id for s in result.segments] == sorted(result.allocation_map.keys())`

### Requirement: Posterior result types stash observed data

`HurdleBCFResult`, `ContinuousBCFResult`, and `BinaryBCFResult` SHALL each carry an `observed: ObservedExperimentData` field. The field SHALL hold the observed data the fit consumed, with semantics determined by the `observed_copy` parameter passed to the fit function.

Three modes for `observed_copy`. `ObservedExperimentData` carries pandas DataFrames (each `VariantData.visitors`), not bare numpy arrays, so the view-mode contract is stated in terms of the DataFrames' backing column arrays:

- `"view"` (default): the result's `observed` field SHALL be a shallow clone of the input `ObservedExperimentData` — new `ObservedExperimentData` and `VariantData` instances whose `visitors` DataFrames are rebuilt over read-only numpy views of the original columns (per-column `view()` + `setflags(write=False)`, assembled with `copy=False`). Zero data-buffer copy; in-place mutation through the stashed clone raises; the buffers remain shared with the caller's original handle. Non-array scalar fields are copied by value.
- `"deep"`: the result's `observed` field SHALL be a `copy.deepcopy` of the input. All data buffers SHALL be independent copies; mutation of the original input SHALL NOT affect the result's stashed data.
- `"ref"`: the result's `observed` field SHALL be the input itself (`posterior.observed is observed`). No view wrappers, no copy.

The `observed_copy` parameter SHALL accept exactly these three string values; any other value SHALL raise `ValueError`.

#### Scenario: Default observed_copy is "view"
- **WHEN** `pt.fit_hurdle_bcf(observed)` is called with no `observed_copy` argument
- **THEN** `posterior.observed` is a distinct `ObservedExperimentData` instance from `observed`
- **AND** for every variant, every numeric column's backing array on `posterior.observed.variants[j].visitors` has `flags.writeable is False`
- **AND** the underlying buffers are shared with the original variants' DataFrames (verified by `np.shares_memory` on the column arrays)

#### Scenario: View mode raises on mutation attempt
- **GIVEN** a posterior fit with default `observed_copy="view"`
- **WHEN** an in-place assignment to a cell of `posterior.observed.variants[0].visitors` (e.g. via `.iloc`) is attempted
- **THEN** `ValueError` is raised with a message about read-only assignment

#### Scenario: View mode shares buffer with original
- **GIVEN** a posterior fit with default `observed_copy="view"`
- **WHEN** the caller mutates a cell of the ORIGINAL input's `variants[0].visitors` (the caller's handle is not read-only)
- **THEN** the corresponding cell of `posterior.observed.variants[0].visitors` reflects the mutation (shared buffer)

#### Scenario: Deep copy mode is bit-independent
- **GIVEN** a posterior fit with `observed_copy="deep"`
- **WHEN** the caller mutates a cell of the original input's `variants[0].visitors`
- **THEN** the corresponding cell of `posterior.observed.variants[0].visitors` is unchanged (independent buffer)

#### Scenario: Ref mode is identity
- **GIVEN** a posterior fit with `observed_copy="ref"`
- **WHEN** `posterior.observed is original_observed` is evaluated
- **THEN** the result is `True`

#### Scenario: Invalid observed_copy raises ValueError
- **WHEN** `pt.fit(observed, observed_copy="invalid")` is called
- **THEN** `ValueError` is raised with a message naming the three valid modes

### Requirement: Observed stashing propagates through derived results

`PolicyTreeResult` and `AnalysisResult` SHALL hold references to `posterior.observed` without re-cloning. The frozen-result chain SHALL preserve the same `observed` reference throughout:

- `tree = posterior.fit_policy_tree(...)` → `tree.observed is posterior.observed`
- `analysis = posterior.analyze(...)` → conceptually the analysis derivation references the same observed data; whether `AnalysisResult.observed` is exposed as a public field is a contracts.py decision (see `bcf-public-api` MODIFIED delta for the field-set decision)
- `calibrated = posterior.apply_calibration(...)` → `calibrated.observed is posterior.observed`

The propagation is `is`-identity, not deep equality. The chain of derivations SHALL NOT re-clone or re-view the observed data — the cost of stashing is paid once at fit time.

#### Scenario: fit_policy_tree shares observed reference
- **GIVEN** a posterior with `observed_copy="view"` default
- **WHEN** `tree = posterior.fit_policy_tree(max_depth=3)` is called
- **THEN** `tree.observed is posterior.observed`

#### Scenario: apply_calibration shares observed reference
- **GIVEN** a posterior and a calibration artifact
- **WHEN** `calibrated = posterior.apply_calibration(calibration)` is called
- **THEN** `calibrated.observed is posterior.observed`

#### Scenario: Chained derivations preserve observed identity
- **GIVEN** a posterior
- **WHEN** `calibrated = posterior.apply_calibration(calibration); tree = calibrated.fit_policy_tree()` is called
- **THEN** `tree.observed is posterior.observed`

### Requirement: DiscoveredSegment field shape is pinned (migrated from current contracts.py)

`DiscoveredSegment` (in `pytyche.contracts`) SHALL be a frozen dataclass with the following field inventory. This requirement supersedes the existing field set in `contracts.py:212-240` — the implementer migrates the dataclass to match.

- `id: int` — leaf id within the parent policy tree (newly added; identifies the segment's tree position so `PolicyTreeResult.allocation_map[id]` lookups work)
- `rule: SegmentRule` — predicate-style segmentation rule. `SegmentRule` is a frozen dataclass in `pytyche.contracts:184` carrying `clauses: tuple[RuleClause, ...]` (zero or more clauses, conjoined by AND — the empty tuple is the catch-all rule matching every visitor, produced by `fit_policy_tree` for a root-only single-leaf tree; the AND-fold over zero clauses is vacuously all-True). `RuleClause` (in `pytyche.contracts:180`) is the type alias `EqRule | InRule | ComparisonRule | BetweenRule`. Each clause variant is a frozen dataclass at the cited line numbers (`EqRule:125`, `InRule:136`, `ComparisonRule:147`, `BetweenRule:159`). The implementer migrates `DiscoveredSegment.rule` to use this union if not already, and the per-clause variants are reachable at the documented import paths.
- `gate_estimate: float` — posterior mean of the segment-level group average treatment effect (GATE) on the canonical outcome
- `gate_ci: tuple[float, float]` — 80% credible interval on the GATE (lower bound, upper bound). Per the contracts.py convention; tighter than 95% to bias toward action.
- `population_share: float` — fraction of the population assigned to this segment, in `[0, 1]` (renamed from existing `segment_pct`; `segment_size` is dropped because it's recoverable as `population_share × n`)
- `stability_score: float` — bootstrap-replicability score in `[0, 1]`; formula pinned in the next requirement below
- `arm_best_probabilities: dict[str, float]` — per-arm posterior probability that this arm is best in this segment under the shared best-arm rule (`l2-analysis-primitives`: "K ≥ 3 analysis primitives share one best-arm rule"), keyed by variant name and INCLUDING the control arm (control wins a draw when every contrast is non-positive); values sum to `1.0` within `1e-6`. Surfaces the engine's confidence per arm per segment for decision flows that need it (drop-treatment, re-allocate, "what's the engine's confidence in this cell").

The dataclass is frozen. The `DiscoveryProvenance` type (currently in `contracts.py:243-254`) carries `stability_score`, `gate_estimate`, and `segment_size`; the implementer SHALL migrate `DiscoveryProvenance` to use `population_share` instead of `segment_size` for consistency.

#### Scenario: DiscoveredSegment carries the documented fields
- **GIVEN** a `DiscoveredSegment` instance from `posterior.analyze().segments[0]`
- **WHEN** the fields are inspected
- **THEN** `seg.id` is an int
- **AND** `seg.rule` is a `SegmentRule` (union type instance)
- **AND** `seg.gate_estimate` is a float
- **AND** `seg.gate_ci` is a 2-tuple of floats with `seg.gate_ci[0] <= seg.gate_ci[1]`
- **AND** `seg.population_share` is a float in `[0, 1]`
- **AND** `seg.stability_score` is a float in `[0, 1]`
- **AND** `seg.arm_best_probabilities` is a `dict[str, float]` whose keys are `(posterior.observed.control_name, *posterior.observed.treatment_names)` and whose values sum to `1.0` within `1e-6`

#### Scenario: gate_ci is 80% by convention
- **GIVEN** a `DiscoveredSegment` returned by `posterior.fit_policy_tree(...)`
- **WHEN** the credible-interval bounds are checked against the posterior CATE samples in the segment
- **THEN** `gate_ci[0]` matches the 10th percentile and `gate_ci[1]` matches the 90th percentile of the in-segment CATE samples within `1e-6`

#### Scenario: arm_best_probabilities sum to 1 within tolerance
- **GIVEN** a `DiscoveredSegment` from a K-arm experiment (K variants including control)
- **WHEN** `sum(seg.arm_best_probabilities.values())` is computed
- **THEN** the result is `1.0` within `1e-6`
- **AND** each value is in `[0.0, 1.0]`
- **AND** the dict has exactly K entries — one per variant, control included

#### Scenario: DiscoveredSegment is frozen
- **WHEN** an attempt is made to assign to `seg.gate_estimate`
- **THEN** `dataclasses.FrozenInstanceError` is raised

### Requirement: stability_score is bootstrap-replicability with documented formula

`DiscoveredSegment.stability_score` SHALL be computed by bootstrap resampling and Jaccard-overlap matching, NOT by posterior credible-interval width. The earlier contracts.py docstring ("BCF: derived from posterior credible interval width of τ(x)") was a shortcut; this requirement supersedes it.

The mechanic:

1. Resample the per-visitor CATEs with replacement, B times (default `B = 50`; configurable via `posterior.fit_policy_tree(n_bootstrap=...)`).
2. Refit the policy tree on each bootstrap sample with the same hyperparameters (max_depth, min_segment_share, feature set) the original fit used. Tree refits are seconds at this scale — the posterior is NOT refit, only the tree.
3. For each segment S of the original tree: count the fraction of bootstrap trees in which SOME leaf has Jaccard overlap ≥ 0.5 with S's member set. That fraction is `stability_score(S)`.
4. The 0.80 threshold from `pytyche.contracts.DiscoveredSegment` documentation becomes the documented default cutoff for "credible enough to act on."

A future change may add `bootstrap_mode="tree" | "full_bcf"` to allow full-BCF bootstrap when GPU budget permits and the user needs the joint inference variance to propagate. The v0.2 default is tree-only because it's cheap and Jaccard-overlap matching already captures the boundary-replicability question users actually ask.

#### Scenario: stability_score is in [0, 1]
- **GIVEN** a `DiscoveredSegment` returned by `posterior.fit_policy_tree(n_bootstrap=50)`
- **WHEN** `seg.stability_score` is inspected
- **THEN** the value is a float in `[0.0, 1.0]`

#### Scenario: n_bootstrap=0 produces stability_score of NaN (or documented sentinel)
- **WHEN** `posterior.fit_policy_tree(n_bootstrap=0)` is called
- **THEN** the returned segments carry `stability_score = float("nan")` (or a documented sentinel)
- **AND** a `UserWarning` is emitted on the call noting that stability was not computed

#### Scenario: stability_score is deterministic given the bootstrap seed
- **GIVEN** a posterior and two calls `posterior.fit_policy_tree(n_bootstrap=50, bootstrap_seed=42)`
- **WHEN** the resulting stability_scores are compared across the two calls
- **THEN** they are equal within `1e-9`
