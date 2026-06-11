## ADDED Requirements

### Requirement: NextRoundPlan carries the recommended structure for the next round

After each round, the library SHALL emit a `NextRoundPlan` carrying the recommendation engine's proposal for the next round. The plan is a frozen dataclass with:

- `n_visitors: int` — `schedule.next_round_size(rounds_completed)`
- `cells: list[Cell]` — the recommended cell structure
- `treatments: list[str]` — treatments active going into the next round
- `dropped_treatments: list[str]` — treatments dropped between this round and the next
- `graduation_candidates: list[GraduationCandidate]` — (treatment, segment) pairs that have met the graduation rule
- `prose_summary: str` — multi-paragraph PM-readable rationale (template-formatted)

The `cells` list SHALL satisfy the cell-weight sum-to-1 invariant. The `treatments` list SHALL be a subset of the experiment's full treatments universe. The `dropped_treatments` list SHALL be disjoint from `treatments`.

#### Scenario: NextRoundPlan carries the documented fields
- **GIVEN** an Experiment with a non-None `next_recommendation`
- **WHEN** the plan's fields are inspected
- **THEN** `plan.n_visitors` is a positive int matching `schedule.next_round_size(rounds_completed)`
- **AND** `plan.cells` is a non-empty list with weights summing to 1.0 within `1e-6`
- **AND** `plan.treatments` is a list of strings (active treatments going forward)
- **AND** `plan.dropped_treatments` is a list (possibly empty) of strings disjoint from `treatments`
- **AND** `plan.graduation_candidates` is a list (possibly empty) of GraduationCandidate instances
- **AND** `plan.prose_summary` is a non-empty string

#### Scenario: NextRoundPlan is frozen
- **WHEN** an attempt is made to assign to `plan.cells` or `plan.treatments`
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: Plan carries the Optimized cell at round 2 onward
- **GIVEN** an Experiment from round 1 (the first advance from a default-constructed SequentialExperiment)
- **WHEN** `experiment.next_recommendation.cells` is inspected
- **THEN** there is at least one cell with id starting with `'optimized'` (the recommendation engine's tree-based Optimized cell)
- **AND** the engine's min-weight floors are respected on the Control and Explore cell weights

### Requirement: GraduationRule protocol with default ExpectedLossRule

The `GraduationRule` protocol SHALL expose `is_candidate(treatment: str, segment: DiscoveredSegment, history: list[Experiment]) -> bool`. The default shipped implementation SHALL be `ExpectedLossRule`, a frozen dataclass with the compound 5-threshold rule from `compare.variants.monitoring_recommendation` plus a sustained-rounds modifier.

`ExpectedLossRule` defaults:
- `expected_loss_max: float = 0.005`
- `p_positive_threshold: float = 0.95`
- `p_better_threshold: float = 0.80`
- `sustained_rounds: int = 2`

`ExpectedLossRule.is_candidate(treatment, segment, history)` fires when, in this round's monitoring evaluation, `expected_loss_comparison < expected_loss_max` AND `probability_positive > p_positive_threshold` AND `probability_better > p_better_threshold`, AND this combination has held for at least `sustained_rounds` consecutive rounds in the history.

Operator-defined GraduationRule implementations are accepted on the `graduation_rule` parameter to `pt.sequential_experiment(...)`.

#### Scenario: ExpectedLossRule defaults match the canonical thresholds
- **WHEN** `ExpectedLossRule()` is constructed with no arguments
- **THEN** `rule.expected_loss_max == 0.005`
- **AND** `rule.p_positive_threshold == 0.95`
- **AND** `rule.p_better_threshold == 0.80`
- **AND** `rule.sustained_rounds == 2`

#### Scenario: Default rule fires only after sustained rounds
- **GIVEN** an ExpectedLossRule with defaults and a history where a (treatment, segment) pair has met the per-round thresholds in round 2 only (not round 1)
- **WHEN** `rule.is_candidate(treatment, segment, history)` is called
- **THEN** the return value is `False` (single-round firing does not graduate)

#### Scenario: Default rule fires after 2 consecutive rounds
- **GIVEN** a history where a (treatment, segment) pair has met the per-round thresholds in BOTH round 1 and round 2
- **WHEN** `rule.is_candidate(treatment, segment, history)` is called at the end of round 2
- **THEN** the return value is `True`

#### Scenario: Custom GraduationRule implementations are accepted
- **GIVEN** a user-defined class implementing `is_candidate`
- **WHEN** `pt.sequential_experiment(graduation_rule=custom_rule, ...)` is constructed
- **THEN** the SequentialExperiment uses the custom rule in the recommendation engine

### Requirement: GraduationCandidate is structured (treatment, segment) data

A `GraduationCandidate` SHALL be a frozen dataclass with:

- `treatment: str` — the treatment name
- `segment: DiscoveredSegment` — the discovered segment where graduation fired
- `sustained_rounds: int` — count of consecutive rounds the rule has held
- `latest_monitoring: RecommendationSummary` — the most recent per-round decision evidence (decision, expected losses, probability summaries; type renamed from `MonitoringRecommendation` by pytyche-l2-power-user-api)

The library SHALL NOT auto-graduate any treatment-segment pair. Candidates are surfaced as structured data for the operator (or an automated workflow) to act on.

#### Scenario: GraduationCandidate carries the documented fields
- **GIVEN** a graduation candidate from `exp.graduation_candidates()`
- **WHEN** the candidate is inspected
- **THEN** `candidate.treatment` is a non-empty string in the treatments universe
- **AND** `candidate.segment` is a `DiscoveredSegment`
- **AND** `candidate.sustained_rounds >= 2` (default rule)
- **AND** `candidate.latest_monitoring` is a `RecommendationSummary`

#### Scenario: GraduationCandidate is frozen
- **WHEN** an attempt is made to assign to `candidate.treatment` or `candidate.sustained_rounds`
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: Library does not auto-graduate
- **GIVEN** an Experiment with graduation candidates surfaced in `next_recommendation`
- **WHEN** the next round is advanced
- **THEN** the candidates' treatments remain in the active treatments list (no automatic removal)
- **AND** the candidates' cells continue to receive allocation per the recommendation engine

### Requirement: TruthComparison carries sim-only per-round metrics

In sim mode (generator returns truth), the library SHALL compute a `TruthComparison` for each round. The frozen dataclass carries:

- `cate_rmse: float` — RMSE of estimated per-visitor CATE against truth
- `policy_accuracy: float` — fraction of visitors whose recommended treatment matches the truth-optimal
- `oracle_gap_rpv: float` — RPV regret of the recommended policy vs the oracle
- `rpv_policy: float` — RPV under the recommended policy on this round's visitors
- `rpv_uniform: float` — RPV under uniform-random allocation
- `rpv_oracle: float` — RPV under the oracle policy

In real-data mode (generator returns `truth=None`), the Experiment's `truth_comparison` field SHALL be `None`. The TruthComparison fields SHALL NOT be populated when truth is absent.

#### Scenario: Sim mode populates TruthComparison
- **GIVEN** a SequentialExperiment in sim mode (generator returns non-None truth) with one round completed
- **WHEN** `experiment.truth_comparison` is inspected
- **THEN** the value is a `TruthComparison` instance
- **AND** `cate_rmse`, `policy_accuracy`, `oracle_gap_rpv`, `rpv_policy`, `rpv_uniform`, `rpv_oracle` are non-None floats
- **AND** `0.0 <= policy_accuracy <= 1.0`
- **AND** `oracle_gap_rpv >= 0.0` (the policy cannot beat the oracle)

#### Scenario: Real-data mode leaves TruthComparison None
- **GIVEN** a SequentialExperiment in real-data mode (generator returns `(data, None)`) with one round completed
- **WHEN** `experiment.truth_comparison` is inspected
- **THEN** the value is `None`

### Requirement: SequentialExperiment exposes capability methods for graduation, credibility, dropping

`SequentialExperiment` SHALL expose these methods derived from the recommendation engine's per-round outputs:

- `graduation_candidates(sustained_rounds: int = 2) -> list[GraduationCandidate]` — list of (treatment, segment) pairs meeting the graduation rule for at least `sustained_rounds` consecutive rounds. Returns `[]` when no candidates exist.
- `has_graduation_candidate() -> bool` — `True` iff `len(graduation_candidates()) > 0` at the default sustained-rounds threshold.
- `has_credible_segments(stability_threshold: float = 0.80) -> bool` — `True` iff at least one discovered segment in the latest round has `stability_score >= stability_threshold`.
- `dropped_treatments() -> list[str]` — treatments active in earlier rounds but absent from the latest round's `next_recommendation.treatments`.

All methods are read-only; they do not mutate experiment state.

#### Scenario: graduation_candidates returns matching candidates
- **GIVEN** a SequentialExperiment whose latest round has one graduation candidate matching the default rule
- **WHEN** `exp.graduation_candidates(sustained_rounds=2)` is called
- **THEN** the list contains exactly that candidate
- **AND** `exp.has_graduation_candidate()` returns `True`

#### Scenario: has_credible_segments threshold applies
- **GIVEN** a SequentialExperiment whose latest round has one discovered segment with `stability_score=0.85` and another with `stability_score=0.50`
- **WHEN** `exp.has_credible_segments(stability_threshold=0.80)` is called
- **THEN** the return value is `True`
- **AND** `exp.has_credible_segments(stability_threshold=0.90)` returns `False`

#### Scenario: dropped_treatments lists removed treatments
- **GIVEN** a SequentialExperiment where round 1 active treatments were `['control', 'A', 'B', 'C']` and the latest round's `next_recommendation.treatments` is `['control', 'A', 'B']` (C dropped)
- **WHEN** `exp.dropped_treatments()` is called
- **THEN** the return value is `['C']`

#### Scenario: Capability methods do not mutate state
- **GIVEN** a SequentialExperiment with two rounds completed
- **WHEN** `exp.has_graduation_candidate()`, `exp.has_credible_segments()`, `exp.dropped_treatments()`, `exp.graduation_candidates()` are called
- **THEN** `exp.history`, `exp.current_round_idx`, `exp.latest`, `exp.next_recommendation` are unchanged after the calls

### Requirement: Series-level prose summary and confidence label

`SequentialExperiment.summary: str` SHALL return a multi-paragraph prose summary of the latest round in the context of the experiment's history. The prose is template-formatted (no LLM call); deterministic given the experiment's state. The summary SHALL be a non-empty string when at least one round has completed.

`SequentialExperiment.confidence: Literal["high", "medium", "low"]` SHALL return a one-word confidence label derived from the credible-segment count and graduation-candidate state. Rule:

- `"high"` when `has_graduation_candidate()` is True AND `has_credible_segments(0.80)` is True
- `"medium"` when `has_credible_segments(0.80)` is True but `has_graduation_candidate()` is False
- `"low"` otherwise (no credible segments yet)

#### Scenario: summary returns a non-empty multi-paragraph string
- **GIVEN** a SequentialExperiment with at least one round completed
- **WHEN** `exp.summary` is read
- **THEN** the value is a non-empty string
- **AND** the string contains at least one newline (multi-paragraph)

#### Scenario: confidence reflects the credibility / graduation state
- **GIVEN** a SequentialExperiment where `has_credible_segments() == True` AND `has_graduation_candidate() == True`
- **WHEN** `exp.confidence` is read
- **THEN** the value is `"high"`

- **GIVEN** a SequentialExperiment where `has_credible_segments() == True` AND `has_graduation_candidate() == False`
- **WHEN** `exp.confidence` is read
- **THEN** the value is `"medium"`

- **GIVEN** a SequentialExperiment where `has_credible_segments() == False`
- **WHEN** `exp.confidence` is read
- **THEN** the value is `"low"`

#### Scenario: Prose is deterministic given state
- **GIVEN** two SequentialExperiment instances constructed with the same arguments and advanced through the same generator with the same seed
- **WHEN** `exp_a.summary` and `exp_b.summary` are read
- **THEN** the two strings are equal (no LLM, no random formatting)

### Requirement: Calibration entry-class controls posterior correction

The `pt.Calibration` entry-class SHALL expose two constructors:

- `Calibration.from_sweep(name_or_path: str) -> Calibration` — load a calibration artifact. Resolution order: (1) match against the shipped registry; (2) treat as filesystem path; (3) raise `FileNotFoundError`.
- `Calibration.skip() -> Calibration` — uncorrected posteriors with explicit labeling and a `UserWarning` on first fit.

When `Calibration.from_sweep(...)` is supplied, the library SHALL apply the per-segment R(p) recalibration plus the scale-family correction to the BCF posterior before downstream AnalysisResult construction. The application is automatic — the operator does not choose which corrections to apply.

When `Calibration.skip()` is supplied, the library SHALL emit `UserWarning` on the first fit of the SequentialExperiment and SHALL label the resulting posterior as uncalibrated via the `is_calibrated: bool` field on the posterior result type (per the `bcf-public-api` MODIFIED delta in the `pytyche-l2-power-user-api` change). `Experiment.analysis.is_calibrated` is a property delegating to `Experiment.posterior.is_calibrated`.

The `Calibration` object SHALL be a frozen dataclass exposing the following public surface:

- `Calibration.name: str` — the resolved name (e.g., `'clustered_realistic_v1'`) or the source filesystem path
- `Calibration.applies_to(observed: ObservedExperimentData) -> bool` — checks whether the observed dataset matches the regime the calibration sweep was fit on (outcome type, treatment cardinality, n-scale range)

Internal state (R(p) curves, scale-family parameters, sweep metadata) SHALL live on private attributes (`_rp_curves`, `_scale_family`, `_metadata`) and SHALL NOT be part of the public surface.

The shipped JSON artifact at `pytyche/_data/calibration/clustered_realistic_v1.json` SHALL carry:

- `per_segment_rp_curves`: list of `(segmentation_rule, isotonic_breakpoints, isotonic_values)` tuples for the per-segment isotonic R(p) recalibration
- `scale_family`: `(alpha, beta)` parameters for CI-width correction at scale
- `metadata`: `{name, sweep_template, n_seeds, n_visitors_range, fitted_at, sweep_config_hash}`

#### Scenario: from_sweep with shipped name resolves
- **WHEN** `pt.Calibration.from_sweep('clustered_realistic_v1')` is called
- **THEN** a `Calibration` instance is returned (no FileNotFoundError)
- **AND** internal state references the shipped artifact at `pytyche/_data/calibration/clustered_realistic_v1.json`

#### Scenario: from_sweep with filesystem path resolves
- **GIVEN** a JSON file at `/tmp/my_sweep.json` with the correct calibration artifact shape
- **WHEN** `pt.Calibration.from_sweep('/tmp/my_sweep.json')` is called
- **THEN** a `Calibration` instance is returned

#### Scenario: from_sweep with bad input raises
- **WHEN** `pt.Calibration.from_sweep('nonexistent_name')` is called and there is no shipped artifact or filesystem path matching
- **THEN** `FileNotFoundError` is raised with a message mentioning both resolution paths

#### Scenario: skip emits warning and labels uncalibrated
- **GIVEN** a SequentialExperiment constructed with `calibration=pt.Calibration.skip()`
- **WHEN** the first round advances via `next(exp)`
- **THEN** a `UserWarning` is emitted with text mentioning calibration
- **AND** `experiment.posterior.is_calibrated is False`
- **AND** `experiment.analysis.is_calibrated is False`

#### Scenario: from_sweep does not emit the uncalibrated warning
- **GIVEN** a SequentialExperiment constructed with `calibration=pt.Calibration.from_sweep('clustered_realistic_v1')`
- **WHEN** the first round advances via `next(exp)`
- **THEN** no calibration-related `UserWarning` is emitted
- **AND** `experiment.posterior.is_calibrated is True`
- **AND** `experiment.analysis.is_calibrated is True`

#### Scenario: Calibration object carries the documented public surface
- **GIVEN** `calibration = pt.Calibration.from_sweep('clustered_realistic_v1')`
- **WHEN** the object is inspected
- **THEN** `calibration.name == 'clustered_realistic_v1'`
- **AND** `calibration.applies_to(observed)` is a callable returning bool
- **AND** the object is a frozen dataclass (attempting `calibration.name = '...'` raises `FrozenInstanceError`)

#### Scenario: applies_to reflects regime match
- **GIVEN** `calibration = pt.Calibration.from_sweep('clustered_realistic_v1')` (fit on hurdle-outcome K=2 sweep at n=50k–2M)
- **WHEN** `calibration.applies_to(observed)` is called with observed data of the matching regime
- **THEN** the return value is `True`
- **AND** `calibration.applies_to(observed)` returns `False` for observed data outside the regime (e.g., binary-outcome only, or K=10 multi-arm)

#### Scenario: Shipped JSON artifact carries the documented fields
- **WHEN** the file at `pytyche/_data/calibration/clustered_realistic_v1.json` is loaded as JSON
- **THEN** the top-level dict contains keys `per_segment_rp_curves`, `scale_family`, `metadata`
- **AND** `metadata` contains `name`, `sweep_template`, `n_seeds`, `n_visitors_range`, `fitted_at`, `sweep_config_hash`
