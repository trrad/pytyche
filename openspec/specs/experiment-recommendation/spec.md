# Experiment Recommendation

## Purpose

The between-rounds recommendation engine: `NextRoundPlan` carrying the proposed cell structure, graduation (`GraduationRule` protocol, default `ExpectedLossRule`, structured `GraduationCandidate`s), sim-mode truth comparison, capability predicates, the series-level prose summary and confidence label, and the locked-at-construction calibration choice applied on-path each round.

## Requirements

### Requirement: NextRoundPlan carries the recommended structure for the next round

After each round, the library SHALL emit a `NextRoundPlan` carrying the recommendation engine's proposal for the next round. The plan is a frozen dataclass with:

- `n_visitors: int | None` — `schedule.next_round_size(rounds_completed)`; `None` when the schedule is exhausted (the final round's plan has no next round to size)
- `cells: list[Cell]` — the recommended cell structure
- `treatments: list[str]` — treatments active going into the next round
- `dropped_treatments: list[str]` — treatments dropped between this round and the next
- `graduation_candidates: list[GraduationCandidate]` — (treatment, segment) pairs that have met the graduation rule
- `prose_summary: str` — multi-paragraph PM-readable rationale (template-formatted)
- `tree: PolicyTreeResult | None` — the round's policy-tree fit (the `l2-result-types` type: segments, stability scores, allocation map) from which the Optimized cell was built; `None` only on the round-0 cold-start plan, where no fit exists yet (owner decision 2026-06-12). Engine-emitted plans always carry it; the loop consumes it for the truth comparison and the next fit's `num_trees_tau` sizing rather than refitting the tree.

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
- **AND** `plan.tree` is a `PolicyTreeResult` whose `tree` is the same object the Optimized cell's `TreePolicy` routes by (engine-emitted plans; `None` only on the cold-start plan)

#### Scenario: NextRoundPlan is frozen
- **WHEN** an attempt is made to assign to `plan.cells` or `plan.treatments`
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: Plan carries the Optimized cell at round 2 onward
- **GIVEN** an Experiment from round 1 (the first advance from a default-constructed SequentialExperiment)
- **WHEN** `experiment.next_recommendation.cells` is inspected
- **THEN** there is at least one cell with id starting with `'optimized'` (the recommendation engine's tree-based Optimized cell)
- **AND** the engine's min-weight floors are respected on the Control and Explore cell weights

### Requirement: GraduationRule protocol with default ExpectedLossRule

The `GraduationRule` protocol SHALL expose `is_candidate(treatment: str, segment: DiscoveredSegment, history: list[Experiment]) -> bool`. The default shipped implementation SHALL be `ExpectedLossRule`, a frozen dataclass with a compound threshold rule over the shipped per-round decision evidence — the `RecommendationSummary` fields `expected_loss_comparison` / `probability_positive` / `probability_better` produced by `posterior.recommendation_summary(treatment, segment=...)` (`l2-analysis-primitives`) — plus a sustained-rounds modifier. (The drafted citation of `compare.variants.monitoring_recommendation` predates the L2 rename; the threshold-family type `DecisionThresholds` lives in `pytyche.contracts`, relocated there from `compare.variants`.)

The probability and expected-loss inputs the rule consumes are computed from raw posterior draws in v0.2 — the calibration artifact's correction scope is intervals-only (`bcf-public-api`), so graduation runs on raw probabilities even when a calibration is attached (owner decision 2026-06-11, documented in the tutorial and the rule's docstring). When the p-curve extension lands in the parallel calibration-track change, graduation becomes calibrated with no API change here.

`ExpectedLossRule` defaults:
- `expected_loss_max: float = 0.005`
- `p_positive_threshold: float = 0.95`
- `p_better_threshold: float = 0.80`
- `sustained_rounds: int = 2`

`ExpectedLossRule.is_candidate(treatment, segment, history)` fires when, in this round's recommendation-summary evaluation, `expected_loss_comparison < expected_loss_max` AND `probability_positive > p_positive_threshold` AND `probability_better > p_better_threshold`, AND this combination has held for at least `sustained_rounds` consecutive rounds in the history.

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
- `latest_recommendation: RecommendationSummary` — the most recent per-round decision evidence (decision, expected losses, probability summaries). The field is named for the L2 type (`MonitoringRecommendation` → `RecommendationSummary`); the drafted `latest_monitoring` name was renamed for the same what-is-it clarity (owner decision 2026-06-11)

The library SHALL NOT auto-graduate any treatment-segment pair. Candidates are surfaced as structured data for the operator (or an automated workflow) to act on.

#### Scenario: GraduationCandidate carries the documented fields
- **GIVEN** a graduation candidate from `exp.graduation_candidates()`
- **WHEN** the candidate is inspected
- **THEN** `candidate.treatment` is a non-empty string in the treatments universe
- **AND** `candidate.segment` is a `DiscoveredSegment`
- **AND** `candidate.sustained_rounds >= 2` (default rule)
- **AND** `candidate.latest_recommendation` is a `RecommendationSummary`

#### Scenario: GraduationCandidate is frozen
- **WHEN** an attempt is made to assign to `candidate.treatment` or `candidate.sustained_rounds`
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: Library does not auto-graduate
- **GIVEN** an Experiment with graduation candidates surfaced in `next_recommendation`
- **WHEN** the next round is advanced
- **THEN** the candidates' treatments remain in the active treatments list (no automatic removal)
- **AND** the candidates' cells continue to receive allocation per the recommendation engine

### Requirement: Experiment.truth_comparison consumes the shipped TruthComparison (sim-only)

In sim mode (generator returns truth), the library SHALL populate `Experiment.truth_comparison` by calling the shipped `posterior.evaluate_against_truth(tree, truth)` primitive (`l2-analysis-primitives`), where `tree` is the round's policy-tree fit. The returned type is the existing `pytyche.analysis.TruthComparison` — shipped by `pytyche-l2-power-user-api` with exactly the fields the draft of this requirement defined (`cate_rmse`, `policy_accuracy`, `oracle_gap_rpv`, `rpv_policy`, `rpv_uniform`, `rpv_oracle`). This change defines NO new truth-comparison type and no per-round metric computation beyond that call.

In real-data mode (generator returns `truth=None`), the Experiment's `truth_comparison` field SHALL be `None`. No truth metrics are computed when truth is absent.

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

### Requirement: The calibration choice is locked at construction and applied on-path

The `calibration` parameter on `pt.sequential_experiment(...)` SHALL accept either a `pytyche.calibrate.Calibration` artifact — the existing frozen type pinned by `l2-analysis-primitives` ("Calibration artifact carries the v0.2 minimal contract"); this capability defines NO new calibration type — or `None`, the no-calibration choice (a drafted `Calibration.skip()` sentinel was dropped — owner ruling 2026-06-11; `None` is the spelling at every surface). The choice is locked at construction.

When a `Calibration` artifact is supplied, the engine SHALL apply it on-path each round through the same post-fit application the public surface uses — `posterior.apply_calibration(calibration)`, equivalently the fit entry points' `calibration=` kwarg (`bcf-public-api`: "Fit entry points apply a supplied calibration post-fit") — before `AnalysisResult` construction. Regime mismatches surface through `apply_calibration`'s existing `applies_to` `ValueError`; the engine adds no second validation path and never silently skips a supplied artifact.

When `calibration` is `None` (the constructor default):

- the library SHALL emit `UserWarning` on the SequentialExperiment's first fit ("running uncalibrated BCF posteriors; coverage may be miscalibrated at scale")
- result objects carry `is_calibrated == False` — the existing posterior field; `AnalysisResult.is_calibrated` delegates to it per the `bcf-public-api` standing pins
- the posterior is not modified and no artifact is attached

The v0.2 correction scope is intervals-only (`bcf-public-api` result-dataclass requirement): probability and expected-loss fields are computed from raw draws even when an artifact is attached, so graduation runs on raw probabilities — see the ExpectedLossRule requirement.

Owned by the parallel calibration-track change (owner decision 2026-06-11): the `from_sweep(name_or_path)` registry constructor and its resolution order, the artifact JSON schema, the shipped `clustered_realistic_v1` artifact, the per-contrast SBC machinery, and the K ≥ 3 `apply_calibration` lift. Until the track delivers, on-path calibration is exercised end-to-end at K = 2 with a locally constructed artifact; the K = 3 canonical tutorial runs uncalibrated (`calibration=None`, with a forward pointer to the calibration tutorial).

#### Scenario: running uncalibrated emits warning and labels uncalibrated
- **GIVEN** a SequentialExperiment constructed with the default `calibration=None`
- **WHEN** the first round advances via `next(exp)`
- **THEN** a `UserWarning` is emitted with text mentioning calibration
- **AND** `experiment.posterior.is_calibrated is False`
- **AND** `experiment.analysis.is_calibrated is False`

#### Scenario: A supplied artifact is applied on-path at K = 2
- **GIVEN** a K = 2 SequentialExperiment in sim mode constructed with `calibration=` a `Calibration` artifact whose regime matches the generator's observed data
- **WHEN** the first round advances via `next(exp)`
- **THEN** no calibration-related `UserWarning` is emitted
- **AND** `experiment.posterior.is_calibrated is True` and `experiment.posterior.calibration` is the supplied artifact
- **AND** `experiment.analysis.is_calibrated is True`

#### Scenario: Regime-mismatched artifact surfaces apply_calibration's ValueError
- **GIVEN** a SequentialExperiment whose generator yields K = 3 observed data, constructed with `calibration=` an artifact fitted at `n_treatments=2`
- **WHEN** the first round advances
- **THEN** the `ValueError` from the `applies_to` regime check propagates to the caller (no silent skip, no engine-level catch-and-degrade)
