# experiment-recommendation (delta)

## MODIFIED Requirements

### Requirement: NextRoundPlan carries the recommended structure for the next round

After each round, the library SHALL emit a `NextRoundPlan` carrying the recommendation engine's proposal for the next round. The plan's `cells` SHALL be built by the experiment's `ExperimentStructure` (the engine no longer owns a hardcoded Control/Explore/Optimized triple; the structure also supplies the cell-narration fragments of the prose summary, while decision/confidence prose stays engine-owned). The plan is a frozen dataclass with:

- `n_visitors: int | None` — `schedule.next_round_size(rounds_completed)`; `None` when the schedule is exhausted (the final round's plan has no next round to size)
- `cells: list[Cell]` — the recommended cell structure (structure-built)
- `treatments: list[str]` — treatments active going into the next round
- `dropped_treatments: list[str]` — treatments dropped between this round and the next (per the structure's dropping rule)
- `graduation_candidates: list[GraduationCandidate]` — (treatment, segment) pairs that have met the graduation rule
- `prose_summary: str` — multi-paragraph PM-readable rationale (template-formatted)
- `tree: PolicyTreeResult | None` — the round's policy-tree fit (the `l2-result-types` type: segments, stability scores, allocation map) handed to the structure's `cells(...)`; `None` only on the round-0 cold-start plan, where no fit exists yet (owner decision 2026-06-12). Engine-emitted plans always carry it; the loop consumes it for the truth comparison and the next fit's `num_trees_tau` sizing rather than refitting the tree.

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
- **AND** `plan.tree` is a `PolicyTreeResult` whose `tree` is the same object the structure's tree-routing cells route by (engine-emitted plans; `None` only on the cold-start plan)

#### Scenario: NextRoundPlan is frozen
- **WHEN** an attempt is made to assign to `plan.cells` or `plan.treatments`
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: Plan carries the Optimized cell at round 2 onward under the default structure
- **GIVEN** an Experiment from round 1 of a default-constructed (`HybridCells`) SequentialExperiment
- **WHEN** `experiment.next_recommendation.cells` is inspected
- **THEN** there is at least one cell with id starting with `'optimized'` (the default structure's tree-based Optimized cell)
- **AND** the structure's min-weight floors are respected on the Control and Explore cell weights

#### Scenario: Plan cells come from a non-default structure
- **GIVEN** an Experiment from round 1 of a `BatchedThompson` SequentialExperiment
- **WHEN** `experiment.next_recommendation.cells` is inspected
- **THEN** it is exactly the structure's single `'thompson'` cell at weight 1.0
- **AND** `plan.prose_summary` narrates that layout (no Control/Explore/Optimized template text)

### Requirement: SequentialExperiment exposes capability methods for graduation, credibility, dropping

`SequentialExperiment` SHALL expose these methods derived from the recommendation engine's per-round outputs:

- `graduation_candidates(sustained_rounds: int = 2) -> list[GraduationCandidate]` — list of (treatment, segment) pairs meeting the graduation rule for at least `sustained_rounds` consecutive rounds. Returns `[]` when no candidates exist.
- `has_graduation_candidate() -> bool` — `True` iff `len(graduation_candidates()) > 0` at the default sustained-rounds threshold.
- `has_credible_segments(stability_threshold: float = 0.80) -> bool` — `True` iff at least one discovered segment in the latest round has `stability_score >= stability_threshold`.
- `dropped_treatments() -> list[str]` — treatments active in earlier rounds but absent from the latest round's `next_recommendation.treatments`. The drop decisions themselves are made by the experiment's `ExperimentStructure` (`dropped_treatments(history, droppable)`); the engine excludes control from `droppable` before asking, and this accessor reports the accumulated result.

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
- **GIVEN** a SequentialExperiment where round 1 active treatments were `['control', 'A', 'B', 'C']` and the latest round's `next_recommendation.treatments` is `['control', 'A', 'B']` (C dropped by the structure's rule)
- **WHEN** `exp.dropped_treatments()` is called
- **THEN** the return value is `['C']`

#### Scenario: Capability methods do not mutate state
- **GIVEN** a SequentialExperiment with two rounds completed
- **WHEN** `exp.has_graduation_candidate()`, `exp.has_credible_segments()`, `exp.dropped_treatments()`, `exp.graduation_candidates()` are called
- **THEN** `exp.history`, `exp.current_round_idx`, `exp.latest`, `exp.next_recommendation` are unchanged after the calls
