# experiment-structures (delta)

## ADDED Requirements

### Requirement: ExperimentStructure protocol owns the experiment's cell layout

The library SHALL expose an `ExperimentStructure` protocol that owns an
experiment's cell layout and treatment-dropping semantics, with exactly
three methods: `initial_cells(treatments) -> list[Cell]` (the cold-start
round, where no posterior exists), `cells(tree, active, history) ->
list[Cell]` (every subsequent round, from the round's `PolicyTreeResult`
and the experiment history), and `dropped_treatments(history, droppable)
-> list[str]`. `pt.sequential_experiment(structure=...)` SHALL accept any
conforming implementation; the engine retains fitting, analysis,
graduation, scheduling, and bookkeeping. Cell lists returned by a
structure are subject to the same validation as engine-built cells
(weight sum-to-1, reserved-id rules).

#### Scenario: engine delegates cell construction to the structure

- **GIVEN** a `SequentialExperiment` constructed with a custom conforming
  structure object
- **WHEN** rounds advance
- **THEN** round 1's `cells_shipped` equals the structure's
  `initial_cells(...)` output
- **AND** later rounds' `cells_shipped` equal the structure's
  `cells(...)` output for that round

#### Scenario: structure-returned cells are validated

- **GIVEN** a structure whose `cells(...)` returns weights summing to 0.9
- **WHEN** the round advances
- **THEN** the round fails with the cell-weight `ValueError` (no partial
  state committed), identically to an invalid `advance(cells=...)`
  override

#### Scenario: dropping is asked of the structure

- **GIVEN** a structure whose `dropped_treatments(...)` returns `['C']`
- **WHEN** the round's `NextRoundPlan` is built
- **THEN** `plan.dropped_treatments == ['C']` and `'C'` is absent from
  `plan.treatments`
- **AND** control is never in `droppable` (the engine excludes it before
  asking)

### Requirement: HybridCells is the default structure and reproduces the v0.2 engine

`HybridCells(min_control_weight=0.05, min_explore_weight=0.05)` SHALL be
the default structure and SHALL reproduce the v0.2 engine's behavior
exactly: the 50/50 Control+Explore cold start, the
Control/Explore/Optimized triple with the floor weights, and the
sustained-below-epsilon dropping rule. Constructing
`pt.sequential_experiment` without `structure=` SHALL build `HybridCells`
from the legacy `min_control_weight` / `min_explore_weight` kwargs;
passing both `structure=` and a non-default legacy kwarg SHALL raise
`ValueError` (no silent precedence).

#### Scenario: default path is behavior-identical

- **GIVEN** the seeded K=3 e2e sim scenario
- **WHEN** run with no `structure=` argument
- **THEN** every round's `cells_shipped`, `next_recommendation.cells`,
  and `dropped_treatments` are identical to the pre-structure engine's
  outputs for the same seed

#### Scenario: structure plus legacy kwargs raises

- **WHEN** `pt.sequential_experiment(structure=BatchedThompson(),
  min_control_weight=0.10, ...)` is called
- **THEN** `ValueError` names the conflicting parameters

### Requirement: BatchedThompson is a single-cell continuous Thompson structure

`BatchedThompson(floor=0.02, initial_allocation=None)` SHALL ship as a
structure whose per-round layout is ONE cell (`id='thompson'`) wrapping
`TreePolicy(tree, allocation_map)` at weight 1.0, with the allocation map
computed at `epsilon=floor` (the ε-clip is this structure's load-bearing
identification/drift floor). Its cold start SHALL be one cell carrying
`FixedAllocationPolicy(initial_allocation)`, defaulting to uniform over
all arms including control when `initial_allocation is None`. Its
dropping rule SHALL be the sustained-below-floor rule applied to its own
cell's allocation map.

#### Scenario: per-round layout is one Thompson cell

- **GIVEN** a sim-mode `SequentialExperiment` with
  `structure=BatchedThompson()` past round 1
- **WHEN** `experiment.cells_shipped` is inspected
- **THEN** it contains exactly one cell with id `'thompson'`, weight 1.0,
  and a `TreePolicy` whose allocation map's per-leaf weights are all
  ≥ `floor / K`

#### Scenario: prior-informed round 1

- **GIVEN** `BatchedThompson(initial_allocation={'control': 0.5,
  'a': 0.25, 'b': 0.25})`
- **WHEN** round 1 advances
- **THEN** the single shipped cell's policy assigns by those weights and
  the realized propensities recorded in the round data reflect them

#### Scenario: flat-prior round 1 is uniform

- **GIVEN** `BatchedThompson()` (no initial allocation) with treatments
  `['control', 'a', 'b']`
- **WHEN** round 1 advances
- **THEN** the single cell's policy is a uniform allocation over all
  three arms

#### Scenario: the loop completes without a control cell

- **GIVEN** a sim-mode K=3 run with `structure=BatchedThompson()`
- **WHEN** the schedule runs to completion
- **THEN** every round produces cell observations, a `NextRoundPlan`, and
  graduation evaluation without error (no `'control'`-cell requirement
  anywhere on the path)

### Requirement: EvorGatedCells is an EVOR-gated deterministic delivery structure

The library SHALL ship `EvorGatedCells(min_control_weight=0.05,
min_explore_weight=0.05, evor_tolerance, sustained_rounds=2,
challenger_weight=0.10)`: a structure whose argmax delivery cell (each
leaf routed 100% to its posterior-leader arm) takes a weight equal to
the discretionary traffic
(above the Control/Explore floors) times the population share of
RESOLVED segments, where a segment is resolved when its `segment_evor`
value is below `evor_tolerance` under each of the last
`sustained_rounds` rounds' posteriors (the current tree's segment rules
evaluated against past posteriors). Unresolved segments SHALL receive a
runner-up challenger cell at `challenger_weight` in the same round they
are detected (exploration opens immediately; only sustained low EVOR
closes it). `evor_tolerance` is keyword-required with no default.

#### Scenario: delivery weight grows with resolved population share

- **GIVEN** a planted history where segments covering 40% of the
  population have EVOR below tolerance for two consecutive rounds and
  the rest do not
- **WHEN** `cells(...)` is built with default floors
- **THEN** the argmax delivery cell's weight equals
  `0.90 × 0.40 − challenger_weight` adjustments per the layout rule,
  the unresolved remainder of discretionary traffic sits in the Explore
  cell, and every delivery-cell leaf routes 100% to its leader arm

#### Scenario: a single low-EVOR round does not convert a segment

- **GIVEN** a segment whose EVOR falls below tolerance in the latest
  round only (`sustained_rounds=2`)
- **WHEN** the next round's cells are built
- **THEN** the segment is NOT counted as resolved (no delivery-weight
  contribution from it)

#### Scenario: challenger opens the same round EVOR rises

- **GIVEN** a round whose tree contains at least one unresolved segment
- **WHEN** `cells(...)` is built
- **THEN** a challenger cell is present whose `TreePolicy` routes
  unresolved segments to the runner-up arm and resolved segments to the
  leader arm

### Requirement: Calibration-sensitive structures escalate the uncalibrated warning

Structures whose allocation consumes draw-level probability functionals SHALL declare `calibration_sensitive = True`
(`BatchedThompson`, `EvorGatedCells`; the engine reads the attribute
with a False default), and the loop's once-per-experiment uncalibrated
warning SHALL, for such structures, name the structure and the
uncorrected functional it acts on (P(best) / EVOR) instead of the
generic interval-coverage text. Same
`UncalibratedWarning` category, same once-per-experiment and stacklevel
behavior.

#### Scenario: BatchedThompson uncalibrated warns specifically

- **GIVEN** `pt.sequential_experiment(structure=BatchedThompson(), ...)`
  with `calibration=None`
- **WHEN** the first round advances
- **THEN** exactly one `UncalibratedWarning` is emitted whose message
  names `BatchedThompson` and states that the win-frequency
  probabilities driving allocation are not corrected by the calibration
  artifact's interval-level remapping

#### Scenario: the default structure keeps the generic warning

- **GIVEN** a default-structure experiment with `calibration=None`
- **WHEN** the first round advances
- **THEN** the warning text is the existing generic interval-coverage
  message, unchanged

### Requirement: Structure independence of the loop's supporting machinery

The loop's supporting machinery SHALL function for any conforming
structure — graduation rules, per-visitor propensity recording, and the
experiment visualizations: they consume
posterior quantities, recorded assignments, and the duck-typed cell list
respectively, never the Control/Explore/Optimized layout by name.

#### Scenario: viz renders a single-cell history

- **GIVEN** a completed `BatchedThompson` run's history
- **WHEN** `pt.viz.plot_cells(experiment.cells_shipped)` and
  `pt.viz.experiment_evolution_gif(history, path)` are called
- **THEN** both render without error (one bar; per-frame tree panel as
  usual)

#### Scenario: graduation operates unchanged

- **GIVEN** a `BatchedThompson` run whose posterior meets the default
  graduation thresholds for a (treatment, segment) pair over sustained
  rounds
- **WHEN** `exp.graduation_candidates()` is called
- **THEN** the candidate is returned exactly as it would be under
  `HybridCells`
