# experiment-cells (delta)

## ADDED Requirements

### Requirement: FixedAllocationPolicy routes by fixed arm weights

The library SHALL ship `FixedAllocationPolicy(allocation: dict[str, float])` alongside the existing policies: assignment samples an arm by the fixed weights (no features consulted), `describe()` renders the weights, and construction validates that the weights sum to 1.0 within 1e-6 and that every key is in the treatments universe at cell-validation time. This is the prior-informed cold-start carrier for structures with no fitted tree.

#### Scenario: assignment follows the fixed weights
- **GIVEN** `FixedAllocationPolicy({'control': 0.5, 'a': 0.25, 'b': 0.25})` in a shipped cell over many visitors
- **WHEN** the round's realized assignments are inspected
- **THEN** per-arm shares match the weights within sampling tolerance
- **AND** the recorded per-visitor propensities equal the fixed weights exactly

#### Scenario: invalid weights fail at construction
- **WHEN** `FixedAllocationPolicy({'control': 0.5, 'a': 0.6})` is constructed
- **THEN** `ValueError` reports the weight sum

## MODIFIED Requirements

### Requirement: Default round-1 cell structure is Control + Explore at 50/50

When `pt.sequential_experiment(...)` is constructed without a `cells=...` initial-cells override and without a non-default `structure=`, the round-1 cell structure SHALL be the default structure's (`HybridCells`) cold start:

- One Control cell (`id='control'`, `policy=BaselinePolicy()`, `weight=0.5`)
- One Explore cell (`id='explore'`, `policy=UniformPolicy(over=treatments)`, `weight=0.5`)

No Optimized cell is included in round 1 (no posterior exists to derive a tree from). Round-1 cells are owned by the structure's `initial_cells(...)` — a non-default structure supplies its own cold start (e.g. `BatchedThompson`'s single `FixedAllocationPolicy` cell).

The default is overridable via the constructor's `cells=...` parameter for operators who have priors from prior campaigns; the override takes precedence over the structure's cold start for round 1 only.

#### Scenario: Round 1 default ships Control + Explore at 50/50
- **GIVEN** a SequentialExperiment constructed with no `cells=` override and no `structure=`
- **WHEN** `next(exp)` advances round 1
- **THEN** `experiment.cells_shipped` contains exactly two cells
- **AND** one is `id='control'` with a `BaselinePolicy` and `weight == 0.5`
- **AND** one is `id='explore'` with a `UniformPolicy(over=treatments)` and `weight == 0.5`

#### Scenario: Initial cells override the round-1 default
- **GIVEN** a SequentialExperiment constructed with `cells=[Cell('control', BaselinePolicy(), 0.3), Cell('explore', UniformPolicy(over=treatments), 0.3), Cell('hypothesis_a', custom_policy, 0.4)]`
- **WHEN** `next(exp)` advances round 1
- **THEN** `experiment.cells_shipped` matches the initial-cells override
- **AND** from round 2 the experiment's structure proposes cells as usual (for the default structure: the Control + Explore + Optimized triple subject to the min-weight floors)

#### Scenario: A non-default structure owns its cold start
- **GIVEN** a SequentialExperiment with `structure=BatchedThompson()` and no `cells=` override
- **WHEN** `next(exp)` advances round 1
- **THEN** `experiment.cells_shipped` is the structure's `initial_cells(...)` output (one `FixedAllocationPolicy` cell)

### Requirement: CellObservation surfaces per-cell observed performance

After each round, the library SHALL compute a `CellObservation` for each cell in `cells_shipped`. The lift reference SHALL be the control ARM's realized members pooled across all cells (every visitor whose realized assignment is the control variant), not a cell with id `'control'` — so structures without a control cell still produce observations; computation raises only when the control arm has zero realized members in the round (an experiment that cannot measure lift). For the default hybrid structure this reference is a superset of the former control-cell-only reference (it adds the Explore/Optimized cells' control-assigned visitors), a deliberate small numerical change to the reference column. The CellObservation carries:

- `id: str` — matches the cell's id
- `n_visitors: int` — visitors actually assigned to this cell in this round
- `observed_rpv: float` — empirical revenue per visitor in this cell
- `observed_rpv_ci: tuple[float, float]` — 80% credible interval on the cell's RPV from the joint posterior (the library-wide interval convention pinned by `bcf-public-api` — "lift_ci uses the 80% credible interval convention"; owner decision 2026-06-11 reconciling the drafted 90%)
- `lift_vs_control: float` — point estimate of `observed_rpv - control_arm_rpv` (the pooled control-arm reference)
- `lift_vs_control_ci: tuple[float, float]` — 80% credible interval on `lift_vs_control`
- `lift_vs_other_cells: dict[str, float]` — point estimates of lift vs each other cell, keyed by cell id
- `policy_summary: str` — derived from `cell.policy.describe()`

A cell consisting entirely of control-arm visitors (the hybrid's Control cell) has `lift_vs_control` ≈ 0 by construction against the pooled reference; its CI reflects the within-reference sampling split rather than being pinned to `(0.0, 0.0)`. Each cell's CI is derived from the joint posterior conditioned on the actual assignment indicators (so cells with low visitor counts have wider CIs).

The CellObservation list in the Experiment SHALL match the `cells_shipped` order.

#### Scenario: CellObservation carries the documented fields
- **GIVEN** an Experiment from a round with three cells (Control, Explore, Optimized)
- **WHEN** `experiment.cell_observations` is inspected
- **THEN** the list has length 3 and matches `experiment.cells_shipped` in id order
- **AND** each CellObservation has non-None `id`, `n_visitors > 0`, `observed_rpv`, `observed_rpv_ci`, `lift_vs_control`, `lift_vs_control_ci`, `lift_vs_other_cells`, `policy_summary`

#### Scenario: lift reference is the control arm, not a control cell
- **GIVEN** an Experiment from a single-cell `BatchedThompson` round whose realized assignments include control-arm visitors
- **WHEN** `experiment.cell_observations` is computed
- **THEN** it succeeds with one observation whose `lift_vs_control` is measured against the pooled control-arm members
- **AND** computing observations for a synthetic round with zero realized control-arm members raises `ValueError` naming the missing reference

#### Scenario: lift_vs_other_cells covers other cells
- **GIVEN** an Experiment with cells `['control', 'explore', 'optimized']`
- **WHEN** the Explore cell's `lift_vs_other_cells` is inspected
- **THEN** it has entries for the other cell ids
