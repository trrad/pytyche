# Experiment Cells

## Purpose

The assignment-structure primitives for adaptive experiments: `Cell` as the traffic-cohort unit, the `Policy` protocol with the shipped Baseline/Uniform/Tree variants, Thompson allocation from posterior to per-treatment weights, the operator-facing control/explore floors, the cold-start round-1 structure, and the per-cell observed-performance scoreboard (`CellObservation`).

## Requirements

### Requirement: Cell is the assignment-cohort primitive

A `Cell` SHALL be a frozen dataclass carrying:
- `id: str` — operator-facing identifier (e.g., `'control'`, `'explore'`, `'optimized_v1'`)
- `policy: Policy` — the routing rule for this cell
- `weight: float` — share of the round's traffic assigned to this cell; `0.0 <= weight <= 1.0`

Cell weights across a single round SHALL sum to 1.0 within `1e-6` tolerance. The library validates this invariant whenever a list of cells is consumed (recommendation-engine output or operator override).

#### Scenario: Cell is a frozen dataclass with the documented fields
- **WHEN** a `Cell(id='control', policy=BaselinePolicy(), weight=0.5)` is constructed
- **THEN** the instance carries `id == 'control'`, `policy` an instance of `BaselinePolicy`, `weight == 0.5`
- **AND** attempts to assign to `cell.id`, `cell.policy`, `cell.weight` raise `dataclasses.FrozenInstanceError`

#### Scenario: Cell weights sum to 1.0 across a round
- **GIVEN** a list `cells = [Cell('c', BaselinePolicy(), 0.3), Cell('e', UniformPolicy(over=t), 0.3), Cell('opt', TreePolicy(tree, alloc), 0.4)]`
- **WHEN** the library validates the cell list (at advance time or in a recommendation engine emission)
- **THEN** the sum of `cell.weight` equals 1.0 within `1e-6`
- **AND** no validation error is raised

#### Scenario: Invalid cell-weight sum raises ValueError
- **GIVEN** `cells = [Cell('c', BaselinePolicy(), 0.3), Cell('e', UniformPolicy(over=t), 0.3)]` (sum 0.6)
- **WHEN** the library validates the cell list
- **THEN** `ValueError` is raised with a message mentioning the weight sum

### Requirement: Policy protocol routes per-visitor treatment assignment

The `Policy` protocol SHALL expose:
- `assign(features: np.ndarray, rng: np.random.Generator) -> int` — returns the treatment integer index in `{0, ..., len(treatments) - 1}` for one visitor's features
- `describe() -> str` — human-readable description for prose summaries

Three shipped variants SHALL be available:

- `BaselinePolicy()` — always returns 0 (the control treatment index). Constant; ignores features.
- `UniformPolicy(over: list[str])` — uniform-random over a subset of treatment names. The treatment names map to integer indices via the experiment's treatments list.
- `TreePolicy(tree: DecisionTreeClassifier, allocation_map: dict[int, dict[str, float]])` — routes the visitor's features through the tree to a leaf id, then samples a treatment from the leaf's Thompson allocation.

Operator-defined Policy subclasses (or implementations of the protocol) are accepted on cells — used for hypothesis-driven injection per the follow-up `injecting-your-own-treatment-hypotheses` tutorial.

#### Scenario: BaselinePolicy always returns 0
- **GIVEN** a `BaselinePolicy()` instance
- **WHEN** `policy.assign(features, rng)` is called with any features and any rng
- **THEN** the return value is `0`
- **AND** `policy.describe()` returns a non-empty string

#### Scenario: UniformPolicy samples uniformly over its treatments
- **GIVEN** a `UniformPolicy(over=['control', 'low_promo', 'free_ship'])` and a deterministic rng
- **WHEN** `policy.assign(features, rng)` is called 100 times
- **THEN** every returned index is in `{0, 1, 2}`
- **AND** the empirical fraction of each index is in `[0.20, 0.46]` (sampling tolerance at n=100)

#### Scenario: TreePolicy routes to the leaf's allocation
- **GIVEN** a `TreePolicy(tree, allocation_map={leaf_0: {'control': 0.05, 'low_promo': 0.9, 'free_ship': 0.05}, leaf_1: {'control': 0.5, 'low_promo': 0.25, 'free_ship': 0.25}})` and features that always route to `leaf_0` per the tree
- **WHEN** `policy.assign(features, rng)` is called 100 times with a fresh rng per call (or one rng across calls)
- **THEN** the empirical fraction of returned index `1` (low_promo) is in `[0.85, 0.95]` (sampling tolerance)

#### Scenario: Custom Policy implementations are accepted on cells
- **GIVEN** a user-defined class implementing the `Policy` protocol (has `assign` and `describe`)
- **WHEN** a `Cell` is constructed with the custom Policy as its policy field
- **THEN** the Cell is valid (no isinstance() check requires a shipped Policy class)
- **AND** the cell is honored when supplied to `advance(cells=...)` or as an initial cell

### Requirement: Thompson allocation maps posterior to per-treatment weights

The internal Thompson allocation rule SHALL compute, per segment (leaf of an Optimized cell's tree), `allocation[t] = P(treatment t is best in segment | posterior)` from the joint multi-arm hurdle BCF posterior. The probabilities are normalized to sum to 1 across treatments. The recommendation engine SHALL obtain these allocations by calling the shipped `posterior.thompson_allocation(segments, ...)` primitive (`l2-analysis-primitives` — the shared K ≥ 3 best-arm rule, control included), not by reimplementing the rule.

After the raw probabilities are computed, an ε-clip floor SHALL be applied: every active treatment receives at least `ε / K` of the segment's share, where `K` is the count of active treatments and `ε = 0.02` is the hard-coded default. The clip is followed by renormalization so the allocation still sums to 1.

The allocation is consumed by `TreePolicy`'s `allocation_map` field. `TreePolicy.assign(features, rng)` SHALL implement the per-leaf sampling via the allocation map.

#### Scenario: Thompson allocation sums to 1 per segment
- **GIVEN** an Optimized cell's TreePolicy with K=3 treatments and N segments
- **WHEN** the allocation_map is constructed by the recommendation engine
- **THEN** for each leaf_id, the sum of allocation_map[leaf_id].values() equals 1.0 within `1e-6`

#### Scenario: ε-clip floor holds per segment
- **GIVEN** an Optimized cell's allocation_map for K active treatments
- **WHEN** the allocation values for any segment are inspected
- **THEN** every value is at least `0.02 / K`
- **AND** the values sum to 1.0 within `1e-6`

#### Scenario: ε-clip is internal, not user-facing
- **WHEN** the public `pt.sequential_experiment(...)` signature is inspected
- **THEN** there is no `epsilon` or `epsilon_clip` keyword parameter
- **AND** the ε-clip default (`ε = 0.02`) is implemented in the Thompson allocation layer, not exposed via the L1 surface

### Requirement: min_control_weight and min_explore_weight are operator-facing floors

The `min_control_weight` and `min_explore_weight` parameters on `pt.sequential_experiment(...)` SHALL set guaranteed minimum shares for the Control cell and Explore cell respectively in the recommendation engine's proposed cell structure. The recommendation engine MUST NOT propose a Control cell weight below `min_control_weight` or an Explore cell weight below `min_explore_weight`.

The two parameters must satisfy `min_control_weight + min_explore_weight < 1.0`; the recommendation engine raises `ValueError` at construction time if not. Defaults are `0.05` each (5% floor) per the canonical tutorial.

The floors apply to engine-proposed plans. Operator overrides via `advance(cells=...)` are NOT subject to the floors — the operator is responsible for honoring their own risk-floor policy.

#### Scenario: Engine proposal respects min_control_weight
- **GIVEN** a SequentialExperiment with `min_control_weight=0.05`
- **WHEN** the recommendation engine proposes the next round's cells after round 1
- **THEN** the Control cell's weight is `>= 0.05`
- **AND** the proposal carries exactly one cell with id `'control'`

#### Scenario: Engine proposal respects min_explore_weight
- **GIVEN** a SequentialExperiment with `min_explore_weight=0.05`
- **WHEN** the recommendation engine proposes the next round's cells after round 1
- **THEN** the Explore cell's weight is `>= 0.05`
- **AND** the proposal carries exactly one cell with id `'explore'`

#### Scenario: Constructor validates min-weight sum
- **WHEN** `pt.sequential_experiment(min_control_weight=0.6, min_explore_weight=0.5, ...)` is called
- **THEN** `ValueError` is raised at construction (before any iteration)
- **AND** the message mentions both `min_control_weight` and `min_explore_weight`

#### Scenario: Operator overrides bypass the floors
- **GIVEN** a SequentialExperiment with `min_control_weight=0.05, min_explore_weight=0.05`
- **WHEN** `exp.advance(cells=[Cell('control', BaselinePolicy(), 0.02), Cell('experimental', custom_policy, 0.98)])` is called (Control weight below the floor)
- **THEN** the override is accepted (no floor violation raised)
- **AND** the Experiment's `cells_shipped` reflects the operator's choice
- **AND** the subsequent round's engine proposal still honors the floors

### Requirement: Default round-1 cell structure is Control + Explore at 50/50

When `pt.sequential_experiment(...)` is constructed without an `cells=...` initial-cells override AND round 1 has not yet advanced, the default cell structure for round 1 SHALL be:

- One Control cell (`id='control'`, `policy=BaselinePolicy()`, `weight=0.5`)
- One Explore cell (`id='explore'`, `policy=UniformPolicy(over=treatments)`, `weight=0.5`)

No Optimized cell is included in round 1 (no posterior exists to derive a tree from).

The default is overridable via the constructor's `cells=...` parameter for operators who have priors from prior campaigns.

#### Scenario: Round 1 default ships Control + Explore at 50/50
- **GIVEN** a SequentialExperiment constructed with no `cells=` override
- **WHEN** `next(exp)` advances round 1
- **THEN** `experiment.cells_shipped` contains exactly two cells
- **AND** one is `id='control'` with a `BaselinePolicy` and `weight == 0.5`
- **AND** one is `id='explore'` with a `UniformPolicy(over=treatments)` and `weight == 0.5`

#### Scenario: Initial cells override the round-1 default
- **GIVEN** a SequentialExperiment constructed with `cells=[Cell('control', BaselinePolicy(), 0.3), Cell('explore', UniformPolicy(over=treatments), 0.3), Cell('hypothesis_a', custom_policy, 0.4)]`
- **WHEN** `next(exp)` advances round 1
- **THEN** `experiment.cells_shipped` matches the initial-cells override
- **AND** the round 2 recommendation engine still proposes the Control + Explore + Optimized triple subject to the min-weight floors

### Requirement: CellObservation surfaces per-cell observed performance

After each round, the library SHALL compute a `CellObservation` for each cell in `cells_shipped`. The CellObservation carries:

- `id: str` — matches the cell's id
- `n_visitors: int` — visitors actually assigned to this cell in this round
- `observed_rpv: float` — empirical revenue per visitor in this cell
- `observed_rpv_ci: tuple[float, float]` — 80% credible interval on the cell's RPV from the joint posterior (the library-wide interval convention pinned by `bcf-public-api` — "lift_ci uses the 80% credible interval convention"; owner decision 2026-06-11 reconciling the drafted 90%)
- `lift_vs_control: float` — point estimate of `observed_rpv - control_cell_rpv`
- `lift_vs_control_ci: tuple[float, float]` — 80% credible interval on `lift_vs_control`
- `lift_vs_other_cells: dict[str, float]` — point estimates of lift vs each non-Control cell, keyed by cell id
- `policy_summary: str` — derived from `cell.policy.describe()`

The Control cell's `lift_vs_control` is 0.0 (self-comparison) and its `lift_vs_control_ci` is `(0.0, 0.0)`. Each cell's CI is derived from the joint posterior conditioned on the actual assignment indicators (so cells with low visitor counts have wider CIs).

The CellObservation list in the Experiment SHALL match the `cells_shipped` order.

#### Scenario: CellObservation carries the documented fields
- **GIVEN** an Experiment from a round with three cells (Control, Explore, Optimized)
- **WHEN** `experiment.cell_observations` is inspected
- **THEN** the list has length 3 and matches `experiment.cells_shipped` in id order
- **AND** each CellObservation has non-None `id`, `n_visitors > 0`, `observed_rpv`, `observed_rpv_ci`, `lift_vs_control`, `lift_vs_control_ci`, `lift_vs_other_cells`, `policy_summary`

#### Scenario: Control cell's self-lift is zero
- **GIVEN** a CellObservation for the Control cell
- **WHEN** the `lift_vs_control` and `lift_vs_control_ci` fields are inspected
- **THEN** `lift_vs_control == 0.0`
- **AND** `lift_vs_control_ci == (0.0, 0.0)`

#### Scenario: lift_vs_other_cells covers non-Control cells
- **GIVEN** an Experiment with cells `['control', 'explore', 'optimized']`
- **WHEN** the Optimized cell's CellObservation `lift_vs_other_cells` is inspected
- **THEN** the dict has the key `'explore'` (the other non-Control non-Optimized cell)
- **AND** the dict does NOT have keys `'optimized'` (no self-lift) or `'control'` (covered by `lift_vs_control`)

#### Scenario: Control cell's lift_vs_other_cells is empty by convention
- **GIVEN** a CellObservation for the Control cell
- **WHEN** `cell_obs.lift_vs_other_cells` is inspected
- **THEN** the dict is empty (`{}`)
- **AND** the convention is documented: Control IS the reference cell, so per-other-cell lifts vs Control are carried as those other cells' `lift_vs_control` (negated). Control does not redundantly carry the reverse.
