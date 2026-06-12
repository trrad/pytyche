# Sequential Experiment Loop

## Purpose

The L1 operator surface: `pt.sequential_experiment(...)` returns a stateful, iterable `SequentialExperiment` that advances round by round — pull data through the `Generator` contract, fit on the cumulative data, analyze, score cells, recommend the next round. Includes the per-round `Experiment` snapshot, the sim-mode generator adapter, `Schedule`s, `pt.check_setup`, notebook rendering of the summary surface, warn-once semantics, history/state accessors, per-round cell overrides, and `run_to_completion`.

## Requirements

### Requirement: pt.sequential_experiment returns a stateful iterable SequentialExperiment

The public entry point `pt.sequential_experiment(*, generator, schedule, treatments, cells=None, min_control_weight=0.05, min_explore_weight=0.05, max_segment_depth=3, min_segment_share=0.10, calibration=None, graduation_rule=None, seed=0, progress=False)` SHALL return a stateful `SequentialExperiment` instance. `progress=False` (the default) keeps every round's fit silent on stdout; `progress=True` is passed through to each round's `fit_hurdle_bcf(progress=True)` (owner-approved interactive-UX design, 2026-06-12). (A `hypothesized_segments` parameter was considered and dropped from the v0.2 signature — owner decision 2026-06-11; the declared level-partition design recorded in the archived `pytyche-l2-power-user-api` design.md is the follow-up's starting point.) The instance SHALL be iterable: `next(exp)` advances the experiment by one round and returns the resulting `Experiment` snapshot. `for r in exp` iterates rounds until the schedule's `n_rounds` is exhausted (raising `StopIteration` at that point) or until the operator breaks. The constructor signature SHALL be canonical and locked at change-archive.

Configuration is fixed at construction. Per-round overrides happen at `advance()` call time, not via mutating the SequentialExperiment instance.

#### Scenario: Constructor returns a SequentialExperiment instance
- **WHEN** `pt.sequential_experiment(generator=g, schedule=pt.GeometricSchedule(initial=10_000, growth=2.0, n_rounds=3), treatments=['control', 'low_promo', 'free_ship'], seed=42)` is called with a valid generator
- **THEN** the returned object is an instance of `pytyche.experiment.SequentialExperiment`
- **AND** `iter(exp)` returns the same object (the SequentialExperiment is its own iterator)
- **AND** `exp.history` is an empty list

#### Scenario: next(exp) advances by one round
- **GIVEN** a constructed SequentialExperiment with `n_rounds=3` and an empty history
- **WHEN** `next(exp)` is called
- **THEN** the returned value is an `Experiment` instance
- **AND** `exp.history` has length 1 and contains that Experiment
- **AND** `exp.current_round_idx == 1`
- **AND** the Experiment's `round_idx` is 0

#### Scenario: Iteration stops when schedule exhausted
- **GIVEN** a constructed SequentialExperiment with `n_rounds=3` whose history has length 3
- **WHEN** `next(exp)` is called
- **THEN** `StopIteration` is raised
- **AND** the history remains length 3 (no partial round appended)

#### Scenario: Open-ended schedules do not raise StopIteration
- **GIVEN** a SequentialExperiment with `schedule=pt.GeometricSchedule(initial=10_000, growth=2.0)` (no `n_rounds`)
- **WHEN** `next(exp)` is called any number of times
- **THEN** the call succeeds and appends a round to history
- **AND** the operator is responsible for stopping the loop

### Requirement: The Experiment per-round snapshot composes existing public types

Each round SHALL produce an `Experiment` carrying the round index, observed data, analysis result, cells shipped, per-cell observations, the next round's recommendation, and (sim-only) the truth comparison. The Experiment SHALL be a frozen dataclass; instances MUST be immutable.

The Experiment SHALL compose the existing public `ObservedExperimentData` and `AnalysisResult` types from `pytyche.contracts` rather than redefining them. The cell-related fields, recommendation, and truth comparison are new and live on `pytyche.experiment`.

#### Scenario: Experiment carries the documented fields
- **GIVEN** an Experiment from `next(exp)`
- **THEN** `experiment.round_idx` is a non-negative int
- **AND** `experiment.observed` is an `ObservedExperimentData`
- **AND** `experiment.analysis` is an `AnalysisResult` (the derived analysis output: comparisons + segments + recommendation + per-visitor CATEs; existing public type from `pytyche.contracts`)
- **AND** `experiment.posterior` is a `HurdleBCFResult` (the raw joint posterior — root primitive from which the analysis fields are derived; sibling field to `analysis`, not nested under it)
- **AND** `experiment.analysis.posterior is experiment.posterior` (one joint posterior per round; the sibling fields reference the same object)
- **AND** `experiment.observed` is an alias property returning `experiment.posterior.observed` (shorthand for the most common access pattern; no duplicate storage)
- **AND** `experiment.cells_shipped` is a `list[Cell]` whose weights sum to 1.0 within `1e-6`
- **AND** `experiment.cell_observations` is a `list[CellObservation]` matching the `cells_shipped` order
- **AND** `experiment.next_recommendation` is a `NextRoundPlan`
- **AND** `experiment.truth_comparison` is a `TruthComparison` or `None`
- **AND** `experiment.summary_one_line()` returns a non-empty string

#### Scenario: Experiment dataclass fields are frozen
- **WHEN** an attempt is made to assign to `experiment.round_idx`, `experiment.cells_shipped`, or any other declared dataclass field
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: min_segment_share threads through to the recommendation engine's tree fit
- **GIVEN** a `SequentialExperiment` constructed with `min_segment_share=0.15`
- **WHEN** `next(exp)` advances a round and the recommendation engine fits the policy tree
- **THEN** the resulting `experiment.next_recommendation.tree` is a `PolicyTreeResult` whose segments all carry `population_share >= 0.15`
- **AND** the constructor signature's default `min_segment_share` is `0.10`

#### Scenario: experiment.posterior carries K-arm shapes when treatments has K >= 3
- **GIVEN** a `SequentialExperiment` constructed with `treatments=["control", "low_promo", "free_ship"]` (K=3)
- **WHEN** `r = next(exp)` advances a round on a hurdle-shape generator
- **THEN** `r.posterior` is a `HurdleBCFResult` with K=3-arm shaped fields populated (per the multi-arm-joint-hurdle-bcf MODIFIED `HurdleBCFResult` shape)
- **AND** `r.posterior.fit_policy_tree(max_depth=3)` succeeds and returns a `PolicyTreeResult` whose `allocation_map` per-leaf dicts have K=3 entries
- **AND** `r.posterior.thompson_allocation(segments=...)` returns per-segment dicts with K=3 entries

#### Scenario: experiment.observed is a property aliasing posterior.observed
- **GIVEN** an `Experiment` returned by `next(exp)`
- **WHEN** `experiment.observed` is accessed
- **THEN** the returned object is the same instance as `experiment.posterior.observed` (verified by `is`-identity)
- **AND** the property has no setter (attempting assignment raises `AttributeError`, not `FrozenInstanceError`)

### Requirement: The generator callable is the single data-source contract

The `generator` parameter on `pt.sequential_experiment(...)` SHALL be a callable conforming to `Callable[[int, NextRoundPlan], tuple[ObservedExperimentData, CalibrationTruth | None]]`. The library invokes `generator(round_idx, current_plan)` at the start of each round, where `current_plan` is the previous round's `NextRoundPlan` (or a default round-1 plan with the cold-start cell structure for round 0).

The generator's two return values distinguish sim mode from real-data mode by the truth value: sim mode returns `(data, truth)` with `truth` non-None; real-data mode returns `(data, None)`. The library does not branch on mode; the truth-comparison fields on the Experiment populate when `truth is not None`.

The returned truth's per-visitor arrays SHALL align with the ROUND's concatenated visitor rows — `pd.concat([v.visitors for v in data.variants])` in variant-list order, the same `AlignedVisitorArray` convention the rest of the library uses. A generator that assigns visitors to arms after sampling (the sim adapter does) must permute its truth arrays from generation order into that concat order before returning; truth left in generation order silently pairs visitors with other visitors' potential outcomes downstream.

#### Scenario: Sim-adapter truth arrays ride with their visitors
- **GIVEN** a sim-adapter round generated with a near-degenerate severity (`severity_sigma` ≈ 0), so a converter's observed revenue equals its true per-arm severity mean
- **WHEN** each converted row's observed `revenue` is compared against `truth.m_per_visitor[realized arm]` at that row's position
- **THEN** the values agree within floating-point tolerance for every converted row (any truth mis-permutation pairs rows with other visitors' surfaces and fails this on most rows)

#### Scenario: Generator is invoked at round start with the prior plan
- **GIVEN** a SequentialExperiment with a generator that records its inputs to a list
- **WHEN** `next(exp)` is called for round 0
- **THEN** the generator was invoked exactly once with `round_idx=0` and a `NextRoundPlan` as the second argument
- **AND** the plan carries the default round-1 cell structure (Control + Explore at 50/50)

#### Scenario: Sim mode populates truth_comparison
- **GIVEN** a SequentialExperiment with a generator that returns `(data, truth)` where `truth` is a non-None CalibrationTruth
- **WHEN** `next(exp)` is called
- **THEN** the returned Experiment has `truth_comparison` populated as a `TruthComparison` instance

#### Scenario: Real-data mode leaves truth_comparison None
- **GIVEN** a SequentialExperiment with a generator that returns `(data, None)`
- **WHEN** `next(exp)` is called
- **THEN** the returned Experiment has `truth_comparison is None`

#### Scenario: Round data without the reserved cell column raises
- **GIVEN** a SequentialExperiment whose generator returns observed data lacking the reserved `cell` column
- **WHEN** `next(exp)` is called
- **THEN** `ValueError` is raised naming the `cell` column requirement
- **AND** no partial round is appended to `history`

#### Scenario: Round data carrying unknown cell ids raises
- **GIVEN** a SequentialExperiment whose round data's `cell` column contains an id matching no cell in the round's plan
- **WHEN** `next(exp)` is called
- **THEN** `ValueError` is raised naming the unknown id(s)
- **AND** no partial round is appended to `history`

#### Scenario: Round data with variant names outside the treatments universe raises
- **GIVEN** a SequentialExperiment constructed with `treatments=['control', 'treatment']` whose generator returns observed data containing a variant named outside that universe
- **WHEN** `next(exp)` is called
- **THEN** `ValueError` is raised naming the out-of-universe variant
- **AND** no partial round is appended to `history`

### Requirement: The sim-mode generator adapter assigns per the plan's cells and records realized propensities

The shipped sim-mode adapter (the wrapper exposing `pytyche.generators` templates as a `Generator`-conforming callable) SHALL be exposed as `pt.simulated_experiment_generator(*, template, metric, effect_scale, K, seed=0, treatment_names=None, **template_kwargs) -> Generator` (owner-approved shape 2026-06-12 — this one call is the tutorial's generator-construction cell; `treatment_names=` added by owner ruling 2026-06-12). It SHALL assign each synthetic visitor per the plan's cell structure: visitors are allocated to cells by cell weight, then each visitor's treatment is drawn from that cell's `policy.assign(features, rng)` — `TreePolicy` routing happens at data-generation time, driving the template's `assign_and_observe` through its external `treatment_assignment` hook. The adapter SHALL NOT fall back to the templates' fixed `treatment_probabilities` path when a plan carries policy-routed cells.

`treatment_names=` renames the template's variants for the experiment's narrative (position 0 is the baseline; positions follow the template's arm order). It is presentation-only: truth arrays are positional and SHALL be unchanged by renaming. The adapter SHALL validate the list carries exactly K unique names.

The shipped adapter is K ≥ 3 only (owner decision 2026-06-12): the generator core's external `treatment_assignment` hook exists only for multi-arm truth, and the K = 2 paired sampling path is bit-identical-pinned — extending it is generator-core work outside this capability's boundary. At K = 2 the adapter constructor SHALL raise a clear error pointing at K ≥ 3 or a custom generator; K = 2 sequential experiments remain fully supported through custom/real-data generators, and the reserved K = 2 `propensity` column remains the documented recording channel for them.

The adapter SHALL record each visitor's realized assignment propensities — the cell-weight-blended per-treatment probabilities `P(Z = k | x, plan) = Σ_c w_c · P_policy_c(k | x)` — into the reserved propensity columns of the returned `ObservedExperimentData` (`propensity` at K = 2; `propensity_1..propensity_{K−1}` at K ≥ 3, per the `bcf-public-api` observed-data extraction contract). Estimators continue to ignore these columns in v0.2 (the extraction adapter excludes them from the feature matrix; consumption is future estimator work for adaptively-collected data) — recording is continuity with the legacy validated loop and the prerequisite for any future design-based estimator.

The adapter SHALL likewise record each visitor's cell membership — the id of the plan cell that allocated the visitor — into the reserved `cell` column of the visitors frame (`bcf-public-api` reserves it out of the feature matrix). Membership is recorded at generation time because it is not derivable from the treatment received (an Explore-cell visitor can draw control). The loop consumes the column to compute per-cell observations; real-data generators carry the same recording obligation, documented with the Generator contract.

#### Scenario: Optimized-cell visitors route through TreePolicy at data-generation time
- **GIVEN** a `NextRoundPlan` whose Optimized cell carries a `TreePolicy` whose `allocation_map` concentrates ≥ 0.9 weight on treatment `t` in leaf `l`
- **WHEN** the sim-mode adapter generates a round from that plan
- **THEN** among visitors assigned to the Optimized cell whose features route to leaf `l`, the empirical fraction receiving treatment `t` is consistent with the allocation weight (within sampling tolerance)
- **AND** the template's `assign_and_observe` was driven via its `treatment_assignment` hook (not the fixed `treatment_probabilities` path)

#### Scenario: Realized propensities populate the reserved columns
- **GIVEN** a K = 3 SequentialExperiment in sim mode with a plan carrying Control + Explore + Optimized cells
- **WHEN** the sim-mode adapter returns the round's `ObservedExperimentData`
- **THEN** the visitors frame carries `propensity_1` and `propensity_2` columns with every value in `[0, 1]`
- **AND** each row equals the cell-weight blend `Σ_c w_c · P_policy_c(k | x)` for that visitor (within floating-point tolerance)

#### Scenario: The adapter rejects K = 2
- **WHEN** `pt.simulated_experiment_generator(template='clustered_realistic', metric='revenue_per_visitor', effect_scale=0.3, K=2, seed=0)` is called
- **THEN** an error is raised whose message points at K ≥ 3 and at writing a custom generator for K = 2
- **AND** no Generator callable is returned

#### Scenario: The adapter call returns a Generator-conforming callable
- **WHEN** `generator = pt.simulated_experiment_generator(template='clustered_realistic', metric='revenue_per_visitor', effect_scale=0.3, K=3, seed=42)` is called
- **THEN** `generator(0, plan)` with a valid round-0 plan returns a `(ObservedExperimentData, CalibrationTruth)` tuple with non-None truth
- **AND** an unknown `template=` name raises `ValueError` naming the registered templates

#### Scenario: Cell membership populates the reserved cell column
- **GIVEN** a sim-mode round generated from a plan carrying Control + Explore + Optimized cells
- **WHEN** the adapter returns the round's `ObservedExperimentData`
- **THEN** every visitors row carries a `cell` value equal to the id of the plan cell that allocated it
- **AND** the set of distinct `cell` values is a subset of the plan's cell ids

#### Scenario: treatment_names renames variants without touching truth
- **GIVEN** two adapters constructed identically except one passes `treatment_names=['control', 'low_promo', 'free_ship']` at K = 3
- **WHEN** both generate the same round from the same plan (cells routing over the respective name universes)
- **THEN** the renamed adapter's variant names are exactly `['control', 'low_promo', 'free_ship']` in template arm order
- **AND** both rounds' truth arrays are numerically identical (renaming is presentation-only)
- **AND** a `treatment_names` list whose length is not K, or with duplicate names, raises `ValueError`

### Requirement: Schedule protocol drives per-round visitor counts

The `Schedule` protocol SHALL expose:
- `n_rounds: int | None` (None signals open-ended)
- `next_round_size(rounds_completed: int) -> int | None` (None signals stop)

Three shipped implementations SHALL be available:
- `GeometricSchedule(initial: int, growth: float = 2.0, n_rounds: int | None = None)` — doubling-batch schedule per Perchet 2016 / Esfandiari 2021 / Che & Namkoong 2023
- `FixedSchedule(per_round: int, n_rounds: int)` — flat per-round count
- `ExplicitSchedule(sizes: list[int])` — user-supplied per-round counts

All three are frozen dataclasses; instances are immutable.

#### Scenario: GeometricSchedule produces doubling sizes
- **GIVEN** `schedule = pt.GeometricSchedule(initial=10_000, growth=2.0, n_rounds=3)`
- **WHEN** `schedule.next_round_size(0)`, `schedule.next_round_size(1)`, `schedule.next_round_size(2)`, `schedule.next_round_size(3)` are called
- **THEN** the values are `10_000`, `20_000`, `40_000`, and `None` respectively

#### Scenario: FixedSchedule produces a flat sequence
- **GIVEN** `schedule = pt.FixedSchedule(per_round=20_000, n_rounds=3)`
- **WHEN** `schedule.next_round_size(0)`, `schedule.next_round_size(1)`, `schedule.next_round_size(2)`, `schedule.next_round_size(3)` are called
- **THEN** the values are `20_000`, `20_000`, `20_000`, and `None` respectively

#### Scenario: ExplicitSchedule honors user list
- **GIVEN** `schedule = pt.ExplicitSchedule(sizes=[12_000, 18_000, 35_000])`
- **WHEN** `schedule.n_rounds` is inspected
- **THEN** the value is `3`
- **AND** `schedule.next_round_size(0)`, `(1)`, `(2)`, `(3)` return `12_000`, `18_000`, `35_000`, `None`

#### Scenario: Custom Schedule implementations conform to the protocol
- **GIVEN** a user-defined class implementing `Schedule` with `n_rounds=None` and a custom `next_round_size`
- **WHEN** the instance is passed as `schedule=` to `pt.sequential_experiment(...)`
- **THEN** construction succeeds (no isinstance() check requires a shipped class)
- **AND** the SequentialExperiment honors the custom schedule's per-round sizes

### Requirement: pt.check_setup returns a SetupReport

The top-level `pt.check_setup()` callable SHALL inspect the pytyche runtime and return a frozen `SetupReport` with fields documented by the glossary entry. The call also prints a human-readable summary to stdout for notebook / interactive use. The print and the returned object carry the same content.

The `SetupReport` carries:
- `pytyche_version: str`
- `jax_devices: list[str]`
- `cuda_available: bool`
- `bartz_version: str`
- `calibration_registry: list[str]` (shipped artifact names; `[]` when the wheel bundles no calibration data)
- `recommended_install: str | None` (populated when CUDA is absent or another setup gap is detected)

`check_setup()` SHALL be idempotent — calling it twice has no side effects beyond the second print.

#### Scenario: SetupReport returns the documented fields
- **WHEN** `pt.check_setup()` is called
- **THEN** the returned object is a `SetupReport` instance with non-None values for `pytyche_version`, `jax_devices`, `cuda_available`, `bartz_version`, `calibration_registry`
- **AND** `recommended_install` is `None` when the CUDA wheel is installed and JAX reports a CUDA device; otherwise the field is a non-empty string (its wording is presentation, not contract — content-not-format)

#### Scenario: SetupReport is frozen
- **WHEN** an attempt is made to assign to `report.cuda_available`
- **THEN** `dataclasses.FrozenInstanceError` is raised

#### Scenario: Calibration registry lists the bundled artifacts
- **WHEN** `pt.check_setup().calibration_registry` is inspected
- **THEN** the list equals the artifact names present under `pytyche/_data/calibration/` (empty when none are bundled)
- **AND** the shipped `'clustered_realistic_v1'` entry lands with the parallel calibration-track change — this capability ships the registry plumbing and the directory as wheel `package-data`

#### Scenario: check_setup is idempotent
- **WHEN** `pt.check_setup()` is called twice in the same process
- **THEN** both calls succeed and return equivalent SetupReport instances
- **AND** the calls produce no warnings or side effects beyond the printed summary

### Requirement: The summary surface renders informatively in notebooks

The sequential summary types — `Experiment`, `NextRoundPlan`, `CellObservation`, `GraduationCandidate`, and `SetupReport` — SHALL provide an informative text `__repr__`, and all but `GraduationCandidate` SHALL additionally provide `_repr_html_` for notebook/HTML rendering (owner-approved design 2026-06-12; exact layout is unpinned — the contract is content). `AnalysisResult` — rendered directly by the canonical tutorial's analysis cells — SHALL likewise provide `_repr_html_` (comparisons, segments, recommendation as structured tables; owner review finding 2026-06-12: the text wall was the page's worst information hierarchy). Renderings reference segments by their rule descriptions, never by raw nested dataclass reprs. A rendering SHALL surface the type's load-bearing identifiers (round index and shipped cell ids for `Experiment`; cell ids, weights, and policy descriptions for `NextRoundPlan`; cell id and member count for `CellObservation`; treatment, segment rule, and sustained-round count for `GraduationCandidate`) and SHALL NOT embed raw posterior or array state. `SetupReport`'s `__repr__` carries the same content as the summary `check_setup()` prints.

#### Scenario: An Experiment renders as a round dashboard, not a state dump
- **GIVEN** a completed round's `Experiment`
- **WHEN** `repr(experiment)` or `experiment._repr_html_()` is rendered
- **THEN** the rendering names the round index and every shipped cell id
- **AND** no raw array state appears in the rendering

#### Scenario: A bare check_setup() cell renders consistently
- **WHEN** `report = pt.check_setup()` then `repr(report)` is rendered
- **THEN** the repr carries the same content as the printed summary

### Requirement: Auto-warn-once on no-CUDA at first fit

On the first call to any public fit entry (`fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, or the internal fit path through `pt.sequential_experiment`'s round advancement) in a process where `jax.devices()` returns no CUDA device, the library SHALL emit `UserWarning` pointing at the user's fit call site. The warning message directs the user to the GPU install path (`uv add 'pytyche[gpu]'`) and the suppression env var (`PYTYCHE_SUPPRESS_GPU_WARNING=1`); its wording is presentation, not contract — tests pin the category, the once-per-process semantics, and the suppression switching, never message substrings (content-not-format). The warning fires once per process; subsequent fit calls SHALL NOT re-warn.

The warning is suppressible via `PYTYCHE_SUPPRESS_GPU_WARNING=1` or standard `warnings.filterwarnings(...)` rules.

#### Scenario: First fit on no-CUDA emits the warning
- **GIVEN** a process where `jax.devices()` returns a list with no CUDA device
- **WHEN** `fit_continuous_bcf(...)` is called for the first time
- **THEN** exactly one `UserWarning` is emitted

#### Scenario: Subsequent fits do not re-warn
- **GIVEN** a process where the first fit has already emitted the no-CUDA warning
- **WHEN** any further public fit entry is called
- **THEN** no `UserWarning` is emitted on those subsequent calls

#### Scenario: Suppression env var silences the warning
- **GIVEN** `os.environ['PYTYCHE_SUPPRESS_GPU_WARNING'] = '1'` before the first fit
- **WHEN** the first fit runs in a no-CUDA process
- **THEN** no `UserWarning` is emitted

#### Scenario: CUDA-present processes never warn
- **GIVEN** a process where `jax.devices()` returns at least one CUDA device
- **WHEN** any public fit entry is called any number of times
- **THEN** no no-CUDA `UserWarning` is emitted

### Requirement: SequentialExperiment exposes history and state accessors

The SequentialExperiment instance SHALL expose read-only accessors for its accumulated state:

- `history: list[Experiment]` — append-only across rounds; never mutated in place
- `latest: Experiment | None` — `history[-1]` if non-empty, else None
- `current_round_idx: int` — equal to `len(history)`
- `next_recommendation: NextRoundPlan | None` — the recommendation for the next round (from the latest Experiment's `next_recommendation`); `None` if history is empty

History entries SHALL never be removed or modified after append. The SequentialExperiment SHALL NOT expose a method that mutates a past Experiment.

#### Scenario: history is append-only across iterations
- **GIVEN** a SequentialExperiment with two rounds completed
- **WHEN** `exp.history[0]` is read, then `next(exp)` is called, then `exp.history[0]` is read again
- **THEN** the two reads return the same Experiment instance (no mutation)
- **AND** the new `exp.history[2]` is the latest Experiment

#### Scenario: Accessor values are consistent
- **GIVEN** a SequentialExperiment with three rounds completed
- **WHEN** `exp.latest`, `exp.current_round_idx`, `exp.next_recommendation` are read
- **THEN** `exp.latest is exp.history[-1]`
- **AND** `exp.current_round_idx == len(exp.history) == 3`
- **AND** `exp.next_recommendation is exp.latest.next_recommendation`

### Requirement: advance accepts cell overrides

`SequentialExperiment.advance(cells: list[Cell] | None = None)` SHALL be a public method that advances the experiment by one round. When `cells` is None, the previous round's `next_recommendation.cells` is used. When `cells` is supplied, it overrides the recommendation for this round only — subsequent rounds revert to the recommendation engine's proposals.

The library SHALL validate that override `cells` weights sum to 1.0 within `1e-6` tolerance; deviations raise `ValueError`. The library SHALL NOT enforce `min_control_weight` / `min_explore_weight` floors against operator overrides (the floors apply to engine-proposed plans only).

`__next__` and `advance(cells=None)` SHALL be equivalent.

#### Scenario: advance() with no override matches __next__
- **GIVEN** a SequentialExperiment with no rounds completed
- **WHEN** `exp.advance()` is called
- **THEN** the result is equivalent to calling `next(exp)` on a fresh equivalent SequentialExperiment

#### Scenario: advance(cells=...) overrides the recommendation for that round
- **GIVEN** a SequentialExperiment with one round completed
- **WHEN** `exp.advance(cells=[Cell('control', BaselinePolicy(), 0.4), Cell('explore', UniformPolicy(over=treatments), 0.6)])` is called
- **THEN** the resulting Experiment's `cells_shipped` is the supplied list (not the recommendation engine's proposal)

#### Scenario: Cell-weight sum validation raises on bad input
- **WHEN** `exp.advance(cells=[Cell('c', BaselinePolicy(), 0.4), Cell('e', UniformPolicy(over=treatments), 0.4)])` is called (weights sum to 0.8)
- **THEN** `ValueError` is raised with a message mentioning the weight sum

### Requirement: run_to_completion advances until schedule exhausted

`SequentialExperiment.run_to_completion()` SHALL iterate `__next__` until the schedule reaches `n_rounds` or until a graduation candidate emerges. Returns the SequentialExperiment for chaining.

On schedules with `n_rounds=None` (open-ended), `run_to_completion()` SHALL raise `ValueError` rather than loop forever — the operator must provide a stop condition.

#### Scenario: run_to_completion completes a bounded schedule
- **GIVEN** `exp = pt.sequential_experiment(schedule=pt.GeometricSchedule(initial=10_000, growth=2.0, n_rounds=3), ...)` with no rounds yet
- **WHEN** `exp.run_to_completion()` is called
- **THEN** the call returns `exp`
- **AND** `len(exp.history) == 3`

#### Scenario: run_to_completion raises on open-ended schedule
- **GIVEN** `exp = pt.sequential_experiment(schedule=pt.GeometricSchedule(initial=10_000, growth=2.0), ...)` (no `n_rounds`)
- **WHEN** `exp.run_to_completion()` is called
- **THEN** `ValueError` is raised with a message naming `n_rounds`
