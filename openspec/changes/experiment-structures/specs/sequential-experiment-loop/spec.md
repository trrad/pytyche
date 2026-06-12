# sequential-experiment-loop (delta)

## MODIFIED Requirements

### Requirement: pt.sequential_experiment returns a stateful iterable SequentialExperiment

The public entry point `pt.sequential_experiment(*, generator, schedule, treatments, cells=None, structure=None, min_control_weight=0.05, min_explore_weight=0.05, max_segment_depth=3, min_segment_share=0.10, calibration=None, graduation_rule=None, seed=0, progress=False)` SHALL return a stateful `SequentialExperiment` instance. `structure=None` builds the default `HybridCells` from the `min_control_weight` / `min_explore_weight` kwargs (the v0.2 behavior, bit-identical); passing both `structure=` and a non-default legacy floor kwarg raises `ValueError` (no silent precedence; see the `experiment-structures` capability). `progress=False` (the default) keeps every round's fit silent on stdout; `progress=True` is passed through to each round's `fit_hurdle_bcf(progress=True)` (owner-approved interactive-UX design, 2026-06-12). (A `hypothesized_segments` parameter was considered and dropped from the v0.2 signature — owner decision 2026-06-11; the declared level-partition design recorded in the archived `pytyche-l2-power-user-api` design.md is the follow-up's starting point.) The instance SHALL be iterable: `next(exp)` advances the experiment by one round and returns the resulting `Experiment` snapshot. `for r in exp` iterates rounds until the schedule's `n_rounds` is exhausted (raising `StopIteration` at that point) or until the operator breaks. The constructor signature SHALL be canonical and locked at change-archive.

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

#### Scenario: structure parameter selects the experiment structure
- **WHEN** `pt.sequential_experiment(..., structure=BatchedThompson())` is constructed
- **THEN** the experiment's cell layouts come from that structure for every round (cold start included)
- **AND** constructing with `structure=None` yields layouts identical to the v0.2 engine's
