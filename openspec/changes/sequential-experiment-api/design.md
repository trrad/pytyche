## Why this design

The L1 sequential experiment API has had a long design pass already: `docs/scratch/api-design-notes-2026-06-03.md` (1900 lines), `docs/scratch/design-session-handoff-2026-06-03.md`, the type stubs at `docs/scratch/v0.2-type-stubs.py`, the glossary at `docs/concepts/glossary.md`, and the canonical tutorial at `docs/tutorials/first-adaptive-experiment.md`. The tutorial is the acceptance criterion. Each tutorial code cell maps to a spec scenario. This design.md does not re-derive those decisions; it specifies the load-bearing architectural choices not surfaced in the proposal's bullet-list format.

The decisions covered below:

1. The state machine + iteration contract — when and how the recommendation engine runs, what state advances.
2. The recommendation engine — what runs per round, in what order, against what data.
3. The cell-construction algorithm — how Control + Explore + Optimized weights get set given the operator's min-weight guarantees.
4. The calibration on-path dispatch — when the SBC correction applies, where it sits in the pipeline.
5. The deprecation path — what happens to `src/pytyche/target/sequential.py`'s public surface.
6. The install + runtime-detection reshape — pyproject changes, auto-warn-once semantics.
7. Open boundaries and what we are not committing to in v0.2.

A design principle worth stating up front: the joint posterior over all model parameters is the root result of each round's fit; discovered segments, per-cell observations, NextRoundPlan, graduation candidates, and Thompson allocations are all derived helpers computed from it. This L1 surface ships the babysat path — the recommendation engine emits the canonical derivation per round and operators iterate, shipping the recommendation as it stands; raw posterior access via `Experiment.posterior` (sibling field on the per-round snapshot) is the escape hatch. The principle has wider scope than this change set: the L2 power-user surface and a derived-visualization / tooling layer ship alongside in v0.2 as `pytyche-l2-power-user-api`, and the posterior-as-root framing is the through-line connecting them. The three-layer result hierarchy (raw `HurdleBCFResult` posterior → derived `AnalysisResult` → sequential `Experiment` wrapper) is documented in `docs/concepts/result-objects.md`.

## State machine and iteration

`SequentialExperiment` is a stateful object. The state is:

```
   _config              Configuration locked at construction
   _history             list[Experiment] — append-only
   _cumulative_data     Concatenation of all rounds' observed data
   _cumulative_truth    Concatenation of all rounds' truths (sim only)
   _current_plan        NextRoundPlan from the latest round
   _rounds_completed    int
   _calibration_state   Whatever state the calibration source needs
                        carried across rounds (e.g. fitted R(p) for
                        per-segment isotonic, if applicable)
```

Iteration advances by one round:

```
   __next__():
     1. plan = self._current_plan
     2. data, truth = self._config.generator(self._rounds_completed, plan)
        # generator is opaque — it decides where the data comes from
     3. self._cumulative_data.append(data)
        self._cumulative_truth.append(truth)  # may be None
     4. analysis, posterior = self._fit_round(cumulative_data, calibration)
        # this is the joint multi-arm hurdle BCF fit on cumulative data
     5. cell_obs = self._compute_cell_observations(plan.cells, data, analysis)
     6. truth_comp = self._compute_truth_comparison(truth, analysis)
        if truth is not None else None
     7. next_plan = self._recommendation_engine(analysis, posterior)
     8. round_obj = Experiment(
          round_idx=self._rounds_completed,
          observed=data,
          analysis=analysis,
          cells_shipped=plan.cells,
          cell_observations=cell_obs,
          next_recommendation=next_plan,
          truth_comparison=truth_comp,
        )
     9. self._history.append(round_obj)
        self._current_plan = next_plan
        self._rounds_completed += 1
     10. return round_obj
```

This is the canonical advance. `__next__` raises `StopIteration` when the schedule's `n_rounds` is reached. For open-ended schedules (`n_rounds=None`), `__next__` always advances; the operator stops by breaking out of the loop or by calling `exp` no further.

`advance(cells=None)` is a public override that takes the same code path but uses the supplied `cells` argument as the round's cell structure rather than `plan.cells`. Used for operator hypothesis injection between rounds (the `injecting-your-own-treatment-hypotheses` tutorial uses this).

`run_to_completion()` runs `__next__` until either the schedule is exhausted or a graduation candidate emerges. Returns self for chaining. Useful for non-interactive scripted runs.

### Why a stateful class (not a functional `analyze_rounds(rounds=[...])`)

The functional shape was considered. Two failure modes pushed the design to stateful:

- **Operator workflow shape.** Growth teams ship round N, observe data, fit, decide round N+1, ship, repeat. The stateful object matches this rhythm one-to-one. A functional `pt.analyze_rounds(rounds=[r1, r2, r3])` would force operators to either (a) re-pass the full history on every call (cumulative-history-passing pattern, awkward) or (b) cache the previous result themselves (state management leaks into operator code).
- **Calibration state.** Calibration carries fitted state across rounds (e.g., per-segment isotonic R(p) curves fitted on the current sweep). The stateful object owns this; a functional API would have to thread it through every call.

The trade-off accepted: testing is slightly harder because the state graph is exposed. Mitigated by snapshot-based fingerprints (round-by-round result snapshots) being the canonical test contract, not state-graph introspection.

### Generator contract

The `Generator` callable signature is:

```
   Generator = Callable[
       [int, NextRoundPlan],
       tuple[ObservedExperimentData, CalibrationTruth | None],
   ]
```

The generator gets the round index and the previous round's `NextRoundPlan` (carrying the recommended cell structure). It is opaque to the library — the library does not introspect what the generator does between receiving `(round_idx, plan)` and returning `(data, truth)`. This is the boundary between "library knows how to run the loop" and "operator/DGP knows where the data comes from."

In sim mode, the generator is a pytyche DGP template that synthesizes observed data from the plan's cell structure plus the template's potential-outcomes truth, returning both. In real-data mode, the generator is an operator-supplied callable that hits the experimentation platform, pulls the round's observed data, and returns `(data, None)`.

The library does not branch on mode. The truth-comparison fields populate when `truth is not None`, are absent otherwise. Same code path for sim and real-data; the only branch is "do we have truth?"

## Recommendation engine

The recommendation engine produces the `NextRoundPlan` consumed by the next round. It runs once per `__next__` call after the BCF fit.

### Per-round pipeline (the canonical order)

```
   1. Fit joint multi-arm hurdle BCF on cumulative data via
      fit_hurdle_bcf with multi-arm Z encoding (multi-arm-
      joint-hurdle-bcf change ships this).
   2. Apply calibration to the posterior:
        - if Calibration.from_sweep: apply shipped R(p) correction
        - if Calibration.skip: pass through unchanged + label result
          as uncalibrated
   3. Build AnalysisResult (the existing public type from
      pt.analyze): cate_per_visitor, segments, posterior.
        - Segments are discovered by fitting a sklearn
          DecisionTreeClassifier on the cumulative-fit CATEs (the
          step-1 posterior is fit on cumulative data, so the tree
          sees every round's visitors — per this doc's
          cumulative-data section; supersedes the original
          current-round-only sketch from sequential.py).
        - Tree depth bounded by max_segment_depth (default 3).
        - Min-segment-size bounded by min_samples_leaf computed from
          min_segment_share (default 0.10) * n_round.
   4. Compute cell observations: per-cell observed RPV, lift vs
      Control cell, lift vs other cells. Bayesian bootstrap CIs from
      the joint posterior, conditioned on the actual cell-assignment
      indicators.
   5. Compute per-(treatment, segment) Thompson allocation:
        allocation[t] = P(treatment_t best in segment | posterior)
      where the "best" is defined by per-segment GATE.
      Apply ε-clip floor (default ε=0.02) and renormalize.
   6. Construct the next round's TreePolicy:
        - tree = the sklearn DecisionTreeClassifier from step 3
        - allocation_map = {leaf_id: {treatment: weight}} from step 5
   7. Construct the next round's cells:
        - Control cell with weight = min_control_weight
        - Explore cell with weight = min_explore_weight
        - Optimized cell with TreePolicy and weight =
          1 - (min_control_weight + min_explore_weight)
        - (Operator-defined cells get injected at advance()-time;
          the recommendation engine emits this default structure.)
   8. Surface dropped treatments:
        - Treatments active in earlier rounds whose graduation
          monitoring has not fired SHIP and whose allocation has
          fallen below a "consistently dominated" threshold per round.
          Default rule: treatment dropped when its allocation is < ε
          (the clip floor) in every segment for sustained_rounds
          consecutive rounds.
   9. Run the graduation rule per (treatment, segment) pair:
        - Default: ExpectedLossRule
        - Fires when expected_loss < tolerance, p_positive > 0.95,
          p_better > 0.80, sustained over N rounds
        - Each firing produces a GraduationCandidate
   10. Format prose summary (templates, no LLM).
   11. Assemble NextRoundPlan(
          n_visitors=schedule.next_round_size(...),
          cells=[control_cell, explore_cell, optimized_cell],
          treatments=active_treatments,
          dropped_treatments=...,
          graduation_candidates=...,
          prose_summary=...,
        )
```

### Tree fit operates on cumulative CATEs

The BCF fit absorbs cumulative data and the policy tree fits on the cumulative per-visitor CATEs — the same posterior, same indexing as L2's `posterior.fit_policy_tree(...)`. The recommendation engine's tree fit IS a call to that method (or the equivalent function-form `pt.fit_policy_tree(posterior, ...)`); no separate internal helper, no current-round slicing.

The prior research-script mechanic (per `sequential.py:100-104`) sliced CATEs to the latest round only before fitting the tree. That was a validated implementation choice that produced workable results, but on review (api-design-notes design pass) there isn't a principled reason to prefer it over cumulative-data tree fit. The cumulative path gives the most-informative tree at every round, and the recommendation engine consuming the same L2 surface that post-hoc analysis users consume eliminates duplication between the L1 internal mechanic and the L2 public surface.

### Why the recommendation engine constructs one Optimized cell, not multiple

The recommendation engine emits a single Optimized cell — its best policy tree for the round — because that is the babysat happy-path. Operators who want multiple Optimized cells (head-to-head policy variants, different operational profiles per cell) override at `advance(cells=[...])`; the cell-override path is a documented escape hatch covered in the follow-up `injecting-your-own-treatment-hypotheses` tutorial.

This keeps the recommendation engine deterministic (one tree per round → one Optimized cell per round) and pushes the multi-variant decision into the operator's hands where it belongs (the right number of variants is an operational question with no single right statistical answer).

### Why no LLM in the prose summary path

Templates are deterministic, PR-reviewable, and don't add a runtime dependency. The maintainer's nemotron-docs-agent project lives in adjacent space; an LLM-based prose layer is a future-roadmap candidate, not v0.2.

The template machinery: per-round prose is composed from a handful of confidence-aware phrase fragments ("we have strong evidence that..." vs "early signal suggests..." etc.) keyed on `confidence` and `monitoring.decision`. The template definitions live in a single source file for review.

## Cell-construction algorithm

The algorithm for round N > 1, given the operator's `min_control_weight` and `min_explore_weight` and the recommendation engine's proposed Optimized weight:

```
   target_optimized = 1 - (min_control_weight + min_explore_weight)
   if target_optimized < 0:
       raise ValueError(
         "min_control_weight + min_explore_weight must be < 1"
       )

   cells = [
     Cell('control',   BaselinePolicy(),                     weight=min_control_weight),
     Cell('explore',   UniformPolicy(over=active_treatments), weight=min_explore_weight),
     Cell('optimized', TreePolicy(tree, allocation_map),     weight=target_optimized),
   ]
```

For round 1 (cold start, no prior fit):

```
   cells = [
     Cell('control',   BaselinePolicy(),                     weight=0.5),
     Cell('explore',   UniformPolicy(over=active_treatments), weight=0.5),
     # No Optimized cell: no posterior yet to derive a tree from.
   ]
```

When the operator overrides `cells` at `advance()` time, the engine's recommendation is replaced. The operator is responsible for ensuring their cell-weight sum equals 1.0 and for honoring their own min-weight policy. The library validates the sum-to-1 invariant but does not enforce min-weight floors against operator overrides (the floors apply to engine-proposed plans only — see glossary entries for `min_control_weight` and `min_explore_weight`).

### Why these specific cells

The Control + Explore + Optimized triple is the cells-as-blend model from §4.5 of `api-design-notes-2026-06-03.md`. Three roles:

- **Control**: clean baseline measurement. Detect drift in the prognostic surface that would otherwise corrupt CATE estimates.
- **Explore**: uniform-random over treatments. Clean RCT signal for HTE discovery, robust to whatever the Optimized cell's tree is doing.
- **Optimized**: policy-tree-routed value capture. Concentrate traffic where the model expects value, subject to per-leaf Thompson allocation and ε-clip.

The operator-facing controls-retention story is the cell-level minimums (`min_control_weight`, `min_explore_weight`). The ε-clip inside Thompson allocation is an internal safety net that does not appear at the L1 API. See `api-design-notes` §11 for the reconciliation between the cell-level and ε-clip framings.

## Calibration on-path dispatch

The calibration source is locked at construction (`calibration=pt.Calibration.from_sweep(...)` or `pt.Calibration.skip()`). The library applies it automatically at the right point in the per-round pipeline (step 2 above, before AnalysisResult construction).

### `Calibration.from_sweep(name_or_path)` resolution

The `name_or_path` argument resolves in this order:

1. If it matches a shipped artifact name in the wheel-bundled registry, load that. For v0.2, the registry is a registry of one: `clustered_realistic_v1`.
2. If it matches a filesystem path, load the user-fitted sweep at that path.
3. Otherwise raise `FileNotFoundError` with a clear message about both resolution paths.

The shipped artifact is JSON-serialized: per-segment isotonic R(p) curves + a scale-family correction fitted from the canonical SBC sweep at `n = 50k–2M`. Lives at `src/pytyche/_data/calibration/clustered_realistic_v1.json`, packaged with the wheel via `pyproject.toml`'s `package-data`.

### Two calibration applications, one user-facing knob

The R(p) recalibration corrects per-segment posterior coverage. The scale-family correction adjusts CI widths at scale. Both are applied automatically when calibration is set; the operator never selects which to apply. See `docs/concepts/bcf-calibration-at-scale.md` for the empirical story.

### `Calibration.skip()` behavior

When skip is used:

- The library emits `UserWarning` on the first fit ("Running uncalibrated BCF posteriors; coverage may be miscalibrated at scale").
- Result objects carry `uncalibrated=True` (a label exposed via `AnalysisResult.is_calibrated` or a similar accessor — name finalized at implementation time).
- The library proceeds without modification to the posterior.

The skip path exists for development, methodology research, and the SBC-fitting harness (which needs uncorrected posteriors to fit the correction). It is not the recommended production path; the warning + label make that visible.

## Deprecation path for `src/pytyche/target/sequential.py`

The current `target/sequential.py` carries public symbols (`run_sequential_targeting`, `TargetingSimConfig`, `RoundMetrics`) consumed by the SBC sweep harness and ad-hoc scripts. The change migrates these to internal scaffolding under `src/pytyche/experiment/` (new module).

Two-version deprecation:

- v0.2 (this change): the new `pt.sequential_experiment(...)` ships as the canonical surface. The old symbols stay importable but emit `DeprecationWarning` on use, with a one-line redirect to the new entry point in the message.
- v0.3 (next major): the old symbols are removed. The SBC sweep harness migrates to use the public API (with `Calibration.skip()` + a sim-mode generator returning truth), per the api-design-notes §5 "the validation tool's behaviors are subsumed."

The deprecation warnings cite the migration path inline:

```
   "run_sequential_targeting is deprecated; use
    pt.sequential_experiment(...) instead. See migration guide at
    https://tradcliffe2.gitlab.io/tyche/concepts/sequential-targeting.html"
```

## Install + runtime-detection reshape

Bundled into this change to keep the install-experience surface coherent with the L1 API rollout. Three pieces:

### pyproject.toml dependency reshape

```
   [project]
   dependencies = [
     "jax>=0.4",          # CPU wheel — default install
     "bartz>=0.8",
     "numpyro>=0.15",     # used downstream by some sampling helpers
     "numpy>=1.24",
     "scipy>=1.10",
     "scikit-learn>=1.3",
     "arviz>=0.15",
   ]

   [project.optional-dependencies]
   gpu = [
     "jax[cuda12]>=0.4",  # upgrades the CPU wheel to CUDA12
   ]
   cpu-bcf = [
     "stochtree>=0.1",    # the StochTree CPU BCF benchmark comparator
   ]
   ...
```

The base install (`pip install pytyche` / `uv add pytyche`) produces a fully functional CPU library. The `[gpu]` extra is one flag away for production-scale runs. The recommended install in docs is `uv add 'pytyche[gpu]'`; `pip install 'pytyche[gpu]'` is the documented alternative.

### `pt.check_setup() → SetupReport`

Public top-level helper. Returns a `SetupReport` carrying:

- `pytyche_version`
- `jax_devices` (list of strings, e.g. `['cuda:0 (NVIDIA T4)']`)
- `cuda_available` (bool)
- `bartz_version`
- `calibration_registry` (list of shipped artifact names; `['clustered_realistic_v1']` for v0.2)
- `recommended_install` (string with the right install command when something's missing, else None)

Prints a human-readable summary to stdout (for notebook / interactive use) and returns the structured object (for programmatic checks). Idempotent — calling it twice has no side effects.

### Auto-warn-once on no-CUDA

On the first call to any public fit entry (`fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, and the L1 path through `pt.sequential_experiment`'s internal `_fit_round`), if `jax.devices()` returns no CUDA device, emit `UserWarning` with `stacklevel=2`. The warning text names the install command (`uv add 'pytyche[gpu]'`) and references the env var to suppress (`PYTYCHE_SUPPRESS_GPU_WARNING=1`). One warning per process; subsequent fits don't re-warn.

Suppression paths:
- `os.environ['PYTYCHE_SUPPRESS_GPU_WARNING'] = '1'`
- `warnings.filterwarnings('ignore', category=UserWarning, module='pytyche')`

No size-gate heuristic. The decision rule is "no CUDA → warn"; the warning text explains why and how to fix.

## Tutorial as acceptance criterion

The tutorial at `docs/tutorials/first-adaptive-experiment.md` carries 12 executable code cells. Each cell is a spec scenario.

- Cell 1 (`pt.check_setup()`) → `sequential-experiment-loop` SetupReport scenarios
- Cells 2–3 (treatment list, generator, schedule) → `sequential-experiment-loop` construction scenarios
- Cell 4 (`pt.sequential_experiment(...)`) → `sequential-experiment-loop` configuration-locked-at-construction scenarios
- Cells 5–6 (`r1 = next(exp)`, inspecting segments) → iteration + `Experiment` snapshot scenarios
- Cell 7 (`r1.next_recommendation`) → `experiment-recommendation` NextRoundPlan scenarios
- Cell 8 (`r2 = next(exp)`, cell observations) → `experiment-cells` CellObservation scenarios
- Cell 9 (`exp.has_credible_segments()`, `exp.has_graduation_candidate()`) → capability methods on SequentialExperiment
- Cell 10 (`r3`, `exp.graduation_candidates(...)`) → `experiment-recommendation` GraduationCandidate scenarios
- Cell 11 (`exp.summary`, `exp.confidence`) → series-level prose + confidence scenarios
- Cell 12 (`r3.truth_comparison`) → `experiment-recommendation` TruthComparison scenarios (sim-only)

The verification gate: the tutorial executes end-to-end on a small CPU-JAX variant of `clustered_realistic` (smaller `n` so the tutorial can run in CI under the standard tier) and every cell produces output of the documented shape. The execution-mode flip from `nb_execution_mode = "off"` (drafting state) to `nb_execution_mode = "auto"` (verified state) is the contract closure.

### Future direction: seed-pinned tutorial scenarios

A natural evolution of the docs-as-test pattern is to pin specific DGP seeds that produce specific tutorial scenarios — e.g., "by round 2, the mobile-returning segment shows lift ≥ 9.4% with stability ≥ 0.80" becomes a load-bearing tutorial claim only if the seed reproducibly produces that finding. v0.2 ships seed-pinned cells with documented-shape outputs (the verification gate above); seed-pinned narrative claims are a follow-up as the tutorial / doc base grows. The mechanism (sweep over seeds to find one that produces the documented narrative, pin it as the tutorial seed) is straightforward; it's the cost-benefit of doing it for every tutorial round-by-round narrative that argues for landing this change first and evolving the pattern.

## Scope and assumptions surfacing

Per api-design-notes §9.7, the L1 `pt.sequential_experiment` docstring and a "what pytyche is and isn't" section in the README SHALL ship a "Scope and assumptions" paragraph listing the failure modes pytyche does not handle. This is preventive scoping — explicit rather than implicit boundaries.

**Firm out-of-scope (no roadmap intent):**

- **SUTVA violations / cross-visitor interference.** Pytyche assumes no cross-visitor interference. Marketplaces (where one visitor's treatment affects another's outcome — ride-share, food delivery, two-sided rentals) are out of scope on this dimension. Use a marketplace-aware causal stack instead.
- **Heavily-regulated decision contexts.** Pytyche's Garden 2 governance is informational, not preregistration / FDA-grade. Clinical trials, regulated finance, content moderation rulings require regulator-aware infrastructure pytyche does not provide.
- **Very-large-catalog recommender systems.** Pytyche estimates per-treatment effects, not per-item; recommender systems with thousands of items + per-item personalization are not the target use case.
- **Real-time adaptive systems** (RTB, algorithmic trading, content-feed ranking). Round-based geometric scheduling assumes pause-between-rounds; no online streaming surface.
- **Heavy-tailed revenue with extreme outliers.** Luxury commerce with 99th-percentile-1000×-median revenue may not fit the log-normal severity model cleanly; calibration story needs domain-specific re-check.
- **Calibration-scale mismatch.** If shipped SBC corrections are fitted at one scale (50k–2M visitors) but applied at a very different scale (n = 500), the recalibration may itself be miscalibrated. Operating regime is "your SBC sweep matches your real-experiment scale."

**Roadmap candidate (out of scope for v0.2, plausible future direction):**

- **Drift / non-stationarity handling.** Pytyche has no change-point detection; "fit on cumulative data" assumes stationarity. A future direction worth surfacing.

**Out of scope as a designed-experiment library, not roadmap:**

- **Heavily-confounded observational data.** Pytyche is designed for experiments with known propensities (the operator emits assignment rules, the platform assigns per those rules, the propensity is recorded exactly). Observational causal inference is a different paradigm; use econml / DoubleML for that.

Three landing sites for the paragraph:
- the `pt.sequential_experiment` docstring (operator surface; ~150 words),
- the README "what pytyche is and isn't" section (~100 words; lighter prose),
- `docs/concepts/overview.md` scope subsection (deeper treatment with cross-references to SBC and Garden-2 concept docs).

Exact wording lives in the tasks.md item; the design here is the enumeration.

## What this change does NOT do

- **Multi-arm BCF inference.** Provided by `multi-arm-joint-hurdle-bcf`; this change consumes it.
- **Bartz interface migration.** Provided by `bartz-interface-migration` (archived). Note the multi-arm change did not functionally depend on it — the joint hurdle kernel reaches no bartz step/State primitive; this change simply inherits whatever BCF surface the upstream changes left in place.
- **L2 atomic analysis surface and primitives** (`pt.analyze(observed, posterior)`, `pt.fit_policy_tree`, `pt.thompson_allocation`, `pt.apply_calibration`, etc.). Scoped into the parallel `pytyche-l2-power-user-api` change. This sequential surface consumes those primitives via the recommendation engine's per-round pipeline; the primitives don't ship from this change.
- **Power simulation / design-space sweep API.** `pt.power(...)`, `pt.design.sweep(...)` are OPEN in the type stubs. Deferred to v0.2.x or v0.3+ per `api-design-notes` §`Power simulation`.
- **JSON serialization of NextRoundPlan.** The dataclass is the canonical Python output. Platform handoff JSON is a follow-up.
- **Operator-defined Policy hypothesis injection workflow.** The L1 API supports cell overrides at `advance()` time, but the canonical tutorial does not demonstrate it. The follow-up `injecting-your-own-treatment-hypotheses` tutorial covers it.
- **Multi-variant recommendation engine.** The engine emits one Optimized cell. Multi-variant is operator-driven via cell overrides.
- **LLM-based prose summary.** Templates only. LLM is a future-roadmap candidate.
- **Shipped calibration registry beyond `clustered_realistic_v1`.** v0.2 ships the canonical demo's correction; additional artifacts are follow-up.
- **Smart calibration default resolution (`Calibration.auto()` or equivalent).** v0.2 ships `Calibration.skip()` as the constructor default; operators must opt into `Calibration.from_sweep('clustered_realistic_v1')` explicitly. The vision (api-design-notes §4) frames calibration as "on-path by default" — the v0.2 default is a conscious deferral pending: (a) which DGPs we ship calibrated artifacts for, (b) production-scale calibration sweeps once the canonical sampling stack matures, and (c) whether better-performant rotation operators or PG-BART-style GPU Gibbs samplers materially change the pre-correction coverage shape. The default may flip to auto-resolving in a follow-up once those decisions land.
- **Side-by-side conventional-vs-pytyche "killer demo" (api-design-notes §7.5).** Deliberate scope cut. The canonical tutorial is a single-path adaptive walkthrough; a future prose comparison doc page (vs conventional A/B, vs causalml, vs commercial platforms) will own the vs-alternatives narrative. No `pt.compare.simple_ab_test` or similar conventional-A/B helper ships in v0.2. The single-path tutorial lands pytyche's own surface clearly; the comparison story reads better as a separate curated prose doc than as a forcing-function demo.

## Pending decisions / review surface

These items came up in the cross-change audit and are flagged for deeper maintainer review before archive. They are not blockers for the doc-first task work; they are surface items that may evolve the spec.

- **§9.5 decision-theoretic inputs completeness.** The vision prescribed three inputs on the L1 result: `expected_loss_if_ship`, `expected_value_of_one_more_round`, `P(arm_k_is_best | cell)`. MOSTLY RESOLVED by pytyche-l2-power-user-api: `RecommendationSummary.expected_value_of_one_more_round` (closed-form preposterior EVSI; `docs/concepts/decision-theoretic-inputs.md`) and `DiscoveredSegment.arm_best_probabilities` (per-draw best-arm win frequencies, control included) ship on the L2 surface. Remaining L1 work: surface these through `Experiment` / `NextRoundPlan` rather than recompute.
- **DiscoveredSegment / segment contract review.** Tutorial cells print `seg.rule`, `seg.gate_estimate`, `seg.gate_ci`, `seg.stability_score` without these being pinned by any spec scenario in this change set. The broader segment-contract review is owed — including its eventual relationship to a v1+ feature-repository / segment-repository / assignment-engine surface that may ship as a sister library or extension. Current v0.2 focus is pytyche / statistical-level outputs, not direct integration into serving platforms; the segment contract may evolve as that integration story lands.
- **OutcomeType enum scenario for multi-arm bcf-public-api delta — RESOLVED (multi-arm implementation).** The premise was wrong: multi-arm's K ≥ 3 path consumes NO bartz multivariate primitive — the multivariate Stage-1b leaf math is computed in pytyche's own kernels with `jnp.linalg`, Stage 2 stays the scalar Gamma draw, and the joint hurdle kernel uses bartz only as tree-array utilities. The multi-arm delta's scenario "K = 3 multivariate update is computed in pytyche, not dispatched to bartz" pins exactly this. No enum-interface scenario is needed.
- **Graduation candidate data model.** Per §`Posterior as the root primitive`, the current `GraduationCandidate(treatment, segment, sustained_rounds, latest_monitoring)` may be more prescriptive than the posterior-as-root framing wants. A simpler derived-predicate shape (graduation as a function over posterior + history rather than a structured artifact) may fit better. Pending design pass.

## Dependencies and ordering

```
   bartz-interface-migration  (mechanical; merged before multi-arm)
              ↓
   multi-arm-joint-hurdle-bcf (K-arm joint hurdle BCF in bcf-public-api)
              ↓
   sequential-experiment-api  (THIS change — L1 surface)
```

Both upstream changes have validated openspec drafts. This change's implementation cannot start until both upstreams archive. The doc-first tasks (§1–§5 of tasks.md) can proceed in parallel with the upstream implementation work.

For the calibration registry: the shipped `clustered_realistic_v1.json` is produced by running the SBC sweep harness against `clustered_realistic` at canonical n-scale; the result is pinned and committed. The sweep is run as part of this change's task list, not as a prerequisite.

## Cross-audit pending (2026-06-11, post-L2 sync)

This change's artifacts predate the L2 surface they consume. A detailed
staleness ledger — Calibration type collision, shipped TruthComparison,
rename residue, tutorial execution mechanics, generator/propensity
plumbing, CI-level drift, and the owner decision queue — lives in
`docs/scratch/l1-kickoff-2026-06-11.md`. Apply that ledger as a refresh
pass on proposal/design/specs/tasks BEFORE implementation begins; do not
trust signatures or type homes in this doc until then.

## Handoff from pytyche-l2-power-user-api (recorded at its pre-archive, 2026-06-11)

The L2 surface this change consumes is implemented; its deltas sync into
the standing specs (`bcf-public-api`, `l2-analysis-primitives`,
`l2-result-types`, `l2-visualization`, `calibration-dashboard`) at
archive. Items deferred or discovered there that land here:

- **(a) Calibration tutorial.** The L2 tutorial carries no calibration
  content (owner decision 2026-06-11: the K=2 detour it briefly ran was
  cut at review). When this change's per-contrast SBC machinery ships
  e2e, author the calibration walkthrough fresh in the reserved
  `docs/tutorials/calibrate-then-trust.md` slot.
- **(b) Decision-theoretic inputs.** `expected_value_of_one_more_round`
  and `arm_best_probabilities` ship on the L2 types (see the resolved
  §9.5 item above). `Calibration.from_sweep` / `Calibration.skip`
  build on the shipped `pytyche.calibrate.Calibration` artifact type
  (regime metadata + `applies_to`; constructors are this change's
  scope). The v0.2 correction scope is INTERVALS ONLY — the artifact
  carries the coverage isotonic + scale family and `apply_calibration`
  remaps 80% CIs; probabilities and expected losses are computed from
  raw draws. The ptau isotonic (probability-curve calibration) is a
  separate sweep artifact deliberately excluded from the v0.2 type —
  this change's calibration-artifact work extends `Calibration` with
  the p-curve so `probability_*` / expected-loss fields calibrate too.
- **(c) RecommendationSummary rename.** `MonitoringRecommendation` →
  `RecommendationSummary` propagated into this change's
  experiment-recommendation delta (type only). OPEN QUESTION for this
  change's design pass: the `Experiment.latest_monitoring` FIELD name
  predates the rename — consider `latest_recommendation` for the same
  "what is it" clarity that motivated the type rename.
- **(d) hypothesized_segments.** DROPPED from L2 `analyze` (owner
  decision 2026-06-11): declared segments are compositional via
  `recommendation_summary(segment=...)` / `thompson_allocation(segments=[...])`.
  This change's `hypothesized_segments` parameter (task 7.2) should
  build on the declared level-partition design recorded in L2 design.md
  §"hypothesized_segments dropped from L2 analyze".
- **(e) Tutorial GIF asset.** `pt.viz.experiment_evolution_gif` is live
  and duck-types history rounds as `.cells` / `.tree`; rendering and
  committing the L1 tutorial's GIF (L2 section 9) moved here, alongside
  the L1 tutorial's executable surface (the L2 conf.py
  execution-excludes `first-adaptive-experiment.md` until then).
- **(f) Interactive-UX bundle.** Plain-text `__repr__` on the summary
  surface shipped in L2 (tutorial cells already end with bare
  expressions); remaining here: `_repr_html_` notebook rendering +
  tqdm-style MCMC progress reporting. Related cleanup: the
  GFR per-sweep timing prints measure async dispatch only (execution
  time leaks into the next blocking print) — fold honest phase timing
  into the same progress-reporting work.
- **(g) Colab companion notebook.** Long-term executable-tutorial plan
  (owner 2026-06-11): a Colab notebook reproducing the L2 tutorial at
  real GPU scale (hundreds of thousands of visitors). Docs builds keep
  the CPU-pinned n=2k executed version; a GPU CI runner may later take
  over executed builds.
- **(h) Viz polish pass.** Owner review of the L2 docs (2026-06-11)
  flagged the viz primitives as needing polish — the policy-tree
  rendering especially. The L2 tutorial + concept docs are held at
  `drafting` partly on this; a natural rider on (e)'s GIF/tutorial viz
  work.
