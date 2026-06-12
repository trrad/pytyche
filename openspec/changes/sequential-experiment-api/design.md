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
   _config              Configuration locked at construction — includes
                        the calibration choice (a pytyche.calibrate.
                        Calibration artifact or None; frozen,
                        no evolving per-round calibration state in v0.2)
   _history             list[Experiment] — append-only
   _cumulative_data     Concatenation of all rounds' observed data
   _cumulative_truth    Concatenation of all rounds' truths (sim only)
   _current_plan        NextRoundPlan from the latest round
   _rounds_completed    int
```

Iteration advances by one round:

```
   __next__():
     1. plan = self._current_plan
     2. data, truth = self._config.generator(self._rounds_completed, plan)
        # generator is opaque — it decides where the data comes from
     3. self._cumulative_data.append(data)
        self._cumulative_truth.append(truth)  # may be None
     4. analysis = self._fit_round(cumulative_data)
        # joint multi-arm hurdle BCF fit on cumulative data via the
        # public fit (calibration applied through the same
        # apply_calibration path the fit-time kwarg sugars; skip
        # sentinel → warn-once + uncalibrated label), then .analyze().
        # posterior = analysis.posterior — one joint posterior per
        # round; Experiment.posterior and Experiment.analysis are
        # sibling references to the same object.
     5. cell_obs = self._compute_cell_observations(plan.cells, data, analysis)
     6. truth_comp = analysis.posterior.evaluate_against_truth(tree, truth)
        if truth is not None else None
     7. next_plan = self._recommendation_engine(analysis)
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

**The sim adapter assigns per the plan's cells, not per fixed probabilities.** The current generator surface assigns via fixed `treatment_probabilities`; under cells that is wrong from round 2 on — the Optimized cell routes by `TreePolicy` at data-generation time. The adapter (task 8.2) allocates visitors to cells by weight, draws each visitor's treatment from the cell's `policy.assign(features, rng)`, and drives `assign_and_observe` through its external `treatment_assignment` hook (shipped by multi-arm exactly for this). No fallback to the fixed-probabilities path when a plan carries policy-routed cells — one correct path.

**The sim adapter records realized propensities.** Once cells route adaptively, per-visitor propensities vary by design. The adapter computes the exact blend `P(Z = k | x, plan) = Σ_c w_c · P_policy_c(k | x)` (Baseline → point mass on control; Uniform → `1/|over|`; Tree → `allocation_map[leaf(x)]`) and writes it into the reserved propensity columns (`propensity` at K = 2, `propensity_1..propensity_{K−1}` at K ≥ 3) the L2 extraction contract reserved for exactly this. Estimators keep ignoring the columns in v0.2 — this is continuity with the legacy loop (which recorded and forwarded `pi_all` round over round), and the prerequisite for any future design-based estimator. The adaptive-assignment statistics review (2026-06-11, recorded in `docs/scratch/l1-kickoff-2026-06-11.md`) is the rationale: assignment is ignorable given observed x with known propensities in this designed-experiment setting; recording costs nothing and keeps the remedy path cheap if the calibration track's adaptive-regime SBC ever shows coverage degradation.

The library does not branch on mode. The truth-comparison fields populate when `truth is not None`, are absent otherwise. Same code path for sim and real-data; the only branch is "do we have truth?"

## Recommendation engine

The recommendation engine produces the `NextRoundPlan` consumed by the next round. It runs once per `__next__` call after the BCF fit.

### Per-round pipeline (the canonical order)

```
   1. Fit joint multi-arm hurdle BCF on cumulative data via
      fit_hurdle_bcf with multi-arm Z encoding (multi-arm-
      joint-hurdle-bcf change ships this).
   2. Apply the calibration choice:
        - Calibration artifact supplied: posterior.apply_calibration(
          artifact) — the same post-fit path the fit entry points'
          calibration= kwarg sugars; regime mismatches raise through
          applies_to (no engine-level catch)
        - calibration None: no application; warn once on first
          fit; result labeled is_calibrated=False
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

### Graduation runs on raw probabilities in v0.2

The v0.2 calibration scope is intervals-only (pinned in `bcf-public-api`'s result-dataclass requirement): an attached artifact remaps CI summaries, while `probability_*` and `expected_loss_*` fields are computed from raw draws. `ExpectedLossRule` consumes exactly those fields, so graduation decisions run on raw posterior probabilities even when calibration is on-path — an explicit, documented v0.2 boundary (owner decision 2026-06-11), stated in the rule's docstring and the tutorial. When the calibration track lands the ptau p-curve extension on the artifact, graduation becomes calibrated with no API change here. The winner's-curse exposure of selection-on-max over treatment×segment is partly pre-mitigated by the joint posterior's shrinkage and the sustained-rounds fresh-data replication requirement; the calibration track's adaptive-regime SBC sweep measures the residual directly.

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

The calibration choice is locked at construction (`calibration=` a `pytyche.calibrate.Calibration` artifact, or `None` — the default, uncalibrated). The library applies it automatically at the right point in the per-round pipeline (step 2 above, before AnalysisResult construction).

**The type already exists — this change adds no calibration type.** L2 shipped the frozen `pytyche.calibrate.Calibration` (fields `correction: LayeredCalibrationCorrection`, `metric`, `n_treatments`, `pooling`; method `applies_to(observed)`), pinned in the `l2-analysis-primitives` standing spec, and `posterior.apply_calibration(artifact)` attaches it without touching sample arrays. The engine's application IS that method call — equivalently the fit entry points' `calibration=` kwarg, which this change wires from its NotImplementedError stub into post-fit delegation. Two API doors, one implementation path (owner ruling 2026-06-11 on the one-correct-path principle: multiple doors onto the same underlying function are fine; parallel implementations are not).

### Calibration-track split (owner decision 2026-06-11)

Owned by the parallel calibration-track change, not here: `Calibration.from_sweep(name_or_path)` and its registry resolution order, the artifact JSON schema (per-contrast structure, regime metadata including the open assignment-regime question, the ptau p-curve extension), the shipped `clustered_realistic_v1` artifact (requires per-contrast SBC machinery + a fresh post-migration sweep), and the K ≥ 3 `apply_calibration` lift. This change ships: the engine's on-path application, the `_data/calibration/` registry plumbing (empty), and the `SetupReport.calibration_registry` listing.

Consequence for testing and the tutorial: `apply_calibration` works at K = 2 today, so the engine's calibration wiring is exercised end-to-end at K = 2 with a locally constructed artifact (e.g. `LayeredCalibrationCorrection.from_directory` over a small sweep's corrections). The K = 3 canonical tutorial runs uncalibrated (`calibration=None`) with a forward pointer to the calibration tutorial (`calibrate-then-trust.md`, authored by the calibration track per handoff (a)).

### The no-calibration choice is `None` (skip sentinel dropped)

A drafted `Calibration.skip()` singleton sentinel was dropped by a second owner ruling 2026-06-11 (D15): `None` is the no-calibration spelling at every surface, matching the fit entry points' `calibration: Calibration | None = None` keyword. The forward-compatibility argument for the sentinel dissolves under the recorded auto-default plan — if the constructor default ever flips to auto-resolution, it flips to a NEW value while explicit `None` keeps meaning "uncalibrated," so nothing is lost. The engine branches on `None`: no application, `UserWarning` once on the first fit ("Running uncalibrated BCF posteriors; coverage may be miscalibrated at scale"), results labeled through the existing `is_calibrated == False` posterior field (`AnalysisResult.is_calibrated` delegates — shipped in L2). `posterior.apply_calibration(None)` raises a clean `TypeError` (an artifact is required; uncalibrated means never applying one) so the direct-call misuse fails clearly rather than with an attribute error.

The uncalibrated path exists for development, methodology research, and the SBC-fitting harness (which needs uncorrected posteriors to fit the correction). It is not the recommended production path; the warning + label make that visible.

## Deletion of `src/pytyche/target/sequential.py` (no shims)

Owner decision 2026-06-11, superseding the drafted two-version deprecation: `target/sequential.py` is DELETED in this change. Pre-1.0, no external consumers, and L2 set the no-aliases precedent — shims would be maintenance surface for nobody. The legacy loop's validation role is concluded (decision-quality metrics validated at K = 2 under the adaptive regime; recorded in the kickoff doc's adaptive-assignment statistics review); the public surface plus the sim-mode generator subsume its behaviors.

Deletion scope and sequencing:

- The public-vs-legacy parity smoke (task 13.2) runs BEFORE the deletion lands — it is the one task that needs both paths alive simultaneously.
- `src/pytyche/target/sequential.py` and the `pytyche.__init__` re-exports (`run_sequential_targeting`, `TargetingSimConfig`) are removed. No DeprecationWarning period.
- Consumer scripts retire with it: `scripts/run_sequential_targeting.py`, `scripts/run_targeting_sweep.py`, `scripts/run_dgp_sweep.py` (and `scripts/analyze_sweep.py`'s target-coupled paths). One disentangle first: `calibration_sweep_v2.py` — which SURVIVES (it already runs the public observed-based fit) — imports `SweepConfig` / `build_generator_config` from `run_dgp_sweep.py`; those helpers relocate to the surviving script (or a small shared scripts module) before the retirement.
- The legacy in-loop correction consumers (`_load_sbc_corrections` / `_apply_ptau_correction` / `_apply_coverage_correction`) die with the module; deployment-time correction consumption is the L2 path (`LayeredCalibrationCorrection.from_directory` → `Calibration` → `apply_calibration`). The `power-loop` and `calibration-dashboard` spec deltas in this change carry the corresponding requirement updates.
- The tutorial's stale `depends-on` (`target/sequential.py`, `compare/variants.py`) is corrected in the doc-refresh tasks.
- A many-seed sweep harness over the public loop (the legacy sweep scripts' successor for "how does Thompson allocation perform end-to-end?") lands with the calibration track's adaptive-regime SBC work, built on the public API with `Calibration.skip()` + a sim-mode generator returning truth — api-design-notes §5 "the validation tool's behaviors are subsumed."

## Install + runtime-detection reshape

Bundled into this change to keep the install-experience surface coherent with the L1 API rollout. Three pieces:

### pyproject.toml dependency reshape

Current reality (refresh audit 2026-06-11): base `dependencies` are numpy/scipy/pandas/scikit-learn/pyyaml/arviz/matplotlib/pillow — `jax`, `bartz`, and `numpyro` live ONLY in the `[gpu]` extra, so a base install cannot fit anything. bartz and stochtree resolve through editable `[tool.uv.sources]` forks (see the CLAUDE.md `uv sync --all-extras` footgun note).

Target state:

```
   [project]
   dependencies = [
     # existing: numpy, scipy, pandas, scikit-learn, pyyaml, arviz,
     #           matplotlib, pillow (viz is a base feature since L2)
     "jax",          # CPU wheel — default install
     "bartz",
     "numpyro",
   ]

   [project.optional-dependencies]
   gpu = [
     "jax[cuda12]",  # upgrades the CPU wheel to CUDA12
   ]
   cpu-bcf = [
     "stochtree",    # the StochTree CPU BCF benchmark comparator
   ]
   # tracking / dev / docs extras unchanged
```

The base install then produces a fully functional CPU library; the `[gpu]` extra is one flag away for production-scale runs. The recommended install in docs is `uv add 'pytyche[gpu]'`; `pip install 'pytyche[gpu]'` is the documented alternative.

**Deferred: bartz release engineering (owner decision 2026-06-11).** The install-from-PyPI claim is NOT made by this change: pytyche builds on an editable bartz fork that is not publishable as-is (PyPI bartz lacks `UniqueQuantileBinner`, per the pyproject comment). Upstreaming the binner or publishing the fork is a release-prep follow-up. The reshape still lands here — it structures the dependency tree correctly for source/editable installs and the eventual wheel — and the docs' install copy is written against the working install path, not a PyPI promise.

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

The tutorial at `docs/tutorials/first-adaptive-experiment.md` maps to 12 spec-bound cells; the current draft carries 15 `{code-cell}` blocks in pre-L2 style (27 `print(` calls vs the bare-expression repr convention; `depends-on` lists the dying `target/sequential.py` + `compare/variants.py`) — task 2.1's re-audit reconciles the draft to the refreshed deltas and the L2 executed-tutorial conventions. Each cell is a spec scenario.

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

The verification gate: the tutorial executes end-to-end at docs-build time and every cell produces output of the documented shape. The contract closure is removing `tutorials/first-adaptive-experiment*` from `nb_execution_excludepatterns` in `docs/conf.py` — the global `nb_execution_mode = "cache"` (the L2 mechanics; the drafted off→auto flip is obsolete) then executes it whenever cells change.

Execution strategy (owner decision 2026-06-12 — D20 in the context brief — superseding the 06-11 CPU-pinned plan): build-time execution via the jupyter-cache on the dev machine's GPU at semi-real round sizes (~50k → 100k → 200k geometric, calibrated empirically at apply with peak-GPU-memory checks). The tutorial demonstrates the library's value proposition — realistic experiment-sized fits on consumer hardware in ~10 minutes — so the forced-CPU constraint is not a design input: this machine becomes the GPU CI runner as needed, and the CI `docs-build`/`pages` jobs (CPU-only images) are skipped until that runner exists (`docs-tests` keeps running; it never executes `{code-cell}` tutorials). The Colab companion notebook is the reader-executable path; tutorial cells are not gated on the CI standard tier. (Historical context: the 06-11 decision had already dropped the drafted "≤ 5 min CPU standard tier" target — CPU pays ~8× the GPU per-sweep floor; a CPU characterization run at 1k/2k/4k rounds measured 244/276/363 s per round, recorded in progress.md.)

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
- **L2 atomic analysis surface and primitives** (`pt.analyze(data)`, `pt.fit_policy_tree`, `pt.thompson_allocation`, `pt.apply_calibration`, etc.). SHIPPED by `pytyche-l2-power-user-api` (archived 2026-06-11; standing specs `l2-analysis-primitives` / `l2-result-types` / `l2-visualization`). This sequential surface consumes those primitives via the recommendation engine's per-round pipeline; the engine's methods are thin compositions over them.
- **The calibration track** — per-contrast (K ≥ 3) SBC machinery, the calibration-artifact JSON schema (including the open assignment-regime metadata question), `Calibration.from_sweep` + the shipped `clustered_realistic_v1` artifact, the K ≥ 3 `apply_calibration` lift, the ptau p-curve extension, the adaptive-regime SBC-through-the-loop sweep, and the `calibrate-then-trust.md` tutorial. All owned by the parallel calibration-track change (owner decision 2026-06-11).
- **`hypothesized_segments`.** Dropped from the v0.2 constructor (owner decision 2026-06-11; zero scenarios defined its semantics). Ships as a follow-up building on the declared level-partition design recorded in the archived L2 design.md (§"hypothesized_segments dropped from L2 analyze").
- **bartz release engineering.** The pip-install-from-PyPI story is gated on publishing a bartz with `UniqueQuantileBinner`; explicitly deferred to release prep (see §pyproject reshape).
- **Power simulation / design-space sweep API.** `pt.power(...)`, `pt.design.sweep(...)` are OPEN in the type stubs. Deferred to v0.2.x or v0.3+ per `api-design-notes` §`Power simulation`.
- **JSON serialization of NextRoundPlan.** The dataclass is the canonical Python output. Platform handoff JSON is a follow-up.
- **Operator-defined Policy hypothesis injection workflow.** The L1 API supports cell overrides at `advance()` time, but the canonical tutorial does not demonstrate it. The follow-up `injecting-your-own-treatment-hypotheses` tutorial covers it.
- **Multi-variant recommendation engine.** The engine emits one Optimized cell. Multi-variant is operator-driven via cell overrides.
- **LLM-based prose summary.** Templates only. LLM is a future-roadmap candidate.
- **Shipped calibration artifacts.** Even the first artifact (`clustered_realistic_v1`) ships from the calibration track, not here; additional artifacts beyond it are further follow-up.
- **Smart calibration default resolution (`Calibration.auto()` or equivalent).** v0.2 ships `calibration=None` (uncalibrated) as the constructor default; operators must opt into `Calibration.from_sweep('clustered_realistic_v1')` explicitly. The vision (api-design-notes §4) frames calibration as "on-path by default" — the v0.2 default is a conscious deferral pending: (a) which DGPs we ship calibrated artifacts for, (b) production-scale calibration sweeps once the canonical sampling stack matures, and (c) whether better-performant rotation operators or PG-BART-style GPU Gibbs samplers materially change the pre-correction coverage shape. The default may flip to auto-resolving in a follow-up once those decisions land.
- **Side-by-side conventional-vs-pytyche "killer demo" (api-design-notes §7.5).** Deliberate scope cut. The canonical tutorial is a single-path adaptive walkthrough; a future prose comparison doc page (vs conventional A/B, vs causalml, vs commercial platforms) will own the vs-alternatives narrative. No `pt.compare.simple_ab_test` or similar conventional-A/B helper ships in v0.2. The single-path tutorial lands pytyche's own surface clearly; the comparison story reads better as a separate curated prose doc than as a forcing-function demo.

## Pending decisions / review surface

These items came up in the cross-change audit and are flagged for deeper maintainer review before archive. They are not blockers for the doc-first task work; they are surface items that may evolve the spec.

- **§9.5 decision-theoretic inputs completeness.** The vision prescribed three inputs on the L1 result: `expected_loss_if_ship`, `expected_value_of_one_more_round`, `P(arm_k_is_best | cell)`. MOSTLY RESOLVED by pytyche-l2-power-user-api: `RecommendationSummary.expected_value_of_one_more_round` (closed-form preposterior EVSI; `docs/concepts/decision-theoretic-inputs.md`) and `DiscoveredSegment.arm_best_probabilities` (per-draw best-arm win frequencies, control included) ship on the L2 surface. Remaining L1 work: surface these through `Experiment` / `NextRoundPlan` rather than recompute.
- **DiscoveredSegment / segment contract review.** Tutorial cells print `seg.rule`, `seg.gate_estimate`, `seg.gate_ci`, `seg.stability_score` without these being pinned by any spec scenario in this change set. The broader segment-contract review is owed — including its eventual relationship to a v1+ feature-repository / segment-repository / assignment-engine surface that may ship as a sister library or extension. Current v0.2 focus is pytyche / statistical-level outputs, not direct integration into serving platforms; the segment contract may evolve as that integration story lands.
- **OutcomeType enum scenario for multi-arm bcf-public-api delta — RESOLVED (multi-arm implementation).** The premise was wrong: multi-arm's K ≥ 3 path consumes NO bartz multivariate primitive — the multivariate Stage-1b leaf math is computed in pytyche's own kernels with `jnp.linalg`, Stage 2 stays the scalar Gamma draw, and the joint hurdle kernel uses bartz only as tree-array utilities. The multi-arm delta's scenario "K = 3 multivariate update is computed in pytyche, not dispatched to bartz" pins exactly this. No enum-interface scenario is needed.
- **Graduation candidate data model — RESOLVED (refresh 2026-06-11).** The structured `GraduationCandidate(treatment, segment, sustained_rounds, latest_recommendation)` shape stays for v0.2: operators need a plain artifact to act on, and every field is a derived view over posterior + history — consistent with posterior-as-root, not in tension with it. The evidence field is `latest_recommendation` (renamed from the drafted `latest_monitoring`; owner decision 2026-06-11, matching the `RecommendationSummary` type-rename rationale).

## Dependencies and ordering

```
   bartz-interface-migration   (archived 2026-06-06)
              ↓
   multi-arm-joint-hurdle-bcf  (archived 2026-06-10)
              ↓
   pytyche-l2-power-user-api   (archived 2026-06-11)
              ↓
   sequential-experiment-api   (THIS change — L1 surface)
              ∥  runs in parallel with
   calibration-track change    (per-contrast SBC → artifact schema +
                                clustered_realistic_v1 → K ≥ 3 lift →
                                p-curve → adaptive-regime SBC sweep;
                                created via its own /opsx:new)
```

All upstream gates are archived; implementation is unblocked everywhere. The calibration track is the only cross-change coupling, and it is one-directional: nothing in this change blocks on it (engine calibration wiring is exercised at K = 2; the K = 3 tutorial runs `Calibration.skip()` until the track delivers the shipped artifact and the K ≥ 3 lift, at which point the tutorial's calibration cell upgrades in the track's own doc work).

## Cross-audit — APPLIED (2026-06-11 refresh)

This change's artifacts were drafted before the L2 surface they consume
shipped. The staleness ledger in `docs/scratch/l1-kickoff-2026-06-11.md`
(24 items) plus the 13-item owner decision queue were applied as a full
refresh pass on 2026-06-11: proposal / design / the three new-capability
deltas were corrected, and four standing-spec deltas were added
(`bcf-public-api`, `l2-analysis-primitives`, `power-loop`,
`calibration-dashboard`). The decision record and cross-change
constraints live in this change's `context-brief.md`. Signatures and
type homes in this document are now refresh-current.

## Handoff from pytyche-l2-power-user-api (recorded at its pre-archive, 2026-06-11)

The L2 surface this change consumes is implemented and ARCHIVED
(2026-06-11); its deltas are synced into the standing specs
(`bcf-public-api`, `l2-analysis-primitives`, `l2-result-types`,
`l2-visualization`, `calibration-dashboard`). Items deferred or
discovered there that land here:

**Refresh dispositions (2026-06-11):** (a) → calibration track (rides
the per-contrast/artifact work); (b) → split: engine
wiring here (no-calibration spelled `None` per D15), `from_sweep`/artifact/p-curve → calibration track;
(c) → RESOLVED: renamed to `latest_recommendation`; (d) → dropped from
the v0.2 signature, follow-up change; (e)/(f)/(h) → tasks added
(§9a of tasks.md); (g) → Colab companion task (§9a).

- **(a) Calibration tutorial.** The L2 tutorial carries no calibration
  content (owner decision 2026-06-11: the K=2 detour it briefly ran was
  cut at review). When this change's per-contrast SBC machinery ships
  e2e, author the calibration walkthrough fresh in the reserved
  `docs/tutorials/calibrate-then-trust.md` slot.
- **(b) Decision-theoretic inputs.** `expected_value_of_one_more_round`
  and `arm_best_probabilities` ship on the L2 types (see the resolved
  §9.5 item above). `Calibration.from_sweep`
  builds on the shipped `pytyche.calibrate.Calibration` artifact type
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
