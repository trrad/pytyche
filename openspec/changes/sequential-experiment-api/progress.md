# Progress — sequential-experiment-api

## Batch 1 (2026-06-11) — pre-implementation [tasks 1.3, 1.4] — compressed

K=3 sanity verified on dev GPU (clustered_realistic K=3 → pt.fit → all
engine-consumed shapes + L2 primitives behave); DecisionThresholds moved
verbatim to pytyche.contracts, importers updated, 58 focused + 3
reachability tests green. Carry-forward: K=3 template variant names are
`control`/`treatment_1`/`treatment_2` — check naming knobs at task 8.2.

## Batch 2 (2026-06-11) — §5 schedules/cells/policies [tasks 5.1–5.8]

Main-thread, Phase-A design owner-approved (incl. the one unpinned API call:
shipped policies resolve treatment names→indices via optional kw
`treatments=` universe; Uniform defaults to over-as-universe, TreePolicy
derives from allocation-map key order with explicit override). What landed:
- `src/pytyche/experiment/{__init__,schedule,cells}.py`: Schedule
  runtime-checkable protocol + Geometric/Fixed/Explicit frozen variants;
  Cell + `validate_cell_weights` (1e-6); Policy protocol +
  Baseline/Uniform/Tree variants with universe-validated name resolution.
- Top-level lazy re-exports (`Cell`, 3 policies, 3 schedules) + `__all__`.
- 32 contract tests (red-first) in tests/test_experiment/. Evidence:
  32 passed; CLI pyright 0; ruff clean; full fast tier 1212 passed.

Tier regression — RESOLVED (owner-flagged; commits 517b2fe + c7f960f):
~620s unmarked MCMC marked statistical; fast tier 681s → 20.2s with xdist
+ JAX_PLATFORMS=cpu; conftest tripwire + integration⇒statistical guards;
CI pytest-fast gating job; guidance synced (CLAUDE.md, CLAUDE-AGENT.md,
testing-philosophy, opsx templates, run-tests skill).

## Batch 3 (2026-06-11) — §3 install/runtime [3.1–3.7] — compressed

pyproject reshape (jax/bartz/numpyro → base; [gpu]=cuda12 only; owner
re-confirmed the extra pattern = D14); empty _data/calibration
package-data; pytyche.setup (SetupReport + check_setup + NoCudaWarning
warn-once wired into the three public fits; §7 still owes _fit_round);
12 tests; conftest sets PYTYCHE_SUPPRESS_GPU_WARNING=1 suite-wide.
Loop-delta literal-pinning scenarios amended (content-not-format).

## Batch 4a (2026-06-11) — §2 install copy [2.10, 2.11] — compressed

installation.md GPU-first + warn-once + check_setup verify +
not-on-PyPI admonition; README install aligned. Carry-forward: README
Quick start still shows fit_joint_hurdle_bcf + unpack placeholder (2.1
re-audit scope).

## Batch 4b-i (2026-06-11) — §2 stubs rebase [2.2, 2.3] — compressed

Stub copied from the archived L2 folder; owner downgraded to
NON-BINDING digest (deltas win; dies at archive). Reconciled:
generator= rename, min_segment_share, Calibration trimmed, 80% CIs,
posterior-identity, sim-adapter contract, power deferred.

## Batch 4b-ii (2026-06-11, in flight) — §2: tutorial audit + doc dispatch

2.1 AUDIT FINDINGS (tutorial draft vs refreshed deltas):
- Blocking API mismatches, FIXED now (decision-traceable): constructor
  carried dropped `hypothesized_segments` (D8) and
  `Calibration.from_sweep('clustered_realistic_v1')` (D3 — switched to
  skip()-default prose + uncalibrated-label explanation); check_setup
  prose named the dropped `bartz_mv_primitives_available` field;
  `compare.variants` SHIP-gate reference → ExpectedLossRule over
  `recommendation_summary`; "ε floors" → weight-floors wording; dead
  depends-on (target/sequential.py, compare/variants.py) → experiment/
  + analysis dirs; cross-tutorial TODO links wired to the 2.8/2.9 stub
  docs.
- NOT fixable yet (gated): generator-construction cell calls
  `pt.generators.clustered_realistic(K=3, seed=42)` — missing required
  template args AND the template returns a config tuple, not a
  Generator callable; final shape = §8 adapter API decision. 15→12
  cell restructure + 27 print → bare-expression conversions need the
  §6/§7 types + §9a reprs to exist. Round sizes (10k/20k/40k drafted)
  re-narrate at 9.1/9.2 build sizes; Colab carries GPU scale.
- Contract check: draft's `cell_obs.id` is CORRECT per the
  experiment-cells delta (`id`, not `cell_id`) — the type-stub digest
  had it wrong and was fixed (deltas win).
- Draft's extra history cell maps to the loop delta's
  history/state-accessors requirement — keep it scenario-bound (the
  design's 12-cell list is the minimum, not a cap).

Dispatched (first subagent dispatch of the change, background):
2.4-partial reference pages (public.rst sections for
pytyche.experiment.schedule/.cells/.setup + coverage-test module-list
sync + baseline bump-if-risen) + 2.8/2.9 stub docs with toctree wiring.
Allowlist excludes the tutorial (under main-thread audit concurrently).

Dispatch RETURNED clean: footprint exactly the allowlist (merge gate
passed); public.rst 'Sequential experiments' grouping + pytyche.setup
section; coverage-test modules synced; coverage 84/85→98/99 (2dp-floor
baseline unchanged, note re-measured — agent correctly let the file's
convention win over the prompt's literal wording); both stubs follow
the reserved-slot pattern. 2.5 canonical-tutorial framing added
main-thread after return (index.md was the dispatch's file while
running). Combined-state evidence: sphinx -W exit 0; docs tests 70
passed.

## Batch 4b-iii (2026-06-11) — §2 concept docs + scope [tasks 2.6, 2.7, 2.12]

sequential-targeting.md: L1 surface canonical up top (+tutorial
cross-ref); three-arm model → cell model; assign_and_observe hook
correction; script flags retired; v2-hte section cut; findings
reframed pre-release (numbers carried VERBATIM from f2070db-ported
content — owner challenged one paragraph mid-batch; verified
pre-existing via git show/log -S; the one genuinely-new word 'default'
was wrong and fixed to 'first-class' here AND in the dispatched
public.rst prose — schedule= is a required param, no API default).
overview.md: loop names pt.sequential_experiment; ε-clip step → cell
floors as drift-detection; sim-mode dress-rehearsal bullet (power API
v0.3+); + 'Scope and assumptions' subsection (2.12 site c). README:
'What pytyche is and isn't' (~100 words, site b). 2.12 site (a) =
sequential_experiment docstring → §7. Evidence: sphinx -W exit 0; docs
tests 70 passed.

§2 now closed except gated remainders (2.1 executable rewrite → §9;
2.4 sections for §6/§7 types; 2.12a docstring → §7).

## Batch 5 (2026-06-11) — §4 calibration wiring [4.1, 4.2; 4.4 partial]

Main-thread, Phase-A owner-approved — then **owner REVERSED the skip
sentinel mid-batch (D15)**: "is it not just settable to None?" → the
no-calibration choice is `None` at every surface; no skip constructor.
A red-first CalibrationSkip implementation was built and fully
reverted; deltas/design/proposal/tutorial/stub amended pre-sync
(openspec validate green). What landed:
- apply_calibration(None) → clean TypeError at the single enforcement
  point (analysis/_calibrate.py); guards test added (22 passed).
- 4.2 fit-kwarg sugar: NotImplementedError guards removed from
  fit_continuous/binary/hurdle (+pt.fit doc/type); post-fit delegation
  `result.apply_calibration(calibration)` when non-None; hurdle's two
  pooling branches share one application; signatures retyped
  `Calibration | None`; test_contract.py signature snapshot updated to
  the delta-pinned type.
- Evidence: test_fit_calibration_kwarg.py 3 passed on dev GPU —
  equivalence pins BIT-IDENTICAL sample arrays across kwarg vs
  fit-then-apply (121s); fast tier 1058/20s; pyright 0; ruff clean.
  Not numerics-adjacent (the equivalence test IS the guarantee): no
  GPU fingerprint re-run.
- 4.3 + 4.4's engine scenarios (None warn-once + label, K=2 on-path
  through the engine via from_directory artifact, regime propagation)
  are §6/§7-gated — 4.4 marked PARTIAL.

## Batch 6 (2026-06-11) — §6 recommendation engine [6.1–6.5, 6.7–6.11; 6.6→§7]

Phase-A approved (owner: "(1) is fine"; rule evidence = RECOMPUTE from
stored posteriors). 24 contract tests written main-thread red-first
(tests/test_experiment/test_recommendation.py; red = ModuleNotFoundError,
verified) — all fast-tier via tests/test_analysis/_builders hand-built
posteriors. Key design points pinned in the tests: engine CONSUMES
fit_policy_tree's allocation_map (no parallel Thompson; equality pin);
GraduationRule history view = prior rounds + provisional current
Experiment LAST (next_recommendation: NextRoundPlan | None — None only
on the provisional; §7 finalizes via dataclasses.replace);
n_visitors: int | None (None at schedule exhaustion — delta amended
pre-sync); rounds_completed = len(history)+1; seed → bootstrap_seed;
6.5 CIs corrected 90→80% (D6, delta wins; task text fixed);
CellObservation conditioning pinned only at the constant-draw
degenerate point + structural conventions. 6.6 (truth wire) → §7.

Three-phase dispatch ran end-to-end: worktree implementer (merge gate
clean — footprint = allowlist, contract test byte-identical; NOTE: my
shell cwd drifted into the worktree mid-gate and briefly faked a
violation — re-ran from real main, isolation held) + skeptical
reviewer. Reviewer findings, ALL fixed main-thread same session:
- HIGH-1 compute_cell_observations only ran on synthetic 2-D level
  draws violating the HurdleBCFResult contract → now REALIZED-ARM
  selection (K=2: p0/p1×sev0/sev1 channel by extraction Z; K>=3:
  (n,S,K) take_along_axis at the row's arm); contract-test fixture
  reworked to the real K=2 channel shape (pins p_samples stays None).
- HIGH-2 control was droppable → excluded (permanent lift reference).
- HIGH-3 Explore UniformPolicy lacked treatments= universe →
  index-misassignment after any drop; fixed.
- M4 GraduationCandidate.sustained_rounds now the ACTUAL
  consecutive-held count (ExpectedLossRule.consecutive_held +
  _SupportsConsecutiveHeld runtime protocol; fired-streak fallback).
- M5 cell CIs route through the calibration-aware interval path.
- M6 prose keyed on confidence AND decision (SHIP/CONTINUE/STOP
  fragments). LOWs: graduation enumerates active (no candidate∩dropped
  overlap); docstring wording.
- OWNER (mid-batch): credible_interval_80's digits-in-name design
  challenged → renamed credible_interval(draws, calibration, *,
  coverage=0.80) — convention as defaulted parameter; all L2 call
  sites updated (private module, no public-surface change).
Gates: experiment+analysis 255/5s; fast tier 1097/21s; pyright 0;
ruff clean (+2 cache-masked pre-existing findings fixed). Not
numerics-adjacent: no GPU fingerprint re-run.

NEXT: §7 state machine — SequentialExperiment + advance() per-round
pipeline (fit → calibration choice → analyze → cell observations →
recommend → Experiment assembly via dataclasses.replace finalization);
wire _warn_if_no_cuda into _fit_round; 6.6 truth wire
(evaluate_against_truth call); engine calibration scenarios 4.3/4.4
close there; 2.12a sequential_experiment docstring scope paragraph
(observational boundary wording per owner note). Phase A with owner
first. §8 sim adapter follows (dispatch candidate).
