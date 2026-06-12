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

## Batch 5 (2026-06-11) — §4 calibration wiring [4.1, 4.2] — compressed

Owner reversed the skip sentinel mid-batch (D15: None everywhere; no
skip constructor; artifacts amended pre-sync). apply_calibration(None)
→ TypeError at the single enforcement point; fit-kwarg sugar delegates
post-fit (bit-identical equivalence pinned on dev GPU, 121s); fast
tier 1058/20s. 4.3/4.4 engine scenarios deferred to §6/§7 (closed in
Batch 7).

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

## Batch 7 (2026-06-12) — §7 state machine [7.1–7.9, 4.3, 4.4, 6.6, 3.5 carry-forward, 2.12a]

Phase A surfaced two spec gaps, both owner-ruled:
- **D17** cell membership travels via a reserved `cell` column in the
  visitors frame (propensity-columns pattern; not derivable post hoc —
  an Explore-cell visitor can draw control). bcf-public-api delta
  gained a MODIFIED extraction requirement (cell excluded from
  features); loop delta gained adapter-records-cell + missing-column
  scenarios; extraction.py + contracts.RESERVED_CELL_COLUMN landed
  red-first.
- **D16** NextRoundPlan carries the round's PolicyTreeResult ("obviously
  the plan needs the optimized-cell information"); None only on the
  cold-start plan. Recommendation delta amended; recommend() passes
  tree=tree_result; loop consumes plan.tree for the truth wire and
  num_trees_tau sizing — no duplicate 50-bootstrap tree refit.
- Test seam (owner-approved): fast tier monkeypatches
  `SequentialExperiment._fit_round(self, cumulative, round_idx)` with a
  builder-backed fake constructed FROM the loop's cumulative data
  (alignment/row-count invariants stay real); real fits at statistical
  tier. Harness smoke-validated against the real engine pre-dispatch
  (§6 HIGH-1 lesson).

What landed (commit fbbe8d1 = Phase A; this commit = implementation):
- `src/pytyche/experiment/sequential.py` via three-phase worktree
  dispatch: SequentialExperiment (locked kw-only constructor),
  atomic advance() (plan resolution/overrides → generator → loud
  validation [cell column, unknown cell ids, out-of-universe variants,
  identity/mode flips] → cumulative variant-major build + position map
  → _fit_round → cell observations (past rows sentinel) → recommend
  (full universe) → cumulative-truth realignment + evaluate_against_truth
  via plan.tree → commit-at-end), run_to_completion (ValueError naming
  n_rounds; graduation early-stop), defensive-copy accessors,
  capability methods, summary/confidence, UncalibratedWarning
  warn-once-per-instance in advance(); sequential_experiment function
  form with the 2.12a scope paragraph (current-API observational
  boundary per owner note). Re-exports: package + top-level lazy (7.8).
- _fit_round: fit_hurdle_bcf imported by name (spy-able), calibration=
  explicit every round, round 0 omits num_trees_tau, round ≥1 sizes via
  next_fit_num_trees_tau(prev.posterior, prev.plan.tree, cumulative_n),
  SeedSequence per-round fit seeds, then analyze(...).
- Tests: 44 fast contract (stub seam; incl. cumulative-truth rmse==0
  alignment pin on unequal rounds + position-coded cell-leak pin), 9
  statistical e2e (real fits 254s: cumulative rows, uncalibrated
  warn+label, K=2 artifact on-path, regime-mismatch propagation with
  empty history, loop-path NoCudaWarning, num_trees_tau spy), 5
  implementer internals tests (position map, weighted truth scalars).
- Reviewer: no CRITICAL/HIGH. MEDIUMs fixed main-thread: unknown cell
  ids now raise (delta scenario added); out-of-universe variant names
  now raise (delta scenario added). LOWs: sentinel id rejected as plan
  cell id; constructor cells weight-validated; warn moved after round
  validation. Implementer BLOCKED once on a genuine harness off-by-one
  (MY `_k2_exp(round_sizes=...)` calls missing n_rounds=2) — fixed
  orchestrator-side, assertions untouched.
- Evidence: fast tier 1257/20s; experiment fast suites 121 passed;
  e2e 9 passed (254s) re-run on merged main; pyright 0; ruff --no-cache
  clean; openspec validate green; **GPU fingerprint at the §6/§7
  boundary: tests/test_bcf/test_contract.py -m gpu → 14 passed (604s)**.
- 4.4 deviation noted in the tick: e2e artifact constructed directly
  (Calibration over a correction literal), not from_directory — same
  frozen type/regime contract; loader I/O is the calibrate suite's.

NEXT: §8 generator integration — sim-mode adapter (8.2: assign per the
plan's cells via policy.assign + treatment_assignment hook, no
fixed-probabilities fallback; 8.2a blended propensity recording; cell
column recording per D17), Generator alias confirm/re-export (8.1),
reference-page doc (8.3), tests incl. the deferred K=3 loop e2e (8.4).
Dispatch candidate per plan; Phase A with owner first (adapter API
shape decides the tutorial's generator-construction cell). 2.4
public.rst sections for the §6/§7 types ride the §9 doc pass.
