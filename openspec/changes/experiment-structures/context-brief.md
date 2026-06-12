# Context Brief: experiment-structures

## Purpose

Make the experiment's cell layout a pluggable strategy
(`pt.sequential_experiment(structure=...)`) so the library supports the
valid design spectrum — hybrid triple (today, stays default), single-cell
continuous batched Thompson, later challenger cells — and evaluate the
structures side by side on a shared DGP×seed sweep. Full design history:
`docs/scratch/allocation-policy-design-notes-2026-06-12.md`.

## Key Decisions

- D1 `ExperimentStructure` protocol (mirrors GraduationRule): exactly
  `initial_cells(treatments)`, `cells(tree, active, history)`,
  `dropped_treatments(history, droppable)`. Structure owns cold start +
  cells + dropping; engine keeps fit/analyze/graduation/schedule.
  Structure-returned cells get the same validation as engine cells.
- D2 `HybridCells(0.05, 0.05)` default, BIT-IDENTICAL to v0.2 for
  cells/plan/dropping (bridge test = rollback guarantee). Legacy
  min_control_weight/min_explore_weight kwargs forward to it; structure
  + non-default legacy kwarg raises (no silent precedence).
- D3 `BatchedThompson(floor=0.02, initial_allocation=None)`: one
  'thompson' cell, TreePolicy at weight 1.0, allocation floored at
  floor (load-bearing there); cold start = FixedAllocationPolicy
  (None → uniform incl. control); dropping = sustained-below-floor on
  its own map (threshold semantics: open question — pin with a
  content-sharp test). Structures REBUILD allocation maps from
  tree.segments arm_best_probabilities (pre-clip Thompson weights) +
  a shared ε/K clip helper — no posterior access, no floor threading
  through the engine's tree fit.
- D4 Seam 1: `compute_cell_observations` reference = realized
  control-ARM members pooled across cells (not the 'control' cell id).
  DELIBERATE small numerical change to the hybrid's reference column
  (superset reference; Control cell self-lift ≈ 0, CI no longer pinned
  (0,0)). Raises only on zero realized control-arm members.
- D5 Seam 5: `fit_policy_tree(allocation_epsilon=0.02)` replaces the
  module constant; default unchanged. Standalone-L2 dial only — in-loop
  maps are structure-derived (D3). NO bcf-public-api delta (it defers
  signatures to l2-analysis-primitives); snapshot tests update.
- D6 Sweep: scripts/structure_sweep.py + DVC stage; structure × DGP ×
  seed; same seeds, DISTRIBUTIONAL comparison (trajectories diverge by
  construction — never claim same-realized-data); metrics: realized
  regret vs oracle (new small helper over realized arms + sim truth —
  do NOT modify evaluate_against_truth), rounds-to-graduation,
  wrong-lock-in, miscalibration arm (calibration mode recorded per
  record). DGP axes include late-emerging split + near-tie gap pair.
  Outputs are GRAPHS (owner 2026-06-12): regret-over-time curves +
  segment-stability trajectories as viz primitives (sweep-level and
  single-experiment) — the killer-demo comparison doc builds on them.
  Post-K≥3 extension (not here): calibration-vs-test DGP mismatch axis.
- Demo honesty (owner 2026-06-12): no-internal-spread delivery policies
  must show evidence-gated weight growth at realistic effect sizes; the
  how-to's worked example (EvorGatedArgmax variant, delivery weight ∝
  EVOR-resolved population share) encodes the rule. Drafts already written:
  docs/tutorials/batched-thompson-experiment.md +
  docs/how-to/custom-experiment-structures.md (Sketch, conf.py
  exclude_patterns stopgap) — task 1.1 is review/amend, not write.
- D7 Tutorial is an executable DRAFT from task 1 (Sketch state: plain
  fences + INTERNAL_DOCS + drafts index per dev-main-publishing-split);
  owner reviews the usage shape BEFORE implementation; fence-flip to
  {code-cell} when the surface imports (must-pass on dev builds);
  publish flip in the docs batch.
- D8 `segment_evor(posterior, segments, n_next) -> dict[int, float]`:
  per-segment leader-vs-runner-up closed-form EVSI (same form as
  recommendation_summary's EVOR), per visitor; the VOI currency for
  structural decisions. Method on the 3 result types (l2 ADDED req).
- D9 `EvorGatedCells(min_control, min_explore, evor_tolerance
  (KEYWORD-REQUIRED, no default), sustained_rounds=2,
  challenger_weight=0.10)`: argmax delivery weight = discretionary ×
  resolved population share; resolved = EVOR < tolerance under each of
  the last sustained_rounds posteriors (CURRENT tree rules evaluated
  against PAST posteriors — no cross-round leaf-id matching);
  runner-up challenger spawns same-round on unresolved segments.
  Open/close asymmetry: high EVOR opens exploration immediately, only
  sustained low EVOR closes it (uncalibrated = over-narrow = low EVOR
  = lock-in is the failure direction).
- D10 calibration_sensitive attribute (getattr default False; True on
  BatchedThompson + EvorGatedCells): uncalibrated warning escalates to
  name the structure + uncorrected functional; HybridCells keeps the
  generic text. Foundation: docs/scratch/calibration-decision-trace-
  2026-06-12.md (intervals calibrated, decision functionals not).
- Deferred: EVOR-based dropping; EVOR-weighted Thompson (knowledge-
  gradient variant) — sweep-measured follow-up candidates.

## Tasks

1. Drafts review/amend (both already WRITTEN 2026-06-12) + owner
   checkpoint
2–3. Seam: cell observations control-arm reference (tests → impl)
4–5. Seam: FixedAllocationPolicy (tests → impl)
6–7. Seam: fit_policy_tree allocation_epsilon + shared clip helper
     (tests → impl)
8–9. Structure surface: protocol + HybridCells + delegation + prose +
     warning escalation (tests → impl)
10–11. BatchedThompson (tests → impl) + tutorial fence-flip
12–13. segment_evor (tests → impl)
14–15. EvorGatedCells (tests → impl) + how-to fence-flip
16–17. Sweep: regret metric + runner + DVC stage + comparison viz
       (plot_regret_curves / plot_stability_trajectories) (tests →
       impl) + pilot findings (grounds evor_tolerance guidance)
18. Docs: publish flips, concept-page updates, reference surface
19. Verification: gates + behavior-identity final check

## Files Affected

src/pytyche/experiment/{sequential,recommendation,experiment,cells}.py
(+ structures.py), src/pytyche/analysis/_policy_tree.py + new
analysis EVOR module, src/pytyche/viz/ (comparison primitives),
src/pytyche/bcf/config.py (method docstrings), src/pytyche/__init__.py,
docs/reference/public.rst + coverage baseline,
docs/tutorials/batched-thompson-experiment.md (drafted),
docs/how-to/custom-experiment-structures.md (drafted),
docs/concepts/{experiment-structure,sequential-targeting}.md,
docs/tutorials/injecting-your-own-treatment-hypotheses.md,
docs/how-to/advanced-experimental-design.md, scripts/structure_sweep.py
(new), dvc.yaml, params.yaml, tests/test_experiment/ (+ test_structures.py
new), tests/test_analysis/test_policy_tree.py.

## Spec Pointers

- experiment-structures → Requirement: ExperimentStructure protocol owns
  the experiment's cell layout; Requirement: HybridCells is the default
  structure and reproduces the v0.2 engine; Requirement: BatchedThompson
  is a single-cell continuous Thompson structure; Requirement:
  EvorGatedCells is an EVOR-gated deterministic delivery structure;
  Requirement: Calibration-sensitive structures escalate the
  uncalibrated warning; Requirement: Structure independence of the
  loop's supporting machinery
  (openspec/changes/experiment-structures/specs/experiment-structures/spec.md)
- structure-evaluation → Requirement: Structure sweep runs structures
  over a shared DGP-by-seed grid; Requirement: Realized regret vs oracle
  is computed per replicate; Requirement: The sweep includes a
  miscalibration-sensitivity arm
  (openspec/changes/experiment-structures/specs/structure-evaluation/spec.md)
- sequential-experiment-loop → MODIFIED Requirement: pt.sequential_experiment
  returns a stateful iterable SequentialExperiment
  (openspec/changes/experiment-structures/specs/sequential-experiment-loop/spec.md)
- experiment-recommendation → MODIFIED Requirement: NextRoundPlan carries
  the recommended structure for the next round; MODIFIED Requirement:
  SequentialExperiment exposes capability methods for graduation,
  credibility, dropping
  (openspec/changes/experiment-structures/specs/experiment-recommendation/spec.md)
- experiment-cells → ADDED Requirement: FixedAllocationPolicy routes by
  fixed arm weights; MODIFIED Requirement: Default round-1 cell structure
  is Control + Explore at 50/50; MODIFIED Requirement: CellObservation
  surfaces per-cell observed performance
  (openspec/changes/experiment-structures/specs/experiment-cells/spec.md)
- l2-analysis-primitives → ADDED Requirement: segment_evor prices the
  per-segment value of one more round; MODIFIED Requirement: Posterior
  result types expose canonical analysis methods
  (openspec/changes/experiment-structures/specs/l2-analysis-primitives/spec.md)

## Constraints / Notes

- SEQUENCING: after sequential-experiment-api archives (4 of the
  MODIFIED bases are its specs — they must be standing before sync) and
  after dev-main-publishing-split Phase 3 (the draft-doc channel task 1
  uses). Validate passes pre-archive; SYNC would not.
- Ledger blockers already recorded upstream: compute_cell_observations
  'control' requirement + recommend()'s triple (this change closes
  both); K=2 legacy-path unification follow-up is gated on K>=3
  calibration, NOT on this change.
- Default-path behavior identity is the contract (D2); the ONE
  deliberate numerical change is the CellObservation reference column
  (D4) — call it out at sync.
- GPU fingerprint cadence: wiring/name-surface — no re-run; state the
  case at the ticks.
