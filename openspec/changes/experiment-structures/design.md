# Design: experiment structures

## Context

Full design history in `docs/scratch/allocation-policy-design-notes-2026-06-12.md`
(the owner discussion this change implements): the shipped three-cell
hybrid is one point on a spectrum of valid structures; cells-with-weights
are a complete basis for per-segment stochastic policies; the engine's
only structure coupling is five named seams. `advance(cells=...)` and the
constructor's `cells=` override already exist; `Cell`/`TreePolicy` are
public. Sequenced after `sequential-experiment-api` archives (its specs
are four of the delta bases) and after `dev-main-publishing-split` (the
draft-doc execution channel this change's tutorial uses).

## Goals / Non-Goals

**Goals:**

- `pt.sequential_experiment(structure=...)` with `HybridCells` (default,
  behavior-identical), `BatchedThompson`, and `EvorGatedCells` shipped.
- `segment_evor` per-leaf top-2 EVSI primitive on the analysis surface —
  the value-of-information currency structural decisions are priced in.
- The five seams closed so ANY conforming structure gets observations,
  graduation, viz, and propensity recording for free.
- The structure × DGP × seed evaluation sweep with a
  realized-regret-vs-oracle metric and a miscalibration-sensitivity arm.
- The `batched-thompson-experiment` tutorial drafted as a runnable
  notebook from design stage (the doc-driven forcing function).

**Non-Goals:**

- EVOR-based treatment dropping (recorded as standalone-valuable; not
  here — `EvorGatedCells` keeps the sustained-below-threshold rule).
- EVOR-weighted Thompson allocation (the knowledge-gradient variant
  fixing Thompson's explores-on-P(best) flaw) — measured by the sweep as
  a follow-up candidate, not shipped.
- Per-contrast K≥3 / draw-level calibration (separate change, scoped by
  `docs/scratch/calibration-decision-trace-2026-06-12.md`); this change
  only MEASURES the miscalibration sensitivity and encodes the
  open/close asymmetry + warning escalation as the interim posture.
- Changing any default behavior: the default path stays bit-identical.

## Decisions

### D1 — `ExperimentStructure` protocol: three methods, mirrors `GraduationRule`

```python
class ExperimentStructure(Protocol):
    def initial_cells(self, treatments: Sequence[str]) -> list[Cell]: ...
    def cells(
        self,
        tree: PolicyTreeResult,
        active: Sequence[str],
        history: Sequence[Experiment],
    ) -> list[Cell]: ...
    def dropped_treatments(
        self,
        history: Sequence[Experiment],
        droppable: Sequence[str],
    ) -> list[str]: ...
```

The structure owns cold start, per-round cells, and dropping; the engine
keeps fit / analyze / graduation / schedule / bookkeeping. Rationale for
including dropping: the current rule reads the Optimized cell's
allocation map — it is structure-semantics, and leaving it in the engine
silently no-ops for non-triple layouts (the recorded bug class).
Alternative rejected: a `structure="thompson"` string enum — no room for
operator-tuned parameters or third-party structures, and the protocol
precedent (`GraduationRule`) already exists.

Testability: structures are pure functions of (tree result, history) —
unit-testable from builders with no fits. The engine's delegation is
covered by a behavior-identity bridge (D2).

### D2 — `HybridCells` is the default and is bit-identical to v0.2

`HybridCells(min_control_weight=0.05, min_explore_weight=0.05)` carries
today's `recommend()` cell logic verbatim, including the 50/50
Control+Explore cold start and the sustained-weight dropping rule. The
top-level `min_control_weight`/`min_explore_weight` kwargs remain and
forward to it (back-compat; passing both a `structure=` and the legacy
kwargs raises — no silent precedence). The bridge test pins
behavior-identity: engine output with default structure equals
pre-change output on the seeded e2e scenario.

### D3 — `BatchedThompson` semantics

`BatchedThompson(floor=0.02, initial_allocation=None)`:

- Per-round: ONE cell (`id="thompson"`) wrapping
  `TreePolicy(tree, allocation_map)` at weight 1.0, where the allocation
  map is the per-leaf Thompson mixture floored at `floor` — the ε-clip
  is the load-bearing identification/drift floor here, not a redundant
  safety net.
- Map derivation (finding from drafting the tutorial/how-to): the
  structure REBUILDS its allocation map from
  `tree.segments[*].arm_best_probabilities` — the pre-clip Thompson
  weights are already on the tree result — and applies its own floor.
  No posterior access, and no threading of `floor` through the engine's
  tree fit; any reweighting scheme expressible over
  `arm_best_probabilities` is a structure. The iterative ε/K clip ships
  as a small shared helper so structures don't re-implement it.
- Cold start: one cell with `FixedAllocationPolicy(initial_allocation)`;
  `None` → uniform over all arms including control (flat-prior Thompson).
- Dropping: the sustained-below-floor rule applied to its own cell's
  allocation map (same detector logic, reached through the structure
  hook rather than an `optimized*` prefix scan).
- Prose: structure supplies its plan narration fragments (the engine's
  templates currently narrate the triple by name).

### D4 — Seam 1: cell observations reference control by ARM, not cell id

`compute_cell_observations` drops the `'control'`-cell requirement: the
lift reference becomes the members whose REALIZED arm is the control
variant, pooled across cells. For the hybrid this is a strict superset
of today's reference (control cell + explore/optimized control
assignments) — a deliberate, small numerical change to the
CellObservation reference column, called out in the spec delta; the
hybrid's per-cell rows are otherwise unchanged. Raises only when the
control arm has zero realized members anywhere (an experiment that
cannot measure lift). No JIT boundaries touched anywhere in this change.

### D5 — Seam 5: `fit_policy_tree(allocation_epsilon=0.02)`

The baked-in `_ALLOCATION_EPSILON` becomes a keyword with the same
default (no behavior change). This is the *standalone L2* dial — direct
`fit_policy_tree` callers set it; in-loop, structures derive their own
maps from `arm_best_probabilities` (D3) and never thread a floor
through the engine's tree fit. No `bcf-public-api` delta — its
analysis-methods requirement defers signatures to
`l2-analysis-primitives`; the signature-snapshot tests update with the
new kwarg.

### D6 — Sweep architecture

`scripts/structure_sweep.py` + a `structure_sweep` DVC stage
(params.yaml-driven), grid = structure × DGP scenario × seed. Same
generator configs and seeds across structures; trajectories diverge by
construction, so all comparisons are distributional over seed
replicates. Metrics per replicate: realized regret vs oracle (per-round
realized value from visitor-level realized arms + sim truth's
per-visitor potential outcomes; oracle = always-best-arm value — small
new metric helper, NOT a change to `evaluate_against_truth`),
rounds-to-graduation, wrong-lock-in (final policy assigns an arm
materially worse than the leaf's true best), and a
miscalibration-sensitivity arm (same grid with calibration bypassed /
perturbed). Manifest extension under `pytyche.structure_sweep`. DGP axes
include the late-emerging-split scenario (probes the floors'
feature-space-exploration argument directly).

Sweep outputs are graphs, not just scalars (owner direction
2026-06-12): per-round **regret-over-time curves** (replicate band per
structure) and **segment-stability trajectories** across rounds are the
core comparison artifacts — they show *why* a structure wins, not just
that it does. The viz primitives (`plot_regret_curves`,
`plot_stability_trajectories` over sweep records and over a single
experiment's history) land with the sweep and are what the
killer-demo-tier "comparing experiment designs" doc will be built from.
Planned post-K≥3 extension (not this change): a
calibration-vs-test-DGP-mismatch axis — train R(p) on one DGP family,
run the loop on a shifted family — replacing the synthetic
perturbed-calibration arm with the realistic version.

### D7 — Tutorial as executable draft (pilots the (b) lifecycle)

`docs/tutorials/batched-thompson-experiment.md` is written in Sketch
state (plain fences, `INTERNAL_DOCS`, drafts index) as one of the FIRST
tasks — it is the review artifact for this design's API. Fence-flip to
`{code-cell}` the moment `structure=` imports; publish flip in the
closing docs batch. Same generator + seed as the canonical hybrid
tutorial; closes with the two evolution GIFs side by side.

(Drafted early, 2026-06-12, alongside
`docs/how-to/custom-experiment-structures.md` — the power-user
assemble-your-own path: protocol → custom structure → sim validation →
real delivery. Both currently ride the `conf.py exclude_patterns`
stopgap until the channel mechanism lands.)

Demo honesty requirements from owner review (2026-06-12): structures
whose delivery policy has no internal spread must *show* evidence-gated
traffic growth on realistic effect sizes — reliable segment discovery
takes several hundred thousand visitors, and the allocation chart
growing round over round IS the certainty story. The hybrid's
jump-to-90% is valid only because Thompson inside the cell keeps open
questions funded; the how-to's worked example encodes the growth rule.
Tutorials add a calibrated-run variant once a bundled/example
calibration artifact exists (currently `calibration=None` with the
explicit uncalibrated warning).

### D8 — `segment_evor`: per-leaf top-2 EVSI

`segment_evor(posterior, segments, n_next) -> dict[int, float]` — for
each segment, the closed-form preposterior EVSI (`s·(φ(z) − z·Φ(−z))`,
same form as `recommendation_summary`'s
`expected_value_of_one_more_round`) for the segment's
leader-vs-runner-up contrast, per visitor, at a hypothesized next-round
segment n (`n_next` scalar or per-segment dict). Built from the existing
`contrast_samples` + `segment_member_mask` machinery; no new posterior
plumbing. This is the principled replacement for probability-threshold
"resolved" heuristics: a near-tie over a negligible margin prices at
≈ 0 (resolved in the only sense that matters), a 0.85-leader over a
large uncertain margin prices high (explore exactly there).

### D9 — `EvorGatedCells` semantics

`EvorGatedCells(min_control_weight=0.05, min_explore_weight=0.05,
evor_tolerance, sustained_rounds=2, challenger_weight=0.10)`:

- Cells: Control floor + Explore + argmax delivery (`TreePolicy`, each
  leaf 100% on its leader) + a runner-up challenger cell when any
  segment is unresolved.
- Growth gate: a segment is RESOLVED when its `segment_evor` is below
  `evor_tolerance` under each of the last `sustained_rounds` rounds'
  posteriors — the CURRENT tree's segment rules evaluated against past
  posteriors (rules are predicates; this sidesteps cross-round leaf-id
  matching, which stays an open design problem). Delivery weight =
  discretionary traffic × resolved population share; the unresolved
  remainder stays in Explore.
- Open/close asymmetry (from the calibration decision trace):
  exploration OPENS on high EVOR immediately (challenger spawns the same
  round); only sustained low EVOR CLOSES it. Rationale: uncalibrated
  posteriors are over-narrow, over-narrow reads as low EVOR, and low
  EVOR contracts exploration — the failure direction is lock-in, so
  contraction carries the friction.
- Dropping: sustained-below-threshold (as HybridCells), NOT EVOR-based
  (non-goal).

### D10 — Calibration-sensitive structures escalate the uncalibrated warning

Structures declare `calibration_sensitive: bool` (protocol-optional
attribute; engine reads it via `getattr(structure,
"calibration_sensitive", False)`). When True and the experiment runs
with `calibration=None`, the once-per-experiment uncalibrated warning
names the structure and the uncorrected functional it acts on
(P(best) / EVOR) instead of the generic interval-coverage text.
`BatchedThompson` and `EvorGatedCells` set it; `HybridCells` does not
(its floors are the structural insurance — the warning stays generic).
Same warning category (`UncalibratedWarning`), same once-per-experiment
and stacklevel discipline.

## Key Type Contracts

- `ExperimentStructure` protocol — D1 signature above; runtime-checkable;
  exported at `pytyche.ExperimentStructure`.
- `HybridCells` / `BatchedThompson` — frozen dataclasses; fields exactly
  `(min_control_weight: float, min_explore_weight: float)` /
  `(floor: float, initial_allocation: dict[str, float] | None)`.
  Constructor-validated: weights/floor in range; `initial_allocation`
  keys ⊆ treatments universe, values sum to 1 within 1e-6.
- `EvorGatedCells` — frozen dataclass; fields exactly
  `(min_control_weight: float, min_explore_weight: float,
  evor_tolerance: float, sustained_rounds: int,
  challenger_weight: float)`; `evor_tolerance` is per-visitor in the
  metric's units (no default until the pilot sweep grounds one — keyword
  required).
- `segment_evor(posterior, segments, n_next: int | dict[int, int])
  -> dict[int, float]` — per-segment, per-visitor leader-vs-runner-up
  EVSI; keys are segment ids; values ≥ 0; raises on `posterior.observed
  is None` and on unknown segment rules, matching `recommendation_summary`'s
  contract.
- `calibration_sensitive: bool` — optional structure attribute (engine
  reads `getattr(structure, "calibration_sensitive", False)`); True on
  `BatchedThompson` and `EvorGatedCells`.
- `FixedAllocationPolicy(allocation: dict[str, float])` — joins the
  policy set in `experiment/cells.py`; `assign` samples by the fixed
  weights; `describe()` renders the weights.
- `compute_cell_observations(posterior, cells, cell_assignment)` —
  signature unchanged; the `'control'`-cell-id requirement is removed
  from its contract (raises on zero realized control-arm members
  instead).
- `fit_policy_tree(..., allocation_epsilon: float = 0.02)` — appended
  keyword; snapshot delta in bcf-public-api.
- `SequentialExperiment(..., structure: ExperimentStructure | None = None)`
  — `None` → `HybridCells` built from the legacy kwargs; supplying both
  `structure` and a non-default legacy kwarg raises `ValueError`.

## Risks / Trade-offs

- [D4 changes the hybrid's reference column numbers] → spec'd
  explicitly + a content-sharp test pinning the new reference
  definition; the e2e identity bridge (D2) covers everything else.
- [Single-cell Thompson starves within-leaf variation for tree
  discovery] → known design property (the floors argument), measured by
  the late-emerging-split DGP axis, not hidden; tutorial documents the
  trade.
- [Probability-consuming allocation is uncorrected by intervals-only
  calibration] → the miscalibration arm exists precisely to quantify
  this for `BatchedThompson` guidance; D10's escalated warning makes
  the exposure visible to operators in the interim.
- [Uncalibrated EVOR reads over-narrow posteriors as "resolved" →
  premature lock-in] → D9's open/close asymmetry (contraction requires
  sustained low EVOR; expansion is immediate), the keyword-required
  `evor_tolerance`, and the sweep's miscalibration arm covering
  `EvorGatedCells`; the structural fix is draw-level calibration
  (separate change, scoped by the calibration decision trace).
- [Sweep cost] → grid sized like the cheap-sweep cadence (CPU loop at
  small rounds for breadth; one GPU spot-check config); recorded in
  params.yaml, not hardcoded.
- [Two changes touching `recommend()`-adjacent prose: graduation prose
  vs structure prose] → structure supplies only the cell-narration
  fragments; decision/confidence prose stays engine-owned.

## Migration Plan

Pure addition behind a default that is behavior-identical (D2 bridge
test is the rollback guarantee). Seams 1/4/5 land first as independent
MRs-within-the-change (each green standalone); strategy surface next;
sweep + tutorial close. GPU fingerprint cadence: seams and surface are
wiring/name-surface (bridge tests carry the guarantee); the sweep is new
computation — no fingerprint re-run required, state this at the ticks.

## Open Questions

- `BatchedThompson` dropping: sustained-below-floor mirrors the hybrid's
  rule, but with the floor load-bearing the threshold may want to be
  `floor` exactly vs `epsilon`-like slack — pick during implementation
  with a content-sharp test either way.
- Index-resolution universe for structure-built `TreePolicy` cells
  (surfaced drafting the how-to): `cells()` receives `active`, but
  `Policy.assign` resolves indices against a treatments universe. The
  drafts pass `treatments=list(active)`; pin during implementation
  whether `active` IS the per-round universe after drops (the engine's
  own cells suggest yes) and document it in the protocol docstring.
- Whether the sweep's wrong-lock-in materiality threshold is an operator
  param of the sweep or fixed per DGP scenario (lean: per-scenario in
  params.yaml).
