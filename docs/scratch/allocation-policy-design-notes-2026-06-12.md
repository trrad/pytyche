# Allocation-policy design notes — 2026-06-12

Decision record from an owner + Claude design discussion, late in the
`sequential-experiment-api` implementation (post-Batch 11). The owner
raised that earlier, more manual iterations of this experimental design
used a different Optimized-cell structure: **each leaf gets its best
treatment 100% of the time (argmax-per-leaf), with alternatives tested
via a second optimized cell carrying an alternate policy-tree mapping**
— and that this can be statistically equivalent and easier to reason
about. This note records what the discussion established, the decision,
and the named follow-up candidate.

Relation to prior decisions: this revisits api-design-notes-2026-06-03
§9.2.5 ("Drop the three-regime allocator. Ship Thompson sampling with
ε-clip"). **That decision stands for v0.2** — see "Decision" below —
but the discussion produced a sharper map of the design space and a
candidate that addresses a real weakness of vanilla Thompson.

## What the discussion established

### 1. Cells-with-weights are a complete basis for per-leaf stochastic policies

A set of deterministic tree-policy cells (each a leaf→arm mapping) with
traffic weights induces, per leaf, a mixture over arms:
`allocation(leaf, arm) = Σ_i w_i · 1[cell_i maps leaf to arm]`. The
model consumes (visitor, arm, propensity) — not cell labels — so two
cells that agree except in contested leaves implement exactly a
per-leaf probabilistic allocation in those leaves, with mixture weights
set by cell weights.

This is exact, not approximate: the per-leaf allocation matrix lives in
a polytope of dimension `L(K−1)` (L leaves, K arms), so by Carathéodory
any target allocation — Thompson's included — is representable with at
most `L(K−1) + 1` deterministic cells. **The argmax + challenger-cell
design is Thompson in a different basis**, not a different statistical
design.

The trade is rank vs legibility. Full rank (8 leaves × K=4 → up to 25
cells) destroys everything that made cells attractive: no cell is a
nameable artifact, per-cell n thins out the clean cell-level readouts,
ops manages 25 variants. The cell representation's value is its
**low-rank regime** — 2–4 cells, each a shippable policy a human can
hold in their head. The empirical bet that makes low rank sufficient:
**ambiguity in practice is low-rank** (one or two contested leaves per
round, top-2 contests rather than three-way ties).

### 2. The Explore cell grounds identification, not information rate

In the argmax design, per-leaf arm-vs-arm contrasts remain identified —
the Explore cell randomizes over all active arms everywhere, propensities
recorded, the accumulated-data BCF refit consumes it all. The cost is
purely **information rate**: the Explore cell is a flat, fixed-rate
budget (`ε/K` to every arm in every leaf, resolved and unresolved
alike), while Thompson is a reallocating budget that moves spend to
wherever the decision is open.

Worked rate gap (K=4 active arms, 5/5/90 cell weights, leaf share s,
two near-tied arms A/B): Thompson gives the runner-up
`0.9 × 0.45 × s ≈ 0.40·s`; argmax gives it `0.05 × s / 4 ≈ 0.0125·s` —
~30× slower accrual, ~5–6× slower posterior-contrast SE shrinkage per
round. At a 50k round with s = 0.10, Explore gives the runner-up ~62
visitors in that leaf per round; at ~5% conversion that is ~3 converters
informing the hurdle's revenue arm. BCF partial pooling softens this
(for both designs equally).

Thompson's regret cost for this exploration is ≈ 0 by construction —
it only splits traffic between arms that are near-tied. A budget cell's
exploration cost is exogenous and flat: explored visitors in resolved
leaves pay the full gap to the best arm.

### 3. Variants considered and where they land

- **Thompson (or drop-the-losers) *inside* the Explore cell** — weakest
  variant. It reallocates a pot sized for floor duty (~2× gain against
  the ~30× gap; the rate ceiling is the cell weight, untouched), and it
  sacrifices the floor function (drift detection on written-off arms,
  propensities bounded away from zero) unless a floor is reintroduced
  inside Explore — i.e., Thompson-with-ε-clip rebuilt one level down.
  Flat floor and adaptive resolution are different jobs; one small cell
  can't do both.
- **Dynamic Explore weight** (large early, shrinking) — legitimate, but
  it is the rank-1 point on the same spectrum: per leaf the effective
  policy is `(1−w_t−c)·argmax + w_t·explore-dist + c·baseline`, a convex
  blend interpolating argmax → Thompson with one global dial. The
  principled setter for `w_t` is posterior uncertainty (aggregate EVOR),
  at which point it is adaptive allocation with extra steps.
- **Batched-regime caveat** (cuts toward the manual design): the
  regret-optimality results favoring Thompson come from online bandits
  with many small steps. This loop is a few large batches (3–10 rounds
  of tens of thousands of visitors); explore-then-commit-style designs
  are provably suboptimal but often within noise over so few rounds.
  The statistical differences compress, raising the relative weight of
  the ergonomic arguments.

The design space in one table — all three are per-leaf mixture
policies, identically identified, differing in parameterization rank:

| Parameterization | Rank | Legible artifact |
|---|---|---|
| Vanilla Thompson in Optimized (status quo) | full (per leaf) | the weights themselves |
| argmax + EVOR-sized challenger cell(s) | low (per cell) | each cell is a shippable policy |
| argmax + dynamic Explore weight | 1 (one dial) | a single explore fraction |

### 4. EVOR is the principled gate, and it fixes a real Thompson weakness

Vanilla Thompson explores on P(best) — uncertainty about *which* arm
wins, not *value of finding out*. Two arms near-tied with tiny,
tightly-bounded effects get a ~50/50 split indefinitely: wasted spread.
The decision-relevant gate is value-of-information (knowledge-gradient
family), and the closed form already exists in the codebase:
`expected_value_of_one_more_round` = `s·(φ(z) − z·Φ(−z))` is large
exactly when undecided AND the stakes are potentially substantial, and
→ 0 when the call is clear or the gap is provably trivial. Owner
framing: "resolving near ties is important when there is still a
significant chance that one option might be substantially better."

Per-leaf "value of resolving the top-2" is computable from existing
primitives: the A-vs-B contrast samples are `δ_A − δ_B`, and the same
normal-approximation EVSI applies. Not currently wired — EVOR exists
per (treatment, segment) vs baseline via `recommendation_summary`.

EVOR gating also dissolves the §9.2.5 objection to regime-style designs
("aesthetic, not regret-based"): the gate IS a regret quantity.

### 5. Concrete machinery incompatibility under argmax

`detect_dropped_treatments` (experiment/recommendation.py) drops any
treatment whose Optimized-allocation weight stays below ε across
consecutive rounds. Under Thompson, a near-tied runner-up keeps ~0.45
weights and stays alive. Under argmax maps every non-winning treatment
is 0.0 in every leaf — a near-tied runner-up would be detected as
"starved" and dropped, which is exactly wrong. The soft Thompson
weights are not just an allocation; they are the signal the dropping
logic feeds on. Any argmax-family design must redesign treatment
dropping — and the natural replacement (drop when the EVOR of resolving
the arm is below an opportunity-cost floor) is arguably more
defensible than weight-below-ε **even in the existing design**. That
piece has standalone value.

Also load-bearing for the status quo: Thompson's spread is cheap
insurance against posterior **miscalibration** — "near-tied" judgments
from an overconfident posterior are exactly where deterministic lock-in
hurts and Thompson self-corrects at full Optimized-cell rate.

## Decision (owner, 2026-06-12)

1. **Vanilla Thompson stays the shipped v0.2 engine.** §9.2.5 stands.
   It is implemented, spec-pinned, tutorial-baked, zero-knob; its known
   weakness is bounded in the few-batch regime; nothing in this
   discussion shows it wrong, only that something might be better.
   `sequential-experiment-api` is not reopened for this.
2. **The EVOR-gated challenger-cell design is a named follow-up
   candidate**, to be decided on simulation evidence, not argument.
   Sketch: Optimized cell = argmax mapping (the deployable policy);
   per round, leaves whose top-2 EVOR clears a stakes-denominated
   threshold get flipped to runner-up in a challenger cell sized by
   aggregate EVOR (no qualifying leaf → no challenger cell); Explore
   stays flat and small (pure floor/drift duty). Honest costs to pin:
   threshold + sizing rule + multi-contest bundling; EVOR's normal
   approximation is weakest in exactly the small leaves it gates on;
   more recommendation-engine machinery vs Thompson's zero knobs.

## Decision criterion: head-to-head simulation (spec sketch)

Three parameterizations: (a) vanilla Thompson in Optimized (status
quo); (b) argmax + EVOR-sized challenger cell; (c) argmax + dynamic
Explore weight (rank-1 baseline — cheap to include, completes the
spectrum).

Metrics:
- in-experiment regret (realized value vs always-best oracle)
- rounds-to-graduation
- **wrong-lock-in rate**: final policy assigns a materially-worse arm
  in some leaf (gap above a materiality threshold in outcome units)
- **miscalibration sensitivity**: re-run with deliberately
  miscalibrated posteriors (e.g., bypassing/perturbing the R(p)
  correction) — "Thompson as calibration insurance" is among the
  strongest status-quo arguments and must be tested, not assumed

DGP axes:
- number of simultaneously contested leaves (1 vs several — probes the
  low-rank bet directly)
- gap structure: near-tie-trivial (both effects tiny) vs
  near-tie-material (large but uncertain gap) — where EVOR should
  visibly beat Thompson if it is going to
- K (2-arm degenerate case through K=4+)

Substrate: `simulate_e2e` harness + the generator's
`treatment_assignment` hook cover most of what's needed.

## Open question (owner to decide)

Should the Optimized cell's policy be **pluggable** at the
`pt.sequential_experiment` surface in v0.2? The `Cell`/`TreePolicy`
machinery already accepts arbitrary allocation maps; the rigidity is
only in `recommend()`'s hardcoded Control+Explore+Optimized triple. If
pluggable, the follow-up lands as a purely additive recommendation
strategy rather than a behavior change to a shipped default. Worth
settling while `sequential-experiment-api` is still open, even if the
answer is "keep it closed until the sim runs."

**Owner leaning (2026-06-12, same session):** both designs are
completely valid structures the library should be able to support —
the framing is "supported experiment structures," not "pick the
winner." That strengthens the pluggable-policy answer: the follow-up
change is then about *supporting* the argmax + challenger-cell
structure as a first-class option (with its EVOR sizing and its own
treatment-dropping rule), and the sim comparison informs *defaults and
guidance*, not whether the structure exists. Related: a pedagogical
explainer of the supported experiment structures with visual aids is
under consideration, leaning on the experiment-history GIF rendering
work in flight (viz/_gif.py) — different structures rendered as
animations of cell layout + per-leaf allocation evolving over rounds.
(Shipped same day as `docs/concepts/experiment-structure.md`.)

## Follow-up (owner, 2026-06-12, later same day): the hybrid observation

Owner observation on the shipped design itself: given Thompson
allocation inside the Optimized cell, the three-cell layout "doesn't
really make a ton of sense" — it would be more coherent as a
continuous single-cell batched-Thompson series of rounds with the
initial allocation informed by prior beliefs. The machinery supports
both; the shipped design is "a rather odd blend."

The observation is correct as history: the cell layout was designed
for a deterministic optimized policy, and §9.2.5 swapped Thompson in
as the allocation rule without revisiting whether the surrounding
cells still earn their keep. The result genuinely double-pays:

- **Two exploration mechanisms.** The Explore cell spends 5% flat
  while Thompson spreads adaptively inside the Optimized cell. At a
  flat prior, round-1 Thompson IS near-uniform — the Explore cell's
  job, done by the rule that handles every later round.
- **Two floor mechanisms.** Thompson's internal ε-clip is documented
  as "mostly redundant in the canonical cell structure" — a smell:
  one mechanism exists to guarantee what the other was sized for. In
  a single-cell design the ε floor becomes load-bearing (and would
  likely want per-arm policy rather than a flat ε/K).

What the structural cells buy that pure single-cell Thompson does NOT
reduce to (the honest case for the hybrid):

1. **Model-independent insurance.** The floors' propensities do not
   depend on the model's current beliefs. Thompson's exploration is
   model-driven: an overconfidently-wrong posterior under-explores
   exactly where it is wrong. Flat floors hold regardless — the same
   miscalibration-insurance argument that favored Thompson over
   argmax, applied one level up.
2. **Feature-space vs policy-structure exploration.** Per-segment
   Thompson explores over the *current tree's* decision structure.
   Once a leaf resolves, Thompson stops varying arms inside it — but
   discovering that the leaf should SPLIT requires outcome variation
   under multiple arms within it. The Explore cell randomizes over
   feature space independent of the current segmentation, hedging
   against the tree itself being wrong. Pure Thompson at segment
   granularity starves the segmentation's own learning signal in
   resolved regions.
3. **Design-based policy readout.** A fixed-share randomized Control
   cell yields a simple design-based estimate of the whole adaptive
   policy's value vs status quo ("the policy is worth +X per
   visitor"), robust to model misspecification. Single-cell Thompson
   still identifies arm contrasts model-based, but loses the clean
   policy-level cohort comparison.

Whether those three are worth ~10% flat spend is a quantitative
question, not an argument. **Sim spec amended:** add parameterization
(0) — pure single-cell batched Thompson, prior-informed round 1,
ε-floors only, no structural cells — alongside (a) hybrid/status quo,
(b) argmax + EVOR-sized challenger, (c) argmax + dynamic explore
weight. The miscalibration-sensitivity metric and a
"tree-discovers-late-structure" DGP (a segment whose split only
becomes detectable after round 2) directly target the two strongest
pro-floor arguments above.

Expressibility note: structure (0) is already representable by the
shipped cell machinery — `cells = [Cell(id="thompson",
policy=TreePolicy(tree, allocation_map), weight=1.0)]` is a valid
plan; round-1 prior-informed weights need only a trivial
fixed-allocation policy. Only `recommend()`'s hardcoded triple stands
between the engine and all three structures, which further supports
the strategy-pluggable v0.3 shape: the cell list IS the structure; the
engine should accept a structure strategy and default to one.

The explainer page (`docs/concepts/experiment-structure.md`) was
updated the same day: "Why this shape" now names the flat-spend
price, and the forward-looking section presents the spectrum —
single-cell continuous Thompson ← hybrid (shipped) → deterministic
cells + challengers.

## API sketch: structures as a strategy (owner question, 2026-06-12)

Owner question: what does API usage look like for easy use of both
patterns, what L1/L2 changes are needed, and do we have everything for
the next evaluation step — both structures side by side over the same
data sweep, then tutorials for both paths.

### What already exists (more than expected)

- `SequentialExperiment.advance(cells=...)` already accepts a
  per-round cell override (weight-sum validated, exempt from the
  engine's min-weight floors), and the constructor's `cells=` replaces
  the cold-start round's cells. A hand-rolled pure-Thompson loop is
  feasible TODAY: each round, build one cell from the prior round's
  `next_recommendation.tree` (`TreePolicy(tree, allocation_map)`,
  weight 1.0) and pass it to `advance()`.
- `Cell` / `TreePolicy` / arbitrary allocation maps are public and are
  a complete basis for per-segment stochastic policies.
- `plot_cells` / `experiment_evolution_gif` / the plan types are
  duck-typed over the cell list — visualization generalizes for free.
- Graduation rules consume posterior quantities + history — structure
  independent.
- The sim adapter and propensity recording are cell-generic.

### Gaps (the seams, all small and named)

1. **`compute_cell_observations` requires a cell with id `'control'`**
   (raises otherwise) — hard blocker for single-cell runs even via the
   `advance(cells=...)` hatch. Already in the ledger. Fix direction:
   reference by control *arm* membership across cells (or per-arm
   observation rows), not by cell id.
2. **`recommend()` hardcodes the triple** — cells, and also the prose
   templates that narrate Control/Explore/Optimized. The strategy
   refactor must move both.
3. **Treatment dropping is structure-coupled**:
   `_optimized_allocation_map` looks for an `optimized*`-prefixed
   `TreePolicy` cell; any other structure silently disables dropping.
   Dropping belongs to the structure strategy (or becomes
   EVOR/P(best)-based and structure-independent — standalone value
   noted above).
4. **Missing trivial policy** for prior-informed round 1: a
   `FixedAllocationPolicy` (weights over arms, no tree). Round 1 today
   is `cold_start_plan` = 50/50 Control + uniform Explore.
5. **`fit_policy_tree` bakes ε=0.02 into `allocation_map`** — in a
   single-cell structure the floor is load-bearing and wants to be the
   structure's dial; expose it (or let structures recompute via
   `thompson_allocation(epsilon=...)`).
6. **Calibration reach** (ledger, D25 adjacent): the intervals-only
   artifact does not correct the win-frequency probabilities Thompson
   consumes. Hits pure Thompson hardest (allocation is everything
   there) — an evaluation dimension for the sweep, not an API gap.

### Proposed surface

Mirror the `GraduationRule` precedent — a protocol + shipped
implementations, defaulting to today's behavior:

```python
exp = pt.sequential_experiment(...)                       # default: HybridCells(0.05, 0.05)

exp = pt.sequential_experiment(..., structure=pt.BatchedThompson(
    floor=0.02,                                           # per-arm minimum share — load-bearing here
    initial_allocation={"control": 0.5, "blue": 0.25, "ship": 0.25},  # prior beliefs, round 1
))

exp = pt.sequential_experiment(..., structure=pt.HybridCells(
    min_control_weight=0.05, min_explore_weight=0.05,     # today's dials, relocated
))
# later: pt.ChallengerCells(evor_threshold=..., challenger_weight=...)
```

```python
class ExperimentStructure(Protocol):
    def initial_cells(self, treatments, n_visitors) -> list[Cell]: ...
    def cells(self, tree_result, active, history) -> list[Cell]: ...
    def dropped_treatments(self, history, droppable) -> list[str]: ...
```

Engine keeps fit / analyze / graduation / schedule / bookkeeping; the
structure owns cold start, per-round cells, and dropping semantics.
`min_control_weight` / `min_explore_weight` stay as top-level kwargs
forwarding to the default structure (back-compat).

### Side-by-side sweep (the evaluation step)

Framing correction that matters: same DGP + seed ≠ same realized data
— adaptive allocation makes trajectories diverge after round 1, so
"both across the same data sweep" means the same generator config +
seed grid, compared distributionally over replicates (structure × DGP
× seed). Pieces in place: simulate_e2e harness, generator assignment
hook, manifest's reserved `pytyche.<capability>` namespace for a
tracking extension, DVC sweep pattern. Missing: a sweep runner script
+ dvc stage, and a realized-regret-vs-oracle metric (truth exists in
sim mode; `evaluate_against_truth` scores the tree, not the realized
traffic — small addition over CellObservations + truth).

### Tutorials

Once `structure=` lands: the canonical adaptive tutorial stays hybrid;
a sibling tutorial runs the SAME generator + seed as pure batched
Thompson and puts the two evolution GIFs side by side (the
pedagogical payoff of duck-typed viz). `experiment-structure.md` is
the hub linking both. The existing
`injecting-your-own-treatment-hypotheses` placeholder is the natural
home for the custom-cells / challenger path.

### Sequencing

New capability → its own OpenSpec change (working name
`experiment-structures`) after `sequential-experiment-api` archives.
Suggested order inside it: seams first (1–5 above, each small), then
the strategy surface, then the sweep, then tutorials — the sweep
informs which structure defaults ship, not whether structures exist.
