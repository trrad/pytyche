# Killer demo outline — 2026-06-04

Notebook-shape outline for the v0.2 acceptance-criterion demo. Drafted
during the Phase B–E explore session as the forcing function for the
Phase E openspec change: the L1 API back-derives from "what does this
notebook need to call."

**Status: OUTLINE.** The cells below are sketched; code is illustrative,
not yet runnable. Markdown narration is closer to final shape since
that's what the doc-first workflow needs to lock first. Open API
questions are flagged inline with `[OPEN]`.

**Target:** myst-nb / Jupyter notebook, GPU runtime, rendered through
Sphinx for the docs site + the same notebook served via Colab from the
README. K=3 treatments at the intro level; the realistic K=5–10
operating regime is documented in concept docs separately.

**Drop:** the side-by-side conventional-vs-pytyche comparison shape.
The demo is full E2E pytyche-only. The "why pytyche over conventional"
comparison story lives in a separate marketing artifact.

---

## Scenario

E-commerce experimentation team running adaptive enrichment over three
rounds. Three candidate treatments under evaluation, all variants of
checkout-promotion strategies:

- `control` — no promotion
- `low_promo` — small storefront promo
- `free_ship` — free shipping above $50

Visitors arrive in geometric batches: 10k → 20k → 40k = 70k total over
three rounds. The DGP is pytyche's `clustered_realistic` template at
K=3 (extended for multi-arm in Phase D). The truth — invisible to the
analysis — has heterogeneous arm-best regions across four customer
clusters (mobile-new, mobile-returning, desktop-new, desktop-returning),
with the best treatment differing by cluster.

Goal of the demo: walk a reader through a complete pytyche-managed
adaptive-enrichment loop. Show what the data going in looks like, what
the prose summary reads like at each round, what the next-round plan
looks like, what the operator does with it.

---

## Cell 1 — install + import

```
   # markdown
   # Killer demo: adaptive enrichment with pytyche

   Three rounds, three treatments, four latent customer clusters. We
   start cold (no priors), let pytyche discover the segmentation, and
   end with a recommendation a PM could act on.

   ## Install

   On Colab:

   !pip install 'pytyche[gpu]'
```

```python
   import pytyche as pt
   import numpy as np
   import pandas as pd
```

`[OPEN]` — does the demo show `pt.check_setup()` here as a smoke test?
Probably yes, one cell, calibrates the reader's expectations about
GPU presence.

```python
   pt.check_setup()
   # printed output:
   #   pytyche v0.2.0
   #   JAX devices: cuda:0 (NVIDIA T4)
   #   bartz: 0.x.x (multivariate primitives available)
   #   Calibration registry: none (use pt.Calibration.from_sweep)
```

---

## Cell 2 — generate the experiment (sim mode)

The demo uses pytyche's generator to produce visitor + outcome data so
the reader can see truth-comparison metrics at the end. Real-data mode
substitutes their platform's data for `bundle.observed` and drops
`bundle.truth`.

```python
   generator = pt.generators.scenarios.TEMPLATES["clustered_realistic"](
       n_treatments=3,
       treatment_names=["control", "low_promo", "free_ship"],
       seed=42,
   )

   schedule = pt.GeometricSchedule(initial=10_000, growth=2.0, n_rounds=3)

   experiment_args = dict(
       treatments=["control", "low_promo", "free_ship"],
       schedule=schedule,
       hypothesized_segments=["device_type", "is_returning"],
       epsilon=0.10,
       max_segment_depth=3,
       calibration=pt.Calibration.skip(),  # uncalibrated for demo simplicity
   )
```

`[OPEN]` — `pt.generators.scenarios.TEMPLATES["clustered_realistic"]`
needs K-arm extension (Phase D). The signature here assumes
`n_treatments=K` extends the existing template. Confirm in Phase D
generator extension thread.

---

## Cell 3 — Round 1: cold start

Round 1 has no posterior history. The default cell structure (per the
locked design) is Control + Explore at 50/50:

```python
   # No explicit cells= passed; pt.experiment constructs the default
   # round-1 structure: Control + Explore at 50/50.

   round_1 = generator.sample_round(schedule.next_round_size(0), rng_key=0)
   # round_1 is a CalibrationBundle: (observed: ObservedExperimentData,
   #                                  truth: CalibrationTruth)

   round_1.observed.variants[0].name     # "control"
   round_1.observed.variants[0].n_visitors  # 5000 (half of 10k)
   round_1.observed.variants[0].visitors.head()
   #    visitor_id  experiment_id  variant  converted  revenue ...
   #                                          cell_id  propensity ...
```

`[OPEN]` — generator's `sample_round` produces a `CalibrationBundle`
with the assignment already applied per the default cell structure. The
cell assignment uses the default Control/Explore split when no prior
plan is provided. Resolves: how does the generator know about cells?
Probably it accepts a `cells=` argument and the L1 loop passes the
current round's `NextRoundPlan.cells` (round 1 = default).

```python
   result_1 = pt.experiment(
       rounds=[round_1.observed],
       truth=[round_1.truth],      # sim mode; truth-comparison populated
       **experiment_args,
   )

   print(result_1.summary)
```

Expected prose for round 1 (illustrative — actual templates are TBD):

```
   Round 1 of 3. 10,000 visitors observed across uniform allocation
   to control and explore. Posterior is wide across all segments
   (90% credible intervals span ±5%+ around zero). Early signal
   in mobile-returning visitors suggests free_ship may outperform
   control (P(arm best) = 0.62) but evidence is preliminary.

   Recommendation for round 2: introduce an Optimized cell weighted
   30%, with policy tree routing mobile-returning to free_ship. Hold
   Control at 30% and Explore at 40% to retain HTE-discovery power.
```

```python
   result_1.next_round_plan
   # NextRoundPlan(
   #   n_visitors=20_000,
   #   cells=[
   #     Cell(id='control', policy=BaselinePolicy(),    weight=0.3),
   #     Cell(id='explore', policy=UniformPolicy([...]), weight=0.4),
   #     Cell(id='optV1',   policy=TreePolicy(tree, alloc), weight=0.3),
   #   ],
   #   treatments=['control', 'low_promo', 'free_ship'],
   #   dropped_treatments=[],
   #   graduation_candidates=[],
   #   prose_summary='...',
   # )

   result_1.has_credible_segments()      # False — too early
   result_1.has_dropped_treatments()     # False
   result_1.has_graduation_candidate()   # False
```

Visualizations for round 1:
- Per-arm posterior density (3 arms, joint)
- Allocation flow: pie/sankey showing 50/50 Control/Explore
- Per-cluster (truth-known) per-arm observed RPV — bar chart

`[OPEN]` — does pytyche ship these as `result.plot_*` methods, or are
they in a `pytyche.viz` module the demo imports separately? Maintainer
flagged matplotlib + arviz; specific helper API surface TBD.

---

## Cell 4 — Round 2: narrow toward responders

```python
   round_2 = generator.sample_round(
       schedule.next_round_size(1),
       rng_key=1,
       cells=result_1.next_round_plan.cells,  # use round 1's recommendation
   )

   result_2 = pt.experiment(
       rounds=[round_1.observed, round_2.observed],
       truth=[round_1.truth, round_2.truth],
       **experiment_args,
   )

   print(result_2.summary)
```

Expected round-2 prose:

```
   Round 2 of 3. 30,000 visitors cumulative. Mobile-returning
   responds strongly to free_ship (P(best | segment) = 0.91, 90%
   credible lift over control: +$0.12 RPV [0.05, 0.21]).
   Desktop-new is plausibly best on control (P(best | segment) = 0.78
   but with wide CI; low_promo not credibly distinguishable from
   control yet).

   Cross-cell: the Optimized cell's overall RPV exceeds Explore's by
   $0.04/visitor (90% credible [$0.01, $0.08]), consistent with
   targeted free_ship paying off on the mobile-returning segment.

   Recommendation for round 3: narrow Optimized to 50% weight,
   replace the round-1 policy tree with the round-2 refined one
   (now splits on is_returning before device_type). Hold Explore
   at 30% to keep HTE-discovery power; drop Control to 20%. No
   treatments dropped — low_promo is still uncertain enough to
   keep in rotation.
```

```python
   result_2.has_credible_segments()      # True
   result_2.has_dropped_treatments()     # False
   result_2.has_graduation_candidate()   # False — not yet
```

**Clarified 2026-06-05:** `result.hte` is **singular** — one
HTERecommendation per round, derived from the joint posterior over the
full cumulative history. The HTE surface is a property of the data +
model, not of cells. Cells are assignment-time routing buckets; the
model doesn't know about them.

Multi-Optimized cells (when present) are **operator-defined head-to-head
policy choices** — possibly entirely different trees, possibly different
treatment subsets, for operational reasons (org constraints, stakeholder
buy-in, vendor SLAs, channel-specific creative). The recommendation
engine emits ONE tree per round in v0.2; the operator may split or
replace it with hand-edited variants when designing the next round.
Per-cell observed performance surfaces in `result.cells` (per-cell
RPV/CI), NOT in `result.hte`.

So `result_2.hte` is one HTERecommendation; per-cell observed
performance is `result_2.cells` (a list of CellObservation).

Visualizations for round 2:
- Segment × arm heatmap with credible intervals
- Per-cell observed RPV with CIs
- Cumulative posterior credible-interval narrowing over rounds

---

## Cell 5 — Round 3: mature segmentation

```python
   round_3 = generator.sample_round(
       schedule.next_round_size(2),
       rng_key=2,
       cells=result_2.next_round_plan.cells,
   )

   result_3 = pt.experiment(
       rounds=[round_1.observed, round_2.observed, round_3.observed],
       truth=[round_1.truth, round_2.truth, round_3.truth],
       **experiment_args,
   )

   print(result_3.summary)
```

Expected round-3 prose:

```
   Round 3 of 3. 70,000 visitors cumulative. Segmentation is mature:
   four credibly-distinguished segments across device_type ×
   is_returning, each with a confidently-identified best arm.

   - mobile-returning: free_ship dominates (P(best) = 0.97,
     +$0.14 RPV vs control [0.09, 0.20])
   - desktop-returning: low_promo modestly favored (P(best) = 0.74)
   - mobile-new: control (P(best) = 0.81; no treatment beats control)
   - desktop-new: control (P(best) = 0.69; no treatment beats control)

   Graduation candidate: free_ship for mobile-returning has met the
   default expected-loss rule (E[regret if ship] = $0.002/visitor,
   sustained over 2 rounds, below default threshold of $0.005).
   Operator may consider promoting this targeting to broader rollout.

   Cross-cell: Optimized's overall RPV exceeds Control's by
   $0.06/visitor (90% credible [$0.03, $0.10]).
```

```python
   result_3.has_credible_segments()      # True
   result_3.has_graduation_candidate()   # True
   result_3.graduation_candidates
   # ['free_ship@mobile-returning']

   result_3.has_dropped_treatments()     # False
   # (low_promo modestly retained on desktop-returning; not dropped)
```

Visualizations for round 3:
- Final segmentation × arm heatmap with credible intervals
- Allocation flow sankey across all three rounds
- Lift-vs-control trajectory per segment over rounds
- Truth-comparison: discovered segments vs latent clusters (sim only)
- CATE RMSE / policy-accuracy / oracle-gap one-line summary at bottom

---

## Cell 6 — what to do with the result

```python
   # Hand off to the operator's experimentation platform.
   plan = result_3.next_round_plan

   # Serialize for platform consumption — JSON-able by design.
   plan_json = plan.to_json()

   # Or the operator decides to graduate free_ship@mobile-returning.
   # That's an operator decision; pytyche surfaces the signal:
   for candidate in result_3.graduation_candidates:
       print(f"Candidate: {candidate}")
       print(f"  Expected loss if shipped: ${candidate.expected_loss:.3f}/visitor")
       print(f"  Sustained over: {candidate.sustained_rounds} rounds")
       print(f"  90% CI of lift: [{candidate.ci_lo:.3f}, {candidate.ci_hi:.3f}]")
```

`[OPEN]` — `plan.to_json()` is the platform handoff. The platform
adapter shape (stoa-stack or otherwise) is explicitly out of scope per
the synthesis doc. The JSON shape needs to be defined though; that's a
spec-level decision.

`[OPEN]` — `graduation_candidates` shape: list of strings, or list of
`GraduationCandidate(arm, segment, expected_loss, ...)` dataclasses?
The richer shape is more useful but introduces another type. Lean toward
the dataclass — the prose summary needs to reach into the fields anyway.

---

## Cell 7 — sim-mode: truth comparison

```python
   # We had truth available, so result_3 carries truth-comparison fields:
   print(f"CATE RMSE: {result_3.truth_comparison.cate_rmse:.4f}")
   print(f"Policy accuracy: {result_3.truth_comparison.policy_accuracy:.2%}")
   print(f"Oracle gap: ${result_3.truth_comparison.oracle_gap:.4f}/visitor")
   # Output (illustrative):
   #   CATE RMSE: 0.0421
   #   Policy accuracy: 87%
   #   Oracle gap: $0.013/visitor
```

In real-data mode (no `truth=` argument), `result.truth_comparison` is
`None`. The prose summary doesn't reference these fields when truth is
absent.

`[OPEN]` — confirm the `truth_comparison` field surface (RMSE / policy
accuracy / oracle gap). RoundMetrics in sequential.py has more
fields (cate_rank_corr, gate_rmse, tpr, fpr, precision, f1) — the L1
result should surface the load-bearing few, not all.

---

## Cell 8 — round-by-round history

```python
   # The full per-round snapshots are attached to the final result.
   for snap in result_3.history:
       print(f"Round {snap.round_idx}: {snap.summary_one_line}")
   # Round 0: 10k visitors, no credible segments yet
   # Round 1: 30k cumulative, 1 credible segment (mobile-returning),
   #          0 graduation candidates
   # Round 2: 70k cumulative, 4 credible segments, 1 graduation candidate
```

`[OPEN]` — `RoundSnapshot` shape: lighter than `ExperimentResult`,
carries summary_one_line + per-segment summary + per-cell observation
summary. Avoids recursive history.

---

## Open API questions surfaced by drafting this outline

Captured as the design-driving consequences of writing the demo. Each
of these is something the L1 spec needs to commit to before the demo
can be runnable:

1. **Generator's `sample_round(..., cells=...)` API.** The generator
   accepts a per-round cell structure, applies the cell-level
   assignment, and produces the observed data + truth bundle. The L1
   loop and the demo both pass `cells=result_prev.next_round_plan.cells`.
   Confirms generator extension surface for Phase D.

2. **Multi-cell HTE shape on result.** RESOLVED 2026-06-05: HTE is
   singular and population-wide (one HTERecommendation per round). Per-
   cell observed performance is `result.cells: list[CellObservation]`,
   not a per-cell HTE. Multi-Optimized cells are operator-defined
   head-to-head policy choices; pytyche emits ONE recommended tree per
   round in v0.2. The "operator mines findings to construct policy
   trees against operational constraints" workflow is a real downstream
   capability the L1 surface should not block.

3. **`pt.check_setup()` output format.** What does it print, what does
   it return? Phase B spec needs a concrete answer; the demo's cell 1
   shows it.

4. **`pt.Calibration.skip()` signature.** Returns a sentinel that
   triggers the uncalibrated-with-warning path. Phase E spec.

5. **`GraduationCandidate` field set.** Demo references `.expected_loss`,
   `.sustained_rounds`, `.ci_lo`, `.ci_hi`. Phase E spec.

6. **`result.truth_comparison` field set.** Sim-only; demo references
   `cate_rmse`, `policy_accuracy`, `oracle_gap`. Pare from RoundMetrics.

7. **`RoundSnapshot` field set.** Lighter than full result; carries
   `summary_one_line`, per-segment summary, per-cell observation
   summary. Phase E spec.

8. **`NextRoundPlan.to_json()`.** Platform-handoff serialization. The
   JSON schema needs to be specced even though stoa-stack adapter is
   out of scope.

9. **`result.plot_*` vs `pytyche.viz.*`.** Visualization API surface.
   matplotlib + arviz are the libraries; the method-on-result vs
   module-function question is still open.

10. **Prose summary mechanism.** The illustrative prose in cells 3–5
    is template-shaped. Whether the implementation is pure templates
    or has an LLM hatch is still open.

11. **`treatments=` and L1 K-detection.** The L1 surface declares the
    full treatment universe; the joint multivariate hurdle BCF
    auto-detects K from Z with strict assertion. Confirmed in Phase D
    K-representation decision.

12. **Initial round 1 cell structure.** When no `initial_cells=` is
    passed and there's no prior history, the L1 default constructs
    Control + Explore at 50/50. Spec needs the default-construction
    rule.

---

## Session-2 addendum (2026-06-05)

Walking through the outline cell-by-cell surfaced two design dimensions
that warrant capture beyond the cell-specific clarifications:

### HTE is singular, multi-Optimized cells are operator-defined head-to-head

The "multi-cell HTE shape" question from session 1 was confused. HTE
discovery is a property of the joint posterior + the policy-tree
recommendation engine, both of which are population-wide. Cells are
assignment-time routing buckets and don't change what the model
discovers.

Multi-Optimized cells, when present, are **operator-defined**: the
operator may ship 2-3 entirely different policy approaches (different
trees, possibly different treatment subsets) as head-to-head cells
for operational reasons (org constraints, stakeholder buy-in, vendor
SLAs, channel-specific creative). Per-cell observed performance flows
into the next round's recommendation, but the HTE discovery itself
is shared.

Pytyche's recommendation engine in v0.2 emits ONE recommended tree per
round (first pass). The realistic downstream workflow involves
operators MINING the HTE findings to construct policy trees that match
their operational constraints — pytyche's recommendation is a starting
point, not the final answer. The L1 surface should NOT block this
mining workflow; the result object needs to expose enough HTE detail
that operators can build their own policies from it.

### Power simulation / detectability is a new design dimension

Surfaced 2026-06-05 by maintainer: alongside the experiment-loop
canonical path, there's a real adjacent surface for:

- "Detect a segment of size X with lift Y at 80% power"
- "Rule out effects of at least X over N visitors"
- "What sample size do I need to discover this effect"

This is a meaningful additional dimension the L1 API has to coexist
with. Likely candidates for how it surfaces:

- Sibling top-level function (`pt.power_simulation(...)`) that wraps
  `pt.experiment(...)` over replicates
- Method on the experiment configuration (`pt.experiment(...).power(...)`)
- Separate `pt.design.*` module for planning surfaces

Both pytyche's predecessor codebases (tyche-old, stoa-stack) reportedly
have docs / patterns on this. Three background subagent audits launched
2026-06-05:
1. Industry library API patterns (Statsig, Optimizely, EconML, GRF, etc.)
2. Power-simulation API conventions (statsmodels, Bayesian power, HTE
   detectability)
3. tyche-old + stoa codebase audit (local repos)

Decisions to surface once audits land:
- Power-simulation API shape (function vs method vs module)
- Whether the L1 result needs first-class fields for "what we ruled out"
  (negative-results-matter framing surfaced in concept docs)
- Whether HTE detail on `result.hte` is rich enough for operator-mining
  workflows
- Whether multi-Optimized cells in `next_round_plan` can be
  recommendation-engine-suggested (variants of the recommended tree) or
  stay strictly operator-defined

### Workflow takeaway

The L1 surface has to cleanly support THREE adjacent use cases, not just
the canonical experiment loop:

```
   1. Run the loop          pt.experiment(rounds=[...], ...)
   2. Mine HTE findings     result.hte.policy_tree, .segment_decisions,
                             result.posterior, ...
                             User constructs policy trees against
                             operational constraints
   3. Design experiments    pt.power_simulation(...) (shape TBD)
                             "what could this experiment detect?"
                             "what sample size do I need?"
```

The L1 API's job is to make (1) ergonomic and (2)+(3) accessible.

---

## What this outline teaches us about the spec ordering

Doc-first workflow means the L1 spec (Phase E) lands these decisions
in this order:

```
   1. Types — ObservedExperimentData (existing), Cell, Policy, Schedule,
              GraduationRule, ExpectedLossRule, Calibration,
              ExperimentResult, NextRoundPlan, HTERecommendation,
              SegmentDecision, GraduationCandidate, RoundSnapshot,
              TruthComparison (sim-only)

   2. L1 surface — pt.experiment(...) signature + ExperimentResult
                   shape + capability methods

   3. Prose template surface — the round-by-round narrative shapes
                                 in cells 3–5 are the test fixtures

   4. Result.plot_* helpers — minimal matplotlib helpers for the
                                visualizations cells 3–5 need

   5. Generator extension — sample_round(cells=...) + clustered_realistic
                              K-arm extension; this is Phase D

   6. Platform handoff — NextRoundPlan.to_json() schema
```

The killer demo's eight cells are the spec scenarios. "Cell 3 produces
this prose, this NextRoundPlan, these capability-method results" is the
acceptance criterion. Tests are derived from "make the demo work."
