---
title: "Decision-theoretic inputs"
review-state: drafting
last-human-review: 2026-06-06
depends-on:
  - src/pytyche/contracts.py
  - src/pytyche/target/sequential.py
owner: unowned
quadrant: concept
---

# Decision-theoretic inputs

> :::{warning}
> **Stub pending implementation.** This page enumerates the
> decision-theoretic inputs the v0.2 spec adds to the public surface
> and the existing inputs they sit alongside. The full concept
> treatment — formulas, when to trust each input, custom-rule
> composition examples — lands as a follow-up change once the
> implementation ships and the actual computation and behavior are
> pinned. Until then this page is descriptive, not prescriptive.
> :::

Pytyche's stance: **the library surfaces decision-theoretic inputs;
the operator (or the operator's policy) makes the decision.** Most
experimentation platforms ship a verdict (ship / don't ship) without
exposing how the model arrived at it. Pytyche exposes the inputs and
lets the operator wire them into whatever rule fits their business.

## The inputs

The v0.2 public surface carries four decision-theoretic quantities
across two types:

**On `MonitoringRecommendation`** (extended from the v0.1 shape in
`pytyche-l2-power-user-api/specs/bcf-public-api/spec.md` —
"MonitoringRecommendation field set extends with
expected_value_of_one_more_round"):

- `expected_loss_baseline: float` — per-visitor regret of choosing
  the baseline arm when the comparison would have been better.
  Integral over the posterior on `τ = E[Y | comparison] − E[Y | baseline]`
  of `max(τ, 0)`. Outcome units (dollars per visitor for revenue
  outcomes).
- `expected_loss_comparison: float` — per-visitor regret of choosing
  the comparison arm when the baseline would have been better.
  `E[max(-τ, 0)]` over the posterior. Same units as the baseline
  variant.
- `expected_value_of_one_more_round: float` — **[PENDING v0.2
  implementation]** information-theoretic value of running one more
  round at the same per-round n. Same units as the expected losses
  (loss-reduction per visitor). The concrete approximation the
  implementer chooses (Monte Carlo over posterior-predictive next
  rounds, closed-form normal-posterior approximation, or other) will
  be documented here when it lands.

**On `DiscoveredSegment`** (per
`pytyche-l2-power-user-api/specs/l2-result-types/spec.md` —
"DiscoveredSegment field shape is pinned"):

- `arm_best_probabilities: dict[str, float]` — **[PENDING v0.2
  implementation]** per-treatment posterior probability that this
  arm is best in this segment. Keys are treatment names; values sum
  to 1.0. Per-segment companion to the global expected-loss
  contrast.

## The default graduation rule

Pytyche ships `ExpectedLossRule` as the default graduation rule (per
`sequential-experiment-api/specs/experiment-recommendation/spec.md`
— "GraduationRule protocol with default ExpectedLossRule"). The rule
fires for a (treatment, segment) pair when ALL of:

- `expected_loss_comparison < expected_loss_max` (operator-set
  tolerance, outcome units)
- `probability_positive > p_positive_threshold` (operator-set
  per-round threshold)
- `probability_better > p_better_threshold` (operator-set per-round
  threshold)

AND the per-round condition has held across `sustained_rounds`
consecutive rounds in the experiment's history.

`expected_value_of_one_more_round` and `arm_best_probabilities`
are NOT inputs to the v0.2 default rule. They land on the surface as
fields for operator-defined rules that want to consume them.
Operators pass a custom `GraduationRule` implementation to
`pt.sequential_experiment(graduation_rule=...)` to act on the
extended inputs.

## What this doc will cover when implementation lands

- The actual EVOR computation (formula, approximation, when it's
  reliable)
- `arm_best_probabilities` semantics across K and across the
  Thompson allocator's sampling
- Worked examples of custom `GraduationRule` implementations that
  consume the extended inputs (cost-aware stopping, per-segment
  ship-with-caveat, drop-treatment policies)
- Calibration of `ε_loss` thresholds against domain context
- The cross-references to `pytyche.diagnostics` for sample-count
  and convergence sanity checks before trusting any of these inputs

## Cross-references

- [Sequential targeting](sequential-targeting.md) — why Thompson
  allocation + per-round refits is the substrate.
- [Severity-calibration decision framework](severity-calibration-decision-framework.md)
  — adjacent concept.
- [Statistical honesty](statistical-honesty.md) — why surfacing
  decision-theoretic inputs is the honest alternative to shipping a
  verdict.
- API reference (post-implementation):
  `pytyche.contracts.MonitoringRecommendation`,
  `pytyche.contracts.DiscoveredSegment`,
  `pytyche.target.sequential.ExpectedLossRule`.
