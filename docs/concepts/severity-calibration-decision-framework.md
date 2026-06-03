---
title: "Severity Calibration: Statistical Decision Framework"
review-state: drafting
last-human-review: 2026-06-03
depends-on:
  - src/pytyche/calibrate
  - src/pytyche/bcf/hurdle
owner: unowned
quadrant: concept
---

# Severity Calibration: Statistical Decision Framework

*Context: see [intended-use](intended-use.md) for the design-target framing every concept doc inherits.*

Date: 2026-04-09

## Purpose

Provide a decision-grade framework for choosing the next architecture and
calibration strategy for hurdle BCF under low conversion rates.

This document is intentionally about statistical and philosophical approach
first, not implementation details.

## Context in One Paragraph

Current evidence suggests severity-channel posterior miscalibration is severe
under realistic DGPs with heterogeneous prognostic structure and low
conversion. The key question is not "which local hyperparameter tweak helps,"
but "which model class yields reliable posterior uncertainty for the estimand
we actually use in sequential targeting."

## Core Reframe

1. Decision estimand first, component diagnostics second.
2. Channel alignment is latent and unknown ex ante.
3. Conversion rate defines data regime; architecture should adapt by regime.
4. "Shared structure" is not free: if forced too hard, sparse channels are
   statistically overruled by dense channels.

## What Must Be Calibrated

Operationally, the system uses segment-level posterior summaries for Thompson
sampling and stopping, not individual leaf-level severity posteriors.

Primary target quantity:

- For segment `s`, `GATE_s = E[RPV(1)-RPV(0) | X in s]`
- Decision probability: `P(GATE_s > 0 | D)`

Therefore, the primary calibration objective is:

- Segment-level composed RPV posterior reliability
- Reliability of `P(GATE_s > 0)` as a decision probability

Channel-level coverage remains important diagnostically, but it is not the
final utility function.

## Definitions: Prognostic Strength vs Treatment Strength

### Prognostic strength

Magnitude/complexity of baseline outcome heterogeneity as a function of `X`,
independent of treatment effect.

In hurdle terms:

- Conversion prognostic surface: variation in `p0(x)` (or latent/logit scale)
- Severity prognostic surface: variation in `m0(x)` (or log scale)

High prognostic strength means there is substantial structure in control-arm
expectations that the model must explain.

### Treatment strength

Magnitude/complexity of heterogeneity in treatment deltas:

- Conversion delta surface (`p1(x)-p0(x)` on chosen scale)
- Severity delta surface (`m1(x)-m0(x)` or log ratio scale)

### Useful normalized ratio

For each channel, define:

- `R_prog = SD_x(prognostic signal) / SD_x(treatment signal)`

This ratio is often more informative than either term alone for stress testing.

## Channel Alignment Is Unknown (and Should Stay Unknown in Design)

Alignment means correlation/structural overlap between conversion and severity
treatment-effect surfaces (mirror, opposing, orthogonal, partial overlap).

Key principle:

- Do not assume alignment is known.
- Treat alignment as a latent property varying by experiment class.
- Encode prior beliefs as soft priors or mixture weights, not hard model
  assumptions.

## Proposed DGP Stress Matrix

Evaluate architectures on a matrix that spans realistic regimes:

1. Conversion rate: `2%, 5%, 10%, 20%, 30%`
2. Channel alignment family: mirror, opposing, orthogonal, partial-overlap
3. Prognostic strength tier: low/medium/high (via `prognostic_scale` or
   realized `R_prog`)
4. Treatment heterogeneity tier: low/medium/high
5. Severity noise/tail tier: low/medium/high
6. Nuisance dimensionality tier: low/medium/high

Design note:

- Alignment should be sampled, not fixed, in the benchmark mix. Report both
  marginal performance and worst-case slices.

## Candidate Model Families (Statistical View)

### A. Fully shared trees (current joint partition approach)

Strength:
- Can borrow structure when channels align and both channels have enough data.

Risk:
- At low conversion, shared partitions are selected mostly by the dense binary
  channel; sparse severity can be underfit and overconfident.

### B. Independent channel learners with posterior composition

Strength:
- Data budget per channel is respected.
- Eliminates forced partition sharing when support differs by 10-50x.

Risk:
- Loses direct cross-channel borrowing unless added by separate prior layer.

### C. Partially shared architecture (recommended research direction)

Examples:
- Separate trees with shared variable-selection prior
- Shared latent factor across channel-specific forests
- Hierarchical prior coupling channel effects without identical partitions

Strength:
- Middle ground: borrow where justified, decouple where needed.

Risk:
- More design complexity and more failure modes if under-identified.

### D. Structural bias correction class (smooth leaves / semiparametric debias)

Strength:
- Targets functional-class bias directly.

Risk:
- Potentially large complexity and uncertain behavior in hurdle composition.

## Decision Metrics and Acceptance Gates

### Primary (must pass)

1. Segment-level composed RPV 90% coverage near nominal over target regimes.
2. Calibration of `P(GATE_s > 0)` (reliability curve + Brier/ECE style score).
3. Thompson policy regret relative to oracle policy benchmark.

### Secondary (diagnostic)

1. Channel-level coverage (p0, p1, sev0, sev1)
2. CATE ranking metrics
3. Decomposition fidelity (conversion vs severity contribution attribution)

### Suggested pass/fail envelope (tunable)

For deployment-eligible candidates on target regimes:

1. Segment 90% coverage in `[0.86, 0.94]`
2. `P(GATE_s > 0)` reliability slope/intercept close to identity
3. Regret within agreed operational budget window

## Recommended Program (No Pathways Ruled Out)

### Phase 1: Decision-level benchmark first

Run the DGP matrix and rank model families by primary decision metrics.
Do not choose based on channel-level diagnostics alone.

### Phase 2: Establish a robust baseline

Use the best-performing baseline that reliably calibrates segment-level
decision posteriors across the conversion-rate range.

### Phase 3: Invest in partial sharing and/or structural debias

Advance beyond baseline only if improvements are robust in both:

1. Decision calibration
2. Policy value/regret

### Phase 4: Regime-aware production policy

Adopt architecture/calibration policy conditioned on inferred regime
(especially conversion-rate band and effective signal ratio), rather than a
single hardcoded model for all experiments.

## Design Questions to Resolve Next

1. What is the explicit tolerance band for segment-level coverage and regret?
2. Should production default to one architecture or a regime-switching policy?
3. Which prior beliefs about channel alignment should be encoded, and how
   strongly?
4. What benchmark weighting should be used across conversion-rate regimes
   (uniform vs traffic-weighted vs risk-weighted)?

## Bottom Line

The key design choice is not "shared vs independent" in isolation. It is:

"Which model class delivers reliable segment-level decision posteriors under
unknown alignment and low-conversion data imbalance?"

The evaluation protocol above makes that choice explicit and falsifiable.

