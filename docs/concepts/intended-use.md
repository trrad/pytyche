---
title: Intended Use
review-state: drafting
last-human-review: 2026-06-03
depends-on:
  - src/pytyche/target/sequential.py
  - src/pytyche/bcf/hurdle/compose.py
  - src/pytyche/calibrate
  - src/pytyche/contracts.py
owner: tradcliffe
quadrant: concept
---

# Intended Use

This page is the design-target anchor for every other doc in the site.
If you only read one concept doc, read this one. Every other concept
doc inherits the framing here — they will say "see intended-use" rather
than re-deriving it.

## Primary design target — adaptive-enrichment RCT

Pytyche is built first for **adaptive-enrichment randomized controlled
trials in the BATTLE / I-SPY 2 family**. That is: a multi-round
experiment in which

1. each round randomizes a population (or a sequentially narrowed
   sub-population) between control and treatment,
2. after each round, a Bayesian model fits the joint hurdle outcome
   conditional on covariates and infers a *segment-level* group
   average treatment effect (GATE),
3. the next round's allocation evolves to direct more sample toward
   segments where the posterior credibly favours treatment, while
   retaining controls in every segment so transportability and
   re-estimation stay well-defined,
4. the loop repeats until a stopping rule fires (segments either
   credibly graduated as responders or credibly dropped as
   non-responders).

This is the BATTLE design pattern, generalized for an outcome family
where most rows are zero (a purchase, a click, an enrollment) and the
non-zero rows have heavy-tailed magnitude. The hurdle decomposition
into *whether* and *how-much* channels is what makes BCF work in this
setting — neither channel alone tells the story.

## The four design characteristics

Every architectural decision in pytyche flows from these four. When
you see something in the code that looks weird, the explanation is
almost always one of them.

### 1. Control retention across rounds

Adaptive enrichment does **not** mean "drop the control arm in
segments the model thinks are responders." Pytyche preserves controls
in every segment that remains in the study, every round, because
without them the re-estimation step in the next round has nothing to
identify the treatment effect against. The downstream consequence: a
naive allocator that pushes everyone to treatment in a high-CATE
segment is wrong; pytyche's allocator works with a controls-retained
constraint.

### 2. Segment-level GATE focus (not individual CATE)

The deliverable is a posterior over the *segment* GATE, not a per-row
CATE point estimate. Reasons:

- Individual CATEs are not identified from observational data without
  strong assumptions; in a randomized setting they're identified but
  noisy at the individual level. Segment GATEs aggregate enough
  variance that the posterior is informative.
- Decisions are made at segment granularity. A treatment arm is
  funded or not, expanded or not, graduated or not. The decision unit
  matches the inferential unit.
- Calibration is testable at the segment level (we can observe
  realized per-segment outcomes in the next round). Individual-level
  calibration is not directly testable in finite samples.

This is the single biggest divergence from the marketing-science /
single-shot HTE literature, which usually reports per-row CATEs.
Pytyche reports segment GATEs and stays honest about per-row
uncertainty.

### 3. BCF refit per round

Each round, the joint hurdle BCF is refit on *all* data accumulated
to that point, not warm-started from the previous round's posterior.
Why: the posterior shape changes as the segmentation narrows, and
warm-starting against a stale posterior biases the new fit toward the
previous round's allocation. Refitting from scratch costs more compute
(hence the GPU emphasis) but the resulting calibration is honest
across rounds.

### 4. Evolving allocation across rounds

Allocation is **not** Thompson-greedy. It is Thompson-allocated
*subject to* a controls-retention constraint and a minimum-power
constraint per segment. The next round's allocation maximizes expected
information gain about the segment-level decision (graduate / drop /
continue) rather than expected reward. Reward-maximizing allocation
exists in the literature; pytyche does not implement it as the primary
path because the adaptive-enrichment use case is about *learning the
right policy*, not *maximizing realized lift within the trial*.

## Implications for downstream design

The four characteristics above produce three downstream consequences
that every concept doc in this site assumes:

- **Calibration target = operational decision quality.** Pytyche's
  calibration architecture (see
  [bcf-calibration-at-scale](bcf-calibration-at-scale.md)) does not
  optimize for RMSE on a held-out test set; it optimizes for the
  reliability of the *segment-level credible-interval-coverage rate*
  that drives the next round's allocation decision. A model that's
  uncalibrated but accurate on average can still drive a bad trial;
  pytyche calibration treats coverage at the segment level as the
  thing that needs to be honest.

- **Segment-level not individual CATE.** All public-API surface for
  posterior summaries returns segment-level GATEs. There are
  internal hooks for per-row posterior draws (extenders can reach
  for them) but the supported public path is segment-level.

- **Transportability via retained controls.** Because controls are
  retained in every segment every round, the next round's posterior
  is identified from the current round's data without
  cross-design-stage transportability arguments. The library does
  not implement transportability adjustments for the
  outside-the-trial population; that's a deliberately separate
  problem.

## Supported but not the primary design target

Pytyche's core primitives (the joint hurdle BCF, the calibration
machinery, the generators) are usable in several adjacent settings.
Treat these as **supported but not the primary design target** — the
defaults, the public-API shape, and the testing tier are all tuned
for adaptive-enrichment RCTs first.

- **Observational analysis.** You can fit `fit_joint_hurdle_bcf`
  on observational data with a treatment indicator. The output is
  interpretable as a CATE conditional on the observed covariates,
  *given* the usual ignorability assumptions. Pytyche does not
  enforce or help diagnose those assumptions; treat the result with
  the same scepticism you'd treat any observational CATE estimate.

- **Single-shot RCT.** You can use pytyche to fit a single round of
  treatment / control and report segment GATEs. The calibration
  machinery still works; the sequential-targeting machinery does
  not apply. This is a perfectly sound use of the library — just
  not the use case the API is shaped around.

- **Individual-CATE delivery.** Internal hooks expose per-row posterior
  draws if you need them (e.g., for individualized treatment-policy
  evaluation). They are not the public path because at the
  individual level the posterior is wide and the library cannot
  honestly calibrate per-row credible intervals to the same
  standard.

## Why the anchor exists

Without this page, every concept doc would re-derive the design
target from scratch and the framings would drift. With this page,
every concept doc opens with `Context: see
[intended-use](intended-use.md)` and stays focused on its own
content. The cross-reference is enforced in CI (see
[the docs README](../index.md)); the test
`test_concept_cross_refs.py` fails if a concept doc forgets it.
