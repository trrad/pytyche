---
title: Overview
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

# Overview

Pytyche runs **smarter, calibrated multi-round A/B tests**. Vanilla
tools give you one number — *"treatment lifts revenue 5%."* Pytyche
tells you *which customer segments* drive the lift and which don't
respond, discovers those segments from your data (no pre-declared
cohorts), and over a series of rounds proposes redirecting more
traffic toward responders while keeping controls everywhere so
measurement stays honest.

Built for online experimentation at typical web scale — **50k to 2M
visitors per round**. Designed around hurdle-distributed outcomes:
revenue, conversion-then-spend, anywhere most users don't convert and
the ones who do have heavy-tailed magnitude. Posteriors are
recalibrated against simulation-based ground truth, so "we're 90%
confident" is actually a 90% claim.

## The loop

Each round, the loop takes **observed round data — plus optional
ground truth when it's available** (from a simulated source: built-in
templates, your own DGP, anything that returns both halves). Same
loop in both cases. The ground-truth half only kicks in when you ask
for truth-comparison diagnostics (CATE RMSE vs truth, oracle policy
quality, SBC sweeps for calibrating the posteriors).

The mechanics, round by round:

1. **Fit joint hurdle BCF** on *all* accumulated data so far. Two
   coupled forests share tree topology — a probit-conversion channel
   and a log-severity channel — fit jointly so the structural prior
   carries information across channels. This stabilizes per-segment
   CATE estimates at low conversion rates, the regime online
   experiments live in.
2. **Discover responder segments** by fitting a shallow policy tree
   on the round's CATE estimates. Segments are *leaves of a depth-3
   decision tree* — discovered from data, not pre-specified. The
   policy tree doubles as a stakeholder-facing interpretability
   surface: an auditable handle on the model's segment-level
   decisions.
3. **Recalibrate** the posterior credible intervals and the per-segment
   `P(τ>0)` using the change's SBC calibration tables. This is the
   load-bearing honesty step — without it, BART's regularization prior
   produces credible intervals that are systematically too narrow at
   scale.
4. **Allocate next round** by Thompson sampling per segment from the
   recalibrated posterior, clipped to `[ε/2, 1-ε/2]` so no segment
   goes pure-treat or pure-control. That clip is the controls-retention
   mechanism: you keep measuring honestly in every segment, even the
   ones the model strongly prefers.

Across rounds the system narrows allocation toward responder segments
while never sacrificing the measurement infrastructure that lets you
detect when you were wrong. That trade — exploit *and* keep
re-checking — is the whole reason the loop exists.

## What you get that vanilla A/B testing doesn't

- **Per-segment treatment-effect estimates**, not just an overall
  lift number — and the segments are *discovered*, not declared.
- **Calibrated uncertainty**. Vanilla credible intervals out of BART
  at production scale are systematically overconfident; pytyche's
  SBC machinery recalibrates them so the claimed coverage is real.
- **A next-round allocation rule** that exploits what you've learned
  without breaking what you'll need to learn next.
- **Power simulation** built on the same DGP machinery that drives
  calibration, so the power story and the calibration story are
  consistent by construction.

## Who this is for

A growth PM, data scientist, or experimentation engineer who can use
Python and pandas but doesn't want to think about MCMC. Treatments
are typically simple in round 1 and get more complex as you learn
what's worth testing further. The expected workflow is: ship a
round, hand the observed data to pytyche, read the segment-GATE
summary, decide whether to graduate / drop / continue each segment,
ship the next round.

## What it isn't

Not a bandit framework — bandits update per-visitor; pytyche updates
per-round, matching how real online experiments are actually run.
Not a clinical-trial library — the structural pattern of "narrow
toward responders while retaining controls" is borrowed from the
adaptive-enrichment design lineage (BATTLE, I-SPY 2 in oncology),
but the audience, scale, outcome family, and operational constraints
are different. Not a frequentist tool — every output is a posterior,
and "we're 90% confident" means what it says.
