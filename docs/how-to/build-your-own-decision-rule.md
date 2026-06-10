---
title: Build your own decision rule
review-state: drafting
last-human-review: 2026-06-10
depends-on:
  - src/pytyche/compare/variants.py
owner: tradcliffe
quadrant: how-to
---

# Build your own decision rule

:::{admonition} Reserved slot — content lands with the L1 sequential surface
:class: note

This how-to is a placeholder. The full recipe — implementing a custom
`GraduationRule` to replace the default `ExpectedLossRule` in sequential
experiments — will be written in the follow-up change that ships the L1
sequential API surface.
:::

This guide will cover how to implement the `GraduationRule` protocol so you
can substitute your own stopping criterion into pytyche's sequential
experiment loop. Custom rules let you encode bespoke business constraints
(budget guardrails, time-to-decision caps, asymmetric loss functions) that
the built-in `ExpectedLossRule` does not express.

## What exists today

The current decision surface lives in
`pytyche.compare.variants.monitoring_recommendation`, which applies a
five-threshold SHIP / STOP / CONTINUE decision against the posterior
computed by `fit_hurdle_bcf`. That function is the exit point a custom
`GraduationRule` will plug into once the protocol is stabilised.

For the decision-theoretic foundations — what each input means and when to
trust it — see the [decision-theoretic inputs](../concepts/decision-theoretic-inputs.md)
concept doc.
