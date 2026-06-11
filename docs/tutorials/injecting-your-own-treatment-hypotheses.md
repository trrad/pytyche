---
title: Injecting your own treatment hypotheses
review-state: drafting
last-human-review: 2026-06-11
depends-on:
  - src/pytyche/experiment/cells.py
owner: tradcliffe
quadrant: tutorial
---

# Injecting your own treatment hypotheses

:::{admonition} Reserved slot — content lands once the sequential experiment loop ships
:class: note

This tutorial is a placeholder. The full walkthrough will be written
once the sequential experiment loop is complete.
:::

This tutorial will show how to run your own hypothesis cells alongside
the recommendation engine's cells in a sequential experiment: building
custom `Cell` and `Policy` objects, weighting them against the engine's
allocation, and reading their results out of the round-by-round
analysis. In the meantime, the
[first adaptive experiment](first-adaptive-experiment.md) tutorial
covers the canonical end-to-end loop with the engine's default cells.
