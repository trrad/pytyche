---
title: Advanced experimental design
review-state: drafting
last-human-review: 2026-06-11
depends-on:
  - src/pytyche/experiment/schedule.py
  - src/pytyche/experiment/cells.py
owner: tradcliffe
quadrant: how-to
---

# Advanced experimental design

:::{admonition} Reserved slot — content lands once the sequential experiment loop ships
:class: note

This how-to is a placeholder. The full recipes will be written once
the sequential experiment loop is complete.
:::

This guide will cover the design choices beyond the defaults: custom
round-size schedules (your own `Schedule` implementation in place of
geometric doubling), custom graduation rules for when a treatment
ships or stops, and cell-weight strategy — how much traffic to hold
in baseline and exploration cells versus the targeted allocation. In
the meantime, the
[first adaptive experiment](../tutorials/first-adaptive-experiment.md)
tutorial shows the default design end-to-end.
