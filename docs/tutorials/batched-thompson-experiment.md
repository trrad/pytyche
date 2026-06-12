---
title: Running a single-cell batched Thompson experiment
review-state: drafting
last-human-review: "2026-06-12"
depends-on:
  - src/pytyche/experiment
  - src/pytyche/analysis
  - src/pytyche/contracts.py
  - src/pytyche/generators/scenarios.py
owner: tradcliffe
quadrant: tutorial
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Running a single-cell batched Thompson experiment

```{warning}
**Draft (Sketch state).** This tutorial is written against the
`experiment-structures` change *before* its implementation — it is the
design-review artifact for that API. Code blocks are plain fences and do
not execute yet; they flip to executed cells the moment `structure=`
imports.
```

The [first adaptive experiment](first-adaptive-experiment.md) tutorial
ran pytyche's default experiment structure: a permanent Control cell, a
permanent Explore cell, and an Optimized cell carrying the policy tree.
This tutorial runs the **same experiment — same scenario, same data
generator, same schedule, same seed — under a different structure**: a
single cell whose allocation *is* the Thompson posterior, re-batched
every round.

Choose this structure when:

- you are comfortable with the served allocation shifting continuously —
  there is no fixed "control experience" cohort, and "what are we
  shipping?" has a probabilistic answer until the posterior concentrates;
- you want spend working as hard as possible from round 1 — no flat 10%
  paid to dedicated measurement cells;
- your platform can serve per-visitor randomized weights (most
  feature-flag systems can).

Prefer the [default structure](first-adaptive-experiment.md) when you
need a permanently held-out baseline cohort for design-based readouts,
or when a stable, auditable "optimized experience" cohort matters more
than allocation efficiency. The
[experiment structures](../concepts/experiment-structure.md) concept
page covers the trade in depth.

## Setup

```python
import pytyche as pt

report = pt.check_setup()
```

## The scenario

Identical to the first tutorial: three checkout-promotion treatments,
three rounds covering 350,000 visitors on a doubling-batch schedule,
data from the `clustered_realistic` template at seed 42 — so the two
tutorials' results are directly comparable.

```python
treatments = ["control", "low_promo", "free_ship"]

generator = pt.simulated_experiment_generator(
    template="clustered_realistic",
    metric="revenue_per_visitor",
    effect_scale=0.1,
    K=3,
    seed=42,
    treatment_names=treatments,
)

schedule = pt.GeometricSchedule(initial=50_000, growth=2.0, n_rounds=3)
```

## Constructing the experiment

The structure is the only thing that changes. `structure=` replaces the
default's `min_control_weight` / `min_explore_weight` knobs (passing
both raises — the floors belong to the structure that uses them).

```python
exp = pt.sequential_experiment(
    generator=generator,
    schedule=schedule,
    treatments=treatments,
    structure=pt.BatchedThompson(
        floor=0.02,
        initial_allocation={
            "control": 0.50,
            "low_promo": 0.25,
            "free_ship": 0.25,
        },
    ),
    max_segment_depth=3,
    seed=42,
)
```

Two parameters, both load-bearing:

- `floor=0.02` — every arm keeps at least `floor / K` of every
  segment's traffic, no matter how confident the posterior becomes. In
  the default structure the Explore cell does the always-observing work
  and this clip is a redundant safety net; here it is the *only*
  identification and drift guarantee, which is why it is the
  structure's first parameter.
- `initial_allocation` — round 1's split, your prior belief about the
  arms. There is no separate cold-start layout: the experiment starts
  as it continues, one cell, with the prior standing in for the
  posterior that doesn't exist yet. Omit it for a uniform flat-prior
  start.

## Round 1: the prior is the allocation

```python
r1 = next(exp)

r1
```

```python
ax = pt.viz.plot_cells(r1.cells_shipped)
```

One cell, weights exactly as declared: half the visitors saw control,
the rest split the two promotions. Every visitor's realized assignment
probability is recorded — the propensities the next round's fit
consumes are the weights you declared.

The fit and the analysis are structure-independent — the same joint
hurdle BCF on the same cumulative data, the same discovered segments:

```python
r1.analysis
```

## Round 2: the posterior takes over

```python
r2 = next(exp)

r2
```

```python
plan = r2.next_recommendation

ax = pt.viz.plot_cells(plan.cells)
```

Still one cell — but its policy is now the fitted tree with per-leaf
Thompson weights. In each discovered segment, an arm's share of traffic
is the posterior probability that it is the segment's best arm,
clipped at the floor. Where the model is confident, traffic
concentrates; where arms are still close, traffic stays spread exactly
where the decision is open. This is the same allocation the default
structure runs *inside* its Optimized cell — promoted from 90% of
traffic to all of it.

```python
r2.analysis
```

### Where did the control cell go?

There is no control *cell*, but there is still a control *arm* — it
competes like any other, holds traffic wherever the posterior still
thinks "do nothing" might be best, and never falls below the floor.
Lift measurement keys off realized assignments, not cell layout: each
cell observation's reference is the pool of visitors whose realized arm
was control, wherever they sat. The trade is real, though — you are
relying on the model's posterior plus the floor for your baseline
readout, not a designed 5% holdout. That is the central choice between
these two structures.

## Round 3: convergence and graduation

```python
r3 = next(exp)

r3
```

Graduation is structure-independent: the same `ExpectedLossRule` over
the same decision evidence.

```python
candidates = exp.graduation_candidates(sustained_rounds=2)

candidates[0]
```

When the posterior has effectively resolved a segment, the Thompson
weights in that segment are already ≈ 1.0 on the winner — graduation
here is less "switch the traffic" (it already switched) and more
"stop paying the floor and the fitting costs."

## Sim-mode truth comparison

```python
r3.truth_comparison
```

Compare the oracle gap with the first tutorial's round 3: the
single-cell structure typically pays less regret along the way (no flat
cells), at the cost of the weaker baseline readout above. The
structure-evaluation sweep quantifies this trade over many seeds; this
single seed-42 pair is an illustration, not evidence.

## The same world, two shapes

The two structures, run on the same generator and seed, side by side —
the default triple on the left, this run on the right:

![Default structure: Control/Explore/Optimized cells evolving over three rounds](../_static/first-adaptive-experiment-evolution.gif)

![Single-cell batched Thompson: one cell whose internal allocation evolves over three rounds](../_static/batched-thompson-experiment-evolution.gif)

## What's next

- [Design a custom experiment structure](../how-to/custom-experiment-structures.md)
  — the protocol behind `structure=`, and how to assemble layouts the
  built-ins don't cover (deterministic argmax delivery, challenger
  cells, your own dropping rules).
- The [experiment structures](../concepts/experiment-structure.md)
  concept page — why these are re-parameterizations of the same
  statistical machinery, and how to choose.
- [Advanced experimental design](../how-to/advanced-experimental-design.md)
  — graduation thresholds, segmentation depth, schedule shape.
