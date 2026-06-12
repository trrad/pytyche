---
title: Design a custom experiment structure
review-state: drafting
last-human-review: "2026-06-12"
depends-on:
  - src/pytyche/experiment
  - src/pytyche/analysis
owner: tradcliffe
quadrant: how-to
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

# Design a custom experiment structure

```{warning}
**Draft (Sketch state).** Written against the `experiment-structures`
change before its implementation — the design-review artifact for the
custom-structure path. Code blocks do not execute yet.
```

The built-in structures are points on a spectrum: `HybridCells` (the
default — permanent Control and Explore cells plus a Thompson-allocated
Optimized cell), `BatchedThompson` (one cell, the posterior is the
allocation), and `EvorGatedCells` (deterministic argmax delivery that
grows as segments resolve). Everything between and beyond is a custom
structure: implement three methods, pass the object to `structure=`,
and the loop's machinery — fitting, analysis, cell observations,
graduation, visualization, propensity recording — works unchanged.

This guide builds a simplified variant of `EvorGatedCells` end to end,
to show the mechanics: **argmax delivery gated on the value of
information** — every segment serves its single best treatment
(legible, auditable, stable between rounds), and a segment's traffic
moves from exploration to deterministic delivery only when the expected
value of resolving it further has fallen below tolerance. Then it
validates the structure in simulation before using it on real traffic.

The gate is the part that matters, and *what* gates it matters as much
as that something does. The default structure can jump its Optimized
cell to 90% of traffic after one round because Thompson allocation
*inside* that cell keeps every open question funded. An argmax cell has
no internal spread — handing it traffic a segment hasn't earned, on
realistic effect sizes where reliable discovery takes several hundred
thousand visitors, locks in whatever the early posterior happened to
believe. And "earned" is not a probability threshold: a segment where
the leader sits at P(best) = 0.85 over a *negligible* margin is
resolved for every practical purpose, while one at 0.85 over a large,
uncertain margin is exactly where the next round's data is worth the
most. The quantity that distinguishes them is the **expected value of
information** — the same closed-form EVSI the library already reports
as `expected_value_of_one_more_round`, here computed per segment for
the leader-vs-runner-up question (`pt.segment_evor`). A segment
converts to deterministic delivery when more data is no longer worth
its cost, which is what "resolved" actually means. The allocation chart
then *shows* certainty accumulating round over round — the honest shape
for this structure.

## The protocol

A structure owns three decisions; the engine owns everything else.

```python
from collections.abc import Sequence
from typing import Protocol

class ExperimentStructure(Protocol):
    def initial_cells(self, treatments: Sequence[str]) -> list[Cell]:
        """Round 1's cells — no posterior exists yet."""

    def cells(
        self,
        tree: PolicyTreeResult,
        active: Sequence[str],
        history: Sequence[Experiment],
    ) -> list[Cell]:
        """Every later round's cells, from the round's fitted tree."""

    def dropped_treatments(
        self,
        history: Sequence[Experiment],
        droppable: Sequence[str],
    ) -> list[str]:
        """Treatments to retire. Control is never offered."""
```

Cell lists you return are validated exactly like the engine's own
(weights sum to 1.0, reserved ids rejected) and a bad list fails the
round atomically — no partial state.

The key inputs are the `PolicyTreeResult` and the per-segment value of
information. `tree.segments` carries `arm_best_probabilities` — the
per-segment posterior probability that each arm is best; those
probabilities *are* the Thompson weights before flooring, and an argmax
policy is just their maximum. `pt.segment_evor(posterior, segments,
n_next)` prices what is still unknown: for each segment, the expected
per-visitor value of resolving the leader-vs-runner-up question with
one more round of data. Allocation schemes expressible over those two
quantities cover essentially the whole design space.

## A worked structure: EVOR-gated argmax delivery + challenger

```python
import dataclasses

import pytyche as pt


def _leader(probs: dict[str, float]) -> str:
    return max(probs, key=probs.get)


@dataclasses.dataclass(frozen=True)
class EvorGatedArgmax:
    """Each segment serves its best arm at 100%. A segment is RESOLVED
    when the expected value of one more round of information about it
    falls below `evor_tolerance` (per visitor) for `sustained_rounds`
    consecutive rounds; the delivery cell's weight is the resolved
    population share of the discretionary traffic, the rest stays in
    Explore. Unresolved segments additionally get a challenger cell
    serving the runner-up — exploration OPENS on high EVOR immediately,
    but only sustained low EVOR CLOSES it (see the calibration note
    below)."""

    min_control_weight: float = 0.05
    min_explore_weight: float = 0.05
    evor_tolerance: float = 0.005  # per-visitor, in the metric's units
    sustained_rounds: int = 2
    challenger_weight: float = 0.10

    def initial_cells(self, treatments):
        return [
            pt.Cell("control", pt.BaselinePolicy(), 0.5),
            pt.Cell("explore", pt.UniformPolicy(over=list(treatments)), 0.5),
        ]

    def _resolved_ids(self, tree, history):
        """Segments whose EVOR is below tolerance under the last
        `sustained_rounds` rounds' posteriors.

        The CURRENT tree's segment rules are evaluated against each past
        posterior — segment definitions are predicates, so this is
        well-defined and sidesteps matching leaf ids across refits
        (cross-round segment identity is its own open design problem).
        """
        recent = history[-self.sustained_rounds :]
        if len(recent) < self.sustained_rounds:
            return set()
        below = []
        for past in recent:
            evor = pt.segment_evor(
                past.posterior, tree.segments, n_next=past.n_visitors
            )
            below.append({sid for sid, value in evor.items() if value < self.evor_tolerance})
        return set.intersection(*below)

    def cells(self, tree, active, history):
        resolved = self._resolved_ids(tree, history)
        resolved_share = sum(
            seg.population_share for seg in tree.segments if seg.id in resolved
        )
        unresolved = [seg for seg in tree.segments if seg.id not in resolved]

        # Discretionary traffic (everything above the floors) splits
        # between argmax delivery and Explore in proportion to how much
        # of the population the posterior has actually resolved.
        discretionary = 1.0 - self.min_control_weight - self.min_explore_weight
        challenger = self.challenger_weight if unresolved else 0.0
        delivery = max(0.0, discretionary * resolved_share - challenger)
        explore = discretionary - delivery - challenger

        argmax_map = {
            seg.id: {_leader(seg.arm_best_probabilities): 1.0}
            for seg in tree.segments
        }
        cells = [
            pt.Cell("control", pt.BaselinePolicy(), self.min_control_weight),
            pt.Cell(
                "explore",
                pt.UniformPolicy(over=list(active)),
                self.min_explore_weight + explore,
            ),
        ]
        if unresolved:
            # Runner-up where unresolved, leader elsewhere: the
            # challenger cell second-guesses only where the posterior
            # is still open.
            ranked = lambda probs: sorted(probs, key=probs.get, reverse=True)
            challenger_map = {
                seg.id: {ranked(seg.arm_best_probabilities)[1]: 1.0}
                if seg in unresolved
                else {_leader(seg.arm_best_probabilities): 1.0}
                for seg in tree.segments
            }
            cells.append(
                pt.Cell(
                    "challenger",
                    pt.TreePolicy(tree.tree, challenger_map, treatments=list(active)),
                    challenger,
                )
            )
        if delivery > 0.0:
            cells.append(
                pt.Cell(
                    "optimized_argmax",
                    pt.TreePolicy(tree.tree, argmax_map, treatments=list(active)),
                    delivery,
                )
            )
        return cells

    def dropped_treatments(self, history, droppable):
        # Never drop: the explore floor keeps paying for every arm, and
        # this structure values a stable arm set over saved spend. (The
        # built-ins implement sustained-below-threshold rules here.)
        return []
```

That is the whole integration surface. No subclassing, no
registration — a frozen dataclass with three methods.

```{note}
**Calibration and the open/close asymmetry.** EVOR is computed from the
posterior's contrast scale, and uncalibrated BCF posteriors are
systematically too narrow at production n — which reads as LOW EVOR,
which reads as "resolved." The failure direction of running this
structure uncalibrated is premature lock-in. That is why the structure
is asymmetric: high EVOR *opens* exploration (the challenger cell)
immediately, but only *sustained* low EVOR closes it — and why
calibration-sensitive structures escalate the uncalibrated warning.
Run structures like this with a calibration artifact; see
[statistical honesty](../concepts/statistical-honesty.md) for how
miscalibration compounds through allocation in adaptive loops.
```

```python
exp = pt.sequential_experiment(
    generator=my_generator,
    schedule=pt.GeometricSchedule(initial=50_000, growth=2.0, n_rounds=3),
    treatments=["control", "low_promo", "free_ship"],
    structure=EvorGatedArgmax(evor_tolerance=0.005),
    seed=7,
)
```

Per-round overrides still work on top of any structure — pass
`exp.advance(cells=...)` to replace one round's layout (a one-off
hypothesis cell, a forced holdout) without touching the structure.

## Validate it in simulation first

A structure is an experimental design; before it touches real traffic
you can measure it the way the library measures its own built-ins —
run it against simulated worlds where the truth is known. The same
loop, with a simulated generator:

```python
def run_once(structure, seed):
    generator = pt.simulated_experiment_generator(
        template="clustered_realistic",
        metric="revenue_per_visitor",
        effect_scale=0.1,
        K=3,
        seed=seed,
        treatment_names=["control", "low_promo", "free_ship"],
    )
    exp = pt.sequential_experiment(
        generator=generator,
        schedule=pt.GeometricSchedule(initial=5_000, growth=2.0, n_rounds=3),
        treatments=["control", "low_promo", "free_ship"],
        structure=structure,
        seed=seed,
    )
    final = list(exp)[-1]
    return {
        "policy_accuracy": final.truth_comparison.policy_accuracy,
        "oracle_gap_rpv": final.truth_comparison.oracle_gap,
        "graduated": exp.has_graduation_candidate(),
    }


import pandas as pd

candidate = [run_once(EvorGatedArgmax(), seed) for seed in range(8)]
default = [run_once(pt.HybridCells(), seed) for seed in range(8)]

pd.DataFrame(
    {
        "evor-gated argmax": pd.DataFrame(candidate).mean(),
        "hybrid default": pd.DataFrame(default).mean(),
    }
)
```

Because the generator is seeded per replicate and adaptive trajectories
diverge by construction, compare *distributions over seeds*, never
single runs. Eight CPU-sized replicates like this answer "is my
structure broken?"; for real evidence (power, regret curves,
miscalibration sensitivity) use the structure-evaluation sweep —
`scripts/structure_sweep.py` runs any structure object through the full
DGP × seed grid as a DVC stage.

## Then use it for real

Swap the simulated generator for the callable that pulls each round's
data from your experimentation platform. Nothing else changes — the
structure object, the schedule, the analysis surface, and the
graduation flow are identical in simulation and production. That
round-trip — design a structure, validate it against known truths,
ship the same object — is the workflow this protocol exists for.

## Rules of thumb

- **Start from `arm_best_probabilities` and `segment_evor`.** They are
  the posterior quantities allocation decisions want — what's probably
  best, and what it's worth to keep asking; if your scheme needs raw
  draws instead, that is a sign it belongs in the analysis layer, not
  the structure.
- **Keep a floor somewhere.** Either an Explore cell or an ε-clip on
  every map — a structure with no always-observing mechanism can lock
  in early miscalibration permanently and silently.
- **Deterministic delivery must earn its traffic.** If a cell's policy
  has no internal spread (argmax, fixed maps), gate its *weight* on the
  value of information — a segment converts when more data stops being
  worth its cost, not when a probability crosses a round number. Only
  Thompson-style policies can safely take a large fixed weight early,
  because the spread lives inside the policy.
- **Respect the open/close asymmetry under uncalibrated posteriors.**
  High EVOR may expand exploration immediately; contraction (delivery
  growth, dropping) should require sustained evidence — and ideally a
  calibration artifact, since over-narrow posteriors read as "resolved."
- **Let the floors be parameters.** The sweep can then tell you what
  they cost; hardcoded floors can't be evaluated.
- **Dropping is part of the design.** `return []` is a valid rule, but
  decide it — the built-ins' sustained-below-threshold rules are the
  reference implementations.
