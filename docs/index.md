---
title: pytyche
review-state: drafting
last-human-review: 2026-06-03
depends-on:
  - README.md
owner: tradcliffe
---

# pytyche

Bayesian causal inference for zero-inflated outcomes — GPU-accelerated joint
hurdle BCF, simulation-based calibration, and sequential targeting for
adaptive-enrichment RCTs.

## First stop

Before anything else, read [intended-use](concepts/intended-use.md). It
identifies the primary design target (adaptive-enrichment RCTs in the
BATTLE / I-SPY 2 family), names the four design characteristics the library
is built around, and lists supported-but-not-targeted uses. Every concept doc
inherits its framing from there.

## The four quadrants

This site follows the [Diátaxis](https://diataxis.fr/) information
architecture: every page sits in exactly one of four quadrants based on what
the reader is trying to do.

::::{grid} 2
:gutter: 3

:::{grid-item-card} 🎓 Tutorials
:link: tutorials/index
:link-type: doc

Hands-on learning. Start with **Your first hurdle BCF fit** — install,
small built-in DGP, fit, posterior interpretation.
:::

:::{grid-item-card} 🔧 How-to guides
:link: how-to/index
:link-type: doc

Recipes for specific tasks. Apply a shipped calibration correction; run an
SBC sweep; wire a new generator template.
:::

:::{grid-item-card} 💡 Concepts
:link: concepts/index
:link-type: doc

Why the library is built the way it is. Intended use, BCF for hurdle
outcomes, the honest-uncertainty contract, the calibration architecture.
:::

:::{grid-item-card} 📖 Reference
:link: reference/index
:link-type: doc

The full API. Curated **Public** surface for typical users; full
**Internal** tree for extenders.
:::

::::

## Project status

Pre-v0.1. The public API is the curated Reference surface; everything else
is internal and may change without notice.

```{toctree}
:hidden:
:maxdepth: 2

tutorials/index
how-to/index
concepts/index
reference/index
meta/index
```
