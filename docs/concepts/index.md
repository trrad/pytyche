---
title: Concepts
review-state: drafting
last-human-review: 2026-06-03
depends-on: []
owner: tradcliffe
quadrant: concept
---

# Concepts

Why pytyche is built the way it is. Concept docs are
**understanding-oriented**: they explain design choices, framing, and
the relationships between parts, not how to use a specific API.

**Start with [intended-use](intended-use.md).** It identifies the
primary design target (adaptive-enrichment RCTs in the BATTLE / I-SPY 2
family) and the four characteristics every other concept doc inherits.
The cross-reference rule is enforced in CI: every other concept doc
must link back to it.

```{toctree}
:maxdepth: 1

intended-use
bcf-calibration-at-scale
bartz-bcf-gpu-plan
experiment-tracking
hurdle-bcf-research
sequential-targeting
severity-calibration-decision-framework
severity-calibration-research
sharedforest-research-agent
statistical-honesty
synthetic-pre-optimization
testing-philosophy
```
