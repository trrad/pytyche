---
title: End-to-end adaptive enrichment loop
review-state: drafting
last-human-review: 2026-06-03
depends-on: []
owner: unowned
quadrant: tutorial
---

# End-to-end adaptive enrichment loop

*Context: see [intended-use](../concepts/intended-use.md) for the
design-target framing every tutorial inherits.*

:::{admonition} Coming with a later change
:class: warning

This tutorial slot is reserved for a wave-2 change that integrates
calibration and sequential targeting end-to-end. Until then, the
intended outline:

- Set up an adaptive-enrichment trial with a small synthetic
  population.
- Run round 1: random allocation, fit, posterior summary.
- Run rounds 2 and 3: Thompson-allocate with controls retention,
  refit, observe segment-GATE credibility narrow.
- Apply stopping rules: graduate responders, drop non-responders.
- Compare the final segmentation against the DGP truth.
:::
