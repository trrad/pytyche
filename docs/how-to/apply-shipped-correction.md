---
title: Apply a shipped calibration correction
review-state: drafting
last-human-review: 2026-06-03
depends-on: []
owner: unowned
quadrant: how-to
---

# Apply a shipped calibration correction

*Context: see [intended-use](../concepts/intended-use.md) for the
design-target framing.*

:::{admonition} Coming with `pytyche-calibration-architecture` (wave-1)
:class: warning

This how-to slot is reserved. The wave-1 calibration-architecture
change authors the full recipe. Intended outline:

- Load a shipped R(p) calibration table for the DGP family closest
  to your trial.
- Apply the correction to your fresh fit's posterior draws.
- Confirm the recalibrated coverage diagnostic.
- Use the calibrated intervals in the next round's allocator.

For the *why* behind the correction, see the
`Calibrate, then trust your intervals` tutorial.
:::
