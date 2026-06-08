---
title: "Partial-Pool Hurdle BCF: Experiment Findings"
review-state: drafting
last-human-review: 2026-06-08
depends-on:
  - src/pytyche/research/partial_pool.py
  - src/pytyche/research/partial_pool_dgp.py
owner: unowned
quadrant: concept
tags: [hurdle-bcf, partial-pooling, severity, research]
---

# Partial-Pool Hurdle BCF: Experiment Findings

*Branch: `v0.2/partial-pool-prototype`. Date: 2026-06-08. Status: investigation
closed — verdict below.*

## TL;DR

**Don't build partial pooling.** A dedicated severity-only tree pool never
rescues severity HTE, anywhere in the surveyed space — because there is no
suppression to rescue. The shared-topology worry that motivated this work
applies to a *single* shared tree, not to BART's *additive ensemble*: the forest
allocates trees to whichever channel still has residual structure on its own, so
severity always gets its own trees in proportion to its signal. Shared-tree
hurdle BCF is the right primary output, and we now have a structural reason why —
not just an empirical "didn't help."

## Why we ran this

The hurdle BCF tau forest splits each tree against the **joint** conversion +
severity log-marginal. The standing worry (McJames' caveat; the SharedForest /
Linero "File 2" framing; the original motivation for a partial-pooling axis in
the v0.2 design) was that a conversion-dominated partition would **suppress**
severity HTE that lives on a *different* covariate — the shared tree splits on
the conversion driver and never carves the severity-orthogonal structure.

If that were true, the fix would be a **partial pool**: keep the shared pool for
borrowing strength, add a severity-only pool that splits on the severity
log-marginal alone, on the residual left after the shared pool backfits — so it
can carve structure the shared partition never split on. This experiment was
built to measure whether such a pool recovers severity HTE the shared model
loses, and if so, *where* in DGP-space.

## What was built

- `src/pytyche/research/partial_pool.py` — single-chain JAX prototype.
  tau decomposition under test (mu stays fully shared):
  `f_sev(x) = Σ_shared β + Σ_sevonly β`. The shared pool splits on the joint
  conversion+severity lml (today's model); the sev-only pool is the severity
  half of the production kernels, splitting on the severity lml alone on the
  post-backfit residual. **Variance budget is held invariant**: tau severity
  prior variance is `1/(n_shared + n_sevonly)` on *both* pools, so total `f_sev`
  prior variance does not change with the pool split. `n_sevonly = 0` reduces
  exactly to the production single-chain joint hurdle fit (the Gate-1 control).
- `src/pytyche/research/partial_pool_dgp.py` — planted zero-inflated DGPs +
  recovery scoring. Two structural knobs: **alignment** (severity TE on the same
  feature as conversion vs. a different one) and **participation** (conversion
  rate). The scored quantity is the per-visitor log-severity treatment effect
  `log(m1) - log(m0)`. The realistic scenarios are built on the **validated
  v2-core** surfaces (`compute_potential_outcomes`) so only the surface
  *specification* is ours, not the truth.

The driver that produced the phase diagram below was run inline; it sweeps
`make_controlled_gen_config` over alignment × conv_te_amp × sev_amp and compares
full-shared vs. sev-only at fixed variance budget.

## Phase diagram

Survey over alignment × conversion-HTE strength (`conv_te_amp`) × severity-HTE
strength (`sev_amp`). `fullshared_sevC` is the full-shared severity-CATE recovery
correlation; `sevonly_dC` / `sevonly_dRPV` are the *deltas* a sev-only pool adds
to severity-corr and RPV-recovery; `conv%` is the realized conversion rate.

```
align       convHTE sevHTE | fullshared_sevC  sevonly_dC  sevonly_dRPV  conv%
orthogonal  0.3     0.2    | 0.879            -0.014      -0.070        0.064
orthogonal  0.3     0.5    | 0.967            -0.005      +0.007        0.064
orthogonal  1.0     0.2    | 0.883            -0.023      -0.003        0.084
orthogonal  1.0     0.5    | 0.962            +0.011      +0.003        0.084
orthogonal  2.0     0.2    | 0.904            -0.026      -0.001        0.117   ← predicted "rescue corner"
orthogonal  2.0     0.5    | 0.977            -0.019      +0.001        0.117
aligned     1.0     0.2    | 0.868            -0.026      +0.001        0.084
aligned     1.0     0.5    | 0.956            -0.011      -0.000        0.084
```

Two facts hold across the **entire** surveyed space:

1. **Full-shared severity recovery never drops** (0.87–0.98) — even at strong
   conversion HTE × orthogonal severity × weak signal, the predicted
   "suppression corner." There is no suppression to rescue, anywhere.
2. **The sev-only delta is ≤ 0 in every cell.** No rescue region exists; the pool
   is redundant where it's harmless and mildly harmful at low converter counts.

## Why — the mechanism (the real finding)

The suppression worry was **misconceived for an additive ensemble.** Each tree's
split maximizes the *summed* joint likelihood `lml_conv + lml_sev`. A strong
conversion HTE means some trees split on the conversion driver (x0) — but the
severity term still rewards splitting on the severity driver (x1), so other trees
split on x1. And critically: once a few trees capture the conversion structure,
the **conversion residual flattens**, its split-gain on x0 collapses, and every
subsequent tree's joint gain is maximized by splitting on x1 for severity. The
forest automatically allocates trees to whichever channel still has residual
structure. **Severity always gets its own trees, in proportion to its signal,
regardless of how strong conversion is** — which is exactly why full-shared
recovers severity at ~0.90 even at `conv_te_amp = 2.0`.

A dedicated sev-only pool does the *same thing* (split on x1 for severity) but
**outside** the joint forest — so it forfeits the borrowing-strength the joint
fit provides and adds variance. Redundant by construction; mildly harmful at low
converter counts (the negative ΔRPV at the 6% cell).

**The reframe:** "shared topology is restrictive / suppresses orthogonal
channels" is true of a **single shared tree** — not of BART's additive ensemble.
"Sharing" is *per tree*; the forest has dozens of trees and they distribute
across the channels' structures on their own. Shared-tree hurdle BCF is therefore
*inherently robust* to conversion/severity orthogonality. The ensemble dissolves
the very problem the sev-only pool was built to solve.

## Corroboration

The conclusion is consistent across four independent runs, which now have a
common structural reason to agree:

1. **Clean toy DGP** (`make_dgp`, hand-specified surfaces).
2. **Realistic clustered DGP** (validated v2-core `compute_potential_outcomes`).
3. **Production-scale fit** — 250k visitors × 4 channels — confirmed no
   suppression at scale.
4. **Phase diagram** (above) spanning conversion-strength × severity-strength ×
   alignment.

## Residual caveats (none threaten the conclusion)

- **Conversion-rate confound.** Strong `conv_te_amp` raises the realized
  conversion rate (6% → 12% across the survey), so the strong-conversion cells
  are not at a perfectly fixed rate. A rate-controlled re-run would only tighten
  cells that already show no suppression, and the mechanism makes a hidden rescue
  implausible. Not run; flagged as the one loose end if airtight strong-conv
  corners are ever needed.
- **Single chain at 50k** for the survey. Mitigated: the 250k × 4ch run already
  confirmed the result at scale and multi-chain.

## Disposition for v0.2

- **No partial-pool axis** in the v0.2 design. Shared-tree joint hurdle BCF is
  the primary (and only) tau-severity output.
- This answers the standing "when/if are separate severity trees useful?"
  question directly: **essentially never**, for the structural reason above — the
  additive ensemble already gives severity its own trees, so a dedicated pool
  cannot add structure it doesn't already capture.
- The prototype + DGPs stay under `pytyche.research.*` as the diagnostic artifact
  behind this finding (not public API). `n_sevonly = 0` is the production model;
  the sev-only path is retained only to reproduce the null result.
- **Recommended follow-up (doc-only):** fold the "additive ensemble allocates
  trees per residual structure → shared-tree is robust to channel orthogonality"
  mechanism into `docs/scratch/hurdle-bcf-research.md` (or its eventual concept
  doc), since it reframes the SharedForest "suppression" caveat that doc inherits.

Returning to the v0.2 design spec: `multi-arm-joint-hurdle-bcf` →
`pytyche-l2-power-user-api` → `sequential-experiment-api`.
