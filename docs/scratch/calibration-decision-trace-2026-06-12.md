# Calibration decision trace — 2026-06-12

Owner-directed trace of where the posterior touches decisions in the
sequential experiment loop, what is actually calibrated today, and how
miscalibration propagates into the allocation and decisions of the
v0.2 structures and the v0.3 (EVOR-era) designs. This is the "Why +
decision map" foundation for the K≥3 calibration change, and the
missing argument behind the structure-choice guidance.

Companion notes: `allocation-policy-design-notes-2026-06-12.md` (the
structure spectrum this trace grounds), `killer-demo-outline-2026-06-04.md`
(the demo tiers the sweep evidence feeds).

## Ground truth in the code (verified 2026-06-12)

- `src/pytyche/analysis/_calibrate.py` states the boundary outright:
  corrections are "interval-level remappings — they never transform
  samples", and "per-contrast recalibration for K >= 3 is not yet
  implemented."
- `apply_layered_calibration` (`src/pytyche/calibrate/layered.py`)
  returns `CalibratedIntervals` — quantile endpoints only. R(p)
  isotonic inversion below the recorded ceiling; 1-parameter
  Gaussian-scale half-width inflation past it.
- The calibrated surface in the loop is exactly the
  `credible_interval(draws, posterior.calibration)` call sites:
  segment GATE CIs and lift/severity CIs (`analysis/_analyze.py`),
  cell-observation RPV/lift CIs (`experiment/experiment.py`).
- Everything computed directly from raw draws is uncorrected:
  `thompson_allocation` / `arm_best_probabilities`, the decision
  evidence probabilities and expected loss
  (`analysis/_recommendation.py`), `expected_value_of_one_more_round`
  (closed-form EVSI — the contrast scale `s` is read off raw draws),
  and segment stability resampling.

## The decision map

Per round: fit → tree → allocation → analysis/reporting →
graduation/dropping → (next round's data).

| Decision point | Quantity consumed | Calibrated today? | Effect of over-narrow posterior |
| --- | --- | --- | --- |
| Tree splits / argmax arm choice | posterior means of CATEs | n/a (means) | robust — width-free |
| Segment stability scores | spread of resampled CATEs | no | segments look more replicable than they are |
| Thompson weights (`arm_best_probabilities`) | P(best) from draws | no | allocation over-concentrates on early leaders |
| Reported CIs (GATE / lift / severity / cell obs) | interval endpoints | YES (R(p) + scale family) | the one fixed surface |
| Decision evidence (P(beat control) > 0.95, P(meaningful) > 0.80) | tail probabilities from draws | no | thresholds cross too early |
| Expected loss (graduation gate) | tail integral E[max(0, −Δ)] | no | underestimated → premature SHIP |
| EVOR (`expected_value_of_one_more_round`) | contrast scale `s` | no | understated → "converged" too early |
| Treatment dropping | sustained low allocation weights | no (downstream of P(best)) | wrong drops; drops are irreversible in-loop |

**The pattern: intervals are what we show; functionals are what we act
on. Calibration today fixes the showing, not the acting.** Every
consequential decision (allocate, graduate, drop, stop) sits on the
uncalibrated side of the line.

## Three dynamics that make it worse than a reporting error

1. **Tail-regime alignment.** Graduation thresholds (0.95) and
   expected-loss tolerances consume the posterior's tails — exactly
   where calibration is worst. The layered architecture exists because
   achievable coverage ceilings out around 0.75–0.9; the scale-family
   layer extrapolates past the ceiling. The loop's highest-stakes
   decisions live precisely in the past-ceiling regime.
2. **Compounding through allocation.** One-shot analysis: miscalibration
   mislabels a result. Adaptive loop: it shapes the next round's data.
   Overconfident P(best) starves the wrongly-trailing arm → its
   posterior stays wrong longer → the starvation entrenches.
   Miscalibration compounds through the allocation channel — the
   qualitative difference between calibrating an estimator and
   calibrating an experiment design.
3. **Sustained-rounds is weaker insurance than it looks.** Consecutive
   rounds share the same cumulative data and model, so the bias is
   correlated across rounds. Sustained-rounds protects against noise,
   not systematic over-narrowness.

## Structure exposure: the spectrum is a calibration-trust spectrum

- **HybridCells (v0.2 default):** permanent Control cell = design-based
  readout no posterior can corrupt; Explore floor = data flows to every
  arm regardless of P(best); Thompson errors bounded inside one cell.
  The floors ARE the model-independent miscalibration insurance (first
  irreducible floor function in the allocation design notes). Shipping
  v0.2 uncalibrated-with-warning is defensible because the structure is
  the insurance — say this explicitly in the docs.
- **BatchedThompson:** insurance thinned to the ε/K clip; the
  compounding channel runs at full strength (the entire allocation is
  the uncalibrated functional). Calibration-sensitive structure →
  escalated uncalibrated warning (spec'd in experiment-structures).
- **EVOR-gated deterministic (v0.3):** leans on the most tail-sensitive
  functional to make hard-to-reverse moves (deterministic lock-in,
  drops). Overconfidence reads as LOW EVOR, and low EVOR contracts
  exploration — the failure direction is lock-in.
  **Open/close asymmetry:** uncalibrated EVOR is far safer driving
  reversible expansion (spawn a challenger where EVOR is high) than
  contraction (declare a segment resolved). Interim rule pre-calibration:
  EVOR may open exploration; only calibrated EVOR may close it.
  Mechanical conservatism available now: growth gates on EVOR-below-
  tolerance sustained over rounds (noise protection only — see
  dynamic 3).

## What this does to the K≥3 calibration change

Reframe from "coverage at K≥3" to **decision-functional calibration**.
The SBC sweep records, per replicate, the functionals the loop actually
consumes; acceptance artifacts are their reliability curves, with
per-contrast interval coverage as one row among several:

- **P(best) reliability** — claimed P(best) binned vs realized best-arm
  frequency (truth known in sim). Direct honesty check for Thompson.
- **Expected-loss honesty** — claimed E[loss if ship] vs realized
  regret across replicates. The graduation gate's own calibration.
- **EVOR honesty** — claimed value of one more round vs realized
  decision-change value (cheap proxy: frequency the extra round flips
  the decision). Validates the v0.3 gate before we trust it.
- **Per-contrast coverage at K∈{3,5}** — supporting layer; pooled-vs-
  per-contrast R(p) decided by an exchangeability test.

**Mechanism: draw-level correction.** The scale-family layer
generalizes naturally — inflate contrast draws around per-point means
by the fitted scale; the R(p) regime can become a per-point quantile
remap. Corrected draws make P(best), Thompson weights, expected loss,
and EVOR inherit calibration BY CONSTRUCTION — the functional gap
closes once, not functional-by-functional. Evaluation: does draw-level
correction move all four reliability curves toward the diagonal at
once.

**Loop-specific design item: n-regime crossing.** Artifacts are fitted
at fixed n; the loop's cumulative n crosses regimes round by round
(50k → 150k → 350k) and coverage error is n-dependent. Corrections
must be a function of n (the sweep's `scales` axis becomes
load-bearing) and `applies_to` must express it.

**Realistic mismatch axis** (cross-family: train R(p) on one DGP
family, run the loop on a shifted family) folds into this change or
immediately after — it replaces the synthetic perturbed-calibration arm
in the structure-evaluation sweep.

## Sequencing consequences

- `pytyche-calibration-architecture` (28/38) needs only its pilot RUN
  (≈6 GPU-hr + decision rule) — its task 5.1 opens the second wave as a
  new change; the K≥3 change above IS that second wave, scoped by this
  trace.
- `experiment-structures` ships structures + the EVOR primitive first;
  its defaults-and-guidance sweep (and any EVOR-closes-exploration
  default) waits on draw-level calibration.
- v0.2 ships hybrid-default uncalibrated-with-warning; the docs carry
  the structural-insurance argument.
