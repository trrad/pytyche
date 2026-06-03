# Perturb at n=500k longchain — corrects session-6 framing

**Date:** 2026-05-27 (post-session-6 addendum)

## The framing error

The session-6 brief (`docs/scratch/perturb-investigation-2026-05-26.md`) reported
the headline n-scaling table:

| n | chain | no-perturb cov90 | +perturb cov90 | Δ |
|---|---|---|---|---|
| 5,000 | 500+5k+5k (10500 sweeps) | 0.687 | ~0.88 | +0.19 |
| 250,000 | 500+5k+5k (10500 sweeps) | 0.60 | 0.748 | +0.15 |
| 500,000 | 100+100+200 (**400 sweeps**) | 0.55 | 0.55 | ~0.00 |

The n=500k row used a **26× shorter chain** than the other two. That's a
chain-length confound, not a "perturb stops working at n=500k" finding.
The session-6 brief frames the ~0 lift as evidence for structural
posterior overconcentration; that interpretation isn't supported by the
data because the n=500k chain wasn't given enough sweeps to reach the
perturb-mediated equilibrium.

The longchain script (`scripts/expl/stage_a_longchain_perturb_scale.py`)
at session-6 time explicitly excluded n=500k from the long config
(line 47: `"long": [250_000]`) — only n=250k was run at 10,500 sweeps.

## The corrected picture

Re-running the longchain script with n=500k added to the long config
(2026-05-27, single seed, single chain, 2h 43m wall):

| n | chain (sweeps) | no-perturb cov90 | +perturb cov90 | Δ |
|---|---|---|---|---|
| 5,000 | long (10500) | 0.687 | ~0.88 | +0.19 |
| 250,000 | long (10500) | 0.602 | 0.748 | +0.146 |
| 500,000 | long (10500) | **0.520** | **0.642** | **+0.122** |

Full n=500k row across chain lengths:

| chain | sweeps | no-perturb cov90 | +perturb cov90 | Δ | perturb wall |
|---|---|---|---|---|---|
| short | 400 | 0.520 | 0.517 | −0.003 | 7 min |
| medium | 3500 | 0.535 | 0.630 | +0.095 | 55 min |
| **long** | **10500** | **0.520** | **0.642** | **+0.122** | **2h 43m** |

Width also widens with chain length: `mean_w90` 0.147 (no-perturb long)
→ 0.183 (+perturb long, +24%). RMSE drops 0.103 → 0.097.

## What the corrected picture means

1. **Perturb is NOT structurally broken at n=500k.** With enough sweeps
   to mix, it gives a substantial +0.122 lift — consistent with the
   pattern at n=5k and n=250k but smaller in magnitude (as expected: a
   more concentrated posterior is harder to widen).

2. **The lift shrinks with n** (+0.19 → +0.146 → +0.122) but doesn't
   collapse to zero at n=500k. The Donsker / mixing-failure attribution
   question (`docs/concepts/bcf-calibration-at-scale.md:13-32`) is **not
   settled** by this data; both hypotheses remain consistent.

3. **Calibration gap is meaningful even with perturb at n=500k**: cov90
   = 0.642 → target 0.90 = **0.258 gap**. Calibration is still needed.
   But the gap is smaller than the no-perturb 0.380 gap, which means the
   calibration extrapolation past the R(p) ceiling has less work to do
   if perturb is enabled.

## Caveats

- **Single seed, single chain.** N=1 in both directions. The +0.122 Δ
  has no noise floor; could be ±0.03 or more across seeds.
- **All longchain runs in this experiment are single-chain.** Earlier
  no-perturb tests at production scale used 4 chains, which typically
  improves cov90 by reducing within-chain dependence in the posterior
  summary. Multi-chain perturb at n=500k longchain (4 chains × 2h 43m
  = ~11 GPU-hr per fit) was not run and may give a higher cov90 than
  the single-chain 0.642 reported here.
- The Friedman fixture (n_features=5, structured noise) is small and
  may not generalize to pytyche's hurdle DGPs at production scale; the
  multi-DGP SBC sweep is the only way to characterize generalization.

## Implications for the calibration architecture (OpenSpec change in
flight)

- The pilot's planned no-perturb path remains correct and pilot-tractable
  (<10 min per fit at 4 chains, ~10 GPU-hr for 100-fit train sweep).
  Don't gate the pilot on perturb optimization.
- Perturb-enabled production fits are NOT pilot-tractable today at
  n=500k (~11 GPU-hr per 4-chain fit). The perturb optimization track
  (see `perturb-compute-deep-dive-2026-05-27.md`) is the prerequisite
  for using perturb-baseline-corrected calibration in production.
- If/when perturb is optimized to ~5-10× faster (Stage-B-via-`lax.scan`
  or Pallas per the deep-dive doc), it becomes feasible to re-run the
  SBC sweep on perturb-enabled fits and ship corrections for the
  perturb path. The corrections would be SMALLER (less extrapolation
  needed) so the parametric assumption in the scale-family inflation
  carries less weight.
- Three production-path candidates to consider after pilot validates:
  - **A: no-perturb + full calibration** — cheap fits, larger inflation
    at the extreme tails.
  - **B: perturb (after optimization) + smaller calibration** — moderately
    expensive fits, smaller inflation more reliable.
  - **C: hybrid — perturb at expensive-margin fits, no-perturb at
    interactive iteration** — different corrections per path, requires
    DGP-class-matcher style routing.

## Reference

- Raw results: `runs/stage-a-longchain-2026-05-26/long_n500000_*.json`.
- Script (edited 2026-05-27 to include n=500k in long config):
  `scripts/expl/stage_a_longchain_perturb_scale.py:47`.
- Deep-dive compute analysis:
  `docs/scratch/perturb-compute-deep-dive-2026-05-27.md`.
- Session-6 brief (now superseded on this specific point):
  `docs/scratch/perturb-investigation-2026-05-26.md`.
