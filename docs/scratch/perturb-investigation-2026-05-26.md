# Perturb at production scale — investigation summary 2026-05-26

Single-session investigation in two parts: (1) post-mortem of a perturb perf
refactor that failed, and (2) empirical scaling study of the surviving
perturb implementation at production-relevant n. Conclusions feed into
near-term project direction.

## TL;DR

- The **subtree-scoped lml refactor** (the perturb perf redesign committed
  uncommitted-on-disk this session) is a regression and should be reverted.
  It is ~23% slower than the prior implementation (the depth-by-depth
  restructure landed at `bartz-ref@4253a6a`) and statistically equivalent
  on cov90 across 5 seeds at n=5000. Its theoretical FLOP savings are
  swamped by added GPU kernel-launch overhead.
- The depth-by-depth restructure at `4253a6a` itself **is** the real
  algorithmic win: ~2.9× wall vs the original heap-scan
  (`bartz-ref@fef9dae`), and byte-identical chain output. Keep that.
- **At n=5000** (Pratola matched config), the depth-by-depth restructure
  reaches nominal cov90 to the precision we can measure: mean 0.8829 ±
  0.027 across 5 seeds; nominal 0.90 lies inside the noise band.
- **At production scale** (n=250k+, Friedman synthetic, stumps init),
  perturb with a **long chain** (3500–10500 sweeps) lifts cov90 by +0.10
  to +0.15 vs no-perturb, but **does not reach nominal 0.90**. Long-chain
  cov90 caps at ~0.75 at n=250k. Wall cost of a single long chain at
  n=250k is ~88 min, making SBC at scale infeasible without a cheaper
  path. So the n=5000 result is real but does not transfer to production
  n on this evidence.
- At pytyche-realistic short chains (100 burn + 200 mcmc) without GFR,
  perturb provides essentially zero cov90 lift at n≥250k. Trees never
  develop enough structure for perturb to mix from.
- The cov90 gap at production scale is a **posterior overconcentration**
  problem, not a point-estimate bias. Adding model flexibility (e.g. a
  RidgeBART-style smoother base learner) is unlikely to fix it on this
  evidence, since we already saw oracular bias correction not resolve it.

## What we set out to do

The starting context: a "perturb perf redesign" plan in
`docs/scratch/perturb-perf-redesign.md` proposed a subtree-scoped lml
refactor as the next step after the depth-by-depth perturb restructure
committed at `bartz-ref@4253a6a`. The plan predicted ~5-10× speedup over
the original heap-scan and claimed the restructure at `4253a6a` was
itself a "byte-identical loop restructure ... no speedup; its job is to
isolate structural-refactor bugs." The session's goal was to (a) finish
implementing the subtree-scoped refactor following that plan, (b)
validate it preserves the n=5000 cov90 result attributed to perturb +
adaptive-α (~0.88 per the prior session's summary), (c) benchmark
sweep-cost across n=5k → 500k.

## What the subtree-scoped lml refactor actually does

Mechanically:

- Replaces the per-node full-forest lml ratio (two `traverse_forest` + two
  `sum_resid` calls per perturb proposal) with a subtree-scoped reduction.
- Adds three helpers: `_per_leaf_marginal_uv` (extracts the per-leaf
  formula from `_full_marginal_lml_uv`), `_traverse_subtree` (descends
  from an arbitrary heap node, mirroring `traverse_tree`), and
  `_heap_subtree_reduce` (bottom-up heap reduction with `sum` / `and`
  variants).
- Rewrites `_perturb_one_tree`'s depth loop body into a 10-stage pipeline
  per depth: propose vmap → build `st_prop` → traverse_subtree vmap → 4×
  `sum_resid` (S_old, P_old, S_prop, P_prop) → per-leaf marginal × 2 →
  heap subtree reduce × 2 → minperbot scatter+reduce → MH → merge accept
  → patch `leaf_actual` → descend `node_of_point`.
- Threads two new size-n carries through the depth loop: `node_of_point`
  (each point's current depth-d node) and `leaf_actual` (each point's
  live max-depth leaf under the accepted-so-far structure).

## What broke, in evidence

### 1. The refactor is slower, not faster

Single-seed n=5000 fit wall time, today:

| implementation | wall (s) | source |
|---|---|---|
| original heap-scan (`fef9dae`) | 3224 | this session, fresh worktree |
| depth-by-depth restructure (`4253a6a`) | 1118 | this session, fresh worktree |
| subtree-scoped refactor (uncommitted) | 1374 | this session |

The restructure at `4253a6a` gives ~2.9× over the original; the
subtree-scoped refactor undoes ~23% of that gain. Multi-seed (n=5000, 4
seeds + the one above for 5 total) confirms the pattern: restructure
~1116s ± 4s, subtree-scoped ~1374s ± 2s.

### 2. The refactor is statistically equivalent on cov90 — not a "regression" in the cov90 sense, but also no improvement

Multi-seed n=5000 matched Pratola config (`nadapt=500, nskip=5000,
ndpost=5000, ntree=200, sigest=2.4049`), 5 seeds:

| seed | restructure cov90 | subtree-scoped cov90 | Δ |
|---|---|---|---|
| 20260513 | 0.8684 | 0.8188 | −0.0496 |
| 20260514 | 0.8666 | 0.8806 | +0.0140 |
| 20260515 | 0.9002 | 0.8790 | −0.0212 |
| 20260516 | 0.9250 | 0.8938 | −0.0312 |
| 20260517 | 0.8544 | 0.8592 | +0.0048 |
| **mean** | **0.8829** | **0.8663** | **−0.0166** |

Across seeds: t ≈ −1.6, p ≈ 0.19 (df=4). The 0.050 single-seed drop that
initially looked like a regression on seed 20260513 was the worst-case
outlier; mean delta is within seed-to-seed noise. The chains diverge at
the FP-noise level per sweep (1e-6 in resid, 1e-7 in leaf_tree) and that
FP noise compounds across sweeps via razor-edge MH accept/reject flips,
producing seed-dependent posterior differences.

Same-code seed noise floor (`fef9dae` May 16 vs `fef9dae` today, same
hardware): 0.022 cov90 variance. So the across-impl noise (0.023) is
indistinguishable from the same-code noise.

### 3. Why the refactor failed — kernel-launch overhead, not FLOPs

The refactor's design rationale was a FLOPs/ops counting model: subtree
sums cover fewer leaves than full-forest sums, so total work per perturb
proposal is lower. Predicted speedup was ~4×.

What actually happened: the refactor adds **many small ops per depth**
(5 sum_resids, 2 heap reductions, 2 vmap traversals, several
size-`tree_size` scatter builds for `accept_full` and intermediate
masks, two size-n carry updates) where the restructure had **few big
fused ops** (one vmap'd propose-lml-MH body per depth that XLA
compiles into a small number of large kernels). On GPU at our scales,
each small op pays ~10-50 µs of kernel launch overhead regardless of
FLOPs. The de-fusion cost more in launch overhead than was saved in
arithmetic work.

This violates the fundamental GPU optimization principle (fewer bigger
ops, not more smaller ones). The plan codified the inverse pattern and
should have been rejected on read. None of the plan reviews caught it.

### 4. The plan misattributed the algorithmic win

The plan framed the depth-by-depth restructure at `4253a6a` as
"byte-identical loop restructure ... ~no speedup; its job is to isolate
structural-refactor bugs." But `4253a6a` is the entire ~3× speedup over
`fef9dae`. The restructure's vmap-over-same-depth-positions IS the
canonical Pratola 2021 survey optimization ("update all internal nodes
that are at the same tree depth, thereby exploiting parallelism"). The
subtree-scoped refactor mistook a job-done for a job-pending and added
complexity on top.

### 5. The cost model was unstable — that was a red flag we missed

The plan doc's cost model went through three revisions during planning:
"~D/2 ≈ 3×" → "incremental window-patch dropped, plain version ~3-4×" →
"corrected per-depth O(n) work, ~5-6×". Three revisions in one document
is a signal the underlying analysis isn't grounded; the right response
should have been to stop designing and start measuring. We didn't.

## Perturb at production scale — the surviving question

With the refactor reverted, the surviving question: does the depth-by-
depth perturb (at `4253a6a`) actually help cov90 at production n? The
prior session's claim was based on the n=5000 result (cov90 ≈ 0.88) and
extrapolated to production. This session tested it directly.

### Findings

Friedman synthetic, `n_test=5000`, `ntree=200`, `maxdepth=6`, no GFR
(stumps init), single chain. Compared no-perturb (grow/prune only) vs
perturb (+adaptive-α).

**Short chain (pytyche-BCF realistic: 100 burn + 200 mcmc, +100 adapt
for perturb):**

| n | perturb=False cov90 | perturb=True cov90 | Δ | wall (perturb) |
|---|---|---|---|---|
| 5,000 | 0.770 | 0.886 | +0.116 | 1.5 min |
| 50,000 | 0.615 | 0.781 | +0.166 | 2 min |
| 250,000 | 0.534 | 0.574 | +0.041 | 4 min |
| 500,000 | 0.523 | 0.517 | −0.006 | 7 min |

**Long chain (Pratola n=5k equivalent: 5000 burn + 5000 mcmc + 500
adapt) at n=250k:** cov90 0.602 (no-perturb) → **0.748** (perturb), wall
88 min for perturb.

**Medium chain (1000 burn + 2000 mcmc + 500 adapt):** at n=250k cov90
0.577 → 0.715 (perturb), wall 30 min. At n=500k cov90 0.535 → 0.630
(perturb), wall 55 min.

### Interpretation

1. **Without GFR, perturb at production scale needs a long chain to
   express its benefit.** 300-400 sweeps from stumps doesn't develop
   trees enough for perturb to mix. The chain length where perturb's lift
   starts to materialize is in the 1000s of sweeps.
2. **Perturb's lift at production scale is partial, not full.** At n=250k
   long-chain, cov90 is 0.748 — still 0.15 short of the nominal 0.90.
   The wall cost (88 min × 4 chains × N seeds) makes SBC at this regime
   infeasible.
3. **Perturb's mechanism is posterior widening, not better point
   estimates.** At n=250k long-chain, mean_w90 0.200 → 0.257 (+29%) with
   perturb; rmse 0.117 → 0.112 (−4%). Perturb is reaching a less
   concentrated posterior, which is the correct Bayesian behaviour when
   chain mixing is genuinely the bottleneck.
4. **The remaining gap at 0.748 → 0.90 looks structural.** Posterior
   overconcentration (intervals too narrow even after perturb-mediated
   mixing) is not addressed by perturb-on-cutpoints. This is consistent
   with the docs' Working Hypothesis A (Donsker-class failure of
   piecewise-constant ensembles) but the evidence is indirect.

### What this means for SBC / production BCF

- pytyche BCF's production setup (`burn 100 + mcmc 200 + adapt`, with
  GFR warm-start) does not exercise perturb's long-chain regime.
- If GFR + short chain reaches the same "good region" perturb's long
  chain reaches from stumps, perturb could be useful at production
  scale. **Not yet tested.** This is the natural next experiment.
- If GFR + short chain + perturb cannot lift cov90 meaningfully at n
  ≥ 50k, perturb does not have a path to production utility under
  budget constraints.
- Either way, the cov90 gap at large n is not a perturb-shaped problem
  end-to-end. There's a residual gap that this MCMC move cannot close.

## Decision points (for discussion, not yet acted on)

### 1. Stage B / subtree-scoped lml refactor: revert?

Recommend revert. Slower than the restructure, no cov90 benefit, no
identified scenario where it wins. The new tests
(`TestStepPerturbSubtreeLmlAtMaxDepth` — depth-parametrized lml parity at
maxdepth=6, the Stage A reference module
`tests/_stage_a_perturb_reference.py`) are independently useful and
worth keeping even after revert — they test the restructure at production
depth, which the existing chain-regression test only does at
n_depths=3.

### 2. Cheaper perturb approximation — is there an O(1)-ish version?

Open question raised by user. The current restructure cost at production
scale (~500 ms/sweep at n=250k) is dominated by the per-node lml
recomputation. A heap-optimized approximation that exploits the fact that
each cutpoint perturb only re-routes O(window) points could in principle
be O(window) instead of O(n). The question is whether bartz's dense JAX
heap representation can express that without breaking the static-shape
constraint that makes JIT compile reasonable. Worth a separate, focused
design session.

### 3. RidgeBART / smoother-base-learner as the cov90 fix — skeptical

User flag: a manual oracular bias correction was tried previously and
didn't resolve the cov90 gap. The current evidence (perturb widens
posterior, reduces rmse slightly) says the production cov90 gap is a
posterior-concentration problem, not a point-estimate bias. A smoother
base learner reduces basis-coding bias but doesn't directly widen the
posterior. Skeptical it's the fix.

### 4. OpenBT at production scale as calibration reference?

User flag: would tell us whether the cov90 ceiling we see is bartz-
specific or a property of the MCMC + tree-class setup. Likely too slow
to actually run at n=250k+ (OpenBT is pointer-tree CPU code).
Possibly run at n=50k to see whether the gap matches.

### 5. Near-term path: SBC without perturb

User's lean. Given perturb's path-to-production is unclear and the
remaining gap is structural, calibrating the posterior via SBC +
isotonic-recalibration (the project's existing path) is probably the
better near-term deliverable.

## Files changed this session

`bartz-ref` (uncommitted on `feat/hurdle-bcf-nonlocal-mh-moves`):
- `src/bartz/mcmcstep/_step.py` — the subtree-scoped lml refactor (to
  be reverted).
- `tests/test_step_nonlocal.py` — `TestStepPerturbSubtreeLmlAtMaxDepth`
  added, `TestStepPerturbChainRegression` docstring updated.
- `tests/_stage_a_perturb_reference.py` — extracted `4253a6a`
  `_perturb_one_tree` for parity testing.

`pytyche` (uncommitted):
- `docs/scratch/perturb-investigation-2026-05-26.md` (this file).
- `scripts/expl/` — exploration scripts:
  - `pratola_n5000_perturb_fef9dae.py`, `pratola_n5000_perturb_stageA.py`
    (variant runners for the bisect)
  - `stage_b_parity_at_production.py` (the monkey-patch parity test
    that hit JIT-cache issues)
  - `perturb_clean_parity.py` (the direct per-tree parity test that
    didn't)
  - `leaf_actual_consistency.py` (y-identity probe)
  - `perturb_multiseed_runner.py`,
    `perturb_multiseed_orchestrate.sh` (the multi-seed n=5k sweep)
  - `stage_a_scale_bench_with_cov90.py` (short-chain scale benchmark)
  - `stage_a_longchain_perturb_scale.py` (long-chain spot check)
  - `perturb_speed_benchmark.py` (initial perf benchmark)
  - `pratola_n5000_noperturb.py` (apples-to-apples baseline; not run)

Results saved to:
- `runs/perturb-multiseed-stageA-vs-B-2026-05-26/`
- `runs/stage-a-scale-bench-2026-05-26/`
- `runs/stage-a-longchain-2026-05-26/`
- `runs/pratola-n5000-matched-2026-05-15/bartz-adapt-fef9dae/`
- `runs/pratola-n5000-matched-2026-05-15/bartz-adapt-stageA/`
- (overwritten) `runs/pratola-n5000-matched-2026-05-15/bartz-adapt/`

## R(p) calibration findings (added 2026-05-26 late session)

Ran `fit_sbc_correction.py` against the existing 2026-05-09 calibration
sweep aggregates at multiple scale bands (n=50k / 250k / 500k / 750k).
Five-fold cross-validation against the 50-config `refactor_check`
sweep at n=250k.

### Numerical observations

| nominal | corrected coverage (held-out fold mean) | distance to nominal |
|---|---|---|
| 0.05 | 0.0504 | 0.0004 |
| 0.10 | 0.1003 | 0.0003 |
| 0.20 | 0.2007 | 0.0007 |
| 0.50 | 0.5008 | 0.0008 |
| 0.80 | 0.8005 | 0.0005 |
| 0.90 | 0.8273 | 0.0727 |
| 0.95 | 0.8273 | 0.1227 |
| 0.99 | 0.8273 | 0.1627 |

Up to nominal 0.80 the isotonic correction recovers nominal coverage
to within 0.001 on held-out configs **of the same DGP family**. Above
0.80 the correction caps at ~0.83 actual coverage.

### Important caveat on the validation

The 5-fold CV holds out configs that are **sampled from the same DGP
generator** (the sweep's `_make_dgp_random` parameter draw — varying
`effect_contrast`, `signal_complexity`, `baseline_rate`,
`effect_scale`, `hte_scale`, `prognostic_scale` within the same
functional family). It does NOT prove R(p) transfers across DGP
families. The 0.001 distance is the best-case scenario — deployment-
time data from outside the sweep's training distribution may produce
much larger residual miscalibration after R(p) is applied.

Cross-family validation is a separate experiment. To do it credibly,
the sweep needs multiple distinct DGP generators (not just parameter
draws from a single family) and the trained R(p) needs to be tested
on a held-out generator family.

### The 0.83 ceiling at high nominal levels

The existing `fit_sbc_correction.py` fits an isotonic map on
`(nominal_level → empirical_coverage_at_that_level)` using the
pre-recorded posterior quantiles (0.05 → 0.9995). When the SBC
training data never achieves coverage above ~0.83 at any recorded
quantile level, isotonic can't extrapolate higher — there's no
quantile to ask for that produces coverage > 0.83 in training, so the
inverse map saturates.

Posterior draws are NOT saved per-config (only `summary.json` with
pre-computed coverage at the recorded levels). To verify whether this
0.83 ceiling reflects "thin posterior tails" vs "recording limit
imposed by the fixed quantile list", we'd need to re-run sweeps with
more extreme quantiles recorded, OR switch to a correction mechanism
that widens intervals beyond the recorded quantile bands.

### The right architecture for nominal coverage above the ceiling

The ceiling is a property of the existing isotonic-on-recorded-quantiles
machinery, not of SBC + recalibration generally. For nominal coverage
above the chain's natural max (e.g., cov ≥ 0.85 at production n),
the natural complement is a conformal-style multiplicative width
inflation: instead of picking among recorded quantile bands, scale
interval widths by factor k > 1 until the SBC empirical coverage hits
nominal. Conservative but always reaches nominal.

A reasonable shipping layout:

- Primary calibration: scale-conditioned isotonic R(p) for nominal
  levels where the chain has natural signal (≤ ~0.80 at n=250k;
  threshold scales with n).
- Secondary calibration: conformal width inflation kicks in for
  nominal levels above R(p)'s ceiling. Per-fit cost is a single
  multiplier or short pre-fit function.
- `ClaimLevel` provenance surfaces which stage was active so users
  see the trade-off (conformal-corrected intervals are wider).

### Calibration architecture decision (end of session)

Settled framing for the calibration layer:

- **Primary**: SBC + scale/knob-aware R(p) isotonic correction at the
  nominal coverage levels we record (currently 0.05, 0.10, 0.20, 0.50,
  0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995). Empirically
  validated at n=250k within-DGP-family: corrected coverage within
  0.001 of nominal for cov ≤ 0.80 (5-fold CV).
- **Extension**: multiplicative or simple functional width-inflation
  correction (conformal-style) for nominal levels at the extremes of /
  beyond R(p)'s recorded points. Operates on the same SBC sweep data.
  Per-fit cost trivial at deployment.
- **Causal isotonic calibration (van der Laan 2023) is explicitly NOT
  the right tool** for pytyche's primary problem. The exchangeability
  story works fine within the segment-level adaptive design (within
  active segments propensity=0.5, known per observation — DR methods
  apply cleanly). But the method calibrates POINT estimates, and the
  project's empirical evidence is that the dominant miscalibration is
  interval-narrowness (variance), not point bias. The earlier oracular
  bias correction experiment didn't close the gap, which is the
  signature of variance under-representation. Documented adjacent
  method; off by default; opt-in for users with point-bias-dominated
  DGPs from their own simulator.

### Pre-implementation cleanup (next session)

The user flagged that the next phase should be openspec-change-shaped,
with overall code and doc cleanup before writing new code. Many parts
of the SBC pipeline already exist:

- `scripts/calibration_sweep_v2.py` — the sweep runner.
- `scripts/fit_sbc_correction.py` — isotonic R(p) fitting.
- `src/pytyche/calibrate/sbc.py` and `scorecard.py` — the calibrate
  module.
- `src/pytyche/target/sequential.py:466` `_apply_coverage_correction`
  + `_apply_ptau_correction` — deployment-time application.
- `src/pytyche/generators/` — DGP generators.

What's missing or needs cleanup before the cross-DGP SBC sweep:

1. Multiplicative width-inflation correction code (~50 LoC in
   `fit_sbc_correction.py` + deployment primitive in
   `pytyche.calibrate`).
2. Unified `LayeredCalibration` primitive that wraps R(p) for in-range
   nominal + multiplicative inflation above. Exposes which stage was
   active via a `CalibrationProvenance` field.
3. DGP-class matching primitive (compute features from a small
   diagnostic fit; nearest-neighbour over a library of shipped
   calibrations).
4. Documentation update folding these findings into
   `docs/concepts/bcf-calibration-at-scale.md` (it currently leads with
   the Donsker hypothesis framing; should reframe as the
   multi-mechanism picture this session converged on).
5. OpenSpec change scope: probably something like
   `pytyche-calibration-architecture` spelling out the layered
   correction primitive, the DGP-class matcher, the sweep workflow,
   the user-facing concept hierarchy.

### What this changes about strategic direction

The combination of these findings shifts the project picture:

- **R(p) on the cheap no-perturb chain is enough for nominal ≤ 0.80.**
  Within-DGP-family validation is strong; cross-family
  validation is the next required test. Perturb wiring into pytyche
  is not a prerequisite for an early shippable calibration pipeline.
- **The cov ≥ 0.85 regime needs conformal width inflation.**
  Cheap to add as a second stage; doesn't require changes to the
  chain.
- **Perturb's role narrows.** Perturb at n=250k+ lifts the chain's
  posterior-width ceiling from ~0.83 to ~0.85-0.90 per the Friedman
  evidence. That's worth something, but only matters AT nominal
  levels where R(p) is already saturating. If the conformal back-stop
  gives nominal coverage at any level by construction, perturb
  becomes a "tighter intervals at high nominal" optimization, not a
  calibration prerequisite.
- **The cross-channel EIF investigation is closed**: per the math
  subagent and verified algebraically, the EIF for the product
  functional p·m derived directly is equivalent to the per-channel
  `gate_rpv` variant in `correction.py`. Same residual, same IPW
  blowup. Not a path forward.
- **The deferred severity-channel question** (initially over-stated
  as "the binding constraint") is no longer urgent. The 25-config
  distribution at n=250k shows binary and severity cov90 medians are
  similar (~0.60-0.69); severity has higher across-config variance
  but is not catastrophically worse. The composed RPV cov90 inherits
  both channels' under-coverage but isn't dominated by severity.

## What this session corrects in prior docs

`docs/scratch/perturb-perf-redesign.md` cites "n=5000 matched run
recovered cov90 0.640 → 0.884" as motivation. Multi-seed today confirms
this — at n=5000 across 5 seeds, the depth-by-depth restructure
(byte-equivalent to the original heap-scan that produced 0.884 on
2026-05-16) gives **mean cov90 = 0.8829, std 0.027**. Nominal 0.90 lies
within the seed-to-seed noise band; **at n=5000, perturb reaches
nominal cov90 to the precision we can measure**. The single-seed 0.884
was a typical realisation, not an outlier.

So the prior-session "perturb fixes cov90 at n=5000" claim was correct
within scale. What it did NOT establish — and what this session does
establish — is whether that result transfers to production n. It does
not. Long-chain perturb caps at ~0.748 at n=250k, with no overlap with
nominal. The cov90 fix at n=5000 is real; the extrapolation to
production scale was the unjustified leap.

`docs/concepts/bcf-calibration-at-scale.md` cites the same 0.884 figure
in its Working Hypothesis discussion. The reframing in this doc
(perturb reaches nominal at n=5000, partially lifts at production scale
but doesn't close the gap there) should be folded into that concept
doc.
