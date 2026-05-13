# BCF Coverage Investigation — Session 2026-05-12

In-progress investigation of BCF posterior credible-interval undercoverage at large n. This doc captures the empirical state of the investigation, the mechanism candidates considered, what's been ruled in/out, and the open next steps. Treat as a living scratch — not a settled finding.

## TL;DR

- **BCF tau-forest credible intervals systematically undercover at large n**, especially for high-heterogeneity DGPs. This is a known unsolved problem in the BCF literature, not pytyche-specific.
- **Prior+T staircase** (T_tau=50→200, depth prior 0.75/3.0→0.99/1.5) **closes the gap for low-heterogeneity DGPs** but **saturates around cov90 ≈ 0.55-0.66** on high-heterogeneity DGPs at our scales. Best-stack effect is **width inflation, not bias reduction**.
- **Oracle per-leaf bias correction does not improve coverage** (replicated this session at 3 configs + prior 10 configs). The empirical signature is **posterior narrowness**, not posterior misplacement — bias correction shifts the mean toward truth but the now-centered narrow CI fails to contain truth.
- **PGBART (Lakshminarayanan 2015) on Pratola's Friedman replicates the kernel-narrowness mechanism**: 5.5× wider posteriors than grow/prune, +0.16 cov90 (0.64 → 0.80), 22× longer wallclock single-threaded NumPy.
- **Direction**: rotation in bartz, on Pratola Friedman first, then on regression version of our DGPs, then port to BCF.
- **Caveat**: pymc-bart's PGBART uses batch=0.1 by default (updates 10% of trees per step) — may bias the 5.5× width measurement. Re-running at batch=1.0 to confirm.

## Working hypothesis at end of session

The under-coverage we observe in BCF at large n is consistent with **posterior narrowness driven by sampler under-exploration of the topology mode space**, in the regime Pratola (2016) identified as "sharp likelihood relative to prior." Multiple mechanism candidates are theoretically active simultaneously; the lit review establishes that this failure pattern is general to nonparametric Bayesian tree ensembles (not BCF-specific) and that the literature's standard fix is post-hoc wrapping (conformal / SBC recalibration) rather than mechanism-level correction.

The **untested mechanism-level intervention** is a non-local MCMC kernel (rotation or perturb-CV per Pratola 2016; PGBART per Lakshminarayanan 2015). Rotation has the strongest empirical anchor for our regime — Pratola Friedman m=200 BART at σ²=0.1 shows 53% → 96% cov90 with rotation. The mechanism-distinct alternative is post-hoc wrapping, which the literature supports but does not provide a conditional-coverage guarantee (only marginal).

## Empirical results from this session

### Lever sweep (inv1 + inv2 + 4 of inv3 at default-vs-relaxed-vs-even-looser prior × T=50/200 × n=250k/500k/750k, 3 paired DGPs)

DGP characteristics (from monitor output):
- DGP 0: 6clust pos=0.39 eff=2.42, true_spread=13.2 (high heterogeneity)
- DGP 1: 8clust pos=0.27 eff=0.45, true_spread=0.79
- DGP 2: 6clust pos=0.12 eff=0.45, true_spread=1.39

cov90 panel:

| DGP | n | T=50 default | T=200 default | T=200 relaxed | T=200 even-looser |
|-----|------|--------------|---------------|---------------|-------------------|
| 0   | 250k | 0.504 | 0.581 | 0.649 | **0.662** |
| 0   | 500k | 0.434 | 0.497 | 0.541 | **0.582** |
| 0   | 750k | 0.415 | 0.453 | 0.508 | (not run) |
| 1   | 250k | 0.678 | 0.924 | 0.970 | 0.974 |
| 1   | 500k | 0.542 | 0.863 | 0.918 | (not run) |
| 1   | 750k | 0.573 | 0.754 | 0.878 | (not run) |
| 2   | 250k | 0.836 | 0.964 | 0.969 | 0.974 |
| 2   | 500k | 0.688 | 0.921 | 0.951 | (not run) |
| 2   | 750k | 0.661 | 0.890 | 0.936 | (not run) |

Key observations:
- The prior+T staircase **fully closes the gap for DGPs 1-2** (cov90 ≥ 0.92 at relaxed/T=200 across all scales).
- The prior+T staircase **saturates short of nominal for DGP 0** (best cell: 0.66 at 250k, 0.58 at 500k, drops further with n).
- Per-DGP variance dominates the lever effect (T=50→T=200 at 250k: +0.077 / +0.246 / +0.128 across DGPs).
- All lever effects operate **through width**, not bias: bias stays essentially constant across cells; post_width inflates by 2-3× per lever; RMSE slightly worsens; coverage tracks width.

### Oracle bias correction (3 configs at T=200/0.95/2.0, n=250k, NG path)

| Method               | mean cov90 | mean RMSE |
|----------------------|------------|-----------|
| Uncorrected          | 0.702      | 154.6     |
| dtree3-constant      | 0.644      | 143.6     |
| dtree4-constant      | 0.654      | 135.8     |
| dtree4-linear        | 0.596      | 121.8     |
| dtree6-fine          | 0.631      | 122.6     |

**Direction is unambiguous: oracle per-leaf bias correction reduces RMSE but reduces coverage.** Replicates the doc's prior 10-config finding. Mechanism: shifting the mean toward truth doesn't widen the (still-narrow) posterior; the now-centered narrow CI is less likely to contain truth than the offset wider CI was.

### Pratola Friedman replication (n=5000, ntree=200, σ²=0.1, 5000+5000 iters)

| Sampler              | cov90 | mean width | wallclock |
|----------------------|-------|------------|-----------|
| bartz grow/prune     | 0.638 | 0.394      | 78s       |
| pymc-bart PGBART (batch=0.1) | 0.796 | 2.164 | 1738s |

PGBART produces **5.5× wider posteriors** with +0.16 cov90. Direction matches Pratola's claim (53→96 with rotation) but magnitude is smaller. Two factors likely contribute:
1. pymc-bart's PGBART is at batch=0.1 (updates 10% of trees per step) — may not be invariant to the full PG-Gibbs target. Re-running at batch=1.0 to confirm width is robust.
2. PGBART ≠ rotation. PGBART is SMC-based tree proposal; rotation is local-MH structural reorganization. They target related-but-distinct mechanisms.

### Topology mobility diagnostic (from previous session, n=500k default config)

Chains visit only 2-6 distinct topologies per (chain, tree) over 300 iters. Mean run-length on the same topology: 26-54 iters (out of 100 post-burn-in). Transition rate 0.04-0.11. Both mu and tau forests sticky. Cross-config correlation between mobility and cov90 is confounded by DGP heterogeneity — diagnostic gives qualitative evidence of stickiness but no causal evidence stickiness is responsible for under-coverage.

### Pooled historical pw_ts analysis (225 fits across 10 past sweeps)

| n_band | n | mean pw_ts | mean cov90 |
|--------|------|------------|------------|
| <50k        | 13  | 1.21 | 0.84 |
| 100k-250k   | 169 | 0.33 | 0.68 |
| 250k-500k   | 24  | 0.29 | 0.61 |
| 500k-750k   | 19  | 0.24 | 0.61 |

`pw_ts` (post_width / true_spread) shrinks monotonically with n. At <50k the posterior is over-dispersed (pw_ts > 1) and coverage is good. At 750k it captures <25% of truth spread. Lever effects (T=50→200, default→relaxed) approximately double pw_ts but the absolute level remains low.

**Caveat**: pw_ts and cov90 correlate only +0.34 across the pool — not a tight monotonic relationship. Diagnostic panel should include both `pw_ts` and `miscalibration_area`, not just cov90.

## Mechanism candidates — current status

| Mechanism | Status | Evidence |
|-----------|--------|----------|
| Donsker / model-class bias (smooth-leaves fix) | **Wounded.** Oracle test rules out bias as the binding constraint. | 3 configs this session + 10 configs prior, all show oracle bias correction reduces coverage |
| Hurdle-specific (VALOR, shared trees, severity dominance) | **Ruled out as load-bearing.** | Non-hurdle BCF has same problem (Deshpande et al. 2023: median 49% cov on ACIC 2022) |
| Sampler narrowness from local-MH stuck-on-topology | **Open with positive evidence.** | Topology mobility diagnostic shows qualitative stickiness; PGBART vs grow/prune on Friedman shows 5.5× width difference; Pratola 2016 verified replication-ready |
| Prior too tight on depth | **Tested, partial effect.** | Default→relaxed→even-looser gives +0.04-0.08 each step on DGP 0, saturating around 0.66 |
| Tree count too low | **Tested, partial effect, DGP-dependent.** | T=50→200 gives +0.08-0.32 depending on DGP heterogeneity |
| Heavy-tailed severity in BCF | Real but generic, not the root cause | Same problem in non-hurdle BCF |
| BCF basis-coding (h=0.5) amplification | Real but constant offset on n-axis, not binding lever | Unverified, but generic to BCF and doesn't explain large-n pattern uniquely |
| Posterior narrowness in nonparametric Bayes (Knapik-Castillo-Rousseau-Szabó-vdVaart) | **Theoretical underpinning.** | Theory says posterior contraction can outpace bias decay unless prior is undersmoothed; cannot be "fixed in the prior" without sacrificing RMSE |

## Decision tree status

```
Is BCF undercoverage BCF-specific or general?
├── General (literature suggests this, no published large-n CI coverage from any tree-ensemble HTE method)
│   └── Operational fix: post-hoc wrapping (SBC R(p) / conformal CATE)
│       ├── Marginal calibration guaranteed
│       └── Conditional calibration: open methodological gap in field, not pursued here
└── BCF-specific
    └── (untested) GRF disciplining experiment would settle this

What's the mechanism?
├── Bias (Donsker): RULED OUT for binding-mechanism status (oracle test)
├── Posterior narrowness from prior over-shrinkage: PARTIAL (~+0.10 from depth relaxation)
├── Posterior narrowness from sampler under-exploration: OPEN (kernel intervention not yet tested in BCF)
└── Heavy-tailed severity / hurdle composition: minor, not load-bearing

Should we build mechanism-level fixes or accept post-hoc wrapping?
├── Post-hoc wrapping (SBC R(p))
│   ├── Pros: literature-supported, operational, doesn't require mechanism understanding
│   └── Cons: marginal coverage only, doesn't fix conditional calibration
└── Mechanism-level (rotation kernel in BCF)
    ├── Pros: targets root cause if structural mixing is binding; novel research direction (no PG-BCF exists)
    └── Cons: implementation effort; uncertainty about whether the BART-regime result transfers to BCF-at-our-scale
```

## Next steps

### Practical track (the path of least research speculation)
1. **Confirm pymc-bart PGBART width result at batch=1.0** (in progress as of doc write). If 5.5× width holds, the kernel-narrowness mechanism survives the artifact check.
2. **Implement perturb-CV or rotation in bartz** (open question: which first). Rotation has direct Pratola anchor for the BART m=200 σ²=0.1 regime; perturb-CV is cheaper but lacks the same empirical demonstration. Rotation is the more direct path.
3. **Test rotation in bartz on Pratola Friedman** (replicate Pratola's 53→96 in our codebase).
4. **Test rotation in bartz on regression-only version of our DGPs** (bridge step: does it transfer to our data shape?).
5. **Port rotation to BCF (mu and/or tau forests)** if (4) confirms.
6. **Measure cov90 + pw_ts + miscalibration_area** on the production DGPs with rotation enabled.

### Research track (parallel, longer-horizon)
- PG-BCF on GPU: no published implementation; architecturally feasible per the research-agent deep-dive (fixed-depth heap makes stage loop statically bounded, particle axis is natural vmap dimension, bartz's existing scatter-add lifts to the particle dimension). Publishable methods contribution. Path-degeneracy at C=10 is the main empirical risk.
- GRF on our DGPs as outside-disciplining experiment. Settles the BCF-specificity question. R `grf::causal_forest` is mature for n up to 1M; bridge via CSV is straightforward.
- Conformal CATE wrapping as the operational fallback if mechanism-level fixes don't suffice. The literature path is Lei-Candès 2021 / Alaa et al. 2023.

### Documentation track
- `bcf-calibration-at-scale.md` should be revised:
  - The "T³ scaling" claim was falsified in the team's own 2026-03-27 sweep (T=200 didn't deliver the 64× n_critical extension); doc still presents it as confirmed.
  - The Donsker framing should be downgraded from "the established root cause" to "one of several candidate mechanisms, the bias component of which has been empirically wounded by the oracle test."
  - The "longer chains with same kernel give no improvement" inference (line 818) is logically invalid as evidence against sampler narrowness — a stuck kernel stays stuck at any chain length. Per Round-2 reviewer.
  - The "loosening leaf prior is symptomatic" framing should be re-examined — depth-prior loosening is theoretically the same mechanism (width inflation).
- The topology-diagnostics OpenSpec change (currently in flight) should be finalized as **purely additive observability** without claiming the diagnostic settled the Pratola hypothesis question (it didn't — cross-config DGP heterogeneity dominates the mobility correlation with cov90).

## Open questions

1. **Does pymc-bart's batch=0.1 default bias the 5.5× width measurement?** Re-run at batch=1.0 in progress.
2. **Does rotation in bartz reproduce Pratola's 53→96 number?** Untested.
3. **Does any non-BCF tree-ensemble HTE method (GRF, X-learner, conformal CATE) achieve nominal coverage at n=500k on heterogeneous DGPs?** Lit review found no published positive answer; GRF on our DGPs would settle it for our specific case.
4. **What is `pw_ts / cov90` correlation on a controlled-DGP within-cell basis (not pooled across configs)?** Pooled correlation is +0.34, which is weaker than expected. Within-cell may be tighter.
5. **For high-heterogeneity DGP 0, is the residual gap (cov90 ~0.55 at the best stack) closable by ANY of the candidate mechanism levers, or is the conditional-calibration problem fundamentally not solvable in-model?** This is the load-bearing question for whether to pursue mechanism work at all.

## Working principles surfaced this session

- **Don't extrapolate from a single implementation's performance to algorithmic limits.** pymc-bart's 24-min PGBART run is single-threaded NumPy, not a fundamental algorithm bound.
- **Don't echo lit-review claims without independent verification.** "GRF coverage at large n is largely unstudied" was an overstatement.
- **The "is BCF-specific or general" question is settled by running GRF, not by literature.** The literature has the answer ("probably general") but the only directly-comparable large-n empirical datapoint we have is flexBCF, which is BCF.
- **Posterior calibration ≠ frequentist coverage** in framing, but operationally equivalent in our setting (we use simulation truth as the calibration scaffold).
- **Width-inflation is the unifying mechanism** for every viable lever we've tested. Bias-correction levers don't work.

## Calibration notes

Logged in `docs/scratch/claude-estimate-calibration.md`:
- Pattern: extrapolating from non-representative anchor (smoke n=5k for production n=500k GFR cost; reviewer's "GRF unstudied" claim echoed without verification; CPU PGBART runtime extrapolated to algorithmic limit).
- Estimation calibration: dev-effort estimates are unreliable, GPU runtime is bench-based and reliable. The two are different classes; only the former gets logged.

