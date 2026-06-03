---
title: "Severity Channel Calibration in Hurdle BCF at Low Conversion Rates"
review-state: drafting
last-human-review: 2026-06-03
depends-on: []
owner: unowned
quadrant: concept
---

# Severity Channel Calibration in Hurdle BCF at Low Conversion Rates

*Context: see [intended-use](intended-use.md) for the design-target framing every concept doc inherits.*

Research summary from investigation sessions in March-April 2026. Documents
the problem, what we tried, what we learned, and open design questions.

## The System

We run a joint shared-tree Bayesian Causal Forest (BCF) for e-commerce
treatment effect estimation. The model uses a hurdle decomposition:

```
RPV CATE(x) = p1(x) * sev1(x) - p0(x) * sev0(x)
```

Where:
- `p0/p1 = P(convert | control/treated)` — binary channel, probit model
- `sev0/sev1 = E[revenue | convert, control/treated]` — severity channel, log-normal

Both channels share the same tree structure (Linero et al. 2020 shared
Bayesian forests). Each tree has separate leaf values per channel: `alpha`
(conversion) and `beta` (severity), plus per-leaf precision multipliers
`gamma` for heteroscedastic severity. Trees are grown using joint marginal
likelihood across both channels.

The composed RPV CATE feeds into a sequential targeting pipeline: a shallow
policy tree (depth 3, ~8 segments) identifies coarse visitor groups, and
Thompson sampling allocates traffic across segments.

Implementation: custom JAX/bartz GPU BCF sampler (`gpu_bcf.py`, ~3500 lines).

## The Problem (Original Framing — Superseded)

**Note:** The original framing below describes the severity channel as
"catastrophically miscalibrated" while binary was "well-calibrated." This
was incorrect — see **Corrected Finding** section at the end of this
document. All channels are equally miscalibrated at the individual level.
The apparent discrepancy was a measurement artifact from comparing
segment-level binary coverage against individual-level severity coverage.

### Empirical results at 250k visitors, 5% conversion rate

All results use the same 3 DGP seeds (from `run_dgp_sweep.py` with
`prognostic_scale > 0`), same depth-relaxed prior (`alpha_tau=0.95`,
`beta_tau=2.0`), 4 chains, 200 burnin + 200 MCMC.

**Channel decomposition at 90% nominal coverage:**

| Configuration | sev0 | sev1 | dp (conv lift) | RPV composed |
|--------------|------|------|----------------|-------------|
| T_tau=50, default (kappa=1) | 0.083 | 0.091 | 0.957 | 0.765 |
| T_tau=75, default | 0.392 | 0.022 | 0.867 | 0.885 |
| T_tau=200, default | 0.333 | 0.132 | 0.982 | 0.932 |
| T_tau=200, freeze_gamma | 0.452 | 0.392 | 1.000 | 0.866 |
| T_tau=200, clamp tau_0=truth | 0.150 | 0.099 | 0.964 | 0.914 |
| T_tau=50, kappa=50 (=T) | 0.046 | 0.010 | 0.940 | 1.000 |
| T_tau=50, Linero kappa + per-forest gamma | 0.025 | 0.004 | 0.974 | 0.887 |

**At 500k visitors (T_tau=200):**

| Channel | Cov90 |
|---------|-------|
| p0 | 0.618 |
| p1 | 0.924 |
| sev0 | 0.272 |
| sev1 | 0.288 |
| RPV | 0.531 |

Key observations:
- Severity coverage is 0.01-0.45 at 90% nominal across ALL configurations
- Binary conversion is well-calibrated (0.87-1.0) with T >= 50
- Severity is broken at every tree count tested (T=50, 75, 200)
- Increasing kappa (severity leaf prior precision) makes severity worse
- Freezing heteroscedastic gamma helps modestly (+0.12 to +0.26)
- Clamping tau_0 to truth makes severity worse
- Composed RPV coverage is much better than individual severity (aggregation helps)

### Previous finding that severity was "well-calibrated"

Earlier work (March 2026, documented in `bcf-calibration-at-scale.md`) found
severity coverage at 0.90 at 90% nominal, while binary was the problem channel.
This was on the old DGP with flat prognostic surfaces (`m0 = constant`). The
DGP was subsequently made more realistic with per-cluster prognostic baselines
and feature-driven severity gradients (`prognostic_scale > 0`,
`max_aov_ratio` clamping). The severity calibration collapse appeared with the
realistic DGP.

## Root Causes Identified

### 1. Data ratio mismatch (fundamental)

With shared trees, both channels use the same tree structure. At 5% conversion:

| | Binary | Severity |
|---|---|---|
| Observations per leaf | n / (T * leaves) | n * conv_rate / (T * leaves) |
| At 250k, T=50, ~6 leaves/tree | ~833 | ~42 |
| At 250k, T=200, ~8 leaves/tree | ~156 | ~8 |

Binary has 20x more data per leaf. The joint marginal likelihood used for
tree structure proposals is dominated by binary (it has 20x more data
contributing to lml_conv vs lml_sev). Tree splits optimize for conversion
prediction, and severity gets whatever partition binary chose.

This is VALOR's "counterfactual gradient collapse" (Guduguntla et al. 2026,
arXiv:2604.02472) translated to the BART setting: the abundant zeros dominate
model structure, preventing the sparse positive-value component from learning
its own heterogeneity.

Additionally, both mu and tau forests have this asymmetry. The mu forest
(T_mu=200) has ~1600 severity leaves for ~12,500 converters — roughly 8
converters per leaf. The mu forest severity posteriors are equally data-starved.

### 2. Kappa (severity leaf prior) doesn't scale with T (implementation bug)

The binary leaf prior precision scales with tree count: `prior_prec = T`
(via `tau_conv = 1/T`). This keeps ensemble prior variance constant.

The severity leaf prior uses a fixed `kappa = 1.0` regardless of T. This
was identified as inconsistent with Linero et al.'s implementation, where
`kappa = k^2 * T / 9` (with default k=2).

However, fixing kappa to scale with T made severity WORSE, not better. At
5% conversion, even moderate kappa (5.6 at T=50) over-regularizes leaves
with only ~42 converters — the prior dominates the data.

The tension: kappa=1 lets sparse leaves learn but ensemble variance grows
with T. kappa=T constrains the ensemble but sparse leaves can't overcome
the prior. No single kappa satisfies both constraints at low conversion.

### 3. Gamma prior over-regularized (implementation issue)

The heteroscedastic gamma prior uses Linero's moment-matching:
`trigamma(a_gamma) = var_tau / T_total`. Our implementation used
`T_total = T_mu + T_tau = 250`, giving `a_gamma ~ 500`. This makes gamma
98%+ prior-dominated — essentially frozen at 1.0.

Per-forest computation (`T_tau = 50` alone, giving `a_gamma ~ 100`) is more
principled but didn't fix the fundamental data starvation.

### 4. GFR-to-MCMC prior inconsistency (implementation issue)

GFR warm-start uses `tau_sev = 1/T` (correctly scaled with tree count).
MCMC switches to `kappa = 1.0` (unscaled). The transition represents a 50x
change in effective prior strength. Secondary to the main issues but
contributes to instability.

## What We Ruled Out

- **tau_0 overestimation**: Clamping to truth made severity worse. The sampled
  tau_0 was actually compensating (being too low, widening CIs).
- **Tree count as primary driver**: Severity is broken at T=50, 75, and 200.
  The problem isn't "too many trees" — it's the shared partition.
- **Smooth leaves / ridgeBART**: The Donsker failure mechanism (Breunig & Yu
  2025) applies to the binary channel's piecewise-constant bias. Binary is
  already fixed by T=200. Smooth leaves would add MORE parameters per leaf,
  worsening severity data starvation.
- **Oracle bias correction**: Post-hoc mean shift can't fix posterior width.
  Confirmed empirically (oracle test sweep, 10 configs).
- **Semiparametric correction (Yiu et al.)**: gate_dp corrects binary
  (already calibrated) and ignores severity (the actual problem). The
  channel correction (ratio EIF) helps RPV somewhat (+0.15 at 500k) but
  can't overcome the fundamental severity miscalibration.

## Composed RPV Coverage vs Individual Channel Coverage

A critical observation: composed RPV segment-level coverage is MUCH better
than individual severity coverage. At 250k with T=200, severity is at 0.13
but composed RPV is at 0.93. Segment-level averaging across 4-8 policy tree
segments (each with thousands of visitors) smooths individual-level
miscalibration.

This matters because the sequential targeting pipeline uses segment-level
RPV GATE posteriors for Thompson sampling and stopping rules — not
individual-level severity posteriors. The practical question is whether
the RPV-composed calibration holds at larger scales (500k+), where we
observed it degrading to 0.53.

## Literature Context

### What exists

- **Linero, Sinha & Lipsitz (2020)**: Shared Bayesian forests for hurdle
  models. Validated at 70-85% participation (medical expenditure). Not
  stress-tested at low participation rates.

- **VALOR (Guduguntla et al. 2026, arXiv:2604.02472)**: Identifies
  "counterfactual gradient collapse" in revenue uplift with >80% zeros.
  Fix: Focal-ZILN loss (down-weights easy zeros) + treatment-gated
  architecture + value-weighted ranking loss. Production at Google, $30M
  annualized lift. Not Bayesian — no calibrated posteriors.

- **hTMLE (Williams et al. 2024, arXiv:2401.04263)**: Two-step TMLE for
  two-part outcomes. Uses severity estimate to improve binary targeting.
  Semiparametric, no posteriors.

- **Huling, Smith & Chen (2021, JASA)**: Two-part ITR with cooperative
  lasso — independent models per component with penalty encouraging
  variable selection agreement. Frequentist.

- **Oganisian et al. (2021)**: BNP (Dirichlet Process) for zero-inflated
  causal outcomes. Near-nominal coverage but doesn't scale past n~thousands.

### What doesn't exist

- BART/BCF calibration for hurdle models at low participation rates
- Shared vs independent tree structure comparison at varying participation
- Principled kappa/prior specification for sparse-data hurdle components
- Any Bayesian method with calibrated posteriors for ZI revenue uplift
  at scale (n > 50k)

Our setting (Bayesian, calibrated posteriors needed for Thompson sampling,
hurdle decomposition, 2-30% conversion, n=50k-1M) sits in a genuine gap.

## Design Options Under Consideration

### Option 1: Fully independent BCF per channel

Two completely separate BCF models:
- Binary BCF: T trees on all n visitors, probit
- Severity BCF: T' trees on n_conv converters, log-normal, T' sized to n_conv
- Compose RPV from posterior draws: `rpv = p1 * sev1 - p0 * sev0`

Each channel gets tree structure sized to its data budget. The composition
happens at the posterior draw level.

**Advantages:**
- Each channel properly sized (severity T' ~ 20-50 for 12.5k converters)
- No cross-channel contamination of tree structure
- Clean implementation — two separate fit calls
- Policy tree / Thompson sampling interface unchanged (same rpv_cate_samples)

**Disadvantages:**
- Loses cross-channel structure learning entirely
- Errors compound in product composition
- No shared variable selection (binary and severity discover features independently)

**Open question:** How much does losing shared structure actually cost at the
policy tree level? The policy tree finds coarse segments (~8 groups) from
posterior mean CATE. If both models produce good point estimates independently,
the ranking should be fine. Cross-channel correlation helps with uncertainty
but washes out at the segment level.

### Option 2: VALOR-inspired focal weighting in shared trees

Keep shared trees but reweight the joint marginal likelihood:
```
lml = lml_conv + w * lml_sev
```
where w > 1 upweights severity's influence on split selection.

**Advantages:**
- Minimal code change (one line in `_log_marginal_hurdle_tree_ng`)
- Preserves shared structure
- Gives severity more voice in tree construction

**Disadvantages:**
- Doesn't fix data starvation in leaves — just changes split selection
- No principled way to set w (conversion-rate dependent? data-adaptive?)
- Severity leaves still have ~42 converters regardless of w

**Open question:** Does better split selection for severity translate to
better severity posteriors? The leaf posterior width depends on data count,
not split quality. Better splits might improve point estimation but not
calibration.

### Option 3: Hybrid — independent trees + post-hoc calibration

Use whatever architecture produces best point estimates (likely independent
trees), then apply channel-specific SBC recalibration for posterior coverage.

Separates "learn structure" from "calibrate uncertainty." The SBC correction
maps nominal → empirical coverage using simulation-based calibration, which
can absorb whatever systematic miscalibration the model produces.

**Advantages:**
- Decouples architecture choice from calibration requirement
- SBC correction is proven and production-viable
- Can swap model internals without changing downstream

**Disadvantages:**
- SBC correction requires large calibration sweeps (hundreds of fits)
- Correction may be scale-dependent (different R(p) at different n)
- Adds operational complexity (maintain correction tables)

### Option 4: Simpler severity model (non-tree)

Binary: BCF (well-calibrated, abundant data)
Severity: parametric or GP model for treatment effects

Rationale: BART's flexibility is wasted with 42 converters per leaf. A
simpler model (linear, low-rank GP, regularized regression) might be better
calibrated and better suited to the data budget.

**Advantages:**
- Model complexity matched to data budget by construction
- Well-understood posterior properties (linear models have exact posteriors)
- Fast (no MCMC for severity)

**Disadvantages:**
- May miss real severity heterogeneity (treatments DO affect AOV)
- Requires choosing the right parametric form
- Loses the nonparametric flexibility that makes BCF attractive

## Key Considerations for Architecture Choice

1. **Both channels have heterogeneous treatment effects.** E-commerce
   experiments commonly show entangled conversion and AOV effects — treatments
   affect both who converts and how much they spend. Any architecture must
   capture heterogeneity in BOTH channels.

2. **The policy tree level is what matters operationally.** The targeting
   pipeline uses coarse segments (~8 groups). Individual-level calibration
   matters less than segment-level RPV GATE calibration. Cross-channel
   correlation washes out at this aggregation level.

3. **Conversion rates vary widely.** Different experiments and product
   categories have 2-30% conversion. The architecture should adapt to the
   participation rate, not be hardcoded for one regime.

4. **Calibrated posteriors are needed.** Thompson sampling and stopping rules
   require posterior draws, not just point estimates. This rules out pure
   frequentist approaches (VALOR, standard uplift models) unless combined
   with Bayesian uncertainty quantification.

5. **Scale matters.** The system runs at 50k-1M cumulative visitors across
   sequential targeting rounds. The architecture must work at these scales
   on GPU (JAX/bartz).

## Corrected Finding (April 2026)

### Equal channel miscalibration at individual level

Per-channel individual-level coverage diagnostics (added to
`bcf_diagnostics.py:compute_slim_diagnostics`) revealed that all channels
are approximately equally miscalibrated at the individual level:

At 250k visitors, 4 chains, T_tau=200, 90% nominal coverage:
- p0: ~0.44
- p1: ~0.44
- sev0: ~0.44
- sev1: ~0.44
- RPV composed: ~0.44

The earlier finding that severity was "catastrophically miscalibrated" while
binary was "well-calibrated" was a measurement artifact. The binary channel
coverage numbers in the original table above measured segment-level
(aggregated) coverage, while severity was measured at the individual level.
Segment-level averaging across thousands of visitors naturally improves
coverage — this applies equally to all channels.

### Root cause: universal BART posterior narrowness at scale

The miscalibration is not channel-specific. It is the well-documented BART
posterior narrowness under large n: the regularization prior (tree depth
penalty, leaf value shrinkage) deliberately narrows posteriors for better
point estimation. This trades calibration for RMSE. The effect grows with n
because the prior stays fixed while the posterior concentrates.

This was already known from the ACIC 2022 competition results (Deshpande
et al. 2023): BCF achieves ~50% coverage at 95% nominal. Our ~0.44 at 90%
is consistent with this.

### Implications

1. **The severity channel is not uniquely broken.** All architectural
   changes motivated by "fixing severity" (independent trees, focal
   weighting, simpler severity models) are solving the wrong problem.

2. **SBC recalibration applies universally.** A single R(p) correction
   trained from DGP sweeps can correct all channels simultaneously.

3. **The design options in this document remain valid** but for a different
   reason: choosing between shared vs. independent trees should be motivated
   by point estimation quality and computational efficiency, not by
   channel-specific calibration differences.

4. **The DGP stress matrix is still needed** — to characterize how
   miscalibration varies with scale, conversion rate, and effect complexity,
   enabling scale-conditioned R(p) correction.

## References

- Linero, Sinha & Lipsitz (2020). Semiparametric mixed-scale models using
  shared Bayesian forests. Biostatistics.
- Guduguntla, Soni & Das (2026). VALOR: Value-Aware Revenue Uplift Modeling.
  arXiv:2604.02472.
- Williams, Liu, Diaz et al. (2024). Two-Step TMLE for Non-Negative Two-Part
  Outcomes. arXiv:2401.04263.
- Huling, Smith & Chen (2021). Two-Part Framework for ITRs from Semicontinuous
  Outcomes. JASA 116(533).
- Breunig, Liu & Yu (2025). RoBART. arXiv:2509.24634.
- Hahn, Murray & Carvalho (2020). BCF. Bayesian Analysis 15(3).
- Oganisian, Mitra & Roy (2021). BNP for Zero-Inflated Outcomes. Biometrics 77(1).
- Yee, Ghosh & Deshpande (2024). ridgeBART. arXiv:2411.07984.
- Deshpande et al. (2023). BCF & ACIC 2022. Observational Studies 9(3).
