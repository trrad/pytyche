# Joint Hurdle BCF: Research Notes

Research findings from the BCF spike (feat/bcf-spike, March 2026) on extending
BCF to handle zero-inflated revenue outcomes via shared hurdle tree structure.

## Problem Statement

E-commerce revenue per visitor (RPV) has a zero-inflated semicontinuous
distribution: most visitors don't convert (revenue=0), converters have
right-skewed positive revenue. Standard BCF assumes Gaussian or probit
likelihoods — neither handles this structure.

The spike's independent decomposition (binary BCF for conversion + continuous
BCF for log-severity, composed post hoc) works but loses power:
- Severity model only sees converters (~25-35% of data)
- Errors compound during RPV composition (p1*m1 - p0*m0)
- No shared tree structure between components

Empirical result (test_rpv_group_recovery.py, n=2000, sigma=1.0):
- Per-visitor RPV RMSE: 6.31
- Group-level RPV RMSE: 4.27 (1.5x improvement from averaging)
- Sign accuracy: 4/4, rank correlation: 0.80

## Proposed Approach: Shared Hurdle Leaf BCF

Each leaf node simultaneously estimates both conversion probability and
severity parameters. Splits evaluated against the joint hurdle likelihood.

Architecture:
```
mu_forest: 200 hurdle-leaf trees (prognostic conversion + severity, shared splits)
tau_forest: 50 hurdle-leaf trees (treatment conversion + severity, shared splits)
```

Within each forest, tree structure is shared across hurdle components. Between
forests (mu vs tau), tree structure is independent — this is standard BCF
design because prognostic structure and treatment effect structure are
typically different functions of covariates.

## Key Prior Art

### Linero, Sinha & Lipsitz (2020) — THE critical reference

**"Semiparametric Mixed-Scale Models Using Shared Bayesian Forests"**
Biometrics 76(1), 131-144. arXiv: [1809.08521](https://arxiv.org/abs/1809.08521)

Implements exactly the shared-tree hurdle mechanism: single BART ensemble where
all trees shared across binary (probit) + continuous (Gamma/LogNormal)
components. Each leaf produces parameters for both components. Splits evaluated
against joint integrated likelihood.

Applied to healthcare expenditure data (MEPS) — same zero-inflated
semicontinuous structure as e-commerce revenue.

Key finding: sharing trees "often very beneficial, particularly in sparse
high-dimensional problems in which variable selection must be conducted."

**Code:** [github.com/theodds/SharedForestPaper](https://github.com/theodds/SharedForestPaper)
- `SharedForest` package: heteroscedastic normal/probit
- `GammaForest` package: gamma/probit
Both implement shared-tree hurdle models. This is the implementation reference
for building the hurdle leaf model in StochTree.

### Hahn, Murray & Carvalho (2020) — BCF

**"Bayesian Regression Tree Models for Causal Inference"**
Bayesian Analysis 15(3), 965-1056. arXiv: [1706.09523](https://arxiv.org/abs/1706.09523)

The BCF paper. Introduces mu/tau decomposition with regularization-induced
confounding (RIC) protection. See "BCF vs BART Primer" section below.

### McJames, Parnell, Goh & O'Shea (2025) — Multivariate BCF

**"Bayesian Causal Forests for Multivariate Outcomes"**
JRSS-A 188(2), 428+. arXiv: [2303.04874](https://arxiv.org/abs/2303.04874)

Extends BCF to multiple correlated continuous outcomes with shared tree
structure across outcome dimensions. Demonstrates feasibility of shared-tree
BCF across outcomes, but limited to MVN — no mixed outcome types.

### Chiroque-Solano et al. (2025) — HOBZ-BART

**"BART for zero-and-one inflated data for Predicting ITE in Alcohol Use Disorder"**
arXiv: [2507.19848](https://arxiv.org/abs/2507.19848), July 2025

Extends Linero's shared-forest to 3-component sequential hurdle (zero/Beta/one).
Uses PITE (predicted individual treatment effects), NOT BCF causal structure.
No mu/tau decomposition. More exotic than needed for our case.

### Oganisian, Mitra & Roy (2021) — BNP causal + zero-inflated

**"A BNP Model for Zero-Inflated Outcomes: Prediction, Clustering, and Causal Estimation"**
Biometrics 77(1), 125-135. arXiv: [1810.09494](https://arxiv.org/abs/1810.09494)

Dirichlet Process mixture approach (not tree-based). Same problem, different method.

### Kim, Li, Xu & Liao (2024)

**"BNP Model for HTE With Zero-Inflated Data"**
Statistics in Medicine. DOI: 10.1002/sim.10266

Enriched DP mixture for heterogeneous treatment effects on zero-inflated
outcomes. Decomposes into overall CATE + effect on zero-probability.
DP mixtures, not trees.

### Gubela, Lessmann & Jaroszewicz (2020) — Revenue uplift

**"Response Transformation and Profit Decomposition for Revenue Uplift Modeling"**
EJOR 283(2), 647-661. arXiv: [1911.08729](https://arxiv.org/abs/1911.08729)

Two-stage meta-learner approach to revenue uplift. Frequentist, not Bayesian.
Addresses same business problem from marketing/operations research angle.

### Hitsch, Misra & Zhang (2024) — HTE targeting framework

**"Heterogeneous Treatment Effects and Optimal Targeting Policy Evaluation"**
QME 22(2), 115-168.

Canonical marketing-science framing for HTE-based targeting. Off-the-shelf
methods on continuous outcomes. No hurdle decomposition.

## Novelty Assessment

| Component | Prior art? |
|---|---|
| Shared hurdle trees in BART | Linero et al. 2020 |
| BCF mu/tau causal decomposition | Hahn et al. 2020 |
| Multivariate BCF across outcomes | McJames et al. 2025 (MVN only) |
| BNP causal + zero-inflated | Oganisian 2021, Kim 2024 (DP, not trees) |
| **Shared hurdle + BCF causal** | **Unpublished** |

The triple intersection (shared hurdle leaves + BCF mu/tau + e-commerce
application) hasn't been published. But the statistical innovation is
compositional — "Linero (2020) applied to BCF."

## Publication Strategy

**Strongest angle: applied paper in marketing journal.**
- Marketing Science, QME, Journal of Marketing Research
- Pitch: decomposition of RPV treatment effects into conversion vs severity
  channels, heterogeneously by customer features
- Nobody in marketing literature has done this
- Needs: real e-commerce data, not just simulations

**Viable: applied ML venue.**
- KDD Applied Data Science, WWW
- Pitch: end-to-end experimentation platform with hurdle BCF + synthetic
  calibration framework
- Needs: production deployment evidence

**Weak: pure methods venue.**
- Bayesian Analysis, JMLR — compositional contribution unlikely to clear bar

## Implementation Path

### Phase 1: Port to StochTree (no C++ changes)
Replicate current independent decomposition using StochTree's prototype
interface. Faster XBART sampler should improve ESS/mixing (fixing CI coverage
problems from PyMC-BART's PGBART). Validate against spike results.

### Phase 2: Joint hurdle leaf model (C++ work, ~250 lines)
Build HurdleSuffStat + HurdleLeafModel in StochTree C++ core using Linero's
SharedForest as the reference implementation. Register in ModelType variant.
Key design: probit binary component via Albert-Chib data augmentation (see
StochTree's CloglogOrdinalLeafModel for the auxiliary data pattern).

### Phase 3: BCF integration
Wire hurdle leaf model into BCF mu/tau framework via StochTree's prototype
interface. mu-forest gets 200 hurdle-leaf trees, tau-forest gets 50.
Validate on pytyche synthetic test suite.

## Feature Selection for BCF

**BCF inputs: pre-assignment attributes only.** Not as an artificial simplicity
constraint, but because pre-assignment features are the only ones with valid
causal interpretations for HTE discovery.

Valid features (determined before treatment exposure):
- Lifecycle stage, engagement level, LTV tier
- Device type, geographic region, referral source
- Order history, recency, frequency, monetary
- Anything dbt can compute before assignment time

Invalid for BCF (post-treatment / in-session):
- Browsing behavior during the experiment session
- Cart composition, scroll depth, time on page
- Any signal that could be *caused* by the treatment

**Client-side behavioral strategies are treatments, not feature axes.** A
strategy that adapts based on in-session behavior is just a treatment arm —
BCF estimates its effect and discovers who responds to it using pre-assignment
features. The strategy's internal targeting logic is opaque to analysis.

**BCF's role is discovery, not execution.** BCF discovers the heterogeneous
causal structure. A downstream policy tree (depth-constrained, interpretable)
distills BCF's continuous tau(X) into actionable targeting rules. The operator
decides how to operationalize the findings — BCF doesn't directly parameterize
targeting strategies.

**Regularization handles dimensionality.** BCF's tau prior (50 trees, shrunk
toward homogeneity) is the Bayesian analogue of the CoreVision "max depth 3"
constraint, but works implicitly across the ensemble rather than as an explicit
depth limit. Feed all valid pre-assignment features; let the model's
regularization handle variable selection.

**Exploration fractions are deployment safety, not discovery.** The epsilon-greedy
mode in strategy arms is for ramping/de-risking, not for generating discovery
data. Discovery comes from static arms with clean randomization.

## StochTree Implementation Notes

- BCF is NOT a C++ primitive — mu/tau orchestrated at Python/R level
- Each forest gets its own ForestSampler, ForestContainer, ForestModelConfig
- Sharing between mu/tau happens through the residual (backfitting)
- Custom leaf models require: SuffStat class + LeafModel class + ModelType enum
  entry + variant registration + factory function update
- CloglogOrdinalSuffStat demonstrates auxiliary data pattern for data
  augmentation (latent variables stored via ForestDataset)
- See: https://stochtree.ai/development/new-models.html
