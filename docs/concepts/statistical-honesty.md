---
title: "Statistical Honesty"
review-state: drafting
last-human-review: 2026-06-03
depends-on:
  - src/pytyche/contracts.py
owner: unowned
quadrant: concept
---

# Statistical Honesty

*Context: see [intended-use](intended-use.md) for the design-target framing every concept doc inherits.*

How Stoa prevents its experimentation system from fooling itself — at both the algorithmic and operator levels.

---

## Why This Document

The experimentation stack makes promises: "82% chance variant B is better", "returning customers respond 3x more strongly", "expected loss of $0.03/visitor if you ship." These are powerful claims. If the system produces them carelessly — through algorithmic overfitting or operator cherry-picking — they become dangerous. Bad experiment results are worse than no experiment results, because they carry the authority of data.

This document describes the two distinct honesty problems in experimentation, how our statistical methodology addresses each, and how the approach should evolve as the platform matures.

---

## The Two Gardens

Gelman and Loken (2013) described the "garden of forking paths" — the observation that researcher degrees of freedom create multiple-comparison problems even without conscious p-hacking. In an experimentation platform, this garden has two distinct sections:

```
    ┌─────────────────────────────────────────────────────────────┐
    │              THE TWO HONESTY PROBLEMS                       │
    │                                                             │
    │  GARDEN 1: The Algorithm's Paths    GARDEN 2: The Operator  │
    │  ───────────────────────────────    ───────────────────────  │
    │                                                             │
    │  Which features to split on?        Which segments to       │
    │  How deep to grow trees?             examine?               │
    │  How to weight observations?        Which metric to lead    │
    │  Where to place split thresholds?    with?                  │
    │                                     When to declare         │
    │  → The model searches a space of     "enough data"?         │
    │    possible explanations and may    Whether to re-run with  │
    │    overfit its own search.            different parameters?  │
    │                                     How to frame the        │
    │                                      narrative?             │
    │                                                             │
    │                                     → The human selects     │
    │                                       from valid outputs    │
    │                                       and may cherry-pick.  │
    │                                                             │
    │  DIFFERENT PROBLEMS REQUIRE DIFFERENT SOLUTIONS             │
    └─────────────────────────────────────────────────────────────┘
```

Most experimentation platforms conflate these or address only Garden 1. Stoa treats them as distinct problems with distinct solutions.

---

## Garden 1: Algorithmic Honesty

### The Problem

When Tyche discovers heterogeneous treatment effects (HTE), it searches for subgroups that respond differently to treatment. CausalForestDML fits hundreds of trees, each exploring different feature splits. The splits that appear in the final model were *selected* because they produced large apparent effects — but some of that apparent effect is an artifact of the selection process itself.

This is the same problem as running 20 hypothesis tests and celebrating the one that reaches p<0.05. The individual test is valid, but the selection process inflates the false discovery rate.

### Current Approach: Frequentist Forests + Honest Splitting

Following Athey and Imbens (2016), the honest-hte-protocol uses sample splitting:

1. **Discovery split**: Run CausalForestDML to find segment boundaries
2. **Estimation split**: Evaluate those frozen boundaries on held-out data
3. **Selection gap**: Measure the difference between discovery-phase and estimation-phase effects

The split ensures that the data used to *select* segments is independent of the data used to *estimate* their effects. This provides valid frequentist confidence intervals for the group average treatment effects (GATEs).

**Limitation**: Sample splitting halves the effective data for both discovery and estimation. For a store with 10K visitors per experiment, each split gets 5K. Segments within splits may have only hundreds of visitors. The confidence intervals are valid but wide.

### Future Direction: Bayesian Causal Forests

Bayesian Causal Forests (BCF; Hahn, Murray, and Carvalho 2020) solve Garden 1 through a different mechanism: **prior regularization** rather than sample splitting.

BCF separates the model into two components:

```
    BCF DECOMPOSITION
    ═════════════════

    Y(x) = μ(x) + τ(x)·Z + ε

    μ(x) — prognostic forest (250 trees, flexible)
           "What is the baseline outcome for this visitor?"

    τ(x) — treatment effect forest (50 trees, strong shrinkage)
           "How does treatment change the outcome for this visitor?"

    The key: τ gets a MORE REGULARIZING PRIOR than μ.
    Fewer trees, stronger shrinkage toward zero.

    This encodes the correct assumption: treatment effects
    are typically smaller and simpler than baseline variation.
```

The Bayesian prior on the treatment effect forest prevents overfitting by construction. Effects that are merely artifacts of the tree search get shrunk toward zero by the prior. Effects that are genuinely supported by data survive the shrinkage. No sample splitting required — the full dataset is available for both discovery and estimation.

**Practical implications**:
- Full posterior distributions (credible intervals) for CATEs at every observation
- Better small-sample performance (prior regularization is most valuable when data is sparse)
- Shorter, better-calibrated intervals than frequentist honest forests (documented in ACIC 2022 challenge)
- Natural integration with the rest of the Bayesian pipeline (PyMC models, ArviZ diagnostics)

**Implementation approach**: BCF is a modeling pattern (separate, differently-regularized forests for baseline and treatment effect), not a library to import. We build it in PyMC using PyMC-BART, keeping the same inference engine, sampler, and diagnostics as our existing models. This makes extensions (hierarchical pooling, joint outcomes, informed priors) model expansions rather than integration projects. See [statistical-foundations](../reference/statistical-foundations.md) for the BCF lineage and implementation references.

---

## Garden 2: Operator Honesty

### The Problem

Even with perfectly calibrated posteriors, an operator walking through HTE results can cherry-pick:

- Run discovery, see 4 segments, focus on the one with the largest effect
- Ignore segments where effects were null or negative
- Lead with the most impressive metric, downplay guardrail degradation
- Re-run analysis with different parameters until a satisfying story emerges
- Frame results as confirmatory when they were exploratory

BCF handles the algorithm's honesty. It does **not** handle the operator's honesty. The posteriors for each individual segment are valid — but the *selection* of which segments to act on is a separate forking path.

This is not a criticism of operators. It's how human cognition works. Confirmation bias is not a character flaw — it's a feature of pattern-matching minds. The system must account for it structurally.

### Current Approach: The Honest HTE Protocol

The honest-hte-protocol addresses operator honesty through governance machinery:

**Claim-level labeling**: Every analysis output carries one of three claim levels:
- `exploratory` — discovered on full sample, no held-out validation
- `honest_estimate` — discovered on one split, evaluated on another
- `confirmed` — reproduced across independent experiments

**Segment freeze**: In honest mode, segments discovered on the discovery split are frozen. The estimation split evaluates those exact definitions — no iterating, no tweaking boundaries.

**Selection gap measurement**: For each segment, the gap between discovery-phase effect and estimation-phase effect is computed and reported. A large gap signals that the discovery process found something that doesn't replicate — whether due to algorithmic overfitting (Garden 1) or analyst-driven specification search.

**Decision gating**: Only `honest_estimate` or `confirmed` claims are eligible for ship/stop language in the operations dashboard. Exploratory findings inform the next experiment; they don't drive deployment decisions.

### Why This Matters More With Better Models

There is a paradox in improving the CATE estimator:

```
    THE HONESTY PARADOX
    ═══════════════════

    Better CATE estimates (e.g., BCF)
    → More segments look "real" (supported by posteriors)
    → More credible stories to tell
    → More tempting forking paths for operators
    → MORE need for governance, not less
```

A weak CATE estimator produces noisy, obviously uncertain results — operators naturally discount them. A strong estimator produces precise, credible results — operators trust them, including the ones that happen to be the most dramatic. The governance layer must scale with the estimator's power.

### Future Direction: Hierarchical Pooling as Natural Multiplicity Correction

The Bayesian framework offers an elegant long-term solution to the operator's garden: **hierarchical modeling of segment effects**.

Instead of treating each discovered segment's treatment effect as independent:

```
    FLAT (current)                    HIERARCHICAL (future)
    ──────────────                    ─────────────────────

    τ₁ ~ Posterior(data₁)             τ₁ ~ Normal(μ_τ, σ_τ)
    τ₂ ~ Posterior(data₂)             τ₂ ~ Normal(μ_τ, σ_τ)
    τ₃ ~ Posterior(data₃)             τ₃ ~ Normal(μ_τ, σ_τ)
    τ₄ ~ Posterior(data₄)             τ₄ ~ Normal(μ_τ, σ_τ)
                                              ↑        ↑
    Each independent →                Hyperprior pools across
    no multiplicity correction        segments → shrinkage toward
                                      population mean
```

When 4 segments are discovered, the hierarchical model says "these 4 effects are drawn from a common distribution." The segment with a dramatically large effect gets pulled toward the group mean. If the effect is genuinely different, the data overwhelms the prior and the estimate stays large. If it's a fluke amplified by selection, it shrinks.

This is the approach Gelman advocates in BDA3 (Chapter 5) as the Bayesian answer to multiple comparisons: don't correct for multiplicity with penalties — model it with a hierarchical prior.

BCF's architecture naturally supports this extension. The leaf parameters in the treatment effect forest already share a prior; extending to hierarchical pooling across discovered segments is a natural generalization.

---

## The Evolution Path

The statistical honesty infrastructure evolves in three phases:

```
    PHASE 1 (current)                PHASE 2 (BCF)                PHASE 3 (hierarchical)
    ═════════════════                ═════════════                ══════════════════════

    Frequentist CATEs                Bayesian CATEs               Bayesian CATEs
    + honest sample split            + prior regularization        + hierarchical pooling
    + claim-level governance         + claim-level governance      + claim-level governance

    Garden 1: sample split           Garden 1: BCF prior           Garden 1: BCF prior
    Garden 2: governance             Garden 2: governance          Garden 2: governance +
                                                                     hierarchical shrinkage

    Sample split: required           Sample split: optional        Sample split: optional
    for valid CIs                    (governance only)             (governance only)

    Multiplicity: not addressed      Multiplicity: not addressed   Multiplicity: modeled
    (individual segments valid,      (same as Phase 1)             via hyperprior
     selection not corrected)
```

### Estimator-Agnostic Calibration Scaffolding

The calibration infrastructure — sample splitting, calibration records, oracle policy evaluation, and scorecard aggregation — is deliberately estimator-agnostic. The runner orchestrates discovery/estimation splits and decision evaluation without coupling to CausalForestDML or any specific CATE estimator. When BCF replaces CausalForestDML as the discovery engine, the calibration pipeline, governance semantics (`explore` vs `honest_estimate`, claim gating, selection drift measurement), and scorecard format remain unchanged.

### Phase 2 Extensions

BCF also enables natural integration with other statistical improvements:

**Pre-treatment covariates as a structural feature**: Pre-experiment covariates (prior sessions, prior revenue, prior conversion) included in BCF's feature matrix are automatically used by the prognostic forest μ(X) to explain baseline variation. This is a nonlinear generalization of linear outcome-adjustment approaches — the treatment effect forest τ(X) estimates effects on residual variation after accounting for baseline, without the analyst specifying the functional form.

**Joint outcome modeling**: BCF has been extended to multivariate outcomes (JRSS-A, 2025), enabling simultaneous treatment effect estimation across conversion and revenue. This would serve the dual-metric principle by giving operators a joint posterior: P(conversion improves AND revenue improves), P(conversion improves BUT revenue declines, i.e., cannibalization).

**Informed priors across experiments**: After experiment N, the population-level treatment effect distribution becomes an empirical Bayes prior for experiment N+1. Segment-specific effects from previous experiments inform segment-specific priors in future ones. The prior becomes the compound learning memory — not a Markdown note, but a statistical structure that encodes what the system has learned.

---

## Key References

| Reference | Contribution |
|-----------|-------------|
| Gelman and Loken (2013), "The Garden of Forking Paths" | Articulates the researcher degrees of freedom problem that motivates both gardens |
| Athey and Imbens (2016), "Recursive Partitioning for Heterogeneous Causal Effects" | Introduces honest estimation via sample splitting for causal trees |
| Wager and Athey (2018), "Estimation and Inference of HTE using Random Forests" | Extends honest trees to causal forests with asymptotic guarantees |
| Hahn, Murray, and Carvalho (2020), "Bayesian Regression Tree Models for Causal Inference" | Introduces BCF: addresses Garden 1 via prior regularization instead of splitting |
| Gelman et al. (2013), *BDA3*, Chapter 5 | Hierarchical modeling as the Bayesian answer to multiple comparisons |
| Stucchio (2015), "Bayesian A/B Testing at VWO" | Expected loss framework that makes decision-theoretic honesty concrete |
| Talts et al. (2018), "Validating Bayesian Inference Algorithms with SBC" | Simulation-based calibration for verifying that the pipeline produces honest posteriors |

---

## Connection to Other Concepts

- **[Commerce Intelligence](./commerce-intelligence.md)**: The virtuous loop depends on honest HTE discovery to avoid compounding errors across iterations
- **[Experiment Decision Journey](./experiment-decision-journey.md)**: Phases 3-4 (Analyze/Discover) are where both gardens create risk; Phase 5 (Refine) must only incorporate honestly-estimated segments
- **[System Architecture](./system-architecture.md)**: PyTyche's pipeline architecture and the BCF migration path
- **[Experiment Roadmap](./experiment-roadmap.md)**: BCF migration as a future thread; compound learning memory as the long-term vision for hierarchical priors
