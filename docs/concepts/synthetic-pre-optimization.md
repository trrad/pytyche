---
title: "Synthetic Experiment Pre-Optimization"
review-state: drafting
last-human-review: 2026-06-03
depends-on:
  - src/pytyche/generators
owner: unowned
quadrant: concept
---

# Synthetic Experiment Pre-Optimization

*Context: see [intended-use](intended-use.md) for the design-target framing every concept doc inherits.*

Design rationale for using synthetic customer populations to screen, calibrate,
and pre-target experiments before they touch real traffic.

## Problem Statement

E-commerce experimentation is slow and expensive. A single A/B test costs 2-4
weeks of real traffic, exposes the losing arm to real revenue loss, and produces
a single aggregate number (the ATE) that hides heterogeneity. Most experiment
backlogs are 10-20x longer than capacity. Companies run 2-3 experiments per
quarter per surface.

Two specific failures compound this:

1. **Discovery is blind.** Every idea costs weeks to evaluate. An intervention
   that works brilliantly for 30% of visitors and hurts the other 70% shows
   ATE ≈ 0 and gets killed. The lever is real — the targeting is wrong.

2. **Posteriors are miscalibrated.** BCF's regularization prior deliberately
   narrows credible intervals for better point estimation at the cost of honest
   uncertainty. ACIC 2022 showed ~50% coverage at 95% nominal across the field.
   Thompson allocation built on overconfident posteriors commits too early,
   explores too little, and targets based on noise.

## The Idea

Before running a real experiment on real customers, simulate it on a synthetic
population that behaves like your real customers. Use calibrated causal inference
to identify which ideas work, for whom, and how big the effect is — then only
run the winners in production, pre-targeted to the right segments.

The real experiment's job changes from *discovery* to *confirmation*.

```
Real customer data (Umami)
    → fine-tuned session generator
    → synthetic experiments (hours, ~$15-55/cycle)
    → calibrated HTE estimation (BCF + SBC recalibration)
    → segment discovery + go/no-go
    → real experiment (confirmation, not discovery)
    → updated customer data → better generator → ...
```

This is the pre-experiment complement to sequential targeting (see
`sequential-targeting.md`). Sequential targeting optimizes allocation *within*
an experiment. Pre-optimization decides *which* experiments to run, on *whom*,
with what *design*.

## Synthetic Population Generation

### Why not programmatic DGPs?

The existing simulation framework (`simulation-framework` spec, `v2-generator-core`
spec) uses programmatic data-generating processes: sample covariates, compute
potential outcomes via specified functions, observe under assignment. This is
fast ($0, seconds) and provides exact ground-truth CATE.

But programmatic DGPs have a fidelity ceiling. The covariate structure, browsing
patterns, zero-inflation dynamics, and feature correlations are hand-specified.
If the DGP doesn't capture the confounding structure of your real population,
calibration trained on DGP data won't transfer to production.

Programmatic DGPs remain the right tool for methodology development and fast
inner-loop iteration. The LLM-based approach described here is for the outer
loop: generating calibration data realistic enough that SBC recalibration
transfers to real experiments.

### LLM-driven behavioral simulation

The core approach: a fine-tuned small language model acts as a synthetic visitor.
Given a persona and a page state, it produces behavioral decisions — browse, add
to cart, bounce, convert — that aggregate into session traces with measurable
outcomes.

The critical design choice is that the model produces **behavior, not ratings**.
A model asked "rate this badge's prominence 0-1" gives a number disconnected
from any decision process. A model that sees the page and decides "add to cart"
or "bounce" integrates layout, price, product, persona, and context into a
behavioral signal that mirrors real visitor decisions. Treatment effects emerge
from aggregate behavioral differences between arms — exactly like a real
experiment — rather than being specified.

This means treatment effects can be non-obvious. An urgency badge might not
increase conversion directly but increase revisit rate. A layout change might
interact with product category in ways no hand-coded DGP would capture. The
model discovers these patterns through behavior, not because we told it what
to look for.

### Page representation

The session generator needs a representation of each page state the visitor
encounters. Three approaches, in order of increasing fidelity:

**Structured XML.** Serialize the page as semantic elements with content:

```xml
<page device="mobile" url="/products/winter-jacket-42">
  <product>
    <title>Navy Wool Blend Winter Jacket</title>
    <price current="$129.00" original="$189.00" discount="32%"/>
    <urgency-badge visible="true">Only 3 left</urgency-badge>
    <button id="add-to-cart" primary="true">Add to Cart</button>
  </product>
</page>
```

~300 tokens per page. Easy to generate variants programmatically. But encodes
your hypothesis about what matters into the tag structure — by labeling something
`<urgency-badge>` you're telling the model it's important.

**SSR-rendered HTML (lightweight).** Server-side render the actual storefront
components to HTML, strip CSS/JS noise. Uses the real component tree, so
structural relationships are faithful. ~500-1,000 tokens depending on
stripping aggressiveness.

**Vision (screenshots).** Render to screenshot via SSR + Playwright, feed to a
VLM. The model sees the page as a visitor would — visual salience, color
contrast, spatial proximity to CTAs. ~400-500 image tokens. Captures
visual-attention-mediated effects that text representations miss.

These are not mutually exclusive. The practical path is to start with structured
XML for validation, add vision for treatments where visual presentation is the
intervention, and let the spike results determine which representation is
necessary for which intervention type.

All representations can be **pre-rendered and cached**. A catalog of 500
products × 2 devices × 2 variants × 5 funnel stages = 10,000 page states.
With power-law product traffic, cache hit rates are high. SSR cost amortizes
to near zero.

### Persona architecture

Visitor heterogeneity comes from persona specification in the system prompt:

```
Layer 1: Base model (e.g. Qwen3.5-9B)
  → general language/vision comprehension

Layer 2: Fine-tune on real customer trajectories (Umami event data)
  → learns your funnel shape, conversion rates, browsing patterns
  → this is where "behaves like your customers" comes from

Layer 3: System prompt = persona archetype
  → "price-sensitive mobile user, 2 prior purchases, browsing jackets"
  → cacheable: KV cache computed once per archetype, reused across
    thousands of sessions (SGLang/vLLM prefix caching)
  → 20-50 archetypes covers the population

Layer 4: Per-session page renders
  → the only part that varies per session
```

Prefix caching reduces effective tokens from ~50K/session (naive) to
~3,000-5,000/session. The system prompt and persona context are computed once
per archetype, not per session.

### Two-stage pipeline (future optimization)

The MindAct architecture (Deng et al. 2023) suggests a two-stage approach for
further cost reduction:

```
Small model (4B, fine-tuned)  → page element filtering / relevance scoring
  ↓ compressed page context
Larger model (9B or MoE)      → behavioral decision
```

The small model handles the expensive part (processing full page representations
every step) while the behavioral model sees only salient context. This could
reduce per-session cost by 5-10x at scale.

### Model selection

The target is the smallest model that produces **stable heterogeneous behavior**
— different personas behaving differently on the same page, and the same persona
responding differently to treatment vs. control.

Current candidates (March 2026):

| Model | Active params | Vision | Notes |
|-------|-------------|--------|-------|
| Qwen3.5-4B | 4B | No (VL variant exists) | Floor — may be too small for reliable behavior |
| Qwen3.5-9B | 9B | No (VL variant exists) | Likely sweet spot for text/XML |
| Qwen3.5-35B-A3B | 3B (MoE, 35B total) | No | MoE: smart but fast, fits 24GB GPU |
| Qwen3.5-VL-9B | 9B | Yes | Vision-capable, same architecture family |

All are Apache 2.0, runnable locally via llama.cpp or vLLM/SGLang, and
fine-tunable with LoRA on a single GPU (Unsloth, 2-4 hours).

Fine-tuning on customer data is cheap (~$10-50 one-time on RunPod) and the
ToolOrchestra result (NVIDIA, 2025) demonstrated that RL on as few as 552
synthetic problems can turn a generic 8B into a GPT-5-beating tool orchestrator.
The data efficiency of modern fine-tuning means hundreds of real customer
trajectories, not millions, are sufficient to capture behavioral patterns.

## SBC Recalibration

### The problem

BCF posteriors are structurally miscalibrated. BART's regularization prior
(tree depth penalty, leaf shrinkage) deliberately narrows posterior credible
intervals. This is a feature for point estimation but a bug for uncertainty
quantification. The Thompson allocation rule in sequential targeting computes
P(τ > 0) from the posterior — if posteriors are overconfident, allocation
decisions are overconfident.

This is not fixable by running more chains or improving the sampler. It is a
structural property of the prior specification. ACIC 2022 competition results
showed ~50% coverage at 95% nominal across methods.

### SBC recalibration approach

Simulation-Based Calibration (Talts et al. 2018) validates Bayesian inference
by checking that posterior ranks are uniformly distributed under the prior
predictive. Rodrigues et al. (2019) extend this to learn a correction: an
isotonic regression R(p) mapping nominal coverage to empirical coverage.

The procedure:

1. Generate N calibration datasets with known ground-truth τ(x) — using the
   synthetic population generator for realistic covariate structure.
2. Fit BCF on each dataset, extract posterior credible intervals.
3. For each nominal level p (50%, 80%, 90%, 95%), measure actual coverage.
4. Fit isotonic regression R(p) mapping nominal → empirical.
5. In production, apply R(p) to raw BCF intervals before computing P(τ > 0).

This requires hundreds of BCF fits across realistic datasets — exactly what the
synthetic population generator provides. The fits can run on GPU (bartz/JAX,
see `bartz-bcf-gpu-plan.md`) to keep calibration sweeps practical.

### Why synthetic data fidelity matters for calibration

If R(p) is trained on unrealistic DGP data, the calibration correction may not
transfer to production. The key properties the calibration data must match:

- **Zero-inflation structure** — real e-commerce revenue is heavily
  zero-inflated. The hurdle decomposition's calibration depends on the
  conversion/severity ratio matching reality.
- **Covariate correlations** — real features (device, visit history, referrer)
  are correlated. DGPs with independent features produce unrealistically clean
  CATE surfaces.
- **Effect heterogeneity structure** — real treatment effects are mediated by
  behavioral patterns (browsing depth, price sensitivity) that interact
  non-additively.

This is the central justification for LLM-generated calibration data over
programmatic DGPs: the covariate structure is learned from real customers, not
specified by hand.

### Connection to statistical honesty

SBC recalibration is the Bayesian posterior validation mechanism referenced in
`statistical-honesty.md` (Garden 1: algorithmic honesty). The honesty doc
identifies the gap between BCF's algorithmic properties and honest uncertainty
quantification. SBC recalibration closes that gap empirically rather than
attempting to fix the prior specification.

## Pre-Optimization Workflow

Given a proposed intervention (layout change, pricing experiment, feature
toggle), the pre-optimization workflow:

### 1. Encode the intervention

For **logic-level treatments** (free shipping threshold, pricing tier): a
configuration flag. The session generator produces behavior with and without
the flag. No rendering needed.

For **visual treatments** (layout change, badge, CTA redesign): render both
variants via SSR, cache as XML/screenshot. The session generator sees the
actual visual difference.

For **novel interventions** not yet built: describe the intended change in the
page representation. Less faithful, but sufficient for directional screening.

### 2. Generate synthetic experiment

Run the session generator across the persona population, randomly assigning
treatment/control. Each session produces a behavioral trace with measurable
outcomes (converted, AOV, session depth, revisit).

Scale: 1-5M sessions per run, depending on expected effect size and desired
statistical precision.

### 3. Fit BCF with calibrated posteriors

Fit joint hurdle BCF on the synthetic experiment data. Apply SBC recalibration
R(p) to posterior intervals. Extract per-visitor CATE posterior samples.

### 4. Evaluate

- **P(τ > 0)** per segment — is the effect real, with calibrated confidence?
- **Effect magnitude** — is it worth the engineering effort to build?
- **Power requirements** — how many real visitors to confirm at 80% power?
- **Segment discovery** — who benefits, who is harmed, who is unaffected?
- **Interaction check** — does it conflict with other live experiments?

### 5. Decide

- **Kill** — effect is null or harmful. Saved weeks of real traffic.
- **Redesign** — effect is heterogeneous in unexpected ways. Adjust the
  intervention and re-simulate.
- **Proceed** — design the real experiment with pre-identified target segments,
  expected effect sizes for power calculation, and Thompson allocation seeded
  from the synthetic posterior.

### 6. Confirm in production

The real experiment validates the synthetic prediction. Concordance between
synthetic and real results updates confidence in the generator and calibration.
Discordance triggers investigation — is the generator unfaithful, or is the
calibration drifting?

## The Compound Loop

Each production experiment that confirms (or corrects) a synthetic prediction
does two things:

1. **Validates the calibration mapping R(p).** If synthetic predictions
   consistently match real results, the calibration is trustworthy and the
   system earns progressively more autonomy (wider screening, smaller
   confirmation experiments).

2. **Improves the session generator.** New customer behavior data from Umami
   feeds back into fine-tuning. The generator's population model stays current
   as the customer base evolves.

The system gets better at predicting experiment outcomes the more you use it.
A competitor starting from scratch faces a cold-start problem — they need months
of real experiments to build the calibration foundation.

### Progressive trust

Early cycles run large confirmation experiments (high real-traffic cost, high
confidence). As synthetic-to-real concordance builds:

- Confirmation experiments shrink (less traffic needed — you already have a
  strong prior from simulation)
- More ideas get screened per unit time
- The threshold for "worth confirming in production" rises (only genuinely
  uncertain predictions need real data)

This mirrors the discovery → monitoring transition in sequential targeting's
epsilon decay, but at the experiment-selection level rather than within a
single experiment.

## Economics

### Cost structure (March 2026)

| Component | Cost | Time | Notes |
|-----------|------|------|-------|
| Session generation (1M) | $10-50 | 2-6 hrs | RunPod 4-8× A100, Qwen3.5-9B via SGLang |
| BCF fit (full posterior) | $1-4 | 30-60 min | RunPod A100 or local CPU |
| Calibration evaluation | ~$0 | ~5 min | NumPy locally |
| **Total per cycle** | **$11-54** | **3-7 hrs** | |

With modest optimization (prefix caching, batching, smaller models where
sufficient), per-cycle cost trends toward the lower end.

**Iteration capacity:** 32-50 full cycles per week. Weekly budget: $350-700.

### Comparison to real experiments

A real A/B test on 50K visitors over 2 weeks at 3% conversion and $50 AOV
exposes ~25K visitors to a potentially losing arm. A 0.5% conversion hit on
the treatment arm costs ~$625 in lost revenue — plus 2 weeks of wall-clock
time, plus engineering effort to build and instrument the variant.

Screening that idea in simulation costs $15-55 and 3-7 hours. Killing 80% of
ideas before they touch real traffic shifts experimentation from a discovery
bottleneck to a confirmation pipeline.

### Fine-tuning amortization

Initial fine-tune on customer data: ~$10-50 one-time. Periodic refresh as
customer base evolves: same. The fine-tuning cost is negligible relative to
the per-cycle generation cost it enables.

GPU hardware break-even (RunPod vs. bare metal): a used A100 80GB PCIe at
~$8,000 pays for itself after ~500 cycles. Not justified during the research
phase; worth evaluating if this becomes a production capability running daily.

## Validation Path

### Phase A: Behavioral PoC (XML, CPU, this week)

Validate the core assumption: can a small model produce stable heterogeneous
behavioral decisions that shift when the page changes?

- 5 products × 2 variants × 2 devices = 20 cached XML page states
- 5-10 persona archetypes
- 100-200 sessions per cell
- Compare 3-4 model sizes (Qwen3.5-4B, 9B, 35B-A3B, Qwen3-8B)
- Run locally via llama.cpp, no GPU rental
- Measure: behavioral heterogeneity, treatment sensitivity, stability

Pass criteria: different personas show different conversion rates; at least
some personas shift behavior on treatment pages; the effect is heterogeneous
across personas.

### Phase B: Vision integration

Same harness, but add pre-rendered screenshots alongside XML. Compare
behavioral responses across input modalities. Determines whether vision adds
signal for visual treatments.

### Phase C: Fine-tuned model

Fine-tune Qwen3.5-9B on real customer trajectories from Umami. Compare
behavioral distributions (conversion rates, session depths, category
preferences) to real population statistics. Measures generator fidelity.

### Phase D: Calibration transfer

Run SBC recalibration on fine-tuned generator output. Fit BCF, measure
coverage. Then run a real experiment and compare synthetic vs. real posterior
coverage. This is the critical validation: does calibration trained on
synthetic data produce correct coverage on real experiments?

### Phase E: Production loop

End-to-end: propose intervention → simulate → pre-target → confirm → update.
Measure synthetic-to-real concordance across multiple experiments. Build the
progressive trust curve.

## What This Does Not Cover

- **BCF methodology** — see `hurdle-bcf-research.md`
- **Sequential targeting mechanics** — see `sequential-targeting.md`
- **GPU compute for BCF** — see `bartz-bcf-gpu-plan.md`
- **Statistical honesty framework** — see `statistical-honesty.md`
- **Simulation framework spec** — see `openspec/specs/simulation-framework/`
- **Implementation details** of the session generator — deferred to spike
  results and future spec
- **Pricing strategy** — business decision, not architecture
