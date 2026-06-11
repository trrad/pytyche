---
title: Working with the posterior
review-state: drafting
last-human-review: "2026-06-11"
depends-on:
  - src/pytyche/bcf/hurdle/model.py
  - src/pytyche/bcf/config.py
  - src/pytyche/contracts.py
  - src/pytyche/compare/variants.py
  - src/pytyche/generators/scenarios.py
  - src/pytyche/generators/core.py
  - src/pytyche/calibrate/layered.py
owner: tradcliffe
quadrant: tutorial
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Working with the posterior

:::{note}
An executable version of this tutorial is hosted on Colab
[here](TODO).
:::

A topic-organized walk through the L2 posterior surface — fitting,
inspecting, allocating, calibrating, deciding, verifying. The narrative
"day in the life" of a data scientist running a real adaptive
experiment lives in [first adaptive experiment](first-adaptive-experiment.md);
this doc is the reference companion you reach for when you know what
capability you need and want to see it isolated.

Each section covers one capability, shows the canonical method call,
and explains how the output composes with the other methods. The
{term}`joint posterior` is the root primitive everything derives from
— see [result objects](../concepts/result-objects.md) for the type
hierarchy.

## Setup

```{code-cell} ipython3
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # this page's fits run on CPU

import pytyche as pt
```

Environment checking (to confirm JAX platform, GPU availability, and
library versions) arrives with the sequential-surface work.

The runnable examples use pytyche's `clustered_realistic` generator
so the tutorial is self-contained:

```{code-cell} ipython3
from pytyche.generators.core import generate_v2_core

config, _meta = pt.generators.clustered_realistic(
    "revenue_per_visitor", 1.0, K=3, n_visitors=2_000, seed=42
)

bundle = generate_v2_core(config)
observed, truth = bundle
```

`pt.generators.<name>(...)` is the attribute-access sugar for
`pt.TEMPLATES["<name>"](...)` — both resolve to the same registered
template function. The first two positional arguments are `metric_id`
(e.g. `"revenue_per_visitor"`) and `effect_scale` (the planted signal
amplitude). `K` is the treatment count (control + K−1 active
treatments). The template returns a `(V2GeneratorConfig, dict)` tuple;
`generate_v2_core(config)` returns a `CalibrationBundle` — a
`NamedTuple` that unpacks to `(observed, truth)`.

`truth` carries the ground truth the generator planted; the
[truth comparison](#truth-comparison) section uses it. Every other
section reads identically to what you'd write against real data.

## §1 — Fitting and dispatch

`pt.fit(observed)` is the canonical entry point. It inspects the
data shape and dispatches to the right BCF flavor:

- continuous outcome → `fit_continuous_bcf`
- binary outcome → `fit_binary_bcf`
- zero-inflated outcome (hurdle) → `fit_hurdle_bcf`

For the dataset above (zero-inflated revenue, three treatments) it
dispatches to the joint multi-arm hurdle BCF.

:::{admonition} Sizing note
The fit below uses a real working budget — 2 chains of 200 burn-in +
200 MCMC draws at n=2,000 — so the outputs on this page look like
outputs you'd act on, not a starved demo. On CPU (this page pins
`JAX_PLATFORMS=cpu` so built outputs don't depend on builder hardware)
it takes about eight minutes: per-sweep cost is dominated by the tree
machinery, not visitor count, so a GPU runs the same fit in roughly a
minute. Production-scale fits (hundreds of thousands of visitors,
4 chains) want a GPU — see the scaling section in
[your first hurdle BCF fit](first-hurdle-bcf-fit.md).
:::

```{code-cell} ipython3
posterior = pt.fit(
    observed,
    num_chains=2,
    num_mcmc=200,
    num_burnin=200,
    seed=42,
)
```

If you want explicit control over the fit function (skipping the
auto-dispatch), call `pt.fit_hurdle_bcf(observed, ...)` directly.
The returned posterior is identical bit-for-bit when seeds and kwargs
match — `pt.fit` is a thin dispatcher, not a separate fit path.

The default `pooling` kwarg for hurdle outcomes is `"joint"` — the
canonical shared-tree fit that borrows strength across the conversion
and severity channels. Pass `pooling="independent"` (binary arm only)
for the two-stage baseline.

The posterior stashes `observed` on itself (`posterior.observed`), so
downstream methods don't need it passed again. The default copy
semantics is `view` — `posterior.observed is observed` — which is what
you want for in-process flows. Pass `observed_copy="deep"` on `pt.fit`
if you need the posterior to retain an independent copy (serialization
across processes, mutation guarantees).

## §2 — Inspection

`posterior.analyze()` produces the canonical analysis output — global
per-treatment contrasts plus a fitted policy-tree segmentation. This is
the single call that answers "what does the data say about this
experiment?"

The `clustered_realistic` generator produces visitor DataFrames with
five core feature columns: `session_recency`, `browse_depth`,
`device_type`, `is_returning`, and `channel` — the feature space the
embedded policy tree discovers splits over:

```{code-cell} ipython3
analysis = posterior.analyze()
```

If you have a segment hypothesis of your own (say, "mobile visitors
respond differently"), you don't need `analyze` for it — declare the
segment with the rule algebra and ask the per-segment primitives
directly: `posterior.recommendation_summary(treatment, segment=...)`
gives the declared segment's decision-theoretic snapshot, and
`posterior.thompson_allocation(segments=[...])` its allocation. The
PM-facing convenience for hypothesis-declared segmentation ships with
the sequential-experiment surface.

### Global contrasts

```{code-cell} ipython3
for comparison in analysis.comparisons:
    print(f"  {comparison.treatment} vs control:")
    print(f"    P(lift > 0) = {comparison.probability_positive:.2f}")
    print(f"    lift point estimate = {comparison.lift_estimate:+.4f}/visitor")
    print(f"    80% credible: [{comparison.lift_ci[0]:+.4f}, "
          f"{comparison.lift_ci[1]:+.4f}]")
```

`P(lift > 0)` is the posterior probability that the treatment beats
control at the population level. The lift point estimate and credible
interval are in outcome units (revenue per visitor, for this dataset).
The 80% credible interval is the contracts.py convention — tighter
than 95% to bias toward action; see
[statistical honesty](../concepts/statistical-honesty.md) for the
reasoning.

### CATE per visitor

`analysis.cate_per_visitor` holds the posterior-mean CATE per visitor.
At K=3 its shape is `(n, K-1)` — one column per treatment contrast
(treatment 1 vs control, treatment 2 vs control):

```{code-cell} ipython3
import numpy as np

print(f"cate_per_visitor shape: {analysis.cate_per_visitor.shape}")
print(f"  (n_visitors, K-1) = ({analysis.cate_per_visitor.shape[0]}, "
      f"{analysis.cate_per_visitor.shape[1]})")
print(f"  mean per contrast: {analysis.cate_per_visitor.mean(axis=0)}")
```

### Segments

```{code-cell} ipython3
for segment in analysis.segments:
    lift = f"{segment.gate_estimate:+.4f}"
    credible_interval = (
        f"[{segment.gate_ci[0]:+.4f}, {segment.gate_ci[1]:+.4f}]"
    )
    print(f"  {segment.rule.description}: lift {lift} "
          f"(80% CI {credible_interval}, "
          f"stability {segment.stability_score:.2f}, "
          f"share {segment.population_share:.0%})")
```

Each segment carries:

- `gate_estimate` — posterior mean of the segment-level group average
  treatment effect (GATE)
- `gate_ci` — 80% credible interval on the GATE
- `population_share` — fraction of the population in this segment
- `stability_score` — bootstrap replicability, see below
- `arm_best_probabilities` — per-arm posterior probability that the
  arm is best in this segment, see below

The segmentation came from a {term}`policy` tree fitted on per-visitor
CATEs. Hypothesized features are considered as splits; the model is
free to discover additional splits beyond them.

### Capability detection

```{code-cell} ipython3
print(f"has_decomposition:      {posterior.has_decomposition()}")
print(f"has_credible_segments:  {posterior.has_credible_segments()}")
print(f"  (threshold=0.80, default)")
print(f"  (threshold=0.90): {posterior.has_credible_segments(threshold=0.90)}")
```

`has_decomposition()` is `True` for hurdle posteriors — the fit
produces both a conversion channel and a severity channel, so a
decomposition exists. `has_credible_segments(threshold)` checks
whether any discovered segment has `stability_score >= threshold`.

### Stability score

`stability_score` is a bootstrap replicability metric, not a posterior
credible-interval width:

> Pytyche resamples the per-visitor CATEs with replacement, refits the
> policy tree on each resample (the posterior is NOT refit — tree
> refits are seconds), and reports the fraction of refits that recover
> a matching segment boundary (Jaccard overlap ≥ 0.5 with the original
> segment's members).

A score of `1.0` means every bootstrap finds this segment; `0.0` means
it's a one-off the data happened to support. The default `n_bootstrap = 50`;
set `posterior.fit_policy_tree(n_bootstrap=...)` to override. Setting
`n_bootstrap=0` skips the bootstrap entirely — segments then carry
`stability_score = NaN` and a `UserWarning` is emitted. The `bootstrap_seed`
kwarg makes bootstrap results deterministic across calls:

```{code-cell} ipython3
tree = posterior.fit_policy_tree(
    max_depth=3,
    min_segment_share=0.10,
    n_bootstrap=50,
    bootstrap_seed=7,
)

for leaf_id, score in tree.stability_scores.items():
    print(f"  leaf {leaf_id}: stability_score={score:.2f}")
```

`tree.stability_scores` is a `dict[int, float]` keyed by leaf id.
Each segment in `tree.segments` has a matching `id` field for lookups:
`tree.stability_scores[segment.id]` == `segment.stability_score`.

### Per-segment arm best-probabilities

```{code-cell} ipython3
for segment in analysis.segments:
    arm_probs = segment.arm_best_probabilities
    leader = max(arm_probs, key=arm_probs.get)
    print(f"  {segment.rule.description}: leader={leader} "
          f"(P={arm_probs[leader]:.2f}); all={arm_probs}")
```

`arm_best_probabilities` is a dict keyed by variant name — control
included. Values are the posterior probability that the arm is best in
this segment under the shared best-arm rule (at K=3: the arm with the
largest positive contrast wins; control wins when every contrast is
non-positive). Values sum to 1.0. Use this to:

- spot leaves where the engine is confident (one arm dominates) vs
  ambivalent (two or more arms near-tied)
- find drop-treatment candidates (arms with near-zero probability of
  being best in every segment)
- decide per-segment ship vs hold (a segment where the leader has
  `P > 0.90` is shippable; one where it's `0.45` against a `0.40`
  runner-up is still exploring)

See [decision-theoretic inputs](../concepts/decision-theoretic-inputs.md)
for how this composes with the global expected-loss picture.

## §3 — Allocation

`posterior.thompson_allocation(segments, epsilon=0.02)` returns the
per-segment treatment mix as a `dict[int, dict[str, float]]` keyed by
leaf id. Each value is a per-treatment weight dict that sums to 1.0.

```{code-cell} ipython3
allocation = posterior.thompson_allocation(segments=tree.segments)

for segment_id, weights in allocation.items():
    print(f"  segment {segment_id}: {weights}")
```

The `epsilon` kwarg is the internal Thompson safety-net floor (each
active treatment gets at least `ε/K` of the leaf's allocation). It is
NOT the operator-facing controls-retention dial — controls retention
lives at the L1 cell-blend layer via `min_control_weight` and
`min_explore_weight` on `pt.sequential_experiment(...)`. See
[sequential targeting](../concepts/sequential-targeting.md) §3 for
the cell-blend framing.

The allocation basis is `segment_mean` — every visitor in a segment
gets the same allocation. Per-visitor allocation is not exposed at
the public surface.

### Function-form alternative

`pt.fit_policy_tree` and `pt.thompson_allocation` are thin function-form
wrappers that delegate to the method forms. The two produce identical results:

```{code-cell} ipython3
# Both forms return the same result:
tree_via_fn = pt.fit_policy_tree(posterior, max_depth=3)
```

## §4 — Calibration

Per-segment R(p) recalibration is fitted per-contrast using SBC
sweeps and applied through `posterior.apply_calibration(calibration)`.
The v0.2 surface ships K=2 calibration; per-contrast K≥3 calibration
arrives with the sequential-surface work (it requires per-contrast SBC
machinery not yet shipped).

To see what happens when you call `apply_calibration` on the K=3
posterior from §1:

```{code-cell} ipython3
# K=3 apply_calibration raises NotImplementedError — per-contrast
# recalibration isn't shipped yet. Wrap in try/except so the cell
# doesn't fail the docs build.
from pytyche.calibrate import Calibration
from pytyche.calibrate.layered import (
    CoverageCorrection,
    LayeredCalibrationCorrection,
    ScaleFamilyCorrection,
)

try:
    _dummy_correction = LayeredCalibrationCorrection(
        mode="r_of_p_only",
        coverage_correction=CoverageCorrection(
            x_thresholds=(0.0, 0.5, 0.8, 0.9, 1.0),
            y_values=(0.0, 0.52, 0.81, 0.90, 1.0),
        ),
        scale_family=None,
    )
    _dummy_cal = Calibration(
        correction=_dummy_correction,
        metric="revenue_per_visitor",
        n_treatments=3,
        pooling="joint",
    )
    _ = posterior.apply_calibration(_dummy_cal)
except NotImplementedError as e:
    print(f"NotImplementedError: {e}")
```

Now fit a small K=2 posterior to demonstrate the full calibration
workflow. The correction numbers below are mild (near-identity R(p))
to keep the example honest — real artifacts come from SBC sweeps
over hundreds of seeds:

```{code-cell} ipython3
config_k2, _meta_k2 = pt.generators.clustered_realistic(
    "revenue_per_visitor", 1.0, K=2, n_visitors=1_000, seed=99
)
bundle_k2 = generate_v2_core(config_k2)
observed_k2, _ = bundle_k2

posterior_k2 = pt.fit(
    observed_k2,
    num_chains=2,
    num_mcmc=200,
    num_burnin=200,
    seed=42,
)
```

Construct the `Calibration` inline. `Calibration` is a frozen dataclass
in `pytyche.calibrate` carrying a `LayeredCalibrationCorrection` plus
regime metadata:

```{code-cell} ipython3
# A mild near-identity R(p) correction — illustrates the shape,
# not a real SBC-fitted artifact.
coverage_corr = CoverageCorrection(
    x_thresholds=(0.0, 0.50, 0.80, 0.90, 0.95, 1.0),
    y_values=(0.0, 0.51, 0.80, 0.89, 0.94, 1.0),
)
correction = LayeredCalibrationCorrection(
    mode="r_of_p_only",
    coverage_correction=coverage_corr,
    scale_family=None,
)
calibration = Calibration(
    correction=correction,
    metric="revenue_per_visitor",
    n_treatments=2,
    pooling="joint",
)
```

`apply_calibration` returns a new posterior — no mutation. The
`is_calibrated` flag flips from `False` to `True`:

```{code-cell} ipython3
calibrated = posterior_k2.apply_calibration(calibration)

print(f"posterior_k2.is_calibrated:  {posterior_k2.is_calibrated}")
print(f"calibrated.is_calibrated:    {calibrated.is_calibrated}")
print(f"calibrated.observed is posterior_k2.observed: "
      f"{calibrated.observed is posterior_k2.observed}")
```

The observed-stashing identity carries through derivations — no
re-cloning. `AnalysisResult.is_calibrated` is a `@property` that reads
through to the underlying posterior:

```{code-cell} ipython3
analysis_pre  = posterior_k2.analyze()
analysis_post = calibrated.analyze()

print(f"analysis_pre.is_calibrated:  {analysis_pre.is_calibrated}")
print(f"analysis_post.is_calibrated: {analysis_post.is_calibrated}")
```

The `Calibration.from_sweep("...")` registry constructor (which loads
an artifact by name from the shipped sweep registry) arrives with the
sequential-surface work. In production you'll call
`calibration = pt.Calibration.from_sweep("clustered_realistic_v1")`
rather than constructing the correction inline as above.

## §5 — Decision support

`posterior.recommendation_summary(treatment, segment)` returns the
decision-theoretic snapshot — the inputs you compose into a graduation
rule. `segment=None` (the default) computes the global snapshot over
all visitors for that treatment's contrast:

```{code-cell} ipython3
# Use the calibrated K=2 posterior for the decision-support example.
treatment_name = calibrated.observed.treatment_names[0]

summary = calibrated.recommendation_summary(
    treatment=treatment_name,
    segment=None,  # global contrast
)

print(f"decision:                         {summary.decision}")
print(f"expected_loss_baseline:           {summary.expected_loss_baseline:.4f}/visitor")
print(f"expected_loss_comparison:         {summary.expected_loss_comparison:.4f}/visitor")
print(f"probability_positive:             {summary.probability_positive:.2f}")
print(f"probability_better:               {summary.probability_better:.2f}")
print(f"probability_harmful:              {summary.probability_harmful:.3f}")
print(f"expected_value_of_one_more_round: "
      f"{summary.expected_value_of_one_more_round:.4f}/visitor")
```

`expected_value_of_one_more_round` is the v0.2 addition: the
information-theoretic value of running one more round at the same
per-round n, in outcome units (expected-loss-reduction per visitor).
Near-zero means the experiment has effectively converged and additional
data is unlikely to change the decision.

The standard composition:

- **Ship** when `expected_loss_comparison` is below your tolerance for
  N consecutive rounds.
- **Continue** when `expected_value_of_one_more_round` exceeds the
  per-visitor cost of another round of latency.
- **Stop** when EVOR is at-or-below the round cost AND no contrast has
  cleared the ship threshold — the experiment has converged on an
  ambiguous answer.

`analysis.recommendation` is the same global snapshot for the best
challenger (the treatment with the largest global posterior-mean
contrast). Per-segment snapshots pass a `DiscoveredSegment`:

```{code-cell} ipython3
# Per-segment summary recommendation.
analysis_cal = calibrated.analyze()
if analysis_cal.segments:
    seg = analysis_cal.segments[0]
    seg_summary = calibrated.recommendation_summary(
        treatment=treatment_name,
        segment=seg,
    )
    print(f"segment '{seg.rule.description}':")
    print(f"  decision:        {seg_summary.decision}")
    print(f"  P(lift > 0):     {seg_summary.probability_positive:.2f}")
    print(f"  EVOR:            {seg_summary.expected_value_of_one_more_round:.4f}/visitor")
else:
    print("(no segments discovered at min_segment_share=0.10 threshold)")
```

The library doesn't have an opinion on your thresholds. See
[decision-theoretic inputs](../concepts/decision-theoretic-inputs.md)
for the formulas, when to trust them, and an example custom rule.

## §6 — Visualization

```{code-cell} ipython3
import pytyche.viz as ptviz
```

`pt.viz` is lazily imported — matplotlib is only loaded when you
touch `pt.viz.*`. Each primitive accepts an optional `ax=` parameter
for subplot composition into an existing figure; when omitted it creates
a fresh figure and returns the `Axes`.

Forest plot of segment credible intervals:

```{code-cell} ipython3
if analysis.segments:
    ax = ptviz.plot_segment_intervals(analysis.segments)
```

Policy-tree visualization:

```{code-cell} ipython3
ax_tree = ptviz.plot_policy_tree(tree)
```

Pass `ax=existing_ax` to compose either plot into a figure you
manage; the function renders into the provided axes and returns it.

The `pt.viz.experiment_evolution_gif(history, ...)` animated GIF
primitive (which renders multi-round experiment history) requires the
sequential surface's `Experiment` type and arrives with that work.

## §7 — Hurdle decomposition

For hurdle outcomes — zero-inflated metrics like revenue-per-visitor
— the per-visitor effect decomposes into a change in conversion
probability (more buyers) and a change in basket size given conversion
(larger orders).

```{code-cell} ipython3
if posterior.has_decomposition():
    for comparison in analysis.comparisons:
        conv = comparison.decomposition.conversion_lift
        sev = comparison.decomposition.severity_lift
        print(f"  {comparison.treatment}:")
        print(f"    conversion (more buyers):  "
              f"{conv.point_estimate:+.4f} "
              f"[{conv.ci[0]:+.4f}, {conv.ci[1]:+.4f}]")
        print(f"    severity (basket size):    "
              f"{sev.point_estimate:+.4f} "
              f"[{sev.ci[0]:+.4f}, {sev.ci[1]:+.4f}]")
```

`posterior.has_decomposition()` returns `True` for joint hurdle
posteriors and `False` for continuous or binary posteriors (those have
a single channel; nothing to decompose). Continuous and binary
posteriors expose every other method on this page — only the hurdle
decomposition is hurdle-specific.

## §8 — Truth comparison {#truth-comparison}

`posterior.evaluate_against_truth(tree, truth)` is the sim-only
diagnostic. It exists when (and only when) the observed data came
with a planted ground truth — i.e. when you generated the data with
`pt.generators.*` and have access to `bundle.truth`. Production
data never has this.

```{code-cell} ipython3
evaluation = posterior.evaluate_against_truth(tree=tree, truth=truth)

print(f"CATE RMSE:        {evaluation.cate_rmse:.4f}")
print(f"Policy accuracy:  {evaluation.policy_accuracy:.2%}")
print(f"Oracle gap:       {evaluation.oracle_gap_rpv:.4f}/visitor")
print(f"RPV (policy):     {evaluation.rpv_policy:.4f}/visitor")
print(f"RPV (uniform):    {evaluation.rpv_uniform:.4f}/visitor")
print(f"RPV (oracle):     {evaluation.rpv_oracle:.4f}/visitor")
```

- **CATE RMSE** — per-visitor error in the recovered conditional
  treatment effect vs the planted one (pooled across all `n × (K-1)`
  contrast entries at K=3).
- **Policy accuracy** — fraction of visitors whose recommended
  treatment matches the truth-optimal one for their features.
- **Oracle gap** — per-visitor regret of the recommended policy vs an
  oracle policy that always picks the best treatment.
- **rpv_policy / rpv_uniform / rpv_oracle** — the expected revenue per
  visitor under the predicted policy, a uniform-allocation baseline,
  and the oracle policy, respectively. These three together let you
  quantify how much value the policy tree captures relative to the
  theoretical maximum.

This is the same comparison the SBC calibration sweep does at scale
to fit the corrections in §4. Running it on individual analyses is
useful when prototyping a new generator template, validating that the
calibration regime matches your domain, or onboarding a new analyst
to the library.

## Cross-references

- [First adaptive experiment](first-adaptive-experiment.md) — the
  narrative tutorial that puts these capabilities in a single
  end-to-end flow.
- [Result objects](../concepts/result-objects.md) — the type
  hierarchy and observed-stashing semantics referenced throughout.
- [Decision-theoretic inputs](../concepts/decision-theoretic-inputs.md)
  — the formulas behind §5.
- [Sequential targeting](../concepts/sequential-targeting.md) — why
  §3's allocation is structured the way it is.
- [Calibration at scale](../concepts/bcf-calibration-at-scale.md) —
  what the §4 corrections are correcting.
- [Glossary](../concepts/glossary.md) — term definitions.
