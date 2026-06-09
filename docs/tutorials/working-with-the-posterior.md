---
title: Working with the posterior
review-state: drafting
last-human-review: "2026-06-06"
depends-on:
  - src/pytyche/bcf/hurdle/model.py
  - src/pytyche/contracts.py
  - src/pytyche/compare/variants.py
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
import pytyche as pt

pt.check_setup()
```

The runnable examples use pytyche's `clustered_realistic` generator
so the tutorial is self-contained:

```{code-cell} ipython3
config, _meta = pt.generators.clustered_realistic(K=3, seed=42)

bundle = config.sample(n=30_000)
observed = bundle.observed
```

`pt.generators.<name>(...)` is the attribute-access sugar for
`pt.TEMPLATES["<name>"](...)` — both resolve to the same registered
template function. K is the treatment count (control + K−1 active
treatments). The template returns a `(V2GeneratorConfig, dict)`
tuple; the config is what produces visitor bundles.

`bundle.truth` carries the ground truth the generator planted; the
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

```{code-cell} ipython3
posterior = pt.fit(
    observed,
    calibration=pt.Calibration.from_sweep("clustered_realistic_v1"),
    seed=42,
)
```

If you want explicit control over the fit function (skipping the
auto-dispatch), call `pt.fit_hurdle_bcf(observed, ...)` directly.
The returned posterior is identical bit-for-bit when seeds and kwargs
match — `pt.fit` is a thin dispatcher, not a separate fit path.

The posterior stashes `observed` on itself (`posterior.observed`), so
downstream methods don't need it passed again. The default copy
semantics is `view` — `posterior.observed is observed`, no allocation
— which is what you want for in-process flows. Pass `observed_copy="deep"`
on `pt.fit` if you need the posterior to retain an independent copy
(serialization across processes, mutation guarantees).

## §2 — Inspection

`posterior.analyze(hypothesized_segments=...)` produces the canonical
analysis output — global per-treatment contrasts plus a fitted policy
tree segmentation. This is the single call that answers "what does the
data say about this experiment?"

```{code-cell} ipython3
analysis = posterior.analyze(
    hypothesized_segments=["device_type", "is_returning"],
)
```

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

### Segments

```{code-cell} ipython3
for segment in analysis.segments:
    lift = f"{segment.gate_estimate:+.4f}"
    credible_interval = (
        f"[{segment.gate_ci[0]:+.4f}, {segment.gate_ci[1]:+.4f}]"
    )
    print(f"  {segment.rule}: lift {lift} "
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

### Stability score

`stability_score` is a bootstrap replicability metric, not a posterior
credible-interval width:

> Pytyche resamples the per-visitor CATEs with replacement, refits the
> policy tree on each resample (the posterior is NOT refit — tree
> refits are seconds), and reports the fraction of refits that recover
> a matching segment boundary (Jaccard overlap ≥ 0.5 with the original
> segment's members).

A score of `1.0` means every bootstrap finds this segment; `0.0` means
it's a one-off the data happened to support. The default `B = 50`;
set `posterior.fit_policy_tree(n_bootstrap=...)` to override (set to
`0` to skip the bootstrap entirely; segments then carry
`stability_score = NaN`).

### Per-segment arm best-probabilities

```{code-cell} ipython3
for segment in analysis.segments:
    arm_probs = segment.arm_best_probabilities
    leader = max(arm_probs, key=arm_probs.get)
    print(f"  {segment.rule}: leader={leader} "
          f"(P={arm_probs[leader]:.2f}); all={arm_probs}")
```

`arm_best_probabilities` is a dict keyed by treatment name; values are
the posterior probability that the arm is best in this segment and
sum to 1.0. Use it to:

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
tree = posterior.fit_policy_tree(max_depth=3, min_segment_share=0.10)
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
the cell-blend framing and `api-design-notes` §11 for the
three-layer reconciliation between cell weights and ε-clip.

The allocation basis is `segment_mean` — every visitor in a segment
gets the same allocation. Per-visitor allocation is not exposed at
the public surface (the per-visitor question doesn't map to how
production serving infrastructure actually routes traffic).

## §4 — Calibration

`posterior.apply_calibration(calibration)` returns a new posterior
with the same numerical samples and the calibration recorded as
applied. Downstream methods then use the calibrated quantiles for
credible intervals and decision probabilities.

```{code-cell} ipython3
calibration = pt.Calibration.from_sweep("clustered_realistic_v1")
calibrated = posterior.apply_calibration(calibration)

print(f"posterior.is_calibrated:  {posterior.is_calibrated}")
print(f"calibrated.is_calibrated: {calibrated.is_calibrated}")
```

The original posterior is unchanged — `apply_calibration` returns a
fresh result, never mutates. `is_calibrated` reflects the applied
state on each. The `analyze()` output delegates the property through:

```{code-cell} ipython3
analysis_pre  = posterior.analyze(hypothesized_segments=["device_type"])
analysis_post = calibrated.analyze(hypothesized_segments=["device_type"])

print(f"analysis_pre.is_calibrated:  {analysis_pre.is_calibrated}")
print(f"analysis_post.is_calibrated: {analysis_post.is_calibrated}")
```

`AnalysisResult.is_calibrated` is a `@property` that reads through to
the underlying posterior, so you can branch decision logic on it
without re-checking the posterior handle.

`calibrated.observed is posterior.observed` — observed-stashing
identity carries through derivations. See
[result objects](../concepts/result-objects.md) §3 for how `view` /
`deep` / `ref` copy semantics interact with `apply_calibration`.

The calibration object itself has a small public surface (`name`,
`applies_to()`); the corrections it carries are private
implementation. The supported way to inspect a calibration is via the
JSON artifact format — `calibration.to_json_artifact()` returns a
documented schema.

## §5 — Decision support

`posterior.monitoring_recommendation(treatment, segment)` returns the
decision-theoretic snapshot — the inputs you compose into a graduation
rule.

```{code-cell} ipython3
monitoring = calibrated.monitoring_recommendation(
    treatment="free_ship",
    segment=None,  # global contrast
)

print(f"decision:                       {monitoring.decision}")
print(f"expected_loss_baseline:         {monitoring.expected_loss_baseline:.4f}/visitor")
print(f"expected_loss_comparison:       {monitoring.expected_loss_comparison:.4f}/visitor")
print(f"expected_value_of_one_more_round: "
      f"{monitoring.expected_value_of_one_more_round:.4f}/visitor")
print(f"probability_positive:            {monitoring.probability_positive:.2f}")
print(f"probability_better:              {monitoring.probability_better:.2f}")
print(f"probability_harmful:             {monitoring.probability_harmful:.3f}")
```

The seven legacy fields (decision, the two expected losses, three
probabilities, thresholds) are unchanged from v0.1.
`expected_value_of_one_more_round` is the v0.2 addition: the
information-theoretic value of running one more round at the same
per-round n, in the same outcome units as the expected losses.

The standard composition:

- **Ship** when `expected_loss_comparison` is below your tolerance for
  N consecutive rounds.
- **Continue** when `expected_value_of_one_more_round` exceeds the
  per-visitor cost of another round of latency.
- **Stop** when EVOR is at-or-below the round cost AND no contrast has
  cleared the ship threshold — the experiment has converged on an
  ambiguous answer.

The library doesn't have an opinion on your thresholds. See
[decision-theoretic inputs](../concepts/decision-theoretic-inputs.md)
for the formulas, when to trust them, and an example custom rule.

## §6 — Hurdle decomposition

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

## §7 — Truth comparison

`posterior.evaluate_against_truth(tree, truth)` is the sim-only
diagnostic. It exists when (and only when) the observed data came
with a planted ground truth — i.e. when you generated the data with
`pt.generators.*` and have access to `bundle.truth`. Production
data never has this.

```{code-cell} ipython3
truth = bundle.truth

tree = posterior.fit_policy_tree(max_depth=3, min_segment_share=0.10)
evaluation = posterior.evaluate_against_truth(tree=tree, truth=truth)

print(f"CATE RMSE:        {evaluation.cate_rmse:.4f}")
print(f"Policy accuracy:  {evaluation.policy_accuracy:.2%}")
print(f"Oracle gap:       {evaluation.oracle_gap_rpv:.4f}/visitor")
```

- **CATE RMSE** — per-visitor error in the recovered conditional
  treatment effect vs the planted one.
- **Policy accuracy** — fraction of visitors whose recommended
  treatment matches the truth-optimal one for their features.
- **Oracle gap** — per-visitor regret of the recommended policy vs an
  oracle policy that always picks the best treatment.

This is the same comparison the SBC calibration sweep does at scale
to fit the corrections in the previous section. Running it on
individual analyses is useful when prototyping a new generator
template, validating that the calibration regime matches your
domain, or onboarding a new analyst to the library.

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
