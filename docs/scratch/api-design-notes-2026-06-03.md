# API design notes — 2026-06-03

Synthesis of the deep read I should have done *before* the previous session
drifted into mistaken API sketches. Written so the next drafting pass starts
from absorbed understanding instead of extrapolation.

**This document is the synthesis. The eventual openspec change for the Layer
0/1 API is a future artifact and is not started here.**

> **Framing correction (from maintainer, this session):**
> `target/sequential.py` today is **a script designed to validate that the
> methodology works**. The work this design session is opening is the
> **shift from validation script to documented public API** that enables
> the same loop both in simulation and on real-world data, through one
> coherent surface.
>
> The script is not a separate thing that continues to live alongside the
> API. It IS the precursor of the API. The shift is what we're now
> designing.
>
> What that means for this document:
> - The current code's *mechanics* — assign → observe → fit on cumulative
>   history → policy tree on the current round → ε-clip → SBC correction →
>   reallocate, with geometric scheduling as a validated option — are the
>   methodology the API has to express cleanly.
> - The current code's *surface* (`TargetingSimConfig.template_name`,
>   `RoundMetrics.cate_rmse`, the `joint` vs `gpu` estimator field,
>   `return_models=True`) is research-script ergonomics. The API redesign
>   replaces that surface, not by adding a separate one but by evolving it.
> - **Single surface, sim mode + real-data mode as passing-shape branches**:
>   pass observed rounds → get posterior + segments + recommendations. Pass
>   a generator (or supply truth alongside observed) → get all of the
>   above *plus* truth-comparison metrics (RMSE vs τ, oracle gap, policy
>   accuracy). Same API. Truth-comparison fields are additive on the
>   result object when the user has truth; absent / explicitly-null
>   otherwise.
> - The API calls into `fit_hurdle_bcf` / `fit_joint_hurdle_bcf` plus
>   policy-tree + calibration machinery directly. There is no separate
>   "validation tool" path under the hood once the API exists; the
>   validation tool's behaviors are subsumed into the public surface
>   (with sim-only metrics gated on having truth).
>
> §1 below reads the current script as **the prototype of the loop**
> we're shipping — to extract the validated methodology + the
> ergonomic mistakes to NOT replicate. §5's strawman sketches the
> public surface that succeeds it.

The structure:

1. What `target/sequential.py` actually does — read as a methodology
   document, not an API specification.
2. What old-tyche taught us about the UX pattern.
3. What pytyche's own concept corpus already commits to.
4. The constraints those three jointly impose on the future API.
5. A strawman API shape — labeled strawman, not a commitment.
6. Things I keep getting wrong — pre-flight checklist for the next pass.
7. Open questions for the maintainer.
8. What is explicitly NOT in scope for this synthesis.

---

## 1. What `sequential.py` actually does

Source: `src/pytyche/target/sequential.py` (1029 lines, read end-to-end this
session).

**This is the prototype of the loop the public API will ship.** It started
life as a script for validating that the assign → observe → fit → segment
→ reallocate methodology works against simulated ground truth. The Layer
0/1 API redesign is the next step: turning the prototype into a
documented public surface that supports both simulation and real-world
data through one set of entry points.

What §1 captures: the methodology choices and empirical findings already
validated in the script (these are kept), and the research-script surface
mistakes the redesign needs to drop (these go).

### The loop, in code-grounded terms

```
for round_idx in range(config.n_rounds):
    n_this_round = _round_n_visitors(config, round_idx)         # fixed OR geometric
    # 1. Generate visitors from a template (sim-only path)
    features_df = sample_features(...)
    truth = compute_potential_outcomes(...)
    # 2. Assign
    if round_idx == 0 or current_segments is None:
        Z, pi = _assign_uniform(...)                            # 50/50, all pi=0.5
    else:
        Z, pi = _assign_by_segments(X, current_segments, eps, rng)
    # 3. Sample observed outcomes
    Y_rev = _sample_outcomes(Z, truth, rng)
    # 4. Accumulate
    all_X.append(X); all_Z.append(Z); all_Y.append(Y_rev); all_pi.append(pi)
    # 5. Fit BCF on the FULL accumulated history
    estimates = _fit_bcf(X_all, Z_all, Y_all, pi_all, config, ...)
    # 6. Policy tree on the CURRENT round's CATEs only
    tau_hat_this = estimates["rpv_cates"][-n_this:]
    cate_samples_this = estimates["rpv_cate_samples"][-n_this:]
    current_segments = _fit_policy_tree(
        X, tau_hat_this, cate_samples_this,
        config.tree_depth, config.epsilon, feature_names,
        sbc_corrections=sbc_corrections,
        allocation_basis=config.allocation_basis,
    )
    # 7. Metrics (requires truth)
    ...
```

### Methodology facts the API must honor (regardless of surface)

These are the validated mechanics, separated from what `sequential.py` exposes
as fields. The API gets to choose a different surface — but the *behavior* has
to remain consistent with what the validation tool proves works.

- **`visitor_schedule` is a first-class field** — currently `"fixed" |
  "geometric"` (line 68), should also accept a user-supplied list of
  per-round visitor counts (real users have known traffic patterns:
  "we'll get 12k week 1, 18k week 2, 35k week 3"). Geometric remains
  the recommended default. Geometric doubles each round
  (`n_visitors_per_round * 2 ** round_idx`, lines 197–201). The batched-
  bandit literature (Perchet et al. 2016, arXiv 1505.00369; Gao et al. 2019,
  arXiv 1910.04959; Esfandiari et al. AAAI 2021) establishes that
  **Ω(log log T) is the BATCH COUNT** needed to match the optimal regret
  of a fully-sequential bandit, with geometric/doubling batches. The current
  pytyche docs cite "Carranza 2022 O(log log T) regret" — this attribution
  is wrong (no matching paper found) and the framing transposes the result
  (the regret is √T-style; log log T is the *number of rounds* needed).
  See §9.1 for the correction. sequential-targeting.md (lines 431–440)
  also cites this incorrectly and needs the same fix.
  **The API must not flatten this to `n_per_round=50_000`.**
- **BCF fits on cumulative data**; policy tree fits on the current round
  only. The user thinks "rounds"; the implementation thinks "cumulative
  history + slice the last round for the tree." The API has to either teach
  the user this or hide it cleanly.
- **`estimator: "joint" | "gpu"` field** (line 70) in sequential.py is a
  validation-harness artifact, NOT a public-API choice. The public API is
  the JAX/GPU path (`fit_joint_hurdle_bcf`) — period. The `"joint"`
  StochTree path exists solely as a benchmarking comparator for the
  validation work; it does NOT ship with the library, and StochTree
  itself should eventually be removed from runtime dependencies (it's
  a bench/dev artifact). The pytyche JAX implementation runs on CPU too
  (slower but functional) — there's no CPU-vs-GPU correctness asymmetry
  that requires StochTree. Runtime detection just warns once when CUDA
  is absent; the same JAX code path runs either way.
- **`allocation_basis: "segment_mean" | "individual"`** (line 87, default
  `"segment_mean"`). `segment_mean` computes `P(segment-mean τ > 0)` across
  posterior draws; `individual` is the share of individual posterior samples
  > 0. sequential-targeting.md lines 219–242 says segment_mean is correct
  for segment-level policy evolution; individual produces "knows but won't
  commit" mushy values. **The future API should keep this knob but default
  to segment_mean and explain why.**
- **`epsilon` clip** (line 61, default 0.10). Applied to `leaf_treat_prob`
  as `clip(p, eps/2, 1 - eps/2)` (lines 530–531, 553). This is the
  controls-retention mechanism — never expose an "off" option. The clip
  applies *after* the SBC `p_benefit` correction.
- **SBC corrections live on disk** in `coverage_correction.json` and
  `ptau_correction.json` (loaded via `_load_sbc_corrections`, lines
  411–454). `_apply_coverage_correction` is **inverse interpolation** — given
  a target *actual* coverage, returns the wider *nominal* to request. The
  forward direction (nominal → actual) is what the correction file
  represents; the function inverts.
- **Adaptive tau-tree count** (lines 89–92, 947–956): when
  `adaptive_tau_trees=True`, the next round's `num_trees_tau` is computed
  from `compute_num_trees_tau(n, d_tau, sigma_tau, ceiling)`. `d_tau`
  defaults to 3 and is updated each round from the count of unique split
  features in the current policy tree; `sigma_tau` defaults to 0.5 and is
  updated from the std of posterior mean CATEs. The `T³` coverage scaling
  in bcf-calibration-at-scale.md is the underlying reason.
- **`RoundMetrics` is sim-flavored.** Fields like `rpv_oracle`, `cate_rmse`,
  `gate_rmse`, `policy_accuracy`, `tpr`, `fpr`, `precision`, `f1` all
  require ground truth from `truth.p0/p1/m0/m1`. The real-data analogue
  cannot have these. The API has to handle the bimodality — same loop, two
  result shapes — without baking template provenance into the config.
- **The seg-Jaccard stability metric** (lines 570–587) is computed on
  binary treat/hold decisions (`leaf_treat_prob > 0.5 → treat`), comparing
  current vs previous round's leaf assignments on the SAME X. This is what
  "segments are stabilizing" means in code.

### What `sequential.py` does NOT validate (open methodology work + API-only gaps)

Two categories here:

**Methodology not yet validated** — these aren't just missing API; the
underlying mechanics haven't been studied yet, so the API can't even commit
to behavior:

- **Multi-arm.** `Z` is binary `{0, 1}`. Multi-arm with per-segment
  best-arm matching is Phase 2 (sequential-targeting.md line 328) — not in
  the validation tool, not validated.
- **Treatment graduation.** Dropping poor-performing arms or promoting
  winners is undefined. Both mechanism and metrics are open research.

**Validated methodology, no API yet** — the loop handles these or could
trivially be extended to handle these; the user-facing surface just hasn't
been built:

- **Hypothesis-declared segments.** All segments today are discovered by
  the policy tree on `sign(τ̂)`. The validation tool doesn't accept
  hypothesized features, but the underlying methodology (BCF fit + policy
  tree) doesn't preclude them — old-tyche's `SegmentBuilder` is the UX
  template.
- **Prose summaries / Insights object.** Pure UX layer; no methodology
  work needed.
- **Real-data mode.** The validation tool always pairs with a generator
  template + ground-truth `truth`. Real-data mode is a passing-shape thing
  (no truth → no eval metrics), not a methodology question.

These map roughly to the surface area of the future v0.2 API work, but the
distinction matters: the first category needs research, the second just
needs API.

---

## 2. What old-tyche taught us (UX pattern)

Source: subagent deep-read of `/var/home/tim/projects/tyche-old/`
(12 docs + src/ + examples; ran this session). Direct quotes preserved
where load-bearing.

### Mission statement (CoreVision.md:5)

> "Make principled, honest Bayesian inference and discovery of causal
> effects in observational and experimental settings accessible to anyone
> who is capable of using Excel."

Pytyche has no equivalent positioning statement. The README is positioning,
but it's positioning the *engineering*, not the user-facing promise. The
overview.md "who this is for" section ("a growth PM, data scientist, or
experimentation engineer who can use Python and pandas but doesn't want to
think about MCMC") is the closest analogue.

### The three-layer API (API-layers.md)

**Layer 1 — the one-liner.**

```typescript
const insights = await tyche.analyze(control, treatment);

insights.summary         // "Treatment increases revenue by 18% [80% CI: 5%, 32%].
                         //  Effect driven by conversion rate (+22%).
                         //  Recommendation: Focus on conversion optimization."
insights.confidence      // "high" | "medium" | "low"
insights.recommendation  // Business-actionable string
```

Hardcoded defaults (`API-layers.md:32-44`, `InterfaceStandards.md:519-527`):
- 80% credible interval (more actionable than 95%; "we're 80% confident X"
  reads better than the standard 95% that scientists default to)
- 5% minimum practical effect threshold
- 10 000 posterior samples
- Business language ("increased by" not "Δ=")
- One decimal place precision
- Decomposition included automatically when applicable (compound model
  detected)
- Negative results phrased as upper bounds ("we can rule out effects > 3%")

**Layer 2 — statistical access.** Old-tyche used a fluent builder
(`tyche.experiment().forMetric('revenue').withControl(...).withTreatment(...)
.analyze()`). The maintainer explicitly does not like the fluent builder
for pytyche. The capability is what to keep: full posterior samples, sample
arrays not point estimates, decomposition as samples (not means), runtime
capability detection on the result object.

**Layer 3 — viz.** Browser-specific in old-tyche; in Python this is whatever
plotting helper the user reaches for. Out of scope for the core library
beyond a small `pytyche.viz` stub that exists today.

### "Constraints are features" (CoreVision.md:85-92)

> "Constraints Enable Clarity: Our causal trees are intentionally limited:
> Max depth 3 (interpretable), Min segment 10% of population (targetable),
> Min effect 2% (meaningful), Bootstrap validation required (stable)."

In pytyche the analogues are:
- max policy-tree depth 3 — already in `TargetingSimConfig.tree_depth = 3`
- min segment size 10% — `DecisionTreeClassifier(min_samples_leaf=50)` is the
  current proxy, hardcoded; needs a percentage-based knob
- min effect 2% — NOT currently enforced anywhere
- bootstrap validation — NOT currently implemented (segment-Jaccard
  stability across rounds is the substitute today)

These should be named, defaulted, documented constraints in the API — not
hardcoded magic numbers. "Constraints as features" is the framing.

### Capability detection on result objects (InterfaceStandards.md:519-527)

> "If compound model used: decomposition included in summary. If mixture
> detected: mentions customer tiers. Negative results: includes upper
> bounds."

Result objects expose `result.has_decomposition()`, `result.has_credible_
segments()`, etc. — the "graduation signals" telling the user when reaching
into Layer 2 will pay off.

### Hypothesis-driven path (ImplementationRoadmap.md:796-806)

```typescript
SegmentBuilder.device('mobile')
SegmentBuilder.timeOfWeek(['Saturday', 'Sunday'])
SegmentBuilder.valueRange(min, max)
SegmentBuilder.newVsReturning()
SegmentBuilder.and(...)
SegmentBuilder.or(...)
```

Old-tyche's hypothesized-segment API is a builder DSL. For pytyche, the
analogue is probably:
- a feature-list shape (`segments=["device_type", "is_returning"]`) — PM-
  friendly, what most growth folks already think in
- with an escape hatch for predicates (`segments=[lambda row: row.device ==
  "mobile"]`) for the cases the feature-list can't express

Old-tyche allows AND/OR composition; pytyche v0.2 can ship feature-list
only and defer predicates.

### Comparison framing (CoreVision.md:168-179)

> **vs cloud A/B**: "They give you averages. We find the segments where
> effects differ, with full uncertainty quantification and stable patterns
> that persist."
> **vs R/Python**: "They require programming and statistical knowledge.
> We provide the same rigor through an intuitive interface that prevents
> common mistakes."
> **vs black-box ML**: "They find fleeting patterns requiring constant
> retraining. We discover interpretable segments that remain true months
> later."

Pytyche's `overview.md` does the vanilla-A/B contrast but does not have
the parallel vs-R-Python and vs-black-box-ML callouts. Worth adding.

### What old-tyche did NOT have

- Multi-round / sequential mechanics — pure single-experiment focus
- GPU support — JS browser-native
- Hurdle-distributed outcomes as a first-class metric family
- Treatment graduation
- Calibration / SBC

These are pytyche extensions — the parts of v0.2 where there's no template
to copy. They're where the design risk actually sits.

---

## 3. What pytyche's own concept corpus says

### `overview.md` (current, has known bugs)

Working bits:
- Multi-round framing
- "discovered, not declared" segments
- ε-clip described correctly as "never sacrificing the measurement
  infrastructure that lets you detect when you were wrong" (lines 66–68)
- Audience defined (growth PM / data scientist / Python+pandas, doesn't
  want MCMC)
- Scale called out (50k–2M visitors per round)

Owed corrections (per the handoff doc):
- BATTLE / I-SPY 2 closing paragraph is still there (lines 97–100) — needs
  to go in the follow-up patch
- "Speed isn't the contribution" framing — missing
- Two-gardens framing — missing
- Hitsch 99.5% interpretability argument — missing (and the attribution
  needs correcting: the 99.5% number is from **Zhang & Misra 2022
  "Coarse Personalization"** arXiv 2204.05793 (EC '24), NOT from
  Hitsch/Misra/Zhang 2024 QME — see §9.1)
- Four-reason rejection of per-visitor propensities — missing
- Empirical miscalibration numbers (0.91 → 0.60 at 30k → 1.2M) — missing,
  vague "systematically too narrow at scale" instead

### `sequential-targeting.md`

This is the **richest** concept doc in the corpus. Load-bearing:

- ~~Hitsch / Misra / Zhang 2024~~ **Zhang & Misra 2022 "Coarse
  Personalization"** (arXiv 2204.05793, EC '24) — "**5 discrete segments recover 99.5% of
  full personalization value**" (lines 52–58, 142–143). This is THE
  interpretability argument; the future API should cite it in docstrings on
  the segment-discovery surface.
- Four-reason rejection of per-visitor propensities (lines 83–105):
  instability, operational opacity ("a 50k-row propensity table is impossible
  for a merchandising team to act on"), statistical complexity (IPW
  variance inflation), scope limitation (per-visitor only works for
  storefront, not cross-channel).
- "Not a contextual bandit" comparison table (lines 199–216).
- Three-arm conceptual model (lines 243–268): Control (clean baseline) /
  Explore (randomized — clean RCT for HTE discovery) / Opt (policy-tree-
  routed value capture). The two-arm impl is "E + O merged" mathematically.
  Stakeholder comm framing: "30% of traffic is learning, 50% is
  personalized." This is the right way to talk to PMs.
- Geometric scheduling caveat (lines 431–440): Carranza 2022's O(log log T)
  result (per §9.1 correction, this should be Perchet 2016 / Esfandiari 2021 / Che & Namkoong 2023; Ω(log log T) is batch count not regret)
  result needs the base batch large enough for BCF to produce informative
  posteriors. At 3% baseline conversion, `n_base < 5000` yields ~30 treated
  conversions per round — too few. The API should warn here.

### `statistical-honesty.md`

The two-gardens framing is **load-bearing** (lines 25–55):
- Garden 1 = algorithmic honesty (overfit search). Solved by calibration
  + prior regularization.
- Garden 2 = operator honesty (cherry-picking from valid outputs). Solved
  by ClaimLevel + contracts.py governance.

But the doc itself is migrated from Stoa (the predecessor) and is
**known-broken**:
- Cross-refs to nonexistent docs (`commerce-intelligence.md`,
  `experiment-decision-journey.md`, `system-architecture.md`,
  `experiment-roadmap.md`) — suppressed in `docs/conf.py:131-147` via
  `suppress_warnings: myst.xref_missing`
- Talks about CausalForestDML / PyMC / PyMC-BART (legacy stack) even
  though pytyche is bartz/JAX
- Frames BCF as "Future Direction" (line 79) when pytyche IS the BCF
  library

This doc needs heavy rewriting eventually. The two-gardens concept itself
is preservable verbatim; the surrounding framing needs to be re-rooted in
pytyche's actual stack.

### `bcf-calibration-at-scale.md`

The empirical miscalibration table (lines 67–82):

| Cumulative n | Coverage (90% nom.) | Width/RMSE | Decision accuracy |
|---|---|---|---|
| 0–30k | 0.91 | 0.88 | 0.69 |
| 30–120k | 0.83 | 0.65 | 0.78 |
| 120–250k | 0.78 | 0.45 | 0.83 |
| 250–500k | 0.73 | 0.35 | 0.88 |
| 1.2M+ | 0.60 | 0.31 | 0.91 |

Plus: "Decision accuracy (CATE sign) improves with n from 0.69 to 0.91.
Overconfident-wrong allocation decisions are rare (2–4%, flat across
scales). The problem is specifically that CIs are too narrow." (lines
47–49)

This is the load-bearing empirical claim. The overview, the README, and any
"why SBC?" docstring should cite the actual numbers, not "systematically
overconfident at scale."

### `bcf-public-api` (the locked inference spec)

The current public surface is **inference-engine primitives**:
`fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf` (composer),
`fit_joint_hurdle_bcf` (shared-tree), `GPUBCFConfig` (25 fields),
`ContinuousGPUBCFResult` / `BinaryGPUBCFResult` / `JointGPUBCFResult`.

These are locked by spec with snapshot-pinned fingerprints. The future
Layer 0/1 API has to be **additive** on top of this — calling into
`fit_joint_hurdle_bcf` etc., not replacing them. The high-level API is a
new layer above `pytyche.bcf.*`, not a rename of it.

---

## 4. Constraints the future API has to honor

Synthesizing 1–3, the future Layer 0/1 API must:

### Geometric schedule is first-class

The schedule is a **first-class concept**, not a flat-integer parameter.
Either a discriminated union/`Schedule` type or two named constructors:

```python
schedule = pytyche.GeometricSchedule(initial=10_000, growth=2.0)   # recommended default
schedule = pytyche.FixedSchedule(per_round=50_000)
schedule = pytyche.ExplicitSchedule([12_000, 18_000, 35_000])      # user-supplied list
```

Not:

```python
experiment(n_per_round=50_000, n_rounds=3)  # NO — flattens the real choice
```

### Mode bimodality without template-provenance leak

Same loop, two ways in:
- **Real-data mode**: hand it observed rounds (covariates, treatment,
  outcomes, propensities). No truth; eval-style metrics are unavailable.
- **Sim/calibration mode**: hand it a generator (built-in template or
  user-supplied DGP). Truth is present; eval-style metrics are populated.

The mode is determined by **what gets passed in**, not by a config flag.
Don't replicate `TargetingSimConfig.template_name` on the public API —
that's a simulation-runner detail.

### ε-clip is universal among ACTIVE arms; dropping is a separate operation

Two distinct operations, often conflated:

- **ε-clip** applies to arms that are IN the experiment. For each
  segment, every active arm gets ≥ ε/K floor (where K is the active
  arm count). Never zero among active arms. The API can let the user
  adjust `epsilon` but must not let them set it to 0.
- **Dropping an arm** REMOVES it from the experiment entirely. No
  allocation to that arm in any segment. The remaining (K-1) arms
  still have ε/(K-1) clip among themselves. This is the right way
  to "turn off" a consistently-underperforming treatment — not
  ε-clipping it to ε/2.

For the API:
```python
# Round N: 3-arm experiment
result_N = pt.experiment(
    treatments=['low_promo', 'free_ship', 'one_click'],
    rounds=[r1, r2, ..., rN],
    ...
)

# Recommendation surfaces dropped treatments
print(result_N.next_round.dropped_treatments)
# → ['free_ship']  (e.g., consistently null/negative across segments)

# Round N+1: user drops the underperforming treatment
result_Nplus1 = pt.experiment(
    treatments=['low_promo', 'one_click'],   # free_ship gone
    rounds=[r1, r2, ..., rN, rNplus1],
    ...
)
# ε-clip now applies to K=2 active arms; free_ship not allocated anywhere
```

The decision to drop is the operator's (per the "graduation out of
library scope" framing — pytyche signals, operator decides). The
mechanism for dropping is just "don't include that treatment in the
next call's `treatments=[...]` list."

**Open question on the current sequential.py code**: I don't see
explicit drop/mask in the current `_assign_by_segments` — every leaf
just looks up `leaf_treat_prob` with ε-clip floor. Worth a git history
check to confirm whether dropping was ever implemented or is new
v0.2 work. (See §9.11.)

### Calibration is on-path, not bolted on

A user doing the canonical flow gets recalibrated posteriors by default.
"Apply a shipped correction" is a how-to guide, not a separate API call
the user has to remember. Three states:
- Pytyche ships pre-fit corrections for the DGP-family the user picked
  → applied automatically
- User has truth (sim mode) → fit corrections on the current sweep
- User has neither → loud warning, surface uncorrected posteriors with
  explicit "uncalibrated" labels in the result object

### Result objects must distinguish what they CAN claim

- `result.summary` (Layer 1 prose) only references quantities the result
  has the data to back. Sim-mode results can include "RMSE vs truth";
  real-data results cannot.
- `result.has_*()` capability methods are the runtime-detection pattern.
- ClaimLevel from `contracts.py` is the existing typed scaffolding for
  this — surface it on Layer 1 outputs.

### Constraints named and surfaced

The interpretability constraints (max depth, min segment size, min
effect, segment stability) get named fields with defaults. Hardcoded
magic numbers (`min_samples_leaf=50` in `_fit_policy_tree`) become
proportion-based defaults the user can read off.

### The API succeeds the script — not a wrapper over it

The locked inference surface (`fit_hurdle_bcf`, `fit_joint_hurdle_bcf`,
`GPUBCFConfig`, the result dataclasses) is not changing — those are the
mid-level primitives the public API will call into.

The public API is the **successor** to `run_sequential_targeting`. It
calls `fit_joint_hurdle_bcf` plus the policy-tree machinery plus the
calibration machinery directly. The research-script shape
(`TargetingSimConfig.template_name`, `RoundMetrics.cate_rmse`,
`return_models=True`, the `joint` vs `gpu` estimator branch, generator
templates as identifiers) does not survive into the public API. Its
behaviors are subsumed:

- Sim mode is identified by *the user passing a generator (or truth
  alongside observed data)*, not by a `template_name` field on a config.
- Truth-comparison metrics like RMSE / oracle gap / policy accuracy
  become **additive fields on the result object**, populated when the
  user has truth, absent / `None` otherwise. Real-data users never see
  them; sim users get them automatically.
- Estimator selection disappears from the public surface entirely. The
  public API is GPU-only (with the runtime warn-once on no-CUDA). The
  StochTree `joint` path is a **benchmarking comparator** against the
  previous CPU-only method — it lives behind bench / test scripts, not
  on any documented user-facing API.
- `return_models=True` becomes a documented "give me the raw posterior"
  capability (`result.posterior`) rather than an opt-in flag.

The validation tool's *methodology* keeps running in the test suite and
in the calibration pipeline — but as user code that calls the new public
API, not as a parallel surface.

---

## 4.5. The L1 / L2 / L3 mapping (decided 2026-06-03)

The API layers established in old-tyche's `docs/API-layers.md` carry
directly into pytyche. The "two tiers" wording from earlier in this
session was just L1 + L2 by another name.

### Layer 1 — `pt.experiment(...)`

Cell-aware experimentation protocol surface. The "you run an experiment
and get back PM-readable findings + a next-round recommendation a
junior or an agent could act on" entry point. THE library entry point
for the Excel-PM profile and for the agentic-loop use case.

**Input:**
- `rounds`: list of `RoundData` carrying observed visitors + the cell
  structure that produced them
- `treatments`: list of candidate intervention names
- `schedule`: `GeometricSchedule` or `FixedSchedule`
- `hypothesized_segments`: feature names PMs want segmentation across
- `calibration`: shipped name / path / `.skip()`
- ...

**Output:** Result object with:
- `summary`: prose, round-aware, multi-paragraph
- `recommendation`: action sentence (drop treatments, add variants,
  cell weight rebalancing)
- `confidence`: `"high" | "medium" | "low"`
- `next_round`: structured `NextRoundPlan` — cell weights, tree
  variants, treatment list, graduation-candidate signal. JSON-able for
  agentic consumers.
- `cells`: per-cell observed performance
- `segments`: per-segment, per-treatment CATE summary (`list[SegmentFinding]`)
- `has_graduation_candidate()`, `has_dropped_treatments()`,
  `has_variant_comparison()` — capability methods (graduation signals
  in old-tyche's terminology)
- `posterior`: drops down to L2 for power users
- `history[i]`: per-round snapshot (segments, decisions, posterior
  summary, allocation actually used)
- `truth_comparison`: populated only in sim mode

**Why L1 is cell-aware:** the cell structure is exactly the
formulaic-pattern abstraction the Excel-PM and the agentic-loop both
need. The library makes the experiment shape legible without requiring
the user to learn the statistical machinery.

### Layer 2 — `pt.discover_segments(...)` (name TBD)

Atomic statistical surface. No cell concept. Multi-treatment per-visitor
data in, posterior + CATE + segment decisions out.

**Input:** `X`, `Z` (categorical over treatments), `Y`, `propensity`,
`treatments=[...]`, optionally `hypothesized_segments`, `epsilon`,
`max_segment_depth`, etc.

**Output:** per-treatment CATE samples, `SegmentDecision` per segment,
full `JointGPUBCFResult` for each contrast, policy tree (sklearn
`DecisionTreeClassifier`).

**Why L2 exists separately:** power users, methodology developers,
calibration sweeps, anyone whose experiment platform doesn't match the
cell pattern. Same machinery L1 calls into; cell metadata stripped.

### Layer 3 — viz

- **matplotlib** for v0.2 static plots — embedded in docs, in the
  killer demo, on Result rendering (`result.plot_segments()`,
  `result.plot_allocation_flow()`, etc.)
- **arviz** for internal fit / posterior diagnostics — standard idiom,
  already a declared dep
- **Future interactive port** of tyche-old's d3 work (`/var/home/tim/
  projects/tyche-old/src/ui/`) is on the roadmap, not v0.2 scope

---

## 5. Strawman API shape (STRAWMAN — not a commitment)

Labeled-strawman. Names and shapes are placeholders. The forcing function
is the E2E tutorial, which doesn't exist yet. This is here to make the
constraints concrete enough to argue about.

**Important framing**: this is the **public API the script becomes**, not
a separate surface that sits next to it. One API; sim and real-data are
passing-shape branches. Methodology work (sweeps, SBC fitting,
calibration) becomes user code that calls the same public API, layering
in sim-only configuration (a generator, a truth bundle) at call time.

> **Update from explore session 2026-06-03**: corrections below from
> reading stoa-stack's `experiment-assignment` spec + the
> `confidence-aware-allocation` proposal + maintainer reframes. Key
> reframes:
>
> - **Allocation is YAML-configured weighted-variant assignment with
>   deterministic visitor hashing**, not request-time Thompson sampling.
>   pytyche emits per-segment per-treatment weights; the production
>   allocation system serves them via hash-based routing.
> - **The experiment structure is two-level: cells × treatments.**
>   Cells are allocation cohorts (Control / Explore / OptimizedV1 /
>   OptimizedV2 / ...). Treatments are candidate interventions
>   (e.g. `low_price_promo`, `free_ship`, `one_click_checkout`). Each
>   cell has a rule for picking a treatment per visitor: Control picks
>   baseline, Explore picks random across treatments, Optimized cells
>   each ship a specific policy tree variant. Multiple optimized
>   variants in one round is a first-class capability — organizations
>   run head-to-head segmentation approaches.
> - **Multi-arm at the estimator level: v0.2 ships joint multivariate
>   hurdle BCF (Option 3).** Not a research project — integration of
>   bartz's already-merged multivariate primitives (PRs #98, #99; #100
>   in-progress for mixed binary-continuous) with pytyche's existing
>   joint-hurdle shared-topology mechanism extended from dual scalar
>   leaves → dual K-vector leaves. The earlier framing in this session
>   "K-1 contrasts is mechanical extension" was wrong in specific ways
>   the critical review caught: (a) no information sharing across arms
>   via the shared prognostic μ surface, (b) argmax over noisy
>   independent contrasts has selection bias / winner's curse on
>   max-of-K, (c) control-data reuse across K-1 contrasts violates
>   independence. At realistic K=5-10 + marginal power, these aren't
>   theoretical concerns — they bite. Cross-arm learning via shared μ
>   is the load-bearing efficiency win. Option 2 (shared-μ,
>   independent-τ) is the scope hedge if Option 3 implementation
>   overruns. K-1 independent contrasts is NOT the v0.2 plan; it's
>   only the fallback-of-last-resort if both Options 2 and 3 prove
>   un-shippable. See §9.2 for the full decision rationale and §9.2.5
>   for the related Thompson-over-three-regime allocation choice.
> - **Allocation policy is Thompson sampling, ε-clipped** — not the
>   three-regime step function from stoa-stack's `confidence-aware-
>   allocation` design. Per segment: `allocation[arm] = P(arm is best
>   in segment | joint posterior)`, then clip each entry to at least
>   ε/K and renormalize. Continuous magnitude-aware response to
>   posterior evidence; no discretization thresholds to defend. The
>   stoa three-regime design's "88% estimation error / 12% boundary
>   error" motivating data actually argues FOR magnitude-aware
>   allocation, not discrete regimes. Each segment still produces a
>   `SegmentDecision` with `best_arm`, `confidence` (= max(allocation)),
>   `ci_width`, and `allocation: dict[arm_name, weight]`; an optional
>   `regime_label` (`"exploiting"` / `"exploring"`) can be derived from
>   a confidence threshold for prose-summary purposes but does NOT
>   drive allocation.
> - **Default round 1 structure (no priors) is Control + Explore only.**
>   Doubling-batch schedule is the exploration policy (Perchet 2016 /
>   Esfandiari 2021 / Che & Namkoong 2023 — Ω(log log T) BATCHES suffice
>   to match a fully-sequential bandit; the cited "Carranza 2022
>   O(log log T) regret" attribution was wrong, see §9.1). When the user
>   has no priors, pytyche constructs this default round-1 cell
>   structure from `treatments` + `schedule` + `hypothesized_segments`
>   automatically. **The default is not the only option.** In practice,
>   experimentation rarely starts in a vacuum — practitioners often
>   have strong priors from historical work that justify starting with
>   significant Optimized allocation in round 1. The API supports this
>   via explicit `initial_cells=...`: seed an Optimized cell with a
>   hand-edited policy tree, or with a tree loaded from a previous
>   campaign's final state. The strong-prior case is also where
>   agentic loops with cross-campaign learned priors live.
> - **Graduation is out of library scope.** Pytyche exposes "this
>   variant has consistently outperformed Control over N rounds" as
>   structured data; user (or agentic loop) decides whether to
>   promote.
> - **No stoa adapter in v0.2 core.** Stoa was the deployment-shape
>   reference. Direct integration is deferred (could ship as a separate
>   package, or remain the maintainer's internal helper). The public
>   API emits structured `NextRoundPlan` data; YAML formatting is on
>   the user.
> - **API tiers map onto the established L1 / L2 / L3 split** from
>   old-tyche's `API-layers.md` (see §1.1 below). Use that terminology
>   throughout, not the "tiers" I was inventing.

### Real-data canonical path

```python
import pytyche as pt

# Round 1: uniform allocation, observe.
round_1_data = pt.RoundData(
    X=..., Z=..., Y=..., propensities=...,
    feature_names=[...],
)

# Round 2 onward: pass cumulative history.
exp = pt.experiment(
    rounds=[round_1_data, round_2_data],
    schedule=pt.GeometricSchedule(initial=50_000, growth=2.0),
    hypothesized_segments=["device_type", "is_returning"],
    epsilon=0.10,
    max_segment_depth=3,
    min_segment_share=0.10,
    calibration=pt.Calibration.shipped("ecommerce_revenue_v1"),  # or .from_sweep(...) / .skip()
)

result = exp.analyze()

# Layer 1 — prose
print(result.summary)
# "Round 2 of 3. Mobile-returning visitors respond strongly (+9.4% RPV,
#  90% credible 5.2-13.6%). Desktop-new shows no effect (90% credible
#  -1.1 to +1.4%). Recommendation: narrow next round toward mobile-
#  returning; keep desktop-new at controls floor (5%) to detect drift."
print(result.confidence)        # "high" | "medium" | "low"
print(result.next_round_plan)   # human-readable allocation rule

# Layer 1.5 — segment view
for seg in result.segments:
    print(seg.name, seg.effect, seg.credible_interval, seg.population_share)
    # e.g. "mobile-returning  +0.094  (0.052, 0.136)  0.31"

# Layer 2 — posterior access
post = result.posterior            # full JointGPUBCFResult
post.rpv_cate_samples              # (n, S) numpy array
post.has_decomposition()           # True for hurdle fits
decomp = post.get_channel_decomposition()  # conversion vs severity
```

### Sim / calibration mode — same API, additive sim inputs

The sim mode is **not a separate function**. It's the same `pt.experiment(...)`
call with a generator added, which makes truth available, which makes the
truth-comparison metrics populate on the result.

```python
exp = pt.experiment(
    rounds=None,                                       # no observed rounds
    generator=pt.generators.TEMPLATES["clustered"](effect_scale=0.2),
    schedule=pt.GeometricSchedule(initial=10_000, growth=2.0),
    n_rounds=3,
    epsilon=0.10,
    max_segment_depth=3,
)

result = exp.analyze()

# Same prose / segments / posterior fields as real-data mode
print(result.summary)
for seg in result.segments: ...
post = result.posterior

# PLUS truth-comparison fields (populated because we have a generator)
result.cate_rmse              # float
result.oracle_gap             # float — best-case minus our policy
result.policy_accuracy        # float — frac matching oracle decision
```

For power sweeps and SBC pipelines (which need *many* replicate runs to
average over), a thin layer composes:

```python
power = pt.power_simulation(
    experiment_factory=lambda seed: pt.experiment(
        generator=pt.generators.TEMPLATES["clustered"](
            effect_scale=0.2, seed=seed,
        ),
        schedule=pt.GeometricSchedule(initial=10_000, growth=2.0),
        n_rounds=3,
    ),
    n_replicates=100,
)
# Each replicate is a `result`; power_simulation aggregates them.
```

This keeps the single-experiment API as the load-bearing surface; power
+ SBC are aggregations over it.

### Things to push back on in this strawman

- `pt.experiment(rounds=[...])` reads heavily — `experiment` is the better
  name than `Study` per the maintainer, but it's still not great. Possible
  alternatives: `pt.program(...)`, `pt.campaign(...)`, `pt.cycle(...)`, or a
  verb form `pt.discover(rounds=[...])` / `pt.enrich(rounds=[...])`. None
  of these feel great either. Defer naming to the maintainer.
- The strawman has the user calling `exp.analyze()` — but does each round
  re-fit or does `.analyze()` only fit once? The current sequential.py
  re-fits per round. The natural pattern is `exp.add_round(round_n_data);
  exp.analyze()` returning the round-N result.
- Multi-arm is not represented. Adding a fourth arm would mean
  `RoundData.Z` becoming `(n,)` int over `{0, 1, 2, 3}`. Plumb through but
  defer impl.
- `calibration=pt.Calibration.shipped(...)` is fine in concept but the
  "shipped" registry doesn't exist yet — `calibrate/` has the harness, no
  pinned artifacts. v0.2 likely ships either `.from_sweep(path)` or
  `.skip()` only; the shipped registry is v0.3+.

---

## 6. Pre-flight checklist — things I keep getting wrong

I have a track record of these errors. Before drafting any API code, copy
or grep through these:

- [ ] **No BATTLE / I-SPY 2 references.** Grep for `BATTLE` and `I-SPY`
  across the diff. The previous session reintroduced this in
  `overview.md`'s closing paragraph after explicit agreement to drop it.
- [ ] **Geometric schedule is first-class** in every API sketch. Default
  `n_per_round` was wrong in the last session.
- [ ] **`Study` is not the class name.** `experiment` is closer, still
  open.
- [ ] **GPU is the install default.** `pip install pytyche` gets GPU JAX
  + bartz + numpyro. `[gpu]` extra is for upgrading from default-CPU to
  CUDA when needed — but the locked decision says default install gives
  a working CPU library and `[gpu]` upgrades; check the handoff doc
  carefully — there's conflicting wording across the last two sessions.
- [ ] **`# ... unpack ...` placeholder comments are NOT runnable code.**
  Doc examples either work or get removed.
- [ ] **JAX_PLATFORMS=cpu in tutorials is a CI-mechanism leak.** Hide via
  a custom MyST directive or move out of the visible code path.
- [ ] **Verbose install paragraphs in tutorials are a smell.** The basic
  intro tutorial doesn't need to discuss CI verifiability or sizing.
- [ ] **Citations need numbers, not adjectives.** "Systematically
  overconfident" → "coverage drops from 0.91 to 0.60 at 30k → 1.2M."
- [ ] **The fluent builder is out.** No `.forMetric().withControl()`
  chains. Class instantiation + keyword args.
- [ ] **Don't retroactively rewrite history.** The migration scenario in
  the docs-site spec was edited in the previous session; that was wrong
  and got reverted. Don't repeat.
- [ ] **Sim-mode vs real-data is a passing-shape distinction, not a
  config flag.** No `template_name` field on the public class.
- [ ] **`fit_hurdle_bcf` is the canonical low-level entry point.** The
  high-level API wraps it; the low-level call stays callable for power
  users.
- [ ] **The locked `bcf-public-api` spec is not in scope for changes.** Any
  refactor of `GPUBCFConfig` etc. would need its own openspec change
  with deprecation. The Layer 0/1 work is additive.
- [ ] **K-1 contrasts is NOT "mechanical extension."** It's a methodological
  compromise (selection bias on argmax, no information sharing across
  arms, control reuse violates independence). Acknowledge as compromise
  with v0.3+ upgrade path to joint multinomial BCF. Don't frame it away.
  See §9.2.
- [ ] **CUPED is not a v0.3 candidate.** Bayesian conditioning on
  pre-period covariates in X gets the same variance reduction
  structurally. "Implement CUPED" is a frequentist category error;
  the actual useful idea is docs guidance on which pre-period covariates
  to include in X.
- [ ] **Grep for "Carranza 2022" before any spec/doc edit.** The cited
  attribution and the "O(log log T) regret" framing are both wrong.
  Use Perchet 2016 / Esfandiari 2021 / Che & Namkoong 2023 + correct
  "Ω(log log T) BATCHES" wording. See §9.1.
- [ ] **Grep for "Hitsch" and "99.5%" before any spec/doc edit.** The
  99.5% number is from Zhang & Misra 2022 "Coarse Personalization"
  (arXiv 2204.05793, EC '24), NOT from Hitsch/Misra/Zhang 2024 QME.
  Both papers are relevant; cite the right one for the right claim.
- [ ] **Empirical claims need sourcing.** "90+% of optimization efficiency,"
  "80%+ patterns persist over 3 months," "most teams operate by gut" —
  flag as folk wisdom needing maintainer-experience attribution or
  own-data benchmark. See §9.6.
- [ ] **Distinguish observational-causal + frequentist-testing concerns
  from Bayesian designed-experiment realities.** Pytyche is
  designed-experiment + Bayesian-decision-theoretic by construction.
  Don't import worries from adjacent paradigms that don't apply:
  - **Observational-causal**: propensities are KNOWN at assignment
    time (recorded, not estimated); positivity is enforced by ε-clip;
    assignment-mechanism misspecification is structurally impossible.
    No CUPED needed (BCF conditions on X natively).
  - **Frequentist-testing**: low n doesn't mean "the test fails to
    detect" — the posterior just IS wide and the decision rule
    responds to that uncertainty correctly. Low power degrades to
    near-uniform allocation, not failure/misleading results.
  - Four errors this session from skipping this filter (CUPED,
    propensity-misspec, low-conv-as-failure, low-n-falls-apart).
  See §9.10.
- [ ] **Don't undersize K.** Multi-variant cells + multiple candidate
  treatments easily reaches K=5-10 in realistic operating regimes.
  K=3 is the floor for the simple intro demo, not the typical case.
  Estimator + methodology choices need to work at K=5-10, not just
  K=3. See §9.2.
- [ ] **Filter subagent / lit-review output through pytyche-specific
  design knowledge before propagating.** Subagent reports are raw
  material — they don't have the design context this session built
  up. Before integrating a critique or "world is ahead" item: does
  it actually apply to pytyche's hurdle-for-low-conversion design?
  To pytyche's designed-experiment-with-known-propensities setup?
  To pytyche's BCF-conditions-on-X-natively architecture? Three
  errors this session from skipping this filter (CUPED, propensity-
  misspec, low-conv-as-failure). See §9.7 for the low-conv example
  specifically.

---

## 7. Open questions for the maintainer

Don't draft without resolving these. None of them are answerable from the
code; all are design calls.

1. **Top-level class name.** ~~`experiment` is the maintainer's lean
   but not final.~~ **Resolved 2026-06-03: `pt.experiment(...)` is
   decent — proceed with that.** Candidates we considered:
   `pt.Experiment(...)`, `pt.Program(...)`, `pt.Campaign(...)`,
   `pt.Cycle(...)`, verb-style `pt.discover(...)` / `pt.enrich(...)`.

2. **Prose summary mechanism.** Templates (deterministic, PR-reviewable,
   what old-tyche planned) vs LLM call (more natural, runtime dep, harder
   to test) vs both. The maintainer's nemotron-docs-agent project lives
   in the same space — would the prose layer share infra with it, or be
   self-contained?

3. **Hypothesized segments — features only, or features + predicates?**
   Feature-list (`segments=["device_type", "is_returning"]`) is PM-friendly
   and covers the 80% case. Predicates (lambda or expression DSL) cover
   the rest. Ship features-only in v0.2 and defer predicates? Or ship both?

4. **Multi-arm in v0.2 surface, even if unimplemented?** Even an empty
   `treatments=[ "control", "A", "B" ]` field that today only accepts
   length-2 lists would future-proof the API. Or hold the surface clean
   and add multi-arm as a non-breaking extension later?

5. **Calibration registry.** Does v0.2 ship pinned correction artifacts
   for common DGP-families (e.g. `ecommerce_revenue_v1`), or only the
   `.from_sweep(path)` / `.skip()` paths with the user fitting their own?
   The shipped path requires running and pinning the SBC sweeps now.

6. **Round-by-round vs all-at-once invocation.** Does the user call
   `exp.add_round(data); result = exp.analyze()` per round (stateful
   experiment object), or does each `exp = pt.experiment(rounds=[...])`
   construction take the full history (functional)? The functional shape
   is easier to test; the stateful shape matches how growth teams
   actually work (ship round → get results → ship next round).

7. **What "treatment graduation" actually means.** Currently undefined
   in code. Is it: drop arms with `P(τ > 0)` below threshold? Promote
   the round-3 winner to a global rollout? Both? Worth one design doc
   round before any API surface for it.

8. ~~**Three-regime allocator: is it actually beating Thompson?**~~
   **Resolved 2026-06-03: ship Thompson sampling with ε-clip, drop
   three-regime.** Magnitude-aware allocation responds correctly to
   posterior evidence; arbitrary discretization adds no demonstrable
   value. Per segment: `allocation[arm] = P(arm best in segment)` from
   joint posterior, clipped to ε/K floor per arm, renormalized.
   Naturally extends to multi-arm. The "regime" concept (exploiting /
   exploring) survives only as an optional UX label derived from
   `max(allocation)` for prose-summary purposes; it does NOT drive
   allocation. Empirical A/B on the sweep harness is now just a
   no-surprises check (confirm Thompson doesn't have unexpected
   failure modes on validated DGPs), not a design-decision arbiter.

9. **Default decision rule for graduation signal.** The
   "graduation explicitly out of library scope" framing reads as
   punt — Statsig/Optimizely/Eppo/GrowthBook all ship default
   decision rules the operator can override. Ship a default
   expected-loss threshold on the L1 result (`expected_loss_if_ship`
   below some threshold + sustained-over-N-rounds → graduation
   candidate). Operator can override the threshold; we don't
   automate the decision. See §9.5 constructive note.

10. **Option 2 vs Option 3 scope hedge for v0.2.** Default is
    Option 3 (joint multivariate hurdle BCF) in v0.2 — the right
    statistical answer given marginal power + realistic K=5-10.
    Option 2 (shared-μ, independent-τ) is the scope hedge if
    Option 3 implementation overruns: ships the prognostic-sharing
    efficiency win without requiring multivariate-leaf math.
    Decide at spec-writing time based on actual scope estimate
    (with calibration log applied to the estimate).

---

## 7.5. The killer demo — comparison-driven canonical example

Added in explore session 2026-06-03 after the maintainer crystallized the
shape of the canonical demonstration artifact.

> **The killer demo is a side-by-side comparison**: conventional A/B/C
> testing with simple sequential hypothesis testing, vs pytyche's
> segment-discovery + targeted-arms approach. Same DGP, same visitor
> budget, same candidate treatments — different analyses. Stage by
> stage. With graphs.

This isn't "the canonical tutorial" in the polite sense. It's the
**forcing function**: the API design has to support producing this demo
honestly, with both paths runnable from the same library, plots that
look right, and a step-by-step round walkthrough that survives
re-execution in CI.

### What the demo demands from the public API

1. **Conventional A/B/C as a callable from the same library** —
   `pt.compare.simple_ab_test(...)` or equivalent. Comparison
   credibility depends on the conventional path NOT being a strawman.
2. **Plotting / visualization helpers** —
   - per-arm mean with CI (bar chart)
   - segment × arm heatmap with credible intervals
   - cumulative lift over rounds
   - allocation flow (sankey or stacked bar) round-by-round
   - coverage degradation over n (the calibration narrative)
3. **Stage-by-stage history on the result** —
   `result.history[round_idx]` for the demo walkthrough. We already
   chose "single result, latest state, with history attached" for the
   result shape — this is the spot that pays off.
4. **Same-scenario sim** — the demo uses pytyche's generator to produce
   visitor + outcome data for BOTH paths. Same data, different
   analysis. Fair comparison.
5. **Honest authoring of the conventional path** — sequential testing
   with global means + 95% CIs + winner-takes-all rollout. Not a
   hobbled strawman.

### Open design choices surfaced by the demo

- **Is `pt.compare.*` real library surface or demo-only?** Real
  surface means we ship + maintain a conventional A/B helper as part
  of the library. Demo-only means scipy.stats called from the
  notebook. Surface gives us "we know what we're competing with" but
  bloats the API.
- **Plotting stack (decided)**:
  - **matplotlib** for static plots in docs / Result rendering — the
    starting point for v0.2.
  - **arviz** for internal fit + posterior diagnostics — we already
    declare arviz as a dep; standard idiom for Bayesian fit checking.
  - **Interactive d3 viz**: tyche-old (`/var/home/tim/projects/tyche-
    old/src/ui/`) has extensive native d3 work that could be ported
    or adapted. NOT v0.2 scope; future-roadmap candidate when an
    interactive layer becomes worth shipping.
- **Sphinx tutorial vs Jupyter notebook vs myst-nb**: myst-nb (Jupyter
  notebook rendered through Sphinx with execution) seems right — gets
  plot rendering + reproducible execution + lives in the docs tree.

### Demo scenario + comparison structure (decisions from explore session)

**The DGP**: use the v2 generator shape (`V2GeneratorConfig` +
`generate_v2_core`) with the `clustered_realistic` template
(`pytyche.generators.scenarios.TEMPLATES["clustered_realistic"]`).
That template's own docstring calls it the "primary scenario for
sequential targeting validation" — it's a 4-cluster e-commerce
mixture with additive within-cluster signal terms and independent
`effect_scale` / `hte_scale` knobs. It's also what the SBC
calibration sweeps use (the source of the 0.91 → 0.60 coverage table
in `bcf-calibration-at-scale.md`).

Not basic `clustered` — that template is too thin to show the
heterogeneity narrative the demo needs.

**The conventional column** for the simple intro is the **naive
growth team** path: look at arm means each round, pick winner by raw
mean, decide continue-or-rollout by gut. Maintainer's call —
realistic about how most teams actually operate; risks feeling
uncharitable, but honest.

**Follow-up comparison docs (separate, not v0.2 scope)** drill into:
- Sequential alpha-spending frequentist (Pocock / O'Brien-Fleming)
- Non-segmented Bayesian baseline (isolates the segmentation
  value-add specifically)
- Online bandit / GRF (causal forest) comparisons

These layer in *which part of pytyche is doing the work* — the BCF?
the segmentation? the calibration? — for readers who want to drill
past the simple intro.

### Why this matters for the openspec change scoping

When the API redesign goes into openspec, the killer demo is **part of
the change**, not a follow-up. The doc is the acceptance criterion: if
the comparison demo can't be produced honestly with the new API, the
API isn't done. This is the first real test of the docs-included SDLC
the maintainer flagged at the end of the previous session — the doc
ships with the code, the doc tests run in CI, and the demo is what
sells the library.

---

## 8. Explicitly NOT in scope for this synthesis session

Per the maintainer's last instruction in the previous session ("it should
absolutely NOT start on the follow up patch immediately"):

- The MR 8 follow-up patch (the 7 corrections owed) — held until the
  maintainer signals to start.
- The install + runtime detection MR — held until the maintainer signals.
- Any code or spec changes in `src/`, `openspec/`, `docs/concepts/`,
  `docs/tutorials/`, `docs/getting-started/`.
- The E2E adaptive-enrichment tutorial draft itself.

What IS in scope for this session: this synthesis doc. That's it.

---

## 9. External critique + lit review integration (2026-06-03)

Two rounds of external review ran in this session: an adversarial critical
review of the design framing, and a broad practice + literature survey on
the web. This section consolidates findings into actionable updates. The
full reviews live in the transcript; the load-bearing items are pulled
forward here.

### 9.1 Citation corrections (blocking v0.2 spec writing)

Two specific corrections needed before any spec or doc edit references
them:

**(a) The "Carranza et al. 2022 O(log log T) regret" citation is wrong.**
- No matching paper found on the web.
- Candidates near it: Carranza & Athey 2023 (federated offline policy
  learning, not batched-bandit); the unpublished Carranza /
  Krishnamurthy / Athey contextual bandits paper (not log log T).
- Actual canonical references for batched-bandit theory: **Perchet et
  al. 2016 (arXiv 1505.00369)**, **Gao et al. 2019 (arXiv 1910.04959)**,
  **Esfandiari et al. AAAI 2021** — they establish that **Ω(log log T)
  is the BATCH COUNT** needed to match a fully-sequential bandit's
  optimal regret, with geometric/doubling batches. The regret itself
  is √T-style; what you get is "log log T rounds suffice."
- Closest modern industrial paper: **Che & Namkoong 2023 "Adaptive
  Experimentation at Scale" (arXiv 2303.11582)** for flexible batches
  with delayed feedback.
- **Action**: grep for "Carranza" in `docs/concepts/sequential-targeting.md`
  and replace with proper references + correct framing. Same for any
  spec / proposal that cites it.

**(b) The "Hitsch/Misra/Zhang 2024 — 5 segments recover 99.5%" attribution
is misplaced.**
- The actual quote ("recoups over 99.5% of expected incremental profits…
  offering only five unique treatments") is from **Zhang & Misra 2022
  "Coarse Personalization"** (arXiv 2204.05793, published at EC '24).
- The 2024 Hitsch/Misra/Zhang QME paper ("Heterogeneous treatment
  effects and optimal targeting policy evaluation," QME 22:115-168) is
  a methodological paper on off-policy evaluation — adjacent but not
  the source of the 99.5% headline.
- Both are relevant; cite the right one for the right claim. Also
  worth knowing: the 99.5% result is from a food-delivery promotions
  RCT with continuous outcomes; not yet replicated for zero-inflated
  or multi-armed beyond promo levels. Cite as supporting evidence
  with domain-specificity acknowledged.
- Counter-evidence to flag: **Shchetkina 2024 "When Is Heterogeneity
  Actionable for Personalization?"** (arXiv 2411.16552, withdrawn for
  licensing) reports 18% vs 4% personalization gains across two
  experiments depending on three population-level conditions.
- **Action**: grep for "Hitsch" and "99.5%" across all docs; fix
  attribution; add the domain-specificity caveat where the number is
  cited.

### 9.2 Multi-arm estimator: v0.2 ships Option 3 (joint multivariate hurdle BCF)

The critical review correctly flagged that "K-1 independent contrasts is
mechanical extension" was wrong framing on my part. The lit review
revealed that bartz upstream already has the multivariate primitives we
need (PRs #98 + #99 merged; #100 mixed binary-continuous in-progress).

The maintainer's call after both reviews: **ship Option 3 in v0.2.**
Rationale:

- Power is marginal at realistic effect sizes — every bit of cross-arm
  signal extraction matters.
- Realistic K is 5-10, not 3 (multiple candidate treatments +
  parameterized variants, not just multi-variant policy tree cells).
- Cross-arm learning via shared μ is the load-bearing efficiency win:
  visitor who got T_A informs estimates for T_B via the shared
  prognostic surface. Option 1's "each contrast learns its own μ from
  ~2/K of data" leaves substantial signal on the table.
- Selection bias on argmax-over-independent-posteriors at K≥3 is real
  (winner's curse on max-of-K). ε-clip + known propensities bound the
  damage but don't eliminate it; honest joint posterior eliminates it.

**Implementation path** (integration + extension, NOT research):
- bartz upstream provides multivariate continuous (merged) + multivariate
  binary (merged) + mixed binary-continuous (PR #100 in-progress).
- pytyche extends its joint hurdle shared-topology mechanism from dual
  scalar leaves → dual K-vector leaves.
- `_hurdle_step_forest`'s 3-stage pattern stays; the per-leaf math at
  Stages 1b + 2 extends scalar → multivariate Normal conjugate posterior.
- `_compute_basis(Z)` extends scalar `(n,)` → matrix `(n, K-1)` with
  proper multi-arm contrast coding.
- `compute_channel_correction` gains arm axis through existing methods
  (mechanical loop addition; the IPW math just gets per-arm pi).
- Generator extension for K-arm surfaces in `clustered_realistic`.

**Scope hedge**: if Option 3 implementation overruns v0.2 budget,
Option 2 (shared-μ, independent-τ) captures the prognostic-sharing
efficiency win without requiring multivariate-leaf math. v0.2.0 ships
Option 2, v0.2.1 ships full Option 3. Default is Option 3; Option 2
is the fallback.

### 9.2.5 Allocation policy: Thompson sampling, not three-regime step function

Surfaced by the critical review, decided this session:

**Drop the three-regime allocator. Ship Thompson sampling with ε-clip.**

Per segment, per arm:
```
   allocation[arm] = P(arm is best in segment | joint posterior)
   allocation = clip_floor(allocation, ε/K) and renormalize to sum 1
```

That's the entire allocation rule. Magnitude-aware, continuous response to
posterior evidence, no discretization thresholds, no magic numbers to
defend.

**Why this overrides the stoa `confidence-aware-allocation` design**:

- That design's motivating data — "88% estimation error / 12% boundary
  error" — actually argues FOR magnitude-aware allocation, not against it.
  If most of your regret is correct-direction-wrong-magnitude, the right
  response is matching allocation magnitude to your posterior magnitude,
  which is exactly what Thompson does.
- The "no natural 0.5 plateau" argument in `design.md` D1 is aesthetic,
  not regret-based. ε-clip floors handle the operational concern.
- The discrete regimes throw away magnitude information inside each
  bucket — a segment with P(best)=0.99 gets the same allocation as
  P(best)=0.81. Thompson uses the information.
- Bandits lit (Russo & Van Roy 2016, Bubeck & Cesa-Bianchi 2012)
  consistently shows Thompson dominates ε-greedy / threshold rules in
  regret terms when posteriors are well-calibrated.
- Naturally generalizes to K arms: `allocation[a] = P(arm_a is best)`,
  K probabilities summing to 1. The three-regime design needs K-arm-
  specific extension machinery.

**What survives from the three-regime framing**:

The exploit / explore vocabulary remains useful for prose summaries —
"this segment is clearly in exploit mode (we'd allocate 91% to arm A)"
reads better to a PM than dumping the raw allocation dict. So
`SegmentDecision` gets an optional `regime_label: "exploiting" |
"exploring"` derived from a confidence threshold (e.g., `max(allocation)
> 0.80 → "exploiting"`), but **the label is informational only — the
allocation is direct from the posterior**.

**SegmentDecision shape (updated)**:

```python
@dataclass
class SegmentDecision:
    best_arm: str                          # argmax of allocation
    allocation: dict[arm_name, float]      # Thompson-from-posterior, ε-clipped
    confidence: float                      # max(allocation) — diagnostic
    ci_width: float                        # for diagnostics
    regime_label: str | None               # optional UX label for prose
                                           # ("exploiting" / "exploring");
                                           # NOT allocation-determining
```

**What changes for v0.2**:

- AllocationPolicy protocol still exists as an internal extension point
  (a future user could plug in a custom allocator). Default is
  ThompsonPolicy.
- No threshold defaults to defend (the previous "exploit_threshold:
  float = 0.80" in stoa's design D6 goes away).
- The Thompson-vs-three-regime A/B on the sweep harness moves from
  "design-decision arbiter" to "no-surprises smoke check" — confirm
  Thompson doesn't have unexpected failure modes on the validated
  DGPs before locking the spec.
- Stoa's own three-regime design lives in stoa-stack's spec, not
  pytyche's. Pytyche makes its own call; stoa-stack can still ship
  three-regime in its own surface if it wants for operational reasons
  (easier stakeholder briefing).

### 9.3 Industry landscape — where pytyche sits

The lit review mapped the field into three camps:

```
   Camp A: Frequentist sequential + post-hoc segment FDR
   Optimizely (Stats Engine), Eppo (CUPED++), Statsig (Pulse,
   Differential Impact Detection), Microsoft ExP
   Pattern: sequential testing + variance reduction + descriptive HTE
   downstream of fixed-arm A/B. NOT adaptive.
   Verdict: different product from pytyche.

   Camp B: Bayesian bandit, global
   GrowthBook (Thompson sampling with 1% minimum allocation;
   explicitly disclaims contextual bandits as out of scope).
   Verdict: pytyche is one tier more sophisticated (segment-policy
   vs global bandit) — fills a real gap.

   Camp C: Custom in-house adaptive/causal-ML stacks
   Netflix (OCI, AIPW, m-ary policy trees — Nov 2025)
   DoorDash (per-customer CATE + constrained budget opt)
   Uber (deep-net S-learner per user)
   Amazon ("Best of Three Worlds" AED — WWW '24)
   Spotify (separates personalization stack from experimentation)
   Meta Ax/BoTorch (Bayesian opt, not causal)
   Verdict: this is where pytyche's pattern overlaps the most.
```

Closest industrial validation: **Netflix's Nov 2025 HTE post**
explicitly ships policy-tree-on-CATE ("developed an m-ary tree search
algorithm for categorical variables…yields a statistically significant
improvement over the global winner"). Cite this in concept docs as the
"biggest platform in the world ships this same pattern" anchor.

Primary AED non-stationarity reference: **Amazon "Best of Three Worlds"
WWW '24 (arXiv 2402.10870)**. Their core message — "AED methods are
increasingly used in industry…the challenges of naively using AED
systems in industrial settings where non-stationarity is prevalent"
— directly bears on pytyche's ε-clip / drift-detection rationale.
Required reading for the multi-arm methodology spec.

Design lineage anchor: **I-SPY 2 / BATTLE adaptive enrichment**
(clinical, since 2009). 15-year track record of Bayesian adaptive
randomization across biomarker subtypes. Structurally the same
pattern. Cite as lineage anchor distinct from the "we're not a
clinical-trial library" scope-out we've been making.

Positioning vocabulary borrow: **Spotify's January 2026
stack-separation post** explicitly frames contextual bandits as
"personalization" (separate stack) vs A/B as "experimentation."
Pytyche's per-visitor-propensity rejection lines up with Spotify's
reasons. Reframe pytyche's positioning: "more prescriptive
experimentation tool, not a personalization tool." Determines who the
buyer is.

### 9.4 Genuinely novel pieces (no published analogue found)

Worth knowing — these are publishable methods contributions:

1. **GPU-fused joint hurdle BCF with shared tree topology** between probit
   conversion and log-normal severity channels. Components exist
   (HOBZ-BART for hurdle, BCF for causal, multivariate BART on bartz for
   shared-topology) but the GPU-accelerated joint hurdle BCF with
   shared topology is unpublished. Worth a methods note when v0.2
   ships.

2. **Composition of segment-level isotonic R(p) recalibration with BCF
   posterior intervals for Thompson allocation.** Components in lit;
   composition isn't.

3. **The "stop short of per-user, capture ~90% at lower complexity"
   positioning as a product principle.** Zhang & Misra 2022 published
   the result; pytyche is the first library to make it the design
   principle. Spotify's stack-separation post implicitly endorses the
   same logic but no library packages it as a value proposition.

### 9.5 Where the world is ahead — filtered for Bayesian context

The lit review's "world is ahead" list, after filtering out
frequentist-specific patches that Bayesian conditioning handles for
free:

| Subagent's "ahead" item | Actually a gap? |
|---|---|
| Continuous-treatment dose response | **Yes** — pytyche's discrete K-arm structure (whether K-1 contrasts or joint multivariate) doesn't handle continuous dose. v0.3 candidate. |
| Non-stationarity handling | **Yes** — pytyche has no change-detection or time-varying priors. v0.3+ candidate. |
| Anytime-valid sequential inference (Howard-Ramdas) | **Conditional** — Bayesian decision-theoretic stopping doesn't need this. Only relevant if courting frequentist audience. |
| CUPED variance reduction | **No** — category error. BCF conditioning on pre-period covariates gives the same variance reduction structurally. |
| Off-policy evaluation infrastructure | **Yes** — pytyche has the posterior data, doesn't expose it as a first-class output. v0.3 candidate. |
| Variance-forest heteroscedasticity (Pratola/stochtree-style) | **Yes** — pytyche's `per_leaf_gamma` is a single-forest shortcut; lit-supported successor is a separate variance forest. v0.3+ candidate; replaces NG cleanly. See §9.12. |

Plus the critical review's constructive note: **ship a default decision
rule (expected-loss threshold sustained over N rounds) on L1 output
rather than fully outsourcing graduation.** Statsig/Optimizely/Eppo/GrowthBook all
ship default decision rules the operator can override; fully punting
reads as UX liability. Adds to L1 result: `expected_loss_if_ship`,
`expected_value_of_one_more_round`, `P(arm_k_is_best | data)` per cell.
Operator can override the default threshold; we don't automate the
graduation decision, we surface the right decision-theoretic inputs.

### 9.6 Empirical claims flagged as folk wisdom — need sourcing

These appear in the docs as authoritative but read as folk wisdom.
Either get a citation, an own-data benchmark, or be re-cast as "we
conjecture":

1. **"90+% of optimization efficiency"** (positioning quote) — no source.
   Should be the maintainer's professional-experience attribution, or
   replaced with an own-data benchmark from the sweep harness.
2. **"80%+ patterns persist over 3 months"** (sequential-targeting.md
   stability claim) — needs a study or attribution.
3. **"Most teams operate by gut"** (killer demo's strawman) — own as
   maintainer-experience claim.
4. **"E-commerce prognostic variation 3-10× larger than treatment
   variation"** (calibration doc) — needs citation or own-data figure.
5. **"E-commerce priors: simple layout d_τ ≈ 1-2, personalization d_τ
   ≈ 4-6"** (calibration doc) — flagged as priors but reads
   authoritative; tag as "maintainer's prior; please update from your
   own data."

### 9.7 Threat model — where the pattern breaks

For the README + L1 docstring scope-out:

- **Small total n per round → low power, not failure** (e.g.,
  n_per_round < ~5000, B2B subscription with deals/quarter in the
  dozens). The Bayesian framework degrades gracefully — wide
  posteriors, P(arm best) close to 1/K for all arms, Thompson
  allocations near ε-clipped balanced. You end up running essentially
  a plain A/B with extra overhead; you don't get the segmentation
  value-add the library promises, but you also don't get bad answers.
  Correct Bayesian response to "the data doesn't support strong
  segment-level conclusions yet." Note: this is a total-n concern,
  NOT a low-conversion-rate concern. Hurdle BCF is designed for low
  conversion rates (3-10% e-commerce is the canonical case); only
  starts to matter when *absolute* converter count per segment falls
  below ~50, and even then the failure mode is "not extracting much
  value," not "producing misleading results."
- **Calibration-scale mismatch** — if shipped SBC corrections are
  fitted at one scale (e.g., the canonical sweep at n=50k-2M) but
  applied at a very different scale (e.g., n=500), the recalibration
  may be miscalibrated. The right operating regime is "your SBC sweep
  matches your real-experiment scale." Worth a docs warning when
  shipped registries exist (v0.3+).
- **Extremely heavy-tailed revenue** (luxury commerce with 99th
  percentile values 1000× median) — log-normal severity channel may
  not fit cleanly; calibration story needs to be re-checked for the
  domain. Model-fit concern, not sample-size.
- **High-stakes regulated** (clinical, regulated finance, content
  moderation) — pytyche's Garden 2 governance is informational, not
  FDA preregistration. Not a substitute.
- **Very large catalog / very many treatments** (recommender systems
  with 1000+ items) — Option 3 helps but doesn't fix the recommender
  case. Pytyche is not a recommender substitute.
- **Real-time adaptive** (RTB, algorithmic trading, content feed
  ranking) — round-based geometric scheduling assumes you can pause
  between rounds.
- **Heavily confounded** (organic search, viral cohorts) — BCF assumes
  unconfoundedness. Doc must be explicit.
- **Drift-heavy** (fashion seasonality, news, gaming live-ops between
  patches) — "fit on cumulative data" assumes stationarity. Pytyche
  has no change-point detection.
- **Cross-channel interference** — pytyche has no SUTVA-violation
  mechanism. Marketplaces (Uber, DoorDash, Airbnb-style) are out of
  scope on this dimension specifically.

Action: add a "Scope and assumptions" paragraph to the public
`pt.experiment` docstring and to the README, covering SUTVA + cross-
channel + drift + marketplace exclusions explicitly. Two paragraphs,
big preventive value.

### 9.8 Vocabulary changes

| Pytyche term | Field-standard | Action |
|---|---|---|
| "Geometric visitor scheduling" | "Doubling-batch schedule" | Adopt field term in concept docs; cite Perchet/Esfandiari/Che&Namkoong. Keep PM-readable form in API docstrings. |
| "ε-clip universal controls retention" | "Forced exploration floor" | Cross-reference both terms. Pytyche's term is more product-focused. |
| "Joint hurdle BCF" | "Two-part" (econometrics) / "hurdle" (count data) | Keep — "joint" is load-bearing for the shared-topology distinction. |
| ~~"EXPLOIT_TREAT / EXPLORE / EXPLOIT_HOLD"~~ | DROPPED — Thompson sampling shipped; "exploiting" / "exploring" optional prose labels only | See §9.2.5; the regime concept doesn't drive allocation. |
| "Graduation explicitly out of library scope" | "Decision rule" / "stopping rule" | Reframe per §9.5 — ship default expected-loss threshold the operator can override. |
| "Per-visitor propensities rejected" | "Contextual bandit / per-user policy" | Reframe per Spotify: "contextual bandits are personalization, pytyche is experimentation." |

### 9.9 What this changes in v0.2 scope + sequencing

Updates to the openspec change roadmap (relative to the earlier "at
least 3 substantive v0.2 changes" framing):

```
   Phase A   Cleanup (MR 8 merged dbe2a19; cleanup is now on main)
             - MR 8 follow-up patch on main (7 corrections still owed:
               BATTLE removal, speed framing, two-gardens, Hitsch,
               miscalibration numbers, ε-clip reframe, quickstart fix,
               tutorial 1 fix)
             - Finish gpu-hurdle-parallel-lml §10-14 (mostly bench
               validation, fingerprint capture, +ROADMAP headline
               number update). NN (per_leaf_gamma=False) is the
               correct default — it unlocks perturb/rotate (NG
               actively blocks them; rotated/perturbed leaves don't
               map onto old leaves, breaking per-leaf γ caching) and
               aligns with bartz upstream multivariate primitives
               (which use shared-across-leaves k×k noise covariance).
               Implementation is ~95% done; remaining work is GPU
               profile run + fingerprint capture + 4-size bench re-run
               (overnight-able) + 50-seed SBC smoke + box-ticking +
               openspec validate. Step zero: resolve config.py:137
               (False) vs step.py:56 (True) default mismatch.
               **NG framing per lit review (§9.12)**: the per-leaf-γ
               mechanism is Pratola's HBART conjugate update misplaced
               from a separate variance forest onto mean-forest leaves
               (single-forest shortcut). The lit-supported successor is
               a Pratola/stochtree-style separate variance forest, not
               deprecation of heteroscedasticity. NG stays as binary-
               arm legacy in v0.2; variance-forest extension is a v0.3+
               candidate that replaces NG with the published two-forest
               architecture (composes with rotate/perturb + multivariate
               primitives by design).
             - Finish gpu-hurdle-parallel-lml §10-14
             - Triage other in-progress changes
             - Citation fixes (Carranza, Hitsch) — grep-and-replace
               across concept docs
   Phase B   Install + runtime detection (small, parallel-shippable)
   Phase C   Bartz interface migration (prereq for multi-arm)
             ← actually-merged-upstream now (PR #98); this is straight
               adopting the new outcome_type enum + PredictKind
   Phase D   Multi-arm hurdle methodology — Option 3 joint multivariate
             ← the big change. Option 2 is the scope hedge if needed.
   Phase E   Experiment-level API + killer demo
             ← consumes Phase D's joint multi-arm estimator
             ← ships SUTVA / drift / marketplace scope-out docs
             ← ships default expected-loss threshold for graduation
               signaling (sustained-over-N-rounds; operator overrides)
             ← K=3 killer demo (intro); K=5-10 realistic operating regime
               documented; Thompson allocation throughout
```

The "at least 3 substantive openspec changes" count holds. The
distinguishing change is Phase D — Option 3 in v0.2, not Option 1 as
the earlier framing assumed.

### 9.10 Pattern to internalize: observational vs designed-experiment

I made two category errors in this session that were the same shape:
importing observational-causal concerns into a designed-experiment
setting where they don't apply.

1. **CUPED as a "missing technique."** CUPED is a frequentist
   regression-adjustment patch to fix variance in difference-in-means
   tests. In BCF, conditioning on pre-period covariates in X gets the
   same variance reduction structurally — no separate technique needed.
   "Implement CUPED for hurdle" is a category error.

2. **"Propensity estimation could be biased."** In pytyche's design,
   pytyche EMITS the next round's allocation rules; the operator's
   platform assigns visitors per those rules and records the recorded
   propensity exactly. Propensities are KNOWN at assignment time, not
   estimated. "Propensity misspecification" is structurally impossible.

Both errors came from leaning on observational-causal-inference
framings that don't apply to "you control the assignment, you record
the propensity, you enforce positivity via ε-clip."

**Checklist entry added to §6.** Next-session prompt before any spec
or framing edit: *"Distinguish observational vs designed-experiment
concerns. Pytyche is designed-experiment by construction. Don't import
observational worries that don't apply."*

---

## 9.12 Per-leaf γ (NG) — lit-review-grounded trajectory

Surfaced from a focused lit review on per-leaf precision modifiers in
BART/BCF (subagent run 2026-06-04 against the published BART literature
and production package landscape).

### What the lit says

- **The mechanism (Normal-Gamma per-leaf conjugate update on residuals)
  is well-published**: Pratola, Chipman, George, McCulloch — Heteroscedastic
  BART, arXiv 1709.07542, JCGS 29(2):405–417, 2020. HBART uses this
  conjugacy on leaves of a **separate variance forest**, not on the mean
  forest. Variance is multiplicative across the variance forest.
- **The placement (single-forest, modifier on mean-forest leaves)
  appears novel-ish**: no published paper proposes this variant. It's
  in no-man's-land between HBART's two-forest design and the standard
  homoscedastic BART (Chipman-George-McCulloch).
- **stochtree is the production reference**: ships Pratola-style variance
  forests in both BART and BCF (`num_trees_variance > 0` knob). Cites
  Murray (2020) log-linear leaf model. No published quantification of
  the calibration gain — architecture is just there.
- **Empirical landscape supports leaf-level heteroscedasticity helps
  coverage in BART-family models**. Pratola reports qualitative dramatic
  QQ-plot improvements. aBCF (Lee et al. 2024, arXiv 2407.07067)
  reports the heteroscedastic term is *the* source of SATT gains in
  their context. Pytyche's ~2.2% coverage gain at 90% nominal is
  consistent with the literature, though not directly comparable to
  any specific published number.
- **No published multivariate per-leaf precision work**. Vector-valued
  BART hasn't yet picked up leaf-level heteroscedasticity — open
  territory.

### The reframe

The deprecation question I was asking was wrong-shape. The lit-grounded
question is:

> Should we migrate from the single-forest NG shortcut to a Pratola/
> stochtree-style separate variance forest for the same heteroscedasticity
> benefit?

Yes — strongly. The two-forest version:

- Same per-leaf Normal-Gamma conjugate update (same mechanism, same
  benefit)
- **Doesn't block rotate/perturb** — variance forest's topology is
  independent of mean forest's, so non-local moves on mean trees don't
  break per-leaf γ caching anywhere
- **Composes with multivariate primitives** — variance forest can stay
  scalar even when mean forest has K-vector leaves; OR can extend to
  its own multivariate leaf math separately
- **Inherits stochtree's architecture** — published, proven, conceptually
  clean

### Updated trajectory

```
   Phase A (cleanup):   NN default ships. NG stays as binary-arm legacy.
   Phase D (multi-arm): Multivariate ships with NN noise (homoscedastic
                        across leaves via bartz mv primitives).
   v0.3+ candidate:     Variance-forest extension (Pratola/stochtree-style).
                        Replaces NG as the heteroscedasticity mechanism.
                        Composes with rotate/perturb + multivariate by
                        design (separate forest, no topology coupling).
                        NG can then be removed cleanly — its job is
                        taken over by a properly-architected successor.
```

### Where the lit was silent

Worth knowing what we DIDN'T find:

- No paper or production package implementing per-leaf precision
  modifiers on the *mean* forest specifically. Pytyche's exact
  construction is unpublished.
- No published per-leaf precision-matrix extension for vector-valued
  BART. Whatever the right multivariate variance-forest mechanism is,
  it's research.
- No published comparison of the one-forest-shortcut vs Pratola's
  two-forest form.
- No paper reporting a coverage delta at 90% nominal that we could
  benchmark our ~2.2% against directly.

So if pytyche does eventually publish a methods note (per §9.4
novelty), the single-forest variant's empirical track record + the
clean migration story TO the two-forest form is a real contribution
on top of HBART.

### Action items from this review

- Update Phase A wording (done — see §9.9 update above): frame NG as
  "single-forest shortcut, lit-supported successor is variance forest"
  not "deprecation trajectory."
- Add to §9.5 (where world is ahead): **"variance-forest heteroscedasticity
  (Pratola/stochtree-style)"** as a v0.3+ candidate. Net-new — wasn't
  in the original list.
- Consider citing Pratola 2017/2020 in `bcf-calibration-at-scale.md`
  alongside the coverage degradation narrative — the lit framing makes
  the coverage story more defensible.

### What the shortcut actually assumes

Two distinct claims, easy to conflate:

- **Claim A** (defensible domain hypothesis): the features that drive
  treatment-effect heterogeneity also drive variance heterogeneity. In
  causal-BCF for hurdle commerce data, plausible — same customer features
  likely drive both.
- **Claim B** (much stronger): the *optimal* variance partition equals
  the *optimal* mean partition. Same features → same split points, same
  depth, same tree count, same boundaries.

Pytyche's single-forest per-leaf γ commits to **Claim B**, not just
Claim A. Even granting Claim A, the optimal variance partition could
use the same features at different split points (variance splits at
`session_length > 15 min` while mean splits at `> 5 min`), use a sparser
subset of features, have different optimal depth (variance often
well-approximated at lower depth), or want a different tree count /
shrinkage structure (Pratola's 30-50 variance trees with multiplicative
aggregation vs. additive mean forests).

A variance-forest approach decouples the two: assumes Claim A (the
features are available to both forests) without committing to Claim B
(each forest finds its own optimal partition). Strictly more flexible
and more honest about what the modelling assumption is.

This makes the variance-forest migration the more principled path for
heteroscedasticity modelling, not just the more composable one. The
+2.2% coverage gain from per-leaf γ is evidence that *some* heteroscedasticity
modelling helps; a properly-grown variance forest plausibly does
better because it isn't constrained to the wrong partition shape.

---

## 10. Workflow shift for v0.2: docs/specs/types → tests → implementation

Process change decided 2026-06-04 (today, this session).

**Old workflow**: specs → tests/types → implementation → docs.

**New workflow**: docs/specs/types → tests → implementation.

The docs (including runnable code examples) get written FIRST, alongside
types/specs. Tests are then derived from the doc examples — "make the
documented behavior actually work" becomes the test surface.
Implementation comes last, constrained by already-written docs + tests +
types.

**Rationale (maintainer's framing):**
> "Grounding some of our tests in terms of what we've been doing — the
> actual code examples that need to work in our core documentation,
> which we write alongside the tests — this helps ensure the tests are
> capturing meaningful intent."

This is documentation-driven development. The killer demo as acceptance
criterion fits cleanly: the demo IS the spec.

### Concrete implications for v0.2 phases D + E

**Phase D (Multi-arm methodology — joint multivariate hurdle BCF):**

1. **Doc**: write the methodology concept doc (`docs/concepts/multi-arm-
   hurdle-bcf.md`) + the reference-level `fit_joint_hurdle_bcf` page
   with worked numerical example + the `compute_channel_correction`
   page extended to multi-arm. Include runnable code blocks (tests via
   the existing testcode infrastructure).
2. **Types alongside**: `GPUBCFConfig` extensions for multi-arm,
   `JointGPUBCFResult` shape change to per-arm samples, K-vector leaf
   structure documented in the lml.py module docstring.
3. **Tests** derived from the worked numerical example: fingerprint
   snapshots, lml math correctness, end-to-end fit on a K=3 toy DGP.
4. **Implementation**: extend `_hurdle_step_forest` to vector leaves;
   `_precompute_likelihood_terms_hurdle` and friends gain the
   multivariate-leaf paths borrowed from bartz's `_mv` reference.

**Phase E (Experiment-level API + killer demo):**

1. **Doc**: write the killer demo (myst-nb, side-by-side conventional
   vs pytyche on `clustered_realistic`) AND the L1 reference page for
   `pt.experiment(...)` AND a "what your result looks like" page AND a
   how-to for "feed the next-round recommendation into your
   experimentation platform." ALL with runnable code blocks.
2. **Types alongside**: `pt.experiment`, `RoundData` (or whatever we
   rename it to), `SegmentDecision`, `SegmentFinding`, `NextRoundPlan`,
   `AllocationPolicy` protocol, `Cell` / `CellStructure`.
3. **Tests** derived from the doc examples: each runnable code block in
   the killer demo + each runnable example in the reference pages IS a
   test. The contract tests are "make the documented user surface
   work."
4. **Implementation**: orchestrate `fit_joint_hurdle_bcf` + policy tree
   + Thompson allocation + prose templates + history snapshot machinery
   to make the doc examples pass.

### Workflow implications for openspec change format

The proposal template (per CLAUDE.md's SDLC-included rule) already
requires a `## Documentation Impact` section. Under this new workflow:

- The Documentation Impact section becomes load-bearing earlier in the
  proposal — it's not just "what docs will change," it's "here's the
  user-facing surface area, here are the code examples it needs to
  support."
- Spec scenarios should reference the documented examples directly:
  "Scenario: matches the worked example in
  `docs/tutorials/first-multi-arm-fit.md:42-78`."
- Task ordering changes: doc tasks come BEFORE test tasks, which come
  before implementation tasks. Currently many opsx changes order them
  the other way.

This is a substantial workflow shift; worth a small openspec change of
its own to update the `opsx:apply` skill instructions, OR an addendum
to `CLAUDE.md` documenting the new ordering. Defer that decision until
we're actually writing the Phase D + E openspec changes; might emerge
naturally from the practice of doing it that way once.

### What this changes for THIS synthesis doc

The synthesis doc has been doing a lot of "here's the strawman API"
work. Under the new workflow, that strawman becomes ROUGH DRAFT
material for the actual doc-first openspec change drafting — not a
binding design. The maintainer flagged this explicitly:

> "I think alongside the openspec it makes sense to actually develop
> the basic type framework/code structure alongside probably."

So the synthesis doc → openspec changes transition isn't "lift the
strawman into the proposal." It's: the synthesis doc captured the
shape of the problem; the openspec changes start by drafting the
actual user-facing docs (with runnable code examples), and the type
framework + tests + implementation emerge from there.

---

## 11. Controls-retention reconciliation (2026-06-05 addendum)

The ε-clip framing in §155 ("THE controls-retention mechanism"),
§488 ("ε-clip is universal among ACTIVE arms"), and §719 ("Thompson
sampling, ε-clipped") pre-dates the cells-as-blend story landing in
§4.5 + §5. After working through the cells design end-to-end during
tutorial drafting, the controls-retention story actually reconciles
as three distinct layers, not one:

```
   Control cell weight   →  baseline measurement retention
                              ("X% of all traffic always sees control")
   Explore cell weight   →  every-treatment-observed retention
                              ("Y% of all traffic uniformly sampled
                              so all treatments stay observed")
   ε-clip in Optimized   →  within-Thompson safety net
                              (mostly redundant if Control + Explore
                              both > 0; only load-bearing if operator
                              drops Explore entirely)
```

The cell-level minimums (Control cell weight, Explore cell weight)
are the operator-facing controls-retention story. They map directly
onto stakeholder mental models: one knob, one meaning, no jargon
about Thompson allocation. The ε-clip becomes an internal Thompson
detail that doesn't need to be a user-facing parameter.

**Implication for the L1 API surface:**

Drop `epsilon` from `pt.sequential_experiment(...)` as a top-level
user-facing parameter. Replace with explicit cell-minimum
guarantees baked into the recommendation engine's NextRoundPlan
logic:

```python
pt.sequential_experiment(
    ...,
    min_control_weight=0.05,   # Control cell never below 5%
    min_explore_weight=0.05,   # Explore cell never below 5%
)
```

The recommendation engine respects these when proposing next-round
cell weights. The operator overrides per their risk appetite.

The ε-clip stays inside the Thompson allocation as an internal
safety net with a hard-coded sensible default (likely ε=0.02 or
similar). Not exposed at the L1 API. Documented in the glossary as
an internal Thompson detail, not as a controls-retention mechanism.

**What this updates in the rest of this doc:**

- §155 should reframe ε-clip from "THE controls-retention
  mechanism" to "the within-Thompson safety net" once edited.
- §488 (`ε-clip is universal among ACTIVE arms; dropping is a
  separate operation`) stays correct technically but reframes its
  user-facing implication: the universal-across-arms guarantee is
  no longer the operator-facing controls-retention story.
- §719's Thompson framing stays correct (Thompson sampling is still
  ε-clipped internally) but ε is no longer a load-bearing
  user-facing dial.
- §5's strawman API call needs `epsilon=0.10` dropped from the
  pt.experiment() example and replaced with the cell-minimum
  pattern.

These edits aren't being applied to this synthesis doc directly —
the design doc is a snapshot of the 2026-06-03 session state. The
reconciliation lands in the Phase E openspec change's design.md
when that gets drafted, and in the L1 type stubs + tutorial + glossary
in the meantime.

---

## Repo-state pointers (for next session)

- **Branch state**: MR 8 (`docs/restructure-overview-and-getting-started`,
  commit `dbe2a19`) merged to `main`. The local working tree may still
  have that branch checked out — next session should sync to latest
  `main` and base new work off it. The 7 MR 8 follow-up corrections
  (BATTLE removal in overview.md, speed-isn't-the-contribution framing,
  two-gardens, Hitsch citation, miscalibration numbers, ε-clip reframe,
  quickstart placeholder fix, tutorial 1 install/JAX_PLATFORMS fix)
  are **still owed on main** — none of those landed in MR 8 itself.
  First item of Phase A cleanup.
- **Locked inference spec**: `openspec/specs/bcf-public-api/spec.md`.
- **Sequential targeting code**: `src/pytyche/target/sequential.py` (the
  file I kept getting wrong; now read end-to-end and notes captured in
  §1 above).
- **Concept docs corpus**: `docs/concepts/` (9 docs). Load-bearing for
  the Layer 0/1 design: `sequential-targeting.md`,
  `bcf-calibration-at-scale.md`, `statistical-honesty.md` (broken
  framing but two-gardens concept preserved).
- **Old-tyche clone**: `/var/home/tim/projects/tyche-old/` (read this
  session via subagent — full corpus, not the partial read the previous
  session did).
- **Handoff doc from previous session**:
  `docs/scratch/design-session-handoff-2026-06-03.md` (still valid;
  this doc supplements it with the depth pass that was owed).
- **Calibration log**:
  `docs/scratch/claude-estimate-calibration.md` — Claude's dev-effort
  scale factor. Check before quoting estimates next session.
