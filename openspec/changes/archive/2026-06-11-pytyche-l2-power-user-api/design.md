## Why this design

The L2 analysis surface design has run through several substantive rounds during proposal drafting. This document captures the decisions that came out of those discussions: the method-canonical access pattern with function-form wrappers, the stash-observed-on-posterior contract, the polymorphic `pt.analyze` overload, the `pt.fit` auto-select entry point, and the open design questions still pending detailed review (tree data model, calibration default, decision-rule completeness). The forcing-function docs (`docs/concepts/result-objects.md`, `docs/tutorials/working-with-the-posterior.md`) are the user-facing surface; this document is the implementation-facing rationale.

## Method-canonical with function-form wrappers

Two access surfaces for the analysis primitives:

```python
# canonical: methods on the posterior result
analysis = posterior.analyze()
tree = posterior.fit_policy_tree(max_depth=3)
allocation = posterior.thompson_allocation(segments=tree.segments)
calibrated = posterior.apply_calibration(calibration)

# function-form wrappers (thin delegates)
analysis = pt.analyze(posterior)
tree = pt.fit_policy_tree(posterior, max_depth=3)
```

The methods own the implementation; the functions delegate. Polymorphism through Python's standard method dispatch handles the multiple posterior result types — `ContinuousBCFResult.analyze`, `BinaryBCFResult.analyze`, and `HurdleBCFResult.analyze` each do the right thing for their posterior shape. `apply_calibration`, `fit_policy_tree`, `thompson_allocation`, `evaluate_against_truth`, and `recommendation_summary` work uniformly across all three result types. The R(p) recalibration and scale-family correction operate on the per-visitor CATE samples that each result type carries (`HurdleBCFResult.rpv_cate_samples` for hurdle posteriors; the continuous and binary result types carry their channel-native CATE samples under a different name — currently `tau_samples` in code at `src/pytyche/bcf/config.py`). The bcf-public-api MODIFIED requirement covers the analysis-method contracts; the per-type CATE-sample field name is documented in the result-type spec scenarios. The only hurdle-specific operation is the channel decomposition surfaced via `has_decomposition()` (returns `True` for `HurdleBCFResult` only); none of the other methods are decomposition-dependent. `Calibration.applies_to(observed)` enforces the regime match between the calibration artifact and the posterior at apply time (e.g., a hurdle-K=2 sweep's correction is rejected when applied to a binary-K=3 posterior). The alternative (top-level functions with `functools.singledispatch` registries) was rejected because:

- `singledispatch` requires every new result type to register against every top-level function. Method dispatch puts the behavior on the type that owns it.
- Discoverability via IDE autocomplete is on the result type; users find `posterior.fit_policy_tree` by typing `posterior.` and tabbing.
- The capability-detection methods (`posterior.has_credible_segments`, `posterior.has_decomposition`) naturally live on the result; consistency argues for the same shape for derivation methods.

The function-form wrappers exist for callers who prefer functional style (sklearn / NumPy / SciPy idiom) and for the polymorphic `pt.analyze(data, ...)` overload covered below. Documented as alternates, not as the canonical form.

## Polymorphic `pt.analyze(data, ...)`

`pt.analyze` is the only top-level wrapper that takes either observed data or a posterior:

```python
def analyze(data, **kwargs):
    if isinstance(data, ObservedExperimentData):
        return pt.fit(data).analyze(**kwargs)
    return data.analyze(**kwargs)
```

Given observed data, runs `pt.fit(observed)` then calls `.analyze()` on the result — the one-shot fit-and-analyze path for users who haven't fit yet. Given a posterior, delegates to the method form. Both return the same `AnalysisResult` shape.

The polymorphic overload exists on `pt.analyze` specifically because it's the headline "give me the analysis" function. The other wrappers (`pt.fit_policy_tree`, `pt.thompson_allocation`, `pt.apply_calibration`, etc.) stay posterior-only — they're about deriving alternatives from an existing fit, and implicit re-fit on every call would be a footgun for the canonical sweep-over-alternatives workflow.

## Observed → arrays extraction (the fit-boundary adapter)

`ObservedExperimentData` is variant-structured (a list of `VariantData`, each carrying a visitors DataFrame); the BCF kernels consume arrays `(X, Z, Y, propensity)`. No adapter between the two exists today — both current consumers build arrays directly (`scripts/calibration_sweep_v2.py` one-hot encodes `sample_features` output and passes `pi = 0.5`; `target/sequential.py` tracks its own round arrays and Thompson propensities). This change introduces the single adapter, and its contract is pinned in the `bcf-public-api` delta ("Observed-data extraction at the fit boundary is deterministic and pinned"). The load-bearing decisions:

- **Z by variant-list position, not name.** `Z[i] = j` for rows from `observed.variants[j]`; the first variant is control (the existing `ObservedExperimentData` docstring convention). Name parsing was rejected — operator data won't follow the generator's `control`/`treatment_k` naming, and positional encoding is already how `AlignedVisitorArray` alignment works (`pd.concat` in variant order).
- **Outcome by metric registry.** `observed.metric` selects the outcome column (`"revenue_per_visitor"` → `revenue`, `"conversion_rate"` → `converted`); unknown metrics raise. `pt.fit`'s shape dispatch inspects the *extracted* Y.
- **Features by schema complement, encoded deterministically.** Feature columns = visitors columns − `VISITOR_SCHEMA` columns − reserved propensity columns; `pd.get_dummies(drop_first=True)` + lexicographic column sort (the proven `calibration_sweep_v2.py` recipe). The same adapter serves fit entry points AND analysis methods, so the encoding cannot drift between fit-time X and tree-routing X.
- **Propensity as reserved optional columns, not a contract field.** Investigation finding: the GPU estimators document `propensity` as reserved/unused (`hurdle/model.py:290`, `continuous.py:79`) — only the stochtree CPU path consumes it. So `ObservedExperimentData` does NOT grow a propensity field (no `CONTRACT_VERSION` bump); instead `propensity` (K = 2, `P(Z=1|x)` — matching the sequential sim's and stochtree's semantics) and `propensity_k` (K ≥ 3) are reserved visitor-column names documented in `pytyche.contracts`. The critical part is exclusion from X (otherwise "additional columns are features" would leak propensity into HTE discovery). Default when absent: empirical arm share (reproduces today's `pi = 0.5` under balanced designs). When a future change wires the Hahn-style propensity adjustment (or IPW diagnostics), the data plumbing is already in place.
- **Name accessors as properties.** `observed.control_name` / `observed.treatment_names` are derived read-only properties (field inventory unchanged) so analysis surfaces can key results by arm name without re-deriving `variants[...]` everywhere.

## `pt.fit(observed, ...)` auto-select

Top-level dispatch on data shape. The decision tree (Y is the *extracted* outcome per the adapter above; K = `len(observed.variants)`):

```
   extracted Y inspection                       →   selected fit
   ─────────────────────────────────────────────   ─────────────────────────
   binary Y (dtype + values ∈ {0, 1} only)      →   fit_binary_bcf
   continuous Y (float dtype + nonzero density)  →   fit_continuous_bcf
   zero-inflated Y (float, ≥30% zeros + nonzero  →   fit_hurdle_bcf
   positive density)                                 (at any K, including K=2;
                                                     pooling defaults to "joint")
```

Treatment cardinality is carried through to the dispatched hurdle fit — `fit_hurdle_bcf` handles K=2 and K≥3 uniformly under `pooling="joint"`. The detection logic lives in `pytyche.bcf.dispatch._dispatch_fit` (or similar internal helper). The dispatch is deterministic — same `observed` always selects the same fit. Pass-through kwargs go to the selected fit function. Users who want explicit control call `pt.fit_continuous_bcf` / `pt.fit_binary_bcf` / `pt.fit_hurdle_bcf` directly.

## Hurdle-fit unification (`fit_hurdle_bcf` with `pooling` kwarg)

Pre-unification the public surface carried two hurdle fits with confusing names:

- `fit_hurdle_bcf` (in `pytyche.bcf.hurdle.compose`) — independent two-stage: `fit_binary_bcf` for conversion + `fit_continuous_bcf` for log-severity on converters + posterior composition. The literature baseline (matches stochtree's `fit_hurdle_bcf_st`). No production consumers — only used by the test suite as a regression fingerprint.
- `fit_joint_hurdle_bcf` (in `pytyche.bcf.hurdle.model`) — joint shared-tree MCMC: two forests with shared tree topology and per-channel leaf values; grow/prune accept/reject on the joint hurdle log-marginal `lml_conv + lml_sev`. Pytyche's methodological contribution. Wired to by `target/sequential.py`, `calibration_sweep_v2.py`, and every diagnostic script.

This change folds both under `fit_hurdle_bcf(observed, *, pooling: Literal["joint", "independent"] = "joint", ...)`. Default `pooling="joint"` runs the canonical shared-tree fit; `pooling="independent"` opts into the literature-baseline two-stage variant. The two prior implementations stay as private helpers (`_fit_joint_hurdle_bcf`, `_fit_independent_hurdle_bcf`) dispatched on the kwarg.

**Why keep the independent path at all** — the joint shared-tree's regularization assumes conversion and severity share HTE structure. Cases where the assumption breaks:

1. Channels driven by different feature subsets (conversion responds to friction/intent; severity responds to wallet-share / LTV signals). Shared topology forces depth budget onto whichever channel dominates the joint LML, producing noisy splits on the other.
2. One-channel-dominant signal — strong conversion HTE with homogeneous severity (or vice versa). The joint tree finds its structure for the strong channel; the weak channel's leaf values become noisy multipliers of an irrelevant partition.
3. Diagnostic / interpretability — researcher wants to inspect each channel's HTE structure independently, without the regularization-induced coupling.
4. Mis-specified shared-topology prior at small-n.

These aren't research-only cases — (1) and (2) are real e-commerce scenarios. Keeping the independent path available as an opt-in is well-justified.

**Why default to joint** — the joint shared-tree is the canonical v0.2+ recommendation. It borrows strength across the two channels when the assumption holds (the common e-commerce case), and the default-good UX is "you don't have to know about pooling unless you have a reason to override."

**Result type rename: `JointGPUBCFResult` → `HurdleBCFResult`** — the result type carries both pooling modes; "Joint" in the name no longer matches. While renaming, drop the `GPU` qualifier from all three result types (`BinaryGPUBCFResult` → `BinaryBCFResult`, `ContinuousGPUBCFResult` → `ContinuousBCFResult`, `JointGPUBCFResult` → `HurdleBCFResult`) — GPU is an implementation detail, not a contract.

**Migration mechanics** are pinned in `tasks.md §3a`: rename + private-helper extraction + call-site migration + test parameterization + alias-then-delete for the old names. The two regression-fingerprint baselines (`BASELINE_HURDLE` for independent, `BASELINE_JOINT_SINGLE` for joint) are preserved bit-for-bit; the test suite parameterizes hurdle tests over the two pooling modes.

Edge cases the dispatch must handle:

- All-zero Y → ambiguous (binary all-zero or hurdle all-zero). Raise `ValueError` with a message naming both interpretations.
- Mixed int + float in Y → coerce to float, dispatch as continuous unless zero-inflation threshold triggers.
- Multi-arm Z with binary or continuous Y → currently no multi-arm binary or continuous BCF surface exists. Raise `NotImplementedError` pointing to `multi-arm-joint-hurdle-bcf` (which ships multi-arm joint hurdle BCF only).

The 30% zero-density threshold for hurdle detection is a tunable default; the parameter is `_hurdle_threshold` on the internal dispatch helper, not user-facing. Future-direction: if users frequently want to override (e.g., low-conversion regimes with <30% zeros that still warrant hurdle modeling), expose as a kwarg on `pt.fit`.

## Stash-observed-on-posterior

The fit consumes observed data; the posterior carries the observed data it was fit on. This is the sklearn idiom (`.X_train_` and similar) — downstream operations on the fitted result reach into the input data through the result, not through a separately-passed handle.

### Three modes

```python
posterior = pt.fit(observed)                            # default: "view"
posterior = pt.fit(observed, observed_copy="deep")      # explicit deep copy
posterior = pt.fit(observed, observed_copy="ref")       # shallow reference
```

- **`"view"` (default)**: shallow clone of the `ObservedExperimentData` dataclass. The payload is pandas DataFrames (`VariantData.visitors`), not bare arrays, so the clone rebuilds each visitors DataFrame over read-only numpy views of the original columns. Zero data-buffer copy; catches in-place mutation through the stashed clone loudly with `ValueError: assignment destination is read-only`. Does NOT shield from mutation through the original `observed` handle (the buffers are shared); the user can still mutate the original DataFrames and the stashed clone reads the modified data.
- **`"deep"`**: `copy.deepcopy(observed)` at fit time. Doubles memory for input data. Bit-stable forever — `posterior.observed` is independent of any subsequent mutation to the original handle.
- **`"ref"`**: `posterior.observed is observed` directly. No view wrappers; no protection. Rarely worth using; here for the power-user case where the user wants the absolute cheapest path and accepts mutation risk on both sides.

JAX arrays pass through all three modes unchanged — they are immutable by construction.

### Implementation: `_freeze_observed`

A small helper in `pytyche/_internal/observed.py` (or similar):

```python
def freeze_observed(
    observed: ObservedExperimentData,
    mode: Literal["view", "deep", "ref"] = "view",
) -> ObservedExperimentData:
    if mode == "ref":
        return observed
    if mode == "deep":
        return copy.deepcopy(observed)
    # mode == "view" — rebuild each visitors DataFrame over read-only
    # column views; buffers stay shared with the caller's handle
    frozen_variants = []
    for variant in observed.variants:
        cols = {}
        for name in variant.visitors.columns:
            arr = variant.visitors[name].to_numpy(copy=False).view()
            arr.setflags(write=False)
            cols[name] = arr
        frozen_variants.append(
            dataclasses.replace(
                variant, visitors=pd.DataFrame(cols, copy=False)
            )
        )
    return dataclasses.replace(observed, variants=frozen_variants)
```

Called from every fit entry point as the last step before assembling the result dataclass. (Caveat the implementer verifies: `to_numpy(copy=False)` is a view for single-dtype blocks; the Layer 0 `np.shares_memory` scenario in `l2-result-types` is the empirical check that the zero-copy property actually holds for the schema's column dtypes.)

### Propagation through derived results

`PolicyTreeResult`, `AnalysisResult`, and other derived types hold references to `posterior.observed` rather than re-cloning. `posterior.apply_calibration(calibration)` returns a new posterior result with `calibrated.observed is posterior.observed` (same shared view; no re-cloning). This keeps the memory cost flat regardless of how many derivations the caller chains.

`Experiment.observed` (already documented in `sequential-experiment-api`) is an alias for `r.posterior.observed` — same underlying view; one field-access alias for ergonomic reach.

## PolicyTreeResult and the tree data model

`PolicyTreeResult` is the frozen dataclass returned by `posterior.fit_policy_tree(...)`. The fields:

```python
@dataclasses.dataclass(frozen=True)
class PolicyTreeResult:
    tree: sklearn.tree.DecisionTreeClassifier   # the fitted tree
    segments: list[DiscoveredSegment]           # one per leaf
    allocation_map: dict[int, dict[str, float]] # leaf_id → {treatment: weight}
    stability_scores: dict[int, float]          # leaf_id → stability score
    observed: ObservedExperimentData            # the observed data the
                                                # underlying posterior was fit on
```

### Open design question: tree representation

v0.2 ships the sklearn `DecisionTreeClassifier` directly. The alternatives surfaced in earlier discussion:

- **Pytyche wrapper around sklearn's tree**: insulates the public API from sklearn-version changes. Wraps `tree.predict()` and `tree.decision_path()` in a stable surface. Cost: extra class to maintain. Benefit: spec-pinnable contract that doesn't drift with sklearn.
- **Framework-agnostic rule-list export**: a list of `(feature, threshold, leaf_id)` tuples that any downstream serving system can consume without sklearn. Necessary if pytyche eventually ships a sister-library serving SDK.

For v0.2, the sklearn-direct shape is the simplest correct thing. The serialization story doesn't matter yet — no persistence surface ships in v0.2. When persistence lands, the tree representation is reconsidered; until then, sklearn-direct holds.

The contract: `PolicyTreeResult.tree` is a `sklearn.tree.DecisionTreeClassifier` for v0.2. A future change may swap this for a pytyche wrapper that preserves the same predict / decision_path methods, and the wrapper is documented as backwards-compatible with the v0.2 attribute access.

### `allocation_map` shape

`allocation_map[leaf_id]` is a `dict[treatment_name, weight]` summing to 1.0. The Thompson allocation lives here rather than on the tree because the tree itself partitions feature space (no treatment metadata); the allocation is per-leaf data layered on top.

### `thompson_allocation`'s `epsilon` kwarg vs L1's controls-retention story

`posterior.thompson_allocation(segments, epsilon=0.02)` exposes the per-leaf safety-net floor as a method kwarg. This is NOT the operator-facing controls-retention dial. Controls retention is a three-layer story, per `api-design-notes` §11:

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

The L1 `pt.sequential_experiment(...)` surface exposes `min_control_weight` and `min_explore_weight` for controls retention; `epsilon` is NOT a top-level L1 parameter. The L2 `posterior.thompson_allocation(epsilon=...)` kwarg exists for transparency and power-user override — researchers studying the allocation mechanic, or operators who turn Explore down to zero and want to tune the within-Thompson floor as a fallback. The default `epsilon=0.02` is a sensible hard-coded fallback; in the canonical Control + Explore + Optimized cell structure the ε-clip is mostly redundant.

**Clip mechanic (apply-time decision, 2026-06-11, owner-driven):** the floor is an exact iterative floor-clip — arms below ε/K are raised to exactly ε/K, the remaining arms are rescaled to preserve sum-to-1, iterating until stable. The defining property is **inertness when not binding**: an allocation whose raw best-arm frequencies all clear ε/K passes through unchanged. An ε-greedy mixture `(1−ε)·p + ε/K` was considered and rejected — it perturbs every allocation toward uniform on every call, which is exploration pressure, and exploration belongs to the Explore cell, not the within-Thompson safety net. (A naive single-pass clip with global renormalization is also wrong: it dilutes floored arms back below ε/K.) The inertness property is pinned by a dedicated contract test.

### `stability_scores` shape

`stability_scores[leaf_id]` is a float in `[0, 1]` computed by **bootstrap-replicability matching**, not by posterior credible-interval width. Pytyche resamples the per-visitor CATEs with replacement `B = 50` times by default, refits the policy tree on each bootstrap sample (the posterior is NOT refit — tree refits are seconds), and reports the fraction of bootstrap trees in which some leaf has Jaccard overlap ≥ 0.5 with the original segment's members.

The earlier `contracts.py` docstring (and the equivalent rule in `target/sequential.py`) described stability as a credible-interval-width derivation; this change supersedes that. The bootstrap-replicability mechanic answers the question users actually ask — "would the tree have found this same boundary on a slightly different sample of visitors?" — which CI-width does not. The formal requirement and scenarios live in `l2-result-types/spec.md` under "stability_score is bootstrap-replicability with documented formula"; this section captures the rationale for the swap. Segments with `stability_score >= 0.80` are considered credible enough to act on by the default `ExpectedLossRule`.

A future change may add `bootstrap_mode="tree" | "full_bcf"` to allow full-BCF refits when GPU budget permits and the user needs joint inference variance to propagate. The v0.2 default is tree-only because it is cheap and the boundary-replicability question is what users actually need.

## K ≥ 3 semantics: one best-arm rule, shared everywhere

At K ≥ 3 the posterior CATE field is per-contrast — `rpv_cate_samples: (n, S_total, K − 1)`, contrast `j` = treatment `j + 1` vs control. Every primitive that turns contrasts into a recommendation uses the SAME reduction (formalized in the `l2-analysis-primitives` delta, "K ≥ 3 analysis primitives share one best-arm rule"):

```
best_arm(δ) = 0 (control)      if max_j δ_j ≤ 0
            = argmax_j δ_j + 1  otherwise
```

This is the rule already documented for Thompson allocation in `docs/concepts/multi-arm-hurdle-bcf.md` — control wins exactly when no challenger's contrast is positive. Pinning it once and reusing it for policy-tree labels (best arm of the posterior-MEAN contrast vector, multiclass sklearn tree), Thompson draws (per-draw best-arm frequencies, control included), `analyze` (per-treatment `Comparison` list, global recommendation summary on the best challenger), and `evaluate_against_truth` (policy accuracy against the truth best arm under the same rule) means L1's recommendation engine inherits one decision semantics instead of re-deriving per call site. At K = 2 the rule degrades to `δ > 0`, so binary-arm behavior is unchanged everywhere.

Two deliberate consequences:

- `DiscoveredSegment.arm_best_probabilities` is keyed by ALL variant names including control — control is winnable, so probabilities can only sum to 1 over the full arm set.
- For control-recommended segments, `gate_estimate`/`gate_ci` report the maximum-mean contrast (the strongest challenger, non-positive by construction) rather than a degenerate control-vs-control zero — the gate then reads as "how close did the best challenger come."

**`apply_calibration` is K = 2-only in this change.** Per-segment R(p) recalibration is per-contrast at K ≥ 3, and the per-contrast SBC machinery does not exist yet (deferred from `multi-arm-joint-hurdle-bcf` 12.4; flagged critical-path in `sequential-experiment-api` task 4.3 for the shipped calibration artifact). The method raises `NotImplementedError` at K ≥ 3 — no silent reuse of a K = 2 calibration across contrasts. The per-contrast machinery lands with the L1 calibration-artifact work.

## Calibration type ownership and the tutorial's K = 2 detour (apply-time decision, 2026-06-10)

Two decisions made at apply time when the tutorial audit surfaced a conflict (the drafted tutorial applied calibration to its K = 3 posterior, which the K ≥ 3 `NotImplementedError` pin forbids, and leaned on `pt.Calibration.from_sweep` + `pt.check_setup` — both L1 deliverables):

- **L2 owns the minimal `Calibration` type** — a frozen dataclass at `pytyche.calibrate.Calibration` wrapping the existing `LayeredCalibrationCorrection` plus regime metadata (`metric`, `n_treatments`, `pooling`) and `applies_to(observed)`. The `sequential-experiment-api` change adds `from_sweep(name_or_path)` / `skip()` and the shipped artifact registry on top. Pinned in the `l2-analysis-primitives` delta ("Calibration artifact carries the v0.2 minimal contract").
- **The tutorial's calibration + decision-support sections (§4–5) run a K = 2 detour**: fit a small K = 2 posterior, construct a `Calibration` inline from a test-fixture artifact, and demonstrate `apply_calibration` / `is_calibrated` / `recommendation_summary` executably; the main K = 3 posterior demonstrates the `NotImplementedError` in a two-line cell so the constraint is taught, not hidden. **Follow-up obligation (owner-confirmed):** when the per-contrast calibration machinery lands (seq-exp-api calibration-artifact work), the tutorial's §4–5 are restored to the K = 3 posterior — recorded in this change's task 12.4 handoff notes to `sequential-experiment-api`.
- `recommendation_summary`'s `segment` parameter is `DiscoveredSegment | None = None`; `None` computes the global all-visitors snapshot for the treatment (the same computation `AnalysisResult.recommendation` performs for the best challenger). Owner-confirmed; pinned via the "segment=None is the global snapshot" scenario.

## AnalysisResult migration and the calibrate() rewire (apply-time decision, 2026-06-11)

Section-6 type-batch design surfaced a collision the proposal had not reconciled: the new lean `AnalysisResult` pin (bcf-public-api delta) shares its name with the v1 shape that the standing `calibration-dashboard` spec's `calibrate()` consumes (rich `ComparisonResult` entries: `lift_samples`, `lift_ci_level`, per-comparison expected losses). The v1 shape's producer (`analyze_v2`) was dropped with the PyMC modules (commit 12f4316) — `AnalysisResult`, and `calibrate()`'s input contract with it, were orphaned cruft. Owner-agreed resolution (2026-06-11):

- **`AnalysisResult` migrates to the v0.2 pinned shape; `calibrate()` is rewired onto the summary surface** (a `calibration-dashboard` MODIFIED delta added to this change pins the field mapping: `lift_estimate` for `mean(lift_samples)`, fixed `ci_level = 0.80`, decision-theoretic fields from `result.recommendation`). The centralization principle: `AnalysisResult` is the *summary* surface (lean `Comparison`); anything needing posterior *samples* goes through the posterior itself.
- **`AnalysisResult` keeps `experiment_id`, `metric`, `analyzed_at` as fields** (the delta pins what must exist, not an exhaustive set; `calibrate()` validation and scorecard grouping need `metric`) **and gains a `posterior` field (`repr=False`)** — required because the spec pins `is_calibrated` as a *property delegating to the underlying posterior's field*, and it resolves the l2-result-types open question (observed reachable as `analysis.posterior.observed`, no extra field). Annotation via `TYPE_CHECKING` import from `pytyche.bcf.config` (no runtime cycle).
- **`RecommendationSummary.expected_value_of_one_more_round` is kw-only with default `float("nan")`** = "producer did not compute it". The preserved legacy `compare.variants.recommendation_summary` cannot compute it (a `ComparisonResult` carries no sample-size information); `posterior.recommendation_summary()` always populates it.
- **CONTRACT_VERSION bumps:** `DiscoveredSegment` 1 → 2 (adds `id` + `arm_best_probabilities`, renames `segment_pct` → `population_share`, drops `segment_size`), `AnalysisResult` 1 → 2 (comparisons element type, non-optional segments/cate_per_visitor, posterior field). Fail-closed `__post_init__` validation per contracts.py house style (CI ordering, `population_share` ∈ [0, 1], `arm_best_probabilities` sums to 1 within 1e-6, `stability_score` ∈ [0, 1] or NaN; `PolicyTreeResult` allocation rows sum to 1, `segments[i].id == sorted(allocation_map)[i]`, `stability_scores` keyed exactly by the allocation leaves).
- **Module homes:** `PolicyTreeResult` → `src/pytyche/analysis/_policy_tree.py` (new `pytyche.analysis` package; re-exported top-level); `Calibration` → `src/pytyche/calibrate/artifact.py` (re-exported as `pt.Calibration`); `Comparison`/`Decomposition`/`ChannelLift` → `pytyche.contracts`. Old `ComparisonResult`/`DecompositionSamples` stay — `compare.variants` still produces them.
- The standing calibration-dashboard scenarios referencing a `claim_level` field on `AnalysisResult` and an `INCONCLUSIVE_BOUNDED` claim level described v1 fields that no longer exist; the MODIFIED delta replaces them with the stamped-`HONEST_ESTIMATE` contract matching the code.

## apply_calibration semantics: the artifact rides on the posterior (apply-time decision, 2026-06-11)

The fitted corrections are query-time remappings (`apply_layered_calibration` remaps which quantile levels to read, or inflates half-widths — it never transforms samples), so "applying" a calibration to a posterior cannot mean changing sample arrays. Decisions (owner-reviewed):

- **The three result types gain `calibration: Calibration | None = None`** (kw-only, `repr=False`). `apply_calibration` = regime `ValueError` (fires first) → K ≥ 3 `NotImplementedError` → `dataclasses.replace(posterior, is_calibrated=True, calibration=calibration)`. Sample arrays are bit-identical by construction (same objects) — fingerprints untouched, channel-composition identities preserved. Field-inventory snapshot moves `RESULT_FIELDS_SNAPSHOTS_V3` → `V4`. The sample-transformation alternative was rejected: it would bake a one-coverage-level approximation into arrays that then masquerade as a posterior.
- **v0.2 correction scope is intervals only.** The v0.2 `Calibration` wraps `LayeredCalibrationCorrection` (coverage isotonic + scale family); the P(τ>0) isotonic is a separate sweep artifact (`ptau_correction.json`) consumed only by the pre-L1 research script, NOT part of the v0.2 type. Consequently a calibrated posterior corrects the 80% interval summaries (`Comparison.lift_ci`, `ChannelLift.ci`, `DiscoveredSegment.gate_ci` — routed where those summaries are built: `analyze` in the 6-IV batch, with `fit_policy_tree`'s gate gaining the calibration-aware path there too); probabilities and expected losses remain raw and are documented as such. The L1 calibration-artifact work extends `Calibration` with the p-curve (12.4 handoff note).
- **`expected_value_of_one_more_round` formula** (the open decision from the doc stub): closed-form preposterior EVSI (Raiffa–Schlaifer two-action value of sample information) on the normal-approximated lift. From the scope's per-draw mean contrast draws: μ = mean, σ = sd (ddof=1); one more round at the same per-round n doubles the data, so the preposterior sd of the future mean is s = σ/√2; **EVOMR = s·(φ(z) − z·Φ(−z))** with z = |μ|/s; σ = 0 → 0.0. Chosen over Monte Carlo posterior-predictive simulation (needs refits — expensive, noisy) and draw-bootstrap heuristics (unprincipled). Properties match the pinned scenarios: strictly below the chosen side's expected loss mid-experiment (s < σ, L decreasing), → 0 at convergence, loss/visitor units. The CLT justifies the normal approximation for a mean-over-visitors lift. Formula to be documented in `docs/concepts/decision-theoretic-inputs.md` when the batch lands.
- **`recommendation_summary` dials:** `thresholds: DecisionThresholds | None = None` and `min_practical_effect: float = 0.02` as defaulted keyword extras beyond the spec-pinned `(treatment, segment=None)` — the established `compare.variants` semantics, preserved. Zero-member segment scope raises `ValueError` (and the same loud guard is added to `thompson_allocation`, closing the 6-II carry-forward).

## hypothesized_segments dropped from L2 analyze (owner decision, 2026-06-11)

The `analyze(hypothesized_segments=...)` parameter was removed from the L2 surface before implementation. The end-user trace: the api-design-notes passage that motivated it ("feature names PMs want segmentation across") belongs to the **L1 entry-point signature** (the Excel-PM `rounds`/`treatments`/`schedule` surface), and the notes file hypothesis-declared segments under "validated methodology, no API yet". At L2 the capability already exists compositionally — the rule algebra is public and `recommendation_summary(treatment, segment=...)` / `thompson_allocation(segments=[...])` accept caller-declared segments — so the parameter added only feature-name→level-segment sugar, with semantics that proved underdetermined under design review (feature-restricted tree discovery vs declared level-partition vs cross-product) for a consumer (L1) that has not landed. YAGNI: dropping now is free, adding later is an additive kwarg, building it wrong now was the only expensive path.

**Handoff to L1** (recorded so the design thinking isn't lost): when the L1 surface builds its `hypothesized_segments`, the worked-out candidate is the **declared level-partition** — for each named categorical feature, one segment per observed level (`EqRule(feature, level)`), computed by the existing per-segment machinery; REPLACEMENT semantics (hypotheses suppress tree discovery); `stability_score = NaN` (nothing searched, nothing to replicate); separate per-feature partitions for multi-feature lists (cross-products via the deferred predicate escape hatch); numeric features rejected until binning semantics exist. The rejected interpretation — restricting the discovery tree's feature set — fails the end-user question: a PM asking for the device breakdown must always GET a device breakdown, not "the tree declined to split".

## retain_channel_samples default flips to True (owner decision, 2026-06-11)

Surfaced while designing `analyze()`'s `Decomposition`: the per-draw channel arrays it needs were retained only on opt-in, so a default joint fit could not answer the hurdle approach's headline question ("did the treatment move conversion or basket size?"). Owner call: flip the default. The prior `False` rested on two justifications that no longer hold — the semiparametric-correction retention path is discontinued (all four variants failed to calibrate RPV; `bcf-calibration-at-scale.md`), and the memory argument inverts in practice: the calibration sweep already opts IN explicitly, so `False` protected nobody and starved interactive users. Sweep-scale contexts opt out per-site (`target/sequential.py` now does). Retention is post-sampling plumbing — numerics-neutral; baselines were recorded with explicit `True` and are unaffected; the GPU fingerprint gate confirms empirically. Consequence for `analyze()`: decomposition is populated on default fits; an explicit-opt-out posterior gets `decomposition=None` + a UserWarning naming the flag (analyze must not crash on a deliberate memory choice).

## RecommendationSummary rename (owner decision, 2026-06-11)

`MonitoringRecommendation` → `RecommendationSummary`; method `posterior.recommendation_summary(treatment, segment=None)`; `AnalysisResult.monitoring` field → `recommendation`; v1 `compare.variants.monitoring_recommendation` → `recommendation_summary` and `MonitoringThresholds` → `DecisionThresholds` — no compatibility aliases (pre-1.0, no external consumers).

Rationale (owner-raised): "monitoring" described the v1 calling context (periodic experiment check-ins), not the content, and collides with the genuine operational-monitoring surface (`pytyche.diagnostics.run_monitor`). The object is the act-now decision-theoretic assessment for one contrast — recommended decision plus its evidence. "Snapshot" was rejected as redundant: the posterior is immutable, so point-in-time-ness is structural, not something the name must encode. "Summary" aligns with the AnalysisResult-as-summary-surface contract (point estimates and probabilities, no sample arrays). The two contracts-type requirements in the bcf-public-api delta moved from MODIFIED to ADDED in the same edit — the prior shapes were locked only via contract-test snapshots, with no standing-spec requirement to modify (a latent sync failure otherwise). The `sequential-experiment-api` artifacts still reference the old names (4 hits) — updated at task 12.4 alongside the other handoff notes.

## Hold-for-unification note (binary-arm fingerprints)

The pooling-mode fingerprint scenarios in this change's `bcf-public-api` delta keep the bit-for-bit guarantee — correct here, because the fold is pure dispatch over two unchanged private helpers. The planned scalar→multivariate kernel unification (scoped in the archived `multi-arm-joint-hurdle-bcf` context-brief) will NOT be able to keep K = 2 bit-identical (structurally different PRNG key splits) and will re-baseline via a statistical-parity gate in its own delta. That re-baselining is that change's MODIFIED requirement to write; nothing in this change pre-weakens the fingerprints.

## Visualization primitives — scope

Five primitives at `pt.viz.*`:

```python
pt.viz.plot_cells(cells, ax=None)
pt.viz.plot_policy_tree(tree_policy, ax=None)
pt.viz.plot_segment_intervals(segments, ax=None)
pt.viz.plot_calibration(calibrated_posterior, reference=None, ax=None)
pt.viz.experiment_evolution_gif(history, output_path, fps=1)
```

Constrained to matplotlib + `matplotlib.animation.PillowWriter` (Pillow). No plotly, no interactive d3, no Bokeh. Interactive port from tyche-old's d3 work stays v0.3+.

Each primitive accepts an `ax=None` parameter for matplotlib subplot composition. Default behavior creates a new figure; users composing multi-panel figures pass an axes.

The GIF helper (`experiment_evolution_gif`) renders the round-by-round evolution of cell structure and policy tree into an animated GIF. Bakes to a static file the docs system can embed inline (`![evolution](evolution.gif)`); doesn't require interactive execution to view.

### Dependencies

`matplotlib >= 3.7` and `pillow >= 10.0` added to `pyproject.toml` base dependencies — the GIF writer is matplotlib's `PillowWriter`, and matplotlib already depends on Pillow, so this adds no transitive weight over the imageio alternative (owner decision 2026-06-11). The viz primitives import these lazily so users who don't touch `pt.viz` don't pay the matplotlib import cost; the lazy import lives in `pytyche/viz/__init__.py`.

## What this change does NOT do

- **L1 sequential surface** (`pt.sequential_experiment`, `Cell`, `Policy`, `Schedule`, `NextRoundPlan`, `GraduationRule`, etc.). Provided by `sequential-experiment-api`.
- **Interactive visualizations.** Static matplotlib + GIF only. d3 interactive layer is v0.3+ scope (potential port from tyche-old).
- **Sister-library serving SDK** (feature-repo, segment-repo, assignment-engine surfaces). v1 territory.
- **Smart `Calibration.auto()` default resolution.** Tracked in `sequential-experiment-api` design.md.
- **Variance-forest heteroscedasticity extension.** v0.3+ scope.
- **Persistence / serialization** of posterior, observed, PolicyTreeResult, AnalysisResult. v0.2 has no persistence surface. Tree data model representation will be reconsidered when persistence lands.
- **Custom decision-rule helpers beyond the protocol.** v0.2 ships `ExpectedLossRule` (in `sequential-experiment-api`); the `GraduationRule` protocol is documented but additional shipped rules (value-of-information, cost-aware harm threshold) are follow-up.
- **Hypothesis-declared segmentation on `analyze`.** Dropped from L2 entirely (owner decision, 2026-06-11 — see the dedicated section below). Declared segments are analyzed compositionally via `recommendation_summary(treatment, segment=...)` / `thompson_allocation(segments=[...])` with caller-constructed rules; the PM-facing convenience ships with the L1 surface.

## Pending decisions / review surface

Four items came out of the doc-drafting discussion and are flagged for maintainer review before archive. None are blockers for the doc-first task work; each may evolve the spec.

- **§9.5 decision-theoretic inputs completeness.** Whether to surface `expected_value_of_one_more_round` and per-segment `P(arm_k_is_best)` on `RecommendationSummary` / `AnalysisResult` as additional decision-theoretic inputs. Currently `ExpectedLossRule` covers expected-loss + p_positive + p_better; the broader set is api-design-notes §9.5 prescription. Pending review.
- **`DiscoveredSegment` field-shape pinning.** This change pins the contract via `bcf-public-api` MODIFIED delta, but the broader segment-contract review owed in `sequential-experiment-api` design.md may evolve it. The L2 spec scenarios capture the current field set; revisions to the segment contract land back here.
- **Graduation candidate data model.** Posterior-as-root framing suggests a simpler derived-predicate shape rather than a structured artifact. Pending in `sequential-experiment-api`; if resolved before L2 archive, the L2 capability-method surface may need adjustment.
- **Tree data model evolution path.** v0.2 ships sklearn-direct; the wrapper / rule-list-export alternatives surface when persistence lands. Document the migration path in this change's archive notes so the next iteration starts from agreed shape.

## Dependencies and ordering

```
   bartz-interface-migration   (mechanical; enum interface)
              ↓
   multi-arm-joint-hurdle-bcf  (K-arm HurdleBCFResult shape)
              ↓
   pytyche-l2-power-user-api   (THIS change — analysis surface)
              ↓
   sequential-experiment-api   (L1 surface; consumes L2 primitives
                                via the recommendation engine)
```

This change archives before `sequential-experiment-api` implementation begins. The seq-exp-api change's design.md already references the L2 primitives by name; once L2 lands, the seq-exp-api design.md and tasks.md are updated from "consumes from a pending L2 change" to "consumes from the archived L2 standing spec."

The doc-first tasks (drafting concept docs, type stubs, reference pages) in this change can run in parallel with the upstream `multi-arm-joint-hurdle-bcf` implementation work; the implementation work in this change waits for that upstream to archive.

## Result-type reprs and the treatment field (apply-time decision, 2026-06-11, owner-driven)

The tutorial's hand-formatted `print(f"...")` blocks were teaching readers
our formatting boilerplate as the way to consume results — and the public
page read like internal narration. Owner call: ship plain-text multi-line
`__repr__` on the summary-surface types now (`RecommendationSummary`,
`Comparison`, `Decomposition`, `DiscoveredSegment`, `AnalysisResult`,
`PolicyTreeResult`, `TruthComparison` — pandas/arviz precedent for
multi-line reprs on stats result objects), so notebook cells end with bare
expressions. `_repr_html_` stays in the seq-exp-api handoff (interactive-UX
bundle).

Reprs are presentation, not contract: tests assert key content and shape,
never exact formatting; no spec scenarios pin the format.

One real contract change rode along: `RecommendationSummary` gained a
`treatment: str` field (first positional). A summary that can't say what
it recommends on isn't self-describing — the same critique that renamed
the type. The bcf-public-api delta's pinned field set was amended (still
unsynced, so no standing-spec migration); the legacy `compare.variants`
producer populates it from `ComparisonResult.comparison`.
