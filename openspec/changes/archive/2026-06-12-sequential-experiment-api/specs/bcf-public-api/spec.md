## ADDED Requirements

### Requirement: Fit entry points apply a supplied calibration post-fit

All fit entry points (`fit`, `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`) SHALL accept a keyword-only `calibration: Calibration | None = None` parameter. When `calibration` is `None` (the default), the fit returns the raw posterior (`is_calibrated == False`). When a `Calibration` artifact is supplied, the entry point SHALL return the equivalent of `<raw fit>.apply_calibration(calibration)` — the fit-time kwarg is an API door onto the SAME post-fit application path, not a second implementation (sampling numerics are identical either way; `apply_calibration` attaches the artifact without transforming sample arrays, per the result-dataclass requirement).

This replaces the prior `NotImplementedError` guard ("calibration is not yet supported at the fit boundary") — the post-fit method landed in `pytyche-l2-power-user-api`, and the kwarg now delegates to it. All of `apply_calibration`'s existing semantics propagate unchanged through the kwarg: the `applies_to` regime-mismatch `ValueError`, the K ≥ 3 `NotImplementedError` (until the calibration-track lift), and rejection of non-artifact inputs.

#### Scenario: calibration kwarg is sugar over apply_calibration
- **GIVEN** an `ObservedExperimentData` and a matching K = 2 `Calibration` artifact
- **WHEN** `via_kwarg = pt.fit_hurdle_bcf(observed, calibration=cal, seed=s)` and `via_method = pt.fit_hurdle_bcf(observed, seed=s).apply_calibration(cal)` are called
- **THEN** both return `HurdleBCFResult` instances with `is_calibrated is True` and `calibration is cal`
- **AND** the two posteriors' sample arrays are numerically identical (one sampling path; the kwarg adds no numerics)

#### Scenario: calibration=None returns the raw posterior
- **WHEN** any fit entry point is called without a `calibration` argument
- **THEN** the returned posterior has `is_calibrated is False` and `calibration is None`
- **AND** no calibration-related exception or warning is raised

#### Scenario: kwarg propagates apply_calibration's guards
- **GIVEN** a `Calibration` artifact whose regime does not match the observed data
- **WHEN** `pt.fit_hurdle_bcf(observed, calibration=mismatched)` is called
- **THEN** `ValueError` naming the mismatched dimension propagates (the same error `apply_calibration` raises)

### Requirement: Fit verbosity is opt-in and recorded phase timings are honest

`fit_hurdle_bcf` SHALL accept a keyword-only `progress: bool = False` parameter (owner-approved interactive-UX design, 2026-06-12). With the default `progress=False`, a fit SHALL write nothing to stdout — the library never prints uninvited (this retires the prior unconditional GFR warm-start banners, per-sweep lines, CPU-GFR chain lines, and between-chunk `[i/N]` diagnostic prints). With `progress=True`, the joint-hurdle fit path SHALL report phase progress on stderr covering at least the GFR warm-start sweeps and the MCMC chunks; the rendering format is unpinned. The `pooling="independent"` path accepts the parameter but has no per-phase reporting hooks (its channels fit inside JIT-compiled loops); this limitation SHALL be documented on the `fit_hurdle_bcf` docstring.

Recorded phase timings (the result's `phase_timing` breakdown, including the per-sweep GFR entries) SHALL measure completed device work — timestamps are taken only after the phase's JAX computation has materialized, never around an asynchronous dispatch.

#### Scenario: A default fit is silent on stdout
- **WHEN** `pt.fit_hurdle_bcf(observed, seed=s)` runs with default `progress=False`
- **THEN** nothing is written to stdout during the fit

#### Scenario: progress=True reports both reportable phases on stderr
- **WHEN** `pt.fit_hurdle_bcf(observed, seed=s, progress=True)` runs a joint-hurdle fit
- **THEN** stdout stays silent
- **AND** the stderr progress output identifies the GFR warm-start phase and the MCMC phase

#### Scenario: Recorded GFR sweep timings reflect completed work
- **GIVEN** a joint-hurdle fit configured with `num_gfr_sweeps >= 2`
- **WHEN** the result diagnostics' per-sweep GFR timings are inspected
- **THEN** every sweep records a strictly positive duration (the asynchronous-dispatch artifact that recorded ~0 for every sweep after the first is gone)

## MODIFIED Requirements

### Requirement: fit_hurdle_bcf accepts pooling kwarg with default "joint"

`fit_hurdle_bcf(observed, *, pooling: Literal["joint", "independent"] = "joint", ...)` SHALL fold the joint shared-tree and the independent two-stage hurdle fits under one signature. `pooling="joint"` (the default) runs the canonical joint shared-tree MCMC — both forests share tree topology, leaf values are per-channel, and grow/prune accept/reject uses the joint hurdle log-marginal. `pooling="independent"` runs the literature-baseline two-stage fit — `fit_binary_bcf` for conversion, `fit_continuous_bcf` for log-severity on converters, posterior-composed RPV CATEs.

Both modes SHALL return a `HurdleBCFResult` carrying `rpv_cate_samples` and the channel-specific sample fields (point estimates are derived downstream — e.g. `AnalysisResult.cate_per_visitor` — not stored on the posterior). `HurdleBCFResult` SHALL carry a `pooling: Literal["joint", "independent"]` field reflecting which mode produced it. Downstream analysis methods (`analyze`, `fit_policy_tree`, `thompson_allocation`, `apply_calibration`, `recommendation_summary`, `evaluate_against_truth`, `has_credible_segments`, `has_decomposition`) SHALL work identically regardless of `pooling`.

`pooling="independent"` is binary-arm-only: the two-stage composer is built on `fit_binary_bcf` + `fit_continuous_bcf`, which reject multi-arm `Z`. `fit_hurdle_bcf(observed, pooling="independent")` with K ≥ 3 treatment levels SHALL raise `NotImplementedError` pointing at `pooling="joint"` (the multi-arm path).

Internal mechanics: `pytyche.bcf.hurdle._fit_joint_hurdle_bcf` (the prior `fit_joint_hurdle_bcf` body) and `pytyche.bcf.hurdle._fit_independent_hurdle_bcf` (the prior `fit_hurdle_bcf` body in `compose.py`) become private helpers; the public `fit_hurdle_bcf` dispatches on the `pooling` kwarg. The `scripts/calibration_sweep_v2.py` call site is migrated to the public `fit_hurdle_bcf` (it already holds an `ObservedExperimentData`; default pooling="joint"). The `fit_joint_hurdle_bcf` name disappears everywhere. (The pre-L1 `target/sequential.py` research-script loop, briefly retained as a private-helper consumer, is DELETED by `sequential-experiment-api` — superseded by the public `pt.sequential_experiment` surface; no private-helper consumer remains outside the BCF package.) The regression-fingerprint baselines (`BASELINE_HURDLE` for independent, `BASELINE_JOINT_SINGLE` for joint) are preserved bit-for-bit on the private raw-array helpers, and a wrapper-equivalence test pins that the public `fit_hurdle_bcf(observed)` produces numerically identical posterior arrays to the private helper invoked on `extract_fit_arrays(observed)`'s outputs with the same config — transferring the baseline guarantee to the public surface. The test suite parameterizes hurdle tests over the two pooling modes.

The default `pooling="joint"` reflects pytyche's methodological recommendation — the joint shared-tree borrows strength across the conversion and severity channels and is the v0.2+ canonical fit. Users with channels driven by different feature subsets (where the shared-topology assumption is wrong) opt in to `pooling="independent"`. The choice is documented in `docs/concepts/multi-arm-hurdle-bcf.md`.

#### Scenario: fit_hurdle_bcf default pooling is "joint"
- **WHEN** `inspect.signature(pt.fit_hurdle_bcf).parameters["pooling"]` is inspected
- **THEN** the default value is the string `"joint"`
- **AND** the kind is `inspect.Parameter.KEYWORD_ONLY`

#### Scenario: default pooling matches prior fit_joint_hurdle_bcf numerical fingerprint
- **GIVEN** an `ObservedExperimentData` matching the `BASELINE_JOINT_SINGLE` recording inputs
- **WHEN** `pt.fit_hurdle_bcf(observed)` is called at `num_chains=1` (i.e. pooling defaults to `"joint"`)
- **THEN** outputs match `BASELINE_JOINT_SINGLE` within `1e-3` (bit-identical to prior `fit_joint_hurdle_bcf`)
- **AND** the returned `HurdleBCFResult.pooling` is `"joint"`

#### Scenario: pooling="independent" matches prior independent-composer fingerprint
- **GIVEN** an `ObservedExperimentData` matching the `BASELINE_HURDLE` recording inputs (the prior independent-composer baseline)
- **WHEN** `pt.fit_hurdle_bcf(observed, pooling="independent")` is called
- **THEN** outputs match `BASELINE_HURDLE` within `1e-3` (bit-identical to prior `fit_hurdle_bcf` in `compose.py`)
- **AND** the returned `HurdleBCFResult.pooling` is `"independent"`

#### Scenario: HurdleBCFResult.pooling field is locked
- **WHEN** `dataclasses.fields(HurdleBCFResult)` is inspected
- **THEN** the field set includes a `pooling: Literal["joint", "independent"]` field
- **AND** the field has no default value (caller must populate; the public `fit_hurdle_bcf` does so based on the kwarg)

#### Scenario: Analysis methods work identically across both pooling modes
- **GIVEN** two `HurdleBCFResult` instances from the same observed data, one with `pooling="joint"` and one with `pooling="independent"`
- **WHEN** `posterior.analyze(...)` and `posterior.fit_policy_tree(...)` are called on each
- **THEN** both calls succeed and return the same `type(result)`
- **AND** any numerical differences are attributable to the pooling difference itself, NOT to method-availability or shape gaps

#### Scenario: pooling="independent" rejects multi-arm Z
- **GIVEN** an `ObservedExperimentData` whose treatment column carries K = 3 levels
- **WHEN** `pt.fit_hurdle_bcf(observed, pooling="independent")` is called
- **THEN** `NotImplementedError` is raised pointing at `pooling="joint"` as the multi-arm path

#### Scenario: fit_joint_hurdle_bcf is not importable (folded into fit_hurdle_bcf)
- **WHEN** `from pytyche import fit_joint_hurdle_bcf` is executed
- **THEN** `ImportError` is raised
- **AND** the error message points at `fit_hurdle_bcf(pooling="joint")` as the replacement

#### Scenario: calibration_sweep_v2.py uses the public fit_hurdle_bcf
- **WHEN** the imports in `scripts/calibration_sweep_v2.py` are inspected
- **THEN** `calibration_sweep_v2.py` imports the public `fit_hurdle_bcf` (not the prior `fit_joint_hurdle_bcf`) and its default-kwarg call produces a `HurdleBCFResult` with `pooling="joint"`
- **AND** the name `fit_joint_hurdle_bcf` appears nowhere outside the archive
- **AND** no module under `pytyche.target` exists to consume the private helpers (deleted by `sequential-experiment-api`)

#### Scenario: Public wrapper is numerically identical to the private helper
- **GIVEN** an `ObservedExperimentData` and a seed
- **WHEN** `pt.fit_hurdle_bcf(observed, seed=s, **fit_kwargs)` and `_fit_joint_hurdle_bcf(X, Z, Y, propensity, config)` are called, where `(X, Z, Y, propensity)` come from `extract_fit_arrays(observed)` and `config` carries the same fit kwargs and `random_seed=s`
- **THEN** the two posteriors' sample arrays are numerically identical (bit-for-bit) — the public wrapper adds plumbing (extraction, stashing, provenance), never numerics

### Requirement: Observed-data extraction at the fit boundary is deterministic and pinned

The fit entry points consume `ObservedExperimentData`; the BCF kernels consume arrays. A single internal adapter SHALL be the only path from one to the other, and every analysis method that needs arrays SHALL reach them through the same adapter (so fit-time and analysis-time encodings cannot drift). The extraction contract:

- **Row order.** Rows are the concatenated variants in variant-list order: `pd.concat([v.visitors for v in observed.variants], ignore_index=True)` — the existing `AlignedVisitorArray` convention. Every per-visitor output (CATE samples, policy-tree routing, analysis arrays) aligns to this order.
- **Treatment encoding.** `Z[i] = j` for rows contributed by `observed.variants[j]`. The first variant is the control/reference arm (`Z = 0`) per the existing `ObservedExperimentData` convention; variant names are labels only — no name parsing, no reordering. `K = len(observed.variants)`.
- **Outcome column.** Selected by `observed.metric` through an explicit registry: `"revenue_per_visitor"` → the `revenue` column; `"conversion_rate"` → the `converted` column. An unregistered metric SHALL raise `ValueError` naming the registered metrics. `pt.fit`'s dispatch rules (`l2-analysis-primitives`) operate on this extracted outcome array.
- **Feature matrix.** Feature columns are the visitors-DataFrame columns minus the `VISITOR_SCHEMA` columns and minus the reserved per-visitor columns (the propensity columns and `cell`, below). Encoding: categorical/object columns one-hot encoded via `pd.get_dummies(drop_first=True)`; numeric and bool columns cast to float; final column order sorted lexicographically (the deterministic recipe already used by `scripts/calibration_sweep_v2.py`). The same input columns SHALL always produce the same `(X, feature_names)`.
- **Propensity.** `propensity` (K = 2; semantics `P(Z = 1 | x)`) and `propensity_1` … `propensity_{K−1}` (K ≥ 3; `P(Z = k | x)`) are RESERVED per-visitor column names, documented in `pytyche.contracts` alongside `VISITOR_SCHEMA`. They are excluded from the feature matrix at every K. At K = 2 the adapter forwards the `propensity` column to the fits' `(n,)` propensity parameter when present, else the empirical arm-1 share `n_1 / n` (constant; reproduces the current `pi = 0.5` convention under a balanced design). The GPU estimators currently treat the propensity parameter as reserved/unused (`hurdle/model.py`, `continuous.py` document it as such); this contract pins the data-plumbing shape so adaptively-collected data can carry true propensities without a schema break once an estimator consumes them.
- **Cell membership.** `cell` is a RESERVED per-visitor column name, documented in `pytyche.contracts` alongside the propensity columns. It carries the id of the sequential-experiment cell that allocated the visitor (recorded at data-generation time — membership is not derivable from the treatment received, since e.g. an Explore-cell visitor can draw control). It is excluded from the feature matrix at every K and is otherwise ignored by the single-shot fit path; the sequential-experiment loop consumes it to compute per-cell observations (`sequential-experiment-loop`).
- **Derived name accessors.** `ObservedExperimentData` SHALL gain read-only properties `control_name: str` (= `variants[0].name`) and `treatment_names: tuple[str, ...]` (= names of `variants[1:]`, in order). Properties, not fields — the `ObservedExperimentData` field inventory and `CONTRACT_VERSION` are unchanged.

#### Scenario: Z follows variant-list order, not variant names
- **GIVEN** an `ObservedExperimentData` with variants named `["holdout", "aggressive_promo", "baseline_promo"]` in that list order
- **WHEN** the fit-boundary extraction runs
- **THEN** rows from `"holdout"` carry `Z = 0`, rows from `"aggressive_promo"` carry `Z = 1`, rows from `"baseline_promo"` carry `Z = 2`
- **AND** `observed.control_name == "holdout"` and `observed.treatment_names == ("aggressive_promo", "baseline_promo")`

#### Scenario: Feature columns exclude schema and reserved columns
- **GIVEN** visitors DataFrames carrying the `VISITOR_SCHEMA` columns, two feature columns (`device`, `past_purchases`), a `propensity` column, and a `cell` column
- **WHEN** the extraction runs
- **THEN** `feature_names` contains only encodings of `device` and `past_purchases` (one-hot `drop_first=True` for `device`, float cast for `past_purchases`), sorted lexicographically
- **AND** no `VISITOR_SCHEMA` column, no propensity column, and no `cell` column appears in `feature_names`

#### Scenario: Outcome column follows the metric registry
- **GIVEN** `observed.metric == "revenue_per_visitor"`
- **WHEN** the extraction runs
- **THEN** the outcome array equals the concatenated `revenue` column
- **AND** for `observed.metric == "conversion_rate"` it equals the concatenated `converted` column cast to float
- **AND** an unregistered metric string raises `ValueError` naming the registered metrics

#### Scenario: Missing propensity column defaults to the empirical share at K = 2
- **GIVEN** a K = 2 `ObservedExperimentData` with no `propensity` column and 4,000 of 10,000 visitors in the treatment variant
- **WHEN** the extraction runs
- **THEN** the forwarded propensity array is constant `0.4` with shape `(10000,)`
- **AND** when a `propensity` column IS present, the forwarded array equals that column verbatim
