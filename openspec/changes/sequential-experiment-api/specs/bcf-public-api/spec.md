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
