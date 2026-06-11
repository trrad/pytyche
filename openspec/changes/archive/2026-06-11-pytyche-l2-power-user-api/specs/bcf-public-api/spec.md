## MODIFIED Requirements

### Requirement: BCF public symbols are reachable at canonical paths

After this change, the BCF public surface SHALL be reachable both via top-level `pytyche.*` re-exports (per the public `__init__.py`) and via canonical submodule paths. The locked symbols, with their canonical homes:

- `fit_continuous_bcf` — `pytyche.bcf.continuous`
- `fit_binary_bcf` — `pytyche.bcf.binary`
- `fit_hurdle_bcf` — `pytyche.bcf.hurdle` (the canonical hurdle fit; accepts `pooling: Literal["joint", "independent"] = "joint"` per the new "fit_hurdle_bcf accepts pooling kwarg" requirement below — folds the prior `fit_joint_hurdle_bcf` (joint shared-tree, now `pooling="joint"`) and the prior `fit_hurdle_bcf` (independent two-stage composer, now `pooling="independent"`) under one signature)
- `fit` — `pytyche.bcf.dispatch` (auto-selecting fit entry point added by this change)
- `compute_num_trees_tau` — `pytyche.bcf.config`
- `GPUBCFConfig`, `ContinuousBCFResult`, `BinaryBCFResult`, `HurdleBCFResult` — `pytyche.bcf.config` (the three result types drop the `GPU` qualifier — GPU is an implementation detail, not part of the contract; `HurdleBCFResult` is the renamed `JointGPUBCFResult` and carries both pooling modes)

Underscore-prefixed helpers consumed externally SHALL ALSO be reachable at canonical submodule paths:

- `_compute_basis`, `_preprocess_covariates` — `pytyche.bcf.preprocess`
- `_fused_scatter_add` — `pytyche.bcf.kernels`
- `_init_hurdle_forest`, `_hurdle_propose_grow`, `_hurdle_propose_prune`, `_propose_single_tree` — `pytyche.bcf.hurdle.proposals`
- `_hurdle_step_forest` — `pytyche.bcf.hurdle.step`
- `_solve_gamma_prior`, `_log_marginal_leaves`, `_hurdle_sufficient_stats*` — `pytyche.bcf.lml`

#### Scenario: Top-level package imports succeed
- **WHEN** `from pytyche import fit, fit_continuous_bcf, fit_binary_bcf, fit_hurdle_bcf, compute_num_trees_tau, GPUBCFConfig, ContinuousBCFResult, BinaryBCFResult, HurdleBCFResult` is executed in a fresh interpreter
- **THEN** all nine names resolve without ImportError
- **AND** each callable retains its `inspect.signature` shape (parameter names, kinds, defaults, annotations) per the snapshot captured at change-start in `SIGNATURE_SNAPSHOTS`
- **AND** `pytyche.__all__` contains every public name
- **AND** `fit_joint_hurdle_bcf` is NOT importable from `pytyche` (folded into `fit_hurdle_bcf(pooling="joint")`)

#### Scenario: Canonical submodule paths resolve
- **WHEN** `from pytyche.bcf.preprocess import _compute_basis, _preprocess_covariates`, `from pytyche.bcf.dispatch import fit`, and `from pytyche.bcf.kernels import _fused_scatter_add` are executed
- **THEN** every name resolves
- **AND** each is the same object (by `is`-comparison) as the corresponding attribute on its canonical module

### Requirement: GPUBCFConfig dataclass shape is locked

`GPUBCFConfig` SHALL remain a frozen dataclass with the exact field inventory captured in `CONFIG_FIELDS_SNAPSHOT`: 25 fields with locked names, types, defaults, and ordering. Adding a field, removing a field, reordering fields, or changing a default is a breaking change and MUST be a separate spec change with explicit deprecation.

This change flips ONE default: `retain_channel_samples` moves from `False` to `True` (owner decision, 2026-06-11). Rationale: the conversion/severity decomposition is the headline output of the hurdle approach — `analyze()`'s `Comparison.decomposition` needs the per-draw channel arrays for its credible intervals, and a default fit that cannot answer "did the treatment move conversion or basket size?" is backwards. The prior `False` default served two consumers that no longer justify it: the semiparametric-correction research path (discontinued — all four variants failed to calibrate RPV, per `docs/concepts/bcf-calibration-at-scale.md`) and sweep-scale memory (the calibration sweep already sets the flag EXPLICITLY — `scripts/calibration_sweep_v2.py` — and the pre-L1 `target/sequential.py` loop now opts out explicitly since it consumes only the composed RPV contrasts). Retention is post-sampling plumbing: the flip does not alter any sampled numerics; all fingerprint baselines (recorded with explicit `retain_channel_samples=True`) are unaffected.

#### Scenario: Field inventory matches snapshot
- **WHEN** `dataclasses.fields(GPUBCFConfig)` is collected and each field is rendered as `(name, str(field.type), repr(field.default))`
- **THEN** the resulting list is identical to `CONFIG_FIELDS_SNAPSHOT`
- **AND** `GPUBCFConfig.__dataclass_params__.frozen` is `True`

#### Scenario: Default values reproduce
- **WHEN** `GPUBCFConfig()` is constructed with no arguments
- **THEN** every default-bearing field on the resulting instance equals the value captured in `CONFIG_FIELDS_SNAPSHOT` (e.g., `num_burnin=200`, `num_mcmc=200`, `num_trees_mu=200`, `num_trees_tau=50`, `alpha_mu=0.95`, `beta_mu=2.0`, `alpha_tau=0.75`, `beta_tau=3.0`, `random_seed=42`, `num_chains=1`, `gfr_backend="gpu"`, `freeze_gamma=False`, `retain_channel_samples=True`, `focal_severity=False`)

#### Scenario: Default fit carries the channel draws the decomposition needs
- **GIVEN** a K = 2 joint hurdle fit with a default-constructed config
- **WHEN** the result's channel sample fields are inspected
- **THEN** `p0_samples`/`p1_samples`/`sev0_samples`/`sev1_samples` are populated `(n, S_total)` arrays (not `None`)
- **AND** an explicit `retain_channel_samples=False` fit leaves them `None` (the sweep-scale opt-out branch)

### Requirement: BCF result dataclasses preserve shape and derived properties

The three result dataclasses (`ContinuousBCFResult`, `BinaryBCFResult`, `HurdleBCFResult`) SHALL remain frozen. `HurdleBCFResult.sigma2_samples` SHALL remain a `property`.

Each result type SHALL carry an `observed: ObservedExperimentData` field added by this change, holding the input data the fit consumed per the `observed_copy` parameter semantics defined in the `l2-result-types` capability.

Each result type SHALL also carry an `is_calibrated: bool` field added by this change, default `False` on fit-time construction, AND a `calibration: Calibration | None` field (kw-only, `repr=False`, default `None`) holding the calibration artifact when one has been applied. The corrections are query-time remappings, so `apply_calibration` attaches the artifact rather than transforming sample arrays: the new instance returned by `posterior.apply_calibration(calibration)` SHALL carry `is_calibrated = True` and `calibration` set to the artifact, with every sample array the SAME object as the original's (bit-identical — fingerprints unaffected). Interval-producing summaries consult the attached artifact (the v0.2 correction scope is intervals only — see the design doc "apply_calibration semantics" section); probabilities and expected losses are computed from raw draws in v0.2. `AnalysisResult.is_calibrated` SHALL be a `@property` that delegates to the underlying posterior's field; `Experiment.analysis.is_calibrated` reads through that property.

The K-arm extensions defined in the `multi-arm-joint-hurdle-bcf` change (per-arm `p_samples`/`sev_samples (n, S_total, K)`, contrast `rpv_cate_samples (n, S_total, K − 1)`, and the **scalar** `tau0_samples (S_total,)` at every K — there is no precision matrix) are preserved by this change. The legacy binary-arm field inventories at K = 2 are preserved bit-for-bit.

#### Scenario: Each result dataclass field inventory matches snapshot (including observed, is_calibrated, and calibration fields)
- **WHEN** `dataclasses.fields(cls)` is collected for each of the three result classes
- **THEN** the resulting list matches the entry in `RESULT_FIELDS_SNAPSHOTS_V4` — the updated snapshot includes the new `observed: ObservedExperimentData` field, the new `is_calibrated: bool` field, AND the new `calibration: Calibration | None` field on each result class
- **AND** each class's `__dataclass_params__.frozen` is `True`

#### Scenario: is_calibrated defaults to False on a fresh fit
- **WHEN** `pt.fit(observed)` (or any explicit `pt.fit_*_bcf(observed, ...)`) is called
- **THEN** the returned posterior's `is_calibrated` is `False`

#### Scenario: is_calibrated becomes True after apply_calibration
- **GIVEN** a posterior with `is_calibrated == False` and a `Calibration` instance
- **WHEN** `calibrated = posterior.apply_calibration(calibration)` is called
- **THEN** `calibrated.is_calibrated is True`
- **AND** the original posterior's `is_calibrated` is unchanged (still `False`); `apply_calibration` returns a new instance, does not mutate

#### Scenario: AnalysisResult.is_calibrated delegates to the posterior
- **GIVEN** a posterior (calibrated or not) and `analysis = posterior.analyze()`
- **WHEN** `analysis.is_calibrated` is accessed
- **THEN** the value equals `posterior.is_calibrated`

#### Scenario: sigma2_samples is a property
- **WHEN** `inspect.getattr_static(HurdleBCFResult, "sigma2_samples")` is accessed
- **THEN** the descriptor is a `property` instance with a non-None `fget`

### Requirement: Pure-math primitives produce deterministic, locked outputs

The pure-math primitives that drive BCF behavior (`_solve_gamma_prior`, `compute_num_trees_tau`, `_log_marginal_leaves`, `_hurdle_sufficient_stats*`, `_compute_basis`) SHALL produce deterministic outputs that match snapshots captured at change-start. The K-arm extensions from `multi-arm-joint-hurdle-bcf` are preserved.

This requirement is unchanged from `multi-arm-joint-hurdle-bcf`'s contract; the L2 change inherits without modification.

#### Scenario: Gamma prior moment-matching is deterministic
- **WHEN** `_solve_gamma_prior(num_trees_total=50, var_tau=0.5)` is called twice in the same process
- **THEN** both calls return identical `(a, b)` tuples
- **AND** `(a, b)` matches `GAMMA_PRIOR_SNAPSHOT` within `0.05` per element

#### Scenario: _compute_basis dispatches on K (preserved from multi-arm)
- **GIVEN** `Z` a `(n,)` int array with values in `{0, 1}` (K = 2)
- **WHEN** `_compute_basis(Z)` is called
- **THEN** the returned array has shape `(n,)` with values `+0.5`/`-0.5` per the adaptive coding (bit-identical to pre-change)

### Requirement: End-to-end BCF fits match locked numerical fingerprints

The binary-arm baselines (`BASELINE_CONTINUOUS`, `BASELINE_BINARY`, `BASELINE_HURDLE`, `BASELINE_JOINT_SINGLE`, `BASELINE_JOINT_MULTI`) and K-arm baselines (`BASELINE_JOINT_K3`, `BASELINE_JOINT_K10`) from prior changes SHALL be preserved bit-for-bit by this change. The L2 surface (`pt.fit`, observed stashing, analysis methods) SHALL NOT alter the fit numerical outputs.

#### Scenario: Joint-pooling hurdle BCF binary-arm fingerprint preserved
- **WHEN** `pt.fit_hurdle_bcf(observed, pooling="joint")` runs with `BASELINE_JOINT_SINGLE`-pinned inputs at `num_chains=1`
- **THEN** outputs match `BASELINE_JOINT_SINGLE` within `1e-3` (bit-identical to the prior `fit_joint_hurdle_bcf` implementation)

#### Scenario: pt.fit produces identical output to explicit fit_hurdle_bcf at default pooling
- **GIVEN** an `ObservedExperimentData` that dispatches to `fit_hurdle_bcf` per the `l2-analysis-primitives` dispatch rules
- **WHEN** `pt.fit(observed)` and `pt.fit_hurdle_bcf(observed)` are both called with identical seeds and kwargs
- **THEN** the two returned posteriors carry identical numerical samples (within `1e-9` per array element)
- **AND** both carry `pooling="joint"` (the auto-dispatch default)
- **AND** both carry the same `observed` field per `observed_copy` semantics

### Requirement: Multi-arm treatment encodings are validated at the fit entry points

Unsupported treatment encodings SHALL fail loudly at the entry point rather than propagate into kernel shape errors or silently fit a wrong model. (This restates the requirement added by `multi-arm-joint-hurdle-bcf` under the entry points as renamed by this change — the guards move with the `fit_joint_hurdle_bcf` → `fit_hurdle_bcf(pooling=)` fold; guard behavior is unchanged.)

- `_compute_basis(Z)` SHALL raise `ValueError` when `Z` carries fewer than two treatment levels (`int(Z.max()) + 1 < 2`).
- `fit_hurdle_bcf` SHALL raise `ValueError` (at the public entry, before pooling dispatch) when the extracted `Z` does not contain every level `0..K-1` — a missing level would otherwise be fit as a phantom arm whose contrast estimates are prior-only. With variant-order extraction this fires exactly when some `observed.variants[j]` contributes zero rows.
- `fit_hurdle_bcf(pooling="joint")` SHALL raise `NotImplementedError` for `per_leaf_gamma=True` at K ≥ 3 — the NG per-leaf precision path is binary-arm-only; the K ≥ 3 path runs the NN (homoscedastic) body.
- `fit_binary_bcf` and `fit_continuous_bcf` SHALL raise `NotImplementedError` when `Z` carries K ≥ 3 treatment levels — multi-arm is available for the hurdle estimator only.
- (`fit_hurdle_bcf(pooling="independent")` at K ≥ 3 raises `NotImplementedError` per the pooling requirement above, before these guards are relevant.)

#### Scenario: Missing treatment level raises at the hurdle entry point
- **GIVEN** an `ObservedExperimentData` whose third variant carries zero visitor rows (level 2 absent; K = 3)
- **WHEN** `pt.fit_hurdle_bcf(observed)` is called
- **THEN** `ValueError` is raised naming the observed levels and the expected `0..K-1` range
- **AND** the guard fires before any GFR or MCMC work begins

#### Scenario: per_leaf_gamma is rejected at K >= 3
- **GIVEN** an `ObservedExperimentData` with K = 3 variants and a config with `per_leaf_gamma=True`
- **WHEN** `pt.fit_hurdle_bcf(observed, pooling="joint")` is called
- **THEN** `NotImplementedError` is raised before any sampling

#### Scenario: Constant Z raises in _compute_basis
- **WHEN** `_compute_basis(Z)` is called with `Z` containing only zeros
- **THEN** `ValueError` is raised (at least two treatment levels required)

#### Scenario: Binary and continuous fits reject multi-arm Z
- **WHEN** `fit_binary_bcf` or `fit_continuous_bcf` is called with K = 3 treatment levels
- **THEN** `NotImplementedError` is raised referencing the hurdle estimator as the only multi-arm surface

## ADDED Requirements

### Requirement: Fit entry points accept observed_copy parameter

All fit entry points (`fit`, `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`) SHALL accept an `observed_copy: Literal["view", "deep", "ref"] = "view"` parameter controlling the observed-data stashing semantics on the returned result. The parameter SHALL be keyword-only.

The observed-stashing semantics are defined in the `l2-result-types` capability ("Posterior result types stash observed data").

#### Scenario: observed_copy is keyword-only on every fit entry point
- **WHEN** `inspect.signature(pt.fit_hurdle_bcf).parameters["observed_copy"].kind` is inspected (and same for `pt.fit`, `pt.fit_continuous_bcf`, `pt.fit_binary_bcf`)
- **THEN** the kind is `inspect.Parameter.KEYWORD_ONLY`
- **AND** the default value is the string `"view"`

#### Scenario: observed_copy is forwarded through independent-pooling composition with single deep-copy
- **GIVEN** a hurdle observed dataset (zero-inflated Y)
- **WHEN** `pt.fit_hurdle_bcf(observed, pooling="independent", observed_copy="deep")` is called
- **THEN** the returned `HurdleBCFResult.observed` is deep-copied per the `l2-result-types` scenarios
- **AND** the public wrapper performs the deep-copy ONCE at the top before dispatching to `_fit_binary_bcf` and `_fit_continuous_bcf`; the two internal sub-fits each receive the SAME deep-copied `observed` instance (verified by `_fit_binary_bcf_result.observed is _fit_continuous_bcf_result.observed`) — single copy, shared by both channels, no double memory cost.
- **AND** for `pooling="joint"` there is no internal sub-fit composition; the single joint MCMC receives the deep-copied `observed` directly.

### Requirement: fit_hurdle_bcf accepts pooling kwarg with default "joint"

`fit_hurdle_bcf(observed, *, pooling: Literal["joint", "independent"] = "joint", ...)` SHALL fold the joint shared-tree and the independent two-stage hurdle fits under one signature. `pooling="joint"` (the default) runs the canonical joint shared-tree MCMC — both forests share tree topology, leaf values are per-channel, and grow/prune accept/reject uses the joint hurdle log-marginal. `pooling="independent"` runs the literature-baseline two-stage fit — `fit_binary_bcf` for conversion, `fit_continuous_bcf` for log-severity on converters, posterior-composed RPV CATEs.

Both modes SHALL return a `HurdleBCFResult` carrying `rpv_cate_samples` and the channel-specific sample fields (point estimates are derived downstream — e.g. `AnalysisResult.cate_per_visitor` — not stored on the posterior). `HurdleBCFResult` SHALL carry a `pooling: Literal["joint", "independent"]` field reflecting which mode produced it. Downstream analysis methods (`analyze`, `fit_policy_tree`, `thompson_allocation`, `apply_calibration`, `recommendation_summary`, `evaluate_against_truth`, `has_credible_segments`, `has_decomposition`) SHALL work identically regardless of `pooling`.

`pooling="independent"` is binary-arm-only: the two-stage composer is built on `fit_binary_bcf` + `fit_continuous_bcf`, which reject multi-arm `Z`. `fit_hurdle_bcf(observed, pooling="independent")` with K ≥ 3 treatment levels SHALL raise `NotImplementedError` pointing at `pooling="joint"` (the multi-arm path).

Internal mechanics: `pytyche.bcf.hurdle._fit_joint_hurdle_bcf` (the prior `fit_joint_hurdle_bcf` body) and `pytyche.bcf.hurdle._fit_independent_hurdle_bcf` (the prior `fit_hurdle_bcf` body in `compose.py`) become private helpers; the public `fit_hurdle_bcf` dispatches on the `pooling` kwarg. The `scripts/calibration_sweep_v2.py` call site is migrated to the public `fit_hurdle_bcf` (it already holds an `ObservedExperimentData`; default pooling="joint"). The `target/sequential.py` research-script loop — which builds raw arrays internally and is deprecated/rebuilt by `sequential-experiment-api` — migrates to the private `_fit_joint_hurdle_bcf` with a comment marking it a pre-L1 internal consumer; the `fit_joint_hurdle_bcf` name disappears everywhere. The regression-fingerprint baselines (`BASELINE_HURDLE` for independent, `BASELINE_JOINT_SINGLE` for joint) are preserved bit-for-bit on the private raw-array helpers, and a wrapper-equivalence test pins that the public `fit_hurdle_bcf(observed)` produces numerically identical posterior arrays to the private helper invoked on `extract_fit_arrays(observed)`'s outputs with the same config — transferring the baseline guarantee to the public surface. The test suite parameterizes hurdle tests over the two pooling modes.

The default `pooling="joint"` reflects pytyche's methodological recommendation — the joint shared-tree borrows strength across the conversion and severity channels and is the v0.2+ canonical fit. Users with channels driven by different feature subsets (where the shared-topology assumption is wrong) opt in to `pooling="independent"`. The choice is documented in [docs/concepts/multi-arm-hurdle-bcf.md](TODO).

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

#### Scenario: calibration_sweep_v2.py uses the public fit_hurdle_bcf; sequential.py uses the private helper
- **WHEN** the imports in `scripts/calibration_sweep_v2.py` and `pytyche.target.sequential` are inspected
- **THEN** `calibration_sweep_v2.py` imports the public `fit_hurdle_bcf` (not the prior `fit_joint_hurdle_bcf`) and its default-kwarg call produces a `HurdleBCFResult` with `pooling="joint"`
- **AND** `pytyche.target.sequential` imports `_fit_joint_hurdle_bcf` (the private helper) with a comment marking it a pre-L1 internal consumer slated for the `sequential-experiment-api` rebuild
- **AND** the name `fit_joint_hurdle_bcf` appears nowhere outside the archive

#### Scenario: Public wrapper is numerically identical to the private helper
- **GIVEN** an `ObservedExperimentData` and a seed
- **WHEN** `pt.fit_hurdle_bcf(observed, seed=s, **fit_kwargs)` and `_fit_joint_hurdle_bcf(X, Z, Y, propensity, config)` are called, where `(X, Z, Y, propensity)` come from `extract_fit_arrays(observed)` and `config` carries the same fit kwargs and `random_seed=s`
- **THEN** the two posteriors' sample arrays are numerically identical (bit-for-bit) — the public wrapper adds plumbing (extraction, stashing, provenance), never numerics

### Requirement: Analysis methods on result types

Every posterior result type (`HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`) SHALL expose the analysis methods defined in `l2-analysis-primitives` capability (`analyze`, `fit_policy_tree`, `thompson_allocation`, `apply_calibration`, `recommendation_summary`, `evaluate_against_truth`) and the capability-detection methods (`has_credible_segments`, `has_decomposition`). Method signatures and return-type contracts are defined in `l2-analysis-primitives`.

This requirement adds method contracts to the bcf-public-api locked spec so that the analysis methods are part of the locked surface, not just convenience helpers.

#### Scenario: All three result types expose analyze method
- **WHEN** `inspect.getattr_static(cls, "analyze")` is called for each of `HurdleBCFResult`, `ContinuousBCFResult`, `BinaryBCFResult`
- **THEN** the descriptor is a method (callable) on each class
- **AND** the method signature accepts the embedded policy-tree keywords (`max_depth`, `min_segment_share`, `n_bootstrap`, `bootstrap_seed`)

#### Scenario: All three result types expose fit_policy_tree, thompson_allocation, apply_calibration, recommendation_summary, evaluate_against_truth methods
- **WHEN** `inspect.getattr_static(cls, name)` is called for each of the five method names on each of the three result types
- **THEN** each is a callable method
- **AND** the signatures match the contracts defined in `l2-analysis-primitives`

#### Scenario: All three result types expose capability detection methods
- **WHEN** `inspect.getattr_static(cls, "has_credible_segments")` and `inspect.getattr_static(cls, "has_decomposition")` are called for each result type
- **THEN** each is a callable method returning bool

### Requirement: RecommendationSummary field set is pinned (renamed from MonitoringRecommendation, extended with treatment and expected_value_of_one_more_round)

`RecommendationSummary` (in `pytyche.contracts`; renamed from the v1 `MonitoringRecommendation` — the old name described the calling context, not the content, and collided with the operational resource-monitoring surface in `pytyche.diagnostics.run_monitor`) SHALL be a frozen dataclass carrying the recommended decision for one treatment-vs-control contrast together with its decision-theoretic evidence. The field set extends the prior locked shape with one new field:

- `treatment: str` — **NEW.** The treatment variant this summary is for (the contrast's non-control side). Summaries are self-describing — no calling context needed to know what they recommend on.
- `decision: Decision` — SHIP / CONTINUE / STOP (unchanged)
- `expected_loss_baseline: float` — expected loss of choosing baseline (unchanged)
- `expected_loss_comparison: float` — expected loss of choosing comparison (unchanged)
- `probability_positive: float` — P(comparison > baseline) (unchanged)
- `probability_better: float` — P(comparison meaningfully better) (unchanged)
- `probability_harmful: float` — P(comparison meaningfully harmful) (unchanged)
- `thresholds: dict[str, float]` — decision thresholds used (unchanged)
- `expected_value_of_one_more_round: float` — **NEW.** Information-theoretic value of running one more round of data at the same per-round n, measured in expected-loss-reduction units. Positive values mean "another round is expected to reduce decision risk by this much per visitor"; near-zero means the experiment has effectively converged and additional data is unlikely to change the decision. The computation uses posterior precision plus the projected sample size; see [docs/concepts/decision-theoretic-inputs.md](../../../../docs/concepts/decision-theoretic-inputs.md) for the formula and the interpretation.

The prior shape was locked only via the contract-test suite (no standing-spec requirement existed), so this lands as an ADDED requirement pinning the full renamed-and-extended type. The implementer migrates `pytyche.contracts.MonitoringRecommendation` to `RecommendationSummary` with the extended shape; the v1 `compare.variants.monitoring_recommendation` producer is renamed to `recommendation_summary` (and its `MonitoringThresholds` config to `DecisionThresholds`) with no compatibility aliases — pre-1.0, no external consumers.

#### Scenario: RecommendationSummary carries the extended field set
- **GIVEN** a `RecommendationSummary` from `posterior.recommendation_summary(treatment, segment)`
- **WHEN** the fields are inspected
- **THEN** the seven legacy fields are present with their existing semantics
- **AND** `summary.treatment` equals the treatment name the summary was computed for
- **AND** `summary.expected_value_of_one_more_round` is a float (may be negative when the model is over-confident pre-data)

#### Scenario: expected_value_of_one_more_round is comparable to expected_loss
- **GIVEN** a `RecommendationSummary` from a fit with moderate sample size
- **WHEN** `summary.expected_value_of_one_more_round` is compared to `summary.expected_loss_comparison`
- **THEN** both are in the same units (loss/visitor)
- **AND** for a typical mid-experiment fit, `expected_value_of_one_more_round` is strictly less than `expected_loss_comparison` (the next round is expected to reduce the loss, not eliminate it entirely)

#### Scenario: expected_value_of_one_more_round near zero at convergence
- **GIVEN** a fit at large n where the credible interval is tight and the decision is unambiguous
- **WHEN** `summary.expected_value_of_one_more_round` is inspected
- **THEN** the value is close to zero (within an order of magnitude of the smallest meaningful effect threshold)

### Requirement: AnalysisResult field inventory pinned

`AnalysisResult` (in `pytyche.contracts`) SHALL be a frozen dataclass exposing the analysis surface that `posterior.analyze()` returns. This requirement pins the field set the tutorial and downstream consumers rely on.

- `comparisons: list[Comparison]` — per-treatment global contrasts vs the reference arm (baseline / Control). Length matches the active treatment count minus 1 (the reference is not a self-comparison).
- `segments: list[DiscoveredSegment]` — segments discovered by the embedded policy-tree fit. Each segment carries the field set pinned in `l2-result-types` `DiscoveredSegment field shape is pinned`.
- `recommendation: RecommendationSummary` — the global decision-theoretic summary (the extended shape with `expected_value_of_one_more_round`). At K ≥ 3 the global snapshot is computed for the treatment with the largest global posterior-mean contrast (the best challenger); per-treatment snapshots remain available via `posterior.recommendation_summary(treatment, segment)`.
- `cate_per_visitor: np.ndarray` — `(n,)` posterior-mean CATE per visitor; for K ≥ 3 this is `(n, K-1)` carrying per-arm contrasts vs the reference. Computed from `posterior.rpv_cate_samples`.
- `is_calibrated: bool` — `@property` delegating to `posterior.is_calibrated` (per the `Each result type SHALL also carry an is_calibrated: bool field added by this change` requirement above).

`Comparison` (also frozen, also in `pytyche.contracts`) SHALL carry:

- `treatment: str` — the treatment name being compared (matches a name in `posterior.observed.treatment_names`, the derived property pinned in the observed-data extraction requirement below).
- `probability_positive: float` — `P(lift > 0)` at the global level.
- `lift_estimate: float` — posterior mean of the CATE for this contrast.
- `lift_ci: tuple[float, float]` — 80% credible interval on the lift (10th/90th percentile of `rpv_cate_samples` for this contrast).
- `decomposition: Decomposition | None` — populated for hurdle posteriors (`posterior.has_decomposition() == True`), `None` otherwise.

`Decomposition` SHALL carry:

- `conversion_lift: ChannelLift` — the change in conversion probability attributable to the treatment.
- `severity_lift: ChannelLift` — the change in basket size given conversion attributable to the treatment.

`ChannelLift` SHALL carry:

- `point_estimate: float` — posterior mean of the channel-specific lift.
- `ci: tuple[float, float]` — 80% credible interval on the channel-specific lift.

These dataclasses are all frozen. The implementer migrates `pytyche.contracts` to expose these types if they don't already exist.

#### Scenario: AnalysisResult carries the documented fields
- **GIVEN** an `AnalysisResult` from `posterior.analyze()`
- **WHEN** the fields are inspected
- **THEN** `analysis.comparisons` is a `list[Comparison]` with one entry per non-reference active treatment
- **AND** `analysis.segments` is a `list[DiscoveredSegment]` (may be empty if no segment cleared the min_segment_share threshold)
- **AND** `analysis.recommendation` is a `RecommendationSummary` instance
- **AND** `analysis.cate_per_visitor` has shape `(n,)` for K=2 or `(n, K-1)` for K ≥ 3
- **AND** `analysis.is_calibrated` equals `posterior.is_calibrated`

#### Scenario: Comparison.decomposition is populated for hurdle posteriors and None otherwise
- **GIVEN** an `AnalysisResult` from a `HurdleBCFResult`
- **WHEN** each `comparison.decomposition` is inspected
- **THEN** each is a `Decomposition` instance carrying non-None `conversion_lift` and `severity_lift`
- **AND** for an `AnalysisResult` from a `BinaryBCFResult` or `ContinuousBCFResult`, `comparison.decomposition is None`

#### Scenario: lift_ci uses the 80% credible interval convention
- **GIVEN** a `Comparison` and the underlying contrast samples drawn from `posterior.rpv_cate_samples`
- **WHEN** `comparison.lift_ci` is compared to the empirical 10th/90th percentiles of those samples
- **THEN** the bounds match within `1e-6`
- **AND** the same convention holds for `ChannelLift.ci` against the channel-specific samples

### Requirement: Observed-data extraction at the fit boundary is deterministic and pinned

The fit entry points consume `ObservedExperimentData`; the BCF kernels consume arrays. A single internal adapter SHALL be the only path from one to the other, and every analysis method that needs arrays SHALL reach them through the same adapter (so fit-time and analysis-time encodings cannot drift). The extraction contract:

- **Row order.** Rows are the concatenated variants in variant-list order: `pd.concat([v.visitors for v in observed.variants], ignore_index=True)` — the existing `AlignedVisitorArray` convention. Every per-visitor output (CATE samples, policy-tree routing, analysis arrays) aligns to this order.
- **Treatment encoding.** `Z[i] = j` for rows contributed by `observed.variants[j]`. The first variant is the control/reference arm (`Z = 0`) per the existing `ObservedExperimentData` convention; variant names are labels only — no name parsing, no reordering. `K = len(observed.variants)`.
- **Outcome column.** Selected by `observed.metric` through an explicit registry: `"revenue_per_visitor"` → the `revenue` column; `"conversion_rate"` → the `converted` column. An unregistered metric SHALL raise `ValueError` naming the registered metrics. `pt.fit`'s dispatch rules (`l2-analysis-primitives`) operate on this extracted outcome array.
- **Feature matrix.** Feature columns are the visitors-DataFrame columns minus the `VISITOR_SCHEMA` columns and minus the reserved propensity columns (below). Encoding: categorical/object columns one-hot encoded via `pd.get_dummies(drop_first=True)`; numeric and bool columns cast to float; final column order sorted lexicographically (the deterministic recipe already used by `scripts/calibration_sweep_v2.py`). The same input columns SHALL always produce the same `(X, feature_names)`.
- **Propensity.** `propensity` (K = 2; semantics `P(Z = 1 | x)`) and `propensity_1` … `propensity_{K−1}` (K ≥ 3; `P(Z = k | x)`) are RESERVED per-visitor column names, documented in `pytyche.contracts` alongside `VISITOR_SCHEMA`. They are excluded from the feature matrix at every K. At K = 2 the adapter forwards the `propensity` column to the fits' `(n,)` propensity parameter when present, else the empirical arm-1 share `n_1 / n` (constant; reproduces the current `pi = 0.5` convention under a balanced design). The GPU estimators currently treat the propensity parameter as reserved/unused (`hurdle/model.py`, `continuous.py` document it as such); this contract pins the data-plumbing shape so adaptively-collected data can carry true propensities without a schema break once an estimator consumes them.
- **Derived name accessors.** `ObservedExperimentData` SHALL gain read-only properties `control_name: str` (= `variants[0].name`) and `treatment_names: tuple[str, ...]` (= names of `variants[1:]`, in order). Properties, not fields — the `ObservedExperimentData` field inventory and `CONTRACT_VERSION` are unchanged.

#### Scenario: Z follows variant-list order, not variant names
- **GIVEN** an `ObservedExperimentData` with variants named `["holdout", "aggressive_promo", "baseline_promo"]` in that list order
- **WHEN** the fit-boundary extraction runs
- **THEN** rows from `"holdout"` carry `Z = 0`, rows from `"aggressive_promo"` carry `Z = 1`, rows from `"baseline_promo"` carry `Z = 2`
- **AND** `observed.control_name == "holdout"` and `observed.treatment_names == ("aggressive_promo", "baseline_promo")`

#### Scenario: Feature columns exclude schema and reserved propensity columns
- **GIVEN** visitors DataFrames carrying the `VISITOR_SCHEMA` columns, two feature columns (`device`, `past_purchases`), and a `propensity` column
- **WHEN** the extraction runs
- **THEN** `feature_names` contains only encodings of `device` and `past_purchases` (one-hot `drop_first=True` for `device`, float cast for `past_purchases`), sorted lexicographically
- **AND** no `VISITOR_SCHEMA` column and no propensity column appears in `feature_names`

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
