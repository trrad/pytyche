# BCF Public API

## Purpose

Locks the public surface of pytyche's GPU BCF inference engine: which symbols are reachable at which canonical paths, the `GPUBCFConfig` and result-dataclass shapes, the deterministic outputs of pure-math primitives, the end-to-end numerical fingerprints of small seeded fits, and the module-level invariants (JIT cache, RPV identity, probability bounds, variance positivity).

Tests live under `tests/test_bcf/test_contract.py` and follow the four-layer discipline (Layer 0 surface / Layer 1 pure-math / Layer 2 fingerprints / Layer 3 invariants) established during gpu-bcf-decomposition. The four-layer suite IS the operational spec — every behavioral guarantee below has corresponding test enforcement. Snapshots live alongside the tests at `tests/test_bcf/baselines/`.

## Requirements

### Requirement: BCF public symbols are reachable at canonical paths

The BCF public surface SHALL be reachable both via top-level `pytyche.*` re-exports (per the public `__init__.py`) and via canonical submodule paths. The locked symbols, with their canonical homes:

- `fit_continuous_bcf` — `pytyche.bcf.continuous`
- `fit_binary_bcf` — `pytyche.bcf.binary`
- `fit_hurdle_bcf` — `pytyche.bcf.hurdle` (the canonical hurdle fit; accepts `pooling: Literal["joint", "independent"] = "joint"` per the "fit_hurdle_bcf accepts pooling kwarg" requirement below — folds the prior `fit_joint_hurdle_bcf` (joint shared-tree, now `pooling="joint"`) and the prior `fit_hurdle_bcf` (independent two-stage composer, now `pooling="independent"`) under one signature)
- `fit` — `pytyche.bcf.dispatch` (auto-selecting fit entry point)
- `compute_num_trees_tau` — `pytyche.bcf.config`
- `GPUBCFConfig`, `ContinuousBCFResult`, `BinaryBCFResult`, `HurdleBCFResult` — `pytyche.bcf.config` (the three result types drop the `GPU` qualifier — GPU is an implementation detail, not part of the contract; `HurdleBCFResult` is the renamed `JointGPUBCFResult` and carries both pooling modes)

Underscore-prefixed helpers consumed externally SHALL ALSO be reachable at canonical submodule paths:

- `_compute_basis`, `_preprocess_covariates` — `pytyche.bcf.preprocess`
- `_fused_scatter_add` — `pytyche.bcf.kernels`
- `_init_hurdle_forest`, `_hurdle_propose_grow`, `_hurdle_propose_prune`, `_propose_single_tree` — `pytyche.bcf.hurdle.proposals`
- `_hurdle_step_forest` — `pytyche.bcf.hurdle.step`
- `_solve_gamma_prior`, `_log_marginal_leaves`, `_hurdle_sufficient_stats*` — `pytyche.bcf.lml`

The `pytyche.v2.*` namespace SHALL NOT exist, and the `pytyche.bcf.hurdle.correction` module SHALL NOT exist.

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

#### Scenario: Old namespace and removed module are gone
- **WHEN** `import pytyche.v2` is attempted
- **THEN** `ModuleNotFoundError` is raised
- **AND** no module under `pytyche.v2.*` is importable
- **AND** `import pytyche.bcf.hurdle.correction` likewise raises `ModuleNotFoundError`

### Requirement: GPUBCFConfig dataclass shape is locked

`GPUBCFConfig` SHALL remain a frozen dataclass with the exact field inventory captured in `CONFIG_FIELDS_SNAPSHOT`: 25 fields with locked names, types, defaults, and ordering. Adding a field, removing a field, reordering fields, or changing a default is a breaking change and MUST be a separate spec change with explicit deprecation.

The L2 change flipped ONE default: `retain_channel_samples` moved from `False` to `True` (owner decision, 2026-06-11). Rationale: the conversion/severity decomposition is the headline output of the hurdle approach — `analyze()`'s `Comparison.decomposition` needs the per-draw channel arrays for its credible intervals, and a default fit that cannot answer "did the treatment move conversion or basket size?" is backwards. The prior `False` default served two consumers that no longer justify it: the semiparametric-correction research path (discontinued — all four variants failed to calibrate RPV, per `docs/concepts/bcf-calibration-at-scale.md`) and sweep-scale memory (the calibration sweep already sets the flag EXPLICITLY — `scripts/calibration_sweep_v2.py` — and the pre-L1 `target/sequential.py` loop opts out explicitly since it consumes only the composed RPV contrasts). Retention is post-sampling plumbing: the flip does not alter any sampled numerics; all fingerprint baselines (recorded with explicit `retain_channel_samples=True`) are unaffected.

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

Each result type SHALL carry an `observed: ObservedExperimentData` field, holding the input data the fit consumed per the `observed_copy` parameter semantics defined in the `l2-result-types` capability.

Each result type SHALL also carry an `is_calibrated: bool` field, default `False` on fit-time construction, AND a `calibration: Calibration | None` field (kw-only, `repr=False`, default `None`) holding the calibration artifact when one has been applied. The corrections are query-time remappings, so `apply_calibration` attaches the artifact rather than transforming sample arrays: the new instance returned by `posterior.apply_calibration(calibration)` SHALL carry `is_calibrated = True` and `calibration` set to the artifact, with every sample array the SAME object as the original's (bit-identical — fingerprints unaffected). Interval-producing summaries consult the attached artifact (the v0.2 correction scope is intervals only); probabilities and expected losses are computed from raw draws in v0.2. `AnalysisResult.is_calibrated` SHALL be a `@property` that delegates to the underlying posterior's field; `Experiment.analysis.is_calibrated` reads through that property.

All sample arrays follow the existing **visitor-major, chains-concatenated** convention: chains are flattened into the sample axis, `S_total = (num_mcmc / thin_factor) · num_chains`, and the leading axis is the visitor `n`. The `HurdleBCFResult` field inventory carries two coexisting field families: the binary-arm legacy fields and the multi-arm extension fields. The dispatch on K determines which family is populated:

- At K = 2, the legacy fields (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples` with shape `(n, S_total)` — `jax.Array`, populated only when `retain_channel_samples=True`; `rpv_cate_samples` with shape `(n, S_total)`) are populated bit-identically to the pre-multi-arm implementation. The multi-arm fields (`p_samples`, `sev_samples`) are `None`.
- At K ≥ 3, the multi-arm fields (`p_samples: (n, S_total, K)`, `sev_samples: (n, S_total, K)` — populated only when `retain_channel_samples=True`; `rpv_cate_samples: (n, S_total, K − 1)`) are populated. The legacy paired fields (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples`) are `None`.

`tau0_samples` and `sigma2_samples` are **shape-invariant in K**: `tau0_samples` is the scalar global severity precision `(S_total,)` at every K (the severity residual is scalar per visitor — there is no `(K − 1, K − 1)` residual covariance), and `sigma2_samples` SHALL remain the scalar `1.0 / tau0_samples` property at every K. The legacy binary-arm field inventories at K = 2 are preserved bit-for-bit.

#### Scenario: Each result dataclass field inventory matches snapshot (including observed, is_calibrated, and calibration fields)
- **WHEN** `dataclasses.fields(cls)` is collected for each of the three result classes
- **THEN** the resulting list matches the entry in `RESULT_FIELDS_SNAPSHOTS_V4` — the snapshot includes the `observed: ObservedExperimentData` field, the `is_calibrated: bool` field, AND the `calibration: Calibration | None` field on each result class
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

#### Scenario: K = 2 fit populates legacy fields, leaves multi-arm fields None
- **WHEN** `fit_hurdle_bcf(observed, pooling="joint")` runs on data whose `Z` contains only `{0, 1}` with `retain_channel_samples=True`
- **THEN** `result.p0_samples`, `result.p1_samples`, `result.sev0_samples`, `result.sev1_samples` are all populated `(n, S_total)` arrays
- **AND** `result.rpv_cate_samples` is shape `(n, S_total)`
- **AND** `result.tau0_samples` is shape `(S_total,)`
- **AND** `result.p_samples`, `result.sev_samples` are `None`

#### Scenario: K = 3 fit populates multi-arm fields, leaves legacy fields None
- **WHEN** `fit_hurdle_bcf(observed, pooling="joint")` runs on data whose `Z` contains `{0, 1, 2}` with `retain_channel_samples=True`
- **THEN** `result.p_samples` has shape `(n, S_total, 3)`, populated
- **AND** `result.sev_samples` has shape `(n, S_total, 3)`, populated
- **AND** `result.rpv_cate_samples` has shape `(n, S_total, 2)`, populated (K − 1 = 2 contrast columns)
- **AND** `result.tau0_samples` has shape `(S_total,)`, populated (scalar precision, unchanged in K)
- **AND** `result.p0_samples`, `result.p1_samples`, `result.sev0_samples`, `result.sev1_samples` are `None`

#### Scenario: K = 3 multivariate update is computed in pytyche, not dispatched to bartz
- **GIVEN** hurdle `Y_rev` and a `Z` of cardinality K = 3 passed to `_fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)` (the private core behind `fit_hurdle_bcf(pooling="joint")`)
- **WHEN** the multi-arm code path is traced
- **THEN** the multivariate **Stage 1b tau-forest leaf posterior** (the per-leaf `(K−1)×(K−1)` Cholesky solve + correlated multivariate-normal draw, two channels) is computed in pytyche's own kernels (`lml.py`, `hurdle/step.py`) using `jnp.linalg`
- **AND** the default GPU GFR warm-start (`gfr_backend="gpu"`, `num_gfr_sweeps=5`) runs the tau-forest sweep through the same `(K−1)`-vector-leaf path (`bcf/gfr.py`); the CPU GFR backend (`gfr_backend="cpu"`) raises `NotImplementedError` at K ≥ 3 (legacy/bench)
- **AND** **Stage 2** (the global severity precision `tau_0`) is the unchanged scalar Gamma draw in `hurdle/model.py` — there is no `(K−1)×(K−1)` precision matrix and no Wishart draw on this path
- **AND** the K ≥ 3 fit calls no bartz step primitive (`step_trees`, `step_error_cov_inv`, `step_z`) and constructs no bartz mixed/multivariate State — consistent with `bartz-interface-migration`'s operational requirement that the joint hurdle kernel uses bartz only as tree-array utilities
- **AND** no bartz precision-sampler (Wishart-Bartlett or otherwise) is reached

### Requirement: Pure-math primitives produce deterministic, locked outputs

The pure-math primitives that drive BCF behavior (`_solve_gamma_prior`, `compute_num_trees_tau`, `_log_marginal_leaves`, `_hurdle_sufficient_stats*`, `_compute_basis`) SHALL produce deterministic outputs that match snapshots captured at change-start. These primitives are pinned at the `1e-5` (gamma prior, log marginal, basis) or exact-equality (compute_num_trees_tau, integer return) tolerance — much tighter than the end-to-end fingerprints, since refactors touching these would localize regressions sharply.

`_compute_basis(Z)` SHALL dispatch on `K = int(Z.max()) + 1`. For K = 2, the function returns the existing `(n,)` adaptive coding `{-0.5, +0.5}` (bit-identical to the pre-multi-arm implementation). For K ≥ 3, the function returns a `(n, K − 1)` matrix using treatment-vs-control reference coding: column `j` is `+0.5` if `Z[v] == j + 1`, `-0.5` if `Z[v] == 0`, and `0` otherwise.

`_hurdle_sufficient_stats*` SHALL dispatch on K. For K = 2 the existing scalar per-leaf accumulators are preserved bit-identically. For K ≥ 3 the per-leaf statistics become vector (`sum_hr: (K − 1,)`) and matrix (`sum_h2: (K − 1, K − 1)`) accumulators over visitors in the leaf, computed from the `(n, K − 1)` basis matrix.

#### Scenario: Gamma prior moment-matching is deterministic
- **WHEN** `_solve_gamma_prior(num_trees_total=50, var_tau=0.5)` is called twice in the same process
- **THEN** both calls return identical `(a, b)` tuples (deterministic root finder)
- **AND** `(a, b)` matches `GAMMA_PRIOR_SNAPSHOT = (100.499..., 99.999...)` within `0.05` per element
- **AND** the invariant `b ≈ exp(digamma(a))` holds within `1e-4` (Linero's choice ensures `E[log(gamma)] = 0`)

#### Scenario: compute_num_trees_tau returns table values
- **WHEN** `compute_num_trees_tau(n)` is called at default parameters for `n ∈ {1_000, 10_000, 100_000, 1_000_000}`
- **THEN** the returned values exactly equal `{1_000: 50, 10_000: 50, 100_000: 50, 1_000_000: 60}` (per `NUM_TREES_TAU_SNAPSHOT`)
- **AND** the values are monotone non-decreasing in `n`

#### Scenario: log_marginal_leaves matches the closed-form Normal-Normal conjugate
- **GIVEN** the hand-constructed two-leaf scenario from `LOG_MARGINAL_LEAVES_SNAPSHOT` (leaf 0: sum_hr=4.0, sum_h2=2.0, sum_r2=8.0, count=2; leaf 1: sum_hr=-1.0, sum_h2=1.0, sum_r2=1.0, count=1; sigma2=1.0, tau_prior=1.0)
- **WHEN** `_log_marginal_leaves` is invoked on the inputs and the result is summed across leaves
- **THEN** the result matches `LOG_MARGINAL_LEAVES_SNAPSHOT = -5.236...` within `1e-5`
- **AND** the result matches the analytically-computed Normal-Normal conjugate value `-0.5*log(precision*tau) - sum_r2/(2*sigma2) + sum_hr^2/(2*sigma2^2*precision) - count/2 * log(2*pi*sigma2)` within `1e-5`

#### Scenario: hurdle sufficient stats are linear in basis (binary-arm, K = 2)
- **WHEN** `_hurdle_sufficient_stats*` is invoked on a hand-constructed K = 2 input where the basis vector is scaled by a factor `α`
- **THEN** the corresponding sufficient-statistic outputs scale by `α` (for first-order stats) or `α^2` (for quadratic stats)
- **AND** the relationship holds within `1e-5` for `α ∈ {0.5, 1.0, 2.0}`

#### Scenario: _compute_basis produces binary-arm adaptive coding at K = 2
- **WHEN** `_compute_basis(Z)` is called with `Z` a `(n,)` int array containing only values in `{0, 1}`
- **THEN** the returned array has shape `(n,)`
- **AND** values are exactly `+0.5` where `Z > 0.5` and `-0.5` otherwise
- **AND** dtype is `float32`

#### Scenario: _compute_basis produces treatment-vs-control reference contrast at K ≥ 3
- **GIVEN** `Z` a `(n,)` int array with values in `{0, 1, 2}` (K = 3)
- **WHEN** `_compute_basis(Z)` is called
- **THEN** the returned array has shape `(n, 2)` (K − 1 = 2 columns)
- **AND** column 0 is `+0.5` where `Z == 1`, `-0.5` where `Z == 0`, `0` where `Z == 2`
- **AND** column 1 is `+0.5` where `Z == 2`, `-0.5` where `Z == 0`, `0` where `Z == 1`
- **AND** dtype is `float32`

#### Scenario: _compute_basis K = 10 stress-shape
- **GIVEN** `Z` a `(n,)` int array with values in `{0, 1, ..., 9}` (K = 10)
- **WHEN** `_compute_basis(Z)` is called
- **THEN** the returned array has shape `(n, 9)` (K − 1 = 9 columns)
- **AND** for every visitor `v`, column `Z[v] - 1` is `+0.5` if `Z[v] > 0`, all other columns are `0` for visitors with `Z[v] > 0`
- **AND** for visitors with `Z[v] == 0`, every column is `-0.5`

#### Scenario: hurdle sufficient stats accumulate multivariate at K ≥ 3
- **GIVEN** a hand-constructed K = 3 input with a `(n, 2)` basis matrix and known residuals
- **WHEN** `_hurdle_sufficient_stats*` is invoked
- **THEN** the per-leaf first-order statistic is a `(num_leaves, 2)` array equal to `basis.T @ residual` accumulated per leaf
- **AND** the per-leaf second-order statistic is a `(num_leaves, 2, 2)` array equal to `basis.T @ basis` accumulated per leaf
- **AND** for K = 2 scalar inputs the scalar outputs are recovered exactly per the prior scenario (dispatch boundary preserves binary-arm)

### Requirement: End-to-end BCF fits match locked numerical fingerprints

Tiny seeded BCF fits SHALL produce aggregate statistics that match baseline values captured in `BASELINE_*` dicts within `1e-3` tolerance for first-five-element fingerprints and aggregate means/stds. The binary-arm baselines (`BASELINE_CONTINUOUS`, `BASELINE_BINARY`, `BASELINE_HURDLE`, `BASELINE_JOINT_SINGLE`, `BASELINE_JOINT_MULTI`) are preserved bit-for-bit by the K = 2 dispatch path. The K-arm baselines (`BASELINE_JOINT_K3`, `BASELINE_JOINT_K10`) cover the multi-arm code path. The L2 surface (`pt.fit`, observed stashing, analysis methods) SHALL NOT alter the fit numerical outputs.

These tests require GPU and are marked `@pytest.mark.gpu`; they run on the canonical dev GPU per the standing test-performance spec. The hurdle baselines are pinned on the private raw-array cores (`BASELINE_HURDLE` on `_fit_independent_hurdle_bcf`, `BASELINE_JOINT_SINGLE` on `_fit_joint_hurdle_bcf`); bridge tests pin the public `fit_hurdle_bcf(pooling=...)` bit-identical to its core, transferring the baseline guarantee to the public surface.

#### Scenario: Continuous BCF fingerprint matches baseline
- **WHEN** a tiny seeded `fit_continuous_bcf` invocation runs on the canonical dev GPU with the inputs captured in `BASELINE_CONTINUOUS`
- **THEN** the resulting `(tau_mean, tau_std, sigma2_mean)` aggregate statistics match `BASELINE_CONTINUOUS` within `1e-3`
- **AND** `mu_samples[:5]` matches `BASELINE_CONTINUOUS["mu_first5"]` within `1e-3`

#### Scenario: Binary BCF fingerprint matches baseline
- **WHEN** a tiny seeded `fit_binary_bcf` invocation runs with `BASELINE_BINARY`-pinned inputs
- **THEN** the `(tau_mean, tau_std)` aggregate statistics match `BASELINE_BINARY` within `1e-3`
- **AND** `mu_samples[:5]` matches `BASELINE_BINARY["mu_first5"]` within `1e-3`

#### Scenario: Composed hurdle BCF fingerprint matches baseline
- **WHEN** `fit_hurdle_bcf(pooling="independent")` runs with `BASELINE_HURDLE`-pinned inputs (per-channel BCF then composition via `_compose_rpv_cate_jax`)
- **THEN** the `(rpv_cate_mean, rpv_cate_std)` aggregate statistics match `BASELINE_HURDLE` within `1e-3`
- **AND** `rpv_cate[:5]` matches `BASELINE_HURDLE["rpv_cate_first5"]` within `1e-3`

#### Scenario: Joint-pooling hurdle BCF binary-arm fingerprint preserved
- **WHEN** `pt.fit_hurdle_bcf(observed)` runs with `BASELINE_JOINT_SINGLE`-pinned inputs at `num_chains=1` (i.e. pooling defaults to `"joint"`)
- **THEN** `(rpv_cate_mean, rpv_cate_std, tau0_mean)` and the channel-level `(p0_first5, p1_first5, sev0_first5, sev1_first5, rpv_cate_first5)` arrays match `BASELINE_JOINT_SINGLE` within `1e-3` (bit-identical to the prior `fit_joint_hurdle_bcf` implementation)
- **AND** the returned `HurdleBCFResult.pooling` is `"joint"`

#### Scenario: pt.fit produces identical output to explicit fit_hurdle_bcf at default pooling
- **GIVEN** an `ObservedExperimentData` that dispatches to `fit_hurdle_bcf` per the `l2-analysis-primitives` dispatch rules
- **WHEN** `pt.fit(observed)` and `pt.fit_hurdle_bcf(observed)` are both called with identical seeds and kwargs
- **THEN** the two returned posteriors carry identical numerical samples (within `1e-9` per array element)
- **AND** both carry `pooling="joint"` (the auto-dispatch default)
- **AND** both carry the same `observed` field per `observed_copy` semantics

#### Scenario: Joint hurdle BCF binary-arm multi-chain fingerprint preserved
- **WHEN** the joint-pooling hurdle fit runs with `BASELINE_JOINT_MULTI`-pinned inputs at `num_chains > 1`
- **THEN** the multi-chain aggregates match `BASELINE_JOINT_MULTI["rpv_cate_mean"]`, `["rpv_cate_std"]`, and `["rpv_cate_first5"]` within `1e-3`
- **AND** the multi-chain trace shape is `(num_chains, num_mcmc, ...)` per the snapshot
- **AND** the values are bit-identical to the pre-multi-arm implementation

#### Scenario: Joint hurdle BCF K = 3 fingerprint matches new baseline
- **WHEN** the joint-pooling hurdle fit runs with `BASELINE_JOINT_K3`-pinned inputs (small seeded K = 3 DGP, single chain)
- **THEN** the per-arm `(p_first5_per_arm, sev_first5_per_arm)` arrays match `BASELINE_JOINT_K3` within `1e-3`
- **AND** the K − 1 contrast samples `rpv_cate_first5_per_contrast` (from `rpv_cate_samples` of shape `(n, S_total, 2)`) match `BASELINE_JOINT_K3` within `1e-3`
- **AND** the scalar `tau0_samples` first-5 (`tau0_first5`, shape `(S_total,)`) matches `BASELINE_JOINT_K3["tau0_first5"]` within `1e-3`

#### Scenario: Joint hurdle BCF K = 10 fingerprint matches new baseline
- **WHEN** the joint-pooling hurdle fit runs with `BASELINE_JOINT_K10`-pinned inputs (smaller seeded K = 10 stress DGP, single chain)
- **THEN** the per-arm aggregates `(rpv_cate_mean_per_contrast, rpv_cate_std_per_contrast)` match `BASELINE_JOINT_K10` within `1e-3`
- **AND** the multi-arm shape `(n, S_total, 9)` for `rpv_cate_samples` holds (K − 1 = 9 contrast columns)

### Requirement: Module-level invariants hold across the orchestrator

The BCF orchestrator SHALL preserve module-level invariants that catch subtleties recovery-style tests would miss: JIT cache reuse on identical config, RPV decomposition arithmetic identity per draw, probability bounds in `[0, 1]`, strictly-positive variance traces. These invariants generalize from binary-arm to multi-arm — the identity must hold per-contrast at K ≥ 3, probabilities must lie in `[0, 1]` per arm, and the scalar precision trace `tau0_samples` must stay strictly positive at every K (it does not become a matrix).

These tests run on GPU (`@pytest.mark.gpu`) using module-scope fixtures so the joint fits are paid once and amortized across the invariant checks.

#### Scenario: Chunk-function cache hits on identical config
- **WHEN** the joint-pooling hurdle fit is called twice with the same `GPUBCFConfig` in the same process
- **THEN** the second call does NOT increase `pytyche.bcf.hurdle.orchestration._chunk_fn_cache` cache size
- **AND** JIT compilation is observed to be skipped on the second call (wall-clock confirms cache hit)

#### Scenario: RPV decomposition identity holds per draw (K = 2)
- **GIVEN** a K = 2 `HurdleBCFResult` from the binary-arm module-scope fixture
- **WHEN** `result.rpv_cate_samples[draw]` is compared against `result.p1_samples[draw] * result.sev1_samples[draw] - result.p0_samples[draw] * result.sev0_samples[draw]` for every draw
- **THEN** the per-draw arithmetic identity holds within `1e-5` element-wise

#### Scenario: RPV decomposition identity holds per draw per contrast (K ≥ 3)
- **GIVEN** a K = 3 `HurdleBCFResult` (fit with `retain_channel_samples=True`) from the multi-arm module-scope fixture
- **WHEN** for each contrast `j ∈ {0, 1}` and each draw, `result.rpv_cate_samples[:, draw, j]` is compared against `result.p_samples[:, draw, j + 1] * result.sev_samples[:, draw, j + 1] - result.p_samples[:, draw, 0] * result.sev_samples[:, draw, 0]` (visitor-major indexing: axis 0 = `n`, axis 1 = `S_total`, axis 2 = contrast/arm)
- **THEN** the per-draw arithmetic identity holds within `1e-5` element-wise per contrast

#### Scenario: Probability samples lie in the unit interval (per arm)
- **WHEN** `result.p_samples` is inspected from a real K ≥ 3 fit
- **THEN** every element is in `[0.0, 1.0]` across all arms (no negative or super-unit probabilities)
- **AND** for K = 2 fits the binary-arm `result.p0_samples` and `result.p1_samples` satisfy the same bound

#### Scenario: Variance / precision traces are strictly positive (every K)
- **WHEN** `result.sigma2_samples` and `result.tau0_samples` are inspected from a K = 2 fit
- **THEN** every element is strictly positive (`> 0`)
- **AND** `result.sigma2_samples == 1.0 / result.tau0_samples` element-wise within `1e-7`

#### Scenario: tau0_samples stays scalar and positive at K ≥ 3
- **WHEN** `result.tau0_samples` is inspected from a K = 3 fit
- **THEN** it has shape `(S_total,)` (scalar per draw — not a `(K − 1, K − 1)` matrix)
- **AND** every element is strictly positive (`> 0`)
- **AND** `result.sigma2_samples == 1.0 / result.tau0_samples` element-wise within `1e-7`

### Requirement: Multi-arm treatment encodings are validated at the fit entry points

Unsupported treatment encodings SHALL fail loudly at the entry point rather than propagate into kernel shape errors or silently fit a wrong model:

- `_compute_basis(Z)` SHALL raise `ValueError` when `Z` carries fewer than two treatment levels (`int(Z.max()) + 1 < 2`).
- `fit_hurdle_bcf` SHALL raise `ValueError` (at the public entry, before pooling dispatch) when the extracted `Z` does not contain every level `0..K-1` — a missing level would otherwise be fit as a phantom arm whose contrast estimates are prior-only. With variant-order extraction this fires exactly when some `observed.variants[j]` contributes zero rows.
- `fit_hurdle_bcf(pooling="joint")` SHALL raise `NotImplementedError` for `per_leaf_gamma=True` at K ≥ 3 — the NG per-leaf precision path is binary-arm-only; the K ≥ 3 path runs the NN (homoscedastic) body.
- `fit_binary_bcf` and `fit_continuous_bcf` SHALL raise `NotImplementedError` when `Z` carries K ≥ 3 treatment levels — multi-arm is available for the hurdle estimator only.
- (`fit_hurdle_bcf(pooling="independent")` at K ≥ 3 raises `NotImplementedError` per the pooling requirement below, before these guards are relevant.)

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

### Requirement: BCF kernels reach the bartz surface through public paths with explicit outcome_type, and the joint hurdle kernel uses bartz only as tree-array utilities

The pytyche BCF kernels consume bartz at two distinct levels, and this requirement pins what each level SHALL use:

1. **Scalar BCF kernels drive bartz as the inference engine.** `fit_continuous_bcf` and `fit_binary_bcf` construct forest State through `bartz.mcmcstep.init` with an explicit `outcome_type` argument and run bartz's per-step primitives (`step_trees`, `step_error_cov_inv`) on that State each iteration. They SHALL import those primitives through the public `bartz.mcmcstep` surface — NOT from `bartz.mcmcstep._step` (private submodule). Prediction reads use `bartz.grove.evaluate_forest` (already public).

2. **The joint hurdle kernel home-rolls its inference and uses bartz only as tree-array utilities.** `_fit_joint_hurdle_bcf` (the private core behind `fit_hurdle_bcf(pooling="joint")`) runs a custom two-forest backfitting MCMC: it implements its own grow/prune proposals, its own joint conversion+severity log-marginal acceptance, its own dual-leaf sampling, its own global-precision (`tau_0`) draw, and its own Albert–Chib latent-`z` draw. It does NOT call `step_trees`, `step_error_cov_inv`, or `step_z`, and does NOT read the State's outcome fields. From bartz it uses only: `init` (as a tree-array scaffolding factory — the returned State is consumed solely for `forest.{var_tree, split_tree, leaf_tree, leaf_indices, p_nonterminal}`), `make_p_nonterminal`, `grove.traverse_forest`, `grove.is_actual_leaf` / `grove.is_leaves_parent`, and `jaxext.truncated_normal_onesided`. All of these are already on bartz's public surface.

The independent two-stage hurdle composer (`_fit_independent_hurdle_bcf` in `hurdle/compose.py`, behind `fit_hurdle_bcf(pooling="independent")`) has no direct bartz coupling; it composes `fit_binary_bcf` + `fit_continuous_bcf`, so it inherits bartz-as-engine transitively through those scalar fits.

This is an operational requirement on the implementation contract between pytyche and bartz. Public-API behavior (function signatures, fingerprints within tolerance, sampling correctness, `GPUBCFConfig` field set, result dataclass shapes) is unchanged.

Outcome-type encoding per regime:

- Continuous BCF (`fit_continuous_bcf`): `outcome_type=OutcomeType.continuous`
- Binary BCF (`fit_binary_bcf`): `outcome_type=OutcomeType.continuous` — pytyche's binary BCF passes float32 latent `z` to bartz (continuous-on-latent-`z` semantics; the probit `z`-sampling lives in pytyche's own loop), and bartz's `OutcomeType.binary` both requires bool `y` and rejects `error_scale`, which the tau forest needs. So the bartz outcome here is continuous, not binary.
- Joint hurdle BCF (`_fit_joint_hurdle_bcf`): `_init_hurdle_forest` passes `outcome_type=OutcomeType.continuous` explicitly to document that this `init` call is a scalar-continuous tree-array scaffolding factory — NOT an encoding of the hurdle model's two channels. The conversion/severity channels live in pytyche's dual-leaf carry, not in the bartz State.

#### Scenario: BCF kernel modules import only the public bartz surface

- **WHEN** a grep across `src/pytyche/bcf/**/*.py` searches for `from bartz.mcmcstep._step import`
- **THEN** no matches are returned
- **AND** a grep for `from bartz.mcmcstep import` returns the public surface (`init`, `make_p_nonterminal`, `step_trees`, `step_error_cov_inv`, `OutcomeType`)
- **AND** a grep for `from bartz.grove import` returns names re-exported from `bartz.grove.__init__` (e.g. `evaluate_forest`, `traverse_forest`, `is_actual_leaf`, `is_leaves_parent`)

#### Scenario: continuous BCF passes outcome_type explicitly

- **WHEN** the continuous BCF code path is traced through `pytyche.bcf.continuous.fit_continuous_bcf`
- **THEN** every `bartz.mcmcstep.init(...)` call passes `outcome_type=OutcomeType.continuous` as a keyword argument

#### Scenario: binary BCF passes outcome_type explicitly

- **WHEN** the binary BCF code path is traced through `pytyche.bcf.binary.fit_binary_bcf`
- **THEN** every `bartz.mcmcstep.init(...)` call passes `outcome_type=OutcomeType.continuous` as a keyword argument (the continuous-on-latent-`z` workaround; bartz `OutcomeType.binary` would reject the tau-forest `error_scale`)

#### Scenario: Joint hurdle BCF uses bartz init as a tree-array scaffolding factory and home-rolls its inference

- **WHEN** the joint hurdle BCF code path is traced through `pytyche.bcf.hurdle.proposals._init_hurdle_forest` and `pytyche.bcf.hurdle.step._hurdle_step_forest`
- **THEN** the `bartz.mcmcstep.init(...)` call passes `outcome_type=OutcomeType.continuous` and the returned State is consumed only for its `forest.{var_tree, split_tree, leaf_tree, leaf_indices, p_nonterminal}` scaffolding
- **AND** the hurdle kernel does NOT call `step_trees`, `step_error_cov_inv`, or `step_z`, and does NOT read the State's outcome fields (`error_cov_inv`, `error_cov_df`, `error_cov_scale`, `binary_indices`, `outcome_type`)
- **AND** the joint grow/prune proposals, the joint conversion+severity log-marginal acceptance, the dual-leaf sampling, the residual backfit, the global-precision (`tau_0`) draw, and the Albert–Chib latent-`z` draw are all implemented in pytyche (`hurdle/proposals.py`, `hurdle/step.py`, `hurdle/model.py`, `lml.py`), not delegated to bartz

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

Internal mechanics: `pytyche.bcf.hurdle._fit_joint_hurdle_bcf` (the prior `fit_joint_hurdle_bcf` body) and `pytyche.bcf.hurdle._fit_independent_hurdle_bcf` (the prior `fit_hurdle_bcf` body in `compose.py`) become private helpers; the public `fit_hurdle_bcf` dispatches on the `pooling` kwarg. The `scripts/calibration_sweep_v2.py` call site is migrated to the public `fit_hurdle_bcf` (it already holds an `ObservedExperimentData`; default pooling="joint"). The `fit_joint_hurdle_bcf` name disappears everywhere. (The pre-L1 `target/sequential.py` research-script loop, briefly retained as a private-helper consumer, was deleted by `sequential-experiment-api` — superseded by the public `pt.sequential_experiment` surface; no private-helper consumer remains outside the BCF package.) The regression-fingerprint baselines (`BASELINE_HURDLE` for independent, `BASELINE_JOINT_SINGLE` for joint) are preserved bit-for-bit on the private raw-array helpers, and a wrapper-equivalence test pins that the public `fit_hurdle_bcf(observed)` produces numerically identical posterior arrays to the private helper invoked on `extract_fit_arrays(observed)`'s outputs with the same config — transferring the baseline guarantee to the public surface. The test suite parameterizes hurdle tests over the two pooling modes.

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
- `expected_value_of_one_more_round: float` — **NEW.** Information-theoretic value of running one more round of data at the same per-round n, measured in expected-loss-reduction units. Positive values mean "another round is expected to reduce decision risk by this much per visitor"; near-zero means the experiment has effectively converged and additional data is unlikely to change the decision. The computation uses posterior precision plus the projected sample size; see [docs/concepts/decision-theoretic-inputs.md](../../../docs/concepts/decision-theoretic-inputs.md) for the formula and the interpretation.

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
- `is_calibrated: bool` — `@property` delegating to `posterior.is_calibrated` (per the `Each result type SHALL also carry an is_calibrated: bool field` requirement above).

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

### Requirement: Fit entry points apply a supplied calibration post-fit

All fit entry points (`fit`, `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`) SHALL accept a keyword-only `calibration: Calibration | None = None` parameter. When `calibration` is `None` (the default), the fit returns the raw posterior (`is_calibrated == False`). When a `Calibration` artifact is supplied, the entry point SHALL return the equivalent of `<raw fit>.apply_calibration(calibration)` — the fit-time kwarg is an API door onto the SAME post-fit application path, not a second implementation (sampling numerics are identical either way; `apply_calibration` attaches the artifact without transforming sample arrays, per the result-dataclass requirement).

This replaced the prior `NotImplementedError` guard ("calibration is not yet supported at the fit boundary") — the post-fit method landed in `pytyche-l2-power-user-api`, and the kwarg delegates to it. All of `apply_calibration`'s existing semantics propagate unchanged through the kwarg: the `applies_to` regime-mismatch `ValueError`, the K ≥ 3 `NotImplementedError` (until the calibration-track lift), and rejection of non-artifact inputs.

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
