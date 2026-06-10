# BCF Public API

## Purpose

Locks the public surface of pytyche's GPU BCF inference engine: which symbols are reachable at which canonical paths, the `GPUBCFConfig` and result-dataclass shapes, the deterministic outputs of pure-math primitives, the end-to-end numerical fingerprints of small seeded fits, and the module-level invariants (JIT cache, RPV identity, probability bounds, variance positivity).

Tests live under `tests/test_bcf/test_contract.py` and follow the four-layer discipline (Layer 0 surface / Layer 1 pure-math / Layer 2 fingerprints / Layer 3 invariants) established during gpu-bcf-decomposition. The four-layer suite IS the operational spec — every behavioral guarantee below has corresponding test enforcement. Snapshots live alongside the tests at `tests/test_bcf/baselines/`.

## Requirements

### Requirement: BCF public symbols are reachable at canonical paths

The BCF public surface SHALL be reachable both via top-level `pytyche.*` re-exports (per the public `__init__.py`) and via canonical submodule paths under `pytyche.bcf.*`. The multi-arm change **removed** `compute_channel_correction` from the locked set: the semiparametric per-segment correction it prototyped did not translate to a calibrated composed RPV GATE in pytyche's zero-inflated data regime (negative result documented in `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction`), and it has no live consumers. `correction.py`, the `__init__` re-export, and the contract-test entries are removed with it. The remaining set of locked public symbols, with their canonical homes:

- `fit_continuous_bcf` — `pytyche.bcf.continuous`
- `fit_binary_bcf` — `pytyche.bcf.binary`
- `fit_hurdle_bcf` — `pytyche.bcf.hurdle.compose`
- `fit_joint_hurdle_bcf` — `pytyche.bcf.hurdle.model`
- `compute_num_trees_tau` — `pytyche.bcf.config`
- `GPUBCFConfig`, `ContinuousGPUBCFResult`, `BinaryGPUBCFResult`, `JointGPUBCFResult` — `pytyche.bcf.config`

Underscore-prefixed helpers consumed externally (by tests and ad-hoc scripts) SHALL ALSO be reachable at canonical submodule paths:

- `_compute_basis`, `_preprocess_covariates` — `pytyche.bcf.preprocess`
- `_fused_scatter_add` — `pytyche.bcf.kernels`
- `_init_hurdle_forest`, `_hurdle_propose_grow`, `_hurdle_propose_prune`, `_propose_single_tree` — `pytyche.bcf.hurdle.proposals`
- `_hurdle_step_forest` — `pytyche.bcf.hurdle.step`
- `_solve_gamma_prior`, `_log_marginal_leaves`, `_hurdle_sufficient_stats*` — `pytyche.bcf.lml`

The `pytyche.v2.*` namespace SHALL NOT exist, and the `pytyche.bcf.hurdle.correction` module SHALL NOT exist.

#### Scenario: Top-level package imports succeed (compute_channel_correction removed)
- **WHEN** `from pytyche import fit_continuous_bcf, fit_binary_bcf, fit_hurdle_bcf, fit_joint_hurdle_bcf, compute_num_trees_tau, GPUBCFConfig, ContinuousGPUBCFResult, BinaryGPUBCFResult, JointGPUBCFResult` is executed in a fresh interpreter
- **THEN** all nine names resolve without ImportError
- **AND** each callable retains its `inspect.signature` shape (parameter names, kinds, defaults, annotations) per the snapshot captured at change-start in `SIGNATURE_SNAPSHOTS`
- **AND** `pytyche.__all__` contains every public name and does NOT contain `compute_channel_correction`
- **AND** `import pytyche.bcf.hurdle.correction` raises `ModuleNotFoundError`

#### Scenario: Canonical submodule paths resolve
- **WHEN** `from pytyche.bcf.preprocess import _compute_basis, _preprocess_covariates`, `from pytyche.bcf.hurdle.proposals import _init_hurdle_forest, _hurdle_propose_grow, _hurdle_propose_prune`, and `from pytyche.bcf.kernels import _fused_scatter_add` are executed
- **THEN** every name resolves
- **AND** each is the same object (by `is`-comparison) as the corresponding attribute on its canonical module

#### Scenario: Old namespace and removed module are gone
- **WHEN** `import pytyche.v2` is attempted
- **THEN** `ModuleNotFoundError` is raised
- **AND** no module under `pytyche.v2.*` is importable
- **AND** `import pytyche.bcf.hurdle.correction` likewise raises `ModuleNotFoundError`

### Requirement: GPUBCFConfig dataclass shape is locked

`GPUBCFConfig` SHALL remain a frozen dataclass with the exact field inventory captured at change-start in `CONFIG_FIELDS_SNAPSHOT`: 25 fields with locked names, types, defaults, and ordering. Adding a field, removing a field, reordering fields, or changing a default is a breaking change and MUST be a separate spec change with explicit deprecation.

#### Scenario: Field inventory matches snapshot
- **WHEN** `dataclasses.fields(GPUBCFConfig)` is collected and each field is rendered as `(name, str(field.type), repr(field.default))`
- **THEN** the resulting list is identical to `CONFIG_FIELDS_SNAPSHOT`
- **AND** `GPUBCFConfig.__dataclass_params__.frozen` is `True`

#### Scenario: Default values reproduce
- **WHEN** `GPUBCFConfig()` is constructed with no arguments
- **THEN** every default-bearing field on the resulting instance equals the value captured in `CONFIG_FIELDS_SNAPSHOT` (e.g., `num_burnin=200`, `num_mcmc=200`, `num_trees_mu=200`, `num_trees_tau=50`, `alpha_mu=0.95`, `beta_mu=2.0`, `alpha_tau=0.75`, `beta_tau=3.0`, `random_seed=42`, `num_chains=1`, `gfr_backend="gpu"`, `freeze_gamma=False`, `retain_channel_samples=False`, `focal_severity=False`)

### Requirement: BCF result dataclasses preserve shape and derived properties

The three result dataclasses (`ContinuousGPUBCFResult`, `BinaryGPUBCFResult`, `JointGPUBCFResult`) SHALL remain frozen. `JointGPUBCFResult.sigma2_samples` SHALL remain a `property`.

All sample arrays follow the existing **visitor-major, chains-concatenated** convention: chains are flattened into the sample axis, `S_total = (num_mcmc / thin_factor) · num_chains`, and the leading axis is the visitor `n`. The `JointGPUBCFResult` field inventory carries two coexisting field families: the binary-arm legacy fields and the multi-arm extension fields. The dispatch on K determines which family is populated:

- At K = 2, the legacy fields (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples` with shape `(n, S_total)` — `jax.Array`, populated only when `retain_channel_samples=True`; `rpv_cate_samples` with shape `(n, S_total)`) are populated bit-identically to the pre-multi-arm implementation. The multi-arm fields (`p_samples`, `sev_samples`) are `None`.
- At K ≥ 3, the multi-arm fields (`p_samples: (n, S_total, K)`, `sev_samples: (n, S_total, K)` — populated only when `retain_channel_samples=True`; `rpv_cate_samples: (n, S_total, K − 1)`) are populated. The legacy paired fields (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples`) are `None`.

`tau0_samples` and `sigma2_samples` are **shape-invariant in K**: `tau0_samples` is the scalar global severity precision `(S_total,)` at every K (the severity residual is scalar per visitor — there is no `(K − 1, K − 1)` residual covariance), and `sigma2_samples` SHALL remain the scalar `1.0 / tau0_samples` property at every K.

`ContinuousGPUBCFResult` and `BinaryGPUBCFResult` field inventories are unchanged from the original `RESULT_FIELDS_SNAPSHOTS`.

#### Scenario: ContinuousGPUBCFResult and BinaryGPUBCFResult field inventories match snapshot
- **WHEN** `dataclasses.fields(cls)` is collected for `ContinuousGPUBCFResult` and `BinaryGPUBCFResult`
- **THEN** the resulting list matches the original `RESULT_FIELDS_SNAPSHOTS` entry (rendered as `(name, str(field.type), default_repr)`)
- **AND** each class's `__dataclass_params__.frozen` is `True`

#### Scenario: JointGPUBCFResult field inventory matches updated snapshot
- **WHEN** `dataclasses.fields(JointGPUBCFResult)` is collected
- **THEN** the resulting list matches `RESULT_FIELDS_SNAPSHOTS_V2["JointGPUBCFResult"]` — the updated snapshot includes the legacy fields AND the new per-arm fields (`p_samples`, `sev_samples`)
- **AND** `JointGPUBCFResult.__dataclass_params__.frozen` is `True`

#### Scenario: sigma2_samples is a property computing the scalar inverse at every K
- **WHEN** `inspect.getattr_static(JointGPUBCFResult, "sigma2_samples")` is accessed
- **THEN** the descriptor is a `property` instance with a non-None `fget`
- **AND** in Layer 3 on a K = 2 fit, `result.sigma2_samples == 1.0 / result.tau0_samples` element-wise (scalar identity)
- **AND** in Layer 3 on a K = 3 fit, `result.tau0_samples` has shape `(S_total,)` and `result.sigma2_samples == 1.0 / result.tau0_samples` element-wise (the property is unchanged — `tau0_samples` stays scalar at K ≥ 3)

#### Scenario: K = 2 fit populates legacy fields, leaves multi-arm fields None
- **WHEN** `fit_joint_hurdle_bcf` is called with `Z` containing only `{0, 1}` and `retain_channel_samples=True`
- **THEN** `result.p0_samples`, `result.p1_samples`, `result.sev0_samples`, `result.sev1_samples` are all populated `(n, S_total)` arrays
- **AND** `result.rpv_cate_samples` is shape `(n, S_total)`
- **AND** `result.tau0_samples` is shape `(S_total,)`
- **AND** `result.p_samples`, `result.sev_samples` are `None`

#### Scenario: K = 3 fit populates multi-arm fields, leaves legacy fields None
- **WHEN** `fit_joint_hurdle_bcf` is called with `Z` containing `{0, 1, 2}` and `retain_channel_samples=True`
- **THEN** `result.p_samples` has shape `(n, S_total, 3)`, populated
- **AND** `result.sev_samples` has shape `(n, S_total, 3)`, populated
- **AND** `result.rpv_cate_samples` has shape `(n, S_total, 2)`, populated (K − 1 = 2 contrast columns)
- **AND** `result.tau0_samples` has shape `(S_total,)`, populated (scalar precision, unchanged in K)
- **AND** `result.p0_samples`, `result.p1_samples`, `result.sev0_samples`, `result.sev1_samples` are `None`

#### Scenario: K = 3 multivariate update is computed in pytyche, not dispatched to bartz
- **GIVEN** hurdle `Y_rev` and a `Z` of cardinality K = 3 passed to `fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)`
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

Tiny seeded BCF fits SHALL produce aggregate statistics that match baseline values captured at change-start in `BASELINE_*` dicts within `1e-3` tolerance for first-five-element fingerprints and aggregate means/stds. The binary-arm baselines (`BASELINE_CONTINUOUS`, `BASELINE_BINARY`, `BASELINE_HURDLE`, `BASELINE_JOINT_SINGLE`, `BASELINE_JOINT_MULTI`) are preserved bit-for-bit by the K = 2 dispatch path. The K-arm baselines (`BASELINE_JOINT_K3`, `BASELINE_JOINT_K10`) cover the multi-arm code path.

These tests require GPU and are marked `@pytest.mark.gpu`; they run on the canonical dev GPU per the standing test-performance spec.

#### Scenario: Continuous BCF fingerprint matches baseline
- **WHEN** a tiny seeded `fit_continuous_bcf` invocation runs on the canonical dev GPU with the inputs captured in `BASELINE_CONTINUOUS`
- **THEN** the resulting `(tau_mean, tau_std, sigma2_mean)` aggregate statistics match `BASELINE_CONTINUOUS` within `1e-3`
- **AND** `mu_samples[:5]` matches `BASELINE_CONTINUOUS["mu_first5"]` within `1e-3`

#### Scenario: Binary BCF fingerprint matches baseline
- **WHEN** a tiny seeded `fit_binary_bcf` invocation runs with `BASELINE_BINARY`-pinned inputs
- **THEN** the `(tau_mean, tau_std)` aggregate statistics match `BASELINE_BINARY` within `1e-3`
- **AND** `mu_samples[:5]` matches `BASELINE_BINARY["mu_first5"]` within `1e-3`

#### Scenario: Composed hurdle BCF fingerprint matches baseline
- **WHEN** `fit_hurdle_bcf` runs with `BASELINE_HURDLE`-pinned inputs (per-channel BCF then composition via `_compose_rpv_cate_jax`)
- **THEN** the `(rpv_cate_mean, rpv_cate_std)` aggregate statistics match `BASELINE_HURDLE` within `1e-3`
- **AND** `rpv_cate[:5]` matches `BASELINE_HURDLE["rpv_cate_first5"]` within `1e-3`

#### Scenario: Joint hurdle BCF binary-arm single-chain fingerprint preserved
- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_SINGLE`-pinned inputs at `num_chains=1`
- **THEN** `(rpv_cate_mean, rpv_cate_std, tau0_mean)` and the channel-level `(p0_first5, p1_first5, sev0_first5, sev1_first5, rpv_cate_first5)` arrays match `BASELINE_JOINT_SINGLE` within `1e-3`
- **AND** the values are bit-identical to the pre-multi-arm implementation (the K = 2 dispatch routes to the unchanged code path)

#### Scenario: Joint hurdle BCF binary-arm multi-chain fingerprint preserved
- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_MULTI`-pinned inputs at `num_chains > 1`
- **THEN** the multi-chain aggregates match `BASELINE_JOINT_MULTI["rpv_cate_mean"]`, `["rpv_cate_std"]`, and `["rpv_cate_first5"]` within `1e-3`
- **AND** the multi-chain trace shape is `(num_chains, num_mcmc, ...)` per the snapshot
- **AND** the values are bit-identical to the pre-multi-arm implementation

#### Scenario: Joint hurdle BCF K = 3 fingerprint matches new baseline
- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_K3`-pinned inputs (small seeded K = 3 DGP, single chain)
- **THEN** the per-arm `(p_first5_per_arm, sev_first5_per_arm)` arrays match `BASELINE_JOINT_K3` within `1e-3`
- **AND** the K − 1 contrast samples `rpv_cate_first5_per_contrast` (from `rpv_cate_samples` of shape `(n, S_total, 2)`) match `BASELINE_JOINT_K3` within `1e-3`
- **AND** the scalar `tau0_samples` first-5 (`tau0_first5`, shape `(S_total,)`) matches `BASELINE_JOINT_K3["tau0_first5"]` within `1e-3`

#### Scenario: Joint hurdle BCF K = 10 fingerprint matches new baseline
- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_K10`-pinned inputs (smaller seeded K = 10 stress DGP, single chain)
- **THEN** the per-arm aggregates `(rpv_cate_mean_per_contrast, rpv_cate_std_per_contrast)` match `BASELINE_JOINT_K10` within `1e-3`
- **AND** the multi-arm shape `(n, S_total, 9)` for `rpv_cate_samples` holds (K − 1 = 9 contrast columns)

### Requirement: Module-level invariants hold across the orchestrator

The BCF orchestrator SHALL preserve module-level invariants that catch subtleties recovery-style tests would miss: JIT cache reuse on identical config, RPV decomposition arithmetic identity per draw, probability bounds in `[0, 1]`, strictly-positive variance traces. These invariants generalize from binary-arm to multi-arm — the identity must hold per-contrast at K ≥ 3, probabilities must lie in `[0, 1]` per arm, and the scalar precision trace `tau0_samples` must stay strictly positive at every K (it does not become a matrix).

These tests run on GPU (`@pytest.mark.gpu`) using module-scope fixtures so the joint fits are paid once and amortized across the invariant checks.

#### Scenario: Chunk-function cache hits on identical config
- **WHEN** `fit_joint_hurdle_bcf` is called twice with the same `GPUBCFConfig` in the same process
- **THEN** the second call does NOT increase `pytyche.bcf.hurdle.orchestration._chunk_fn_cache` cache size
- **AND** JIT compilation is observed to be skipped on the second call (wall-clock confirms cache hit)

#### Scenario: RPV decomposition identity holds per draw (K = 2)
- **GIVEN** a K = 2 `JointGPUBCFResult` from the binary-arm module-scope fixture
- **WHEN** `result.rpv_cate_samples[draw]` is compared against `result.p1_samples[draw] * result.sev1_samples[draw] - result.p0_samples[draw] * result.sev0_samples[draw]` for every draw
- **THEN** the per-draw arithmetic identity holds within `1e-5` element-wise

#### Scenario: RPV decomposition identity holds per draw per contrast (K ≥ 3)
- **GIVEN** a K = 3 `JointGPUBCFResult` (fit with `retain_channel_samples=True`) from the multi-arm module-scope fixture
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
- `fit_joint_hurdle_bcf` SHALL raise `ValueError` when `Z` does not contain every level `0..K-1` (K inferred as `int(Z.max()) + 1`) — a missing level would otherwise be fit as a phantom arm whose contrast estimates are prior-only.
- `fit_joint_hurdle_bcf` SHALL raise `NotImplementedError` for `per_leaf_gamma=True` at K ≥ 3 — the NG per-leaf precision path is binary-arm-only; the K ≥ 3 path runs the NN (homoscedastic) body. Without the guard, a K ≥ 3 NG request silently runs an incoherent hybrid (NG mu forest, NN tau forest).
- `fit_binary_bcf` and `fit_continuous_bcf` SHALL raise `NotImplementedError` when `Z` carries K ≥ 3 treatment levels — multi-arm is available for the joint hurdle estimator only.

#### Scenario: Missing treatment level raises at the joint hurdle entry point
- **GIVEN** `Z` with values in `{0, 2}` only (level 1 absent; K inferred = 3)
- **WHEN** `fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)` is called
- **THEN** `ValueError` is raised naming the observed levels and the expected `0..K-1` range
- **AND** the guard fires before any GFR or MCMC work begins

#### Scenario: per_leaf_gamma is rejected at K >= 3
- **GIVEN** `Z` of cardinality K = 3 and a `GPUBCFConfig` with `per_leaf_gamma=True`
- **WHEN** `fit_joint_hurdle_bcf` is called
- **THEN** `NotImplementedError` is raised before any sampling

#### Scenario: Constant Z raises in _compute_basis
- **WHEN** `_compute_basis(Z)` is called with `Z` containing only zeros
- **THEN** `ValueError` is raised (at least two treatment levels required)

#### Scenario: Binary and continuous fits reject multi-arm Z
- **WHEN** `fit_binary_bcf` or `fit_continuous_bcf` is called with `Z` containing values `{0, 1, 2}`
- **THEN** `NotImplementedError` is raised referencing the joint hurdle estimator as the only multi-arm surface

### Requirement: BCF kernels reach the bartz surface through public paths with explicit outcome_type, and the joint hurdle kernel uses bartz only as tree-array utilities

The pytyche BCF kernels consume bartz at two distinct levels, and this requirement pins what each level SHALL use:

1. **Scalar BCF kernels drive bartz as the inference engine.** `fit_continuous_bcf` and `fit_binary_bcf` construct forest State through `bartz.mcmcstep.init` with an explicit `outcome_type` argument and run bartz's per-step primitives (`step_trees`, `step_error_cov_inv`) on that State each iteration. They SHALL import those primitives through the public `bartz.mcmcstep` surface — NOT from `bartz.mcmcstep._step` (private submodule). Prediction reads use `bartz.grove.evaluate_forest` (already public).

2. **The joint hurdle kernel home-rolls its inference and uses bartz only as tree-array utilities.** `fit_joint_hurdle_bcf` runs a custom two-forest backfitting MCMC: it implements its own grow/prune proposals, its own joint conversion+severity log-marginal acceptance, its own dual-leaf sampling, its own global-precision (`tau_0`) draw, and its own Albert–Chib latent-`z` draw. It does NOT call `step_trees`, `step_error_cov_inv`, or `step_z`, and does NOT read the State's outcome fields. From bartz it uses only: `init` (as a tree-array scaffolding factory — the returned State is consumed solely for `forest.{var_tree, split_tree, leaf_tree, leaf_indices, p_nonterminal}`), `make_p_nonterminal`, `grove.traverse_forest`, `grove.is_actual_leaf` / `grove.is_leaves_parent`, and `jaxext.truncated_normal_onesided`. All of these are already on bartz's public surface.

The independent two-stage hurdle composer (`fit_hurdle_bcf` in `hurdle/compose.py`) has no direct bartz coupling; it composes `fit_binary_bcf` + `fit_continuous_bcf`, so it inherits bartz-as-engine transitively through those scalar fits.

This is an operational requirement on the implementation contract between pytyche and bartz. Public-API behavior (function signatures, fingerprints within tolerance, sampling correctness, `GPUBCFConfig` field set, result dataclass shapes) is unchanged.

Outcome-type encoding per regime:

- Continuous BCF (`fit_continuous_bcf`): `outcome_type=OutcomeType.continuous`
- Binary BCF (`fit_binary_bcf`): `outcome_type=OutcomeType.continuous` — pytyche's binary BCF passes float32 latent `z` to bartz (continuous-on-latent-`z` semantics; the probit `z`-sampling lives in pytyche's own loop), and bartz's `OutcomeType.binary` both requires bool `y` and rejects `error_scale`, which the tau forest needs. So the bartz outcome here is continuous, not binary.
- Joint hurdle BCF (`fit_joint_hurdle_bcf`): `_init_hurdle_forest` passes `outcome_type=OutcomeType.continuous` explicitly to document that this `init` call is a scalar-continuous tree-array scaffolding factory — NOT an encoding of the hurdle model's two channels. The conversion/severity channels live in pytyche's dual-leaf carry, not in the bartz State.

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
