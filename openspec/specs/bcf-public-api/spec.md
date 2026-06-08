# BCF Public API

## Purpose

Locks the public surface of pytyche's GPU BCF inference engine: which symbols are reachable at which canonical paths, the `GPUBCFConfig` and result-dataclass shapes, the deterministic outputs of pure-math primitives, the end-to-end numerical fingerprints of small seeded fits, and the module-level invariants (JIT cache, RPV identity, probability bounds, variance positivity).

Tests live under `tests/test_bcf/test_contract.py` and follow the four-layer discipline (Layer 0 surface / Layer 1 pure-math / Layer 2 fingerprints / Layer 3 invariants) established during gpu-bcf-decomposition. The four-layer suite IS the operational spec — every behavioral guarantee below has corresponding test enforcement. Snapshots live alongside the tests at `tests/test_bcf/baselines/`.

## Requirements

### Requirement: BCF public symbols are reachable at canonical paths

After this change, the BCF public surface SHALL be reachable both via top-level `pytyche.*` re-exports (per the public `__init__.py`) and via canonical submodule paths under `pytyche.bcf.*`. The set of locked public symbols, with their canonical homes:

- `fit_continuous_bcf` — `pytyche.bcf.continuous`
- `fit_binary_bcf` — `pytyche.bcf.binary`
- `fit_hurdle_bcf` — `pytyche.bcf.hurdle.compose`
- `fit_joint_hurdle_bcf` — `pytyche.bcf.hurdle.model`
- `compute_channel_correction` — `pytyche.bcf.hurdle.correction`
- `compute_num_trees_tau` — `pytyche.bcf.config`
- `GPUBCFConfig`, `ContinuousGPUBCFResult`, `BinaryGPUBCFResult`, `JointGPUBCFResult` — `pytyche.bcf.config`

Underscore-prefixed helpers consumed externally (by tests and ad-hoc scripts) SHALL ALSO be reachable at canonical submodule paths:

- `_compute_basis`, `_preprocess_covariates` — `pytyche.bcf.preprocess`
- `_fused_scatter_add` — `pytyche.bcf.kernels`
- `_init_hurdle_forest`, `_hurdle_propose_grow`, `_hurdle_propose_prune`, `_propose_single_tree` — `pytyche.bcf.hurdle.proposals`
- `_hurdle_step_forest` — `pytyche.bcf.hurdle.step`
- `_solve_gamma_prior`, `_log_marginal_leaves`, `_hurdle_sufficient_stats*` — `pytyche.bcf.lml`

The `pytyche.v2.*` namespace SHALL NOT exist after this change.

#### Scenario: Top-level package imports succeed
- **WHEN** `from pytyche import fit_continuous_bcf, fit_binary_bcf, fit_hurdle_bcf, fit_joint_hurdle_bcf, compute_channel_correction, compute_num_trees_tau, GPUBCFConfig, ContinuousGPUBCFResult, BinaryGPUBCFResult, JointGPUBCFResult` is executed in a fresh interpreter
- **THEN** all ten names resolve without ImportError
- **AND** each callable retains its `inspect.signature` shape (parameter names, kinds, defaults, annotations) per the snapshot captured at change-start in `SIGNATURE_SNAPSHOTS`
- **AND** `pytyche.__all__` contains every public name (anchored on top-level `pytyche` since the orchestrator-as-facade pattern is gone post-rename)

#### Scenario: Canonical submodule paths resolve
- **WHEN** `from pytyche.bcf.preprocess import _compute_basis, _preprocess_covariates`, `from pytyche.bcf.hurdle.proposals import _init_hurdle_forest, _hurdle_propose_grow, _hurdle_propose_prune`, and `from pytyche.bcf.kernels import _fused_scatter_add` are executed
- **THEN** every name resolves
- **AND** each is the same object (by `is`-comparison) as the corresponding attribute on its canonical module

#### Scenario: Old namespace is gone
- **WHEN** `import pytyche.v2` is attempted
- **THEN** `ModuleNotFoundError` is raised
- **AND** no module under `pytyche.v2.*` is importable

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

The three result dataclasses (`ContinuousGPUBCFResult`, `BinaryGPUBCFResult`, `JointGPUBCFResult`) SHALL remain frozen with the field inventories captured in `RESULT_FIELDS_SNAPSHOTS`. `JointGPUBCFResult.sigma2_samples` SHALL remain a `property` whose getter computes `1.0 / tau0_samples` (Normal-Gamma reparametrization).

#### Scenario: Each result dataclass field inventory matches snapshot
- **WHEN** `dataclasses.fields(cls)` is collected for each of the three result classes
- **THEN** the resulting list (rendered as `(name, str(field.type), default_repr)`) is identical to the entry in `RESULT_FIELDS_SNAPSHOTS`
- **AND** each class's `__dataclass_params__.frozen` is `True`

#### Scenario: sigma2_samples is a property computing 1/tau0_samples
- **WHEN** `inspect.getattr_static(JointGPUBCFResult, "sigma2_samples")` is accessed
- **THEN** the descriptor is a `property` instance with a non-None `fget`
- **AND** the source of the getter (per `inspect.getsource(fget)`) contains both the literals `"1"` and `"tau0_samples"` (structural guard against silent formula swap)
- **AND** in Layer 3 (on a real fit), `result.sigma2_samples == 1.0 / result.tau0_samples` element-wise

### Requirement: Pure-math primitives produce deterministic, locked outputs

The pure-math primitives that drive BCF behavior (`_solve_gamma_prior`, `compute_num_trees_tau`, `_log_marginal_leaves`, `_hurdle_sufficient_stats*`) SHALL produce deterministic outputs that match snapshots captured at change-start. These primitives are pinned at the `1e-5` (gamma prior, log marginal) or exact-equality (compute_num_trees_tau, integer return) tolerance — much tighter than the end-to-end fingerprints, since refactors touching these would localize regressions sharply.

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

#### Scenario: hurdle sufficient stats are linear in basis
- **WHEN** `_hurdle_sufficient_stats*` is invoked on a hand-constructed input where the basis vector is scaled by a factor `α`
- **THEN** the corresponding sufficient-statistic outputs scale by `α` (for first-order stats) or `α^2` (for quadratic stats)
- **AND** the relationship holds within `1e-5` for `α ∈ {0.5, 1.0, 2.0}`

### Requirement: End-to-end BCF fits match locked numerical fingerprints

Tiny seeded BCF fits SHALL produce aggregate statistics that match baseline values captured at change-start in `BASELINE_*` dicts within `1e-3` tolerance for first-five-element fingerprints and aggregate means/stds. This is the killer-case behavioral lock — any structural refactor that changes the math will fail Layer 2.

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

#### Scenario: Joint hurdle BCF (single chain) fingerprint matches baseline
- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_SINGLE`-pinned inputs at `num_chains=1`
- **THEN** `(rpv_cate_mean, rpv_cate_std, tau0_mean)` and the channel-level `(p0_first5, p1_first5, sev0_first5, sev1_first5, rpv_cate_first5)` arrays match `BASELINE_JOINT_SINGLE` within `1e-3`

#### Scenario: Joint hurdle BCF (multi-chain) fingerprint matches baseline
- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_MULTI`-pinned inputs at `num_chains > 1`
- **THEN** the multi-chain aggregates match `BASELINE_JOINT_MULTI["rpv_cate_mean"]`, `["rpv_cate_std"]`, and `["rpv_cate_first5"]` within `1e-3`
- **AND** the multi-chain trace shape is `(num_chains, num_mcmc, ...)` per the snapshot

### Requirement: Module-level invariants hold across the orchestrator

The BCF orchestrator SHALL preserve four module-level invariants that catch subtleties recovery-style tests would miss: JIT cache reuse on identical config, RPV decomposition arithmetic identity per draw, probability bounds in `[0, 1]`, and strictly-positive variance traces.

These tests run on GPU (`@pytest.mark.gpu`) using a module-scope `_joint_hurdle_with_channels` fixture so the joint fit is paid once and amortized across the four invariant checks.

#### Scenario: Chunk-function cache hits on identical config
- **WHEN** `fit_joint_hurdle_bcf` is called twice with the same `GPUBCFConfig` in the same process
- **THEN** the second call does NOT increase `pytyche.bcf.hurdle.orchestration._chunk_fn_cache` cache size
- **AND** JIT compilation is observed to be skipped on the second call (wall-clock confirms cache hit, with the second call substantially faster than the first)

#### Scenario: RPV decomposition identity holds per draw
- **GIVEN** a multi-draw `JointGPUBCFResult` from the module-scope fixture
- **WHEN** `result.rpv_cate_samples[draw]` is compared against `result.p1_samples[draw] * result.sev1_samples[draw] - result.p0_samples[draw] * result.sev0_samples[draw]` for every draw
- **THEN** the per-draw arithmetic identity holds within `1e-5` element-wise (tighter than Layer 2 because this is exact algebra in the composition path)

#### Scenario: Probability samples lie in the unit interval
- **WHEN** `result.p0_samples` and `result.p1_samples` are inspected from a real fit
- **THEN** every element is in `[0.0, 1.0]` (no negative or super-unit probabilities leaking through the inverse-logit path)

#### Scenario: Variance traces are strictly positive
- **WHEN** `result.sigma2_samples` (which equals `1.0 / result.tau0_samples`) and `result.tau0_samples` are inspected from a real fit
- **THEN** every element is strictly positive (`> 0`)
- **AND** the equality `result.sigma2_samples == 1.0 / result.tau0_samples` holds element-wise within `1e-7` (per the property definition)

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
