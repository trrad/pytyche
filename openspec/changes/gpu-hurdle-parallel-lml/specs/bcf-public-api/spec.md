## MODIFIED Requirements

### Requirement: GPUBCFConfig dataclass shape is locked

`GPUBCFConfig` SHALL remain a frozen dataclass with the exact field inventory captured at change-start in `CONFIG_FIELDS_SNAPSHOT`. With this change, the inventory grows from 25 to 26 fields with the addition of `per_leaf_gamma: bool = False`. Adding further fields, removing fields, reordering fields, or changing existing defaults remains a breaking change requiring a separate spec change with explicit deprecation.

The new `per_leaf_gamma` field controls whether the joint hurdle GPU sampler uses Normal-Gamma per-leaf precision multipliers (legacy behaviour, sequential per-tree dependency) or fixed unit precision (new default, fully parallelizable lml computation across trees). It SHALL default to `False`. Setting it to `True` opts into the legacy Normal-Gamma path, preserving the +2.2% coverage benefit at the cost of slower MCMC.

#### Scenario: Field inventory matches snapshot

- **WHEN** `dataclasses.fields(GPUBCFConfig)` is collected and each field is rendered as `(name, str(field.type), repr(field.default))`
- **THEN** the resulting list is identical to the updated `CONFIG_FIELDS_SNAPSHOT` (26 fields, including `("per_leaf_gamma", "bool", "False")`)
- **AND** `GPUBCFConfig.__dataclass_params__.frozen` is `True`

#### Scenario: Default values reproduce

- **WHEN** `GPUBCFConfig()` is constructed with no arguments
- **THEN** every default-bearing field on the resulting instance equals the value captured in `CONFIG_FIELDS_SNAPSHOT` (e.g., `num_burnin=200`, `num_mcmc=200`, `num_trees_mu=200`, `num_trees_tau=50`, `alpha_mu=0.95`, `beta_mu=2.0`, `alpha_tau=0.75`, `beta_tau=3.0`, `random_seed=42`, `num_chains=1`, `gfr_backend="gpu"`, `freeze_gamma=False`, `retain_channel_samples=False`, `focal_severity=False`, `per_leaf_gamma=False`)

#### Scenario: per_leaf_gamma default is False

- **WHEN** `GPUBCFConfig().per_leaf_gamma` is accessed
- **THEN** the value is `False`
- **AND** instantiating `GPUBCFConfig(per_leaf_gamma=True)` succeeds with `per_leaf_gamma=True` on the resulting instance
- **AND** the field type annotation resolves to `bool`

### Requirement: End-to-end BCF fits match locked numerical fingerprints

Tiny seeded BCF fits SHALL produce aggregate statistics that match baseline values captured at change-start in `BASELINE_*` dicts within `1e-3` tolerance for first-five-element fingerprints and aggregate means/stds.

This change updates the joint hurdle baselines (`BASELINE_JOINT_SINGLE`, `BASELINE_JOINT_MULTI`) to reflect the new default `per_leaf_gamma=False` path. The legacy `per_leaf_gamma=True` path retains the previous baseline values, captured under new constants `BASELINE_JOINT_SINGLE_NG`, `BASELINE_JOINT_MULTI_NG` for explicit verification.

The continuous, binary, and composed hurdle baselines (`BASELINE_CONTINUOUS`, `BASELINE_BINARY`, `BASELINE_HURDLE`) are unchanged — they don't use the joint hurdle code path.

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

#### Scenario: Joint hurdle BCF (single chain, default per_leaf_gamma=False) fingerprint matches new baseline

- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_SINGLE`-pinned inputs at `num_chains=1` and `per_leaf_gamma=False` (the default)
- **THEN** `(rpv_cate_mean, rpv_cate_std, tau0_mean)` and the channel-level `(p0_first5, p1_first5, sev0_first5, sev1_first5, rpv_cate_first5)` arrays match the post-change `BASELINE_JOINT_SINGLE` within `1e-3`

#### Scenario: Joint hurdle BCF (multi-chain, default per_leaf_gamma=False) fingerprint matches new baseline

- **WHEN** `fit_joint_hurdle_bcf` runs with `BASELINE_JOINT_MULTI`-pinned inputs at `num_chains=4` and `per_leaf_gamma=False` (the default)
- **THEN** the per-chain aggregate statistics and channel arrays match the post-change `BASELINE_JOINT_MULTI` within `1e-3`

#### Scenario: Joint hurdle BCF (legacy per_leaf_gamma=True path) fingerprint matches preserved baseline

- **WHEN** `fit_joint_hurdle_bcf` runs with the same inputs but explicit `per_leaf_gamma=True` at `num_chains=1`
- **THEN** the resulting fingerprints match the preserved pre-change baseline `BASELINE_JOINT_SINGLE_NG` within `1e-3`
- **AND** the same fixture at `num_chains=4` matches `BASELINE_JOINT_MULTI_NG` within `1e-3`
- **AND** `BASELINE_JOINT_SINGLE_NG` is documented in the test file as "captured before gpu-hurdle-parallel-lml; preserves the Normal-Gamma per-leaf precision behaviour as opt-in"
