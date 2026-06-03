## MODIFIED Requirements

### Requirement: GPUBCFConfig dataclass shape is locked

`GPUBCFConfig` SHALL remain a frozen dataclass with the exact field inventory captured in `CONFIG_FIELDS_SNAPSHOT` at `tests/test_bcf/test_contract.py:113`: **27 fields** with locked names, types, defaults, and ordering. The 27th field is `retain_topology_history: bool` with default `False`, appended after `per_leaf_gamma` (the 26th field, added in change `gpu-hurdle-parallel-lml`). Adding a field, removing a field, reordering fields, or changing a default is a breaking change and MUST be a separate spec change with explicit deprecation.

NOTE: The standing `openspec/specs/bcf-public-api/spec.md` currently asserts "25 fields" — that text is stale (out of sync with the runtime since `gpu-hurdle-parallel-lml` added `per_leaf_gamma` without syncing the spec). The accurate current count is 26; after this change it is 27. The standing spec will be brought into sync via `/opsx:sync` when this change archives.

#### Scenario: Field inventory matches snapshot
- **WHEN** `dataclasses.fields(GPUBCFConfig)` is collected and each field is rendered as `(name, str(field.type), repr(field.default))`
- **THEN** the resulting list is identical to `CONFIG_FIELDS_SNAPSHOT`
- **AND** `GPUBCFConfig.__dataclass_params__.frozen` is `True`
- **AND** `len(CONFIG_FIELDS_SNAPSHOT) == 27`
- **AND** `CONFIG_FIELDS_SNAPSHOT` includes an entry for `per_leaf_gamma` at position 26 with type `bool` and default `False`
- **AND** `CONFIG_FIELDS_SNAPSHOT` includes an entry for `retain_topology_history` at position 27 with type `bool` and default `False`

#### Scenario: Default values reproduce
- **WHEN** `GPUBCFConfig()` is constructed with no arguments
- **THEN** every default-bearing field on the resulting instance equals the value captured in `CONFIG_FIELDS_SNAPSHOT` (e.g., `num_burnin=200`, `num_mcmc=200`, `num_trees_mu=200`, `num_trees_tau=50`, `alpha_mu=0.95`, `beta_mu=2.0`, `alpha_tau=0.75`, `beta_tau=3.0`, `random_seed=42`, `num_chains=1`, `gfr_backend="gpu"`, `freeze_gamma=False`, `retain_channel_samples=False`, `focal_severity=False`, `per_leaf_gamma=False`, `retain_topology_history=False`)

### Requirement: BCF result dataclasses preserve shape and derived properties

The three result dataclasses (`ContinuousGPUBCFResult`, `BinaryGPUBCFResult`, `JointGPUBCFResult`) SHALL remain frozen with the field inventories captured in `RESULT_FIELDS_SNAPSHOTS`. `JointGPUBCFResult` SHALL gain one new appended field, `topology_history: TopologyHistory | None` with default `None`; this field SHALL be populated when the producing fit was configured with `GPUBCFConfig.retain_topology_history=True` and SHALL be `None` otherwise. `JointGPUBCFResult.sigma2_samples` SHALL remain a `property` whose getter computes `1.0 / tau0_samples` (Normal-Gamma reparametrization).

#### Scenario: Each result dataclass field inventory matches snapshot
- **WHEN** `dataclasses.fields(cls)` is collected for each of the three result classes
- **THEN** the resulting list (rendered as `(name, str(field.type), default_repr)`) is identical to the entry in `RESULT_FIELDS_SNAPSHOTS`
- **AND** each class's `__dataclass_params__.frozen` is `True`
- **AND** `RESULT_FIELDS_SNAPSHOTS["JointGPUBCFResult"]` includes an entry for `topology_history` with type rendering compatible with `TopologyHistory | None` and default `None`

#### Scenario: sigma2_samples is a property computing 1/tau0_samples
- **WHEN** `inspect.getattr_static(JointGPUBCFResult, "sigma2_samples")` is accessed
- **THEN** the descriptor is a `property` instance with a non-None `fget`
- **AND** the source of the getter (per `inspect.getsource(fget)`) contains both the literals `"1"` and `"tau0_samples"` (structural guard against silent formula swap)
- **AND** in Layer 3 (on a real fit), `result.sigma2_samples == 1.0 / result.tau0_samples` element-wise

#### Scenario: topology_history is populated iff retain flag was set
- **GIVEN** two `JointGPUBCFResult` instances produced by `fit_joint_hurdle_bcf` on identical inputs except for `GPUBCFConfig.retain_topology_history` (one `True`, one `False`)
- **WHEN** their `topology_history` attributes are inspected
- **THEN** the `False` result's `topology_history is None`
- **AND** the `True` result's `topology_history` is a `TopologyHistory` instance with shape semantics matching the `bcf-topology-diagnostics` capability spec
