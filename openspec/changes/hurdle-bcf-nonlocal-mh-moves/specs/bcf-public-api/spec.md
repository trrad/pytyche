## MODIFIED Requirements

### Requirement: GPUBCFConfig dataclass shape is locked

`GPUBCFConfig` SHALL remain a frozen dataclass with the exact field inventory captured at change-start in `CONFIG_FIELDS_SNAPSHOT`: **29 fields** with locked names, types, defaults, and ordering. Adding a field, removing a field, reordering fields, or changing a default is a breaking change and MUST be a separate spec change with explicit deprecation.

The 28th field (index 27) is `rotate_prob: float = 0.0` — the Pratola §4 tree-rotation proposal probability per tree per MCMC iteration. The 29th field (index 28) is `perturb_cv_prob: float = 0.0` — the Pratola §3.1 perturb-within-change-of-variable proposal probability per tree per MCMC iteration. The default values `0.0` preserve byte-identical behaviour and Layer-3 fingerprints relative to HEAD prior to this change. Pratola 2016 tested `(rotate_prob, perturb_cv_prob) = (0.2, 0.2)` in his Friedman example (achieving cov90 = 0.92 against nominal 0.90 at 65% acceptance); the recommended exploratory range for each is `[0.0, 0.3]`.

Both fields are incompatible with `per_leaf_gamma = True`: rotation and perturb-CV transform the tree such that post-move leaves do not map onto pre-move leaves, and the per-leaf γ multipliers in the NG severity path have no defined carry-forward. The combination MUST be rejected at `fit_joint_hurdle_bcf` entry with a clear `ValueError` if either `rotate_prob > 0` OR `perturb_cv_prob > 0` AND `per_leaf_gamma = True`, rather than silently degraded (per CLAUDE.md "one correct path" rule).

Additionally, `rotate_prob + perturb_cv_prob <= 1.0` MUST hold; violation raises `ValueError` at config construction (post_init).

#### Scenario: Field inventory matches snapshot
- **WHEN** `dataclasses.fields(GPUBCFConfig)` is collected and each field is rendered as `(name, str(field.type), repr(field.default))`
- **THEN** the resulting list is identical to `CONFIG_FIELDS_SNAPSHOT`
- **AND** `CONFIG_FIELDS_SNAPSHOT` has exactly 29 entries
- **AND** the 28th entry (index 27) equals `('rotate_prob', 'float', '0.0')`
- **AND** the 29th entry (index 28) equals `('perturb_cv_prob', 'float', '0.0')`
- **AND** `GPUBCFConfig.__dataclass_params__.frozen` is `True`

#### Scenario: Default values reproduce
- **WHEN** `GPUBCFConfig()` is constructed with no arguments
- **THEN** every default-bearing field on the resulting instance equals the value captured in `CONFIG_FIELDS_SNAPSHOT` (including `rotate_prob=0.0` and `perturb_cv_prob=0.0`)

#### Scenario: Defaults preserve byte-identical fingerprints
- **GIVEN** two fits with identical inputs and identical PRNG seeds
- **WHEN** the first fit runs at HEAD prior to this change and the second fit runs at `GPUBCFConfig(rotate_prob=0.0, perturb_cv_prob=0.0)` (defaults)
- **THEN** the Layer-3 contract fingerprints (per `tests/test_bcf/test_contract.py`) are byte-identical
- **AND** no PRNG consumption shift is detectable in chain-end keys

#### Scenario: rotate_prob > 0 with per_leaf_gamma=True is rejected
- **GIVEN** `GPUBCFConfig(rotate_prob=0.2, per_leaf_gamma=True)` and otherwise valid inputs
- **WHEN** `fit_joint_hurdle_bcf` is invoked
- **THEN** a `ValueError` is raised before any MCMC iteration runs
- **AND** the error message names both `rotate_prob` and `per_leaf_gamma`

#### Scenario: perturb_cv_prob > 0 with per_leaf_gamma=True is rejected
- **GIVEN** `GPUBCFConfig(perturb_cv_prob=0.2, per_leaf_gamma=True)` and otherwise valid inputs
- **WHEN** `fit_joint_hurdle_bcf` is invoked
- **THEN** a `ValueError` is raised before any MCMC iteration runs
- **AND** the error message names both `perturb_cv_prob` and `per_leaf_gamma`

#### Scenario: rotate_prob + perturb_cv_prob > 1 is rejected at construction
- **WHEN** `GPUBCFConfig(rotate_prob=0.6, perturb_cv_prob=0.5)` is constructed
- **THEN** a `ValueError` is raised
- **AND** the error message names both probabilities and the constraint `rotate_prob + perturb_cv_prob <= 1.0`

#### Scenario: Probabilities positive with per_leaf_gamma=False is accepted
- **GIVEN** `GPUBCFConfig(rotate_prob=0.2, perturb_cv_prob=0.2, per_leaf_gamma=False)` and otherwise valid inputs
- **WHEN** `fit_joint_hurdle_bcf` is invoked
- **THEN** the fit completes without error
- **AND** the returned `JointGPUBCFResult` has the canonical field set per the standing `JointGPUBCFResult` shape requirement
