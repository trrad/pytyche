# Generator Core

This delta is the migrated form of stoa-stack's `v2-generator-core` standing spec. Pytyche's DGP generator stack lives at canonical `pytyche.generate.*` paths after this change (no `v2-` prefix in the spec name; no `_v2` suffix on the public callable; `generate_v2` → `generate` per design D5).

The generator stack produces synthetic experiment data with known ground truth, used for SBC calibration sweeps, algorithmic validation, and end-to-end regression testing. The contract here is what pytyche **produces** — typed, validated, deterministic output. What stoa **consumes** (event vocabulary, dbt rows) is not pytyche's concern; that's the integration boundary captured by the partial-migration items in design D7 (`simulation-framework` split, `experiment-reporting` partial).

## ADDED Requirements

### Requirement: Generator surface lives at canonical `pytyche.generate.*`

The DGP generator API SHALL be reachable at canonical paths after this change:

- `pytyche.generate.api.generate` (renamed from `generate_v2`) — high-level DGP synthesis from a config dict
- `pytyche.generate.scenarios.TEMPLATES` — the registry of named DGP templates (`"constant_baseline"`, `"reversal"`, `"sparse_benefit"`, `"interaction_only"`, `"nonlinear"`, `"clustered"`, `"clustered_realistic"`, `"clustered_complex"`, `"monotone_gradient"`, `"4cluster_ecommerce"`, `"6cluster_ecommerce"`)
- `pytyche.generate.scenarios.PROFILES` — the registry of named cluster effect profiles
- `pytyche.generate.scenarios.build_catalog` — produces a catalog of (config, metadata) tuples for a profile
- `pytyche.generate.core.V2GeneratorConfig` — the typed root config (frozen dataclass)
- `pytyche.generate.core.generate_v2_core` — the lower-level entry that takes a `V2GeneratorConfig` and returns a `CalibrationBundle`
- `pytyche.generate.core.{FeatureSpec, CopulaConfig, MixtureConfig, SurfaceConfig, AssignmentConfig, MetricMode, TruthResult}` — the typed component configs
- `pytyche.generate.core.{sample_features, compute_potential_outcomes, build_truth, build_bundle, assign_and_observe}` — the building-block primitives consumed by `generate_v2_core` and exposed for ad-hoc / sweep use
- Utility surface fns (`add_surfaces`, `multiply_surfaces`, `sigmoid_surface`, `threshold_surface`) at `pytyche.generate.core`

#### Scenario: Top-level imports resolve
- **WHEN** `from pytyche import generate, build_catalog, TEMPLATES, PROFILES` is executed
- **THEN** all four names resolve without ImportError
- **AND** `generate` is a callable; `build_catalog` is a callable; `TEMPLATES` and `PROFILES` are dicts

#### Scenario: Submodule paths resolve
- **WHEN** `from pytyche.generate.core import V2GeneratorConfig, generate_v2_core, sample_features, compute_potential_outcomes, build_truth, build_bundle, assign_and_observe`, `from pytyche.generate.scenarios import TEMPLATES, PROFILES, build_catalog`, and `from pytyche.generate.api import generate` are executed
- **THEN** every name resolves
- **AND** `pytyche.generate.api.generate is pytyche.generate` (top-level re-export points to the same callable)

### Requirement: V2GeneratorConfig is shape-stable

`V2GeneratorConfig` SHALL remain a frozen dataclass with the same component-config types it had in stoa: `FeatureSpec`, `CopulaConfig | None`, `MixtureConfig | None`, `SurfaceConfig` (multiple), `AssignmentConfig`, `MetricMode`, plus scalar knobs (`seed`, `experiment_id`, etc.). Changing any field's type, name, default, or ordering is a breaking change.

#### Scenario: Frozen dataclass with locked component types
- **WHEN** `dataclasses.fields(V2GeneratorConfig)` is collected
- **THEN** every field's `(name, type, default)` matches the snapshot captured at change-start in `tests/test_generate/baselines/generator_config_fields.py`
- **AND** `V2GeneratorConfig.__dataclass_params__.frozen` is `True`

### Requirement: generate_v2_core is deterministic given a fixed seed

`generate_v2_core(config)` SHALL produce a `CalibrationBundle` where the data tensors and truth values are bit-identical (within float-precision tolerance) across multiple invocations with the same `config.seed`. Determinism is the invariant downstream sweeps rely on for reproducibility.

#### Scenario: Same seed → identical bundle
- **GIVEN** a `V2GeneratorConfig` with a fixed seed (e.g., `seed=2026`)
- **WHEN** `generate_v2_core(config)` is invoked twice in the same process
- **THEN** the resulting `CalibrationBundle.observed.variants` arrays are bit-identical between the two invocations
- **AND** the `CalibrationBundle.truth` values are bit-identical

#### Scenario: Different seeds → different bundles
- **GIVEN** two `V2GeneratorConfig`s differing only in `seed`
- **WHEN** `generate_v2_core` is invoked on each
- **THEN** the resulting bundles differ in their per-visitor outcomes (no accidental seed-independence)

### Requirement: Templates and profiles are registry-style

The `TEMPLATES` and `PROFILES` dicts SHALL be the canonical registries; new templates/profiles are added by registration, not by hardcoded branches. The set of registered names is locked at change-start; removing or renaming a registered template is a breaking change.

#### Scenario: Locked template names exist
- **WHEN** `set(TEMPLATES.keys())` is inspected
- **THEN** it contains at minimum: `"constant_baseline"`, `"reversal"`, `"sparse_benefit"`, `"interaction_only"`, `"nonlinear"`, `"clustered"`, `"clustered_realistic"`, `"clustered_complex"`, `"monotone_gradient"`, `"4cluster_ecommerce"`, `"6cluster_ecommerce"`

#### Scenario: Each template returns a (V2GeneratorConfig, dict) tuple
- **GIVEN** any `template_fn = TEMPLATES[name]`
- **WHEN** the template function is invoked with a seed and any required kwargs
- **THEN** it returns a 2-tuple `(V2GeneratorConfig, dict)`
- **AND** the dict contains at minimum `"scenario_class"` (str) and reflects the seed-stability convention used by sweep machinery

### Requirement: Truth values are typed and complete

`compute_potential_outcomes(features_df, metric_mode, revenue_model)` SHALL return a `TruthResult` carrying per-visitor potential outcomes for both arms (`p0_values`, `p1_values`, `m0_values`, `m1_values`, `sigma0_values`, `sigma1_values` for hurdle metrics; the binary-only or continuous-only modes carry the relevant subset). `build_truth(truth_result, metric_mode)` SHALL produce a `CalibrationTruth` with the corresponding scalar/vector ground-truth contracts.

#### Scenario: TruthResult fields cover both arms for hurdle mode
- **GIVEN** a `metric_mode` of `MetricMode.HURDLE_REVENUE`
- **WHEN** `compute_potential_outcomes` runs
- **THEN** the returned `TruthResult` has non-None values for `p0_values`, `p1_values`, `m0_values`, `m1_values`, `sigma0_values`, `sigma1_values`
- **AND** all per-visitor arrays have the same length as `features_df`

#### Scenario: CalibrationTruth derives true_tau from per-arm fields
- **WHEN** `build_truth(truth_result, MetricMode.HURDLE_REVENUE)` is invoked
- **THEN** the resulting `CalibrationTruth.true_tau` array equals `truth_result.p1_values * truth_result.m1_values - truth_result.p0_values * truth_result.m0_values` element-wise within `1e-9`

### Requirement: 50/50 random assignment is the default observation policy

`assign_and_observe(config, truth_result, rng)` SHALL implement 50/50 random assignment by default (each visitor independently assigned to arm 0 or 1 with probability 0.5), unless overridden by the config's `AssignmentConfig`. Observed outcomes per arm are sampled from the appropriate distribution: Bernoulli for binary, lognormal mixture for hurdle revenue.

#### Scenario: Default assignment is balanced
- **GIVEN** a config with the default `AssignmentConfig` (uniform 0.5)
- **WHEN** `assign_and_observe` runs over `n_visitors >= 10000`
- **THEN** the empirical assignment fraction `Z.mean()` is in `[0.49, 0.51]` (sampling tolerance)

#### Scenario: Hurdle observation respects truth
- **GIVEN** a hurdle-revenue config with known `(p0, p1, m0, m1, sigma0, sigma1)` truth
- **WHEN** `assign_and_observe` runs over a large sample
- **THEN** the empirical conversion rate within the assigned arm matches the truth `p_z` to within `5σ` of binomial sampling
- **AND** the empirical mean revenue conditional on conversion matches the truth `m_z` to within sampling tolerance
