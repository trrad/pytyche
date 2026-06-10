# Generator Core

## Purpose

The DGP generator stack produces synthetic experiment data with known ground truth, used for SBC calibration sweeps, algorithmic validation, and end-to-end regression testing. The contract here is what pytyche **produces** — typed, validated, deterministic output through the `pytyche.generators.*` public surface. What downstream integrations **consume** (event vocabulary, dbt rows, etc.) is not pytyche's concern; that's the integration-adapter boundary captured by separate partial-migration changes.

## Requirements

### Requirement: Generator surface lives at canonical `pytyche.generators.*`

The DGP generator API SHALL be reachable at canonical paths after this change:

- `pytyche.generators.api.generate` (renamed from `generate_v2`) — high-level DGP synthesis from a config dict
- `pytyche.generators.scenarios.TEMPLATES` — the registry of named DGP templates (`"constant"`, `"reversal"`, `"sparse_benefit"`, `"interaction_only"`, `"nonlinear"`, `"clustered"`, `"clustered_realistic"`, `"clustered_complex"`, `"monotone_gradient"`)
- `pytyche.generators.scenarios.PROFILES` — the registry of named cluster effect profiles
- `pytyche.generators.scenarios.build_catalog` — produces a catalog of (config, metadata) tuples for a profile
- `pytyche.generators.core.V2GeneratorConfig` — the typed root config (frozen dataclass)
- `pytyche.generators.core.generate_v2_core` — the lower-level entry that takes a `V2GeneratorConfig` and returns a `CalibrationBundle`
- `pytyche.generators.core.{FeatureSpec, CopulaConfig, MixtureConfig, SurfaceConfig, AssignmentConfig, MetricMode, TruthResult}` — the typed component configs
- `pytyche.generators.core.{sample_features, compute_potential_outcomes, build_truth, build_bundle, assign_and_observe}` — the building-block primitives consumed by `generate_v2_core` and exposed for ad-hoc / sweep use
- Utility surface fns (`add_surfaces`, `multiply_surfaces`, `sigmoid_surface`, `threshold_surface`) at `pytyche.generators.core`

#### Scenario: Top-level imports resolve
- **WHEN** `from pytyche import generate, build_catalog, TEMPLATES, PROFILES` is executed
- **THEN** all four names resolve without ImportError
- **AND** `generate` is a callable; `build_catalog` is a callable; `TEMPLATES` and `PROFILES` are dicts

#### Scenario: Submodule paths resolve
- **WHEN** `from pytyche.generators.core import V2GeneratorConfig, generate_v2_core, sample_features, compute_potential_outcomes, build_truth, build_bundle, assign_and_observe`, `from pytyche.generators.scenarios import TEMPLATES, PROFILES, build_catalog`, and `from pytyche.generators.api import generate` are executed
- **THEN** every name resolves
- **AND** `pytyche.generators.api.generate is pytyche.generators` (top-level re-export points to the same callable)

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

### Requirement: Templates and profiles are registry-style with attribute-access sugar

The `TEMPLATES` and `PROFILES` dicts SHALL be the canonical registries; new templates/profiles are added by registration, not by hardcoded branches. The set of registered names is locked at change-start; removing or renaming a registered template is a breaking change.

For ergonomic access from notebook / tutorial code, every registered template name SHALL ALSO be reachable as a callable attribute on the `pt.generators` namespace. `pt.generators.<name>(...)` is syntactic sugar that resolves to `TEMPLATES["<name>"](...)` — same function object, same return value, same kwargs. The dict-access form remains canonical for registration, iteration, and dynamic lookup; attribute access is for the common static-name case.

The attribute-access surface is generated from `TEMPLATES.keys()` at import time (via `__getattr__` on the `pt.generators` module or equivalent), so adding a new template to the registry automatically exposes the attribute without separate registration. Attribute names match the dict keys exactly (no transformation).

The `clustered_realistic` template SHALL accept a `K` keyword argument (default `K = 2` for backwards compatibility). When `K = 2`, the template returns the existing binary-arm `(V2GeneratorConfig, dict)` shape with bit-identical outputs to the pre-multi-arm implementation. When `K ≥ 3`, the template returns a multi-arm `(V2GeneratorConfig, dict)` carrying per-arm conversion and severity surfaces (per cluster), per-arm `effect_scale` arrays, and a K-categorical `AssignmentConfig`. The four-cluster mixture structure is preserved across K values; only the per-arm effect surfaces vary by cluster.

#### Scenario: Locked template names exist
- **WHEN** `set(TEMPLATES.keys())` is inspected
- **THEN** it contains at minimum: `"constant"`, `"reversal"`, `"sparse_benefit"`, `"interaction_only"`, `"nonlinear"`, `"clustered"`, `"clustered_realistic"`, `"clustered_complex"`, `"monotone_gradient"`

#### Scenario: Each template returns a (V2GeneratorConfig, dict) tuple
- **GIVEN** any `template_fn = TEMPLATES[name]`
- **WHEN** the template function is invoked with a seed and any required kwargs
- **THEN** it returns a 2-tuple `(V2GeneratorConfig, dict)`
- **AND** the dict contains at minimum `"scenario_class"` (str) and reflects the seed-stability convention used by sweep machinery

#### Scenario: Each registered template is callable via pt.generators.<name>
- **GIVEN** any `name` in `TEMPLATES.keys()`
- **WHEN** `getattr(pt.generators, name)` is accessed
- **THEN** it returns a callable
- **AND** `pt.generators.<name>(seed=42)` returns the same `(V2GeneratorConfig, dict)` as `TEMPLATES[name](seed=42)` (same kwargs, same outputs)

#### Scenario: Attribute-access for an unregistered name raises AttributeError
- **WHEN** `pt.generators.not_a_real_template` is accessed
- **THEN** `AttributeError` is raised
- **AND** the message points at the available names via `pt.TEMPLATES.keys()`

#### Scenario: clustered_realistic with default K = 2 preserves binary-arm shape
- **WHEN** `TEMPLATES["clustered_realistic"](seed=42)` is called with no `K` kwarg (default K = 2)
- **THEN** the returned `V2GeneratorConfig` carries a binary `AssignmentConfig` (per-visitor 50/50)
- **AND** the bundled `compute_potential_outcomes` invocation populates only the legacy `p0`/`p1`/`m0`/`m1`/`sigma0`/`sigma1` fields on `TruthResult`
- **AND** the resulting bundle is bit-identical to the pre-multi-arm `clustered_realistic(seed=42)` output

#### Scenario: clustered_realistic with K = 3 produces K-arm config
- **WHEN** `TEMPLATES["clustered_realistic"](seed=42, K=3)` is called
- **THEN** the returned `V2GeneratorConfig.assignment` is a K = 3 categorical `AssignmentConfig`
- **AND** the bundled `compute_potential_outcomes` invocation populates the per-arm `p_values`, `m_values`, `sigma_values` fields on `TruthResult` (each a list of 3 arrays)
- **AND** the four-cluster mixture structure is preserved (`MixtureConfig` matches the K = 2 case)
- **AND** the per-cluster per-arm effect surfaces are deterministic given the seed

#### Scenario: clustered_realistic with K = 10 produces stress-shape config
- **WHEN** `TEMPLATES["clustered_realistic"](seed=42, K=10)` is called
- **THEN** the returned `V2GeneratorConfig.assignment` is a K = 10 categorical with default uniform `[0.1, ..., 0.1]` per-arm probabilities
- **AND** the bundled `TruthResult` carries per-arm `p_values`, `m_values`, `sigma_values` lists of length 10

### Requirement: Truth values are typed and complete

`compute_potential_outcomes(features_df, metric_mode, revenue_model)` SHALL return a `TruthResult` carrying per-visitor potential outcomes for the arm count requested. For K = 2 (binary), the legacy paired fields (`p0_values`, `p1_values`, `m0_values`, `m1_values`, `sigma0_values`, `sigma1_values`) are populated and the per-arm list fields are None. For K ≥ 3, the per-arm list fields (`p_values`, `m_values`, `sigma_values`, each `list[np.ndarray]` of length K) are populated and the paired fields are None.

`build_truth(truth_result, metric_mode)` SHALL produce a `CalibrationTruth` (a locked, versioned contract — `CONTRACT_VERSION` bumps 1 → 2 to carry the K-arm fields). `CalibrationTruth` has **no `true_tau` field** (the per-visitor CATE lives in `cate_per_visitor: AlignedVisitorArray`). For K = 2, `cate_per_visitor` carries the `(n,)` RPV CATE (legacy form) and the new per-contrast / per-arm list fields are `None`. For K ≥ 3, `contrast_cate_per_visitor: list[AlignedVisitorArray]` (length K − 1) carries one treatment-vs-control contrast per entry, and `p_per_visitor`/`m_per_visitor: list[AlignedVisitorArray]` (length K) carry the per-arm channel truth; the 1-D `cate_per_visitor`/`p0_per_visitor`/etc. are `None`.

#### Scenario: TruthResult populates legacy fields for K = 2 hurdle mode
- **GIVEN** a `metric_mode` of `MetricMode.HURDLE_REVENUE` and a K = 2 features_df
- **WHEN** `compute_potential_outcomes` runs
- **THEN** the returned `TruthResult` has non-None `p0_values`, `p1_values`, `m0_values`, `m1_values`, `sigma0_values`, `sigma1_values`
- **AND** `p_values`, `m_values`, `sigma_values` are None
- **AND** all per-visitor arrays have the same length as `features_df`

#### Scenario: TruthResult populates per-arm list fields for K = 3 hurdle mode
- **GIVEN** a K = 3 features_df with K-arm assignment config
- **WHEN** `compute_potential_outcomes` runs
- **THEN** the returned `TruthResult` has `p_values: list[np.ndarray]` of length 3, `m_values: list[np.ndarray]` of length 3, `sigma_values: list[np.ndarray]` of length 3
- **AND** every per-arm array has the same length as `features_df`
- **AND** `p0_values`, `p1_values`, `m0_values`, `m1_values`, `sigma0_values`, `sigma1_values` are None

#### Scenario: CalibrationTruth derives cate_per_visitor for K = 2
- **WHEN** `build_truth(truth_result, metric_mode)` is invoked on a K = 2 hurdle-revenue `TruthResult`
- **THEN** the resulting `CalibrationTruth.cate_per_visitor.values` array equals `truth_result.p1_values * truth_result.m1_values - truth_result.p0_values * truth_result.m0_values` element-wise within `1e-9`
- **AND** `CalibrationTruth.contrast_cate_per_visitor` is `None`

#### Scenario: CalibrationTruth derives K − 1 per-contrast CATEs for K = 3
- **WHEN** `build_truth(truth_result, metric_mode)` is invoked on a K = 3 hurdle-revenue `TruthResult`
- **THEN** `CalibrationTruth.contrast_cate_per_visitor` is a list of 2 `AlignedVisitorArray` (K − 1 = 2 contrasts)
- **AND** the j-th entry's `.values` equals `p_values[j + 1] * m_values[j + 1] - p_values[0] * m_values[0]` element-wise within `1e-9` (treatment j + 1 vs control contrast)
- **AND** the 1-D `CalibrationTruth.cate_per_visitor` is `None` (the per-contrast list carries the heterogeneity at K ≥ 3)

### Requirement: 50/50 random assignment is the default observation policy

`assign_and_observe(config, truth_result, rng)` SHALL implement 50/50 random assignment by default for K = 2 (each visitor independently assigned to arm 0 or 1 with probability 0.5). For K ≥ 3, assignment probabilities are explicit: `AssignmentConfig.treatment_probabilities` MUST be supplied (`assign_and_observe` raises `ValueError` when it is `None` on the multi-treatment path — the only guard against an assignment/truth K-mismatch), and the `clustered_realistic` template constructs the uniform `[1/K, ..., 1/K]` vector as its default. An externally supplied per-visitor `treatment_assignment` (the sequential-loop hook) bypasses the probability draw entirely. Observed outcomes per arm are sampled from the appropriate distribution: Bernoulli for binary, lognormal mixture for hurdle revenue.

#### Scenario: Default K = 2 assignment is balanced 50/50
- **GIVEN** a K = 2 config with the default `AssignmentConfig`
- **WHEN** `assign_and_observe` runs over `n_visitors >= 10000`
- **THEN** the empirical assignment fraction `(Z == 1).mean()` is in `[0.49, 0.51]` (sampling tolerance)

#### Scenario: Default K = 3 assignment is balanced uniform
- **GIVEN** a K = 3 config with the template-constructed `AssignmentConfig` (uniform `treatment_probabilities = [1/3, 1/3, 1/3]`)
- **WHEN** `assign_and_observe` runs over `n_visitors >= 10000`
- **THEN** the empirical per-arm fractions `(Z == k).mean()` for `k ∈ {0, 1, 2}` are each in `[0.32, 0.35]` (sampling tolerance)

#### Scenario: Hurdle observation respects truth (K = 2)
- **GIVEN** a K = 2 hurdle-revenue config with known `(p0, p1, m0, m1, sigma0, sigma1)` truth
- **WHEN** `assign_and_observe` runs over a large sample
- **THEN** the empirical conversion rate within the assigned arm matches the truth `p_z` to within `5σ` of binomial sampling
- **AND** the empirical mean revenue conditional on conversion matches the truth `m_z` to within sampling tolerance

#### Scenario: Hurdle observation respects truth (K = 3)
- **GIVEN** a K = 3 hurdle-revenue config with known per-arm `p_values`, `m_values`, `sigma_values` truth
- **WHEN** `assign_and_observe` runs over a large sample
- **THEN** for each `k ∈ {0, 1, 2}`, the empirical conversion rate within arm-k assignees matches `p_values[k]` to within `5σ` of binomial sampling
- **AND** for each `k`, the empirical mean revenue conditional on conversion matches `m_values[k]` to within sampling tolerance
