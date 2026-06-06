## ADDED Requirements

### Requirement: BCF kernels reach the bartz surface through public paths with explicit outcome_type, and the joint hurdle kernel uses bartz only as tree-array utilities

The pytyche BCF kernels consume bartz at two distinct levels, and this requirement pins both honestly:

1. **Scalar BCF kernels drive bartz as the inference engine.** `fit_continuous_bcf` and `fit_binary_bcf` construct forest State through `bartz.mcmcstep.init` with an explicit `outcome_type` argument and run bartz's per-step primitives (`step_trees`, `step_error_cov_inv`) on that State each iteration. They SHALL import those primitives through the public `bartz.mcmcstep` surface — NOT from `bartz.mcmcstep._step` (private submodule). Prediction reads use `bartz.grove.evaluate_forest` (already public).

2. **The joint hurdle kernel home-rolls its inference and uses bartz only as tree-array utilities.** `fit_joint_hurdle_bcf` runs a custom two-forest backfitting MCMC: it implements its own grow/prune proposals, its own joint conversion+severity log-marginal acceptance, its own dual-leaf sampling, its own global-precision (`tau_0`) draw, and its own Albert–Chib latent-`z` draw. It does NOT call `step_trees`, `step_error_cov_inv`, or `step_z`, and does NOT read the State's outcome fields. From bartz it uses only: `init` (as a tree-array scaffolding factory — the returned State is consumed solely for `forest.{var_tree, split_tree, leaf_tree, leaf_indices, p_nonterminal}`), `make_p_nonterminal`, `grove.traverse_forest`, `grove.is_actual_leaf` / `grove.is_leaves_parent`, and `jaxext.truncated_normal_onesided`. All of these are already on bartz's public surface.

The independent two-stage hurdle composer (`fit_hurdle_bcf` in `hurdle/compose.py`) has no direct bartz coupling; it composes `fit_binary_bcf` + `fit_continuous_bcf`, so it inherits bartz-as-engine transitively through those scalar fits.

This is an operational requirement on the implementation contract between pytyche and bartz. Public-API behavior (function signatures, fingerprints within tolerance, sampling correctness, `GPUBCFConfig` field set, result dataclass shapes) is unchanged.

Outcome-type encoding per regime:

- Continuous BCF (`fit_continuous_bcf`): `outcome_type=OutcomeType.continuous`
- Binary BCF (`fit_binary_bcf`): `outcome_type=OutcomeType.continuous` — pytyche's binary BCF passes float32 latent `z` to bartz (continuous-on-latent-`z` semantics; the probit `z`-sampling lives in pytyche's own loop), and bartz's `OutcomeType.binary` both requires bool `y` and rejects `error_scale`, which the tau forest needs. So the bartz outcome here is continuous, not binary.
- Joint hurdle BCF (`fit_joint_hurdle_bcf`): `_init_hurdle_forest` passes `outcome_type=OutcomeType.continuous` explicitly to document that this `init` call is a scalar-continuous tree-array scaffolding factory — NOT an encoding of the hurdle model's two channels. The conversion/severity channels live in pytyche's dual-leaf carry, not in the bartz State.

The vendor fork (`vendor/bartz @ feat/hurdle-bcf-nonlocal-mh-moves`) SHALL be patched to re-export `step_trees` and `step_error_cov_inv` from `bartz.mcmcstep.__init__` so the scalar kernels reach them through the public surface. This patch is part of this change's task list.

The migrated implementation MUST produce outputs identical to the pre-migration implementation within `1e-3` tolerance per element on every output array of the existing pinned regression fingerprints; a fingerprint-preservation test gates the migration commit. The tolerance matches Layer 2's existing contract — bit-identical is unachievable because XLA reductions on GPU are not bit-deterministic run-to-run for the continuous and binary fits (the hurdle fit IS bit-deterministic via its custom scan-based kernel, but the gate uses uniform tolerance across all three for simplicity).

#### Scenario: BCF kernel modules import only the public bartz surface

- **WHEN** a grep across `src/pytyche/bcf/**/*.py` searches for `from bartz.mcmcstep._step import` after this change
- **THEN** no matches are returned
- **AND** a grep for `from bartz.mcmcstep import` returns the public surface (`init`, `make_p_nonterminal`, `step_trees`, `step_error_cov_inv`, `OutcomeType`)
- **AND** a grep for `from bartz.grove import` returns names re-exported from `bartz.grove.__init__` (e.g. `evaluate_forest`, `traverse_forest`, `is_actual_leaf`, `is_leaves_parent`)

#### Scenario: vendored bartz mcmcstep public surface re-exports step_trees and step_error_cov_inv

- **WHEN** `from bartz.mcmcstep import step_trees, step_error_cov_inv` is executed
- **THEN** both names import without ImportError
- **AND** each is the same function object as `bartz.mcmcstep._step.step_trees` and `bartz.mcmcstep._step.step_error_cov_inv` respectively

#### Scenario: continuous BCF passes outcome_type explicitly

- **WHEN** the continuous BCF code path is traced through `pytyche.bcf.continuous.fit_continuous_bcf`
- **THEN** every `bartz.mcmcstep.init(...)` call passes `outcome_type=OutcomeType.continuous` as a keyword argument
- **AND** no implicit-scalar `init` calls (without an `outcome_type` kwarg) remain in the migrated module

#### Scenario: binary BCF passes outcome_type explicitly

- **WHEN** the binary BCF code path is traced through `pytyche.bcf.binary.fit_binary_bcf`
- **THEN** every `bartz.mcmcstep.init(...)` call passes `outcome_type=OutcomeType.continuous` as a keyword argument (the continuous-on-latent-`z` workaround; bartz `OutcomeType.binary` would reject the tau-forest `error_scale`)

#### Scenario: Joint hurdle BCF uses bartz init as a tree-array scaffolding factory and home-rolls its inference

- **WHEN** the joint hurdle BCF code path is traced through `pytyche.bcf.hurdle.proposals._init_hurdle_forest` and `pytyche.bcf.hurdle.step._hurdle_step_forest`
- **THEN** the `bartz.mcmcstep.init(...)` call passes `outcome_type=OutcomeType.continuous` and the returned State is consumed only for its `forest.{var_tree, split_tree, leaf_tree, leaf_indices, p_nonterminal}` scaffolding
- **AND** the hurdle kernel does NOT call `step_trees`, `step_error_cov_inv`, or `step_z`, and does NOT read the State's outcome fields (`error_cov_inv`, `error_cov_df`, `error_cov_scale`, `binary_indices`, `outcome_type`)
- **AND** the joint grow/prune proposals, the joint conversion+severity log-marginal acceptance, the dual-leaf sampling, the residual backfit, the global-precision (`tau_0`) draw, and the Albert–Chib latent-`z` draw are all implemented in pytyche (`hurdle/proposals.py`, `hurdle/step.py`, `hurdle/model.py`, `lml.py`), not delegated to bartz

#### Scenario: Migrated kernels reproduce pre-migration fingerprints within 1e-3 tolerance

- **GIVEN** the pinned binary-arm fingerprint snapshots for `fit_continuous_bcf`, `fit_binary_bcf`, and `fit_joint_hurdle_bcf` captured at change-start (pre-migration baseline, archived as `tests/test_bcf/baselines/bartz_migration_pre.npz`)
- **WHEN** each is run post-migration with the same seed, config, and synthetic data inputs
- **THEN** every recorded output array matches its snapshot within `1e-3` tolerance per element (rtol=atol=1e-3 in `numpy.testing.assert_allclose` semantics)
- **AND** the fingerprint regression test under `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` (introduced by this change, removed after archive) gates the migration commit
