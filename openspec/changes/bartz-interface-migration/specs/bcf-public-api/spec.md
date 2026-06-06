## ADDED Requirements

### Requirement: BCF kernels consume bartz per-step primitives via the public mcmcstep surface and pass explicit outcome_type

The pytyche BCF inference kernels SHALL construct forest State through `bartz.mcmcstep.init` with an explicit `outcome_type` argument (an `OutcomeType` value or a per-component tuple), and SHALL consume the per-step primitives `step_trees` and `step_error_cov_inv` through the public `bartz.mcmcstep` surface — NOT from `bartz.mcmcstep._step` (private submodule). The kernel's prediction reads continue to use `bartz.grove.evaluate_forest` (already public). The `bartz.jaxext.truncated_normal_onesided` import (used by the hurdle conversion-channel probit) continues at its public top-level path.

This is an operational requirement on the implementation contract between pytyche and bartz. Public-API behavior (function signatures, fingerprints within tolerance, sampling correctness, GPUBCFConfig field set, result dataclass shapes) is unchanged at binary-arm K=2.

Outcome-type encoding per regime:

- Continuous BCF (`fit_continuous_bcf`): `outcome_type=OutcomeType.continuous`
- Binary BCF (`fit_binary_bcf`): `outcome_type=OutcomeType.binary`
- Joint hurdle BCF (`fit_joint_hurdle_bcf`): `outcome_type=(OutcomeType.binary, OutcomeType.continuous)` — the mixed binary-continuous tuple returns a multivariate-capable State. At K=2 the multivariate path degenerates to the scalar (Wishart at K−1=1 dim is inverse-gamma) and binary-arm fingerprints are preserved within `1e-3` tolerance. The multivariate machinery is what the `multi-arm-joint-hurdle-bcf` change consumes for K≥3.

The vendor fork (`vendor/bartz @ feat/hurdle-bcf-nonlocal-mh-moves`) SHALL be patched to re-export `step_trees` and `step_error_cov_inv` from `bartz.mcmcstep.__init__` so the public surface is reachable. This patch is part of this change's task list.

The migrated implementation MUST produce outputs identical to the pre-migration implementation within `1e-3` tolerance per element on every output array of the existing pinned regression fingerprints; a fingerprint-preservation test gates the migration commit. The tolerance matches Layer 2's existing contract — bit-identical is unachievable because XLA reductions on GPU are not bit-deterministic run-to-run for the continuous and binary fits (the hurdle fit IS bit-deterministic via its custom scan-based kernel, but the gate uses uniform tolerance across all three for simplicity).

#### Scenario: BCF kernel modules import only the public bartz surface

- **WHEN** a grep across `src/pytyche/bcf/**/*.py` searches for `from bartz.mcmcstep._step import` after this change
- **THEN** no matches are returned
- **AND** a grep for `from bartz.mcmcstep import` returns the public surface (`init`, `make_p_nonterminal`, `step`, `step_trees`, `step_error_cov_inv`, `State`, `Forest`, `StepConfig`, `OutcomeType`)
- **AND** a grep for `from bartz.grove import` returns names re-exported from `bartz.grove.__init__` (e.g. `evaluate_forest`, `traverse_forest`)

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
- **THEN** every `bartz.mcmcstep.init(...)` call passes `outcome_type=OutcomeType.binary` as a keyword argument

#### Scenario: Joint hurdle BCF uses the mixed outcome_type tuple

- **WHEN** the joint hurdle BCF code path is traced through `pytyche.bcf.hurdle.proposals._init_hurdle_forest`
- **THEN** the `bartz.mcmcstep.init(...)` call uses `outcome_type=(OutcomeType.binary, OutcomeType.continuous)` for the joint probit-conversion + log-normal-severity channels
- **AND** the returned State is multivariate-capable (its `outcome_type` attribute is the tuple, not a scalar)

#### Scenario: Migrated kernels reproduce pre-migration fingerprints within 1e-3 tolerance

- **GIVEN** the pinned binary-arm fingerprint snapshots for `fit_continuous_bcf`, `fit_binary_bcf`, and `fit_joint_hurdle_bcf` captured at change-start (pre-migration baseline, archived as `tests/test_bcf/baselines/bartz_migration_pre.npz`)
- **WHEN** each is run post-migration with the same seed, config, and synthetic data inputs
- **THEN** every recorded output array matches its snapshot within `1e-3` tolerance per element (rtol=atol=1e-3 in `numpy.testing.assert_allclose` semantics)
- **AND** the fingerprint regression test under `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` (introduced by this change, removed after archive) gates the migration commit
