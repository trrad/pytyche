## ADDED Requirements

### Requirement: BCF kernels consume bartz via the OutcomeType / PredictKind enum interface

The pytyche BCF inference kernels SHALL import bartz through its enum-based public surface — `bartz.Bart`, `bartz.OutcomeType`, `bartz.PredictKind` — rather than through per-function imports from bartz internal modules (`bartz.mcmcstep._step.step_trees`, `bartz.mcmcstep.init`, `bartz.mcmcstep.make_p_nonterminal`, `bartz.grove.evaluate_forest`, `bartz.grove.traverse_forest`, `bartz.jaxext.truncated_normal_onesided`). The kernels SHALL construct a `bartz.Bart` instance with the appropriate `outcome_type` argument and dispatch through its public methods.

This is an operational requirement on the implementation contract between pytyche and bartz. Public-API behavior (function signatures, fingerprints, sampling correctness, GPUBCFConfig field set, result dataclass shapes) is unchanged.

Single-component regression uses scalar `OutcomeType` values:
- continuous BCF: `outcome_type=OutcomeType.continuous`
- binary BCF: `outcome_type=OutcomeType.binary`

Mixed binary-continuous regression uses a per-component sequence:
- joint hurdle BCF (probit conversion + log-normal severity): `outcome_type=(OutcomeType.binary, OutcomeType.continuous)`

The migrated implementation MUST produce outputs identical to the pre-migration implementation within `1e-3` tolerance per element on every output array of the existing pinned regression fingerprints; a fingerprint-preservation test gates the migration commit. The tolerance matches Layer 2's existing contract — bit-identical is unachievable because XLA reductions on GPU are not bit-deterministic run-to-run for the continuous and binary fits (the hurdle fit IS bit-deterministic via its custom scan-based kernel, but the gate uses uniform tolerance across all three for simplicity).

#### Scenario: BCF kernel modules import only the enum-based bartz surface

- **WHEN** a grep across `src/pytyche/bcf/**/*.py` searches for `from bartz.mcmcstep._step` or `from bartz.grove import traverse_forest` or `from bartz.mcmcstep import init` or `from bartz.jaxext import truncated_normal_onesided` after this change
- **THEN** no matches are returned
- **AND** a grep for `from bartz import` returns the enum-based surface only (`Bart`, `OutcomeType`, `PredictKind`, `RunMCMCResult`, `run_mcmc`, or other publicly-documented bartz top-level names)
- **AND** a grep for `bartz.mcmcstep._step` across `src/pytyche/bcf/**/*.py` returns no matches

#### Scenario: Joint hurdle BCF uses the mixed outcome_type tuple

- **WHEN** the joint hurdle BCF code path is traced through `pytyche.bcf.hurdle.model`
- **THEN** the `bartz.Bart` construction call uses `outcome_type=(OutcomeType.binary, OutcomeType.continuous)` for the joint probit-conversion + log-normal-severity channels
- **AND** no per-channel `bartz.mcmcstep._step.step_trees` call is reached during the fit

#### Scenario: Migrated kernels reproduce pre-migration fingerprints

- **GIVEN** the pinned binary-arm fingerprint snapshots for `fit_continuous_bcf`, `fit_binary_bcf`, and `fit_joint_hurdle_bcf` captured at change-start (pre-migration baseline)
- **WHEN** each is run post-migration with the same seed, config, and synthetic data inputs
- **THEN** every recorded output array matches its snapshot within `1e-3` tolerance per element (rtol=atol=1e-3 in `numpy.testing.assert_allclose` semantics)
- **AND** the fingerprint regression test under `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` (introduced by this change, removed after archive) gates the migration commit
