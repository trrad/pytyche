## Why

Pytyche's BCF code imports per-function from internal bartz modules: `bartz.mcmcstep._step.step_trees`, `bartz.mcmcstep.init`, `bartz.mcmcstep.make_p_nonterminal`, `bartz.grove.evaluate_forest`, `bartz.grove.traverse_forest`, `bartz.jaxext.truncated_normal_onesided`. These are convenience imports that worked when pytyche needed only the binary-arm continuous + binary + hurdle paths and could call internal helpers directly.

Bartz has since stabilized around an enum-based public interface. `vendor/bartz` at `feat/hurdle-bcf-nonlocal-mh-moves` exposes:

- `bartz.OutcomeType` enum (`'continuous'` / `'binary'` and per-component sequences for mixed)
- `bartz.PredictKind` enum (output type of `Bart.predict`)
- `bartz.Bart(x_train, y_train, outcome_type=..., ...)` class as the primary user-facing surface

Pytyche needs to migrate to this interface for two reasons. First, the multivariate continuous + multivariate binary + mixed binary-continuous code paths in bartz are reachable only through the enum-based interface: the `outcome_type='mixed'` and `outcome_type=['binary', 'continuous']` patterns route through code paths that the per-function imports don't traverse. The follow-up `multi-arm-joint-hurdle-bcf` change needs those mixed-component paths and cannot reach them through pytyche's current import style. Second, bartz's per-function symbols are not documented as a public surface; pytyche has been consuming internals that bartz is free to refactor without notice. The migration moves pytyche onto the documented bartz API.

This change is mechanical. No pytyche public-API behavior changes at binary-arm. The migrated code path must produce identical fingerprints to the pre-migration code on the existing pinned regression scenarios; that's the verification gate before merging.

## What Changes

**Migrate pytyche's BCF imports to the new bartz interface.**

- **MODIFIED** `src/pytyche/bcf/continuous.py` — replace `bartz.mcmcstep._step.step_trees`, `bartz.mcmcstep.init`, `bartz.mcmcstep.make_p_nonterminal`, `bartz.grove.evaluate_forest` imports with construction via `bartz.Bart(..., outcome_type=OutcomeType.continuous, ...)` and the corresponding method calls
- **MODIFIED** `src/pytyche/bcf/binary.py` — same migration; `outcome_type=OutcomeType.binary`
- **MODIFIED** `src/pytyche/bcf/hurdle/model.py` — migrate the per-function `bartz.jaxext.truncated_normal_onesided` import and the conversion + severity channel fits to the new interface
- **MODIFIED** `src/pytyche/bcf/hurdle/proposals.py` — migrate `bartz.grove` and `bartz.mcmcstep` imports
- **MODIFIED** `src/pytyche/bcf/hurdle/compose.py` — adjust import surface to match the new module structure where applicable
- **MODIFIED** `src/pytyche/bcf/gfr.py` — migrate `bartz.jaxext.truncated_normal_onesided`
- **MODIFIED** `src/pytyche/bcf/cpu_gfr.py` — migrate `bartz.grove.traverse_forest`
- **MODIFIED** `src/pytyche/bcf/_bartz_patch.py` — review and update; some of the patches may become unnecessary now that the bartz public surface stabilized
- **MODIFIED** `src/pytyche/bcf/preprocess.py` — uses `bartz.prepcovars`; verify that `Binner` / `UniqueQuantileBinner` are still the canonical surface and update if needed

**Fingerprint preservation.**

- **NEW** fingerprint regression test under `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` (or similar): runs the existing pinned binary-arm regression scenarios pre-migration (captured before the migration starts) and post-migration, asserting per-element identity within `1e-3` tolerance on every output array of the joint hurdle BCF and the standalone continuous + binary BCFs. Tolerance matches Layer 2's existing contract; bit-identical is not achievable because the continuous and binary fits invoke XLA reductions that are not bit-deterministic on GPU run-to-run (the hurdle fit's custom scan-based dual-forest kernel IS bit-deterministic, but using a uniform tolerance gate is simpler and covers all three uniformly). The test is removed after the change archives; it exists to gate the migration commit.

**Public API unchanged.**

- `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, `fit_joint_hurdle_bcf` signatures, parameter names, default values, and return-type fields remain identical. `GPUBCFConfig` field set unchanged. `ContinuousGPUBCFResult` / `BinaryGPUBCFResult` / `JointGPUBCFResult` shapes unchanged.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `bcf-public-api`: the existing locked spec. This change adds one operational requirement covering the bartz-interface contract pytyche consumes (the kernel functions MUST go through the `OutcomeType` / `PredictKind` enum API rather than per-function imports from bartz internals). Existing behavioral requirements (function signatures, fingerprints, sampling correctness) are unchanged; the operational requirement is added so future readers understand what bartz surface pytyche is committing to.

## Documentation Impact

This change touches modules on the documented public surface (`src/pytyche/bcf/continuous.py`, `src/pytyche/bcf/binary.py`, `src/pytyche/bcf/hurdle/compose.py`) but does not change their public behavior. Docstring sweeps verify that any `bartz.X` references in docstrings still match the migrated import paths.

- docs/reference/pytyche.bcf.continuous.md: unchanged-confirmed — internal refactor; public function signatures and behavior preserved; autodoc output unchanged.
- docs/reference/pytyche.bcf.binary.md: unchanged-confirmed — same as above.
- docs/reference/pytyche.bcf.hurdle.compose.md: unchanged-confirmed — same as above.
- docs/concepts/bartz-bcf-gpu-plan.md: update — concept doc currently describes the BCF kernels in terms of `bartz.mcmcstep._step.step_trees` and adjacent helpers; needs updating to reflect the `Bart(outcome_type=...)` consumption pattern.
- docs/concepts/bcf-calibration-at-scale.md: unchanged-confirmed — doc reasons about calibration behavior, not bartz import paths.

## Impact

**Code.**

- Files modified: `src/pytyche/bcf/continuous.py`, `binary.py`, `hurdle/model.py`, `hurdle/proposals.py`, `hurdle/compose.py`, `gfr.py`, `cpu_gfr.py`, `_bartz_patch.py`, `preprocess.py`
- No public-API signature changes
- `_bartz_patch.py` may shrink or disappear if the patches it carries are no longer needed against the stabilized bartz surface

**Tests.**

- New: fingerprint regression test pre-vs-post migration (gating test, removed after archive)
- Existing tests under `tests/test_bcf/` and `tests/test_bartz/` continue to pass without modification
- The bartz upstream regression test (4–7 minute runtime per the CLAUDE.md note) runs once before and once after the migration commit to verify no regression on the joint hurdle BCF path

**Dependencies.**

- `vendor/bartz` submodule SHA: stays at the current pin on `feat/hurdle-bcf-nonlocal-mh-moves` for the duration of this change. The bartz primitives needed for the migration are already at that pin (verified: `bartz.Bart`, `bartz.OutcomeType`, `bartz.PredictKind` exported from `src/bartz/__init__.py`; mixed binary-continuous implementation in `src/bartz/mcmcstep/_state.py:471-505` and `_step.py:2335-2369`).
- `pyproject.toml` `bartz>=0.8.0` lower bound may need a version bump once the local SHA is published as a tagged release; held until publishing.

**Out of scope.**

- Multi-arm joint hurdle BCF (covered by the follow-up `multi-arm-joint-hurdle-bcf` change).
- The L1 sequential experiment API (covered by `sequential-experiment-api`).
- bartz upstream contributions or new bartz feature work. This change consumes the existing bartz interface; no bartz-side changes are made.
- `pyproject.toml` version-bound bumps until the bartz fork tags a release that pins the necessary SHA. The vendor-submodule pin is the source of truth in the meantime.
