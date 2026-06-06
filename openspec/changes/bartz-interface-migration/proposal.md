## Why

Pytyche's BCF code imports per-function from internal bartz modules: `bartz.mcmcstep._step.step_trees`, `bartz.mcmcstep._step.step_error_cov_inv`, `bartz.mcmcstep.init`, `bartz.mcmcstep.make_p_nonterminal`, `bartz.grove.evaluate_forest`, `bartz.grove.traverse_forest`, `bartz.jaxext.truncated_normal_onesided`. These were convenience imports that worked when pytyche needed only the binary-arm scalar paths.

Two of those imports are from `bartz.mcmcstep._step` — a private submodule. The others are public (`bartz.mcmcstep`, `bartz.grove`, `bartz.jaxext` top-level). The private coupling is the immediate problem: future bartz refactors of `_step` break pytyche.

The deeper goal is enabling multi-arm. Pytyche's BCF kernels operate at three regimes:
- continuous BCF — scalar outcome
- binary BCF — scalar binary outcome
- joint hurdle BCF — TODAY: two separate univariate BARTs (binary conversion + continuous severity) composed externally via pytyche's custom dual-forest kernel

The `multi-arm-joint-hurdle-bcf` change extends the joint hurdle BCF to K≥3 arms, which requires the multivariate precision-matrix updates exposed at `bartz.mcmcstep._step` line 2335-2369 (the mixed binary-continuous code path) — reachable only when the State is constructed with `outcome_type=(OutcomeType.binary, OutcomeType.continuous)` instead of two scalar `init()` calls. Pytyche's current code does not construct State that way.

So this migration has two cooperating goals:

1. **Eliminate the private `_step` import coupling.** Vendor fork patches re-export `step_trees` and `step_error_cov_inv` from `bartz.mcmcstep.__init__` so pytyche imports through the public surface.
2. **Switch pytyche's `init()` calls to pass explicit `outcome_type`.** Scalar `OutcomeType.continuous` for continuous BCF; scalar `OutcomeType.binary` for binary BCF; mixed `(OutcomeType.binary, OutcomeType.continuous)` tuple for joint hurdle BCF. The mixed init returns a multivariate-capable State whose `step_trees` and `step_error_cov_inv` dispatch on `outcome_type` — at K=2 the multivariate path degenerates to the scalar (Wishart at K-1=1 dim is inverse-gamma), so binary-arm behavior is preserved within tolerance. At K≥3 (the multi-arm change) the multivariate machinery is what carries the precision matrix.

The migration is mechanical at binary-arm — the same fits produce outputs within `1e-3` per element of the pre-migration baseline. That's the verification gate before merging (Layer 2's existing tolerance; bit-exact is not achievable due to GPU XLA reduction non-associativity, see design.md).

The `bartz.Bart` class is a high-level end-to-end BART fit. Pytyche does NOT use `Bart` — its two-forest backfitting MCMC drives forest State per-iteration. This migration does NOT introduce `Bart` to pytyche; it stabilizes the per-iteration primitives pytyche already uses and switches them to outcome_type-aware versions.

## What Changes

**Vendor fork patches.**

- **NEW** `vendor/bartz/src/bartz/mcmcstep/__init__.py` re-exports `step_trees` and `step_error_cov_inv` from `bartz.mcmcstep._step`. The public surface becomes the canonical path; pytyche's private-import coupling goes away.

**Migrate pytyche's BCF imports + init() calls to outcome_type-aware versions.**

- **MODIFIED** `src/pytyche/bcf/continuous.py` — replace `from bartz.mcmcstep._step import step_trees, step_error_cov_inv` with `from bartz.mcmcstep import step_trees, step_error_cov_inv` (post-vendor-patch). Pass `outcome_type=OutcomeType.continuous` to `init()`. Behavioral fingerprints preserved within `1e-3`.
- **MODIFIED** `src/pytyche/bcf/binary.py` — same shape; `outcome_type=OutcomeType.binary`.
- **MODIFIED** `src/pytyche/bcf/hurdle/proposals.py` — switch `init()` calls from two scalar inits to one mixed `init(outcome_type=(OutcomeType.binary, OutcomeType.continuous))` returning a multivariate-capable State. Update `bartz.grove` + `bartz.mcmcstep` import surface for any other migrated names.
- **MODIFIED** `src/pytyche/bcf/hurdle/model.py` — consume the multivariate-capable State from the updated `_init_hurdle_forest`. Per-step updates (`step_trees`, `step_error_cov_inv`) dispatch on the State's outcome_type. `bartz.jaxext.truncated_normal_onesided` import unchanged (already public top-level).
- **MODIFIED** `src/pytyche/bcf/hurdle/compose.py` — adjust import surface to match the new module structure where applicable.
- **MODIFIED** `src/pytyche/bcf/gfr.py` — verify `bartz.jaxext.truncated_normal_onesided` import is still canonical; rename if bartz changed.
- **MODIFIED** `src/pytyche/bcf/cpu_gfr.py` — verify `bartz.grove.traverse_forest` import; the CPU GFR path may keep direct grove access since it isn't part of the kernel main path.
- **MODIFIED** `src/pytyche/bcf/_bartz_patch.py` — review and update; some patches may become unnecessary now that the bartz public surface stabilized.
- **MODIFIED** `src/pytyche/bcf/preprocess.py` — verify `bartz.prepcovars.Binner` / `UniqueQuantileBinner` are still the canonical surface; update if names changed.

**Fingerprint preservation gate.**

- **NEW** fingerprint regression test under `tests/test_bcf/test_bartz_interface_migration_fingerprint.py`: runs the existing pinned binary-arm regression scenarios pre-migration (captured before the migration starts) and post-migration, asserting per-element identity within `1e-3` tolerance on every output array of the joint hurdle BCF and the standalone continuous + binary BCFs. Tolerance matches Layer 2's existing contract; bit-identical is not achievable because the continuous and binary fits invoke XLA reductions that are not bit-deterministic on GPU run-to-run (the hurdle fit's custom scan-based dual-forest kernel IS bit-deterministic, but using a uniform tolerance gate is simpler and covers all three uniformly). The test is removed after the change archives; it exists to gate the migration commit.

**Public API unchanged.**

- `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, `fit_joint_hurdle_bcf` signatures, parameter names, default values, and return-type fields remain identical. `GPUBCFConfig` field set unchanged. `ContinuousGPUBCFResult` / `BinaryGPUBCFResult` / `JointGPUBCFResult` shapes unchanged.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `bcf-public-api`: the existing locked spec. This change adds one operational requirement covering the bartz-interface contract pytyche consumes (the kernel functions MUST construct State with explicit `outcome_type` and consume per-step primitives via `bartz.mcmcstep` public surface, not from `bartz.mcmcstep._step` private path). Existing behavioral requirements (function signatures, fingerprints within 1e-3, sampling correctness) are unchanged; the operational requirement is added so future readers understand what bartz surface pytyche is committing to.

## Documentation Impact

This change touches modules on the documented public surface (`src/pytyche/bcf/continuous.py`, `src/pytyche/bcf/binary.py`, `src/pytyche/bcf/hurdle/compose.py`) but does not change their public behavior at binary-arm. Docstring sweeps verify that any `bartz.X` references in docstrings still match the migrated import paths.

- docs/reference/pytyche.bcf.continuous.md: unchanged-confirmed — internal refactor; public function signatures and behavior preserved within tolerance; autodoc output unchanged.
- docs/reference/pytyche.bcf.binary.md: unchanged-confirmed — same as above.
- docs/reference/pytyche.bcf.hurdle.compose.md: unchanged-confirmed — same as above.
- docs/concepts/bartz-bcf-gpu-plan.md: update — concept doc currently describes the BCF kernels in terms of `bartz.mcmcstep._step.step_trees` and adjacent helpers; needs updating to reflect the outcome_type-aware init + public per-step primitives.
- docs/concepts/bcf-calibration-at-scale.md: unchanged-confirmed — doc reasons about calibration behavior, not bartz import paths.

## Impact

**Code.**

- Files modified: `src/pytyche/bcf/continuous.py`, `binary.py`, `hurdle/model.py`, `hurdle/proposals.py`, `hurdle/compose.py`, `gfr.py`, `cpu_gfr.py`, `_bartz_patch.py`, `preprocess.py`
- Vendor fork edit: `vendor/bartz/src/bartz/mcmcstep/__init__.py` re-exports `step_trees` + `step_error_cov_inv`
- No public-API signature changes
- `_bartz_patch.py` may shrink or disappear if the patches it carries are no longer needed against the stabilized bartz surface

**Tests.**

- New: fingerprint regression test pre-vs-post migration (gating test, removed after archive). Tolerance `1e-3` per element.
- Existing tests under `tests/test_bcf/` and `tests/test_bartz/` continue to pass without modification.
- The bartz upstream regression test (4–7 minute runtime per the CLAUDE.md note) runs once before and once after the migration commit to verify no regression on the joint hurdle BCF path.

**Dependencies.**

- `vendor/bartz` submodule SHA: stays at the current pin on `feat/hurdle-bcf-nonlocal-mh-moves` for the duration of this change. The bartz primitives needed for the migration are already at that pin (verified: `bartz.OutcomeType`, `bartz.PredictKind` exported from `src/bartz/__init__.py`; mixed binary-continuous implementation at `src/bartz/mcmcstep/_state.py:471-505` and `_step.py:2335-2369`; per-step primitives at `src/bartz/mcmcstep/_step.py` — to be re-exported via this change's vendor patch).
- `pyproject.toml` `bartz>=0.8.0` lower bound may need a version bump once the local SHA is published as a tagged release; held until publishing.

**Out of scope.**

- Multi-arm joint hurdle BCF (covered by the follow-up `multi-arm-joint-hurdle-bcf` change). This change opens access to the multivariate-capable State at binary-arm K=2 (where it degenerates to scalar within tolerance); multi-arm extends to K≥3.
- The L1 sequential experiment API (covered by `sequential-experiment-api`).
- bartz upstream contributions or new bartz feature work upstream. This change makes a small vendor-fork patch (re-exporting `step_trees` + `step_error_cov_inv` from public `bartz.mcmcstep`) and consumes the existing bartz multivariate path; nothing else.
- `pyproject.toml` version-bound bumps until the bartz fork tags a release that pins the necessary SHA. The vendor-submodule pin is the source of truth in the meantime.
- Adoption of `bartz.Bart` (the high-level end-to-end BART class). Pytyche's two-forest backfitting MCMC drives per-iteration primitives; `Bart` is the wrong abstraction level. Future work might unify pytyche's MCMC with bartz's high-level interface but that is a substantive re-implementation, not a mechanical migration.
