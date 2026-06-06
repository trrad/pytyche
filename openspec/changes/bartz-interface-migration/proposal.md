## Why

Pytyche's BCF code imports per-function from internal bartz modules: `bartz.mcmcstep._step.step_trees`, `bartz.mcmcstep._step.step_error_cov_inv`, `bartz.mcmcstep.init`, `bartz.mcmcstep.make_p_nonterminal`, `bartz.grove.evaluate_forest`, `bartz.grove.traverse_forest`, `bartz.jaxext.truncated_normal_onesided`. These were convenience imports that worked when pytyche needed only the binary-arm scalar paths.

Two of those imports are from `bartz.mcmcstep._step` — a private submodule. The others are public (`bartz.mcmcstep`, `bartz.grove`, `bartz.jaxext` top-level). The private coupling is the immediate problem: future bartz refactors of `_step` break pytyche.

Pytyche's BCF kernels consume bartz at two different levels, and the private import only ever appeared at one of them:

- **continuous BCF** (`fit_continuous_bcf`) — drives a bartz `State` as the inference engine: `init` → `step_trees` → `step_error_cov_inv` each iteration. This is where the `_step` private import lived.
- **binary BCF** (`fit_binary_bcf`) — same: drives a bartz `State` via `step_trees`. Also imported from `_step`.
- **joint hurdle BCF** (`fit_joint_hurdle_bcf`) — does NOT drive a bartz State. It is a self-contained pytyche two-forest backfitting MCMC: home-rolled grow/prune proposals, a joint conversion+severity log-marginal acceptance, dual-leaf sampling, its own `tau_0` and latent-`z` draws. It uses bartz only as tree-array utilities (`init` as a scaffolding factory for `forest.{var_tree, split_tree, leaf_tree, leaf_indices, p_nonterminal}`, plus `traverse_forest` / `is_actual_leaf` / `is_leaves_parent` / `truncated_normal_onesided`). It never had a `_step` private import, and it calls no bartz step primitive at all.

So the substantive deliverable of this migration is narrow and lives entirely in the two scalar kernels: **route their `step_trees` / `step_error_cov_inv` imports through the public `bartz.mcmcstep` surface instead of the private `_step` submodule**, and pass explicit `outcome_type` on their `init` calls so the regime is encoded rather than implicit.

The hurdle kernel needs no migration of substance. For consistency and to document the corrected understanding in code, `_init_hurdle_forest` gains an explicit `outcome_type=OutcomeType.continuous` — encoding that this `init` call is a scalar-continuous tree-array scaffolding factory, not a model-level outcome encoding. (An earlier draft of this change assumed the hurdle init should switch to a mixed `(binary, continuous)` tuple so that `step_trees` / `step_error_cov_inv` would "dispatch on outcome_type" and thereby unblock multi-arm. That assumption was wrong: the hurdle path calls none of those primitives, reads none of the State's outcome fields, and a mixed init would change `forest.leaf_tree`'s shape and break the scaffolding extraction — see design.md. The downstream `multi-arm-joint-hurdle-bcf` change generalizes pytyche's own kernels with `jnp.linalg`; it does not consume a bartz mixed-outcome State.)

The migration is mechanical — the same fits produce outputs within `1e-3` per element of the pre-migration baseline. That's the verification gate before merging (Layer 2's existing tolerance; bit-exact is not achievable due to GPU XLA reduction non-associativity, see design.md).

The `bartz.Bart` class is a high-level end-to-end BART fit. Pytyche does NOT use `Bart` — its two-forest backfitting MCMC drives forest State per-iteration. This migration does NOT introduce `Bart` to pytyche; it stabilizes the per-iteration primitives pytyche already uses and switches them to outcome_type-aware versions.

## What Changes

**Vendor fork patches.**

- **NEW** `vendor/bartz/src/bartz/mcmcstep/__init__.py` re-exports `step_trees` and `step_error_cov_inv` from `bartz.mcmcstep._step`. The public surface becomes the canonical path; pytyche's private-import coupling goes away.

**Migrate pytyche's BCF imports + init() calls to outcome_type-aware versions.**

- **MODIFIED** `src/pytyche/bcf/continuous.py` — replace `from bartz.mcmcstep._step import step_trees, step_error_cov_inv` with `from bartz.mcmcstep import step_trees, step_error_cov_inv` (post-vendor-patch). Pass `outcome_type=OutcomeType.continuous` to `init()`. Behavioral fingerprints preserved within `1e-3`.
- **MODIFIED** `src/pytyche/bcf/binary.py` — same shape; `outcome_type=OutcomeType.binary`.
- **MODIFIED** `src/pytyche/bcf/hurdle/proposals.py` — add explicit `outcome_type=OutcomeType.continuous` to the `_init_hurdle_forest` `init()` call (provable no-op: `continuous` is already the default), with a comment documenting that this `init` is a scalar-continuous tree-array scaffolding factory. The hurdle kernel is otherwise unchanged — it calls no bartz step primitive and reads no State outcome field. `bartz.grove` imports (`traverse_forest`, `is_actual_leaf`, `is_leaves_parent`) are already public; no change.
- **MODIFIED (verify-only)** `src/pytyche/bcf/hurdle/model.py` — no State-consumption change (the hurdle path never consumed bartz step primitives). Confirm `bartz.jaxext.truncated_normal_onesided` is still public top-level. No code change expected beyond that confirmation.
- **MODIFIED (verify-only)** `src/pytyche/bcf/hurdle/compose.py` — has no direct bartz import (it composes `fit_binary_bcf` + `fit_continuous_bcf`); confirm and move on. No change expected.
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

- `bcf-public-api`: the existing locked spec. This change adds one operational requirement covering the bartz-interface contract pytyche consumes, pinning the two-level split honestly: the scalar kernels (`fit_continuous_bcf`, `fit_binary_bcf`) drive a bartz State via the per-step primitives consumed through the public `bartz.mcmcstep` surface (not the `_step` private path) with explicit `outcome_type`; the joint hurdle kernel uses bartz only as tree-array utilities and home-rolls its inference. Existing behavioral requirements (function signatures, fingerprints within 1e-3, sampling correctness) are unchanged; the operational requirement is added so future readers understand exactly what bartz surface pytyche is committing to at each level.

## Documentation Impact

This change touches modules on the documented public surface (`src/pytyche/bcf/continuous.py`, `src/pytyche/bcf/binary.py`, `src/pytyche/bcf/hurdle/compose.py`) but does not change their public behavior at binary-arm. Docstring sweeps verify that any `bartz.X` references in docstrings still match the migrated import paths.

- docs/reference/pytyche.bcf.continuous.md: unchanged-confirmed — internal refactor; public function signatures and behavior preserved within tolerance; autodoc output unchanged.
- docs/reference/pytyche.bcf.binary.md: unchanged-confirmed — same as above.
- docs/reference/pytyche.bcf.hurdle.compose.md: unchanged-confirmed — same as above.
- docs/concepts/bartz-bcf-gpu-plan.md: retire — this is a historical point-in-time exploration/plan whose body envisioned the hurdle path calling `step_trees` twice per iteration; the shipped joint hurdle diverged (home-rolled). Rather than rewrite the planning history, it is moved to `docs/scratch/bartz-bcf-gpu-plan.md` (off the doc site) with a historical banner and dropped from the `docs/concepts/index.md` toctree.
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

- `vendor/bartz` submodule SHA: stays at the current pin on `feat/hurdle-bcf-nonlocal-mh-moves` for the duration of this change. The bartz primitives this migration needs are already at that pin: `bartz.OutcomeType` (exported from `src/bartz/__init__.py`), the per-step primitives `step_trees` / `step_error_cov_inv` (in `src/bartz/mcmcstep/_step.py` — re-exported to the public surface via this change's vendor patch), and the public tree-array utilities the hurdle kernel uses (`grove.traverse_forest`, `grove.is_actual_leaf`, `grove.is_leaves_parent`, `jaxext.truncated_normal_onesided`). (The bartz mixed binary-continuous machinery at `_state.py` / `_step.py` is NOT used by this change and is NOT a dependency of `multi-arm-joint-hurdle-bcf` either — see that change's corrected dependency note.)
- `pyproject.toml` `bartz>=0.8.0` lower bound may need a version bump once the local SHA is published as a tagged release; held until publishing.

**Out of scope.**

- Multi-arm joint hurdle BCF (covered by the follow-up `multi-arm-joint-hurdle-bcf` change). This change does NOT open a bartz multivariate-State seam for multi-arm — there is no such seam in the hurdle path. Multi-arm generalizes pytyche's own hurdle kernels (`_compute_basis`, `lml.py` sufficient-stats, `_hurdle_step_forest` Stages 1b+2) to K≥3 using `jnp.linalg`; its only optional bartz touchpoint is the Wishart-Bartlett precision sampler. This migration is not a functional prerequisite for that work.
- The L1 sequential experiment API (covered by `sequential-experiment-api`).
- bartz upstream contributions or new bartz feature work upstream. This change makes a small vendor-fork patch (re-exporting `step_trees` + `step_error_cov_inv` from public `bartz.mcmcstep`) and consumes the existing bartz multivariate path; nothing else.
- `pyproject.toml` version-bound bumps until the bartz fork tags a release that pins the necessary SHA. The vendor-submodule pin is the source of truth in the meantime.
- Adoption of `bartz.Bart` (the high-level end-to-end BART class). Pytyche's two-forest backfitting MCMC drives per-iteration primitives; `Bart` is the wrong abstraction level. Future work might unify pytyche's MCMC with bartz's high-level interface but that is a substantive re-implementation, not a mechanical migration.
