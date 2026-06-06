## 1. Pre-migration baseline capture

- [x] 1.1 Identify the pinned fingerprint scenarios from `tests/test_bcf/test_contract.py` Layer 2 that cover `fit_continuous_bcf`, `fit_binary_bcf`, and `fit_joint_hurdle_bcf` at the small seeded sizes used in regression
- [x] 1.2 Write `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` that runs each of those fits and serializes every output array on each result dataclass to a baseline `.npz` archive at `tests/test_bcf/baselines/bartz_migration_pre.npz`. Tolerance gate: per-element `rtol=atol=1e-3` (matching Layer 2; bit-exact is unachievable due to XLA GPU reduction non-associativity — see spec/design).
- [x] 1.3 Run the test once on the pre-migration code to populate the baseline; commit the baseline `.npz` alongside the test
- [x] 1.4 Verify the test passes (it should — it's running against the pre-migration code and snapshotting itself)

## 2. Migrate BCF kernel imports

Each subtask migrates one module from per-function bartz imports to the enum-based `Bart` / `OutcomeType` / `PredictKind` interface. After each subtask completes, run the fingerprint regression test (Task 1) and the four-layer contract suite (`tests/test_bcf/test_contract.py`) to verify no behavior change.

- [ ] 2.1 `src/pytyche/bcf/continuous.py` — migrate `step_trees` + `init` + `make_p_nonterminal` + `evaluate_forest` imports to `bartz.Bart(outcome_type=OutcomeType.continuous, ...)` + `Bart.predict(..., kind=PredictKind.latent_samples)` (or `mean` per regime). Verify fingerprints.
- [ ] 2.2 `src/pytyche/bcf/binary.py` — same migration; `outcome_type=OutcomeType.binary`. Verify fingerprints.
- [ ] 2.3 `src/pytyche/bcf/hurdle/model.py` — migrate conversion + severity channel construction to `Bart(outcome_type=(OutcomeType.binary, OutcomeType.continuous), ...)`. Migrate `truncated_normal_onesided` import (verify it's still public top-level on bartz). Verify fingerprints.
- [ ] 2.4 `src/pytyche/bcf/hurdle/proposals.py` — migrate `bartz.grove` and `bartz.mcmcstep` imports. Verify fingerprints.
- [ ] 2.5 `src/pytyche/bcf/hurdle/compose.py` — adjust import surface to match the new module structure where applicable. Verify fingerprints.
- [ ] 2.6 `src/pytyche/bcf/gfr.py` — migrate `bartz.jaxext.truncated_normal_onesided`. Verify fingerprints.
- [ ] 2.7 `src/pytyche/bcf/cpu_gfr.py` — migrate `bartz.grove.traverse_forest`. Note: the CPU GFR path may keep direct grove access since it's not on the kernel main path; decide per inspection. Verify fingerprints.
- [ ] 2.8 `src/pytyche/bcf/preprocess.py` — verify `bartz.prepcovars` exports (`Binner`, `UniqueQuantileBinner`) are still the canonical surface. Update imports if names changed. Verify fingerprints.

## 3. `_bartz_patch.py` audit

Per the audit procedure in design.md §`_bartz_patch.py audit`.

- [ ] 3.1 Enumerate every patch in `src/pytyche/bcf/_bartz_patch.py`. For each, note the bartz internal it patches and the pytyche-side reason
- [ ] 3.2 For each patch, check whether the enum-based `Bart` interface now exposes the capability natively
- [ ] 3.3 Per patch, decide: remove (capability native), retain (pytyche-specific), or propose-for-upstream (general but pytyche-blocked). Record the disposition inline as a comment alongside the retained patches.
- [ ] 3.4 If `_bartz_patch.py` becomes empty, delete it and remove its import from the BCF modules that consume it. Verify the contract test suite still passes.

## 4. Documentation sweep

- [ ] 4.1 Grep `docs/` and `src/pytyche/bcf/**/*.py` docstrings for `bartz.mcmcstep._step`, `bartz.mcmcstep.init`, `bartz.grove.evaluate_forest`, `bartz.grove.traverse_forest`, and `bartz.jaxext.truncated_normal_onesided` references. Update each to the migrated import path.
- [ ] 4.2 `docs/concepts/bartz-bcf-gpu-plan.md` — update concept doc to describe the BCF kernels in terms of `Bart(outcome_type=...)` consumption rather than per-function imports. Bump `last-human-review` to the date of this change archive.
- [ ] 4.3 `docs/reference/pytyche.bcf.continuous.md`, `binary.md`, `hurdle.compose.md` — verify autodoc renders unchanged; confirm `unchanged-confirmed` for each in the proposal's Documentation Impact bullets.
- [ ] 4.4 Run the docs drift detector against the polished tier; verify no warnings for the modified BCF modules.

## 5. Verification gate

- [ ] 5.1 Run the post-migration fingerprint regression test (`tests/test_bcf/test_bartz_interface_migration_fingerprint.py`). Every output array must match the pre-migration baseline within `1e-3` per element.
- [ ] 5.2 Run the full bartz regression test suite (the 4–7 minute one per CLAUDE.md). Verify no regression on the joint hurdle BCF path.
- [ ] 5.3 Run the four-layer contract suite (`tests/test_bcf/test_contract.py`). Verify all 4 layers pass.
- [ ] 5.4 Run the standard-tier test suite (`./scripts/run-tests.sh standard`). Verify no regression outside the BCF kernels.

## 6. Pre-archive cleanup

- [ ] 6.1 Delete `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` and its baseline JSON. These existed only to gate the migration commit; the four-layer contract suite carries the permanent fingerprint coverage.
- [ ] 6.2 Run `openspec validate bartz-interface-migration` and confirm clean
- [ ] 6.3 Run `openspec verify` per the verify skill
- [ ] 6.4 Confirm Documentation Impact's `unchanged-confirmed` bullets in the proposal still hold post-migration
