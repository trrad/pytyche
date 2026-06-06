## 0. Vendor fork patches

Bartz's per-step primitives (`step_trees`, `step_error_cov_inv`) are defined in the private `bartz.mcmcstep._step` submodule but are stable enough that pytyche has been consuming them directly. This change re-exports them from the public `bartz.mcmcstep` package so pytyche imports through a stable surface.

- [x] 0.1 Edit `vendor/bartz/src/bartz/mcmcstep/__init__.py` to add `step_trees` and `step_error_cov_inv` to the imports from `bartz.mcmcstep._step` (alongside the existing `step` import).
- [x] 0.2 Verify `python -c "from bartz.mcmcstep import step_trees, step_error_cov_inv"` succeeds in the bartz repo.
- [~] 0.3 ~~Run the bartz upstream regression suite~~ — skipped with rationale: the change is `__init__.py`-only with no function bodies modified, so behavior cannot change. Pytyche-side fingerprint test (Task 1.4, passing) validates the BCF consumer path. The bartz upstream suite would only catch hypothetical accidental collision in the public surface, implausible for an additive re-export.
- [x] 0.4 Commit the vendor-fork patch as a single commit in `vendor/bartz/`. The submodule SHA on the pytyche side advances to point at the patched commit.

## 1. Pre-migration baseline capture

- [x] 1.1 Identify the pinned fingerprint scenarios from `tests/test_bcf/test_contract.py` Layer 2 that cover `fit_continuous_bcf`, `fit_binary_bcf`, and `fit_joint_hurdle_bcf` at the small seeded sizes used in regression
- [x] 1.2 Write `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` that runs each of those fits and serializes every output array on each result dataclass to a baseline `.npz` archive at `tests/test_bcf/baselines/bartz_migration_pre.npz`. Tolerance gate: per-element `rtol=atol=1e-3` (matching Layer 2; bit-exact is unachievable due to XLA GPU reduction non-associativity — see spec/design).
- [x] 1.3 Run the test once on the pre-migration code to populate the baseline; commit the baseline `.npz` alongside the test
- [x] 1.4 Verify the test passes (it should — it's running against the pre-migration code and snapshotting itself)

## 2. Migrate BCF kernel imports + init() calls

Each subtask migrates one module: switch `_step` private imports to the public `bartz.mcmcstep` path (post-vendor-patch), and where applicable pass explicit `outcome_type` to `init()` calls. After each subtask completes, run the fingerprint regression test (Task 1) and the four-layer contract suite (`tests/test_bcf/test_contract.py`) to verify no behavior change outside the 1e-3 tolerance band.

- [x] 2.1 `src/pytyche/bcf/continuous.py` — replaced `from bartz.mcmcstep._step import step_trees, step_error_cov_inv` with `from bartz.mcmcstep import step_trees, step_error_cov_inv`. Added `OutcomeType` to the same import line. Pass `outcome_type=OutcomeType.continuous` to every `bartz.mcmcstep.init(...)` call in `_init_mu_forest` and `_init_tau_forest`. Fingerprint passes within 1e-3.
- [x] 2.2 `src/pytyche/bcf/binary.py` — same migration. Note: pytyche's binary BCF passes float32 latent z to bartz (continuous-on-latent-z semantics; the probit step lives in pytyche's custom loop), so the bartz outcome_type is `OutcomeType.continuous` here too, NOT `OutcomeType.binary`. `OutcomeType.binary` in bartz requires bool y AND locks out `error_scale`; pytyche needs `error_scale=1/|basis|` on the tau forest for the adaptive-coding sufficient statistics. Pass `outcome_type=OutcomeType.continuous` explicitly. Fingerprint passes within 1e-3.
- [ ] 2.3 `src/pytyche/bcf/hurdle/proposals.py` — switch the `_init_hurdle_forest` `init()` call from two scalar inits (one for binary conversion, one for continuous severity) to one mixed `init(outcome_type=(OutcomeType.binary, OutcomeType.continuous), ...)` returning a multivariate-capable State. The shared-topology dual-forest structure stays; only the State construction changes. Update `bartz.grove` / `bartz.mcmcstep` import surface for any other migrated names. Verify fingerprints within 1e-3.
- [ ] 2.4 `src/pytyche/bcf/hurdle/model.py` — consume the multivariate-capable State from the updated `_init_hurdle_forest`. Verify the `truncated_normal_onesided` import path (`bartz.jaxext.truncated_normal_onesided`) is still public top-level. Verify fingerprints within 1e-3.
- [ ] 2.5 `src/pytyche/bcf/hurdle/step.py` — consume the multivariate-capable State in `_hurdle_step_forest` per-step updates. `step_trees` and `step_error_cov_inv` now dispatch on the State's `outcome_type` (multivariate at hurdle, scalar at continuous/binary). Verify fingerprints within 1e-3.
- [ ] 2.6 `src/pytyche/bcf/hurdle/compose.py` — adjust import surface where applicable. The compose helpers operate on result dataclasses, not on State, so changes here should be minimal. Verify fingerprints within 1e-3.
- [ ] 2.7 `src/pytyche/bcf/gfr.py` — verify `bartz.jaxext.truncated_normal_onesided` import is still canonical. Verify fingerprints within 1e-3.
- [ ] 2.8 `src/pytyche/bcf/cpu_gfr.py` — verify `bartz.grove.traverse_forest` import. The CPU GFR path is off the main kernel path and may keep direct grove access. Verify fingerprints within 1e-3.
- [ ] 2.9 `src/pytyche/bcf/preprocess.py` — verify `bartz.prepcovars.Binner` / `UniqueQuantileBinner` are still the canonical surface (already confirmed via grep: present at `vendor/bartz/src/bartz/prepcovars.py` line 311 and similar). No changes expected; smoke check only.

## 3. `_bartz_patch.py` audit

Per the audit procedure in design.md §`_bartz_patch.py audit`.

- [ ] 3.1 Enumerate every patch in `src/pytyche/bcf/_bartz_patch.py`. For each, note the bartz internal it patches and the pytyche-side reason.
- [ ] 3.2 For each patch, check whether the now-public per-step primitives (`step_trees`, `step_error_cov_inv`) or the outcome_type-aware State machinery expose the capability natively.
- [ ] 3.3 Per patch, decide: remove (capability native), retain (pytyche-specific), or propose-for-upstream (general but pytyche-blocked). Record the disposition inline as a comment alongside the retained patches.
- [ ] 3.4 If `_bartz_patch.py` becomes empty, delete it and remove its import from the BCF modules that consume it. Verify the contract test suite still passes.

## 4. Documentation sweep

- [ ] 4.1 Grep `docs/` and `src/pytyche/bcf/**/*.py` docstrings for `bartz.mcmcstep._step`, `bartz.mcmcstep.init`, `bartz.grove.evaluate_forest`, `bartz.grove.traverse_forest`, and `bartz.jaxext.truncated_normal_onesided` references. Update each to the migrated import path (the `_step` references go to `bartz.mcmcstep`; the rest stay if already public).
- [ ] 4.2 `docs/concepts/bartz-bcf-gpu-plan.md` — update concept doc to describe the BCF kernels in terms of outcome_type-aware `init(...)` + the public per-step primitives, not the per-function private imports. Note that `bartz.Bart` is NOT used by pytyche (pytyche has its own two-forest backfitting MCMC; Bart is end-to-end). Bump `last-human-review` to the date of this change archive.
- [ ] 4.3 `docs/reference/pytyche.bcf.continuous.md`, `binary.md`, `hurdle.compose.md` — verify autodoc renders unchanged; confirm `unchanged-confirmed` for each in the proposal's Documentation Impact bullets.
- [ ] 4.4 Run the docs drift detector against the polished tier; verify no warnings for the modified BCF modules.

## 5. Verification gate

- [ ] 5.1 Run the post-migration fingerprint regression test (`tests/test_bcf/test_bartz_interface_migration_fingerprint.py`). Every output array must match the pre-migration baseline within `1e-3` per element.
- [ ] 5.2 Run the full bartz regression test suite (the 4–7 minute one per CLAUDE.md). Verify no regression on the joint hurdle BCF path.
- [ ] 5.3 Run the four-layer contract suite (`tests/test_bcf/test_contract.py`). Verify all 4 layers pass.
- [ ] 5.4 Run the standard-tier test suite (`./scripts/run-tests.sh standard`). Verify no regression outside the BCF kernels.

## 6. Pre-archive cleanup

- [ ] 6.1 Delete `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` and its baseline `.npz`. These existed only to gate the migration commit; the four-layer contract suite carries the permanent fingerprint coverage.
- [ ] 6.2 Run `openspec validate bartz-interface-migration` and confirm clean
- [ ] 6.3 Run `openspec verify` per the verify skill
- [ ] 6.4 Confirm Documentation Impact's `unchanged-confirmed` bullets in the proposal still hold post-migration
