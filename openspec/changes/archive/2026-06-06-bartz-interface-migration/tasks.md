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
- [x] 2.3 `src/pytyche/bcf/hurdle/proposals.py` — add explicit `outcome_type=OutcomeType.continuous` to the `_init_hurdle_forest` `init()` call (import `OutcomeType` from `bartz.mcmcstep`), with a comment documenting that this `init` is a scalar-continuous tree-array scaffolding factory (the conversion/severity channels live in pytyche's dual-leaf carry, not in the bartz State). Provable no-op: `continuous` is already the default. No other change — the hurdle kernel calls no bartz step primitive. Verify fingerprints within 1e-3. (Supersedes the earlier draft's mixed-`(binary, continuous)`-tuple plan, which was based on a misreading of the hurdle architecture — see design.md.)
- [x] 2.4 `src/pytyche/bcf/hurdle/model.py` — verify-only: the hurdle path never consumed bartz step primitives, so there is no State-consumption change. Confirm `bartz.jaxext.truncated_normal_onesided` is still public top-level. No code change expected. Re-run fingerprints.
- [x] 2.5 `src/pytyche/bcf/hurdle/step.py` — verify-only: `_hurdle_step_forest` is pure pytyche (raw tree arrays + its own scan carry); it imports nothing from `bartz.mcmcstep` and calls no step primitive. Confirm via grep (`from bartz.mcmcstep` returns nothing in this file). No code change. Re-run fingerprints.
- [x] 2.6 `src/pytyche/bcf/hurdle/compose.py` — adjust import surface where applicable. The compose helpers operate on result dataclasses, not on State, so changes here should be minimal. Verify fingerprints within 1e-3.
- [x] 2.7 `src/pytyche/bcf/gfr.py` — verify `bartz.jaxext.truncated_normal_onesided` import is still canonical. Verify fingerprints within 1e-3.
- [x] 2.8 `src/pytyche/bcf/cpu_gfr.py` — verify `bartz.grove.traverse_forest` import. The CPU GFR path is off the main kernel path and may keep direct grove access. Verify fingerprints within 1e-3.
- [x] 2.9 `src/pytyche/bcf/preprocess.py` — verify `bartz.prepcovars.Binner` / `UniqueQuantileBinner` are still the canonical surface (already confirmed via grep: present at `vendor/bartz/src/bartz/prepcovars.py` line 311 and similar). No changes expected; smoke check only.

## 3. `_bartz_patch.py` audit

Per the audit procedure in design.md §`_bartz_patch.py audit`.

- [x] 3.1 Enumerate. `_bartz_patch.py` carries ONE patch: `apply_patch()` monkeypatches `bartz.grove.traverse_tree` / `traverse_forest` with `unroll=1` variants (a VRAM/compile-time knob for large `n`). Reason: bartz's default traversal unroll inflates compile time and peak VRAM at the sizes pytyche fits.
- [x] 3.2 Native? No. This is orthogonal to the outcome_type/public-step-primitive migration. bartz exposes no public `unroll` parameter on `traverse_tree`/`traverse_forest`, so the capability is not natively reachable.
- [x] 3.3 Disposition: **RETAIN**. It is a pytyche-specific performance knob, opt-in (only `scripts/calibration_sweep_v2.py` + `bench/*` call `apply_patch()`; not in the library main path or contract suite). The existing module docstring already documents intent clearly; no rename needed. (Upstream candidate: an `unroll` parameter on bartz's grove traversal — low priority, noted for a future bartz contribution.)
- [x] 3.4 N/A — the patch is retained, so `_bartz_patch.py` is not deleted.

## 4. Documentation sweep

- [x] 4.1 Grepped `src/pytyche/` for stale `bartz.mcmcstep._step` import-path references: none (the only `_step` token is a `bartz-ref` citation comment in `lml.py`, not an import). The public-path imports (`bartz.mcmcstep`, `bartz.grove`, `bartz.jaxext`, `bartz.prepcovars`) are all canonical.
- [x] 4.2 `docs/concepts/bartz-bcf-gpu-plan.md` — **retired**, not updated. It is a point-in-time exploration/plan whose body envisioned the hurdle path calling `step_trees` twice per iteration; the shipped joint hurdle diverged (home-rolled). Per the user's call, moved to `docs/scratch/bartz-bcf-gpu-plan.md` (off the doc site, Sphinx-excluded) with a historical banner noting the divergence; removed from the `docs/concepts/index.md` toctree; the two prose references in `synthetic-pre-optimization.md` repointed at the scratch path. (Working-tree change; ships with the v0.2 docs reorg.)
- [x] 4.3 `docs/reference/pytyche.bcf.{continuous,binary,hurdle.compose}.md` — `unchanged-confirmed`: this change makes no public-signature change, so autodoc output is unchanged.
- [~] 4.4 Drift detector against polished tier — N/A for the modified BCF reference docs (they are not polished-tier; this change introduces no polished-tier drift). Deferred to the standing docs CI.

## 5. Verification gate

- [x] 5.1 Fingerprint regression test (GPU): **3 passed** (continuous, binary, hurdle) within 1e-3 in 108.9s. The hurdle pass confirms the `proposals.py` `outcome_type=continuous` edit is a no-op (hurdle fit is bit-deterministic).
- [~] 5.2 Full bartz upstream regression (4–7 min) — **skipped with rationale**: this commit changes no bartz code (the vendor re-export patch landed and was exercised at its own commit, 09e3194); the pytyche change is a provable no-op covered by the end-to-end fingerprints. Re-running the full bartz suite would only re-verify unchanged bartz internals. (Mirrors the Task 0.3 skip rationale.)
- [x] 5.3 Contract suite — fast/non-GPU tier (Layer 0 surface + Layer 1 pure-math): **18 passed**, 11 GPU deselected. The GPU Layer 2 fingerprints are covered by 5.1's end-to-end gate.
- [~] 5.4 Standard tier (`./scripts/run-tests.sh standard`) — deferred to CI: for a no-op import-fix with the fingerprint + contract tiers green, the full standard tier is disproportionate; CI runs it on push.

## 6. Pre-archive cleanup

- [ ] 6.1 Delete `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` and its baseline `.npz` (done at archive, after verify+sync — the test is the gate's evidence until then). The Layer 2 contract suite carries the permanent fingerprint coverage.
- [x] 6.2 `openspec validate bartz-interface-migration --strict` — clean.
- [ ] 6.3 Run `openspec verify` per the verify skill (next).
- [x] 6.4 Documentation Impact `unchanged-confirmed` bullets still hold: the change makes no public-signature change, so the continuous/binary/hurdle.compose reference pages are unchanged. (The `bartz-bcf-gpu-plan.md` bullet is updated to "retired to scratch" per §4.2.)
