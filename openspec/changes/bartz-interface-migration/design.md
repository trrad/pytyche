## Why this design

Pytyche's BCF code grew up consuming bartz internals because bartz was small enough that its public surface hadn't stabilized and pytyche needed primitives directly. Bartz has since stabilized around an enum-based public interface with `Bart`, `OutcomeType`, and `PredictKind` as the canonical entry points. The internals pytyche has been calling (`bartz.mcmcstep._step.step_trees`, `bartz.mcmcstep.init`, `bartz.grove.evaluate_forest`, etc.) are not part of bartz's documented surface; bartz is free to refactor them at any release.

Two consequences this change addresses:

1. **Multi-arm joint hurdle BCF needs the mixed-outcome code path.** The multivariate continuous + multivariate binary + mixed binary-continuous primitives in bartz are reached through `Bart(outcome_type='mixed')` or `Bart(outcome_type=['binary', 'continuous'])`. They are NOT reached via the per-function imports pytyche currently uses. The follow-up `multi-arm-joint-hurdle-bcf` change cannot proceed against the current import style; the migration is a hard prerequisite.

2. **Pytyche is consuming bartz internals.** The per-function imports tie pytyche to bartz commits that touch internal modules — a non-public coupling that breaks on bartz upgrades the maintainer would normally consider safe. Migrating moves pytyche onto the documented surface.

The migration is mechanical and the behavior contract is "identical-within-1e-3 at binary-arm" — matching Layer 2's existing tolerance. That contract is enforceable by a fingerprint test that runs both pre- and post-migration on the same seed + config + data. If the migrated code path produces outputs outside the 1e-3 band, the migration has introduced a behavioral change and must be rolled back to investigate.

Why not bit-identical? The continuous and binary fits invoke XLA reductions (`evaluate_forest(..., sum_batch_axis=0)`) that are not bit-deterministic on GPU run-to-run — floating-point addition isn't associative, and XLA may reorder the reduction tree across runs. The hurdle fit IS bit-deterministic (its custom dual-forest kernel uses scan-based reductions), but using a uniform tolerance gate across all three fits is simpler than a per-fit policy. The 1e-3 tolerance matches Layer 2; it's tight enough to catch real behavioral drift, loose enough to absorb XLA's run-to-run jitter.

## Interface mapping

The per-function bartz API pytyche currently uses, mapped to the enum-based replacement:

| Current pytyche import                                | Bartz interface to migrate to                                  |
| ----------------------------------------------------- | -------------------------------------------------------------- |
| `from bartz.mcmcstep._step import step_trees`        | construct `bartz.Bart(..., outcome_type=...)`; drive via its public method surface |
| `from bartz.mcmcstep import init`                     | absorbed into `Bart.__init__`                                  |
| `from bartz.mcmcstep import make_p_nonterminal`       | still public top-level; remains as `bartz.make_p_nonterminal` if needed standalone, else absorbed into `Bart` construction |
| `from bartz.grove import evaluate_forest`             | `Bart.predict(x_test, kind=PredictKind.mean)` or `kind=PredictKind.latent_samples` |
| `from bartz.grove import traverse_forest`             | `bartz.grove.traverse_forest` remains importable but consumed via `Bart` where possible; CPU GFR path may keep direct grove access since it isn't part of the kernel main path |
| `from bartz.jaxext import truncated_normal_onesided`  | retained as documented public top-level; no rename, but verify it's exported from `bartz.__init__` |

The mapping is a guide, not a rule. Each pytyche module needs a per-call inspection: some currently-imported helpers are still public top-level bartz names and stay as-is; others get absorbed into `Bart` construction; a small set may need bartz-side patches if a pytyche-specific consumption pattern doesn't have a direct replacement. The `_bartz_patch.py` audit (Tasks §3) catalogs these and decides per-patch whether they're still needed.

## Outcome-type encoding

Pytyche's BCF kernels operate at three regimes today, each of which maps to a specific `outcome_type` construction in the new interface:

| Pytyche regime                                | bartz outcome_type                                              |
| --------------------------------------------- | -------------------------------------------------------------- |
| Continuous BCF (`fit_continuous_bcf`)         | `OutcomeType.continuous`                                       |
| Binary BCF (`fit_binary_bcf`)                 | `OutcomeType.binary`                                           |
| Joint hurdle BCF (`fit_joint_hurdle_bcf`)     | `(OutcomeType.binary, OutcomeType.continuous)` per-component tuple — the conversion channel is probit-link binary; the severity channel is continuous on log-revenue |

The joint hurdle BCF case is the load-bearing one for this change. The follow-up `multi-arm-joint-hurdle-bcf` change extends the joint hurdle BCF to multi-arm by adopting the multivariate `Bart` machinery — which is only reachable when the migration has landed.

## Fingerprint preservation: the verification gate

A migration that changes behavior is unsafe. The verification gate is a fingerprint regression test introduced specifically for this change.

The test:

1. Captures pinned outputs of `fit_continuous_bcf`, `fit_binary_bcf`, and `fit_joint_hurdle_bcf` on a small seeded synthetic dataset at change-start, BEFORE the migration is applied. These are pinned snapshots of every output array on each result dataclass.
2. After the migration is applied, the same fits run with the same seeds and configs. Every output must match the snapshot within `1e-3` per element (`numpy.testing.assert_allclose(rtol=1e-3, atol=1e-3)`).
3. If any element falls outside the 1e-3 band, the migration has introduced a behavioral change. The investigator either (a) reverts the change and identifies the source, or (b) decides the change is acceptable and updates the snapshot with a documented rationale (which then makes this no longer a mechanical migration).

The test lives at `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` during the change and is REMOVED when the change archives. It exists to gate the migration commit, not as a permanent fixture.

The four-layer contract suite (`tests/test_bcf/test_contract.py`) continues to pass without modification at every step. Layer 2 (fingerprints) and Layer 3 (invariants) already cover the canonical behaviors; this change's gating test is a stricter pre/post snapshot for the migration commit specifically.

## `_bartz_patch.py` audit

`src/pytyche/bcf/_bartz_patch.py` exists because pytyche has historically needed to monkey-patch bartz behavior for cases where bartz's public surface didn't yet expose what pytyche needed. With the enum-based interface, some of these patches may be unnecessary.

The audit, performed as part of this change's task list:

1. Enumerate each patch and the bartz internal it patches.
2. For each, check whether the new enum-based `Bart` surface exposes the same capability natively.
3. Where the capability is natively exposed, remove the patch and migrate consumers to the native API.
4. Where the capability remains pytyche-specific, document the rationale and either (a) keep the patch with a clearer name + docstring, or (b) propose the capability for upstream bartz contribution under a follow-up.

The audit's outcome is documented in tasks §4 with a per-patch disposition.

## What this change does NOT do

- **Multi-arm.** No K-arm extension. The migrated continuous + binary + joint hurdle paths still operate at K = 2 (binary Z). Multi-arm extension is the follow-up `multi-arm-joint-hurdle-bcf` change.
- **bartz upstream contribution.** No bartz-side changes. The bartz submodule pin stays where it is; the interface contract this change consumes is what's already at the pinned SHA.
- **bartz version bump in pyproject.toml.** The PyPI lower bound `bartz>=0.8.0` stays as-is. A version bump comes when the bartz fork tags a release pinning the SHA; until then, the vendor submodule is the source of truth.
- **Public API signature changes.** `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, `fit_joint_hurdle_bcf`, `compute_channel_correction`, `GPUBCFConfig`, the three result dataclasses — all unchanged.

## Dependencies and ordering

This change has no upstream dependencies in the pytyche openspec system. It depends only on the bartz submodule being at `feat/hurdle-bcf-nonlocal-mh-moves` with the verified mixed binary-continuous primitives.

Downstream changes that depend on this:

- `multi-arm-joint-hurdle-bcf` — extends the joint hurdle BCF to K-arm using bartz's multivariate code path, which is only reachable through the enum-based `Bart(outcome_type=...)` surface this change adopts
- `sequential-experiment-api` — transitively depends on this change via `multi-arm-joint-hurdle-bcf`
