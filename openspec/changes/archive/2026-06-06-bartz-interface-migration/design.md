## Why this design

Pytyche's BCF code grew up consuming bartz internals because bartz was small enough that its public surface hadn't stabilized and pytyche needed primitives directly. Two of those imports — `step_trees` and `step_error_cov_inv` — came from the private `bartz.mcmcstep._step` submodule. Bartz has since stabilized `bartz.OutcomeType` and the `outcome_type` parameter on `bartz.mcmcstep.init`, so the regime can be encoded explicitly instead of relying on the implicit-scalar default.

The single consequence this change addresses:

**The private `_step` import coupling.** Pytyche's two scalar kernels (`continuous.py`, `binary.py`) drive a bartz `State` as the inference engine and imported `step_trees` / `step_error_cov_inv` from the private `_step` submodule. The vendor fork patches `bartz.mcmcstep.__init__.py` to re-export these from the public package; the scalar kernels switch to the public path. Those two kernels also gain an explicit `outcome_type` kwarg on their `init` calls so the regime is encoded, not implicit. Future bartz refactors of `_step` no longer break pytyche.

**What this change is NOT (a correction to an earlier draft).** An earlier draft framed this migration as a multi-arm prerequisite: switch the joint hurdle `init` to a mixed `(OutcomeType.binary, OutcomeType.continuous)` tuple so `step_trees` / `step_error_cov_inv` "dispatch on outcome_type," giving multi-arm a path to the multivariate precision updates. Reading the code disproves that:

- The joint hurdle kernel (`hurdle/proposals.py`, `hurdle/step.py`, `hurdle/model.py`, `lml.py`) calls **no** bartz step primitive — not `step_trees`, not `step_error_cov_inv`, not `step_z`. It home-rolls the entire MCMC: grow/prune proposals, the joint conversion+severity log-marginal acceptance, dual-leaf sampling, the `tau_0` precision draw, the Albert–Chib latent-`z` draw. There is no dispatch boundary for a mixed State to feed.
- `_init_hurdle_forest` calls bartz `init` **once per forest** (mu, then tau) as a tree-array scaffolding factory; it reads only `forest.{var_tree, split_tree, leaf_tree, leaf_indices, p_nonterminal}` and none of the State's outcome fields. (The earlier draft's "two scalar inits = binary conversion + continuous severity" was a misread: the two calls are the mu and tau forests; the conversion/severity split lives in pytyche's dual-leaf carry.)
- A mixed init would actively break the scaffolding: in multivariate mode `forest.leaf_tree` gains a `k` axis (`_state.py:166-169`), so `jnp.zeros_like(forest.leaf_tree)` — which mints `alpha_trees`/`beta_trees` — would carry a spurious channel axis. Pure friction, for State fields nobody reads.

So the hurdle kernel needs no substantive migration. For consistency and to encode the corrected understanding in code, `_init_hurdle_forest` gains an explicit `outcome_type=OutcomeType.continuous` (a provable no-op — `continuous` is already the default) documenting that this `init` is a scalar-continuous scaffolding factory. The downstream `multi-arm-joint-hurdle-bcf` change generalizes pytyche's own kernels to K≥3 with `jnp.linalg`; it does not consume a bartz mixed-outcome State, and it does not depend on this migration landing first.

The `bartz.Bart` class is a high-level end-to-end BART fit. Pytyche does NOT use `Bart` — its two-forest backfitting MCMC drives forest State per-iteration with interleaved mu / tau / sigma² updates, which `Bart`'s end-to-end interface does not expose. This change keeps pytyche's per-iteration pattern; it changes the State construction (explicit `outcome_type`) and the import paths (`bartz.mcmcstep` instead of `bartz.mcmcstep._step`), not the MCMC structure.

The migration is mechanical at binary-arm. The behavior contract is "identical-within-1e-3" — matching Layer 2's existing tolerance. That contract is enforceable by a fingerprint test that runs both pre- and post-migration on the same seed + config + data. If the migrated code path produces outputs outside the 1e-3 band, the migration has introduced a behavioral change and must be rolled back to investigate.

Why not bit-identical? The continuous and binary fits invoke XLA reductions (`evaluate_forest(..., sum_batch_axis=0)`) that are not bit-deterministic on GPU run-to-run — floating-point addition isn't associative, and XLA may reorder the reduction tree across runs. The hurdle fit IS bit-deterministic (its custom dual-forest kernel uses scan-based reductions), but using a uniform tolerance gate across all three fits is simpler than a per-fit policy. The 1e-3 tolerance matches Layer 2; it's tight enough to catch real behavioral drift, loose enough to absorb XLA's run-to-run jitter.

## Vendor fork patches

The single vendor-side edit is to `vendor/bartz/src/bartz/mcmcstep/__init__.py`:

Before (current `__init__.py`):

```python
from bartz.mcmcstep._step import step
```

After:

```python
from bartz.mcmcstep._step import step, step_trees, step_error_cov_inv
```

Both names are existing public-callable functions in `_step.py` (line 102 for `step_trees`, line 2365 for `step_error_cov_inv`); the patch just exposes them through the public package's `__init__`. The patch is small, self-contained, and verifiable by the bartz upstream regression suite per Task 0.3.

The patch is committed in `vendor/bartz/` and the pytyche-side submodule SHA advances to point at it. No pyproject.toml version bump until the bartz fork tags a release.

## Import migration

The per-function bartz API pytyche currently uses, mapped to the migration target. Most imports are unchanged because they're already public; the migration is concentrated on the `_step` private submodule and on adding the explicit `outcome_type` kwarg to `init()` calls.

| Current pytyche import                                | Post-migration                                                  |
| ----------------------------------------------------- | -------------------------------------------------------------- |
| `from bartz.mcmcstep._step import step_trees`        | `from bartz.mcmcstep import step_trees` (post vendor fork patch) |
| `from bartz.mcmcstep._step import step_error_cov_inv` | `from bartz.mcmcstep import step_error_cov_inv` (post vendor fork patch) |
| `from bartz.mcmcstep import init`                     | unchanged at import; calls gain explicit `outcome_type=` kwarg |
| `from bartz.mcmcstep import make_p_nonterminal`       | unchanged                                                       |
| `from bartz.grove import evaluate_forest`             | unchanged                                                       |
| `from bartz.grove import traverse_forest`             | unchanged; CPU GFR path may keep direct access since it isn't part of the kernel main path |
| `from bartz.jaxext import truncated_normal_onesided`  | unchanged at top-level path                                     |

The `bartz.Bart` class is NOT a migration target. It's the high-level end-to-end BART fit and does not match pytyche's per-iteration two-forest backfitting pattern. Pytyche keeps its custom MCMC loop and drives the State directly through the (now-public) per-step primitives.

## Outcome-type encoding

Each pytyche regime maps to a specific `outcome_type` argument on `bartz.mcmcstep.init`:

| Pytyche regime                                | bartz outcome_type                                              |
| --------------------------------------------- | -------------------------------------------------------------- |
| Continuous BCF (`fit_continuous_bcf`)         | `OutcomeType.continuous`                                       |
| Binary BCF (`fit_binary_bcf`)                 | `OutcomeType.continuous` — continuous-on-latent-`z` workaround: pytyche feeds float32 latent `z`, does its own probit `z`-sampling, and needs the tau-forest `error_scale` that bartz's `OutcomeType.binary` rejects |
| Joint hurdle BCF (`fit_joint_hurdle_bcf`)     | `OutcomeType.continuous` — the `init` call is a scalar-continuous tree-array scaffolding factory, not an encoding of the hurdle channels |

For all three, the explicit `outcome_type=` kwarg is a behavioral no-op (bartz's implicit-scalar `init` was already producing equivalent State). The value is documentary: it states the regime in code rather than relying on a default. For continuous and binary it also accompanies the substantive change (the public-surface switch of `step_trees` / `step_error_cov_inv`). For hurdle it is purely documentary — the returned State is consumed only for tree-array scaffolding.

The follow-up `multi-arm-joint-hurdle-bcf` change extends the hurdle BCF to K ≥ 3 by generalizing pytyche's own kernels (`_compute_basis`, `lml.py` sufficient-stats, `_hurdle_step_forest` Stages 1b+2) with `jnp.linalg`. It does not consume a bartz multivariate State and is not gated on this migration.

## Fingerprint preservation: the verification gate

A migration that changes behavior is unsafe. The verification gate is a fingerprint regression test introduced specifically for this change.

The test:

1. Captures pinned outputs of `fit_continuous_bcf`, `fit_binary_bcf`, and `fit_joint_hurdle_bcf` on a small seeded synthetic dataset at change-start, BEFORE the migration is applied. These are pinned snapshots of every output array on each result dataclass.
2. After the migration is applied, the same fits run with the same seeds and configs. Every output must match the snapshot within `1e-3` per element (`numpy.testing.assert_allclose(rtol=1e-3, atol=1e-3)`).
3. If any element falls outside the 1e-3 band, the migration has introduced a behavioral change. The investigator either (a) reverts the change and identifies the source, or (b) decides the change is acceptable and updates the snapshot with a documented rationale (which then makes this no longer a mechanical migration).

The test lives at `tests/test_bcf/test_bartz_interface_migration_fingerprint.py` during the change and is REMOVED when the change archives. It exists to gate the migration commit, not as a permanent fixture.

The four-layer contract suite (`tests/test_bcf/test_contract.py`) continues to pass without modification at every step. Layer 2 (fingerprints) and Layer 3 (invariants) already cover the canonical behaviors at the Layer 2 `1e-3` tolerance; this change's gating test is a stricter pre/post snapshot covering every output array (not just the aggregate-stats Layer 2 captures).

## `_bartz_patch.py` audit

`src/pytyche/bcf/_bartz_patch.py` exists because pytyche has historically needed to monkey-patch bartz behavior for cases where bartz's public surface didn't yet expose what pytyche needed. With the now-public per-step primitives and outcome_type-aware State, some of these patches may be unnecessary.

The audit, performed as part of this change's task list:

1. Enumerate each patch and the bartz internal it patches.
2. For each, check whether the now-public per-step primitives or the outcome_type-aware State machinery expose the capability natively.
3. Where the capability is natively exposed, remove the patch and migrate consumers to the native API.
4. Where the capability remains pytyche-specific, document the rationale and either (a) keep the patch with a clearer name + docstring, or (b) propose the capability for upstream bartz contribution under a follow-up.

The audit's outcome is documented in tasks §3 with a per-patch disposition.

## What this change does NOT do

- **Multi-arm.** No K-arm extension. The migrated continuous + binary + joint hurdle paths still operate at K = 2 (binary Z). This change opens no bartz multivariate seam — there is none in the hurdle path to open. Multi-arm is the follow-up `multi-arm-joint-hurdle-bcf` change, and it generalizes pytyche's own kernels rather than consuming a bartz multivariate State.
- **`bartz.Bart` adoption.** Pytyche's two-forest backfitting MCMC drives per-iteration State updates; `Bart` is end-to-end and doesn't fit the pattern. Future work might unify pytyche's MCMC with bartz's high-level interface but that is a substantive re-implementation, not a mechanical migration.
- **bartz upstream contribution.** The only bartz-side change is the small vendor fork patch (re-exporting `step_trees` + `step_error_cov_inv` from `bartz.mcmcstep.__init__`). The bartz submodule pin stays on `feat/hurdle-bcf-nonlocal-mh-moves` (advancing by one commit for the re-export).
- **bartz version bump in pyproject.toml.** The PyPI lower bound `bartz>=0.8.0` stays as-is. A version bump comes when the bartz fork tags a release pinning the SHA; until then, the vendor submodule is the source of truth.
- **Public API signature changes.** `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, `fit_joint_hurdle_bcf`, `compute_channel_correction`, `GPUBCFConfig`, the three result dataclasses — all unchanged.

## Dependencies and ordering

This change has no upstream dependencies in the pytyche openspec system. It depends only on the bartz submodule being at `feat/hurdle-bcf-nonlocal-mh-moves` with the local vendor fork patch that re-exports `step_trees` / `step_error_cov_inv` to the public surface (Task 0). It does not depend on the bartz mixed binary-continuous primitives.

Downstream changes:

- `multi-arm-joint-hurdle-bcf` — extends the joint hurdle BCF to K-arm. It does NOT functionally depend on this migration (its corrected dependency note reflects this): it generalizes pytyche's own hurdle kernels with `jnp.linalg` and never routes through a bartz mixed/multivariate State. This migration and multi-arm can proceed independently; the only shared courtesy is that both touch the BCF modules, so landing this import-fix first keeps the tree tidy.
- `sequential-experiment-api` — depends on `multi-arm-joint-hurdle-bcf` and the L2 analysis surface, not on this migration.
