## Why this design

Pytyche's BCF code grew up consuming bartz internals because bartz was small enough that its public surface hadn't stabilized and pytyche needed primitives directly. Bartz has since stabilized its public surface in two relevant ways:

1. The `bartz.OutcomeType` enum and `outcome_type` parameter on `bartz.mcmcstep.init` now encode the regime (continuous / binary / mixed-tuple) explicitly, replacing the implicit-scalar version of `init` pytyche has been using.
2. The mixed binary-continuous code path at `bartz.mcmcstep._step.py:2335-2369` (and the multivariate State machinery at `_state.py:471-505`) is reached when the State carries a tuple `outcome_type=(OutcomeType.binary, OutcomeType.continuous)` — providing the multivariate precision-matrix updates the `multi-arm-joint-hurdle-bcf` change needs for K ≥ 3.

Two consequences this change addresses:

1. **Pytyche imports from `bartz.mcmcstep._step` (private submodule).** Specifically `step_trees` and `step_error_cov_inv`. The vendor fork patches `bartz.mcmcstep.__init__.py` to re-export these from the public package; pytyche switches its imports to the public path. Future bartz refactors of `_step` no longer break pytyche.

2. **Multi-arm joint hurdle BCF needs the mixed-outcome code path.** The multivariate primitives are reached only when the State is constructed via `init(outcome_type=(OutcomeType.binary, OutcomeType.continuous))`. Pytyche's current code does TWO scalar `init()` calls (binary conversion + continuous severity) composed externally. This change switches the joint hurdle init to the mixed-tuple form, producing a multivariate-capable State. At K = 2 the multivariate path degenerates to the scalar (Wishart at K − 1 = 1 dim is inverse-gamma) so binary-arm fingerprints are preserved within `1e-3` tolerance. At K ≥ 3 (the multi-arm change) the multivariate machinery carries the precision matrix.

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

Pytyche's BCF kernels operate at three regimes today, each of which maps to a specific `outcome_type` argument on `bartz.mcmcstep.init`:

| Pytyche regime                                | bartz outcome_type                                              |
| --------------------------------------------- | -------------------------------------------------------------- |
| Continuous BCF (`fit_continuous_bcf`)         | `OutcomeType.continuous`                                       |
| Binary BCF (`fit_binary_bcf`)                 | `OutcomeType.binary`                                           |
| Joint hurdle BCF (`fit_joint_hurdle_bcf`)     | `(OutcomeType.binary, OutcomeType.continuous)` per-component tuple — the conversion channel is probit-link binary; the severity channel is continuous on log-revenue |

For continuous + binary, the explicit `outcome_type=` kwarg is a no-op behaviorally (bartz's implicit-scalar `init` was already producing equivalent State for these regimes). For hurdle, the change is more substantive: pytyche moves from two separate scalar inits to one mixed-tuple init. The resulting State carries the multivariate-capable machinery; at K = 2 the multivariate path degenerates to the scalar, so binary-arm fingerprints are preserved within `1e-3`.

The follow-up `multi-arm-joint-hurdle-bcf` change extends the hurdle BCF to K ≥ 3 by consuming the multivariate machinery this change makes accessible. Without the outcome_type-aware State, multi-arm has no path to the multivariate precision updates.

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

- **Multi-arm.** No K-arm extension. The migrated continuous + binary + joint hurdle paths still operate at K = 2 (binary Z). The hurdle init's switch to mixed-tuple outcome_type opens access to the multivariate machinery but does not exercise K ≥ 3 — at K = 2 the multivariate path degenerates to the scalar within tolerance. Multi-arm extension is the follow-up `multi-arm-joint-hurdle-bcf` change.
- **`bartz.Bart` adoption.** Pytyche's two-forest backfitting MCMC drives per-iteration State updates; `Bart` is end-to-end and doesn't fit the pattern. Future work might unify pytyche's MCMC with bartz's high-level interface but that is a substantive re-implementation, not a mechanical migration.
- **bartz upstream contribution.** The only bartz-side change is the small vendor fork patch (re-exporting `step_trees` + `step_error_cov_inv` from `bartz.mcmcstep.__init__`). The bartz submodule pin stays on `feat/hurdle-bcf-nonlocal-mh-moves` (advancing by one commit for the re-export).
- **bartz version bump in pyproject.toml.** The PyPI lower bound `bartz>=0.8.0` stays as-is. A version bump comes when the bartz fork tags a release pinning the SHA; until then, the vendor submodule is the source of truth.
- **Public API signature changes.** `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, `fit_joint_hurdle_bcf`, `compute_channel_correction`, `GPUBCFConfig`, the three result dataclasses — all unchanged.

## Dependencies and ordering

This change has no upstream dependencies in the pytyche openspec system. It depends only on the bartz submodule being at `feat/hurdle-bcf-nonlocal-mh-moves` with the verified mixed binary-continuous primitives and the local vendor fork patch (Task 0).

Downstream changes that depend on this:

- `multi-arm-joint-hurdle-bcf` — extends the joint hurdle BCF to K-arm using bartz's multivariate code path, which is only reachable through the outcome_type-aware State this change adopts
- `sequential-experiment-api` — transitively depends on this change via `multi-arm-joint-hurdle-bcf`
