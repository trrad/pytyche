# multi-arm-joint-hurdle-bcf — review findings + open decisions (2026-06-09)

> **RESOLUTION (second correction pass — all items folded into the artifacts).**
> Maintainer decisions:
> - **B1 GFR:** GFR-GPU is the production warm-start → **generalize it** to
>   `(K-1)`-vector leaves (NOT scope it out). `cpu_gfr.py` stays legacy/K=2 and
>   raises at K≥3. (Design §`GFR warm-start`; tasks §5.4/5.5; spec scenario.)
> - **B2 CalibrationTruth:** the truth bundle moves with the generator →
>   **extend the contract** (`CONTRACT_VERSION` 1→2) with `contrast_cate_per_visitor`
>   + per-arm `p_per_visitor`/`m_per_visitor`; there is **no `true_tau`** field
>   (phantom). Generator-core spec scenarios rewritten to the real fields.
> - **B3/B4** folded as expanded tasks (§9.7 K-variant assembly; §6.3-6.5
>   orchestration/PPC). **S5-S9, M10-M13** all folded.
> All artifacts re-validate (`openspec validate --strict`). The detail below is
> the original review record; treat the artifacts as the source of truth.
>
> **Verification round (second subagent review):** no blocking issues; verdict
> "ready for opsx:apply." Folded two should-fix patches: (S1) `tests/test_contracts.py:555`
> `CalibrationTruth.CONTRACT_VERSION` assertion 1→2 (else guaranteed std-tier
> failure) — task 9.5; (S2) the residual-construction contraction
> `jnp.sum(tau_* * basis, axis=-1)` at `model.py:96-97,139-140,193,205` +
> `gfr.py:571-572,586-587,602,610` (silent `(n,K-1)` broadcast trap) — task 5.10.
> Also: `visual_confidence.py` is K=2-only (task 9.6 note); `cpu_gfr` raise at the
> `model.py:365` dispatch (task 5.5). Verified safe (no change needed):
> diagnostics / `_tau_hat_quantiles_from_carry` / R-hat (scalar `tau_0` keeps them
> untouched), the `lax.scan` carry threads the trailing `(K-1)` leaf axis cleanly,
> and the K=2 PRNG stream doesn't leak (separate multivariate body, not in-place
> ndim branch).

State (original): artifacts corrected + committed on branch
`multi-arm-joint-hurdle-bcf` (commit `712071f`). An adversarial review
(artifacts + code) then surfaced **four blocking gaps** plus should-fix/minor
items. Verified claims are marked ✓ (checked against code this session).

## 🔴 Blocking — need a decision before the second correction pass

### B1. GFR warm-start is scalar-leaf-bound and uncovered ✓
`config.py:117` → `num_gfr_sweeps=5`, `gfr_backend="gpu"` default-on. The
tau-forest GFR sweep (`gfr.py:_gfr_grow_tree`/`_gfr_sample_leaves`/
`_gfr_sweep_forest`, e.g. scalar `random.normal(k_a,(tree_size,))` at :433/:444
and `new_alpha[new_li]*basis` backfit at :514) is scalar-leaf-bound; the CPU GFR
(`cpu_gfr.py:107-116`, `leaf_vector[start]/[start+1]` = hardwired 2 outputs) too.
Tasks 10.2/10.3 capture K=3/K=10 fingerprints with default config → impossible
without a GFR path. No task mentions GFR.
**DECISION NEEDED:**
- (a) Generalize the tau-forest GFR sweep + CPU GFR leaf-conversion to
  `(K-1)`-vector leaves (large added surface: gfr.py + cpu_gfr.py, their own
  grow/leaf-sampling), OR
- (b) Scope GFR OUT for K≥3 in v0.2: require `num_gfr_sweeps=0` (cold-start MCMC
  only) for the multivariate path; binary path keeps GFR. Smaller scope; slower
  K≥3 mixing (more burn-in). **Recommended for v0.2.**

### B2. `CalibrationTruth.true_tau` does not exist ✓
`contracts.py:575` CalibrationTruth has `cate_per_visitor: AlignedVisitorArray`
(+ conv/aov per-visitor), NO `true_tau`. `AlignedVisitorArray` rejects non-1-D
(`contracts.py:398-403`). `CalibrationTruth` is locked (`CONTRACT_VERSION=1`).
Generator-core spec delta lines 56, 72-79 + design §`TruthResult shape evolution`
assert `CalibrationTruth.true_tau` (list-valued at K≥3) — unimplementable.
**DECISION NEEDED:** how to represent K-arm truth —
- (a) Rewrite the spec scenarios to target the real field `cate_per_visitor`
  for K=2; for K≥3 add a new optional per-contrast field on `CalibrationTruth`
  (requires a scoped `CONTRACT_VERSION` bump — it's a locked contract), OR
- (b) Represent K≥3 truth as K-1 separate single-contrast bundles (no contract
  change), OR
- (c) Defer multi-contrast calibration truth (K≥3 ships without the layered
  calibration truth; SBC smoke at K=3 uses per-contrast arrays computed inline).

### B3. Generator assignment/variant assembly is structurally binary ✓
`assign_and_observe` → `tuple[VariantData, VariantData]` (`core.py:1166-...`,
hardcoded `control`/`treatment`); `build_bundle` builds `variants=[control,
treatment]`; `ObservedExperimentData` models named variants. Task §9 only says
"accept K-categorical assignment" — it under-scopes the K-variant return,
`build_bundle`/`_make_variant_from_observed` loop, and per-visitor CATE
alignment across K-1 contrasts.
**Mostly task-scope expansion (fold), but confirm:** does `ObservedExperimentData`
(min-2-variants, unique names) support K named arms, and does any consumer of the
2-tuple return break? Expand §9 with the concrete K-variant assembly steps.

### B4. Orchestration sampling-chunk + `_compute_ppc_summary` carry scalar/binary shapes ✓(pattern)
`orchestration.py:333-350` thin/transpose assumes `mu_b/tau_b/mu_c/tau_c` are
`(num_chains, chunk, n)` — at K≥3 `tau_b/tau_c` from `_hurdle_evaluate_dual_forest`
become `(...,K-1)`, breaking the transpose and feeding `_compose_rpv_cate_jax` a
4-axis input. `_compute_ppc_summary` (`orchestration.py:32-119`, called
unconditionally `model.py:664`) is hardwired to `p0/p1/sev0/sev1_mean` + `Z>0.5`.
Tasks §6 cover `_compose_rpv_cate_jax`/`_hurdle_evaluate_dual_forest` + model.py
accumulators but NOT `run_sampling_chunk` axis handling or PPC.
**Fold:** add tasks for (a) `run_sampling_chunk` trailing-arm-axis thin/transpose,
(b) model.py per-arm channel-mean accumulators + reshape block (lines 511-580,
644-668), (c) `_compute_ppc_summary` generalized to K arms OR explicitly bypassed
at K≥3.

## 🟠 Should-fix — fold into artifacts (no decision needed)

- **S5. `tau_prior_var` is not a GPUBCFConfig field.** ✓ Leaf-prior variances are
  `tau_conv_tau = tau_sev_tau = 1/num_tau` (`model.py:85-86`), applied **per
  channel**, and there are **two** multivariate leaf draws (alpha conversion with
  `1/tau_conv`+`sigma2=1`; beta severity with `1/tau_sev`+`sigma2_sev=1/tau_0`).
  Fix design.md:63/70, proposal.md:25, tasks.md:42/§5.2.
- **S6. 4th `compute_channel_correction` test site.** `test_contract.py:504`
  (`__all__` matcher) + the lazy-import map `__init__.py:29` are not named in
  task 8. Expand 8.2 (sites 29/78/132) and 8.3 (test sites 260/287/347/504).
- **S7. Autosummary for deleted module breaks `-W` build.** Add a task to verify
  the `pytyche.bcf.hurdle` autosummary drops `correction` post-delete, and prune
  the `correction.py` path mention in `glossary.md:139` (task 2.3 only pruned the
  symbol line). Confirm `bcf-calibration-at-scale.md` has no live `:py:func:` link.
- **S8. result-objects.md task premise stale.** The doc is already shape-corrected
  this session (visitor-major, scalar tau0, `last-human-review: 2026-06-09`).
  Update task 2.3 to "verify, already corrected." Also it uses L2 names
  (`HurdleBCFResult`/`fit_hurdle_bcf`) → confirm its examples are non-executable
  prose or in the `xfail(strict)` registry (this change lands before L2).
- **S9. RPV-identity fixture needs `retain_channel_samples=True`.** Task 12.1 must
  state it (p_samples/sev_samples are None otherwise); the spec scenario already
  does (spec.md:173).

## 🟡 Minor

- **M10.** `_template_clustered_realistic` swallows `K` via `**_kwargs`
  (`scenarios.py:1944`) — make `K` explicit; assert K=2 vs K=3 differ.
- **M11.** Design NN posterior formula omits the `sigma2_sev` scaling on the
  severity channel (`sum_h2/sigma2_sev + (1/tau_sev)·I`). Fold into §5.2.
- **M12.** `RESULT_FIELDS_SNAPSHOTS_V2`: move the Joint entry OUT of
  `RESULT_FIELDS_SNAPSHOTS` (don't duplicate) so the original three-class loop
  doesn't re-assert the stale Joint inventory.
- **M13.** Fingerprint-leak: prefer a separate multivariate code path over an
  in-place `basis.ndim` branch inside the hot scalar helpers
  (`_hurdle_sufficient_stats*`, `_log_marginal_leaves` — also used by GFR), to
  protect the pinned Layer-1 snapshots. Add a verification note.

## Could-not-fully-verify (from the review)
- Numerical compatibility of the in-scan `(K-1)`-vector Cholesky leaf draw with
  the existing `lax.scan` carry — `a_trees/b_trees` are `(num_trees, tree_size)`;
  making them `(num_trees, tree_size, K-1)` touches every `.at[].set()`/`where`/
  gather (`step.py:367-377`, `kernels.py:87-88`, Stage-3 `where(accepted[:,None])`).
  Plausible but unproven; worth a spike before committing the §5 estimate.
- `_init_hurdle_forest` / `leaf_tree` shape support for `(K-1)`-vector leaves
  (proposals.py) — not traced.
