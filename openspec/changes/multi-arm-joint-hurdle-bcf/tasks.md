## 1. Pre-migration baseline capture

- [x] 1.1 Confirm the apply-base. `bartz-interface-migration` is NOT a functional gate (multi-arm generalizes pytyche's own kernels with `jnp.linalg`; it consumes no bartz mixed/multivariate State). This change lands BEFORE `pytyche-l2-power-user-api`, so it targets the current `fit_joint_hurdle_bcf` / `JointGPUBCFResult` names (L2 renames over it later). Note the base before starting.
- [x] 1.2 Capture pre-change binary-arm fingerprints for `fit_joint_hurdle_bcf` (single + multi-chain) at the locked baselines: `BASELINE_JOINT_SINGLE`, `BASELINE_JOINT_MULTI`. Snapshot every output array on the result dataclass to `tests/test_bcf/baselines/multi_arm_pre_binary_arm.json`. (GPU tier — runs on the local dev GPU.)
- [x] 1.3 Capture pre-change `_compute_basis(Z)` outputs on a small seeded K = 2 Z array; snapshot to the same baseline directory.
- [x] 1.4 Capture pre-change `clustered_realistic` template output at `seed=42` (no K kwarg); snapshot to `tests/test_generate/baselines/clustered_realistic_pre.json`.
- [x] 1.5 Run the existing four-layer contract suite on `main` (pre-change) and confirm all layers pass; this is the "we know the starting point is green" guard.

## 2. Documentation + type stubs (doc-first workflow per api-design-notes §10)

Per the v0.2 workflow shift (docs/specs/types → tests → implementation), the public-facing documentation and type stubs are drafted FIRST. The tests in §4–§9 are derived from "make the documented examples work."

- [x] 2.1 Draft `docs/concepts/multi-arm-hurdle-bcf.md` — Option 1 / 2 / 3 trade-off table, decision rationale for Option 3, cross-arm prognostic sharing argument, the K-vector leaf math at a conceptual level (Stage 1b multivariate leaf posterior; **scalar** Stage-2 severity precision), the compose-kernel seam (the jointly-sampled `(K − 1)` contrast posterior the recommendation engine reads `P(arm_k best)` from), and a K = 3 worked example with numerical output. Cites Zhang & Misra 2022 for the coarse-personalization empirical anchor. Set `review-state: drafting`, `last-human-review: <change-start-date>`, `depends-on: [src/pytyche/bcf/hurdle/model.py, src/pytyche/bcf/hurdle/compose.py, src/pytyche/bcf/preprocess.py]`.
- [x] 2.2 Extend the `fit_joint_hurdle_bcf` docstring (`src/pytyche/bcf/hurdle/model.py`) to cover K-arm `Z` encoding, the K = 2 / K ≥ 3 dispatch boundary, and the K-shaped result field inventory (visitor-major `(n, S_total, …)`). Autodoc renders this into the `pytyche.bcf.hurdle.model` reference page; confirm the page builds.
- [x] 2.3 `docs/concepts/result-objects.md` shape block is **already corrected** (visitor-major `(n, S_total, K)` / `(n, S_total, K − 1)`, scalar `tau0_samples`/`sigma2_samples`, `last-human-review: 2026-06-09`); the `compute_channel_correction` glossary line is already pruned. Verify only. Note: this doc uses the **L2-renamed** names (`HurdleBCFResult`/`fit_hurdle_bcf`), which land *after* this change — its code blocks are plain ` ```python ` prose fences (not executable `{testcode}` directives) and it carries no autodoc/`:doc:`/`:ref:` cross-references, so the L2 names cannot break the docs build. Verification-only; no `xfail(strict)` registry entry is actually needed for this doc.
- [x] 2.4 Update `docs/concepts/sequential-targeting.md` — replace the K = 2 framing in code examples; cite Option 3 as the v0.2 multi-arm estimator with a link to the new multi-arm-hurdle-bcf concept doc.
- [x] 2.5 Update `docs/scratch/bartz-bcf-gpu-plan.md` — describe the K ≥ 3 multivariate **leaf-posterior** update as a pytyche-side `jnp.linalg` generalization of the existing scalar kernel, and make explicit that the severity precision stays scalar. The joint hurdle kernel uses bartz only as tree-array utilities (no bartz multivariate-State dispatch).
- [ ] 2.6 Draft the extended `JointGPUBCFResult` field inventory in `src/pytyche/bcf/config.py` (legacy fields + new `p_samples`/`sev_samples (n, S_total, K)` + `rpv_cate_samples (n, S_total, K − 1)`, all `Optional`; `tau0_samples` stays scalar `(S_total,)`). Add a class-level docstring documenting the dispatch (legacy populated at K = 2, multi-arm populated at K ≥ 3, never both; `rpv_cate_samples` populated in both).
- [ ] 2.7 Draft updated docstrings for `_compute_basis`, the tau-forest multivariate body in `_hurdle_step_forest`, `_hurdle_sufficient_stats*`, and `_compose_rpv_cate_jax` covering the K-arm dispatch.
- [ ] 2.8 Update `docs/coverage-baseline.json` for the net public-symbol coverage delta (new docstring content increases coverage; the `compute_channel_correction` removal decreases it — confirm the baseline moves consistently and CI stays green).

## 3. Implement `_compute_basis(Z)` multi-arm contrast coding

- [x] 3.1 Extend `src/pytyche/bcf/preprocess.py:_compute_basis` to dispatch on `K = int(Z.max()) + 1`. K = 2 returns the existing `(n,)` shape (unchanged code). K ≥ 3 returns `(n, K − 1)` treatment-vs-control reference contrast matrix per design.md §`_compute_basis Z multi-arm contrast coding`.
- [x] 3.2 Pure-math test: verify the K = 2 path returns the locked baseline bit-identically (snapshot from §1.3).
- [x] 3.3 Pure-math test: K = 3 contrast coding matches design.md spec (`+0.5` for treatment, `-0.5` for control, `0` for other arms; column j codes treatment j + 1).
- [x] 3.4 Pure-math test: K = 10 stress shape verifies the matrix structure scales (column counts, baseline values).
- [x] 3.5 Snapshot K = 3 and K = 10 outputs to `tests/test_bcf/baselines/compute_basis_multi_arm.json` for fingerprint tracking.

## 4. Implement multivariate sufficient statistics

- [x] 4.1 Extend the tau-forest accumulators in `src/pytyche/bcf/lml.py` (`_hurdle_sufficient_stats*` / the fused NN variants) to dispatch on `basis.ndim`. Scalar basis (mu forest, K = 2) routes to the existing accumulator. The `(n, K − 1)` tau basis computes per-leaf vector + matrix sufficient statistics: `sum_hr: (num_leaves, K − 1)` and `sum_h2: (num_leaves, K − 1, K − 1) = Σ basis·basisᵀ` (depends on the arm mix of the leaf, not a count).
- [x] 4.2 Pure-math test: K = 2 / mu-forest scalar outputs match the locked baseline bit-identically.
- [x] 4.3 Pure-math test: K = 3 multivariate stats accumulate correctly on a hand-constructed example (control fills off-diagonals; treatment-j hits one diagonal).
- [x] 4.4 Linearity test (multi-arm): scaling the basis by α scales the first-order stats by α and the second-order (matrix) stats by α² per-element.

## 5. Implement the tau-forest multivariate leaf update (MCMC + GFR)

The mu forest stays scalar; only the tau-forest invocation (`basis.ndim == 2`) carries vector leaves. **Stage 2 (`tau_0`) is unchanged — scalar Gamma draw at every K.** v0.2 ships the correctness-first, in-scan path (no precompute hoist); see design.md §`Implementation approach`. There are **two** per-leaf draws per tree — alpha (conversion, `sigma2 = 1`, prior `1/tau_conv_tau`) and beta (severity, `sigma2_sev = 1/tau_0`, prior `1/tau_sev_tau`); `tau_conv_tau = tau_sev_tau = 1/num_trees_tau` (`model.py:85-86`), NOT a config field. **Fingerprint-leak caution:** prefer a *separate* multivariate code path over an in-place `basis.ndim` branch inside the hot scalar helpers (`_hurdle_sufficient_stats*`, `_log_marginal_leaves`), so the pinned Layer-1 snapshots stay bit-identical.

- [x] 5.1 Extend `src/pytyche/bcf/hurdle/step.py:_hurdle_step_forest` to dispatch on `basis.ndim`. `1` (scalar) routes to the existing body (zero code change for binary-arm and the mu forest). `2` (`(n, K − 1)`) routes to a new multivariate NN body for the tau-forest treatment leaves. The NG `per_leaf_gamma` body stays scalar / K = 2.
- [x] 5.2 Implement the multivariate Normal-Normal conjugate per-leaf update, in-scan, **per channel**: scatter per-leaf `(K − 1)` `sum_hr` and `(K − 1, K − 1)` `sum_h2`; the leaf posterior is `Normal(P^{-1} @ (sum_hr/sigma2), P^{-1})` with `P = sum_h2/sigma2 + (1/tau_chan)·I` — alpha uses `sigma2 = 1`/`tau_conv_tau`, beta uses `sigma2_sev = 1/tau_0`/`tau_sev_tau` (carry the `sigma2_sev` scaling on the matrix — dropping it is a silent bug). Cholesky-solve + correlated MV draw via `jnp.linalg`. The residual backfit becomes `r -= (leaf_vec · basis_v)` per visitor.
- [ ] 5.3 Confirm Stage 2 is byte-unchanged: the scalar `tau_0` Gamma draw in `model.py` runs identically at every K (severity residual `sev_combined` is scalar per visitor — `tau_sev · basis` is a dot product). No Wishart, no matrix precision.
- [x] 5.4 Generalize the **GPU GFR** tau-forest sweep (`src/pytyche/bcf/gfr.py`: `_gfr_grow_tree`, `_gfr_sample_leaves`, `_gfr_sweep_forest`, `_gfr_single_chain_sweep`) to the same `(K − 1)`-vector leaf draw (reuses the §5.2 suff-stats / `_log_marginal_leaves`), dispatched on `basis.ndim`; mu-forest GFR stays scalar. GFR is the **production** warm-start (`gfr_backend="gpu"`, default `num_gfr_sweeps=5`), so the default K ≥ 3 fit depends on this. [Separate `_gfr_level_split_logps_mv`/`_gfr_sample_leaves_mv`/`_gfr_grow_tree_mv`/`_gfr_sweep_forest_mv` + `basis.ndim==2` dispatch in `_gfr_sweep_forest`; scalar path byte-identical (457 ins, 0 del). `_gfr_single_chain_sweep` residual contraction is folded into 5d/5.10.]
- [ ] 5.5 Leave `src/pytyche/bcf/cpu_gfr.py` (StochTree CPU GFR, `gfr_backend="cpu"`) scalar/legacy; raise a clear `NotImplementedError` for K ≥ 3 with the CPU backend at the dispatch site (`model.py:365`, before `_run_cpu_gfr`, since `cpu_gfr.py:107-116` hardwires `leaf_vector[start]/[start+1]`, output_dim = 2).
- [ ] 5.6 Pure-math test: K = 2 / mu-forest path bit-identical to baseline (both leaf draws + Stage 2 + a GFR sweep unchanged).
- [x] 5.7 Pure-math test: K = 3 path produces a sensible posterior on a hand-constructed example (leaf mean recovers the truth direction; the `(K − 1, K − 1)` posterior covariance is symmetric positive-definite — this is the *leaf* covariance, not a result field). [5a `test_mv_leaf_draw_recovers_conjugate_mean_and_covariance` pins the mean + `P⁻¹` SPD covariance; 5b `test_hurdle_step_forest_mv_recovers_posterior_mean_on_stump_k3` confirms the step body wires it correctly via single-tree MC recovery.]
- [ ] 5.8 Spike before committing the estimate: confirm the in-scan `(K − 1)`-vector Cholesky draw is compatible with the `lax.scan` carry — `a_trees`/`b_trees` become `(num_trees, tree_size, K − 1)`; trace every `.at[].set()` / `jnp.where` / gather (`step.py:367-377` backfit, `kernels.py:87-88`, Stage-3 `where(accepted[:,None])`) and `_init_hurdle_forest` / `leaf_tree` shape (`proposals.py`).
- [ ] 5.10 **Residual-construction contraction** (silent-broadcast trap): the per-visitor residual must contract the tau contribution over the contrast axis — `tau_* · basis` is `(K − 1)·(K − 1) → scalar` per visitor, NOT an elementwise `(n, K − 1)` broadcast. At K ≥ 3, `_hurdle_evaluate_dual_forest` returns `(n, K − 1)`, so the residual lines that today read `tau_* * basis` must become `jnp.sum(tau_* * basis, axis=-1)`: `model.py:96-97, 139-140, 193, 205` (mu/tau residuals, `sev_combined`, Albert-Chib `combined_conv`) and the GFR single-chain sweep `gfr.py:571-572, 586-587, 602, 610`. Test: a K = 3 fit's per-visitor residuals are `(n,)`, not `(n, K − 1)`.
- [ ] 5.9 Perf note: leave a `# perf-follow-up` marker where the structure-only `sum_h2`/factorization could be hoisted to the parallel stage (gated on the §11 K = 10 characterization).

## 6. Per-arm composition kernel (the result-producing seam)

`_compose_rpv_cate_jax` is what populates the result's channel + RPV arrays per draw; the binary version hardcodes `b0, b1 = -0.5, 0.5`. This phase generalizes it (and `_hurdle_evaluate_dual_forest`) so the K-arm result fields are actually produced.

- [ ] 6.1 Extend `src/pytyche/bcf/kernels.py:_hurdle_evaluate_dual_forest` to evaluate the `(K − 1)`-vector tau leaves (returns per-channel `(…, K − 1)` predictions at K ≥ 3).
- [ ] 6.2 Extend `src/pytyche/bcf/hurdle/compose.py:_compose_rpv_cate_jax` to dispatch on K: produce per-arm `p`/`sev` for all K arms via the per-arm basis codes (`Φ(mu + basis_k · tau_vec)`), and the **jointly-sampled** `(K − 1)` RPV contrast vector per draw (`rpv_j = p_{j+1}·sev_{j+1} − p_0·sev_0`). K = 2 reproduces the existing scalar contrast bit-identically.
- [ ] 6.3 Generalize `src/pytyche/bcf/hurdle/orchestration.py:_run_sampling_chunk` thin/transpose (`~lines 333-350`) to carry the trailing arm axis at K ≥ 3 — `tau_b`/`tau_c` from `_hurdle_evaluate_dual_forest` become `(num_chains, chunk, n, K − 1)`, so the slice/transpose feeding `_compose_rpv_cate_jax` must keep the right rank (the binary path assumes `(num_chains, chunk, n)`).
- [ ] 6.4 Thread the per-arm channel-mean accumulators + result reshape in `model.py` (`~lines 511-580, 644-668`): the binary `p0_sum/p1_sum/sev0_sum/sev1_sum` and the `p0_out/.../rpv_out` reshape become per-arm, assembling `p_samples`/`sev_samples (n, S_total, K)` and `rpv_cate_samples (n, S_total, K − 1)` in the visitor-major convention.
- [ ] 6.5 `_compute_ppc_summary` (`orchestration.py:32-119`, called unconditionally at `model.py:664`, hardwired to `p0/p1/sev0/sev1_mean` + `Z>0.5`): generalize to per-arm posterior-predictive bins, OR explicitly bypass at K ≥ 3 (return a minimal/empty PPC) — decide and implement so the K ≥ 3 fit doesn't crash on the binary PPC.
- [ ] 6.6 Pure-math test: K = 2 composition bit-identical to the legacy path. K = 3: per-arm `p ∈ [0, 1]`, RPV contrast identity holds per draw.

## 7. Extend `JointGPUBCFResult` field inventory + dispatch

- [ ] 7.1 Update `src/pytyche/bcf/config.py:JointGPUBCFResult` to carry the legacy fields AND the new multi-arm fields (`p_samples`/`sev_samples (n, S_total, K)`, `rpv_cate_samples (n, S_total, K − 1)`), all `Optional`. `tau0_samples` stays scalar `(S_total,)`. Document the dispatch in the class docstring.
- [ ] 7.2 Create the `RESULT_FIELDS_SNAPSHOTS_V2` baseline (per the modified `BCF result dataclasses preserve shape and derived properties` spec scenario) capturing the FULL updated Joint dataclass field inventory (incl. `p0_mean`/etc., `tau_hat_quantiles`, `topology_history`, the new `p_samples`/`sev_samples`). **Move the `JointGPUBCFResult` entry OUT of the existing `RESULT_FIELDS_SNAPSHOTS`** (don't duplicate) so the original Continuous/Binary three-class loop doesn't re-assert the stale Joint inventory.
- [ ] 7.3 Confirm the `sigma2_samples` property is unchanged: scalar `1.0 / tau0_samples` at every K (no matrix-inverse branch).
- [ ] 7.4 Layer 0 test: dataclass field inventory matches the updated snapshot.
- [ ] 7.5 Layer 3 test: at K = 2, legacy channel fields populated (when retained), `p_samples`/`sev_samples` None; at K = 3, multi-arm fields populated, legacy paired fields None; `rpv_cate_samples` populated in both.

## 8. Remove `compute_channel_correction`

The semiparametric per-segment correction is a failed prototype (per `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction`) with no live consumers — it is removed, not extended to K-arm. See design.md §`compute_channel_correction is removed`.

- [ ] 8.1 Delete `src/pytyche/bcf/hurdle/correction.py`.
- [ ] 8.2 Remove `compute_channel_correction` from all three `src/pytyche/__init__.py` sites: the lazy-import map (`:29`), the `TYPE_CHECKING` import (`:78`), and `__all__` (`:132`).
- [ ] 8.3 Remove the `compute_channel_correction` entries from `tests/test_bcf/test_contract.py` at **all four** sites: the `_POSTRENAME_PUBLIC_SYMBOLS` tuple (`:260`), the `_POSTRENAME_SIGNATURE_SNAPSHOTS` entry (`:287`), the import-scenario body (`:347`), and the `test_postrename_top_level_dunder_all_matches_d6` `expected_in_all` set (`:504`); plus any `BASELINE_CORRECTION` fixture.
- [ ] 8.4 Update `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction` with the "removed" status (done) and the historical caveat; prune the `compute_channel_correction` glossary line AND the `bcf/hurdle/correction.py` path reference at `glossary.md:139` (the symbol-line prune is in §2.3; this catches the path mention). Confirm no doc carries a live `:py:func:` link to the symbol.
- [ ] 8.5 Confirm the "BCF public symbols are reachable at canonical paths" contract test passes with the symbol gone (the spec delta drops it from the reachable set).
- [ ] 8.6 Run the docs build (`-W`) and confirm the `pytyche.bcf.hurdle` autosummary no longer enumerates the deleted `correction` member (autosummary is auto-discovered, so it should drop — verify under `-W`).

## 9. Extend the generator stack for K-arm `clustered_realistic`

- [ ] 9.1 Extend `MetricMode` (`src/pytyche/generators/core.py`) to carry per-arm hurdle surfaces (length-K lists) for K ≥ 3, preserving the paired `p0/p1/m0/m1/sigma0/sigma1_surface` form bit-identically at K = 2. `compute_potential_outcomes` reads K from the `MetricMode` arm count.
- [ ] 9.2 Extend `AssignmentConfig` to carry a K-categorical assignment field (default uniform `[1/K, …, 1/K]` at K > 2; `treatment_allocation=0.5` preserved at K = 2 with its `(0, 1)` validation).
- [ ] 9.3 Extend `src/pytyche/generators/scenarios.py:_template_clustered_realistic` (`TEMPLATES["clustered_realistic"]`) to accept an **explicit** `K` parameter (default 2 — today `K` is silently swallowed by `**_kwargs` at `scenarios.py:1944`, so make it a real param). K = 2 is bit-identical to pre-change (snapshot §1.4 must match). K ≥ 3 constructs per-arm conversion + severity surfaces per cluster with deterministic per-seed behavior, preserving the four-cluster mixture structure. Test asserts K = 2 vs K = 3 produce structurally different configs.
- [ ] 9.4 Extend `compute_potential_outcomes` + `TruthResult` to dispatch on K: K = 2 populates the legacy paired fields; K ≥ 3 populates the per-arm list fields (`p_values`/`m_values`/`sigma_values`, length K). Document the dispatch on the (frozen) dataclass.
- [ ] 9.5 Extend the `CalibrationTruth` contract (`src/pytyche/contracts.py:575`, `CONTRACT_VERSION` 1 → 2): add `contrast_cate_per_visitor: list[AlignedVisitorArray] | None` (length K − 1) and per-arm `p_per_visitor`/`m_per_visitor: list[AlignedVisitorArray] | None` (length K), populated at K ≥ 3 alongside the legacy 1-D fields. New fields are keyword-only with `None` defaults so the existing construction sites survive. **There is no `true_tau` field** — the original spec named a phantom; the real per-visitor CATE field is `cate_per_visitor` (1-D, K = 2 only). **Update `tests/test_contracts.py:555`** (`test_has_contract_version` asserts `CalibrationTruth.CONTRACT_VERSION == 1`) to `== 2` — this is a guaranteed standard-tier failure otherwise.
- [ ] 9.6 Extend `build_truth` to dispatch on K. K = 2 returns the legacy `CalibrationTruth` (`cate_per_visitor` = the `(n,)` RPV CATE). K ≥ 3 populates `contrast_cate_per_visitor` (the j-th = `p_{j+1}·m_{j+1} − p_0·m_0`) and the per-arm lists. Confirm no downstream consumer assumes a single `cate_per_visitor` array at K ≥ 3: `src/pytyche/visual_confidence.py` (`:95, :114, :149`) dereferences `truth.cate_per_visitor.values` unconditionally — it is K = 2-only (not auto-reached at runtime); either guard the three sites or document it as K = 2-only / out of scope. Confirm `calibrate/sbc.py` consumes only scalar/dict truth fields (it does — not `cate_per_visitor`).
- [ ] 9.7 Extend `assign_and_observe` (currently returns a hardcoded `(control, treatment)` 2-tuple) to return **K** `VariantData` arms; extend `build_bundle` / `_make_variant_from_observed` to assemble K named arms; confirm `ObservedExperimentData` (min-2-variants, unique names) supports K arms and no consumer of the 2-tuple return breaks. Default assignment: 50/50 at K = 2 (unchanged), uniform `[1/K, …]` at K > 2.
- [ ] 9.8 Tests: K = 2 outputs bit-identical to baseline; K = 3 outputs match a new pinned snapshot; K = 10 outputs verify per-arm shape scaling; assignment balance and per-arm conversion/severity truth per the generator-core spec scenarios.

## 10. Layer 2 fingerprint capture + verification gate

This is the load-bearing verification gate. The binary-arm fingerprints MUST be bit-for-bit preserved; the multi-arm fingerprints are added to the permanent contract suite.

- [ ] 10.1 Run the existing `BASELINE_JOINT_SINGLE` and `BASELINE_JOINT_MULTI` fingerprint tests post-change. EVERY output array MUST be bit-identical to the snapshot captured in §1.2. If anything differs, the K = 2 dispatch boundary leaked — investigate and fix.
- [ ] 10.2 Run `fit_joint_hurdle_bcf` on the new K = 3 baseline DGP (small seeded `clustered_realistic` with `K=3, seed=42, num_chains=1, num_mcmc=200, num_burnin=200`). Capture all outputs to `tests/test_bcf/baselines/baseline_joint_k3.json` as `BASELINE_JOINT_K3` (per-arm `p`/`sev` first-5, the `(K − 1)` `rpv_cate` first-5, scalar `tau0` first-5).
- [ ] 10.3 Run `fit_joint_hurdle_bcf` on the new K = 10 stress baseline (smaller `n`, `K=10, seed=42, num_chains=1, num_mcmc=100, num_burnin=100`). Capture all outputs to `tests/test_bcf/baselines/baseline_joint_k10.json` as `BASELINE_JOINT_K10`.
- [ ] 10.4 Add the K = 3 and K = 10 fingerprint scenarios to `tests/test_bcf/test_contract.py` as Layer 2 tests with `@pytest.mark.gpu`.
- [ ] 10.5 Run the four-layer contract suite end-to-end. All four layers MUST pass; binary-arm baselines bit-identical, multi-arm baselines establish the new reference.

## 11. Performance characterization

- [ ] 11.1 Run the existing K = 2 benchmark suite. Wall-clock matches the prior reference within sampling tolerance (no regression on binary-arm).
- [ ] 11.2 Run a K = 3 benchmark on the canonical dev GPU at production-realistic sizes (e.g., `n = 50_000`, `num_chains = 4`, `num_mcmc = 2000`). Capture wall-clock + GPU memory. Compare to the K = 2 reference; expected scale-up roughly 1.5× per design.md §`Performance`.
- [ ] 11.3 Run a K = 10 benchmark at smaller `n = 5_000`. Capture wall-clock + memory. **This is the gate for the perf follow-up**: if the in-scan per-leaf factorization (Option B) dominates, record the cost and file the "hoist structure-only factorization to the parallel stage" follow-up. Document the K-scale-up cost in `docs/concepts/multi-arm-hurdle-bcf.md` §`Performance characteristics`.
- [ ] 11.4 Capture the benchmark numbers into a `bench/multi_arm_baseline.json` artifact alongside the K = 2 reference for future regression tracking.

## 12. Multi-arm invariant + correctness tests

- [ ] 12.1 Layer 3 invariant (fixture fit with `retain_channel_samples=True`, so `p_samples`/`sev_samples` are populated): at K = 3, RPV decomposition identity holds per contrast per draw — `rpv_cate_samples[:, draw, j] == p_samples[:, draw, j + 1] * sev_samples[:, draw, j + 1] - p_samples[:, draw, 0] * sev_samples[:, draw, 0]` within `1e-5` (visitor-major indexing).
- [ ] 12.2 Layer 3 invariant: `p_samples` lies in `[0, 1]` element-wise across all arms.
- [ ] 12.3 Layer 3 invariant: `tau0_samples` is scalar `(S_total,)` and strictly positive at K = 3 (no positive-definite-matrix check — `tau_0` stays scalar at every K), and `sigma2_samples == 1.0 / tau0_samples` within `1e-7`.
- [ ] 12.4 SBC smoke test: 50-seed SBC sweep at K = 3 on `clustered_realistic` produces coverage within tolerance of the binary-arm baseline (degradation expected but bounded; numerical target captured during sweep).

## 13. Documentation publishing + cross-references

- [ ] 13.1 Run `./scripts/run-tests.sh docs` locally (the docs tier: sphinx `-W`, executable `{testcode}` blocks, frontmatter, intra-site xrefs). Confirm `docs/concepts/multi-arm-hurdle-bcf.md` and the corrected `result-objects.md` render cleanly with no broken cross-references.
- [ ] 13.2 Run the docs frontmatter validator on every modified / created doc; confirm clean.
- [ ] 13.3 Run the docs drift detector against the polished tier; confirm the new + updated docs don't drift past the change-archive date.
- [ ] 13.4 Confirm `docs/coverage-baseline.json` reflects the net public-symbol coverage delta (new docstrings up, `compute_channel_correction` removal down) and CI stays green.
- [ ] 13.5 Any doc that forward-references not-yet-landed API uses the `xfail(strict)` registry in `tests/test_docs/test_executable_examples.py` so it flips loudly when the API lands.

## 14. Pre-archive cleanup

- [ ] 14.1 Run `openspec validate multi-arm-joint-hurdle-bcf` — confirm clean.
- [ ] 14.2 Run `/opsx:verify multi-arm-joint-hurdle-bcf` (or the verify skill manually) — confirm clean. Drift detector pre-vs-post on the polished tier for any change touching `src/pytyche/bcf/**/*.py`.
- [ ] 14.3 Confirm `docs/concepts/bcf-calibration-at-scale.md` carries the `compute_channel_correction` removal note and no doc still references the removed symbol.
- [ ] 14.4 Confirm the bartz vendor pin is unchanged from the start of this change (no submodule bump, no vendor patch).
- [ ] 14.5 Confirm the `bcf-public-api` and `generator-core` standing specs reflect the modified requirements post-archive (the spec deltas land in the standing specs — including the `compute_channel_correction` removal from the reachable-symbols requirement).
