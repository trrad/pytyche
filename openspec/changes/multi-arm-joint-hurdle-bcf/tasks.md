## 1. Pre-migration baseline capture

- [ ] 1.1 Confirm the apply-base. `bartz-interface-migration` is NOT a functional gate (multi-arm generalizes pytyche's own kernels with `jnp.linalg`; it consumes no bartz mixed/multivariate State). This change lands BEFORE `pytyche-l2-power-user-api`, so it targets the current `fit_joint_hurdle_bcf` / `JointGPUBCFResult` names (L2 renames over it later). Note the base before starting.
- [ ] 1.2 Capture pre-change binary-arm fingerprints for `fit_joint_hurdle_bcf` (single + multi-chain) at the locked baselines: `BASELINE_JOINT_SINGLE`, `BASELINE_JOINT_MULTI`. Snapshot every output array on the result dataclass to `tests/test_bcf/baselines/multi_arm_pre_binary_arm.json`. (GPU tier — runs on the local dev GPU.)
- [ ] 1.3 Capture pre-change `_compute_basis(Z)` outputs on a small seeded K = 2 Z array; snapshot to the same baseline directory.
- [ ] 1.4 Capture pre-change `clustered_realistic` template output at `seed=42` (no K kwarg); snapshot to `tests/test_generate/baselines/clustered_realistic_pre.json`.
- [ ] 1.5 Run the existing four-layer contract suite on `main` (pre-change) and confirm all layers pass; this is the "we know the starting point is green" guard.

## 2. Documentation + type stubs (doc-first workflow per api-design-notes §10)

Per the v0.2 workflow shift (docs/specs/types → tests → implementation), the public-facing documentation and type stubs are drafted FIRST. The tests in §4–§9 are derived from "make the documented examples work."

- [ ] 2.1 Draft `docs/concepts/multi-arm-hurdle-bcf.md` — Option 1 / 2 / 3 trade-off table, decision rationale for Option 3, cross-arm prognostic sharing argument, the K-vector leaf math at a conceptual level (Stage 1b multivariate leaf posterior; **scalar** Stage-2 severity precision), the compose-kernel seam (the jointly-sampled `(K − 1)` contrast posterior the recommendation engine reads `P(arm_k best)` from), and a K = 3 worked example with numerical output. Cites Zhang & Misra 2022 for the coarse-personalization empirical anchor. Set `review-state: drafting`, `last-human-review: <change-start-date>`, `depends-on: [src/pytyche/bcf/hurdle/model.py, src/pytyche/bcf/hurdle/compose.py, src/pytyche/bcf/preprocess.py]`.
- [ ] 2.2 Extend the `fit_joint_hurdle_bcf` docstring (`src/pytyche/bcf/hurdle/model.py`) to cover K-arm `Z` encoding, the K = 2 / K ≥ 3 dispatch boundary, and the K-shaped result field inventory (visitor-major `(n, S_total, …)`). Autodoc renders this into the `pytyche.bcf.hurdle.model` reference page; confirm the page builds.
- [ ] 2.3 Correct `docs/concepts/result-objects.md` — the drafted doc prints the wrong axis convention (`(num_chains, num_mcmc, n, K)`) and a `(K − 1, K − 1)` `tau0_samples`. Fix to visitor-major `(n, S_total, K)` / `(n, S_total, K − 1)` shapes with scalar `tau0_samples (S_total,)` and the scalar `1 / tau0_samples` `sigma2_samples` property. Bump `last-human-review`. Prune the `compute_channel_correction` line from `docs/concepts/glossary.md`.
- [ ] 2.4 Update `docs/concepts/sequential-targeting.md` — replace the K = 2 framing in code examples; cite Option 3 as the v0.2 multi-arm estimator with a link to the new multi-arm-hurdle-bcf concept doc.
- [ ] 2.5 Update `docs/scratch/bartz-bcf-gpu-plan.md` — describe the K ≥ 3 multivariate **leaf-posterior** update as a pytyche-side `jnp.linalg` generalization of the existing scalar kernel, and make explicit that the severity precision stays scalar. The joint hurdle kernel uses bartz only as tree-array utilities (no bartz multivariate-State dispatch).
- [ ] 2.6 Draft the extended `JointGPUBCFResult` field inventory in `src/pytyche/bcf/config.py` (legacy fields + new `p_samples`/`sev_samples (n, S_total, K)` + `rpv_cate_samples (n, S_total, K − 1)`, all `Optional`; `tau0_samples` stays scalar `(S_total,)`). Add a class-level docstring documenting the dispatch (legacy populated at K = 2, multi-arm populated at K ≥ 3, never both; `rpv_cate_samples` populated in both).
- [ ] 2.7 Draft updated docstrings for `_compute_basis`, the tau-forest multivariate body in `_hurdle_step_forest`, `_hurdle_sufficient_stats*`, and `_compose_rpv_cate_jax` covering the K-arm dispatch.
- [ ] 2.8 Update `docs/coverage-baseline.json` for the net public-symbol coverage delta (new docstring content increases coverage; the `compute_channel_correction` removal decreases it — confirm the baseline moves consistently and CI stays green).

## 3. Implement `_compute_basis(Z)` multi-arm contrast coding

- [ ] 3.1 Extend `src/pytyche/bcf/preprocess.py:_compute_basis` to dispatch on `K = int(Z.max()) + 1`. K = 2 returns the existing `(n,)` shape (unchanged code). K ≥ 3 returns `(n, K − 1)` treatment-vs-control reference contrast matrix per design.md §`_compute_basis Z multi-arm contrast coding`.
- [ ] 3.2 Pure-math test: verify the K = 2 path returns the locked baseline bit-identically (snapshot from §1.3).
- [ ] 3.3 Pure-math test: K = 3 contrast coding matches design.md spec (`+0.5` for treatment, `-0.5` for control, `0` for other arms; column j codes treatment j + 1).
- [ ] 3.4 Pure-math test: K = 10 stress shape verifies the matrix structure scales (column counts, baseline values).
- [ ] 3.5 Snapshot K = 3 and K = 10 outputs to `tests/test_bcf/baselines/compute_basis_multi_arm.json` for fingerprint tracking.

## 4. Implement multivariate sufficient statistics

- [ ] 4.1 Extend the tau-forest accumulators in `src/pytyche/bcf/lml.py` (`_hurdle_sufficient_stats*` / the fused NN variants) to dispatch on `basis.ndim`. Scalar basis (mu forest, K = 2) routes to the existing accumulator. The `(n, K − 1)` tau basis computes per-leaf vector + matrix sufficient statistics: `sum_hr: (num_leaves, K − 1)` and `sum_h2: (num_leaves, K − 1, K − 1) = Σ basis·basisᵀ` (depends on the arm mix of the leaf, not a count).
- [ ] 4.2 Pure-math test: K = 2 / mu-forest scalar outputs match the locked baseline bit-identically.
- [ ] 4.3 Pure-math test: K = 3 multivariate stats accumulate correctly on a hand-constructed example (control fills off-diagonals; treatment-j hits one diagonal).
- [ ] 4.4 Linearity test (multi-arm): scaling the basis by α scales the first-order stats by α and the second-order (matrix) stats by α² per-element.

## 5. Implement the tau-forest Stage 1b multivariate leaf update

The mu forest stays scalar; only the tau-forest invocation (`basis.ndim == 2`) carries vector leaves. **Stage 2 (`tau_0`) is unchanged — scalar Gamma draw at every K.** v0.2 ships the correctness-first, in-scan path (no precompute hoist); see design.md §`Implementation approach`.

- [ ] 5.1 Extend `src/pytyche/bcf/hurdle/step.py:_hurdle_step_forest` to dispatch on `basis.ndim`. `1` (scalar) routes to the existing body (zero code change for binary-arm and the mu forest). `2` (`(n, K − 1)`) routes to a new multivariate NN body for the tau-forest treatment leaves. The NG `per_leaf_gamma` body stays scalar / K = 2.
- [ ] 5.2 Implement the Stage 1b multivariate Normal-Normal conjugate per-leaf update, in-scan: scatter per-leaf `(K − 1)` `sum_hr` and `(K − 1, K − 1)` `sum_h2`; the leaf posterior is `Normal((sum_h2 + tau_prior_matrix)^{-1} @ sum_hr, (sum_h2 + tau_prior_matrix)^{-1})` with `tau_prior_matrix = (1 / tau_prior_var) · I` (fixed diagonal); Cholesky-solve + correlated MV draw via `jnp.linalg`. The residual backfit becomes `r -= (leaf_vec · basis_v)` per visitor.
- [ ] 5.3 Confirm Stage 2 is byte-unchanged: the scalar `tau_0` Gamma draw in `model.py` runs identically at every K (severity residual `sev_combined` is scalar per visitor — `tau_sev · basis` is a dot product). No Wishart, no matrix precision.
- [ ] 5.4 Pure-math test: K = 2 / mu-forest path bit-identical to baseline (leaf draw + Stage 2 outputs unchanged).
- [ ] 5.5 Pure-math test: K = 3 path produces a sensible posterior on a hand-constructed example (leaf mean recovers the truth direction; the `(K − 1, K − 1)` posterior covariance is symmetric positive-definite — this is the *leaf* covariance, not a result field).
- [ ] 5.6 Perf note: leave a `# perf-follow-up` marker where the structure-only `sum_h2`/factorization could be hoisted to the parallel stage (gated on the §11 K = 10 characterization).

## 6. Per-arm composition kernel (the result-producing seam)

`_compose_rpv_cate_jax` is what populates the result's channel + RPV arrays per draw; the binary version hardcodes `b0, b1 = -0.5, 0.5`. This phase generalizes it (and `_hurdle_evaluate_dual_forest`) so the K-arm result fields are actually produced.

- [ ] 6.1 Extend `src/pytyche/bcf/kernels.py:_hurdle_evaluate_dual_forest` to evaluate the `(K − 1)`-vector tau leaves (returns per-channel `(…, K − 1)` predictions at K ≥ 3).
- [ ] 6.2 Extend `src/pytyche/bcf/hurdle/compose.py:_compose_rpv_cate_jax` to dispatch on K: produce per-arm `p`/`sev` for all K arms via the per-arm basis codes (`Φ(mu + basis_k · tau_vec)`), and the **jointly-sampled** `(K − 1)` RPV contrast vector per draw (`rpv_j = p_{j+1}·sev_{j+1} − p_0·sev_0`). K = 2 reproduces the existing scalar contrast bit-identically.
- [ ] 6.3 Thread the per-arm channel-mean accumulators in `model.py` so `p_samples`/`sev_samples (n, S_total, K)` and `rpv_cate_samples (n, S_total, K − 1)` assemble in the visitor-major convention.
- [ ] 6.4 Pure-math test: K = 2 composition bit-identical to the legacy path. K = 3: per-arm `p ∈ [0, 1]`, RPV contrast identity holds per draw.

## 7. Extend `JointGPUBCFResult` field inventory + dispatch

- [ ] 7.1 Update `src/pytyche/bcf/config.py:JointGPUBCFResult` to carry the legacy fields AND the new multi-arm fields (`p_samples`/`sev_samples (n, S_total, K)`, `rpv_cate_samples (n, S_total, K − 1)`), all `Optional`. `tau0_samples` stays scalar `(S_total,)`. Document the dispatch in the class docstring.
- [ ] 7.2 Update the `RESULT_FIELDS_SNAPSHOTS_V2` baseline (per the modified `BCF result dataclasses preserve shape and derived properties` spec scenario) — captures the FULL updated dataclass field inventory (including `p0_mean`/etc., `tau_hat_quantiles`, `topology_history`).
- [ ] 7.3 Confirm the `sigma2_samples` property is unchanged: scalar `1.0 / tau0_samples` at every K (no matrix-inverse branch).
- [ ] 7.4 Layer 0 test: dataclass field inventory matches the updated snapshot.
- [ ] 7.5 Layer 3 test: at K = 2, legacy channel fields populated (when retained), `p_samples`/`sev_samples` None; at K = 3, multi-arm fields populated, legacy paired fields None; `rpv_cate_samples` populated in both.

## 8. Remove `compute_channel_correction`

The semiparametric per-segment correction is a failed prototype (per `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction`) with no live consumers — it is removed, not extended to K-arm. See design.md §`compute_channel_correction is removed`.

- [ ] 8.1 Delete `src/pytyche/bcf/hurdle/correction.py`.
- [ ] 8.2 Remove the `compute_channel_correction` re-export from `src/pytyche/__init__.py` (and `__all__`).
- [ ] 8.3 Remove the `compute_channel_correction` entries from `tests/test_bcf/test_contract.py` (signature snapshot, import scenario, reachable-symbols list) and any `BASELINE_CORRECTION` fixture.
- [ ] 8.4 Update `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction` with a one-line "removed from the public API (2026-06)" status; prune the `compute_channel_correction` line from `docs/concepts/glossary.md` (done in §2.3).
- [ ] 8.5 Confirm the "BCF public symbols are reachable at canonical paths" contract test passes with the symbol gone (the spec delta drops it from the reachable set).

## 9. Extend the generator stack for K-arm `clustered_realistic`

- [ ] 9.1 Extend `MetricMode` (`src/pytyche/generators/core.py`) to carry per-arm hurdle surfaces (length-K lists) for K ≥ 3, preserving the paired `p0/p1/m0/m1/sigma0/sigma1_surface` form bit-identically at K = 2. `compute_potential_outcomes` reads K from the `MetricMode` arm count.
- [ ] 9.2 Extend `AssignmentConfig` to carry a K-categorical assignment field (default uniform `[1/K, …, 1/K]` at K > 2; `treatment_allocation=0.5` preserved at K = 2 with its `(0, 1)` validation).
- [ ] 9.3 Extend `src/pytyche/generators/scenarios.py:_template_clustered_realistic` (`TEMPLATES["clustered_realistic"]`) to accept a `K` kwarg (default 2). K = 2 is bit-identical to pre-change (snapshot §1.4 must match). K ≥ 3 constructs per-arm conversion + severity surfaces per cluster with deterministic per-seed behavior, preserving the four-cluster mixture structure.
- [ ] 9.4 Extend `compute_potential_outcomes` + `TruthResult` to dispatch on K: K = 2 populates the legacy paired fields; K ≥ 3 populates the per-arm list fields (`p_values`/`m_values`/`sigma_values`, length K). Document the dispatch on the (frozen) dataclass.
- [ ] 9.5 Extend `build_truth` to dispatch on K. K = 2 returns the legacy `CalibrationTruth` with scalar-array `true_tau`. K ≥ 3 returns a `CalibrationTruth` whose `true_tau` is a list of K − 1 per-contrast arrays. Confirm no downstream calibration consumer assumes a single array (K = 2 form unchanged).
- [ ] 9.6 Extend `assign_and_observe` to accept the K-categorical assignment. Default at K = 2 is 50/50 (unchanged); default at K > 2 is uniform. Per-arm outcomes sampled from the appropriate distribution.
- [ ] 9.7 Tests: K = 2 outputs bit-identical to baseline; K = 3 outputs match a new pinned snapshot; K = 10 outputs verify per-arm shape scaling; assignment balance per the generator-core spec scenarios.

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

- [ ] 12.1 Layer 3 invariant: at K = 3, RPV decomposition identity holds per contrast per draw — `rpv_cate_samples[:, draw, j] == p_samples[:, draw, j + 1] * sev_samples[:, draw, j + 1] - p_samples[:, draw, 0] * sev_samples[:, draw, 0]` within `1e-5` (visitor-major indexing).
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
