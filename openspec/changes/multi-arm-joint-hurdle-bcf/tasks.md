## 1. Pre-migration baseline capture

- [ ] 1.1 Confirm the apply-base. `bartz-interface-migration` is NOT a functional gate (multi-arm generalizes pytyche's own kernels with `jnp.linalg`; it consumes no bartz mixed/multivariate State). If `pytyche-l2-power-user-api` has landed, this change targets the renamed `fit_hurdle_bcf(pooling="joint")` / `HurdleBCFResult`; if not, it targets `fit_joint_hurdle_bcf` / `JointGPUBCFResult` and L2 renames over it. Note which base applies before starting.
- [ ] 1.2 Capture pre-change binary-arm fingerprints for `fit_joint_hurdle_bcf` (single + multi-chain) at the locked baselines: `BASELINE_JOINT_SINGLE`, `BASELINE_JOINT_MULTI`. Snapshot every output array on the result dataclass to `tests/test_bcf/baselines/multi_arm_pre_binary_arm.json`.
- [ ] 1.3 Capture pre-change `_compute_basis(Z)` outputs on a small seeded K = 2 Z array; snapshot to the same baseline directory.
- [ ] 1.4 Capture pre-change `compute_channel_correction` outputs on a small seeded K = 2 input (corresponding to `BASELINE_CORRECTION`); snapshot.
- [ ] 1.5 Capture pre-change `clustered_realistic` template output at `seed=42` (no K kwarg); snapshot to `tests/test_generate/baselines/clustered_realistic_pre.json`.
- [ ] 1.6 Run the existing four-layer contract suite on `main` (pre-change) and confirm all layers pass; this is the "we know the starting point is green" guard.

## 2. Documentation + type stubs (doc-first workflow per api-design-notes §10)

Per the v0.2 workflow shift (docs/specs/types → tests → implementation), the public-facing documentation and type stubs are drafted FIRST. The tests in §6–§9 are derived from "make the documented examples work."

- [ ] 2.1 Draft `docs/concepts/multi-arm-hurdle-bcf.md` — Option 1 / 2 / 3 trade-off table, decision rationale for Option 3, cross-arm prognostic sharing argument, K-vector leaf math at a conceptual level, K = 3 worked example with numerical output. Cites Zhang & Misra 2022 for the coarse-personalization empirical anchor. Set `review-state: drafting`, `last-human-review: <change-start-date>`, `depends-on: [src/pytyche/bcf/hurdle/model.py, src/pytyche/bcf/hurdle/correction.py, src/pytyche/bcf/preprocess.py]`.
- [ ] 2.2 Update `docs/reference/pytyche.bcf.hurdle.compose.md` — extend `fit_joint_hurdle_bcf` docstring to cover K-arm Z encoding, the K = 2 / K ≥ 3 dispatch boundary, and the K-shaped result dataclass field inventory. Bump `last-human-review`.
- [ ] 2.3 Update `docs/reference/pytyche.bcf.hurdle.correction.md` — extend `compute_channel_correction` docstring to cover the multi-arm input shapes and K − 1 contrast output shape. Bump `last-human-review`.
- [ ] 2.4 Update `docs/concepts/sequential-targeting.md` — replace the K = 2 framing in code examples; cite Option 3 as the v0.2 multi-arm estimator with link to the new multi-arm-hurdle-bcf concept doc.
- [ ] 2.5 Update `docs/concepts/bartz-bcf-gpu-plan.md` — describe the K ≥ 3 multivariate leaf-posterior and precision updates as pytyche-side `jnp.linalg` generalizations of the existing scalar kernels. Make clear the joint hurdle kernel uses bartz only as tree-array utilities (no bartz multivariate-State dispatch).
- [ ] 2.6 Draft type stubs in `src/pytyche/bcf/config.py` for the extended `JointGPUBCFResult` field inventory (legacy fields + new per-arm fields, all `Optional`). Add a class-level docstring documenting the dispatch (legacy populated at K = 2, multi-arm populated at K ≥ 3, never both).
- [ ] 2.7 Draft updated docstrings for `_compute_basis`, `_hurdle_step_forest`, `_hurdle_sufficient_stats*`, and `compute_channel_correction` covering the K-arm dispatch. These docstrings drive the autodoc reference pages and surface the public-facing K-arm contract.
- [ ] 2.8 Update `docs/coverage-baseline.json` with the new public-symbol coverage targets (new docstring content increases coverage; existing baseline must not regress).

## 3. Stage-2 precision sampler decision (the one bartz touchpoint)

The joint hurdle kernel home-rolls its inference, so there are no bartz step/State primitives to verify or consume. The only place a bartz primitive *could* be reused is the Stage-2 `(K−1)×(K−1)` Wishart precision draw.

- [ ] 3.1 Decide reuse-vs-reimplement for the Wishart-Bartlett sampler. Option A: reimplement in jnp (~10 lines: Cholesky of the posterior scale matrix, lower-triangle standard normals + chi/gamma diagonal) — no vendor change. Option B: re-export `bartz.mcmcstep._step._sample_wishart_bartlett` to the public surface (one-line vendor patch) and call it. Default to Option A unless the bartz routine carries numerical hardening worth inheriting.
- [ ] 3.2 Confirm the chosen sampler returns a symmetric positive-definite `(K−1, K−1)` matrix and degenerates to the scalar `tau_0` Gamma draw at K = 2 within the fingerprint tolerance (Stage-2 K = 2 path must stay bit-identical via the dispatch boundary).
- [ ] 3.3 (If Option B) add the re-export to the vendor fork and advance the submodule pin; otherwise no vendor change.

## 4. Implement `_compute_basis(Z)` multi-arm contrast coding

- [ ] 4.1 Extend `src/pytyche/bcf/preprocess.py:_compute_basis` to dispatch on `K = int(Z.max()) + 1`. K = 2 returns the existing `(n,)` shape (unchanged code). K ≥ 3 returns `(n, K − 1)` treatment-vs-control reference contrast matrix per design.md §`_compute_basis Z multi-arm contrast coding`.
- [ ] 4.2 Pure-math test: verify the K = 2 path returns the locked baseline bit-identically (snapshot from §1.3).
- [ ] 4.3 Pure-math test: K = 3 contrast coding matches design.md spec (`+0.5` for treatment, `-0.5` for control, `0` for other arms; column j codes treatment j + 1).
- [ ] 4.4 Pure-math test: K = 10 stress shape verifies the matrix structure scales (column counts, baseline values).
- [ ] 4.5 Snapshot K = 3 and K = 10 outputs to `tests/test_bcf/baselines/compute_basis_multi_arm.json` for fingerprint tracking.

## 5. Implement multivariate sufficient statistics

- [ ] 5.1 Extend `src/pytyche/bcf/lml.py:_hurdle_sufficient_stats*` to dispatch on K. K = 2 routes to the existing scalar accumulator. K ≥ 3 computes per-leaf vector + matrix sufficient statistics from the `(n, K − 1)` basis: `sum_hr: (num_leaves, K − 1)` and `sum_h2: (num_leaves, K − 1, K − 1)`.
- [ ] 5.2 Pure-math test: K = 2 scalar outputs match the locked baseline bit-identically.
- [ ] 5.3 Pure-math test: K = 3 multivariate stats accumulate correctly on a hand-constructed example.
- [ ] 5.4 Linearity test (multi-arm): scaling the basis by α scales the first-order stats by α and the second-order stats by α² per-element.

## 6. Implement `_hurdle_step_forest` Stages 1b + 2 multivariate updates

- [ ] 6.1 Extend `src/pytyche/bcf/hurdle/step.py:_hurdle_step_forest` to dispatch on K. K = 2 routes to the existing scalar Stages 1b + 2 (zero code change for the binary-arm path). K ≥ 3 routes to a new multivariate path implemented in pytyche with `jnp.linalg` (per-leaf Cholesky solve + multivariate-normal draw); only the NN/homoscedastic body (`sequential_body_nn`) is generalized — the NG `per_leaf_gamma` body stays K = 2.
- [ ] 6.2 Implement Stage 1b multivariate Normal-Normal conjugate per-leaf update: posterior is `Normal((sum_h2 + tau_prior_matrix)^{-1} @ sum_hr, (sum_h2 + tau_prior_matrix)^{-1})` per leaf.
- [ ] 6.3 Implement Stage 2 multivariate Normal-Inverse-Wishart precision update: posterior precision matrix updated from the joint sufficient statistics; Wishart prior `df = K`, scale matrix proportional to identity (recovers Inverse-Gamma exactly at K = 2).
- [ ] 6.4 Pure-math test: K = 2 path bit-identical to baseline (Stage 1b + 2 outputs unchanged).
- [ ] 6.5 Pure-math test: K = 3 path produces a sensible posterior on a hand-constructed example (mean recovers the truth direction; precision matrix is positive-definite).

## 7. Extend `JointGPUBCFResult` field inventory + dispatch

- [ ] 7.1 Update `src/pytyche/bcf/config.py:JointGPUBCFResult` to carry the legacy fields AND the new multi-arm fields, all `Optional[jax.Array]`. Document the dispatch (legacy populated at K = 2, multi-arm populated at K ≥ 3) in the class docstring.
- [ ] 7.2 Update `RESULT_FIELDS_SNAPSHOTS_V2` baseline (per the modified `BCF result dataclasses preserve shape and derived properties` spec scenario) — captures the updated dataclass field inventory.
- [ ] 7.3 Update the `sigma2_samples` property to dispatch on the shape of `tau0_samples`: scalar `1 / tau0_samples` at K = 2 (existing code), matrix inverse at K ≥ 3.
- [ ] 7.4 Layer 0 test: dataclass field inventory matches the updated snapshot.
- [ ] 7.5 Layer 3 test: at K = 2, all legacy fields populated, multi-arm fields None; at K = 3, all multi-arm fields populated, legacy fields None.

## 8. Extend `compute_channel_correction` to per-arm IPW

- [ ] 8.1 Extend `src/pytyche/bcf/hurdle/correction.py:compute_channel_correction` to accept either binary-arm `(p0, p1, sev0, sev1, ...)` inputs or multi-arm `(p, sev, ...)` inputs. Dispatch on the shape of `p`: 2D `(n, S)` → binary-arm path (bit-identical to pre-change); 3D `(n, S, K)` → multi-arm path with per-arm IPW.
- [ ] 8.2 Implement per-arm IPW math per design.md §`compute_channel_correction per-arm IPW`. For each contrast j ∈ {1, ..., K − 1}, weight on visitor v is `1 / pi[v, j]` if `Z[v] == j`, `1 / pi[v, 0]` if `Z[v] == 0`, else 0.
- [ ] 8.3 Output keys `gate_channel`, `gate_rpv`, `gate_log` at K ≥ 3 have shape `(K − 1, num_segments, S)` per design.md.
- [ ] 8.4 Pure-math test: binary-arm signature returns bit-identical outputs to baseline (snapshot from §1.4).
- [ ] 8.5 Pure-math test: K = 3 multi-arm correction produces sensible per-contrast outputs; spot-check the IPW weights match expectations on a hand-constructed input.
- [ ] 8.6 Reduction test: K = 2 inputs rephrased as multi-arm tensors (`p: (n, S, 2)`, `pi: (n, 2)`) through the multi-arm code path reproduce binary-arm outputs within `1e-5`.

## 9. Extend generator stack for K-arm `clustered_realistic`

- [ ] 9.1 Extend `pytyche.generate.scenarios.clustered_realistic` to accept a `K` kwarg (default 2). K = 2 path is bit-identical to pre-change (snapshot §1.5 must match). K ≥ 3 constructs per-arm conversion + severity surfaces per cluster with deterministic per-seed behavior.
- [ ] 9.2 Extend `compute_potential_outcomes` to dispatch on K. K = 2 populates the legacy paired fields on `TruthResult`. K ≥ 3 populates the per-arm list fields.
- [ ] 9.3 Extend `TruthResult` dataclass to carry both the legacy paired fields and the per-arm list fields, all `Optional`. Document the dispatch.
- [ ] 9.4 Extend `build_truth` to dispatch on K. K = 2 returns the legacy `CalibrationTruth` with scalar `true_tau`. K ≥ 3 returns a `CalibrationTruth` where `true_tau` is a list of K − 1 per-contrast arrays.
- [ ] 9.5 Extend `AssignmentConfig` and `assign_and_observe` to accept K-categorical assignment probabilities. Default at K = 2 is 50/50 (unchanged). Default at K > 2 is uniform `[1/K, ..., 1/K]`.
- [ ] 9.6 Tests: K = 2 outputs bit-identical to baseline; K = 3 outputs match a new pinned snapshot; K = 10 outputs verify per-arm shape scaling.

## 10. Layer 2 fingerprint capture + verification gate

This is the load-bearing verification gate. The binary-arm fingerprints MUST be bit-for-bit preserved; the multi-arm fingerprints are added to the permanent contract suite.

- [ ] 10.1 Run the existing `BASELINE_JOINT_SINGLE` and `BASELINE_JOINT_MULTI` fingerprint tests post-change. EVERY output array MUST be bit-identical to the snapshot captured in §1.2. If anything differs, the K = 2 dispatch boundary leaked — investigate and fix.
- [ ] 10.2 Run `fit_joint_hurdle_bcf` on the new K = 3 baseline DGP (small seeded `clustered_realistic` with `K=3, seed=42, num_chains=1, num_mcmc=200, num_burnin=200`). Capture all outputs to `tests/test_bcf/baselines/baseline_joint_k3.json` as `BASELINE_JOINT_K3`.
- [ ] 10.3 Run `fit_joint_hurdle_bcf` on the new K = 10 stress baseline (smaller `n`, `K=10, seed=42, num_chains=1, num_mcmc=100, num_burnin=100`). Capture all outputs to `tests/test_bcf/baselines/baseline_joint_k10.json` as `BASELINE_JOINT_K10`.
- [ ] 10.4 Add the K = 3 and K = 10 fingerprint scenarios to `tests/test_bcf/test_contract.py` as Layer 2 tests with `@pytest.mark.gpu`.
- [ ] 10.5 Run the four-layer contract suite end-to-end. All four layers (surface, pure-math, fingerprint, invariants) MUST pass; binary-arm baselines bit-identical, multi-arm baselines establish the new reference.

## 11. Performance characterization

- [ ] 11.1 Run the existing K = 2 benchmark suite (e.g., `bench/joint_hurdle_bcf_smoke.py` or equivalent). Wall-clock matches the prior reference within sampling tolerance (no regression on binary-arm).
- [ ] 11.2 Run a K = 3 benchmark on the canonical dev GPU at production-realistic sizes (e.g., `n = 50_000`, `num_chains = 4`, `num_mcmc = 2000`). Capture wall-clock + GPU memory usage. Compare to the K = 2 reference; expected scale-up roughly 1.5× per design.md §`Performance`.
- [ ] 11.3 Run a K = 10 benchmark at smaller `n = 5_000`. Capture wall-clock + memory. Document the K-scale-up cost in `docs/concepts/multi-arm-hurdle-bcf.md` §`Performance characteristics`.
- [ ] 11.4 Capture the benchmark numbers into a `bench/multi_arm_baseline.json` artifact alongside the K = 2 reference for future regression tracking.

## 12. Multi-arm invariant + correctness tests

- [ ] 12.1 Layer 3 invariant: at K = 3, RPV decomposition identity holds per contrast per draw (`rpv_cate_samples[chain, draw, :, j] == p_samples[chain, draw, :, j + 1] * sev_samples[chain, draw, :, j + 1] - p_samples[chain, draw, :, 0] * sev_samples[chain, draw, :, 0]` within `1e-5`).
- [ ] 12.2 Layer 3 invariant: `p_samples` lies in `[0, 1]` element-wise across all arms.
- [ ] 12.3 Layer 3 invariant: `tau0_samples` at K = 3 is symmetric positive-definite per `(chain, draw)` slice.
- [ ] 12.4 Layer 3 invariant: `sigma2_samples == np.linalg.inv(tau0_samples)` element-wise within `1e-7` at K = 3.
- [ ] 12.5 SBC smoke test: 50-seed SBC sweep at K = 3 on `clustered_realistic` produces coverage within tolerance of binary-arm baseline (degradation expected but bounded; numerical target captured during sweep).

## 13. Documentation publishing + cross-references

- [ ] 13.1 Run `sphinx-build` locally on `docs/`. Confirm `docs/concepts/multi-arm-hurdle-bcf.md` renders cleanly with no broken cross-references.
- [ ] 13.2 Run the docs frontmatter validator on every modified / created doc; confirm clean.
- [ ] 13.3 Run the docs drift detector against the polished tier; confirm the new + updated docs don't drift past the change-archive date.
- [ ] 13.4 Update `docs/coverage-baseline.json` if public-symbol docstring coverage moved (it should stay ≥ baseline).

## 14. Pre-archive cleanup

- [ ] 14.1 Run `openspec validate multi-arm-joint-hurdle-bcf` — confirm clean.
- [ ] 14.2 Run `/opsx:verify multi-arm-joint-hurdle-bcf` (or the verify skill manually) — confirm clean. Drift detector pre-vs-post on the polished tier for any change touching `src/pytyche/bcf/**/*.py` (the proposal flagged the public surface; this is the empirical backstop).
- [ ] 14.3 Confirm Documentation Impact's `unchanged-confirmed` bullets in the proposal still hold post-change (`docs/concepts/bcf-calibration-at-scale.md`).
- [ ] 14.4 Confirm the bartz vendor pin is unchanged from the start of this change (no submodule bump).
- [ ] 14.5 Confirm the `bcf-public-api` and `generator-core` standing specs reflect the modified requirements post-archive (the spec deltas land in the standing specs).
