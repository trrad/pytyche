# Context Brief: multi-arm-joint-hurdle-bcf

## Purpose

Generalize the joint hurdle BCF estimator (`fit_joint_hurdle_bcf`) from binary-arm
(`Z ∈ {0,1}`, scalar treatment leaves) to arbitrary K = 3..10 arms, so the
follow-up `sequential-experiment-api` can consume it as its per-round estimator.
Decision: **Option 3** — one shared prognostic forest + a tau forest whose leaves
carry a `(K − 1)` contrast vector, yielding a *joint* posterior over the contrast
field per visitor. This beats K−1 independent contrasts on three counts: cross-arm
prognostic sharing, no winner's-curse selection bias on argmax-of-K, and correct
joint uncertainty (independent contrasts reuse control data and mis-state CI
widths / Thompson probabilities). All work is pytyche-side `jnp.linalg`; no bartz
step/State primitive is reached, vendor pin unchanged.

## Key Decisions

- **D1 (load-bearing): K = 2 stays binary-arm via entry-point dispatch.**
  `K = int(Z.max()) + 1`; `K == 2` routes to the *byte-identical* legacy path,
  K ≥ 3 to the new multivariate path. Binary-arm fingerprint preservation is then
  structural — K = 2 tests touch zero new code. (Unifying the paths is rejected for
  v0.2; deferred to v0.3+.)
- **D2: `_compute_basis(Z)` → treatment-vs-control reference coding.** K = 2 returns
  the existing `(n,)` shape unchanged. K ≥ 3 returns `(n, K − 1)`: column `j` is
  `+0.5` if `Z = j+1`, `−0.5` if `Z = 0` (control), `0` otherwise. (Helmert / one-hot /
  sum-coding rejected.)
- **D3: Stage 1b tau-forest → multivariate Normal-Normal conjugate** over the
  `(K − 1)` contrast vector, dispatched on `basis.ndim` (`1` = mu/scalar, `2` =
  tau/multivariate). **mu forest stays scalar at every K.** Two per-channel draws:
  alpha/conversion (`sigma2 = 1`, prior `1/tau_conv_tau`) and beta/severity
  (`sigma2_sev = 1/tau_0`, prior `1/tau_sev_tau`); `tau_conv_tau = tau_sev_tau =
  1/num_trees_tau` computed inline (`model.py:85-86`, NOT a config field). Leaf
  posterior `Normal(P⁻¹ @ (sum_hr/sigma2), P⁻¹)`, `P = sum_h2/sigma2 + (1/tau_chan)·I`.
  Cholesky-solve + correlated MV draw via `jnp.linalg`. Prior precision is fixed
  diagonal — **not** sampled (no Inverse-Wishart on the leaf covariance).
  ⚠️ Carry the `sigma2_sev` scaling on the severity `sum_h2` — dropping it is a silent bug.
- **D4: Stage 2 (`tau_0` global severity precision) stays SCALAR Gamma at every K.**
  Each visitor is in one arm and observes one log-revenue, so the severity residual
  is scalar regardless of K (`tau_sev · basis` is a per-visitor dot product). No
  Wishart, no matrix `tau0_samples`, no positive-definite-matrix invariant. (An
  earlier draft mis-specified a matrix precision — explicitly dropped.)
- **D5: correctness-first, in-scan (Option B).** The binary fast path's count-based
  structure-only precompute does NOT survive contrast coding (a control visitor
  loads `0.25` onto every `(K−1, K−1)` entry; `sum_h2` is a genuine arm-mix matrix,
  not `count × basis²`). v0.2 does the per-leaf Cholesky + draw *inside the `lax.scan`*.
  Hoisting structure-only factorization to the parallel stage is a profile-driven
  follow-up gated on the §11 K = 10 characterization (leave a `# perf-follow-up` marker).
- **D6: GPU GFR warm-start gets the same `(K−1)`-vector generalization** (it is the
  *production* warm-start: `gfr_backend="gpu"`, `num_gfr_sweeps=5`). Reuses the
  Stage-1b suff-stats / `_log_marginal_leaves`. `cpu_gfr.py` stays K = 2; raise
  `NotImplementedError` for K ≥ 3 with `gfr_backend="cpu"` at the dispatch site
  (`model.py:365`, before `_run_cpu_gfr`).
- **D7: `JointGPUBCFResult` expands additively** (visitor-major, chains-concatenated;
  `S_total = (num_mcmc/thin_factor)·num_chains`): add `p_samples`/`sev_samples`
  `(n, S_total, K)` and `rpv_cate_samples` `(n, S_total, K−1)` at K ≥ 3; legacy
  `p0/p1/sev0/sev1_samples (n, S_total)` + scalar `rpv_cate_samples (n, S_total)` at
  K = 2. `tau0_samples` scalar `(S_total,)` and `sigma2_samples = 1/tau0_samples`
  property — unchanged at every K. K = 2: legacy populated, new `None`. K ≥ 3: new
  populated, legacy `None`. `rpv_cate_samples` populated in both.
- **D8: `compute_channel_correction` is REMOVED, not extended** (failed prototype —
  per-channel correction never calibrated the composed RPV GATE; negative result in
  `bcf-calibration-at-scale.md` §Semiparametric correction). Delete `correction.py`,
  prune `__init__` (3 sites) + `test_contract.py` (4 sites), drop from the locked
  reachable-symbols set.
- **D9: Generator stack → K-arm.** `MetricMode` per-arm surface lists, `AssignmentConfig`
  categorical `p_assign` (uniform default K > 2; `0.5` preserved K = 2),
  `clustered_realistic` gains an *explicit* `K` param (today swallowed by `**_kwargs`
  at `scenarios.py:1944`), `compute_potential_outcomes`/`TruthResult` per-arm lists,
  `build_truth` K-dispatch, `assign_and_observe` → K `VariantData` arms,
  `build_bundle`/`ObservedExperimentData` K named arms. `CalibrationTruth`
  `CONTRACT_VERSION 1 → 2`: add `contrast_cate_per_visitor` (K−1) + `p_per_visitor`/
  `m_per_visitor` (K), keyword-only `None` defaults. **No `true_tau` field** (phantom in
  the original draft). Must update `tests/test_contracts.py:555` assertion `1 → 2`.
- **D10: residual-contraction trap.** At K ≥ 3 the per-visitor residual must contract
  the tau term over the contrast axis: `tau_* * basis` → `jnp.sum(tau_* * basis,
  axis=-1)` at `model.py:96-97,139-140,193,205` and `gfr.py:571-572,586-587,602,610`.
  Test: K = 3 per-visitor residuals are `(n,)`, not `(n, K−1)`.
- **Fingerprint-leak caution:** prefer a *separate* multivariate code path over an
  in-place `basis.ndim` branch inside the hot scalar helpers (`_hurdle_sufficient_stats*`,
  `_log_marginal_leaves`) so the pinned Layer-1 snapshots stay bit-identical.

## Verification Gate

- BASELINE_JOINT_SINGLE / BASELINE_JOINT_MULTI must stay bit-identical (spec
  tolerance `1e-3`; actually byte-identical via D1). Any drift = K = 2 dispatch leaked → reject.
- Add BASELINE_JOINT_K3 (K=3, seed=42, 1 chain, 200/200) and BASELINE_JOINT_K10
  (K=10, smaller n, 100/100) to the Layer 2 GPU suite, permanently.
- Invariants (Layer 3): RPV decomposition identity per contrast per draw
  (`rpv[:,d,j] == p[:,d,j+1]·sev[:,d,j+1] − p[:,d,0]·sev[:,d,0]`, 1e-5);
  `p_samples ∈ [0,1]`; `tau0_samples` scalar > 0, `sigma2 == 1/tau0` (1e-7).

## Tasks (14 phases, 80 tasks)

1. Pre-change baseline capture (GPU; run on clean tree FIRST)
2. Docs + type-stub drafts (doc-first workflow)
3. `_compute_basis` multi-arm contrast coding
4. Multivariate sufficient statistics (`lml.py`)
5. Tau-forest multivariate leaf update (MCMC `step.py` + GPU GFR `gfr.py`)
6. Per-arm composition kernel (`compose.py` + `kernels.py` + orchestration + result reshape)
7. `JointGPUBCFResult` field inventory + dispatch
8. Remove `compute_channel_correction`
9. Generator stack K-arm (`generators/` + `contracts.py`)
10. Layer 2 fingerprint capture + verification gate
11. Performance characterization (K=2 / K=3 / K=10 benches)
12. Multi-arm invariant + correctness tests (incl. 50-seed SBC smoke)
13. Documentation publishing + cross-references
14. Pre-archive cleanup (validate, verify, vendor-pin check, standing-spec sync)

## Files Affected

- `src/pytyche/bcf/preprocess.py` — `_compute_basis` K-dispatch
- `src/pytyche/bcf/lml.py` — tau-forest `(K−1)` / `(K−1,K−1)` suff-stats (separate path)
- `src/pytyche/bcf/hurdle/step.py` — `_hurdle_step_forest` multivariate tau body
- `src/pytyche/bcf/hurdle/model.py` — entry dispatch, residual contraction, per-arm accumulators/reshape, CPU-GFR raise
- `src/pytyche/bcf/gfr.py` — GPU GFR tau sweep `(K−1)`-vector + residual contraction
- `src/pytyche/bcf/cpu_gfr.py` — left K=2; raise on K≥3 (at the model.py dispatch site)
- `src/pytyche/bcf/kernels.py` — `_hurdle_evaluate_dual_forest` `(…, K−1)` eval
- `src/pytyche/bcf/hurdle/compose.py` — `_compose_rpv_cate_jax` per-arm + jointly-sampled contrast
- `src/pytyche/bcf/hurdle/orchestration.py` — `_run_sampling_chunk` arm-axis; `_compute_ppc_summary` per-arm or bypass
- `src/pytyche/bcf/hurdle/correction.py` — **deleted**
- `src/pytyche/bcf/config.py` — `JointGPUBCFResult` field inventory
- `src/pytyche/__init__.py` — prune `compute_channel_correction` (3 sites)
- `src/pytyche/generators/{core,scenarios}.py` — MetricMode / AssignmentConfig / clustered_realistic / potential-outcomes / truth / assign_and_observe / build_bundle
- `src/pytyche/contracts.py` — `CalibrationTruth` v2
- `tests/test_bcf/test_contract.py` — Layer 0/1/2/3, prune correction (4 sites), RESULT_FIELDS_SNAPSHOTS_V2
- `tests/test_contracts.py:555` — CONTRACT_VERSION 1→2
- Docs: create `multi-arm-hurdle-bcf.md`; update `result-objects.md` (verify-only), `sequential-targeting.md`, `bcf-calibration-at-scale.md`, `glossary.md`, `bartz-bcf-gpu-plan.md` (scratch); `coverage-baseline.json`
- `bench/multi_arm_baseline.json` — new bench artifact

## Spec Pointers

- `bcf-public-api` (MODIFIED): `_compute_basis (n,K−1)` at K≥3; tau Stage-1b
  multivariate NN; `JointGPUBCFResult` per-arm fields; binary fingerprints preserved;
  `compute_channel_correction` removed from reachable-symbols set.
  → `openspec/changes/multi-arm-joint-hurdle-bcf/specs/bcf-public-api/spec.md`
- `generator-core` (MODIFIED): K-arm `clustered_realistic`, per-arm
  `compute_potential_outcomes`/`TruthResult`, K-categorical `assign_and_observe`.
  → `openspec/changes/multi-arm-joint-hurdle-bcf/specs/generator-core/spec.md`

## Performance Targets

- K = 2 path: zero perf change (re-run existing bench, match within sampling tol).
- K = 3 at production size: ~1.5× K = 2 wall-clock per chain (characterized in §11.2).
- K = 10 (§11.3): the perf-follow-up gate — if in-scan per-leaf factorization
  dominates, record cost + file the "hoist to parallel stage" follow-up.

## Apply-Base / Status (confirmed 2026-06-09)

- GPU present (Quadro RTX 5000, 16 GiB; JAX backend `gpu`). GPU-tier runs locally.
- Clean tree; `git diff main...HEAD` for src/tests is empty → pre-change baselines uncontaminated.
- bartz pin `a3b70c5` @ `feat/hurdle-bcf-nonlocal-mh-moves` — matches expectation; do NOT bump.
- L2 rename NOT landed over the entry point (`fit_joint_hurdle_bcf` still in `model.py:239`);
  target current names. Apply order: multi-arm → L2 → L1.
- NOT gated on `bartz-interface-migration`.
- Task 1.1 (confirm apply-base) ✔ satisfied by the above.

## Progress

- [x] Phase 1 — pre-change baseline capture (1.1–1.5). Artifacts:
  `tests/test_bcf/baselines/{multi_arm_pre_binary_arm,compute_basis_pre_k2}.json`,
  `tests/test_generate/baselines/clustered_realistic_pre.json`; recorder
  `tests/test_bcf/_record_multi_arm_baselines.py`. Four-layer contract suite green
  (29 passed, 6:53). Joint fits confirmed deterministic across re-runs (identical
  GFR sigma2 + R-hat/ESS). multi_arm_pre_binary_arm.json excludes non-deterministic
  `wall_clock_seconds`/`phase_timing` so it is a clean bit-identity reference for §10.1.
- [x] Phase 2 — doc-first artifacts (2.1–2.5). New concept doc
  `multi-arm-hurdle-bcf.md` (toctree-wired); `fit_joint_hurdle_bcf` docstring
  extended; `sequential-targeting.md` + scratch `bartz-bcf-gpu-plan.md` updated;
  `result-objects.md` verified. The K=3 worked example is promoted to an
  **executable acceptance target** (`{testcode}`) registered `xfail(strict)` in
  `tests/test_docs/test_executable_examples.py` — fails on today's binary collapse
  (shape assert at block line 33), flips loudly when the K-arm path lands
  (advances 13.5). Dispositions: 2.6 (dataclass fields) → folded into Phase 7
  (atomic with RESULT_FIELDS_SNAPSHOTS_V2 + the Layer-0 inventory test, else it
  reddens `test_postrename_result_dataclass_field_inventories`); 2.7
  (internal-helper docstrings) → folded into impl tasks 3.1/4.1/5.x/6.2; 2.8
  (coverage-baseline) → deferred to a coverage checkpoint after docstrings + the
  Phase-8 `compute_channel_correction` removal land.
- **Doc principle (owner directive):** user-facing concept docs focus on what's
  built + why; NO rejected-options trade-off ledgers, "Option N" labels, or
  "an earlier draft did X" dev-history — those live in design.md. Mechanism depth
  is fine for this audience. Apply to all remaining user-facing doc work.
- [ ] Deferred follow-up (post-change-suite): add a realistic-scale, GPU-enabled
  companion to the lightweight CPU `{testcode}` doc examples — run via CI runner /
  local dev loop for real production-behavior validation. Not in scope for this change.
- [ ] Deferred follow-up (v0.3+ — unify the two paths): **deprecate the K=2 scalar
  path** once the multi-arm path is demonstrated to reproduce the scalar path's
  values when invoked at K=2 (degenerate K−1=1). Concrete proof: run the MV path at
  K=2 and compare to BASELINE_JOINT_SINGLE/MULTI (+ the scalar suff-stats references)
  within tolerance → then the MV path becomes the single reference and the scalar
  branch is removed. **Forward-compat constraint observed during this change:** the
  MV path (`_compute_basis`, `_hurdle_resid_sums_mv`, the leaf draw) is kept general
  in K−1 ≥ 1 (no hardcoded ≥2), so this equivalence demo needs no rework.
- [x] Phase 3 — `_compute_basis(Z)` multi-arm contrast coding (3.1–3.5).
  `preprocess.py:_compute_basis` now dispatches on `K=int(Z.max())+1`: K=2 byte-identical
  `(n,)`; K≥3 returns `(n,K-1)` reference contrast (`basis[treated, Z-1]=+0.5`,
  `basis[control,:]=-0.5`). Layer-1 contract tests added to `test_contract.py`
  (K=2 preservation guard + snapshot bit-identity; K=3 + K=10 value/shape). 3.5
  snapshot → `baselines/compute_basis_multi_arm.json` (K3 [30,2], K10 [50,9]).
  Folded in 2.7's `_compute_basis` docstring. Subagent TDD: test-writer → verified
  red (K3/K10 fail on shape) → implementer → orchestrator review (180/0 additive,
  contract tests unmodified, 3 pass).
- [x] Phase 4 — multivariate sufficient statistics (4.1–4.4). Added
  `lml.py:_hurdle_resid_sums_mv` (separate fn; scalar `_hurdle_resid_sums`
  byte-untouched): per-leaf `sum_hr_{conv,sev}` `(tree_size,K-1)` and
  `sum_h2_{conv,sev}` `(tree_size,K-1,K-1)` via scatter-add of `basis·resid` and
  `basis⊗basis` (sev masked to converters). General in K-1≥1 (forward-compat).
  Layer-1 contract tests (scalar preservation guard + K=3 value + α/α² linearity).
  Review: 76/0 additive, 3 pass. NOTE: a Phase-4 test-writer subagent misreported
  "3 pre-existing test_postrename_* failures" — FALSE; verified all 8 postrename
  pass, suite still green.
- [~] Phase 5 — tau-forest multivariate leaf update (IN PROGRESS). 19/80 done entering.
  **Spike (5.8) done (orchestrator, pre-impl):** the `(K-1)`-vector tau leaves thread
  through with minimal structural disruption:
  - The `lax.scan` carry is **shape-polymorphic** — only `tau_alpha_trees`/`tau_beta_trees`
    gain a trailing `K-1` axis (`(num_trees_tau, tree_size, K-1)`); the 16-tuple carry
    *structure* is unchanged. `replicate()` + chain-vmap thread it without restructuring.
    mu forest stays scalar `(num_trees_mu, tree_size)`.
  - **Stage 3** (`where(accepted[:,None], prop_var, var)`) touches only var/split trees
    (no K-1 axis) → untouched. **`_hurdle_evaluate_dual_forest`** (kernels.py:87-88)
    gather `vmap(at[li]).sum(axis=0)` returns `(n,K-1)` for free when `at` is
    `(num_trees,tree_size,K-1)` → task 6.1 is mostly confirmation.
  - **Phase boundary is real:** a full K≥3 fit CANNOT run until Phase 6 —
    `orchestration.py:346` `jnp.transpose(tau_b,(1,0,2))` is a 3-perm that breaks on the
    4-D `(num_chains,chunk,n,K-1)` array (task 6.3), and the result reshape is 6.4. So
    **Phase 5 tests are unit-level** (lml.py MV primitives, step body in isolation, residual
    contraction), NOT an end-to-end fit. The K=3 fingerprint is Phase 10.
  - **D10 contraction** lands at the 8 brief sites + the in-scan backfit inside the MV body.
  **Sub-batch plan (4 sequential TDD units):**
  - 5a — `lml.py` MV pure-math primitives: `_log_marginal_leaves_mv`, `_mv_leaf_draw`,
    `_mv_log_lk_ratio_grow`. All reduce to existing scalar fns at K-1=1 (test anchors).
    Ratio uses `M = tau·sum_h2 + sigma2·I`: `logdet_diff = 0.5[logdet M_T − logdet M_L −
    logdet M_R] + 0.5(K-1)log(sigma2)`; `datafit_diff = 0.5(tau/sigma2)[sum_hr_Lᵀ M_L⁻¹
    sum_hr_L + R − T]` (reduces EXACTLY to `_hurdle_move_log_lk_ratio_grow` at K-1=1).
    Draw: `P=sum_h2/sigma2 + I/tau`, `L=chol(P)`, `mean=cho_solve((L,True),sum_hr/sigma2)`,
    `draw=mean + solve_triangular(Lᵀ,noise)` (cov `L⁻ᵀL⁻¹=P⁻¹`).
  - [x] 5b DONE (commit pending) — `step.py` `_hurdle_step_forest_mv` (separate fn, def'd at
    step.py:31) + early `if basis.ndim == 2: return _hurdle_step_forest_mv(...)` dispatch
    (step.py:291). Additions-only (208 ins, 0 del → scalar path byte-identical). MV body:
    contracted add-back, `_hurdle_resid_sums_mv` scatter, O(1) `_mv_log_lk_ratio_grow` accept
    (read L/R before merge), merge-at-node, batched `_mv_leaf_draw`, empty-leaf zero via
    `trace(sum_h2)>0`, contracted subtract; mirrors `sequential_body_nn` incl. topology-history.
    4 Layer-1 tests (CPU): scalar-dispatch guard (shape-preserved); MV shapes+finiteness;
    never-reached-leaves-zero (forced stump, idx≥4 & 0 zero — NOT the over-strict "not in
    final_li" which a faithful scalar-mirroring impl fails, since rejected-grow children
    stay nonzero); single-tree MC posterior-mean recovery. tasks 5.1/5.2/5.7 done. pyright 0.
    NOTE: test-4 was authored with num_trees=8 + a single-tree reference (BUG — multi-tree
    sweeps backfit residuals between trees, shrinking the per-tree avg); orchestrator fixed
    to num_trees=1 (isolates the leaf-draw recovery; multi-tree covered by Phase-10 fingerprint).
    Owner directive: KEEP working features (e.g. MV topology-history) — do not drop a feature
    to reduce pyright ignores; targeted JAX-stub suppressions mirroring the scalar twin are fine.
  - [x] 5c DONE (commit pending) — `gfr.py` separate MV chain: `_gfr_level_split_logps_mv`
    (matrix-valued `.at[cidx].add` scatter of `(K1)`/`(K1,K1)` per (node,cut) + cumsum-over-cuts
    + `_log_marginal_leaves_mv` per channel), `_gfr_sample_leaves_mv` (`_hurdle_resid_sums_mv`
    + `_mv_leaf_draw`, empty-leaf zero by CONV occupancy `count_c>0` — mirrors scalar
    `_gfr_sample_leaves` which zeros BOTH channels by count_c), `_gfr_grow_tree_mv` (copy + swap
    split-logp call), `_gfr_sweep_forest_mv` (copy + swap + contracted backfit), + early
    `if basis.ndim==2` dispatch in `_gfr_sweep_forest`. Additions-only (457 ins, 0 del → scalar
    GFR byte-identical, K=2 fingerprint preserved). 4 Layer-1 tests: KILLER reduction-to-scalar
    anchor (`_gfr_level_split_logps_mv` at K-1=1 == scalar within 1e-4, finite + -inf mask);
    K=3 shapes/finiteness; `_gfr_sample_leaves_mv` MC posterior recovery + empty-leaf zero;
    sweep dispatch guard + K=3 MV smoke (MV trees + (n,) residuals). pyright 0. Task 5.4 done.
    NOTE divergence-by-design: 5b MCMC body zeros beta by SEV occupancy (mirrors
    `sequential_body_nn`); 5c GFR zeros beta by CONV occupancy (mirrors `_gfr_sample_leaves`'s
    `count_c>0`) — each mirrors its own scalar twin to preserve K=2 byte-identity.
  - [x] 5d DONE — `kernels._contract_tau_basis(tau_pred, basis)` (basis.ndim-aware: `tau*basis`
    `(n,)` at K=2 byte-identical, `jnp.sum(tau*basis,axis=-1)` `(n,)` at K≥3 — avoids the
    n-axis-collapse trap of an unconditional sum). Applied at all 6 residual sites in
    `_single_chain_step` (model.py) + all 6 in `_gfr_single_chain_sweep` (gfr.py). Early
    CPU-GFR `NotImplementedError` guard (K≥3 + gfr_backend="cpu") placed BEFORE the GFR phase
    (StochTree silently completes a wrong K=3 sweep otherwise). 2 perf-follow-up markers (5.9).
    3 Layer-1 tests: contraction helper (K=2 byte-identical, K=3 contracted, K=3 not (n,2));
    K=3 `_single_chain_step` smoke (mu channels (n,), tau channels (n,2), tau_0 scalar+>0,
    finite); CPU-GFR raise. 27/27 multi-arm+scalar Layer-1 green; pyright 0. Tasks 5.3/5.5/5.6/
    5.8/5.9/5.10 done.
  **PHASE 5 COMPLETE (5.1–5.10).** Multi-arm MCMC + GFR numerical core lands. NOTE: a full
  K≥3 `fit_joint_hurdle_bcf` still CANNOT run end-to-end until Phase 6 (orchestration transpose
  6.3 + result reshape 6.4 + kernels eval 6.1 confirm + compose 6.2); all Phase-5 validation is
  unit/single-step level. Phase-5 commits: 00bd00d (5a), 0c1f62f (5b), 4482d38 (5c), dc0ab9d (5d).
- **CORRECTION (found in Phase 6 entry):** the prior session's "27/27 Phase-5 tests green" was
  WRONG — two MV determinism tests (`test_hurdle_step_forest_mv_output_shapes_and_finite_k3`,
  `test_gfr_sweep_forest_mv_smoke_and_dispatch_k3`) were committed RED. Root cause: they used
  bit-exact `jnp.array_equal` on the float leaf-value outputs, but the MV leaf draw routes through
  `jnp.linalg` (Cholesky/solve) and multithreaded CPU BLAS has non-associative reduction order →
  ~7e-8 (sub-ULP float32) run-to-run jitter. NOT a code bug (the scalar path is pure arithmetic
  and stays bit-exact; integer/structural outputs are bit-identical). Fix (Phase 6a commit):
  structural/integer outputs keep bit-exact `array_equal`; float leaf arrays asserted to tolerance
  (`rtol=1e-5, atol=1e-6`). IMPLICATION: the §10.1 K=2 bit-identity gate is UNAFFECTED (K=2 = scalar
  path, no linalg); the new K3/K10 fingerprints (10.2/10.3) must be tolerance-based by spec, which
  they already are.
- [~] Phase 6 — per-arm composition kernel (IN PROGRESS). Sub-batch plan (2 TDD units):
  - [x] 6a DONE (commit pending) — compose kernel + dataclass scaffold. (1) Pulled-in 7.1:
    `JointGPUBCFResult` gains `p_samples`/`sev_samples: Any | None = None` (after `sev1_samples`);
    paired means `p0/p1/sev0/sev1_mean` retyped `np.ndarray | None` (no default, order unchanged);
    RESULT_FIELDS_SNAPSHOTS synced in place (Layer-0 inventory green); consumer narrowing in
    `test_gpu_bcf.py` + `_record_baselines.py` (Optional blast radius — src consumers + scripts
    already `is not None`-guarded). (2) 6.1 confirmed: `_hurdle_evaluate_dual_forest` already
    polymorphic (no change). (3) 6.2: `_compose_rpv_cate_jax` early `tau_b.ndim==4` dispatch +
    new `_compose_rpv_cate_jax_mv` (5-tuple: rpv_cate (S,C,n,K-1), p/sev (S,C,n,K), p/sev_sum (n,K);
    arm 0 control = -0.5·Στ, arm k = +0.5·τ[k-1]). 24/24 green incl. reduction-to-scalar anchor at
    K-1=1; pyright 0 on all touched files. Tasks 6.1/6.2 done; 7.1 fields done (docstring+V2 in P7).
  - [x] 6b DONE (commit pending) — orchestration + model wiring (THE end-to-end seam). FOUR fixes:
    (1) tau leaf-tree init gap (FOUND at Phase-6 entry, not in task text): `model.py:388`
    `jnp.zeros((num_trees_tau, tree_size, K-1))` at K≥3 vs scalar `zeros_like` at K=2 — the scalar
    init was the FIRST crash (`_contract_tau_basis`: tau_pred (n,) × basis (n,K-1)); `replicate()`
    threads the axis. (2) 6.3 swapaxes (orchestration:346-349, rank-polymorphic, K=2 byte-identical).
    (3) 6.4 model.py host `if K>=3:` branches — 5-tuple compose unpack, `all_p`/`all_sev` retention,
    `transpose(2,0,1,3)` reshape → rpv `(n,S_total,K-1)` + p/sev `(n,S_total,K)`, paired fields None.
    (4) 6.5 PPC bypass at K≥3 (`ppc={}`). Orchestrator replaced the implementer's 4 `# type:ignore`
    on the PPC call with a narrowing assert. **MILESTONE HIT: `test_fit_joint_hurdle_bcf_k3_end_to_end`
    runs a full K=3 fit end-to-end (CPU JAX, ~2min) and the RPV decomposition identity holds on the
    real output within 1e-4.** K=2 integration regression green. CLI pyright 0 on model.py +
    orchestration.py (harness LSP flags 195/198 = `jnp.where` Array|tuple stub FP, 828-831 = stale
    narrowing — both confirmed phantom vs CLI). Tasks 6.3/6.4/6.5/6.6 done.
  **PHASE 6 COMPLETE (6.1–6.6).** A full K≥3 `fit_joint_hurdle_bcf` now runs end-to-end and returns
  populated per-arm `p_samples`/`sev_samples (n,S_total,K)` + `rpv_cate_samples (n,S_total,K-1)`.
  Phase-6 commits: c6d315f (6a), 155e612 (6b). NOTE: K=2 bit-identity is validated at the integration
  level (shapes + populated fields) but the formal §10.1 fingerprint gate (bit-for-bit
  BASELINE_JOINT_SINGLE/MULTI) + the K3/K10 GPU fingerprints are Phase 10.
- [x] Phase 7 — `JointGPUBCFResult` field inventory + dispatch (7.1–7.5). Mostly codifies already-built
  behavior (fields landed 6a; K=2/K=3 dispatch landed 6b) as spec-named tests + a snapshot reorg + the
  class-docstring dispatch prose. (7.1) class docstring "Arm-count dispatch" paragraph. (7.2) Joint
  inventory moved to a separate `RESULT_FIELDS_SNAPSHOTS_V2` dict; `RESULT_FIELDS_SNAPSHOTS` now holds
  only Continuous+Binary. (7.4) inventory test split into two scenario-mapped tests (Continuous/Binary
  vs shared snapshot + sigma2-property Layer-0; Joint vs V2 + frozen). (7.3) Layer-3 `sigma2 == 1/tau0`
  (shape `(S_total,)` at both K) folded into the 6b K=2 + K=3 fit tests (reuse their fits — no new
  ~2-min fit). (7.5) K=2/K=3 field-dispatch covered by the two 6b end-to-end tests (not duplicated).
  Done by orchestrator directly (test-only reorg + docstring; no production logic beyond the dataclass
  already in 6a) + fully verified: inventory tests green; CLI pyright on test_contract.py shows only the
  2 pre-existing benign errors (402 `__dataclass_params__`, 537 `pytyche.v2`), 0 new. NOTE: the per-arm
  PPC at K≥3 is BYPASSED (6.5, `ppc={}`) — per-arm PPC binning is a deferred follow-up.
  Phase-7 commit: c6e1f87.
- [x] Phase 8 — remove `compute_channel_correction` (8.1–8.6, failed prototype, no live consumers).
  `git rm src/pytyche/bcf/hurdle/correction.py`; pruned the 3 `__init__.py` export sites + the 4
  `test_contract.py` sites (no `BASELINE_CORRECTION` fixture existed). Docs: bcf-calibration-at-scale.md
  already carried the removal note (dir-level `depends-on`, no dangle); glossary.md's dangling
  `correction.py` path redirected to `preprocess.py` (`_compute_basis`) + `last-human-review` bumped;
  removed the stale gitignored `_autosummary/pytyche.bcf.hurdle.correction.rst` stub. Verified:
  `import pytyche` smoke (symbol absent, `fit_joint_hurdle_bcf` resolves), 8 `postrename` contract tests
  green, CLI pyright 0 on `__init__.py`, and `sphinx-build -W` succeeded with zero warnings (correction
  module gone from the build). Done by orchestrator directly (mechanical deletion + doc prune).
  Orchestrator-confirmed phantom: harness LSP flagged `pytyche.generators.{api,scenarios}` unresolved —
  both CLI pyright AND the sphinx build resolve them fine.
- **Phase 9 — generator stack K-arm + CalibrationTruth v2 (IN PROGRESS).** Decomposed into 5 sub-batches
  (all sequential — they touch `core.py`/`contracts.py`): 9-I type/contract layer (9.1/9.2/9.5) →
  9-II surfaces+template (9.3) → 9-III truth computation (9.4/9.6) → 9-IV observation (9.7) →
  9-V snapshots (9.8). Design pattern throughout = the JointGPUBCFResult one: ADDITIVE optional fields,
  paired form bit-identical at K=2, per-arm lists at K≥3, never both.
  - [x] **Batch 9-I (9.1/9.2/9.5) — type/contract layer.** `MetricMode` + `p_surfaces`/`m_surfaces`/
    `sigma_surfaces` (kw-only) + `n_arms`; p0/p1 nullable; `__post_init__` dispatches (paired branch =
    byte-identical existing validation). `AssignmentConfig` + `arm_allocation` (kw-only) + `n_arms` +
    validation (len≥2, entries∈(0,1), sum=1±1e-9); `treatment_allocation` check unchanged.
    `CalibrationTruth` CONTRACT_VERSION 1→2; `cate_per_visitor` → nullable; + `contrast_cate_per_visitor`
    (K-1) / `p_per_visitor` / `m_per_visitor` (K), kw-only None defaults; `test_contracts.py:555` → ==2.
    **Type-ripple from nullable `cate_per_visitor`:** 3 K=2-only `cate_per_visitor.values` derefs in
    `visual_confidence.py` (:95/:114/:149) + the `build_bundle`/`_compute_binary_truth`/
    `_compute_hurdle_truth` paired-path derefs — all guarded with narrowing asserts (fail-loud
    "requires a K=2 bundle", not silent-degrade). This IS the 9.6 visual_confidence-guard resolution,
    folded forward. Verified: 176 tests green (incl. test_visual_confidence), CLI pyright 0 across
    core.py/contracts.py/visual_confidence.py. Test-writer + implementer (sonnet) dispatched; orchestrator
    reviewed the full diff + ran the gate.
  - **DECISIONS (this session, post-9-I, confirmed with user):**
    - **Terminology (load-bearing — got it wrong twice, corrected with user; see docs/concepts/glossary.md
      "Treatments, arms, policies, cells"):**
      • **treatment** = the named intervention (canonical public term). Conversion prob & severity are
        POTENTIAL OUTCOMES of (user, treatment-level) — functions of user attributes `x`, NOT properties of
        an assignment group. There are **K per-treatment-level potential-outcome surfaces** (`p_surfaces`/
        `m_surfaces`/`sigma_surfaces`, `p_per_visitor`, `p_samples` — level 0=control) and **K−1 per-TREATMENT
        effects** (contrasts: `contrast_cate_per_visitor`, `rpv_cate_samples`, tau-leaf vectors).
      • **cell** = the assignment cohort (spans population by weight, ships ONE **policy**). **policy** routes
        each visitor to a treatment by FEATURES (`BaselinePolicy`/`UniformPolicy`/`TreePolicy`+Thompson). So
        in an optimized cell, cohort assignment ≠ delivered treatment.
      • **arm** = glossary-flagged NON-canonical: kernel-internal index for a treatment; sanctioned ONLY for
        BCF `Z`/`_compute_basis`/`p_samples (n,S,K)` dims. Overloaded (loosely = cell) → DO NOT use it in
        assignment contexts. **forcing** = forced exploration (Explore cell `UniformPolicy` + ε-clip floor).
      • **RENAME applied (generator surface only):** `AssignmentConfig.arm_allocation`→`treatment_probabilities`;
        `MetricMode.n_arms`/`AssignmentConfig.n_arms`→`n_treatments`. Kernel/result "arm" NOT renamed (locked
        spec + change name). Fixed 9-I docstrings + the metadata note → potential-outcome/treatment-level prose.
    - **Generator is the SIM SUBSTRATE for `sequential-experiment-api` (confirmed):** the sim-mode `Generator =
      Callable[[int, NextRoundPlan], (ObservedExperimentData, CalibrationTruth|None)]` synthesizes observed
      data from a round's CELL STRUCTURE (policies route treatments by features) + the template's per-treatment
      potential-outcomes truth. So (a) the per-treatment truth (K surfaces/visitor — `p_per_visitor`/
      `m_per_visitor`) is LOAD-BEARING (the substrate policies route against), and (b) **`assign_and_observe`
      (9.7) must DECOUPLE assignment from reveal — accept an OPTIONAL external per-visitor treatment assignment
      (policy-driven), defaulting to the fixed/forced `AssignmentConfig` draw.** Cell/Policy types stay in
      sequential-experiment-api; this change provides truth + the hook. `AssignmentConfig` = the fixed/forced
      policy only.
    - **Bit-identity is NOT crucial (user) — statistical parity is the bar.** For THIS change we still keep
      the K=2 split (free bit-identity, §1.4 + inference fingerprints stay structural guarantees), but if
      extending SHARED signal helpers perturbs K=2 float ops, verify statistical parity instead of
      contorting for bytes.
    - **Unification is the agreed END-STATE (user): collapse K=2 into the single multivariate/arm path
      across BOTH generator + inference, once K≥3 is proven equivalent.** K=2 is a strict subset of the
      K≥3 path w/ a couple of point optimizations (inference count-precompute `basis²=0.25` shortcut; none
      on the generator). FILE this as a follow-up OpenSpec change (generator+inference together; K=2
      verified by statistical parity). The separate path is temporary verification scaffolding, NOT the
      destination. The only genuinely-new code in this whole change is the multivariate leaf draw (Cholesky
      over the (K−1) vector) — because the count-based shortcut dies under contrast coding; everything else
      (esp. the generator) is "lists instead of pairs."
    - **DGP for K≥3 clustered_realistic:** a small deterministic generator (~30-line helper) of K−1 DISTINCT
      treatment responses from the base 4-cluster deltas — suggested scheme: cyclic-shift the per-cluster
      treatment-response assignment by `t` + per-treatment magnitude (linspace) + scale HTE amplitude, so
      each treatment has a distinct cross-cluster effect PATTERN (not a collinear scaling). Control
      (prognostic) surfaces stay the base per-cluster prognostic. Caveat ON RECORD: genuine non-collinearity
      caps at n_clusters(=4) directions — K=3 (2 treatments) is trivially clean & is the ONLY SBC-swept K
      (12.4); K=10 (9 treatments) is a fingerprint/timing STRESS shape (10.3/11.3), mild collinearity OK.
      DEFER the caller-facing explicit `treatment_profiles=` override (YAGNI — spec scenarios pass only K).
    - **Seam:** do NOT touch `_build_scenario` (shared by ~9 templates, all K=2 — ripple/regression risk).
      `_template_clustered_realistic` dispatches on K: K==2 → untouched `_build_scenario`; K≥3 → separate
      K-arm assembly (new helper) building the K-arm MetricMode (p/m/sigma_surfaces lists) + AssignmentConfig
      (arm_allocation=uniform). Two K=2 DGP quirks to NOT replicate at K≥3 (clean instead): (1) K=2 discards
      the heterogeneous control m0 and uses constant m0=50 — K≥3 uses the heterogeneous control baseline
      consistently; (2) sigma constant across levels (matches K=2 sigma0==sigma1). Test idiom:
      `tests/test_generate/test_clustered_templates.py:_compute_per_visitor_cate` (sample from
      `config.feature_sampler`, eval `config.metric_mode.<surface>.fn(X)`).
  - [x] **Batch 9-II (9.3) — K-arm `clustered_realistic` template.** `_template_clustered_realistic` gains
    explicit `K: int = 2`; `K==2` → untouched `_build_scenario` path; `K>=3` → new `_build_clustered_surfaces_marm`
    (control = heterogeneous prognostic baseline; K−1 distinct treatment surfaces via cyclic-shift-of-base-deltas
    `s=(t-1)%4` + per-treatment magnitude linspace 0.7→1.3; HTE signals from the shifted base cluster) + direct
    multi-treatment `MetricMode` + `AssignmentConfig(treatment_probabilities=uniform, normalized to sum 1)`.
    `_build_scenario` NOT touched. metadata adds K + baseline_rate/n_nuisance/revenue_model/driver (no scalar
    treatment_allocation at K≥3). 12 property-based tests in `test_clustered_templates.py::TestClusteredRealisticKArm`
    (non-collinearity = |corr(per-cluster CATE sig_1, sig_2)| < 0.98). **Terminology rename folded in**
    (arm_allocation→treatment_probabilities, n_arms→n_treatments) + 9-I docstrings + metadata note corrected.
    344 generator+contracts tests green, CLI pyright 0. Commit pending (this batch).
  - [x] **Batch 9-III (9.4/9.6) — truth computation.** `TruthResult` + `p_values`/`m_values`/`sigma_values`
    lists; `cate_per_visitor` nullable. `compute_potential_outcomes` dispatches on `n_treatments` (≥3 → new
    `_compute_truth_multi`); K≥3 cart → `NotImplementedError`. `build_truth` dispatches on `p_values is not None`
    (K≥3 → `contrast_cate_per_visitor` (K−1), `p_per_visitor`/`m_per_visitor` (K), `cate=None`, legacy 1-D None).
    **effect/effect_components at K≥3 (decided with user): `effect_components` = per-treatment contrasts
    `{treatment_{j+1}_effect}`; `effect` = PROVISIONAL best-treatment `max_j mean(contrast_j)`. The K≥3 SBC is
    PER-CONTRAST (Phase 12) — not a collapsed single effect.** `calibrate/sbc.py` confirmed scalar/dict-only
    (never reads `cate_per_visitor`) → K≥3 truth with `cate=None` doesn't break the existing SBC path. K=2
    byte-identical. 10 truth tests green, 354 generator+contracts tests pass, CLI pyright 0, ruff clean.
    Cleanups folded: removed unused `AlignedVisitorArray` test import, fixed `CartRevenueConfig(categories=[...])`.
  - [x] **Batch 9-IV (9.7) — observation + external-assignment hook.** `assign_and_observe` → `list[VariantData]`
    (K=2 → 2-list, unpack-transparent so existing `control, treatment = …` survives) + `treatment_assignment`
    external hook (validates len/range, bypasses the internal `rng.choice(K, p=treatment_probabilities)` draw —
    the sequential-loop seam). K=2 paired path byte-identical (only return container changed → §1.4 unaffected).
    Names `control`/`treatment_{k}`. K≥3 cart → NotImplementedError; hook+K=2-paired → ValueError. `build_bundle(
    variants: list, …)` K-dispatched alignment (cate@K=2, `p_per_visitor[0]`@K≥3). `generate_v2_core` K-agnostic.
    **Test-truth correction (verified numerically):** observation-respects-truth compares converter revenue to
    `E[m|convert]=Σ(p·m)/Σp` (NOT plain mean(m)) — converters are p-weighted, p&m correlate ≈0.38. 367 tests green;
    src pyright+ruff clean; my test regions pyright-clean (residual = pre-existing 02690ebc pandas/np.var noise).
    Fixed 4 pre-existing helper annotations (`tuple[object,object]`→`list[VariantData]`) the return-type change broke.
  - [x] **Batch 9-V (9.8) — snapshots. PHASE 9 COMPLETE.** `test_clustered_snapshots.py` (3 tests): **K=2 bundle
    bit-identical to §1.4** (metadata + observed sampled data + all 11 pre-change truth fields byte-for-byte equal —
    the K=2 RNG stream survives every Phase-9 change; only diffs are the intentional CONTRACT_VERSION 1→2 + the 3
    new truth fields None at K=2). K=3 reproduces the new pinned `clustered_realistic_k3.json` (recorder gained
    `_capture_clustered_realistic_k3`; pre-change §1.4/§1.2 baselines UNTOUCHED — verified via git). K=10 → 10 groups +
    contrast list 9 + p/m_per_visitor 10. pyright + ruff clean. End-to-end `generate_v2_core` validated at K=2/K=3/K=10.
- **PHASE 9 DONE (9.1–9.8).** The K-arm DGP/generator stack is complete: K treatment-level potential-outcome
  surfaces, K-categorical fixed assignment + the external-assignment hook (sequential-loop seam), K-arm truth +
  contrasts, K VariantData observation, CalibrationTruth v2. K=2 byte-for-byte preserved end-to-end. Phase-9
  commits: bac17b6 (9-I), 8d992a2 (vocab), fadc7fa (9-II), 199341c (9-III), a04caec (9-IV), + 9-V (this batch).
  - NEXT: **Phase 10 — GPU verification gate (🎯, runnable in THIS session — GPU confirmed: Quadro RTX 5000, JAX
    sees CudaDevice(id=0)).** §10.1 re-run BASELINE_JOINT_SINGLE/MULTI fingerprints post-change → MUST be bit-identical
    to §1.2 `multi_arm_pre_binary_arm.json` (the load-bearing K=2-didn't-leak gate). §10.2/10.3 run `fit_joint_hurdle_bcf`
    on K=3 (`clustered_realistic` K=3, num_chains=1, num_mcmc=200, burnin=200) + K=10 (smaller n, num_mcmc=100) →
    capture BASELINE_JOINT_K3/K10 to `tests/test_bcf/baselines/`. §10.4 add the K3/K10 Layer-2 `@pytest.mark.gpu`
    fingerprint tests. §10.5 run the four-layer suite. Run via `uv run pytest -m gpu` (JAX-GPU direct) — NOT `main()`
    of the recorder (would clobber pre-change baselines).
  - [x] **§10.1 K=2 fingerprint gate — PASS (commit 5c7a4a2).** Inline GPU fingerprint tests green (121s); full-array
    diff vs §1.2: SINGLE 28/28 + MULTI 30/30 numeric-array keys BIT-EXACT, max|Δ|=0.00e+00 (K=2 path has no jnp.linalg
    → not even sub-ULP jitter). The binary-arm dispatch boundary did NOT leak.
  - [x] **🎯 K≥3 RECOVERY CORRECTNESS TEST (commit 4c6c623) — the user-flagged gap; should have been built FIRST.**
    `test_fit_joint_hurdle_bcf_k3_recovers_planted_effects` (@pytest.mark.gpu, 83s): plant a SEPARABLE per-treatment
    structure (t1 acts only where x1>0, t2 only where x1<0; BCF sees features only) → fit (n=6000, 200/200, 2 chains)
    → verify each posterior contrast recovers ITS OWN plant. Verified: corr(post_tj, plant_tj)=0.89/0.89; each
    anti-correlated with the OTHER's plant (no confusion); effect concentrates +18 in the planted half-space vs ~0
    outside (planted ~20.5, shrinkage = Bayesian reg). **The MV leaf draw genuinely separates + recovers distinct
    per-treatment effects — the method WORKS at K≥3.** This is the correctness anchor the shape/identity/fingerprint
    tests never provided. (12.4's 50-seed SBC is the later statistical backstop.)
  - [x] **LINT DEBT cleared (commit 82f7612).** The 11 pre-existing ruff errors in test_contract.py fixed (F401/I001/
    UP037/C408/B905); `B009@484` got `# noqa` (deliberate getattr). Branch is ruff-clean for push.
  - [x] **§10.2/10.3/10.4 K3/K10 stability fingerprints (commit 651d2ee).** Synthetic decoupled DGP, captured to
    `baseline_joint_k{3,10}.json`, compared within 1e-3. Both `@pytest.mark.gpu` tests pass (140s).
  - [x] **§10.5 four-layer suite GREEN (PHASE 10 COMPLETE).** Layer 0/1 CPU 47 passed (3:53) + Layer 2/3 GPU 14 passed
    (10:06) = 61 tests. Binary-arm bit-identical, multi-arm fingerprints + recovery establish the new reference.
- **PHASE 10 DONE (10.1–10.5 + the recovery anchor).** GPU verification gate passed: K=2 byte-for-byte preserved,
  K≥3 fingerprints stable, K≥3 RECOVERS planted per-treatment effects (corr 0.89). Commits: 5c7a4a2 (§10.1),
  4c6c623 (recovery), 82f7612 (lint), 651d2ee (K3/K10 fingerprints), dcebf38 (brief). The method is validated.
  - NEXT (remaining phases, all lower-risk now the kernel is proven): **Phase 11** (perf characterization — K=2
    no-regression bench, K=3 ~1.5× scale-up, K=10 stress + the in-scan-factorization perf-follow-up gate),
    **Phase 12** (invariants 12.1–12.3 [mostly already asserted in the k3 end-to-end + recovery tests] + 12.4
    50-seed SBC backstop — runs the per-contrast SBC decided in 9-III), **Phase 13** (docs publishing: run-tests.sh
    docs tier, frontmatter/drift, coverage-baseline), **Phase 14** (pre-archive: openspec validate → /opsx:verify →
    vendor-pin check → sync → archive). Note 12.1–12.3 invariants substantially overlap what the recovery + k3
    end-to-end GPU tests already assert (RPV identity, p∈[0,1], tau0 scalar>0, sigma2=1/tau0) — verify + dedupe.
- [x] **PHASE 11 ROUGH BENCH (per user's "rough" ask).** `bench/multi_arm_baseline.json`: K=2 binary 62.4s (n=10000),
  K=3 MV 78.7s (**1.26× K=2** — better than the ~1.5× estimate), K=10 MV 81.4s (n=5000, ~2.6× per-visitor). 300+300
  MCMC × 2 chains, incl. XLA compile, Quadro RTX 5000. In-scan factorization does NOT dominate → §11.3 perf-follow-up
  NOT triggered. Production-scale §11.2 (n=50000) + GPU-mem capture DEFERRED (rough sufficed). tasks 11.1–11.4 noted.
- **UNIFICATION FOLLOW-UP (discussed with user; a SEPARATE OpenSpec change, now UNBLOCKED since K≥3 is proven).**
  Goal: collapse the K=2 binary path into the K≥3 multivariate path (K=2 = K−1=1, a `(n,1)` contrast basis / 1×1
  leaf). DELETES: the count-based precompute fast path (`_precompute_likelihood_terms_hurdle`/`_precompute_leaf_terms_hurdle`),
  the scalar leaf draw + scalar suff-stats branches, and every `if K==2`/`basis.ndim==1` dispatch (`_compute_basis`,
  step.py, gfr.py, model.py result-assembly, compose.py). **GATE = the user's equivalence test:** route a K=2 dataset
  through the MV path (force `basis.ndim==2`, K−1=1) and compare every output array to the binary path within tolerance
  (STATISTICAL PARITY ~1e-3, NOT bit-exact — MV uses jnp.linalg 1×1 Cholesky vs binary scalar arithmetic + in-scan-vs-
  count-precompute). Kernel-level evidence already exists (§6.2 compose reduces-to-scalar at K−1=1 within 1e-5); the
  equivalence test extends it to the FULL fit. Mechanism: one affordance to force K=2→MV (a flag, or `_compute_basis`
  returning `(n,1)` at K=2) = the follow-up's first step. COST (from the bench): K=2-via-MV ≈ ~70s vs binary 62s
  (~13% over) — the binary fast path's cost. **DECISION (user): ELIMINATE THE PARALLEL MECHANISM for K=2 (the
  count-precompute fast path + the separate scalar leaf-draw/suff-stats codebase). A single-line INLINE fast-path inside
  the unified MV code is acceptable; an entirely parallel binary mechanism is not. Deleting outright is also fine.**
  Re-baseline: §10.1 bit-exact gate → statistical-parity gate vs the same §1.2/§1.4 binary references. SEQUENCING (user):
  this unification is taken up AFTER the API follow-ups (l2-power-user-api / sequential-experiment-api), in a later session.
- **UNIFICATION SCOPING FINDINGS (2026-06-10 implementation review — read these before drafting the change):**
  - **The scalar path is ALSO the mu-forest path at every K** (dispatch is `basis.ndim==2`; the mu basis is 1-D `ones(n)`,
    `model.py:89,108` / `gfr.py:1020,1036`) — a K=10 fit runs its prognostic forest through the scalar NN body + count-precompute
    + scalar GFR today. So "delete the parallel mechanism" forks: **Scope A** (tau-only: K=2 tau via MV; scalar kernels stay
    alive for mu; ~−1,000 LOC, the count-precompute CANNOT be deleted) vs **Scope B** (mu via MV too; ~−1,800 LOC; the scalar
    twins in step/gfr/lml go dead). The user's "eliminate the count-precompute" decision ⇒ Scope B. Scope B is UNPRICED by the
    bench (the ~13% estimate covers tau-via-MV only; mu is the BIGGER forest — num_trees_mu=200 vs tau=50 at prod defaults) and
    invalidates the K3/K10 fingerprints (mu PRNG stream changes). Sanctioned shape for the inline fast path: a STATIC-shape
    branch inside the unified MV kernels (`if basis.shape[-1] == 1:` → scalar arithmetic instead of 1×1 cholesky/solve, resolved
    at trace time — one mechanism, degenerate-rank specialization). Bench mu-via-MV before committing.
  - **NG (`per_leaf_gamma`) blocks full deletion**: the NG body exists only scalar (`step.py:395-502` + `lml.py` NG blocks
    ~300 LOC) with pinned NG baselines. A K≥3 guard now raises (added in this review). Recommended disposition: deprecate/remove
    NG in the unification change (config default False, "rarely needed"; lit-grounded successor = variance forest,
    api-design-notes §9.12 v0.3).
  - **Per-draw equivalence is IMPOSSIBLE — the PRNG streams diverge structurally** (scalar splits the noise key 3-way incl.
    gamma_keys `step.py:337`; MV splits 2-way `step.py:114`; draw shapes differ; GFR likewise). The ~1e-3 gate works ONLY at the
    kernel layer (the K−1=1 reduction tests, now sharpened with non-unit sigma2). Fit-level gate = STATISTICAL: posterior-mean
    correlation ≥ ~0.99 + max-abs-diff ≤ k·MC-SE (sd/√ESS — 1e-3 is ~3 orders unattainable at the tiny-fixture S=30), pooled-draw
    KS, tau0 summaries; plus K=2 planted-effects recovery via MV; plus the 100-seed cheap SBC vs prior K=2 R(p) curves.
    **The gate test MUST land while both paths coexist in-tree (before the deletion commit).** Afterwards re-capture
    BASELINE_JOINT_SINGLE/MULTI + multi_arm_pre_binary_arm.json (+ K3/K10 under Scope B). Do NOT delete
    multi_arm_pre_binary_arm.json before the gate runs — it is the parity reference.
  - **Result surface: keep the K=2 paired fields via a thin assembly adapter** (squeeze rpv `(n,S,1)`; slice `p_samples[...,0/1]`
    → `p0/p1_samples`; sums → paired means) — ~20 consumers read the paired/(n,S) shapes (`target/sequential.py:402`,
    `calibrate/layered.py:226+`, `bcf/diagnostics/`, ~13 scripts, docs). The adapter also preserves PPC for free (PPC is K=2-only
    today, `ppc={}` at K≥3); alternatively generalize `_compute_ppc_summary` per-arm (~30 lines, closes the K≥3 PPC gap too).
    Migrating consumers to K-general fields is L2's decision, not the unification's.
  - **Keep the GENERATOR paired/list unification OUT** (separate change or never): collapsing the paired path changes the K=2
    RNG stream (paired uses `rng.random(n) < alloc`, multi uses `rng.choice`) → invalidates `clustered_realistic_pre.json` and
    every K=2 SBC reference; cart revenue + the conv/aov decomposition exist ONLY on the paired path; `_build_scenario` is shared
    by ~9 templates. The BCF unification does not require touching generators.
  - **Ask for the L2 change (lands first): write its delta unification-aware** — phrase the pooling="joint" fingerprint scenarios
    at statistical-parity tolerance (not "bit-identical"), and don't add scenarios that lock the binary fast path's existence,
    or the unification has to re-modify a freshly-synced spec.
  - GFR-vs-MCMC beta-zeroing divergence (SEV- vs CONV-occupancy) is mirrored faithfully in BOTH scalar and MV twins —
    unification does NOT force resolving it.
