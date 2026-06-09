## Why

Pytyche's joint hurdle BCF (`fit_joint_hurdle_bcf`) is binary-arm: `Z ∈ {0, 1}`, leaves carry scalar (`b0`, `b1`) treatment parameters, `_compute_basis(Z)` returns shape `(n,)` with `{-0.5, +0.5}` adaptive coding, and the joint Stages 1b + 2 of `_hurdle_step_forest` run scalar Normal-conjugate updates. This was the right scope for validating the shared-topology methodology; it does not cover the operating regime pytyche's sequential experiment surface targets.

Real adaptive experimentation runs at K = 3 to K = 10 candidate treatments — multiple promo variants, multiple ship-incentive variants, multiple checkout treatments, often combined within a single round through Optimized cells. The follow-up `sequential-experiment-api` change consumes a K-arm joint hurdle BCF as its per-round estimator and cannot be drafted against the current binary-arm surface.

Three multi-arm options were on the table from the api-design synthesis (`docs/scratch/api-design-notes-2026-06-03.md` §9.2): K − 1 independent contrasts (Option 1), shared-μ + independent-τ (Option 2), and joint multivariate hurdle BCF with K-vector leaves (Option 3). The session's decision was **Option 3 for v0.2, no Option 2 hedge**.

The rationale is three load-bearing problems with independent-contrast approaches that all bite at realistic operating regimes:

1. **No cross-arm prognostic sharing.** Independent K − 1 contrasts each fit their own μ surface from ~2/K of the data. The shared-μ structure of Options 2 and 3 lets a visitor who received treatment T_A inform the conversion/severity baseline for T_B via the prognostic forest — a substantial efficiency win at marginal power.
2. **Selection bias on argmax over independent posteriors.** At K ≥ 3, picking `best_arm = argmax_k τ̂_k` from independent contrasts inherits the winner's-curse selection bias on max-of-K. The joint posterior eliminates this by construction.
3. **Control-data reuse violates independence.** Each of the K − 1 independent contrasts pulls from the same control observations. The contrasts are not jointly independent, and downstream uncertainty propagation (CI widths, Thompson allocation probabilities) is mis-stated.

Joint multivariate hurdle BCF resolves all three: one shared prognostic forest with K-vector leaves on the treatment side, one joint posterior over the K-vector contrast field per visitor, ε-clip and Thompson allocation operate directly on the joint posterior. The compositional structure pytyche already validates at binary-arm (shared tree topology across the probit conversion channel and the log-normal severity channel) extends cleanly.

The work is pytyche-side: the existing shared-topology hurdle kernel extends the **tau forest's** scalar treatment leaves to `(K − 1)` contrast vectors. The joint hurdle MCMC is home-rolled (it calls no bartz step primitive and reads no bartz State outcome field — see `bartz-interface-migration`), so the multivariate generalization is done in pytyche's own kernels (`_compute_basis`, `lml.py` sufficient-stats, the tau-forest Stage 1b leaf draw in `_hurdle_step_forest`, and the `_compose_rpv_cate_jax` evaluator) using `jnp.linalg`. The global severity precision (`tau_0`, Stage 2) stays a **scalar** Gamma draw at every K — the severity residual is scalar per visitor — so no `(K−1)×(K−1)` precision matrix and no Wishart sampler are involved (an earlier draft mis-specified this; see design.md §`Stage 2: severity precision stays scalar`). This is not a research project, but neither is it a pure find-replace: the binary fast path's count-based precompute does not survive contrast coding, so the tau-forest leaf body is genuinely new (correctness-first) code.

## What Changes

**Joint hurdle BCF estimator generalizes from K = 2 to arbitrary K.**

- **MODIFIED** `fit_joint_hurdle_bcf` accepts `Z` as `(n,)` integer in `{0, 1, ..., K - 1}` with K inferred from `int(Z.max()) + 1`. K = 2 inputs continue to dispatch the binary-arm code path with bit-identical outputs to the pre-change implementation (binary-arm fingerprint preservation). K ≥ 3 inputs route through a new multivariate code path.
- **MODIFIED** `_compute_basis(Z)` (canonical home `pytyche.bcf.preprocess`) extends from `(n,)` adaptive coding `{-0.5, +0.5}` to `(n, K - 1)` contrast coding for K ≥ 3. At K = 2 the function returns the existing `(n,)` shape (no breakage). At K ≥ 3 the function returns a contrast matrix using treatment-vs-control reference coding (control is baseline; column `j` codes treatment `j + 1` against control). The specific contrast scheme is documented in design.md §`_compute_basis Z multi-arm contrast coding`.
- **MODIFIED** `_hurdle_step_forest` (canonical home `pytyche.bcf.hurdle.step`) generalizes the **tau (treatment) forest's** Stage 1b leaf update from a scalar Normal-Normal conjugate to a **multivariate Normal-Normal conjugate over the K − 1 contrast vector**, with a fixed diagonal prior precision `(1 / tau_prior_var) · I`. The 3-stage shared-topology pattern (Stage 1a per-channel mean propagation, Stage 1b joint treatment-leaf update, Stage 2 global severity-precision update) is preserved. The **mu (prognostic) forest stays scalar** at every K — only the tau-forest invocation carries vector leaves; the function dispatches on `basis.ndim` (`1` = mu/scalar, `2` = `(n, K − 1)` tau/multivariate). **Stage 2's severity error precision (`tau_0`) stays scalar at every K** — each visitor is in one arm and observes one log-revenue, so the severity residual is scalar regardless of K; there is no K − 1 residual-covariance matrix and no Wishart draw (an earlier draft mis-specified this — see design.md §`Stage 2: severity precision stays scalar`).
- **MODIFIED** `JointGPUBCFResult` field inventory expands to carry per-arm channel samples and per-arm `rpv_cate_samples` when K ≥ 3, following the existing **visitor-major, chains-concatenated** convention (`S_total = (num_mcmc / thin_factor) · num_chains`). Specifically: `p_samples` becomes `(n, S_total, K)`, `sev_samples` becomes `(n, S_total, K)`, `rpv_cate_samples` carries shape `(n, S_total, K - 1)` for K ≥ 3. `tau0_samples` stays scalar `(S_total,)` and `sigma2_samples` stays the scalar `1 / tau0_samples` property at every K. At K = 2 the legacy field names (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples`, `rpv_cate_samples` with the pre-change `(n, S_total)` shape) are preserved exactly — no breaking change for binary-arm consumers. Design.md §`Result dataclass shape evolution` documents the field inventory in full.
- **MODIFIED** The per-draw composition kernel `_compose_rpv_cate_jax` (canonical home `pytyche.bcf.hurdle.compose`) and the forest evaluator `_hurdle_evaluate_dual_forest` (`pytyche.bcf.kernels`) generalize from the binary `{−0.5, +0.5}` contrast to per-arm evaluation: at K ≥ 3 they produce per-arm `p_samples`/`sev_samples (n, S_total, K)` and the **jointly-sampled** `rpv_cate_samples (n, S_total, K − 1)` contrast vector per draw — the joint posterior the downstream `sequential-experiment-api` recommendation engine reads `P(arm_k is best | segment)` off of. This is the seam that makes Option 3's selection-bias-free argmax over the joint posterior real.
- **REMOVED** `compute_channel_correction` (`pytyche.bcf.hurdle.correction`) is **removed from the public surface**, not extended to K-arm. The semiparametric per-segment EIF/IPW correction it prototyped (four variants) did not hold in pytyche's zero-inflated data regime — per-channel correction does not translate to a calibrated composed RPV GATE (documented in `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction`). Rather than carry a dead primitive into the K-arm surface, this change deletes it: the symbol leaves the locked `bcf-public-api` reachable-symbols set, the `correction.py` module is removed, and the `__init__` export and contract-test entries are pruned. The negative result is recorded in the calibration concept doc.

**Generator stack gains K-arm capability for the canonical sequential-targeting validation template.**

- **MODIFIED** `pytyche.generators.scenarios.TEMPLATES["clustered_realistic"]` accepts a `K` kwarg (default `K = 2` for backwards compatibility); when `K ≥ 3`, the template constructs per-arm conversion and severity surfaces, per-arm `effect_scale`, and a categorical assignment config. The four-cluster mixture structure is preserved; the per-arm effect surfaces vary by cluster.
- **MODIFIED** `compute_potential_outcomes` and `TruthResult` generalize from `(p0_values, p1_values, m0_values, m1_values, sigma0_values, sigma1_values)` to per-arm lists `(p_values, m_values, sigma_values)` where each entry is `list[np.ndarray]` of length K. The K = 2 case continues to populate the legacy paired-field accessors for binary-arm consumers; design.md §`TruthResult shape evolution` documents the dual-shape compatibility.
- **MODIFIED** `assign_and_observe` accepts a categorical `AssignmentConfig` carrying per-arm probabilities summing to 1; the K = 2 50/50 default is preserved. Multi-arm uniform (`p_assign = [1/K, ..., 1/K]`) is the default when K > 2 and no per-arm probabilities are specified.

**No new public symbols at the top-level `pytyche.*` surface.**

The locked canonical paths in `bcf-public-api` are unchanged. The change is in the shape and per-K dispatch of the existing locked symbols. `fit_joint_hurdle_bcf` remains the entry point; `_compute_basis`, `_hurdle_step_forest`, `compute_channel_correction` remain at their locked canonical homes; `JointGPUBCFResult` remains the result dataclass.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `bcf-public-api`: existing locked spec. This change adds K-arm scenarios to the locked behavioral requirements: `_compute_basis` produces `(n, K − 1)` contrast coding at K ≥ 3; the tau forest's Stage 1b leaf update carries multivariate Normal-Normal conjugate math (mu forest and the scalar Stage-2 `tau_0` severity precision unchanged); `JointGPUBCFResult` carries per-arm channel and CATE samples at K ≥ 3 in the visitor-major `(n, S_total, …)` convention; binary-arm fingerprints (BASELINE_JOINT_SINGLE, BASELINE_JOINT_MULTI) are preserved bit-for-bit. It also **removes** `compute_channel_correction` from the locked reachable-symbols set (a failed prototype, not extended to K-arm).
- `generator-core`: existing locked spec. This change adds K-arm scenarios to the `clustered_realistic` template, generalizes `compute_potential_outcomes` and `TruthResult` to per-arm K-list shape, and extends `assign_and_observe` to accept K-categorical assignment configs. The binary-arm 50/50-default scenario is preserved.

## Documentation Impact

This change touches modules on the documented public surface (`src/pytyche/bcf/hurdle/model.py`, `src/pytyche/bcf/hurdle/compose.py`, `src/pytyche/bcf/preprocess.py`, `src/pytyche/bcf/config.py`, `src/pytyche/generators/`) and removes one (`src/pytyche/bcf/hurdle/correction.py`). Public function signatures broaden to accept K-arm inputs while preserving K = 2 behavior, so the reference docstrings (autodoc-rendered) need extension rather than rewrite.

- `fit_joint_hurdle_bcf` docstring (`src/pytyche/bcf/hurdle/model.py`): update — document K-arm `Z` encoding, the K = 2 vs K ≥ 3 dispatch, and the resulting field shape inventory. Autodoc renders this into the `pytyche.bcf.hurdle.model` reference page.
- docs/concepts/result-objects.md: update — the drafted result-type doc currently prints the wrong axis convention for the K-arm posterior (`(num_chains, num_mcmc, n, K)` and a `(K − 1, K − 1)` `tau0_samples`); correct to the visitor-major `(n, S_total, …)` shapes with scalar `tau0_samples`/`sigma2_samples`. Bump `last-human-review`.
- docs/concepts/multi-arm-hurdle-bcf.md: create — concept doc covering the three-options trade-off (Option 1/2/3), the decision rationale for Option 3, the K-vector leaf math (Stage 1b multivariate leaf posterior; scalar Stage-2 severity precision), the cross-arm prognostic sharing argument, the selection-bias-on-argmax-of-independent-contrasts pitfall this avoids, the control-data-reuse independence issue, and the compose-kernel seam (the jointly-sampled K − 1 contrast posterior the recommendation engine reads `P(arm_k best)` off). Cites Zhang & Misra 2022 (`docs/scratch/api-design-notes-2026-06-03.md` §9.1) for the coarse-personalization-recovers-99.5% empirical anchor.
- docs/concepts/sequential-targeting.md: update — existing concept doc mentions K = 2 throughout in code examples; update to cite Option 3 as the v0.2 multi-arm estimator and to reference the new multi-arm-hurdle-bcf concept doc.
- docs/concepts/bcf-calibration-at-scale.md: update — record that the prototyped semiparametric `compute_channel_correction` is **removed** from the public API as a negative result (the §`Semiparametric correction` section already documents that all four variants failed to calibrate the composed RPV GATE).
- docs/concepts/glossary.md: update — prune the `compute_channel_correction` glossary line (the symbol is removed).
- docs/scratch/bartz-bcf-gpu-plan.md: update — the design-notes doc that the `bartz-interface-migration` change also updates; extend the description to cover the K ≥ 3 multivariate **leaf-posterior** update (computed in pytyche's own kernels with `jnp.linalg`) and to make explicit that the severity precision stays scalar — the joint hurdle kernel uses bartz only as tree-array utilities; there is no bartz multivariate-State dispatch.

## Impact

**Code.**

- `src/pytyche/bcf/preprocess.py`: `_compute_basis(Z)` extended to dispatch on `K = int(Z.max()) + 1`; K = 2 returns existing `(n,)` shape, K ≥ 3 returns `(n, K − 1)` contrast matrix
- `src/pytyche/bcf/hurdle/step.py`: `_hurdle_step_forest` gains a multivariate tau-forest path (dispatch on `basis.ndim`). For the K ≥ 3 NN body, the per-leaf treatment-leaf draw becomes a multivariate Normal-Normal conjugate: scatter per-leaf `(K − 1)` `sum_hr` and `(K − 1, K − 1)` `sum_h2 = Σ basis·basisᵀ`, Cholesky-solve the leaf posterior, draw a correlated multivariate-normal leaf — **in-scan (correctness-first); the count-based structure-only precompute is not ported in v0.2** (the binary fast path's uniform-`basis²` shortcut does not survive contrast coding). The mu forest stays scalar. Stage 2 is unchanged here.
- `src/pytyche/bcf/hurdle/model.py`: `fit_joint_hurdle_bcf` dispatch routes K = 2 to the legacy binary-arm path and K ≥ 3 to the multivariate path; the Stage-2 global severity-precision draw (`tau_0`, scalar Gamma) is **unchanged at every K** (the severity residual is scalar per visitor). Threads the `(n, K − 1)` basis to the tau forest and the running per-arm channel-mean accumulators.
- `src/pytyche/bcf/hurdle/compose.py` + `src/pytyche/bcf/kernels.py`: `_compose_rpv_cate_jax` and `_hurdle_evaluate_dual_forest` generalize from the binary `{−0.5, +0.5}` contrast to per-arm evaluation, producing per-arm `p`/`sev` and the jointly-sampled `(K − 1)` RPV contrast vector per draw.
- `src/pytyche/bcf/hurdle/correction.py`: **deleted** — `compute_channel_correction` is removed (failed prototype; see Documentation Impact).
- `src/pytyche/bcf/lml.py`: sufficient-statistics helpers (`_hurdle_sufficient_stats*` / the fused NN variants) extended so the tau forest accumulates per-leaf `(K − 1)` first-order and `(K − 1, K − 1)` second-order statistics; scalar K = 2 path preserved.
- `src/pytyche/bcf/config.py`: `JointGPUBCFResult` field inventory extended with per-arm fields (`p_samples`/`sev_samples (n, S_total, K)`, `rpv_cate_samples (n, S_total, K − 1)`) populated at K ≥ 3; legacy `(n, S_total)` fields and scalar `tau0_samples (S_total,)` / `sigma2_samples` preserved.
- `src/pytyche/generators/`: `clustered_realistic` template + `MetricMode` (per-arm surfaces) + `AssignmentConfig` (K-categorical) + `compute_potential_outcomes` + `TruthResult` + `build_truth` + `assign_and_observe` extended to K-arm; K = 2 defaults preserved. (A broader prune of staler generator features is deferred to a follow-up.)
- `src/pytyche/__init__.py` + `tests/test_bcf/test_contract.py`: prune the `compute_channel_correction` export and its contract-surface entries.

**Tests.**

- New: K ≥ 3 fingerprint scenarios on a small seeded K = 3 DGP (added to Layer 2 contract suite). Pinned outputs for `_compute_basis`, the tau-forest multivariate leaf update, and the full `fit_joint_hurdle_bcf` end-to-end.
- New: K = 10 stress-test fingerprint (smaller seeded run) to verify the multivariate code path scales beyond the canonical demo K = 3.
- Preserved: existing `BASELINE_JOINT_SINGLE` and `BASELINE_JOINT_MULTI` binary-arm fingerprints continue to pass bit-for-bit — verification gate per design.md §`Binary-arm fingerprint preservation`.
- New: pure-math tests for the multivariate Normal-Normal conjugate leaf update (Layer 1).
- New: invariant tests at K ≥ 3 — RPV decomposition identity per draw per contrast, probability bounds per arm, K − 1 contrast structure. (`tau0_samples` stays scalar and strictly positive at every K — no positive-definite-matrix invariant.)
- Removed: the `compute_channel_correction` contract-surface entries and any binary-arm correction fingerprint, with the symbol.

**Dependencies.**

- `bartz-interface-migration` — NOT a functional prerequisite. (An earlier draft of this section claimed multi-arm "cannot consume the mixed code path" without that migration. That is false: pytyche's joint hurdle kernel calls no bartz step primitive, so there is no bartz mixed/multivariate State to consume. Multi-arm generalizes pytyche's own kernels with `jnp.linalg`.) The two changes overlap on the BCF modules, so landing the import-fix first is a courtesy for a clean tree, not a dependency. The harder ordering constraint is with `pytyche-l2-power-user-api`, which renames `fit_joint_hurdle_bcf → fit_hurdle_bcf(pooling="joint")` over this estimator.
- `vendor/bartz` submodule: stays at the current pin (`feat/hurdle-bcf-nonlocal-mh-moves`). No submodule bump and no vendor patch — the multivariate generalization is entirely pytyche-side `jnp.linalg` (Stage 1b leaf Cholesky solve), and Stage 2 stays the existing scalar Gamma draw, so no bartz precision-sampler is reached.
- `pyproject.toml`: no version-bound changes.

**Performance.**

- K ≥ 3 fits run wider per-leaf math (the tau forest's `(K − 1)`-vector leaf draw, with a per-leaf `(K − 1, K − 1)` Cholesky solve computed **in-scan** under the v0.2 correctness-first path). Expected wall-clock at K = 3 on the canonical dev GPU: roughly 1.5× the K = 2 wall-clock per chain; characterized empirically in the verification gate (task list §`Performance characterization`). The K = 10 case is where the in-scan factorization cost is most visible; if the K = 10 SBC sweep cadence proves painful, hoisting the structure-only per-leaf factorization to the parallel stage (mirroring the binary fast path) is a profile-driven follow-up — flagged but not done in v0.2.
- K = 2 path runs through the legacy code with zero performance change (verified by re-running the existing benchmark and matching the prior number within sampling tolerance).

**Out of scope.**

- The L1 sequential experiment API (`pt.sequential_experiment`, `Cell`, `Policy`, etc.) — `sequential-experiment-api` consumes the K-arm estimator this change ships but is a separate change.
- Thompson allocation, ε-clip, the recommendation engine — also in `sequential-experiment-api`.
- Continuous treatment dose-response — out-of-scope by §9.5 of `docs/scratch/api-design-notes-2026-06-03.md`; v0.3+ candidate.
- A variance-forest extension of the heteroscedasticity mechanism (`docs/scratch/api-design-notes-2026-06-03.md` §9.12) — v0.3+ candidate, replaces the existing single-forest NG shortcut; this change keeps NG as-is at binary-arm and ships K ≥ 3 with homoscedastic noise (NN, i.e. `per_leaf_gamma=False`, the new default per the gpu-hurdle-parallel-lml trajectory).
- bartz upstream contributions — the multivariate generalization is pytyche-side `jnp.linalg` work, so no bartz change is required and none is made (the joint hurdle kernel reaches no bartz step/State primitive; Stage 2 stays the existing scalar Gamma draw).
- Porting the optimized structure-only precompute to the multivariate path — v0.2 ships the correctness-first in-scan factorization; hoisting per-leaf `(K − 1, K − 1)` factorization to the parallel stage is a profile-driven perf follow-up.
- Extending `compute_channel_correction` to K-arm — the primitive is **removed** instead (failed prototype); per-segment semiparametric correction is not part of the v0.2 surface.
- A K-arm Thompson allocation / `P(arm_k best)` reducer over the joint contrast posterior — consumed downstream in `sequential-experiment-api`; this change ships only the jointly-sampled contrast posterior it reads from.
- Option 2 (shared-μ, independent-τ) as a scope hedge — explicitly NOT implemented; the v0.2 commitment is Option 3 per the sequential-experiment-api proposal's dependency note.
