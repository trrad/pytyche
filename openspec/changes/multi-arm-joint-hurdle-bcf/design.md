## Why this design

The methodology decision (Option 3) is locked in `docs/scratch/api-design-notes-2026-06-03.md` §9.2 and reaffirmed in the `sequential-experiment-api` proposal's Dependencies section. This document does not re-litigate Option 1 / Option 2 / Option 3; it specifies how Option 3 lands in pytyche given (a) the binary-arm code path that already exists, (b) pytyche's home-rolled joint hurdle kernel that this change generalizes with `jnp.linalg` (NOT a bartz multivariate-State consumer — see the Dependencies section), and (c) the locked `bcf-public-api` spec.

The work generalizes pytyche's existing shared-topology joint hurdle BCF mechanism — the **tau (treatment) forest's** scalar treatment leaves become `(K − 1)` contrast vectors, so its Stage 1b leaf draw becomes a multivariate Normal-Normal conjugate (the mu forest and the scalar Stage-2 severity precision are unchanged); `_compute_basis(Z)` produces a contrast matrix; result shapes gain a trailing arm/contrast axis; and the dead `compute_channel_correction` prototype is removed rather than carried to K-arm. It is *not* a pure scalar→matrix find-replace: the binary fast path's count-based precompute relies on a uniform-`basis²` shortcut that does not survive contrast coding (see §`Implementation approach`), so the tau-forest leaf body is genuinely new code. The architectural call this design centers on is the dispatch boundary between binary-arm and multi-arm code paths.

## The dispatch decision: K = 2 stays binary-arm

The simplest correct way to preserve the binary-arm fingerprints in the locked `bcf-public-api` spec is to keep the binary-arm code path intact and dispatch on K at the entry point:

```
   K = int(Z.max()) + 1
   if K == 2:
       <legacy binary-arm code, bit-identical to pre-change>
   else:
       <new multi-arm code path>
```

This makes the binary-arm fingerprint preservation a structural guarantee — the binary-arm tests touch zero new code. The two paths share helper math (sufficient-statistics, basis construction, leaf update routines) but the dispatch boundary is high enough that K = 2 inputs never reach multivariate code. Binary-arm consumers see no change; multi-arm consumers get a new path.

The alternative — unify the code paths under the multivariate path with K = 2 as a special case of K − 1 = 1 dimension — is mathematically equivalent and would be cleaner long-term. It is rejected for this change because: (a) the binary-arm fingerprints are pinned in the locked spec at `1e-3` tolerance, and a unified path would need to reproduce them within tolerance, which is an empirical claim requiring verification effort that does not buy the v0.2 user anything; (b) the binary-arm code is the validated reference implementation and removing the dispatch would lose that. A future change (v0.3+) can unify the paths when the multivariate path has been the production code for long enough to be the reference implementation itself.

This dispatch decision is the load-bearing simplification of this change. Every other decision below depends on it.

## Proposed deltas against the locked `bcf-public-api` spec

The locked spec carries snapshot-pinned behavioral requirements. This change proposes the following modifications. Each is enumerated here with rationale so the locked-spec maintainer can push back per-item before the spec delta is drafted:

1. **`_compute_basis(Z)` output shape** generalizes from `(n,)` to `(n,)` at K = 2 (unchanged) and `(n, K − 1)` at K ≥ 3. Justification: the scalar basis cannot encode K − 1 contrasts; the multi-arm Normal-Normal conjugate requires the contrast matrix as the basis. The K = 2 scenario in the locked spec (currently implicit in the binary-arm fingerprint tests) is preserved exactly.

2. **`_hurdle_step_forest` tau-forest Stage 1b** generalizes its two channel leaf draws from scalar Normal-Normal conjugates to **multivariate Normal-Normal conjugates over the `(K − 1)` contrast vector** at K ≥ 3, each with a per-channel fixed diagonal prior precision `(1 / tau_chan) · I` (`tau_chan = 1/num_trees_tau`) and the channel error scale on the matrix (`sigma2 = 1` conversion, `sigma2_sev = 1/tau_0` severity). The GPU GFR warm-start gets the same generalization (§`GFR warm-start`). Justification: this is the load-bearing math change for Option 3 — the joint `(K − 1)`-vector leaf posterior couples the contrasts because control visitors load on every contrast column. Dispatch is on `basis.ndim`: the **mu (prognostic) forest stays scalar** at every K (its basis is `ones(n)`); only the tau forest's `(n, K − 1)` basis triggers the multivariate body. **Stage 2 (the global severity-precision `tau_0`) is unchanged** — see §`Stage 2: severity precision stays scalar`. K = 2 runs the legacy scalar code unchanged.

3. **`JointGPUBCFResult` field inventory** expands at K ≥ 3 to carry per-arm channel samples (`p_samples: (n, S_total, K)`, `sev_samples: (n, S_total, K)`) and per-arm CATE samples (`rpv_cate_samples: (n, S_total, K − 1)`), following the existing **visitor-major, chains-concatenated** convention (`S_total = (num_mcmc / thin_factor) · num_chains`). `tau0_samples` stays scalar `(S_total,)` and `sigma2_samples` stays `1 / tau0_samples` at every K. At K = 2 the legacy field names (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples`, scalar `rpv_cate_samples` with shape `(n, S_total)`) are preserved. Justification: binary-arm consumers cannot break; the multi-arm fields need separate names because they carry an additional arm axis. See §`Result dataclass shape evolution` below for the field inventory in full.

4. **`compute_channel_correction` is removed**, not extended. At proposal time it was slated to broaden to per-arm IPW; on review it is a failed prototype (per-channel semiparametric correction never translated to a calibrated composed RPV GATE — `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction`). The change drops the symbol from the locked reachable-symbols requirement, deletes `correction.py`, and prunes the `__init__` export + contract-test entries. Justification: the K-arm surface should not inherit a dead primitive; the negative result is documented rather than carried forward.

5. **`_hurdle_sufficient_stats*` helpers** generalize the tau-forest accumulators from scalar to per-leaf `(K − 1)` first-order (`sum_hr`) and `(K − 1, K − 1)` second-order (`sum_h2 = Σ basis·basisᵀ`) statistics at K ≥ 3; the K = 2 path and the mu-forest (scalar) path remain scalar. Justification: these per-leaf accumulators feed the Stage-1b leaf draw, which now needs the matrix `sum_h2` (it depends on the arm composition of the leaf, not just the count — the binary uniform-`basis²` shortcut does not survive contrast coding).

6. **`GPUBCFConfig`** field inventory is unchanged. K is inferred from `Z`, not configured. Justification: K is an attribute of the data, not the inference engine. The `GPUBCFConfig` 25-field snapshot in the locked spec is preserved.

If any of the above changes are unacceptable, the alternative is a parallel `fit_multi_arm_joint_hurdle_bcf` entry point with its own result dataclass and helpers, leaving `fit_joint_hurdle_bcf` strictly binary-arm. That avoids modifying the locked spec but produces a duplicated public surface and pushes K-arm into a second-class citizen surface that the `sequential-experiment-api` change would have to wrap around — an undesirable shape per the api-design-notes §4 framing ("the API succeeds the script — not a wrapper over it"). The recommendation is to modify the locked spec; the recommendation can be reversed if push-back is strong.

## `_compute_basis` Z multi-arm contrast coding

The binary-arm coding is adaptive `{-0.5, +0.5}` per `src/pytyche/bcf/preprocess.py:34`. This centers the treatment indicator around zero so that the prognostic forest (μ) and treatment forest (τ) have orthogonal interpretations: μ is the response at the mid-point of the basis, τ is the slope across the basis.

For K ≥ 3, the proposed contrast coding is **treatment-vs-control reference coding** with the same `{-0.5, +0.5}` magnitude as the binary case:

- Column `j` of the `(n, K − 1)` basis matrix is `+0.5` if `Z = j + 1` (treatment `j + 1`), `-0.5` if `Z = 0` (control), and `0` otherwise.

This preserves the binary-arm coding as a special case (K = 2 → one column, equivalent to the existing `(n,)` shape). Two interpretation caveats that follow from the control row loading `−0.5` on **every** column (corrected post-implementation — the original draft of this section overclaimed):

- **The leaf component τ_j is NOT the treatment-j+1-vs-control effect at K ≥ 3.** The model-implied arm predictions are `mu + 0.5·τ_j` (arm j+1) and `mu − 0.5·Σ_k τ_k` (control), so the arm-vs-control difference is `δ_j = 0.5·τ_j + 0.5·Σ_k τ_k` — a mix of all components (it collapses to `δ = τ` only at K = 2). The leaf coordinates are coupled; the **composed outputs** (`rpv_cate_samples`, computed by `_compose_rpv_cate_jax_mv` via per-arm potential-outcome evaluation and differencing) ARE genuine arm-vs-control contrasts, which is what downstream consumers read.
- **The tau forest contributes to the control prediction** (`−0.5·Σ τ`); the prognostic forest does not absorb the control response by itself at K ≥ 3.

A consequence for the prior: with the per-channel diagonal leaf prior `τ_chan · I` on the **components**, the implied prior on the actual contrasts is `cov(δ) = 0.25·τ_chan·(I + (K+1)·11ᵀ)` — per-contrast prior variance `0.25·(K+2)·τ_chan` (equal to the binary-arm `τ_chan` at K = 2, 1.25× at K = 3, 3× at K = 10) with prior correlation `(K+1)/(K+2)` between contrasts. This is a shared-effect shrinkage structure that intensifies with K: contrasts are pooled toward each other a priori. It is a deliberate consequence of the coding (not a bug), but it is a real methodological property — the per-contrast SBC sweep (deferred from this change) is the instrument that quantifies whether it stays calibrated at large K.

Alternatives considered and rejected for this change:

- **Helmert contrasts** (each column codes one treatment vs the average of all prior treatments) — orthogonal but harder to interpret; each leaf no longer maps to a single treatment effect. Reject for v0.2.
- **One-hot K-column coding** (K columns, one per arm) — overspecified, requires a sum-to-zero constraint; introduces an unneeded identifiability constraint into the conjugate update. Reject.
- **Sum-coded `(K − 1)`** (each treatment vs grand mean) — would give each leaf a "vs grand mean" interpretation but loses the natural "vs control" semantics that pytyche's downstream (Thompson allocation, graduation candidate detection) operates on. Reject.

If a future change wants to support a more sophisticated contrast scheme, the dispatch at the entry point makes that easy. v0.2 ships treatment-vs-control reference coding.

## Multivariate Normal-Normal conjugate at Stage 1b

There are **two** treatment-leaf draws per tree, one per channel (this was easy to lose in the scalar framing): the **alpha** (conversion / probit) leaf with error scale `sigma2_conv = 1.0` and prior precision `1 / tau_conv`, and the **beta** (severity / log-revenue NN) leaf with error scale `sigma2_sev = 1 / tau_0` and prior precision `1 / tau_sev`. The per-channel prior variances are not a `GPUBCFConfig` field — they are computed inline in `_single_chain_step` as `tau_conv_tau = tau_sev_tau = 1 / num_trees_tau` (`model.py:85-86`). The binary-arm per-leaf posterior precision is `sum_h2 / sigma2 + 1 / tau_prior` (conversion: `sum_h2 + 1/tau_conv` since `sigma2_conv = 1`; severity: `sum_h2 / sigma2_sev + 1/tau_sev`).

The multivariate generalization for K ≥ 3 carries, **per channel**:

- **Per-leaf sufficient statistics**: `sum_hr` becomes a `(K − 1,)` vector accumulating `basis_visitor.T · residual_visitor` across visitors in the leaf; `sum_h2` becomes a `(K − 1, K − 1)` matrix accumulating `basis_visitor.T · basis_visitor` (channel-masked: all visitors for conversion, converters only for severity).
- **Per-leaf posterior**: `Normal(P^{-1} @ (sum_hr / sigma2), P^{-1})` with precision `P = sum_h2 / sigma2 + (1 / tau_chan) · I`, where `sigma2 = 1` (alpha) or `sigma2_sev = 1/tau_0` (beta) and `tau_chan = tau_conv_tau` or `tau_sev_tau`. The `sigma2_sev` scaling on the severity `sum_h2` matrix must be carried — dropping it (treating both channels as `sigma2 = 1`) is a silent bug.

The prior precision matrix is **fixed** and diagonal — `(1 / tau_chan) · I` per channel. Each leaf **component** has the binary-arm scalar's prior variance, but the implied prior on the actual arm-vs-control **contrasts** is not the binary-arm prior: it grows with K and couples the contrasts (see §`_compute_basis Z multi-arm contrast coding` for the `0.25·(K+2)·τ_chan` derivation). It is **not** sampled; there is no Inverse-Wishart hyperprior on the leaf covariance in v0.2 (that would be a separate, larger methodology addition with no scalar precedent to generalize — explicitly out of scope).

This is implemented entirely in pytyche's own kernels: `_hurdle_sufficient_stats*` (in `lml.py`) accumulates the per-leaf `(K−1,)` first-order and `(K−1, K−1)` second-order statistics per channel, and `_hurdle_step_forest` (in `step.py`) computes the two multivariate leaf posteriors — the per-leaf Cholesky solve of `P` and the correlated multivariate-normal leaf draw — with `jnp.linalg`, inside the existing vmap/scan structure. There is no dispatch to bartz here; the joint hurdle kernel does not consume bartz's step primitives (see `bartz-interface-migration`). The bartz mixed/multivariate State machinery is not on this path.

### Implementation approach: correctness-first, in-scan (the fast-path shortcut does not survive)

The binary-arm NN fast path (`sequential_body_nn`) is fast because every visitor's basis is `±0.5`, so `basis² = 0.25` is a single constant and each leaf's precision is just `count × 0.25` — depending only on *how many* visitors are in a leaf, never *which*. That lets the structure-only factors (leaf-posterior `mean_factor`/`centered_leaves`, the O(1) split-ratio denominators) be precomputed from **counts alone** in the parallel Stage 1 (`_precompute_likelihood_terms_hurdle`, `_precompute_leaf_terms_hurdle`).

This shortcut **does not survive contrast coding.** With treatment-vs-control coding a control visitor contributes `0.25` to *every* entry of the `(K − 1, K − 1)` matrix (its basis is `(−0.5, …, −0.5)`) while a treatment-`j` visitor contributes `0.25` to a single diagonal entry. So per-leaf `sum_h2` is a genuine matrix that depends on the *arm mix* of the leaf, not a count — it cannot be recovered from `count × basis_sq`.

**v0.2 ships the correctness-first path (Option B):** the tau-forest multivariate body scatters per-leaf `(K − 1)` `sum_hr` and `(K − 1, K − 1)` `sum_h2 = Σ basis·basisᵀ`, then does the per-leaf Cholesky solve + correlated MV draw **inside the `lax.scan`**, without porting the count-based precompute. The structure-only `sum_h2` matrices *could* be hoisted to the parallel stage (they don't depend on residuals), but doing so means porting the matrix-valued precompute + the merge-at-`move.node` machinery — semi-significant new code for a saving that is negligible at K = 3 and only potentially material at K = 10 / large `tree_size`. The optimized hoist is therefore a **profile-driven follow-up** (gated on the task-11 K = 10 characterization), not v0.2 scope. The move-aware O(1) split-ratio and the fused residual scatter-adds from the parallel-LML refactor are retained in both forms — the only thing left in-scan under Option B is the per-leaf leaf-sampling factorization.

## Stage 2: severity precision stays scalar

An earlier draft of this design proposed generalizing Stage 2 to a Normal-Inverse-Wishart draw of a `(K − 1) × (K − 1)` error-precision matrix, with `tau0_samples` becoming a matrix and `sigma2_samples` its inverse. **That is wrong for this model, and is dropped.**

`tau_0` in `model.py` is the precision of the **scalar** severity residual `sev_combined = y_log − mu_sev − (tau_sev · basis)`. Each visitor is assigned to exactly one arm and observes exactly one log-revenue, so its severity residual is a scalar **regardless of K** — `tau_sev · basis` is a per-visitor dot product `(K − 1) · (K − 1) → scalar`. There is no `(K − 1)`-vector of residuals per visitor (potential outcomes are not jointly observed), hence no `(K − 1) × (K − 1)` residual covariance to sample. **Stage 2 stays the existing scalar Normal-Inverse-Gamma / Gamma draw at every K**, byte-for-byte the same code; `tau0_samples` stays `(S_total,)` and `sigma2_samples` stays the scalar `1 / tau0_samples` property.

Where did the matrix come from? The genuine `(K − 1) × (K − 1)` coupling lives at **Stage 1b** — the tau-forest *leaf-vector* posterior covariance, which is full because control visitors load on every contrast column. The earlier draft conflated that (legitimate, leaf-level) covariance with a (nonexistent) Stage-2 residual covariance. The conflation traces to the api-design-notes framing of multi-arm as "integrating bartz's multivariate primitives," which carry a `k × k` *residual* covariance because genuine multivariate BART has `k` observed outcomes per row. Pytyche's hurdle has one observed scalar outcome per row, so that primitive's `k × k` Σ has no analogue here. The proposal correctly revised away from the bartz-State dispatch; this section completes that revision by dropping the residual-covariance idea that came with it.

Consequences: no Wishart-Bartlett sampler, no `df` prior to choose, no bartz precision-sampler decision, no `(K − 1, K − 1)` `tau0_samples` field, and no "precision matrix is positive-definite" invariant. The variance/precision-positivity invariant remains (scalar `tau_0 > 0` at every K).

## GFR warm-start: generalize the GPU path (it is the production warm-start)

`fit_joint_hurdle_bcf` runs GFR warm-start before MCMC by default (`num_gfr_sweeps = 5`, `gfr_backend = "gpu"`). The **GPU GFR path is the production warm-start, not an optional knob** — it is how the BCF reaches informative posteriors efficiently; a cold-start (`num_gfr_sweeps = 0`) K ≥ 3 fit is a real degradation, not an acceptable v0.2 shape. So the GPU GFR tau-forest sweep MUST be generalized to `(K − 1)`-vector leaves alongside the MCMC Stage-1b generalization.

The GPU GFR tau sweep (`src/pytyche/bcf/gfr.py`: `_gfr_grow_tree`, `_gfr_level_split_logps`, `_gfr_sample_leaves`, `_gfr_sweep_forest`, `_gfr_single_chain_sweep`) is scalar-leaf-bound today — it draws `random.normal(k_a, (tree_size,))` per leaf and backfits `new_alpha[new_li] * basis`. The generalization mirrors the MCMC body exactly: the tau-forest GFR leaf draw becomes the same per-leaf `(K − 1)`-vector multivariate Normal-Normal conjugate (Cholesky solve + correlated draw, fixed diagonal per-channel prior), dispatched on `basis.ndim`; the mu-forest GFR sweep stays scalar; the split log-marginals reuse the same `_log_marginal_leaves` math (which is shared with MCMC — note the fingerprint-leak caution: prefer a separate multivariate code path over an in-place `basis.ndim` branch in the shared scalar helper). Because GFR shares `_log_marginal_leaves` / `_hurdle_sufficient_stats*` with the MCMC body, the multivariate suff-stats from §`...Stage 1b` are reused — GFR does not need its own.

**`cpu_gfr.py` (StochTree CPU GFR) stays legacy / K = 2 only.** It is the bench/legacy backend (`gfr_backend = "cpu"`), not the production path; its `leaf_vector[start]/[start+1]` hardwired output_dim = 2 is left scalar. K ≥ 3 with `gfr_backend = "cpu"` is out of scope (raise / document as unsupported); the production `gfr_backend = "gpu"` path carries multi-arm.

## Result dataclass shape evolution

The result arrays follow a **visitor-major, chains-concatenated** convention — chains are flattened into the sample axis, `S_total = (num_mcmc / thin_factor) · num_chains`, and the leading axis is the visitor `n` (see `model.py:633-650`). The locked `JointGPUBCFResult` sample-array inventory at K = 2 is:

```
   rpv_cate_samples (n, S_total)            float32 CPU — always populated
   p0_samples       (n, S_total)            jax.Array  — None unless retain_channel_samples
   p1_samples       (n, S_total)            jax.Array  — None unless retain_channel_samples
   sev0_samples     (n, S_total)            jax.Array  — None unless retain_channel_samples
   sev1_samples     (n, S_total)            jax.Array  — None unless retain_channel_samples
   tau0_samples     (S_total,)              float32    — scalar global precision
   sigma2_samples   property → 1 / tau0_samples
   (plus p0_mean/p1_mean/sev0_mean/sev1_mean, tau_hat_quantiles, num_chains,
    num_gfr_sweeps, diagnostics, phase_timing, topology_history — full
    inventory pinned in RESULT_FIELDS_SNAPSHOTS_V2)
```

The K ≥ 3 extension adds the per-arm forms alongside (not replacing) the binary-arm fields, in the **same** visitor-major convention with a trailing arm axis:

```
   rpv_cate_samples (n, S_total, K - 1)     float32 CPU — always populated; the
                                            jointly-sampled K-1 contrast vector
   p_samples        (n, S_total, K)         jax.Array  — None unless retain_channel_samples
   sev_samples      (n, S_total, K)         jax.Array  — None unless retain_channel_samples
   tau0_samples     (S_total,)              float32    — scalar, UNCHANGED at K>=3
```

At K = 2, the new per-arm fields (`p_samples`, `sev_samples`) are `None` and the legacy fields are populated. At K ≥ 3, the legacy paired fields (`p0_samples`, `p1_samples`, etc.) are `None` and the per-arm fields are populated; `rpv_cate_samples` is populated in both cases (scalar contrast at K = 2, `(K − 1)` contrast vector at K ≥ 3). The `(n, S_total, K − 1)` `rpv_cate_samples` is the always-present primary output — the jointly-sampled contrast posterior the recommendation engine reads `P(arm_k best | segment)` from.

`tau0_samples` and `sigma2_samples` are **shape-invariant in K**: scalar `(S_total,)` precision and the scalar `1 / tau0_samples` property at every K (per §`Stage 2: severity precision stays scalar`). The locked spec's "sigma2_samples is a property computing 1 / tau0_samples" scenario is unchanged.

This expansion is additive — no existing field is removed or renamed. Binary-arm code that accesses `result.p0_samples` continues to work at K = 2 and gets `None` at K ≥ 3. Multi-arm code accesses `result.p_samples`/`result.rpv_cate_samples` and indexes the trailing arm/contrast axis. Downstream consumers (the `sequential-experiment-api` recommendation engine) dispatch on which set of fields is populated.

## `compute_channel_correction` is removed

At proposal time this section specified a per-arm IPW generalization of `compute_channel_correction`. On review the primitive is **removed instead**.

`compute_channel_correction` is a public symbol (in the locked `bcf-public-api` reachable-symbols set, exported from `__init__`, pinned in the contract-test surface) but it is **not on any live path** — `target/sequential.py` and the calibration pipeline consume `result.rpv_cate_samples` directly; the function only ever existed as a prototype of the semiparametric per-segment EIF/IPW correction explored in `docs/concepts/bcf-calibration-at-scale.md` §`Semiparametric correction`. That section already records the negative result: all four decomposition variants (naive RPV, ratio EIF, log-space, `gate_dp`) failed to translate per-channel correction into a calibrated composed RPV GATE — the product `p · m` amplifies residual binary bias through a nonlinear composition the per-channel correction does not account for.

Rather than carry a dead primitive into the K-arm surface (and re-derive its under-specified `gate_log` converter-propensity and the omitted `gate_dp` for K arms), this change deletes it:

- `correction.py` is removed.
- The `compute_channel_correction` entry leaves the `bcf-public-api` "BCF public symbols are reachable at canonical paths" requirement (a MODIFIED delta) and its import scenario.
- The `__init__` re-export and the `tests/test_bcf/test_contract.py` signature/import entries are pruned.
- `docs/concepts/bcf-calibration-at-scale.md` gains a one-line "removed" status on the §`Semiparametric correction` section; `docs/concepts/glossary.md` drops the symbol's line.

If a future change wants a calibrated per-segment correction, it starts from the documented negative result, not from this prototype.

## TruthResult shape evolution

The binary-arm `TruthResult` carries `(p0_values, p1_values, m0_values, m1_values, sigma0_values, sigma1_values)`. The K-arm generalization is to add list-shaped per-arm fields alongside:

```
   p_values     list[np.ndarray] of length K     [populated at K >= 3]
   m_values     list[np.ndarray] of length K     [populated at K >= 3]
   sigma_values list[np.ndarray] of length K     [populated at K >= 3]
```

At K = 2 the legacy paired fields are populated; at K ≥ 3 the per-arm lists are populated.

`build_truth` then assembles the `CalibrationTruth`. Note: **`CalibrationTruth` has no `true_tau` field** (an earlier draft of this design and the generator-core spec scenarios wrongly named one — `true_tau` lives only on `target/sequential.py`'s `RoundData`). The real per-visitor CATE lives in `CalibrationTruth.cate_per_visitor: AlignedVisitorArray` (1-D-only), with `conv_cate_per_visitor` / `aov_cate_per_visitor` and the raw `p0/p1/m0/m1_per_visitor` channel arrays. `CalibrationTruth` is a **locked, versioned contract** (`CONTRACT_VERSION = 1`, `src/pytyche/contracts.py:575`), so the K-arm extension is a scoped contract change: add per-contrast / per-arm fields and bump `CONTRACT_VERSION` to 2.

### Upstream generator types the K-arm truth flows through

Two binary-baked types upstream of `TruthResult` must also extend (these were missing from the original proposal's generator scope):

- **`MetricMode`** (`generators/core.py`) currently carries exactly `p0/p1/m0/m1/sigma0/sigma1_surface` with `__post_init__` validation demanding the paired hurdle surfaces. K-arm needs per-arm surfaces — extend to carry per-arm surface lists (length K) for the hurdle metric, with K = 2 preserving the paired-field form bit-identically. `compute_potential_outcomes` reads K from the `MetricMode` arm count (it has no separate `K` parameter).
- **`AssignmentConfig`** currently carries only `treatment_allocation: float` (validated in `(0, 1)`). K-arm needs a categorical field (e.g. `p_assign: tuple[float, ...] | None`) summing to 1; default uniform `[1/K, …, 1/K]` at K > 2, the `0.5` default preserved at K = 2.

- **`CalibrationTruth`** (`contracts.py:575`, `CONTRACT_VERSION = 1`) gains K-arm fields and bumps to `CONTRACT_VERSION = 2`: a per-contrast `contrast_cate_per_visitor: list[AlignedVisitorArray] | None` (length K − 1, the j-th = `p_{j+1}·m_{j+1} − p_0·m_0`) and per-arm `p_per_visitor` / `m_per_visitor: list[AlignedVisitorArray] | None` (length K), populated at K ≥ 3 alongside the legacy 1-D fields (which stay populated at K = 2, `None` at K ≥ 3). `cate_per_visitor` stays 1-D and populated at K = 2; at K ≥ 3 the per-contrast list carries the heterogeneity. `build_truth` dispatches on K. Confirm no downstream calibration consumer assumes a single `cate_per_visitor` array at K ≥ 3 (the SBC layered-calibration surface is downstream in L2/sequential; the K = 2 form is unchanged). A broader prune/redesign of staler generator surface (e.g. the `MetricMode` two-arm shape) is explicitly deferred to a follow-up; this change does the minimum to produce correct K-arm `clustered_realistic` truth.

## Binary-arm fingerprint preservation: the verification gate

The locked spec pins binary-arm fingerprints at `1e-3` tolerance for `fit_continuous_bcf`, `fit_binary_bcf`, `fit_hurdle_bcf`, and `fit_joint_hurdle_bcf` (single chain and multi-chain). Three of those four are not touched by this change. The fourth — `fit_joint_hurdle_bcf` — runs the K = 2 dispatch path which is byte-identical to the pre-change code.

The verification gate for this change:

1. Run the existing binary-arm BASELINE_JOINT_SINGLE and BASELINE_JOINT_MULTI fingerprint tests on `main` (pre-change) to capture the baseline.
2. Apply the K-arm extension changes.
3. Re-run the same tests; they MUST produce bit-identical outputs (within the spec's `1e-3` tolerance, which is the snapshot tolerance, but the actual outputs are bit-identical because the K = 2 dispatch routes to the unchanged code).

If any binary-arm fingerprint moves, the change is rejected and rolled back; that means the K = 2 dispatch boundary leaked.

Beyond the existing tests, this change adds K ≥ 3 fingerprints to the Layer 2 suite — pinned at the same `1e-3` tolerance:

- BASELINE_JOINT_K3: small seeded K = 3 fit on a synthesized DGP with known per-arm effects
- BASELINE_JOINT_K10: smaller seeded K = 10 fit on a stress-test DGP

These verify the multi-arm code path produces stable outputs over the life of the change. They are added to the Layer 2 contract suite permanently (not removed at archive).

## Threat model: small per-arm n

The binary-arm hurdle BCF is robust to low conversion rates (3-10% e-commerce baseline) because the joint inference shares information across the conversion and severity channels. Multi-arm with K ≥ 5 splits the data across more arms, so per-arm effective sample size shrinks; at K = 10 with 50k visitors per round and 5% baseline conversion, each arm carries ~5k visitors with ~250 converters.

The literature (api-design-notes §9.7) is explicit that this regime degrades gracefully under Bayesian inference: posteriors widen, Thompson allocation moves toward uniform, downstream decisions defer rather than mistarget. The threat is not "wrong answers"; it is "low information gain per round, so the recommendation engine takes more rounds to converge."

For this change specifically: the spec scenarios characterize stability of the K = 10 fingerprint over seed variation. If the K = 10 posterior is bimodal or the optimizer fails to converge on some seeds, the multivariate code path has a bug. The K = 3 demo case is well within the regime where the methodology is known to work; the K = 10 case is where the implementation has to hold.

## Dependencies and ordering

This change does NOT functionally depend on `bartz-interface-migration`. (An earlier draft asserted it "cannot consume the mixed code path" without that migration; that was based on a misreading — pytyche's joint hurdle kernel home-rolls its inference and consumes no bartz mixed/multivariate State. The multivariate generalization is pytyche-side jnp work.) The two changes overlap on the BCF modules, so landing the import-fix first keeps the tree tidy, but it is not a gate.

The real ordering constraint is with `pytyche-l2-power-user-api`, which renames `fit_joint_hurdle_bcf → fit_hurdle_bcf(pooling="joint")` and reshapes `JointGPUBCFResult → HurdleBCFResult` over this estimator. The intended apply-order is multi-arm → L2 → L1 (L2's `pt.fit` dispatcher already assumes `fit_hurdle_bcf` handles K≥3).

The vendor pin (`vendor/bartz @ feat/hurdle-bcf-nonlocal-mh-moves`) stays, with no bump and no patch — the multivariate work is entirely pytyche-side `jnp.linalg` at Stage 1b, and Stage 2 reuses the existing scalar Gamma draw, so no bartz precision-sampler is reached.

Downstream changes that depend on this:

- `sequential-experiment-api` — the K-arm joint hurdle BCF is the per-round estimator consumed by the recommendation engine. The L1 surface (`pt.sequential_experiment`, `Cell`, `Policy`, etc.) is drafted against the K-arm interface this change ships.

## What this change does NOT do

- **L1 sequential experiment API.** No `pt.sequential_experiment`, no `Cell` / `Policy` / `Schedule` types. Those land in `sequential-experiment-api`.
- **Thompson allocation, ε-clip, recommendation engine.** Same — `sequential-experiment-api`.
- **Variance-forest heteroscedasticity extension.** v0.3+; this change ships K ≥ 3 with homoscedastic (NN, `per_leaf_gamma=False`) noise per the gpu-hurdle-parallel-lml trajectory.
- **Continuous treatment / dose-response.** v0.3+; discrete K-arm only.
- **bartz upstream contributions.** Consumes existing primitives at the vendor pin.
- **Option 2 scope hedge.** Explicitly rejected per the `sequential-experiment-api` proposal's Dependencies note. v0.2 commits to Option 3.
- **Per-leaf precision modifiers (NG) extension to multivariate.** The single-forest NG shortcut stays at binary-arm legacy in v0.2; K ≥ 3 uses NN. The lit-supported successor (separate variance forest) is v0.3+ scope per api-design-notes §9.12.
- **Public API signature breakage on the load-bearing surface.** `fit_joint_hurdle_bcf`, `GPUBCFConfig`, `_compute_basis`, `JointGPUBCFResult` all retain backwards-compatible signatures. K = 2 inputs produce K = 2 outputs as before; K ≥ 3 inputs produce K-arm-shaped outputs. The one deliberate removal is `compute_channel_correction` (a non-load-bearing failed prototype, dropped per §`compute_channel_correction is removed`) — a breaking removal of that symbol only, with no live consumers.
