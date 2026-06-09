## Why this design

The methodology decision (Option 3) is locked in `docs/scratch/api-design-notes-2026-06-03.md` §9.2 and reaffirmed in the `sequential-experiment-api` proposal's Dependencies section. This document does not re-litigate Option 1 / Option 2 / Option 3; it specifies how Option 3 lands in pytyche given (a) the binary-arm code path that already exists, (b) pytyche's home-rolled joint hurdle kernel that this change generalizes with `jnp.linalg` (NOT a bartz multivariate-State consumer — see the Dependencies section), and (c) the locked `bcf-public-api` spec.

The work is mechanical generalization of pytyche's existing shared-topology joint hurdle BCF mechanism — dual scalar leaves become dual K − 1 vector leaves; scalar Normal-Normal conjugate at Stages 1b + 2 of `_hurdle_step_forest` becomes multivariate Normal-Normal conjugate; `_compute_basis(Z)` produces a contrast matrix; result and correction-API shapes carry an arm axis. The architectural call this design centers on is the dispatch boundary between binary-arm and multi-arm code paths.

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

2. **`_hurdle_step_forest` Stages 1b + 2** generalize from scalar Normal-Normal conjugate to multivariate Normal-Normal conjugate at K ≥ 3. Justification: this is the load-bearing math change for Option 3 — the joint K-vector leaf posterior is computed from the multivariate Normal-Normal conjugate with the K − 1 dimensional precision matrix. The 3-stage pattern (Stage 1a per-channel propagation, Stage 1b joint treatment-leaf update, Stage 2 joint error-variance update) is preserved; the per-leaf math at Stages 1b + 2 generalizes. K = 2 runs the legacy scalar code unchanged.

3. **`JointGPUBCFResult` field inventory** expands at K ≥ 3 to carry per-arm channel samples (`p_samples: (num_chains, num_mcmc, n, K)`, `sev_samples: (num_chains, num_mcmc, n, K)`) and per-arm CATE samples (`rpv_cate_samples: (num_chains, num_mcmc, n, K − 1)`). At K = 2 the legacy field names (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples`, scalar `rpv_cate_samples` with shape `(num_chains, num_mcmc, n)`) are preserved. Justification: binary-arm consumers cannot break; the multi-arm fields need separate names because they carry an additional axis. See §`Result dataclass shape evolution` below for the field inventory in full.

4. **`compute_channel_correction` signature** broadens to accept per-arm channel samples and K-categorical Z. At K = 2 the existing `(p0, p1, sev0, sev1, Z, pi, ...)` signature is preserved with binary-arm dispatch. At K ≥ 3 the signature accepts `(p, sev, Z, pi, ...)` with shapes `p: (n, S, K)`, `sev: (n, S, K)`, `Z: (n,)` integer, `pi: (n, K)`. Output keys (`gate_channel`, `gate_rpv`, `gate_log`, `seg_counts`) are preserved; their shapes become `(K − 1, num_segments, S)` for the contrast outputs. Justification: the function's purpose (per-channel semiparametric correction for segment GATEs) is preserved; the multi-arm extension is per-arm IPW within the same EIF / pseudo-outcome decomposition.

5. **`_hurdle_sufficient_stats*` helpers** generalize from scalar to multivariate; the K = 2 path remains scalar. Justification: these are the per-leaf sufficient-statistics accumulators that feed `_hurdle_step_forest`'s leaf updates; multivariate updates require multivariate sufficient statistics.

6. **`GPUBCFConfig`** field inventory is unchanged. K is inferred from `Z`, not configured. Justification: K is an attribute of the data, not the inference engine. The `GPUBCFConfig` 25-field snapshot in the locked spec is preserved.

If any of the above changes are unacceptable, the alternative is a parallel `fit_multi_arm_joint_hurdle_bcf` entry point with its own result dataclass and helpers, leaving `fit_joint_hurdle_bcf` strictly binary-arm. That avoids modifying the locked spec but produces a duplicated public surface and pushes K-arm into a second-class citizen surface that the `sequential-experiment-api` change would have to wrap around — an undesirable shape per the api-design-notes §4 framing ("the API succeeds the script — not a wrapper over it"). The recommendation is to modify the locked spec; the recommendation can be reversed if push-back is strong.

## `_compute_basis` Z multi-arm contrast coding

The binary-arm coding is adaptive `{-0.5, +0.5}` per `src/pytyche/bcf/preprocess.py:34`. This centers the treatment indicator around zero so that the prognostic forest (μ) and treatment forest (τ) have orthogonal interpretations: μ is the response at the mid-point of the basis, τ is the slope across the basis.

For K ≥ 3, the proposed contrast coding is **treatment-vs-control reference coding** with the same `{-0.5, +0.5}` magnitude as the binary case:

- Column `j` of the `(n, K − 1)` basis matrix is `+0.5` if `Z = j + 1` (treatment `j + 1`), `-0.5` if `Z = 0` (control), and `0` otherwise.

This preserves the binary-arm interpretation as a special case (K = 2 → one column, equivalent to the existing `(n,)` shape) and gives each of the K − 1 treatment leaves a direct interpretation as "treatment `j + 1` vs control GATE." The control arm is the baseline; the prognostic forest absorbs the control response.

Alternatives considered and rejected for this change:

- **Helmert contrasts** (each column codes one treatment vs the average of all prior treatments) — orthogonal but harder to interpret; each leaf no longer maps to a single treatment effect. Reject for v0.2.
- **One-hot K-column coding** (K columns, one per arm) — overspecified, requires a sum-to-zero constraint; introduces an unneeded identifiability constraint into the conjugate update. Reject.
- **Sum-coded `(K − 1)`** (each treatment vs grand mean) — would give each leaf a "vs grand mean" interpretation but loses the natural "vs control" semantics that pytyche's downstream (Thompson allocation, graduation candidate detection) operates on. Reject.

If a future change wants to support a more sophisticated contrast scheme, the dispatch at the entry point makes that easy. v0.2 ships treatment-vs-control reference coding.

## Multivariate Normal-Normal conjugate at Stage 1b

The binary-arm Stage 1b update is the standard Normal-Normal conjugate: for each leaf, given sufficient statistics `(sum_hr, sum_h2)` accumulated over visitors in the leaf, the posterior on the scalar treatment effect is `Normal(sum_hr / (sum_h2 + tau_prior), 1 / (sum_h2 + tau_prior))` (in precision form, with `tau_prior` the prior precision).

The multivariate generalization for K ≥ 3 carries:

- **Per-leaf sufficient statistics**: `sum_hr` becomes a `(K − 1,)` vector accumulating `basis_visitor.T @ residual_visitor` across visitors in the leaf; `sum_h2` becomes a `(K − 1, K − 1)` matrix accumulating `basis_visitor.T @ basis_visitor` across visitors in the leaf.
- **Per-leaf posterior**: `Normal((sum_h2 + tau_prior_matrix)^{-1} @ sum_hr, (sum_h2 + tau_prior_matrix)^{-1})` where `tau_prior_matrix` is the prior precision matrix on the K − 1 dimensional contrast vector.

The prior precision matrix at the start is diagonal with the same `1 / tau_prior_var` on each diagonal entry, where `tau_prior_var` is the scalar prior variance from `GPUBCFConfig` — preserving the binary-arm semantics (each contrast has the same prior variance as the binary-arm scalar).

This is implemented entirely in pytyche's own kernels: `_hurdle_sufficient_stats*` (in `lml.py`) accumulates the per-leaf `(K−1,)` first-order and `(K−1, K−1)` second-order statistics, and `_hurdle_step_forest` (in `step.py`) computes the multivariate leaf posterior — the per-leaf Cholesky solve of `(sum_h2 + tau_prior_matrix)` and the multivariate-normal leaf draw — with `jnp.linalg`, inside the existing vmap/scan structure. There is no dispatch to bartz here; the joint hurdle kernel does not consume bartz's step primitives (see `bartz-interface-migration`). The bartz mixed/multivariate State machinery is not on this path.

## Multivariate Normal-Inverse-Wishart at Stage 2

The binary-arm Stage 2 update is Normal-Inverse-Gamma for the scalar error variance (`sigma2`). The multivariate generalization is Normal-Inverse-Wishart for the K − 1 dimensional error covariance matrix.

Pytyche computes the multivariate sufficient statistics across the joint posterior at the end of each Gibbs sweep and samples the `(K−1)×(K−1)` precision matrix from the Wishart posterior — generalizing the existing scalar `tau_0` Gamma draw in `model.py`. The Wishart-Bartlett sampler is a ~10-line jnp routine (Cholesky of the posterior scale, lower-triangle normals + chi/gamma diagonal); optionally it can reuse bartz's private `_sample_wishart_bartlett` if we re-export it, but there is no State-level dispatch — pytyche owns this draw, as it owns the scalar one today. Note: bartz's mixed `_step_error_cov_inv_diag` (`_step.py:2334-2361`) is the *diagonal* per-component update and is NOT the right primitive — the severity contrasts need a *full* covariance because they share the control arm.

The prior on the precision matrix is Wishart with `df = K` (just above the diffuse threshold — for a (K − 1) × (K − 1) precision matrix the prior is proper iff `df > K − 2`, so `df = K` is one above the reference) and scale matrix proportional to identity, chosen to recover the binary-arm Inverse-Gamma prior exactly at K = 2.

**Rationale for `df = K` specifically** (vs `df = K − 1`, `df = K + 1`, or larger values): not anchored to a literature citation or own-data benchmark; `df = K` is the smallest integer strictly above the proper-prior threshold (`df > K − 2` for proper, so `df = K` is one above the reference of `df = K − 1`). The choice reflects a "diffuse-as-possible-while-proper" instinct rather than a derived optimum — at small leaves the data are weak, so tightening the prior would risk dominating the posterior, and the marginal sufficiency of `df = K − 1` is borderline. Treating this as a semi-reasonable starting point pending tuning.

Future tuning candidate: revisit if the K ≥ 3 calibration sweep shows systematic over- or under-coverage on the off-diagonal contrast intervals.

## Result dataclass shape evolution

The locked `JointGPUBCFResult` field inventory at K = 2 carries (per the spec's `RESULT_FIELDS_SNAPSHOTS`):

```
   p0_samples       (num_chains, num_mcmc, n)
   p1_samples       (num_chains, num_mcmc, n)
   sev0_samples     (num_chains, num_mcmc, n)
   sev1_samples     (num_chains, num_mcmc, n)
   rpv_cate_samples (num_chains, num_mcmc, n)
   tau0_samples     (num_chains, num_mcmc)
   sigma2_samples   property → 1 / tau0_samples
   ...
```

The K ≥ 3 extension adds the per-arm forms alongside (not replacing) the binary-arm fields:

```
   p_samples        (num_chains, num_mcmc, n, K)         [populated at K >= 3]
   sev_samples      (num_chains, num_mcmc, n, K)         [populated at K >= 3]
   rpv_cate_samples (num_chains, num_mcmc, n, K - 1)     [populated at K >= 3 with the K - 1 contrast vector]
   tau0_samples     (num_chains, num_mcmc, K - 1, K - 1) [precision matrix at K >= 3]
```

At K = 2, the new per-arm fields are `None` and the legacy fields are populated. At K ≥ 3, the legacy paired fields (`p0_samples`, `p1_samples`, etc.) are `None` and the per-arm fields are populated.

The `sigma2_samples` property generalizes: at K = 2 it remains `1 / tau0_samples` (scalar); at K ≥ 3 it returns the inverse of the precision matrix (covariance matrix) of the residuals. The locked spec's "sigma2_samples is a property computing 1 / tau0_samples" scenario is updated to cover both shapes.

This expansion is additive — no existing field is removed or renamed. Binary-arm code that accesses `result.p0_samples` continues to work at K = 2 and gets `None` at K ≥ 3. Multi-arm code accesses `result.p_samples` and indexes into the K axis. Downstream consumers (the `sequential-experiment-api` change's recommendation engine) dispatch on which set of fields is populated.

## `compute_channel_correction` per-arm IPW

The binary-arm correction (per `src/pytyche/bcf/hurdle/correction.py:20-66`) computes three GATE quantities per segment:

- `gate_channel`: ratio EIF decomposition (binary + severity on full sample)
- `gate_rpv`: per-arm RPV pseudo-outcome
- `gate_log`: converter-restricted log-space severity correction (requires sigma2)

Each is computed from the binary-arm `(p0, p1, sev0, sev1)` channel samples + `Z` + `pi` + segment assignments. The per-segment IPW math uses `1 / pi` weights for treated visitors and `1 / (1 - pi)` weights for control visitors.

The multi-arm extension per arm uses the same EIF decomposition. For each contrast `j ∈ {1, ..., K − 1}` (treatment `j` vs control):

- Per-visitor IPW weight for the contrast: `1 / pi[v, j]` if `Z[v] == j`, `1 / pi[v, 0]` if `Z[v] == 0`, `0` otherwise (visitors assigned to other treatments do not contribute to this contrast).
- Per-segment GATE: same ratio EIF / per-arm RPV / log-space severity decomposition as binary-arm, applied to the (control, treatment-j) pair.

Output shapes: `gate_channel`, `gate_rpv`, `gate_log` each become `(K − 1, num_segments, S)` arrays at K ≥ 3 — one `(num_segments, S)` slice per treatment-vs-control contrast. At K = 2 the existing `(num_segments, S)` shape (called `(K, S)` in the locked spec where `K = num_segments`) is preserved.

The naming overlap between "K = number of treatments" and the spec's existing "K = number of segments" is unfortunate. Design.md treats `K` as treatments throughout; `num_segments` is used for segment count to avoid the collision. The spec delta should also adopt `num_segments` explicitly to disambiguate.

## TruthResult shape evolution

The binary-arm `TruthResult` carries `(p0_values, p1_values, m0_values, m1_values, sigma0_values, sigma1_values)`. The K-arm generalization is to add list-shaped per-arm fields alongside:

```
   p_values     list[np.ndarray] of length K     [populated at K >= 3]
   m_values     list[np.ndarray] of length K     [populated at K >= 3]
   sigma_values list[np.ndarray] of length K     [populated at K >= 3]
```

At K = 2 the legacy paired fields are populated; at K ≥ 3 the per-arm lists are populated. `build_truth` constructs the `CalibrationTruth.true_tau` array as a list of K − 1 per-contrast arrays at K ≥ 3, or the scalar per-visitor `true_tau` array at K = 2 (legacy form).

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

The vendor pin (`vendor/bartz @ feat/hurdle-bcf-nonlocal-mh-moves`) stays. No vendor bump is needed unless we opt to re-export the Wishart-Bartlett precision sampler (a one-line patch); otherwise that sampler is reimplemented in jnp.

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
- **Public API signature breakage.** `fit_joint_hurdle_bcf`, `GPUBCFConfig`, `compute_channel_correction`, `_compute_basis`, `JointGPUBCFResult` all retain backwards-compatible signatures. K = 2 inputs produce K = 2 outputs as before; K ≥ 3 inputs produce K-arm-shaped outputs.
