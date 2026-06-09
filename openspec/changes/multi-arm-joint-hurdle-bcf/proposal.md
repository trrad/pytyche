## Why

Pytyche's joint hurdle BCF (`fit_joint_hurdle_bcf`) is binary-arm: `Z ∈ {0, 1}`, leaves carry scalar (`b0`, `b1`) treatment parameters, `_compute_basis(Z)` returns shape `(n,)` with `{-0.5, +0.5}` adaptive coding, and the joint Stages 1b + 2 of `_hurdle_step_forest` run scalar Normal-conjugate updates. This was the right scope for validating the shared-topology methodology; it does not cover the operating regime pytyche's sequential experiment surface targets.

Real adaptive experimentation runs at K = 3 to K = 10 candidate treatments — multiple promo variants, multiple ship-incentive variants, multiple checkout treatments, often combined within a single round through Optimized cells. The follow-up `sequential-experiment-api` change consumes a K-arm joint hurdle BCF as its per-round estimator and cannot be drafted against the current binary-arm surface.

Three multi-arm options were on the table from the api-design synthesis (`docs/scratch/api-design-notes-2026-06-03.md` §9.2): K − 1 independent contrasts (Option 1), shared-μ + independent-τ (Option 2), and joint multivariate hurdle BCF with K-vector leaves (Option 3). The session's decision was **Option 3 for v0.2, no Option 2 hedge**.

The rationale is three load-bearing problems with independent-contrast approaches that all bite at realistic operating regimes:

1. **No cross-arm prognostic sharing.** Independent K − 1 contrasts each fit their own μ surface from ~2/K of the data. The shared-μ structure of Options 2 and 3 lets a visitor who received treatment T_A inform the conversion/severity baseline for T_B via the prognostic forest — a substantial efficiency win at marginal power.
2. **Selection bias on argmax over independent posteriors.** At K ≥ 3, picking `best_arm = argmax_k τ̂_k` from independent contrasts inherits the winner's-curse selection bias on max-of-K. The joint posterior eliminates this by construction.
3. **Control-data reuse violates independence.** Each of the K − 1 independent contrasts pulls from the same control observations. The contrasts are not jointly independent, and downstream uncertainty propagation (CI widths, Thompson allocation probabilities) is mis-stated.

Joint multivariate hurdle BCF resolves all three: one shared prognostic forest with K-vector leaves on the treatment side, one joint posterior over the K-vector contrast field per visitor, ε-clip and Thompson allocation operate directly on the joint posterior. The compositional structure pytyche already validates at binary-arm (shared tree topology across the probit conversion channel and the log-normal severity channel) extends cleanly.

The work is pytyche-side: the existing shared-topology hurdle kernel extends from dual scalar leaves to dual K-vector leaves. The joint hurdle MCMC is home-rolled (it calls no bartz step primitive and reads no bartz State outcome field — see `bartz-interface-migration`), so the multivariate generalization is done in pytyche's own kernels (`_compute_basis`, `lml.py` sufficient-stats, `_hurdle_step_forest` Stages 1b+2) using `jnp.linalg` matrix algebra. The single place a bartz primitive *could* be reused is the Stage-2 `(K−1)×(K−1)` precision draw — the Wishart-Bartlett sampler (`vendor/bartz/.../mcmcstep/_step.py:_sample_wishart_bartlett`, private) — which is a ~10-line jnp reimplementation if we prefer not to re-export it. This is not a research project; it is mechanical multivariate generalization of math pytyche already has at scalar.

## What Changes

**Joint hurdle BCF estimator generalizes from K = 2 to arbitrary K.**

- **MODIFIED** `fit_joint_hurdle_bcf` accepts `Z` as `(n,)` integer in `{0, 1, ..., K - 1}` with K inferred from `int(Z.max()) + 1`. K = 2 inputs continue to dispatch the binary-arm code path with bit-identical outputs to the pre-change implementation (binary-arm fingerprint preservation). K ≥ 3 inputs route through a new multivariate code path.
- **MODIFIED** `_compute_basis(Z)` (canonical home `pytyche.bcf.preprocess`) extends from `(n,)` adaptive coding `{-0.5, +0.5}` to `(n, K - 1)` contrast coding for K ≥ 3. At K = 2 the function returns the existing `(n,)` shape (no breakage). At K ≥ 3 the function returns a contrast matrix using treatment-vs-control reference coding (control is baseline; column `j` codes treatment `j + 1` against control). The specific contrast scheme is documented in design.md §`_compute_basis Z multi-arm contrast coding`.
- **MODIFIED** `_hurdle_step_forest` (canonical home `pytyche.bcf.hurdle.step`) Stages 1b and 2 generalize from scalar Normal-Normal conjugate to multivariate Normal-Normal conjugate (Wishart prior on the K − 1 dimensional precision matrix). The 3-stage shared-topology pattern (Stage 1a per-channel mean propagation, Stage 1b joint treatment-leaf update, Stage 2 joint error-variance update) is preserved; only the per-leaf math at Stages 1b + 2 generalizes.
- **MODIFIED** `JointGPUBCFResult` field inventory expands to carry per-arm channel samples and per-arm `rpv_cate_samples` when K ≥ 3. Specifically: `p_samples` becomes `(num_chains, num_mcmc, n, K)`, `sev_samples` becomes `(num_chains, num_mcmc, n, K)`, `rpv_cate_samples` carries shape `(num_chains, num_mcmc, n, K - 1)` for K ≥ 3. At K = 2 the legacy field names (`p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples`, `rpv_cate_samples` with the pre-change shape) are preserved exactly — no breaking change for binary-arm consumers. Design.md §`Result dataclass shape evolution` documents the field inventory in full.
- **MODIFIED** `compute_channel_correction` (canonical home `pytyche.bcf.hurdle.correction`) accepts per-arm channel samples and per-visitor categorical assignment. Inputs at K ≥ 3: `p` becomes `(n, S, K)`, `sev` becomes `(n, S, K)`, `Z` is `(n,)` integer in `{0, ..., K - 1}`, `pi` becomes `(n, K)` known-propensity matrix. Output keys `gate_channel`, `gate_rpv`, `gate_log` become `(K - 1, num_segments, S)` arrays carrying the K − 1 contrasts vs control per segment. At K = 2 the existing `(K, S)` shape is preserved with `K` indexing `num_segments` per the locked spec (no API-shape break).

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

- `bcf-public-api`: existing locked spec. This change adds K-arm scenarios to the locked behavioral requirements: `_compute_basis` produces `(n, K − 1)` contrast coding at K ≥ 3; `_hurdle_step_forest` Stages 1b + 2 carry multivariate Normal-Normal conjugate math; `JointGPUBCFResult` carries per-arm channel and CATE samples at K ≥ 3; `compute_channel_correction` accepts per-arm channel samples and produces K − 1 contrasts per segment; binary-arm fingerprints (BASELINE_JOINT_SINGLE, BASELINE_JOINT_MULTI) are preserved bit-for-bit.
- `generator-core`: existing locked spec. This change adds K-arm scenarios to the `clustered_realistic` template, generalizes `compute_potential_outcomes` and `TruthResult` to per-arm K-list shape, and extends `assign_and_observe` to accept K-categorical assignment configs. The binary-arm 50/50-default scenario is preserved.

## Documentation Impact

This change touches modules on the documented public surface (`src/pytyche/bcf/hurdle/model.py`, `src/pytyche/bcf/hurdle/correction.py`, `src/pytyche/bcf/preprocess.py`, `src/pytyche/bcf/config.py`, `src/pytyche/generate/`). Public function signatures broaden to accept K-arm inputs while preserving K = 2 behavior, so reference docs need extension rather than rewrite.

- docs/reference/pytyche.bcf.hurdle.compose.md: update — `fit_joint_hurdle_bcf` docstring extends to document K-arm Z encoding, the K = 2 vs K ≥ 3 dispatch, and the resulting field shape inventory.
- docs/reference/pytyche.bcf.hurdle.correction.md: update — `compute_channel_correction` docstring extends to document the per-arm input shapes and the K − 1 contrast outputs.
- docs/concepts/multi-arm-hurdle-bcf.md: create — concept doc covering the three-options trade-off (Option 1/2/3), the decision rationale for Option 3, the K-vector leaf math, the cross-arm prognostic sharing argument, the selection-bias-on-argmax-of-independent-contrasts pitfall this avoids, and the control-data-reuse independence issue. Cites Zhang & Misra 2022 (`docs/scratch/api-design-notes-2026-06-03.md` §9.1) for the coarse-personalization-recovers-99.5% empirical anchor.
- docs/concepts/sequential-targeting.md: update — existing concept doc mentions K = 2 throughout in code examples; update to cite Option 3 as the v0.2 multi-arm estimator and to reference the new multi-arm-hurdle-bcf concept doc.
- docs/concepts/bcf-calibration-at-scale.md: unchanged-confirmed — calibration narrative is K-agnostic; the coverage degradation analysis applies to the joint posterior whatever K is.
- docs/concepts/bartz-bcf-gpu-plan.md: update — the concept doc that the `bartz-interface-migration` change also updates; this change extends the description to cover the K ≥ 3 multivariate leaf/precision updates, computed in pytyche's own kernels with `jnp.linalg` (the joint hurdle kernel uses bartz only as tree-array utilities — there is no bartz multivariate-State dispatch).

## Impact

**Code.**

- `src/pytyche/bcf/preprocess.py`: `_compute_basis(Z)` extended to dispatch on `K = int(Z.max()) + 1`; K = 2 returns existing `(n,)` shape, K ≥ 3 returns `(n, K − 1)` contrast matrix
- `src/pytyche/bcf/hurdle/step.py`: `_hurdle_step_forest` Stages 1b + 2 generalized from scalar to multivariate Normal-Normal conjugate; per-leaf updates use K − 1 dimensional precision matrix
- `src/pytyche/bcf/hurdle/model.py`: `fit_joint_hurdle_bcf` dispatch logic to route K = 2 to legacy binary-arm code, K ≥ 3 to the new multivariate path
- `src/pytyche/bcf/hurdle/correction.py`: `compute_channel_correction` accepts per-arm channel samples + categorical Z; K = 2 input shape preserved
- `src/pytyche/bcf/lml.py`: sufficient-statistics helpers (`_hurdle_sufficient_stats*`) extended to multivariate; scalar K = 2 path preserved
- `src/pytyche/bcf/config.py`: `JointGPUBCFResult` field inventory extended with per-arm fields populated at K ≥ 3; legacy fields preserved at K = 2
- `src/pytyche/generate/`: `clustered_realistic` template + `compute_potential_outcomes` + `TruthResult` + `assign_and_observe` extended to K-arm; K = 2 defaults preserved

**Tests.**

- New: K ≥ 3 fingerprint scenarios on a small seeded K = 3 DGP (added to Layer 2 contract suite). Pinned outputs for `_compute_basis`, `_hurdle_step_forest`, `compute_channel_correction`, full `fit_joint_hurdle_bcf` end-to-end.
- New: K = 10 stress-test fingerprint (smaller seeded run) to verify the multivariate code path scales beyond the canonical demo K = 3.
- Preserved: existing `BASELINE_JOINT_SINGLE` and `BASELINE_JOINT_MULTI` binary-arm fingerprints continue to pass bit-for-bit — verification gate per design.md §`Binary-arm fingerprint preservation`.
- New: pure-math tests for the multivariate Normal-Normal conjugate update (Layer 1).
- New: invariant tests at K ≥ 3 — RPV decomposition identity per draw per arm, probability bounds per arm, K − 1 contrast structure (sum of contrast columns equals control-vs-each-treatment).

**Dependencies.**

- `bartz-interface-migration` — NOT a functional prerequisite. (An earlier draft of this section claimed multi-arm "cannot consume the mixed code path" without that migration. That is false: pytyche's joint hurdle kernel calls no bartz step primitive, so there is no bartz mixed/multivariate State to consume. Multi-arm generalizes pytyche's own kernels with `jnp.linalg`.) The two changes overlap on the BCF modules, so landing the import-fix first is a courtesy for a clean tree, not a dependency. The harder ordering constraint is with `pytyche-l2-power-user-api`, which renames `fit_joint_hurdle_bcf → fit_hurdle_bcf(pooling="joint")` over this estimator.
- `vendor/bartz` submodule: stays at the current pin (`feat/hurdle-bcf-nonlocal-mh-moves`). No submodule bump needed. If we choose to re-export `_sample_wishart_bartlett` for the Stage-2 precision draw, that is a one-line vendor patch in this change; otherwise the sampler is reimplemented in jnp and no vendor change is needed.
- `pyproject.toml`: no version-bound changes.

**Performance.**

- K ≥ 3 fits run a wider per-leaf math (K − 1 dimensional matrix algebra at Stages 1b + 2) but on the same GPU primitives bartz already vectorizes. Expected wall-clock at K = 3 on the canonical dev GPU: roughly 1.5× the K = 2 wall-clock per chain; characterized empirically in the verification gate (task list §`Performance characterization`).
- K = 2 path runs through the legacy code with zero performance change (verified by re-running the existing benchmark and matching the prior number within sampling tolerance).

**Out of scope.**

- The L1 sequential experiment API (`pt.sequential_experiment`, `Cell`, `Policy`, etc.) — `sequential-experiment-api` consumes the K-arm estimator this change ships but is a separate change.
- Thompson allocation, ε-clip, the recommendation engine — also in `sequential-experiment-api`.
- Continuous treatment dose-response — out-of-scope by §9.5 of `docs/scratch/api-design-notes-2026-06-03.md`; v0.3+ candidate.
- A variance-forest extension of the heteroscedasticity mechanism (`docs/scratch/api-design-notes-2026-06-03.md` §9.12) — v0.3+ candidate, replaces the existing single-forest NG shortcut; this change keeps NG as-is at binary-arm and ships K ≥ 3 with homoscedastic noise (NN, i.e. `per_leaf_gamma=False`, the new default per the gpu-hurdle-parallel-lml trajectory).
- bartz upstream contributions — the multivariate generalization is pytyche-side jnp work, so no bartz change is required. The single exception, if chosen, is a one-line re-export of the Wishart-Bartlett precision sampler (Option B in task 3.1); the default is to reimplement it in jnp and leave bartz untouched.
- Option 2 (shared-μ, independent-τ) as a scope hedge — explicitly NOT implemented; the v0.2 commitment is Option 3 per the sequential-experiment-api proposal's dependency note.
