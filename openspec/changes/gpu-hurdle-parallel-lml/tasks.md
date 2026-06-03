## 1. Setup

- [ ] 1.1 Confirm `bartz-ref/src/bartz/mcmcstep/_step.py` is on disk (used as the reference implementation throughout). If not present, clone `https://github.com/Gattocrucco/bartz` to `/var/home/tim/projects/bartz-ref`.
- [ ] 1.2 Capture the current `BASELINE_JOINT_*` fingerprints separately as `BASELINE_JOINT_*_NG` constants in `tests/test_bcf/test_contract.py` so the legacy Normal-Gamma path retains explicit pinning. The new defaults will be captured in step 5.

## 2. Config flag — Tests

- [ ] 2.1 `GPUBCFConfig` per_leaf_gamma flag tests — exercises the spec's "per_leaf_gamma default is False" scenario and the updated 26-field inventory snapshot (`tests/test_bcf/test_contract.py`, Layer 0).

## 3. Config flag — Implementation

- [ ] 3.1 Add `per_leaf_gamma: bool = False` field to `GPUBCFConfig` dataclass; thread it through `_single_chain_step`, `_make_chunk_fn` cache key, `_run_chunk` / `_run_sampling_chunk` parameter passing (`src/pytyche/bcf/config.py`, `src/pytyche/bcf/hurdle/model.py`, `src/pytyche/bcf/hurdle/orchestration.py`).
- [ ] 3.2 Update `CONFIG_FIELDS_SNAPSHOT` in the contract test to the new 26-field inventory; default value `False` for the new field.

## 4. Likelihood-ratio primitive — Tests

- [ ] 4.1 `_log_marginal_hurdle_ratio` tests — verify that for a hand-constructed move on a synthetic forest, `_log_marginal_hurdle_ratio(move, sum_resid_left, sum_resid_right, prelkv_conv, prelkv_sev)` equals `_log_marginal_hurdle_tree_ng(proposed) - _log_marginal_hurdle_tree_ng(current)` within `1e-5`. Tolerance pins mathematical equivalence (`tests/test_bcf/test_contract.py`, Layer 1).
- [ ] 4.2 Edge case: move on an empty leaf (count=0). The ratio should be `-jnp.inf` or zero log-likelihood depending on convention; pinned to bartz's behaviour for unreachable branches.

## 5. Likelihood-ratio primitive — Implementation

- [ ] 5.1 Implement `_log_marginal_hurdle_ratio(move, sum_resid_conv, sum_resid_sev, prelkv_conv, prelkv_sev) -> jax.Array` in `src/pytyche/bcf/lml.py` — operates only on `move.{node, left, right}` leaves, returning a scalar log ratio. Closed-form Normal-Normal ratio for the conversion channel; closed-form Normal-Normal (or Normal-Gamma if `per_leaf_gamma=True`) for the severity channel. Reference `bartz-ref/src/bartz/mcmcstep/_step.py:1187-1259`.
- [ ] 5.2 Replace dual `_log_marginal_hurdle_tree_ng` calls in `_hurdle_step_forest` (`src/pytyche/bcf/hurdle/step.py:110-121`) with single `_log_marginal_hurdle_ratio` call. Layer 2 fingerprints stay locked (mathematically equivalent change).

## 6. Parallel pre-compute stage — Tests

- [ ] 6.1 `_precompute_likelihood_terms_hurdle` tests — verify the per-tree pre-computed factors equal what the per-tree sequential path would compute, given a fixed proposal structure and current hyperparameters. Tolerance `1e-5`. Both `per_leaf_gamma=False` and `per_leaf_gamma=True` paths covered (`tests/test_bcf/test_contract.py`, Layer 1).
- [ ] 6.2 `_precompute_leaf_terms_hurdle` tests — verify pre-sampled leaf-posterior noise + posterior-precision factors are correct. Determinism: same `(key, count_trees, prec_trees, priors)` produces the same factors.

## 7. Parallel pre-compute stage — Implementation

- [ ] 7.1 Implement `_precompute_likelihood_terms_hurdle(count_trees, move_counts, tau_conv_prior, tau_sev_prior, a_tau_ng, b_tau_ng, kappa_ng, per_leaf_gamma) -> (PreLkHurdleConv, PreLkHurdleSev)` in `src/pytyche/bcf/lml.py`. Reference `bartz-ref/src/bartz/mcmcstep/_step.py:695-737` (`precompute_likelihood_terms`).
- [ ] 7.2 Implement `_precompute_leaf_terms_hurdle(key, count_trees, prec_trees, tau_conv_prior, tau_sev_prior, per_leaf_gamma) -> (PreLfAlpha, PreLfBeta, PreLfGamma | None)` in `src/pytyche/bcf/lml.py`. Reference `bartz-ref/src/bartz/mcmcstep/_step.py:812-857` (`precompute_leaf_terms`).
- [ ] 7.3 Hoist `compute_count_trees` / `compute_prec_trees` from inside `_hurdle_step_forest` Stage 2 into Stage 1 (parallel vmap) (`src/pytyche/bcf/hurdle/step.py`). With `per_leaf_gamma=False`, `compute_prec_trees` reduces to `compute_count_trees` (unit precision).
- [ ] 7.4 Wire the Stage 1 outputs into the sequential scan body — the per-tree closure now uses pre-computed `prelkv_*` and `prelf_*` instead of computing them inline. With this in place but `per_leaf_gamma=True` default, behaviour is unchanged but per-iter compute drops measurably.

## 8. Parallel severity channel — Tests

- [ ] 8.1 `_hurdle_step_forest` per_leaf_gamma=False parity test — fit at fixed seed with `per_leaf_gamma=False` produces a posterior consistent with the parallel pre-compute factoring. Run a 4-tree forest at n=200 deterministically, compare `mu_b/tau_b/mu_c/tau_c` samples against a reference computed by the dual-lml-ratio path on the same inputs. Tolerance `1e-4` (small numerical variation tolerated; behavioural lock) (`tests/test_bcf/test_contract.py`, Layer 1).
- [ ] 8.2 `_hurdle_step_forest` per_leaf_gamma=True regression test — the fingerprint at `per_leaf_gamma=True` matches the captured `BASELINE_JOINT_*_NG` constants from step 1.2 within `1e-3`.

## 9. Parallel severity channel — Implementation

- [ ] 9.1 In the sequential scan body of `_hurdle_step_forest` (`src/pytyche/bcf/hurdle/step.py`), branch on `per_leaf_gamma`:
  - `False` (new default): severity sufficient stats use unit precision (`_hurdle_sufficient_stats`, not the NG variant); leaf posteriors use `prelf_beta` (no gamma); skip `gamma_trees` update; `tau_hat` carry stays at 1.0 throughout the iteration.
  - `True` (legacy): preserve current behaviour — sequential gamma sampling, NG sufficient stats, multiplicative `tau_hat` update.
- [ ] 9.2 Guard `geometric_recentering` block in `_single_chain_step` (`src/pytyche/bcf/hurdle/model.py:142-150`) behind `if config.per_leaf_gamma:` — the recentering is meaningless when `tau_hat` is fixed at 1.0.

## 10. Profile validation

- [ ] 10.1 Run `bench/runs/run_gpu_profile.py` at production config (n=250k, num_burnin=100, num_mcmc=200, num_chains=1) with `per_leaf_gamma=False`. Hurdle GPU per-iter wallclock ≤ 2× continuous GPU per-iter (target threshold).
- [ ] 10.2 Capture the new profile data and per-iter ratio in `bench/SESSION_NOTES_<implementation_date>.md`. If the threshold is not met, halt and investigate before proceeding.

## 11. Default flip + fingerprint update

- [ ] 11.1 Capture new `BASELINE_JOINT_SINGLE` and `BASELINE_JOINT_MULTI` fingerprints by running the contract test inputs at `per_leaf_gamma=False` (the new default). Document the change in the test file header comment.
- [ ] 11.2 Update Layer 2/3 contract scenarios in `tests/test_bcf/test_contract.py` to verify the new defaults match `BASELINE_JOINT_SINGLE` / `BASELINE_JOINT_MULTI`, and the explicit `per_leaf_gamma=True` scenario matches `BASELINE_JOINT_SINGLE_NG` / `BASELINE_JOINT_MULTI_NG`.

## 12. Bench re-run

- [ ] 12.1 Re-run hurdle GPU rows in `bench/results.csv` at the four production sizes (50k 4ch, 250k 4ch, 500k 4ch, 750k 4ch) at the new default `per_leaf_gamma=False`. Replace the 2026-05-08 hurdle GPU rows; preserve the historical numbers in `bench/SESSION_NOTES_2026-05-08.md` for comparison.
- [ ] 12.2 Re-render `bench/results/chart.png` and update `bench/runs/overnight_summary_<date>.md`.
- [ ] 12.3 Update `bench/README.md` headline numbers and `ROADMAP.md` Empirical Performance Snapshot. Headline target: hurdle 4ch speedup ≥ 12× at n=750k.

## 13. SBC calibration smoke

- [ ] 13.1 Run a 50-seed SBC smoke sweep on `clustered_realistic` at `per_leaf_gamma=False`. Compare 90% nominal coverage against the pre-refactor baseline (March 2026 sweep documented in `docs/concepts/hurdle-bcf-research.md:306-309`).
- [ ] 13.2 If 90% coverage regresses by more than 5 percentage points, document the regression and reconsider whether the default flip is justified. Otherwise: confirm the SBC R(p) calibration handles the residual gap (the published SBC pipeline is the calibration mechanism, not per-leaf gamma).

## 14. Verification

- [ ] 14.1 `./scripts/run-tests.sh fast` and `./scripts/run-tests.sh standard` pass.
- [ ] 14.2 Layer 0/1/2/3 contract suite (`tests/test_bcf/test_contract.py`) passes including both default `per_leaf_gamma=False` and explicit `per_leaf_gamma=True` paths.
- [ ] 14.3 GPU-tier tests pass (`@pytest.mark.gpu`).
- [ ] 14.4 `bench/runs/run_gpu_profile.py` final re-run captured; per-iter ratio ≤ 2× continuous documented in commit message.
- [ ] 14.5 `openspec validate gpu-hurdle-parallel-lml` passes.
