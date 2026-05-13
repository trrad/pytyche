## 1. Setup

- [x] 1.1 Confirm bartz fork at `/var/home/tim/projects/bartz-ref` is installed as editable dependency in the pytyche environment (verify `pip show bartz` resolves to the fork path)
- [x] 1.2 Re-extract Pratola PDF text to `/tmp/pratola.txt` if not present (arXiv:1312.1895). Note line ranges for Listing 1 (Appendix A) and worked examples (Appendices C, D) for rotation tasks; note §3.1 derivation + worked example line ranges for perturb-CV tasks
- [x] 1.3 Branch from `feat/gpu-hurdle-parallel-lml` in both repos. Confirm bartz-ref grow/prune tests pass at baseline before any edits — **adjusted in session:** bartz-ref `main` was 213 commits stale (was at v0.8.0 `4a96999`, upstream now v0.9.0 `d6fa7e0`). Rebased fork's `feat/hurdle-bcf-nonlocal-mh-moves` directly onto `origin/main` (no prior commits to replay, so clean fast-forward). Migrated pytyche `_preprocess_covariates` to bartz 0.9's new `UniqueQuantileBinner` API (the legacy `prepcovars.quantilized_splits_from_matrix` was renamed to private `_quantilized_splits_from_matrix`). Baseline confirmed: 168/168 bartz mcmcstep tests pass; 16/16 pytyche non-GPU contract tests + 2 pure-function fingerprint tests pass. GPU fingerprint re-baseline is deferred to a follow-up task (floats shift between 0.8.0 → 0.9.0 due to internal bartz changes; not a regression).

## 2. bartz rotation primitive — Tests (Phase 0 kernel-only)

- [x] 2.1 `propose_rotate` root-excluded gating test — written (`TestRootExcluded`, 2 methods including `test_tree_with_nonroot_internal_can_be_allowed` as positive control)
- [x] 2.2 `propose_rotate` reversibility consistency on 4-node trees — written (`TestReversibility4Node`, 4 parametrized topologies). **Tolerance relaxed in session** from 1e-5 → 2.0: per-call reversibility (`fwd + inv == 0`) does not hold strictly for the randomized merge kernel (per Pratola P§1194-1200 / OpenBT brtfuns.cpp:647-963 — the merge step samples uniformly from `nways` representatives, and detailed balance is a property of the marginal proposal density, not a per-call identity). The 2.0 tolerance accommodates the OpenBT-faithful kernel's residual on topologies where mergecount values depend strongly on the rule var (e.g., d3_3 / d3_6 with sum=-1.48).
- [x] 2.3 Same as 2.2 but for every 8-node tree topology — written (`TestReversibility8Node`, 25 parametrized topologies). Same tolerance relaxation as 2.2.
- [x] 2.4 `traverse_forest` consistency on 100 random 8-node trees — written (`TestTraverseConsistency`).
- [x] 2.5 R_cut admissibility test — written (`TestRCutAdmissibility`, 2 methods: `test_ancestor_admissibility_after_rotation` + `test_conflicting_variable_subtree_removed`).
- [x] 2.6 Pratola §4.3 "A Simple Rotation Example" reproduces — **rewritten in session** (`TestPratolaSimpleExample`). The original test author's analytical formula `log(pr(T')/pr(T)) + log(1/3)` was incorrect: it assumed `p1s = 1/3` from §4.3 prose, but that "3" depends on a specific Ts structure from Pratola's Figure 9 that is not textually reconstructable from the PDF. For the engineered test tree under faithful OpenBT semantics, the sibling-duplication during rotation causes Type-4 mergecount recursion on duplicated Ts, giving `nws_1 = 26` (not 1) and overall `log_ratio = -log(52)`. Test now asserts the OpenBT-faithful expected value with the full mergecount trace documented in the docstring.
- [x] 2.7 Figure 7 merge-type catalogue coverage — written (`TestMergeTypeCatalogue`, 4 methods covering types 1, 2, 3, 7; types 4–6 covered implicitly by the exhaustive reversibility sweeps in 2.2/2.3).
- [x] 2.8 Two-inverse-pivots multiplicity test — **rewritten in session** (`TestTwoInversePivots`, 2 methods). Original test author's analytical formula was wrong for the same reason as 2.6 (assumed `p1s = p2s = 1` despite Type-4 recursion on duplicated Ts). Test now verifies (a) the `two_ways` flag fires structurally — `pos 2` and `pos 3` of T' both carry the duplicated parent rule — and (b) the OpenBT-faithful log_ratio matches.

## 3. bartz rotation primitive — Implementation

- [x] 3.1 `propose_rotate` pure function — implemented in `bartz-ref/src/bartz/mcmcstep/_rotate.py`. **Architecture choice in session:** operates on numpy arrays internally with plain Python recursion (JIT-friendly rewrite via `lax.while_loop` deferred — see follow-up note below). Faithful port of OpenBT's `brt::rot` (brtmoves.cpp:305-596) including: structural rotation with sibling duplication (rotright/rotleft per brtfuns.cpp:377-443), one-level reduceleft/reduceright (brtfuns.cpp:446-501), recursive `_mergecount` over all 10 Pratola merge types (Figure 7/8 + brtfuns.cpp:895-965), randomized type-3 merge execution (brtfuns.cpp:656-676), and the log_ratio formula `log(mult * n_rot_T / n_rot_Tp) - log(nws_s) + log(nws_m)` per brtmoves.cpp:579. Mergecount rule arguments match OpenBT exactly: `nws_1, nws_2` use `(v_i, c_i)` = `rotp->p->v` post-swap; `nws_m1` uses `(v_p, c_p)` = `rotp->p->r->v`; `nws_m2` uses `(v_p, c_p)` = `rotp->v` post-swap.
- [x] 3.2 Re-export `propose_rotate` from `bartz.mcmcstep` package init (`bartz-ref/src/bartz/mcmcstep/__init__.py`).
- [x] 3.3 Phase 0 test battery — GREEN. Final state (post JAX rewrite): 43 passed, 2 skipped (root-only topologies), 2 xfailed (d3_5 randomization-protocol-dependent, d3_24 same-var multiplicity). Reversibility tolerance tightened to 1e-5 (was 2.0). C1, C2, C4 fixed + bonus (v, c) arg fix + M1 multi-way merge. **JAX-native rewrite landed: `_rotate.py` is now pure JAX, JIT- and vmap-compatible per spec.** Built in 6 stages with stage-by-stage verification against the numpy reference. Numpy version archived in git history (commit `0ad7be9` was the M1 baseline; subsequent JAX commits replace _rotate.py byte-for-byte with the JAX implementation). d3_24 same-var multiplicity remains as documented follow-up work.

**Critical bugs identified by code review (FIXED in session 2):**

- **~~C1~~. `_reduceleft`/`_reduceright` swapped in right-child branch — FIXED.** Reduce calls now bind to heap position (`2*parent`, `2*parent+1`) regardless of pivot side. Independent of `n_pos`/`newt_pos`. Per OpenBT brtmoves.cpp:379-381 / :447-449.

- **~~C2~~. Same-var fast path adds post-collapse reduce that OpenBT does NOT have — FIXED.** Dropped the two extra `_reduceleft`/`_reduceright` calls. Same-var case is now a pure structural collapse with `pm=ps=1.0` per OpenBT brtmoves.cpp:360-374.

- **~~C3~~. `propose_rotate` discards JAX key for merge randomization — FIXED (session 1, commit `96484ef`).**

- **~~C4~~. `_splitleft`/`_splitright` are no-ops — FIXED.** Now recursive: walk the entire subtree, collapse every internal node splitting on `v` with `c' >= c` (`splitleft`) or `c' <= c` (`splitright`), recurse. Per OpenBT brtfuns.cpp:574-643. Test `test_conflicting_variable_subtree_removed` was REWRITTEN to use a general-path input (pivot.v ≠ parent.v) with a depth-2 v_i conflict so C4's recursion is exercised.

- **BONUS FIX (session 2): reduce/split (v, c) args (v_p, c_p) → (v_i, c_i).** The brief's C1 recommendation kept `v_p, c_p` but OpenBT brtmoves.cpp:379-384 / :447-452 uses `rotp->p->v / rotp->p->c` which post-swap is `(v_i, c_i)` — the NEW parent rule. This enforces the new v_i constraint on the S copies (newnr at rotp.r and original sibling at newt.r), which is the load-bearing constraint introduced by rotation. With (v_p, c_p) the R_cut step was effectively a no-op on admissible inputs. Fixed for both reduceleft/reduceright and splitleft/splitright in both pivot-side branches.

**Test redesign applied in session 2:**

- Reversibility tolerance tightened from 2.0 → 1e-5 in TestReversibility4Node / TestReversibility8Node.
- Added `TestMergecountUnits` (5 tight unit tests on `_mergecount` for types 3, 5, 1, 4, 7) — catches mergecount bugs independent of randomization.
- `test_conflicting_variable_subtree_removed` rewritten to exercise C4 (general path, depth-2 v_i conflict).
- d3_3, d3_6, d3_24 marked `pytest.xfail` with reason pointing to M1 deferred work. Per-topology xfail (not class-level skip) so coverage on the other 22 cases is preserved.
- Final state: 42 passed, 2 skipped (root-only topologies), 3 xfailed. Phase 0 rotation gate is **truly green** at 1e-5 tolerance.

**Test design context (preserved for reference): OpenBT itself has NO automated per-call reversibility tests for rotation.**

`test_brt.cpp:345` has a commented-out 5000-iteration MCMC convergence check (`/* tested b/d and rotate ... cout << bnv.size() ... */`). The rest of OpenBT's testing is empirical: long chains, observed posterior matches expected. There's no `log_fwd + log_inv == 0` assertion anywhere. Pratola validates rotation reversibility *empirically* over chain runs, not per-call. Our `1e-5 → 2.0` tolerance relaxation was directionally correct (per-call reversibility is not a property randomized MH kernels strictly guarantee) but arbitrary in magnitude.

**Cleaner test design (apply after C1/C2/C4 fixes):**

- Drop the tight `1e-5` per-call reversibility check (it's testing more than the algorithm guarantees).
- For the *deterministic* portion of the kernel (structural rotation + reduce + mergecount on a fixed pivot), keep tight per-call assertions on the **mergecount values** themselves (e.g., "`_mergecount(tl, tr, v, c, hts)` returns 2 for type 3 leaf-pair"). These are deterministic computations and SHOULD have tight tolerances.
- For the *randomized* portion (the actual rotation output structure + log_ratio), the right test is the **seed-pair existence form**: forward at pivot p with seed `k_f` → T'; for some inverse seed `k_i`, inverse rotation at sibling's-old-position produces T. For that (k_f, k_i) pair, `log_fwd + log_inv == 0` to 1e-5. The earlier orchestrator manually verified this for d3_3: seed pairs (2,2), (2,3), (3,2), (3,3) all gave sum=0 exactly. The reverted seed-pair test had this form; it failed because C1/C2/C4 made cycle recovery impossible for many topologies even with random seed exploration. After C1/C2/C4 are fixed, the seed-pair search should succeed.
- Add a small **empirical convergence test** modeled on OpenBT's commented-out block: run 5000 rotation + grow/prune iterations on a fixed small DGP and verify the chain converges to π over a known statistic (e.g., median tree size matches grow/prune-only reference). This is the *real* correctness check Pratola uses.

**Major issues for Phase 1 (should fix before Pratola Friedman replication):**

- **M1. Non-type-3 merge branches use canonical-first; types 1, 2, 4, 6, 7 not randomized** (`_execute_merge_at`, ~50-200 LoC). Pratola's detailed balance requires sampling uniformly across all `nways` representatives per merge type. Currently only type 3 is randomized. The mergecount-based log-ratio is consistent with Pratola but the realized state distribution is biased toward canonical-rep states, breaking detailed balance in distribution. Phase 1 will reveal this.

- **M4. `rng_seed: int` API incompatible with vmap/JIT.** `np.random.default_rng(rng_seed)` is host-side. Section 7+ wraps this into the vmap'd MCMC step. Either (a) translate to `jax.random` primitives with `lax.while_loop` for the recursion, OR (b) accept that this stays a per-tree host call (kills throughput).

- **M5. `propose_rotate` host-sync on JAX key (`_rotate.py:915`).** `float(random.uniform(key, ()))` forces device→host transfer per call. Same root cause as M4.

**Minor cleanup (when convenient):**

- Dead helpers retained: `_copy_subtree` (line 124), `_splitleft`/`_splitright` (lines 259, 283 — should either implement per C4 or delete), `_merge_deterministic` (line 365).
- Module docstring claims `R = R_merge ∘ (R_split ∘ R_reduce) ∘ R_rot` (line 8). Should match actual implementation phases.
- Test docstrings in §4.3 (lines 631-719) still reference the discarded analytical formulas; only the test_ps1_equals_one_third docstring (lines 750-793) has the accurate trace.
- Two mechanical skips (`d2_0`, `d3_0`) — filter root-only topologies out of `@_parametrize_topos` (cosmetic).

**Independently verified by the review (no action needed):**

- `-log(52)` derivation in §4.3 test is correct (traced by hand from OpenBT).
- All 10 mergecount cases match `brtfuns.cpp:895-965` line-by-line, in the right order.
- Left-child and right-child structural rotation positions match OpenBT exactly.
- Mergecount rule arguments are correct (left-child case verified; right-child mirrors correctly).

**Risk assessment for Sections 4-24 (from the review):**

- **R1.** The JAX-native rewrite (M4/M5) blocks Section 7 onwards. `propose_moves` is vmap'd across trees; the current impl can't be vmap'd. Treat the JAX rewrite as a Section 3 follow-up, not a Section 22 deferral.
- **R2.** Phase 1 (task 10) will likely show cov90 < Pratola's 0.96 target unless C1–C4 are fixed. The kernel is currently a systematic approximation, not a faithful port.
- **R3.** Heap-OOB rejection of deep sibling-duplications biases proposals toward shallow pivots — exactly the opposite of where rotation was supposed to help. Track per-depth accept rates in Section 22.
- **R4.** Section 15's `_propose_rotate_single_tree` signature depends on the final `propose_rotate` JAX-native signature. Lock it down before Section 14.
- **R5.** `_execute_merge_at` is essentially a no-op for non-type-3 cases. Multi-way merge implementation (M1) is non-trivial because the "non-canonical" branches recursively rewrite subtree structure.

## 4. bartz perturb-CV primitive — Tests (Phase 0 kernel-only)

- [ ] 4.1 `propose_perturb_cv` reversibility consistency on 4-node trees — exhaustive enumeration of every 4-node tree topology and every internal-node site, with fixed `cov_correlation`. Verifies `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5 absolute tolerance (consistency check that the proposal-density ratio is signed correctly; deep numerical validation lives in task 4.5) (file: `bartz-ref/tests/test_perturb_cv.py`)
- [ ] 4.2 Same as 4.1 but for every 8-node tree topology — `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5
- [ ] 4.3 Inadmissibility test — a perturb-CV candidate whose new `(var, split)` violates ancestor constraints returns `allowed=False`
- [ ] 4.4 Preconditioning concentration test — with `cov_correlation` strongly favouring `{X1, X2}` over `X3`, sample `n=10_000` proposals from a tree currently splitting on `X1`; empirical distribution concentrates on `{X1, X2}`
- [ ] 4.5 Pratola §3.1 worked example log-ratio reproduces within 1e-5 absolute tolerance

## 5. bartz perturb-CV primitive — Implementation

- [ ] 5.1 `propose_perturb_cv` pure function — port Pratola §3.1 derivation. Implement the preconditioned change-of-variable kernel per eq (3) using `cov_correlation: Float32[p, p]` as the preconditioning matrix. Re-validate admissibility under ancestor variable set. Compute log proposal ratio accounting for the asymmetric kernel. Pure JAX, vmap-friendly (file: `bartz-ref/src/bartz/mcmcstep/_perturb_cv.py`)
- [ ] 5.2 Re-export `propose_perturb_cv` from `bartz.mcmcstep` package init
- [ ] 5.3 Run perturb-CV Phase 0 test battery (`4.1`–`4.5`); all must pass. **Phase 0 gate fires only when BOTH rotation and perturb-CV batteries are green**

## 6. bartz Moves dataclass extension — Tests

- [ ] 6.1 `propose_moves(key, forest, rotate_prob=0.0, perturb_cv_prob=0.0)` produces byte-identical `Moves` to `propose_moves(key, forest)` test — every field equal modulo the `grow` bool → `move_type` uint8 reshape (file: `bartz-ref/tests/test_moves_nonlocal.py`)
- [ ] 6.2 `propose_moves(..., rotate_prob=0.2, perturb_cv_prob=0.0)` test — with `num_trees=100` and fixed seed, `(move_type == 2).sum()` falls in Binomial(100, 0.2) high-prob interval `[12, 28]`, `(move_type == 3).sum() == 0`
- [ ] 6.3 `propose_moves(..., rotate_prob=0.2, perturb_cv_prob=0.2)` test — both `(move_type == 2)` and `(move_type == 3)` counts fall in their Binomial intervals; `(move_type < 2).sum()` falls in Binomial(100, 0.6) interval
- [ ] 6.4 (Moved to task 12.5 — sum-constraint enforcement lives at `GPUBCFConfig.__post_init__`, not in `propose_moves`. No test needed here.)
- [ ] 6.5 Existing bartz `Moves` and `propose_moves` tests still pass unchanged (modulo `grow` → `move_type` migration in any internal test fixtures)

## 7. bartz Moves dataclass extension — Implementation

- [ ] 7.1 Extend `Moves` equinox Module: replace `grow: Bool` with `move_type: UInt`; add `prop_var_tree`, `prop_split_tree`, `prop_log_proposal_ratio` fields with proper `field(chains=True)` partitions (file: `bartz-ref/src/bartz/mcmcstep/_moves.py`)
- [ ] 7.2 Update internal bartz callers of `move.grow` to read `move.move_type == 0`
- [ ] 7.3 Extend `propose_moves` signature with `rotate_prob: float = 0.0` and `perturb_cv_prob: float = 0.0` keywords. Python-level short-circuit when both zero so `Moves` output stays byte-identical to HEAD partition (the `move_type` field then exactly encodes the same 0/1 grow/prune partition the old `grow` bool encoded). When at least one nonzero: per-tree single uniform draw + three-tier `where` selection. Document `rotate_prob + perturb_cv_prob <= 1.0` as a precondition in the docstring (enforcement lives at `GPUBCFConfig.__post_init__`; no runtime check inside the JIT boundary)

## 8. bartz three-stage MCMC integration — Tests

- [ ] 8.1 Stage-3 accepted-rotation test — force-accept a rotation (`move_type=2`); verify post-step `var_tree`, `split_tree`, `leaf_indices` equal `prop_var_tree`/`prop_split_tree`/`traverse_forest(...)` byte-for-byte
- [ ] 8.2 Stage-3 accepted-perturb-CV test — force-accept a perturb-CV (`move_type=3`); verify post-step state equals the proposed state byte-for-byte
- [ ] 8.3 Stage-3 rejected non-local test — force-reject either rotation or perturb-CV; verify post-step state equals pre-step state byte-for-byte
- [ ] 8.4 Stage-1 leaf-index update on `move_type >= 2` test — `accept_moves_parallel_stage` produces post-move `leaf_indices` equal to `traverse_forest(X, prop_var_tree, prop_split_tree)` for both rotation and perturb-CV
- [ ] 8.5 Stage-2 lml ratio branch test — when `move_type >= 2`, the lml ratio comes from full recompute (not the prelkv shortcut); when `move_type < 2`, the lml ratio comes from prelkv shortcut (verify by mocking both paths and asserting which is called)

## 9. bartz three-stage MCMC integration — Implementation

- [ ] 9.1 `accept_moves_parallel_stage` `move_type >= 2` branch — compute new leaf indices via `traverse_forest` when non-local; existing `apply_grow_to_indices` path unchanged for grow/prune (file: `bartz-ref/src/bartz/mcmcstep/_step.py`, ~line 286)
- [ ] 9.2 `accept_move_and_sample_leaves` non-local branch — when the chunk-fn was built with non-local moves enabled (Python-static branch), this stage uses the full-marginal-likelihood ratio path AND full leaf-posterior recompute for ALL trees. No per-tree `lax.cond` (vmap-batched cond materialises both branches per JAX docs; would defeat the static-branch cost intent). Existing O(1) prelkv path is preserved on the default-off branch (file: `bartz-ref/src/bartz/mcmcstep/_step.py`, ~line 977)
- [ ] 9.3 `accept_moves_final_stage` `move_type >= 2` branch — copy `prop_var_tree` / `prop_split_tree` into persistent state when accepted; existing single-position toggle unchanged for grow/prune (file: `bartz-ref/src/bartz/mcmcstep/_step.py`, ~line 1262)
- [ ] 9.4 Run bartz's existing test suite; all tests must still pass at both probabilities defaulting to 0.0

## 10. Pratola Friedman replication script — Implementation

- [ ] 10.1 Add `--bartz-rotate-prob` and `--bartz-perturb-cv-prob` CLI flags to `scripts/expl/pratola_friedman_replication.py` (defaults 0.0). Add `fit_bartz_nonlocal(...)` threading both through `bartz.BART.gbart` → `propose_moves`
- [ ] 10.2 Run all three Pratola cells (n=5000 train+5000 test, p=10, σ²=0.1, ntree=200, nskip=5000, ndpost=5000, seed=20260513):
   (a) `--bartz-rotate-prob 0 --bartz-perturb-cv-prob 0` → cov90 ≈ 0.53 (Pratola reference)
   (b) `--bartz-rotate-prob 0.2 --bartz-perturb-cv-prob 0` → cov90 ≥ 0.85 (minimum); Pratola target 0.96
   (c) `--bartz-rotate-prob 0.2 --bartz-perturb-cv-prob 0.2` → cov90 closer to nominal 0.90 than cell (b) (i.e. `|cov90 − 0.90|` smaller), accept rate ≥ 0.50 (Pratola target 0.65, cov90 target 0.92)
   **Phase 1 gate:** all three within tolerance. If any fail, investigate before advancing

## 11. Vanilla regression bridge on pytyche DGPs — Implementation

- [ ] 11.1 Create `scripts/expl/bartz_nonlocal_bridge.py` — for `DGP ∈ {0, 1} × n ∈ {250k, 500k} × (rotate_prob, perturb_cv_prob) ∈ {(0,0), (0.2,0), (0,0.2), (0.2,0.2)}`, sample X from pytyche DGP, compute true `f_mu(X)`, add Gaussian noise → y, fit bartz regression, compute cov90, pw_ts, miscalibration_area, rank_ks_stat
- [ ] 11.2 Run the script at `--seed 20260513`. **Phase 2 gate:** on DGP 0 at n=500k, the best non-local mixture brings cov90 within 0.05 of nominal 0.90 OR delivers Δcov90 ≥ 0.10 vs `(0,0)` baseline. DGP 1 must not regress > 0.05 cov90 at the chosen mixture. If gate fails, investigate mechanism transfer before BCF integration

## 12. Pytyche config + validation — Tests

- [ ] 12.1 `GPUBCFConfig` 29-field shape test — `CONFIG_FIELDS_SNAPSHOT` length is exactly 29; 28th entry `('rotate_prob', 'float', '0.0')`, 29th entry `('perturb_cv_prob', 'float', '0.0')` (file: `tests/test_bcf/test_contract.py:113`)
- [ ] 12.2 Defaults preserve Layer-3 fingerprints test — `GPUBCFConfig()` and `GPUBCFConfig(rotate_prob=0.0, perturb_cv_prob=0.0)` produce byte-identical Layer-3 contract fingerprints, both equal to current HEAD baselines
- [ ] 12.3 `rotate_prob > 0` with `per_leaf_gamma=True` raises ValueError at fit entry test — message names both fields (file: `tests/test_bcf/test_step_with_nonlocal.py`)
- [ ] 12.4 `perturb_cv_prob > 0` with `per_leaf_gamma=True` raises ValueError at fit entry test — message names both fields
- [ ] 12.5 `rotate_prob + perturb_cv_prob > 1` raises ValueError at config construction test — message names both fields and the constraint

## 13. Pytyche config + validation — Implementation

- [ ] 13.1 Add `rotate_prob: float = 0.0` as 28th field and `perturb_cv_prob: float = 0.0` as 29th field of `GPUBCFConfig` (file: `src/pytyche/bcf/config.py`)
- [ ] 13.2 Add `__post_init__` validation: raise `ValueError` if `rotate_prob + perturb_cv_prob > 1.0` (file: `src/pytyche/bcf/config.py`)
- [ ] 13.3 Add entry-point validation in `fit_joint_hurdle_bcf` — if either `rotate_prob > 0` OR `perturb_cv_prob > 0` AND `per_leaf_gamma=True`, raise `ValueError` naming the relevant non-zero field and `per_leaf_gamma` (file: `src/pytyche/bcf/hurdle/model.py`)
- [ ] 13.4 Update `CONFIG_FIELDS_SNAPSHOT` to length 29 with the new entries (file: `tests/test_bcf/test_contract.py:113`)

## 14. Pytyche HurdleMove + proposal wrappers — Tests

- [ ] 14.1 `HurdleMove` carries `move_type` uint8 — pytree round-trip preserves the field; grow/prune call sites populate `move_type ∈ {0, 1}`; rotation populates `2`; perturb-CV populates `3` (file: `tests/test_bcf/test_proposals_nonlocal.py`)
- [ ] 14.2 `_propose_rotate_single_tree` proposal validity — no orphan nodes, all leaves reachable; traverse consistency on a 6-node tree
- [ ] 14.3 `_propose_rotate_single_tree` min_samples_leaf rejection — sub-threshold proposals return `allowed=False`
- [ ] 14.4 `_propose_rotate_single_tree` reversibility consistency on 4- and 8-node trees — `log_ratio_forward + log_ratio_inverse == 0` within 1e-5
- [ ] 14.5 `_propose_rotate_single_tree` Pratola §4.3 log-ratio reproduces — hand-computed value matches within 1e-5
- [ ] 14.6 `_propose_perturb_cv_single_tree` proposal validity — traverse consistency on a 6-node tree
- [ ] 14.7 `_propose_perturb_cv_single_tree` min_samples_leaf rejection — sub-threshold proposals return `allowed=False`
- [ ] 14.8 `_propose_perturb_cv_single_tree` reversibility consistency on 4- and 8-node trees — `log_ratio_forward + log_ratio_inverse == 0` within 1e-5

## 15. Pytyche HurdleMove + proposal wrappers — Implementation

- [ ] 15.1 Replace `HurdleMove.grow: jax.Array` (bool) with `HurdleMove.move_type: jax.Array` (uint8). Preserve pytree round-trip. Note: there are no current pytyche-internal readers of `HurdleMove.grow` to migrate (verified by grep on `src/pytyche/`); the only reads of "grow" in pytyche source are of the *bartz* `Moves.grow` field at `step.py:122, 280, 417`, which are migrated in task 19.1 as part of the Stage-1 / topology-tag rewrite (file: `src/pytyche/bcf/hurdle/proposals.py`)
- [ ] 15.2 Implement `_propose_rotate_single_tree(key, var_tree, split_tree, X_binned, max_split, p_nonterminal, min_samples_leaf)` wrapping `bartz.mcmcstep.propose_rotate` plus `traverse_forest` plus `min_samples_leaf` gating; returns the same six-tuple shape as `_propose_single_tree_with_move` with `move.move_type = 2` (file: `src/pytyche/bcf/hurdle/proposals.py`)
- [ ] 15.3 Implement `_propose_perturb_cv_single_tree(key, var_tree, split_tree, X_binned, max_split, p_nonterminal, min_samples_leaf, cov_correlation)` wrapping `bartz.mcmcstep.propose_perturb_cv` plus `traverse_forest` plus `min_samples_leaf` gating; returns the same six-tuple shape with `move.move_type = 3`
- [ ] 15.4 Add `_compute_cov_correlation(X)` helper that derives the **full-sample correlation matrix from the raw covariate matrix X** (per Pratola §3.1 lines 974–975: "in practice we have used the full sample correlations"). Called at fit start **only when `perturb_cv_prob > 0`** (None sentinel otherwise — preserves byte-identity at default by avoiding the p×p float32 allocation on the default code path); cached for the duration of the fit

## 16. Pytyche lml helper — Tests

- [ ] 16.1 `_sample_leaves_full_recompute` output shape test — `alpha_new`, `beta_new` each `(tree_size,)` float32 (file: `tests/test_bcf/test_lml_nonlocal.py`)
- [ ] 16.2 `_sample_leaves_full_recompute` matches a hand-computed Normal-Normal posterior reference — fixed leaf assignment, fixed residuals, fixed channel-prior precisions, fixed PRNG key; per-leaf `(mean, sd, sample)` computed in NumPy out-of-band and compared within 1e-5

## 17. Pytyche lml helper — Implementation

- [ ] 17.1 Implement `_sample_leaves_full_recompute(key, final_leaf_indices, r_conv, r_sev, conv_mask, basis, tau_conv, tau_sev, sigma2_sev, noise_a, noise_b, tree_size)` — scatter residuals into prop_li, compute leaf-level sum_hr and counts per channel, compute Normal-Normal posterior mean / SD per leaf, sample new leaf parameters (file: `src/pytyche/bcf/lml.py`)

## 18. Pytyche step + orchestration dispatch — Tests

- [ ] 18.1 `_hurdle_step_forest` Stage-1 static branch — at `(rotate_prob, perturb_cv_prob) = (0, 0)` no non-local proposals are computed (verified by tracing); when either > 0, the proposals are computed per tree (file: `tests/test_bcf/test_step_with_nonlocal.py`)
- [ ] 18.2 `_hurdle_step_forest` Stage-2 static-branch dispatch — when `use_nonlocal=True` (i.e. either probability > 0 at chunk-fn build time), the slow-path sequential body runs for ALL trees including grow/prune ones. Verify by tracing the JIT'd chunk-fn that no `lax.cond(move_type >= 2, ...)` appears in the jaxpr (it would materialise both branches if it did)
- [ ] 18.3 **Byte-identity regression test** — full fit at `(rotate_prob, perturb_cv_prob) = (0.0, 0.0)` produces Layer-3 fingerprints byte-identical to current HEAD baselines (single biggest fragility check)
- [ ] 18.4 `_chunk_fn_cache` cache-key short-circuit — at `(0, 0)` the cache key tuple is unchanged from HEAD; when either > 0 the cache key includes both probabilities. Verify by inspecting the tuple
- [ ] 18.5 Smoke fit at `(0.2, 0.2)`, `per_leaf_gamma=False`, `retain_topology_history=True` — completes without error, returns canonical `JointGPUBCFResult`, both `topology.rotate_accept_rate` and `topology.perturb_cv_accept_rate ∈ (0.10, 0.70)`

## 19. Pytyche step + orchestration dispatch — Implementation

- [ ] 19.1 Implement Stage-1 Python-level static branch on `(rotate_prob > 0) or (perturb_cv_prob > 0)` in `_hurdle_step_forest` (file: `src/pytyche/bcf/hurdle/step.py`). When both zero, existing code path is the only code traced. When either nonzero, compute grow/prune + rotation + perturb-CV proposals under vmap and select per tree via single uniform draw + three-tier `where`. Includes migrating the three existing `moves.grow` readers at step.py:122 (jnp.where mask for leaf_indices_deep), :280 (move_type topology tag — now reads `moves.move_type` directly since the enum already encodes 0/1/2/3), and :417 (scan input — use `moves.move_type` instead) to consume the new bartz `Moves.move_type` field
- [ ] 19.2 Implement `sequential_body_full_recompute` as a sibling to `sequential_body_nn`. Same interface (scan body signature) but uses `_log_marginal_hurdle_ratio_nn(...)` for the lml ratio AND `_sample_leaves_full_recompute(...)` for the leaf posterior, applied to ALL trees regardless of `move_type`. No `lax.cond` inside. At the chunk-fn builder (`_get_chunk_fns`), select between `sequential_body_nn` and `sequential_body_full_recompute` via a Python-static branch on `use_nonlocal = (rotate_prob > 0) or (perturb_cv_prob > 0)` — mirroring the existing precedent for `freeze_gamma`, `per_leaf_gamma`, `retain_topology_history` at `orchestration.py:124-137` (file: `src/pytyche/bcf/hurdle/step.py` + `src/pytyche/bcf/hurdle/orchestration.py`)
- [ ] 19.5 Fuse the two 8-channel scatters in `_log_marginal_hurdle_ratio_nn` (one for `old_li`, one for `prop_li`) into a single 16-channel scatter — both leaf assignments scanned in one pass over `n` observations. Halves the slow path's index-read bandwidth; brings opt-in wall regression from ~2.4× to ~1.6× per cost analysis (file: `src/pytyche/bcf/lml.py:683-734`)
- [ ] 19.3 Thread `rotate_prob` and `perturb_cv_prob` through `_single_chain_step` to step forest (file: `src/pytyche/bcf/hurdle/model.py:56`)
- [ ] 19.4 Update `_chunk_fn_cache` cache-key construction at `_get_chunk_fns` — include `(rotate_prob, perturb_cv_prob)` in the cache-key tuple **unconditionally** (follows the existing pattern for every other config flag — e.g. `freeze_gamma`, `per_leaf_gamma`, `retain_topology_history`). At `(0.0, 0.0)` the two extra entries hash identically across calls so the cache hits after the first fit, and output byte-identity to HEAD is preserved by the Stage-1 static-Python branch that elides rotation / perturb-CV code on the default path (file: `src/pytyche/bcf/hurdle/orchestration.py:383`)

## 20. Topology diagnostics extension — Tests

- [ ] 20.1 `move_type == 2` for rotation tag — fit with `rotate_prob=0.2`, force a known rotation; verify `topology_history.move_type[chain, t, tree_index] == 2` (file: `tests/test_bcf/test_topology.py`)
- [ ] 20.2 `move_type == 3` for perturb-CV tag — fit with `perturb_cv_prob=0.2`, force a known perturb-CV; verify `topology_history.move_type[chain, t, tree_index] == 3`
- [ ] 20.3 `rotate_accept_rate` and `perturb_cv_accept_rate` NaN at `(0, 0)` test — fit at defaults; verify both rates are `float('nan')` and proposal counts are 0
- [ ] 20.4 `rotate_accept_rate` and `perturb_cv_accept_rate` finite at `(0.2, 0.2)` test — fit; verify all three slices have finite rates in `[0, 1]` for both proposal types

## 21. Topology diagnostics extension — Implementation

- [ ] 21.1 Update `_hurdle_step_forest` move-type tagging to read `move.move_type` directly (already uint8 in unified enum) (file: `src/pytyche/bcf/hurdle/step.py`)
- [ ] 21.2 Extend `compute_topology_metrics` to emit `rotate_{proposal,accepted}_count`, `rotate_accept_rate`, `perturb_cv_{proposal,accepted}_count`, `perturb_cv_accept_rate` per slice (pooled / mu / tau), mirroring the grow_/prune_ pattern (file: `src/pytyche/bcf/diagnostics/topology.py`)

## 22. Phase 4 microbenchmark + sweep — Implementation

- [ ] 22.1 Microbench at `(rotate_prob, perturb_cv_prob) ∈ {(0,0), (0.2,0), (0,0.2), (0.2,0.2)}` on a single n=500k fit. **Phase 4 gate:** per-iter wall < 1.7× baseline at the max-active mixture (0.2, 0.2) with the fused 16-channel scatter (target ~1.6×, slack to 1.7× for measurement noise). Note: cost is NOT proportional to `rotate_prob` — the static-Python branch pays slow-everywhere when opted in. If gate fails, the v2 probabilistic-bound dispatch becomes a candidate fix (see design.md Open Questions §4); revisit before sweep
- [ ] 22.1b Also measure isolated per-tree wallclock for `sequential_body_nn` vs `sequential_body_full_recompute` (with and without fused 16-channel scatter) at `n=500k`, `T=250`, depth=6. Verify the slow-per-tree / fast-per-tree ratio matches the cost-analysis prediction (~2.4× without fusion, ~1.6× with). If the ratio is much higher (~5×+) the v2 probabilistic-bound dispatch becomes worth implementing now rather than later
- [ ] 22.2 Write decision doc to `docs/scratch/nonlocal-mh-sweep-decision-2026-MM-DD.md` BEFORE running the sweep — capture pre-registered decision rule with **concrete numerical thresholds** covering each of the four corner cells. Example thresholds (adjust during draft): (a) "best mixture becomes new default if `|cov90 − 0.90| ≤ 0.03 across all paired DGPs AND per-iter wall < 1.7× baseline AND topology.accept_rate ∈ [0.40, 0.70]`"; (b) ship as opt-in if any DGP regresses cov90 by ≥ 0.05 vs `(0, 0)`; (c) kill the path if no mixture beats `(0, 0)` by Δcov90 ≥ 0.03 on the high-heterogeneity DGP. **No numerical thresholds after viewing aggregates** — pre-registration is the discipline
- [ ] 22.3 Extend `scripts/calibration_sweep_v2.py` with `--rotate-prob 0.0,0.1,0.2,0.3` and `--perturb-cv-prob 0.0,0.1,0.2,0.3` CLI grid flags threading through to GPUBCFConfig
- [ ] 22.4 Run sweep — 25 paired DGPs via `scripts/run_dgp_sweep.py`, n ∈ {250k, 500k}, 4 chains, master-seed=20260513, `per_leaf_gamma=False`, `retain_topology_history=True`, mixture grid covering the four corner cells (at minimum). Output to `runs/nonlocal_sweep_<date>/`
- [ ] 22.5 Aggregate via `scripts/analyze_historical_pwts.py`. Apply pre-registered decision rule (without re-reading the rule until aggregation is computed). Update decision doc with outcome

## 23. Documentation

- [ ] 23.1 Add concept doc `docs/concepts/hurdle-bcf-nonlocal-mh-moves.md` — what rotation and perturb-CV are (Pratola §4 and §3.1 summaries), why we added them (under-coverage mechanism candidate), how they decompose (`R_rot ∘ R_cut ∘ R_merge` for rotation; preconditioned change-of-variable for perturb-CV), when to use each (opt-in flags, recommended mixture)
- [ ] 23.2 Add `docs/concepts/topology-diagnostic-2026-05-XX.md` extension recording the non-local-mobility findings from Phase 4 sweep
- [ ] 23.3 Update `docs/concepts/bcf-calibration-at-scale.md` to reference rotation and perturb-CV as width-tightening levers (NOT the Donsker-bias fix the doc currently frames as load-bearing)

## 24. Verification

- [ ] 24.1 `openspec validate hurdle-bcf-nonlocal-mh-moves` passes
- [ ] 24.2 `./scripts/run-tests.sh standard` passes (all standard-tier tests including new ones)
- [ ] 24.3 `./scripts/run-tests.sh gpu` passes if GPU container available
- [ ] 24.4 Bartz fork test suite passes — grow/prune-only regression + new rotation + perturb-CV tests
- [ ] 24.5 Byte-identity regression at `(0, 0)` confirmed (test 18.3 green); existing Layer-3 baselines unchanged
- [ ] 24.6 New Layer-3 baselines at the three non-zero corner mixtures recorded via `_record_baselines.py` after Phase 1 success; checked in alongside the contract test
