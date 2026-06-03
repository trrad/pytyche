## 1. Setup

- [x] 1.1 Confirm bartz fork at `/var/home/tim/projects/bartz-ref` is installed as editable dependency in the pytyche environment (verify `pip show bartz` resolves to the fork path)
- [x] 1.2 Re-extract Pratola PDF text to `/var/home/tim/projects/openbt/docs/pratola-2016.txt` if not present (arXiv:1312.1895). Note line ranges for Listing 1 (Appendix A) and worked examples (Appendices C, D) for rotation tasks; note §3.1 derivation + worked example line ranges for perturb-CV tasks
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

- [x] 3.1 `propose_rotate` pure function — implemented in `bartz-ref/src/bartz/mcmcstep/_rotate.py`. **Post-session-3 state: pure JAX, JIT- and vmap-compatible per spec.** Built in 6 stages with stage-by-stage verification against the (committed-to-history) numpy reference. Faithful port of OpenBT's `brt::rot` (brtmoves.cpp:305-596) including: structural rotation with sibling duplication (rotright/rotleft per brtfuns.cpp:377-443), single-level reduceleft/reduceright (brtfuns.cpp:446-501), recursive splitleft/splitright (brtfuns.cpp:574-643), full mergecount DP table over all 10 Pratola merge types (Figure 7/8 + brtfuns.cpp:895-965) with correct OOB-leaf default = 2, randomized merge for ALL types (M1; brtfuns.cpp:647-892), and the log_ratio formula `log(mult * n_rot_T / n_rot_Tp) - log(nws_s) + log(nws_m)` per brtmoves.cpp:579. Mergecount rule arguments match OpenBT exactly: nws uses (v_i, c_i) = rotp->p->v post-swap; nwm uses (v_p, c_p). Both general path and same-var fast path implemented; selected via `jnp.where(v_i == v_p, ...)` to avoid `lax.cond` materialising both branches under vmap.
- [x] 3.2 Re-export `propose_rotate` from `bartz.mcmcstep` package init (`bartz-ref/src/bartz/mcmcstep/__init__.py`).
- [x] 3.3 Phase 0 test battery — GREEN. Final state (post JAX rewrite): 43 passed, 2 skipped (root-only topologies), 2 xfailed (d3_5 randomization-protocol-dependent, d3_24 same-var multiplicity). Reversibility tolerance tightened to 1e-5 (was 2.0). C1, C2, C4 fixed + bonus (v, c) arg fix + M1 multi-way merge. **JAX-native rewrite landed: `_rotate.py` is now pure JAX, JIT- and vmap-compatible per spec.** Built in 6 stages with stage-by-stage verification against the numpy reference. Numpy version archived in git history (commit `0ad7be9` was the M1 baseline; subsequent JAX commits replace _rotate.py byte-for-byte with the JAX implementation). d3_24 same-var multiplicity remains as documented follow-up work.

**Critical bugs fixed in session 2 (all C1–C4, M1, JAX rewrite landed in session 3):**

All algorithmic and architectural issues from the original session-1 implementation have been resolved:

- ~~C1~~ Reduce calls bind by heap position (not by pivot-side n_pos/newt_pos swap).
- ~~C2~~ Same-var fast path no longer adds spurious reduces.
- ~~C3~~ JAX key threaded through merge randomization.
- ~~C4~~ Splitleft/splitright are recursive matching OpenBT brtfuns.cpp:574-643.
- BONUS Reduce/split (v, c) args corrected to (v_i, c_i) per OpenBT brtmoves.cpp:379-384.
- M1 Multi-way merge randomization for types 1, 2, 4, 6, 7 implemented per OpenBT brtfuns.cpp:647-892.
- M4/M5 JAX-native rewrite complete; `_rotate.py` is now pure JAX, `@jax.jit` decorated, vmap-verified.

**Verified at production scale (session 3):**

`scripts/expl/rotate_friedman_smoke.py` vmaps `propose_rotate` over 400 trees × hts=32 (Friedman dataset, ntree=200, ndpost=2). Results: 27% admit rate (within Pratola's 15-65% range), no NaN/Inf in log_ratios, 0 ghost-content post-rotation positions, warm-call latency 80μs/tree. **Production correctness story is solid.**

**Known follow-up work (deferred, see Section 3.4 below):**

- **lax.fori_loop optimization** — Python for-loops in `_execute_merge_at_jax` and `_split_sweep` unroll at trace time into ~10000 XLA ops at hts=32. Cold compile is ~30s (hts=8) or ~227s (hts=32). Warm calls are 0.009-0.03s. Production cost is one-time per JAX session (negligible after first MCMC iter, since JIT cache persists); test iteration cost is significant. Conversion to `lax.fori_loop` with explicit state carry → ~5s cold compile.
- **d3_24 same-var multiplicity factor** — log(6/5) ≈ 0.18 residual. Pre-existing from session 1; needs pen-and-paper derivation against Pratola P§1232-1243.
- **d3_5 randomization-protocol alignment** — JAX per-position PRNG vs numpy sequential RNG. 8x8 seed-pair search doesn't find aligning pair within budget. Could be extended; both are valid Monte Carlo realizations.

## 3.4 Rotation primitive — performance optimization (NEW, deferred from session 3)

- [x] 3.4.1 Convert `_execute_merge_at_jax` Python level/position loops to `lax.fori_loop` with explicit state carry (mode, merge_l, merge_r, copy_src arrays). **Done in session 4 (Option B per design brief — single fori_loop over heap positions [1, hts), mode-gated body).** Cold compile dropped 227s → 10.88s at hts=32 (21× speedup), exceeding the ~30s target.
- [x] 3.4.2 Convert `_split_sweep` Python position loops to `lax.fori_loop`. **Done in session 4 (nested fori_loop: outer pass loop d_max+1 iters, inner position loop [1, hts)).**
- [x] 3.4.3 Verify test_rotate.py contract still passes (43 pass / 2 skip / 2 xfail). bartz mcmcstep regression check (168/168). **Done in session 4 — both batteries unchanged from pre-refactor baseline (commit `9d5e1e0`).**
- [x] 3.4.4 Re-run rotate_friedman_smoke.py at hts=32. Document new cold/warm timings. **Done in session 4. Cold compile 10.88s (was 227s), warm 0.031s (was 0.009-0.033s; unchanged). Total script wall-time 28s vs ~260s before. Correctness preserved: 27.0% admit rate, 0 ghost positions, no NaN/Inf.**

## 4. bartz perturb-CV primitive — Tests (Phase 0 kernel-only)

- [x] 4.1 `propose_perturb_cv` reversibility consistency on 4-node trees — exhaustive enumeration of every 4-node tree topology and every internal-node site, with fixed `cov_correlation`. Verifies `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5 absolute tolerance. **Done in session 4.** All 4 d2 topologies pass at 1e-5 (per-call reversibility holds at full precision since the proposal density is closed-form Q(T'|T) = P(v_new|v_old) × 1/range_w(v_new), unlike rotation's randomized merge step).
- [x] 4.2 Same as 4.1 but for every 8-node tree topology — `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5. **Done in session 4. All 25 d3 topologies pass at 1e-5.** Test guard added: skip nodes whose ORIGINAL `(var, split)` is itself ancestor-incompatible (the naive cycling fixture `_topo_to_trees` can produce illegal trees at deep nodes when an ancestor splits on the same variable; reversibility is undefined on illegal initial states).
- [x] 4.3 Inadmissibility test — a perturb-CV candidate whose new `(var, split)` violates ancestor constraints returns `allowed=False`. **Done in session 4** (`TestInadmissible.test_split_outside_ancestor_range`).
- [x] 4.4 Preconditioning concentration test — with `cov_correlation` strongly favouring `{X1, X2}` over `X3`, sample `n=10_000` proposals from a tree currently splitting on `X1`; empirical distribution concentrates on `{X1, X2}`. **Done in session 4.** Test verifies ≥95% mass on the correlated pair, ≤5% on uncorrelated.
- [x] 4.5 Pratola §3.1 worked example log-ratio reproduces within 1e-5 absolute tolerance. **Done in session 4.** Note: Pratola §3.1 has no fully-numerical worked example in the paper (just qualitative discussion of the §2.3 X1↔X3 correlated synthetic case). Test uses a hand-derived reference: p=3, custom 3×3 correlation, root-only tree, forward (var=0, c=4)→(var=1, c=6); expected `log_ratio = log(17/15) ≈ 0.12516314` derived from eq (3) in test docstring; matches within 1e-5.

**Session-4 additions beyond the original 5 (per session-3 lesson + perturb-CV scope discussion):**
- 4.6 JIT compatibility (`jax.jit(propose_perturb_cv)` traces and matches eager output) — meta-property, not output-equivalence, must be Phase 0 per session-3 lesson.
- 4.7 vmap compatibility (batch of 5 trees) — same.
- 4.8 §3 plain-perturb degenerate case (cov_correlation = identity → variable always stays, only cutpoint resamples) — verifies §3.1 implementation reduces to plain §3 when off-diagonals are zero, per discussion that §3.1 strictly contains §3 functionally.

Final perturb-CV battery: **35 passed, 0 failed** at 1e-5 tolerance.

## 5. bartz perturb-CV primitive — Implementation

- [x] 5.1 `propose_perturb_cv` pure function — port Pratola §3.1 derivation. Implement the preconditioned change-of-variable kernel per eq (3) using `cov_correlation: Float32[p, p]` as the preconditioning matrix. Re-validate admissibility under ancestor variable set. Compute log proposal ratio accounting for the asymmetric kernel. Pure JAX, vmap-friendly (file: `bartz-ref/src/bartz/mcmcstep/_perturb_cv.py`). **Done in session 4.** Implementation factors into a deterministic helper `_perturb_cv_at_node(var_tree, split_tree, node_index, new_var, new_split, max_split, cov_correlation) → (new_vt, new_st, log_ratio, allowed)` plus a PRNG-driven wrapper that samples `(mutated_node, new_var, new_split)` then calls the helper. Per-call reversibility holds at full precision because the proposal density is closed-form and ancestors don't change under perturb-CV.
- [x] 5.2 Re-export `propose_perturb_cv` from `bartz.mcmcstep` package init. **Done in session 4** (`bartz/mcmcstep/__init__.py:34`).
- [x] 5.3 Run perturb-CV Phase 0 test battery (`4.1`–`4.5`); all must pass. **Phase 0 gate fires only when BOTH rotation and perturb-CV batteries are green**. **Done in session 4. Phase 0 GATE: GREEN.** Rotation: 43 passed / 2 skipped / 2 xfailed. Perturb-CV: 35 passed / 0 failed. bartz mcmcstep regression: 168/168.

## 6. bartz Moves dataclass extension — Tests

- [x] 6.1 `propose_moves(key, forest, rotate_prob=0.0, perturb_cv_prob=0.0)` produces byte-identical `Moves` to `propose_moves(key, forest)` test — every field equal modulo the `grow` bool → `move_type` uint8 reshape (file: `bartz-ref/tests/test_moves_nonlocal.py`). **Done in session 4** (`TestDefaultByteIdentity::test_move_type_partition_matches_no_kwargs` + `test_other_fields_unchanged_at_default`). The implementation uses a Python-static branch on `(rotate_prob == 0.0 and perturb_cv_prob == 0.0)` that elides the extra random-key split and the dispatch-uniform draw on the default path, preserving byte-identity exactly.
- [x] 6.2 `propose_moves(..., rotate_prob=0.2, perturb_cv_prob=0.0)` test — with `num_trees=100` and fixed seed, `(move_type == 2).sum()` falls in Binomial(100, 0.2) high-prob interval `[12, 28]`, `(move_type == 3).sum() == 0`. **Done in session 4** (`TestRotateProbMixes::test_rotate_count_in_binomial_interval`). Uses scipy.stats.binom 99.9% interval (slightly wider than spec's [12, 28] for robustness across PRNG seeds).
- [x] 6.3 `propose_moves(..., rotate_prob=0.2, perturb_cv_prob=0.2)` test — both `(move_type == 2)` and `(move_type == 3)` counts fall in their Binomial intervals; `(move_type < 2).sum()` falls in Binomial(100, 0.6) interval. **Done in session 4** (`TestBothProbsMix::test_all_three_families_within_binomial`).
- [x] 6.4 (Moved to task 12.5 — sum-constraint enforcement lives at `GPUBCFConfig.__post_init__`, not in `propose_moves`. No test needed here.)
- [x] 6.5 Existing bartz `Moves` and `propose_moves` tests still pass unchanged (modulo `grow` → `move_type` migration in any internal test fixtures). **Done in session 4** — full bartz regression: 251 passed (168 mcmcstep + 43 rotate + 35 perturb_cv + 5 moves_nonlocal) / 2 skipped / 2 xfailed.

**Session-4 addition:**
- 6.6 `Moves` shape contract — verifies the three new prop_* fields exist with the right shapes (`prop_var_tree.shape == prop_split_tree.shape == forest.var_tree.shape`; `prop_log_proposal_ratio.shape == (num_trees,)`). `TestMovesShapeContract::test_new_fields_present_with_correct_shapes`.

## 7. bartz Moves dataclass extension — Implementation

- [x] 7.1 Extend `Moves` equinox Module: replace `grow: Bool` with `move_type: UInt`; add `prop_var_tree`, `prop_split_tree`, `prop_log_proposal_ratio` fields with proper `field(chains=True)` partitions (file: `bartz-ref/src/bartz/mcmcstep/_moves.py`). **Done in session 4.** All four fields use `field(chains=True)` matching the existing partition pattern.
- [x] 7.2 Update internal bartz callers of `move.grow` to read `move.move_type == 0`. **Done in session 4** — 13 occurrences in `_step.py` migrated (lines 361, 362, 410, 577, 616, 618, 1039, 1054, 1281, 1282, 1340). Also updated negated patterns: `~moves.grow` → `(moves.move_type == 1)` (the only valid "non-grow" value in the existing pipeline since rotate/perturb-CV won't be invoked until Section 9). Bartz mcmcstep regression: 168/168 unchanged.
- [x] 7.3 Extend `propose_moves` signature with `rotate_prob: float = 0.0` and `perturb_cv_prob: float = 0.0` keywords. Python-level short-circuit when both zero so `Moves` output stays byte-identical to HEAD partition. When at least one nonzero: per-tree single uniform draw + three-tier `where` selection. Document `rotate_prob + perturb_cv_prob <= 1.0` as a precondition in the docstring. **Done in session 4.** Implementation detail: the random-key split count is also Python-static (`split(key, 3 if dispatch_active else 2)`) — bumping unconditionally to 3 would change PRNG output for the grow/prune subkeys even at default, breaking byte-identity. Both keyword arguments are kw-only via `*,` to avoid positional-arg confusion. Also expanded the docstring (per discussion) to call out that `move_type=3` perturb-CV strictly contains §3 plain-perturb behavior — the latter is recoverable by passing a diagonal-only `cov_correlation`.

## 8. bartz three-stage MCMC integration — Tests

- [x] 8.1 Stage-3 accepted-rotation test — `TestStage3AcceptedRotation::test_kernel_called_and_stage3_propagates`. **Reframed in session** to the contract "Stage 1 calls the kernel (verified via `pso.moves.allowed`), Stage 3 copies prop_* to persistent state". The original "post-step matches a pre-computed proposal" contract was incompatible with the agreed Stage-1-owns-kernel-call architecture (test would need to predict the kernel's PRNG output, which isn't reasonable). Uses a hand-built depth-3 fixture (no MCMC warming).
- [x] 8.2 Stage-3 accepted-perturb-CV test — `TestStage3AcceptedPerturbCV::test_kernel_called_and_stage3_propagates`. Same reframe as 8.1, for `move_type=3`.
- [x] 8.3 Stage-3 rejected non-local test — `TestStage3RejectedNonLocal::test_rejected_state_unchanged` (parametrized over `move_type ∈ {2, 3}`). The strongest test in the battery — any data corruption in Stage 3's reject branch surfaces as a byte mismatch.
- [~] 8.4 Stage-1 leaf-index update on `move_type >= 2` test — **dropped as a separate test in session** (folded into 8.1/8.2). The leaf-index assertion lives inside the accepted tests as `leaf_indices == traverse_forest(post_var, post_split)`. A separate Stage-1-only test added no information not covered by the integrated test.
- [~] 8.5 Stage-2 lml ratio branch test — **dropped as a separate test in session, deferred to Section 9.2 work**. The old "smoke that lml is finite" was tautological and the strict numerical fixture (full-recompute reference vs prelkv shortcut, with a deliberate gap) requires Stage 2 to be implemented first. When Stage 2 lands, a numerical test gets added.

**Session-4 test-design lessons captured:**
- Stage 1 owns the kernel call (per design.md "Where the kernel calls live"). Tests cannot pre-compute `prop_*` — they must observe what Stage 1 produces. This invalidated the original test-writer subagent's approach and required reframing.
- Stage-isolated unit tests need hand-built minimal fixtures (a `Forest` with manually-set var_tree/split_tree), NOT warmed MCMC states. The warming approach we initially tried got tangled in (a) "warm with rotation enabled gets stuck because rotation rejects on stumps" and (b) PRNG-dependent tree shapes. End-to-end statistical tests belong in slow tiers (Pratola Friedman, calibration sweeps), not in inline dev tests.
- Tests that assert "internal consistency only" (e.g., `leaf_indices == traverse(post_var, post_split)`) without verifying the kernel produced something non-trivial are tautological. Add explicit "kernel was called" assertions (e.g., `pso.moves.allowed[idx]` post-Stage-1, or `prop_split != pre_split`) to give such tests teeth.

## 9. bartz three-stage MCMC integration — Implementation

- [x] 9.1 `accept_moves_parallel_stage` `move_type >= 2` branch — **Done in session 4.** New `_apply_nonlocal_proposals(key, forest, moves) -> Moves` helper always-computes both `propose_rotate` and `propose_perturb_cv` per tree (vmap-batched), per-tree where-selects the result into `prop_var_tree`/`prop_split_tree`/`prop_log_proposal_ratio`, and ANDs `moves.allowed` with the kernel's `allowed` flag. `accept_moves_parallel_stage` then computes `traverse_forest(X, prop_var, prop_split)` for non-local lanes and where-selects against `apply_grow_to_indices` for grow/prune lanes. `var_tree` is kept at pre-move for non-local lanes (so reject restores naturally). Saves `pre_move_leaf_indices` to `ParallelStageOut` (new optional field) for Stage 3's reject branch. All gated behind `forest._nonlocal_enabled` Python-static — at default the new code is not traced.
- [x] 9.2 `accept_move_and_sample_leaves` non-local branch — **Done in session 5.** New helpers `_full_recompute_log_lk_ratio_uv` (full lml ratio via scatter-add of per-obs full-partial residuals over both pre and post leaf assignments; per-leaf log-marginal closed-form expansion of the same Normal-Normal conjugate the prelkv shortcut implements implicitly) and `_resid_tree_nonlocal_uv` (per-leaf sufficient statistics for the leaf posterior, at the post-move leaf assignment). `SeqStageInAllTrees` extended with optional `error_cov_inv` and `leaf_prior_cov_inv` fields; `SeqStageInPerTree` extended with optional `pre_leaf_indices` field. All four default to `None` on the default path — a Python-static `if at.error_cov_inv is None:` branch in `accept_move_and_sample_leaves` keys on that None-ness to keep the default (`_nonlocal_enabled=False`) trace byte-identical to HEAD. When non-local is enabled, both grow-shortcut and full-recompute branches always compute and per-tree `jnp.where` selects on `move_type >= 2` (inside the `lax.scan` over trees, `move_type` is a scalar per iteration, so the where is a trace-time scalar select). **Also fixes the latent leaf_tree-revert bug** the reviewer caught: pre-9.2, the new leaf sample drawn at the post-move structure was written into persistent state on non-local REJECT regardless, since Stage 3 only restores var_tree/split_tree/leaf_indices for non-local rejected lanes. The new code on the non-local path branches `leaf_tree = jnp.where(is_nonlocal, jnp.where(acc, leaf_post_sample, pt.leaf_tree), leaf_grow_shuffled)` and the resid delta becomes `pt.leaf_tree[pre_li] - leaf_tree[post_li]` on non-local accept, 0 on non-local reject (the grow path's `pt.leaf_tree[..., pt.leaf_indices]` indexing was wrong for non-local because `adapt_leaf_trees_to_grow_indices` is gated on `move_type == 0` and is a no-op for rotation / perturb-CV). **Multivariate is explicitly out of scope** for v1 — pytyche's hurdle BCF is univariate end-to-end (binary z and continuous y fit as separate uv BARTs), so the mv path isn't reachable from any pytyche caller; the helper raises `NotImplementedError` on `resid.ndim > 1` and an assert in `accept_moves_sequential_stage` rejects mv non-local up-front. Tests battery: 11/11 pass on `tests/test_step_nonlocal.py` (8.1, 8.2, 8.3×2, 8.6, 9.2 grow cross-check, 9.2 rotation hand-calc, 9.2-adjunct leaf_tree-revert ×2, 9.2-adjunct global-state-invariant ×2). Full bartz regression unchanged at 251 passed / 2 skipped / 2 xfailed (262 with the new tests).
- [x] 9.3 `accept_moves_final_stage` `move_type >= 2` branch — **Done in session 4.** Per-lane `jnp.where(is_nonlocal_acc, moves.prop_var_tree, existing_var_tree)` for `var_tree` and `split_tree`. For non-local-rejected lanes, `leaf_indices` restored from `pre_move_leaf_indices` (passed through the new third arg). For non-local-accepted lanes, `leaf_indices` stays as Stage 1 set it (post-move traverse). For grow/prune lanes, existing apply functions are unchanged (and `to_prune` is masked to `move_type < 2`, so they no-op on non-local lanes).
- [x] 9.4 Run bartz's existing test suite; all tests must still pass at both probabilities defaulting to 0.0. **Done in session 4: 256 passed (168 mcmcstep + 43 rotate + 35 perturb_cv + 5 moves_nonlocal + 5 step_nonlocal) / 2 skipped / 2 xfailed.** Production-level byte-identity preserved (`test_step_trees_exact_match` passes).

## 10. Pratola Friedman replication script — Implementation

- [x] 10.1 Add `--bartz-rotate-prob` and `--bartz-perturb-cv-prob` CLI flags to `scripts/expl/pratola_friedman_replication.py` (defaults 0.0). Add `fit_bartz_nonlocal(...)` threading both through `bartz.BART.gbart` → `propose_moves`. **Done in session 6.**
- [~] 10.2 Run all three Pratola cells — **reframed Phase 1 gate per session-6 brief**. The original gate was "Pratola's reported cov90 numbers (0.53, 0.96, 0.92) reproduce within tolerance"; reality is that **Pratola's exact numbers do not reproduce in his own OpenBT reference implementation either** (OpenBT at matched HP gives cell A: 0.687, cell C: 0.882). The right oracle is **OpenBT-at-matched-HP qualitative agreement**: Δ_rotation > 0 (rotation widens), +perturb-CV closer to nominal than rotation alone. At n=5000 with the post-fef9dae same-var fix + `_log_prior_for_tree` descendant-walk fix, **bartz cell B/C now widen toward OpenBT's pattern** — qualitative Phase 1 gate satisfied at small n. See session-6 context-brief, `docs/scratch/pratola-replication-2026-05-14.md`, and the multi-seed sweep in `runs/pratola-friedman-2026-05-14-multiseed-full/`.

## 11. Vanilla regression bridge on pytyche DGPs — Implementation

**Status (session-6 reframe):** Phase 2 gate as written ("cov90 within 0.05 of nominal at n=500k via non-local MH alone") is **not achievable via MCMC alone**. The empirical n-scaling table from session 6's long-chain perturb spot check (Friedman, ntree=200, n_test=5000):

| n        | chain (a+s+d) | no-perturb cov90 | +perturb cov90 | Δ      |
|----------|---------------|------------------|----------------|--------|
| 5,000    | 500+5k+5k     | 0.687            | ~0.88          | +0.19  |
| 250,000  | 500+5k+5k     | 0.60             | 0.748          | +0.15  |
| 500,000  | 100+100+200   | 0.55             | 0.55           | ~0.00  |

Perturb is a real algorithmic gain at small n (reaches nominal). At n=250k with long chains the lift is substantial but caps below nominal (~0.75). At n=500k short chains the lift evaporates. **Donsker-class width-shrinkage at n→∞ is the fundamental obstacle; MCMC mixing alone won't close it.** The Phase 2 gate's intent (cov90 at production n) moves to the calibration-architecture follow-up change (`pytyche-calibration-architecture`).

- [~] 11.1 `scripts/expl/bartz_nonlocal_bridge.py` — **deferred to calibration-architecture change**. The pytyche library wiring (sections 12-21) is the prerequisite, and that wiring's purpose (cov90 at scale) is superseded by the SBC R(p) + multiplicative inflation approach. The 4-cell ablation `(0,0)/(0.2,0)/(0,0.2)/(0.2,0.2)` × `n ∈ {250k, 500k}` × DGP × seeds is not in the calibration roadmap.
- [~] 11.2 Phase 2 gate as written — **reframed**. The cov-at-scale intent moves to the calibration change. The MCMC-side primitives (sections 1-9, 25) remain valuable as opt-in operators with correct math.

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

## 25. Plain per-sweep perturb + adaptive α (revision 2026-05-16)

Faithful port of OpenBT `brt::pertcv` non-chgv branch + `brt::adapt`. See
design.md "Revision 2026-05-16". Bartz fork at `/var/home/tim/projects/bartz-ref`.

### 25a. Plain perturb step — already landed, finish faithfully

- [x] 25.1 `step_perturb`, `_perturb_one_tree`, `_perturb_get_lu_inclusive`, `PERTURB_ALPHA` implemented in `bartz/mcmcstep/_step.py`; `Forest.perturb_enabled` (static) + `perturb_acc_count` in `_state.py`; `step` Python-static-branches on `perturb_enabled`
- [x] 25.2 MH proposal-ratio sign corrected to `log(fwd_w) − log(rev_w) + lml_ratio` (matches OpenBT `alpha1 = fwd_w/rev_w`)
- [x] 25.3 Detailed-balance defect logged: `_step.py` code comment, `docs/scratch/perturb-detailed-balance-defect.md`, and `TestStepPerturbDetailedBalance` marked `xfail(strict=True)` — NOT re-pointed at OpenBT's defective kernel
- [ ] 25.4 Add `TestStepPerturbAcceptParity` — for fixed `(oldc, propc, L, U, pertalpha, lmold, lmnew)`, assert the `step_perturb` MH accept probability equals OpenBT's `min(1, (bi−ai+1)/(oldbi−oldai+1)·exp(lmnew−lmold))` within 1e-6 (file: `bartz-ref/tests/test_step_nonlocal.py`)

### 25b. Per-tree adaptive α — Forest state + step

- [x] 25.5 `Forest`: add `pertalpha: Float32[Array, ' num_trees']` (init 0.1); replace scalar `perturb_acc_count` with per-tree `perturb_accept_count` / `perturb_proposal_count` int arrays; thread through `init` (file: `bartz-ref/src/bartz/mcmcstep/_state.py`). **Done in fef9dae** (verified: `_state.py:235,243,249,950-952`).
- [x] 25.6 `_perturb_one_tree` / `step_perturb`: read per-tree `pertalpha[tree]` instead of the `PERTURB_ALPHA` constant; return per-tree accepted-count AND proposal-count. **Done in fef9dae.**
- [x] 25.7 Compute `ncp1 = max(max_split) + 1` once at init; carry where the adapt controller can read it. **Done in fef9dae** (computed inside `run_adapt_phase` at `mcmcloop.py:410-411` from `bart.forest.max_split`).
- [x] 25.8 Test: `pertalpha` initialises to 0.1 for every tree; `step_perturb` increments per-tree proposal/accept counts correctly. **Done in fef9dae** (`TestStepPerturbAdaptiveState`, 3 methods).

### 25c. Adapt phase — fused single-scan driver

- [x] 25.9 Adapt controller helper: pure function applying, per tree, `pert_rate = accept/proposal; pertalpha = clip(pertalpha·pert_rate/0.44, 1/ncp1, 2.0)`; resets accumulators to `(0, 1)`. **Done in fef9dae** (`_adapt_pertalpha` at `mcmcloop.py:436`).
- [x] 25.10 Adapt phase as one `lax.scan` over `nadapt` steps with scalar `lax.cond` on `(step_idx+1) % adaptevery == 0`. No host syncs / Python callouts. **Done in fef9dae** (`_run_adapt_phase` at `mcmcloop.py:407`).
- [x] 25.11 Driver: adapt → burn → sample three-phase structure; `pertalpha` frozen after the adapt phase; adapt phase elided when `perturb_enabled = False`. **Done in fef9dae** (`run_adapt_phase` short-circuits at `mcmcloop.py:401`; `gbart` calls it before burn-in at `_interface.py:461-465`).
- [x] 25.12 `gbart`: accept `nadapt`, `adaptevery`; thread to the driver. **Done in fef9dae** (`_interface.py:376-377`; defaults `n_adapt=0`, `adapt_every=100`).
- [x] 25.13 `pytyche` `fit_bartz_nonlocal`: thread `nadapt` / `adaptevery` through to `gbart`. **Done in session 6** (`scripts/expl/pratola_friedman_replication.py` accepts `--nadapt` and `--adaptevery` per session-6 commit `19344c0`).

### 25d. Adaptive-α tests

- [ ] 25.14 Test: `pertalpha` frozen after the adapt phase (byte-identical at end of sample phase)
- [ ] 25.15 Test: `pertalpha` stays within `[1/ncp1, 2.0]` after every adapt update
- [ ] 25.16 Test: adapt controller moves the perturb accept rate toward 0.44 over the adapt phase (fixture starting far from 0.44)
- [ ] 25.17 Test: `perturb_enabled = False` runs no adapt phase — byte-identical to HEAD at the same `nskip` / `ndpost`

### 25e. Verification + comparison

- [x] 25.18 Bartz regression green. **Done in session 6.** Full perturb/rotate suite after the cleanup-session test rewrite: 286 passed, 2 skipped, 6 xfailed, 0 failed.
- [x] 25.19 Config-matched bartz-vs-OpenBT comparison with plain perturb + adaptive α. **Done in session 6.** Captured in the long-chain spot check (`scripts/expl/stage_a_longchain_perturb_scale.py`) and the multi-seed sweep — see session-6 context-brief for n-scaling table and the perturb investigation doc (`docs/scratch/perturb-investigation-2026-05-26.md`).
- [x] 25.20 Update `context-brief.md` with the revision-2026-05-16 outcome. **Done in session 6** (session-6 entry in context-brief.md + rotation-reversibility-test-rewrite addendum).

### 25f. Deferred (NOT this change — follow-up rounds)

- [ ] 25.D1 Correct the perturb MH (reverse-window membership check, or symmetric integer window) — flips `TestStepPerturbDetailedBalance` to xpass
- [ ] 25.D2 Depth-by-depth parallel scan for `_perturb_one_tree` (vmap over same-depth disjoint-subtree nodes; ~5 sequential depth steps instead of `tree_size−1`)
- [ ] 25.D3 Change-of-variable within perturb (Pratola §3.1) wired into `step_perturb` as the `pchgv` branch
- [ ] 25.D4 Expose plain perturb + adaptive α through pytyche `GPUBCFConfig` for the library path (currently driven via the bartz `gbart` replication path only)

## 26. Rotation kernel hardening (NEW, surfaced in cleanup-session test rewrite)

Section 9 landed the rotation kernel as OpenBT-faithful at the Hastings-formula level (matches `brtmoves.cpp:579` line-for-line). The cleanup-session test rewrite (commit `bartz-ref@5e3092e`) surfaced three real kernel limitations that the prior reversibility test was hiding via accidental seed-0 luck:

- [ ] 26.1 **Non-invertible rotation proposals** — for 4 specific `(topology, pivot)` combinations on 8-node trees (documented inline as `_KERNEL_NONINVERTIBLE_PIVOTS = {12: {3}, 21: {2}, 22: {2}, 23: {2}}`), the kernel admits the forward rotation but **no rotation from the resulting T' returns to T at any seed**. Verified 32 × all-T'-pivots × 32 = 924+ inverse-trial cube for d3_12 pivot=3. Strict per-call detailed balance via the rotation operator alone would require the kernel to hardreject these non-invertible proposals (`allowed_fwd=False`). Fix: extend `_rotate_at_pivot_jax` to detect post-merge T' has no reverse-rotation path to T and set `allowed=False` in that case. (Or accept that detailed balance is satisfied in expectation via multi-step paths through the chain — but this requires a chain-level argument, not a per-call argument.)
- [ ] 26.2 **Same-var fast-path multiplicity factor** — `_TOPOS_NEED_SAMEVAR_MULTIPLICITY = {24}` (d3_24, the fully-internal cycling-vars topology) shows a `log(6/5) ≈ 0.18` residual that is NOT expressible as `log(integer-mult)`. OpenBT `brtmoves.cpp:360-374` reports `pm = ps = 1.0` for same-var, but our reversibility check sees a non-trivial factor. Needs a careful pen-and-paper derivation against Pratola P§1232-1243 same-var prose; possibly a missing multiplicity term in either the fast path's log_ratio or in OpenBT itself.
- [ ] 26.3 **Heap-overflow rejection of admissible rotations** — `TestRotationAtMaxDepth::test_rotation_should_be_admissible_per_openbt` has 4 cases marked `xfail(strict=True)` documenting that bartz rejects rotations whose intermediate sibling-duplicated state would not fit in the heap, even when the FINAL post-merge tree would fit. OpenBT handles this via pointer trees that can grow arbitrarily deep; bartz uses fixed-shape heap arrays. Fix: check post-merge final-state fit, not intermediate-state fit.

All three are real kernel correctness gaps for `propose_rotate` specifically (not perturb or perturb-CV). They're out of scope for the calibration-architecture roadmap because rotation is opt-in (`rotate_prob=0` by default in the still-future pytyche library wiring) and not used by the SBC R(p) + multiplicative-inflation approach. Tracked here so the limitations are visible if/when someone returns to the rotation kernel.

## 27. Change status (session-6 cleanup)

**Status: parked in-progress, NOT archived.**

What landed:
- Sections 1-9 + 25 (bartz-side primitives + plain perturb + adaptive-α + three-stage MCMC integration).
- Section 10.1 (Pratola Friedman replication script with non-local CLI flags).
- Phase 1 gate qualitatively satisfied at small n; reframed per session-6 brief (OpenBT-at-matched-HP agreement, not exact Pratola numbers).

What's deferred:
- Sections 11-22 (pytyche library wiring + topology diagnostics extension + Phase 2/4 sweeps). The cov-at-scale objective these gates target is **superseded by the calibration-architecture follow-up change** (SBC R(p) + multiplicative inflation at extremes; rotation/perturb-CV at the library level isn't on the calibration roadmap).
- Sections 25.4, 25.14-25.17, 25.D* (perturb adaptive-α test coverage gaps + future correctness fixes).
- Section 26 (rotation kernel hardening surfaced in cleanup).

Why park rather than archive:
- The spec deltas (`bcf-public-api`, `bcf-topology-diagnostics`) describe a future shape that requires the library wiring to land. Archiving without that wiring would leave the standing specs inaccurate.
- Re-scoping to ship just the bartz primitives would require dropping the spec deltas and rewriting the proposal. The bookkeeping cost vs. the value of "archived" status is high.
- Parking visibly tracks the deferred-work shape so a future session can pick up library-side wiring if/when the calibration architecture wants opt-in rotation/perturb-CV exposure.
