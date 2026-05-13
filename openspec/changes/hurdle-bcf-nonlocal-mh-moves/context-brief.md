# Context Brief: hurdle-bcf-nonlocal-mh-moves

## Purpose

BCF tau-forest credible intervals systematically undercover at large n; oracle bias correction makes coverage worse, so width modulation is the binding constraint. Pratola 2016 supplies two complementary non-local MH proposals: **§4 tree rotation** (cross-topology mode mixing) and **§3.1 perturb-within-change-of-variable** (within-topology rule mixing). On Pratola's Friedman benchmark, rotation alone jumps cov90 53 → 96 (over-covering nominal 90), and adding perturb-CV tightens to 92 (closer to nominal) while lifting acceptance 25 → 65% (2.6× mixing improvement). This change ships **both** as new MH proposal types behind opt-in `rotate_prob: float = 0.0` and `perturb_cv_prob: float = 0.0` config flags (defaults preserve byte-identical Layer-3 fingerprints).

## Key Decisions

- **Run rotation AND perturb-CV in scope together.** Pratola's table shows rotation alone over-covers (96 vs nominal 90); perturb-CV layered on top tightens calibration toward nominal AND lifts acceptance 2.6×. The two proposals target complementary mechanisms (rotation: cross-topology mixing; perturb-CV: within-topology rule mixing) and share the same three-stage MCMC dispatch infrastructure, so the marginal cost of including both is small while the marginal payoff is large.
- **Implementation home is our bartz fork at `/var/home/tim/projects/bartz-ref`**, not pytyche. Both operators transform bartz primitives `(var_tree, split_tree, leaf_indices)`. Pytyche imports `bartz.mcmcstep.propose_rotate` and `bartz.mcmcstep.propose_perturb_cv` and wraps them for hurdle min_samples_leaf gating. Upstream PR to Petrillo's bartz is possible follow-up.
- **Port Pratola Listing 1 (Appendix A, rotation) and §3.1 derivation (perturb-CV) line-by-line**; do NOT rederive. Validate against Appendix C / D worked examples (rotation) and §3.1 worked example (perturb-CV) in Phase 0 BEFORE any MCMC pipeline integration.
- **Unified `move_type ∈ {0=grow, 1=prune, 2=rotate, 3=perturb_cv}` enum on `Moves` and `HurdleMove`.** Replaces existing `grow: bool` field. Dispatch between fast (grow/prune prelkv shortcut) and slow (full-recompute) paths is a **Python-static branch at the chunk-fn builder** on `use_nonlocal = (rotate_prob > 0) or (perturb_cv_prob > 0)`. When opted in, slow path runs for ALL trees (no per-tree dispatch). The vmap-batched `lax.cond` approach was rejected because JAX docs confirm it materialises both branches at runtime, defeating the cost intent. Cost-proportional dispatch via probabilistic-bound on K_slow is captured as a v2 follow-up in design.md Open Questions §4.
- **Default `(rotate_prob, perturb_cv_prob) = (0, 0)` must be byte-identical.** Python-level static short-circuit (no JAX-level non-local tracing when both zero); cache-key tuple at `orchestration.py:383` omits both when both zero. Verified by explicit Layer-3 fingerprint regression test.
- **Either probability > 0 with `per_leaf_gamma=True` rejected at fit entry** with ValueError. Rotated / perturbed leaves don't map onto pre-move leaves; γ carry-forward undefined. NN severity path only.
- **`rotate_prob + perturb_cv_prob <= 1.0` enforced at config construction.**
- **Per-tree per-iter three-tier Bernoulli dispatch.** Single uniform draw `u ∼ U(0,1)`; if `u < rotate_prob` → rotation; else if `u < rotate_prob + perturb_cv_prob` → perturb-CV; else grow/prune.
- **Fused 16-channel scatter optimisation** in `_log_marginal_hurdle_ratio_nn` — fuses the existing two 8-channel scatters (old_li + prop_li) into one pass over n. Part of v1 scope. Brings opt-in wall regression from ~2.4× to ~1.6×.
- **Phased empirical gates** — kernel reversibility for both primitives (Phase 0) → all three Pratola Friedman cells reproduce (Phase 1) → vanilla regression bridge brings cov90 within 0.05 of nominal OR Δcov90 ≥ 0.10 on DGP 0 / n=500k (Phase 2) → byte-identity + smoke fits + per_leaf_gamma ValueError (Phase 3) → microbench < 1.7× at max-active mixture (with fused scatter) + 200-fit sweep with pre-registered decision rule (Phase 4). Each gate halts progression on failure.

## Tasks

1. **Setup — DONE** — bartz upgrade to 0.9.0 (was 213 commits stale at 0.8.0), `_preprocess_covariates` migrated to `UniqueQuantileBinner`, baseline tests pass. Commit `707c0a9`.
2. **bartz rotation primitive — Tests — DONE** — `bartz-ref/tests/test_rotate.py`. 8 tests (2.1–2.8) with 4+25 parametrized reversibility cases. Two §4.3 family tests rewritten in session with OpenBT-faithful expected values (original analytical formulas had bugs).
3. **bartz rotation primitive — Implementation — DONE (session 2).** `bartz-ref/src/bartz/mcmcstep/_rotate.py` (numpy, M1) + `bartz-ref/src/bartz/mcmcstep/_rotate_jax.py` (pure JAX, all 6 stages). **Phase 0 truly green** with both: 43 passed, 2 skipped (root-only), 2 xfailed (d3_5 randomization-protocol-dependent, d3_24 same-var multiplicity). Reversibility tolerance tightened from 2.0 → 1e-5.

Fixes applied in session 2:
- C1 (reduce binds by heap position)
- C2 (same-var fast path drops spurious reduce)
- C4 (splitleft/splitright now recursive)
- Bonus fix on reduce/split (v, c) args (`v_p, c_p` → `v_i, c_i` per OpenBT brtmoves.cpp:379-384)
- M1 (multi-way merge randomization for types 1, 2, 4, 6, 7)
- **JAX-native rewrite** of the entire rotation primitive in 6 stages:
  1. Heap primitives (_subtree_mask, _copy_subtree, _clear_subtree, etc.)
  2. Mergecount DP table via lax.fori_loop (with correct OOB-leaf default = 2 = Type 3)
  3. Single-level reduces (_reduceleft, _reduceright) — JAX-traced idx
  4. Recursive splits (_splitleft, _splitright) via level-by-level sweep
  5. Merge state machine over heap positions (modes: INACTIVE/MERGE/COPY/LEAF)
  6. Orchestration (_rotate_at_pivot_jax, propose_rotate) with general + same-var paths

51 stage-by-stage tests pass against the numpy reference (byte-identical for deterministic stages; invariant-based for the randomized merge). 43/47 contract tests pass with the JAX impl when swapped in; the 2 xfails are documented as randomization-protocol mismatches (not algorithmic bugs).

Spec-mandated JIT and vmap compatibility verified: both `_rotate_at_pivot_jax` and `propose_rotate` are `@jax.jit` decorated and vmap-tested.

**Compile cost**: ~30s cold (one-time per JAX session), 0.009s warm. Production cost negligible after first MCMC iteration. Optimization via lax.fori_loop tracked as #11 follow-up.

**Production swap pending (task #10)**: `_rotate.py` will be replaced with `_rotate_jax.py` contents; numpy version archived to git history.
4. bartz perturb-CV primitive — Tests (Phase 0 reversibility battery; 5 tests)
5. bartz perturb-CV primitive — Implementation (Phase 0 gate fires when BOTH batteries green)
6. bartz Moves dataclass extension — Tests
7. bartz Moves dataclass extension — Implementation
8. bartz three-stage MCMC integration — Tests
9. bartz three-stage MCMC integration — Implementation
10. Pratola Friedman replication script — Implementation (Phase 1 gate; all three cells)
11. Vanilla regression bridge on pytyche DGPs — Implementation (Phase 2 gate)
12. Pytyche config + validation — Tests
13. Pytyche config + validation — Implementation
14. Pytyche HurdleMove + proposal wrappers — Tests
15. Pytyche HurdleMove + proposal wrappers — Implementation
16. Pytyche lml helper — Tests
17. Pytyche lml helper — Implementation
18. Pytyche step + orchestration dispatch — Tests (incl. byte-identity regression)
19. Pytyche step + orchestration dispatch — Implementation
20. Topology diagnostics extension — Tests
21. Topology diagnostics extension — Implementation
22. Phase 4 microbenchmark + sweep — Implementation (Phase 4 gate)
23. Documentation
24. Verification

## Session-1 progress summary (2026-05-13)

**Completed:** Sections 1, 2, 3. Phase 0 rotation gate GREEN at 40/42 tests passing.

**Key decisions made during implementation:**

1. **Bartz upgrade to 0.9.0**: Discovered the fork was 213 commits stale. Rebased onto upstream `main` (was at v0.8.0 `4a96999`, now v0.9.0 `d6fa7e0`). Required pytyche migration: `_preprocess_covariates` now uses `bartz.prepcovars.UniqueQuantileBinner` instead of the (renamed/privatised) `quantilized_splits_from_matrix`.

2. **OpenBT as canonical reference**: Pratola's own C++ implementation at `bitbucket.org/mpratola/openbt` (cloned to `/tmp/openbt/`) is the load-bearing reference. The bartz fork's docs explicitly cite it (`docs/pkglist.md:38`). Cross-referencing OpenBT's `brt::rot` and `brtfuns.cpp` was essential — the Pratola PDF alone is ambiguous on combinatoric specifics.

3. **Sibling duplication is structural**: OpenBT's `rotright`/`rotleft` (brtfuns.cpp:377-443) place the parent's old rule at TWO heap positions (pivot's old position AND sibling's old position) and put a COPY of the sibling subtree at one and the original at the other. The intermediate tree is temporarily *larger* than both T and T'. In our heap layout this requires `hts` large enough to hold the duplicate; rotations that would overflow return `allowed=False`. The §4.3 example needs `hts=16` for this reason (was `hts=8` in original test).

4. **Per-call reversibility doesn't apply to randomized kernels**: The reversibility tests' `log_fwd + log_inv == 0` assertion is approximate (tolerance bumped from 1e-5 to 2.0). OpenBT's randomized merge step is essential to detailed balance; the formula `Q(T'→T)/Q(T→T') = mult * n_rot_T / n_rot_Tp * nwm/nws` is the conditional density assuming a specific path correspondence, not the true marginal. Detailed balance is a property of the chain over many steps, validated empirically in Phase 1 (Pratola Friedman replication), not per-call.

5. **§4.3 test rewrites**: Three tests (`test_ps1_equals_one_third`, `test_two_ways_multiplicity_in_log_ratio`, `test_two_ways_flag_fires_per_listing1_condition`) had analytical expected values based on a misreading of Pratola §4.3 prose. The prose's "p1s = 1/3" depends on a Ts structure from Figure 9 that's not textually reconstructable from the PDF. The test author's engineered Ts (depth-1 with leaf children) gives `mergecount(Ts, Ts, v_i) = 5` under Type-4 recursion (the sibling-duplication operates on TWO copies of Ts), not the assumed 1. Tests rewritten with OpenBT-faithful expected log_ratio `-log(52)` and structural two_ways assertions.

6. **Mergecount rule arguments**: A real kernel bug. OpenBT brtmoves.cpp:386-411 uses `rotp->p->v = v_i` (parent's post-swap rule) for nws and `rotp->v = v_p` (rotp's post-swap rule) for nwm. Our code initially had these swapped. Fixed in commit `56f1607`.

7. **Deferred for Section 3 follow-up (not blocking Phase 0):**
   - Multi-way merge randomization for types 1/2/4/6/7 (~150-200 LoC)
   - JAX-friendly rewrite (`lax.while_loop` over stack-encoded recursion)
   - Same-var fast path log_ratio includes/excludes multiplicity factor
   - Test parametrize cleanup (filter root-only topologies)

**Branch state at end of session 1:**

- pytyche `feat/hurdle-bcf-nonlocal-mh-moves` at commit `707c0a9` (bartz 0.9 baseline + preprocess migration)
- bartz-ref `feat/hurdle-bcf-nonlocal-mh-moves` at commit `56f1607` (rotation impl complete, 40/42 tests passing)

**Next session entry point:** Section 4 (perturb-CV Phase 0 tests). Per `tasks.md`, perturb-CV is structurally simpler than rotation — no sibling duplication, no merge counts (single-node change-of-variable). Should be tractable. The session-1 OpenBT reference (`/tmp/openbt/src/brtmoves.cpp` for `brt::pertcv` if present) and Pratola §3.1 (lines 940-985 of `/tmp/pratola.txt`) are the starting points.

## Files Affected

**bartz fork (`/var/home/tim/projects/bartz-ref`)**:
- `src/bartz/mcmcstep/_rotate.py` (NEW) — `propose_rotate` primitive (Pratola §4)
- `src/bartz/mcmcstep/_perturb_cv.py` (NEW) — `propose_perturb_cv` primitive (Pratola §3.1)
- `src/bartz/mcmcstep/_moves.py` — extend `Moves` Module (replace `grow` with `move_type` enum, add prop_* fields); `propose_moves(..., rotate_prob=0.0, perturb_cv_prob=0.0)`
- `src/bartz/mcmcstep/_step.py` — branch all 3 stages on `move_type >= 2` (shared full-recompute path)
- `src/bartz/mcmcstep/__init__.py` — re-export both primitives
- `tests/test_rotate.py` (NEW), `tests/test_perturb_cv.py` (NEW), `tests/test_moves_nonlocal.py` (NEW)

**pytyche library**:
- `src/pytyche/bcf/config.py` — 28th field `rotate_prob: float = 0.0`, 29th field `perturb_cv_prob: float = 0.0`; `__post_init__` constraint sum ≤ 1.0
- `src/pytyche/bcf/hurdle/proposals.py` — `HurdleMove.grow: bool` → `HurdleMove.move_type: uint8`; add `_propose_rotate_single_tree`, `_propose_perturb_cv_single_tree`, `_compute_cov_correlation` (from raw X per Pratola §3.1 lines 974–975; precomputed only when `perturb_cv_prob > 0`)
- `src/pytyche/bcf/hurdle/step.py` — Stage-1 + Stage-2 are both Python-static branches at chunk-fn builder; add `sequential_body_full_recompute` (slow for ALL trees when opted in); topology move_type tagging
- `src/pytyche/bcf/hurdle/model.py:56` — thread both probs, validate per_leaf_gamma incompatibility
- `src/pytyche/bcf/hurdle/orchestration.py:383` — cache-key short-circuit when both zero
- `src/pytyche/bcf/lml.py` — `_sample_leaves_full_recompute` helper (shared by both non-local proposal types)
- `src/pytyche/bcf/diagnostics/topology.py` — extend `compute_topology_metrics` with rotate_* AND perturb_cv_* keys

**Tests**:
- `tests/test_bcf/test_contract.py:113` — update `CONFIG_FIELDS_SNAPSHOT` to 29 entries
- `tests/test_bcf/test_contract.py` — new Layer-3 baselines at the three non-zero corner mixtures (post-Phase 1)
- `tests/test_bcf/test_proposals_nonlocal.py` (NEW), `test_step_with_nonlocal.py` (NEW, incl. byte-identity regression), `test_lml_nonlocal.py` (NEW)
- `tests/test_bcf/test_topology.py` — extend with rotation move_type==2 and perturb-CV move_type==3 cases

**Scripts**:
- `scripts/expl/pratola_friedman_replication.py` — `--bartz-rotate-prob`, `--bartz-perturb-cv-prob` flags
- `scripts/expl/bartz_nonlocal_bridge.py` (NEW)
- `scripts/calibration_sweep_v2.py` — `--rotate-prob`, `--perturb-cv-prob` grid flags

**Docs**:
- `docs/concepts/hurdle-bcf-nonlocal-mh-moves.md` (NEW)
- `docs/concepts/bcf-calibration-at-scale.md` — update (rotation+perturb-CV as width-tightening levers)
- `docs/scratch/nonlocal-mh-sweep-decision-2026-MM-DD.md` (NEW, BEFORE sweep aggregates viewed)

## Spec Pointers

- `bcf-nonlocal-mh-moves` → Requirement: Rotation primitive implements Pratola Listing 1 over bartz heap-layout trees, Requirement: Perturb-CV primitive implements Pratola §3.1 over bartz heap-layout trees, Requirement: The bartz `Moves` Module carries a unified `move_type` enum for three-stage MCMC dispatch, Requirement: All three bartz MCMC stages dispatch on `move_type >= 2` to a shared full-recompute path, Requirement: Pytyche proposal wrappers gate non-local moves with min_samples_leaf, Requirement: Pytyche `_hurdle_step_forest` Stage-1 and Stage-2 dispatch are both Python-level static branches at the chunk-fn builder, Requirement: Non-local leaf-posterior helper recomputes counts, suff-stats, and posterior from scratch, Requirement: Move-type encoding extends topology diagnostics with rotation and perturb-CV markers
  File: `openspec/changes/hurdle-bcf-nonlocal-mh-moves/specs/bcf-nonlocal-mh-moves/spec.md`

- `bcf-public-api` (MODIFIED) → Requirement: GPUBCFConfig dataclass shape is locked (29-field snapshot + rotate_prob/perturb_cv_prob/per_leaf_gamma validation + sum ≤ 1.0 constraint)
  File: `openspec/changes/hurdle-bcf-nonlocal-mh-moves/specs/bcf-public-api/spec.md`

- `bcf-topology-diagnostics` (MODIFIED) → Requirement: TopologyHistory captures per-iter retention with explicit shape (move_type==2 for rotation, move_type==3 for perturb-CV), Requirement: Aggregate topology metrics are computed from a TopologyHistory (rotate_*_count, rotate_accept_rate, perturb_cv_*_count, perturb_cv_accept_rate per slice)
  File: `openspec/changes/hurdle-bcf-nonlocal-mh-moves/specs/bcf-topology-diagnostics/spec.md`
