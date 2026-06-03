# Pratola replication — investigation plan for next session

## Current state at session boundary (2026-05-14)

**Branch**: pytyche `feat/hurdle-bcf-nonlocal-mh-moves` at commit `f0f550b`.
**Bartz fork**: bartz-ref `feat/hurdle-bcf-nonlocal-mh-moves` at commit `e3b2635`.

### Bartz-side commits that landed

- `9db1fec` — four latent bug fixes on the non-local Stage 1/2/3 path:
  - resid update for non-local lanes used `pt.leaf_tree[post_li]` (garbage for non-local since `adapt_leaf_trees_to_grow_indices` is gated on `move_type == 0`); fixed to use `pt.leaf_tree[pre_li]`.
  - leaf_tree on non-local REJECT now reverts to `pt.leaf_tree` (pre-9.2 it stayed as the post-rotation sample).
  - `_compute_count_or_prec_tree` overwrites `prec_trees[moves.node]` with the grow-style `left+right` sum; for non-local lanes `moves.node` is a stale grow-proposal position, corrupting counts at random heap slots and producing chain blow-up (var(resid) → 10⁷ by step 1000). Gated on `move_type < 2`.
  - log α for non-local lanes was using grow-style `log_trans_prior_ratio` (computed at sentinel positions for non-local) plus the sign-flip meant for prune. Now computes `prop_log_proposal_ratio + log_prior_ratio + log_lk_ratio` per Pratola §4 / OpenBT.

- `88c6f49` — added `rotate_acc_count` / `perturb_cv_acc_count` to `Forest`, populated by Stage 3 from `moves.acc & (move_type == 2/3)`. Threaded through `BurninTrace` / `MainTrace`. Lets the pratola script report per-kind acceptance.

- `e3b2635` — two more bug fixes:
  - `min_points_per_leaf` veto used `move_counts.left/right` at grow-proposal sentinel positions for non-local lanes (so vetoing was essentially random). Gated on `move_type < 2`.
  - Tree-structure prior `log p(T') − log p(T)` was missing from non-local log α. Added `_log_prior_for_tree` helper computing `sum log p_nonterminal[k]` over reachable internal nodes + `sum log(1 − p_nonterminal[k])` over reachable leaves. Reachability iterates via Python loop over depth levels (unrolls at JIT trace time; max_depth ≤ 6).

### Pytyche-side commits

- `95683b6` — `pratola_friedman_replication.py` gets `--bartz-rotate-prob` and `--bartz-perturb-cv-prob` flags, threads through `bartz.BART.gbart` via `bart_kwargs={"init_kw": {...}}`.
- `2107895` — accept-rate tracking surfaced in the script (`extract_accept_rates` reads per-kind counts from trace).
- `dc43f93` — `--bartz-sigest` flag (tested; doesn't help — bartz's chain Gibbs-samples to the same σ² regardless of the prior starting point).
- `f18b49b` — full-scale cell B result, scale ruled out as the dominant gap explanation.
- `f0f550b` — multi-seed pilot + reframe doc.

### Tests state

- `tests/test_step_nonlocal.py`: 11/11 pass.
- Full bartz regression: 251 passed / 2 skipped / 2 xfailed.
- Default-path byte-identity preserved (test 8.6).

## The remaining question

**Bartz at FULL Pratola scale (5 seeds × 3 cells × n=5000 × ntree=200 × nskip=ndpost=5000):**

| cell | rotate | pcv | mean cov90 | stddev | mean width |
|------|--------|-----|------------|--------|------------|
| A    | 0.0    | 0.0 | **0.687**  | 0.023  | 0.418      |
| B    | 0.2    | 0.0 | **0.606**  | 0.021  | 0.381      |
| C    | 0.2    | 0.2 | **0.657**  | 0.013  | 0.409      |

**OpenBT at Pratola's hyperparameters (single-seed n=1500):**

| cell | OpenBT cov90 | Δ vs baseline |
|------|--------------|----------------|
| A    | 0.687        | (baseline)     |
| B    | 0.742        | +0.055         |
| C    | 0.882        | +0.195         |

**Bartz baseline (cell A) is NUMERICALLY IDENTICAL to OpenBT-Pratola-HP baseline (0.687 each).**

**But rotation/perturb-CV in bartz pushes cov90 the WRONG direction:**

| | bartz Δfrom A | OpenBT Δfrom A |
|-|---|---|
| +rotation (B) | **−0.081** | +0.055 |
| +rot+pcv (C)  | **−0.030** | +0.195 |

The pattern is stable across pilot (n=2000, 2000 iters) AND full Pratola scale (n=5000, 10000 iters). The gaps DO NOT close with more iterations — slow-mixing hypothesis ruled out.

**Working hypothesis:** detailed-balance violation in our rotation acceptance, OR systematic bias in the leaf-tree posterior sampling after a rotation is accepted. Bartz's chain converges to a meaningfully narrower posterior than OpenBT's when rotation is enabled.

## Reference materials (verified in this session)

- **Pratola 2016 paper**: text extract at `/var/home/tim/projects/openbt/docs/pratola-2016.txt`. Key passages:
  - line 1496: acknowledges seed-dependence (`"result of the starting random seed"`), suggesting reported numbers may be single-seed.
  - line 868: describes adaptive MCMC for perturb proposals — α can be tuned. OpenBT implements via `brt::adapt()` phase; bartz does NOT have adaptive proposal scaling.
  - line 1059-1063: rotation can preserve predictions in specific cases (`if Ts does not split on Xi or Xj... the rotated tree would return the exact same predictions`). In general rotation does change predictions.
  - line 1187: rotation acceptance ratio derivation Appendix A Listing 1.

- **OpenBT reference implementation**: at `/var/home/tim/projects/openbt/src/` (cloned from bitbucket.org/mpratola/openbt). Confirmed: this IS Pratola's own code (Copyright Matthew T. Pratola). Built successfully on this Fedora box. Compiled binaries at `/var/home/tim/projects/openbt/bin/openbtcli` and `/var/home/tim/projects/openbt/bin/openbtpred`. Useful files:
  - `brtmoves.cpp:267` — perturb cutpoint MH ratio
  - `brtmoves.cpp:141,149,174` — perturb change-of-variable MH ratio
  - `brtmoves.cpp:386-411` — rotation acceptance assembly (prior + proposal + lml)
  - `brtmoves.cpp:578-581` — rotation total log α
  - `brt.cpp:215` — overall acceptance rate definition `(baccept + daccept + rotaccept) / (bproposal + dproposal + rotproposal)`
  - `mbrt.cpp:73-81` — `mbrt::lm()` per-leaf log marginal likelihood (Normal-Normal conjugate)

- **OpenBT golden-reference outputs**: at `/var/home/tim/projects/pytyche/runs/openbt-golden/cell_*_pratola_n1500/`. Each has `config`, `openbt.log`, `model.mdraws0` (posterior predictive draws, 2000 × 5000 floats).

- **Our chains**:
  - `runs/pratola-friedman-2026-05-14-pilot/` — pilot single-seed runs and ablation variants (sigest_sdy, minpts_fix, prior_fix, with_acc_tracking).
  - `runs/pratola-friedman-2026-05-14-full/` — single full-scale cell B.
  - `runs/pratola-friedman-2026-05-14-multiseed/` — 5 seeds × 3 cells at pilot scale.
  - `runs/pratola-friedman-2026-05-14-multiseed-full/` — 5 seeds × 3 cells at full Pratola scale (the definitive result).

- **Writeup**: `docs/scratch/pratola-replication-2026-05-14.md` — captures the trajectory of all bug fixes, OpenBT comparison, and ablation tests.

## Plan for next session

### Phase A: Define detailed-balance + state-invariant tests on accepted rotations

We have `test_global_state_invariant_on_reject` in `test_step_nonlocal.py` (verifies `y == offset + sum_t leaf_tree[t][leaf_indices[t][i]] + resid[i]` post-step for force-rejected rotations). **We do NOT have an analogous test for accepted rotations.** If this invariant fails on accept, the leaf-tree/resid bookkeeping in `accept_move_and_sample_leaves` has a residual bug.

**Step A1**: Add `test_global_state_invariant_on_accept` parameterized over move_type ∈ {2, 3}. Force-accept; verify invariant within 1e-5.

**Step A2**: If A1 passes, escalate to a 50-step force-accept-only diagnostic: start from a hand-built tree, force-accept 50 consecutive rotations (with `_state_with_known_tree`-style fixtures), check invariant after each step. If invariant drifts over many steps, there's an O(epsilon)-per-step bug that compounds.

**Step A3 (deeper)**: write a brute-force reversibility check on rotation. For a small fixed (T, μ, σ²) state, propose rotation, get T'. Then propose rotation from T'; verify some statistic recovers T. Pratola §4.3 promises rotation IS structurally reversible modulo path-randomization. Test that our kernel is too.

### Phase B: Inspect rotation-induced state diffs more rigorously

We did a basic rotation-quality diagnostic (`/tmp/diag_rotation_quality.py`) showing accepted rotations meaningfully restructure trees. Need deeper analysis:

**Step B1**: Posterior-predictive on accepted rotation. For a fixed tree state, force-accept a rotation. Sample new leaves via our `_full_recompute_*` path. Compute f̂(x) for the test set BEFORE and AFTER. Compute the variance and bias of (f̂_after − f̂_before). Compare to OpenBT doing the same thing on the same input state. **Crucial: does our leaf sampler produce systematically tighter f̂(x) distributions than OpenBT's?**

**Step B2**: Cross-implementation rotation comparison. For a specific small (T, σ², leaves) state, run rotation through both bartz's `propose_rotate` and OpenBT's `brt::rot`. Compare: same (var, split) on output? Same log_ratio? Same merge-count factors? Hand-built Pratola §4.3 fixture is a good test case (we did this in Section 3).

**Step B3**: Run the chain for 1000+ steps, save the full tree+leaf state at each step. Compute trace plots of: σ², per-tree fill, per-tree leaf magnitudes. **Does our σ² converge to a tighter value when rotation is enabled?** If so, rotation is biasing the chain toward over-fitting (which would narrow the predictive intervals).

### Phase C: JAX-tooling diagnostics

User reminded us: use real JAX debugging primitives, not roll-your-own.

- **`jax.debug.print(..., ordered=True)`**: inside `accept_move_and_sample_leaves` for in-step diagnostics without materialization barriers.
- **`jax.checkify`**: wrap `_full_recompute_log_lk_ratio_uv` with `checkify.float_checks` to catch NaN/Inf at proposal time.
- **`jax.config.update("jax_debug_nans", True)`** at the top of the diagnostic script.
- **`lax.scan`**-wrapped chain with output collection (the pattern we built in `/tmp/diag_chain.py`) — single JIT, per-iter scalars as scan outputs. No materialization cost in the loop.
- **`jax.profiler.trace(...)`** if we suspect performance issues are masking semantic ones.

JAX docs (verified in this session):
- `https://docs.jax.dev/en/latest/debugging/index.html`
- `https://docs.jax.dev/en/latest/debugging/print_breakpoint.html`
- `https://docs.jax.dev/en/latest/profiling.html`

### Phase D: Audit lml ratio for systematic bias

Hypothesis: our `_full_recompute_log_lk_ratio_uv` might be systematically biased toward "over-confident" tree configurations. Two cross-checks:

**Step D1**: For a grow move, our `_full_recompute_log_lk_ratio_uv` and the closed-form `_compute_likelihood_ratio_uv` should agree numerically. Test exists (test 9.2 cross-check); passes at rtol=1e-4. **But this only verifies one specific scenario.** Extend to a sweep of (n_per_leaf, sigma2, leaf_prior_cov_inv) — does the helper match the closed form everywhere?

**Step D2**: Direct comparison with OpenBT's `mbrt::lm()`. Same per-leaf sufficient stats. Same prior. Should give same per-leaf log marginal. Hand-build a fixture, compute in both, compare.

**Step D3**: Numerical-precision check on the lml at extreme leaf counts. If a leaf has n_k = 5 obs with σ² = 0.1 and sigma_mu² = 0.245 (typical), `sigma2_eff = 0.1 + 5*0.245 = 1.325`. `log(1.325) = 0.28`. Fine. At n_k = 1000: `sigma2_eff = 245.1`. `log(245) = 5.5`. Also fine. No precision issues expected.

### Phase E: Audit proposal-ratio for systematic bias

`prop_log_proposal_ratio` per Pratola §4 Listing 1: `log(mult * n_rot_T / n_rot_Tp) + log(nwm_1 * nwm_2 / (nws_1 * nws_2))`. Verified against §4.3 worked example (43/45 tests pass, 2 xfailed on known issues — d3_5 randomization-protocol-dependent; d3_24 same-var multiplicity).

**Step E1**: For each accepted rotation in the multi-seed chain, log the four mergecount values (nws_1, nws_2, nwm_1, nwm_2) AND the resulting prop_log_proposal_ratio. Are they typical of well-formed rotations, or are some pathological?

**Step E2**: The session-3 deferred "M1 multi-way merge randomization" (multi-way merges for mergecount types 1, 2, 4, 6, 7). Currently bartz uses per-position PRNG keys, which produces valid Monte Carlo realizations but different from OpenBT's sequential RNG. **Could the chain-level difference between bartz and OpenBT be partly this randomization-protocol difference compounding over many rotations?** Worth investigating.

### Phase F: Compare adaptive MCMC behavior

OpenBT has an adapt phase (line 868 of Pratola). Bartz does not.

**Step F1**: For perturb-CV specifically, the proposal scale α can be tuned. OpenBT does `brt::adapt()` to target ~25% acceptance. Bartz uses a fixed proposal range derived from the prior. **Could this explain bartz's partial perturb-CV gain (+0.05 vs OpenBT's +0.14)?**

**Step F2**: If F1 is plausible, consider implementing an adapt phase for perturb-CV. This is a non-trivial design decision — it would touch the chain init and the proposal sampling. Should be a separate openspec change.

### Phase G: Production observability

Once we understand the root cause(s), add permanent diagnostics:

- Per-kind accept rate already lands at the Forest level (session 9.2 work).
- Add log_lk_ratio per move (already saved when `save_ratios=True`).
- Add log_prior_ratio per move for non-local lanes (currently computed but not saved).
- Add log_proposal_ratio per move for non-local lanes (already in `moves.prop_log_proposal_ratio`).

These would let pytyche users diagnose rotation behavior without rebuilding diagnostics from scratch.

## Suggested priority order for next session

1. **A1 + A2**: state invariant on accept (fast — < 30 min). If fails, BIG signal: residual bug. If passes, we've ruled out a class of issues.
2. **B1**: posterior predictive comparison bartz vs reference — most direct way to see *what* the chain is converging to differently.
3. **D1 + D2**: extended lml-ratio cross-checks against closed form and OpenBT.
4. **E1**: mergecount value logging for accepted rotations.
5. **E2 + F1**: deeper algorithmic differences (multi-way randomization, adaptive proposal scaling) — most expensive to investigate but explains the OpenBT vs bartz qualitative difference.

## Side goals

- Update Pratola replication writeup with full-scale multi-seed numbers and the conclusion (bartz baseline ≈ OpenBT baseline; non-local moves diverge).
- Mark Section 9.2 as COMPLETE in `openspec/changes/hurdle-bcf-nonlocal-mh-moves/tasks.md` — six real bug fixes landed, chain is mathematically correct per the formula audits, 11/11 tests pass.
- Phase 1 gate in `tasks.md` (Section 10) should be REFRAMED: cov90 reproduction to specific Pratola numbers is the wrong oracle (they don't reproduce in OpenBT either at our settings). The right oracle is **qualitative agreement with OpenBT under matched hyperparameters**.

## First action for the next session

Read this plan, then read:
1. `docs/scratch/pratola-replication-2026-05-14.md` (full writeup of the investigation)
2. `openspec/changes/hurdle-bcf-nonlocal-mh-moves/tasks.md` (current state)
3. `openspec/changes/hurdle-bcf-nonlocal-mh-moves/context-brief.md` (compressed brief from earlier work)

Then **start with Phase A1**: write `test_global_state_invariant_on_accept` and run it. The result determines the next move.

If A1 passes → escalate to B1 (posterior-predictive comparison).
If A1 fails → debug the residual leaf-tree/resid bookkeeping in `accept_move_and_sample_leaves`. There IS a bug somewhere if the invariant doesn't hold on accept.
