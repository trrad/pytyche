# Design Review Request: Pratola Rotation MH Proposals for Hurdle BCF

You are reviewing a proposed implementation of Pratola 2016 §4 "tree rotation" MH proposals in a GPU-accelerated hurdle Bayesian Causal Forest (BCF) inference codebase. This is a **proposal-stage** review — the change is not yet implemented. The objective is adversarial design feedback before we commit weeks of engineering effort.

Read the codebase files referenced below before forming opinions. Ground every critique in actual code or paper content; speculation should be flagged as such.

---

## Repository context

- Codebase: `/var/home/tim/projects/pytyche` (Python 3.11+, JAX-based)
- Reference BART implementation we build on: `/var/home/tim/projects/bartz-ref` (bartz, JAX BART by Petrillo)
- Current branch: `feat/gpu-hurdle-parallel-lml` @ HEAD `b1054a0`
- Recent OpenSpec change (just shipped) at `openspec/changes/gpu-hurdle-parallel-lml/` — refactored the per-tree MCMC step to follow bartz's parallel-LML pre-compute pattern. Closed an ~80% per-iter wall gap. Relevant because the proposed rotation work plugs into that newly-refactored path.

**Files to read before reviewing:**

| File | Why |
|------|-----|
| `src/pytyche/bcf/hurdle/step.py` | The MCMC step where rotation would be added. See both `sequential_body_ng` (legacy NG severity path) and `sequential_body_nn` (new fast path with prelkv pre-compute). |
| `src/pytyche/bcf/hurdle/proposals.py` | Current grow/prune proposal generation — `_propose_single_tree` and `_propose_single_tree_with_move`. Rotation primitive would live alongside this. |
| `src/pytyche/bcf/lml.py` | Sufficient statistics + log-marginal helpers. Key existing functions: `_log_marginal_hurdle_ratio` (O(1) ratio used by grow/prune on the NN path), `_log_marginal_hurdle_ratio_nn` (full-recompute 8-channel fused scatter version), `_hurdle_sufficient_stats_joint_nn`. |
| `src/pytyche/bcf/config.py` | `GPUBCFConfig` — where a new `rotate_prob` field would go. Note current defaults for `num_trees_mu`, `num_trees_tau`, max tree depth. |
| `src/pytyche/bcf/hurdle/compose.py` | Understand the per-tree heap encoding bartz uses (fixed-size `(num_trees, tree_size = 2^max_depth - 1)` arrays for var_trees/split_trees). |
| `bartz-ref/src/bartz/mcmcstep/_step.py` | The bartz patterns the recent refactor mirrors. Especially `accept_moves_parallel_stage`, `compute_likelihood_ratio_uv`, the `Move` struct, and grow/prune proposal generation. Note: bartz does NOT implement rotation moves; rotation would be our extension. |
| `openspec/changes/gpu-hurdle-parallel-lml/proposal.md` and `design.md` | Context on the architecture we're extending. |
| `tests/test_bcf/test_contract.py` | Layer 0/1/2/3 contract test pattern that any rotation change must preserve at `rotate_prob=0`. |

**Pratola paper** (arxiv:1312.1895, also published in Bayesian Analysis 2016):
- §2.2 (Friedman example): vanilla BART birth/death only with σ²=0.1, n=5000, m=200 trees → **acceptance rate 4%, empirical cov90 = 53%**. He attributes this to chain being stuck on a single tree topology.
- §3 (Perturbation Proposal): change-of-variable variant, simpler than rotation.
- §4 (Tree Rotation Proposal): the main contribution. §4.1 algorithm, §4.2 MH ratio, Appendix C/D merge-count combinatorics.
- §5.2 (Friedman with rotation): **rotation+birth/death → acceptance 25%, cov90 = 96%**. Rotation + perturb + birth/death → acceptance 65%, cov90 92%. The bulk of the coverage gain comes from rotation.

---

## Empirical context that motivates the change

Per-visitor 90% credible-interval coverage on a paired-DGP sweep at n=250k × 4 chains, master-seed=20260509, n=25 paired configs sampled via `scripts/run_dgp_sweep.py`:

```
GFR/MCMC ratio block (250k × 4ch, paired n=25)
  variant                                   cov90 ± SE     rmse_med
  10 GFR + 200 burn + 100 mcmc (baseline)   0.653 ± 0.031   4.22
   5 GFR + 200 burn + 100 mcmc              0.661 ± 0.031   4.21
   0 GFR + 300 burn + 100 mcmc              0.676 ± 0.031   4.19
   0 GFR + 1500 burn + 200 mcmc             0.674 ± 0.030   4.17

Chain-count sweep (250k × N ch, paired n=10)
  4ch                                       0.653 ± 0.031   4.22
  8ch                                       0.669 ± 0.055   6.93
  16ch / 32ch                               OOM on 16GB card at single-vmap-batch
                                            (would run sequentially at proportional cost)

Per-visitor cov90 scale curve (baseline config, paired)
   n      cov90    Δ per doubling of n
   50k    0.819      —
  250k    0.653    −0.072
  500k    0.584    −0.069
  750k    0.556    −0.048

Convergence diagnostics on baseline configs: R-hat(σ²) ≈ 1.0-1.05, ESS ranges 30-200/chain.
Mixing diagnostics are NOT obviously bad — yet coverage is brutal.
```

Across all knobs we tested (GFR sweeps, burn-in length, MCMC iterations, chain count), cov90 saturates at ~0.66. Δ across knobs is sub-1-SE.

**Working hypothesis** for why we're doing this: per Pratola §2.2, the under-coverage is the chain being stuck on a single tree topology, missing the "structural variability" component of model uncertainty. Local MH (birth/death/change) proposals can't reach alternative tree structures that explain the data equally well. All our knobs (more chains, more burn-in, GFR vs no-GFR) operate within the local-MH proposal family and therefore can't address the failure.

**The empirical question this change is designed to test**: does the under-coverage transfer to our hurdle BCF + large-n regime, or is it specific to Pratola's small-n + low-σ² setup?

---

## Specific design proposal

### File organization

```
src/pytyche/bcf/hurdle/
├── proposals.py          (existing: grow/prune)
├── proposals_rotate.py   (NEW: rotation primitive + MH proposal ratio)
├── step.py               (modified: dispatch on move type per tree per iter)
```

```
src/pytyche/bcf/lml.py    (no new functions needed; reuse existing
                           _log_marginal_hurdle_ratio_nn for rotation lml ratio)
```

### Proposal selection mechanism

Per-tree per-iteration: with probability `rotate_prob` (new GPUBCFConfig field, default 0.2), propose a rotation move; else propose grow/prune via the existing `_propose_single_tree_with_move`. Selection lives inside `_hurdle_step_forest` in Stage 1 (the parallel proposal stage).

Per-tree random uniform via PRNG split:
```python
rotate_keys, propose_keys = jax.vmap(random.split, in_axes=(0, None))(parent_keys, 2)
use_rotate = jax.vmap(lambda k: random.uniform(k) < rotate_prob)(rotate_keys)
```

### Rotation primitive

`_propose_rotate_single_tree(key, var_tree, split_tree, X_binned, max_split, p_nonterminal, min_samples_leaf)` returns the same pytree shape as `_propose_single_tree_with_move`:
- `prop_var_tree, prop_split_tree` — proposed structure
- `prop_leaf_indices` — leaf assignments under proposed structure
- `log_ratio_struct` — log MH proposal ratio (forward/reverse, including merge-count combinatorics from Pratola eq 4)
- `allowed` — validity flag (heap-depth budget + min_samples_leaf)
- `log_u` — accept-step random draw
- `move` — descriptor pytree (rotation-variant; replaces grow/prune `HurdleMove`)

Internally:
1. Pick a random rotatable internal node (not root) via per-tree key.
2. Determine rotation direction (left/right) by whether the pivot is parent's left or right child.
3. Apply Pratola's R_rot operator: swap pivot rule with parent rule; introduce implicit "new internal" via heap-position re-labeling.
4. Apply R_cut: remove inadmissible sub-branches given new top-rule.
5. Apply R_merge: handle merge bookkeeping for the inverse MH calculation.
6. Compute log proposal ratio per Pratola eq (4) using merge-count helpers (his Listing 1, Appendix C/D).
7. Validate: any leaf with < min_samples_leaf observations → `allowed=False` → auto-reject.

### LML ratio for rotation

Reuse `_log_marginal_hurdle_ratio_nn(old_li, prop_li, ...)` — already does full-tree fused 8-channel scatter-add (4 conv + 4 sev stats). Cost: 2 scatters per rotation move (old + proposed). Skip Pratola's "subtree-only localization" (his §4.2 optimization) for v1 — implementing it requires per-move dynamic masks that complicate JAX vectorization.

### Sequential-body dispatch

Inside `sequential_body_nn`, branch via `lax.cond`:

```python
log_lk_ratio = lax.cond(
    move.is_rotate,
    # Rotate: full lml recompute
    lambda: _log_marginal_hurdle_ratio_nn(
        old_li, prop_li, r_conv, r_sev, conv_mask, basis,
        sigma2_sev, tau_conv, tau_sev, tree_size,
    ),
    # Grow/prune: existing O(1) ratio from Stage-1 prelkv factors
    lambda: _grow_prune_o1_ratio(sum_hr_c_left, ..., prelkv_conv, ...),
)
```

### Per-iteration cost estimate

- Grow/prune today: 1 residual scatter-add per tree + O(1) lml ratio + leaf sample.
- Rotation: 2 scatter-adds per tree (old & proposed lml) + tree-structure manipulation overhead.
- With 20% rotation rate: 0.8 × current + 0.2 × (2×scatter + struct ops) ≈ **1.2–1.3× current per-iter wall**.

### Per-leaf gamma path restriction

v1: only support `per_leaf_gamma=False` (the new default after `gpu-hurdle-parallel-lml`). The Normal-Gamma path with per-leaf gamma multipliers has the complication that rotated leaves don't map to old leaves, so gamma values can't be carried forward. Restrict to NN-severity path; revisit if rotation helps and NG path matters.

### GPUBCFConfig change

Add a single field:

```python
@dataclass
class GPUBCFConfig:
    ...
    rotate_prob: float = 0.0  # Pratola rotation proposal probability.
                              # 0.0 preserves current grow/prune-only behavior.
                              # Pratola tested 0.2 in his Friedman example.
```

Default `0.0` keeps the current behavior (and contract test fingerprints) unchanged. Callers opt in.

### Test plan

```
tests/test_bcf/test_proposals_rotate.py:
  - test_rotation_preserves_tree_validity (no orphan nodes; all leaves reachable)
  - test_rotation_preserves_total_leaves_count
  - test_rotation_min_samples_leaf_rejection
  - test_rotation_proposal_ratio_symmetry (forward × inverse = 1 on simple trees)

tests/test_bcf/test_step_with_rotation.py:
  - test_rotate_proposal_accept_path (mocked accept=true)
  - test_rotate_proposal_reject_path (mocked accept=false)
  - test_zero_rotate_prob_matches_existing_step (regression: rotate_prob=0 → identical fingerprints to current contract test)

tests/test_bcf/test_contract.py:
  - New layer-3 fingerprint check at rotate_prob=0.2 (new statistical baseline)

scripts/calibration_sweep_v2.py:
  - Add --rotate-prob N argparse flag
  - Phase 5 sweep plan: 25 paired DGPs at 250k×4ch × {rotate_prob ∈ {0.0, 0.1, 0.2, 0.3}}
```

---

## What I specifically want challenged (adversarially)

For each of the following, please look at the actual codebase to ground your critique:

**1. Heap-depth interaction.** Bartz's tree arrays are `(num_trees, tree_size = 2^max_depth - 1)`. Pratola's rotation can increase depth on one side. What's our typical `max_depth` setting per `src/pytyche/bcf/config.py` defaults? At depth-3 trees, how many distinct internal positions exist where rotation is even structurally meaningful? Is 20% rotation rate plausible, or do trees at our depths simply not have enough rotatable arrangements to be useful?

**2. MH ratio correctness.** Pratola's merge-count combinatorics (Appendix C/D, Listing 1) are non-trivial. Is my estimate that "half the implementation effort lives in the MH ratio derivation" right? Or is there a cleaner JAX-friendly formulation we're missing? Could we use a simpler symmetric-rotation pair that's still detailed-balance-correct without merge counts? What's the right level of fidelity vs. simplicity here?

**3. The 20% mixing prior.** Pratola tested 20% on his Friedman example (deep trees, n=5000, σ²=0.1). Our hurdle BCF has shallow trees (~depth 2-3), n=250k, joint conv+sev structure. At shallower depths, rotation moves are structurally more constrained — there may be many trees where rotation has zero degrees of freedom. Is 20% the right default? Should we be testing 5%/50%/etc?

**4. JAX vectorization friction.** `_propose_rotate_single_tree` needs to: pick a random rotatable node from a variable-size set of internal nodes per tree, perform structural operations on the heap-encoded tree, and count merge possibilities (a recursive operation per Pratola's Listing 1). None of these vectorize as cleanly as grow/prune (which has a fixed structural operation: split-this-leaf OR merge-these-two-children with known shape). Is `vmap` over rotation moves across trees actually viable, or do we need `lax.scan` and lose the Stage-1 parallel-proposals optimization?

**5. `lax.cond` inside `vmap`-of-`scan`.** I claim `lax.cond` skips unused branch compute. Inside `vmap'd` `scan`, both branches compile but XLA SHOULD only execute the chosen branch per element. Is this actually true for our access pattern, or does XLA effectively run both branches because of the vmap's batched control flow? Verify against bartz-ref's existing `lax.cond` usage (they have `lax.cond` in their step.py).

**6. Per-leaf gamma restriction.** I propose restricting v1 to `per_leaf_gamma=False`. But the recent `gpu-hurdle-parallel-lml` change set `per_leaf_gamma=False` as default precisely because it's faster + matches cov90. Is restricting rotation to this path a real limitation, or moot? Check what fraction of usage would actually want NG severity.

**7. Test sufficiency.** Are the tests I proposed sufficient? What's a stronger statistical test — e.g., posterior moment match against a Gibbs-style reference on a tiny problem? Reverse-engineered detailed-balance test on a 4-node tree?

**8. Risk of cov90 not moving.** Pratola's 53→96% gain was on σ²=0.1, n=5000 with deep tree structure. Our hurdle BCF at large n is high-SNR-equivalent but the failure mode might NOT be the same "stuck-on-tree-structure" Pratola diagnosed. If rotation gives only 0.65 → 0.70 cov90, was this worth the implementation effort? What's a sensible pre-registered success criterion? Could we run a cheap diagnostic FIRST (e.g., measure tree-topology hash distribution across chains/iters with current sampler) to see if Pratola's "stuck on one tree structure" diagnosis even applies to us?

**9. Cheaper alternative we might be missing.** Pratola's **perturb-within-change-of-variable** (his §3.1) doesn't change tree dimensionality and could be added with much less mechanism than full rotation. Could we implement that FIRST as a cheaper falsification test? If perturb-CV gives cov90 a meaningful bump, we know proposal design IS the lever, and we can then commit to the heavier rotation work with more confidence. If perturb-CV doesn't help, that's evidence rotation might not either, saving us weeks of work.

**10. Architecture compatibility with recent refactor.** The shipped `gpu-hurdle-parallel-lml` work hoisted likelihood factors into Stage-1 parallel pre-compute (`_precompute_likelihood_terms_hurdle`). The `prelkv` factors assume grow/prune move structure — specifically `move.left`, `move.right`, `move.node` indices into the heap. Rotation breaks this assumption (rotation affects more than 3 leaves; the "move" isn't characterized by 3 heap indices). How invasive is the dispatch? Does rotation require disabling the prelkv pre-compute (regressing grow/prune perf) or can it cleanly co-exist? Read `_hurdle_step_forest` carefully on this point.

---

## Output format requested

Write a focused design review document (≤2000 words) covering:

1. **TL;DR verdict.** Should this design proceed as-specified, proceed with modifications, or be redesigned?
2. **For each of the 10 challenges above**: your critique, grounded in the codebase or Pratola paper. Use `<file>:<line>` style references where helpful.
3. **Risks I haven't flagged.** What design risks should I be worried about that I didn't enumerate above?
4. **A concrete recommended ordering.** If you'd restructure the work (e.g., do perturb-CV first, then rotation), say so with explicit rationale.
5. **Falsification design.** What's the minimum experiment that would tell us whether to invest in full rotation vs. give up on proposal-design as a fix?

Do NOT write code. This is a review of a design, not an implementation. Output should be plain markdown.
