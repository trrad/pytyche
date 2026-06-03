# Pratola §4 rotation — term-by-term audit, bartz vs OpenBT

## Why this audit

Phase B diagnostic (2026-05-14) ruled out the "tighter intervals" hypothesis:

| metric | cell A (no rot) | cell B (rot) | Δ |
|---|---|---|---|
| σ̂ stationary mean | 0.331 | 0.351 | **+0.020** |
| mean \|posterior bias\| | 0.211 | 0.224 | **+0.013** |
| mean 90% width | 0.597 | 0.613 | +0.016 |
| cov90 | 0.740 | 0.717 | **−0.023** |
| \|bias\|/half-width (out-of-CI) | 1.39 | 1.41 | ~same |

Intervals are slightly **wider** under rotation (σ ↑, width ↑), not narrower. cov90 drops
because the posterior mean is **more biased** away from truth under rotation. Bartz's
rotation steers the chain toward tree configurations that fit the data worse on average.

This points at **biased exploration**: which rotations get accepted differs systematically
between bartz and the reference (OpenBT and the Pratola paper).

## Reference sources cross-referenced

- **Pratola 2016 §4** at `/var/home/tim/projects/openbt/docs/pratola-2016.txt:983-1304` (rotation proposal definition + MH ratio derivation, Listing 1 / Listing 2 / Appendix C).
- **OpenBT `brt::rot`** at `/var/home/tim/projects/openbt/src/brtmoves.cpp:305-596` (Pratola's own implementation).
- **OpenBT `mergecount`** at `/var/home/tim/projects/openbt/src/brtfuns.cpp:895-963`.
- **bartz `_rotate_general_path`** at `bartz/src/bartz/mcmcstep/_rotate.py:988-1185`.
- **bartz `_log_prior_for_tree`** at `bartz/src/bartz/mcmcstep/_step.py:1770-1830`.
- **bartz log α assembly** at `bartz/src/bartz/mcmcstep/_step.py:1336-1369`.

## Pratola §4.2 equation (4) — the MH ratio

```
α = min(1, π(T') · pr(T') · p1s · p2s · L(T')
       / [π(T) · pr(T) · p1m · p2m · L(T)])
```

Decomposing the log:

```
log α = log π(T') − log π(T)                            (prior ratio)
      + log pr(T') − log pr(T)                          (rotation-node prob ratio)
      + log p1s + log p2s − log p1m − log p2m           (merge-prob ratio)
      + log L(T') − log L(T)                            (lml ratio)
```

Where each tree-level prior is a product over the tree's nodes:

```
π(T) = ∏_internal_nodes [p_nt(depth) · (1/n_goodvars(node)) · (1/n_cutpoints(node, v_node))]
     · ∏_terminal_nodes [(1 − p_nt(depth))]
```

with `p_nt(d) = α / (1 + d)^β` under the BART depth-decreasing prior.

## Per-term comparison

### Term 1 — prior `log π(T') − log π(T)`

**Pratola §4.2** (line 1255-1259, 1188-1194 for derivation): full BART tree prior,
including the per-internal-node uniform priors over admissible variables AND admissible
cutpoints.

**OpenBT `brt::rot`** (brtmoves.cpp:495-527): includes all three factors per internal
node — `p_nt(depth)`, `1/n_goodvars(node)`, `1/n_cutpoints(node, v_node)` — and
`(1 − p_nt(depth))` per terminal. Computed over the **subtree below the rotation pivot
parent only** (line 495 comment: "the subtree where the rotation occured").

**Bartz `_log_prior_for_tree`** (_step.py:1770-1830): includes ONLY `log(p_propose_grow[k])`
per reachable internal node and `log(1 − p_propose_grow[k])` per reachable leaf. The
`1/n_goodvars × 1/n_cutpoints` factors are **NOT computed**.

The relevant comment at _step.py:1342-1344 acknowledges the gap:

> ```
> # Variable-prior contributions (under non-uniform log_s)
> # are a follow-up — for uniform priors (the Pratola Friedman case)
> # the proposal-ratio term is the complete acceptance log-ratio.
> ```

**This reasoning is incorrect.** Even with uniform variable prior `log_s` (i.e., all
variables equally a priori), the `1/n_goodvars × 1/n_cutpoints` factor is
**structurally position-dependent**:

- `n_goodvars(node)` depends on which variables have admissible (i.e., non-empty)
  cutpoint ranges given the ancestor splits, not on `log_s`.
- `n_cutpoints(node, v)` depends on the ancestor-constrained range of `v`, not on
  `log_s` or the cutpoint prior weights.

For **grow** moves these factors cancel between the transition ratio
`P(T → T')` (which picks a variable uniformly with `prob = 1/n_goodvars` and a
cutpoint uniformly with `prob = 1/n_cutpoints`) and the prior. Bartz's
`compute_partial_ratio` (`_moves.py:848-849`) documents exactly this cancellation:

> ```
> # the two ratios also contain factors num_available_split *
> # num_available_var * s[var], but they cancel out
> ```

For **rotation**, this cancellation does NOT happen. The rotation kernel does not
sample fresh (variable, cutpoint) values — the (v, c) of each internal node in
T' is inherited from the rotated subtree of T. So the transition ratio does not
contain the `n_goodvars × n_cutpoints` factor, leaving the prior ratio uncancelled.

**Bartz is missing one factor of the prior ratio for rotation.**

### Term 2 — rotation-node prob `log pr(T') − log pr(T)`

**Pratola** (line 1257-1267): `pr(T) = 1/(|T|−1)` where `|T|−1` is the number of
internal non-root nodes. `pr(T') = 1/(|T'|−1)` or `2/(|T'|−1)` per the
`twowaystoinvert` flag.

**OpenBT** (brtmoves.cpp:529, 535-538):
```cpp
Qold_to_new = 1.0 / rnodes.size();           // |T|−1
if (!twowaystoinvert)
    Qnew_to_old = 1.0 / rnodes.size();        // 1 / |T'|−1
else
    Qnew_to_old = 2.0 / rnodes.size();        // 2 / |T'|−1
```
Matches Pratola.

**Bartz** (_rotate.py:1173-1177):
```python
multiplicity = jnp.where(twoways, 2.0, 1.0)
log_ratio = (
    jnp.log(multiplicity)
    + jnp.log(jnp.maximum(n_rot_T, 1))
    - jnp.log(jnp.maximum(n_rot_Tp, 1))
    ...
)
```
which is `log(mult) + log(n_rot_T) − log(n_rot_Tp) = log(pr(T')/pr(T))`. ✓ Matches
Pratola and OpenBT.

### Term 3 — merge-prob ratio `log p1s + log p2s − log p1m − log p2m`

**Pratola** (line 1268-1298): `p_im = 1/(n_im + 1{n_im=0} + 1)` if mergeable,
`1/2` if both leaves, `1` otherwise. `p_is` follows the same formula for the
inverse direction.

**OpenBT** (brtmoves.cpp:386-406, 454-474): `pm_i = 1/nwm_i`, `ps_i = 1/nws_i`,
where `mergecount` returns:
- `n+1` for non-leaf cases (the `+1` is the trivial merge)
- `2` for the both-leaves case

Equivalent to Pratola's formula. ✓

**Bartz** (_rotate.py:1178-1181):
```python
log_ratio = (
    ...
    − jnp.log(nws_1) − jnp.log(nws_2)
    + jnp.log(nwm_1) + jnp.log(nwm_2)
)
```

which is `log(ps_1) + log(ps_2) − log(pm_1) − log(pm_2)` after the `1/n` inversion.
Sign convention matches both Pratola and OpenBT. ✓

### Term 4 — likelihood ratio `log L(T') − log L(T)`

**Pratola** (line 1171-1175): the integrated lml is summed over the terminal nodes in
the affected subtree (below the rotation pivot's parent). Other terminals are
unaffected and cancel.

**OpenBT** (brtmoves.cpp:540-571): `subsuff(rotp->p, ...)` gets sufficient statistics
for the subtree below `rotp->p`, then `lm(s)` is the Normal-Normal conjugate per-leaf
log marginal (mbrt.cpp:73-81), summed over those leaves. Auto-rejects if any new leaf
has fewer than `minperbot` observations.

**Bartz** (_step.py:1313-1324 + _step.py:1692-1768 `_full_recompute_log_lk_ratio_uv`):
recomputes the lml ratio from scratch using post-move leaf indices and the same
per-leaf Normal-Normal log marginal formula. Verified against the closed-form grow
calculation by `test_full_recompute_matches_grow_closed_form`
(_step_nonlocal.py:541-636). Verified against a hand-computed numpy reference by
`test_rotation_log_lk_ratio_matches_hand_calc` (_step_nonlocal.py:638-764). ✓

Note: bartz does NOT restrict the lml to the affected subtree — it recomputes over
all leaves of the (full) tree. The unaffected leaves contribute zero to the ratio
because their pre/post per-leaf-stats are identical (same residual sums, same
counts). The result is numerically equivalent to OpenBT's affected-subtree-only
computation, just more wasteful.

## Summary of findings

| term | Pratola | OpenBT | bartz | match? |
|---|---|---|---|---|
| 1 — tree prior (depth) | `p_nt(d)`, `(1−p_nt(d))` | ✓ | ✓ | ✓ |
| 1 — tree prior (n_goodvars) | `1/n_goodvars` per internal | ✓ | **MISSING** | ✗ |
| 1 — tree prior (n_cutpoints) | `1/n_cutpoints` per internal | ✓ | **MISSING** | ✗ |
| 2 — rotation-node prob | `1/(|T|−1)`, mult on twoways | ✓ | ✓ | ✓ |
| 3 — merge-prob ratio | `1/(n+1)` etc | ✓ | ✓ | ✓ |
| 4 — lml ratio | sum over affected leaves | ✓ | full-recompute (equivalent) | ✓ |

**One root cause located:** bartz's `_log_prior_for_tree` omits the per-internal-node
`1/n_goodvars × 1/n_cutpoints` factor. This factor does NOT cancel for rotation moves
because the rotation does not propose fresh (variable, cutpoint) values — it inherits
them from the moved subtree, and the post-rotation positions of those (v, c) rules
have different ancestor constraints, hence different `n_goodvars` and `n_cutpoints`.

## Expected direction of bias

A rotation that moves an internal rule from a less-constrained position (shallow,
many goodvars, many cutpoints) to a more-constrained position (deep, fewer goodvars,
fewer cutpoints) has:

- OpenBT prior ratio < 1 (T' has a smaller `(v, c)` admissibility set at that node)
- → OpenBT's `log α` lower → rotation rejected more often
- Bartz prior ratio (missing the n_goodvars × n_cutpoints terms) treats the rotation
  as having SAME prior cost in both directions
- → Bartz's `log α` is higher than it should be → bartz **accepts these rotations
  that OpenBT correctly rejects**.

Net effect: bartz drifts toward tree configurations that place rules at
over-constrained positions, where the (v, c) choice is non-uniform-from-prior in a
way the chain doesn't penalize. These rules don't necessarily fit the local
x-distribution as well as the unconstrained alternatives would, so the chain's
posterior mean drifts away from the optimal fit. **This is consistent with the
observed cov90 narrowing being driven by increased bias rather than tighter
intervals.**

## Secondary finding — perturb-CV (move_type 3)

`_perturb_cv.py:170-175` returns:

```python
log_ratio = log P(v_old | v_new) − log P(v_new | v_old)
          + log range_w(v_new)   − log range_w(v_old)
```

This is the **full Q ratio** for perturb-CV (variable part + cutpoint part).
Combined with `_log_prior_for_tree` returning 0 (topology unchanged), bartz's log α =
full Q + lml.

The correct formula is log α = Q + prior + lml. Under uniform cutpoint prior:
- prior cutpoint ratio = `1/n_cutpoints(v_new)` ÷ `1/n_cutpoints(v_old)` = `range_w(v_old) / range_w(v_new)` (variable changes the local admissible range)
- This exactly **cancels** the `range_w(v_new) / range_w(v_old)` factor in the Q ratio.
- So correct log α = `[log P(v_old|v_new) − log P(v_new|v_old)] + lml` = just the
  variable-selection part of Q.

Bartz includes the cutpoint Q factor but not the cutpoint prior factor — has an
extra `log range_w(v_new) − log range_w(v_old)` versus correct.

OpenBT `brt::pertcv` chgv branch (brtmoves.cpp:174):
```cpp
double alpha1 = (Uo-Lo+1.0) / (Un-Ln+1.0); //from prior for cutpoints
double alpha2 = alpha0 * alpha1 * exp(lmnew - lmold);
```

includes the cutpoint prior ratio but is missing the cutpoint Q ratio. Has an extra
`log range_w(v_old) − log range_w(v_new)` versus correct.

**Both implementations have a symmetric bug**, in opposite directions. Under
identity `cov_correlation` (the standard Pratola Friedman setup), variable selection
P(v_new | v_old) and P(v_old | v_new) are equal (both 1/n_admissible),
so α0 contributes 0 to log_ratio and the cutpoint factor is the entire non-zero
piece. Bartz's extra factor `log range_w(v_new) − log range_w(v_old)` becomes the
sole driver of perturb-CV acceptance under identity correlation.

## Action plan

1. **Implement** the `1/n_goodvars × 1/n_cutpoints` contribution in bartz's
   `_log_prior_for_tree`. This requires walking each internal node and computing
   the locally-admissible variable count and cutpoint count given ancestor splits
   — analogous to what `split_range` does, but counted rather than just the
   range endpoints. Apply to rotation acceptance only (grow/prune already cancel
   via the proposal ratio). This is the higher-impact fix.

2. **Decide** the right convention for the perturb-CV `range_w` factor:
   - Option A: drop bartz's `+ log range_w(v_new) − log range_w(v_old)`. log α
     reduces to `log P(v_old|v_new) − log P(v_new|v_old) + lml`. This treats the
     cutpoint prior and proposal as cancelling.
   - Option B: add a `log range_w(v_old) − log range_w(v_new)` prior contribution
     to the perturb-CV log α, which exactly cancels the existing Q factor and
     leaves the variable-selection-only result.

   Both give the same log α; option A is simpler.

3. **Verify** with a small Pratola Friedman pilot sweep (5 seeds × 3 cells × pilot
   scale) that bartz's cell B and cell C cov90 move toward / above bartz cell A
   (matching OpenBT's directional pattern). Compare to the existing run at
   `runs/pratola-friedman-2026-05-14-multiseed-full/`.

4. **Regression**: full bartz test suite stays green (target 262/2/2).

## Caveats

- I have NOT verified that OpenBT's chgv branch alpha1 vs the correct derivation
  is actually a bug in OpenBT — it's possible OpenBT's prior convention treats v
  and c as independent draws from their respective marginals, in which case
  alpha1 makes sense. Either way, bartz's perturb-CV log α does not match
  OpenBT's chgv log α numerically.
- The rotation prior fix (item 1 above) is the high-confidence finding.
  Perturb-CV (item 2) is more nuanced and may not move the cov90 needle.

## What the fixes accomplished (2026-05-14, after pilot sweeps)

Three real bugs were identified by the audit and the d3_24 deep dive; all three
landed with the bartz regression staying green:

1. **Same-var fast path structural bug** (`_rotate_same_var_path` in `_rotate.py`)
   — dropped pivot's right subtree (B) entirely when v_pivot == v_parent. Fixed
   by rewriting the fast path to match OpenBT's same-var simplification (lift A
   to parent.l, preserve newt at parent's other side with (B, sibling) as
   children). Caught by new `TestSameVarPreservesPivotRightSubtree` tests.

2. **Missing `1/n_goodvars × 1/n_cutpoints` prior term** (`_log_prior_for_tree`
   in `_step.py`) — bartz's BART structural prior only counted depth-based
   `p_nonterminal` contributions. Fixed by adding the per-internal-node
   admissibility factors (`-log(n_goodvars) - log(n_cutpoints(v_k))`). Affects
   rotation (where the factors don't cancel because rotation inherits (v, c) from
   the moved subtree) and perturb-CV (where they cancel against the kernel's
   range_w factor, reducing log α to just `[var Q ratio] + lml`).

3. (Originally enumerated as part of #2: the perturb-CV cancellation is now
   correctly handled by #2's prior fix interacting with the existing range_w
   factor in `_perturb_cv.py:170-175`.)

### Matched-config pilot sweep (5 seeds × 3 cells × n=2000, ntree=100, 1000 iters each)

| cell | pre-fix Δ from A | both-fixes Δ from A | OpenBT target Δ from A | gap closed |
|---|---|---|---|---|
| A (no rot) | 0.000 (sanity ✓) | 0.000 (sanity ✓) | 0.000 | — |
| B (rot) | **−0.083** | **−0.064** | **+0.055** | ~20% (0.020 of 0.138) |
| C (rot+pcv) | **−0.024** | **−0.049** | **+0.195** | none (medians unchanged; mean drop due to one outlier seed) |

The fixes are mathematically defensible and remove real bugs from the chain, but
they account for only a small fraction of bartz's cov90 deficit vs OpenBT. The
dominant driver of bartz's incorrect directional behavior on rotation/perturb-CV
remains unidentified.

## Hypotheses still open

The chain-level cov90 narrowing in bartz's rotation/perturb-CV is NOT mainly
caused by either of the bugs the term-by-term review surfaced. Remaining
candidates:

1. **Multi-way merge randomization protocol** (deferred from session 3). Bartz
   uses per-position PRNG keys; OpenBT uses sequential RNG. Both produce valid
   uniform samples from the merge alternatives — provably equivalent in
   distribution per the d3_5 xfail docstring. But the per-position protocol
   exposes specific merge configurations that OpenBT's protocol typically
   doesn't hit, and the chain-level behavior could differ if those rare
   configurations happen to bias acceptance.

2. **d3_24 same-var log_ratio residual (~log(6/5) ≈ 0.18)**. The structural
   surgery is now correct, but the same-var fast path's log_ratio assumes
   `pm=ps=1` (matching OpenBT's hardcoded fast-path values). The d3_24 xfail
   suggests this assumption is incomplete for fully-internal same-var
   topologies. Needs a careful derivation of the merge counts in same-var
   rotations where A or B have non-trivial substructure.

3. **σ² update / chain initialization difference**. Bartz uses `gbart`'s
   sigest convention; OpenBT may treat the initial σ² estimate, the σ² prior
   parameters, or the σ² Gibbs step subtly differently. Cell A matches at
   stationary, but the transient may be different — affecting which trees the
   chain finds during burn-in.

4. **Adaptive proposal scaling for perturb-CV** (Pratola §3.1, OpenBT
   `brt::adapt()`). OpenBT tunes the perturb-CV proposal scale α at adapt
   intervals to target ~25% acceptance. Bartz uses a fixed proposal range.
   This is a known omission noted in the original investigation plan as
   Phase E — could explain part of cell C's behavior.

5. **Some other algorithmic difference we haven't enumerated.**

## Suggested next step — case-by-case bartz vs OpenBT comparison

The term-by-term audit found two bugs but missed the dominant cause. Direct
side-by-side comparison on identical inputs is the next reasonable probe:

1. **C++ shim** that links against OpenBT's `brt::rot` and `brt::pertcv` and
   takes a JSON-encoded (var_tree, split_tree, X, y, RNG state, pivot) input
   and emits the post-move tree, log_ratio components, mergecounts, accept/
   reject decision.

2. **Bartz harness** that takes the same input and emits the same outputs.

3. **Sweep** small/medium fixtures (d=3, d=5 trees with non-trivial subtrees)
   and compare per-move outputs. Look for:
   - Structural differences in the rotated tree.
   - log_ratio component differences (split out into prior, proposal, lml).
   - Different accept/reject decisions on identical inputs (after fixing for
     RNG-protocol differences).

4. **Chain-level**: start both implementations from the same initial tree, run
   for K steps with logged RNG, compare tree state after each step. Identify
   the first divergence and trace back to its source.

This is more code but it's the unambiguous way to find what bartz is still
doing differently. Section 9 of the change is mathematically correct per
audit; the gap must be in either a non-obvious detail of the chain dynamics
or in a piece of the algorithm we haven't enumerated.
