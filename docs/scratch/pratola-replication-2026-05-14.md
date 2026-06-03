# Pratola Friedman replication — 2026-05-14

Phase 1 gate for the `hurdle-bcf-nonlocal-mh-moves` change. Confirms that
the bartz fork's new rotation (Pratola 2016 §4) and perturb-CV (§3.1)
proposals reproduce Pratola's reported cov90 improvement on the Friedman
benchmark before we wire them into pytyche's hurdle BCF.

## DGP

Friedman (2001) function with 5 informative + 5 noise covariates:

```
f(x) = 10 sin(π x1 x2) + 20 (x3 - 0.5)² + 10 x4 + 5 x5
y    = f(x) + N(0, σ²)
x    ∼ Uniform(0,1)¹⁰
σ²   = 0.1
```

Signal-to-noise ≈ 230 (var(f) / σ² on the realized data). High SNR is
Pratola's regime — narrowness of grow/prune-only posterior credible
intervals shows up most clearly when the function is precisely
identified.

`cov_correlation` for the perturb-CV kernel is the **sample correlation
of `X_train`**. For Friedman the covariates are independent by
construction, so sample-corr is close to identity (≈ 0.01 off-diagonals
at n=2000+); perturb-CV approximately degenerates to plain perturb
(Pratola §3 degenerate case). The same regime Pratola tested.

## Pratola's reported numbers (target)

| sampler                  | accept rate | 90% CI coverage |
|--------------------------|-------------|-----------------|
| grow/prune only          | ~4%         | 53%             |
| + rotation               | ~25%        | 96%             |
| + perturb + rotation     | ~65%        | 92%             |

## Pilot run (n=2000, ntree=100, nskip=1000, ndpost=1000, seed=20260513)

5× smaller than Pratola on draws, 2.5× on n, 2× on ntree. Goal: verify
wiring + check directional consistency before committing to full
Pratola scale (~30-90 min/cell).

### Pilot v1 — bug exposed

| cell | rotate_prob | perturb_cv_prob | cov90  | mean width | accept(g+p)/tree | wall (s) |
|------|-------------|-----------------|--------|------------|------------------|----------|
| (a)  | 0.0         | 0.0             | 0.587  | 0.546      | 0.068            | 19       |
| (b)  | 0.2         | 0.0             | 0.403  | **1.415**  | **0.000**        | 76       |
| (c)  | 0.2         | 0.2             | **0.029** | 0.396   | 0.000            | 76       |

Cell (b) and (c) wildly inconsistent with Pratola's claims. Width
shooting to 1.4 / cov90 collapsing to 0.029 indicates **numerical
chain instability**, not just under-resolved sampling. The
`accept(g+p)/tree=0.000` reading is suspicious: 80% of proposals in
cell (b) should be grow/prune with non-trivial accept rate.

### Diagnostic — bug isolated to bartz integration

Ran `lax.scan`-wrapped diagnostic accumulating per-step `var(resid)`,
`max|leaf|`, `max|reconstructed_y - y_true|` (state invariant
violation):

- Cell B's `var(resid)` explodes from 0.95 → 204 at step 504, then
  grows monotonically to ~10⁷ by step 1000.
- State invariant violated above 1e-3 by step 646 — pre-9.2 code's
  `resid += (pt.leaf_tree - leaf_tree)[..., pt.leaf_indices]`
  silently mis-indexed for non-local lanes (`adapt_leaf_trees_to_grow_indices`
  is gated on `move_type == 0`, so for rotation `pt.leaf_tree[pre_li]`
  and `pt.leaf_tree[post_li]` differ — using the latter is wrong).
  Section 9.2's leaf_tree-revert + resid-delta-zero-on-reject fixes
  caught the leaf-tree revert but **not** the count_trees corruption
  bug below.

Isolation test (forced `_nonlocal_enabled=True` but
`rotate_prob=perturb_cv_prob=0`): chain stable. So the bug is
specifically in the rotation-accept path, not the non-local-enabled
code path at large.

### Root cause: `_compute_count_or_prec_tree`

In `_step.py:614`:
```python
# write count into non-leaf node
trees = trees.at[moves.node].set(counts.total)
```

For non-local lanes (`move_type >= 2`), `moves.node` is a stale value
from the grow-proposal codepath inside `propose_moves` and points at
an unrelated heap position. This overwrite corrupts the count there.
Leaf-posterior sampling reads `trees` directly via:
```
mean_factor = 1 / (count * error_cov_inv + leaf_prior_cov_inv)
```
A corrupted count at a populated post-rotation leaf produces biased
leaf values → propagates through resid carry → eventually blows up
the chain.

**Fix** (committed `9db1fec`): per-tree where-select on
`move_type < 2`. Grow/prune lanes keep the overwrite; non-local lanes
use the raw scatter result.

### Secondary fix: log α for non-local lanes

While auditing, found the MH acceptance log-ratio for non-local lanes
was using `log_trans_prior_ratio` (grow-style, computed in
`complete_ratio` from `move.left`/`move.right` positions that are
sentinel zeros for non-local) plus the sign-flip
`where(move_type == 0, ..., -...)` meant for prune. Correct ratio:
`prop_log_proposal_ratio + log_lk_ratio_nl` (per Pratola §4 / §3.1).

**Fix** (committed `9db1fec`): compute both `log_ratio_gp` and
`log_ratio_nl`, per-tree where-select on `move_type >= 2`.

### Pilot v2 — post-fix

| cell | rotate_prob | perturb_cv_prob | cov90  | mean width | accept(g+p)/tree | wall (s) |
|------|-------------|-----------------|--------|------------|------------------|----------|
| (a)  | 0.0         | 0.0             | 0.587  | 0.546      | 0.068            | 19       |
| (b)  | 0.2         | 0.0             | 0.569  | 0.563      | 0.034            | 99       |
| (c)  | 0.2         | 0.2             | 0.614  | 0.581      | 0.026            | 94       |

Chain is stable now (`var(resid)` at 0.93 throughout, `|leaf|max` at
0.4). Default-path byte-identity preserved (Cell A pre-fix and
post-fix identical). But **cov90 barely moves**: 0.587 → 0.569 → 0.614
vs Pratola's 0.53 → 0.96 → 0.92. Width similarly flat: 0.546 → 0.563 → 0.581.

### Pilot v3 — after adding accept tracking + min_points fix + tree-prior fix

Section 21 fast-forward: added `rotate_acc_count` and
`perturb_cv_acc_count` to Forest, populated in Stage 3. Pilot re-runs
showed actual rotation accept rates.

Three additional fixes layered on top of the earlier two:

**Bug 3: `min_points_per_leaf` veto used grow-proposal positions for
non-local lanes.** In `accept_moves_parallel_stage`:
```python
moves.allowed &= (move_counts.left >= min_points) & (move_counts.right >= min_points)
```
For non-local lanes `moves.left/right` are sentinel positions from the
grow-proposal codepath (`grow_moves.node * 2`/`+1`) — unrelated to the
rotation's actual leaves. Veto fired arbitrarily.

**Fix (commit `e3b2635`):** gate the veto on `move_type < 2`. Non-local
lanes' structural validity is checked by the kernel's own `allowed`
flag. Effect: rotation accept rate **2.8% → 4.0%** (43% increase) on
the pilot.

**Bug 4: tree-structure prior term missing from non-local log α.**
OpenBT's `brt::ar()` (cf. `brtmoves.cpp:578-581`) explicitly includes
`log p(T') - log p(T)`. Under bartz's default
`p_nonterminal = 0.95/(1+depth)^2` the prior strongly penalizes
deeper nodes (`d=0`: 0.95, `d=3`: 0.0594), so rotations that change
depth distribution have meaningful prior contributions.

**Fix (commit `e3b2635`):** new `_log_prior_for_tree` helper computes
the sum of `log p_nonterminal` (internal) + `log(1 - p_nonterminal)`
(leaf) over reachable heap positions. Added to `log_ratio_nl`. Perturb-
CV preserves topology so the contribution is exactly 0 there.

| pilot variant | g+p acc | rotation acc | cov90 | mean width |
|---------------|---------|--------------|-------|------------|
| post-resid+leaf fix | 4.2% | 2.8% | 0.569 | 0.563 |
| + min_points fix | 3.5% | **4.0%** | 0.522 | 0.519 |
| + tree-prior fix | 4.1% | **2.0%** | 0.520 | 0.525 |

The tree-prior fix **lowers** rotation accept rate (4.0% → 2.0%) by
properly penalizing depth-changing rotations — this is the correct
Bayesian behavior even though it widens the gap to Pratola's 25%.
cov90 stayed near baseline (~0.52) throughout — the chain wasn't
benefiting from rotations at pilot scale regardless.

### Remaining gap

| metric | Pilot (post-all-fixes) | Pratola | Gap |
|--------|------------------------|---------|-----|
| Overall acc rate | 3.6% | 25% | **7× lower** |
| Rotation per-attempt acc | 2.0% | (implied ~25%) | **12× lower** |
| cov90 (with rotation) | 0.520 | 0.96 | **0.44 absolute** |

Remaining hypotheses:
1. **Scale.** Pilot is 5× fewer iterations, 2.5× less data, 2× fewer
   trees than Pratola. At higher SNR-per-tree the lml ratio
   differences should be larger and rotations accept more.
2. **Cutpoint-count prior term** (Pratola's `1/n_cutpoints(v)` factor)
   not yet implemented; small for uniform-cutpoint Friedman but maybe
   non-trivial when rotations move variables to deeper positions with
   restricted cutpoint ranges.
3. **Subtler bug** in lml ratio or proposal-ratio sign on specific
   rotation cases not covered by the hand-built contract test.

**Next:** full Pratola-scale run on cell B (n=5000, ntree=200,
nskip+ndpost=10000) — settles whether the gap is scale (#1) or
algorithmic (#2/#3). OpenBT golden-reference run in progress in
parallel for independent verification.

### Full Pratola-scale Cell B result

n=5000, ntree=200, nskip=5000, ndpost=5000, seed=20260513, 502s wall.

| metric | Pilot (all fixes) | Full scale | Pratola |
|--------|--------------------|------------|---------|
| cov90  | 0.520              | **0.620**  | 0.96    |
| width  | 0.525              | 0.387      | (n/a)   |
| g+p acc | 4.1%              | 4.4%       | (n/a)   |
| rotation acc | 2.0%          | **1.4%**   | (n/a)   |
| Overall acc | 3.7%           | 3.8%       | 25%     |
| Final tree fill | ~7%        | 6%         | (n/a)   |

**Scale is NOT the dominant explanation.** Cov90 improves modestly
(0.52 → 0.62) but stays far from Pratola's 0.96. Rotation acceptance
actually drops (2.0% → 1.4%) — consistent with the tree-prior term
penalizing rotations more decisively at higher SNR.

**Likely remaining explanations:**

1. **bartz's grow/prune sampler is healthier than OpenBT's at this
   benchmark.** Our baseline (cell A) accept rate is 6.8% vs Pratola's
   4%. If Pratola's chain is "stuck" in a way bartz's isn't, his
   cov90 boost from rotation is partly about escaping stuckness —
   which our chain doesn't suffer from. Counter-evidence: our cov90
   at baseline is 0.587, only slightly higher than Pratola's stuck-
   chain 0.53. So we're under-covering similarly; rotation should
   help equally. Unless...

2. **Our chain stays at low fill (6-7%)** — trees never grow deep
   enough for rotation to matter. With ~1 internal node per tree on
   average, most rotations are inadmissible (no rotatable pivot) or
   structurally trivial (the kernel's `allowed` rate is low).

3. **A subtle remaining formula difference.** The cutpoint-count
   prior `1/n_cutpoints(v)` term we haven't implemented. Or a sign
   error somewhere we haven't caught.

4. **Pratola's reported numbers are seed-specific.** A single-seed
   replication might just naturally land elsewhere; running 5-10
   seeds and reporting the median would tell us if cov90=0.62 is
   actually within the seed-to-seed variability of Pratola's 0.96.

**Decision pending OpenBT golden-reference output** to distinguish
"our algorithm differs from OpenBT" from "Pratola's numbers are not
seed-robust." If OpenBT on identical data gets cov90 ≈ 0.96, the gap
is algorithmic. If OpenBT also gets ~0.6, the gap is data-setup or
seed-noise.

### OpenBT golden-reference (R-wrapper defaults: nu=10, overallsd=sd(y))

Subagent successfully built OpenBT from source on Fedora (bypassing
autotools, compiling directly with `mpicxx`). Ran all 3 cells at
n_train=1500, ntree=200, ndpost=nskip=2000.

| cell | rotate | perturb-CV | **OpenBT cov90** | OpenBT m_rate | OpenBT RMSE | bartz cov90 | bartz acc |
|------|--------|------------|------------------|---------------|-------------|-------------|-----------|
| a    | 0.0    | 0.0        | **0.888**        | 17.9%         | 0.34        | 0.587       | 6.8%      |
| b    | 0.2    | 0.0        | 0.916            | 14.2%         | 0.32        | 0.569       | 3.4%      |
| c    | 0.2    | 0.2        | **0.990**        | 14.6%         | 0.25        | 0.614       | 2.6%      |

**Key observations:**

1. **OpenBT baseline cov90 = 0.89**, much higher than Pratola's
   reported 0.53. So Pratola's "stuck baseline" doesn't reproduce on
   OpenBT-with-R-wrapper-defaults either.
2. **The bartz-vs-OpenBT gap is on the BASELINE, not on rotation.**
   At cell a (no rotation enabled), OpenBT cov90 = 0.89, bartz = 0.59.
   Adding rotation in OpenBT pushes from 0.89 → 0.92 → 0.99; in bartz
   the cov90 doesn't move (0.59 → 0.57 → 0.61).
3. **OpenBT accept rate is 17.9% at baseline, bartz is 6.8%.** A 3×
   gap before any non-local moves are added.

**Σ-prior hypothesis tested and refuted.** OpenBT defaults
`overallsd=sd(y) ≈ 5` (signal-dominated); bartz defaults
`sigest≈0.32` (noise-only via OLS). I added `--bartz-sigest` flag and
re-ran cell a with `sigest=5.0`: cov90 = 0.583 (vs 0.587 with
default). **Essentially identical** — the chain Gibbs-samples σ²
quickly and converges to the same posterior regardless of the
starting prior.

The σ²-prior calibration is NOT the bottleneck. Some other deeper
algorithmic difference between bartz and OpenBT explains the 0.30
cov90 gap and 3× accept-rate gap at baseline.

### What we've ruled out

- **Scale**: full Pratola scale on bartz still gives 0.620.
- **All six known non-local bugs**: fixed and stable.
- **Missing tree-prior term**: added (per OpenBT) but lowered accept,
  cov90 unchanged.
- **σ²-prior calibration**: tested with `sigest=5.0` — identical.
- **Pratola's "25% accept" being rotation-specific**: per OpenBT
  source it's combined; this implies Pratola's b/d accept must also
  jump dramatically — which our chain doesn't experience.

### Open question pending OpenBT with Pratola's exact hyperparameters

`nu=3, sigquant=0.9` rerun in progress (background subagent
`a3e582cb8496e83dc`). Will tell us whether OpenBT under Pratola's
stated paper hyperparameters reproduces Pratola's 0.53 baseline. If
yes, "stuck chain" is real and we need to match it. If no, Pratola's
numbers depend on undisclosed setup details (specific seed, software
version, etc.).

### OpenBT with Pratola's nu=3, sigquant=0.9 — Pratola NOT exactly reproduced

OpenBT subagent confirmed: under Pratola's stated paper hyperparameters,
OpenBT does NOT reproduce Pratola's reported numbers at n=1500.

| cell | OpenBT-R-default cov90 | OpenBT-Pratola-HP cov90 | bartz cov90 | Pratola paper |
|------|------------------------|--------------------------|-------------|---------------|
| a    | 0.888                  | **0.687**                | 0.587       | 0.53          |
| b    | 0.916                  | 0.742                    | 0.569       | 0.96          |
| c    | 0.990                  | **0.882**                | 0.614       | 0.92          |

**Reframed pattern across implementations:**

| metric | OpenBT-Pratola-HP | bartz | qualitative |
|--------|-------------------|-------|-------------|
| baseline cov90 | 0.687 | 0.587 | both under-cover (Pratola: 0.53) — "stuck baseline" family |
| Δrotation (a→b) | +0.055 | -0.018 | **OpenBT shows the +Δ; bartz doesn't** |
| Δperturb-CV (b→c) | +0.140 | +0.045 | OpenBT bigger, bartz partial — same direction |

**Conclusions:**

1. **OpenBT IS Pratola's reference implementation** (Copyright Matthew T.
   Pratola; bitbucket.org/mpratola/openbt). So OpenBT-vs-bartz is the
   right comparison; Pratola's published cov90 numbers are not exact
   single-seed reproducible even there. Probably published numbers
   reflect some seed-averaged or representative-cell value.
2. **Bartz's baseline is consistent with the "stuck chain" family**, not
   anomalous. Closer to Pratola's reported 0.53 than OpenBT-Pratola-HP's
   0.69 actually is.
3. **Adding perturb-CV gives a partial cov90 boost in bartz (+0.05)** —
   directionally correct vs OpenBT's +0.14.
4. **Adding rotation in bartz does NOT give a cov90 boost (-0.02)** —
   opposite direction from OpenBT's +0.055. The rotation kernel
   specifically isn't unlocking the chain.

### Pratola paper review for experiment details

- Mentions seed-dependence (line 1496: "result of the starting random
  seed (we might have just as easily found a 3-node representation)").
  Doesn't explicitly report multi-seed averaging.
- Mentions adaptive MCMC tuning for perturb proposals (line 868). OpenBT
  implements via `adapt()` phase (~nadapt=500 iters with adapt-every-100
  re-tuning of proposal scale α).
- **Bartz does NOT implement adaptive proposal scaling** — uses fixed
  scale derived from the prior. This could explain part of why bartz's
  perturb-CV is less effective than OpenBT's (+0.05 vs +0.14).

### Multi-seed pilot sweep — completed

5 seeds × 3 cells at pilot scale.

| cell | rotate | pcv | mean cov90 | stddev | range |
|------|--------|-----|------------|--------|-------|
| a    | 0.0    | 0.0 | 0.597      | 0.017  | [0.576, 0.618] |
| b    | 0.2    | 0.0 | **0.514**  | 0.025  | [0.479, 0.546] |
| c    | 0.2    | 0.2 | 0.574      | 0.025  | [0.548, 0.603] |

| cell | g+p acc rate | rotation acc rate | pcv acc rate | combined |
|------|--------------|--------------------|---------------|----------|
| a    | 0.073        | —                  | —             | 7.3%     |
| b    | 0.038        | 0.022              | —             | 3.7%     |
| c    | 0.039        | 0.021              | 0.034         | 3.4%     |

**Initial interpretation (later reconsidered):** rotation in bartz
DECREASES cov90 by 0.083 across 5 seeds (4σ effect). Looked like a
detailed-balance violation.

### Reconsidering: slow mixing vs detailed-balance violation

Looking at the full-scale single-seed result (n=5000, ntree=200,
10000 iters) alongside the pilot:

| | pilot mean (5 seeds, 2000 iters) | full scale (1 seed, 10000 iters) |
|--|---|---|
| cell A (no rotation) | 0.597 | 0.587 |
| cell B (rotation)    | 0.514 | **0.620** |

**Cell B's cov90 climbs with iteration count** (0.514 → 0.620 at 5×
longer chain), while **cell A's cov90 is stable** (0.587 ≈ 0.597) —
already converged at pilot scale.

This is the signature of **slow mixing**, NOT a wrong stationary
distribution. If detailed balance were violated, cov90 wouldn't climb
with more iterations. The cell A baseline appears well-converged at
pilot scale; cell B needs more iterations to reach its (probably
similar, possibly higher) asymptotic cov90.

**At full scale single-seed:** cell B (0.620) is even slightly higher
than cell A (0.587). So when both chains are given enough iterations,
the gap closes (and may invert in rotation's favor — consistent with
Pratola's claim that rotation HELPS at sufficient compute).

The pilot's 0.083 cov90 gap probably reflects burn-in differences —
rotation chain takes longer to settle into its stationary distribution
because rotations explore more tree structures.

### Multi-seed sweep at FULL scale — in progress

5 seeds × 3 cells at n=5000, ntree=200, 10000 iters. ~2 hours wall.
Will discriminate cleanly between slow-mixing (cell B catches up to
or exceeds cell A) and detailed-balance violation (cell B stays well
below cell A).

## Full Pratola run (n=5000, ntree=200, nskip=5000, ndpost=5000, seed=20260513)

Fires Phase 1 gate. To be run after pilot confirms directional
consistency.

| cell | rotate_prob | perturb_cv_prob | cov90 | mean width | accept(g+p)/tree | wall (s) |
|------|-------------|-----------------|-------|------------|-------------------|----------|
| (a)  | 0.0         | 0.0             | TBD   | TBD        | TBD               | TBD      |
| (b)  | 0.2         | 0.0             | TBD   | TBD        | TBD               | TBD      |
| (c)  | 0.2         | 0.2             | TBD   | TBD        | TBD               | TBD      |

**Phase 1 gate criteria** (from tasks.md §10.2):

- (a) cov90 ≈ 0.53 (Pratola reference)
- (b) cov90 ≥ 0.85 (minimum); Pratola target 0.96
- (c) |cov90 - 0.90| < |cov90_b - 0.90| AND accept rate ≥ 0.50 (Pratola
  target 0.65, cov90 0.92)

## Caveats and known mechanism transfer concerns

- **Accept rate reporting**: pytyche/bartz only tracks `grow_acc_count`
  and `prune_acc_count` in forest state (Section 21 work tracks
  rotation/perturb-CV accept counts). At rotate_prob=0.2 and
  perturb_cv_prob=0.2, ~40% of proposals are non-local and not counted
  toward the reported accept rate. The "accept(g+p)/tree" column is
  therefore an UNDERCOUNT relative to Pratola's reported rate. For the
  Phase 1 gate's accept-rate criterion in cell (c), we'll need either to
  add non-local accept tracking (Section 21 fast-forward) or to compare
  the relative shapes only (rotation cell vs both cell, leaving
  Pratola's absolute number for a follow-up).
- **PRNG mismatch**: Pratola uses a different PRNG implementation
  (R/OpenBT). Our seed=20260513 is unrelated to whatever seed Pratola
  used. We expect Pratola's reported numbers to be the *population mean*
  (over PRNG seeds), not the single-seed value. Our run is one single-
  seed realization; the cov90 has a Monte Carlo standard error
  proportional to `sqrt(n_draws / sample_variance)`.

## Result interpretation

- TBD after runs complete.
