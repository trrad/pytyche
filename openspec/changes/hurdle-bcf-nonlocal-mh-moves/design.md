## Context

BCF tau-forest credible intervals systematically undercover at large n. The
empirical state (`docs/scratch/bcf-coverage-session-2026-05-12.md`) ruled out
bias-correction levers — oracle per-leaf bias correction at 13 configs
*reduces* cov90, with every viable lever operating through posterior-width
inflation rather than bias reduction. The remaining mechanism-level candidate
is sampler under-exploration of structural tree topology modes and within-
topology rule modes — the failure mode Pratola (2016, *Bayesian Analysis*
11(3)) identified in BART.

Pratola introduces two new MH proposals as remedies:

- **§3.1 perturb-within-change-of-variable** ("perturb-CV"): a preconditioned
  within-topology proposal that mutates a single internal node's rule
  (variable and/or cutpoint) using an empirical-correlation-derived kernel
  on the covariate space (Pratola eq (3); full-sample correlations on
  raw X per §3.1 lines 974–975). Improves within-topology rule mixing.
- **§4 tree rotation**: a non-local structural proposal that swaps an
  internal node's rule with its parent's, prunes inadmissible subtrees, and
  bookkeeps merge-count combinatorics for detailed balance. Improves cross-
  topology mode mixing.

On the Friedman benchmark (m=200, n=5000, σ²=0.1, 5000+5000 iters) Pratola
reports:

| Sampler                     | Accept | cov90 | Distance from nominal |
|-----------------------------|-------:|------:|----------------------:|
| Grow/prune only             |   4%   | 0.53  | −0.37 (severe under)  |
| + Rotation                  |  25%   | 0.96  | +0.06 (over)          |
| + Rotation + Perturb-CV     |  65%   | 0.92  | +0.02 (closest)       |

The +rotation cell already over-covers (96 vs nominal 90); adding perturb-CV
tightens calibration toward nominal AND lifts acceptance rate 2.6×. The
empirical case favours running both proposals, not rotation alone.

Two corroborating codebase observations support transferability of the
under-coverage mechanism to our setting: the in-flight
`hurdle-bcf-topology-diagnostics` mobility metric shows chains visit only
2–6 distinct topologies per (chain, tree) over 300 iters; pymc-bart's
PGBART produces 5× wider posteriors than bartz grow/prune on identical
Friedman setup.

Both operators transform `(var_tree, split_tree, leaf_indices, counts)` —
bartz primitives — so the natural implementation home is our bartz fork at
`/var/home/tim/projects/bartz-ref`, with pytyche importing the primitives
through `bartz.mcmcstep.propose_rotate` and `bartz.mcmcstep.propose_perturb_cv`.
Implementing the operators inside pytyche would require either reaching into
bartz's equinox `State` (ugly) or reimplementing bartz's three-stage MCMC
inside pytyche (massive duplication), neither of which honours the existing
architectural split.

## Goals / Non-Goals

**Goals:**
- Ship verified-correct Pratola §3.1 perturb-CV and §4 rotation primitives
  in our bartz fork with exhaustive reversibility tests, before any MCMC
  pipeline integration.
- Wire both proposals through bartz's three-stage MCMC pipeline so they
  compose with grow/prune in a single MCMC step (per-tree per-iter
  three-tier Bernoulli dispatch).
- Expose both proposals in pytyche behind opt-in `rotate_prob: float = 0.0`
  and `perturb_cv_prob: float = 0.0` config fields that are byte-identical
  to current behaviour at their defaults.
- Validate the mechanism at three escalating empirical scopes:
  Pratola Friedman replication of all three cells → vanilla regression on
  pytyche DGPs at n=500k → hurdle BCF on production DGPs.
- Each phase has a pre-registered go/no-go gate; failure at a gate halts
  progression and triggers investigation, not silent continuation.

**Non-Goals:**
- Flipping the `rotate_prob` or `perturb_cv_prob` defaults. Both stay at
  `0.0` in this change. A flip is contingent on Phase 4 sweep results
  meeting the pre-registered decision rule and ships as a separate
  OpenSpec change.
- Particle Gibbs / PGBART. Parallel research track documented in
  `docs/scratch/pgbart-gpu-design-notes.md`. Decision on whether to
  pursue is contingent on Phase 4 outcomes here.
- Pratola §4.2 subtree-localised lml shortcut. Full-recompute for v1;
  optimisation deferred.
- NG severity-path proposals (`per_leaf_gamma=True`). Rotated and
  perturbed leaves don't map onto pre-move leaves, breaking per-leaf γ
  carry-forward. Rejected at `fit_joint_hurdle_bcf` entry with a clear
  ValueError for either probability > 0.
- Upstream PR to Petrillo's bartz. Possible follow-up after Phase 1; not
  part of this change's deliverables.

## Decisions

### Run rotation AND perturb-CV in scope together, not rotation alone

Pratola's own results show rotation alone over-covers (cov90 = 0.96 against
nominal 0.90) at modest acceptance (25%). Perturb-CV layered on top
**tightens calibration toward nominal** (0.96 → 0.92) and **lifts acceptance
2.6×** (25 → 65%). The widened acceptance rate translates directly to lower
autocorrelation per iter — same per-iter cost yields more effective samples,
or equivalently the sweep budget shrinks for the same ESS target.

The two proposals target complementary mechanisms:
- Rotation: cross-topology mode mixing (jump between alternative tree
  structures explaining the data equally well).
- Perturb-CV: within-topology rule mixing (jitter the variable/cutpoint of
  a single internal node, preconditioned on empirical covariate correlation
  per Pratola §3.1 eq (3)).

Implementing them in the same change is justified by infrastructure reuse:
both change leaf assignments → both require the full-recompute path through
bartz's three-stage MCMC. The only differences are the proposal primitives
themselves and their respective MH ratio formulas. Shipping rotation alone
would force a follow-up change to add perturb-CV with substantial
re-traversal of the same dispatch infrastructure — not YAGNI; redundant work.

Alternative considered and rejected: ship rotation first, perturb-CV in a
follow-up change after observing rotation's effect at our scale. Rejected
because (a) Pratola's evidence already covers the relevant comparison;
(b) the marginal cost of perturb-CV given the shared dispatch is small;
(c) the Phase 1 Friedman replication gains an extra cell at near-zero
marginal cost; (d) Phase 4 sweep gets clean ablation across all four
(rotate × perturb-CV) corner cells.

### Implementation home: bartz fork, not pytyche-only

Both rotation and perturb-CV operate on `(var_tree, split_tree, leaf_indices,
counts)` — bartz primitives. Three architectural alternatives were
considered:

| Approach | Verdict |
|----------|---------|
| Implement in pytyche, reach into bartz's equinox `State` | Rejected — couples pytyche to bartz internals, fragile across bartz versions |
| Reimplement bartz's three-stage MCMC inside pytyche | Rejected — massive duplication; the existing split (tree-kernel work in bartz, BCF/hurdle/operational work in pytyche) is sound |
| **Implement in bartz fork**, expose `propose_rotate` and `propose_perturb_cv` primitives, pytyche imports | **Selected** — honours architectural split; enables eventual upstream contribution to Petrillo's bartz |

Bartz fork at `/var/home/tim/projects/bartz-ref` is installed as an editable
dependency. After Phase 1 succeeds for both proposal types, prepare an
upstream PR to Petrillo's bartz (his paper explicitly invites proposal
contributions).

### Where the kernel calls live: Stage-1 inside bartz, not propose_moves

`propose_moves` is responsible only for **selecting** the per-tree
``move_type`` (the three-tier dispatch on `rotate_prob` and
`perturb_cv_prob`). The actual rotation / perturb-CV kernel calls happen
in **Stage 1 of the bartz step** (`accept_moves_parallel_stage`), which
reads `moves.move_type` and dispatches via `lax.cond` to
`propose_rotate(...)` or `propose_perturb_cv(...)`, then fills the
`prop_var_tree` / `prop_split_tree` / `prop_log_proposal_ratio`
placeholders that subsequent stages consume.

Two architectural alternatives were considered for "where the kernel
call lives":

| Approach | Verdict |
|----------|---------|
| Inside `propose_moves` (kernel call ∘ move_type selection in one function) | Rejected — couples PRNG-driven rule-mutation logic with the MH-stage orchestration; would also require threading `cov_correlation` into `propose_moves`'s signature, mixing per-fit constants with per-step proposal selection. |
| **Inside Stage 1** (`propose_moves` only selects `move_type`; Stage 1 invokes the kernel) | **Selected** — preserves the bartz pattern where proposers are pure kernels and stages orchestrate. `cov_correlation` flows in as a per-fit constant on `Forest` (or as an explicit `step` argument when perturb_cv_prob > 0). Keeps `propose_moves` byte-identical at default. |

This split also keeps the responsibility boundary clean: bartz fork owns
**core BART functionality** (kernels + step pipeline); pytyche owns
**BCF/hurdle/orchestration** layers (min_samples_leaf gating, hurdle
composition, channel correction, sequential targeting). Pytyche's
`_propose_rotate_single_tree` and `_propose_perturb_cv_single_tree`
wrappers in `pytyche.bcf.hurdle.proposals` add only the
min_samples_leaf gate and HurdleMove packaging on top of the bartz
primitives.

### MH-ratio implementation strategy

For rotation: port Pratola Listing 1 (Appendix A) line-by-line; validate
against the §4.3 "A Simple Rotation Example" (lines 1308–1328 of
`/var/home/tim/projects/openbt/docs/pratola-2016.txt`) which gives reproducible numerics (`p_s^1 = 1/3`,
`p_r(T) = 1/(|T_r|+|T_q|+5)`, etc.) and against the Figure 7 merge-type
catalogue in Appendix C (the 7 unique merge-type diagrams). The
merge-count combinatorics are non-trivial and the highest-risk
correctness item.

For perturb-CV: port Pratola §3.1 derivation. The proposal kernel for the
change-of-variable variant is preconditioned on the full-sample
correlation matrix of the **raw covariates X** per Pratola eq (3) — this
preconditioning is the piece most likely to be implemented incorrectly.
Validate against Pratola §3.1 worked example.

Both validations happen in **Phase 0** before any MCMC pipeline integration.
The Phase 0 test batteries are kernel-only — they prove correctness in
isolation rather than catching it downstream where the failure mode
"sampler is biased but the lml ratio compensates" can mask the bug.

### Unified `move_type` enum, shared three-stage MCMC dispatch

Both rotation and perturb-CV change leaf assignments, so both must take the
same MCMC dispatch path:

- **Stage 1 (parallel pre-compute)** — full `traverse_forest(X, prop_var,
  prop_split)` for new leaf indices. Existing `apply_grow_to_indices`
  shortcut applies only when one node is toggled.
- **Stage 2 (sequential accept + leaf-sample)** — full lml recompute via
  `_log_marginal_hurdle_ratio_nn`; full leaf-posterior sampling via
  `_sample_leaves_full_recompute`. Existing O(1) prelkv ratio and prelf
  leaf-sample shortcuts apply only when residual increments are localised
  to three known heap positions.
- **Stage 3 (final structural-apply)** — copy entire `prop_var_tree` /
  `prop_split_tree` into persistent state. Existing one-position toggle
  applies only to grow/prune.

This identical dispatch motivates a unified `move_type ∈ {0=grow, 1=prune,
2=rotate, 3=perturb_cv}` enum on the `Moves` Module and `HurdleMove`
NamedTuple. The dispatch between fast and slow paths happens at the
**chunk-fn builder level** as a Python-static branch on
`(rotate_prob > 0 or perturb_cv_prob > 0)`, not as a per-tree `lax.cond`
inside the sequential body. When opted in (either probability > 0), the
slow path runs for **all trees** including grow/prune ones. See the
"Sequential-body" section below for the rationale.

Alternatives considered:

| Approach | Verdict |
|----------|---------|
| Separate `is_rotate` and `is_perturb_cv` bool fields | Rejected — leads to nested branching; uglier dispatch; doesn't reflect the underlying "fast vs slow path" partition |
| **Unified `move_type` enum, static-Python branch at chunk-fn builder** | **Selected** — single dispatch boundary; both new proposals share the same slow-path code; avoids the vmap-of-`lax.cond` batched-predicate trap |
| `lax.cond(move_type >= 2, full_path, fast_path)` per tree inside Stage 2 | Rejected — per JAX docs, vmap-batched `lax.cond` materialises both branches at runtime (becomes `select`). At our access pattern (vmap-over-chains with per-chain-per-tree PRNG-derived predicate), every tree-chain pair would pay BOTH fast and slow path costs regardless of `rotate_prob`. Constant cost in `rotate_prob` above zero; gating intent of the config flag broken |
| Add a second MCMC step path that's non-local-only, called separately | Rejected — splits the Gibbs cycle into asymmetric steps; complicates PRNG bookkeeping and the parallel-stage cache |

### Mixture-sampler reversibility

Detailed balance is preserved at the mixture level because each component
proposal (grow/prune, rotation, perturb-CV) independently satisfies
detailed balance with the same target posterior π, and the
component-selection probabilities (`rotate_prob`, `perturb_cv_prob`,
`1 - rotate_prob - perturb_cv_prob`) are config constants — state-
independent. The forward and inverse moves use the same selection
probabilities, so the mixture transition kernel is reversible.

### Per-tree per-iter three-tier Bernoulli dispatch

Inside `_hurdle_step_forest` Stage 1, when either `rotate_prob > 0` or
`perturb_cv_prob > 0`:

```python
u = random.uniform(key, ())
if u < rotate_prob:
    move = rotate_proposal(...)
elif u < rotate_prob + perturb_cv_prob:
    move = perturb_cv_proposal(...)
else:
    move = grow_prune_proposal(...)  # existing
```

Implemented under `jax.vmap` across trees. The mutually-exclusive interval
structure (rotate occupies `[0, rotate_prob)`, perturb-CV occupies
`[rotate_prob, rotate_prob + perturb_cv_prob)`, grow/prune occupies the
remainder) requires only one uniform draw per tree.

Python-level static guard skips the entire dispatch when both probabilities
are zero — preserves byte-identity to HEAD.

Constraint: `rotate_prob + perturb_cv_prob <= 1.0` is validated **at
config construction only** (`GPUBCFConfig.__post_init__`); violation
raises `ValueError`. The constraint is NOT re-checked inside
`propose_moves` — that would be dead code under config-level enforcement
and fragile inside a JIT boundary.

### Per-leaf γ NN-only restriction: rejected at config validation

Both rotation and perturb-CV transform tree topology / rules such that
post-move leaves do not map onto pre-move leaves. The NG severity path
(`per_leaf_gamma=True`) maintains per-leaf γ multipliers that update with
the tree structure — there is no defined behaviour for "the γ of a leaf
that just appeared after rotation/perturb-CV."

Per CLAUDE.md's "one correct path" rule, this is rejected at fit entry with
a clear ValueError rather than silently degrading. Users opting into either
proposal must also opt into the NN severity path (`per_leaf_gamma=False`,
which has been the default since `gpu-hurdle-parallel-lml`).

The validation check fires when **either** `rotate_prob > 0` OR
`perturb_cv_prob > 0` AND `per_leaf_gamma=True`.

### `(rotate_prob, perturb_cv_prob) = (0, 0)` byte-identity:
static short-circuit, no PRNG consumption

The default `(0.0, 0.0)` must produce byte-identical Layer-3 contract
fingerprints to current HEAD. Two failure modes considered:

1. **PRNG drift**: introducing rotation / perturb-CV PRNG splits even when
   unused would shift downstream grow/prune PRNG consumption and break
   fingerprint match.
2. **Cache-key drift**: introducing `rotate_prob` / `perturb_cv_prob`
   into the `_chunk_fn_cache` cache key even when zero would trigger XLA
   recompilation and could shift compile-time codegen.

Mitigations:

- The Stage-1 dispatch is a Python-level static branch on
  `(rotate_prob > 0) or (perturb_cv_prob > 0)`, not a JAX-level
  `lax.cond` — when both zero, the rotation / perturb-CV code is never
  traced, never compiled, never executed. This mirrors the existing
  precedent for `freeze_gamma`, `per_leaf_gamma`, and
  `retain_topology_history` at `orchestration.py:124–137` which are
  closure-captured Python booleans used as static branches inside the
  JIT'd `_get_chunk_fns` closure.
- The cache key at `pytyche.bcf.hurdle.orchestration._get_chunk_fns`
  (`orchestration.py:383`) includes both probabilities
  **unconditionally** in the tuple. At `(0.0, 0.0)` the two extra
  entries hash identically across calls, so the cache hits after the
  first fit. Output byte-identity (which is what the Layer-3 contract
  test enforces) is preserved because the static-Python branch elides
  all rotation / perturb-CV code on the default path. Unconditional
  inclusion is preferred over conditional inclusion because it
  follows the existing codebase pattern (every other config flag is
  unconditionally in the key) and avoids a novel fragile idiom.
- `cov_correlation` is precomputed at fit start **only when**
  `perturb_cv_prob > 0`; otherwise it is `None`. This avoids
  allocating a p×p float32 matrix on the default path.

Verified by a dedicated regression test
(`test_zero_probs_match_existing_step`) that compares Layer-3
fingerprints byte-for-byte against current baselines.

### Sequential-body lml + leaf-sampling: static-Python branch at chunk-fn
builder; slow-everywhere when opted in

`sequential_body_nn` currently uses three grow/prune shortcuts that
neither rotation nor perturb-CV can reuse:
- `_o1_grow_prune_lml`: O(1) lml ratio from prelkv factors keyed at
  `move.left` / `move.right`.
- `_merge_at_node` counts: `_hurdle_count_trees` merged at `move.node`
  rather than recomputed.
- prelf leaf-posterior: `prelf_alpha_mf * sum_hr_c + prelf_alpha_cl`
  shortcut where `prelf_*` was precomputed in Stage 1 keyed at
  `move.node`.

For both new proposal types, all three need full recompute paths:
- **lml ratio**: reuse `_log_marginal_hurdle_ratio_nn` (existing function
  at `src/pytyche/bcf/lml.py:683`) which does an 8-channel fused
  scatter-add over the full new leaf assignment.
- **counts + suff-stats**: new helper `_sample_leaves_full_recompute` in
  `src/pytyche/bcf/lml.py` that scatters residuals into `prop_li`,
  computes leaf-level sum_hr and counts per channel, then computes
  posterior means / SDs and samples.
- **leaf-posterior**: same `_sample_leaves_full_recompute` returns the
  per-leaf `(alpha, beta)` posterior draws.

**Dispatch is a Python-static branch at the `_get_chunk_fns` builder
level** (`orchestration.py:124-137` area, mirroring the existing
precedent for `freeze_gamma`, `per_leaf_gamma`, `retain_topology_history`):

```python
use_nonlocal = (rotate_prob > 0.0) or (perturb_cv_prob > 0.0)
# Python bool, captured at trace time.

if use_nonlocal:
    # Build chunk-fn with sequential_body_full_recompute (slow for ALL trees)
    sequential_body = sequential_body_full_recompute
    # No prelkv / prelf precompute in Stage 1 on this branch.
else:
    # Existing fast path, unchanged.
    sequential_body = sequential_body_nn

# Same lax.scan + vmap-over-chains wrapping. No lax.cond anywhere.
```

**Why not `lax.cond(move_type >= 2, full, fast)` per tree.** Per JAX docs
on `jax.lax.cond`: *"when transformed with vmap() to operate over a
batch of predicates, cond is converted to select(). Both branches will
be traced in all cases."* And `jax.lax.select`: *"In general select()
leads to evaluation of both branches."* In our access pattern the cond
would be four layers deep under `vmap(over chains) → scan(over chunk
iters) → scan(over trees) → cond(per tree)`. The predicate `move_type
>= 2` varies per chain × per tree (PRNG-derived), so under
vmap-over-chains it is genuinely batched and both branches materialise
at runtime. This gives **constant per-iter cost regardless of
`rotate_prob`** — the gating intent of the config flag is broken, and
the user pays the same wall at `rotate_prob = 0.01` as at
`rotate_prob = 0.5`. The bartz `lax.cond` at `_step.py:1587` is **not**
a counter-example: its predicate is a uniform config scalar
(`steps_done < sparse_on_at`), not per-lane batched, and the
branches there are nearly symmetric in cost.

**Cost consequence.** When opted in, slow-everywhere wall regression is
~2.4× baseline without further optimisation. With the fused 16-channel
scatter optimisation (see below), it falls to ~1.6×.

**Fused 16-channel scatter optimisation (v1 scope).**
`_log_marginal_hurdle_ratio_nn` (`lml.py:683-734`) currently does **two
separate 8-channel scatters** (one for `old_li`, one for `prop_li`).
Fusing them into a single 16-channel scatter halves the index-read
bandwidth (one pass over `n` observations instead of two) and brings
the slow path's marginal cost over the fast path from ~24n down to
~16n per tree. End-to-end wall regression at opt-in drops from ~2.4×
to ~1.6×. The change is local to one helper and is part of v1 scope.

### Topology-diagnostic move-type extension

The in-flight `hurdle-bcf-topology-diagnostics` change already reserves
`move_type == 2` for rotation. This change exercises that reservation
AND adds `move_type == 3` for perturb-CV. The per-iter move-type tag
is populated by the unified enum directly:

```
move_type = move.move_type  # already uint8 in the new HurdleMove
```

and `compute_topology_metrics` is extended with both
`rotate_{proposal,accepted}_count`, `rotate_accept_rate` AND
`perturb_cv_{proposal,accepted}_count`, `perturb_cv_accept_rate` per
slice (pooled / mu / tau), mirroring the existing grow_/prune_ pattern.

### Phasing strategy: four phases with empirical decision gates

Each phase has a sharp pass criterion:

| Phase | Gate |
|-------|------|
| 0 (kernel reversibility) | All Phase 0 tests pass for both rotation AND perturb-CV primitives |
| 1 (bartz integration + Pratola Friedman replication) | All three Pratola cells reproduce within tolerance: grow/prune-only cov90 ≈ 0.53 (Pratola anchor); +rotation cov90 ≥ 0.85 (minimum acceptable; Pratola target 0.96) with accept ∈ [0.15, 0.40]; +rotation+perturb-CV cov90 closer to nominal than +rotation alone (`|cov90 − 0.90|` smaller) with accept rate ≥ 0.50 (Pratola target 0.65) |
| 2 (vanilla regression on pytyche DGPs) | DGP 0 at n=500k: best non-local mixture beats `(0.0, 0.0)` by Δcov90 ≥ 0.10 OR brings cov90 within 0.05 of nominal, whichever is more relevant for the empirical cell |
| 3 (pytyche BCF port) | `(0, 0)` byte-identical to HEAD; smoke fits at the three non-zero corners complete; per_leaf_gamma=True ValueError fires for any non-zero |
| 4 (microbench + sweep + decision) | Per-iter wall < 1.7× baseline at the maximum active mixture with the fused 16-channel scatter (target 1.6× per cost analysis, slack to 1.7× for measurement noise); decision doc written BEFORE viewing 200-fit sweep aggregates. If > 1.7×, investigate before sweep; one fallback lever is to revisit the v2 probabilistic-bound dispatch (see Open Questions) |

Phases gate progression — failure at a gate halts further phases and
triggers investigation rather than silent continuation (per CLAUDE.md
"errors must be visible").

## Key Type Contracts

This section maps spec requirements to their concrete type signatures.

### bartz rotation primitive (`bartz/mcmcstep/_rotate.py`)

```python
def propose_rotate(
    key: Key[Array, ''],
    var_tree: UInt[Array, 'tree_size'],
    split_tree: UInt[Array, 'tree_size'],
    max_split: UInt[Array, 'p'],
) -> tuple[
    UInt[Array, 'tree_size'],   # new_var_tree
    UInt[Array, 'tree_size'],   # new_split_tree
    Float32[Array, ''],          # log_proposal_ratio (Pratola eq 4)
    Bool[Array, ''],             # allowed
    UInt[Array, ''],             # pivot_node (diagnostics)
]: ...
```

### bartz perturb-CV primitive (`bartz/mcmcstep/_perturb_cv.py`)

```python
def propose_perturb_cv(
    key: Key[Array, ''],
    var_tree: UInt[Array, 'tree_size'],
    split_tree: UInt[Array, 'tree_size'],
    max_split: UInt[Array, 'p'],
    cov_correlation: Float32[Array, 'p p'],  # precomputed at fit start when perturb_cv_prob > 0; full-sample correlations on raw X
) -> tuple[
    UInt[Array, 'tree_size'],   # new_var_tree
    UInt[Array, 'tree_size'],   # new_split_tree
    Float32[Array, ''],          # log_proposal_ratio (Pratola §3.1)
    Bool[Array, ''],             # allowed (admissibility under ancestors)
    UInt[Array, ''],             # mutated_node (diagnostics)
]: ...
```

### Extended `Moves` Module (`bartz/mcmcstep/_moves.py`)

```python
class Moves(Module):
    # ...existing grow/prune fields...
    move_type: UInt[Array, '*chains num_trees']
    # 0=grow, 1=prune, 2=rotate, 3=perturb_cv
    prop_var_tree: UInt[Array, '*chains num_trees 2**(d-1)']
    prop_split_tree: UInt[Array, '*chains num_trees 2**(d-1)']
    prop_log_proposal_ratio: Float32[Array, '*chains num_trees']
```

### Extended `HurdleMove` (`pytyche/bcf/hurdle/proposals.py`)

```python
class HurdleMove(NamedTuple):
    # node, left, right, log_ratio_struct, allowed, log_u as today
    # but `grow: jax.Array` (bool) → REMOVED, replaced by:
    move_type: jax.Array  # uint8 — 0=grow, 1=prune, 2=rotate, 3=perturb_cv
```

The replacement (rather than addition) of `grow` with `move_type` is a
breaking change to internal `HurdleMove` consumers. All call sites that
read `move.grow` are updated to read `move.move_type == 0`.

### Extended `GPUBCFConfig` (`pytyche/bcf/config.py`)

```python
@dataclasses.dataclass(frozen=True)
class GPUBCFConfig:
    # ...existing 27 fields...
    rotate_prob: float = 0.0       # 28th field
    perturb_cv_prob: float = 0.0   # 29th field
```

Spec contract: `CONFIG_FIELDS_SNAPSHOT` in
`tests/test_bcf/test_contract.py:113` extends to 29 entries with
`('rotate_prob', 'float', '0.0')` at index 27 and
`('perturb_cv_prob', 'float', '0.0')` at index 28.

Validation at construction (post_init): `rotate_prob + perturb_cv_prob <=
1.0`; violation raises `ValueError`. Per-field bounds:
`rotate_prob ∈ [0, 1]` and `perturb_cv_prob ∈ [0, 1]`.

### New leaf-sampling helper (`pytyche/bcf/lml.py`)

```python
def _sample_leaves_full_recompute(
    key: jax.Array,
    final_leaf_indices: jax.Array,       # (n,) post-accept assignment
    r_conv: jax.Array, r_sev: jax.Array,
    conv_mask: jax.Array, basis: jax.Array,
    tau_conv: jax.Array, tau_sev: jax.Array,
    sigma2_sev: jax.Array,
    noise_a: jax.Array, noise_b: jax.Array,
    tree_size: int,
) -> tuple[jax.Array, jax.Array]:        # (alpha_new, beta_new)
    """Full leaf-posterior sample on non-local accept path.
    Fresh counts + suff-stats + posterior — no prelf shortcut."""
```

### Topology metric extension

`compute_topology_metrics(history: TopologyHistory) -> dict[str,
float | int]` return dict gains six keys per slice (`topology.*`,
`topology.mu.*`, `topology.tau.*`):
- `rotate_proposal_count`, `rotate_accepted_count`, `rotate_accept_rate`
  (NaN when denominator zero)
- `perturb_cv_proposal_count`, `perturb_cv_accepted_count`,
  `perturb_cv_accept_rate` (NaN when denominator zero)

## JIT compilation boundaries

The following static-argument signatures are part of the JIT cache key:

- `_get_chunk_fns` in `pytyche.bcf.hurdle.orchestration:383` —
  cache key tuple gains `(rotate_prob, perturb_cv_prob)` **only when
  either is non-zero**. At both-zero, the tuple is unchanged → no
  recompile triggered → byte-identical to HEAD.

- `_hurdle_step_forest` in `pytyche.bcf.hurdle.step` — the Stage-1
  dispatch on `(rotate_prob > 0) or (perturb_cv_prob > 0)` is a
  Python-level static branch (not `lax.cond`), so the both-zero path
  traces and compiles identically to HEAD.

- `propose_moves` in `bartz.mcmcstep._moves` — gains optional
  `rotate_prob: float = 0.0` and `perturb_cv_prob: float = 0.0`
  arguments. The function tests both inside Python (not JAX) and
  short-circuits to the existing grow/prune pytree shape when both
  are zero. Callers passing `(0, 0)` get a byte-identical `Moves`
  value (the new `move_type` field is initialised to `0/1` as before
  — the new field exists structurally but its values do not differ
  from what the previous `grow` bool encoded).

## Risks / Trade-offs

- **MH-ratio correctness (rotation)** → Mitigated by Phase 0 kernel-only
  reversibility battery against the Pratola §4.3 worked example
  (`p_s^1`, `p_r(T)` numerics) and the Figure 7 merge-type catalogue
  coverage.
- **MH-ratio correctness (perturb-CV)** — second-highest risk; the
  preconditioned change-of-variable kernel from Pratola §3.1 eq (3) is
  novel and the empirical-correlation preconditioning is the piece most
  likely to be miscoded → Mitigated by Phase 0 worked-example
  reproduction.
- **Heap-layout transformation correctness under bartz's 1-indexed heap
  (root=1, position 0 unused)** → Mitigated by 100 random 8-node tree
  traverse-consistency checks for each operator independently.
- **Variable-selection ancestor constraint** — bartz's `choose_variable`
  excludes ancestor variables; both rotation and perturb-CV can change
  the effective ancestor set of a node → Mitigated by Phase 0
  admissibility tests with deliberately conflicting ancestor variables.
- **JAX vmap friction picking a random rotatable / mutable node from a
  variable-size set per tree** → Mitigated by computing the proposal for
  every candidate position under vmap and gathering by chosen index.
  Wasteful but vmap-clean. Profile after Phase 1; optimise only if
  microbench shows it's the bottleneck.
- **Per-iter wall-clock regression** — both proposals break the
  grow/prune O(1) shortcut, and the static-Python branch architecture
  means slow-everywhere applies when opted in (per the
  "Sequential-body" decision). Expected wall regression: **~1.6× at
  any opt-in mixture** with the fused 16-channel scatter optimisation,
  **~2.4× without fusion**. The flag does NOT gate per-iter cost
  proportionally to `rotate_prob` — it only gates proposal frequency.
  This is a known consequence of the JAX vmap-of-`lax.cond`
  both-branches-materialise rule and is documented as a v2 follow-up
  (probabilistic-bound dispatch) below. Mitigated by Phase 4
  microbenchmark gate at < 1.7× baseline before launching the 200-fit
  sweep.
- **`(0, 0)` byte-identity** — single biggest fragility risk for the
  default-off contract → Mitigated by Python-level static short-circuit
  (no JAX-level non-local tracing when both zero), cache-key guard that
  omits both probabilities from the key tuple when both zero, and an
  explicit Layer-3 fingerprint regression test
  (`test_zero_probs_match_existing_step`).
- **`lax.cond` inside `vmap`-of-`scan` branch elision** — verified by
  JAX docs and jaxpr inspection: vmap-batched `lax.cond` becomes
  `select` and materialises both branches. **This is why we use a
  static-Python branch at the chunk-fn builder instead of per-tree
  `lax.cond`** (see "Sequential-body" decision). Bartz's existing
  `lax.cond` at `_step.py:1587` is not a precedent — its predicate
  (`steps_done < sparse_on_at`) is a uniform config scalar, not a
  per-lane batched bool, and the branches are nearly symmetric in
  cost there.
- **Mechanism may not transfer to BCF / our scale even if Pratola
  Friedman replication succeeds** → Mitigated by Phase 2 gate on the
  vanilla regression bridge: if no non-local mixture brings cov90
  within 0.05 of nominal on DGP 0 / n=500k, stop and investigate
  before BCF integration.
- **Optimal mixture may not be (0.2, 0.2)** — Pratola tested a single
  point in mixture space; our DGP at our scale might have a different
  optimum → Mitigated by Phase 4 sweep grid covering
  `(0.0, 0.0)`, `(0.2, 0.0)`, `(0.0, 0.2)`, `(0.2, 0.2)` so each
  proposal's marginal contribution is isolable.

## Migration Plan

This change is purely additive at the public-API level (two new opt-in
config fields, both defaulting to behaviour-preserving zero). No migration
is required for existing callers.

Internal `HurdleMove` consumers must be updated: any code reading
`move.grow` (bool) is migrated to `move.move_type == 0`. Affected sites are
all internal to `src/pytyche/bcf/hurdle/`.

For internal scripts:
- `scripts/calibration_sweep_v2.py` gains `--rotate-prob` and
  `--perturb-cv-prob` CLI flags that thread through to
  `GPUBCFConfig.{rotate_prob, perturb_cv_prob}`. Existing invocations
  (without the flags) preserve current behaviour.

For the bartz upstream PR (Phase 1 follow-up, out of scope for this
change):
- Petrillo's bartz tests must continue to pass at both probabilities = 0.
  The short-circuit in `propose_moves` ensures the existing `Moves` shape
  emits a `move_type` channel that encodes the same grow/prune partition
  as the prior `grow` bool.

## Open Questions

1. **Optimal mixture at our scale.** Pratola tested `(rotate, perturb_cv)
   = (0.2, 0.2)` on m=200 trees at depth ~5 and n=5000. Our trees are
   typically depth 2–3 at n=250k–500k. Phase 4 sweep includes the four
   corner cells; if the optimum is interior or asymmetric, follow-up
   sweep at higher resolution.
2. **Should the precomputed `cov_correlation` matrix used by perturb-CV
   be recomputed per chain or shared?** Pratola treats it as a one-shot
   preprocessing artifact derived from `X`; we'll precompute once at
   fit start and cache. Verify this matches Pratola's intent during
   Phase 0.
3. **Per-iter wall-clock at the maximum mixture.** Design predicts
   ~1.6× regression with the fused 16-channel scatter optimisation
   (slow-everywhere when opted in, since the static-Python dispatch
   doesn't gate cost per `rotate_prob`). Measure empirically in
   Phase 4 microbenchmark; gate at < 1.7×.

4. **V2 follow-up: probabilistic-bound cost-proportional dispatch.** The
   static-Python branch (option (b)) pays slow cost for ALL trees when
   opted in, regardless of how small `rotate_prob` is. A meaningful
   improvement is achievable via:
   - At trace time, compute a probabilistic upper bound on the
     per-(chain, iter) slow count: `static_K_slow = ceil(mean +
     10σ)` where `mean = T × (rotate_prob + perturb_cv_prob)`,
     `σ = sqrt(T × p × (1−p))`. At `T=250, p=0.4`, bound ≈ 177.
   - Inside each iter: sort trees by `move_type`, gather slow trees
     into a static-shape buffer of length `static_K_slow`, run the
     slow scan over only that prefix; the remaining trees run the
     fast scan.
   - Saves wall regression at small `rotate_prob` (e.g.
     `rotate_prob=0.01` drops from 1.6× to ~1.07×); modest at
     `rotate_prob=0.2` (1.6× → ~1.42×).
   - Implementation cost: ~100-200 lines of argsort + gather-scatter
     + dual-scan plumbing. Adds a runtime safety check for tail-bound
     exceedance.
   - Deferred to v2 because (a) Pratola's empirically validated
     setting is `(0.2, 0.2)` where the gain is modest, (b) the
     complexity-to-savings ratio at the production mixture is weak,
     (c) Phase 4 microbench will tell us whether the v1 1.6× target
     is achievable; if it is, v2 is unnecessary. If Phase 4 shows
     2×+ regression that blocks the sweep budget, prioritise v2.

These are tracked-but-not-blocking — they don't gate proposal approval,
they're empirical questions answered in the corresponding phases.

## Revision 2026-05-16 — plain per-sweep perturb + adaptive α

### Why this revision

The Pratola Friedman replication work (`docs/scratch/pratola-replication-*`)
established that the bartz↔OpenBT cov90 divergence is driven by the
**perturb** family, not rotation: the paper's Supplementary Material
Figure 12 (10-fold CV) shows rotation-alone ≈ no non-local moves, while
perturb ≈ rotation+perturb ≈ nominal coverage. The original change
modelled perturb only as `propose_perturb_cv` — a change-of-variable
`move_type` competing with grow/prune on one node per tree. OpenBT
instead runs `brt::pertcv` as a **per-sweep step over every internal
node** (`brtmoves.cpp:62` loops `intnodes`), a ~25–50× throughput
difference. This revision adds the faithful per-sweep plain-perturb step
and its adaptive α tuning.

### Decision — faithful OpenBT port, detailed-balance defect included

`step_perturb` is a line-for-line port of OpenBT's non-chgv `brt::pertcv`
branch. OpenBT's plain perturb has a genuine detailed-balance defect: the
`floor`-based window `[floor(c−h), floor(c+h)]` is asymmetric, and the MH
ratio `alpha1 = (bi−ai+1)/(oldbi−oldai+1)` is computed from window sizes
without checking that `oldc` lies inside the reverse window — so the
leftmost (non-reversible) proposal is accepted with finite probability.

We replicate the defect deliberately. The goal of this change is to
reproduce OpenBT's *published* posterior-calibration result, which was
produced by exactly this sampler; a "corrected" perturb would be a
different sampler. The defect is logged
(`docs/scratch/perturb-detailed-balance-defect.md`), the correctness
test is left failing as `xfail(strict=True)` rather than re-pointed at
OpenBT's defective stationary law (a test must not encode a known bug as
expected behaviour), and a correct perturb is deferred to a follow-up
round. The defect is not the source of the residual bartz↔OpenBT gap —
OpenBT has it too.

### Decision — per-tree adaptive α, not a hardcoded constant

OpenBT's `pertalpha` defaults to `0.1` and is tuned by `brt::adapt`
toward a 0.44 accept rate, **per tree** (each `mb[j]` owns its `mi`).
A fixed `PERTURB_ALPHA = 0.85` is not faithful — OpenBT never uses a
fixed value. `pertalpha` becomes a `Float32[num_trees]` Forest field.
Hardcoding a single post-adaptation value was rejected: it is not
faithful (per-tree divergence is lost), and the converged value is
data-dependent and unknown a priori.

### Decision — adapt phase is one fused `lax.scan`, no Python between blocks

The adapt phase is a single `lax.scan` over all `nadapt` steps. The carry
holds `(state, pertalpha, perturb_accept_accum, perturb_proposal_accum,
step_idx)`. Each step runs the MCMC step and accumulates per-tree counts;
a scalar `lax.cond` on `(step_idx + 1) % adaptevery == 0` (static
`adaptevery`) conditionally applies the controller update and zeroes the
accumulators. A block-structured alternative (one jitted scan per
`adaptevery`-block, controller update in Python between blocks) was
rejected — it introduces Python callouts mid-inference, against the
project's "no host syncs in the GPU step loop" principle. The scalar
`lax.cond` is safe here: it is not under vmap, so the
materialise-both-branches concern that motivates static-Python dispatch
elsewhere in this design does not apply.

### Decision — driver gains an explicit three-phase structure

The bartz BART driver runs **adapt (`nadapt`) → burn (`nskip`) → sample
(`ndpost`)**, mirroring OpenBT's `cli.cpp:589` loop structure. `pertalpha`
is mutated only in the adapt phase and frozen for burn + sample. `gbart`
gains `nadapt: int = 500` and `adaptevery: int = 100` (OpenBT-matched
defaults). When `perturb_enabled = False` the adapt phase is elided
entirely, preserving byte-identity with HEAD.

## Note 2026-05-17 — Stage B perturb performance refactor

The faithful per-sweep perturb above is too slow for production-scale fits
(~0.30 s/sweep at n=5000; would be unusable at n=250k–750k). A pure
performance refactor is in progress to bring perturb within ~5–6× of a
grow/prune sweep, no behaviour change. Design and implementation checklist
live in `docs/scratch/perturb-perf-redesign.md` (pytyche). Stage A (a
byte-identical depth-by-depth restructure) is landed in bartz-ref
(`4253a6a`); Stage B (subtree-scoped lml + `node_of_point` + `leaf_actual`
carries) is the next implementation pass. The refactor changes neither the
spec'd `step_perturb` semantics nor the Forest field shapes — no spec
delta. It exists to enable the large-n perturb cov90 experiment that
decides the mixing-vs-Donsker root-cause hypothesis for production
coverage at scale (see `docs/concepts/bcf-calibration-at-scale.md` exec
summary, 2026-05-17 reframe).
