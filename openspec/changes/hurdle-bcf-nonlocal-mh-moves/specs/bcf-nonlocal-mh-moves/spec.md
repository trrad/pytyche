## ADDED Requirements

### Requirement: Rotation primitive implements Pratola Listing 1 over bartz heap-layout trees

The system SHALL provide a pure function `propose_rotate(key, var_tree, split_tree, max_split) -> tuple[new_var_tree, new_split_tree, log_proposal_ratio, allowed, pivot_node]` in `bartz.mcmcstep._rotate` (re-exported from `bartz.mcmcstep`) that implements Pratola 2016 §4 tree rotation per Listing 1 in Appendix A.

The function is a pure, JIT- and vmap-compatible JAX function operating on bartz's 1-indexed heap layout (root at index 1, position 0 unused). The operator decomposes as `R = R_merge ∘ R_cut ∘ R_rot` where:
- `R_rot` swaps the pivot node's rule with its parent's, duplicating subtrees per Pratola §4.1.
- `R_cut` prunes subtrees whose inherited rules are inadmissible given the new ancestor variable set.
- `R_merge` performs the bookkeeping for the inverse-direction merge-count factor in the proposal ratio.

The `log_proposal_ratio` SHALL implement Pratola eq (4), including the proposal-probability denominator's multiplicity factor for cases where the inverse rotation could be proposed from two distinct pivot nodes.

Rotation MUST exclude the root (heap position 1) from the rotatable node set per Pratola §4.1. Calls with no other rotatable position MUST return `allowed = False`.

#### Scenario: Root excluded from rotatable nodes
- **WHEN** `propose_rotate` is called on a tree whose only internal node is the root (heap position 1)
- **THEN** the returned `allowed` value is `False`

#### Scenario: Forward + inverse log-proposal-ratio sums to zero on 4-node trees
- **GIVEN** every possible 4-node tree topology
- **WHEN** for each internal-node pivot a forward rotation is applied, then the inverse rotation is applied at the corresponding inverse pivot
- **THEN** `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5 absolute tolerance (consistency check that the proposal-density ratio is computed with the correct sign in both directions; deep numerical validation lives in the Pratola worked-example reproduction tests below)

#### Scenario: Forward + inverse log-proposal-ratio sums to zero on 8-node trees
- **GIVEN** every possible 8-node tree topology
- **WHEN** for each internal-node pivot a forward rotation is applied, then the inverse rotation is applied at the corresponding inverse pivot
- **THEN** `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5 absolute tolerance (consistency check that the proposal-density ratio is computed with the correct sign in both directions; deep numerical validation lives in the Pratola worked-example reproduction tests below)

#### Scenario: Traverse-forest consistency on 100 random trees
- **GIVEN** 100 random 8-node trees with random covariate matrix `X`
- **WHEN** `propose_rotate` is applied and the new leaf assignment is computed via `traverse_forest(X, new_var_tree, new_split_tree)`
- **THEN** the assignment matches an independently-derived leaf assignment computed by hand-walking the rotated tree

#### Scenario: R_cut removes subtrees with inadmissible inherited rules
- **GIVEN** a tree where the parent splits on `X1 < 5` and the child splits on `X1 < 3` (the child's rule is inadmissible under the parent's range after rotation)
- **WHEN** `propose_rotate` is applied with this node as pivot
- **THEN** the resulting tree contains no leaf positions whose ancestor chain implies an inadmissible split rule (verified by `ancestor_variables` + `split_range` checks from `bartz/mcmcstep/_moves.py`)

#### Scenario: Pratola §4.3 "A Simple Rotation Example" reproduces numerically
- **GIVEN** the worked example tree and pivot from Pratola §4.3 (lines 1308–1328 of `/var/home/tim/projects/openbt/docs/pratola-2016.txt`)
- **WHEN** `propose_rotate` is invoked and its internal proposal probabilities are extracted
- **THEN** `p_s^1` equals `1/3` exactly (the probability of selecting the relevant split as the rotation pivot in that tree)
- **AND** `p_r(T)` equals `1 / (|T_r| + |T_q| + 5)` for the tree sizes `|T_r|` and `|T_q|` given in §4.3
- **AND** the merge-count value `n_m` matches Pratola's reference within 1e-5 absolute tolerance

#### Scenario: Figure 7 merge-type catalogue is exercised
- **GIVEN** each of the 7 unique merge-type diagrams in Pratola Figure 7 / Appendix C
- **WHEN** a rotation is constructed whose merge state matches each diagram and `propose_rotate` is invoked
- **THEN** for each merge type the corresponding branch of the merge-count combinatorics fires (verified by instrumented counter or by parametric test)

#### Scenario: Two-inverse-pivots case accounts for multiplicity
- **GIVEN** a tree configuration where the inverse rotation could be proposed from two distinct pivots (per Pratola §4.2 prose, lines 1188–1193, and the `two_ways` flag at the tail of Listing 1 line 2754)
- **WHEN** the forward proposal log ratio is computed
- **THEN** the proposal-probability denominator uses multiplicity 2, and a hand-computed reference value is matched within 1e-5 absolute tolerance


### Requirement: Perturb-CV primitive implements Pratola §3.1 over bartz heap-layout trees

The system SHALL provide a pure function `propose_perturb_cv(key, var_tree, split_tree, max_split, cov_correlation) -> tuple[new_var_tree, new_split_tree, log_proposal_ratio, allowed, mutated_node]` in `bartz.mcmcstep._perturb_cv` (re-exported from `bartz.mcmcstep`) that implements Pratola 2016 §3.1 "Perturb Within Change-of-Variable".

The function is a pure, JIT- and vmap-compatible JAX function operating on bartz's 1-indexed heap layout. The operator mutates a single internal node's rule (variable and/or cutpoint) under a preconditioned change-of-variable kernel:

1. Pick a random internal node with `split_tree[k] != 0`.
2. Sample a candidate replacement `(new_var, new_split)` per Pratola §3.1 eq (3) using the empirical covariate correlation matrix `cov_correlation` as a preconditioning kernel. The preconditioning concentrates proposal mass on variables empirically correlated with the current rule's variable.
3. Re-validate that the mutated rule is admissible at this heap position under the ancestor variable set. If not, `allowed = False`.
4. The proposed tree has the same topology as the input but with the chosen node's `(var, split)` replaced.

The `log_proposal_ratio` SHALL implement the §3.1 derivation, including the asymmetric proposal kernel induced by the empirical correlation matrix (the forward and inverse proposal probabilities differ when the candidate variable shifts).

The `cov_correlation: Float32[Array, 'p p']` argument is precomputed once at fit start from the binned covariate matrix and treated as a JIT-static array (it does not change across MCMC iterations).

#### Scenario: Forward + inverse log-proposal-ratio sums to zero on 4-node trees
- **GIVEN** every possible 4-node tree topology with a fixed `cov_correlation` matrix
- **WHEN** for each internal-node site, a forward perturb-CV is applied with deterministic candidate, then the inverse perturb-CV is applied
- **THEN** `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5 absolute tolerance (consistency check that the proposal-density ratio is computed with the correct sign in both directions; deep numerical validation lives in the Pratola worked-example reproduction tests below)

#### Scenario: Forward + inverse log-proposal-ratio sums to zero on 8-node trees
- **GIVEN** every possible 8-node tree topology with a fixed `cov_correlation` matrix
- **WHEN** for each internal-node site, a forward perturb-CV is applied with deterministic candidate, then the inverse perturb-CV is applied
- **THEN** `log_proposal_ratio_forward + log_proposal_ratio_inverse == 0` within 1e-5 absolute tolerance (consistency check that the proposal-density ratio is computed with the correct sign in both directions; deep numerical validation lives in the Pratola worked-example reproduction tests below)

#### Scenario: Inadmissible mutated rule sets allowed = False
- **GIVEN** a tree where a perturb-CV candidate is constructed such that the new `(var, split)` is inadmissible under the ancestor variable set at that heap position
- **WHEN** `propose_perturb_cv` is invoked with that candidate
- **THEN** the returned `allowed` value is `False`

#### Scenario: Preconditioning concentrates mass on correlated variables
- **GIVEN** a `cov_correlation` matrix where variables `X1` and `X2` are perfectly correlated and uncorrelated with `X3`, and an internal node currently splitting on `X1`
- **WHEN** `propose_perturb_cv` is invoked across many PRNG keys (`n_samples >= 10_000`)
- **THEN** the empirical distribution of the proposed variable concentrates mass on `X1` and `X2`, with `X3` receiving substantially lower mass than uniform-over-`p` would predict

#### Scenario: Pratola §3.1 worked example reproduces
- **GIVEN** Pratola §3.1's worked example tree, `cov_correlation` matrix, and candidate
- **WHEN** the proposal log ratio is computed
- **THEN** the value matches Pratola's reference within 1e-5 absolute tolerance


### Requirement: The bartz `Moves` Module carries a unified `move_type` enum for three-stage MCMC dispatch

The bartz `Moves` equinox Module in `bartz.mcmcstep._moves` SHALL be extended with the following per-chain-per-tree fields, shared between rotation and perturb-CV:

- `move_type: UInt[Array, '*chains num_trees']` — `0=grow`, `1=prune`, `2=rotate`, `3=perturb_cv`. Replaces the existing `grow: Bool[Array, '*chains num_trees']` boolean (which encoded only 0/1).
- `prop_var_tree: UInt[Array, '*chains num_trees 2**(d-1)']` — proposed `var_tree` from the non-local primitive (used in Stage 3 final-apply when `move_type >= 2`).
- `prop_split_tree: UInt[Array, '*chains num_trees 2**(d-1)']` — proposed `split_tree` from the non-local primitive (used in Stage 3 final-apply when `move_type >= 2`).
- `prop_log_proposal_ratio: Float32[Array, '*chains num_trees']` — log of the proposal ratio for the non-local move; meaningless when `move_type < 2`.

The function `propose_moves` SHALL accept optional `rotate_prob: float = 0.0` and `perturb_cv_prob: float = 0.0` parameters. When both are zero, the function SHALL produce a `Moves` value byte-identical to current HEAD behaviour — the new `move_type` field encodes the same grow/prune partition as the prior `grow` bool (0/1), and rotation-specific arrays may carry any initial values but downstream stages never read them. When at least one is non-zero, each tree independently draws a single uniform variable; the three-tier interval `[0, r) ∪ [r, r+p) ∪ [r+p, 1)` selects rotate / perturb-CV / grow-prune respectively, where `r = rotate_prob` and `p = perturb_cv_prob`. The `rotate_prob + perturb_cv_prob <= 1.0` precondition is enforced at `GPUBCFConfig.__post_init__` (see `bcf-public-api`); `propose_moves` documents the precondition in its docstring but does NOT re-check at runtime (a Python check inside a JIT'd function is fragile, and config-level enforcement already prevents the violation).

#### Scenario: Both probabilities zero produces byte-identical Moves shape
- **WHEN** `propose_moves(key, forest, rotate_prob=0.0, perturb_cv_prob=0.0)` is called
- **THEN** the returned `Moves` value's grow/prune-specific fields match the result of calling `propose_moves(key, forest)` (HEAD behaviour) byte-for-byte
- **AND** `move_type` values are all in `{0, 1}` (no `2` or `3`)
- **AND** the grow/prune partition encoded by `move_type` matches what `grow` would have encoded at HEAD

#### Scenario: rotate_prob > 0, perturb_cv_prob = 0 mixes rotation with grow/prune
- **GIVEN** a forest with `num_trees = 100`, `rotate_prob = 0.2`, `perturb_cv_prob = 0.0`, and a deterministic PRNG key
- **WHEN** `propose_moves(key, forest, rotate_prob=0.2, perturb_cv_prob=0.0)` is called
- **THEN** `(move_type == 2).sum()` falls within Binomial(100, 0.2) high-probability interval `[12, 28]`
- **AND** `(move_type == 3).sum() == 0`
- **AND** the remaining trees have `move_type ∈ {0, 1}`

#### Scenario: Both probabilities positive mixes all three families
- **GIVEN** a forest with `num_trees = 100`, `rotate_prob = 0.2`, `perturb_cv_prob = 0.2`, and a deterministic PRNG key
- **WHEN** `propose_moves(key, forest, rotate_prob=0.2, perturb_cv_prob=0.2)` is called
- **THEN** `(move_type == 2).sum()` falls within Binomial(100, 0.2) high-probability interval `[12, 28]`
- **AND** `(move_type == 3).sum()` falls within Binomial(100, 0.2) high-probability interval `[12, 28]`
- **AND** `(move_type < 2).sum() ≈ 60` (within Binomial(100, 0.6) high-probability interval `[51, 69]`)

#### Scenario: Probabilities summing above 1 are blocked at config construction (not at propose_moves)
- **WHEN** `GPUBCFConfig(rotate_prob=0.6, perturb_cv_prob=0.5)` is constructed (see `bcf-public-api` modified requirement)
- **THEN** `ValueError` is raised from `__post_init__` before any MCMC step runs
- **AND** `propose_moves` does NOT need to defend against the violation because callers cannot reach it with violating inputs (no runtime re-check inside the JIT boundary)


### Requirement: All three bartz MCMC stages dispatch on `move_type >= 2` to a shared full-recompute path

The three-stage MCMC step in `bartz.mcmcstep._step` SHALL branch on `move.move_type >= 2` such that both rotation (`move_type == 2`) and perturb-CV (`move_type == 3`) take the same full-recompute path through all three stages.

**Stage 1 (`accept_moves_parallel_stage`)** — for each tree:
- If `move_type >= 2`: compute new leaf indices via full `traverse_forest(X, prop_var_tree, prop_split_tree)` rather than `apply_grow_to_indices`.
- If `move_type < 2`: existing grow/prune fast path unchanged.

**Stage 2 (`accept_move_and_sample_leaves`)** — for each tree:
- If `move_type >= 2`: compute log-likelihood ratio via full marginal-likelihood recompute over the new leaf assignment; sample new leaf parameters via fresh sufficient-statistics + posterior path (no prelf shortcut).
- If `move_type < 2`: existing O(1) prelkv ratio + prelf leaf-sample fast path unchanged.

**Stage 3 (`accept_moves_final_stage`)** — for each tree:
- If accepted and `move_type >= 2`: copy `prop_var_tree` and `prop_split_tree` into the persistent tree state, and the new leaf indices computed in Stage 1 overwrite the persistent leaf-index state.
- If accepted and `move_type < 2`: existing one-position-toggle path unchanged.

The branch in each stage uses `lax.cond` (not Python static dispatch) since `move_type` is a runtime per-tree value when either probability > 0.

#### Scenario: Accepted rotation updates persistent tree state correctly
- **GIVEN** a tree where a rotation is proposed (`move_type=2`) and accepted (forced via mocked log-likelihood ratio + log-uniform draw)
- **WHEN** the full MCMC step completes
- **THEN** the persistent `var_tree` equals `prop_var_tree`
- **AND** the persistent `split_tree` equals `prop_split_tree`
- **AND** the persistent `leaf_indices` equals `traverse_forest(X, prop_var_tree, prop_split_tree)`

#### Scenario: Accepted perturb-CV updates persistent tree state correctly
- **GIVEN** a tree where a perturb-CV is proposed (`move_type=3`) and accepted (forced via mocked log-likelihood ratio + log-uniform draw)
- **WHEN** the full MCMC step completes
- **THEN** the persistent `var_tree` equals `prop_var_tree` (which differs from pre-step `var_tree` at exactly one heap position)
- **AND** the persistent `split_tree` equals `prop_split_tree`
- **AND** the persistent `leaf_indices` equals `traverse_forest(X, prop_var_tree, prop_split_tree)`

#### Scenario: Rejected non-local move leaves persistent tree state unchanged
- **GIVEN** a tree where a non-local move (either rotation or perturb-CV) is proposed and rejected (forced via mocked log-likelihood ratio + log-uniform draw)
- **WHEN** the full MCMC step completes
- **THEN** the persistent `var_tree`, `split_tree`, and `leaf_indices` equal their pre-step values

#### Scenario: Bartz grow/prune test suite passes unchanged
- **WHEN** the bartz fork's own test suite is run with both `rotate_prob` and `perturb_cv_prob` defaulting to 0.0
- **THEN** all existing tests pass without modification
- **AND** the regression test confirms `propose_moves(key, forest)` and `propose_moves(key, forest, rotate_prob=0.0, perturb_cv_prob=0.0)` produce byte-identical output (modulo the structural reshape of `grow` bool → `move_type` uint8, where `move_type` values are exactly `grow.astype(uint8)` post-rewrite)


### Requirement: Pytyche proposal wrappers gate non-local moves with min_samples_leaf

The system SHALL provide `_propose_rotate_single_tree(key, var_tree, split_tree, X_binned, max_split, p_nonterminal, min_samples_leaf)` and `_propose_perturb_cv_single_tree(key, var_tree, split_tree, X_binned, max_split, p_nonterminal, min_samples_leaf, cov_correlation)` in `pytyche.bcf.hurdle.proposals` that wrap the corresponding bartz primitives and additionally:

- Compute proposed leaf indices via `traverse_forest(X_binned, prop_var, prop_split)`.
- Count observations per proposed leaf and set `allowed = False` if any occupied leaf has fewer than `min_samples_leaf` observations.
- Return the same six-tuple shape as `_propose_single_tree_with_move` plus the extended `HurdleMove` carrying the appropriate `move_type` (2 for rotation, 3 for perturb-CV).

The `HurdleMove` NamedTuple SHALL replace the existing `grow: jax.Array` bool field with `move_type: jax.Array` uint8 carrying the enum `0=grow, 1=prune, 2=rotate, 3=perturb_cv`. The `node`, `left`, `right` fields are sentinel zeros for rotation and perturb-CV moves (downstream code branches on `move_type` and never reads these for non-local moves).

#### Scenario: Rotation proposal passes min_samples_leaf check when leaves are populated
- **GIVEN** a rotation proposal where every leaf in the proposed tree has at least `min_samples_leaf` observations
- **WHEN** `_propose_rotate_single_tree` is called
- **THEN** the returned `allowed` is `True`
- **AND** `move.move_type` is `2`

#### Scenario: Rotation proposal fails min_samples_leaf check when a leaf is sparse
- **GIVEN** a rotation proposal where at least one occupied leaf in the proposed tree has fewer than `min_samples_leaf` observations
- **WHEN** `_propose_rotate_single_tree` is called
- **THEN** the returned `allowed` is `False`

#### Scenario: Perturb-CV proposal passes min_samples_leaf check when leaves are populated
- **GIVEN** a perturb-CV proposal where every leaf in the proposed tree has at least `min_samples_leaf` observations
- **WHEN** `_propose_perturb_cv_single_tree` is called
- **THEN** the returned `allowed` is `True`
- **AND** `move.move_type` is `3`

#### Scenario: Perturb-CV proposal fails min_samples_leaf check when a leaf is sparse
- **GIVEN** a perturb-CV proposal where the new rule reroutes observations such that an occupied leaf falls below `min_samples_leaf`
- **WHEN** `_propose_perturb_cv_single_tree` is called
- **THEN** the returned `allowed` is `False`


### Requirement: Pytyche `_hurdle_step_forest` Stage-1 and Stage-2 dispatch are both Python-level static branches at the chunk-fn builder

The dispatch between fast-path (grow/prune O(1) prelkv) and slow-path (full-recompute) bodies SHALL be a Python-level static branch on `(rotate_prob > 0) or (perturb_cv_prob > 0)`, computed at `_get_chunk_fns` build time and captured in the JIT closure. There SHALL NOT be a `lax.cond(move_type >= 2, ...)` at the per-tree level inside the sequential body — vmap-batched `lax.cond` materialises both branches at runtime per the JAX docs, which would break the cost intent of the config flag.

**Stage-1 dispatch** in `_hurdle_step_forest`:
- If both probabilities are zero (Python-level static): the existing grow/prune proposal path is the only code traced and compiled. No rotation / perturb-CV PRNG keys consumed; no non-local arrays allocated.
- If at least one is positive (Python-level static): grow/prune, rotation, and perturb-CV proposals are computed per tree under vmap, with the per-tree selection driven by a single uniform draw and the three-tier interval `[0, r) ∪ [r, r+p) ∪ [r+p, 1)`. The selected proposal populates the `HurdleMove` (with `move_type` set appropriately).

**Stage-2 dispatch** is also a Python-level static branch at the chunk-fn builder:
- If both probabilities are zero: `sequential_body_nn` (existing fast path) — O(1) prelkv lml-ratio + prelf leaf-sample shortcuts, unchanged from HEAD.
- If at least one is positive: `sequential_body_full_recompute` (new slow path) — invokes `_log_marginal_hurdle_ratio_nn(...)` for the lml ratio and `_sample_leaves_full_recompute(...)` for the leaf posterior, for **all** trees regardless of `move_type`. The slow path is a strict generalisation of the fast path; for grow/prune moves it returns the same answer up to numerical precision but pays more wall-clock per tree.

The Stage-2 dispatch SHALL apply ONLY in the NN severity path (`per_leaf_gamma = False`). The NG severity path SHALL NOT handle rotation or perturb-CV (the NG path is excluded by `fit_joint_hurdle_bcf` entry-validation; see the `bcf-public-api` modified spec).

#### Scenario: Both probabilities zero traces and compiles the existing step exactly
- **GIVEN** two fits with identical inputs, one at `(rotate_prob, perturb_cv_prob) = (0.0, 0.0)` (defaults) and one at HEAD prior to this change
- **WHEN** Layer-3 fingerprints are computed for each
- **THEN** the fingerprints are byte-identical (no PRNG drift, no XLA codegen drift)

#### Scenario: Either probability positive with per_leaf_gamma=True is rejected at entry
- **GIVEN** `GPUBCFConfig(rotate_prob=0.2, per_leaf_gamma=True)` OR `GPUBCFConfig(perturb_cv_prob=0.2, per_leaf_gamma=True)`
- **WHEN** `fit_joint_hurdle_bcf(...)` is invoked
- **THEN** a `ValueError` is raised with a message naming the non-zero probability field and `per_leaf_gamma` and explaining the incompatibility

#### Scenario: Either probability positive with per_leaf_gamma=False completes a smoke fit
- **GIVEN** `GPUBCFConfig(rotate_prob=0.2, perturb_cv_prob=0.2, per_leaf_gamma=False)` plus a small smoke-test dataset
- **WHEN** `fit_joint_hurdle_bcf(...)` is invoked
- **THEN** the fit completes without error
- **AND** the returned `JointGPUBCFResult` has the same field shapes as a `(rotate_prob, perturb_cv_prob) = (0, 0)` fit on the same data


### Requirement: Non-local leaf-posterior helper recomputes counts, suff-stats, and posterior from scratch

The system SHALL provide `_sample_leaves_full_recompute(key, final_leaf_indices, r_conv, r_sev, conv_mask, basis, tau_conv, tau_sev, sigma2_sev, noise_a, noise_b, tree_size)` in `pytyche.bcf.lml` that, given the post-accept leaf assignment, scatters residuals into the new leaves, computes leaf-level sufficient statistics per channel, derives the Normal-Normal posterior mean / SD per leaf, samples new leaf parameters, and returns `(alpha_new, beta_new)` arrays of shape `(tree_size,)`.

This helper SHALL NOT consume prelkv or prelf factors from Stage 1, since those are keyed at `move.node` / `move.left` / `move.right` and are not valid for a rotation or perturb-CV move where more than three leaves may have moved.

The same helper services both rotation (`move_type == 2`) and perturb-CV (`move_type == 3`) AND grow/prune moves (`move_type ∈ {0, 1}`) when invoked via the `sequential_body_full_recompute` path — it is a strict generalisation of the prelkv/prelf shortcut and produces the same posterior draws (up to FP rounding) on grow/prune moves where both paths overlap.

Additionally, the system SHALL fuse the two 8-channel scatters in `_log_marginal_hurdle_ratio_nn` (one for `old_li`, one for `prop_li`) into a single 16-channel scatter — both leaf assignments are scanned in one pass over the n observations. This halves the index-read bandwidth on the slow path and is part of v1 scope.

#### Scenario: Output shapes match prelf shortcut output shapes
- **WHEN** `_sample_leaves_full_recompute(...)` is invoked with valid inputs at `tree_size = 63`
- **THEN** `alpha_new` and `beta_new` each have shape `(63,)` and dtype `float32`

#### Scenario: Matches a hand-computed Normal-Normal posterior reference
- **GIVEN** a tree with a fixed leaf assignment, fixed residuals, and fixed channel-prior precisions (`tau_conv`, `tau_sev`) — small enough that the per-leaf Normal-Normal posterior `(mean, sd)` can be computed in NumPy by hand and a sample can be drawn against a fixed PRNG key
- **WHEN** `_sample_leaves_full_recompute(...)` is invoked with the same inputs and PRNG key
- **THEN** the returned `(alpha_new, beta_new)` matches the hand-computed reference within 1e-5 absolute tolerance per leaf


### Requirement: Move-type encoding extends topology diagnostics with rotation and perturb-CV markers

The per-iter `move_type` tag emitted into `TopologyHistory` SHALL be populated directly from `move.move_type` (the unified enum on `HurdleMove`). The encoding is `0=grow, 1=prune, 2=rotate, 3=perturb_cv`.

This extends the convention already established by `bcf-topology-diagnostics` (which reserves 2 for rotation; see that capability's modified spec in this change for `move_type==3` perturb-CV addition).

#### Scenario: Rotation moves are tagged with move_type == 2
- **GIVEN** a fit with `rotate_prob = 0.2`, `retain_topology_history = True`, and a tree where the proposal at iter `t` was a rotation
- **WHEN** `result.topology_history.move_type[chain, t, tree_index]` is accessed
- **THEN** the value is `2`

#### Scenario: Perturb-CV moves are tagged with move_type == 3
- **GIVEN** a fit with `perturb_cv_prob = 0.2`, `retain_topology_history = True`, and a tree where the proposal at iter `t` was a perturb-CV
- **WHEN** `result.topology_history.move_type[chain, t, tree_index]` is accessed
- **THEN** the value is `3`


### Requirement: Plain cutpoint-perturbation step is a faithful OpenBT `brt::pertcv` port

The system SHALL provide `step_perturb(key, bart) -> State` in `bartz.mcmcstep._step`, a faithful port of the non-change-of-variable branch of OpenBT's `brt::pertcv` (`brtmoves.cpp:211-300`). It implements the Pratola 2016 §3 plain cutpoint-perturbation move.

`step_perturb` runs once per sweep, after `step_trees`, gated on the JIT-static `bart.forest.perturb_enabled` flag (default `False`). For every internal node of every tree, in one pass per tree, it:

1. Computes the ancestor- and descendant-constrained valid cutpoint range `[L, U]` for the node's variable (faithful port of OpenBT `getLU`).
2. Proposes a new cutpoint uniformly from the window `[floor(c − half), floor(c + half)] ∩ [L, U]`, where `half = pertalpha · (U − L + 1) / 2` and `pertalpha` is the per-tree window-width fraction.
3. Accepts by the Metropolis–Hastings log-ratio `log(fwd_w) − log(rev_w) + lml_ratio`, where `fwd_w` / `rev_w` are the forward / reverse window sizes and `lml_ratio` is the integrated (leaf-marginalized) log-likelihood ratio. There is no prior term (the splitting variable is fixed and the cutpoint prior is uniform).
4. Hard-rejects (`minperbot` veto) any proposal that would leave an occupied leaf with fewer than `min_points_per_leaf` observations.

After the per-node sweep, leaf values are re-drawn from their conjugate Normal posterior under the final structure and residuals are updated.

This move is distinct from the `propose_perturb_cv` change-of-variable primitive: `step_perturb` fixes the splitting variable and only moves the cutpoint, and it is a per-sweep step over ALL internal nodes (not a `move_type` competing with grow/prune on one node per tree).

**Known limitation (accepted scope).** Faithful to OpenBT, this MH computes the proposal ratio from window sizes only and does not check that the current cutpoint lies inside the reverse window. The asymmetric `floor` window therefore violates detailed balance at window edges, biasing the chain's stationary law slightly toward low cutpoints. OpenBT's `brt::pertcv` has the identical defect. This is documented in `docs/scratch/perturb-detailed-balance-defect.md`, asserted-but-`xfail`ed by `TestStepPerturbDetailedBalance`, and scheduled for a follow-up correction. It is explicitly NOT in scope for this change, whose goal is reproducing OpenBT's published posterior-calibration behaviour — which was itself produced by this sampler.

#### Scenario: perturb_enabled = False produces a byte-identical step
- **WHEN** `step` is run with `bart.forest.perturb_enabled = False` (the default)
- **THEN** every `Forest` field is byte-identical to a `step` run at HEAD (no PRNG drift, no extra keys consumed)

#### Scenario: step_perturb preserves the residual identity
- **GIVEN** a perturb-enabled state satisfying `y == offset + sum_trees + resid`
- **WHEN** `step_perturb` is applied
- **THEN** the identity `y == offset + sum_trees + resid` still holds within 1e-5 absolute tolerance

#### Scenario: post-perturb cutpoints stay in the admissible range
- **GIVEN** a perturb-enabled state
- **WHEN** `step_perturb` is applied
- **THEN** every internal node's cutpoint is a positive integer within its `[L, U]` admissible range

#### Scenario: accept probability matches OpenBT brt::pertcv
- **GIVEN** a single internal node with fixed `(oldc, propc, L, U, pertalpha)` and fixed old/new integrated log-marginals
- **WHEN** the `step_perturb` MH acceptance probability is computed
- **THEN** it equals OpenBT's `alpha = min(1, (bi−ai+1)/(oldbi−oldai+1) · exp(lmnew−lmold))` within 1e-6 absolute tolerance


### Requirement: Adaptive perturb-α tuning over a dedicated adapt phase

The system SHALL tune the per-tree perturb window-width fraction `pertalpha` by a multiplicative controller over a dedicated adapt phase — a faithful port of OpenBT `brt::adapt` (`brt.cpp:205-260`).

`Forest` SHALL carry `pertalpha: Float32[Array, ' num_trees']` — each tree adapts independently, matching OpenBT's per-`mb[j]` `mi.pertalpha`; the initial value is `0.1`. `Forest` SHALL also carry per-tree accumulators `perturb_proposal_count` and `perturb_accept_count`.

The bartz BART driver SHALL run three phases in order: an **adapt** phase of `nadapt` sweeps, a **burn** phase of `nskip` sweeps, and a **sample** phase of `ndpost` sweeps. `gbart` SHALL accept `nadapt: int = 500` and `adaptevery: int = 100`. `pertalpha` is updated only during the adapt phase; it is frozen for the burn and sample phases.

The adapt phase SHALL be implemented as a single `lax.scan` over `nadapt` steps with no host transfers and no Python callouts. The scan carry holds the MCMC state, `pertalpha`, the per-tree accumulators, and a step index. Each step performs the MCMC step (including `step_perturb`) and accumulates `perturb_proposal_count` / `perturb_accept_count`. Every `adaptevery` steps — `adaptevery` being a static Python int — a scalar `lax.cond` applies, per tree:

```
pert_rate = perturb_accept_count / perturb_proposal_count
pertalpha = clip(pertalpha · pert_rate / 0.44, 1/ncp1, 2.0)
perturb_accept_count = 0 ;  perturb_proposal_count = 1
```

where `ncp1 = max(max_split) + 1` and the target accept rate is `0.44`.

When `perturb_enabled = False` the adapt phase SHALL NOT run; `nadapt` and `adaptevery` are inert and the driver runs burn + sample only.

#### Scenario: pertalpha initialises to 0.1
- **WHEN** a perturb-enabled `Forest` is constructed via `init`
- **THEN** every entry of `pertalpha` equals `0.1`

#### Scenario: adapt controller moves the accept rate toward 0.44
- **GIVEN** a perturb-enabled fixture whose perturb accept rate at `pertalpha = 0.1` is far from `0.44`
- **WHEN** the `nadapt`-sweep adapt phase completes
- **THEN** the perturb accept rate measured over a subsequent block of sweeps is closer to `0.44` than the pre-adapt rate

#### Scenario: pertalpha is frozen after the adapt phase
- **GIVEN** a completed adapt phase producing `pertalpha_adapted`
- **WHEN** the burn and sample phases run
- **THEN** `pertalpha` is byte-identical to `pertalpha_adapted` at the end of the sample phase

#### Scenario: pertalpha stays within the clamp bounds
- **WHEN** the adapt phase runs
- **THEN** after every adapt update every entry of `pertalpha` lies in `[1/ncp1, 2.0]`

#### Scenario: perturb disabled runs no adapt phase
- **WHEN** a fit is run with `perturb_enabled = False`
- **THEN** no adapt phase runs, `nadapt` / `adaptevery` are inert, and the run is byte-identical to a HEAD run at the same `nskip` / `ndpost`
