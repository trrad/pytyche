## MODIFIED Requirements

### Requirement: TopologyHistory captures per-iter retention with explicit shape

The system SHALL provide a frozen dataclass `TopologyHistory` in `pytyche.bcf.diagnostics.topology` with the following fields and shape semantics:

- `hashes: np.ndarray` of dtype `uint64`, shape `(n_chains, n_iters_total, n_trees_total)` — topology hash (combined from the two uint32 lanes emitted by `topology_hash_lanes`) for every tree at every retained iteration
- `move_type: np.ndarray` of dtype `uint8`, shape `(n_chains, n_iters_total, n_trees_total)` — encodes the proposed move type for each tree at each iteration: `0` = grow proposal, `1` = prune proposal, **`2` = rotation proposal (Pratola 2016 §4)**, **`3` = perturb-within-change-of-variable proposal (Pratola 2016 §3.1)**. Other values are reserved for future move types and SHALL NOT be emitted by this change.
- `accepted: np.ndarray` of dtype `bool`, shape `(n_chains, n_iters_total, n_trees_total)` — whether the proposed move was accepted at each tree at each iteration
- `internal_node_count: np.ndarray` of dtype `int32`, shape `(n_chains, n_iters_total, n_trees_total)` — count of non-root heap positions where `split_tree != 0` (an upper bound on rotatable / perturbable internal nodes per Pratola 2016; the count does NOT account for split-rule constraints or min_samples_leaf, so it overestimates true admissibility)
- `burnin_iters: int` — number of leading iterations in `n_iters_total` that are burn-in (aggregate metrics condition on `iter >= burnin_iters` to exclude transient behaviour)
- `num_trees_mu: int` — split index between the mu (prognostic) forest and the tau (treatment) forest along the trees axis. The first `num_trees_mu` columns are prognostic; the remaining `n_trees_total - num_trees_mu` columns are treatment.

#### Scenario: Shape and dtype contract
- **GIVEN** a `JointGPUBCFResult` returned from a fit with `retain_topology_history=True`, with `num_chains=4`, `num_burnin=200`, `num_mcmc=100`, `num_trees_mu=200`, `num_trees_tau=50`
- **WHEN** `result.topology_history` is accessed
- **THEN** the value is a `TopologyHistory` instance (not `None`)
- **AND** `topology_history.hashes.shape == (4, 300, 250)` with `dtype == np.uint64`
- **AND** `topology_history.move_type.shape == (4, 300, 250)` with `dtype == np.uint8`
- **AND** `topology_history.accepted.shape == (4, 300, 250)` with `dtype == np.bool_`
- **AND** `topology_history.internal_node_count.shape == (4, 300, 250)` with `dtype == np.int32`
- **AND** `topology_history.burnin_iters == 200`
- **AND** `topology_history.num_trees_mu == 200`

#### Scenario: Move-type encoding matches the canonical convention
- **GIVEN** a fit with `retain_topology_history=True` and a tree where the proposal at iteration `t` was a grow move
- **WHEN** `topology_history.move_type[chain, t, tree_index]` is accessed
- **THEN** the value is `0`
- **AND** if the proposal had been a prune, the value would be `1`
- **AND** if the proposal had been a rotation, the value would be `2`
- **AND** if the proposal had been a perturb-CV, the value would be `3`

#### Scenario: Default-off behaviour is bit-identical
- **GIVEN** a `JointGPUBCFResult` returned from a fit with `retain_topology_history=False` (the default)
- **WHEN** `result.topology_history` is accessed
- **THEN** the value is `None`
- **AND** the fit's wall-clock time, output samples, and per-chain PRNG state at end-of-fit are bitwise-identical to the same fit at HEAD prior to this change (no PRNG consumption shift, no XLA codegen change on the default code path)

#### Scenario: Retention works uniformly across per_leaf_gamma=True and per_leaf_gamma=False
- **GIVEN** two `GPUBCFConfig` instances differing only in `per_leaf_gamma` (one `False`, one `True`), both with `retain_topology_history=True`
- **WHEN** `fit_joint_hurdle_bcf` is invoked with each, on identical inputs
- **THEN** both fits return a populated `topology_history` (not `None`)
- **AND** both `topology_history` instances have the same dtypes and shapes per the "Shape and dtype contract" scenario
- **AND** both `topology_history` instances have a populated `move_type` channel containing the canonical 0=grow/1=prune encoding

#### Scenario: Rotation moves are tagged with move_type == 2
- **GIVEN** a fit with `GPUBCFConfig(rotate_prob=0.2, per_leaf_gamma=False, retain_topology_history=True)` and a tree where the proposal at iteration `t` was a rotation
- **WHEN** `topology_history.move_type[chain, t, tree_index]` is accessed
- **THEN** the value is `2`

#### Scenario: Perturb-CV moves are tagged with move_type == 3
- **GIVEN** a fit with `GPUBCFConfig(perturb_cv_prob=0.2, per_leaf_gamma=False, retain_topology_history=True)` and a tree where the proposal at iteration `t` was a perturb-CV
- **WHEN** `topology_history.move_type[chain, t, tree_index]` is accessed
- **THEN** the value is `3`

### Requirement: Aggregate topology metrics are computed from a TopologyHistory

The system SHALL provide `compute_topology_metrics(history: TopologyHistory) -> dict[str, float | int]` in `pytyche.bcf.diagnostics.topology` that derives summary metrics from a retained history. Metrics MUST be computed over the post-burn-in iterations (`iter >= history.burnin_iters`). Returned values are `float` for rates / means / medians (with `float('nan')` permitted for empty-denominator rates) and `int` for raw count fields.

For each of the base metrics listed below, the returned dictionary MUST contain three keys: pooled (`topology.<base>`, computed over all `n_trees_total` trees), mu-only (`topology.mu.<base>`, computed over the first `num_trees_mu` columns of the trees axis), and tau-only (`topology.tau.<base>`, computed over the remaining columns).

Base metrics:
- `n_distinct_per_chain_tree_median` — for each (chain, tree) pair, count distinct uint64 hash values across post-burn-in iters; report the median across all (chain, tree) pairs in the slice
- `transition_rate_mean` — for each (chain, tree) pair, count adjacent iters where the hash changes (`hashes[c, t+1, k] != hashes[c, t, k]`); divide by number of adjacent pairs; report the mean across all (chain, tree) pairs in the slice
- `mean_run_length` — for each (chain, tree) pair, compute the mean length of constant-hash runs over post-burn-in iters; report the mean across all (chain, tree) pairs in the slice
- `internal_node_count_mean` — mean of `internal_node_count` across all (chain, iter, tree) post-burn-in entries in the slice
- `grow_accept_rate` — fraction of post-burn-in proposals with `move_type == 0` that were accepted; `float('nan')` if no grow proposals in the slice
- `prune_accept_rate` — fraction of post-burn-in proposals with `move_type == 1` that were accepted; `float('nan')` if no prune proposals in the slice
- **`rotate_accept_rate`** — fraction of post-burn-in proposals with `move_type == 2` that were accepted; `float('nan')` if no rotation proposals in the slice (e.g. when `rotate_prob = 0`)
- **`perturb_cv_accept_rate`** — fraction of post-burn-in proposals with `move_type == 3` that were accepted; `float('nan')` if no perturb-CV proposals in the slice (e.g. when `perturb_cv_prob = 0`)

Additionally, the returned dictionary MUST contain raw count fields per slice (pooled, mu-only, tau-only): `grow_proposal_count`, `grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count`, **`rotate_proposal_count`, `rotate_accepted_count`, `perturb_cv_proposal_count`, `perturb_cv_accepted_count`** so that callers can audit empty-denominator cases or recompute rates with custom semantics.

#### Scenario: Metric values lie in valid ranges
- **GIVEN** any valid `TopologyHistory` with at least 2 post-burn-in iterations
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** for each `key_prefix` in `{"topology.", "topology.mu.", "topology.tau."}`:
  - `transition_rate_mean ∈ [0, 1]`
  - `grow_accept_rate`, `prune_accept_rate`, **`rotate_accept_rate`, `perturb_cv_accept_rate`** each ∈ `[0, 1]` or are `float('nan')`
  - `n_distinct_per_chain_tree_median` ≥ 1
  - `mean_run_length` ≥ 1
  - `internal_node_count_mean` ≥ 0
  - all `*_proposal_count` and `*_accepted_count` fields are non-negative `int`

#### Scenario: rotate_accept_rate is NaN at (rotate_prob=0, perturb_cv_prob=0) defaults
- **GIVEN** a `TopologyHistory` produced by a fit at `GPUBCFConfig()` defaults — `rotate_prob == 0`, `perturb_cv_prob == 0`, `retain_topology_history=True`
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `topology.rotate_accept_rate`, `topology.mu.rotate_accept_rate`, `topology.tau.rotate_accept_rate` are each `float('nan')`
- **AND** `topology.perturb_cv_accept_rate`, `topology.mu.perturb_cv_accept_rate`, `topology.tau.perturb_cv_accept_rate` are each `float('nan')`
- **AND** `topology.rotate_proposal_count`, `topology.perturb_cv_proposal_count` are each `0` (and likewise for mu / tau slices)
- **AND** the grow/prune metrics remain populated with finite values (unchanged from HEAD behaviour for the default config)

#### Scenario: Rate fields are NaN when no proposals of that type exist
- **GIVEN** a `TopologyHistory` produced by a fit with `rotate_prob = 0` and `perturb_cv_prob = 0` (no rotation or perturb-CV proposals occur)
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `topology.rotate_accept_rate`, `topology.mu.rotate_accept_rate`, `topology.tau.rotate_accept_rate` are each `float('nan')`
- **AND** `topology.perturb_cv_accept_rate`, `topology.mu.perturb_cv_accept_rate`, `topology.tau.perturb_cv_accept_rate` are each `float('nan')`
- **AND** `topology.rotate_proposal_count`, `topology.mu.rotate_proposal_count`, `topology.tau.rotate_proposal_count` are each `0`
- **AND** `topology.perturb_cv_proposal_count`, `topology.mu.perturb_cv_proposal_count`, `topology.tau.perturb_cv_proposal_count` are each `0`
- **AND** the grow/prune metrics are populated with finite values

#### Scenario: Rate fields are populated when proposals of that type exist
- **GIVEN** a `TopologyHistory` produced by a fit with `rotate_prob = 0.2` and `perturb_cv_prob = 0.2` long enough to generate at least one proposal of each type per slice
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `topology.rotate_accept_rate`, `topology.mu.rotate_accept_rate`, `topology.tau.rotate_accept_rate` are each finite `float` in `[0, 1]`
- **AND** `topology.perturb_cv_accept_rate`, `topology.mu.perturb_cv_accept_rate`, `topology.tau.perturb_cv_accept_rate` are each finite `float` in `[0, 1]`
- **AND** `topology.rotate_proposal_count = topology.mu.rotate_proposal_count + topology.tau.rotate_proposal_count`
- **AND** `topology.perturb_cv_proposal_count = topology.mu.perturb_cv_proposal_count + topology.tau.perturb_cv_proposal_count`
- **AND** `topology.rotate_accepted_count ≤ topology.rotate_proposal_count`
- **AND** `topology.perturb_cv_accepted_count ≤ topology.perturb_cv_proposal_count`

#### Scenario: Pooled and per-forest slices are consistent for non-local proposal counts
- **GIVEN** a populated `TopologyHistory` with at least one rotation proposal and at least one perturb-CV proposal
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `topology.rotate_proposal_count == topology.mu.rotate_proposal_count + topology.tau.rotate_proposal_count`
- **AND** `topology.perturb_cv_proposal_count == topology.mu.perturb_cv_proposal_count + topology.tau.perturb_cv_proposal_count`
- **AND** `topology.rotate_accepted_count == topology.mu.rotate_accepted_count + topology.tau.rotate_accepted_count`
- **AND** `topology.perturb_cv_accepted_count == topology.mu.perturb_cv_accepted_count + topology.tau.perturb_cv_accepted_count`
