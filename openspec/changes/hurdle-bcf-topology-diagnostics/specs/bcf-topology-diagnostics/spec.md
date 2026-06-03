## ADDED Requirements

### Requirement: Topology hash is stable, deterministic, and structure-sensitive

The system SHALL provide a pure function `topology_hash_lanes(var_tree, split_tree) -> tuple[jnp.uint32, jnp.uint32]` in `pytyche.bcf.diagnostics.topology` that maps a bartz-encoded heap tree to a pair of uint32 hash lanes (combined ~64-bit entropy). The hash MUST be deterministic given the input arrays, identical for two trees with identical *canonicalized* `(var_tree, split_tree)` arrays (where canonicalization zeros `var_tree` at positions with `split_tree == 0`, since bartz uses `split_tree == 0` as the leaf flag per `bartz-ref/src/bartz/grove.py:237`), sensitive to any structurally-meaningful single-element change in either array, insensitive to leaf-parameter values (alpha/beta/gamma), and computable inside a JAX trace (JIT- and vmap-compatible) without requiring `jax_enable_x64`.

A companion host-side helper `combine_lanes(hash_lo: np.uint32, hash_hi: np.uint32) -> np.uint64` SHALL combine the two lanes into a single NumPy `uint64` value for storage and comparison in `TopologyHistory`.

#### Scenario: Determinism within a process
- **WHEN** `topology_hash_lanes(var_tree, split_tree)` is invoked twice with identical inputs in the same process
- **THEN** both invocations return identical `(uint32, uint32)` pairs
- **AND** the pair is identical across calls from inside vs outside a `jax.jit` boundary
- **AND** the pair is identical when invocation runs with default JAX configuration (i.e. `jax.config.jax_enable_x64 == False`)

#### Scenario: Insensitive to leaf parameters
- **GIVEN** a tree `T` with canonical `var_tree=v, split_tree=s` and three different `(alpha_tree, beta_tree, gamma_tree)` triples
- **WHEN** `topology_hash_lanes(v, s)` is invoked
- **THEN** the same `(lo, hi)` pair is returned for all three cases (leaf parameters do not enter the hash input)

#### Scenario: Insensitive to stale var_tree values at leaf positions
- **GIVEN** two trees `T1` and `T2` with identical `split_tree` arrays, where `split_tree[k] == 0` at some heap position `k`, and `var_tree[k]` differs between the two (one carries a residual non-zero value at the leaf position, the other is zero)
- **WHEN** `topology_hash_lanes` is invoked on each
- **THEN** both invocations return the same `(lo, hi)` pair (canonicalization zeros `var_tree` where `split_tree == 0` before hashing)

#### Scenario: Sensitive to single-element mutation of an internal node
- **GIVEN** a tree `T` with `split_tree[k] != 0` at some heap position `k`
- **WHEN** the value at `var_tree[k]` or `split_tree[k]` is changed to any different valid value, holding the rest of the arrays fixed
- **THEN** `topology_hash_lanes` returns a different `(lo, hi)` pair with probability ≥ 1 − 2^-32 (effectively always at our scales)

#### Scenario: Vmap-friendly across trees
- **WHEN** `jax.vmap(topology_hash_lanes)(var_trees, split_trees)` is invoked on stacked `(num_trees, tree_size)` arrays
- **THEN** the result is a pair of arrays each with shape `(num_trees,)` and dtype `uint32`
- **AND** element `i` of each lane equals the corresponding lane of `topology_hash_lanes(var_trees[i], split_trees[i])`

#### Scenario: combine_lanes produces a stable uint64 mapping
- **WHEN** `combine_lanes(lo, hi)` is invoked with arbitrary uint32 inputs
- **THEN** the returned value equals `(np.uint64(hi) << 32) | np.uint64(lo)`
- **AND** the result is dtype `np.uint64`

### Requirement: TopologyHistory captures per-iter retention with explicit shape

The system SHALL provide a frozen dataclass `TopologyHistory` in `pytyche.bcf.diagnostics.topology` with the following fields and shape semantics:

- `hashes: np.ndarray` of dtype `uint64`, shape `(n_chains, n_iters_total, n_trees_total)` — topology hash (combined from the two uint32 lanes emitted by `topology_hash_lanes`) for every tree at every retained iteration
- `move_type: np.ndarray` of dtype `uint8`, shape `(n_chains, n_iters_total, n_trees_total)` — encodes the proposed move type for each tree at each iteration: `0` = grow proposal, `1` = prune proposal. Other values are reserved for future move types (e.g. rotate=2, perturb-cv=3) and SHALL NOT be emitted by this change.
- `accepted: np.ndarray` of dtype `bool`, shape `(n_chains, n_iters_total, n_trees_total)` — whether the proposed move was accepted at each tree at each iteration
- `internal_node_count: np.ndarray` of dtype `int32`, shape `(n_chains, n_iters_total, n_trees_total)` — count of non-root heap positions where `split_tree != 0` (an upper bound on rotatable internal nodes per Pratola 2016 §4; the count does NOT account for split-rule constraints or min_samples_leaf, so it overestimates true rotation admissibility)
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
- **AND** both `topology_history` instances have a populated `move_type` channel containing the canonical 0=grow/1=prune encoding (verifies the NG path no longer discards the move metadata that `src/pytyche/bcf/hurdle/proposals.py:193` historically dropped on the floor)

### Requirement: Aggregate topology metrics are computed from a TopologyHistory

The system SHALL provide `compute_topology_metrics(history: TopologyHistory) -> dict[str, float | int]` in `pytyche.bcf.diagnostics.topology` that derives summary metrics from a retained history. Metrics MUST be computed over the post-burn-in iterations (`iter >= history.burnin_iters`). Returned values are `float` for rates / means / medians (with `float('nan')` permitted for empty-denominator rates) and `int` for the four raw proposal-count fields.

For each of the base metrics listed below, the returned dictionary MUST contain three keys: pooled (`topology.<base>`, computed over all `n_trees_total` trees), mu-only (`topology.mu.<base>`, computed over the first `num_trees_mu` columns of the trees axis), and tau-only (`topology.tau.<base>`, computed over the remaining columns).

Base metrics:
- `n_distinct_per_chain_tree_median` — for each (chain, tree) pair, count distinct uint64 hash values across post-burn-in iters; report the median across all (chain, tree) pairs in the slice
- `transition_rate_mean` — for each (chain, tree) pair, count adjacent iters where the hash changes (`hashes[c, t+1, k] != hashes[c, t, k]`); divide by number of adjacent pairs; report the mean across all (chain, tree) pairs in the slice
- `mean_run_length` — for each (chain, tree) pair, compute the mean length of constant-hash runs over post-burn-in iters; report the mean across all (chain, tree) pairs in the slice
- `internal_node_count_mean` — mean of `internal_node_count` across all (chain, iter, tree) post-burn-in entries in the slice
- `grow_accept_rate` — fraction of post-burn-in proposals with `move_type == 0` that were accepted (mean across post-burn-in entries in the slice); `float('nan')` if no grow proposals were made in the slice
- `prune_accept_rate` — fraction of post-burn-in proposals with `move_type == 1` that were accepted; `float('nan')` if no prune proposals were made in the slice

Additionally, the returned dictionary MUST contain raw count fields per slice (pooled, mu-only, tau-only): `grow_proposal_count`, `grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count` (e.g., `topology.grow_proposal_count`, `topology.mu.grow_proposal_count`, etc.) so that callers can audit empty-denominator cases or recompute rates with custom semantics.

#### Scenario: Metric values lie in valid ranges
- **GIVEN** any valid `TopologyHistory` with at least 2 post-burn-in iterations
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** for each `key_prefix` in `{"topology.", "topology.mu.", "topology.tau."}`:
  - `metrics[key_prefix + "n_distinct_per_chain_tree_median"] >= 1.0` (chains always visit at least their initial topology)
  - `0.0 <= metrics[key_prefix + "transition_rate_mean"] <= 1.0`
  - `metrics[key_prefix + "mean_run_length"] >= 1.0`
  - `metrics[key_prefix + "internal_node_count_mean"] >= 0.0`
  - `metrics[key_prefix + "grow_accept_rate"]` is either NaN or in `[0.0, 1.0]`
  - `metrics[key_prefix + "prune_accept_rate"]` is either NaN or in `[0.0, 1.0]`
  - each of `grow_proposal_count`, `grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count` at `metrics[key_prefix + <count_name>]` is a non-negative integer

#### Scenario: Per-forest slicing
- **GIVEN** a `TopologyHistory` with `num_trees_mu=200`, `n_trees_total=250` (50 tau trees), where the mu and tau forests have visibly different topology mobility (mu hashes change frequently across iters; tau hashes are constant)
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `metrics["topology.mu.transition_rate_mean"] > 0.0`
- **AND** `metrics["topology.tau.transition_rate_mean"] == 0.0`
- **AND** the pooled `metrics["topology.transition_rate_mean"]` falls between the two (weighted by tree count)

#### Scenario: Frozen-chain synthetic trace produces transition_rate = 0 and run_length = n_iters
- **GIVEN** a synthetic `TopologyHistory` where `hashes` is constant across the iter axis for every (chain, tree), with `burnin_iters=0` and 100 total iters
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `metrics["topology.transition_rate_mean"] == 0.0`
- **AND** `metrics["topology.n_distinct_per_chain_tree_median"] == 1.0`
- **AND** `metrics["topology.mean_run_length"] == 100.0`

#### Scenario: Maximally mobile synthetic trace produces transition_rate = 1 and run_length = 1
- **GIVEN** a synthetic `TopologyHistory` where every adjacent iter has a different `hashes[c, t]` value for every (chain, tree)
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `metrics["topology.transition_rate_mean"] == 1.0`
- **AND** `metrics["topology.mean_run_length"] == 1.0`

#### Scenario: Empty-denominator accept rates are NaN
- **GIVEN** a `TopologyHistory` where, in the post-burn-in window, no tree-iter pair has `move_type == 1` (no prune proposals)
- **WHEN** `compute_topology_metrics(history)` is invoked
- **THEN** `metrics["topology.prune_accept_rate"]` is `float('nan')`
- **AND** `metrics["topology.prune_proposal_count"] == 0`

### Requirement: compute_slim_diagnostics exposes topology metrics when history is present

The function `pytyche.bcf.diagnostics.compute_slim_diagnostics` SHALL surface aggregate topology metrics when the input `BCFDiagnosticData` carries a non-None `topology_history` attribute. When the attribute is `None` (the default, when fits run with `retain_topology_history=False`), the returned dictionary MUST be byte-identical to the value returned before this change — no new keys, no removed keys.

#### Scenario: Topology keys appear when history is present
- **GIVEN** a `BCFDiagnosticData` with a populated `topology_history` field
- **WHEN** `compute_slim_diagnostics(diag)` is invoked
- **THEN** the returned dictionary contains the full `topology.*` key set produced by `compute_topology_metrics` (pooled + mu + tau variants of each base metric, plus the raw count fields)
- **AND** each value is a `float` (with NaN allowed for empty-denominator rates) or an `int` (for the count fields)

#### Scenario: Topology keys absent when history is None
- **GIVEN** a `BCFDiagnosticData` with `topology_history is None`
- **WHEN** `compute_slim_diagnostics(diag)` is invoked
- **THEN** no key in the returned dictionary starts with `topology.`
- **AND** every key returned matches the pre-change baseline output for the same input
