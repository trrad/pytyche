## Why

We've observed per-visitor 90% credible-interval coverage saturating at ~0.66 in
hurdle BCF across every local-MH sampler knob we've tested (GFR sweeps 0/5/10;
burn-in 200/1500; chain count 4/8; per-leaf gamma on/off — all sub-1-SE different
at paired n=25 on master-seed=20260509, 250k×4ch). R-hat (~1.0–1.05) and ESS
(30–200 per chain) suggest the chain is well-mixed at the σ² level, but those
metrics are not sensitive to **tree-structure stagnation** — the failure mode
Pratola (2016, *Bayesian Analysis*) identified in BART, where local MH proposals
keep the chain trapped on one tree topology and the missing structural variance
shows up as under-coverage (his Friedman example: cov90 53% trapped vs 96% with
rotation moves).

Before committing weeks of effort to alternative MH proposals (Pratola rotation,
PGBART), we need to confirm empirically whether tree-structure trapping even
applies to our hurdle BCF setup. A topology-stagnation diagnostic answers the
question and becomes a permanent observability layer for any future sampler
work.

## What Changes

- New module `pytyche.bcf.diagnostics.topology` providing:
  - Stable per-tree topology hash (`var_tree + split_tree` heap → two `uint32`
    lanes combined to NumPy `uint64` for host-side storage). Vmap-friendly
    so chains/trees can be hashed in parallel. Uses two uint32 lanes rather
    than int64 because JAX defaults disable x64 dtypes and we don't want to
    flip the global flag.
  - Per-iter retention pipeline (opt-in; the static flag governs the
    JIT-cache key on `_chunk_fn_cache` in
    `pytyche.bcf.hurdle.orchestration._make_chunk_fn`, the actual JIT
    boundary in our codebase)
  - Aggregate metrics over a retained history (each emitted as pooled + per-forest slices, `topology.<base>`, `topology.mu.<base>`, `topology.tau.<base>`):
    - `n_distinct_per_chain_tree_median` — distinct topology hashes per chain per tree, median across trees
    - `transition_rate_mean` — fraction of adjacent-iter pairs where the hash changes (mean)
    - `mean_run_length` — mean length of constant-hash runs per (chain, tree)
    - `internal_node_count_mean` — count of non-root heap positions where `split_tree != 0`, mean across iters (upper bound on rotatable internal edges per Pratola 2016 §4; does not account for split-rule or min_samples_leaf constraints)
    - `grow_accept_rate` / `prune_accept_rate` — proposal-type breakdown of acceptance (NaN when denominator is zero)
    - Companion raw counts: `grow_proposal_count`, `grow_accepted_count`, `prune_proposal_count`, `prune_accepted_count`
- New opt-in `GPUBCFConfig.retain_topology_history: bool = False` flag (mirrors
  the existing `retain_channel_samples` pattern) that requests per-iter hash
  retention from `fit_joint_hurdle_bcf`. Default `False` preserves current
  memory budget and result-shape behaviour.
- `JointGPUBCFResult` gains an optional `topology_history: TopologyHistory | None`
  field — populated only when the flag is set.
- `compute_slim_diagnostics` in `pytyche.bcf.diagnostics` extended to surface
  `topology.*` aggregate metrics when topology history is present (silently
  skipped otherwise so existing callers don't break).
- `scripts/calibration_sweep_v2.py` gains a `--retain-topology` flag that
  propagates the config option and lets a single sweep produce topology
  metrics in `summary.json`.
- New tests in `tests/test_bcf/test_topology.py`: hash determinism, sensitivity
  to single-rule mutations, transition-rate correctness on a synthetic trace,
  vmap correctness across chains/trees.
- Doc/notes update: a short report at `docs/concepts/topology-diagnostic-2026-05-10.md`
  (or similar dated location) capturing results of the first diagnostic sweep
  on current HEAD — 10 paired DGPs at 250k×4ch, master-seed=20260509 — and
  answering the motivating empirical question.

This is **purely additive observability**: no change to the sampler, no change
to existing result fields when the new flag is off, no change to existing
contract-test fingerprints. The new public surface (flag + history field +
metric keys) is opt-in.

## Capabilities

### New Capabilities

- `bcf-topology-diagnostics`: Stable per-tree topology hashing and aggregate
  mobility metrics (distinct-count, transition rate, mean run-length,
  internal-node count, proposal accept-rate breakdown — each emitted as
  pooled + per-forest (mu / tau) slices) computed over an MCMC trace.
  Defines the data structures (`TopologyHistory`), the hash invariants, and
  the aggregate metric semantics that downstream tooling and future sampler
  work depend on.

### Modified Capabilities

- `bcf-public-api`: Adds opt-in `retain_topology_history: bool` field to
  `GPUBCFConfig` and an optional `topology_history` field to
  `JointGPUBCFResult`. Both default to off / `None` so existing callers are
  unaffected.

## Impact

**Code**:
- `src/pytyche/bcf/diagnostics/topology.py` (new module)
- `src/pytyche/bcf/diagnostics/__init__.py` (re-export aggregate metric helpers)
- `src/pytyche/bcf/config.py` (`GPUBCFConfig.retain_topology_history`)
- `src/pytyche/bcf/hurdle/model.py` (`fit_joint_hurdle_bcf` populates
  `topology_history` when flag is set)
- `src/pytyche/bcf/hurdle/orchestration.py` (per-iter hash retention inside
  the multi-chain dispatch — only when flag set; default path unchanged)
- `pytyche.bcf.diagnostics.compute_slim_diagnostics` (consumes topology_history
  if present)
- `scripts/calibration_sweep_v2.py` (`--retain-topology` flag, threaded through
  to GPUBCFConfig)

**Tests**:
- `tests/test_bcf/test_topology.py` (new — hash determinism, mutation
  sensitivity, transition-rate, vmap correctness)
- `tests/test_bcf/test_contract.py` (a layer-1 test confirming retain flag
  defaults preserve existing result shape / fingerprints)

**Out of scope**:
- No new MH proposal types (rotation, perturb-CV, particle Gibbs)
- No change to the sampling algorithm or to PRNG consumption when
  `retain_topology_history=False`
- No coverage-fix work itself; this change only produces the diagnostic data
  needed to decide which coverage-fix direction to pursue

**Decision gates this change unblocks**:
- LOW mobility (few distinct topologies per chain, low transition rate):
  supports investing in proposal-design work (Pratola perturb-CV → rotation,
  or PGBART)
- HIGH structural mobility but cov90 still bad: meaningfully *weakens* the
  hypothesis that local-MH proposal stagnation is our primary bottleneck.
  Does NOT fully refute the case for richer proposals — non-local moves
  (rotations, particle Gibbs) can still improve **function-space / ensemble
  mixing** even when raw topology hashes are visibly cycling, since the
  forest's emergent prediction surface depends on the *joint* distribution
  over all 200 + 50 tree topologies, not just per-tree marginals. In that
  case, the cov90 ceiling pushes toward semiparametric posterior correction
  (Yiu-Fong-Holmes-Rousseau 2025) as the primary lever, with proposal
  redesign as a complementary (rather than load-bearing) follow-up.
  setup; pivots us toward semiparametric posterior correction
  (Yiu-Fong-Holmes-Rousseau 2025) as the real lever
- Ambiguous: motivates Pratola perturb-CV prototype as a more direct test
