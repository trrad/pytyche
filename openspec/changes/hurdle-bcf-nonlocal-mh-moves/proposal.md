## Why

BCF tau-forest credible intervals systematically undercover at large n. On
production hurdle DGPs at n=500k, default-config cov90 ≈ 0.55 against nominal
0.90 — i.e. **35 percentage points under nominal**. The prior-staircase +
tree-count + heteroscedastic-γ stack saturates around cov90 ≈ 0.55–0.66 on
high-heterogeneity DGPs and improves coverage **only by inflating posterior
width** — oracle per-leaf bias correction was tested across 13 configs and
*reduces* coverage. Every viable lever found to date operates through width
inflation, not bias reduction.

Kernel narrowness driven by sampler under-exploration of structural tree
topology modes is a strong candidate mechanism. Evidence: the
`hurdle-bcf-topology-diagnostics` change's mobility diagnostic shows chains
visit only 2–6 distinct topologies per (chain, tree) over 300 iters with
mean run-length 26–54 iters; pymc-bart's PGBART produces ~5× wider posteriors
than bartz grow/prune on Pratola's Friedman config. Pratola (2016, *Bayesian
Analysis* 11(3)) supplies a verified empirical anchor on BART m=200, n=5000,
Friedman, σ²=0.1, 5000+5000 iters — and **the calibration story favours
running both rotation and perturb-CV, not rotation alone**:

| Sampler                         | Accept | cov90 | Distance from nominal 0.90 |
|---------------------------------|-------:|------:|---------------------------:|
| Grow/prune only                 |   4%   | 0.53  | **−0.37** (severe under)   |
| + Rotation                      |  25%   | 0.96  | **+0.06** (over)           |
| + Rotation + Perturb-CV         |  65%   | 0.92  | **+0.02** (closest)        |

Rotation alone *over*-covers (96 vs nominal 90) — wasteful precision that
inflates downstream interval widths. Adding perturb-CV (Pratola §3.1
"Perturb Within Change-of-Variable", a preconditioned within-topology
rule-mutation proposal) **tightens calibration toward nominal (96 → 92)**
and lifts acceptance rate **2.6×** (25 → 65), meaning substantially lower
autocorrelation per iter and fewer iters required for the same effective
sample size. Rotation provides cross-topology mode mixing; perturb-CV
provides within-topology rule mixing — complementary mechanisms in the
same MH-proposal family.

This change adds **both** Pratola §4 tree-rotation **and** §3.1 perturb-CV
as new MH proposal types in our bartz fork, gated by independent per-tree-
per-iter probability flags (`rotate_prob` and `perturb_cv_prob`, both
default `0.0` — opt-in, byte-identical to current behaviour). Implementing
them together is justified because they share the same three-stage MCMC
dispatch infrastructure: both change leaf assignments (rotation transforms
topology; perturb-CV rewrites a rule that reroutes observations) → both
need full `traverse_forest` in Stage 1, full lml recompute in Stage 2, and
full structural apply in Stage 3. The grow/prune O(1) prelkv shortcut
applies to neither. Only the proposal primitives and their MH ratio
formulas differ.

## What Changes

- **NEW capability `bcf-nonlocal-mh-moves`**: Pratola §4 tree-rotation AND
  §3.1 perturb-within-change-of-variable MH proposal primitives. Pure-
  function operators over bartz heap-layout trees with detailed-balance
  MH ratios per Pratola eq (4) and the §3.1 derivation (eq (3)), exhaustive
  reversibility tests, and integration through bartz's three-stage MCMC
  pipeline. Implementation home: our bartz fork at
  `/var/home/tim/projects/bartz-ref` (editable install), exposing
  `bartz.mcmcstep.propose_rotate` and `bartz.mcmcstep.propose_perturb_cv`
  primitives for pytyche to consume. Both proposals share a unified
  `move_type` enum (`0=grow, 1=prune, 2=rotate, 3=perturb_cv`) and a
  single full-recompute dispatch path keyed at `move_type >= 2`. The
  perturb-CV proposal uses **full-sample correlations on raw X** for
  preconditioning per Pratola §3.1 (lines 974–975: "in practice we have
  used the full sample correlations in forming our change-of-variable
  proposal procedure").

- **REVISION 2026-05-16 — adds plain per-sweep perturb + adaptive α to
  `bcf-nonlocal-mh-moves`.** The Pratola Friedman replication established
  that the bartz↔OpenBT cov90 gap is driven by the perturb family, and
  that OpenBT runs `brt::pertcv` as a per-sweep step over *all* internal
  nodes (not a one-node `move_type`). Adds `step_perturb` (faithful port
  of OpenBT's non-chgv `brt::pertcv`) and per-tree adaptive `pertalpha`
  tuning (`brt::adapt`: multiplicative controller toward 0.44 accept, run
  over a dedicated adapt phase). `gbart` gains `nadapt` / `adaptevery`.
  The faithful port replicates OpenBT's known detailed-balance defect at
  the proposal-window edges; the correct perturb is deferred to a
  follow-up. See design.md "Revision 2026-05-16".

- **MODIFIED `bcf-public-api`**: `GPUBCFConfig` gains **two** new fields
  (28th and 29th): `rotate_prob: float = 0.0` and `perturb_cv_prob:
  float = 0.0`. Per-tree per-iter selection: draw `u ∼ U(0,1)`; if
  `u < rotate_prob` propose rotation; else if
  `u < rotate_prob + perturb_cv_prob` propose perturb-CV; else propose
  grow/prune. Both fields require `per_leaf_gamma=False` — rotated /
  perturbed leaves don't map onto old leaves, breaking the per-leaf γ
  carry-forward. Either probability > 0 combined with
  `per_leaf_gamma=True` is rejected at `fit_joint_hurdle_bcf` entry
  with a clear ValueError. Defaults of `(0.0, 0.0)` preserve byte-
  identical Layer-3 fingerprints.

- **MODIFIED `bcf-topology-diagnostics`** (from in-flight
  `hurdle-bcf-topology-diagnostics`): extends `move_type` to include
  `2=rotate` and `3=perturb_cv`, plus per-slice (pooled / mu / tau)
  metrics `rotate_{proposal,accepted}_count`, `rotate_accept_rate`,
  `perturb_cv_{proposal,accepted}_count`, `perturb_cv_accept_rate`.

- **NEW exploration script**
  `scripts/expl/pratola_friedman_replication.py` gains
  `--bartz-rotate-prob` and `--bartz-perturb-cv-prob` flags so the
  three published Pratola cells (grow/prune-only, +rotation,
  +rotation+perturb-CV) can be reproduced from one script.
  **NEW** `scripts/expl/bartz_nonlocal_bridge.py` runs vanilla
  regression on pytyche DGPs as the Phase-2 transferability check
  across rotate × perturb-CV grid.

- **MODIFIED** `scripts/calibration_sweep_v2.py` gains `--rotate-prob`
  and `--perturb-cv-prob` (comma-separated grids) for the Phase-4
  sweep, including `(0.0, 0.0)`, `(0.2, 0.0)`, `(0.0, 0.2)`, and
  `(0.2, 0.2)` ablation cells so the marginal contribution of each
  proposal type is isolable.

## Capabilities

### New Capabilities

- `bcf-nonlocal-mh-moves`: Pratola tree-rotation and perturb-within-
  change-of-variable MH proposal primitives over bartz heap-layout
  trees. Defines the rotation operator semantics
  (`R_rot ∘ R_cut ∘ R_merge`), the perturb-CV operator semantics
  (preconditioned change-of-variable plus cutpoint perturbation per
  Pratola §3.1), their detailed-balance MH ratio computations
  (Pratola eq (4) for rotation; §3.1 derivation for perturb-CV), the
  per-tree-per-iter three-tier Bernoulli selection mechanism, and the
  full-recompute leaf-sampling path shared by both proposal types
  when the grow/prune O(1) prelkv shortcut does not apply. Specifies
  the bartz integration boundary (two primitives: `propose_rotate`,
  `propose_perturb_cv`) and the pytyche wrappers that thread them
  through `_hurdle_step_forest`.

### Modified Capabilities

- `bcf-public-api`: Adds opt-in `rotate_prob: float = 0.0` and
  `perturb_cv_prob: float = 0.0` fields to `GPUBCFConfig`. Adds a
  runtime incompatibility check: either `rotate_prob > 0` OR
  `perturb_cv_prob > 0` combined with `per_leaf_gamma=True` raises
  `ValueError` at `fit_joint_hurdle_bcf` entry. Defaults of 0.0
  preserve byte-identical fingerprints and wall-clock behaviour vs
  HEAD.

- `bcf-topology-diagnostics`: Extends per-iter move-type tagging
  and aggregate proposal/accept counters to include rotation
  (`move_type==2`) and perturb-CV (`move_type==3`), with companion
  count and rate fields, each emitted pooled + per-forest (mu / tau).

## Impact

**bartz fork** (`/var/home/tim/projects/bartz-ref`):
- `src/bartz/mcmcstep/_rotate.py` — **NEW** rotation primitive
  (Pratola §4, Listing 1 in Appendix A).
- `src/bartz/mcmcstep/_perturb_cv.py` — **NEW** perturb-CV
  primitive (Pratola §3.1 preconditioned change-of-variable, eq (3)).
- `src/bartz/mcmcstep/_moves.py` — extend `Moves` equinox Module
  with a unified `move_type: UInt[Array, '*chains num_trees']`
  field plus `prop_var_tree` / `prop_split_tree` / `prop_log_ratio`
  fields shared by both new proposals. Extend `propose_moves` with
  optional `rotate_prob: float = 0.0` and `perturb_cv_prob: float = 0.0`
  arguments; byte-identical short-circuit when both are 0.
- `src/bartz/mcmcstep/_step.py` — branch all three stages
  (`accept_moves_parallel_stage`, `accept_move_and_sample_leaves`,
  `accept_moves_final_stage`) on `move_type >= 2`. Single shared
  full-recompute branch covers both new proposal types: full
  `traverse_forest`, full lml recompute, full leaf-posterior
  sampling, full structural apply.
- `tests/test_rotate.py` — **NEW** kernel-only rotation
  reversibility battery (root-excluded gating, log-ratio sum to
  zero on forward+inverse cycle for 4/8-node trees, traverse
  correctness, R_cut admissibility, Pratola §4.3 worked-example
  reproduction (`p_s^1`, `p_r(T)` numerics), Figure 7 merge-type
  catalogue coverage, two-inverse-pivots case per Pratola §4.2).
- `tests/test_perturb_cv.py` — **NEW** kernel-only perturb-CV
  reversibility battery (log-ratio sum to zero on forward+inverse
  cycle for 4/8-node trees, admissibility re-check under ancestor
  constraints, preconditioned change-of-variable correlation
  handling, Pratola §3.1 (eq (3)) worked-example reproduction).
- Optional follow-up: upstream PR to Petrillo's bartz once both
  Phase 1 cells succeed.

**pytyche library**:
- `src/pytyche/bcf/config.py` — 28th and 29th `GPUBCFConfig`
  fields `rotate_prob: float = 0.0` and `perturb_cv_prob:
  float = 0.0`.
- `src/pytyche/bcf/hurdle/proposals.py` — replace `HurdleMove`
  NamedTuple's `grow: jax.Array` (bool) with `move_type:
  jax.Array` (uint8) carrying the `0=grow, 1=prune, 2=rotate,
  3=perturb_cv` enum. Add `_propose_rotate_single_tree` and
  `_propose_perturb_cv_single_tree` wrapping the corresponding
  bartz primitives plus `min_samples_leaf` gating.
- `src/pytyche/bcf/hurdle/step.py` — static Python-level
  three-tier branch in Stage 1 proposal dispatch on
  `(rotate_prob, perturb_cv_prob)` that selects between the existing
  `sequential_body_nn` (fast path, both probs zero) and a new
  `sequential_body_full_recompute` (slow path for ALL trees, either
  prob > 0). No per-tree `lax.cond` — vmap-batched `lax.cond`
  materialises both branches per JAX docs and would break the
  static-branch cost model.
- `src/pytyche/bcf/hurdle/model.py` — thread both probability
  flags through `_single_chain_step`. Reject either probability
  > 0 combined with `per_leaf_gamma=True` at
  `fit_joint_hurdle_bcf` entry.
- `src/pytyche/bcf/hurdle/orchestration.py:383` — add both
  probabilities to `_chunk_fn_cache` cache key tuple. Both-zero
  path must short-circuit BEFORE cache miss to preserve byte-
  identity.
- `src/pytyche/bcf/lml.py` — add `_sample_leaves_full_recompute`
  helper (fresh counts + suff-stats + posterior sample) for the
  full-recompute leaf-sampling path. Reuse existing
  `_log_marginal_hurdle_ratio_nn` for the lml ratio of both
  rotation and perturb-CV.
- `src/pytyche/bcf/diagnostics/topology.py` — extend
  `compute_topology_metrics` to emit
  `rotate_{proposal,accepted}_count`,
  `perturb_cv_{proposal,accepted}_count`, `rotate_accept_rate`,
  `perturb_cv_accept_rate` per slice.

**Tests**:
- `tests/test_bcf/test_proposals_nonlocal.py` — **NEW** unit
  tests for both rotation and perturb-CV wrappers (validity,
  traverse consistency, min_samples_leaf rejection, detailed
  balance on 4/8-node trees, Pratola-reference log-ratio
  reproductions).
- `tests/test_bcf/test_step_with_nonlocal.py` — **NEW** end-to-
  end step tests including the critical **byte-identity
  regression** (`(rotate_prob, perturb_cv_prob) = (0, 0)`
  produces Layer-3 fingerprints identical to current baselines)
  and the `per_leaf_gamma=True` ValueError check (fires for
  either probability > 0).
- `tests/test_bcf/test_contract.py:113` — update
  `CONFIG_FIELDS_SNAPSHOT` (29-entry snapshot:
  index 27 = `('rotate_prob', 'float', '0.0')`,
  index 28 = `('perturb_cv_prob', 'float', '0.0')`).
- `tests/test_bcf/test_contract.py` — new Layer-3 baselines at
  `(rotate_prob, perturb_cv_prob) ∈ {(0.2, 0.0), (0.0, 0.2),
  (0.2, 0.2)}` (regenerate via baseline recording after Phase 1).

**Scripts & sweeps**:
- `scripts/expl/pratola_friedman_replication.py` —
  `--bartz-rotate-prob` and `--bartz-perturb-cv-prob` flags;
  new `fit_bartz_nonlocal(...)` function.
- `scripts/expl/bartz_nonlocal_bridge.py` — **NEW** vanilla-
  regression Phase-2 harness on pytyche DGPs across rotate ×
  perturb-CV grid.
- `scripts/calibration_sweep_v2.py` — `--rotate-prob` and
  `--perturb-cv-prob` grid flags for Phase-4 sweep.

**Out of scope (this change does NOT introduce)**:
- Particle Gibbs / PGBART (parallel research track per
  `docs/scratch/pgbart-gpu-design-notes.md`).
- Subtree-localised lml shortcut (Pratola §4.2). Defer; full-
  recompute for v1.
- NG severity-path proposals (`per_leaf_gamma=True`). Rejected
  at entry for both `rotate_prob > 0` and `perturb_cv_prob > 0`;
  NN-only.
- `rotate_prob` / `perturb_cv_prob` default flips. Both stay at
  `0.0` in this change; a flip is contingent on Phase 4 sweep
  results meeting the pre-registered decision rule, and lands
  as a separate OpenSpec change.

**Risks**:
- MH ratio correctness for rotation — highest-risk item.
  Mitigated by Phase 0 kernel-only reversibility battery against
  the Pratola §4.3 worked example (`p_s^1`, `p_r(T)` numerics)
  and the Figure 7 merge-type catalogue coverage.
- MH ratio correctness for perturb-CV — second-highest risk
  item. Mitigated by Phase 0 kernel-only reversibility battery
  reproducing Pratola §3.1 worked example.
- Per-iter wall-clock regression — both rotation and perturb-CV
  break the grow/prune O(1) prelkv shortcut, and the static-Python
  dispatch architecture means slow-everywhere applies when opted
  in. Mitigated by the fused 16-channel scatter optimisation
  (v1 scope) and Phase 4 microbenchmark gate (< 1.7× baseline at
  the maximum active mixture, target ~1.6×) before launching the
  200-fit sweep. Cost-proportional dispatch via probabilistic
  bound on K_slow is captured as a v2 follow-up in design.md
  Open Questions §4.
- `(rotate_prob, perturb_cv_prob) = (0, 0)` byte-identity —
  single biggest fragility risk for the default-off contract.
  Mitigated by explicit fingerprint regression test and static-
  false short-circuit avoiding PRNG splits and cache-key drift.
- Perturb-CV preconditioning correctness — Pratola §3.1 eq (3)
  derives the proposal kernel from the full-sample correlation
  matrix of the **raw** covariates (line 974–975). Mitigated by
  reproducing Pratola's §3.1 worked example in the Phase 0 test
  battery before MCMC integration.
