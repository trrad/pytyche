# Context Brief: hurdle-bcf-nonlocal-mh-moves

## Purpose

BCF tau-forest credible intervals systematically undercover at large n; oracle bias correction makes coverage worse, so width modulation is the binding constraint. Pratola 2016 supplies two complementary non-local MH proposals: **§4 tree rotation** (cross-topology mode mixing) and **§3.1 perturb-within-change-of-variable** (within-topology rule mixing). On Pratola's Friedman benchmark, rotation alone jumps cov90 53 → 96 (over-covering nominal 90), and adding perturb-CV tightens to 92 (closer to nominal) while lifting acceptance 25 → 65% (2.6× mixing improvement). This change ships **both** as new MH proposal types behind opt-in `rotate_prob: float = 0.0` and `perturb_cv_prob: float = 0.0` config flags (defaults preserve byte-identical Layer-3 fingerprints).

## Key Decisions

- **Run rotation AND perturb-CV in scope together.** Pratola's table shows rotation alone over-covers (96 vs nominal 90); perturb-CV layered on top tightens calibration toward nominal AND lifts acceptance 2.6×. The two proposals target complementary mechanisms (rotation: cross-topology mixing; perturb-CV: within-topology rule mixing) and share the same three-stage MCMC dispatch infrastructure, so the marginal cost of including both is small while the marginal payoff is large.
- **Implementation home is our bartz fork at `/var/home/tim/projects/bartz-ref`**, not pytyche. Both operators transform bartz primitives `(var_tree, split_tree, leaf_indices)`. Pytyche imports `bartz.mcmcstep.propose_rotate` and `bartz.mcmcstep.propose_perturb_cv` and wraps them for hurdle min_samples_leaf gating. Upstream PR to Petrillo's bartz is possible follow-up.
- **Port Pratola Listing 1 (Appendix A, rotation) and §3.1 derivation (perturb-CV) line-by-line**; do NOT rederive. Validate against Appendix C / D worked examples (rotation) and §3.1 worked example (perturb-CV) in Phase 0 BEFORE any MCMC pipeline integration.
- **Unified `move_type ∈ {0=grow, 1=prune, 2=rotate, 3=perturb_cv}` enum on `Moves` and `HurdleMove`.** Replaces existing `grow: bool` field. Dispatch between fast (grow/prune prelkv shortcut) and slow (full-recompute) paths is a **Python-static branch at the chunk-fn builder** on `use_nonlocal = (rotate_prob > 0) or (perturb_cv_prob > 0)`. When opted in, slow path runs for ALL trees (no per-tree dispatch). The vmap-batched `lax.cond` approach was rejected because JAX docs confirm it materialises both branches at runtime, defeating the cost intent. Cost-proportional dispatch via probabilistic-bound on K_slow is captured as a v2 follow-up in design.md Open Questions §4.
- **Default `(rotate_prob, perturb_cv_prob) = (0, 0)` must be byte-identical.** Python-level static short-circuit (no JAX-level non-local tracing when both zero); cache-key tuple at `orchestration.py:383` omits both when both zero. Verified by explicit Layer-3 fingerprint regression test.
- **Either probability > 0 with `per_leaf_gamma=True` rejected at fit entry** with ValueError. Rotated / perturbed leaves don't map onto pre-move leaves; γ carry-forward undefined. NN severity path only.
- **`rotate_prob + perturb_cv_prob <= 1.0` enforced at config construction.**
- **Per-tree per-iter three-tier Bernoulli dispatch.** Single uniform draw `u ∼ U(0,1)`; if `u < rotate_prob` → rotation; else if `u < rotate_prob + perturb_cv_prob` → perturb-CV; else grow/prune.
- **Fused 16-channel scatter optimisation** in `_log_marginal_hurdle_ratio_nn` — fuses the existing two 8-channel scatters (old_li + prop_li) into one pass over n. Part of v1 scope. Brings opt-in wall regression from ~2.4× to ~1.6×.
- **Phased empirical gates** — kernel reversibility for both primitives (Phase 0) → all three Pratola Friedman cells reproduce (Phase 1) → vanilla regression bridge brings cov90 within 0.05 of nominal OR Δcov90 ≥ 0.10 on DGP 0 / n=500k (Phase 2) → byte-identity + smoke fits + per_leaf_gamma ValueError (Phase 3) → microbench < 1.7× at max-active mixture (with fused scatter) + 200-fit sweep with pre-registered decision rule (Phase 4). Each gate halts progression on failure.

## Tasks

1. Setup — bartz editable install, Pratola PDF cache, branch
2. bartz rotation primitive — Tests (Phase 0 reversibility battery; 8 tests)
3. bartz rotation primitive — Implementation
4. bartz perturb-CV primitive — Tests (Phase 0 reversibility battery; 5 tests)
5. bartz perturb-CV primitive — Implementation (Phase 0 gate fires when BOTH batteries green)
6. bartz Moves dataclass extension — Tests
7. bartz Moves dataclass extension — Implementation
8. bartz three-stage MCMC integration — Tests
9. bartz three-stage MCMC integration — Implementation
10. Pratola Friedman replication script — Implementation (Phase 1 gate; all three cells)
11. Vanilla regression bridge on pytyche DGPs — Implementation (Phase 2 gate)
12. Pytyche config + validation — Tests
13. Pytyche config + validation — Implementation
14. Pytyche HurdleMove + proposal wrappers — Tests
15. Pytyche HurdleMove + proposal wrappers — Implementation
16. Pytyche lml helper — Tests
17. Pytyche lml helper — Implementation
18. Pytyche step + orchestration dispatch — Tests (incl. byte-identity regression)
19. Pytyche step + orchestration dispatch — Implementation
20. Topology diagnostics extension — Tests
21. Topology diagnostics extension — Implementation
22. Phase 4 microbenchmark + sweep — Implementation (Phase 4 gate)
23. Documentation
24. Verification

## Files Affected

**bartz fork (`/var/home/tim/projects/bartz-ref`)**:
- `src/bartz/mcmcstep/_rotate.py` (NEW) — `propose_rotate` primitive (Pratola §4)
- `src/bartz/mcmcstep/_perturb_cv.py` (NEW) — `propose_perturb_cv` primitive (Pratola §3.1)
- `src/bartz/mcmcstep/_moves.py` — extend `Moves` Module (replace `grow` with `move_type` enum, add prop_* fields); `propose_moves(..., rotate_prob=0.0, perturb_cv_prob=0.0)`
- `src/bartz/mcmcstep/_step.py` — branch all 3 stages on `move_type >= 2` (shared full-recompute path)
- `src/bartz/mcmcstep/__init__.py` — re-export both primitives
- `tests/test_rotate.py` (NEW), `tests/test_perturb_cv.py` (NEW), `tests/test_moves_nonlocal.py` (NEW)

**pytyche library**:
- `src/pytyche/bcf/config.py` — 28th field `rotate_prob: float = 0.0`, 29th field `perturb_cv_prob: float = 0.0`; `__post_init__` constraint sum ≤ 1.0
- `src/pytyche/bcf/hurdle/proposals.py` — `HurdleMove.grow: bool` → `HurdleMove.move_type: uint8`; add `_propose_rotate_single_tree`, `_propose_perturb_cv_single_tree`, `_compute_cov_correlation` (from raw X per Pratola §3.1 lines 974–975; precomputed only when `perturb_cv_prob > 0`)
- `src/pytyche/bcf/hurdle/step.py` — Stage-1 + Stage-2 are both Python-static branches at chunk-fn builder; add `sequential_body_full_recompute` (slow for ALL trees when opted in); topology move_type tagging
- `src/pytyche/bcf/hurdle/model.py:56` — thread both probs, validate per_leaf_gamma incompatibility
- `src/pytyche/bcf/hurdle/orchestration.py:383` — cache-key short-circuit when both zero
- `src/pytyche/bcf/lml.py` — `_sample_leaves_full_recompute` helper (shared by both non-local proposal types)
- `src/pytyche/bcf/diagnostics/topology.py` — extend `compute_topology_metrics` with rotate_* AND perturb_cv_* keys

**Tests**:
- `tests/test_bcf/test_contract.py:113` — update `CONFIG_FIELDS_SNAPSHOT` to 29 entries
- `tests/test_bcf/test_contract.py` — new Layer-3 baselines at the three non-zero corner mixtures (post-Phase 1)
- `tests/test_bcf/test_proposals_nonlocal.py` (NEW), `test_step_with_nonlocal.py` (NEW, incl. byte-identity regression), `test_lml_nonlocal.py` (NEW)
- `tests/test_bcf/test_topology.py` — extend with rotation move_type==2 and perturb-CV move_type==3 cases

**Scripts**:
- `scripts/expl/pratola_friedman_replication.py` — `--bartz-rotate-prob`, `--bartz-perturb-cv-prob` flags
- `scripts/expl/bartz_nonlocal_bridge.py` (NEW)
- `scripts/calibration_sweep_v2.py` — `--rotate-prob`, `--perturb-cv-prob` grid flags

**Docs**:
- `docs/concepts/hurdle-bcf-nonlocal-mh-moves.md` (NEW)
- `docs/concepts/bcf-calibration-at-scale.md` — update (rotation+perturb-CV as width-tightening levers)
- `docs/scratch/nonlocal-mh-sweep-decision-2026-MM-DD.md` (NEW, BEFORE sweep aggregates viewed)

## Spec Pointers

- `bcf-nonlocal-mh-moves` → Requirement: Rotation primitive implements Pratola Listing 1 over bartz heap-layout trees, Requirement: Perturb-CV primitive implements Pratola §3.1 over bartz heap-layout trees, Requirement: The bartz `Moves` Module carries a unified `move_type` enum for three-stage MCMC dispatch, Requirement: All three bartz MCMC stages dispatch on `move_type >= 2` to a shared full-recompute path, Requirement: Pytyche proposal wrappers gate non-local moves with min_samples_leaf, Requirement: Pytyche `_hurdle_step_forest` Stage-1 and Stage-2 dispatch are both Python-level static branches at the chunk-fn builder, Requirement: Non-local leaf-posterior helper recomputes counts, suff-stats, and posterior from scratch, Requirement: Move-type encoding extends topology diagnostics with rotation and perturb-CV markers
  File: `openspec/changes/hurdle-bcf-nonlocal-mh-moves/specs/bcf-nonlocal-mh-moves/spec.md`

- `bcf-public-api` (MODIFIED) → Requirement: GPUBCFConfig dataclass shape is locked (29-field snapshot + rotate_prob/perturb_cv_prob/per_leaf_gamma validation + sum ≤ 1.0 constraint)
  File: `openspec/changes/hurdle-bcf-nonlocal-mh-moves/specs/bcf-public-api/spec.md`

- `bcf-topology-diagnostics` (MODIFIED) → Requirement: TopologyHistory captures per-iter retention with explicit shape (move_type==2 for rotation, move_type==3 for perturb-CV), Requirement: Aggregate topology metrics are computed from a TopologyHistory (rotate_*_count, rotate_accept_rate, perturb_cv_*_count, perturb_cv_accept_rate per slice)
  File: `openspec/changes/hurdle-bcf-nonlocal-mh-moves/specs/bcf-topology-diagnostics/spec.md`
