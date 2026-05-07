# Tasks

**Status:** ROUGH DRAFT — to be refined in the fresh session inside the pytyche repo. Section headers and high-level groupings are sketched; specific behavioral test/implementation tasks need to be filled in before `/opsx:apply`.

## 1. Setup

- [ ] 1.1 Verify the contract suite at `tests/test_v2/test_gpu_bcf_contract.py` runs green at the current shape (baseline confirmation before structural moves)
- [ ] 1.2 Decide naming: `bcf/lml.py` vs `bcf/marginals.py` (D2). Recommend `lml.py` per design.
- [ ] 1.3 Decide D4 runner.py path (refactor / drop / generator-only). Recommend refactor.

## 2. Namespace flatten — Tests

- [ ] 2.1 Update contract suite imports from `pytyche.v2.*` to `pytyche.*` (Layer 0 surface tests must reflect the new paths)
- [ ] 2.2 Update spec/recovery test imports (`tests/test_v2/test_gpu_bcf.py` and siblings)
- [ ] 2.3 Update test data baselines manifest if any path references

## 3. Namespace flatten — Implementation

- [ ] 3.1 `git mv src/pytyche/v2/* src/pytyche/` for symbols that stay top-level
- [ ] 3.2 Create `src/pytyche/bcf/` and move `gpu_bcf*.py` files into it (renaming to drop `gpu_bcf_` prefix)
- [ ] 3.3 Update all internal imports (gpu_bcf imports lml, etc.) to use the new paths
- [ ] 3.4 Verify contract suite + spec suite still green

## 4. Orchestrator sub-decomposition — Tests

- [ ] 4.1 Extend Layer 0 surface test to assert new paths (preprocess.py, hurdle/ subpackage public symbols)
- [ ] 4.2 Add invariant: every public symbol in old `pytyche.v2.gpu_bcf` is now reachable through new paths

## 5. Orchestrator sub-decomposition — Implementation

(Mirror the gpu-bcf-decomposition stage pattern. One commit per stage, contract suite + spec suite green between each.)

- [ ] 5.1 Stage A — Extract `bcf/preprocess.py` (`_compute_basis`, `_preprocess_covariates`); kill the lazy-import dance in continuous + binary
- [ ] 5.2 Stage B — Create `bcf/hurdle/` subpackage; extract `hurdle/proposals.py` (`_init_hurdle_forest`, `_hurdle_propose_grow/prune`)
- [ ] 5.3 Stage C — Extract `hurdle/step.py` (`_hurdle_step_forest`)
- [ ] 5.4 Stage D — Extract `hurdle/orchestration.py` (chunk machinery)
- [ ] 5.5 Stage E — Extract `hurdle/model.py` (`fit_joint_hurdle_bcf`, `_single_chain_step`)
- [ ] 5.6 Stage F — Extract `hurdle/correction.py` (`compute_channel_correction`)
- [ ] 5.7 Stage G — Extract `hurdle/compose.py` (`fit_hurdle_bcf`, `_compose_hurdle_cates`, `_compose_rpv_cate_jax`)
- [ ] 5.8 Verify orchestrator (`pytyche.bcf.gpu_bcf` if any residual) is < 200 lines or eliminated

## 6. Other module restructure — Tests

- [ ] 6.1 Update tests for `generate/`, `target/`, `compare/`, `calibrate/`, `diagnostics/` subpackages

## 7. Other module restructure — Implementation

- [ ] 7.1 `generate_core.py` + `generate_scenarios.py` + `generate.py` → `generate/{core,scenarios,api}.py`
- [ ] 7.2 `sequential_targeting.py` → `target/sequential.py`
- [ ] 7.3 `comparison.py` → `compare/variants.py` + drop `_v2` suffixes (D5)
- [ ] 7.4 `calibrate.py` → `calibrate/sbc.py`; `scorecard.py` → `calibrate/scorecard.py`
- [ ] 7.5 Split `bcf_diagnostics.py` into `bcf/diagnostics.py` + `diagnostics/{convergence,coverage}.py`

## 8. Public `__init__.py`

- [ ] 8.1 Verify every name in design D6 export list is importable; flag missing ones
- [ ] 8.2 Write `pytyche/__init__.py` with the 5-tier exports
- [ ] 8.3 Add Layer 0 test: `python -c "from pytyche import *"` succeeds

## 9. Runner resolution

(Per D4 decision)
- [ ] 9.1 If refactor: restore from filter-repo history; replace `analyze_v2` call with `fit_joint_hurdle_bcf`; update result shape mapping
- [ ] 9.2 If drop: remove from extraction plan; update consumers (none in pytyche; stoa's frozen mirror unaffected)

## 10. Spec migration

- [ ] 10.1 `gpu-bcf-public-api` → `bcf-public-api` delta spec (paths + symbol relocations)
- [ ] 10.2 `v2-generator-core` → `generator-core` delta spec
- [ ] 10.3 `v2-power-loop` → `power-loop` delta spec
- [ ] 10.4 `pytyche-test-performance` → `test-performance` delta spec
- [ ] 10.5 `calibration-dashboard` delta spec
- [ ] 10.6 Run `openspec validate` on all 5

## 11. Concept doc curation (D8)

- [ ] 11.1 `bcf-calibration-at-scale.md` — light cleanup (drop file:line refs, drop stoa script refs)
- [ ] 11.2 `sequential-targeting.md` — light cleanup
- [ ] 11.3 Move `sharedforest-research-agent.md` → `docs/research/`
- [ ] 11.4 Move `severity-calibration-research.md` → `docs/research/`
- [ ] 11.5 Move `synthetic-pre-optimization.md` → `docs/vision/` with reframing
- [ ] 11.6 Substantial rewrite: `statistical-honesty.md` (BCF current, not future)
- [ ] 11.7 Substantial rewrite: `hurdle-bcf-research.md` (keep lit review; drop publication strategy + obsolete StochTree path)
- [ ] 11.8 Substantial rewrite: `bartz-bcf-gpu-plan.md` ("Why bartz + what we built")
- [ ] 11.9 Medium cleanup: `severity-calibration-decision-framework.md` (resolve open questions)

## 12. Sphinx docs framework

- [ ] 12.1 `docs/conf.py` — myst-parser, autodoc, furo theme
- [ ] 12.2 `docs/index.rst` — navigation
- [ ] 12.3 `docs/reference/` — autodoc on public surface
- [ ] 12.4 Verify `sphinx-build docs docs/_build` succeeds locally

## 13. Hetero validation merge (D10)

- [ ] 13.1 Merge `scripts/blocked_validation.py` + `scripts/hetero_comparison.py` → `scripts/hetero_validation.py`
- [ ] 13.2 Verify no other script imports from the old names

## 14. Verification

- [ ] 14.1 All four contract test layers green
- [ ] 14.2 `openspec validate --all` passes
- [ ] 14.3 `python -c "from pytyche import *"` succeeds
- [ ] 14.4 Fast tier < 30s, standard tier passes, GPU tier matches baselines at 1e-3
- [ ] 14.5 `git log --follow` preserves history through the moves
- [ ] 14.6 Sphinx docs build cleanly

## Out of scope (separate changes)

- `simulation-framework` split (paired stoa+pytyche change)
- Notebook triage
- VALOR focal weighting / MCMC change-swap proposals
- CPU heteroscedastic parity
- Deterministic-ops investigation (`bcf-deterministic-sweeps`)
- PyPI release
