# Progress — sequential-experiment-api

## Batch 1 (2026-06-11) — pre-implementation: K=3 sanity + DecisionThresholds move [tasks 1.3, 1.4]

Main-thread. What landed:
- **1.3 K=3 sanity (no code change):** `clustered_realistic(seed=42, K=3, n_visitors=900)` → `generate_v2_core` → `pt.fit` (2 chains × 150 mcmc, dev GPU). All engine-consumed shapes verified: posterior `(n, S, 3)` / contrasts `(n, S, 2)` / scalar tau0; `fit_policy_tree` K=3 allocation maps; `thompson_allocation` 3 arms/segment; `recommendation_summary` + `evaluate_against_truth` behave. Construction pattern for the sim adapter confirmed: `TEMPLATES["clustered_realistic"](..., K=3)` → `generate_v2_core(config)`.
- **1.4 DecisionThresholds → pytyche.contracts:** class moved verbatim (with `__post_init__` validation); importers updated (variants.py, analysis/_recommendation.py, bcf/config.py TYPE_CHECKING, `__init__` lazy map + TYPE_CHECKING, test_variants.py, test_recommendation_summary.py). `compare.variants` keeps a genuine-use import from contracts (not a shim). Evidence: 58 focused tests pass, 3 symbol-reachability contract tests pass, CLI pyright 0, ruff clean.

Carry-forwards:
- Harness LSP diagnostics flagged phantom duplicate-type errors in config.py mid-edit; CLI pyright is authoritative (0 errors) — known pattern, reconfirmed.
- K=3 template variant names are `control` / `treatment_1` / `treatment_2` (tutorial uses `low_promo`/`free_ship` style names — check what the template's naming knobs allow when wiring the sim adapter, task 8.2).

## Batch 2 (2026-06-11) — §5 schedules/cells/policies [tasks 5.1–5.8]

Main-thread, Phase-A design owner-approved (incl. the one unpinned API call:
shipped policies resolve treatment names→indices via optional kw
`treatments=` universe; Uniform defaults to over-as-universe, TreePolicy
derives from allocation-map key order with explicit override). What landed:
- `src/pytyche/experiment/{__init__,schedule,cells}.py`: Schedule
  runtime-checkable protocol + Geometric/Fixed/Explicit frozen variants;
  Cell + `validate_cell_weights` (1e-6); Policy protocol +
  Baseline/Uniform/Tree variants with universe-validated name resolution.
- Top-level lazy re-exports (`Cell`, 3 policies, 3 schedules) + `__all__`.
- 32 contract tests (red-first) in tests/test_experiment/. Evidence:
  32 passed; CLI pyright 0; ruff clean; full fast tier 1212 passed.

**Tier regression — RESOLVED (owner-flagged, owner-approved fixes; commit
517b2fe + the tier/CI bundle commit):** fast tier was 11:21 — ~620s of
unmarked MCMC through three doors: test functions (L2 bridge files, 26
tests; 12 sampling tests in test_contract.py), module-scope FIXTURES
(test_fit_dispatch.py — 98s hiding in setup time), and executed doc code
blocks (test_executable_examples.py, CPU-pinned fits). All marked
statistical; fast tier measured 681s → 61s single-proc → **20.2s** with
`-n auto` (xdist) + `JAX_PLATFORMS=cpu` (without the CPU pin, N workers
OOM the GPU at import time). Guards: integration⇒statistical implication
+ 20s-per-phase tripwire on unmarked tests in tests/conftest.py (firing
path verified: exit 1, also under xdist); CI gained a `pytest-fast` job
that `pytest-standard`/`docs-build`/`docs-tests` explicitly `needs`
(GitLab `needs` bypasses stage order — gating must be per-job); the CI
test image bakes pytest-xdist. Guidance updated: CLAUDE.md (marker
contract + profile-once-fix-all-confirm-once rule), CLAUDE-AGENT.md,
testing-philosophy tier table, opsx:apply test-writer/reviewer
templates, run-tests skill. Process lesson recorded: the full suite was
re-run after each partial fix instead of instrumenting the first run —
the profile-once rule in CLAUDE.md is the correction.

NEXT: Batch 3 — §3 install/runtime: 3.1–3.2 pyproject reshape (jax/
bartz/numpyro to base deps; empty _data/calibration package-data), then
3.3–3.7 check_setup + warn-once + tests. Phase-A approved 2026-06-11
with owner amendment: do NOT assert warning-message substrings
(content-not-format) — amend the loop delta's two literal-pinning
scenarios accordingly before writing the tests. Suppress the no-CUDA
warning suite-wide in tests/conftest.py (owner-approved), un-suppressed
only in the dedicated warn tests.
