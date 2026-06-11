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

**Tier-regression discovery (owner flagged slow fast-tier mid-batch):**
fast tier took 11:21 — the L2 bridge files
`tests/test_bcf/test_public_fit_hurdle.py` (10 fit calls) and
`test_public_fit_binary_continuous.py` (13 fit calls) run real MCMC but
carry NO `statistical` marker (landed unmarked in L2 commit 3e65c61), so
`-m "not statistical"` sweeps them in. Repo-wide scan: they are the only
unmarked fit-runners (test_analysis/test_functions.py is a docstring
false-positive). Fix proposed to owner (module-level
`pytestmark = pytest.mark.statistical` in both files; they stay in the
standard/CI tier where L2 always ran them); also note run-tests.sh's
"< 30s" header claim needs re-validating after the fix.

NEXT: owner decision on the fast-tier marker fix, then Batch 3 — §3
install/runtime (3.1–3.2 pyproject reshape, then 3.3–3.7 check_setup +
warn-once + tests; Phase-A design for the SetupReport/warn contract tests).
