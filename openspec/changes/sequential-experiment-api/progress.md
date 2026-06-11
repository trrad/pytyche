# Progress — sequential-experiment-api

## Batch 1 (2026-06-11) — pre-implementation: K=3 sanity + DecisionThresholds move [tasks 1.3, 1.4]

Main-thread. What landed:
- **1.3 K=3 sanity (no code change):** `clustered_realistic(seed=42, K=3, n_visitors=900)` → `generate_v2_core` → `pt.fit` (2 chains × 150 mcmc, dev GPU). All engine-consumed shapes verified: posterior `(n, S, 3)` / contrasts `(n, S, 2)` / scalar tau0; `fit_policy_tree` K=3 allocation maps; `thompson_allocation` 3 arms/segment; `recommendation_summary` + `evaluate_against_truth` behave. Construction pattern for the sim adapter confirmed: `TEMPLATES["clustered_realistic"](..., K=3)` → `generate_v2_core(config)`.
- **1.4 DecisionThresholds → pytyche.contracts:** class moved verbatim (with `__post_init__` validation); importers updated (variants.py, analysis/_recommendation.py, bcf/config.py TYPE_CHECKING, `__init__` lazy map + TYPE_CHECKING, test_variants.py, test_recommendation_summary.py). `compare.variants` keeps a genuine-use import from contracts (not a shim). Evidence: 58 focused tests pass, 3 symbol-reachability contract tests pass, CLI pyright 0, ruff clean.

Carry-forwards:
- Harness LSP diagnostics flagged phantom duplicate-type errors in config.py mid-edit; CLI pyright is authoritative (0 errors) — known pattern, reconfirmed.
- K=3 template variant names are `control` / `treatment_1` / `treatment_2` (tutorial uses `low_promo`/`free_ship` style names — check what the template's naming knobs allow when wiring the sim adapter, task 8.2).

NEXT: Batch 2 — §5 schedules/cells/policies (5.1–5.8): present the Phase-A contract-test design (scenarios → tests, type contracts) for human approval, then red-first implement `src/pytyche/experiment/{schedule,cells}.py`.
