# Test Performance

This delta is the migrated form of stoa-stack's `pytyche-test-performance` standing spec. Pytyche's tests live at canonical `tests/` paths after this change (no `pytyche/tests/` prefix); tier definitions match `scripts/run-tests.sh`.

The contract: tests must remain fast enough that the developer iteration loop is tight. The four-tier separation lets developers pick the right gate for the moment — fast unit checks during local edit cycles, statistical / standard for pre-commit, GPU contract suite as a periodic gate before merging behavioral changes, calibration on demand for SBC regression checks.

## ADDED Requirements

### Requirement: Test entry point and tier definitions are canonical

`scripts/run-tests.sh` SHALL be the single entry point for running tests by tier. The five tiers are:

| Tier | Pytest invocation | Purpose | Wall-clock target |
|---|---|---|---|
| `fast` | `pytest -m "not statistical and not slow and not gpu"` | Unit logic only — no MCMC, no statistical, no GPU | < 30 seconds |
| `standard` | `pytest` (default markers excluded by `pytest.ini` / `pyproject.toml`) | Default — includes statistical/MCMC/CPU JAX, excludes slow/calibration/gpu | < 5 minutes |
| `full` | `pytest -o "addopts=-v"` | Everything including slow + calibration | runtime depends on hardware |
| `calibration` | `pytest -m calibration` | Calibration scorecard SBC regression | on-demand |
| `gpu` | `pytest` inside `localhost/pytyche-gpu:latest` container | Layer 2/3 contract tests + end-to-end GPU fits | runs on canonical dev GPU |

`scripts/run-tests.sh` SHALL pass through additional pytest args after the tier name (or after `--`).

#### Scenario: fast tier excludes statistical/slow/gpu
- **WHEN** `./scripts/run-tests.sh fast` runs in the CPU dev environment
- **THEN** zero tests marked `statistical`, `slow`, or `gpu` execute
- **AND** the entire fast tier completes in under 30 seconds wall-clock on a baseline dev machine

#### Scenario: standard tier is the default
- **WHEN** `./scripts/run-tests.sh` runs (no tier argument)
- **THEN** the standard tier executes
- **AND** statistical/MCMC tests run on CPU JAX
- **AND** GPU and slow tests are skipped

#### Scenario: gpu tier wraps containerized pytest
- **WHEN** `./scripts/run-tests.sh gpu tests/test_bcf/test_contract.py` is invoked
- **THEN** pytest runs inside `${PYTYCHE_GPU_IMAGE:-localhost/pytyche-gpu:latest}` with GPU device passthrough
- **AND** the four-layer BCF contract suite runs (Layers 0+1 cheap; Layers 2+3 require GPU)
- **AND** Layer 2 fingerprints match baselines within `1e-3` tolerance

### Requirement: Markers govern tier separation

Pytest markers SHALL be the single mechanism for tier inclusion/exclusion. The full set of registered markers (per `pyproject.toml`) is:

| Marker | Purpose | Tier role |
|---|---|---|
| `slow` | Tests > ~10s wall-clock (excluding GPU) | Excluded from `fast`; included in `standard` only if also `statistical` |
| `statistical` | Tests that exercise MCMC sampling or ML model fits | Excluded from `fast`; included in `standard` |
| `integration` | End-to-end pipeline tests (subset of `statistical`) | Same as `statistical` |
| `calibration` | SBC scorecard regression tests | Excluded from `standard`; only run via `calibration` tier |
| `benchmark` | Wall-clock feasibility tests | Excluded by default; opt-in only |
| `gpu` | Tests requiring CUDA-capable JAX backend | Excluded from `fast`/`standard`; run via `gpu` tier inside container |

The four tier-controlling markers (`statistical`, `slow`, `gpu`, `calibration`) determine `run-tests.sh` tier behavior. The two ancillary markers (`integration`, `benchmark`) refine within tiers (e.g., `integration` is a subset signal within `statistical`; `benchmark` is opt-in for wall-clock work).

Markers SHALL be registered in `pyproject.toml` under `[tool.pytest.ini_options]` so that unknown-marker warnings catch typos.

#### Scenario: All registered markers exist
- **WHEN** `pytest --markers` is invoked
- **THEN** all six canonical markers (`slow`, `statistical`, `integration`, `calibration`, `benchmark`, `gpu`) appear in the output with their descriptions

#### Scenario: Tests use only registered markers
- **WHEN** `grep -rE '@pytest\.mark\.' tests/` is inspected
- **THEN** every used marker is in the registered set above (no ad-hoc `slow_gpu` or unregistered names)
- **AND** `pytest --strict-markers` runs without raising (catches typos at collection time)

### Requirement: Test paths are at canonical `tests/` locations

After this change, all test files SHALL live under `tests/` (not `pytyche/tests/`). The four-layer BCF contract suite SHALL live at `tests/test_bcf/test_contract.py` (not `tests/test_v2/test_gpu_bcf_contract.py`). Per-module unit tests SHALL be organized under `tests/test_<package>/test_<module>.py` matching the source layout.

#### Scenario: Test layout matches source layout
- **WHEN** the tests/ tree is inspected
- **THEN** `tests/test_bcf/` mirrors `src/pytyche/bcf/`, `tests/test_generate/` mirrors `src/pytyche/generate/`, `tests/test_calibrate/` mirrors `src/pytyche/calibrate/`, `tests/test_compare/` mirrors `src/pytyche/compare/`, `tests/test_target/` mirrors `src/pytyche/target/`
- **AND** the contract suite is at `tests/test_bcf/test_contract.py`
- **AND** `tests/test_v2/` does not exist after this change

### Requirement: Layer 0 + Layer 1 of the BCF contract suite must run in fast tier

Layer 0 (public surface) and Layer 1 (pure-math characterization) of the BCF contract suite SHALL run on CPU only and SHALL be unmarked (or marked only `statistical` for the JAX-import-required ones). They MUST NOT require GPU and MUST NOT be skipped under fast or standard tiers without explicit reason.

#### Scenario: Layer 0 runs in fast tier
- **WHEN** `./scripts/run-tests.sh fast tests/test_bcf/test_contract.py -k "Layer 0 or test_public_symbols_importable or test_exported_callable_signatures or test_gpubcf_config_field_inventory or test_result_dataclass_field_inventories"` is invoked
- **THEN** all four Layer 0 tests execute and pass
- **AND** wall-clock per-test is under 1 second (pure import + introspection)

#### Scenario: Layer 1 runs in standard tier
- **WHEN** `./scripts/run-tests.sh standard tests/test_bcf/test_contract.py` is invoked
- **THEN** Layer 1 tests (`test_solve_gamma_prior_fingerprint`, `test_compute_num_trees_tau_table`, `test_log_marginal_leaves_closed_form_fingerprint`, `test_hurdle_sufficient_stats_basis_linearity`) execute and pass

### Requirement: Calibration tier hosts SBC regression baselines

The `calibration` tier SHALL be reserved for SBC scorecard regression tests that compare against locked baseline calibration scorecards (R(p) curves, decision-summary tables). These tests are slow and on-demand — they're the gate before declaring an algorithmic change SBC-clean.

#### Scenario: Calibration tier is opt-in
- **WHEN** `./scripts/run-tests.sh standard` is invoked
- **THEN** zero tests marked `calibration` execute
- **AND** running `./scripts/run-tests.sh calibration` is the only way to invoke them

#### Scenario: Calibration tier baselines are locked
- **WHEN** the calibration tier runs against the current `tests/test_calibrate/baselines/`
- **THEN** scorecard outputs match locked baselines per per-cell tolerances documented in the standing `calibration-dashboard` spec
