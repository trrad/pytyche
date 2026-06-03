# Calibration Dashboard

## Purpose

The calibration dashboard turns an `AnalysisResult` + `CalibrationTruth` into a `CalibrationRecord` (per-fit honest-estimate accounting) and aggregates many records into `ScenarioScorecard`s (per-scenario decision accuracy, coverage, bias, RMSE, regret). It's the operational instrument that tells us whether a methodology change is SBC-clean before we ship it.

Public surface lives at canonical `pytyche.calibrate.*` paths: `calibrate` + `OracleConfig` at `pytyche.calibrate.sbc`; `ScenarioScorecard` + `compute_scorecard` at `pytyche.calibrate.scorecard`. SBC corrections produced by the `fit_sbc_correction.py` script bridge sweep output to the deployment-time targeting code in `pytyche.target.sequential`.

## Requirements

### Requirement: Calibration surface lives at canonical `pytyche.calibrate.*`

The calibration API SHALL be reachable at canonical paths after this change:

- `pytyche.calibrate.sbc.calibrate` (renamed from `calibrate_v2`) — produces a `CalibrationRecord` from `(AnalysisResult, CalibrationTruth, OracleConfig, scenario_id, seed)`
- `pytyche.calibrate.sbc.OracleConfig` — frozen dataclass holding the oracle decision rule (effect threshold, severity threshold)
- `pytyche.calibrate.scorecard.ScenarioScorecard` — frozen dataclass with per-scenario aggregated metrics
- `pytyche.calibrate.scorecard.DecisionSummary` — frozen dataclass with decision-matrix + per-cell regret stats
- `pytyche.calibrate.scorecard.CellRegretStats` — frozen dataclass with `(mean, median)` for a single oracle×actual cell
- `pytyche.calibrate.scorecard.compute_scorecard(records)` — aggregator from a list of records to a list of scorecards

#### Scenario: Top-level imports resolve
- **WHEN** `from pytyche import calibrate, OracleConfig, ScenarioScorecard, compute_scorecard` is executed
- **THEN** all four names resolve without ImportError
- **AND** `calibrate` is a callable; `OracleConfig` is a frozen dataclass; `ScenarioScorecard` is a frozen dataclass; `compute_scorecard` is a callable

#### Scenario: Submodule paths resolve
- **WHEN** `from pytyche.calibrate.sbc import calibrate, OracleConfig` and `from pytyche.calibrate.scorecard import ScenarioScorecard, DecisionSummary, CellRegretStats, compute_scorecard` are executed
- **THEN** every name resolves
- **AND** `pytyche.calibrate.sbc.calibrate is pytyche.calibrate` (top-level re-export points to the same callable)

### Requirement: CalibrationRecord captures per-fit honest accounting

`pytyche.calibrate.sbc.calibrate(result, truth, config, scenario_id, seed)` SHALL produce a `CalibrationRecord` (defined at `pytyche.contracts.CalibrationRecord`) carrying everything needed for honest post-hoc evaluation: the analysis result's claim level, the ship/don't-ship decision actually made, the oracle's decision under the same rule, the regret (or `None` if regret undefined), and per-record metadata for grouping.

#### Scenario: HONEST_ESTIMATE records carry decision + oracle decision
- **GIVEN** an `AnalysisResult` with `claim_level == ClaimLevel.HONEST_ESTIMATE` and a corresponding `CalibrationTruth`
- **WHEN** `calibrate(result, truth, oracle_config, scenario_id, seed)` runs
- **THEN** the returned `CalibrationRecord` has `analysis_mode == ClaimLevel.HONEST_ESTIMATE`
- **AND** `decision in {SHIP, NO_SHIP, INCONCLUSIVE}` (a real decision was made)
- **AND** `oracle_decision` reflects the oracle's decision under `oracle_config` applied to the truth
- **AND** `decision_correct` is `True` iff `decision == oracle_decision`
- **AND** `regret` is non-negative when defined (or `None` when undefined for this record's decision class)

#### Scenario: Non-HONEST records preserved with their analysis_mode
- **GIVEN** an `AnalysisResult` with a non-`HONEST_ESTIMATE` claim level (e.g., `INCONCLUSIVE_BOUNDED`)
- **WHEN** `calibrate(...)` runs
- **THEN** the returned `CalibrationRecord` carries that exact claim level (no silent promotion to HONEST_ESTIMATE)
- **AND** scorecard aggregation later filters to HONEST_ESTIMATE for metric computation, so non-HONEST records are still preserved in the record stream for transparency

### Requirement: ScenarioScorecard aggregates with locked metric set

`compute_scorecard(records)` SHALL group records by `scenario_id` and produce one `ScenarioScorecard` per group with these metrics computed over the HONEST_ESTIMATE subset:

- `n_records_total` — count of ALL records with this scenario_id (pre-filter)
- `n_records_used` — count of HONEST_ESTIMATE records (post-filter)
- `decision_summary` — `DecisionSummary` with `n_correct`, `n_false_ship`, `n_missed_win`, `decision_matrix` (oracle×actual count), `cell_regret` (per-cell `CellRegretStats(mean, median)`)
- `coverage_rate` — fraction of CIs containing the true effect, in `[0, 1]`
- `bias` — `mean(estimated_lift - effect)` in metric-native units
- `rmse` — `sqrt(mean((estimated_lift - effect)^2))` in metric-native units
- `false_ship_rate` — `n_false_ship / n_records_used` (total-denominator, not conditional)
- `missed_win_rate` — `n_missed_win / n_records_used` (total-denominator)
- `mean_regret` — mean of non-None regret values; `None` if all records have undefined regret
- `mean_regret_cpm` — `mean_regret * 1000` (cost-per-mille scale) if `mean_regret` is not None, else `None`

When `n_records_used == 0`, all metric fields except `n_records_total`, `n_records_used`, and `decision_summary` SHALL be `None`.

#### Scenario: All seven metric fields populated when records present
- **GIVEN** ≥ 10 HONEST_ESTIMATE records sharing `scenario_id == "abc"`
- **WHEN** `compute_scorecard(records)` runs
- **THEN** the returned scorecard for `"abc"` has non-None values for `coverage_rate`, `bias`, `rmse`, `false_ship_rate`, `missed_win_rate`, `mean_regret`, `mean_regret_cpm`
- **AND** `coverage_rate` is in `[0.0, 1.0]`
- **AND** `false_ship_rate + missed_win_rate ≤ 1.0` (these can't simultaneously exceed total)
- **AND** `mean_regret_cpm == mean_regret * 1000`

#### Scenario: Empty post-filter group produces nulls
- **GIVEN** records all with `analysis_mode != ClaimLevel.HONEST_ESTIMATE` for some `scenario_id == "xyz"`
- **WHEN** `compute_scorecard(records)` runs
- **THEN** the scorecard for `"xyz"` has `n_records_total > 0`, `n_records_used == 0`
- **AND** `coverage_rate`, `bias`, `rmse`, `false_ship_rate`, `missed_win_rate`, `mean_regret`, `mean_regret_cpm` are all `None`

#### Scenario: Stable ordering by scenario_id
- **WHEN** `compute_scorecard(records)` is invoked twice on the same input
- **THEN** the returned lists are identical (same order, same content)
- **AND** scenarios appear in `scenario_id`-sorted order

### Requirement: DecisionSummary preserves the full oracle×actual matrix

`DecisionSummary.decision_matrix` SHALL be a sparse 2-D nested dict of counts: `{oracle_decision_value: {actual_decision_value: count}}`. Keys are `Decision` enum string values. Sparse — only cells with non-zero counts are present. The convenience scalars (`n_correct`, `n_false_ship`, `n_missed_win`) are derived views of the matrix for the current 2-arm phase; when multi-arm support lands, the matrix extends without API breakage.

`DecisionSummary.cell_regret` SHALL mirror `decision_matrix`'s key structure exactly: same outer keys, same inner keys per outer key. Each inner value is a `CellRegretStats(mean, median)`, with `None`/`None` when no records in the cell define regret.

#### Scenario: Matrix and cell_regret have identical key structure
- **GIVEN** a non-empty `DecisionSummary` produced by `_build_decision_summary(records)`
- **WHEN** `set(decision_matrix.keys())` and `set(cell_regret.keys())` are compared
- **THEN** they are equal (same outer keys)
- **AND** for each outer key `k`, `set(decision_matrix[k].keys()) == set(cell_regret[k].keys())` (same inner keys)

#### Scenario: cell_regret carries float|None statistics
- **WHEN** any `CellRegretStats` instance is inspected
- **THEN** `mean` is `float | None` and `median` is `float | None`
- **AND** `mean is None` iff `median is None` (defined-together invariant)

### Requirement: SBC corrections produced by `fit_sbc_correction.py` are consumed by sequential targeting

The `fit_sbc_correction.py` script SHALL produce `ptau_correction.json` and `coverage_correction.json` artifacts whose schemas are the boundary contract between sweeps and deployment. `pytyche.target.sequential._load_sbc_corrections(path)` SHALL load these artifacts; `_apply_ptau_correction(p, corrections)` and `_apply_coverage_correction(level, corrections)` SHALL apply them inside `run_sequential_targeting`.

#### Scenario: ptau_correction.json round-trips through load
- **GIVEN** a `ptau_correction.json` produced by `fit_sbc_correction.py` over a real sweep
- **WHEN** `_load_sbc_corrections(path)` is invoked
- **THEN** the load succeeds without raising
- **AND** the returned dict has the keys consumed by `_apply_ptau_correction`

#### Scenario: Sequential targeting respects sbc_correction_path
- **GIVEN** a `TargetingSimConfig(sbc_correction_path="corrections/")` and a real generated DGP
- **WHEN** `run_sequential_targeting(config)` runs
- **THEN** the per-round metrics include the corrected coverage rates (i.e., `_apply_coverage_correction` was invoked) and corrected p(τ>0) values (`_apply_ptau_correction` was invoked)
- **AND** when `sbc_correction_path is None`, no correction is applied (falls back to the raw posterior calibration)
