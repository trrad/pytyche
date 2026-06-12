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

`pytyche.calibrate.sbc.calibrate(result, truth, config, scenario_id, seed)` SHALL produce a `CalibrationRecord` (defined at `pytyche.contracts.CalibrationRecord`) carrying everything needed for honest post-hoc evaluation: the ship/don't-ship decision actually made, the oracle's decision under the same rule, the regret (or `None` if regret undefined), and per-record metadata for grouping.

`calibrate` consumes the v0.2 `AnalysisResult` summary surface (the lean shape pinned by `bcf-public-api` "AnalysisResult field inventory pinned" — point estimates and probabilities, no sample arrays). The field mapping:

- `estimated_lift` ← `result.comparisons[0].lift_estimate` (the posterior-mean lift; previously computed as `mean(lift_samples)` from the v1 rich comparison — same quantity, now consumed as a summary)
- `ci_low` / `ci_high` ← `result.comparisons[0].lift_ci`
- `ci_level` ← `0.80` (the pinned credible-interval convention; the v1 per-comparison `lift_ci_level` field no longer exists)
- `probability_positive` ← `result.comparisons[0].probability_positive`
- `probability_better`, `probability_harmful`, `expected_loss_baseline`, `expected_loss_comparison` ← `result.recommendation` (at K = 2 the global recommendation summary is the single comparison's decision-theoretic snapshot)
- `decision` ← `result.recommendation.decision`
- `metric_id` / `estimator_id` ← derived from `result.metric` (validated against `truth.metric_id`)
- `analysis_mode` ← stamped `ClaimLevel.HONEST_ESTIMATE`. `AnalysisResult` carries no claim-level field; the BCF posterior summaries `calibrate` consumes are honest estimates by construction.

Fail-closed input validation is preserved: exactly one comparison (the 2-arm contract), `result.metric` must equal `truth.metric_id`, `scenario_id` must be a non-empty string, `seed` must be an int. Two v1 checks are dropped as vacuous against the summary surface: the non-empty-`lift_samples` check (no sample arrays on the lean `Comparison`) and the `lift_ci` ordering check (an inverted-CI `Comparison` is unconstructible — `Comparison.__post_init__` validates CI ordering at the type level, per the bcf-public-api `AnalysisResult` pinning; one correct path, no dead defense-in-depth).

#### Scenario: Records carry decision + oracle decision
- **GIVEN** a v0.2 `AnalysisResult` (as returned by `posterior.analyze()`) and a corresponding `CalibrationTruth`
- **WHEN** `calibrate(result, truth, oracle_config, scenario_id, seed)` runs
- **THEN** the returned `CalibrationRecord` has `analysis_mode == ClaimLevel.HONEST_ESTIMATE`
- **AND** `decision` equals `result.recommendation.decision`
- **AND** `oracle_decision` reflects the oracle's decision under `oracle_config` applied to the truth
- **AND** `decision_correct` is `True` iff the decision matches the oracle per the decision-correctness rule
- **AND** `regret` is non-negative when defined (or `None` when undefined for this record's decision class)

#### Scenario: Summary-surface field mapping holds
- **GIVEN** an `AnalysisResult` whose single `Comparison` carries known `lift_estimate`, `lift_ci`, `probability_positive` and whose `recommendation` carries known `probability_better`, `probability_harmful`, `expected_loss_baseline`, `expected_loss_comparison`
- **WHEN** `calibrate(result, truth, oracle_config, scenario_id, seed)` runs
- **THEN** the returned record's `estimated_lift`, `ci_low`, `ci_high`, `probability_positive` equal the comparison's values
- **AND** `probability_better`, `probability_harmful`, `expected_loss_baseline`, `expected_loss_comparison` equal the recommendation summary's values
- **AND** `ci_level == 0.80`

#### Scenario: Fail-closed validation preserved
- **WHEN** `calibrate` is invoked with an `AnalysisResult` carrying more than one comparison, OR `result.metric != truth.metric_id`, OR an empty `scenario_id`, OR a non-int `seed`
- **THEN** `ValueError` is raised before any record construction
- **AND** an inverted `lift_ci` cannot reach `calibrate` at all — `Comparison.__post_init__` raises `ValueError` at construction (type-level enforcement, pinned by the contracts suite)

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

### Requirement: SBC correction artifacts feed the calibration artifact surface

The `fit_sbc_correction.py` script SHALL produce `coverage_correction.json`, `scale_family_correction.json`, and `ptau_correction.json` artifacts whose schemas are the boundary contract between sweeps and deployment. The coverage + scale-family pair SHALL load through `LayeredCalibrationCorrection.from_directory(path, mode=...)` (`pytyche.calibrate.layered`) — the payload the `pytyche.calibrate.Calibration` artifact wraps for application via `posterior.apply_calibration`. The `ptau_correction.json` probability-curve artifact remains produced for the p-curve extension of the `Calibration` artifact (parallel calibration-track change); the v0.2 correction scope is intervals-only, so it has no in-library consumer until then.

#### Scenario: corrections directory round-trips through from_directory
- **GIVEN** a `corrections/` directory produced by `fit_sbc_correction.py` over a real sweep
- **WHEN** `LayeredCalibrationCorrection.from_directory("corrections/", mode="layered")` is invoked
- **THEN** the load succeeds without raising
- **AND** the returned correction carries the coverage step function and scale-family parameters the JSON files encode

#### Scenario: ptau artifact remains produced with a stable schema
- **WHEN** `fit_sbc_correction.py` completes over a real sweep
- **THEN** `ptau_correction.json` exists with the isotonic step-function serialization (`{"x": [...], "y": [...], "n_observations": int}`)
- **AND** schema changes require an explicit spec amendment (the calibration-track p-curve work consumes this schema)
