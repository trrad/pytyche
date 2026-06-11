## MODIFIED Requirements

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
- `analysis_mode` ← stamped `ClaimLevel.HONEST_ESTIMATE`. `AnalysisResult` carries no claim-level field; the BCF posterior summaries `calibrate` consumes are honest estimates by construction. (The prior scenario describing claim-level pass-through referenced a v1 field that no longer exists.)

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
