## REMOVED Requirements

### Requirement: SBC corrections produced by `fit_sbc_correction.py` are consumed by sequential targeting

**Reason**: The deployment-time consumers this requirement pinned (`pytyche.target.sequential._load_sbc_corrections`, `_apply_ptau_correction`, `_apply_coverage_correction`, applied inside `run_sequential_targeting`) are deleted with `target/sequential.py` — the legacy research loop is superseded by the public `pt.sequential_experiment` surface (owner decision 2026-06-11: delete at L1, no shims). The artifact-production half of the contract survives under the replacement requirement below; the in-loop application half migrated to the L2 calibration surface (`pytyche.calibrate.Calibration` + `posterior.apply_calibration`), pinned by `power-loop`'s modified `sweep → corrections → apply` requirement.

## ADDED Requirements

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
