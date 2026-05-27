## ADDED Requirements

### Requirement: Two-layer correction artifact contract

The system SHALL persist a fitted layered calibration as two cooperating JSON files in a `corrections/` subdirectory of an SBC sweep run: `coverage_correction.json` (the existing R(p) artifact, unchanged) and `scale_family_correction.json` (new). The `scale_family_correction.json` SHALL be a single JSON object with the following keys:

- `c` (float): the fitted 1-parameter Gaussian scale parameter.
- `max_recorded_nominal` (float): the largest nominal coverage level present in the SBC sweep's recorded levels.
- `max_recorded_actual` (float): the actual coverage observed at `max_recorded_nominal` (the R(p) ceiling value).
- `fit_method` (string): identifier of the fitting procedure (e.g., `"gaussian_scale_lsq"`).
- `n_points_fit` (int): number of (nominal, actual) pairs the parametric form was fit against.

The system SHALL NOT require `scale_family_correction.json` to exist for a correction to be applied; consumers SHALL treat its absence as "no scale-family inflation available; use R(p) only."

#### Scenario: scale_family_correction.json round-trips through json.load and json.dump
- **WHEN** a fitted scale-family correction is serialized via `json.dump` and reloaded via `json.load`
- **THEN** the reloaded dict has all five required keys with the original numerical values within float64 precision

#### Scenario: missing scale_family_correction.json degrades gracefully
- **WHEN** `LayeredCalibrationCorrection.from_directory(path)` is called on a directory containing only `coverage_correction.json`
- **THEN** the loader returns a correction object with `scale_family = None` and consumers can apply R(p)-only calibration within the recorded range

### Requirement: LayeredCalibrationCorrection dataclass

The system SHALL expose `pytyche.calibrate.layered.LayeredCalibrationCorrection` as a frozen dataclass with fields:

- `coverage_correction: dict` (the R(p) curve, schema `{"x_thresholds": list[float], "y_values": list[float]}` matching the existing `scripts/fit_sbc_correction.py` format).
- `scale_family: dict | None` (the scale-family parameters as defined above, or `None` if no scale-family JSON was present).

The dataclass SHALL provide a `from_directory(path: str | Path) -> LayeredCalibrationCorrection` constructor that loads both JSON files from `<path>/coverage_correction.json` and `<path>/scale_family_correction.json` (the latter optional).

#### Scenario: from_directory loads both files when present
- **WHEN** `LayeredCalibrationCorrection.from_directory(path)` is called on a directory with both JSON files
- **THEN** the returned object has `coverage_correction` populated from the R(p) file AND `scale_family` populated from the scale-family file

#### Scenario: from_directory handles missing scale_family
- **WHEN** `LayeredCalibrationCorrection.from_directory(path)` is called on a directory with only `coverage_correction.json`
- **THEN** the returned object has `coverage_correction` populated AND `scale_family` set to `None`

### Requirement: apply_layered_calibration deployment primitive

The system SHALL expose `pytyche.calibrate.layered.apply_layered_calibration(result, correction, desired_coverage) -> CalibratedIntervals` as a stateless function with the signature:

- `result: JointGPUBCFResult` (provides `rpv_cate_samples: ndarray[shape=(n, S)]`).
- `correction: LayeredCalibrationCorrection`.
- `desired_coverage: float` in `(0, 1)`.

The function SHALL NOT mutate `result`. The function SHALL return a `CalibratedIntervals` dataclass with fields:

- `lower: ndarray[shape=(n,)]` — per-test-point lower interval endpoints.
- `upper: ndarray[shape=(n,)]` — per-test-point upper interval endpoints.
- `desired_coverage: float` — the requested coverage level.
- `achieved_actual_coverage: float | None` — populated when ground-truth CATEs are passed in; `None` otherwise.
- `method: str` — `"r_of_p"` if R(p) inversion fired, `"scale_family"` if Gaussian-scale inflation fired.
- `applied_corrections: dict` — provenance data including the inverted nominal level (if R(p)) or the multiplier `s` (if scale-family).

#### Scenario: invalid desired_coverage rejected
- **WHEN** `apply_layered_calibration` is called with `desired_coverage <= 0` or `>= 1`
- **THEN** the function raises `ValueError` naming the invalid value

#### Scenario: scale-family inflation fails loudly when scale_family is None
- **WHEN** `apply_layered_calibration` is called with `desired_coverage` above the R(p) ceiling AND `correction.scale_family is None`
- **THEN** the function raises a clear error indicating that past-ceiling calibration is not available

### Requirement: R(p) regime — desired coverage within recorded range

When `desired_coverage` is at or below the R(p) ceiling (`correction.scale_family["max_recorded_actual"]` if scale_family is present, else the maximum of `coverage_correction["y_values"]`), the system SHALL use R(p) inversion to compute the calibrated interval:

- Invert the isotonic R(p) curve to find the nominal level `n*` such that `R(n*) = desired_coverage` (using `np.interp` on the de-duplicated isotonic curve).
- Compute the calibrated interval as `(np.quantile(result.rpv_cate_samples, (1-n*)/2, axis=1), np.quantile(result.rpv_cate_samples, 1-(1-n*)/2, axis=1))`.
- Set `method = "r_of_p"`. Record `n*` in `applied_corrections`.

#### Scenario: R(p) regime produces interval at correct quantiles
- **WHEN** `apply_layered_calibration` is called with `desired_coverage = 0.80` and an R(p) correction where `R(0.90) = 0.80`
- **THEN** the returned `lower` equals `np.quantile(rpv_cate_samples, 0.05, axis=1)` and `upper` equals `np.quantile(rpv_cate_samples, 0.95, axis=1)`

#### Scenario: R(p) identity correction matches naive quantile
- **WHEN** `apply_layered_calibration` is called with an identity R(p) correction (`R(p) = p` for all recorded p) and `desired_coverage = 0.90`
- **THEN** the returned interval matches `np.quantile(rpv_cate_samples, [0.05, 0.95], axis=1)` within float32 precision

### Requirement: Scale-family regime — desired coverage past the R(p) ceiling

When `desired_coverage` exceeds the R(p) ceiling, the system SHALL use the Gaussian z-score-ratio multiplier:

- Anchor at the recorded ceiling: compute `(q_low, q_high)` as `np.quantile(result.rpv_cate_samples, [(1 - max_recorded_nominal)/2, 1 - (1 - max_recorded_nominal)/2], axis=1)`.
- Compute the multiplier `s = scipy.stats.norm.ppf((1 + desired_coverage) / 2) / scipy.stats.norm.ppf((1 + max_recorded_actual) / 2)`.
- Compute the posterior mean per-point: `mean = np.mean(result.rpv_cate_samples, axis=1)`.
- Compute the calibrated interval as `(mean - s * (mean - q_low), mean + s * (q_high - mean))`.
- Set `method = "scale_family"`. Record `s` and the anchor values in `applied_corrections`.

#### Scenario: scale-family multiplier matches Gaussian z-score ratio
- **WHEN** `apply_layered_calibration` is called with `desired_coverage = 0.99`, scale_family with `max_recorded_actual = 0.83`
- **THEN** `applied_corrections["multiplier_s"]` equals `scipy.stats.norm.ppf(0.995) / scipy.stats.norm.ppf(0.915)` within float64 precision

#### Scenario: scale-family symmetric inflation around posterior mean
- **WHEN** `apply_layered_calibration` runs in scale-family regime with a known per-point posterior mean
- **THEN** the returned `lower` and `upper` are equidistant from the posterior mean (`upper - mean == mean - lower` per-point, within float32 precision)

### Requirement: fit_scale_family_correction fitter

The system SHALL expose `scripts/fit_sbc_correction.py:fit_scale_family_correction(rows: list[dict]) -> dict` that consumes the existing per-fit metric rows (the same input shape as `fit_coverage_correction`) and returns the scale-family JSON dict.

The fitter SHALL:

- Extract (nominal, actual) pairs from `metrics.coverage_*` columns in each row, where nominal levels match the `COVERAGE_LEVELS` constant.
- Fit a single scale parameter `c` via `scipy.optimize.minimize_scalar` or equivalent least-squares minimization against the model `actual(p) = 2 * scipy.stats.norm.cdf(c * scipy.stats.norm.ppf((1 + p) / 2)) - 1`.
- Record `max_recorded_nominal`, `max_recorded_actual` (median across fits at that level, to be robust to per-fit noise), and `n_points_fit` (total number of (nominal, actual) data points the fit consumed).
- Return the dict with the required schema above.

#### Scenario: fitter handles single-fit input
- **WHEN** `fit_scale_family_correction` is called with `rows = [single_row]` containing all 12 recorded coverage levels
- **THEN** the fitter returns a valid dict with `c` finite, `n_points_fit = 12`

#### Scenario: fitter on identity-coverage data yields c near 1.0
- **WHEN** `fit_scale_family_correction` is called with rows where `actual(p) = p` for all recorded p
- **THEN** the returned `c` is within `0.05` of `1.0` (the Gaussian-scale c=1 corresponds to a well-calibrated Gaussian)

### Requirement: matplotlib diagnostic plot

The system SHALL produce a matplotlib diagnostic plot at `<sweep_dir>/corrections/plots/scale_family_diagnostic.png` whenever `fit_scale_family_correction` writes its JSON. The plot SHALL show:

- Recorded (nominal, actual) points (scatter).
- The non-parametric R(p) isotonic step curve.
- The parametric scale-family curve `actual(p) = 2Φ(c·Φ⁻¹((1+p)/2)) − 1` evaluated on a dense grid.
- A vertical marker at the R(p) ceiling (`max_recorded_nominal`).
- The extrapolation regime (right of the ceiling) shaded or visually distinguished.

The plot SHALL be self-contained (no external lookups required to interpret) with axis labels (`Nominal coverage`, `Actual coverage`), title indicating the sweep ID, and a legend distinguishing R(p) from the parametric curve.

#### Scenario: diagnostic plot file created alongside JSON
- **WHEN** `fit_sbc_correction.py` runs with the new scale-family fitter enabled on an SBC sweep directory
- **THEN** both `corrections/scale_family_correction.json` AND `corrections/plots/scale_family_diagnostic.png` exist after the run

### Requirement: predict_from_dict and invert_correction library availability

The system SHALL expose `pytyche.calibrate._correction_io.predict_from_dict(correction: dict, x: ndarray) -> ndarray` and `pytyche.calibrate._correction_io.invert_correction(correction: dict, desired_actual: float | ndarray) -> float | ndarray` as importable library functions. These functions SHALL preserve the existing input/output behaviour from `scripts/fit_sbc_correction.py:199-232` so that consumers (including `scripts/fit_sbc_correction.py` itself) can import them without depending on the `scripts/` directory.

#### Scenario: library import works without scripts on PYTHONPATH
- **WHEN** a consumer does `from pytyche.calibrate._correction_io import predict_from_dict, invert_correction`
- **THEN** both functions are importable and operate on dicts with the existing R(p) JSON schema

#### Scenario: script-side functions delegate to library
- **WHEN** `scripts/fit_sbc_correction.py:predict_from_dict` is called
- **THEN** the script-side function returns the same result as `pytyche.calibrate._correction_io.predict_from_dict` for the same input

### Requirement: hard boundary switch with no smoothing

The system SHALL use a hard switch at the R(p) ceiling — R(p) regime when `desired_coverage <= max_recorded_actual`, scale-family regime when `desired_coverage > max_recorded_actual`. There SHALL be no transition zone, blend, or interpolation between the two regimes in this iteration. The diagnostic plot is the primary acceptance artifact for verifying the boundary behaviour is in the noise floor; a follow-up change MAY introduce smooth blending if the diagnostic reveals pathological discontinuity.

#### Scenario: boundary behaviour is observable in the diagnostic plot
- **WHEN** a user inspects `<sweep_dir>/corrections/plots/scale_family_diagnostic.png`
- **THEN** the plot makes the boundary location and the discontinuity (if any) between R(p) and the parametric curve visually clear

#### Scenario: desired_coverage exactly at ceiling uses R(p) regime
- **WHEN** `apply_layered_calibration` is called with `desired_coverage == correction.scale_family["max_recorded_actual"]`
- **THEN** the function uses R(p) inversion (R(p) regime is `<=`, scale-family is strictly `>`)
