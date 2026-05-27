## ADDED Requirements

### Requirement: Two-layer correction artifact contract

The system SHALL persist a fitted layered calibration as two cooperating JSON files in a `corrections/` subdirectory of an SBC sweep run: `coverage_correction.json` (the existing R(p) artifact, unchanged) and `scale_family_correction.json` (new). The `scale_family_correction.json` SHALL be a single JSON object with the following keys:

- `c` (float): the fitted 1-parameter Gaussian scale parameter. Used only for diagnostic-plot rendering; not read at deployment time (see Requirement "c parameter — diagnostic validation only").
- `max_recorded_nominal` (float): the largest nominal coverage level present in the SBC sweep's recorded levels.
- `max_recorded_actual` (float): the actual coverage observed at `max_recorded_nominal` (the R(p) ceiling value, median across SBC fits at that level).
- `fit_method` (string): identifier of the LSQ fitting procedure used for `c` (e.g., `"gaussian_scale_lsq"`).
- `n_points_fit` (int): number of (nominal, actual) pairs the parametric form was fit against.

Newly-produced sweeps SHALL write both files. Loaders consume the pair via the explicit mode contract defined in Requirement "LayeredCalibrationCorrection dataclass" — there is no silent fallback for a missing `scale_family_correction.json`; the caller MUST declare `mode="r_of_p_only"` to consume an R(p)-only correction (e.g., a legacy sweep produced before this requirement landed).

#### Scenario: scale_family_correction.json round-trips through json.load and json.dump
- **WHEN** a fitted scale-family correction is serialized via `json.dump` and reloaded via `json.load`
- **THEN** the reloaded dict has all five required keys with the original numerical values within float64 precision

### Requirement: LayeredCalibrationCorrection dataclass

The system SHALL expose `pytyche.calibrate.layered.LayeredCalibrationCorrection` as a frozen dataclass with the following fields, each holding a typed inner dataclass rather than a loose `dict`:

- `mode: Literal["layered", "r_of_p_only"]` — selects which deployment regimes are supported.
- `coverage_correction: CoverageCorrection` — a frozen dataclass with fields `x_thresholds: tuple[float, ...]` and `y_values: tuple[float, ...]` (the existing R(p) curve, matching the `scripts/fit_sbc_correction.py` JSON shape).
- `scale_family: ScaleFamilyCorrection | None` — a frozen dataclass with fields `c: float`, `max_recorded_nominal: float`, `max_recorded_actual: float`, `fit_method: str`, `n_points_fit: int`. SHALL be present when `mode == "layered"`; SHALL be `None` when `mode == "r_of_p_only"`.

The dataclass SHALL validate at construction that `scale_family` is non-`None` iff `mode == "layered"`, raising `ValueError` naming the inconsistent fields otherwise.

The dataclass SHALL provide a `from_directory(path: str | Path, *, mode: Literal["layered", "r_of_p_only"]) -> LayeredCalibrationCorrection` classmethod requiring an explicit `mode` keyword argument (no default). Behavior:

- `mode == "layered"`: both `<path>/coverage_correction.json` AND `<path>/scale_family_correction.json` MUST exist. Missing either file SHALL raise `FileNotFoundError` naming the missing file.
- `mode == "r_of_p_only"`: only `<path>/coverage_correction.json` is read. If `<path>/scale_family_correction.json` is also present, the loader SHALL emit a `UserWarning` noting that a scale-family file exists but is being ignored due to the explicit `r_of_p_only` mode (visible signal, not silent).

#### Scenario: from_directory in layered mode loads both files
- **WHEN** `LayeredCalibrationCorrection.from_directory(path, mode="layered")` is called on a directory with both JSON files
- **THEN** the returned object has `mode == "layered"`, `coverage_correction` populated as a `CoverageCorrection` instance, and `scale_family` populated as a `ScaleFamilyCorrection` instance

#### Scenario: from_directory in layered mode raises when scale_family missing
- **WHEN** `LayeredCalibrationCorrection.from_directory(path, mode="layered")` is called on a directory containing only `coverage_correction.json`
- **THEN** `FileNotFoundError` is raised naming `scale_family_correction.json`

#### Scenario: from_directory in r_of_p_only mode loads coverage only
- **WHEN** `LayeredCalibrationCorrection.from_directory(path, mode="r_of_p_only")` is called on a directory containing only `coverage_correction.json`
- **THEN** the returned object has `mode == "r_of_p_only"`, `coverage_correction` populated, and `scale_family is None`

#### Scenario: from_directory in r_of_p_only mode warns when scale_family file present
- **WHEN** `LayeredCalibrationCorrection.from_directory(path, mode="r_of_p_only")` is called on a directory with both JSON files
- **THEN** the returned object has `mode == "r_of_p_only"` and `scale_family is None`, AND a `UserWarning` is emitted naming `scale_family_correction.json` as ignored

#### Scenario: from_directory requires explicit mode argument
- **WHEN** `LayeredCalibrationCorrection.from_directory(path)` is called without the `mode` keyword
- **THEN** `TypeError` is raised (positional `mode` is forbidden; keyword-only with no default)

#### Scenario: construction rejects mode/scale_family inconsistency
- **WHEN** `LayeredCalibrationCorrection(mode="layered", coverage_correction=..., scale_family=None)` is constructed
- **THEN** `ValueError` is raised naming `mode` and `scale_family` as inconsistent; the same applies symmetrically to `mode="r_of_p_only"` paired with a non-None `scale_family`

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

#### Scenario: scale-family inflation fails loudly in r_of_p_only mode past ceiling
- **WHEN** `apply_layered_calibration` is called with `correction.mode == "r_of_p_only"` AND `desired_coverage` above the R(p) ceiling
- **THEN** the function raises a clear error indicating that past-ceiling calibration is not available in r_of_p_only mode and naming the ceiling value the caller is exceeding

### Requirement: R(p) regime — desired coverage within recorded range

When `desired_coverage` is at or below the R(p) ceiling (`correction.scale_family.max_recorded_actual` when `mode == "layered"`; `max(correction.coverage_correction.y_values)` when `mode == "r_of_p_only"`), the system SHALL use R(p) inversion to compute the calibrated interval:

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

#### Scenario: scale-family preserves empirical asymmetry around posterior mean
- **WHEN** `apply_layered_calibration` runs in scale-family regime on a per-point posterior where the empirical anchor quantiles are asymmetric around the mean (`q_high - mean != mean - q_low`, as is common for low-conversion hurdle CATEs)
- **THEN** the returned `(upper - mean) / (q_high - mean) == (mean - lower) / (mean - q_low)` per-point within float32 precision — the multiplier `s` scales both half-widths by the same factor and the empirical asymmetry recorded at the anchor is preserved

### Requirement: c parameter — diagnostic validation only, not deployment

The fitted Gaussian-scale parameter `c` (persisted in `scale_family_correction.json`) SHALL serve only the diagnostic plot. The deployment path in `apply_layered_calibration` SHALL NOT read `c` for any computation. The scale-family multiplier in the past-ceiling regime is computed from `max_recorded_actual` (the SBC-measured empirical ceiling-actual, median across fits) and per-point empirical `(q_low, q_high)` at the anchor's nominal quantile.

**Rationale.** Two separable roles for the recorded SBC curve:

- **Deployment scaling.** Anchored at the SBC-measured ceiling `(max_recorded_nominal, max_recorded_actual)`. This pair is a measurement, not a model fit — exact at the boundary by construction, no LSQ residual. Combined with per-point empirical `(q_low, q_high)`, it preserves hurdle-CATE asymmetry that a fully-Gaussian-shape parameterization would average away.
- **Model-fit visualization.** `c` is fit by LSQ across all recorded levels so the diagnostic plot can render a Gaussian-scale-model overlay, giving the reviewer a visual gate on "is the Gaussian-scale assumption plausible across the recorded range at all?" Bad LSQ residuals across the recorded range → the parametric assumption is suspect → past-ceiling extrapolation should not be trusted → pilot diagnostic gate fails.

The two roles are deliberately separated so the deployment path is anchor-exact while the diagnostic plot remains an honest visualization of how well a Gaussian-scale model fits the recorded data.

#### Scenario: applied_corrections does not surface c
- **WHEN** `apply_layered_calibration` runs in scale-family regime
- **THEN** the returned `CalibratedIntervals.applied_corrections` dict contains the multiplier `s`, `max_recorded_nominal`, `max_recorded_actual`, and per-point anchor quantiles, but DOES NOT contain `c` — the deployment never read it

#### Scenario: c is rendered on diagnostic plot
- **WHEN** the matplotlib diagnostic plot is generated alongside `scale_family_correction.json`
- **THEN** the plot's parametric curve `actual(p) = 2Φ(c·Φ⁻¹((1+p)/2)) − 1` is rendered using the persisted `c` value, distinct from the empirical scatter and R(p) step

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
- **WHEN** `apply_layered_calibration` is called with `desired_coverage == correction.scale_family.max_recorded_actual` (layered mode)
- **THEN** the function uses R(p) inversion (R(p) regime is `<=`, scale-family is strictly `>`)
