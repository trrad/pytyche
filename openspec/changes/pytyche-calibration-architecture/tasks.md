## 1. Z. Experiment-tracking foundation (lands before A/B/C — dvclive + DVC + manifest schema)

- [ ] 1.1 Add `dvc` (>=3.x) and `dvclive` (>=3.x) to `pyproject.toml` dependencies. Run `uv lock` to refresh `uv.lock`.
- [ ] 1.2 Initialize DVC at repo root: `dvc init` (creates `.dvc/` cache + config).
- [ ] 1.3 Create `.dvcignore` at repo root excluding `runs/**/rpv_cate_samples*` and `runs/**/*_samples.npy` patterns.
- [ ] 1.4 Create canonical manifest JSON schema document at `docs/specs/experiment-manifest-schema.json` (or equivalent location). Required top-level fields: `manifest_schema_version`, `experiment_id`, `timestamp_utc`, `git`, `env`, `params`, `data_hashes`. Reserved `pytyche.*` namespace for per-capability extension keys.
- [ ] 1.5 Implement `src/pytyche/experiments/manifest.py` (~150-250 LoC excluding docstrings/blanks/imports):
  - `build_manifest(*, experiment_id, params, extensions, data_hashes=None) -> dict` — populates git (sha/dirty/branch), env (python/platform), timestamp_utc automatically.
  - `validate_manifest(manifest: dict) -> None` — raises on missing required fields or invalid `pytyche.*` extension keys.
  - `write_manifest(manifest: dict, path) -> None` — atomic write (tmp file + rename).
- [ ] 1.6 Unit tests at `tests/test_experiments/test_manifest.py`:
  - `build_manifest` populates git/env automatically (clean repo case).
  - `validate_manifest` raises on missing required field.
  - `build_manifest` accepts `pytyche.calibration` extension under the `extensions` argument.
  - Manifest with unknown `pytyche.<capability>` key rejected.
  - Manifest with non-`pytyche.*` extension key permitted (other libraries can extend).
- [ ] 1.7 Wrap `scripts/calibration_sweep_v2.py`'s per-fit loop with `dvclive.Live`. Log per-fit metrics: `coverage_<level>` for each recorded nominal, `rmse`, `bias`, `wall_seconds`. Log per-fit params: master_seed-derived seed, n_visitors, generator_family. Existing `summary.json` + `aggregate.csv` writes preserved unchanged.
- [ ] 1.8 At sweep start, build and write per-sweep `manifest.json` to the sweep directory via `pytyche.experiments.manifest`. Populate `pytyche.calibration` extension with `master_seed`, `n_configs`, `scales`, `generator_family`, `sweep_kind` (CLI flag, defaulting to `"exploratory"`).
- [ ] 1.9 Add `--sweep-kind` CLI flag to `scripts/calibration_sweep_v2.py` (choices: `train`, `test`, `exploratory`). When `test`, accept an optional `--links-trained-from <experiment_id>` flag that populates the manifest's `pytyche.calibration.links.trained_correction_from`.
- [ ] 1.10 Write `dvc.yaml` at repo root with three stages:
  - `calibration_sweep`: cmd runs `scripts/calibration_sweep_v2.py` with parametrized config. deps: script + `src/pytyche/`. outs: sweep directory.
  - `fit_corrections`: cmd runs `scripts/fit_sbc_correction.py` on a sweep directory. deps: script + sweep's `aggregate.csv`. outs: sweep's `corrections/`.
  - `evaluate_layered`: cmd runs `scripts/evaluate_layered_calibration.py` on (train, test) pair. deps: script + train corrections + test sweep. outs: test sweep's `evaluation/`.
- [ ] 1.11 Verify pipeline: `dvc dag` parses `dvc.yaml` cleanly; `dvc remote list` returns empty (no remotes in minimum-viable scope).
- [ ] 1.12 **Agentic-control enforcement** (per design.md Q12). Three layers, all required:
  - (a) Update `CLAUDE.md` with an explicit "experiment-tracking conventions" section: when running any sweep / SBC / microbench, use `dvc repro <stage>` (NOT raw `python scripts/...`). Future Claude sessions opening this repo SHALL see this section before suggesting sweep invocations.
  - (b) Add a hard gate at `scripts/calibration_sweep_v2.py` entry: if dvclive is importable but no `Live` context is open, refuse with a clear error directing the user to `dvc repro calibration_sweep`. Bypass flag for legitimate exploratory use (`--no-tracking` with an audible warning).
  - (c) Write `docs/concepts/experiment-tracking.md` documenting the manifest schema, dvclive usage pattern, how to run a sweep via `dvc repro`, how to compare across sweeps via the manifest + aggregate.csv files, and the rationale (why we don't use MLflow/wandb, what the per-capability extension keys mean).

## 2. A. Multiplicative width inflation in fit_sbc_correction.py

- [ ] 2.1 Refactor `predict_from_dict` and `invert_correction` from `scripts/fit_sbc_correction.py:199-232` into a new library module `src/pytyche/calibrate/_correction_io.py`. Preserve input/output behaviour exactly. Update `scripts/fit_sbc_correction.py` to import from the new module (or thin-wrapper the script-side functions).
- [ ] 2.2 Add `fit_scale_family_correction(rows: list[dict]) -> dict` to `scripts/fit_sbc_correction.py`:
  - Extract (nominal, actual) pairs from `metrics.coverage_*` columns matching `COVERAGE_LEVELS`.
  - Fit 1-parameter Gaussian scale `c` via `scipy.optimize.minimize_scalar` (or similar) against `actual(p) = 2·Φ(c·Φ⁻¹((1+p)/2)) − 1`.
  - Record `max_recorded_nominal`, `max_recorded_actual` (median across fits at the ceiling to reduce per-fit noise), `fit_method="gaussian_scale_lsq"`, `n_points_fit`.
  - Return the dict with required schema.
- [ ] 2.3 Add `scale_family_correction.json` to the JSON serialization path in `scripts/fit_sbc_correction.py:main()` alongside the existing 4 corrections.
- [ ] 2.4 Add matplotlib diagnostic plot helper (new function in `scripts/fit_sbc_correction.py` mirroring the existing `plot_correction` plotext function). Output PNG to `<sweep_dir>/corrections/plots/scale_family_diagnostic.png`. Plot contents per spec: recorded points (scatter), R(p) isotonic step, parametric scale-family curve, ceiling marker, extrapolation shading, axis labels, title, legend.
- [ ] 2.5 (Optional, fires only if A.2 fit quality is poor) Extend `COVERAGE_LEVELS` at `scripts/fit_sbc_correction.py:30` to include additional extreme nominal levels (e.g., 0.9999). Keep in sync with `src/pytyche/bcf/diagnostics/__init__.py:603,1230`. Decision deferred until 2.2 results visible on existing sweep artifacts (`runs/cal_sweep_v2_20260509_*/`).
- [ ] 2.6 Smoke-test `scripts/fit_sbc_correction.py` on existing `runs/cal_sweep_v2_20260509_*/` artifact: verify all 5 correction JSONs produced + matplotlib PNG written. Inspect the PNG; if pathological discontinuity at boundary, escalate before pilot sweep.

## 3. B. LayeredCalibration primitive in src/pytyche/calibrate/layered.py

- [ ] 3.1 Implement `src/pytyche/calibrate/layered.py`:
  - `LayeredCalibrationCorrection` frozen dataclass with `coverage_correction: dict`, `scale_family: dict | None`, classmethod `from_directory(path) -> LayeredCalibrationCorrection`.
  - `CalibratedIntervals` frozen dataclass with `lower`, `upper`, `desired_coverage`, `achieved_actual_coverage`, `method`, `applied_corrections`.
  - `apply_layered_calibration(result, correction, desired_coverage) -> CalibratedIntervals` stateless function.
- [ ] 3.2 Implement R(p) regime branch in `apply_layered_calibration`: invert R(p) via `_correction_io.invert_correction`, compute `np.quantile(rpv_cate_samples, [(1-n*)/2, 1-(1-n*)/2], axis=1)`. Record `n*` in `applied_corrections`.
- [ ] 3.3 Implement scale-family regime branch in `apply_layered_calibration`: anchor at recorded ceiling quantiles, compute multiplier `s` via `scipy.stats.norm.ppf` ratio, inflate symmetrically around posterior mean. Record `s` + anchors in `applied_corrections`.
- [ ] 3.4 Implement hard boundary switch at `correction.scale_family["max_recorded_actual"]` (R(p) regime for `<=`, scale-family for strictly `>`). Raise clear error if scale-family is None and desired is past ceiling.
- [ ] 3.5 Unit tests at `tests/test_calibrate/test_layered.py`:
  - Synthetic Gaussian posterior at known truth → calibrated interval matches analytical `np.quantile`.
  - R(p)-regime: identity R(p) correction → matches naive quantile of `rpv_cate_samples`.
  - Scale-family-regime: known c → returned `s` matches `Φ⁻¹((1+desired)/2) / Φ⁻¹((1+ceiling_actual)/2)`.
  - Scale-family-regime: lower/upper symmetric around posterior mean per-point.
  - Invalid `desired_coverage` rejected (≤ 0 or ≥ 1).
  - Past-ceiling with `scale_family=None` raises clear error.
  - `from_directory` loads both JSONs; missing scale-family file → `scale_family=None`.
- [ ] 3.6 Integration smoke test: load corrections from existing `runs/cal_sweep_v2_20260509_*/corrections/` (post task 2.6 producing the scale-family JSON), apply to a synthetic-`rpv_cate_samples` from a known Gaussian, verify achieved-coverage close to desired.

## 4. C. Pilot SBC sweep — within-family, n=250k

**Sampler:** no-perturb (pytyche's default `fit_joint_hurdle_bcf` path, grow/prune only). Rationale: ~<10 min per 4-chain fit at n=250k, ~10 GPU-hr for 100-fit train sweep. Perturb-enabled pilot is NOT feasible at this scale today (~11 GPU-hr per 4-chain fit at n=500k longchain per `docs/scratch/perturb-n500k-longchain-2026-05-27.md`). Re-running the SBC sweep on a perturb-enabled baseline is a follow-up after the parallel perturb-optimization track (see `docs/scratch/perturb-compute-deep-dive-2026-05-27.md`) reaches its ~5-10× speedup target.

- [ ] 4.1 Run train sweep: `dvc repro calibration_sweep` with stage params set to `--n-configs 100 --scales 250000 --master-seed <A> --sweep-kind train`. Wall ~8-10 GPU-hr single GPU; supports `--resume`. Run in `tmux` / `nohup`. Capture experiment ID for the test sweep's `--links-trained-from`.
- [ ] 4.2 Run test sweep: `python scripts/calibration_sweep_v2.py --n-configs 10 --scales 250000 --master-seed <B> --sweep-kind test --links-trained-from <train_experiment_id>`. Wall ~0.8 GPU-hr.
- [ ] 4.3 Fit corrections on train: `python scripts/fit_sbc_correction.py <train_sweep_dir>`. Verify all 5 correction JSONs + matplotlib diagnostic PNG written.
- [ ] 4.4 Inspect the diagnostic PNG. Acceptance gate: boundary continuity visually plausible (no obvious pathological discontinuity). If pathological, halt pilot and revisit the parametric form before C.4.
- [ ] 4.5 Implement `scripts/evaluate_layered_calibration.py`:
  - Loads train corrections via `LayeredCalibrationCorrection.from_directory(train_sweep_dir/corrections)`.
  - Walks each test config's `summary.json`. For each, recompute `rpv_cate_samples` if needed (the existing harness retains samples in memory; if persistence is needed, extend the test sweep harness to dump them — alternative: re-fit the test DGPs through a streamlined fit path; preferred: re-use `summary.json` quantile data + truth and avoid re-fitting).
  - Apply `apply_layered_calibration` at desired levels {0.50, 0.80, 0.90, 0.95, 0.99, 0.995, 0.999}.
  - Compute achieved actual coverage on test true_cates (per-DGP and aggregated).
  - Emit summary table (JSON + CSV) + matplotlib plots of (desired vs achieved) per test DGP, with and without correction.
- [ ] 4.6 Apply pre-registered decision rule:
  - **Green**: median achieved-actual within ±0.02 of desired for desired ∈ [0.50, 0.95] AND within ±0.04 for desired ∈ [0.99, 0.999].
  - **Yellow**: passes 0.50-0.95 band but fails extreme-tail band.
  - **Red**: fails both bands.
- [ ] 4.7 Document pilot outcome in a new `docs/scratch/calibration-pilot-result-YYYY-MM-DD.md`: decision-rule classification, plots referenced, next-wave recommendation.

## 5. D. Decision gate (post-pilot)

- [ ] 5.1 If green: write a post-pilot section in `design.md` capturing what shipped + lessons. Open second-wave tasks (cross-family pilot OR production scope) under a new OpenSpec change.
- [ ] 5.2 If yellow: iterate parametric form. Candidates: 2-parameter (scale + tail/df), smooth blend at boundary. Re-run task 2.2 + 2.4 + 3.1-3.6 with the new form; re-run 4.4-4.6.
- [ ] 5.3 If red: revisit architecture. Consider: R(p) with richer recording grid alone, alternative inflation form (per-DGP-family scale params), per-quantile separate corrections.

## 6. Verification

- [ ] 6.1 `openspec validate pytyche-calibration-architecture --strict` passes after each spec/proposal/tasks edit.
- [ ] 6.2 New tests pass: `pytest tests/test_calibrate/test_layered.py tests/test_experiments/test_manifest.py`.
- [ ] 6.3 No regression on existing test suite: `./scripts/run-tests.sh standard` passes.
- [ ] 6.4 `scripts/fit_sbc_correction.py` smoke-test against `runs/cal_sweep_v2_20260509_*/` produces all 5 correction JSONs + matplotlib PNG (task 2.6).
- [ ] 6.5 Pilot decision-rule output (task 4.6) classified green/yellow/red against pre-registered thresholds.
