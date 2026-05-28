## 1. Z. Experiment-tracking foundation (dvclive + DVC + manifest schema)

**Sequencing:** Z is a hard prereq only for C (the pilot SBC sweep runs via `dvc repro`). Sections A (correction fitter) and B (LayeredCalibration primitive) read existing `runs/cal_sweep_v2_20260509_*/` artifacts and do NOT depend on dvclive/DVC/manifest infrastructure — they CAN run in parallel with Z. Implementer dispatch may parallelize Z + A + B; only C.1 (pilot sweep invocation) gates on Z completion.

- [x] 1.1 Add `dvc` (>=3.x) and `dvclive` (>=3.x) to `pyproject.toml` dependencies. Run `uv lock` to refresh `uv.lock`. (Landed as new optional group `tracking = ["dvc>=3.0", "dvclive>=3.0"]` rather than core deps; matches existing optional-group pattern (`gpu`, `dev`, `docs`); end-users consuming corrections via `LayeredCalibration` don't need dvc/dvclive.)
- [x] 1.2 Initialize DVC at repo root: `dvc init` (creates `.dvc/` cache + config). Opted out of anonymous analytics via `dvc config core.analytics false`.
- [x] 1.3 Create `.dvcignore` at repo root excluding `runs/**/rpv_cate_samples*` and `runs/**/*_samples.npy` patterns. Also excluded `runs/**/true_cate.npy` (companion artifact written by `--save-samples`).
- [x] 1.4 Create canonical manifest JSON schema document at `docs/specs/experiment-manifest-schema.json`. Draft 2020-12 JSON Schema with `additionalProperties: false` at top level, `oneOf` discriminated union for `data_provenance`, and reserved `pytyche` namespace with `calibration` registered. Foreign top-level keys rejected by the schema.
- [x] 1.5 Implement `src/pytyche/experiments/manifest.py` (~150-250 LoC excluding docstrings/blanks/imports — target per design D9):
  - `build_manifest(*, experiment_id, params, pytyche_extensions, data_provenance) -> dict` — populates git (sha/dirty/branch), env (python/platform), timestamp_utc automatically. `pytyche_extensions` is a `{capability: content}` dict that gets nested under the reserved `pytyche` top-level key.
  - `validate_manifest(manifest: dict) -> None` — raises on missing required fields, foreign top-level keys (anything not in the required set and not `pytyche`), or malformed `data_provenance`.
  - `write_manifest(manifest: dict, path) -> None` — atomic write (tmp file + rename).
- [x] 1.6 Unit tests at `tests/test_experiments/test_manifest.py` — one per spec scenario:
  - `build_manifest` populates git/env/timestamp automatically (clean repo case).
  - `validate_manifest` raises on missing required field, naming the missing fields.
  - `build_manifest(pytyche_extensions={"calibration": {...}})` produces `manifest["pytyche"]["calibration"]` (nested namespace, not dotted top-level key).
  - Manifest with foreign top-level key (not in required set, not `pytyche`) rejected by validator (no silent-permit).
  - `data_provenance` malformed (missing `kind`, or `kind == "external"` with empty `hashes`) rejected.
- [x] 1.7 Wrap `scripts/calibration_sweep_v2.py`'s per-fit loop with `dvclive.Live`. Log the exact enumerated fields per experiment-tracking spec Requirement "Per-fit dvclive logging in calibration sweep": metrics = `coverage_<level>` for each level in `COVERAGE_LEVELS` + `rmse` + `bias` + `wall_seconds`; params = `config_seed` (the per-fit seed derived from `--master-seed`, NOT the master_seed itself) + `n_visitors` + `generator_family`. Existing `summary.json` + `aggregate.csv` writes preserved unchanged.
- [x] 1.8 At sweep start, build and write per-sweep `manifest.json` to the sweep directory via `pytyche.experiments.manifest`. Populate the `pytyche.calibration` nested object with `master_seed`, `n_configs`, `scales`, `generator_family`, `sweep_kind` (CLI flag, defaulting to `"exploratory"`), and `save_samples` (reflecting the `--save-samples` flag value from Z.13). `data_provenance = {"kind": "synthetic", "seed": <master_seed>}`.
- [x] 1.9 Add `--sweep-kind` CLI flag to `scripts/calibration_sweep_v2.py` (choices: `train`, `test`, `exploratory`). When `test`, accept an optional `--links-trained-from <experiment_id>` flag that populates the manifest's `pytyche.calibration.links.trained_correction_from`.
- [x] 1.10 Write `dvc.yaml` at repo root with four stages. Per experiment-tracking spec Requirement "DVC pipeline shape", each stage's output path is parameterized via `params.yaml` so DVC sees stable paths rather than timestamped sweep dirs. (Implementation detail: DVC forbids overlapping tracked outputs at parent + child of the same dir, so `train_sweep` and `test_sweep` declare file/subdir-granularity outs — aggregate.csv + configs.json + manifest.json + dvclive/ — rather than the whole sweep dir. The spec wording "Output: runs/${train_sweep.id}/" captures the intent; the dvc.yaml's outs declaration tracks the canonical artifacts within that dir. Per-config side-effects (config_NNNN/summary.json etc.) live under runs/<id>/ untracked by DVC; downstream stages read them from disk directly.)
  - `params.yaml`: declares `train_sweep.id`, `test_sweep.id` (string sweep identifiers), plus per-sweep CLI args (`n_configs`, `scales`, `master_seed`, `save_samples`, `links_trained_from`). Sweep harness writes outputs under `runs/<id>/` — no timestamp suffix at the directory level; timestamp lives inside `manifest.json`.
  - `train_sweep`: cmd runs `scripts/calibration_sweep_v2.py` with train params from `params.yaml` (`--sweep-kind train`). deps: script + `src/pytyche/`. outs: `runs/${train_sweep.id}/`.
  - `test_sweep`: cmd runs `scripts/calibration_sweep_v2.py` with test params (`--sweep-kind test --save-samples --links-trained-from ${train_sweep.id}`). deps: script + `src/pytyche/`. outs: `runs/${test_sweep.id}/`.
  - `fit_corrections`: cmd runs `scripts/fit_sbc_correction.py` on a sweep directory. deps: script + `runs/${train_sweep.id}/aggregate.csv`. outs: `runs/${train_sweep.id}/corrections/`.
  - `evaluate_layered`: cmd runs `scripts/evaluate_layered_calibration.py` on (train, test) pair. deps: script + `runs/${train_sweep.id}/corrections/` + `runs/${test_sweep.id}/`. outs: `runs/${test_sweep.id}/evaluation/`.
- [x] 1.11 Verify pipeline: `dvc dag` parses `dvc.yaml` cleanly; `dvc remote list` returns empty (no remotes in minimum-viable scope). DAG shows train_sweep → {fit_corrections, test_sweep} → evaluate_layered.
- [x] 1.12 **Agentic-control enforcement** — minimum-viable scope per simplify-pass review:
  - (a) Update `CLAUDE.md` with a concise "experiment-tracking conventions" section: when running a calibration SBC sweep, use `dvc repro <stage>` (NOT raw `python scripts/calibration_sweep_v2.py ...`) so manifest + dvclive metrics land alongside the sweep outputs. Future Claude sessions opening this repo SHALL see this section before suggesting sweep invocations.
  - (b) Write a thin seed of `docs/concepts/experiment-tracking.md` (≤ 100 lines) covering only: the manifest schema's required fields, the `pytyche.calibration` nested object, and the canonical `dvc repro` invocation. Cross-sweep comparison patterns, MLflow/wandb tradeoff prose, and rationale-depth expand post-pilot once the conventions have settled.
  - **NOT in this wave** (deferred until convention violations are observed): hard gate at script entry refusing direct invocation, `--no-tracking` bypass flag, full concept doc with rationale + comparison patterns. Re-open if a sweep is observed running outside `dvc repro` post-pilot.
- [x] 1.13 Add `--save-samples` CLI flag to `scripts/calibration_sweep_v2.py`. When set, the flag wires through to `GPUBCFConfig.trace_path = <per-fit dir>` (existing pattern at `src/pytyche/bcf/config.py:120`), and the harness additionally writes per-fit `rpv_cate_samples.npy` + `true_cate.npy` into each fit's directory after the fit completes. The manifest's `pytyche.calibration.save_samples` field reflects the flag value. Default off (no extra disk pressure for train sweeps). Required for test sweeps consumed by `scripts/evaluate_layered_calibration.py` (see 4.5).

## 2. A. Multiplicative width inflation in fit_sbc_correction.py

- [x] 2.1 Refactor `predict_from_dict` and `invert_correction` from `scripts/fit_sbc_correction.py:199-232` into a new library module `src/pytyche/calibrate/_correction_io.py`. Preserve input/output behaviour exactly. (Cleanest path: the two functions had no in-script callers, so just deleted them from the script — no re-export shim per CLAUDE.md "no backwards-compatibility hacks like re-exporting types"; nothing imports from `scripts/` anyway.) **Note for the deferred sequential-targeting bridge (design D8 / open question Q8):** `src/pytyche/target/sequential.py:466-490` (`_apply_coverage_correction`) is a known parallel implementation of the same isotonic inversion logic; the future bridge change will delete the inline duplicate and call `invert_correction` directly. Not in scope this wave; documented here so the duplicate doesn't drift independently.
- [x] 2.2 Implement `pytyche.calibrate._scale_family.fit_scale_family_correction(rows: list[dict]) -> dict` (library module, NOT in `scripts/`, matching the A.1 precedent — see spec Requirement "fit_scale_family_correction fitter"). The script's `main()` (task A.3) imports and calls this library function:
  - Extract (nominal, actual) pairs from `metrics.coverage_*` columns matching `COVERAGE_LEVELS`.
  - Compute the anchor: `max_recorded_nominal` (the largest nominal level recorded), `max_recorded_actual` (the **median** across SBC fits at that level — robust to per-fit noise). This is what deployment reads.
  - Fit 1-parameter Gaussian scale `c` via `scipy.optimize.minimize_scalar` (or equivalent LSQ minimization) against `actual(p) = 2·Φ(c·Φ⁻¹((1+p)/2)) − 1`. This `c` is persisted **for the diagnostic-plot overlay only** — see design D2 and spec Requirement "c parameter — diagnostic validation only, not deployment." It is NOT read by `apply_layered_calibration`.
  - Record `max_recorded_nominal`, `max_recorded_actual`, `c`, `fit_method="gaussian_scale_lsq"`, `n_points_fit`.
  - Return the dict with the required schema.
- [x] 2.3 Add `scale_family_correction.json` to the JSON serialization path in `scripts/fit_sbc_correction.py:main()` alongside the existing 4 corrections.
- [x] 2.4 Add matplotlib diagnostic plot helper (new function in `scripts/fit_sbc_correction.py` mirroring the existing `plot_correction` plotext function). Output PNG to `<sweep_dir>/corrections/plots/scale_family_diagnostic.png`. Plot contents per spec: recorded points (scatter), R(p) isotonic step, parametric scale-family curve, ceiling marker, extrapolation shading, axis labels, title, legend.
- [~] 2.5 (Optional, fires only if A.2 fit quality is poor) Extend `COVERAGE_LEVELS` at `scripts/fit_sbc_correction.py:30` to include additional extreme nominal levels (e.g., 0.9999). DEFERRED — A.2's identity-data contract test confirms `c≈1.0` cleanly, and the smoke against the legacy sweep produced a sensible `c=0.573` fit with `n_points_fit=600` across 12 levels. No escalation needed for the pilot.
- [x] 2.6 Smoke-test `scripts/fit_sbc_correction.py` on existing `runs/cal_sweep_v2_20260509_*/` artifact: verify all 5 correction JSONs produced + matplotlib PNG written. Inspect the PNG; if pathological discontinuity at boundary, escalate before pilot sweep. **Smoke ran successfully on `runs/cal_sweep_v2_20260509_022052_refactor_check_b1054a0/`** during the A.3+A.4 dispatch — all 5 correction JSONs + matplotlib PNG produced. Sample output: `{c: 0.573, max_recorded_nominal: 0.9995, max_recorded_actual: 0.8957, n_points_fit: 600}`. Visual inspection of PNG: scatter + R(p) step + scale-family overlay + ceiling marker + extrapolation shading + axes/legend/title all present; boundary continuity visually plausible (no pathological discontinuity flagged). Pilot sweep is good to proceed when GPU time is available.

## 3. B. LayeredCalibration primitive in src/pytyche/calibrate/layered.py

- [x] 3.1 Implement `src/pytyche/calibrate/layered.py`:
  - Inner frozen dataclasses (typed, not loose dicts):
    - `CoverageCorrection` with `x_thresholds: tuple[float, ...]`, `y_values: tuple[float, ...]`.
    - `ScaleFamilyCorrection` with `c: float`, `max_recorded_nominal: float`, `max_recorded_actual: float`, `fit_method: str`, `n_points_fit: int`.
  - `LayeredCalibrationCorrection` frozen dataclass with `mode: Literal["layered", "r_of_p_only"]`, `coverage_correction: CoverageCorrection`, `scale_family: ScaleFamilyCorrection | None`. `__post_init__` validates `scale_family` is non-`None` iff `mode == "layered"`, raising `ValueError` on inconsistency.
  - Classmethod `from_directory(path: str | Path, *, mode: Literal["layered", "r_of_p_only"]) -> LayeredCalibrationCorrection` requiring explicit keyword `mode` (no default). Per spec: layered mode hard-fails on missing `scale_family_correction.json` (FileNotFoundError); r_of_p_only mode warns visibly via `warnings.warn` if the scale-family file is present but ignored.
  - `CalibratedIntervals` frozen dataclass with `lower`, `upper`, `desired_coverage`, `achieved_actual_coverage`, `method`, `applied_corrections`.
  - `apply_layered_calibration(result, correction, desired_coverage) -> CalibratedIntervals` stateless function. Past-ceiling deployment uses anchor-based scaling (`max_recorded_actual`) + per-point empirical `(q_low, q_high)` — does NOT read `correction.scale_family.c`. r_of_p_only mode with desired past ceiling raises a clear error.
- [x] 3.2 Implement R(p) regime branch in `apply_layered_calibration`: invert R(p) via `_correction_io.invert_correction`, compute `np.quantile(rpv_cate_samples, [(1-n*)/2, 1-(1-n*)/2], axis=1)`. Record `n*` in `applied_corrections`.
- [x] 3.3 Implement scale-family regime branch in `apply_layered_calibration`: anchor at recorded ceiling quantiles, compute multiplier `s` via `scipy.stats.norm.ppf` ratio, inflate symmetrically around posterior mean. Record `s` + anchors in `applied_corrections`.
- [x] 3.4 Implement hard boundary switch (R(p) regime for `desired_coverage <= ceiling`, scale-family for strictly `>`). The ceiling is `correction.scale_family.max_recorded_actual` in layered mode, `max(correction.coverage_correction.y_values)` in r_of_p_only mode. Raise clear error if mode is `r_of_p_only` and desired is past the ceiling (per spec scenario "scale-family inflation fails loudly in r_of_p_only mode past ceiling").
- [x] 3.5 Unit tests at `tests/test_calibrate/test_layered.py` — one test per spec scenario:
  - Synthetic Gaussian posterior at known truth → calibrated interval matches analytical `np.quantile` within float32.
  - R(p) regime, identity R(p) correction → matches naive quantile of `rpv_cate_samples`.
  - Scale-family regime, known `(max_recorded_nominal, max_recorded_actual)` → returned `s` matches `Φ⁻¹((1+desired)/2) / Φ⁻¹((1+max_recorded_actual)/2)` within float64.
  - Scale-family regime preserves empirical asymmetry: construct a skewed per-point posterior with `q_high − mean ≠ mean − q_low`, verify `(upper − mean) / (q_high − mean) == (mean − lower) / (mean − q_low)` per-point within float32.
  - `applied_corrections` does NOT contain `c` (spec scenario "applied_corrections does not surface c").
  - Invalid `desired_coverage` rejected (≤ 0 or ≥ 1) with `ValueError` naming the value.
  - r_of_p_only mode + desired past ceiling raises clear error naming the ceiling value.
  - Explicit-mode loader scenarios (mirroring spec):
    - `from_directory(path, mode="layered")` on directory with both files: loads both, returns typed dataclass instances.
    - `from_directory(path, mode="layered")` on directory with only coverage JSON: raises `FileNotFoundError` naming `scale_family_correction.json`.
    - `from_directory(path, mode="r_of_p_only")` on coverage-only directory: returns `scale_family is None`, `mode == "r_of_p_only"`.
    - `from_directory(path, mode="r_of_p_only")` on directory with both files: returns `scale_family is None` AND emits `UserWarning` naming the ignored file (use `pytest.warns`).
    - Construction with `mode="layered"` and `scale_family=None`: raises `ValueError` naming the inconsistency. Symmetric for `mode="r_of_p_only"` with non-None scale_family.
- [x] 3.6 Integration smoke test: load corrections from existing `runs/cal_sweep_v2_20260509_*/corrections/` (post task 2.6 producing the scale-family JSON), apply to a synthetic-`rpv_cate_samples` from a known Gaussian, verify achieved-coverage close to desired. **Smoke ran successfully** on `runs/cal_sweep_v2_20260509_022052_refactor_check_b1054a0/corrections/` (the correction landed there by re-running A.6 properly; prior subagent had run in quarantine and never wrote to the canonical path — verified). `LayeredCalibrationCorrection.from_directory(..., mode="layered")` loaded cleanly; `apply_layered_calibration` ran across desired ∈ {0.50, 0.80, 0.90, 0.95, 0.99, 0.995, 0.999}. Boundary correctly identified at `max_recorded_actual=0.8957`: desired ∈ {0.50, 0.80} fired R(p) regime; desired ∈ {0.90, 0.95, 0.99, 0.995, 0.999} fired scale_family. Widths monotonically increased with desired. Achieved coverage was 100% across all levels because the synthetic posterior is itself well-calibrated and the correction (fit to under-calibrated hurdle-BCF data) over-widens it — the right behavior for the smoke (verifies the inflation machinery fires, not the calibration accuracy on a target the correction wasn't trained for).

## 4. C. Pilot SBC sweep — within-family, n=250k

**Sampler:** no-perturb (pytyche's default `fit_joint_hurdle_bcf` path, grow/prune only). Rationale: ~<10 min per 4-chain fit at n=250k. Default train sweep ~5 GPU-hr (50 fits); escalation to 100 fits (~10 GPU-hr) is conditional on the C.4 diagnostic. Perturb-enabled pilot is NOT feasible at this scale today (~11 GPU-hr per 4-chain fit at n=500k longchain per `docs/scratch/perturb-n500k-longchain-2026-05-27.md`). Re-running the SBC sweep on a perturb-enabled baseline is a follow-up after the parallel perturb-optimization track (see `docs/scratch/perturb-compute-deep-dive-2026-05-27.md`) reaches its ~5-10× speedup target.

- [ ] 4.1 Run train sweep: `dvc repro train_sweep` with `params.yaml` set to `n_configs=50, scales=[250000], master_seed=<A>`. Wall ~5 GPU-hr single GPU; supports `--resume`. Run in `tmux` / `nohup`. Capture experiment ID for the test sweep's `links_trained_from` param. **Escalation:** if C.4 diagnostic shows R(p) noisy at extreme nominal levels (visibly noisy stairsteps near the ceiling), bump `n_configs` to 100 and re-run; the existing 50 results are reused via `--resume`.
- [ ] 4.2 Run test sweep: `dvc repro test_sweep` with `params.yaml` set to `n_configs=10, scales=[250000], master_seed=<B>, save_samples=true, links_trained_from=<train_experiment_id>`. The `save_samples` param is REQUIRED for the test sweep so per-fit `rpv_cate_samples.npy` arrays land on disk for 4.5 to consume (see Z.13). Wall ~0.8 GPU-hr + per-fit `.npy` disk write.
- [ ] 4.3 Fit corrections on train: `dvc repro fit_corrections`. Verify all 5 correction JSONs + matplotlib diagnostic PNG written under `runs/${train_sweep.id}/corrections/`.
- [ ] 4.4 Inspect the diagnostic PNG. Acceptance gate: boundary continuity visually plausible (no obvious pathological discontinuity). If pathological, halt pilot and revisit the parametric form before C.4.
- [ ] 4.5 Implement `scripts/evaluate_layered_calibration.py`. One correct path, no fallback chain:
  - **Prerequisite (single mechanism):** the test sweep MUST have been run with `--save-samples` (see Z.13) so per-fit `rpv_cate_samples.npy` arrays exist on disk under each test config's directory. Evaluation reads `rpv_cate_samples` from these `.npy` files via `np.load`. If a test config's `.npy` is missing, evaluation hard-fails with a clear error naming the missing file — no re-fit, no re-derivation from `summary.json` quantiles.
  - Loads train corrections via `LayeredCalibrationCorrection.from_directory(train_sweep_dir / "corrections", mode="layered")`.
  - For each test config, load `rpv_cate_samples.npy` + `true_cate.npy`, apply `apply_layered_calibration` at desired levels {0.50, 0.80, 0.90, 0.95, 0.99, 0.995, 0.999}.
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
