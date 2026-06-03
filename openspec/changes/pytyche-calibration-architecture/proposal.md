## Why

Pytyche's BCF posterior is systematically too narrow at production n: cov90 caps at ~0.75 at n=250k (longchain Friedman) and shows ~0 lift from any non-local MH move at n=500k, regardless of which mechanism (Donsker-class failure, tree-structure mixing failure, or both) dominates per `docs/concepts/bcf-calibration-at-scale.md:13-32`. The empirical observation is structural — the posterior at any quantile of itself can't reach nominal coverage at large n. Calibration is the response: a layered correction (non-parametric isotonic R(p) at recorded levels + parametric width inflation past the R(p) ceiling) recovers calibrated intervals without trying to "fix" the posterior. Sequential targeting already consumes R(p) inversions for nominal-level selection at fit time (`src/pytyche/target/sequential.py:540-557`), but there is no post-fit calibration primitive that applies the corrections to a `JointGPUBCFResult` for general consumers, no scale-family inflation for past-ceiling cases, and no manifest / experiment-tracking layer to version the sweeps that produce the corrections.

## What Changes

- **NEW capability `bcf-calibration-architecture`**: a two-layer post-fit calibration primitive (`LayeredCalibration`) integrating R(p) recalibration with parametric Gaussian-scale width inflation. Operates as a stateless function `apply_layered_calibration(result, correction, desired_coverage) → CalibratedIntervals`, reading `JointGPUBCFResult.rpv_cate_samples` directly. R(p) inversion below the empirically-observed ceiling; Gaussian z-score-ratio width multiplier past it. Hard switch at the boundary with a mandatory matplotlib diagnostic plot showing R(p) curve + parametric extrapolation + boundary marker as the primary acceptance artifact.
- **NEW capability `experiment-tracking`**: a manifest-driven artifact tracking layer using dvclive + DVC. Cross-cutting (not calibration-specific): defines a versioned JSON manifest schema (`manifest_schema_version`, `experiment_id`, `timestamp_utc`, `git`, `env`, `params`, `data_provenance`) with a single reserved top-level `pytyche` key containing nested per-capability extension content (e.g., the nested `calibration` object under `pytyche`; future capabilities will be siblings under the same `pytyche` key). Per-fit metrics logged via `dvclive.Live`; per-sweep manifest written by the sweep harness; `dvc.yaml` describes the calibration sweep pipeline (sweep → fit_corrections → evaluate); `.dvcignore` excludes per-fit posterior arrays not persisted. Logger LoC discipline lives in design.md (D9), not in the standing spec.
- **NEW** module `src/pytyche/calibrate/_correction_io.py` holding the existing `predict_from_dict` / `invert_correction` helpers (refactored from `scripts/fit_sbc_correction.py:199-232`) so the library can import them without depending on `scripts/`.
- **NEW** module `src/pytyche/calibrate/layered.py` with `LayeredCalibrationCorrection` and `CalibratedIntervals` dataclasses + `apply_layered_calibration` stateless function.
- **NEW** module `src/pytyche/experiments/manifest.py` with the manifest builder + schema validator.
- **NEW** scripts: `scripts/evaluate_layered_calibration.py` (pilot evaluation harness producing diagnostic plots + decision-rule summary).
- **MODIFIED** `scripts/fit_sbc_correction.py`: adds `fit_scale_family_correction(rows) → dict` (extracts the SBC-measured anchor `(max_recorded_nominal, max_recorded_actual)` plus a 1-parameter Gaussian-scale `c` fit by LSQ across all recorded levels — `c` is persisted for the diagnostic-plot overlay only and is NOT read at deployment; see design D2). Adds a matplotlib diagnostic plot helper alongside the existing `plot_correction` plotext function. Writes a 5th correction JSON (`scale_family_correction.json`) unconditionally for newly-produced sweeps.
- **MODIFIED** `scripts/calibration_sweep_v2.py`: wraps the per-fit loop with `dvclive.Live`. Per-sweep manifest written at start. Backward-compat: existing `summary.json` + `aggregate.csv` outputs preserved.
- **MODIFIED** `pyproject.toml`: adds `dvc`, `dvclive` dependencies.
- **NEW** files at repo root: `dvc.yaml`, `.dvc/`, `.dvcignore`.

**First wave (this change ships):** within-family pilot at n=250k. 50 train DGPs + 10 held-out test DGPs from the existing v2 variable-DGP family (`run_dgp_sweep.sample_config()`), with escalation to 100 train DGPs if the C.4 diagnostic shows R(p) is visibly noisy at extreme nominal levels. Pre-registered decision rule: median achieved-actual within ±0.02 of desired for desired ∈ [0.50, 0.95], within ±0.04 for desired ∈ [0.99, 0.999]. Diagnostic plot is the primary acceptance artifact.

**Sampler choice for pilot: no-perturb (grow/prune only).** Pilot uses pytyche's default `fit_joint_hurdle_bcf` path (~<10 min per 4-chain fit at n=250k, ~5 GPU-hr for 50-fit train sweep, escalating to ~10 GPU-hr if 100 needed). Perturb-enabled fits are not pilot-tractable at production n today (~11 GPU-hr per 4-chain fit at n=500k longchain); perturb optimization is a parallel track outside this change. Architecture is sampler-agnostic; corrections fit on either baseline interoperate. See `tasks.md` C-section preamble for the full rationale.

**Deferred (out of scope for first wave):** cross-family pilot; sequential-targeting bridge to the new primitive; remote DVC storage. See design.md "Non-Goals" for the full deferral list.

## Capabilities

### New Capabilities

- `bcf-calibration-architecture`: post-fit two-layer correction (non-parametric R(p) + parametric Gaussian-scale inflation), the deployment primitive that applies it to a `JointGPUBCFResult`, the JSON contract for the correction artifacts, and the SBC sweep contract that produces them. Includes the boundary-handling rule (hard switch at R(p) ceiling) and the diagnostic-plot requirement.
- `experiment-tracking`: dvclive + DVC pipeline for versioned sweep artifacts. Defines the manifest JSON schema with reserved per-capability extension keys, the per-fit dvclive logging contract, the `dvc.yaml` pipeline stages, and the `.dvcignore` rules for posterior arrays not persisted to disk.

### Modified Capabilities

None. The pilot keeps the existing `bcf-public-api` surface unchanged (`JointGPUBCFResult` is read but not mutated; `LayeredCalibration` lives alongside it as a stateless function). Bridging to `bcf-public-api` (e.g., a `JointGPUBCFResult.with_calibration` method) is deferred to a future change once the primitive is validated.

## Impact

**New dependencies:**
- `dvc` (>= 3.x; check current pinning compatibility).
- `dvclive` (>= 3.x).
- `matplotlib` becomes a hard dependency of `scripts/fit_sbc_correction.py` (currently only `plotext` is required). If matplotlib is already pulled in transitively, no addition needed.
- `scipy.stats` for the Gaussian z-score utilities (already a transitive dep via sklearn).

**Affected code:**
- `src/pytyche/calibrate/` — new submodule + new files. No existing code changes.
- `src/pytyche/experiments/` — new submodule.
- `scripts/fit_sbc_correction.py` — additive changes only (new fitter, new serialization, new matplotlib helper).
- `scripts/calibration_sweep_v2.py` — additive wrapping with dvclive; existing outputs preserved.
- `pyproject.toml` — dep additions.
- Repo root — `dvc.yaml`, `.dvc/`, `.dvcignore` added.

**Existing tests:** no regression in `tests/`. New tests added under `tests/test_calibrate/` and `tests/test_experiments/`.

**Existing artifact compatibility:** the existing `runs/cal_sweep_v2_20260509_*/corrections/*.json` files remain readable. Legacy 4-correction sweeps (no `scale_family_correction.json`) are consumed via the explicit `mode="r_of_p_only"` loader contract (see design D8) — the consumer declares at the call site that past-ceiling intervals are not available rather than getting silent fallback to R(p)-only. Newly-produced sweeps always write the 5th file and are consumed via `mode="layered"`. Older sweeps without dvclive logs continue to work — dvclive integration is sweep-side, not correction-consumer-side.

**Sequential targeting (`src/pytyche/target/sequential.py:540-557`):** unchanged in this wave. Its existing R(p) consumer keeps working with the unchanged R(p) JSON contract. Bridging it to the new `LayeredCalibration` primitive is deferred.

**Pilot wall budget:** ~5 GPU-hr single GPU (50-fit train sweep at n=250k) + ~1 GPU-hr (10-fit test sweep), escalating to ~10 GPU-hr if train sweep needs to expand to 100. Cheaper with `--num-workers` if multiple GPUs available.
