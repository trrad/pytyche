# Power Loop

## Purpose

The power loop is the operational pipeline that takes pytyche from "library primitives" to "calibrated, deployed Bayesian inference": generate synthetic DGPs → fit BCF → calibrate via SBC → apply corrections at deployment. In pytyche the power loop is realized by **sweep scripts**, not a library runner. The library provides the primitives (`pytyche.bcf.*` fits, `pytyche.generators.*` data, `pytyche.calibrate.sbc.calibrate`, `pytyche.contracts.CalibrationRecord`); the operational orchestration lives in `scripts/`.

This spec locks the operational surface: the canonical inner-fit kernel, the three sweep families (raw BCF capability / SBC calibration training / targeting policy evaluation), the cloud-orchestration entry point, and the SBC-correction artifact pipeline that bridges sweep output to deployment-time targeting.

## Requirements

### Requirement: The canonical inner BCF kernel is `scripts/run_bcf_diagnostics.py::generate_and_fit`

The function `generate_and_fit` defined in `scripts/run_bcf_diagnostics.py` SHALL be the canonical inner kernel for sweep-style GPU BCF work. It accepts DGP knobs (`scenario_class`, `n_visitors`, `effect_scale`, `baseline_rate`, `signal_complexity`, `num_trees_*`, `num_burnin`, `num_mcmc`, `num_gfr_sweeps`, `gfr_backend`) and returns a fit result + diagnostic bundle.

The kernel SHALL be reusable by sibling sweep scripts via in-directory import (`sys.path.insert(0, str(Path(__file__).resolve().parent))`).

#### Scenario: Canonical kernel callable
- **WHEN** `from run_bcf_diagnostics import generate_and_fit, render_report` is executed from `scripts/`
- **THEN** both names resolve
- **AND** `generate_and_fit` accepts the documented kwargs (n_visitors, effect_scale, baseline_rate, signal_complexity, num_trees_tau, num_trees_mu, num_burnin, num_mcmc, num_gfr_sweeps, gfr_backend, focal_severity, num_chains, scenario_class, …)
- **AND** the returned summary dict contains the BCF fit result, diagnostic bundle, and timing (`fit_time`, `gfr_seconds`)

#### Scenario: Fixed-template consumers reuse the kernel
- **WHEN** `scripts/run_bcf_sweep.py` and `scripts/calibration_sweep.py` are inspected
- **THEN** each imports `generate_and_fit` from `run_bcf_diagnostics` (sibling import)
- **AND** neither reimplements the generate→fit chain inline

(Note: `scripts/calibration_sweep_v2.py` does its own inline BCF fit because it uses the variable-DGP `SweepConfig` / `build_generator_config` machinery instead of the fixed-template `generate_and_fit` interface; with the targeting-eval scripts retired, those helpers live in `scripts/sweep_dgp.py` — the variable-DGP-class module owned by the calibration-sweep family, imported by `calibration_sweep_v2.py` and the `oracle_bias_test.py` research script — rather than imported from `run_dgp_sweep.py`. The two sweep scripts answer different DGP-variation questions and use distinct kernels.)

### Requirement: Three sweep families, each canonical for its own question

The pytyche sweep landscape SHALL contain three distinct families, each canonical for its question:

| Family | Canonical entry | Question |
|---|---|---|
| Raw BCF capability | `scripts/run_bcf_sweep.py` | "Does GPU BCF recover effects across (N, effect_scale, baseline_rate)?" |
| SBC calibration training | `scripts/calibration_sweep_v2.py` (variable-DGP, default) and `scripts/calibration_sweep.py` (fixed-template, prior-sensitivity specialist via `--sweep-hyperparams`) | "What's R(p) for the BCF posterior?" |
| Targeting policy evaluation | `pt.sequential_experiment` in sim mode — the per-run primitive; `TruthComparison` carries the policy-vs-oracle metrics (`rpv_policy`/`rpv_uniform`/`rpv_oracle`, `policy_accuracy`, `oracle_gap_rpv`) | "How does Thompson allocation perform end-to-end?" |

The targeting-policy-evaluation family's legacy script harness (`scripts/run_sequential_targeting.py`, `scripts/run_targeting_sweep.py`, `scripts/run_dgp_sweep.py` on `pytyche.target.sequential`) was retired by the `sequential-experiment-api` change — its validation role concluded (decision-quality metrics validated at K = 2 under the adaptive regime), and the public L1 loop is now the canonical surface for the question. A many-seed sweep harness over the public loop (multi-round adaptive-regime SBC) lands with the parallel calibration-track change.

Each family has stable named entry points; consolidating across families is out of scope (per design D11 each answers a different question, and the shape isn't usefully shared across families).

#### Scenario: Canonical scripts exist and are executable
- **WHEN** `python scripts/run_bcf_sweep.py --help`, `python scripts/calibration_sweep_v2.py --help`, and `python scripts/calibration_sweep.py --help` are invoked
- **THEN** each prints usage without crashing
- **AND** each documents its purpose in the docstring

#### Scenario: Targeting evaluation runs through the public loop
- **GIVEN** a sim-mode `pt.sequential_experiment` over a truth-returning generator
- **WHEN** rounds advance
- **THEN** each round's `Experiment.truth_comparison` carries the policy-vs-oracle evaluation the retired scripts used to produce (`rpv_policy`, `rpv_uniform`, `rpv_oracle`, `policy_accuracy`, `oracle_gap_rpv`, `cate_rmse`)
- **AND** no script under `scripts/` imports `pytyche.target`

### Requirement: SBC sweep produces aggregate.csv consumable by fit_sbc_correction

A successful run of `calibration_sweep[_v2].py` SHALL produce an `aggregate.csv` (in `--output-dir/`) whose schema is consumable by `scripts/fit_sbc_correction.py`. Coverage columns SHALL include the canonical levels per `fit_sbc_correction.COVERAGE_LEVELS` (`{0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995}`); a `coverage_<lvl>` column appears for each, optionally with the `metrics.` prefix on aggregated rows. P(τ>0) calibration columns are also present.

#### Scenario: aggregate.csv has the locked coverage column set
- **GIVEN** a sweep run has completed with non-zero rows
- **WHEN** `aggregate.csv` is read
- **THEN** the column set contains `coverage_5, coverage_10, coverage_20, coverage_50, coverage_80, coverage_90, coverage_95, coverage_975, coverage_99, coverage_995, coverage_999, coverage_9995` (or the `metrics.`-prefixed variants)
- **AND** `fit_sbc_correction.fit_coverage_correction(rows)` runs without raising on the file's contents

#### Scenario: aggregate.csv has the p(τ>0) calibration columns
- **WHEN** `aggregate.csv` is inspected
- **THEN** the column set contains the predicted-vs-actual P(τ>0) pairs that `fit_sbc_correction.fit_ptau_correction` consumes

### Requirement: Cloud orchestration via runpod_sweep.py launches the sweep family scripts

`scripts/runpod_sweep.py` SHALL provide cloud-pod orchestration (provision N GPU pods, run a partition of the sweep on each, collect via S3-compatible volume, aggregate). It SHALL default to launching `calibration_sweep_v2.py` (per design D12) and SHALL support `--sweep-script calibration_sweep.py` as a fallback for prior-sensitivity studies.

#### Scenario: launch defaults to v2
- **WHEN** `python scripts/runpod_sweep.py launch --tier 3090 --sweep-args "--n-configs 10 --scales 250000"` is invoked (with appropriate API keys/env vars set)
- **THEN** the pods are provisioned to run `calibration_sweep_v2.py` (variable-DGP) by default
- **AND** the launched docker_args reflect the v2 script

#### Scenario: --sweep-script flag overrides default
- **WHEN** `python scripts/runpod_sweep.py launch --tier 3090 --sweep-script calibration_sweep.py --sweep-args "--n-configs 10 --sweep-hyperparams"` is invoked
- **THEN** the pods run `calibration_sweep.py` instead

#### Scenario: collect dispatches based on stored sweep_script metadata
- **WHEN** `python scripts/runpod_sweep.py collect --run-dir runs/sweep_<ts>/` is invoked on a launched run
- **THEN** the collect step reads the stored sweep_script (from `pods.json` or env propagation) and invokes the matching script's `--aggregate-only` mode

### Requirement: SBC corrections are produced and applied via canonical artifacts

The end-to-end power loop SHALL traverse three stages with stable artifact schemas: `sweep → corrections → apply`:

1. `runpod_sweep.py launch / collect` produces `runs/cal_sweep_*/aggregate.csv`
2. `fit_sbc_correction.py runs/cal_sweep_*/aggregate.csv` produces `corrections/{coverage_correction.json, scale_family_correction.json, ptau_correction.json}`
3. Deployment-time consumption goes through the calibration artifact surface: `LayeredCalibrationCorrection.from_directory(corrections_dir, mode=...)` (`pytyche.calibrate.layered`) wrapped with regime metadata as a `pytyche.calibrate.Calibration`, applied via `posterior.apply_calibration(calibration)` (equivalently the fit entry points' `calibration=` kwarg)

The legacy in-loop consumers (`pytyche.target.sequential._load_sbc_corrections` / `_apply_ptau_correction` / `_apply_coverage_correction`) were deleted with `target/sequential.py` (`sequential-experiment-api`). The `ptau_correction.json` artifact remains produced: its consumer is the p-curve extension of the `Calibration` artifact landing with the parallel calibration-track change (the v0.2 correction scope is intervals-only, so nothing consumes the p-curve in between — a deliberate, documented gap).

The artifact at each stage MUST have a stable schema across changes that don't explicitly modify it. Schema changes require an explicit spec amendment.

#### Scenario: ptau_correction.json schema
- **WHEN** `fit_sbc_correction.py` produces `ptau_correction.json`
- **THEN** the JSON contains the isotonic step function as `{"x": [...], "y": [...], "n_observations": int}` (the serialization the calibration-track p-curve extension consumes)

#### Scenario: coverage corrections load through the calibration surface
- **WHEN** `fit_sbc_correction.py` has produced a `corrections/` directory over a real sweep
- **THEN** `LayeredCalibrationCorrection.from_directory("corrections/", mode="layered")` loads it without raising
- **AND** the loaded correction carries the coverage step function and the scale-family parameters

#### Scenario: end-to-end pipeline applies at the public surface
- **GIVEN** a complete `sweep → corrections` run
- **WHEN** the loaded `LayeredCalibrationCorrection` is wrapped in a regime-matching `Calibration` and applied to a matching posterior via `posterior.apply_calibration(calibration)`
- **THEN** every step succeeds and the calibrated posterior carries `is_calibrated == True` with interval summaries consulting the correction (per the `bcf-public-api` result-dataclass requirement)
