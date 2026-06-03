# Power Loop

This delta is the migrated form of stoa-stack's `v2-power-loop` standing spec, reframed for pytyche's post-extraction shape. The original spec assumed a library-level `runner.py` orchestrating generate → fit → calibrate cycles. Per design D4, runner.py is dropped because:

- It was orphaned during the PyMC strip (the only consumer was `analyze_v2`, which is PyMC-bound)
- Survey shows no consumers in pytyche scripts/, tests/, or src/
- Its parallel orchestration solved PyMC-specific compiledir lock contention that doesn't apply to JAX/GPU
- Each sweep script has its own `run_one()` shape because each records different metrics (no shared abstraction screaming to be extracted)

In pytyche the **power loop is realized by sweep scripts**, not a library runner. The library's role is to provide the primitives (`pytyche.bcf.*` fits, `pytyche.generate.*` data, `pytyche.calibrate.sbc.calibrate`, `pytyche.contracts.CalibrationRecord`); the operational orchestration lives in `scripts/`.

## ADDED Requirements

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

(Note: `scripts/calibration_sweep_v2.py` does its own inline BCF fit because it consumes `SweepConfig`/`build_generator_config` from `run_dgp_sweep.py` instead of the fixed-template `generate_and_fit` interface. The two sweep scripts answer different DGP-variation questions and use distinct kernels.)

### Requirement: Three sweep families, each canonical for its own question

The pytyche sweep landscape SHALL contain three distinct families, each canonical for its question:

| Family | Canonical script | Question |
|---|---|---|
| Raw BCF capability | `scripts/run_bcf_sweep.py` | "Does GPU BCF recover effects across (N, effect_scale, baseline_rate)?" |
| SBC calibration training | `scripts/calibration_sweep_v2.py` (variable-DGP, default) and `scripts/calibration_sweep.py` (fixed-template, prior-sensitivity specialist via `--sweep-hyperparams`) | "What's R(p) for the BCF posterior?" |
| Targeting policy evaluation | `scripts/run_dgp_sweep.py` (variable-DGP) and `scripts/run_targeting_sweep.py` (fixed-template) | "How does Thompson allocation perform end-to-end?" |

Each family has stable named entry points; consolidating across families is out of scope (per design D11 each answers a different question, and the shape isn't usefully shared across families).

#### Scenario: Canonical scripts exist and are executable
- **WHEN** `python scripts/run_bcf_sweep.py --help`, `python scripts/calibration_sweep_v2.py --help`, `python scripts/calibration_sweep.py --help`, `python scripts/run_dgp_sweep.py --help`, and `python scripts/run_targeting_sweep.py --help` are invoked
- **THEN** each prints usage without crashing
- **AND** each documents its purpose in the docstring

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
2. `fit_sbc_correction.py runs/cal_sweep_*/aggregate.csv` produces `corrections/{ptau_correction.json, coverage_correction.json}`
3. `TargetingSimConfig(sbc_correction_path=...)` consumes the corrections at deployment time via `pytyche.target.sequential._load_sbc_corrections / _apply_ptau_correction / _apply_coverage_correction`

The artifact at each stage MUST have a stable schema across changes that don't explicitly modify it. Schema changes require an explicit spec amendment.

#### Scenario: ptau_correction.json schema
- **WHEN** `fit_sbc_correction.py` produces `ptau_correction.json`
- **THEN** the JSON contains the isotonic step function as `{"x": [...], "y": [...], "n_observations": int}` (or equivalent serialization that `_apply_ptau_correction` consumes)
- **AND** the file is consumable by `pytyche.target.sequential._load_sbc_corrections` without raising

#### Scenario: coverage_correction.json schema
- **WHEN** `fit_sbc_correction.py` produces `coverage_correction.json`
- **THEN** the JSON contains a step function mapping nominal coverage levels to actual empirical coverage
- **AND** the file is consumable by `pytyche.target.sequential._apply_coverage_correction`

#### Scenario: end-to-end pipeline survives the path migration
- **GIVEN** a complete pipeline run (sweep → corrections → targeting eval) at the post-migration paths
- **WHEN** every step is invoked with the canonical pytyche.* paths
- **THEN** every step succeeds at its expected exit code
- **AND** the final targeting evaluation's calibration metrics are within the same range as a pre-migration baseline run on the same seeds (no behavioral drift introduced by the rename)
