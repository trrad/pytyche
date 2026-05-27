## ADDED Requirements

### Requirement: Versioned manifest JSON schema

The system SHALL define a versioned JSON manifest schema as a first-class artifact. Each manifest SHALL be persisted as `manifest.json` at the root of an experiment directory. The manifest schema SHALL include the following required top-level fields:

- `manifest_schema_version` (string): semantic version of the schema (e.g., `"1"`); incremented for breaking changes.
- `experiment_id` (string): unique identifier in the form `{iso8601}_{short_sha}` (e.g., `"2026-05-27T12-34-56Z_abc123"`).
- `timestamp_utc` (string): ISO 8601 UTC timestamp of experiment start.
- `git` (object): `{"sha": str, "dirty": bool, "branch": str}` capturing repo state at experiment start.
- `env` (object): `{"python": str, "platform": str}` plus any other library versions the experiment depends on (e.g., `"jax": str`, `"pytyche": str`).
- `params` (object): hyperparameters and sweep configuration as a free-form dict (per-experiment).
- `data_hashes` (object): mapping from data-artifact name to a hash (sha256 hex string) for any input data the experiment consumes; MAY be empty for purely synthetic experiments.

The manifest SHALL also support per-capability **extension keys** of the form `pytyche.{capability}` (e.g., `pytyche.calibration`). Each extension key SHALL be a single top-level object owned by that capability. The schema reserves the `pytyche.*` namespace; no other libraries / consumers may write top-level keys matching `pytyche.*`.

#### Scenario: manifest with required fields validates
- **WHEN** a manifest containing only the seven required top-level fields is validated against the schema
- **THEN** validation passes

#### Scenario: manifest with unknown top-level pytyche.* key rejected
- **WHEN** a manifest contains `pytyche.unknown_capability` and the validator has no registration for that capability
- **THEN** validation fails with an error naming the unrecognized capability

#### Scenario: manifest with non-pytyche top-level extension key permitted but ignored
- **WHEN** a manifest contains a top-level key not matching `pytyche.*` and not in the required-fields set
- **THEN** validation permits the key (other libraries may extend the manifest separately) but does not enforce its content

### Requirement: pytyche.calibration extension key

When an experiment is a calibration SBC sweep, the manifest SHALL include a `pytyche.calibration` extension key containing at minimum:

- `master_seed` (int): the `--master-seed` CLI argument value used by `scripts/calibration_sweep_v2.py`.
- `n_configs` (int): the `--n-configs` value.
- `scales` (list[int]): the `--scales` values (e.g., `[250000]`).
- `generator_family` (string): identifier of the DGP family used (e.g., `"v2"`).
- `sweep_kind` (string): one of `"train"`, `"test"`, or `"exploratory"`.
- `links` (object, optional): cross-references to other experiment IDs (e.g., `{"trained_correction_from": "2026-05-27T12-34-56Z_abc123"}` to indicate a test sweep evaluating a specific train sweep's correction).

#### Scenario: train sweep manifest includes required calibration fields
- **WHEN** `scripts/calibration_sweep_v2.py --n-configs 100 --scales 250000 --master-seed 42` runs
- **THEN** the produced manifest's `pytyche.calibration` object contains `master_seed=42`, `n_configs=100`, `scales=[250000]`, `generator_family="v2"`, and `sweep_kind="train"`

#### Scenario: test sweep references its train sweep
- **WHEN** a test sweep is run with the intent of evaluating a previously-trained correction
- **THEN** the test sweep's `manifest.json` has `pytyche.calibration.links.trained_correction_from` set to the train sweep's `experiment_id`

### Requirement: Manifest builder library

The system SHALL expose `pytyche.experiments.manifest` as a library module with:

- `build_manifest(*, experiment_id, params, extensions, data_hashes=None) -> dict` — constructs a manifest dict with all required top-level fields populated (git, env, timestamp resolved at call time; `extensions` is a dict mapping `pytyche.<capability>` keys to their content).
- `validate_manifest(manifest: dict) -> None` — raises on invalid manifest; passes silently when valid.
- `write_manifest(manifest: dict, path: str | Path) -> None` — atomic write to JSON file (temporary file + rename).

The module SHALL be importable with no JAX / heavy ML deps so it can be used in non-fit contexts (e.g., evaluation scripts, microbenches).

#### Scenario: build_manifest populates git and env automatically
- **WHEN** `build_manifest(experiment_id="x", params={}, extensions={})` is called in a clean git repo
- **THEN** the returned manifest has `git.sha` matching the current HEAD, `git.dirty == False`, and `env.python` matching `sys.version`

#### Scenario: validate_manifest raises on missing required field
- **WHEN** `validate_manifest({"experiment_id": "x"})` is called (missing required fields)
- **THEN** the function raises a clear error naming the missing fields

#### Scenario: build_manifest accepts pytyche.* extensions
- **WHEN** `build_manifest(... , extensions={"pytyche.calibration": {"master_seed": 42, ...}})` is called
- **THEN** the returned manifest has the `pytyche.calibration` key with the provided content

### Requirement: Per-fit dvclive logging in calibration sweep

The system SHALL wrap the per-fit loop in `scripts/calibration_sweep_v2.py` with `dvclive.Live`. Each fit SHALL log:

- `coverage_<level>` metrics for each recorded nominal level (matching `COVERAGE_LEVELS`).
- `rmse`, `bias`, `wall_seconds` summary metrics.
- DGP parameters as logged params (master_seed-derived, n_visitors, generator_family identifier).

The existing per-fit `summary.json` and per-sweep `aggregate.csv` outputs SHALL be preserved unchanged for backward compatibility with the existing `fit_sbc_correction.py` reader.

#### Scenario: dvclive metrics file created per fit
- **WHEN** a calibration sweep completes 1 fit
- **THEN** a dvclive `metrics.tsv` (or equivalent per dvclive's default layout) exists under that fit's experiment directory

#### Scenario: existing summary.json schema unchanged
- **WHEN** a calibration sweep completes a fit
- **THEN** the fit's `summary.json` contains the same fields as pre-dvclive sweeps (existing `fit_sbc_correction.py` continues to consume it without modification)

### Requirement: DVC pipeline shape (dvc.yaml)

The system SHALL define a `dvc.yaml` at the repo root with at least the following three stages:

- `calibration_sweep`: runs `scripts/calibration_sweep_v2.py` with parametrized config. Depends on the script + `src/pytyche/`. Output: the sweep directory under `runs/`.
- `fit_corrections`: runs `scripts/fit_sbc_correction.py` on a sweep directory. Depends on the script + the sweep's `aggregate.csv`. Output: the sweep's `corrections/` subdirectory.
- `evaluate_layered`: runs `scripts/evaluate_layered_calibration.py` on a (train, test) sweep pair. Depends on the script + train corrections + test sweep. Output: an `evaluation/` subdirectory under the test sweep.

The pipeline SHALL be runnable via `dvc repro <stage>` for any of the three stages.

#### Scenario: dvc.yaml is valid YAML and dvc-parseable
- **WHEN** `dvc dag` is run at the repo root
- **THEN** dvc parses `dvc.yaml` without error and reports the three stages

#### Scenario: dvc repro respects the stage dependency graph
- **WHEN** `dvc repro evaluate_layered` is run with `calibration_sweep` outputs already present and unchanged
- **THEN** dvc skips `calibration_sweep`, runs `fit_corrections` if its inputs changed, then runs `evaluate_layered`

### Requirement: .dvcignore excludes non-persisted posterior arrays

The system SHALL include a `.dvcignore` at the repo root that excludes per-fit posterior arrays not persisted to disk. At minimum, the file SHALL exclude `runs/**/rpv_cate_samples*` and `runs/**/*_samples.npy` patterns so that DVC does not attempt to track these large arrays (they live in memory during fits and are not written to disk by the existing harness).

#### Scenario: .dvcignore prevents DVC from tracking sample arrays
- **WHEN** `dvc status` is run after a sweep writes per-fit `summary.json` files
- **THEN** no `rpv_cate_samples*` or `*_samples.npy` paths appear in DVC's tracked set

### Requirement: No remote storage configured in minimum-viable scope

The system SHALL NOT configure a DVC remote (S3 / GCS / GitLab artifacts) in this change. The minimum-viable scope is pure local DVC with content-addressed cache. Future changes MAY add remote storage as a separate capability.

#### Scenario: dvc remote list shows no remotes
- **WHEN** `dvc remote list` is run at the repo root after this change lands
- **THEN** the command output is empty (no remotes configured)

### Requirement: Logger discipline — ~200 LoC target

The `src/pytyche/experiments/manifest.py` module SHALL be a focused library — target ≤ 250 lines of code (excluding docstrings, blank lines, and import statements). Complexity (querying, plotting, comparison across sweeps) SHALL live in separate query/viz scripts that read the manifest + metrics files directly via pandas / json / matplotlib, NOT in the logger module itself.

#### Scenario: manifest.py LoC budget enforced at review
- **WHEN** the manifest module is reviewed
- **THEN** the reviewer verifies LoC (excluding docstrings/blanks/imports) is ≤ 250; if exceeded, complexity is moved to a separate module
