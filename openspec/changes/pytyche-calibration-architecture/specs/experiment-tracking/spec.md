## ADDED Requirements

### Requirement: Versioned manifest JSON schema

The system SHALL define a versioned JSON manifest schema as a first-class artifact. Each manifest SHALL be persisted as `manifest.json` at the root of an experiment directory. The manifest schema SHALL include the following required top-level fields:

- `manifest_schema_version` (integer): monotonic schema version (`1`, `2`, ...); incremented for breaking changes. Pinned as integer (not pseudo-semver) so equality comparison is unambiguous.
- `experiment_id` (string): unique identifier in the form `{iso8601}_{short_sha}` (e.g., `"2026-05-27T12-34-56Z_abc123"`).
- `timestamp_utc` (string): ISO 8601 UTC timestamp of experiment start.
- `git` (object): `{"sha": str, "dirty": bool, "branch": str}` capturing repo state at experiment start.
- `env` (object): `{"python": str, "platform": str}` plus any other library versions the experiment depends on (e.g., `"jax": str`, `"pytyche": str`).
- `params` (object): hyperparameters and sweep configuration as a free-form dict (per-experiment).
- `data_provenance` (object): a discriminated union with `kind` selector. For synthetic experiments: `{"kind": "synthetic", "seed": int}` (the seed reproduces the data; no file hashes meaningful). For file-backed experiments: `{"kind": "external", "hashes": {<name>: <sha256_hex>}}`. Validators SHALL reject manifests where `kind` is missing or where `kind == "external"` and `hashes` is empty.

The manifest SHALL support per-capability extension content under a **single reserved top-level key** `pytyche` (nested namespace, not dotted keys). Per-capability content lives at `pytyche.<capability>` as a nested object — e.g., `{"pytyche": {"calibration": {...}, "targeting": {...}}}`. The schema reserves the `pytyche` top-level key for this purpose. Foreign top-level keys (anything not in the required-fields set and not equal to `pytyche`) SHALL be rejected by the validator — no silent-permit fallback. If a non-pytyche library needs to extend the manifest, it MUST do so under its own reserved namespace declared in a future revision of this spec, not via free-form top-level keys.

#### Scenario: manifest with required fields validates
- **WHEN** a manifest containing only the seven required top-level fields is validated against the schema
- **THEN** validation passes

#### Scenario: manifest with foreign top-level key rejected
- **WHEN** a manifest contains a top-level key not in the required-fields set and not equal to `pytyche`
- **THEN** validation fails with an error naming the unexpected top-level key (no silent-permit)

#### Scenario: data_provenance discriminator enforced
- **WHEN** a manifest contains `data_provenance` without a `kind` field, or with `kind == "external"` and an empty `hashes` object
- **THEN** validation fails with an error naming the malformed `data_provenance`

(A "manifest with unknown pytyche.<capability> key rejected" scenario is intentionally deferred. With only `pytyche.calibration` registered in this change, the capability-registration check has no second consumer to validate against and adds spec surface without operational value. Revisit when a second capability (e.g., `pytyche.targeting`) lands.)

### Requirement: pytyche.calibration extension content

When an experiment is a calibration SBC sweep, the manifest SHALL populate the `pytyche.calibration` nested object (under the reserved `pytyche` top-level key) with at minimum:

- `master_seed` (int): the `--master-seed` CLI argument value used by `scripts/calibration_sweep_v2.py`.
- `n_configs` (int): the `--n-configs` value.
- `scales` (list[int]): the `--scales` values (e.g., `[250000]`).
- `generator_family` (string): identifier of the DGP family used (e.g., `"v2"`).
- `sweep_kind` (string): one of `"train"`, `"test"`, or `"exploratory"`.
- `save_samples` (bool): whether per-fit `rpv_cate_samples` arrays were persisted (`--save-samples` CLI flag wired through to `GPUBCFConfig.trace_path`).
- `links` (object, optional): cross-references to other experiment IDs (e.g., `{"trained_correction_from": "2026-05-27T12-34-56Z_abc123"}` to indicate a test sweep evaluating a specific train sweep's correction).

#### Scenario: train sweep manifest includes required calibration fields
- **WHEN** `scripts/calibration_sweep_v2.py --n-configs 100 --scales 250000 --master-seed 42 --sweep-kind train` runs
- **THEN** the produced `manifest.json` has `pytyche.calibration.master_seed == 42`, `n_configs == 100`, `scales == [250000]`, `generator_family == "v2"`, `sweep_kind == "train"`, and `save_samples == false`

#### Scenario: test sweep references its train sweep
- **WHEN** a test sweep is run with the intent of evaluating a previously-trained correction
- **THEN** the test sweep's `manifest.json` has `pytyche.calibration.links.trained_correction_from` set to the train sweep's `experiment_id`

#### Scenario: test sweep with sample persistence sets save_samples flag
- **WHEN** a test sweep is run with `--save-samples` (mirroring `GPUBCFConfig.trace_path` to persist per-fit `rpv_cate_samples`)
- **THEN** the manifest's `pytyche.calibration.save_samples == true` and the sweep directory contains per-fit `rpv_cate_samples.npy` files

### Requirement: Manifest builder library

The system SHALL expose `pytyche.experiments.manifest` as a library module with:

- `build_manifest(*, experiment_id, params, pytyche_extensions, data_provenance) -> dict` — constructs a manifest dict with all required top-level fields populated. `git`, `env`, and `timestamp_utc` are resolved at call time. `pytyche_extensions` is a dict mapping capability names (e.g., `"calibration"`) to their nested content; the builder places these under the reserved `pytyche` top-level key. `data_provenance` must be a `{"kind": ...}` discriminated-union dict.
- `validate_manifest(manifest: dict) -> None` — raises on invalid manifest; passes silently when valid.
- `write_manifest(manifest: dict, path: str | Path) -> None` — atomic write to JSON file (temporary file + rename).

The module SHALL be importable with no JAX / heavy ML deps so it can be used in non-fit contexts (e.g., evaluation scripts, microbenches).

#### Scenario: build_manifest populates git and env automatically
- **WHEN** `build_manifest(experiment_id="x", params={}, pytyche_extensions={}, data_provenance={"kind": "synthetic", "seed": 0})` is called in a clean git repo
- **THEN** the returned manifest has `git.sha` matching the current HEAD, `git.dirty == False`, and `env.python` matching `sys.version`

#### Scenario: validate_manifest raises on missing required field
- **WHEN** `validate_manifest({"experiment_id": "x"})` is called (missing required fields)
- **THEN** the function raises a clear error naming the missing fields

#### Scenario: build_manifest nests pytyche extensions under reserved key
- **WHEN** `build_manifest(..., pytyche_extensions={"calibration": {"master_seed": 42, ...}}, ...)` is called
- **THEN** the returned manifest has `manifest["pytyche"]["calibration"]["master_seed"] == 42` (nested namespace, no dotted top-level keys)

### Requirement: Per-fit dvclive logging in calibration sweep

The system SHALL wrap the per-fit loop in `scripts/calibration_sweep_v2.py` with `dvclive.Live`. Each fit SHALL log the following enumerated fields (no "and similar" — the set is exact and grows by spec amendment):

- **Metrics** (one scalar per fit, logged via `live.log_metric`):
  - `coverage_<level>` for each level in `scripts/fit_sbc_correction.py:COVERAGE_LEVELS` (one metric per recorded nominal coverage level).
  - `rmse` — root-mean-square error of posterior mean vs true CATE on the test grid.
  - `bias` — mean signed error of posterior mean vs true CATE.
  - `wall_seconds` — total fit wall time.
- **Params** (logged once per fit via `live.log_param`):
  - `config_seed` — the per-fit seed derived from `--master-seed` (the specific integer passed into the DGP sampler and fitter, NOT the master_seed itself).
  - `n_visitors` — the test grid size for this fit.
  - `generator_family` — the DGP family identifier (e.g., `"v2"`).

The existing per-fit `summary.json` and per-sweep `aggregate.csv` outputs SHALL be preserved unchanged for backward compatibility with the existing `fit_sbc_correction.py` reader.

#### Scenario: dvclive metrics file created per fit
- **WHEN** a calibration sweep completes 1 fit
- **THEN** a dvclive `metrics.tsv` (or equivalent per dvclive's default layout) exists under that fit's experiment directory

#### Scenario: existing summary.json schema unchanged
- **WHEN** a calibration sweep completes a fit
- **THEN** the fit's `summary.json` contains the same fields as pre-dvclive sweeps (existing `fit_sbc_correction.py` continues to consume it without modification)

### Requirement: DVC pipeline shape (dvc.yaml)

The system SHALL define a `dvc.yaml` at the repo root with the following four stages. Because sweep directories carry timestamp-based names that DVC cannot enumerate statically, each stage SHALL declare its output as a **parameterized directory under `runs/`** resolved via a `params.yaml`-driven sweep ID, with the sweep harness writing a stable `runs/<sweep-id>/` whose name is whatever `params.yaml` declares (no extra timestamping at the directory level — the timestamp goes inside `manifest.json`).

- `train_sweep`: runs `scripts/calibration_sweep_v2.py` with train params from `params.yaml` (sweep ID, master_seed, n_configs, scales) plus `--sweep-kind train`. Depends on the script + `src/pytyche/`. Output: `runs/${train_sweep.id}/`.
- `test_sweep`: runs `scripts/calibration_sweep_v2.py` with test params plus `--sweep-kind test --save-samples --links-trained-from ${train_sweep.id}`. Depends on the script + `src/pytyche/`. Output: `runs/${test_sweep.id}/`.
- `fit_corrections`: runs `scripts/fit_sbc_correction.py` on the train sweep directory. Depends on the script + `runs/${train_sweep.id}/aggregate.csv`. Output: `runs/${train_sweep.id}/corrections/`.
- `evaluate_layered`: runs `scripts/evaluate_layered_calibration.py` on the (train, test) sweep pair. Depends on the script + `runs/${train_sweep.id}/corrections/` + `runs/${test_sweep.id}/`. Output: `runs/${test_sweep.id}/evaluation/`.

The pipeline SHALL be runnable via `dvc repro <stage>` for any of the four stages.

#### Scenario: dvc.yaml is valid YAML and dvc-parseable
- **WHEN** `dvc dag` is run at the repo root
- **THEN** dvc parses `dvc.yaml` without error and reports the four stages

#### Scenario: dvc repro respects the stage dependency graph
- **WHEN** `dvc repro evaluate_layered` is run with `train_sweep` and `test_sweep` outputs already present and unchanged
- **THEN** dvc skips `train_sweep` and `test_sweep`, runs `fit_corrections` if its inputs changed, then runs `evaluate_layered`

#### Scenario: sweep ID comes from params.yaml, not from harness-generated timestamps
- **WHEN** `dvc repro train_sweep` is invoked with `params.yaml` declaring `train_sweep.id = "pilot_train_20260527"`
- **THEN** the sweep harness writes outputs under `runs/pilot_train_20260527/` (matching DVC's declared output path) — no timestamp suffix appended by the harness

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

