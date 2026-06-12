# gpu-ci (delta)

## ADDED Requirements

### Requirement: GPU jobs run on the gpu-tagged self-hosted runner

CI jobs that execute JAX on the GPU SHALL carry `tags: ["gpu"]`
(`docs-build`, `pages`, the GPU pytest tier) and use a CUDA-capable image,
binding them to the self-hosted runner on the dev box. The runner SHALL
be registered with global concurrency 1, making the
never-run-GPU-fits-concurrently rule a structural property of CI rather
than operator discipline.

#### Scenario: docs jobs are gpu-tagged with a CUDA image

- **WHEN** `.gitlab-ci.yml` is inspected
- **THEN** `docs-build` and `pages` carry `tags: ["gpu"]`
- **AND** neither uses the CPU test image (`$IMAGE_FULL`) as its `image`

#### Scenario: CPU jobs do not bind to the GPU runner

- **WHEN** `.gitlab-ci.yml` is inspected
- **THEN** `ruff`, `pyright`, `pytest-fast`, `pytest-standard`, and
  `docs-tests` carry no `gpu` tag (shared runners keep serving them)

#### Scenario: runner concurrency is one

- **GIVEN** the registered runner's configuration
- **WHEN** its `concurrent` setting is inspected
- **THEN** it is `1`

### Requirement: Notebook execution cache persists across CI runs

The docs jobs SHALL persist the jupyter-cache between pipeline runs
(GitLab CI `cache:` keyed per branch with a fallback to the integration
branch's cache), so a docs build re-executes only tutorials whose cells
changed. Release builds SHALL be able to force fresh execution.

#### Scenario: docs builds reuse the notebook cache

- **WHEN** `.gitlab-ci.yml` is inspected
- **THEN** `docs-build` and `pages` declare a `cache:` entry covering the
  jupyter-cache path, keyed by branch with a dev fallback key

#### Scenario: release builds can force fresh execution

- **GIVEN** `PYTYCHE_DOCS_FRESH=1` on a pages pipeline
- **WHEN** the job runs
- **THEN** the jupyter-cache is cleared before `sphinx-build`, so every
  executed tutorial re-runs (the cache keys on cell content and cannot
  see repr-surface changes in `src/` — fresh execution is the release
  backstop)

### Requirement: GPU pytest tier runs in CI

The GPU-marked contract subset SHALL run on the GPU runner per merge
request (`tests/test_bcf/test_contract.py -m gpu`); the full GPU tier
SHALL run on a nightly schedule. Both run sequentially on the
concurrency-1 runner.

#### Scenario: GPU contract subset runs per MR

- **WHEN** `.gitlab-ci.yml` is inspected
- **THEN** a `gpu`-tagged job runs the GPU contract subset under MR
  pipeline rules

#### Scenario: full GPU tier runs nightly

- **WHEN** `.gitlab-ci.yml` is inspected
- **THEN** a `gpu`-tagged job runs the full GPU tier under a scheduled
  pipeline rule
