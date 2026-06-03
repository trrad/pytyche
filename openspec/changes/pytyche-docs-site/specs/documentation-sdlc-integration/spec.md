## ADDED Requirements

### Requirement: Per-Doc Frontmatter Schema

Every file under `docs/` SHALL carry a YAML frontmatter block conforming to `docs/_schemas/frontmatter.schema.json`, except auto-generated reference output, the meta health dashboard, and explicitly excluded paths.

#### Scenario: Required fields are present

- **WHEN** `pytest tests/test_docs/test_frontmatter_schema.py` runs
- **THEN** the test asserts every in-scope doc has frontmatter with
  `title` (string), `review-state` (one of `drafting`, `reviewed`,
  `polished`), `last-human-review` (ISO date), `depends-on` (list of
  string paths), and `owner` (string)

#### Scenario: Invalid review-state value fails

- **WHEN** a doc declares `review-state: in-progress` (a value not in
  the allowed enum)
- **THEN** the schema validator fails the test AND the failure message
  names the offending file and field

#### Scenario: depends-on entries resolve to existing files

- **WHEN** a doc declares a `depends-on` entry that does not correspond
  to an existing file in the repository
- **THEN** the validator fails the test AND the failure message names
  the offending file and the unresolved path

#### Scenario: Excluded paths are skipped

- **WHEN** the validator encounters files matching
  `docs/reference/_autosummary/`, `docs/meta/health.md`, or
  `docs/_build/`
- **THEN** the validator skips those files

### Requirement: Drift Detector

The repository SHALL provide a drift detector that compares each doc's `last-human-review` against the git log of its `depends-on` source files and reports drifted docs.

#### Scenario: Drift detector identifies stale docs

- **WHEN** doc D declares `last-human-review: 2026-01-01` and
  `depends-on: [src/pytyche/bcf/continuous.py]`, AND
  `src/pytyche/bcf/continuous.py` has at least one commit dated after
  2026-01-01
- **THEN** the drift detector reports D as drifted AND lists the
  triggering commits with their SHAs and dates

#### Scenario: Fresh docs are not flagged

- **WHEN** doc D declares `last-human-review` later than any commit on
  any of its `depends-on` paths
- **THEN** the drift detector does not flag D

#### Scenario: Polished tier drift fails CI

- **WHEN** the drift detector identifies a doc with `review-state:
  polished` as drifted, AND `tests/test_docs/test_doc_drift.py` runs
- **THEN** the test fails AND the failure message names the polished
  doc and the triggering source commits

#### Scenario: Drafting and reviewed tier drift warns but does not fail

- **WHEN** the drift detector identifies a doc with `review-state:
  drafting` or `review-state: reviewed` as drifted
- **THEN** the test emits a warning naming the doc AND the test does
  not fail on that doc

#### Scenario: Drift report is structured

- **WHEN** the drift detector runs as a library call from CI
- **THEN** it returns a list of records each containing at minimum the
  doc path, the doc's `review-state`, the doc's `last-human-review`,
  the list of triggering source paths, and the list of triggering
  commit SHAs

### Requirement: Polish-Score Reporter

The repository SHALL provide a polish-score reporter that aggregates `review-state` counts across the doc corpus and emits a structured summary.

#### Scenario: Reporter emits counts per state

- **WHEN** the reporter is invoked against `docs/`
- **THEN** the returned summary contains integer counts for
  `polished`, `reviewed`, `drafting`, and a total

#### Scenario: Reporter identifies unowned docs

- **WHEN** the reporter runs
- **THEN** the summary additionally contains a count of docs whose
  `owner` field is `unowned`

#### Scenario: Reporter output is consumed by the health dashboard

- **WHEN** the `pages` job runs its `docs-health` step
- **THEN** the step writes the reporter's summary as JSON to
  `docs/meta/_health_data.json` AND the same job's Sphinx build
  consumes that file AND the rendered page displays the counts

### Requirement: Doc Health Dashboard

The doc site SHALL include a `docs/meta/health.md` page rendered into the public site, showing the polish-score summary and the current drift state.

#### Scenario: Health page renders in the site

- **WHEN** the doc site is built
- **THEN** `docs/meta/health.md` renders to HTML AND is reachable from
  the site's left nav (under a `Meta` or similar top-level entry)

#### Scenario: Health page reflects current state

- **WHEN** the `pages` job runs its `docs-health` step AND writes the
  JSON output AND the same job's Sphinx build consumes it
- **THEN** the page displays the polish-score counts AND lists the
  drifted polished-tier docs (if any) AND lists the drifted
  reviewed-tier docs (if any)

### Requirement: opsx:new Documentation Impact Section

The `opsx:new` skill SHALL include a `## Documentation Impact` section in its proposal template. The validator SHALL refuse proposals that lack a populated section ONLY when `## What Changes` mentions `src/` paths matching the documented public surface (the modules curated in `Reference > Public API`). Changes that touch only internal helpers, research, vendor, tools, or test infra do not require the section at proposal time — verify-phase drift detection (see `opsx:verify Drift and Frontmatter Checks`) is the empirical backstop.

#### Scenario: Proposal template includes the section

- **WHEN** a developer runs `/opsx:new <name>` AND the skill scaffolds a
  proposal
- **THEN** the resulting `proposal.md` contains a `## Documentation
  Impact` section header AND template guidance below it explaining the
  required bullet format AND the conditions under which the validator
  fires

#### Scenario: Change touching the documented public surface requires the section

- **WHEN** a proposal's `## What Changes` mentions a path under one of
  the curated Public API modules (`pytyche.bcf.continuous`,
  `pytyche.bcf.binary`, `pytyche.bcf.hurdle.compose`,
  `pytyche.calibrate.*`, `pytyche.target.sequential`,
  `pytyche.generators.*`, `pytyche.contracts`,
  `pytyche.diagnostics.run_monitor`) AND the `## Documentation Impact`
  section is empty or contains only placeholder text
- **THEN** the validator refuses to advance AND names the public-surface
  paths that triggered the requirement

#### Scenario: Change touching only internal / research / vendor / tools / tests does not require the section

- **WHEN** a proposal's `## What Changes` mentions `src/` paths but none
  of them match the documented public surface (e.g., only internal
  helpers in `src/pytyche/bcf/hurdle/orchestration.py`, or only
  `pytyche.research.*`, or only `pytyche.bcf.cpu_gfr`, or only `vendor/`,
  `tools/`, `tests/`)
- **THEN** the validator does not require a populated `## Documentation
  Impact` section AND the proposal advances to the next artifact

#### Scenario: Documentation-only changes are exempt

- **WHEN** a proposal's `## What Changes` section touches only files
  under `docs/` and not under `src/`
- **THEN** the validator does not require a populated `## Documentation
  Impact` section AND the section may be omitted or marked
  "Documentation-only change"

#### Scenario: Action types are constrained

- **WHEN** the validator parses bullets in the `## Documentation Impact`
  section
- **THEN** the action component of each bullet is one of `create`,
  `update`, `archive`, or `unchanged-confirmed` AND
  `unchanged-confirmed` is followed by a one-line rationale

### Requirement: opsx:apply Doc-Update Task Dispatch

The `opsx:apply` skill SHALL read the proposal's `## Documentation Impact` section and dispatch doc-update tasks alongside code tasks in the same batch.

#### Scenario: Doc-update tasks are constructed from the section

- **WHEN** `opsx:apply` parses a proposal containing
  `## Documentation Impact` with three `update` bullets
- **THEN** the skill constructs three doc-update tasks AND each task's
  prompt references the affected doc path AND instructs the
  implementer to update body content plus frontmatter
  (`last-human-review` set to today's date)

#### Scenario: Doc-update tasks run alongside code tasks

- **WHEN** `opsx:apply` dispatches both code tasks and doc-update tasks
- **THEN** the doc-update tasks run in the same batch as the code tasks
  they relate to AND do not block the code tasks from completing AND
  use worktree isolation if and only if multiple tasks write to the
  same doc

#### Scenario: Doc-update task failure does not block code apply

- **WHEN** a doc-update task fails (e.g., the doc path doesn't exist
  because of a typo in the Documentation Impact section)
- **THEN** the skill records the failure AND continues with remaining
  tasks AND surfaces the failure in the apply summary AND the failure
  becomes a verify-phase blocker (per the next requirement)

### Requirement: opsx:verify Drift and Frontmatter Checks

The `opsx:verify` skill SHALL include doc frontmatter validation and no-new-drift confirmation in its verify checklist.

#### Scenario: Frontmatter validity is checked

- **WHEN** `opsx:verify` runs against a change AND any doc under
  `docs/` was modified by the change
- **THEN** the skill invokes `test_frontmatter_schema.py` against the
  modified docs AND the verify result is failed if any modified doc
  has invalid frontmatter

#### Scenario: New drift is checked on every src/ change

- **WHEN** `opsx:verify` runs AND any source file under `src/` was
  modified by the change (regardless of whether the proposal-time
  Documentation Impact validator fired)
- **THEN** the skill invokes the drift detector AND computes
  drifted-polished-doc counts before and after the change AND the
  verify result is failed if the count of drifted polished docs
  increased

#### Scenario: No-op changes pass

- **WHEN** `opsx:verify` runs against a change that touches neither
  `docs/` nor `src/`
- **THEN** the doc checks are skipped AND the verify result is
  unaffected by them

### Requirement: CI Doc-Health Step in Pages Pipeline

The CI pipeline SHALL include a `docs-health` step inside the existing `pages` job that runs the drift detector and polish-score reporter and writes the JSON consumed by the health dashboard. No separate scheduled cadence; no bot commits to `main`. The dashboard refreshes whenever Pages refreshes.

#### Scenario: Health step runs as part of the pages pipeline

- **WHEN** the `pages` job runs on a push to `main`
- **THEN** an in-job step invokes the drift detector and polish-score
  reporter AND writes their combined output to
  `docs/meta/_health_data.json` AND the same job's Sphinx build
  consumes the file and renders the dashboard

#### Scenario: Health page reflects the latest pages build

- **WHEN** the `pages` job completes successfully
- **THEN** the rendered `docs/meta/health.md` on the published site
  reflects the counts and drift list as of that build

### Requirement: CLAUDE.md SDLC Contract Documentation

`CLAUDE.md` SHALL document the doc-as-SDLC-citizen contract, the frontmatter schema reference, the drift / polish / coverage CI surfaces, and the opsx skill integration.

#### Scenario: CLAUDE.md references the schema

- **WHEN** `CLAUDE.md` is read after this change is applied
- **THEN** the file contains a Documentation section (or extension of
  the existing one) referencing `docs/_schemas/frontmatter.schema.json`
  as the frontmatter contract AND naming the three review states AND
  describing the drift detector's behavior

#### Scenario: CLAUDE.md describes the opsx integration

- **WHEN** `CLAUDE.md` is read
- **THEN** the file describes that `opsx:new` requires a
  `## Documentation Impact` section, that `opsx:apply` dispatches
  doc-update tasks from that section, and that `opsx:verify` runs
  frontmatter and drift checks
