# branch-publishing (delta)

## ADDED Requirements

### Requirement: Docs build is channel-aware

The Sphinx build SHALL distinguish a `dev` channel (everything builds,
including internal pages and drafts) from a `published` channel (curated
subset), selected by the `PYTYCHE_DOCS_CHANNEL` environment variable. The
unpublished set SHALL be defined by a single `INTERNAL_DOCS` list of full
file paths (no globs) in `docs/conf.py`. Channel exclusion is sphinx-level
only — it never suppresses execution of a page that builds (what builds,
executes).

#### Scenario: published channel excludes exactly the INTERNAL_DOCS set

- **GIVEN** `PYTYCHE_DOCS_CHANNEL=published`
- **WHEN** `conf.py` is evaluated
- **THEN** `exclude_patterns` contains every `INTERNAL_DOCS` entry
- **AND** contains no other doc-page entries beyond the static build/dir
  exclusions (`_build`, `scratch`, `_schemas`, ...)

#### Scenario: dev channel builds everything

- **GIVEN** `PYTYCHE_DOCS_CHANNEL=dev` (or the variable unset — dev is the
  default so local builds show drafts)
- **WHEN** `conf.py` is evaluated
- **THEN** no `INTERNAL_DOCS` entry appears in `exclude_patterns`

#### Scenario: invalid channel value fails loudly

- **GIVEN** `PYTYCHE_DOCS_CHANNEL=staging`
- **WHEN** `conf.py` is evaluated
- **THEN** configuration raises an error naming the valid values (no
  silent fallback to either channel)

### Requirement: Draft docs follow a three-state lifecycle

Unpublished docs SHALL be in exactly one of three artifact-readable
states: **Sketch** (listed in `INTERNAL_DOCS`, code in plain fenced
blocks — renders on dev, does not execute), **In harness** (listed in
`INTERNAL_DOCS`, code in `{code-cell}` blocks — executes on every
dev-channel build and must pass), or **Published** (removed from
`INTERNAL_DOCS`, present in a real section toctree). There SHALL be no
allowed-to-fail execution state: a draft whose cells run is a draft whose
cells must pass.

#### Scenario: sketch drafts render without executing

- **GIVEN** a doc in `INTERNAL_DOCS` whose code is plain ```` ```python ````
  fences
- **WHEN** the dev-channel docs build runs
- **THEN** the page renders in the built site
- **AND** no notebook execution is attempted for it

#### Scenario: in-harness drafts are must-pass on the dev channel

- **GIVEN** a doc in `INTERNAL_DOCS` with `{code-cell}` blocks and a
  failing cell
- **WHEN** the dev-channel docs build runs with `-W`
- **THEN** the build fails (the draft is a build gate, not a warning)

#### Scenario: notebook execution exclusions remain empty

- **WHEN** `conf.py` is evaluated on either channel
- **THEN** `nb_execution_excludepatterns == []` (channel exclusion is
  never implemented by opting pages out of execution)

### Requirement: Published-channel reachability is the orphan contract

The orphan check SHALL validate reachability against the published
channel (every published page has an inbound reference), and SHALL
additionally require every `INTERNAL_DOCS` entry to be reachable from the
drafts index page so dev-channel builds pass Sphinx's toctree checks.

#### Scenario: published pages must be reachable

- **GIVEN** a doc not in `INTERNAL_DOCS` with no inbound markdown link,
  `:doc:` reference, or toctree entry
- **WHEN** the orphan check runs
- **THEN** it fails naming the doc

#### Scenario: internal docs must be reachable from the drafts index

- **GIVEN** a doc listed in `INTERNAL_DOCS` but absent from the drafts
  index page's toctree
- **WHEN** the orphan check runs
- **THEN** it fails naming the doc and the drafts index

### Requirement: dev is the integration branch and main is the publishing branch

MRs SHALL target `dev` (the repository default branch). The `pages` job
SHALL publish from `main` only. A release SHALL be an MR merging `dev`
into `main` followed by a tag on `main`; main's history SHALL be reachable
from dev's (merge-based releases — no cherry-pick transport).

#### Scenario: pages publishes from main only

- **WHEN** `.gitlab-ci.yml` is inspected
- **THEN** the `pages` job's rules restrict it to
  `$CI_COMMIT_BRANCH == "main"`
- **AND** the job sets `PYTYCHE_DOCS_CHANNEL=published`

#### Scenario: dev-channel docs build runs on branch pushes

- **WHEN** `.gitlab-ci.yml` is inspected
- **THEN** the `docs-build` job runs for branch pipelines (not
  `when: never`) and does not set `PYTYCHE_DOCS_CHANNEL=published`

#### Scenario: direct pushes to protected branches are blocked locally

- **GIVEN** the repository's pre-push hook is installed
- **WHEN** a direct push to `main` or `dev` is attempted
- **THEN** the hook blocks it with the MR instruction

### Requirement: docs-tests is a blocking job

The `docs-tests` CI job SHALL run without `allow_failure: true` once the
channel-aware orphan check lands and the frontmatter migration is green.

#### Scenario: docs-tests failures block the pipeline

- **WHEN** `.gitlab-ci.yml` is inspected after Phase 3
- **THEN** the `docs-tests` job carries no `allow_failure: true`
