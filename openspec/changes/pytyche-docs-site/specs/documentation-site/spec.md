## ADDED Requirements

### Requirement: Sphinx Doc-Site Build

The repository SHALL provide a Sphinx + MyST-parser + Furo documentation site
rooted at `docs/` that builds without warnings under `sphinx-build -W` and
produces static HTML in a build output directory.

#### Scenario: Local strict build succeeds

- **WHEN** a developer runs `sphinx-build -W -b html docs/ build/docs/` from
  the repo root with the `[docs]` extra installed
- **THEN** the build completes with exit code 0 AND emits no warnings AND
  produces `build/docs/index.html`

#### Scenario: Missing cross-reference fails the build

- **WHEN** a doc source file contains a `:doc:` or `:ref:` directive pointing
  to a non-existent target
- **THEN** `sphinx-build -W` exits non-zero and the missing reference is
  named in the build output

#### Scenario: `pyproject.toml` declares the docs extra

- **WHEN** a developer runs `uv sync --extra docs` (or `pip install -e
  '.[docs]'`)
- **THEN** Sphinx, myst-parser, Furo, and all autosummary/copybutton/design
  helpers required by `conf.py` are installed AND `sphinx-build` is on
  `PATH`

### Requirement: GitLab Pages Publishing

The CI pipeline SHALL publish the built site to GitLab Pages on every push
to `main` AND validate the build on every merge request without publishing.

#### Scenario: Push to main triggers Pages deploy

- **WHEN** a commit is pushed to `main` AND the `.gitlab-ci.yml` pages job
  runs
- **THEN** the job builds the site into `public/` AND the GitLab Pages
  artifact is published AND the site is reachable at
  `https://tradcliffe2.gitlab.io/tyche/`

#### Scenario: Merge request runs build without deploy

- **WHEN** a merge request is opened against `main` AND the `docs-build`
  job runs
- **THEN** the job runs `sphinx-build -W` to verify the build succeeds AND
  does NOT publish the artifact AND fails the pipeline if the build fails

#### Scenario: Build failure blocks the pipeline

- **WHEN** a merge request introduces a Sphinx warning (e.g., dead
  cross-reference, duplicate label, broken toctree)
- **THEN** the `docs-build` job exits non-zero AND the merge request
  pipeline status is failed

### Requirement: Diátaxis Top-Level Structure

The doc site SHALL expose exactly four top-level navigation sections —
`Tutorials`, `How-to guides`, `Concepts`, `Reference` — with each section
containing at least one populated artifact (placeholder pages are
permitted for tutorials reserved for later changes, provided they are
clearly marked).

#### Scenario: Top-level toctree matches Diátaxis quadrants

- **WHEN** the doc site is built AND `docs/index.md` is parsed
- **THEN** the top-level toctree contains exactly `tutorials`, `how-to`,
  `concepts`, `reference` AND no other top-level sections

#### Scenario: Each section has at least one non-empty page

- **WHEN** the doc site is built
- **THEN** each of `tutorials/`, `how-to/`, `concepts/`, `reference/`
  contains at least one rendered HTML page beyond its index AND the
  rendered HTML has non-zero content length

#### Scenario: Landing page links into all four sections

- **WHEN** a reader loads `docs/index.html`
- **THEN** the landing page contains exactly one prominent link into each
  of the four Diátaxis quadrants AND each link resolves under
  `sphinx-build -W`

### Requirement: Intended-Use Anchor Doc

The site SHALL provide `docs/concepts/intended-use.md` as the narrative
anchor identifying adaptive-enrichment RCTs in the BATTLE / I-SPY 2 family
as pytyche's primary design target.

#### Scenario: Intended-use doc exists and is reachable

- **WHEN** a reader navigates to `Concepts > Intended Use` in the doc
  site
- **THEN** the page loads AND its top-of-page heading identifies the
  primary design target as "adaptive-enrichment RCT" AND the page is
  reachable from `docs/index.md` in at most two clicks

#### Scenario: Intended-use doc names the four design characteristics

- **WHEN** `docs/concepts/intended-use.md` is parsed
- **THEN** the document body contains explicit named sections (or a
  single labeled list) covering all four of: control retention across
  rounds, segment-level GATE focus (not individual CATE), BCF refit per
  round, evolving allocation across rounds

#### Scenario: Intended-use doc names supported-but-not-targeted uses

- **WHEN** `docs/concepts/intended-use.md` is parsed
- **THEN** the document body contains a section or list naming
  alternative uses (e.g., observational analysis, single-shot RCT,
  individual-CATE delivery) AND explicitly labels them as
  "supported but not the primary design target"

### Requirement: Existing Concept-Doc Migration

The change SHALL migrate every existing `docs/concepts/*.md` file into the
rendered Sphinx site without semantic content changes; outdated content
remains outdated (rewrites are out of scope) but renders cleanly.

#### Scenario: All pre-existing concept docs render

- **WHEN** the doc site is built
- **THEN** every file present at `docs/concepts/*.md` before this change
  is rendered to HTML in `build/docs/concepts/` AND each rendered HTML
  page is reachable from the `Concepts` toctree

#### Scenario: Migration adds frontmatter without altering body

- **WHEN** a migrated concept doc is compared (body-only diff, excluding
  YAML frontmatter and any added `:doc:` cross-references to
  `intended-use.md`) against its pre-migration version
- **THEN** the diff shows only frontmatter additions and a one-line
  "context" cross-reference; no other body content is changed

### Requirement: Layered Reference

The Reference section SHALL be split into two distinct sub-trees: `Public
API` (curated autosummary over the supported public surface) and `Internal`
(full autosummary over the entire `pytyche.*` tree).

#### Scenario: Public API autosummary covers the curated surface

- **WHEN** the doc site is built AND `Reference > Public API` is loaded
- **THEN** the page contains autosummary tables for at least
  `pytyche.bcf.continuous`, `pytyche.bcf.binary`,
  `pytyche.bcf.hurdle.compose`, `pytyche.calibrate`, `pytyche.target.sequential`,
  `pytyche.generators`, `pytyche.contracts`, and
  `pytyche.diagnostics.run_monitor`

#### Scenario: Internal autosummary covers the full tree minus bench / research infra

- **WHEN** the doc site is built AND `Reference > Internal` is loaded
- **THEN** the page contains an autosummary root over `pytyche.*` that
  resolves to every submodule importable via `pkgutil` walk of
  `pytyche` EXCEPT `pytyche.research.*` and `pytyche.bcf.cpu_gfr`
- **AND** the top of the page identifies those exclusions and names
  them as bench / cross-validation infra not intended as user runtime
  or extender hook

#### Scenario: Public and Internal are separately navigable

- **WHEN** the doc site sidebar renders
- **THEN** `Public API` and `Internal` appear as sibling sub-sections
  under `Reference` AND the user can land on either without passing
  through the other

#### Scenario: Internal section is labeled for its audience

- **WHEN** a reader loads `Reference > Internal`
- **THEN** the page contains a banner or top-of-page note identifying
  the section as "intended for power users and extenders" AND noting
  that symbols here are not part of the supported public surface

### Requirement: Tutorial 1 — First Hurdle BCF Fit

The doc site SHALL include a complete Tutorial 1 walking a new user from
install through fitting a hurdle BCF model on a built-in DGP and
interpreting the result. The tutorial uses the canonical
`fit_joint_hurdle_bcf` invocation at small sizing inside `{testcode}`
blocks so the CI executable-example gate can run it on JAX-CPU in
minutes. The tutorial MAY mention scaling considerations in prose
(e.g., "GPU recommended for larger problems"); if it states a specific
wall-clock figure, the figure MUST be sourced from a named `bench/`
artifact (no invented or ad-hoc numbers).

#### Scenario: Tutorial 1 page exists and is reachable

- **WHEN** a reader navigates to `Tutorials > Your first hurdle BCF fit`
- **THEN** the page loads AND links from `Tutorials > Index` AND is
  reachable from `docs/index.md` within two clicks

#### Scenario: CI-testable subset executes without raising

- **WHEN** every `{testcode}` block in Tutorial 1 is executed in
  sequence in a single Python process with the `[docs]` extra
  installed AND JAX configured for CPU
- **THEN** all blocks complete without raising AND the final block
  produces a posterior summary with non-null CATE estimates

#### Scenario: Any wall-clock figure cites a bench artifact

- **WHEN** Tutorial 1's prose states a specific wall-clock figure
  for a non-executed example
- **THEN** the figure is sourced from a named `bench/` artifact (path
  cited in-page) AND not invented or ad-hoc measured. If no
  appropriate artifact exists, the tutorial omits the figure rather
  than inventing one.

### Requirement: Reserved Tutorial Slots

The doc site SHALL include placeholder pages for Tutorial 2 ("Calibrate,
then trust your intervals") and Tutorial 3 ("End-to-end adaptive enrichment
loop") clearly marked as coming with a later change.

#### Scenario: Reserved Tutorial 2 page exists

- **WHEN** a reader navigates to `Tutorials > Calibrate, then trust your
  intervals`
- **THEN** the page loads AND displays a clearly visible "Coming with
  pytyche-calibration-architecture (wave-1)" notice AND links to the
  intended-use doc and (when published) the calibration concept doc

#### Scenario: Reserved Tutorial 3 page exists

- **WHEN** a reader navigates to `Tutorials > End-to-end adaptive
  enrichment loop`
- **THEN** the page loads AND displays a clearly visible "Coming with a
  later change" notice AND outlines the planned content as a bulleted
  list

### Requirement: How-To Index Scaffolding

The doc site SHALL include a `How-to guides` index page with a reserved
slot for "Apply a shipped calibration correction" to be filled by the
`pytyche-calibration-architecture` wave-1 change.

#### Scenario: How-to index lists planned guides

- **WHEN** a reader navigates to `How-to guides`
- **THEN** the index page lists at least one planned guide identified by
  title ("Apply a shipped calibration correction") AND clearly marks
  unfilled guides as "Coming with <change name>"

### Requirement: Doc Coverage — Public Symbol Docstrings

The repository SHALL provide a pytest test that asserts every symbol in
the curated Public API surface has a non-trivial docstring, and that
coverage is stable or increasing relative to a committed baseline.

#### Scenario: Test enumerates the curated public surface

- **WHEN** `pytest tests/test_docs/test_public_api_coverage.py` runs
- **THEN** the test enumerates every symbol exported by the modules listed
  in the curated Public surface AND collects the count of symbols with
  docstrings of length ≥ 32 characters AND emits a coverage ratio

#### Scenario: Coverage below baseline fails the test

- **WHEN** the curated Public surface has a coverage ratio strictly less
  than the value committed in `docs/coverage-baseline.json` (key
  `public_api_docstring_coverage`)
- **THEN** the test fails AND the failure message names the symbols
  newly missing docstrings

#### Scenario: Coverage at or above baseline passes

- **WHEN** the coverage ratio is greater than or equal to the baseline
- **THEN** the test passes AND emits the updated ratio for the CI run

#### Scenario: Trivial docstrings do not count toward coverage

- **WHEN** a public symbol has a docstring of fewer than 32 characters,
  or a docstring whose first line is identical to the symbol name
- **THEN** the test treats that symbol as undocumented

### Requirement: Doc Coverage — Executable Examples

The repository SHALL provide a pytest test that executes every
`{testcode}` block in `docs/` and asserts each runs to completion
without raising.

#### Scenario: Test discovers and runs every testcode block

- **WHEN** `pytest tests/test_docs/test_executable_examples.py` runs
- **THEN** the test discovers every `{testcode}` block under `docs/` AND
  executes each block in a fresh Python namespace AND the test fails if
  any block raises an exception

#### Scenario: Expected outputs are validated when specified

- **WHEN** a `{testcode}` block is followed by a `{testoutput}` block
- **THEN** the executed block's stdout SHALL match the testoutput
  content exactly (modulo trailing whitespace)

#### Scenario: Test isolates blocks per containing file

- **WHEN** blocks A and B live in different `.md` files
- **THEN** they are executed in independent Python namespaces

### Requirement: Doc Coverage — Intra-Site Link Validation

The repository SHALL provide a pytest test that asserts every `:doc:`
and `:ref:` cross-reference inside `docs/` resolves to an existing
target.

#### Scenario: Test discovers all cross-references

- **WHEN** `pytest tests/test_docs/test_intra_site_links.py` runs
- **THEN** the test discovers every `:doc:\`...\`` and `:ref:\`...\``
  occurrence under `docs/` AND parses out the target

#### Scenario: Unresolved doc reference fails

- **WHEN** a `:doc:` target does not correspond to an existing
  `.md` or `.rst` file under `docs/`
- **THEN** the test fails AND the failure message names the source file
  and the unresolved target

#### Scenario: Unresolved ref label fails

- **WHEN** a `:ref:` target does not correspond to any explicit label
  declared in `docs/`
- **THEN** the test fails AND the failure message names the source file
  and the unresolved target

### Requirement: Doc Coverage — Concept Cross-References

The repository SHALL provide a pytest test that asserts every file
under `docs/concepts/` cross-references `intended-use.md` and is
itself cross-referenced from at least one other doc.

#### Scenario: Every concept doc references intended-use

- **WHEN** `pytest tests/test_docs/test_concept_cross_refs.py` runs
- **THEN** for every `docs/concepts/*.md` file other than
  `intended-use.md` itself, the test asserts at least one
  `:doc:\`...intended-use\`` reference is present in the body

#### Scenario: Orphan concept docs are flagged

- **WHEN** a concept doc has zero inbound `:doc:` or `:ref:` references
  from elsewhere in `docs/`
- **THEN** the test emits a warning identifying the orphan AND (after
  the warning grace period) fails the test

### Requirement: CI Gate — Doc Test Job

The CI pipeline SHALL provide a `docs-tests` job that runs the four doc
coverage tests AND publishes a coverage summary; the job's blocking
status follows a phased rollout (warning-only initially, blocking after
a baseline grace period).

#### Scenario: docs-tests job exists and runs on PRs

- **WHEN** a merge request is opened that touches `docs/` or `src/`
- **THEN** the `docs-tests` job runs AND its result is visible in the
  pipeline summary

#### Scenario: Job emits coverage summary

- **WHEN** the `docs-tests` job completes
- **THEN** the job logs a structured summary including the public API
  docstring coverage ratio, the executable example pass count, the
  unresolved link count, and the orphan concept doc count

#### Scenario: Coverage baseline file is committed

- **WHEN** the change is first applied
- **THEN** `docs/coverage-baseline.json` exists at the repo root AND
  contains at minimum the `public_api_docstring_coverage` key with a
  numeric value reflecting the baseline measured at change time

### Requirement: Strict Build Mode

Sphinx SHALL be invoked with `-W` (warnings-as-errors) in both local and
CI builds; suppressed warnings SHALL be declared centrally in `conf.py`
with comments explaining each suppression.

#### Scenario: conf.py uses strict mode by default

- **WHEN** `docs/conf.py` is parsed
- **THEN** the file declares `nitpicky = True` AND any `nitpick_ignore`
  entries are accompanied by a `#` comment naming the rationale on the
  line immediately above

#### Scenario: CI invokes sphinx-build with -W

- **WHEN** the `.gitlab-ci.yml` `pages` and `docs-build` jobs run
- **THEN** the build command contains the `-W` flag
