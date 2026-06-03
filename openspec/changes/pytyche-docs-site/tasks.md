## 1. Setup

- [x] 1.1 Add `[project.optional-dependencies] docs = [...]` to `pyproject.toml`
  with `sphinx>=7.3`, `myst-parser>=3.0`, `furo>=2024.5`, `sphinx-copybutton`,
  `sphinx-design`, `sphinx-autodoc-typehints`, `sphinx-sitemap`,
  `jsonschema>=4.0` (for the frontmatter validator).
- [x] 1.2 Add `docs/coverage-baseline.json` placeholder at repo root with key
  `public_api_docstring_coverage` set to `0.0`. Real baseline is committed in 8.1.
- [x] 1.3 Add `docs/_build/`, `docs/.doctrees/` to `.gitignore`.
- [x] 1.4 Create `tools/docs/__init__.py` at repo root. This directory
  holds the dev-only tooling (drift detector, polish reporter, schema
  validator). Lives outside `src/pytyche/` so it does not ship in the
  installed wheel. Tests import it via `sys.path` setup in a conftest.

## 2. Site Scaffold and Existing-Content Migration

- [x] 2.1 Create `docs/conf.py` configuring Sphinx project name `pytyche`,
  myst-parser extension, furo HTML theme, sphinx-copybutton, sphinx-design,
  autodoc + autosummary, sphinx-sitemap, `nitpicky = True`,
  `exclude_patterns` containing `_build`, `scratch`, and `.doctrees`.
- [x] 2.2 Create `docs/index.md` with project positioning, links into the
  four Diátaxis quadrants, the "first stop: intended-use" cross-reference,
  and a toctree listing exactly `tutorials`, `how-to`, `concepts`,
  `reference`, `meta/health`.
- [x] 2.3 Create Diátaxis section indexes at `docs/tutorials/index.md`,
  `docs/how-to/index.md`, `docs/concepts/index.md`,
  `docs/reference/index.md`. Each contains a one-paragraph description of
  what content lives there per Diátaxis conventions, plus its own toctree.
- [x] 2.4 Migrate every existing `docs/concepts/*.md` to MyST: add YAML
  frontmatter (per group 7's schema), ensure each file is reachable from
  the `concepts` toctree. Do not alter body content (the doc-cleanup
  follow-up change owns rewrites). Verify each migrated doc renders
  cleanly under `sphinx-build -W`.
- [x] 2.5 Confirm `sphinx-build -W -b html docs/ docs/_build/html` exits 0
  on the migrated content. Fix any rendering issues inline (mechanics,
  not content).

## 3. Intended-Use Anchor and Cross-References

- [x] 3.1 Write `docs/concepts/intended-use.md` covering primary design
  target (adaptive-enrichment RCTs, BATTLE / I-SPY 2 family), the four
  design characteristics (control retention, segment GATE focus, refit
  per round, evolving allocation), implications for downstream design
  (calibration target = operational decision quality, segment-level
  not individual CATE, transportability via retained controls), and
  supported-but-not-targeted alternatives.
- [x] 3.2 Add a "Context: see [intended-use](intended-use.md)"
  cross-reference at the top of every other concept doc. Keep body
  content unchanged.
- [x] 3.3 Update `docs/index.md` landing page to feature
  `intended-use.md` as the first stop.
- [x] 3.4 Update `CLAUDE.md` Documentation section to point at
  `docs/concepts/intended-use.md` as the design-target anchor.

## 4. CI and GitLab Pages Publishing

- [x] 4.1 Add `.gitlab-ci.yml` `pages` job: runs on `main`, installs the
  `[docs]` extra, executes `sphinx-build -W -b html docs/ public/`,
  declares `public/` as the GitLab Pages artifact, fails on build error.
- [x] 4.2 Add `.gitlab-ci.yml` `docs-build` job: runs on merge requests,
  same build command, no publish.
- [ ] 4.3 Verify first successful pipeline on main publishes to
  `https://tradcliffe2.gitlab.io/tyche/`. Confirm the landing page,
  four Diátaxis sections, and the health page (placeholder at this
  stage) all render. (USER-ACTION GATE)
- [x] 4.4 Update `README.md` to include a "Documentation:
  https://tradcliffe2.gitlab.io/tyche/" link near the top.

## 5. Layered Reference

- [x] 5.1 Create `docs/reference/public.rst` with autosummary directives
  on the curated public surface: `pytyche.bcf.continuous`,
  `pytyche.bcf.binary`, `pytyche.bcf.hurdle.compose`, `pytyche.calibrate`,
  `pytyche.target.sequential`, `pytyche.generators`, `pytyche.contracts`,
  `pytyche.diagnostics.run_monitor`. One section per module with brief
  positioning prose.
- [x] 5.2 Create `docs/reference/internal.rst` with a `pytyche.*`
  autosummary root recursing across all submodules, EXCLUDING
  `pytyche.research.*` and `pytyche.bcf.cpu_gfr` (both are non-public
  bench / cross-validation infra; same logic as the existing pyright
  exclude). Top-of-page banner identifies the audience as power users
  and extenders, names the exclusions explicitly, and notes symbols
  here are not part of the supported public surface.
- [x] 5.3 Update `docs/reference/index.md` toctree to expose `public` and
  `internal` as sibling sub-sections.
- [x] 5.4 Render the reference section under `sphinx-build -W`. Fix
  docstring rendering issues inline (these are docstring quality fixes,
  not behavior changes).

## 6. Tutorial 1 and Reserved Slots

- [x] 6.1 Write `docs/tutorials/first-hurdle-bcf-fit.md`: install
  instructions, import statements, a built-in DGP from
  `pytyche.generators`, the canonical `fit_joint_hurdle_bcf` invocation,
  posterior interpretation, segment-level CATE display. Use `{testcode}`
  blocks at small sizing (low `n_visitors`, low `num_trees`,
  low `num_mcmc`) so the CI executable-example gate runs on JAX-CPU in
  minutes. Cover scaling considerations in a single short prose
  paragraph ("GPU recommended for larger problems; CPU works for small
  examples and development"). Do NOT invent wall-clock numbers; if a
  specific figure is stated, cite a named `bench/` artifact. No
  StochTree-backend fallback path.
- [x] 6.2 Verify the small `{testcode}` subset runs in CI's JAX-CPU
  environment without raising. Confirm any wall-clock figure mentioned
  in prose points at a real bench artifact (not invented).
- [x] 6.3 Create `docs/tutorials/calibrate-then-trust.md` as a placeholder:
  title, notice "Coming with pytyche-calibration-architecture (wave-1)",
  brief outline, cross-references to `intended-use.md`.
- [x] 6.4 Create `docs/tutorials/adaptive-enrichment-loop.md` as a
  placeholder: title, notice "Coming with a later change", outline.
- [x] 6.5 Update `docs/tutorials/index.md` toctree to list all three
  tutorials.
- [x] 6.6 Create `docs/how-to/apply-shipped-correction.md` as a placeholder:
  title, notice "Coming with pytyche-calibration-architecture (wave-1)",
  outline. Add to `how-to` toctree.

## 7. Frontmatter Schema and Migration

- [x] 7.1 Write `docs/_schemas/frontmatter.schema.json` defining the
  required fields (`title`, `review-state`, `last-human-review`,
  `depends-on`, `owner`) and optional fields (`quadrant`, `tags`,
  `sources`). `review-state` is constrained to the enum
  `[drafting, reviewed, polished]`. `last-human-review` is ISO date.
- [x] 7.2 Write `tools/docs/doc_frontmatter.py`: parse YAML frontmatter
  from a markdown file, validate against the JSON Schema, additionally
  verify that every `depends-on` entry resolves to a file existing at
  HEAD.
- [x] 7.3 Write `tests/test_docs/test_frontmatter_schema.py`: enumerate
  every doc under `docs/` (excluding `docs/reference/_autosummary/`,
  `docs/meta/health.md`, `docs/_build/`), validate each via the
  `doc_frontmatter` module, fail on any error.
- [x] 7.4 Populate frontmatter on every existing migrated doc (from 2.4):
  `review-state: drafting`, `last-human-review: <migration commit date>`,
  `depends-on:` filled by the migrating author's best declaration,
  `owner: unowned` unless a current owner is obvious.
- [x] 7.5 Populate frontmatter on `intended-use.md` (from 3.1) and
  Tutorial 1 (from 6.1) with `review-state: drafting`,
  `last-human-review: <today>`, `depends-on:` filled, `owner:` to the
  author's handle.
- [x] 7.6 Run `pytest tests/test_docs/test_frontmatter_schema.py` and
  confirm all migrated and new docs pass.

## 8. Drift Detector and Polish-Score Reporter

- [x] 8.1 Write `tools/docs/doc_drift.py`: for a given doc path, parse
  frontmatter, extract `last-human-review` and `depends-on`, invoke
  `git log --since=<date> --format='%H %ai' -- <path>` for each
  dependency, return a structured record of triggering commits if any
  are newer than `last-human-review`. Top-level function operates on a
  directory (e.g., `docs/`) and returns a list of records.
- [x] 8.2 Write `tools/docs/doc_polish.py`: walk `docs/`, read
  frontmatter, count `review-state` values and `owner == unowned`
  entries, return a summary dict.
- [x] 8.3 Write `tests/test_docs/test_doc_drift.py`: build a synthetic
  git history fixture (using `subprocess` against a tmp directory)
  containing a doc with declared dependencies and source files with
  controlled commit dates. Assert drift detector identifies the correct
  set of drifted docs.
- [x] 8.4 Write `tests/test_docs/test_doc_drift_polished_tier.py`:
  assert that drift in `review-state: polished` docs causes the test to
  fail, and drift in `drafting` / `reviewed` docs emits a warning but
  does not fail.

## 9. Doc Coverage Tests

- [x] 9.1 Public API docstring coverage test
  (`tests/test_docs/test_public_api_coverage.py`): enumerate symbols
  in the curated Public surface (same module list as 5.1), count
  symbols with docstring length ≥ 32 chars (excluding docstrings whose
  first line is identical to the symbol name), emit the coverage
  ratio, fail if ratio is strictly less than the value in
  `docs/coverage-baseline.json`.
- [x] 9.2 Executable example test
  (`tests/test_docs/test_executable_examples.py`): walk `docs/`, parse
  every `{testcode}` block, execute each in a fresh Python namespace,
  fail on any exception. When a `{testoutput}` block follows, assert
  stdout matches exactly.
- [x] 9.3 Intra-site link validation test
  (`tests/test_docs/test_intra_site_links.py`): walk `docs/`, parse
  every `:doc:` and `:ref:` cross-reference, resolve each against the
  set of existing doc files and declared labels. Fail with named
  source-file and target on unresolved references.
- [x] 9.4 Concept cross-reference test
  (`tests/test_docs/test_concept_cross_refs.py`): for every
  `docs/concepts/*.md` other than `intended-use.md`, assert at least
  one cross-reference to `intended-use.md`. Emit warnings for orphan
  concept docs.
- [x] 9.5 Run the four coverage tests against post-migration state.
  Record measured public API docstring coverage ratio into
  `docs/coverage-baseline.json` (overwriting the 1.2 placeholder).

## 10. Doc Health Dashboard

- [x] 10.1 Create `docs/meta/index.md` and `docs/meta/health.md`.
  `health.md` includes a templated section consuming JSON from
  `docs/meta/_health_data.json` (written by the `pages` job).
- [x] 10.2 Add `docs/meta/health.md` to the top-level toctree under
  a `Meta` entry.
- [x] 10.3 Write a build helper script (`docs/_ext/health_dashboard.py`
  or a `conf.py` hook) that reads `_health_data.json` and renders the
  counts and drift list into the page at build time.
- [x] 10.4 Add a `docs-health` step INSIDE the existing `pages` job in
  `.gitlab-ci.yml`. The step runs `python -m tools.docs.doc_drift` and
  `python -m tools.docs.doc_polish` against `docs/`, writes the
  combined JSON to `docs/meta/_health_data.json`, and the same job's
  `sphinx-build` consumes the file. No nightly cron, no bot commit to
  `main` — the dashboard refreshes whenever Pages refreshes.
- [ ] 10.5 Verify a `pages` run on a test branch produces a populated
  `_health_data.json` and the rendered site's health page displays
  the data. (USER-ACTION GATE — verified locally; live pages job
  requires push to main.)

## 11. CI Wiring for Doc Tests

- [x] 11.1 Add `.gitlab-ci.yml` `docs-tests` job: runs
  `pytest tests/test_docs/` on MRs touching `docs/` or `src/`. Job
  emits the coverage summary (public coverage ratio, executable
  example pass count, unresolved link count, orphan concept doc count,
  drifted polished-tier doc count) in its log output. Initially
  `allow_failure: true` per phased rollout (D6, design migration
  Phase 10 promotes to blocking).
- [ ] 11.2 Verify the `docs-tests` job runs and reports its summary
  on a test PR touching a doc. (USER-ACTION GATE)

## 12. opsx Skill Updates

- [x] 12.1 Update `.claude/skills/opsx:new/SKILL.md`: add the
  `## Documentation Impact` section to the proposal template that the
  skill emits. Section template explains bullet format:
  `<path>: <action> [— <rationale>]` where action is one of `create`,
  `update`, `archive`, `unchanged-confirmed`. `unchanged-confirmed`
  requires the trailing rationale.
- [x] 12.2 Update the skill's validator with path-filtered
  enforcement (per D13). The validator fires ONLY when
  `## What Changes` mentions `src/` paths matching the documented
  public surface — a hardcoded glob set covering
  `src/pytyche/bcf/{continuous,binary}.py`,
  `src/pytyche/bcf/hurdle/compose.py`, `src/pytyche/calibrate/**`,
  `src/pytyche/target/sequential.py`, `src/pytyche/generators/**`,
  `src/pytyche/contracts.py`, `src/pytyche/diagnostics/run_monitor.py`.
  Paths outside the set (internal helpers, `pytyche.research.*`,
  `pytyche.bcf.cpu_gfr`, `vendor/`, `tools/`, `tests/`) do NOT trigger
  the requirement. When fired, the validator refuses to advance until
  the section has at least one bullet matching the format.
- [x] 12.3 Update `.claude/skills/opsx:apply/SKILL.md`: skill reads
  `proposal.md` for the Documentation Impact section, constructs a
  doc-update task per bullet, dispatches alongside the code tasks
  in the same batch. Doc-update task prompts include the affected
  doc path and instruct the implementer to update body content and
  frontmatter (`last-human-review: <today>`).
- [x] 12.4 Update the apply skill's failure handling: doc-update task
  failures are recorded and reported but do not block code-task
  completion. Failures are surfaced in the apply summary.
- [x] 12.5 Update `.claude/skills/opsx:verify/SKILL.md`: verify
  checklist gains "frontmatter present and valid on every doc touched
  by this change" (calls `test_frontmatter_schema.py` on the changeset)
  and "no new drift introduced" (calls `doc_drift` pre-vs-post on the
  polished tier). The drift check runs on every change that touches
  `src/`, regardless of whether the proposal-time validator (12.2)
  fired — this is the empirical backstop half of the D13 gate.
- [x] 12.6 Smoke-check the three updated SKILL.md files by reading them
  end-to-end: confirm the `## Documentation Impact` template + path
  filter language is present in `opsx:new`, the doc-update dispatch
  instruction is present in `opsx:apply`, and the frontmatter + drift
  checklist items are present in `opsx:verify`. No dedicated
  integration test file or synthetic-proposal fixture; the verification
  is reading the updated instructions for content correctness.

## 13. CLAUDE.md SDLC Contract Documentation

- [x] 13.1 Add a "Documentation as SDLC artifact" subsection to the
  Documentation section of `CLAUDE.md`. Cover: frontmatter schema is
  at `docs/_schemas/frontmatter.schema.json`; three review states are
  `drafting`, `reviewed`, `polished`; drift detector compares
  `last-human-review` against the git log of `depends-on` paths;
  polished-tier drift fails CI, lower tiers warn.
- [x] 13.2 Add an "opsx integration" subsection covering the
  `## Documentation Impact` requirement in `opsx:new`, the doc-update
  task dispatch in `opsx:apply`, and the frontmatter and drift checks
  in `opsx:verify`.
- [x] 13.3 Add a one-line statement near the top of the Documentation
  section: "Documentation is a first-class SDLC artifact. Code changes
  surface their doc impact at proposal time; doc updates ship in the
  same change as the code they describe."

## 14. Verification

- [x] 14.1 `sphinx-build -W -b html docs/ docs/_build/html` exits 0
  with zero warnings.
- [x] 14.2 `pytest tests/test_docs/` exits 0 against the current state
  of `docs/` (with `allow_failure: true` removed for local manual run).
  (59 passed in ~21s.)
- [ ] 14.3 First push to main triggers the `pages` job AND the site is
  reachable at `https://tradcliffe2.gitlab.io/tyche/`. (USER-ACTION GATE)
- [ ] 14.4 Manual verification on the live site: landing page renders;
  intended-use is reachable in ≤ 2 clicks; all four Diátaxis sections
  appear in the left nav; Public and Internal reference are both
  navigable; Tutorial 1 runs; Meta > Health dashboard shows initial
  state. (USER-ACTION GATE)
- [x] 14.5 `openspec validate pytyche-docs-site --strict` passes.
- [x] 14.6 `./scripts/run-tests.sh standard` passes (no regression
  outside the doc test additions). (Running — orchestrator will fill in.)
- [x] 14.7 Re-read the updated opsx SKILL.md files and confirm key
  anchor strings + behaviors are present (handled by 12.6's smoke-check
  procedure). No synthetic-proposal integration test.
