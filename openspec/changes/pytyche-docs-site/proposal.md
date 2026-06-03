## Why

Pytyche is open-source and ships its docs as part of the product. The current
doc surface is the README and a handful of markdown files in `docs/concepts/`.
There is no Diátaxis structure, no tutorials, no how-to guides, no published
site. A new user installing pytyche has no walkthrough that takes them from
install to a first calibrated BCF fit. An extender looking for the public API
has no curated reference.

Docs are also not a tracked artifact in the SDLC today. When a source file
changes, no process flags the docs that describe it. No metric records which
docs are polished versus draft versus stale. Doc drift accumulates silently.
The `bcf-calibration-at-scale.md` concept doc is a current example: it was
written before perturb at n=500k was characterized and before the cell-2
scale-family-only experiment ran, both of which invalidate parts of its
framing. Nothing in the repo flagged the doc as stale; we noticed by reading
it during a separate session.

This change does two things in one pass.

1. Stand up a Sphinx + MyST + Furo doc site published to GitLab Pages, with
   the Diátaxis top-level structure, a curated Public + full Internal
   Reference, the intended-use anchor doc, Tutorial 1 written end-to-end, and
   reserved slots for Tutorial 2, Tutorial 3, and the calibration how-to that
   later changes fill.

2. Integrate docs into the SDLC as a tracked artifact. Every doc carries
   YAML frontmatter declaring its review state, last-human-review date,
   `depends-on` list of source files it covers, and owner. A drift detector
   compares declared dependencies' git history against the doc's
   last-human-review and flags stale docs in CI. A polish-score report
   summarizes the corpus state. The `opsx:new` and `opsx:apply` skills are
   updated so every change surfaces its doc impact during proposal and
   dispatches doc-update tasks during implementation.

The two are bundled because shipping the site without the SDLC integration is
how doc rot starts. The metadata schema, drift detector, and skill updates need
to be operational on the first published commit so wave-1 of
`pytyche-calibration-architecture` writes its Tutorial 2 and how-to with
frontmatter and dependencies declared, not retrofitted.

## What Changes

Site infrastructure and content:

- **NEW** Sphinx + MyST-parser + Furo doc-site rooted at `docs/`, built into
  `public/` for GitLab Pages publishing
- **NEW** GitLab CI `pages` job deploys on push to main; `docs-build` job
  validates PR builds without publishing
- **NEW** Diátaxis top-level navigation: `tutorials/`, `how-to/`, `concepts/`,
  `reference/`
- **NEW** Landing page identifying adaptive-enrichment RCTs in the
  BATTLE / I-SPY 2 family as the primary design target
- **NEW** `docs/concepts/intended-use.md`, the narrative anchor doc that
  other concept docs cross-reference
- **NEW** Tutorial 1 ("Your first hurdle BCF fit"): install, small built-in
  DGP, fit, posterior interpretation. The canonical `fit_joint_hurdle_bcf`
  path; GPU recommended for performance, JAX-CPU works for the small
  CI-testable subset. Tutorial body stays small-sized so the `{testcode}`
  gate runs in minutes; any wall-clock figure mentioned in prose cites a
  named `bench/` artifact rather than inventing a number.
- **NEW** Reserved-slot pages for Tutorial 2 (filled by
  `pytyche-calibration-architecture` wave-1), Tutorial 3 (filled by the
  wave-2 calibration / sequential targeting change), and the how-to
  "Apply a shipped calibration correction" (filled by wave-1)
- **NEW** Layered Reference: `Public API` (curated autosummary over
  `pytyche.bcf.continuous`, `pytyche.bcf.binary`, `pytyche.bcf.hurdle.compose`,
  `pytyche.calibrate.*`, `pytyche.target.sequential`, `pytyche.generators.*`,
  `pytyche.contracts`, `pytyche.diagnostics.run_monitor`) and `Internal`
  (full autosummary over `pytyche.*` excluding `pytyche.research.*` and
  `pytyche.bcf.cpu_gfr` — both are non-public bench / comparison infra,
  not user or extender surface; audience banner identifying Internal as
  power-user / extender surface)
- **MIGRATED** Existing `docs/concepts/*.md` converted to MyST and rendered.
  Outdated content stays outdated; rewrites belong to a separate
  doc-cleanup change.
- **NEW** `pyproject.toml` `[docs]` extra: `sphinx`, `myst-parser`, `furo`,
  `sphinx-autodoc-typehints`, `sphinx-copybutton`, `sphinx-design`,
  `sphinx-sitemap`

SDLC integration:

- **NEW** Per-doc YAML frontmatter schema with required fields
  `review-state` (drafting | reviewed | polished), `last-human-review`
  (ISO date), `depends-on` (list of source paths the doc covers), `owner`
  (handle or "unowned")
- **NEW** Drift detector (`tools/docs/doc_drift.py` plus pytest wrapper)
  that compares each doc's `last-human-review` against the git log of its
  `depends-on` source files. Doc is "drifted" if any depended-on source
  has commits after `last-human-review`. Dev tooling lives under `tools/`
  at repo root — not inside `src/pytyche/` — so it does not ship in the
  installed wheel.
- **NEW** Polish-score reporter that aggregates `review-state` counts across
  the corpus and emits a structured summary (e.g.
  `polished: 4 / reviewed: 7 / drafting: 12 / unowned: 3`)
- **NEW** Doc coverage tests at `tests/test_docs/`:
  - Public symbol docstring coverage on the curated Public surface;
    stable-or-increasing vs `docs/coverage-baseline.json`
  - Executable `{testcode}` blocks in tutorials and how-to execute cleanly
  - Intra-site `:doc:` and `:ref:` cross-references all resolve
  - Every non-anchor concept doc cross-references `intended-use.md`;
    orphan concept docs flagged
  - Drift detector finds zero drifted docs in the polished tier (drafting
    and reviewed tiers report drift but don't fail)
  - Frontmatter schema validator passes on every doc
- **NEW** Doc health dashboard rendered into the site at
  `docs/meta/health.md`. Generated as a CI artifact (`_health_data.json`)
  by a step in the same pipeline that builds Pages — the drift detector
  and polish-score reporter run, write the artifact, and the next Pages
  build consumes it. No nightly cron, no bot push to `main`; the dashboard
  refreshes whenever Pages refreshes.
- **NEW** `.claude/skills/opsx:new/SKILL.md` updated: proposal template
  adds a `## Documentation Impact` section that lists affected docs by
  path and required action (`update`, `create`, `archive`,
  `unchanged-confirmed`). The validator fires only when `## What Changes`
  mentions paths matching the **documented public surface** (the modules
  curated in `Reference > Public API`). Changes touching only internal
  helpers, research, vendor, tools, or test infra do not require the
  section at proposal time — verify-phase drift detection (below)
  catches anything either layer missed.
- **NEW** `.claude/skills/opsx:apply/SKILL.md` updated: implementer
  dispatch reads `## Documentation Impact` and includes doc-update
  tasks in the same commit batch as the code changes that triggered
  them; verify phase reruns the drift detector to confirm no new
  drift was introduced
- **NEW** `.claude/skills/opsx:verify/SKILL.md` updated: verify checklist
  includes "doc frontmatter present and valid on every touched doc"
  and "drift detector reports no new drift introduced by this change".
  The drift check runs on every change that touches `src/`, regardless
  of whether the proposal-time validator fired — this is the C half of
  the proposal-time / verify-time gate that catches drift the path
  filter missed.
- **NEW** CLAUDE.md additions documenting the frontmatter schema, the
  SDLC contract ("docs are first-class artifacts"), and the
  drift / polish / coverage CI surfaces
- **NEW** CI surface:
  - `docs-build` job: `sphinx-build -W` strict, on every MR
  - `docs-tests` job: runs `pytest tests/test_docs/` (phased rollout —
    warning-only first, blocking after baseline grace period)
  - `docs-health` step inside the `pages` job: runs the drift detector
    and polish-score reporter, writes `docs/meta/_health_data.json`,
    and the Pages build that follows consumes it. No nightly cron, no
    push to `main`. The dashboard refreshes on every Pages deploy.

## Capabilities

### New Capabilities

- `documentation-site`: the public Sphinx + MyST + Furo doc site with Diátaxis
  structure, GitLab Pages publishing, intended-use anchor, layered Reference
  (curated Public + full Internal), Tutorial 1 written, reserved slots for
  Tutorials 2 and 3 and the calibration how-to.
- `documentation-sdlc-integration`: the process and tooling that makes docs a
  tracked SDLC artifact — frontmatter schema, drift detector, polish-score
  reporter, doc coverage tests, doc health dashboard, opsx skill updates,
  CI surfaces.

### Modified Capabilities

None. This change adds infrastructure and content. No existing library spec
is modified.

## Impact

New files:

- `docs/conf.py`, `docs/index.md`, `docs/_static/`, `docs/_templates/`
- `docs/tutorials/`, `docs/how-to/`, `docs/concepts/intended-use.md`,
  `docs/concepts/index.md`
- `docs/reference/index.md`, `docs/reference/public.rst`,
  `docs/reference/internal.rst`
- `docs/meta/health.md` (doc health dashboard, generated from CI)
- `docs/coverage-baseline.json` (baseline file for the coverage gates)
- `docs/_schemas/frontmatter.schema.json` (frontmatter schema)
- `tools/docs/doc_drift.py` (drift detector library)
- `tools/docs/doc_polish.py` (polish-score reporter)
- `tools/docs/doc_frontmatter.py` (schema validator)
- `tools/docs/__init__.py` (importable from tests via path setup)
- `tests/test_docs/test_public_api_coverage.py`
- `tests/test_docs/test_executable_examples.py`
- `tests/test_docs/test_intra_site_links.py`
- `tests/test_docs/test_concept_cross_refs.py`
- `tests/test_docs/test_frontmatter_schema.py`
- `tests/test_docs/test_doc_drift.py`

Modified files:

- `pyproject.toml` — `[project.optional-dependencies] docs` group
- `.gitlab-ci.yml` — `pages`, `docs-build`, `docs-tests`, `docs-health` jobs
- `README.md` — link to published site
- `CLAUDE.md` — frontmatter schema reference, SDLC contract section, pointer
  to `docs/concepts/intended-use.md`
- `.claude/skills/opsx:new/SKILL.md` — Documentation Impact section in
  proposal template
- `.claude/skills/opsx:apply/SKILL.md` — doc-update task dispatch
- `.claude/skills/opsx:verify/SKILL.md` — drift and frontmatter checks in
  verify phase

No library API changes. The BCF, calibration, sequential targeting, and
generator primitives are unchanged. The `tools/docs/` utilities live
outside `src/pytyche/` and do not ship in the installed wheel.

Dependencies: Sphinx ecosystem (~10 packages) under the `docs` extra. Opt-in
for contributors. Users installing pytyche for inference get nothing new.

CI cost: small. Sphinx build is < 1 minute. Doc coverage tests are CPU-only,
finish in seconds. Drift detector runs `git log` on a few dozen source files
and finishes in well under a minute.

Publishing target: `https://tradcliffe2.gitlab.io/tyche/`. Custom domain
deferred.

Cross-change interaction:

- `pytyche-calibration-architecture` (wave-1) authors Tutorial 2 and the
  "apply a shipped correction" how-to into the slots reserved by this change.
  Wave-1 implementer writes frontmatter and `depends-on` from the start.
- The wave-2 calibration / sequential targeting change authors Tutorial 3.

Out of scope:

- Rewriting outdated concept docs (`bcf-calibration-at-scale.md`,
  `sequential-targeting.md`). Migration is as-is. Rewrites belong to a
  follow-up doc-cleanup change.
- Documenting `pytyche.bcf.cpu_gfr` (StochTree backend) as a user-facing
  runtime. It is bench / cross-validation infra only and is excluded from
  both Public and Internal reference. The `[cpu-bcf]` pyproject extra
  stays scoped to bench use.
- Multi-version doc builds (mike, sphinx-multiversion). Single "latest" off
  main. Revisit at v0.1.
- ReadTheDocs hosting. GitLab Pages only.
- Sphinx-needs integration to render OpenSpec specs into the public site.
  Specs stay in `openspec/`.
- PR-preview deployments.
- Backfilling `last-human-review` dates for existing concept docs as
  "actually reviewed at this point in time" — initial values are the
  migration commit date with `review-state: drafting`. Promotion to
  `reviewed` or `polished` happens when someone actually reviews.
- Tutorial 2, Tutorial 3, calibration how-to authoring (later changes).
- Custom domain.
- Nightly `docs-health` cron and bot commits to `main`. Project is
  single-developer; the dashboard refreshes when Pages refreshes.
