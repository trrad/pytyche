## Context

Pytyche has roughly 6-8 concept docs in `docs/concepts/` covering BCF
calibration architecture, sequential targeting, the contracts.py honest-uncertainty
system, testing philosophy, and a few others. None of them are published. The
repo has no Diátaxis structure, no tutorials, no how-to guides. `CLAUDE.md`
already specifies Sphinx + sphinx-autodoc + myst-parser as the documentation
stack and Diátaxis as the information architecture, but neither commitment has
been operationalized.

The library's doc surface today is the README and those scratch concept docs.
A user landing on the repo finds no installation walkthrough, no first-fit
tutorial, no curated API reference. An extender has no map of internal
modules. The primary design target (adaptive-enrichment RCTs in the
BATTLE / I-SPY 2 family) is described inside `sequential-targeting.md` but
absent from the calibration concept doc and the contracts doc, so each concept
re-derives its design framing inconsistently or omits it.

`bcf-calibration-at-scale.md` is a current example of silent doc drift. It
was written before perturb at n=500k was characterized and before the cell-2
experiment ran. Both invalidated parts of its framing. Nothing in the repo
caught this. The doc was discovered to be stale during a separate session by
reading it.

This change does two things together because doing one without the other
produces a known failure mode. Standing up a doc site without SDLC integration
produces stale tutorials and broken examples within months. Standing up SDLC
integration without a site leaves nothing to integrate with. Doing both means
the frontmatter schema, drift detector, and skill updates apply to every doc
the site ships, starting at the first commit.

Wave-1 of `pytyche-calibration-architecture` is sequenced behind this change.
Its implementer writes Tutorial 2 and the calibration how-to into the slots
reserved here, with frontmatter and `depends-on` declared from the start.

## Goals / Non-Goals

**Goals:**

- Publish a Sphinx + MyST + Furo site to GitLab Pages on every push to main.
  Build and validate (no deploy) on every PR.
- Four Diátaxis top-level sections (`tutorials/`, `how-to/`, `concepts/`,
  `reference/`), each with at least one populated artifact at v0.1.
- `docs/concepts/intended-use.md` as the narrative anchor identifying
  adaptive-enrichment RCTs (BATTLE / I-SPY 2 family) as the primary design
  target, with the four characteristics named and supported-but-not-targeted
  alternatives listed.
- Migrate existing `docs/concepts/*.md` to MyST without content rewrites.
- Layered Reference: curated Public API autosummary and full Internal
  autosummary as sibling sub-sections.
- Tutorial 1 ("Your first hurdle BCF fit") authored end-to-end against the
  canonical `fit_joint_hurdle_bcf` path. CI-testable subset via `{testcode}`
  blocks uses a small sizing knob so the executable-example gate completes
  in minutes on JAX-CPU. Scaling considerations covered briefly in prose;
  any wall-clock figure mentioned in prose cites a named `bench/` artifact
  (no invented numbers). Tutorial 2, Tutorial 3, and the "apply a shipped
  correction" how-to as reserved slot pages for later changes to fill.
- Per-doc YAML frontmatter schema with `review-state`, `last-human-review`,
  `depends-on`, `owner` fields. Schema-validated in CI.
- Drift detector that compares each doc's `last-human-review` against the
  git history of its `depends-on` source files. Reports drifted docs in
  CI and nightly.
- Polish-score reporter aggregating `review-state` counts across the corpus.
- Doc coverage tests at `tests/test_docs/` covering public symbol docstrings,
  executable code blocks, intra-site link resolution, concept-doc
  cross-reference health, frontmatter schema validity, and drift in the
  polished tier. Phased rollout from warning-only to blocking gate.
- `opsx:new` proposal template adds a `## Documentation Impact` section
  refused if empty when `src/` is touched.
- `opsx:apply` dispatches doc-update tasks alongside code tasks based on
  the Documentation Impact section.
- `opsx:verify` checks doc frontmatter validity and confirms no new drift
  was introduced.
- Doc health dashboard rendered into the site at `docs/meta/health.md`.

**Non-Goals:**

- Multi-version doc builds (mike, sphinx-multiversion). Single "latest" off
  main. Revisit at v0.1.
- ReadTheDocs hosting. GitLab Pages only.
- Custom domain. Default `tradcliffe2.gitlab.io/tyche/` URL.
- Rewriting outdated concept docs. Migration is as-is. Rewrites belong to
  a follow-up doc-cleanup change.
- Sphinx-needs integration to render OpenSpec specs into the public site.
- PR-preview deployments.
- Tutorial 2, Tutorial 3, calibration how-to authoring. Reserved slots only.
- Internationalization.
- Algolia DocSearch or other third-party search.
- Backfilling `last-human-review` dates with "actually reviewed" claims
  for existing concept docs. Migration sets `review-state: drafting` and
  `last-human-review` to the migration commit date. Promotion to
  `reviewed` or `polished` happens when someone actually reviews.
- Documenting `pytyche.bcf.cpu_gfr` (StochTree backend) as a user-facing
  runtime. Bench infra only — excluded from both Public and Internal
  reference. No CPU-fallback how-to.
- Nightly `docs-health` cron and main-branch bot commits. The dashboard
  refreshes whenever Pages refreshes; no separate scheduled cadence.
- Automatic inference of `depends-on` from doc body. The author declares
  dependencies explicitly. See D10.
- Doc-update tasks blocking implementer subagents from completing their
  code work. opsx:apply dispatches doc updates as same-batch tasks but
  they run in parallel with code, not as a prerequisite chain.

## Decisions

### D1. Sphinx + MyST + Furo as the doc stack

**Decision:** Sphinx as the builder, myst-parser for markdown source, Furo as
the theme.

**Why:** `CLAUDE.md` already commits to Sphinx + sphinx-autodoc + myst-parser.
Furo is the modern default in the Python ecosystem (clean, mobile-friendly,
dark mode, low maintenance); chosen to match the docs-writer-agent project's
setup. MyST lets the existing `docs/concepts/` markdown files migrate with
minimal change — every `.md` file gets a YAML frontmatter block and a top-line
adjustment, no full reST conversion required.

**Alternatives considered:**
- **MkDocs + Material:** simpler, but no first-class autodoc story; we'd lose
  the curated/internal Reference split that Sphinx autosummary gives for free.
- **PyData Sphinx Theme:** heavier, more landing-page-like; overkill for v0.1.
- **Pure reST source:** existing concepts are markdown; conversion is wasted
  effort and pushes contribution friction higher.

### D2. GitLab Pages as the publish target

**Decision:** Build with Sphinx, publish via GitLab Pages on push to main.
PR builds run the build job (and doc tests) without deploying.

**Why:** Repo lives on GitLab (`tradcliffe2/tyche`); Pages is the
zero-additional-service option. The published URL is
`https://tradcliffe2.gitlab.io/tyche/` (GitLab Pages convention).

**Alternatives considered:**
- **ReadTheDocs:** gets PR previews + multi-version + nice search for free,
  but adds an external service dep, webhook configuration, and a second
  build pipeline. The PR-preview benefit isn't enough at v0.1 to justify it.
- **Self-hosted:** no.
- **GitHub Pages:** repo isn't on GitHub.

### D3. Layered Reference — curated Public API + full Internal

**Decision:** Two distinct autosummary trees in the rendered Reference section.
- `Reference > Public API` curates `pytyche.bcf.continuous`,
  `pytyche.bcf.binary`, `pytyche.bcf.hurdle.compose`, `pytyche.calibrate.*`,
  `pytyche.target.sequential`, `pytyche.generators.*`, `pytyche.contracts`,
  `pytyche.diagnostics.run_monitor`
- `Reference > Internal` runs full autosummary on `pytyche.*` excluding
  `pytyche.research.*` (alternative implementations kept for diagnostic
  / comparison value — already excluded from pyright) and
  `pytyche.bcf.cpu_gfr` (StochTree backend, bench / cross-validation
  infra only — not a user runtime, not an extender hook).

**Why:** Two audiences want different reference. Typical users want a curated
surface so they can scan what they're supposed to use without drowning in
implementation helpers. Extenders / power users want the full tree to find
the right hook point for what they're building, and showing the full surface
signals depth (it demonstrates that the library is more than the documented
API). Splitting in navigation rather than scope keeps both audiences served
without one bloating the other.

**Alternatives considered:**
- **Curated only:** loses extender audience, hides real structure.
- **Full only:** intimidating for typical users, no obvious entry path.
- **Single tree with `:private-members:` toggle:** sphinx-autodoc supports
  this but the navigation collapses into one giant page; layered presentation
  is what we want.

### D4. Diátaxis enforced as top-level navigation

**Decision:** Top-level TOC is exactly `Tutorials`, `How-to guides`, `Concepts`,
`Reference`. No other top-level items. The landing page links to all four; the
left sidebar mirrors them.

**Why:** Diátaxis works because the quadrants are mutually exclusive in intent
(learning vs task vs understanding vs information). Enforcing the structure at
nav level forces every new doc to live in exactly one quadrant. Forces the
question "what is this for?" before "where do I file this?".

**Alternatives considered:**
- **README-only:** today's state; insufficient.
- **Custom IA:** loses the discipline; every contributor re-litigates structure.

### D5. Intended-use anchor doc as load-bearing narrative

**Decision:** `docs/concepts/intended-use.md` is a short doc (target ~200 lines)
that:
- States the primary design target (adaptive-enrichment RCTs, BATTLE / I-SPY 2
  family)
- Lists the four design characteristics (control retention, segment GATE focus,
  refit per round, evolving allocation)
- States what this implies for downstream design (calibration target =
  operational decision quality, segment-level GATE not individual CATE,
  transportability via retained controls)
- States what's supported-but-not-targeted (observational, single-shot RCT,
  individual-CATE delivery)
- Is cross-referenced from every other concept doc and from the landing page

**Why:** The primary use case currently lives implicit-only. Without an anchor,
every concept doc re-derives the framing inconsistently. With an anchor, every
concept doc opens with "context: see [intended-use.md] — this doc inherits the
adaptive-enrichment framing" and stays focused on its own content.

**Alternatives considered:**
- **Top of README:** README is for "what is this + install + first run"; design
  philosophy buried there.
- **Top of every concept doc separately:** drift / inconsistency guaranteed.
- **As a section of an existing concept doc:** hides it behind another topic.

### D6. Doc TDD: pytest-based coverage suite

**Decision:** Four pytest test files at `tests/test_docs/`:
- `test_public_api_coverage.py` — iterate the curated Public surface (D3 list),
  assert every public symbol has a docstring of >N characters AND a one-line
  summary. Emit coverage numerator/denominator to `coverage.json`. CI gate
  fails if coverage decreases vs main.
- `test_executable_examples.py` — find every `{testcode}` block in `docs/`,
  execute in a clean namespace, assert no exception AND (optionally) match
  expected output via `{testoutput}` directives.
- `test_intra_site_links.py` — parse all `:doc:` and `:ref:` cross-references
  in `docs/`, assert each resolves. Standalone (doesn't need a full Sphinx
  build).
- `test_concept_cross_refs.py` — every file under `docs/concepts/` must
  cross-reference `intended-use.md` exactly once. Every concept doc must
  have at least one inbound cross-reference from another concept doc (orphan
  check). Flag orphans as warnings the first PR run; convert to failures
  after a grace period.

**Why:** "TDD for docs" is fuzzy; pinning it to a concrete pytest suite with
the same regression-gate discipline as the BCF contract suite makes it real.
The four tests cover the four failure modes: (1) public surface unowned, (2)
examples rotted, (3) links dead, (4) docs orphaned from the narrative.

**Alternatives considered:**
- **Sphinx's `-b linkcheck`** — covers external links well, but not intra-site
  `:doc:`/`:ref:` resolution (those are handled in normal build). Use it for
  external links separately; doesn't replace test_intra_site_links.py.
- **Sphinx's `-b coverage`** — emits a report of undocumented symbols, but
  doesn't fail the build and doesn't track stable-or-increasing. Better to
  drive coverage off a curated Public list (D3) we control than autodoc's
  view of the world.
- **pytest-codeblocks** — third-party plugin that does executable examples;
  worth evaluating but adds a dep. test_executable_examples.py can be a
  thin loop over Sphinx's doctest extension first; switch to
  pytest-codeblocks if the loop is annoying.
- **No coverage gate:** doc rot is the default state of every project that
  doesn't gate; explicitly rejected.

### D7. Tutorial-per-user-story requirement

**Decision:** Every user-facing capability with a clear deliverable gets a
corresponding tutorial in the v0.1+ doc site. The current backlog:
- **Tutorial 1 — "Your first hurdle BCF fit"** — install + small built-in DGP
  + fit + posterior interpretation. Single canonical
  `fit_joint_hurdle_bcf` invocation; small sizing keeps the executable
  `{testcode}` subset finishing in CI minutes (JAX-CPU). Scaling
  considerations covered briefly in prose; any specific wall-clock
  figure cites a named `bench/` artifact (no invented numbers — omit
  rather than guess). GPU recommended for performance; CPU works for
  the testable subset. Authored in this change.
- **Tutorial 2 — "Calibrate, then trust your intervals"** — apply a shipped
  correction; see what calibration buys at scale. Authored by
  `pytyche-calibration-architecture` wave-1 (slot reserved here).
- **Tutorial 3 — "End-to-end adaptive enrichment loop"** — BATTLE-style design
  multi-round. Authored by wave-2 calibration / sequential-targeting
  integration change (slot reserved here).
- Future capabilities (e.g., custom DGP generators, CPU StochTree backend
  workflow) get their own tutorials when they ship.

**Why:** The user explicitly called out e2e tutorials per deliverable as a
requirement, not a nice-to-have. Treating tutorials as part of the capability
contract (a capability isn't done if it has no tutorial) bakes user-focus into
the workflow. The slot-reserved approach lets this change ship the
infrastructure without blocking on tutorials it can't yet author.

**Alternatives considered:**
- **Tutorials nice-to-have:** they slip indefinitely; same dynamic as every
  open-source project with stale tutorials.
- **One mega-tutorial:** mixes learning intents; loses Diátaxis discipline.

### D8. Strict build gates: `-W`, no untracked warnings

**Decision:** Sphinx is invoked with `-W` (treat warnings as errors). Allowed
warning suppressions live in a single `nitpick_ignore` list in `conf.py` with
required comments explaining each entry. No inline `:noindex:` or sloppy
suppressions in source.

**Why:** Lax build mode lets warnings accumulate (broken cross-references,
duplicate labels, missing toctree entries). Strict mode catches them at the
first PR introducing them. Maintenance burden is small if the codebase is
healthy. Cost is paid only when broken state is introduced.

### D9. Per-doc YAML frontmatter schema

**Decision:** Every file under `docs/` (except auto-generated reference and
the meta health dashboard) carries a YAML frontmatter block with these
required fields:

```yaml
---
title: "Your first hurdle BCF fit"
review-state: drafting   # one of: drafting | reviewed | polished
last-human-review: 2026-06-02
depends-on:
  - src/pytyche/bcf/continuous.py
  - src/pytyche/generators/templates.py
owner: tradcliffe
---
```

Optional fields: `quadrant` (one of `tutorial`, `how-to`, `concept`,
`reference` — defaults to inferred from path), `tags` (free-form list),
`sources` (citations for concept docs).

The schema lives at `docs/_schemas/frontmatter.schema.json`.
`tests/test_docs/test_frontmatter_schema.py` validates every doc against
it on every CI run.

**Why:** Frontmatter is the substrate the drift detector, polish-score
reporter, and Documentation Impact dispatch all consume. Storing it in the
doc itself (rather than a sidecar database) keeps the metadata close to the
content and survives git operations naturally.

**Alternatives considered:**
- Sidecar JSON file per doc (`docs/_meta/<path>.json`): more complex,
  rots faster (path renames break the link), no value over frontmatter.
- Single central metadata table (`docs/_meta/registry.yaml`): would
  bottleneck every PR on a single file. Rejected.
- Git-history-only signal (no explicit metadata): can't capture
  `review-state` or `owner`. Rejected.

### D10. `depends-on` is explicit, not inferred

**Decision:** The `depends-on` list is authored by the human who writes
or reviews the doc. The drift detector does not attempt to infer
dependencies by parsing doc content for code imports or symbol references.

**Why:** Inference produces false positives (a doc mentions
`pytyche.bcf.continuous` in passing but really covers
`pytyche.calibrate.layered`) and false negatives (the doc covers
behaviors emergent from interactions between three modules, none of
which it names directly). Explicit declaration forces the author to
think about what the doc claims to cover. The declaration is also a
human-readable contract: a reviewer reading the frontmatter knows what
parts of the codebase need re-examination before promoting the doc to
`reviewed`.

**Alternatives considered:**
- Parse `:py:func:` / `:py:class:` cross-references as dependencies:
  works for reference docs but not concept docs (which rarely use those
  directives). Half-solution.
- Inference via doc-corpus embedding similarity to source: heavy
  infrastructure, low confidence, high false-positive rate.
- Inference plus author override: doubles the surface (now there's the
  inferred list and the override list); rejected for complexity.

### D11. Three-state review machine

**Decision:** `review-state` is one of `drafting`, `reviewed`, `polished`.
No other states. Transitions:

- `drafting`: initial state for migrated docs and new docs. The author
  declares dependencies and owns the content but has not had it reviewed.
- `reviewed`: a second human has read the doc end-to-end, confirmed
  technical accuracy, and updated `last-human-review`. Drift in this
  tier produces a warning but does not fail CI.
- `polished`: a third pass has confirmed prose quality, code-example
  correctness, and link integrity. Drift in this tier fails CI. This
  is the tier docs need to be in to be considered "shippable" for v0.1+.

Promotion is manual: the reviewer edits the frontmatter directly in the
same PR that does the review. There is no separate metadata workflow.

**Why:** Three states maps the lifecycle of a doc — created, reviewed,
polished — without over-engineering. More states (e.g., `draft`,
`in-review`, `approved`, `published`, `deprecated`) add coordination
overhead without clear behavioral differences. Two states (e.g.,
`draft` vs `live`) loses the ability to discriminate "technically
checked" from "actually polished," which is the discrimination that
matters for shipping.

**Alternatives considered:**
- Two states (`draft` / `live`): loses the prose-polish distinction.
- Numeric score 0-100: gives more granularity but no clear semantics
  for any specific number. Maintenance turns into bikeshedding over
  whether something is a 67 or a 72.
- State machine driven by automated checks (e.g., "polished if drift
  detector + link checker + example runner all pass"): conflates
  automated checks with human review. The point of the machine is to
  track human attention.

### D12. Drift detection via git log

**Decision:** The drift detector for a doc D works as follows:

1. Parse D's frontmatter; extract `last-human-review` (date L) and
   `depends-on` list (paths P).
2. For each path p in P, query `git log --since=L --format='%H' -- p`.
3. D is "drifted" if any p has commits with date > L.

The detector emits a structured report: list of drifted docs, each with
the source paths and commit SHAs that triggered the drift, severity
(determined by the drifted doc's `review-state`), and the time delta
since L.

**Why:** Git is the source of truth for "when did this file change last."
Git log is fast (sub-second for the whole corpus) and produces stable
output. The detector does not need any external state.

`last-human-review` is the human-claimed signal of "I read this doc and
confirmed it matches the source code as of this date." The git log of
the source files is the empirical signal of "the source has moved since
then." Comparing them is the drift question.

**Alternatives considered:**
- File mtime instead of git log: filesystem mtime is unreliable across
  clones, CI runners, branch switches. Rejected.
- Content hash of source file at review time stored in frontmatter:
  more precise (catches the case where the file was edited but reverted)
  but bloats frontmatter with hash sets that get stale. Marginal gain.
- AI-based "does this doc still describe this source" check: high cost,
  ambiguous output. Out of scope.

### D13. opsx skill integration shape — path-filtered proposal-time + verify-time drift backstop

**Decision:** Three skill updates, all project-local
(`.claude/skills/opsx:<verb>/SKILL.md`). The validator combines a
narrow proposal-time prompt with a verify-time empirical check.

`opsx:new` — proposal-time path filter:
- Proposal template adds a `## Documentation Impact` section after
  `## Impact`.
- The validator refuses the proposal **only when** `## What Changes`
  mentions `src/` paths matching the **documented public surface** —
  the eight curated D3 modules (`pytyche.bcf.continuous`,
  `pytyche.bcf.binary`, `pytyche.bcf.hurdle.compose`,
  `pytyche.calibrate.*`, `pytyche.target.sequential`,
  `pytyche.generators.*`, `pytyche.contracts`,
  `pytyche.diagnostics.run_monitor`). A change touching only internal
  helpers, `pytyche.research.*`, `pytyche.bcf.cpu_gfr`, `vendor/`,
  `tools/`, or `tests/` does not require a populated section.
- The documented-public-surface list is a hardcoded glob set in the
  validator that matches D3. Changes to the list go through a normal
  spec-delta of `documentation-site` and are expected to be rare.
- Section format: one bullet per affected doc, in the form
  `<path>: <action>` where action is `create`, `update`, `archive`, or
  `unchanged-confirmed`. `unchanged-confirmed` requires a one-line
  rationale.

`opsx:apply` — same-batch doc-update dispatch:
- After parsing `tasks.md`, the skill reads `proposal.md` for the
  `## Documentation Impact` section (if present) and constructs
  doc-update tasks matching its entries. These tasks are dispatched
  alongside the code tasks they relate to (same batch, parallel
  execution where isolation allows).
- The doc-update task's prompt instructs the implementer to update
  the affected doc's body content AND its frontmatter
  `last-human-review` field (set to today's date), AND `review-state`
  if appropriate.

`opsx:verify` — empirical drift backstop:
- The verify checklist gains two items.
- **(1) Frontmatter validity:** "frontmatter present and valid on
  every doc touched by this change" — calls
  `test_frontmatter_schema.py` on the modified docs.
- **(2) No-new-drift:** "drift detector reports no new drift
  introduced" — calls `doc_drift` pre-vs-post on the polished tier.
  This check runs on **every change that touches `src/`**, regardless
  of whether the proposal-time validator fired. If a change passed
  proposal-time (because it touched only internal helpers, say) but
  somehow invalidated a doc on its `depends-on` list, drift catches
  it here. Conversely, if a change populated `## Documentation Impact`
  at proposal time, verify confirms the implementer actually updated
  the listed docs (because drift count stays at zero).

**Why this shape:** Two layers of defense, neither bypassable. The
proposal-time path filter (B) catches the high-leverage case — the
author writing a change against a documented module is prompted to
think about doc impact while the change shape is forming. The
verify-time drift check (C) catches what the path filter missed —
internal refactors that quietly invalidate docs, renamed symbols a
doc depends on, implementer who forgot to update a doc that was
listed at proposal time. Together: high signal at proposal time, low
false-positive friction, empirical safety net at close.

**Alternatives considered:**
- **A — strict validator on every `src/` touch.** Every change
  touching `src/` requires a populated `## Documentation Impact`.
  The `unchanged-confirmed` escape valve becomes the most-used action;
  the section degenerates to boilerplate that adds noise without
  signal. Chore work pays a friction tax with no doc-quality return.
- **D — only require the section on spec deltas (`## ADDED` / `##
  MODIFIED Requirements`).** Misses refactors that rename or restructure
  documented surfaces without modifying a spec delta. False negatives
  in the case the requirement is meant to catch.
- **Pre-commit hook for the drift check.** Useful as a belt-and-
  suspenders later, but bypassable (`--no-verify`). Verify-time gate
  is the non-bypassable surface.
- **CI-only enforcement (no skill hook).** Catches drift but doesn't
  prompt the author at proposal time. Loses the intent-formation
  moment that the proposal-time prompt earns its keep on.
- **A separate `opsx:docs` verb.** Makes doc work opt-in, which is
  the failure mode this change is trying to fix.

## Risks / Trade-offs

- **[Risk] Doc coverage gate creates PR friction in early adoption.**
  Mitigation: ship in two waves. Wave A: tests run and report coverage; PR
  comment summarizes but doesn't block. Wave B (after 4 weeks of warning-only
  runs): convert to blocking gate. Records baseline coverage from main as the
  floor on first activation.

- **[Risk] Autodoc requires installing pytyche during CI doc build, which
  pulls JAX (heavy).** Mitigation: cache the `[docs]` extra install across
  CI runs; document the dependency in the `docs-build` job. If build time
  becomes painful, use a slim pytyche install that stubs out the GPU paths
  (autodoc can document signatures without executing).

- **[Risk] Migrating existing concept docs as-is into MyST surfaces
  formatting bugs that don't show in plain markdown previews.** Mitigation:
  the migration task explicitly renders each migrated doc and visually
  inspects; broken renders get fixed inline. Strict build (`-W`) catches
  syntactic issues automatically.

- **[Risk] Tutorial 1's executable subset must run on CI without GPU.**
  Mitigation: pytyche is JAX code; JAX runs on CPU when no CUDA backend
  is present. The `{testcode}` blocks use a small sizing knob
  (small `n_visitors`, low `num_trees`, low `num_mcmc`) so the CI
  executable-example gate completes in minutes on JAX-CPU. Scaling
  prose covers GPU-recommended-for-larger-problems without invented
  wall-clocks; the realistic adaptive-enrichment-sized fit gets its
  own dedicated artifact in a later change if/when bench evidence is
  ready.

- **[Risk] Layered Reference (Public + Internal) maintenance burden — every
  refactor potentially affects both trees.** Mitigation: the Public list is
  short and stable (curated in D3); Internal is autosummary on `pytyche.*`
  which updates automatically. The maintenance cost is bounded by Public
  list edits, which should be rare.

- **[Risk] GitLab Pages free tier has CI minute limits — every push to main
  burns build minutes.** Mitigation: the build is fast (<1 min); even
  high-merge cadence stays inside free tier. Worst case, the `pages` job
  can be triggered manually instead of on-push.

- **[Risk] Furo's default theme makes the site look "Pythonic" — fine for a
  technical library but doesn't signal "this is a serious research-grade
  product."** Mitigation: out of scope for v0.1; theming polish is a later
  pass.

- **[Trade-off] Single "latest" build vs versioned.** Versioned docs
  (mike, sphinx-multiversion) add ~half-day setup and require a stable
  v0.1 tag to point at. At pre-v0.1 there's nothing to preserve;
  re-evaluate once we ship v0.1.

- **[Trade-off] Sphinx vs MkDocs.** Sphinx is heavier but the curated
  Public + full Internal autosummary split (D3) is much easier in Sphinx.
  MkDocs would require mkdocstrings + custom navigation; not a free win.

- **[Risk] Frontmatter authoring overhead.** Every doc edit now requires
  thinking about `depends-on` and `last-human-review`. Mitigation:
  `opsx:apply` doc-update tasks update `last-human-review` automatically.
  `depends-on` only changes when the doc's coverage changes, which is
  rare. Migration sets reasonable initial values for existing docs.

- **[Risk] Drift detector false positives on high-churn source files.**
  A doc that depends on `src/pytyche/bcf/config.py` would flag drifted
  every time anyone touches that file, even for changes the doc doesn't
  cover (e.g., adding an unrelated field). Mitigation: docs should declare
  fine-grained dependencies (specific modules they actually describe), not
  package-level dependencies. The drift report includes the offending
  commits so a reviewer can quickly assess whether the change actually
  affects the doc. Repeated false positives are a signal to refine the
  `depends-on` list.

- **[Risk] `polished` tier never gets populated.** If promotion to
  `polished` requires a third reviewer pass, and the project has few
  reviewers, polished docs may stay empty indefinitely, and the drift
  gate (which only fires on polished) never bites. Mitigation: the
  initial release of the calibration concept doc (post-cleanup) and
  Tutorial 1 are scheduled for `polished` promotion as part of v0.1.
  Without those, the gate is dormant but the warning channel still
  surfaces drift in `drafting`/`reviewed` tiers.

- **[Risk] opsx skill changes ripple through every change going through
  the workflow.** If the Documentation Impact section format is broken
  or the validator is too strict, every new change gets blocked.
  Mitigation: ship the skill updates in their own task group (group 9)
  and verify against this change's own proposal as the first integration
  test. If broken at apply time, revert is cheap (skill update is a
  single file).

- **[Risk] `depends-on` paths get stale when source files move or
  rename.** Refactors that rename modules invalidate every doc that
  declared the old path. Mitigation: the frontmatter schema validator
  flags `depends-on` entries that no longer resolve to existing files
  as errors. Refactors then have to update the dependent docs as part
  of the same PR, which is the desired behavior.

- **[Risk] Doc-update task dispatch from `opsx:apply` could deadlock or
  conflict when multiple parallel implementers touch the same doc.**
  Mitigation: doc updates run with worktree isolation when more than
  one tracker writes to the same doc, same machinery as code. For docs,
  the conflict surface is small (most docs have one or two owners).

- **[Trade-off] Initial migration sets `review-state: drafting` for
  every existing concept doc, regardless of how polished it actually
  is.** This understates current quality but avoids back-dating
  claims. Promotion to `reviewed` or `polished` is a deliberate human
  pass, which is what the state actually means.

## Migration Plan

This change is additive — no existing library code or behavior changes — so
"migration" is really "rollout sequence." Phased:

1. **Phase 1 — Scaffold and render existing as-is.**
   - Add `[docs]` extra to `pyproject.toml`.
   - Create `docs/conf.py`, `docs/index.md`, Diátaxis directory skeleton.
   - Convert each existing `docs/concepts/*.md` to MyST (frontmatter +
     toctree fixes). No content changes. Render locally; fix any broken
     references inline.
   - Commit. Local-only at this point; nothing published.

2. **Phase 2 — Anchor doc and landing.**
   - Write `docs/concepts/intended-use.md` (D5).
   - Write the landing page (`docs/index.md`) with project positioning, links
     into Diátaxis quadrants, intended-use cross-reference.
   - Add cross-references from existing concept docs to the anchor (one-line
     "context" notes at top of each).
   - Commit.

3. **Phase 3 — CI and publishing.**
   - Add `.gitlab-ci.yml` `pages` job (push-to-main deploy) and `docs-build`
     job (PR validation, no deploy). Both run `sphinx-build -W`.
   - First successful pipeline publishes to
     `https://tradcliffe2.gitlab.io/tyche/`. Update README.md to link to it.
   - Commit.

4. **Phase 4 — Reference autosummary.**
   - Create `docs/reference/public.rst` with the curated Public surface
     autosummary roots (D3).
   - Create `docs/reference/internal.rst` with `pytyche.*` full autosummary.
   - Render, fix docstring rendering issues (RST inside docstrings, missing
     params, etc.) inline.
   - Commit.

5. **Phase 5 — Tutorial 1 and how-to scaffolding.**
   - Write Tutorial 1 ("Your first hurdle BCF fit") end-to-end. The
     `{testcode}` blocks use a small sizing knob and run on JAX-CPU in
     CI in minutes. Scaling considerations covered briefly in prose;
     no wall-clock figure invented (cite a `bench/` artifact if one
     applies, otherwise omit).
   - Create `docs/how-to/index.md` with a placeholder index; reserve the
     "apply a shipped correction" slot for `pytyche-calibration-architecture`
     to fill.
   - Reserve Tutorial 2 + Tutorial 3 slots with outline-only pages and
     "Coming with v0.X" notes.
   - Commit.

6. **Phase 6 — Doc coverage tests.**
   - Add four pytest files at `tests/test_docs/` (D6).
   - Add `docs-tests` CI job that runs them in warning-only mode.
   - Establish baseline coverage; commit baseline to `docs/coverage-baseline.json`.
   - Commit.

7. **Phase 7 — Frontmatter schema and migration.**
   - Add `docs/_schemas/frontmatter.schema.json` (D9).
   - Add `src/pytyche/_devtools/doc_frontmatter.py` validator.
   - Add `tests/test_docs/test_frontmatter_schema.py`.
   - Walk every existing doc, add frontmatter with `review-state: drafting`,
     `last-human-review` = current date, `depends-on` = author's best
     declaration (Tutorial 1 author and existing concept doc owners
     populate these during the same task).
   - Commit.

8. **Phase 8 — Drift detector, polish reporter, health dashboard.**
   - Add `tools/docs/doc_drift.py` (D12) and `tools/docs/doc_polish.py`.
   - Add `tests/test_docs/test_doc_drift.py` covering the drift detector
     against a synthetic git history.
   - Add `docs/meta/health.md` template; add a step inside the existing
     `pages` job that runs the detector + reporter, writes
     `docs/meta/_health_data.json` as an artifact, and feeds the next
     Pages build. No nightly cron, no bot push to `main`.
   - Commit.

9. **Phase 9 — opsx skill updates.**
   - Update `.claude/skills/opsx:new/SKILL.md` to add the Documentation
     Impact section to its proposal template (D13).
   - Update `.claude/skills/opsx:apply/SKILL.md` to dispatch doc-update
     tasks from the Documentation Impact section.
   - Update `.claude/skills/opsx:verify/SKILL.md` to run frontmatter
     and drift checks.
   - Verify against this change's own proposal as the first integration
     test (the proposal already has a Documentation Impact section
     implicitly via its What Changes; explicitly add one).
   - Commit.

10. **Phase 10 — Gate conversion (later).** After 4 weeks of warning-only
    runs from Phase 6, convert `docs-tests` to a blocking gate. Not in this
    change's task list. Flagged as a follow-up change.

**Rollback strategy:** Each phase is an independent commit. Phase 1–2 are
docs-only and trivially revertable. Phase 3 introduces CI changes; rollback
removes the new jobs (no impact on library CI). Phase 4–6 are docs-only.
The GitLab Pages site can be disabled in project settings if needed; the
URL becomes 404 but no other system is affected.

## Open Questions

These are intentionally deferred unless promoted before implementation begins.

- **Q1.** ~~Should `Reference > Internal` exclude `pytyche.research.*`
  explicitly?~~ **Resolved (D3):** Yes. Excluded entirely from Internal,
  symmetric with the existing pyright exclude. Same treatment for
  `pytyche.bcf.cpu_gfr` (StochTree bench infra).
- **Q2.** Tutorial 1 — which DGP template? The `generate.*` module has
  several built-in generators; pick the smallest / fastest CPU-friendly one
  that produces visible CATE heterogeneity. Defer to tutorial author.
- **Q3.** Should we set up GitLab Pages PR previews via a custom worker
  (a job that publishes to a per-MR subpath)? Useful but ~half-day
  implementation. Default: no, evaluate after v0.1.
- **Q4.** Should the doc-tests CI job run on every PR or only PRs that
  touch `docs/` or `src/`? Default: only PRs touching those paths
  (path-filter on the job) — most non-doc PRs don't change doc surface.
- **Q5.** What's the right rendering for OpenSpec change references inside
  the doc site? E.g., when a concept doc says "see change pytyche-calibration-
  architecture for the design rationale," should that link to GitLab's
  rendering of the change folder, to a static export, or be a plain
  textual reference? Default: plain textual reference at v0.1; revisit
  if OpenSpec content needs to be public.
- **Q6.** ~~Tutorial 1 budget for runtime — what's the actual ceiling we
  enforce?~~ **Resolved (D7, revised at apply time):** The `{testcode}`
  subset uses a small sizing knob so CI's JAX-CPU execution finishes in
  minutes (not a hard ceiling — adjust at authoring time to land well
  under the doc-tests job's wall-clock budget). Scaling considerations
  are covered in prose; any specific wall-clock figure cites a named
  `bench/` artifact (no invented numbers — omit rather than guess).
  The original design called for a realistic adaptive-enrichment-sized
  code block with a bench-cited wall-clock; relaxed at apply time on
  the basis that the load-bearing piece is the executable subset and
  the cited-figure requirement was over-engineered for Tutorial 1.
- **Q7.** Should the published site include a search index? Sphinx's
  built-in search works out of the box with Furo; no decision needed
  unless we want a third-party (Algolia DocSearch etc.). Default: built-in
  only at v0.1.
- **Q8.** Where do CHANGELOG and release notes live? In-site or
  out-of-site? Default: in-site (`docs/changelog.md`) — close to other
  docs, low friction.
- **Q9.** Do we generate a `robots.txt` / sitemap.xml for SEO? Default:
  yes, Sphinx has built-in sitemap support via `sphinx-sitemap`; add to
  the `[docs]` extra. Cheap and one-time.
- **Q10.** Custom domain (e.g., `docs.pytyche.dev`)? Default: deferred
  until v0.1+; default GitLab Pages URL is fine for now.
- **Q11.** Is there content in `docs/scratch/` that should be promoted
  into the rendered site as concept docs in this change? Default: no —
  scratch stays scratch in this change; the doc-cleanup follow-up change
  promotes / archives the scratch backlog deliberately.
- **Q12.** Should we add an `intended-audience.md` section distinct from
  intended-use (audience = clinical-trial methodologists / data scientists
  / engineers running experiments)? Default: roll into intended-use.md as
  a section, not a separate doc. Keeps the anchor count low.
- **Q13.** Frontmatter `owner` for unowned migrated docs: should this be
  `unowned`, the author of the original git commit, or the user's handle?
  Default: `unowned` for migrated docs without a clear current owner.
  Set the field but don't fake ownership.
- **Q14.** Should the doc health dashboard be publicly visible at
  `docs/meta/health.md` or hidden behind a non-toctree-linked URL?
  Default: visible. Public accountability is the point.
- **Q15.** When `opsx:apply` doc-update tasks fail (e.g., the affected doc
  doesn't exist, the depends-on path was renamed), should the change apply
  block on the failure or proceed with code tasks while flagging the doc
  failure? Default: proceed with code tasks; doc failures become verify-
  phase blockers. Reasoning: doc rot from a single dispatch failure is
  better than the entire change blocking on a typo in the Documentation
  Impact section.
- **Q16.** Polished-tier promotion criterion: should `polished` require
  that all four coverage tests pass for the specific doc (executable
  examples runnable, links resolved, etc.) or just the human review?
  Default: human review is the gate; automated checks are reported but
  not blocking for promotion. The state tracks human attention, not
  automation status.
- **Q17.** Drift detector behavior on `depends-on` paths that don't
  resolve to existing files (because the source was renamed or
  deleted): treat as drifted, error, or silently skip? Default: error.
  Refactor PRs are then forced to update doc dependencies as part of
  the same change.
- **Q18.** Should `opsx:new` also enforce a maximum delay between the
  proposal's Documentation Impact section and the doc updates landing in
  `opsx:apply`? Default: no enforcement. Track in nightly health, escalate
  via that channel.
