# Context Brief: dev-main-publishing-split

## Purpose

Make the docs site buildable/publishable in CI before v0.2 (GPU runner +
pages from main), and make "published vs internal" a branch/channel
property instead of a config stopgap — including the executable-draft doc
lifecycle that experiment-structures and later changes pilot.

## Key Decisions

- D1 branch model: GitLab Flow with production branch — MRs target `dev`
  (default branch); release = dev→main MR + tag; NO cherry-pick transport
  (breaks the drift detector's git-log model); release/x.y branches only
  as escape hatch; hotfix off main + back-merge.
- D2 channel mechanism: `PYTYCHE_DOCS_CHANNEL` ∈ {dev, published}, default
  dev (local builds show drafts); single `INTERNAL_DOCS` list (full paths,
  no globs) in conf.py; published appends it to exclude_patterns. Invalid
  value raises. Channel exclusion is sphinx-level, never execution-level.
- D3 draft lifecycle encoded in the artifact: Sketch (plain fences,
  renders only) → In harness ({code-cell} flip, must-pass on every dev
  build, sphinx -W) → Published (off INTERNAL_DOCS, into section toctree).
  No allowed-to-fail state. Existing two internal concept pages migrate
  from never-built to dev-visible via a hidden drafts index page.
- D4 runner: docker executor + GPU, tag `gpu`, global concurrency 1 (the
  no-concurrent-JAX rule becomes structural). GPU jobs use the CUDA image,
  NOT $IMAGE_FULL. CPU jobs stay on shared runners.
- D5 jupyter-cache persisted via CI cache (branch key, dev fallback);
  `PYTYCHE_DOCS_FRESH=1` clears it on release/pages builds (cell-keyed
  cache can't see repr-surface changes in src/).
- D6 three phases, independently shippable: 1 runner+pages (pre-v0.2),
  2 branch split (post-tag), 3 channels + lifecycle + promotions.
- D7 docs-tests promotion to blocking only after the channel-aware orphan
  test lands AND the frontmatter quoted-date migration (docs-site
  workstream) is green.

## Tasks

1. Phase 1: runner registration; GPU docs image; docs-build flip; pages
   flip + fresh-execution variable; phase verification
2. Phase 2: dev branch + default switch + protection; pre-push hook;
   CLAUDE.md/README flow docs; re-target in-flight MRs
3. Phase 3 tests: channel selection; orphan-check channels
4. Phase 3 impl: conf.py channel logic; drafts index; orphan check;
   CI channel wiring
5. GPU pytest tier (per-MR subset + nightly full); docs-tests promotion
6. Verification: full draft-lifecycle walk-through; gates

## Files Affected

`.gitlab-ci.yml`, `docs/conf.py`, `docs/drafts.md` (new),
`tests/test_docs/test_channel_config.py` (new),
`tests/test_docs/test_concept_cross_refs.py`, `.githooks/pre-push`,
`CLAUDE.md`, `README.md`, `containers/` (image confirmation only),
GitLab settings (runner, branches, protection — owner at keyboard for
runner token).

## Spec Pointers

- branch-publishing → Requirement: Docs build is channel-aware;
  Requirement: Draft docs follow a three-state lifecycle; Requirement:
  Published-channel reachability is the orphan contract; Requirement: dev
  is the integration branch and main is the publishing branch;
  Requirement: docs-tests is a blocking job
  (openspec/changes/dev-main-publishing-split/specs/branch-publishing/spec.md)
- gpu-ci → Requirement: GPU jobs run on the gpu-tagged self-hosted
  runner; Requirement: Notebook execution cache persists across CI runs;
  Requirement: GPU pytest tier runs in CI
  (openspec/changes/dev-main-publishing-split/specs/gpu-ci/spec.md)

## Constraints / Notes

- v0.2 tags within days: Phase 1 is the only pre-tag blocker; do not gate
  it on Phases 2–3.
- Coordination: pytyche-docs-site (in flight) owns the docs-site
  capability; convert overlap to a documentation-site delta at whichever
  sync happens second. sequential-experiment-api MR re-targets dev in
  Phase 2.
- No src/pytyche changes anywhere in this change.
