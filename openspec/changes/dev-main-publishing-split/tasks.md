# Tasks: dev-main publishing split

Phases per design D6 — Phase 1 ships v0.2's docs; 2 and 3 follow the tag.
Most groups are infra/config (standalone per the TDD exceptions); the
channel logic and orphan-test changes get test/implementation phasing.

## 1. Phase 1 — GPU runner + pages live (pre-v0.2)

- [ ] 1.1 Register the dev box as a GitLab runner — docker executor with
      GPU access (nvidia container toolkit), tag `gpu`, global
      `concurrent = 1`. Verify with a tagged no-op job. (GitLab settings;
      runner `config.toml`; owner at keyboard for the registration token)
- [ ] 1.2 GPU docs image available to CI — confirm/refresh the CUDA
      container the docs jobs will use (`containers/Containerfile.gpu`
      lineage) with the `[docs]` extra installable on top; record the
      image reference the jobs pin. (containers/, registry)
- [ ] 1.3 docs-build runs on branch pipelines — flip `when: never` to the
      recorded re-enable rule, `tags: ["gpu"]`, GPU image, jupyter-cache
      `cache:` entry keyed per-branch with dev fallback.
      (.gitlab-ci.yml)
- [ ] 1.4 pages publishes from main — same flip restricted to
      `$CI_COMMIT_BRANCH == "main"`, plus `PYTYCHE_DOCS_FRESH=1` support:
      clear the jupyter-cache before sphinx-build when set (the release
      backstop for repr-surface changes the cell-keyed cache can't see).
      (.gitlab-ci.yml)
- [ ] 1.5 Phase-1 verification — one full pipeline on a throwaway branch:
      docs-build green on the runner (cache cold then warm; warm build
      skips tutorial execution), pages green from main, site live at the
      GitLab Pages URL. Wall-clock both cache states and record them.

## 2. Phase 2 — branch split (post-v0.2-tag)

- [ ] 2.1 Create `dev` from main; switch the GitLab default branch to
      dev; branch protection on both (no direct push, MR required).
      (GitLab settings)
- [ ] 2.2 Pre-push hook guards both branches — extend
      `.githooks/pre-push` to block direct pushes to `dev` as well as
      `main`. (.githooks/pre-push)
- [ ] 2.3 Release/hotfix flow documented where developers look —
      CLAUDE.md git section (MRs target dev; release = dev→main MR +
      tag; hotfix off main with back-merge; release/x.y escape hatch)
      and README development section. (CLAUDE.md, README.md)
- [ ] 2.4 Re-target in-flight MRs to dev (one-click per MR; coordinate
      with the active changes' owners). (GitLab)

## 3. Phase 3 — channel-aware build: Tests

- [ ] 3.1 Channel selection tests — published excludes exactly
      INTERNAL_DOCS; dev/unset excludes none of it; invalid value raises
      naming valid values; `nb_execution_excludepatterns` stays `[]` on
      both channels (extends the conf-exec pattern of
      test_execution_wiring). (tests/test_docs/test_channel_config.py)
- [ ] 3.2 Orphan-check channel tests — published-channel reachability
      unchanged for public pages; every INTERNAL_DOCS entry must be
      reachable from the drafts index; failure messages name the doc and
      the index. (tests/test_docs/test_concept_cross_refs.py)

## 4. Phase 3 — channel-aware build: Implementation

- [ ] 4.1 Channel logic in conf.py — `PYTYCHE_DOCS_CHANNEL` read once
      (default dev, invalid raises), `INTERNAL_DOCS: list[str]` of full
      paths replaces the 2026-06-12 static draft entries in
      exclude_patterns. (docs/conf.py)
- [ ] 4.2 Drafts index page — hidden `docs/drafts.md` toctree home for
      INTERNAL_DOCS pages so dev builds pass `-W`; the two existing
      internal concept pages move onto it (dev-visible instead of
      never-built). (docs/drafts.md, docs/conf.py)
- [ ] 4.3 Orphan check honors channels — published-channel validation +
      drafts-index reachability per the 3.2 tests.
      (tests/test_docs/test_concept_cross_refs.py)
- [ ] 4.4 Dev-channel docs-build wiring — docs-build (branch pipelines)
      builds dev channel; pages sets `PYTYCHE_DOCS_CHANNEL=published`.
      (.gitlab-ci.yml)

## 5. Phase 3 — GPU pytest tier + promotions

- [ ] 5.1 GPU contract subset per MR — `gpu`-tagged job running
      `tests/test_bcf/test_contract.py -m gpu` under MR rules; full GPU
      tier as a scheduled nightly job. (.gitlab-ci.yml)
- [ ] 5.2 Promote docs-tests to blocking — drop `allow_failure: true`
      once the channel-aware orphan test is in and the frontmatter
      quoted-date migration (docs-site workstream) is green; if that
      migration is still red, this task blocks on it loudly rather than
      promoting a red job. (.gitlab-ci.yml)

## 6. Verification

- [ ] 6.1 Lifecycle walk-through with a real draft — take one sketch-state
      page through all three states on a test branch: renders-not-executes
      (fences), must-pass on dev build ({code-cell} flip; verify a planted
      failing cell fails the build), publish flip (off INTERNAL_DOCS, into
      a section toctree, off the drafts index). This is the acceptance
      test `experiment-structures` will rely on.
- [ ] 6.2 Full-suite + docs gates green on a dev-targeted MR; pages green
      from main; `openspec validate dev-main-publishing-split` green.
