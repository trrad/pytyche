# Design: dev-main publishing split

## Context

`docs-build` and `pages` are `when: never` in `.gitlab-ci.yml` because the
canonical adaptive tutorial executes on GPU at semi-real sizes and CI has
only CPU shared runners; docs build + review happen locally on the dev GPU.
"Published vs internal" is currently a static `conf.py exclude_patterns`
list (2026-06-12 stopgap), which removes pages from the build entirely —
so an unpublished page cannot execute either, which conflicts with the
executable-draft doc flow `experiment-structures` is about to pilot.
v0.2 ships within days; the docs URL on the README/PyPI page must be real
by then. All changes flow through MRs to `main` today, with a pre-push
hook guarding direct pushes.

## Goals / Non-Goals

**Goals:**

- Pages publishes from `main` in CI before the v0.2 tag.
- A dev channel where EVERYTHING builds — internal concept pages and draft
  tutorials execute under `sphinx -W` — and a published channel that is
  the curated subset.
- Draft executable docs have a defined lifecycle with no open-ended
  allowed-to-fail state.
- The GPU jobs (docs-build, pages, gpu pytest tier) run on a self-hosted
  runner with the no-concurrent-JAX rule enforced structurally.

**Non-Goals:**

- Versioned docs (no per-release doc snapshots; main is "latest stable").
- Release automation beyond the existing tag pipeline (PyPI/container
  publishing is unchanged).
- Full gitflow (no standing release branches, no cherry-pick transport —
  rejected in the proposal).
- Migrating the in-flight changes' branches (they merge to whatever the
  integration target is at their merge time).

## Decisions

### D1 — Branch model: GitLab Flow with a production branch

Feature branches off `dev`; MRs target `dev` (becomes the GitLab default
branch, so MR targeting is automatic). Release = MR `dev` → `main` + tag
on main. Hotfix = branch off main, merge to main, back-merge to dev.
Short-lived `release/x.y` branches are an escape hatch for mid-cycle
stabilization (merge to main AND back to dev), not a standing structure.

Alternatives rejected: (a) full gitflow with cherry-picked release
branches — duplicate SHAs diverge main's history from dev's, breaking the
drift detector's `git log --since -- <path>` model and making release
contents an audit exercise; (b) trunk-only with tags — provides no branch
channel for draft-doc execution, which is half this change's point.

### D2 — Channel mechanism: one list, one env var

`docs/conf.py` reads `PYTYCHE_DOCS_CHANNEL` ∈ {`dev`, `published`}
(default `dev`, so local builds show everything — matching how the owner
reviews drafts today). A single `INTERNAL_DOCS` list in `conf.py` names
the unpublished pages; on `published` the list is appended to
`exclude_patterns`, on `dev` it is not. The pages CI job (main only) sets
`PYTYCHE_DOCS_CHANNEL=published`; every other build is dev-channel.

The orphan-check test validates the PUBLISHED channel (the stricter
contract — every published page reachable), and additionally requires
every `INTERNAL_DOCS` entry to be reachable from the drafts index (D3) so
dev builds pass `-W`'s not-in-any-toctree check. `test_execution_wiring`'s
`nb_execution_excludepatterns == []` pin is untouched — channel exclusion
is sphinx-level, never execution-level: what builds, executes.

### D3 — Draft lifecycle: encoded in the file, not in process memory

A draft doc's state is readable from the artifact itself:

1. **Sketch** — lives in `docs/`, listed in `INTERNAL_DOCS`, reachable
   from a hidden `docs/drafts.md` index (dev channel's toctree home for
   unpublished pages). Code is plain ```` ```python ```` fences: it
   renders for review but does not execute. This is the design-stage
   forcing-function artifact.
2. **In harness** — the fence flip to `{code-cell}` is the single,
   reviewable moment a draft enters the harness. From then on it executes
   on every dev-channel build and `sphinx -W` makes it must-pass. No
   intermediate allowed-to-fail state exists (the backwards-strict-xfail
   trap is recorded history in this repo).
3. **Published** — remove from `INTERNAL_DOCS`, move from the drafts
   index to the real section toctree. Happens in the MR that ships the
   feature the doc describes.

The 2026-06-12 static exclusions (`severity-calibration-decision-framework`,
`synthetic-pre-optimization`) migrate to `INTERNAL_DOCS` + drafts index —
they become dev-channel-visible instead of never-built (note:
`bcf-calibration-at-scale` stays published; its inbound links are live).

### D4 — Runner: docker executor, GPU-enabled, concurrency 1

`gitlab-runner` registered on the dev box with the docker executor and
GPU access (nvidia container toolkit), tag `gpu`, **global concurrency
1** — the never-run-GPU-fits-concurrently rule becomes a runner property
instead of operator discipline. GPU jobs (`docs-build`, `pages`,
`pytest-gpu`) carry `tags: [gpu]` and use the GPU container image
(`containers/Containerfile.gpu` lineage), not `$IMAGE_FULL` (CPU). CPU
jobs stay on shared runners — the box is not a bottleneck for lint/fast
tiers.

Trade-off accepted: CI GPU jobs contend with interactive dev-GPU work.
Concurrency 1 prevents JAX-vs-JAX overlap between CI jobs, but a CI job
can still overlap the owner's local fits; mitigation is operational
(pause the runner during local sweep work — one `gitlab-runner pause`).

### D5 — Jupyter-cache persistence

`nb_execution_mode = "cache"` only pays off if the cache survives between
CI runs. GitLab CI `cache:` entry on the docs jobs, path
`docs/_build/.jupyter_cache`, key `docs-nbcache-$CI_COMMIT_REF_SLUG` with
a fallback key to dev's cache — so a fresh branch inherits the canonical
tutorial's executed state and a docs build costs GPU minutes only when
tutorial cells actually change. Known sharp edge (recorded in Batch 11c):
the cache keys on cell content — repr-surface changes in `src/` don't
invalidate it, so the pages job (release path) supports a
`PYTYCHE_DOCS_FRESH=1` variable that clears the cache for a
fresh-execution build; releases use it.

### D6 — Two-phase landing so v0.2 isn't blocked

Phase 1 (pre-v0.2, no branch changes): register runner → switch
`docs-build` to the GPU image + `tags: [gpu]` + the recorded re-enable
rule → same for `pages` (main only) → CI cache → release v0.2 with pages
live. Phase 2 (post-tag): create `dev` from main, switch GitLab default
branch, protection + pre-push hook + CLAUDE.md. Phase 3: channels (D2) +
lifecycle migration (D3) + docs-tests promoted to blocking. The phases
are independently shippable; v0.2 needs only Phase 1.

### D7 — docs-tests promotion

`allow_failure: true` drops in Phase 3, after the channel-aware orphan
test lands and the frontmatter quoted-date migration (in flight on the
docs-site workstream) is green — promoting a red job is noise, not a gate.

## Key Type Contracts

No `src/pytyche` types change. The contracts here are configuration:

- `PYTYCHE_DOCS_CHANNEL: Literal["dev", "published"]` — read once in
  `conf.py`; unset → `"dev"`. Invalid values raise at config time (loud,
  not defaulted).
- `INTERNAL_DOCS: list[str]` in `conf.py` — full file paths relative to
  `docs/` (no globs), the single source the orphan test mirrors (it
  already execs `conf.py`; it gains the channel dimension).
- CI: GPU jobs = `tags: ["gpu"]` + GPU image; cache key
  `docs-nbcache-$CI_COMMIT_REF_SLUG`; `PYTYCHE_DOCS_FRESH=1` clears the
  notebook cache.

## Risks / Trade-offs

- [Runner shares the dev GPU] → concurrency 1 + operational pause during
  local sweeps; worst case is a queued CI job, never a corrupted fit.
- [Cache-stale tutorial output on release] → D5's fresh-execution
  variable on the pages/release path.
- [Branch switch surprises in-flight MRs] → Phase 2 happens at a quiet
  point right after the v0.2 tag; in-flight branches re-target dev (a
  one-click GitLab operation per MR).
- [`sphinx -W` on dev channel makes EVERY draft a build-blocker] →
  intended (that's the harness), but a broken draft can block unrelated
  MRs' docs-build; mitigation: drafts stay in Sketch state (non-executing
  fences) until their owner is ready for must-pass.
- [Pages build needs every executed tutorial green at release] → that is
  the release gate working as designed; the fresh-execution build is the
  same one the owner reviews.

## Migration Plan

Phase 1 → 2 → 3 per D6. Rollback at any phase: pause/unregister the
runner and restore `when: never` (Phase 1); switch the default branch
back to main (Phase 2); channels are additive config (Phase 3) — revert
the conf.py commit. Nothing in the package itself changes; PyPI artifacts
are unaffected throughout.

## Open Questions

- GitLab default-branch switch timing relative to the in-flight
  `pytyche-docs-site` and `sequential-experiment-api` MRs — owner picks
  the quiet moment (plan: immediately post-v0.2-tag).
- Whether the gpu pytest tier runs per-MR or scheduled-nightly on the
  runner (cost vs latency) — default to per-MR for `tests/test_bcf/
  test_contract.py -m gpu` only, nightly for the full GPU tier; revisit
  after observing runner load.
