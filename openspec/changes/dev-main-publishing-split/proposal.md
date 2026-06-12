# Proposal: dev-main publishing split

## Why

v0.2 publishes within days, and the published docs site still cannot build in
CI — `docs-build` and `pages` are `when: never` pending the GPU runner that
has been plan-of-record since the canonical tutorial moved to GPU execution.
Separately, "published vs internal" is currently a config property (the
`conf.py exclude_patterns` stopgap) rather than a branch property, and the
doc-driven development flow we are adopting (starting with
`experiment-structures`) needs draft executable docs to run in CI as a
forcing function WITHOUT publishing. One change resolves all three: register
the dev box as the GPU CI runner, split the dev/main publishing channels, and
make draft-doc execution a structural rule instead of a per-change
arrangement.

## What Changes

- **GPU CI runner**: register the dev GPU box as a self-hosted GitLab runner
  (tagged `gpu`, concurrency 1 — the no-concurrent-JAX rule becomes a runner
  property). The `docs-build`, `pages`, and GPU-tier pytest jobs run on it.
- **Activate the docs pipeline**: flip `docs-build` from `when: never` to
  running on branch pushes/MRs (the re-enable rule is already written in the
  job's comments), and `pages` to main-only. Persist the jupyter-cache across
  CI runs so the canonical tutorial re-executes only when its cells change
  (without this, every docs build pays the ~15 min GPU execution).
- **Promote `docs-tests` to blocking** (drop `allow_failure: true`) — the
  phased-rollout promotion that was deferred until the docs pipeline was
  real.
- **Branch model** (owner-discussed 2026-06-12; GitLab-Flow-with-production
  shape, not full gitflow): feature branches off `dev`, MRs target `dev`
  (full CI + dev-channel docs build). A release is an MR `dev` → `main`
  plus a tag on main (the existing tag pipeline publishes PyPI/container;
  pages publishes from main) — main is always a prior state of dev, never a
  cherry-picked reconstruction (cherry-pick transport was considered and
  rejected: duplicate SHAs diverge main's history from dev's, breaking the
  drift detector's `git log` model and making release contents
  audit-by-hand). Short-lived `release/x.y` branches off dev are the
  escape hatch for mid-cycle stabilization (merge to main AND back to
  dev); hotfixes branch off main and back-merge to dev. Branch protection
  on both; `.githooks/pre-push` updated; CLAUDE.md git section updated.
- **Channel-aware docs build**: the build distinguishes a `dev` channel
  (builds EVERYTHING — internal concept drafts and draft tutorials included,
  so their cells execute and `sphinx -W` gates them) from a `published`
  channel (main: curated toctree only). This replaces the static
  `exclude_patterns` stopgap added 2026-06-12 (internal pages move from
  "never built" to "built on dev, unpublished on main"); the orphan-check
  test follows the channel rules.
- **Draft executable-doc lifecycle**: a marked convention (frontmatter or
  location) for docs drafted during a change: reviewed as static artifacts
  until the API they exercise is importable, then must-pass on every dev
  build, then publish-flipped when the change ships. No open-ended
  allowed-to-fail state (the backwards-strict-xfail trap is recorded
  history).
- **v0.2 release prep**: pages live from main before the tag (the tag
  pipeline already builds sdist/wheel and publishes to PyPI; this change
  makes the docs URL real at release time).

## Capabilities

### New Capabilities

- `branch-publishing`: the dev/main channel rules — what builds where, what
  publishes where, the draft-doc lifecycle states and their gates, and the
  channel behavior of the docs test suite.
- `gpu-ci`: the self-hosted GPU runner — registration requirements, which
  jobs are bound to it, the concurrency-1 / no-concurrent-JAX invariant, and
  the jupyter-cache persistence contract.

### Modified Capabilities

<!-- The documentation-site capability is owned by the in-flight
pytyche-docs-site change and is not yet a standing spec; the channel-aware
build rules below coordinate with it rather than delta against it. If
pytyche-docs-site archives before this change, convert the overlap into a
documentation-site delta at sync time. -->

- (none against current standing specs)

## Impact

- `.gitlab-ci.yml`: docs-build/pages rules, runner tags, docs-tests
  promotion, cache config. `containers/` unchanged (the runner uses the dev
  environment's GPU passthrough; the CPU test image keeps serving the
  non-GPU jobs).
- `docs/conf.py`: channel-aware exclude logic replaces the static
  internal-drafts entries in `exclude_patterns`.
- `tests/test_docs/`: orphan check + any channel-aware expectations;
  `test_execution_wiring` unchanged (`nb_execution_excludepatterns` stays
  pinned empty).
- Repo settings (GitLab): branch protection for `dev`, default-branch
  switch for MR targets, runner registration. `.githooks/pre-push`.
- `CLAUDE.md`: git/branch section, docs-build notes (CI now builds docs; the
  "requires a CUDA-capable machine" caveat gains "or the CI runner").
- No `src/pytyche/` changes; no public API changes.
- Dependency note: `pytyche-docs-site` (in flight) owns the docs-site
  capability surface; coordinate at sync time. `experiment-structures`
  (drafted alongside this change) consumes the draft-doc lifecycle and lands
  after this change.

## Documentation Impact

- README.md: update — branch model (MRs target dev), docs build
  instructions gain the channel flag, docs URL becomes load-bearing at v0.2.
- docs/concepts/experiment-tracking.md: unchanged-confirmed — DVC sweep
  pipeline is orthogonal to the publishing split.
- docs/meta (health dashboard): update — drift/polish reporting should state
  which channel it describes if the dashboards diverge between dev and main.
