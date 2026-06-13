# Tasks: dev-main publishing split

Phases per design D6 — Phase 1 ships v0.2's docs; 2 and 3 follow the tag.
Most groups are infra/config (standalone per the TDD exceptions); the
channel logic and orphan-test changes get test/implementation phasing.

## 1. Phase 1 — GPU runner + pages live (pre-v0.2)

- [x] 1.1 Register the dev box as a GitLab runner — docker executor with
      GPU access (nvidia container toolkit), tag `gpu`, global
      `concurrent = 1`. Verify with a tagged no-op job. (GitLab settings;
      runner `config.toml`; owner at keyboard for the registration token)
      DONE 2026-06-12 as-built (runner `thorium`): the host is ostree +
      podman, not docker — gitlab-runner 19.0.1 binary at
      /usr/local/bin, ROOTLESS systemd user service, docker executor
      pointed at the rootless podman socket
      (unix:///run/user/1001/podman/podman.sock), GPU via the host's
      nvidia CDI; SELinux blocked NVML in job containers, resolved
      runner-scoped with `security_opt = ["label=disable"]` (host policy
      untouched; the system-wide `container_use_devices` boolean is the
      alternative if preferred). concurrent = 1 pinned. GPU smoke:
      `podman run --gpus all ... nvidia-smi -L` → RTX 5000. Verified
      polling; shared-runner jobs confirmed NOT routed to it. The
      tagged no-op verification rides 1.5's first real pipeline.
- [x] 1.2 GPU docs image available to CI — confirm/refresh the CUDA
      container the docs jobs will use (`containers/Containerfile.gpu`
      lineage) with the `[docs]` extra installable on top; record the
      image reference the jobs pin. (containers/, registry)
      DONE 2026-06-12 as-built: the existing Containerfile.gpu is the
      RunPod sweep image (bakes src/, needs a stochtree sibling) — wrong
      shape for CI. NEW `Containerfile.gputest` instead: the test-image
      pattern with jax[cuda12] (CUDA via bundled nvidia pip wheels;
      driver via CDI — no nvidia/cuda base needed) + [docs] toolchain
      baked. Built content-addressed by the new `build-gpu-image` job →
      `$CI_REGISTRY_IMAGE/gputest:<hash>`, dotenv `GPU_IMAGE_FULL`;
      build runs on shared dind (no GPU needed to build).
- [x] 1.3 docs-build runs on branch pipelines — flip `when: never` to the
      recorded re-enable rule, `tags: ["gpu"]`, GPU image, jupyter-cache
      `cache:` entry keyed per-branch with dev fallback.
      (.gitlab-ci.yml)
      DONE 2026-06-12: + `rules: changes:` scoped to docs/src/pyproject/
      CI/Containerfile.gputest (don't hold the concurrency-1 runner for
      unrelated pushes); cache `when: always` (failed builds keep their
      executed cells); fallback key `docs-nbcache-main` (dev doesn't
      exist until Phase 2); `nb_execution_cache_path` pinned in conf.py
      so docs-build and pages share one cache despite different outdirs.
- [x] 1.4 pages publishes from main — same flip restricted to
      `$CI_COMMIT_BRANCH == "main"`, plus `PYTYCHE_DOCS_FRESH=1` support:
      clear the jupyter-cache before sphinx-build when set (the release
      backstop for repr-surface changes the cell-keyed cache can't see).
      (.gitlab-ci.yml)
      DONE 2026-06-12. Until Phase 2, every MR merge hits main, so pages
      runs cache-governed by default; the v0.2 release build sets
      PYTYCHE_DOCS_FRESH=1 as a manual pipeline variable.
- [ ] 1.5 Phase-1 verification — one full pipeline on a throwaway branch:
      docs-build green on the runner (cache cold then warm; warm build
      skips tutorial execution), pages green from main, site live at the
      GitLab Pages URL. Wall-clock both cache states and record them.
      PARTIAL 2026-06-13: branch side verified on the Phase 1 MR itself —
      docs-build GREEN on thorium, COLD = 833s (canonical tutorial
      executed on the RTX 5000 in CI; CPU tutorials from cache). Warm
      number rides the follow-up push; pages-from-main + Pages URL
      remain (post-merge).
      As-built findings (host config lives in
      ~/.config/containers/containers.conf + ~/.gitlab-runner/config.toml):
      (a) podman's docker-compat API IGNORES DeviceRequests (the
      runner's gpus="all") and can't resolve CDI names in Devices — the
      GPU reaches job containers via containers.conf
      `devices = ["nvidia.com/gpu=all"]` (default CDI injection for all
      of this user's containers; CPU jobs pin JAX_PLATFORMS=cpu so it's
      inert there). First docs-build attempt fell back to CPU and blew
      the 900s cell timeout — the failure mode to recognize.
      (b) rootless podman's default pids_limit=2048 kills xdist on a
      32-core box (32 workers x XLA pools -> "can't start new thread");
      raised to 8192.
      (c) pipeline-type determinism: workflow rules now suppress MR
      pipelines (the MR widget was showing a near-empty MR pipeline);
      manual build jobs are web-source-only (bare when:manual matched
      every source and auto-dispatched on API triggers).
      (d) statistical tier on thorium: 1186s, ~75% XLA compilation
      (466s single fixture at n=270) — JAX_COMPILATION_CACHE_DIR now
      persisted via CI cache; measure the warm effect on subsequent
      pipelines.

BOX-ONLY MODE (owner directive 2026-06-12): shared-runner minutes are
exhausted for the month — ALL CI jobs carry `tags: [gpu]` and run on
thorium (serially, concurrency 1); the content-addressed image tags are
pinned as CI variables (`IMAGE_FULL`, `GPU_IMAGE_FULL`) and the dind
image-build jobs are parked `when: manual` (they need shared runners; or
build+push locally via podman and update the pin). ALSO pytest-standard
re-scoped to statistical-only (`-m "statistical and ..."`): it had been
re-running the entire 1185-test fast tier sequentially on top of the 76
statistical tests; the fast tier is pytest-fast's job (xdist) and the
union of the two selections is unchanged. Next month: drop the CPU
jobs' tags to restore shared runners and re-wire the build jobs' dotenv
needs.

Owner notes from the 2026-06-12 merge pipeline (carry into 5.1's
cadence ruling and a possible follow-up change):

- pytest-standard took ~45 min on a shared 2-vCPU runner; the dominant
  costs are XLA compilation (every fit recompiles from scratch) and the
  K=3 sim-loop e2e module fixture. Levers, in expected-value order:
  (1) persist the JAX/XLA compilation cache via the same CI `cache:`
  mechanism as the jupyter-cache; (2) `--durations=50` on a CI run for
  the real ranking; (3) tier split (per-push statistical smoke vs full
  statistical on MR/nightly). Owner flagged distribution/tagging may
  need adjusting once thorium is live — but moving CPU-statistical
  tests onto the GPU box trades against docs-build and calibration
  sweeps on a concurrency-1 machine, so prefer (1)+(2) first.
- GPU pytest tier (group 5.1) deliberately NOT in the Phase 1 MR: the
  contract-file GPU fingerprint measures ~10 min on thorium, and the
  per-push vs per-MR vs nightly cadence is an open owner ruling.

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
