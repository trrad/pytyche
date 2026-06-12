# Context brief — sequential-experiment-api

Refresh pass applied 2026-06-11 (cross-audit ledger from
`docs/scratch/l1-kickoff-2026-06-11.md` + 13-item owner decision queue,
settled with the owner that day). This file is the decision record;
read it before design.md/tasks.md if you're picking up the change cold.

## Purpose

Publish the L1 sequential adaptive-enrichment surface:
`pt.sequential_experiment(...)` → iterable `SequentialExperiment` with
per-round `Experiment` snapshots, cells (Control/Explore/Optimized),
policies, schedules, the recommendation engine (thin compositions of
the shipped L2 primitives), graduation, sim/real-data generators,
`pt.check_setup()`, the pyproject reshape, and the canonical tutorial
as acceptance criterion. The legacy `target/sequential.py` research
loop is DELETED, not migrated.

## Key decisions (owner, 2026-06-11)

- **D1 — Upstream gates.** All archived: bartz-interface-migration
  (06-06), multi-arm-joint-hurdle-bcf (06-10), pytyche-l2-power-user-api
  (06-11, commit ecc0136). Tasks 1.1/1.2/1.2a ticked with evidence.
- **D2 — target/sequential.py: delete at L1, no shims.** Pre-1.0, no
  external consumers, L2 no-aliases precedent. Consumer scripts
  (`run_sequential_targeting.py`, `run_targeting_sweep.py`,
  `run_dgp_sweep.py`) retire with it after `SweepConfig` /
  `build_generator_config` relocate to the surviving
  `calibration_sweep_v2.py` (task 10.1). Parity smoke 13.2 runs BEFORE
  deletion. Spec consequences carried in this change's `power-loop`,
  `calibration-dashboard`, and `bcf-public-api` deltas.
- **D3 — Calibration track is its own parallel change** (created via
  its own `/opsx:new`; absorbs the `pytyche-calibration-architecture`
  triage). It owns: per-contrast (K ≥ 3) SBC machinery, the artifact
  JSON schema (incl. the open assignment-regime metadata question),
  `Calibration.from_sweep` + registry resolution, the shipped
  `clustered_realistic_v1` artifact (fresh post-migration fit), the
  K ≥ 3 `apply_calibration` lift, the ptau p-curve extension, the
  adaptive-regime SBC-through-the-loop sweep, and
  `calibrate-then-trust.md`. This change ships the engine's
  on-path application, empty registry plumbing, and the
  `SetupReport.calibration_registry` listing. Engine calibration is
  tested at K = 2 with a locally constructed artifact; the K = 3
  tutorial runs uncalibrated until the track delivers. (The drafted
  skip() sentinel was dropped — see D15.)
- **D4 — Tutorial execution mirrors L2.** Build-time execution under
  global `nb_execution_mode="cache"` (remove from
  `nb_execution_excludepatterns` — the drafted off→auto flip is
  obsolete), CPU-pinned stopgap, honest-but-modest sizes (~2k-scale
  rounds, calibrated at apply). The "≤5 min CPU standard tier" target
  is DROPPED. Colab companion carries GPU-scale 10k/20k/40k. GPU CI
  runner is post-L1 plan of record. **SUPERSEDED IN PART by D20** —
  cache-mode build-time execution stands; the CPU pin and ~2k sizes do
  not.
- **D5 — Graduation runs on raw probabilities in v0.2**, documented
  (rule docstring + tutorial). Intervals-only calibration scope;
  p-curve lands via the calibration track with no API change here.
- **D6 — CellObservation CIs are 80%**, matching the pinned
  library-wide convention (`lift_ci`/`gate_ci`); drafted 90% was drift.
- **D7 — `GraduationCandidate.latest_recommendation`** (renamed from
  drafted `latest_monitoring`, matching the RecommendationSummary
  type-rename rationale).
- **D8 — `hypothesized_segments` dropped from the v0.2 constructor.**
  Follow-up change builds on the declared level-partition design in the
  archived L2 design.md. The stale "ships with the L1 surface" pointer
  in the `l2-analysis-primitives` standing spec is fixed by this
  change's MODIFIED delta.
- **D9 — Fit-time `calibration=` kwarg is WIRED, not deleted** — owner
  ruling on one-correct-path: multiple API doors onto the same
  underlying function are fine; what's forbidden is parallel
  implementations. The kwarg delegates to post-fit `apply_calibration`
  (equivalence test pins identical sample arrays). NotImplementedError
  guard removed.
- **D10 — `DecisionThresholds` moves to `pytyche.contracts` inside L1**
  (task 1.4, early; no compatibility alias). Rest of the
  `compare.variants` fold stays a post-L1 cleanup.
- **D11 — bartz release engineering explicitly deferred.** The
  pyproject reshape lands (jax-CPU/bartz/numpyro move to base deps) but
  makes NO install-from-PyPI claim; the editable fork lacks a
  publishable bartz (`UniqueQuantileBinner`). Release-prep follow-up.
- **D12 — Stale active changes wait.** `pytyche-calibration-architecture`
  is triaged into the calibration track's kickoff; `pytyche-docs-site`,
  `gpu-hurdle-parallel-lml`, `hurdle-bcf-nonlocal-mh-moves`,
  `hurdle-bcf-topology-diagnostics` go to a later bulk-archive pass.
- **D13 — Adaptive-regime coverage is the calibration track's gate**
  (SBC THROUGH the L1 loop: multi-round, cells, K = 3, per-round
  coverage + graduation error rates vs the fixed-regime R(p) envelope).
  L1's task 13.2 is only a small-n decision-quality parity smoke vs the
  legacy loop. The sim adapter records realized propensities NOW
  (reserved columns; estimators ignore them) so the remedy path is
  cheap if the sweep ever shows degradation — see the
  adaptive-assignment statistics review in the kickoff doc.
- **D15 — No skip sentinel: the no-calibration choice is `None`
  (owner, 2026-06-11, mid-§4).** Owner challenged the drafted
  `Calibration.skip()` design ("is it not just settable to None?").
  Ruling: `calibration: Calibration | None = None` at BOTH the fit
  boundary and the L1 constructor; engine warn-once + uncalibrated
  label attach to None; `apply_calibration(None)` raises a clean
  TypeError (one enforcement point). The sentinel's
  forward-compatibility argument dissolves because a future
  auto-default flips to a NEW value while explicit None keeps meaning
  uncalibrated. Deltas/design/proposal/tutorial/stub amended pre-sync
  same day.
- **D14 — GPU install pattern re-confirmed: [gpu] extra (2026-06-11,
  mid-Batch-3).** Owner questioned the extra twice ("thought GPU was the
  default path"; "PyMC etc. don't have this weird [gpu] path"). Resolved
  after a pattern discussion: install-time hardware detection isn't
  expressible in pip/uv metadata (PEP 508 has no GPU marker); PyMC-style
  "no GPU metadata" just delegates the same `jax[cuda12]` command to
  backend docs; PyTorch-style CUDA-default-on-Linux
  (`jax[cuda12]; sys_platform=='linux'`) costs ~2-3 GB nvidia wheels on
  every Linux install/CI. Owner picked "Keep [gpu] extra (locked
  decision)" — GPU is the default *documented path* (`uv add
  'pytyche[gpu]'` leads everywhere), CPU is the *packaging floor*;
  runtime steering via check_setup + warn-once. Do not re-litigate at
  doc-writing time.
- **D16 — NextRoundPlan carries the round's PolicyTreeResult (owner,
  2026-06-12, §7 Phase A).** "Obviously the next round plan needs to
  contain the information about what the optimized cell in the plan
  is." The Optimized cell's TreePolicy carries only the raw sklearn
  tree + allocation map (enough to route); the full `PolicyTreeResult`
  (segments, population shares, stability scores) is what the loop's
  three consumers need — the 6.6 truth wire
  (`evaluate_against_truth(tree, truth)`), the `d_tau` input to
  `next_fit_num_trees_tau`, and the loop delta's
  `next_recommendation.tree` scenario. Field is
  `tree: PolicyTreeResult | None = None` — `None` ONLY on the round-0
  cold-start plan (no fit exists yet); engine-emitted plans always
  carry it. Avoids a duplicate 50-bootstrap tree refit per round.
- **D17 — Cell membership travels via a reserved `cell` column (owner,
  2026-06-12, §7 Phase A).** The generator writes each visitor's
  allocated cell id into a `cell` column of the visitors frame — same
  pattern as the reserved propensity columns. Not derivable post hoc
  (an Explore-cell visitor can draw control), so it must be recorded
  at generation time. The extraction adapter excludes `cell` from the
  feature matrix (else pt.fit one-hots the label into X — silent
  covariate leak); the loop raises a clean ValueError when the column
  is absent; real-data operators are documented to record it (8.3).
  Cells are NEW with L1 — nothing pre-existing carried this.
- **§7 test seam (owner-approved 2026-06-12):** fast-tier state-machine
  tests monkeypatch `SequentialExperiment._fit_round` with a
  builder-backed fake constructed FROM the loop's actual cumulative
  data (row-count invariants stay honest); real-fit coverage is one
  tiny K=2 two-round statistical-tier E2E + the 4.4 calibration
  scenarios; the K=3 E2E defers to §8 where the real adapter exists.
- **D18 — The shipped sim adapter is K ≥ 3 only (owner, 2026-06-12,
  §8 Phase A).** `assign_and_observe`'s external `treatment_assignment`
  hook exists only for multi-arm truth; K = 2 templates take the
  bit-identical-pinned PAIRED path and the hook raises there by design
  (core.py:1712). Extending it would be generator-core surgery, which
  this change's cross-change constraint forbids. The adapter raises a
  clear error at K = 2 pointing at K ≥ 3 or a custom generator; K = 2
  loop usage stays fully supported via custom/real-data generators
  (§7's E2E is the proof). Loop-delta K = 2 propensity clause amended.
- **D19 — Adapter API is the one-call template form (owner,
  2026-06-12, §8 Phase A):** `pt.simulated_experiment_generator(
  template='clustered_realistic', metric='revenue_per_visitor',
  effect_scale=0.3, K=3, seed=42, **template_kwargs) -> Generator`.
  This IS the tutorial's generator-construction cell shape (owner
  approved the preview verbatim).
- **Generator truth MUST be round-concat-ordered (§8 reviewer
  CRITICAL, fixed 2026-06-12).** `build_bundle` emits truth in
  GENERATION order; `assign_and_observe` partitions observed rows by
  arm — a generator that assigns after sampling must permute its
  per-visitor truth arrays through the arm partition or every
  downstream `truth_comparison` silently scores other visitors'
  potential outcomes (reviewer probe: 393/400 rows mislabeled; all
  type/range pins still passed). Now a Generator-contract requirement
  in the loop delta; the adapter permutes via `_permute_truth`; pinned
  content-wise by the severity-degenerate test (revenue ==
  m_per_visitor[realized arm] row-for-row). Custom sim generators
  carry the same obligation — it rides the Generator alias docstring.
- **D20 — The tutorial executes on GPU at semi-real scale (owner,
  2026-06-12, §9 Phase A; supersedes D4's CPU pin + ~2k sizes).**
  "We should run actual gpu fits on semi-real sized data. With those
  time budgets we can run like 50k, 100k, 200k on gpu. The forced cpu
  constraint should not be something we design around — we will just
  set up this machine as a gpu ci runner as needed / ship the
  artifacts, and skip the doc build in CI until we have the runner
  setup." Rationale in the owner's words: "the whole point of the lib
  is that you can do realistic experiment sized fits on consumer
  hardware in ~10 minutes" — the tutorial IS that demo; tiny
  CPU-pinned rounds would misrepresent the product. Consequences:
  exact sizes calibrated by a GPU measurement at ~50k→100k→200k
  (cumulative 350k; watch peak GPU memory); docs build locally on the
  dev GPU (tailscale review flow unchanged); `.gitlab-ci.yml`
  docs-build + pages jobs get skipped/disabled until the local GPU
  runner exists (docs-tests stays — it never executes {code-cell}
  tutorials); the existing CPU-pinned tutorials pin in-cell and are
  untouched (L2 doc-polish scope). The CPU 9.1 measurement (1k/2k/4k →
  244/276/363s, SHIP arc at seed 42) stays recorded as the CPU-path
  characterization, not the build budget. GPU CI runner moves from
  post-L1 to as-needed.
- **D21 — Adapter gains `treatment_names=` (owner, 2026-06-12).**
  Optional kwarg on `simulated_experiment_generator`; renames the
  bundle's variants post-generation (truth arrays are positional —
  safe); K unique names validated; keeps the tutorial's PM-facing
  `control/low_promo/free_ship` story. One-kwarg reopening of the
  D19-locked signature — amend the loop delta's adapter requirement in
  the same batch that implements it.
- **D22 — Progress/verbosity design approved (owner, 2026-06-12,
  9a.3).** `progress: bool = False` on `fit_hurdle_bcf` and
  `sequential_experiment`/constructor ONLY (continuous/binary run
  inside `lax.while_loop` — no honest hook; pt.fit deferred). Default
  SILENT: all four unconditional print sites gated (model.py GFR
  banners, gfr.py per-sweep lines, cpu_gfr.py chain lines,
  convergence.py `[i/N]` chunk lines). `progress=True` renders tqdm
  (GFR sweeps, MCMC burnin+sampling chunks with R-hat/sigma2 postfix,
  a per-round banner in the loop). tqdm becomes a BASE dependency
  (already transitive in the env). Honest timing lands regardless of
  the flag: `jax.block_until_ready` before timestamping — the recorded
  `gfr_sweep_times` currently log 0.0s for sweeps 2+ (async-dispatch
  artifact, observed live 2026-06-12). Spec cost: amend the two
  signature requirements (loop delta constructor; bcf-public-api
  fit_hurdle_bcf) + the two signature-snapshot contract tests.
- **D23 — 9a.3 repr design approved (owner, 2026-06-12).** Text
  `__repr__` + `_repr_html_` on Experiment (round dashboard: header,
  cell-observation scoreboard, truth one-liner; never dumps the
  posterior), NextRoundPlan, CellObservation, GraduationCandidate,
  SetupReport (repr renders the same content check_setup prints, per
  the delta's same-content clause). AnalysisResult already renders
  segments (L2). Contract tests content-not-format: key fields
  present, no array dumps, HTML root tag, determinism; fast tier via
  the loop builders.
- **§8 TreePolicy routing encoding (Phase A resolution):** sklearn
  trees route positionally, and `PolicyTreeResult`/`TreePolicy` carry
  no feature names — the adapter derives the training encoding via
  `extract_fit_arrays(plan.tree.observed).feature_names` (the one
  encoding source of truth) and encodes the fresh round's features
  with the same get_dummies recipe reindexed to those names (missing
  dummies → 0, novel categories dropped — unseen by the tree).
  Policy-routed cells therefore REQUIRE `plan.tree` non-None (loud
  error otherwise); per-visitor assignment goes through
  `policy.assign(encoded_row, rng)` exactly as the delta pins (no
  vectorized parallel assignment path); the propensity blend may
  vectorize the leaf lookup (arithmetic, not assignment).
- **D26 (2026-06-12): canonical tutorial HELD at `drafting`** (closes
  9.6/14.6 as a deliberate hold, not a pending bump). Owner rationale:
  tutorial changes are expected "following: experiment-structures impl
  (change specs not reviewed yet, just drafted)" — that change plus
  dev-main-publishing-split were drafted in the owner's concurrent
  session. The page went through three live owner-review iterations
  this change; the hold is about anticipated churn, and drift staying
  warn-only at drafting is the right posture through it. Same-day
  companion ruling: no permanent "asserts the code stays deleted" test
  suites — deletion-gate tests run red-first as scaffolding, then
  retire (the archive-time sweep is the durable backstop).

## Cross-change constraints

- **Calibration-track boundary (one-directional).** Nothing here blocks
  on the track. Do NOT implement from_sweep, the JSON schema, K ≥ 3
  apply_calibration, or any SBC sweep machinery in this change. The
  `l2-analysis-primitives` standing requirement "K ≥ 3 analysis
  primitives share one best-arm rule" still says the lift "lands with
  the sequential-experiment-api calibration-artifact work" — that
  pointer goes stale with D3 and is FIXED BY THE CALIBRATION TRACK's
  delta, not ours (avoid delta collision on that requirement).
- **Deletion sequencing.** 13.2 parity smoke → then 10.2 deletion.
  `bcf-public-api` GPUBCFConfig requirement prose still narrates the
  pre-L1 loop's opt-out in past-rationale tense — acceptable; sync-time
  tense rules may touch it, no delta needed.
- **Fingerprint cadence.** Name-surface/docs/wiring tasks provably
  can't move numerics — state which case applies when ticking. The
  GPU fingerprint re-run boundary is the engine/state-machine sections
  (§6/§7) and the fit-kwarg wiring (4.2: the equivalence test IS the
  guarantee; apply_calibration attaches, never transforms arrays).
- **Sim adapter is the only generator-surface work.** It drives
  `assign_and_observe(treatment_assignment=...)` (hook shipped by
  multi-arm) — do not add new generator-core paths.
- **K = 2-tested calibration wiring.** The engine's calibration tests
  construct artifacts via `LayeredCalibrationCorrection.from_directory`
  over a small local sweep's corrections + regime metadata. No shipped
  artifact exists during this change.
- **Tutorial review flow.** Owner reviews via tailscale-served built
  HTML; `last-human-review` + review-state transitions are the OWNER's;
  hold-at-drafting is valid.
- **Fit tests run with `PYTYCHE_SUPPRESS_GPU_WARNING=1`** (set
  suite-wide in tests/conftest.py since Batch 3). Tests of the warn
  behavior itself un-suppress via `monkeypatch.delenv` + reset
  `pytyche.setup._warned`; the hook consumes its one device probe on
  first call regardless of outcome. The warning class is
  `NoCudaWarning(UserWarning)` — pin category/once-semantics, never
  message text. §7 wired `_fit_round` transitively (it calls
  fit_hurdle_bcf); the loop path is pinned in test_sequential_e2e.py.
- **GPU docs builds: the sphinx process must not preallocate the
  device (learned 2026-06-12, first executed-tutorial build).** Autodoc
  imports reach modules with import-time `jnp` constants
  (`bcf/diagnostics/topology.py` P_LO/P_HI, `bcf/hurdle/step.py`
  `_DEFAULT_MIN_SAMPLES_LEAF`, `research/partial_pool.py`) — creating a
  JAX scalar initializes the backend, and under JAX's default 75%
  preallocation the SPHINX process grabbed ~12 GiB, starving the
  executed-tutorial kernel (its round-2 fit died
  CUDA_ERROR_OUT_OF_MEMORY even though actual usage is ~2.3 GiB).
  Fix encoded in `docs/conf.py`:
  `os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")` —
  inherited by the kernel; both processes then allocate on demand and
  coexist (plus whatever else holds the card — a resident llama-server
  holds ~1.5 GiB on this machine). FOLLOW-UP CANDIDATE (post-L1):
  make the import-time jnp constants lazy/host-side so importing
  pytyche modules never initializes an accelerator — numerics-adjacent
  (dtype/tracing), needs its own fingerprint run.
  TWO MORE TRAPS from the same incident: (1) myst-nb stores a FAILED
  notebook execution in the build cache (an `nbproject` row carrying a
  traceback in `docs/_build/.jupyter_cache/global.db`) and subsequent
  builds silently re-render the failed page — exit 0, no warning,
  traceback embedded in the published HTML. After any failed
  executed-tutorial build: delete that row AND touch the .md (sphinx's
  doctree cache otherwise skips re-reading an unchanged source, so the
  cleared record never re-stages). The cache also keys on CELL CONTENT
  only — a LIBRARY-side repr/output change with unchanged cells reuses
  the old cached outputs silently; clear the `nbcache` rows too when
  the rendering surface changes. And verification of a built tutorial
  is VISUAL: playwright element screenshots of every `div.cell_output`
  at the owner's viewport (portrait 1200px), read as images — the
  notebook-JSON dump catches errors/warnings but not layout (owner
  caught wrapping/headers/missing-grid the JSON pass scored clean). (2) GPU fits are not
  bit-reproducible across runs at a fixed seed (scatter-add atomics):
  the same seed-42 round 0 printed P(lift>0)=0.93 in one run and 0.92
  in another. Tutorial prose must not pin exact decimals; design.md's
  "seed-pinned narrative claims" future direction is approximate-only
  on GPU.
- **Worktree dispatch on this repo needs the PYTHONPATH recipe.**
  `vendor/bartz` is a git SUBMODULE — `git worktree add` leaves it
  unpopulated, so `uv sync`/`uv run` FAIL inside worktrees (the §6
  mystery error, now explained). Working recipe (proven in §7's
  dispatch): the main venv's pytyche editable install is a plain-path
  .pth, so from the worktree run
  `JAX_PLATFORMS=cpu PYTHONPATH="$PWD/src" uv run --project
  /var/home/tim/projects/pytyche --no-sync python -m pytest ...` —
  PYTHONPATH precedes the .pth and the worktree's src wins. Have the
  agent verify `pytyche.__file__` points at the worktree first. Also:
  the harness may create the worktree from a STALE base — the agent
  must `git merge --ff-only` to the dispatch commit before starting.
- **`SequentialExperiment._fit_round(self, cumulative, round_idx) ->
  AnalysisResult` is the documented test seam** (owner-approved):
  fast-tier loop tests monkeypatch it with
  `tests/test_experiment/_loop_builders.fake_fit_round`, which builds
  a crafted posterior FROM the loop's actual cumulative data (sign-
  flipping draw offsets keep the default graduation rule quiet; the
  revenue→CATE pattern makes truth-alignment errors show as
  cate_rmse > 0). The e2e suite spies on
  `pytyche.experiment.sequential.fit_hurdle_bcf` (module-level import
  by name is load-bearing). Future loop changes must keep both seams.

## Owner notes (non-blocking, shape future wording)

- **D25 — v0.2 ships the three-cell structure as-is (owner,
  2026-06-12); the allocation-structure critique is recorded follow-up
  direction.** The owner's analysis (parallel design-note session):
  under Thompson-within-Optimized the 3-cell layout is a historical
  blend — Explore ≈ redundant with the ε floor (model-independence is
  its surviving job), cold start ≈ ad-hoc flat-prior Thompson; a
  one-cell batched-Thompson series or first-class challenger cells
  are the candidate directions, and Thompson is calibration-sensitive
  in a way v0.2 can't mitigate (intervals-only artifact vs
  probability-consuming allocation — the demo's rapid concentration
  is partly overconfidence). Platform framing: stable segment
  discovery is the product (BCF tree → segment registry in a separate
  loop); allocation is the instrument. Full entries in the post-L2
  ledger; the owner's allocation design note is canonical. This
  change's specs/tutorial keep teaching the shipped 3-cell behavior —
  correct for v0.2.

- **D24 — Colab companion (9a.2) spun off to its own follow-up, gated
  on installability (owner, 2026-06-12).** "I can upload the collab
  artifact manually if needed for now — but think we need to find a
  way to actually install as-is first, so might make sense to spin
  that off to a separate follow up." The gate is the D11-deferred
  bartz release engineering: a Colab kernel can't pip-install pytyche
  while bartz is an unpublished editable fork. Filed in the post-L2
  follow-ups ledger with full scope (export, hosting, Colab link,
  ipywidgets decision). The tutorial's Colab note is REMOVED until the
  follow-up lands; 9.5's remaining TODO dies with it.
- **Presentation direction (owner re-review, 2026-06-12):** dashboard
  tables must look pandas-grade in notebooks/pages — render `_repr_html_`
  through pandas `to_html` (the `dataframe` CSS class inherits
  Jupyter/Colab/sphinx styling); never hand-rolled bare `<table>`.
  Tutorial prose: minimal preamble, get to the action fast; the old
  "At the end you have" list was inherited pre-L2 boilerplate. The
  ipywidgets-for-tqdm decision is DEFERRED until the owner can see the
  live notebook (Colab companion, 9a.2) — bars don't render in executed
  pages at all, so there's nothing to judge from the docs build.

- **Observational-inference boundary is current-API, not paradigm
  (owner, 2026-06-11).** The shipped 2.12 scope notes ("use
  econml/DoubleML") are accurate for now and stay as written, but the
  library is set up to support observational settings long-term — just
  not via the sequential-experiment API today. The §7
  `pt.sequential_experiment` docstring (2.12 site a) and future doc
  passes should scope the boundary to this API ("this surface assumes
  designed assignment"), not assert a permanent paradigm boundary.

## Open items deliberately left open

- `SetupReport.recommended_install` exact copy (write at apply).
- Exact build-time round sizes (9.1 calibrates empirically).
- §9.5 decision-theoretic surfacing (EVOMR / arm_best_probabilities
  through `Experiment`/prose) — flagged in design.md "Pending
  decisions"; cheap to fold into 6.10/7.6 if the tutorial wants it.
- DiscoveredSegment contract review (design.md pending item) — not
  blocking; segment fields the tutorial prints are pinned by
  `l2-result-types`.
