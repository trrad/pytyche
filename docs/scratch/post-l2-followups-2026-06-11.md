# Post-L2 follow-ups ledger (2026-06-11)

Consolidated at the close of `pytyche-l2-power-user-api` (verify ✓ sync ✓
validate ✓; archive pending owner). Items that land in
`sequential-experiment-api` are recorded in its design.md "Handoff from
pytyche-l2-power-user-api" section (a)–(h) and are only summarized here;
everything else has no other durable home — this file is it.

## In the seq-exp-api handoff (a)–(h) — recorded in their design.md

- (a) calibration tutorial authored fresh in `calibrate-then-trust.md` once
  per-contrast (K≥3) calibration ships e2e
- (b) `Calibration.from_sweep`/`skip` constructors + registry; v0.2
  correction scope is INTERVALS ONLY — L1 extends the artifact with the
  ptau p-curve so probabilities/expected losses calibrate too
- (c) `Experiment.latest_monitoring` field-name question (`latest_recommendation`?)
- (d) `hypothesized_segments` on the declared level-partition design
  (L2 design.md §"hypothesized_segments dropped from L2 analyze")
- (e) L1 tutorial GIF asset + un-excluding that tutorial from docs execution
- (f) interactive-UX bundle: `_repr_html_` + tqdm-style MCMC progress +
  honest GFR phase timing (current prints measure async dispatch only)
- (g) Colab companion notebook at real GPU scale (tutorial's Colab link is
  a literal `TODO` until then); GPU CI runner may take over executed builds
- (h) viz polish pass — policy-tree rendering especially (owner review
  2026-06-11); L2 docs held at `drafting` partly on this

Also in seq-exp-api's own scope (their proposal/specs, not handoff):
`pt.check_setup`/`SetupReport`; `ExpectedLossRule`; surfacing
EVOMR/arm-probabilities on `Experiment`; the PM-facing hypothesis-declared
segmentation convenience. Custom decision-rule helpers beyond
`ExpectedLossRule` (value-of-information, cost-aware harm threshold) are
explicitly follow-up beyond even that change.

## Post-archive code cleanups (small standalone changes)

- **`compare.variants` fold**: relocate `DecisionThresholds` to
  `pytyche.contracts` now (dependency points the wrong way); deprecate-and-
  fold the module once L1 lands and nothing routes through the legacy path.
  Folding also retires the documented `probability_better`/`probability_harmful`
  semantics tension (legacy = relative effect; new producer = absolute
  metric-native; new is the pinned one).
- **`target/sequential.py` dies at L1** — standing note: no feature work
  there; delete in the L1 change rather than migrate. Its
  `SimulationResult` missing docstring is the sole docstring-coverage gap
  (84/85); trivial to fix anytime.
- **Repo-wide dead-code pass** (vulture/grep session): rename-era helpers,
  never-consumed test constants (3a.10 found two by accident), `research/`
  candidates that stopped earning their diagnostic keep.
- **`run-tests.sh gpu` container tier** is stale (dev image with GPU
  passthrough is current practice) — retire it or rebuild it when the GPU
  CI runner lands.

## Deferred-by-design code shape (considered, not scheduled)

- **Scalar→MV kernel unification** (multi-arm archive directive): a later
  change deletes the K=2 binary fast path (count-precompute etc.);
  fingerprint tests are deliberately phrased at the 1e-3 spec tolerance and
  do NOT lock that path's existence. The `bcf/hurdle` module-layout
  consolidation (compose.py/model.py now host only private cores) and the
  K≥3 `per_leaf_gamma` NG-path question should ride that change.
  The mu-vs-tau record lives in the archived multi-arm design
  (`openspec/changes/archive/2026-06-10-multi-arm-joint-hurdle-bcf/design.md`):
  the **mu forest is scalar at every K** (basis `ones(n)`; dispatch on
  `basis.ndim`) so unification is a TAU-forest-only question; the
  count-precompute dies under contrast coding because per-leaf `sum_h2`
  depends on the leaf's arm mix, not its count; the structure-only
  `sum_h2` hoist is a profile-driven follow-up gated on the K=10
  characterization; Stage-2 severity precision stays scalar (NIW draw
  considered and dropped); the NG successor is a separate variance
  forest (api-design-notes §9.12).
- **Result-type method-delegate duplication** (~6 lazy delegates × 3
  classes in `bcf/config.py`): mixin when it clears the three-uses bar.
  Splitting `config.py` (~1,100 lines: config + three result types +
  delegates) is pure motion — considered "no" unless something else has to
  touch it.
- **`_OnePointDraws` non-frozen adapter wart**: `_HasCateDraws` demands a
  writable attribute; tightening the protocol would clean it.
- **Propensity plumbing**: reserved columns (`propensity`,
  `propensity_1..`) are spec-pinned and excluded from X, but estimators
  treat the parameter as reserved/unused, and the K≥3 forwarded placeholder
  (constant 1/K) is deliberately UNPINNED. Real propensity consumption is
  future estimator work for adaptively-collected data.

## Calibration / sweep cadence

- Post-migration sweeps (`calibration_sweep_v2.py` through the public
  observed-based fit) are statistically equivalent but NOT bit-identical to
  pre-migration archives (row-order change). Consequences:
  - the next **cheap SBC sweep** (100 seeds × 3–4 DGPs, ~1–2 GPU-hr)
    re-baselines the R(p) regression reference — due as the standard
    after-significant-change check;
  - the **`from_sweep` registry artifact** must be produced fresh from a
    post-migration run, not lifted from an old sweep;
  - the **1000-seed publication sweep** remains the final-commit artifact.

## Performance (standalone, no behavior change → can skip OpenSpec)

- CPU pays ~8× the GPU per-sweep MCMC floor AND vmapped chains serialize
  (bench-confirmed from `runs/` aggregates; GPU floor ≈0.15s/sweep, flat
  below n≈50k). Kernel profiling only if CPU cost ever matters beyond docs.
- JAX persistent compile cache would cut fresh docs-build cost (the
  jupyter-cache already makes cached rebuilds free).

## Docs debt

- L2 docs (`working-with-the-posterior`, `result-objects`, `glossary`) held
  at `drafting` per owner (2026-06-11) pending a polish pass — viz polish
  (h) and the calibration tutorial (a) are the named gaps.
- 14 drafting-tier docs are drift-flagged (warn-only): `quickstart`,
  `installation`, `first-hurdle-bcf-fit`, `overview`, etc. likely show
  pre-L2 API in places. Doc-review cadence; non-blocking but real.
- **Local GPU GitLab CI runner is PLAN OF RECORD, post-L1** (owner
  2026-06-11): the tutorials' `JAX_PLATFORMS=cpu` pin is a disliked
  stopgap, and the free-plan CI minutes are running out. The runner
  decision also settles the `run-tests.sh gpu` container-tier
  retire-or-rebuild question and may take over executed docs builds
  (seq-exp-api handoff (g)).
- How-to quadrant is stubs: `build-your-own-decision-rule`,
  `single-round-analysis`, `apply-shipped-correction` — fill alongside
  L1/calibration work (recipe forms of the tutorials).

## Spun off from seq-exp-api at apply (owner rulings, 2026-06-12)

- **Colab companion notebook (handoff (g)) → own follow-up, gated on
  installability.** Owner: the artifact can be uploaded manually
  interim, "but think we need to find a way to actually install as-is
  first". The real gate is the D11-deferred bartz release engineering —
  a Colab kernel cannot `pip install` pytyche while bartz is an
  unpublished editable fork. Scope when picked up: publishable bartz
  (or vendoring decision), the jupytext MyST→ipynb export, hosting
  (Colab opens GitHub/Drive, not GitLab), the tutorial's Colab link,
  and the ipywidgets-as-notebook-dependency decision (owner wants to
  judge progress bars in a LIVE notebook — they don't render in
  executed pages).
- **Import-time jnp constants initialize the accelerator** (found when
  sphinx's autodoc imports preallocated the GPU and starved the
  executed-tutorial kernel): make `bcf/diagnostics/topology.py` P_LO/
  P_HI, `bcf/hurdle/step.py` `_DEFAULT_MIN_SAMPLES_LEAF`, and
  `research/partial_pool.py` module-level jit/constants lazy or
  host-side. Numerics-adjacent (dtype/tracing) — needs its own
  fingerprint run. Interim mitigation shipped in docs/conf.py
  (`XLA_PYTHON_CLIENT_PREALLOCATE=false`).
- **first-hurdle-bcf-fit.md teaches the DEAD raw-array
  `fit_hurdle_bcf(X, Z, ...)` signature** behind a backwards
  strict-xfail (`_XFAIL_DOCS` says "waiting on L2" but L2 landed and
  REMOVED that signature — the gate only fires when the doc starts
  passing, so nothing forced the rewrite). Rewrite to the
  observed-based surface; rides the L2 doc-polish pass.
- **Allocation/structure direction (owner discussion, 2026-06-12;
  canonical home = the owner's allocation design note, drafted in a
  parallel session).** Under Thompson-within-Optimized, the 3-cell
  layout is a historical blend (cells were designed for a
  deterministic argmax policy): Explore is nearly redundant with the
  ε-clip floor (its surviving job is model-independence, not
  identification), and the cold start is ad-hoc flat-prior Thompson.
  Direction candidates: one-cell batched Thompson with floors as
  allocation constraints and prior-informed round 0; or first-class
  challenger-cell structures (deployable-policy scoreboard, EVOMR
  sizing, scoreboard-level graduation, drop = no-cell-carries-arm).
  Platform context: the system targets STABLE SEGMENT DISCOVERY —
  the BCF tree often drives a segment registry in a separate loop;
  segments are the product, allocation is the instrument (ties to the
  DiscoveredSegment-contract / segment-repository v1+ pending item).
- **Thompson is calibration-sensitive and v0.2 cannot mitigate it:**
  Thompson weights are per-draw win PROBABILITIES; the v0.2 artifact
  corrects INTERVALS only (D5) — so allocation consumes exactly the
  uncorrected quantity, and overconfidence feeds back (early
  concentration → starved arms → uncorrectable posterior). The
  calibration track's SBC-through-the-loop sweep (D13) should measure
  allocation-concentration rates + regret under calibrated vs
  uncalibrated posteriors, not just coverage + graduation error.
- **K=2 legacy-path unification — gated on K≥3 calibration landing
  first (owner, 2026-06-12).** The K=2 fit rides the paired
  bit-identical sampling path with channel arrays (p0/p1 × sev0/sev1)
  while K≥3 rides the multivariate (n, S, K) path; downstream code
  carries the duality everywhere (realized-arm draws, adapter D18
  K≥3-only restriction, regime metadata). Unifying K=2 onto the
  multivariate path (or retiring the paired path) is blocked on the
  calibration track delivering K≥3 artifacts — today calibration
  validation is K=2-pinned, so the paired path is the only calibrated
  regime and must stay bit-identical until then.
- **Structure-comparison sims: two hardcoded-triple blockers, not
  one.** The design note records that only `recommend()`'s hardcoded
  Control/Explore/Optimized triple stands between the engine and all
  structures — there is a second: `compute_cell_observations` REQUIRES
  a cell with id 'control' (the lift reference; loud ValueError) and
  the loop calls it every round, so parameterization (0)'s single
  thompson cell crashes the scoreboard even though `advance(cells=…)`
  accepts the plan. The sim harness must either carry a vestigial
  control cell, or the scoreboard's reference assumption moves into
  the structure strategy with everything else. Otherwise the shipped
  loop + D19 adapter + TruthComparison (cate_rmse / policy_accuracy /
  rpv-trio regret per round) is already the instrument the
  empirical program needs — including the late-emerging-split probe
  via the generators grammar.

## uniplot is an undeclared dependency of the raw-BCF sweep family (found at L1 verify, 2026-06-12)

`scripts/run_bcf_diagnostics.py:28` and `scripts/run_hte_calibration.py:24`
import `uniplot` module-top, but it has never been in `pyproject.toml` — so
`python scripts/run_bcf_sweep.py --help` (a power-loop standing-spec
scenario: "Canonical scripts exist and are executable") crashes in any
clean environment. Pre-existing; unrelated to the L1 change (family
untouched). Fix options for the owner: add `uniplot` to the dev group, or
lazy-import it behind the terminal-rendering path so `--help` works
without it.
