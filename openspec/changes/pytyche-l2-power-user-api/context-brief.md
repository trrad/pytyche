# Context Brief: pytyche-l2-power-user-api

## Purpose

Publish the L2 power-user analysis surface: the analysis primitives the L1
sequential engine composes (`sequential-experiment-api`, lands after this)
become public methods on the posterior result types. Plus: `pt.fit`
auto-select, hurdle-fit unification under a `pooling` kwarg, result-type
renames (drop `GPU`), stash-observed-on-posterior, the observed→arrays
extraction adapter, `pt.viz.*`, and the supporting docs/reference surface.
Forcing-function docs (both drafted): `docs/concepts/result-objects.md`,
`docs/tutorials/working-with-the-posterior.md`.

## Key Decisions (design.md is the authority; these are the load-bearing ones)

- **D1: Method-canonical, functions delegate.** Methods on result types own the
  implementations (`posterior.analyze()`, `.fit_policy_tree()`, ...); top-level
  `pt.*` wrappers are thin delegates. Polymorphism = plain method dispatch, no
  singledispatch registries. Only `pt.analyze(data)` is polymorphic
  (ObservedExperimentData → fit+analyze; posterior → delegate). Other wrappers
  are posterior-only and raise TypeError on observed data (no implicit re-fit).
- **D2: Hurdle unification.** `fit_hurdle_bcf(observed, *, pooling="joint"|"independent")`
  folds prior `fit_joint_hurdle_bcf` (→ `_fit_joint_hurdle_bcf`, default) and prior
  compose.py `fit_hurdle_bcf` (→ `_fit_independent_hurdle_bcf`). `HurdleBCFResult`
  gains `pooling` field (no default). `pooling="independent"` is K=2-only
  (NotImplementedError at K≥3). Top-level `fit_joint_hurdle_bcf` removed;
  `__getattr__` ImportError pointing at `fit_hurdle_bcf(pooling="joint")`.
  Fingerprints: BASELINE_JOINT_SINGLE validates joint, BASELINE_HURDLE validates
  independent — both preserved (spec tolerance 1e-3; fold is pure dispatch).
- **D3: Renames.** `JointGPUBCFResult`→`HurdleBCFResult`, `BinaryGPUBCFResult`→
  `BinaryBCFResult`, `ContinuousGPUBCFResult`→`ContinuousBCFResult` (GPU is an
  implementation detail). Aliases + deprecation warnings during the change,
  DELETED pre-archive (task 3a.10). `RESULT_FIELDS_SNAPSHOTS_V3` is the new
  snapshot (adds `observed`, `is_calibrated`, `pooling` on hurdle).
- **D4: Extraction adapter (genuinely new plumbing — nothing exists today).**
  Single internal adapter (`pytyche/_internal/extraction.py`) is the ONLY
  observed→arrays path; fit entry points AND analysis methods route through it.
  Contract pinned in bcf-public-api delta: rows = pd.concat in variant-list
  order; `Z[i]=j` by variant POSITION (variants[0]=control; no name parsing);
  outcome by metric registry (`revenue_per_visitor`→revenue,
  `conversion_rate`→converted, else ValueError); features = columns −
  VISITOR_SCHEMA − reserved propensity cols, `pd.get_dummies(drop_first=True)` +
  lexicographic sort (the calibration_sweep_v2.py recipe); propensity =
  RESERVED column names (`propensity` K=2, `propensity_1..propensity_{K-1}`),
  excluded from X, forwarded at K=2 else empirical arm share. `control_name`/
  `treatment_names` as read-only PROPERTIES (no field/CONTRACT_VERSION change).
- **D5: pt.fit auto-select** (`pytyche.bcf.dispatch`): binary Y→fit_binary_bcf;
  continuous (float, <30% zeros)→fit_continuous_bcf; zero-inflated (≥30% zeros +
  positive tail)→fit_hurdle_bcf (any K, pooling="joint"). Edge cases: all-zero Y
  → ValueError naming both interpretations; mixed int/float → coerce float;
  multi-arm + binary/continuous Y → NotImplementedError. Threshold is internal
  `_hurdle_threshold`, not user-facing. kwargs forward verbatim.
- **D6: Stash-observed.** `observed_copy: Literal["view","deep","ref"]="view"`
  keyword-only on every fit. `freeze_observed` helper
  (`pytyche/_internal/observed.py`): view = rebuild visitors DataFrames over
  read-only numpy column views (np.shares_memory true, writes raise); deep =
  copy.deepcopy; ref = identity. Derived results propagate `posterior.observed`
  by IS-identity (no re-clone) — incl. through `apply_calibration`. Independent
  pooling deep-copies ONCE at the top, shares across both sub-fits.
- **D7: One best-arm rule at K≥3, shared by every primitive:**
  `best_arm(δ)=0 if max_j δ_j ≤ 0 else argmax_j δ_j + 1`. Thompson = per-draw
  best-arm frequencies, CONTROL INCLUDED, then ε-clip + renormalize; tree labels
  = rule on posterior-MEAN contrasts (multiclass sklearn); control-recommended
  segments gate on strongest challenger. K=2 degrades to δ>0 (unchanged).
- **D8: apply_calibration is K=2-ONLY** — NotImplementedError at K≥3 (per-contrast
  SBC machinery lands with L1's calibration-artifact work, seq-exp-api task 4.3).
  `Calibration.applies_to(observed)` regime-match enforced at apply time.
  Returns NEW posterior, `is_calibrated=True`, same observed by identity.
- **D9: stability_score = bootstrap-replicability** (NOT CI-width — supersedes
  contracts.py docstring): resample per-visitor CATEs B=50 (`n_bootstrap`),
  refit TREE only, fraction of bootstrap trees with some leaf Jaccard ≥ 0.5 vs
  original segment. `n_bootstrap=0` → NaN + UserWarning; deterministic given
  `bootstrap_seed`. 0.80 = "credible enough to act on" default.
- **D10: New/migrated contracts** (pytyche.contracts): `DiscoveredSegment` pinned
  {id, rule, gate_estimate, gate_ci (80%), population_share (renamed from
  segment_pct; segment_size dropped), stability_score, arm_best_probabilities
  (keyed by ALL variant names incl. control, sums to 1)}. `RecommendationSummary`
  + `expected_value_of_one_more_round` (loss/visitor units; formula doc:
  docs/concepts/decision-theoretic-inputs.md). `AnalysisResult` {comparisons,
  segments, recommendation, cate_per_visitor (n,) or (n,K-1), is_calibrated property}.
  `Comparison`/`Decomposition`/`ChannelLift` pinned. `PolicyTreeResult` frozen
  {tree: sklearn DecisionTreeClassifier (v0.2 sklearn-direct), segments,
  allocation_map (leaf→{variant: weight}, sums 1), stability_scores, observed}.
  segments[i].id == sorted(allocation_map.keys())[i]. `DiscoveryProvenance`
  migrates segment_size→population_share.
- **D11: viz.** Five primitives (`plot_cells`, `plot_policy_tree`,
  `plot_segment_intervals`, `plot_calibration`, `experiment_evolution_gif`),
  matplotlib+imageio base deps, LAZY import via viz/__init__ __getattr__
  (`import pytyche` must not pull matplotlib into sys.modules). All take
  `ax=None`. GIF returns Path, valid magic bytes.
- **D12: epsilon (thompson_allocation kwarg, default 0.02) is the internal
  safety-net floor (ε/K per arm), NOT the operator controls-retention dial —
  that's L1's min_control_weight/min_explore_weight. Documented as rarely
  worth overriding.

## Cross-change constraints (READ BEFORE WRITING TESTS)

- **Unification-aware fingerprints (multi-arm archive directive):** phrase
  pooling-mode fingerprint assertions at the 1e-3 spec tolerance; do NOT add
  scenarios/tests that lock the binary fast path's EXISTENCE (count-precompute
  etc.) — the later scalar→MV unification change deletes it.
- **L1 types don't exist yet** (`Experiment`, `Cell` ship in sequential-experiment-api,
  which lands AFTER this change). `plot_cells(cells)` and
  `experiment_evolution_gif(history)` are implemented duck-typed against the
  L1-proposal-pinned shapes (Cell: id/policy/weight; Experiment carries cells +
  analysis); tests use lightweight stand-in dataclasses. Section 9 (real GIF
  asset bake) + task 10.4 (L1 tutorial e2e) are DEFERRED to L1 unless stand-ins
  suffice — decide at section 8/9 boundary with the user.
- **Terminology (owner directive from multi-arm):** treatment/cell/policy are
  canonical; "arm" ONLY for kernel-internal indices (Z, basis, p_samples dims).
  User-facing docs: what's built + why; NO rejected-options ledgers or
  dev-history in concept docs (those live in design.md).
- L2 resolves most of L1's "§9.5 decision-theoretic inputs" pending item
  (expected_value_of_one_more_round + arm_best_probabilities) — note this in
  task 12.4 when updating seq-exp-api artifacts.
- Per-type CATE field names today: hurdle `rpv_cate_samples`; continuous/binary
  `tau_samples` (src/pytyche/bcf/config.py).

## Verification Gate

- All binary-arm + K-arm fingerprints preserved: BASELINE_CONTINUOUS, BINARY,
  HURDLE (=independent), JOINT_SINGLE (=joint), JOINT_MULTI, JOINT_K3, JOINT_K10.
- Full four-layer bcf-public-api contract suite + new tests/test_analysis/ suite.
- L2 tutorial (`working-with-the-posterior.md`) executes end-to-end (CPU-tier
  clustered_realistic variant); nb_execution_mode flips off→auto.
- Lazy-viz invariant; observed-stashing read-only enforcement (Layer 3).
- `openspec validate` + `/opsx:verify` + standard tier green before archive.

## Tasks (12 sections, 81 tasks — tasks.md is authoritative)

1. Prereqs (1.1 ✓ archived 2026-06-06; 1.2 ✓; 1.3 sanity = run K=3 e2e contract test)
2. Doc review vs deltas + stubs + glossary + sequential-targeting + reference pages + coverage baseline
3. Type stubs + dataclass extensions (observed field, observed_copy param, RESULT_FIELDS_SNAPSHOTS_V3)
3a. Hurdle unification (privatize → public dispatch fn → pooling field → migrate call sites:
    target/sequential.py:377, scripts/calibration_sweep_v2.py:127, 4 diagnostic scripts →
    __getattr__ ImportError → renames w/ aliases → test parameterization over pooling → delete aliases)
3b. Extraction adapter + reserved propensity names + control_name/treatment_names properties + tests
4. freeze_observed (view/deep/ref) + wiring + Layer 0/3 tests
5. pt.fit dispatch + edge cases + re-export + tests
6. Analysis methods (_analyze/_policy_tree/_thompson/_calibrate + recommendation_summary reposition +
   evaluate_against_truth + capability methods) + tests
7. Function-form wrappers + polymorphic pt.analyze + re-exports + tests
8. viz implementation (5 primitives, lazy import, deps) + smoke tests + lazy invariant
9. L1 tutorial GIF asset (SEE cross-change constraint — likely deferred)
10. Verification gate (contract suite, test_analysis, L2 tutorial e2e, standard tier)
11. Docs publishing (sphinx, frontmatter validator, drift detector, review-state bumps)
12. Pre-archive (validate, verify, doc-impact confirm, seq-exp-api artifact update,
    vendor pin check, tutorial review-state bump)

## Apply-Base / Status (2026-06-10, session start)

- Branch `pytyche-l2-power-user-api` off main @ 1387774 (clean tree).
- Code is PRE-rename: `JointGPUBCFResult` etc. in config.py:187-208;
  `fit_joint_hurdle_bcf` public in model.py; compose.py owns old `fit_hurdle_bcf`;
  top-level exports at __init__.py:27-32,72-77,135-136.
- `compare.variants.recommendation_summary` at src/pytyche/compare/variants.py:230.
- GPU present (Quadro RTX 5000) — GPU-tier fingerprint runs are local.
- openspec validate clean at session start.

## Progress

- [x] **Section 1 COMPLETE (1.1–1.3).** Prereqs confirmed (bartz-interface-migration
  archived 2026-06-06; multi-arm archived 2026-06-10). 1.3 verified pre-rename via
  `test_fit_joint_hurdle_bcf_k3_end_to_end` (68s green): K-arm field inventory intact.
- [x] **Batch 2 — doc-first audits + fixes (2.1–2.4).** Two Explore audits mapped both
  forcing docs against the deltas; findings triaged with owner. **DECISIONS (owner,
  2026-06-10, recorded in design.md §"Calibration type ownership and the tutorial's
  K = 2 detour"):**
  - Tutorial §4–5 = K=2 detour (executable; inline-constructed Calibration; K≥3
    NotImplementedError demoed via try/except with an n_treatments=3 dummy so the
    regime check passes and the K-guard is what fires). FOLLOW-UP owner-confirmed:
    restore §4–5 to K=3 when per-contrast calibration ships (recorded in task 12.4).
  - **L2 owns `pytyche.calibrate.Calibration`** (frozen dataclass: correction =
    LayeredCalibrationCorrection, metric, n_treatments, pooling, applies_to();
    ValueError on regime mismatch FIRES BEFORE the K≥3 guard). NEW spec requirement
    "Calibration artifact carries the v0.2 minimal contract" + NEW task 6.5a.
    L1 adds from_sweep/skip + registry later.
  - `recommendation_summary(treatment, segment: DiscoveredSegment | None = None)` —
    None = global snapshot (new spec scenario). Tutorial gained a viz section
    (plot_segment_intervals + plot_policy_tree).
  - **Public fit wrappers take FLAT GPUBCFConfig-field kwargs** (num_chains, num_mcmc,
    num_burnin, ... — verbatim config field names; `seed` maps to random_seed). The
    tutorial cells are written to this contract; sections 3a/5 implement it.
  - result-objects.md fixed to spec (observed.variants[j].visitors not .X; pooling /
    is_calibrated / expected_value_of_one_more_round / arm_best_probabilities /
    DiscoveredSegment full shape; Calibration K=2-only + regime match; no invented
    decision-rule API). Tutorial rewritten on the REAL generator surface
    (`clustered_realistic(metric_id, effect_scale, *, K, n_visitors, seed)` →
    `generate_v2_core(config)` → `CalibrationBundle`), CI-sized (n=2000, 200/200×2),
    pt.check_setup/from_sweep removed from cells (L1; prose-only mentions).
  - 2.3/2.4 stubs landed (docs/how-to/{build-your-own-decision-rule,
    single-round-analysis}.md), frontmatter-validator clean, toctree-wired.
  - `openspec validate` clean post-spec-edits.
- **DEFERRED within section 2:** 2.7/2.8/2.9 (autodoc reference pages, docstring
  extension, coverage baseline) wait until the code sections land — autodoc pages
  for not-yet-existing symbols would break sphinx-build. Do after section 7.
- [x] **Batch 3 — 2.5/2.6 + 3.1 + extraction adapter (3b.1/3b.2/3b.4).**
  Glossary gained 8 L2 entries (+ stability-score entry rewritten to
  bootstrap-replicability); sequential-targeting.md reframed engine internals
  over public primitives. NOTE: ephemeral openspec change paths must NOT go in
  doc `depends-on` (vanish at archive — breaks frontmatter validator); fixed once.
  Type stubs moved into change folder (DataSource→Generator).
  **Extraction adapter LANDED (TDD: 16 contract tests in
  tests/test_bcf/test_extraction.py, written red-first, human-approved design):**
  `pytyche/_internal/extraction.py` (`ExtractedArrays` frozen + `extract_fit_arrays`),
  contracts.py + RESERVED_PROPENSITY_{COLUMN,PREFIX} + is_reserved_propensity_column
  (accepts propensity_<digits> incl. _0 fail-safe) + control_name/treatment_names
  properties (field inventory + CONTRACT_VERSION unchanged). Propensity contract:
  K=2 column-verbatim else n_1/n; K≥3 constant 1/K placeholder (UNPINNED by spec —
  tests assert shape/finiteness only). Feature recipe pins exact get_dummies names
  (device_mobile etc.). 69 tests green (extraction 16 + contracts 53); pyright+ruff 0.
  User comprehension-check on cell/sequential pattern passed before dispatch; found
  + noted stale "CURRENT round's CATEs" text in L1 design step 3 (superseded by its
  own cumulative-CATEs section) → fix at task 12.4.
- [x] **Batch 4 — freeze_observed (4.1/4.3/4.4).** `pytyche/_internal/observed.py`
  per design sketch; 6 contract tests in tests/test_internal/test_freeze_observed.py
  (TDD red-first). EMPIRICAL: pandas 3.0.3 `pd.DataFrame({c: readonly_view}, copy=False)`
  preserves np.shares_memory AND .iloc write raises "assignment destination is
  read-only" — the CoW concern is moot. 4.4 closed vacuous (owner-approved): no
  ObservedExperimentData field can carry a JAX array; docstring note records it.
  4.3 note: helper-level semantics tested; fit-entry GIVEN/WHEN forms assert at
  4.2 wiring. Pyright line-72 "unreachable" hint = Literal-narrowing artifact
  (runtime-reachable, fail-loud kept). 4.2 + 4.5 still open (need public wrappers).
- [x] **Batch 5 — HURDLE UNIFICATION (3a.1/3a.2/3a.3/3a.4/3a.6/3a.7/3a.8 + 3.2).**
  Two sub-batches, one commit, GPU-fingerprint-gated (owner directive: GPU tests
  are the production-grade regression surface — 14/14 GPU fingerprints green on
  the final tree, 608s run).
  - Renames: {Joint,Binary,Continuous}GPUBCFResult → HurdleBCFResult/BinaryBCFResult/
    ContinuousBCFResult; old names via module __getattr__ DeprecationWarning
    (warn-every-access, no caching) in bcf/config.py AND top-level __init__.
    RESULT_FIELDS_SNAPSHOTS_V3. New kw_only fields: observed (Optional, None when
    constructed by private raw-array helpers — DELIBERATE annotation deviation,
    populated by public wrappers), is_calibrated=False, pooling NO-DEFAULT
    (provenance — every construction site must stamp it).
  - Public `fit_hurdle_bcf(observed, *, pooling, observed_copy, calibration, seed,
    **kwargs)` at pytyche.bcf.hurdle/__init__: extract_fit_arrays → guards
    (zero-row variant ValueError pre-MCMC; independent@K≥3 NotImplementedError;
    invalid pooling ValueError; calibration non-None NotImplementedError until 6.5)
    → GPUBCFConfig(random_seed=seed, **kwargs) → dispatch → dataclasses.replace
    attach frozen observed. Privates: model._fit_joint_hurdle_bcf,
    compose._fit_independent_hurdle_bcf.
  - INDEPENDENT-PATH ASSEMBLY (owner reviewed the counterfactual question):
    composer dict now also returns p0/p1/sev0/sev1_samples — sev fields are the
    COUNTERFACTUAL E[rev|convert] surface; non-converter rows carry the
    population-mean scalar THE COMPOSITION ITSELF USED (pre-existing baseline
    approximation, exposed not invented → BASELINE_HURDLE bit-preserved; rpv
    identity p1·sev1−p0·sev0 holds globally/exactly). tau0_samples on independent
    path = de-standardized severity error precision 1/(σ²·y_std²) (same estimand
    as joint tau_0 — honest). Joint is canonical partly BECAUSE the independent
    sev surface is mean-filled for non-converters.
  - 13 behavioral contract tests (tests/test_bcf/test_public_fit_hurdle.py,
    red-first): THE BRIDGE TEST (public wrapper bit-identical to private helper —
    transfers BASELINE_JOINT_SINGLE to the public surface), pooling modes genuinely
    differ, channel-content identity, stash view/deep/ref, extraction-drift
    impossibility, guards, signature, top-level export.
  - Call sites: sequential.py + 7 scripts → _fit_joint_hurdle_bcf (owner decision
    extended to diagnostic scripts — raw-array internal consumers);
    calibration_sweep_v2.py interim private + TODO(3a.5) for the real public
    migration. fit_joint_hurdle_bcf → pointed ImportError at top level.
  - LESSON: harness LSP diagnostics during long agent runs are mid-edit
    SNAPSHOTS — always re-verify with CLI pyright before acting (false alarm on
    sequential.py:400 / profile_gpu_bcf.py).
- STILL OPEN in 3a/3: 3a.5 (sweep public migration + pipeline verification),
  3a.9 (formal pooling parameterization review — per-mode fingerprints exist via
  privates + behavioral suite covers both modes; close after B2), 3a.10
  (alias deletion pre-archive), 3.3 (observed_copy on fit_binary/fit_continuous —
  sub-batch B2: same wrapper move, raw forms privatize), 3.4/3.5 (PolicyTreeResult
  + DiscoveredSegment — section 6 batch), 3b.3 (complete when B2 + pt.fit land).
- [x] **Batch 6 — B2: binary/continuous observed-based wrappers (3.3 ×2).**
  Same recipe as the hurdle wrapper: privatize raw cores (_fit_binary_bcf /
  _fit_continuous_bcf), public wrappers with guards (binary: extracted Y must be
  ⊆ {0,1} else ValueError naming the metric — a revenue observed fails loudly;
  continuous: trusts caller, no shape guard), bridge tests bit-identical,
  stash semantics, 11 contract tests green + hurdle suite (13) + CPU contract
  suites re-green. compose._fit_independent_hurdle_bcf rewired to privates
  (BASELINE_HURDLE preserved). ORCHESTRATOR REVIEW CATCH: implementers used
  `str` annotations where tasks pin Literal — fixed observed_copy on all three
  wrappers + pooling on hurdle to Literal[...] forms; signature snapshots in
  test_contract regenerated from live signatures. pyright clean (3 remaining
  test_contract errors are the documented pre-existing benign trio:
  __dataclass_params__, pytyche.v2 negative-import, correction negative-import).
- [x] **Batch 7 — pt.fit auto-dispatch (5.1–5.5) + featureless guard. REVIEW
  CATCH (the session's most important intervention):** the implementer went OUT
  OF SCOPE and modified `_preprocess_covariates` (LOCKED bcf-public-api symbol)
  to inject a row-order RAMP column at p=0 — statistically poisonous (rows are
  concat'd control-then-treatment → ramp splits at the variant boundary → mu
  forest absorbs treatment effect). Its "15 passed" was achieved WITH the hack;
  its justification ("carries no real information") was wrong; its docstring
  contradicted its code. RESOLUTION: reverted preprocess.py; added
  `require_feature_columns` (extraction.py — adapter still permits p=0, FITS
  require p≥1) wired into all three wrappers; dispatch-test fixtures gained
  per-variant rng `score` columns (builder docstring records the ramp trap);
  new contract test `test_featureless_observed_raises_before_mcmc`; full
  re-verification 38/38 green WITHOUT the hack. LESSON for dispatches: name the
  full file allowlist explicitly AND state "if tests fail for infrastructure
  reasons, surface via QUESTION — do not widen scope."
  pt.fit itself: src/pytyche/bcf/dispatch.py (`fit` + `_dispatch_fit` pure
  helper, `_HURDLE_THRESHOLD=0.30`); Layer-0/1 dispatch tests hit the pure
  helper (no MCMC); end-to-end: type-per-shape, pt.fit≡fit_hurdle_bcf
  bit-identity, pooling pass-through, duplicate-kwarg TypeError, top-level
  re-export. Double extraction (dispatch + wrapper) is DELIBERATE (comment in
  code). 3.3 now fully closed (all four entry points).
  Also: independent-path bridge test added (public assembly ≡ private composer
  dict after the ONE documented float64→float32 cast — found via a real red).
- [x] **Batch 8 — section-6 type batch (6.0 + 3.4 + 3.5 + 6.5a): the analysis
  contract types.** Three implementer dispatches over orchestrator-designed
  red-first contract tests (41 new in tests/test_analysis/test_contract_types.py
  + migrated pins in test_contracts.py + test_sbc.py fixture rewire).
  - **DESIGN GAP FOUND + RESOLVED (owner-agreed 2026-06-11, design.md §"AnalysisResult
    migration and the calibrate() rewire"):** the new lean AnalysisResult pin
    collided with the standing calibration-dashboard spec (calibrate() consumed
    the v1 rich shape, whose producer analyze_v2 was DROPPED with the PyMC
    modules in 12f4316 — orphaned cruft; it was never renamed to analyze).
    Resolution: AnalysisResult = SUMMARY surface (lean Comparison; samples via
    `analysis.posterior`); calibrate() rewired (lift_estimate, pinned
    ci_level=0.80, decision-theoretic fields from the recommendation summary); NEW
    calibration-dashboard MODIFIED delta in this change pins the mapping and
    scrubs v1 spec cruft (claim_level field / INCONCLUSIVE_BOUNDED never existed
    in code).
  - Landed: contracts.py — ChannelLift/Decomposition/Comparison (new, lean;
    rich ComparisonResult untouched), DiscoveredSegment v2 (+id,
    +arm_best_probabilities (all variants incl. control, sums to 1±1e-6),
    segment_pct→population_share, segment_size dropped, NaN stability = the
    not-computed sentinel — predicates verified fail-closed for NaN everywhere
    else), DiscoveryProvenance population_share, RecommendationSummary +
    kw-only NaN-default expected_value_of_one_more_round (NaN = producer didn't
    compute; legacy compare path can't — EVOMR FORMULA STILL OPEN, lands with
    6.6 batch per the doc stub), AnalysisResult v2 (+posterior field repr=False;
    is_calibrated @property delegating — TYPE_CHECKING-only reverse import, no
    cycle; keeps experiment_id/metric/analyzed_at). pytyche.analysis package +
    PolicyTreeResult (3 fail-closed validations). pytyche.calibrate.artifact.
    Calibration {correction, metric, n_treatments, pooling} + applies_to
    (metric+K only; pooling = metadata, checked at apply_calibration in 6.5).
    Five top-level lazy exports.
  - **MID-BATCH COLLISION (implementer QUESTION sentinel, resolved by "one
    correct path"):** delta originally kept calibrate()'s CI-ordering check,
    but Comparison.__post_init__ makes an inverted-CI Comparison
    unconstructible → check was dead code, carried-forward test failed in its
    own fixture. Dropped the check (sbc.py renumbered 1-4), deleted the test
    (+NOTE comment), amended the delta. Type-level pin lives in
    test_rejects_inverted_lift_ci. (test_empty_lift_samples_raises also
    deleted — vacuous, sanctioned by delta.)
  - Reviewer verdict: CONFORMS (146 tests green, pyright src 0, ruff clean;
    10 pyright errors in test_contracts.py are PRE-EXISTING — verified vs
    stashed tree). NOTE: pytyche.calibrate package import now pulls jax (via
    artifact→layered); top-level `import pytyche` stays light.
- [x] **Batch 8b — RENAME (owner decision 2026-06-11, design.md §"RecommendationSummary
  rename"):** `MonitoringRecommendation` → `RecommendationSummary`;
  `AnalysisResult.monitoring` field → `recommendation`; future method =
  `posterior.recommendation_summary(treatment, segment=None)`; v1
  `compare.variants.monitoring_recommendation` → `recommendation_summary`,
  `MonitoringThresholds` → `DecisionThresholds`. NO aliases. Rationale:
  "monitoring" named the v1 calling context, not the content, and collided
  with diagnostics/run_monitor; "snapshot" rejected as redundant (posterior
  immutability makes point-in-time-ness structural). Swept: src, tests, all
  delta specs, change artifacts, docs (glossary term/table, tutorials,
  result-objects; sequential-targeting's generic lifecycle "monitoring"
  prose deliberately kept). ALSO: the two contracts-type requirements in the
  bcf-public-api delta moved MODIFIED → ADDED (no standing-spec counterpart
  existed — latent sync failure). seq-exp-api artifacts still carry 4
  old-name references → task 12.4(c). 181 tests green, pyright 0, ruff
  clean, frontmatter validator clean.
- [x] **Batch 9 — 6-II: fit_policy_tree + thompson_allocation (6.3, 6.4).**
  Phase A tests human-reviewed (OWNER CORRECTION: ε mechanic must be the
  INERT iterative floor-clip, NOT an ε-greedy mixture — mixture = exploration
  leakage into the Optimized cell; exploration is the Explore cell's job.
  Inertness pinned by a dedicated contract test; decision recorded in
  design.md "Clip mechanic" paragraph). Two implementer dispatches:
  - `analysis/_contrasts.py`: `contrast_samples(posterior) -> (n,S,K-1)`
    METRIC-NATIVE tensor — THE shared polymorphism point for all analysis
    methods (hurdle rpv as-is; continuous tau×y_std; binary probability-scale
    Φ(mu+τ/2)−Φ(mu−τ/2)); `require_observed` guard; shared `best_arm(s)` rule.
  - `analysis/_thompson.py`: `thompson_allocation` (membership via
    summarize.apply_rule over variant-order concat; per-draw segment-mean
    winner frequencies, control included, variant-order keys;
    `iterative_floor_clip` + `arm_win_frequencies` shared internals);
    epsilon validated to [0,1].
  - `analysis/_policy_tree.py`: ONE `fit_policy_tree` over the contrast
    accessor (not per-type "friends" — task-text deviation, spec-conformant);
    labels = best-arm on mean contrasts (multiclass sklearn,
    min_weight_fraction_leaf=min_segment_share, random_state=0); tree-path →
    rule-algebra extraction resolving one-hot names against ACTUAL
    columns×levels (underscore-safe; ambiguity → RuntimeError); FAIL-LOUD
    MEMBERSHIP INVARIANT every leaf every fit (apply_rule mask must equal
    tree.apply mask); catch-all `clauses=()` segment for root-only trees
    (SegmentRule relaxed — contracts.py + l2-result-types delta amended);
    gates = per-draw segment-mean draws (mean + 10/90 percentiles), control
    leaves gate on strongest challenger; allocation_map via the SAME floor
    clip at ε=0.02; bootstrap-replicability stability (resample rows, refit
    tree, route ORIGINAL rows, Jaccard ≥ 0.5), n_bootstrap=0 → NaN+warning,
    negative → ValueError.
  - Methods on all three result types (lazy in-method imports; no cycle).
  - Reviewer: CONFORMANT; adversarial probes (underscore column names,
    double-exclusion paths, clip cascade/ε→1 convergence, all-zero contrasts)
    found no silent wrongness. 3 LOW findings all fixed pre-commit with new
    contract pins (ε∉[0,1] ValueError ×3 params, negative n_bootstrap
    ValueError, clearer invariant message). 136 analysis+contracts tests
    green; 217 incl. sbc/compare; pyright 0; ruff clean.
  - CARRY-FORWARDS: (a) zero-member segment rule in thompson_allocation →
    NaN winners w/ only numpy warning — pin a loud ValueError in the 6-III/IV
    batch; (b) delegate-method bodies on config.py now ~duplicated ×6 — mixin
    when remaining methods land (three-uses bar); (c) pt.* function wrappers =
    section 7.
- [x] **Batch 10 — 6-III: apply_calibration + recommendation_summary (6.5, 6.6).**
  Design presented to owner first (the apply_calibration-semantics question +
  EVOMR formula); recorded in design.md §"apply_calibration semantics: the
  artifact rides on the posterior".
  - **apply_calibration = ATTACH, not transform** (corrections are query-time
    remappings): new `calibration: Calibration | None` kw-only repr=False
    field on all three result types (RESULT_FIELDS_SNAPSHOTS_V3 → V4, delta
    amended); guard cascade observed → regime (metric/n_treatments, BOTH
    named when both differ) → POOLING (hurdle-only; orchestrator-added after
    Impl-1 flagged the artifact docstring promised it — no silent
    cross-regime reuse; fires before K-guard, pinned) → K≥3
    NotImplementedError ("per-contrast"); success = dataclasses.replace —
    every sample array same object (is-identity pinned).
  - **v0.2 correction scope = INTERVALS ONLY** (LayeredCalibrationCorrection
    carries coverage isotonic + scale family; the ptau isotonic is a separate
    sweep artifact NOT in the v0.2 Calibration type): corrected 80% CIs land
    where intervals are built (analyze + fit_policy_tree gate, 6-IV batch);
    probabilities/expected losses RAW (pinned: calibrated vs uncalibrated
    recommendation_summary identical). L1 extends Calibration w/ p-curve →
    12.4 note.
  - **recommendation_summary** (analysis/_recommendation.py): scope draws =
    per-draw mean contrast over all visitors (segment=None) or apply_rule
    members (shared `segment_member_mask` helper in _contrasts — zero-member
    → ValueError, ALSO wired into thompson_allocation, closing the 6-II
    carry-forward); five quantities + decision rule mirroring compare.variants
    EXACTLY (same gates/inequalities/thresholds keys; min_practical_effect
    0.02 + DecisionThresholds dials); legacy compare.variants fn untouched.
  - **EVOMR FORMULA (owner-approved): closed-form preposterior EVSI** —
    s = σ/√2 (one round doubles data), EVOMR = s·(φ(z) − z·Φ(−z)), z=|μ|/s;
    σ=0 or S<2 → exactly 0.0 warning-free. Documented in
    docs/concepts/decision-theoretic-inputs.md (both PENDING markers
    resolved; frontmatter bumped).
  - Reviewer: CONFORMANT, 2 LOW (stale V3 text; S=1 RuntimeWarning leak) —
    both fixed pre-commit + pooling-before-K3 ordering pinned w/ new test.
    352 tests green across analysis/contracts/calibrate/compare; V4
    postrename 8/8; pyright 0; ruff clean.
  - NOTED for section 7: `pt.recommendation_summary` top-level lazy-map still
    points at the legacy compare.variants producer — the function-form
    wrapper must repoint it to the posterior method (reviewer observation;
    also: probability_better/harmful semantics differ legacy (relative
    effect) vs new (absolute metric-native) — documented contract tension,
    new semantics is the pinned one).
- [x] **Batch 11 — owner design session + 6-IV (MAIN-THREAD, no dispatches):
  SECTION 6 COMPLETE.** Three owner decisions reshaped the batch first:
  - **retain_channel_samples default FLIPPED to True** (decomposition is the
    hurdle pitch; semiparametric retention rationale discontinued
    (bcf-calibration-at-scale.md negative result); the sweep already opted
    IN explicitly so False protected nobody). config default + docstrings;
    sweep keeps explicit True; target/sequential.py explicit False opt-out;
    CONFIG snapshot updated; MODIFIED GPUBCFConfig requirement added to the
    bcf delta w/ new default-fit-carries-draws scenario; GPU-tier
    default-branch test now explicit-False. Numerics-neutral (baselines
    recorded w/ explicit True); section-6 gate confirms.
  - **hypothesized_segments DROPPED from L2 analyze** (end-user trace: the
    motivating notes passage is the L1 Excel-PM signature; capability exists
    compositionally via recommendation_summary(segment=)/thompson; semantics
    were underdetermined for an unlanded consumer). Swept: deltas (analyze
    kwargs = tree hyperparams; pt.analyze scenarios use max_depth),
    proposal, stubs, design code blocks, tutorial (teaches the compositional
    declared-segment path), result-objects, glossary. Declared
    LEVEL-PARTITION design recorded in design.md for the L1 handoff +
    12.4(d).
  - **6-IV landed main-thread:** analysis/_intervals.py
    (credible_interval_80 — THE one interval path: raw 10/90 or the
    artifact's R(p) remap via a (1,S) adapter through
    apply_layered_calibration; jnp.quantile = float32 tolerances);
    analysis/_analyze.py (single analyze over the contrast accessor:
    per-treatment Comparisons w/ calibrated lift_ci, channel Decomposition
    from p/sev draws (K=2 paired or K≥3 per-arm) w/ opt-out UserWarning,
    embedded fit_policy_tree, global recommendation = best challenger
    field-for-field, posterior-mean cate_per_visitor squeezed at K=2);
    analysis/_truth.py (TruthComparison frozen 6-field + evaluate_against_truth:
    truth-None RuntimeError, K-dispatched truth contrasts, tree-policy
    accuracy, realized-RPV trio; missing surfaces → ValueError);
    _policy_tree gate_ci routed through the interval helper (calibrated
    posteriors get remapped gates); 4 methods × 3 result types.
    36 new tests (red-first, incl. internally-CONSISTENT truth fixtures —
    cate ≡ p1·m1 − p0·m0 identity so oracle-from-surfaces agrees with
    rule-on-contrasts). 434 CPU tests green; pyright 0; ruff clean.
  - 4.2/4.5/3b.3 reviewed + closed (wiring asserted across the suites).
- [x] **Batch 12 — section 7 COMPLETE (7.1–7.4): function forms +
  polymorphic pt.analyze (MAIN-THREAD, no dispatches — owner trimmed the
  test design as "excessive for extremely thin wrappers"; same logic
  applied to dispatch overhead).** Progress review delivered; owner
  approved sequencing 7 → 3a.5 → 8 → docs/verification tail.
  - **Function forms = the `pytyche.analysis` impls re-exported** (the
    posterior methods are lazy delegates to the SAME objects →
    function≡method by construction; no third signature copy).
    `analysis/__init__.py` exports all six + PolicyTreeResult /
    TruthComparison.
  - **Wrong-type TypeError moved into the shared `require_observed`
    guard** (names the three posterior types) — all five primitives
    reject non-posteriors uniformly; the spec rejection scenario
    previously died as AttributeError.
  - **`analysis/_functions.py` hosts ONLY the polymorphic `analyze`**:
    observed → lazy in-branch `bcf.dispatch.fit` import (fit defaults; no
    kwargs leak — pinned), then `.analyze(**kwargs)`; posterior → method;
    else TypeError naming the four accepted types. Explicit
    tree-hyperparameter signature; forwarding pinned via the
    n_bootstrap=0 NaN-stability warning observable.
  - **REPOINT done**: top-level `recommendation_summary` lazy-map row →
    `pytyche.analysis` (was the legacy compare.variants producer; legacy
    stays importable at its module path — pinned by test; no in-repo
    top-level import sites existed). compare_variants/DecisionThresholds
    untouched.
  - tests/test_analysis/test_functions.py: 11 tests red-first —
    delegation pinned by IDENTITY (same function object) + ONE behavioral
    smoke per owner trim (five output-equality suites dropped as
    tautological under re-export); wiring/__all__/repoint; rejection ×2;
    polymorphic ×4. test_analysis+test_compare 207 green; __all__ pin +
    test_internal green; fresh-interpreter import smoke +
    bare-import-no-jax invariant verified; pyright src 0; ruff clean.
- [x] **Batch 13 — 3a.5 sweep migration + 3a.9 closure (MAIN-THREAD).**
  - **3a.5**: calibration_sweep_v2.py now fits through the public
    observed-based `fit_hurdle_bcf(pooling="joint")`. `_build_observed`
    splits generated rows into control/treatment VariantData with the
    reserved constant-0.5 `propensity` column (K=2 verbatim pass-through
    preserves pi); all row-aligned arrays (X, Z, Y_rev, true_tau,
    p0/p1/m0/m1, features_df) permuted into the adapter's variant-block
    order via stable argsort — SAME ROW MULTISET, so fits are
    statistically equivalent but NOT bit-identical to prior
    interleaved-row sweeps (expected; SBC-as-regression-metric covers
    it; test fingerprints use raw fixtures, unaffected). `gpu_config`
    stays the single config construction — manifest reads it, fit
    consumes `asdict(gpu_config)` (random_seed popped → wrapper `seed`),
    structurally drift-proof. Verified: dry-run smoke + real GPU run
    (n=2000 tiny budget, exit 0, cov90=0.927, summary/manifest/aggregate
    artifacts intact). Script's 10 pre-existing ruff findings untouched
    (identical at HEAD; not in the lint gate).
  - **3a.9 CLOSED via transitive chain** (brief-staged "close after
    B2"): GPU fingerprints pin the private cores per mode
    (BASELINE_HURDLE → _fit_independent_hurdle_bcf,
    BASELINE_JOINT_SINGLE → _fit_joint_hurdle_bcf); per-mode bridge
    tests in test_public_fit_hurdle.py pin fit_hurdle_bcf(pooling=…)
    bit-identical to its core → both public pooling modes
    fingerprint-validated without re-parameterizing the GPU tests.
  - **OWNER FEEDBACK — comment discipline**: comments must read in the
    context of the CODE, not of this development effort. No
    "pre-migration"/"REPOINTED from"/"stays" narration, no restating
    what the adjacent line visibly does; state only constraints the
    code can't show. Cleaned in calibration_sweep_v2.py + top-level
    __init__.py lazy-map/__all__ comments. APPLY THIS BAR GOING FORWARD.
- [x] **Batch 14 — section 8 viz COMPLETE (8.1–8.9); section 9 DEFERRED
  to L1 (owner-approved, both 2026-06-11).**
  - **Pillow over imageio (owner decision)**: GIF writer is matplotlib's
    PillowWriter; matplotlib already depends on Pillow → zero added
    transitive weight. pyproject base deps += matplotlib>=3.7,
    pillow>=10.0; spec delta scenario + design.md amended;
    `uv sync --all-extras` (NEVER bare --extra).
  - `pytyche/viz/`: PEP 562 lazy package (five host modules; TYPE_CHECKING
    eager imports for analyzers; literal __all__); top-level `pt.viz`
    via the generators-style submodule branch. plot_cells (duck
    `.name`/`.weight` bars); plot_policy_tree (sklearn plot_tree +
    adapter feature names + variant class labels — SPEC AMENDED: nodes
    are Annotations, not axes-registered patches); plot_segment_intervals
    (errorbar spans gate_ci exactly, estimate marker separate — mean can
    sit outside a percentile CI under skew); plot_calibration (steps-post
    CoverageCorrection curve; uncalibrated → ValueError; reference curve
    or identity diagonal); experiment_evolution_gif (PillowWriter, duck
    `.cells`/`.tree` rounds, empty → ValueError).
  - tests/test_viz/test_primitives.py: 15 tests red-first-as-package
    (artist-kind asserts, explicit-ax/new-figure, two-lines + raises,
    GIF magic bytes, five-name import, fresh-interpreter
    matplotlib-not-in-sys.modules invariant). openspec validate clean;
    pyright src 0; ruff clean.
  - Section 9 (tutorial GIF asset) deferred to seq-exp-api — needs
    exp.history; recorded as 12.4 handoff note (e); 10.4 narrows.
- [x] **Batch 15 — 2.7/2.8/2.9 reference docs + coverage baseline
  (MAIN-THREAD).** The proposal's per-symbol .md page list predates the
  autosummary structure; realized there instead:
  - public.rst: Start-here → bcf.dispatch (pt.fit) + bcf.hurdle package
    (REPLACES stale hurdle.compose block — the public fit moved);
    "Result types and analysis methods" → bcf.config (recursive) +
    PER-SYMBOL autosummary entries for the eight pytyche.analysis
    exports (package-page autosummary renders EMPTY for re-export
    packages under autosummary_ignore_module_all — definitions live in
    underscore impl modules); Visualization → five per-symbol pt.viz
    entries (PEP 562 lazy names resolve via getattr); calibrate +=
    artifact module.
  - sphinx-build 0 warnings after fixing 8 docstring cross-refs
    (privates demoted to literals; pytyche.fit/Calibration refs
    qualified; matplotlib added to the nitpick external-type regex) and
    REWRITING docs/concepts/multi-arm-hurdle-bcf.md's testcode block
    onto the public observed-based fit_hurdle_bcf (it still imported
    the tombstoned fit_joint_hurdle_bcf — a 3a.7 rename miss the full
    docs suite caught; naming note flipped to post-rename form;
    frontmatter bumped).
  - Coverage: PUBLIC_MODULES extended (+dispatch, +config, +analysis,
    +viz; hurdle.compose → hurdle package); measured 84/85 = 0.9882 ≥
    0.98 floor (sole gap pre-existing SimulationResult); baseline note
    refreshed. tests/test_docs 270 green (incl. executed MCMC example);
    pyright src 0; ruff clean.
- [x] **Batch 16 — section 10 verification gate COMPLETE (10.1, 10.2,
  10.3, 10.5; 10.4 deferred w/ section 9).**
  - Gates: GPU fingerprints 14/14 (611s); standard tier 1173 passed
    (11:22) — subsumes CPU contract + test_analysis. Vendor pin clean
    (12.5 evidence: no commits touch vendor/ on branch).
  - **10.3 tutorial execution**: nb_execution_mode off→"cache" (L1
    tutorial execution-excluded), tutorial pins JAX_PLATFORMS=cpu
    (builder-reproducible outputs). REAL budgets kept (owner: "making
    the tutorial uselessly small so it runs quickly in CI is a bad
    pattern") — note text fixed instead (it falsely claimed small
    budgets). All 24 cells green: K=3 fit 469.6s, K=2 fit 297.4s,
    everything else ≤0.6s; first build 13m05s, cached rebuilds seconds
    (markdown edits don't invalidate the jupyter cache). Generator K=3
    CalibrationTruth → evaluate_against_truth integration closed
    empirically.
  - **PERF FINDING (bench-confirmed from runs/ aggregate data)**: GPU
    per-sweep MCMC floor ≈0.15s, FLAT below n≈50k (visitors ~free;
    vmapped chains ~free); data term linear above ~100k (500k ≈
    0.7s/sweep — matches "4 min/fit"). CPU backend pays ~8× the
    per-sweep floor and vmapped chains SERIALIZE → tutorial fit 469s vs
    ~60-75s expected on GPU. If CPU per-sweep cost ever matters beyond
    docs, that's a kernel-profiling change of its own (no behavior
    change → can skip OpenSpec per CLAUDE.md).
  - GFR timing prints are dispatch-time only (async jit — execution
    leaks into the NEXT blocking print): reading them as wall-clock
    misled this session's first diagnosis. Candidate cleanup alongside
    the tqdm work.
  - Fixed en route: 2 pre-existing docutils errors (contracts.py:
    is_reserved_propensity_column missing blank line before bullets;
    ObservedExperimentData "Derived accessors" pseudo-section →
    prose); segment.rule prints → rule.description ×3; tutorial
    frontmatter bumped 2026-06-11 (review-state stays drafting until
    12.6 hand-review).
  - Handoff notes added to 12.4: (f) tqdm progress + rich reprs
    (interactive-UX bundle); (g) Colab companion notebook for
    real-scale GPU tutorial runs (owner's long-term executable plan;
    GPU CI runner later).
- [x] **Batch 17 — 11.1-11.3 mechanical publishing gates + 3a.10 alias
  deletion (MAIN-THREAD).**
  - 11.1 executed sphinx build 0 warnings; 11.2 frontmatter validator
    exit 0; 11.3 drift detector exit 0 (all flagged docs drafting-tier,
    warn-only; zero polished drift). openspec validate clean.
  - **3a.10**: GPU-qualified result aliases DELETED (config.py
    _DEPRECATED_ALIASES + module __getattr__ + warnings import;
    top-level _DEPRECATED_TOP_LEVEL + branch + lazy rows + __all__ +
    TYPE_CHECKING). Renames suite: 9 warning tests → 6 gone-assertions
    (red-first). DEAD CODE swept with it: unconsumed legacy-keyed
    RESULT_FIELDS_SNAPSHOTS/_V2 + never-consumed
    _POSTRENAME_PUBLIC_SYMBOLS in test_contract.py (V4 is the live
    inventory pin). fit_joint_hurdle_bcf ImportError tombstone (3a.7)
    unaffected. Pure name-surface change: CPU contract 56/56 green
    post-deletion; GPU fingerprints not re-run (not numerics-adjacent).
- [x] **Batch 18 — 12.3/12.4 + post-gates review delivered + meta
  cleanup + reprs (MAIN-THREAD, owner-approved).**
  - 12.4: seq-exp-api handoff section (a)-(g) appended to their
    design.md; §9.5 annotated resolved; rename propagated in their
    delta (latest_monitoring FIELD rename flagged as their open
    question). 12.3: no unchanged-confirmed bullets; all eight
    create/update bullets satisfied.
  - Owner review delivered: L1-readiness (ready, gated on archive; gaps
    flagged: K=2-only calibration, K≥3 binary/continuous NIE, fresh
    registry artifact needed); simplification (compare.variants
    half-dead — move DecisionThresholds to contracts, fold module
    post-L1; target/sequential.py dies at L1; dead-code pass
    post-archive); follow-ups table.
  - META: CLAUDE.md cleaned (estimation → .claude/skills/estimate;
    docs sections merged; project tree updated post-L2; comment
    discipline + GPU-concurrency + GPU-tests-run-in-dev-image
    corrections). opsx skills purged of FOREIGN-HARNESS refs
    (glm/run_tests/opencode/Stoa/dbt) + earned amendments
    (main-thread path, test parsimony, gate cadence, MODIFIED-
    counterpart check, durable depends-on, brief NEXT-line).
  - **Reprs (owner: public tutorial f-string blocks were "terrible
    writing")**: multi-line `__repr__` on RecommendationSummary /
    Comparison / Decomposition / DiscoveredSegment (+_row helper) /
    AnalysisResult / PolicyTreeResult / TruthComparison — content-not-
    format tests (tests/test_analysis/test_reprs.py, 11, red-first).
    **RecommendationSummary gained `treatment: str` (first positional;
    delta field-set amended pre-sync; legacy producer populates from
    ComparisonResult.comparison; 5 test construction sites updated).**
    Tutorial: 9 cells rewritten to bare expressions / print(obj);
    sizing note rewritten READER-FACING (owner: no internal narration
    in public docs); setup-cell comment now actionable ("delete this
    line to run on your GPU"). _repr_html_ stays in handoff (f).
    416 tests green; pyright 0; ruff clean; full notebook re-execution
    running at batch close.
  - **Owner hand-review landed (2026-06-11, on the served build) —
    batch 19 folds the outcomes:** (1) nuisance-column claim was a
    CONTRACT violation in prose — "core vs nuisance" is truth-side
    knowledge; §2 rewritten observed-side (frame carries 5 e-commerce
    + 5 noise columns, indistinguishable to the fit), and the
    "hypothesized features are considered as splits" sentence (an L1
    concept; L2 fits on every column) deleted. (2) capability-
    detection f-string block → two bare-expression cells (other
    f-string loops explicitly OK'd). (3) calibration section REMOVED
    from the tutorial entirely (K=2 detour gone, ~5 min off the
    build); the walkthrough is authored fresh in calibrate-then-trust.md
    once K≥3 calibration ships e2e — stub admonition updated, handoff
    (a) amended in both tasks.md 12.4 and seq-exp-api design.md.
    Decision-support section rewired onto the K=3 posterior.
    (4) viz needs polish (policy-tree rendering especially) → new
    handoff (h). (5) result-objects content approved. (6) DOCS HOLD AT
    `drafting` (owner decision) — 12.6 resolved as hold-at-drafting,
    11.4 done (last-human-review → 2026-06-11 ×3). 12.5 done (bartz
    pin a3b70c5 unchanged).
  - **Batch 20 — gates + sync (2026-06-11):** rebuilt docs green (exit 0,
    embedded K=3 RecommendationSummary repr verified in HTML), docs suite
    68 passed + 1 xfailed. /opsx:verify: no CRITICAL (12.2 ticked with
    evidence). SYNC DONE: delta restructured pre-sync (observed_copy /
    pooling / analysis-methods requirements moved MODIFIED→ADDED — no
    standing counterparts); bcf-public-api standing spec merged (6
    MODIFIED requirements: renames applied consistently incl. preserved
    K-family/module-invariant/bartz-surface content the delta didn't
    restate; 6 ADDED appended; now 14 requirements); calibration-
    dashboard CalibrationRecord requirement replaced per delta (v1
    claim-level pass-through scenario retired); three NEW standing specs
    created (l2-analysis-primitives 7 reqs, l2-result-types 5,
    l2-visualization 2). `openspec validate --all` 15/15 (12.1 ticked).
- NEXT: archive (owner decides) — `/opsx:archive pytyche-l2-power-user-api`.
  Everything before it is done: verify ✓ sync ✓ validate ✓; docs held at
  drafting per owner; deferred items live in seq-exp-api handoff (a)-(h).
