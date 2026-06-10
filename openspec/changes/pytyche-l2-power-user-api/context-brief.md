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
  (keyed by ALL variant names incl. control, sums to 1)}. `MonitoringRecommendation`
  + `expected_value_of_one_more_round` (loss/visitor units; formula doc:
  docs/concepts/decision-theoretic-inputs.md). `AnalysisResult` {comparisons,
  segments, monitoring, cate_per_visitor (n,) or (n,K-1), is_calibrated property}.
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
6. Analysis methods (_analyze/_policy_tree/_thompson/_calibrate + monitoring reposition +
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
- `compare.variants.monitoring_recommendation` at src/pytyche/compare/variants.py:230.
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
  - `monitoring_recommendation(treatment, segment: DiscoveredSegment | None = None)` —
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
- NEXT: section 3a (hurdle unification) + 3.2/3.3 dataclass fields. KNOWN DESIGN
  POINTS to resolve at 3a Phase A: (a) new result fields must be kw_only
  (defaulted fields exist mid-inventory; pooling is no-default-by-spec →
  dataclasses.field(kw_only=True)); (b) fingerprint strategy — recorded baselines
  are RAW-ARRAY inputs; public wrapper takes observed → preserve fingerprints on
  the private helpers + add a wrapper-equals-helper bit-identity bridge test
  (wrapper adds no numerics), rather than inverting extraction to synthesize
  observed; (c) is_calibrated field (bcf-public-api delta) folds into 3.2's
  RESULT_FIELDS_SNAPSHOTS_V3 work; (d) check compose.py independent-composer
  current return type before drafting (3a.3 "populate channel-specific fields").
