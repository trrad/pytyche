# Progress — sequential-experiment-api

## Batch 1 (2026-06-11) — pre-implementation [tasks 1.3, 1.4] — compressed

K=3 sanity verified on dev GPU (clustered_realistic K=3 → pt.fit → all
engine-consumed shapes + L2 primitives behave); DecisionThresholds moved
verbatim to pytyche.contracts, importers updated, 58 focused + 3
reachability tests green. Carry-forward: K=3 template variant names are
`control`/`treatment_1`/`treatment_2` — check naming knobs at task 8.2.

## Batch 2 (2026-06-11) — §5 schedules/cells/policies [tasks 5.1–5.8]

Main-thread, Phase-A design owner-approved (incl. the one unpinned API call:
shipped policies resolve treatment names→indices via optional kw
`treatments=` universe; Uniform defaults to over-as-universe, TreePolicy
derives from allocation-map key order with explicit override). What landed:
- `src/pytyche/experiment/{__init__,schedule,cells}.py`: Schedule
  runtime-checkable protocol + Geometric/Fixed/Explicit frozen variants;
  Cell + `validate_cell_weights` (1e-6); Policy protocol +
  Baseline/Uniform/Tree variants with universe-validated name resolution.
- Top-level lazy re-exports (`Cell`, 3 policies, 3 schedules) + `__all__`.
- 32 contract tests (red-first) in tests/test_experiment/. Evidence:
  32 passed; CLI pyright 0; ruff clean; full fast tier 1212 passed.

Tier regression — RESOLVED (owner-flagged; commits 517b2fe + c7f960f):
~620s unmarked MCMC marked statistical; fast tier 681s → 20.2s with xdist
+ JAX_PLATFORMS=cpu; conftest tripwire + integration⇒statistical guards;
CI pytest-fast gating job; guidance synced (CLAUDE.md, CLAUDE-AGENT.md,
testing-philosophy, opsx templates, run-tests skill).

## Batch 3 (2026-06-11) — §3 install/runtime [3.1–3.7] — compressed

pyproject reshape (jax/bartz/numpyro → base; [gpu]=cuda12 only; owner
re-confirmed the extra pattern = D14); empty _data/calibration
package-data; pytyche.setup (SetupReport + check_setup + NoCudaWarning
warn-once wired into the three public fits; §7 still owes _fit_round);
12 tests; conftest sets PYTYCHE_SUPPRESS_GPU_WARNING=1 suite-wide.
Loop-delta literal-pinning scenarios amended (content-not-format).

## Batch 4a (2026-06-11) — §2 install copy [2.10, 2.11] — compressed

installation.md GPU-first + warn-once + check_setup verify +
not-on-PyPI admonition; README install aligned. Carry-forward: README
Quick start still shows fit_joint_hurdle_bcf + unpack placeholder (2.1
re-audit scope).

## Batch 4b-i (2026-06-11) — §2 stubs rebase [2.2, 2.3] — compressed

Stub copied from the archived L2 folder; owner downgraded to
NON-BINDING digest (deltas win; dies at archive). Reconciled:
generator= rename, min_segment_share, Calibration trimmed, 80% CIs,
posterior-identity, sim-adapter contract, power deferred.

## Batch 4b-ii (2026-06-11, in flight) — §2: tutorial audit + doc dispatch

2.1 AUDIT FINDINGS (tutorial draft vs refreshed deltas):
- Blocking API mismatches, FIXED now (decision-traceable): constructor
  carried dropped `hypothesized_segments` (D8) and
  `Calibration.from_sweep('clustered_realistic_v1')` (D3 — switched to
  skip()-default prose + uncalibrated-label explanation); check_setup
  prose named the dropped `bartz_mv_primitives_available` field;
  `compare.variants` SHIP-gate reference → ExpectedLossRule over
  `recommendation_summary`; "ε floors" → weight-floors wording; dead
  depends-on (target/sequential.py, compare/variants.py) → experiment/
  + analysis dirs; cross-tutorial TODO links wired to the 2.8/2.9 stub
  docs.
- NOT fixable yet (gated): generator-construction cell calls
  `pt.generators.clustered_realistic(K=3, seed=42)` — missing required
  template args AND the template returns a config tuple, not a
  Generator callable; final shape = §8 adapter API decision. 15→12
  cell restructure + 27 print → bare-expression conversions need the
  §6/§7 types + §9a reprs to exist. Round sizes (10k/20k/40k drafted)
  re-narrate at 9.1/9.2 build sizes; Colab carries GPU scale.
- Contract check: draft's `cell_obs.id` is CORRECT per the
  experiment-cells delta (`id`, not `cell_id`) — the type-stub digest
  had it wrong and was fixed (deltas win).
- Draft's extra history cell maps to the loop delta's
  history/state-accessors requirement — keep it scenario-bound (the
  design's 12-cell list is the minimum, not a cap).

Dispatched (first subagent dispatch of the change, background):
2.4-partial reference pages (public.rst sections for
pytyche.experiment.schedule/.cells/.setup + coverage-test module-list
sync + baseline bump-if-risen) + 2.8/2.9 stub docs with toctree wiring.
Allowlist excludes the tutorial (under main-thread audit concurrently).

Dispatch RETURNED clean: footprint exactly the allowlist (merge gate
passed); public.rst 'Sequential experiments' grouping + pytyche.setup
section; coverage-test modules synced; coverage 84/85→98/99 (2dp-floor
baseline unchanged, note re-measured — agent correctly let the file's
convention win over the prompt's literal wording); both stubs follow
the reserved-slot pattern. 2.5 canonical-tutorial framing added
main-thread after return (index.md was the dispatch's file while
running). Combined-state evidence: sphinx -W exit 0; docs tests 70
passed.

## Batch 4b-iii (2026-06-11) — §2 concept docs + scope [tasks 2.6, 2.7, 2.12]

sequential-targeting.md: L1 surface canonical up top (+tutorial
cross-ref); three-arm model → cell model; assign_and_observe hook
correction; script flags retired; v2-hte section cut; findings
reframed pre-release (numbers carried VERBATIM from f2070db-ported
content — owner challenged one paragraph mid-batch; verified
pre-existing via git show/log -S; the one genuinely-new word 'default'
was wrong and fixed to 'first-class' here AND in the dispatched
public.rst prose — schedule= is a required param, no API default).
overview.md: loop names pt.sequential_experiment; ε-clip step → cell
floors as drift-detection; sim-mode dress-rehearsal bullet (power API
v0.3+); + 'Scope and assumptions' subsection (2.12 site c). README:
'What pytyche is and isn't' (~100 words, site b). 2.12 site (a) =
sequential_experiment docstring → §7. Evidence: sphinx -W exit 0; docs
tests 70 passed.

§2 now closed except gated remainders (2.1 executable rewrite → §9;
2.4 sections for §6/§7 types; 2.12a docstring → §7).

## Batch 5 (2026-06-11) — §4 calibration wiring [4.1, 4.2] — compressed

Owner reversed the skip sentinel mid-batch (D15: None everywhere; no
skip constructor; artifacts amended pre-sync). apply_calibration(None)
→ TypeError at the single enforcement point; fit-kwarg sugar delegates
post-fit (bit-identical equivalence pinned on dev GPU, 121s); fast
tier 1058/20s. 4.3/4.4 engine scenarios deferred to §6/§7 (closed in
Batch 7).

## Batch 6 (2026-06-11) — §6 recommendation engine [6.1–6.5, 6.7–6.11] — compressed

First full three-phase dispatch. Engine = pure composition over L2
(allocation_map equality-pinned; graduation evidence recomputed via
recommendation_summary; provisional-Experiment-last history view).
Reviewer caught 3 HIGHs (realized-arm cell-observation conditioning;
droppable control; Explore missing treatments= universe) — all fixed
main-thread. Owner mid-batch: credible_interval_80 → parameterized
credible_interval(..., coverage=0.80). Fast tier 1097/21s.

## Batch 7 (2026-06-12) — §7 state machine [7.1–7.9, 4.3, 4.4, 6.6] — compressed

Three-phase worktree dispatch; D16 (plan carries PolicyTreeResult) +
D17 (reserved `cell` column) owner-ruled in Phase A; `_fit_round` stub
seam + fit_hurdle_bcf-by-name spy seam established (context-brief);
44 fast contract + 9 statistical e2e + 5 internals tests; reviewer
MEDIUMs (unknown cell ids, out-of-universe variants now raise) fixed
with delta scenarios. §6/§7-boundary GPU fingerprint: 14 passed (604s).
4.4 deviation recorded: e2e artifact built directly, not from_directory.

## Batch 8 (2026-06-12) — §8 sim adapter [8.1, 8.2, 8.2a, 8.4] — compressed

Worktree dispatch; D18 (K≥3-only adapter) + D19 (one-call API, tutorial
cell verbatim) owner-ruled; TreePolicy routing encoding via
extract_fit_arrays(plan.tree.observed).feature_names (brief entry).
Reviewer CRITICAL fixed: truth arrays permuted from generation order to
the round-concat contract (delta requirement + severity-degenerate
content test); MEDIUM: construction-time template-honored-K check.
K=3 two-round loop e2e green — the tutorial path runs E2E.

## Batch 9 (2026-06-12) — reference pass [8.3 + 2.4 rem.] + CPU 9.1 — compressed

public.rst +4 experiment.* sections incl. the Generator-contract prose;
coverage modules +4 (113/114 = 0.9912); autosummary-surfaced docstring
cross-refs fixed. CPU sizing characterized (1k/2k/4k → 244/276/363s,
seed-42 SHIP arc) — superseded as the budget by D20's GPU ruling.

## Batch 10 (2026-06-12) — 9a.3 interactive-UX bundle [9a.3; D20–D23 recorded]

Owner question set answered four ways (brief D20–D23):
- **D20 REVERSES the D4 CPU pin:** the tutorial executes on GPU at
  semi-real scale (~50k→100k→200k) — "the whole point of the lib is
  that you can do realistic experiment sized fits on consumer hardware
  in ~10 minutes"; this machine becomes the GPU CI runner as needed;
  CI docs-build/pages jobs are skipped until then (docs-tests stays).
  §9/12.1 task text + design.md execution-strategy amended.
  **GPU 9.1 measurement (Quadro RTX 5000, seed 42):** 50k→131.7s
  (0.74GiB) / 150k cum→274.8s (0.99GiB) / 350k cum→601.7s (2.32GiB
  peak), total 1008s — every cell under nb_execution_timeout=900.
  CARRY-FORWARD: at effect_scale=0.3 round 0 already SHIPs at P=1.00 —
  recalibrate effect_scale (smaller = more realistic) at the rewrite
  so the cold-start arc survives.
- **D21** adapter gains `treatment_names=` (implement + delta with the
  Batch-11 rewrite). **D22** progress= + tqdm approved. **D23** repr
  design approved.

9a.3 landed main-thread, red-first (red evidence via git-stash of src/):
- Reprs: `__repr__` + `_repr_html_` on Experiment (round dashboard;
  no posterior dump), NextRoundPlan, CellObservation, SetupReport
  (repr == printed summary); GraduationCandidate text repr. Loop delta
  gained the notebook-rendering requirement + scenarios.
- progress=False default now SILENT: all four unconditional fit-path
  print sites gated (model.py banners, gfr.py sweeps, cpu_gfr.py
  chains, convergence.py [i/N] — the reporter is pure computation now;
  the print-only ⚠ DIVERGENT marker became the recorded
  `tau_hat_divergent` trajectory field). progress=True renders tqdm
  (GFR sweeps, MCMC chunks w/ R-hat postfix) + a loop round banner;
  threading pinned by the e2e fit spy. tqdm → base deps (lock delta =
  tqdm only). Deltas: loop constructor + fit_hurdle_bcf signature
  requirements + verbosity/honest-timing requirement (3 scenarios);
  both signature-snapshot contract tests amended.
- Honest GFR timing: block_until_ready before each sweep timestamp;
  phase_timing.gfr_sweeps strictly positive (statistical pin) — the
  observed 0.0s async-dispatch artifact is gone.
- Evidence: red 12 fast + 2 statistical fails for the right reasons;
  green test_reprs 14 + test_fit_progress 2 (40s) + e2e spy 3 (128s) +
  fast tier 1286/20.75s; pyright 0; ruff clean; validate green; GPU
  fingerprint run at this boundary (conservative — model.py/gfr.py
  touched; edits are barrier+presentation, provably non-numeric).

## Batch 11 (2026-06-12) — tutorial gate [2.1, 9.1–9.4, D21; + README quickstart]

The executed-tutorial contract is CLOSED: the canonical tutorial runs
end-to-end at docs-build time on the dev GPU at semi-real scale.

- **D21 treatment_names=** on the adapter (red-first, 4 contract tests
  incl. truth-arrays-identical-under-rename; delta scenario): renames
  bundle variants + the frames' `variant` column post-generation
  (truth positional → presentation-only). The tutorial keeps its
  low_promo/free_ship story.
- **Effect-scale calibration (GPU probes, seed 42, round 0 @50k):**
  0.3 → SHIP P=1.00 (no arc); 0.05 → CONTINUE P=0.63, unstable
  segments, too slow to mature by 350k; **0.1 chosen** — full confirm
  run: CONTINUE 0.93 (no graduation) → SHIP 0.98 (first candidate,
  mobile deep-browsers) → SHIP 1.00 (3 candidates, one sustained 3;
  policy RPV 2.80 vs uniform 2.54 vs oracle 2.86 ≈ 81% of
  oracle-over-uniform captured; truth rmse 0.83→0.47→0.28); rounds
  132/242/472s = 846s.
- **2.1 rewrite landed:** ~14 cells on the design's 12-cell map;
  bare-expression cells on the 9a.3 reprs; D19+D21 generator cell; GPU
  prose ("about fifteen minutes on a single consumer GPU"); narrative
  trued to the confirm run, hedged against GPU nondeterminism.
  CellObservation rendering now labels intervals `model [..]`
  (empirical point vs posterior interval are different sources — an
  uncalibrated interval can sit away from the point; unlabeled it read
  as a bug in the first rendered dashboard).
- **9.3/9.4 wiring:** conf.py excludepatterns → [] (+ NEW
  tests/test_docs/test_execution_wiring.py pinning mode=cache and
  empty excludes); CI docs-build + pages → `when: never` with
  re-enable comments (docs-tests stays); timeout 900 untouched.
  CLAUDE.md executed-tutorial conventions updated to the D20 reality.
- **First executed build failed — three durable traps recorded in the
  brief:** (1) sphinx's autodoc imports reach import-time jnp
  constants → backend init + 75% preallocation IN THE SPHINX PROCESS
  → the tutorial kernel OOM'd at round 2; fix:
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` set in conf.py (verified
  live: sphinx 132MiB, kernel ~2GiB, zero CUDA errors). Follow-up
  candidate: lazy/host-side import constants (numerics-adjacent).
  (2) myst-nb caches FAILED executions and silently re-renders the
  traceback page with exit 0 — recovery = delete the nbproject row +
  touch the .md (doctree cache skips unchanged sources). (3) GPU fits
  are not bit-reproducible at fixed seed (P 0.93 vs 0.92; 6 vs 3
  segments across runs) — prose never pins exact decimals.
- **README quickstart** rewritten to the live surface (pt.generate →
  pt.fit → .analyze(); snippet executed-verified) + adaptive-loop
  pitch line. CARRY-FORWARD finding for the owner:
  first-hurdle-bcf-fit.md still demonstrates the DEAD raw-array
  fit_hurdle_bcf signature — its strict-xfail _XFAIL_DOCS entry claims
  it's waiting on L2, but L2 landed and REMOVED that signature, so the
  blocks fail for the wrong reason and the gate never forces the
  rewrite. L2 doc-polish scope; needs its own pass.
- Evidence: build 4 = sphinx -W exit 0 with fresh execution (zero
  CUDA errors, no traceback, all rounds rendered incl. round-2 SHIP,
  UncalibratedWarning + SetupReport + labeled scoreboard visible,
  low_promo throughout); docs suite 72 passed + 1 xfailed; fast tier
  1292/20.32s; ruff clean; pyright 0 (touched files); validate green.
  Adapter rename + repr labeling are presentation-only — no numerics;
  no fingerprint re-run (the 9a.3-boundary run just passed).

## Batch 11b (2026-06-12) — owner first-review fixes [rendered outputs]

Owner's first review of the built page: "outputs very messy, several
warnings errors and very poor information hierarchy/presentation."
Root causes were MINE — I had grepped the page for targeted strings
instead of reading every cell's rendered output. Fixed + re-verified
cell-by-cell (zero unexpected outputs):
- Noise: tqdm.auto → tqdm (ipywidgets TqdmWarning in the generator
  cell); TF_CPP_MIN_LOG_LEVEL=3 in conf.py (XLA C++ alarms ARE
  captured into cell stderr — contrary to my earlier fd-2 assumption);
  UncalibratedWarning stacklevel 2→3 (the library path was leaking
  into published output; now attributes to the reader's next(exp)).
- Hierarchy: AnalysisResult._repr_html_ (comparisons/segments/
  recommendation tables — the analysis cells were the worst text
  walls; loop-delta requirement extended); GraduationCandidate renders
  rule DESCRIPTIONS ('clauses=' banned from renderings, pinned);
  tutorial shows candidates[0] (empty graduation → loud build failure,
  not a rendered []).
- Evidence: fresh-execution sphinx -W green; docs 72+1; fast tier
  1293/20.91s; pyright/ruff/validate green. LESSON (process): page
  verification = read EVERY cell's outputs from the executed .ipynb,
  never grep the html for expected strings.

## Batch 11c (2026-06-12) — owner re-review: pandas-grade tables + prose + viz cells

Owner re-review rounds (live, three iterations):
- **Tables now actually pandas-grade.** Root cause found by LOOKING
  (playwright element screenshots at portrait 1200px — the owner had
  to demand it; the notebook-JSON dump scored a visually-bad page
  clean): furo ships NO styling for `table.dataframe`. Fixes: all
  reprs render via pandas `to_html` (Jupyter/Colab/theme `dataframe`
  class); NEW `docs/_static/pytyche.css` (collapsed grid, header rule,
  striping) wired via `html_css_files`; point+CI merged into single
  NON-BREAKING tokens (` ` — split columns wrapped mid-bracket).
  AnalysisResult._repr_html_ added (comparisons/segments tables; loop
  delta requirement extended); GraduationCandidate renders rule
  DESCRIPTIONS ('clauses=' banned, pinned).
- **Noise killed:** tqdm.auto→tqdm (ipywidgets TqdmWarning);
  TF_CPP_MIN_LOG_LEVEL=3 in conf.py (XLA C++ alarms ARE captured into
  cell stderr); UncalibratedWarning stacklevel 2→3 (library path was
  leaking into published output). ipywidgets decision DEFERRED to the
  Colab companion (bars don't render in executed pages — owner note in
  brief).
- **Prose tightened (owner: too much preamble, weak outcomes list):**
  opening cut ~8 blocks → 2 (hook + consumer-GPU value prop);
  workflow/knobs/honesty links moved to an expanded What's-next;
  candidates cell shows candidates[0] (empty graduation → loud build
  failure).
- **Viz pulled forward:** plot_cells(plan.cells) + 
  plot_segment_intervals(r2.analysis.segments) cells in the tutorial.
  The executed build caught plot_cells reading `.name` — the shipped
  L1 Cell carries `.id` (L2 viz was written against drafted stubs);
  fixed, AND the same sweep found+fixed the latent twin in
  experiment_evolution_gif (`.cells`/`.tree` → the shipped
  `cells_shipped`/`next_recommendation.tree`) BEFORE 9a.1 hit it.
  Stubs renamed to the real field names + a real-Cell bridge test
  (bridge-transfer pattern — duck stubs alone let the rename slip).
- Cache lesson extended (brief): the jupyter-cache keys on CELL
  content — library-side repr changes silently reuse stale outputs;
  clear nbcache rows too. Visual verification (playwright element
  screenshots, read as images) is the standing page check.
- Evidence: fresh-execution sphinx -W green; screenshots verified
  clean at 1200px portrait (scoreboard/analysis/plan tables, both
  figures, setup block); docs 72+1; fast tier 1294/20.59s;
  pyright/ruff/validate green; viz suite 16 passed.

## Batch 12 (2026-06-12) — 9a.1 GIF + 9a.4 tree polish + D24 spin-off + live notebook

- **D24 (owner): Colab companion spun off** to its own follow-up gated
  on installability (bartz release engineering) — filed in the post-L2
  ledger with the import-time-jnp and stale-first-fit-tutorial
  findings; tutorial's Colab TODO note removed (closes 9.5);
  ipywidgets decision rides the follow-up.
- **Live notebook instead (owner request):** jupytext export of the
  tutorial + Jupyter Lab on :8899 (token pytyche-review) over
  tailscale, GPU-backed venv; notebooks/ gitignored (regenerable).
- **9a.4 policy-tree polish (owner: "worth adding some polish"):**
  plot_policy_tree renders the POLICY — condition-only splits; leaves
  = leading arm + Thompson allocation + segment share + stability,
  arm-tinted; sklearn's classifier annotations banned via its EXACT
  emission strings ("value = [" etc. — the owner called out my first
  bare-word pins as dumb, correctly: a basket_value feature would trip
  them); leaf-count-aware figure sizing (sklearn spaces leaves evenly
  — fixed-width canvases overlapped at 4+ leaves); True/False arrow
  labels filtered by bbox-presence with a loud node-count guard.
- **9a.1 GIF:** rendered from the tutorial's seeded run (3 frames,
  2060×550, 90KB; constant canvas sized for the widest round), frames
  visually verified at 4- and 6-leaf rounds, embedded in the history
  section, committed at docs/_static/. The render script pickles the
  per-round (cells, tree) extracts to /tmp so GIF layout iteration
  costs seconds, not a 14-min refit.
- **Prose pass (owner: repr-narrating prose is waste):** setup
  paragraph cut to the two non-self-evident sentences (CPU caveat +
  calibration anchor link); "returns bool" filler and the
  dashboard-enumeration sentence cut; a CONTINUE-vs-SHIP prose pin I
  almost added was removed (GPU nondeterminism + prose is not
  build-verified).
- Evidence: viz suite 17 passed; sphinx -W green (cells unchanged →
  cached execution; only prose+asset moved); GIF embed + setup section
  verified via playwright on the served page.
- Owner GIF re-review amendments: 1s/frame was unreadably fast →
  fps: float = 0.2 default (5s/round); the reading surface is now
  THREE per-round static panels (bar|tree, rendered from the pickle —
  no refit) stacked in the history section; the animation moved to the
  intro as the loop hook. The owner is simultaneously drafting an
  allocation public doc in ANOTHER session (their working-tree edits:
  concepts/, how-to/, conf.py publishing-split, allocation-policy
  design notes — never stage those here); that doc may also embed the
  GIF — it's a shared _static reference, no move needed.

## Batch 13a (2026-06-12) — policy-tree stacked-leaf fill + legend [owner idea]

plot_policy_tree leaves now fill as stacked per-arm bands proportional
to Thompson shares (leader first) + arm legend; flat leader tint
replaced. Real bug found by LOOKING: clipping bands by the live text
patch breaks under savefig(bbox_inches="tight") (axes origin shifts
after zorder-1 bands clip against pre-shift geometry) — fixed by
freezing the rounded clip path into data coords. Band-proportionality
+ legend tests added (viz 19 passed); GIF + 3 panels re-rendered from
the pickled extracts; site rebuilt. Commit f78b2d6.

## Batch 13b (2026-06-12) — §10 deletion + §13 verification [10.1–10.4, 13.2, 13.3]

- **13.2 parity smoke RAN PRE-DELETION (the gate for 10.2):**
  clustered_realistic K=2, effect_scale 1.0, 2 rounds × 2k, seeds
  11/23/47, matched BCF settings; public side via custom K=2
  plan-driven generator mirroring the legacy realization; legacy
  scored like-for-like (shipped tree applied deterministically to
  cumulative visitors). Ranges interleave: rmse 9.09–9.61 vs
  9.52–9.87; acc 0.695–0.801 vs 0.705–0.799; rpv_policy 11.08–11.83
  vs 11.11–11.89; DGP-only uniform/oracle agree as predicted. Both
  capture ~87–97% of oracle-over-uniform. PASS.
- **10.1 relocation:** scripts/sweep_dgp.py carries the verbatim
  DGP-class closure (oracle_bias_test.py is a second surviving
  consumer beyond calibration_sweep_v2 — shared module over inline);
  stream-identity pinned (5 draws/sampler asdict-equal vs original).
- **10.2 deletion total:** target/ package + 3 scripts; __init__
  lazy-map/TYPE_CHECKING/__all__; test_contract + coverage-list
  touchpoints; public.rst legacy section, internal.rst section,
  glossary depends-on → src/pytyche/experiment, research docstring;
  stale autosummary stubs. 10.3 ran as red-first SCAFFOLDING then was
  removed (owner ruling: no permanent we-deleted-it test; it caught a
  __pycache__ namespace-package leftover en route). 10.4: dvc/params
  grep clean, CLI surface unchanged.
- **13.3:** TestRealDataMode (3 statistical tests, 178s) — calibrated
  (data, None) e2e: truth_comparison None, artifact applied, zero
  warnings; uncalibrated 1-round: exactly one UncalibratedWarning.
- **Pre-existing breakage fixed:** yesterday's validator hardening
  (unquoted-date rejection, 1892bf1) landed without its sweep — 18
  fast-tier docs tests failed on fixture/live-corpus unquoted dates.
  Quoted 4 test fixtures + 12 live docs; added the missing rejection
  test (test_unquoted_yaml_date_fails). Fast tier 1300 passed.

NEXT: 13.1/13.4 formalization (map executed-build + contract-suite
evidence; run the L1 contract layers once), 12.2 performance section
in sequential-targeting.md from the 9.1 GPU numbers (+12.1 remainder
note), §11 gate runs, then §14 (validate, /opsx:verify, wheel check,
uv sync check, 14.5 sweep) → sync → archive. OWNER items: 9.6 + 14.6
review-state bumps, 11.5 glossary bump, 4.4 deviation acceptance.
Owner findings queue: stale first-hurdle-bcf-fit doc.
