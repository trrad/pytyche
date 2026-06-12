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

## Batch 9 (2026-06-12) — consolidated reference pass [8.3 + 2.4 remainder] + 9.1 measurement

Main-thread. public.rst gains four 'Sequential experiments' sections
(experiment.sequential/.experiment/.recommendation/.simulate); the
sequential section carries the 8.3 Generator-contract prose (sim vs
real-data shapes; real-data operators record cell ids + platform
propensities into the reserved columns; truth ordering → alias
docstring). Coverage PUBLIC_MODULES +4; re-measured 113/114 = 0.9912
(baseline note updated; floor 0.98 unchanged; sole gap stays
target.SimulationResult, dies at §10). Autosummary surfaced four
broken docstring cross-refs in §7/§8 modules — fixed (private-module
ref → literal; unqualified Experiment/NextRoundPlan + wrong-path
Calibration refs qualified). Evidence: sphinx -W exit 0 (pipefail-
checked — earlier "exit 0" was tail's), docs suite 70 passed +
1 xfailed (dormant pre-L2 _XFAIL_DOCS entry), pyright 0, ruff clean.
Doc/wiring-only — provably no numerics; no fingerprint run.

**9.1 measurement recorded (docs-build budget):** 3-round K=3 loop
through the D19 adapter, JAX_PLATFORMS=cpu, seed=42, GeometricSchedule
initial=1000 growth=2.0 → round walls 244s (cum 1k) / 276s (cum 3k) /
363s (cum 7k), total 883s. Every advance fits the existing
nb_execution_timeout=900 per cell with ≥2.5× headroom on rounds 0–1.
Scaling strongly sublinear (2k→4k→8k extrapolates to ~480–550s worst
cell). Narrative at seed 42 lands the tutorial arc: CONTINUE
P(lift>0)=0.52 → CONTINUE 0.93 → SHIP 'treatment_1' P=1.00, 6–7
segments/round. Also confirmed live: GFR sweep timings record 0.0s
after sweep 1 (async-dispatch artifact — the 9a.3 honest-timing item)
and the fit path prints unconditionally from four sites (model.py
banners, gfr.py sweeps, cpu_gfr.py chains, convergence.py [i/N]
chunk lines).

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

NEXT: Batch 11 — tutorial rewrite: D21 treatment_names= kwarg + delta
amendment + tests; effect_scale recalibration at the GPU sizes (the
narrative arc); 2.1 remainder (15→12 cells, print→bare-expression on
the new reprs, D19 generator cell, GPU-scale prose); 9.3/9.4 wiring
(conf.py excludepatterns drop + CI docs-build/pages skip per D20) +
docs gates. Then Batch 12: 9.5 URLs + 9a.1 GIF + 9a.2 Colab + 9.6
owner review (tailscale). §10 deletion follows (13.2 parity smoke
BEFORE 10.2).
