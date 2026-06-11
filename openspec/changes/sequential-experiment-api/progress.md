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

## Batch 3 (2026-06-11) — §3 install/runtime [tasks 3.1–3.7]

Main-thread, Phase-A approved pre-compaction with owner amendment
(content-not-format: no warning-message substring asserts). What landed:
- Loop-delta amendments FIRST: the two literal-pinning scenarios
  (SetupReport `recommended_install` 'uv add' literal; warn-message
  literals) reworded to pin category/once-semantics/None↔non-empty
  switching; `openspec validate` green.
- 3.1 pyproject reshape: jax (CPU wheel) + bartz>=0.8.0 + numpyro → base
  deps; `[gpu]` = `jax[cuda12]` only. `uv sync --all-extras` clean (CUDA
  jax + editable bartz fork intact), uv.lock committed. **Owner
  re-confirmed the [gpu]-extra pattern mid-batch** after a pattern
  discussion (PyMC delegates GPU installs to backend docs; JAX/spaCy/TF
  use extras; PyTorch defaults CUDA on Linux at ~2-3 GB; install-time
  hardware detection isn't expressible in pip/uv metadata) — recorded as
  D14 in context-brief.
- 3.2 `src/pytyche/_data/calibration/` (empty, .gitkeep) + setuptools
  package-data globs; registry lists json stems.
- 3.3–3.6 `src/pytyche/setup.py`: frozen SetupReport + check_setup()
  (prints summary, returns report, idempotent, never triggers the fit
  warning); `_warn_if_no_cuda()` warn-once hook emitting
  `NoCudaWarning(UserWarning)`, wired into fit_continuous_bcf /
  fit_binary_bcf / fit_hurdle_bcf; env-var + filterwarnings suppression;
  top-level re-exports. jax imports stay function-local (`import
  pytyche` stays heavy-dep-free).
- 3.7 tests/test_setup.py: 12 tests red-first→green (11 fast + 1
  statistical tiny-fit wiring test, clustered_realistic n=200 through
  fit_continuous_bcf). conftest now sets PYTYCHE_SUPPRESS_GPU_WARNING=1
  suite-wide (owner-approved); warn tests un-suppress via monkeypatch.
- Evidence: fast tier 1057 passed / 21s; docs gates 68 passed; CLI
  pyright 0 on touched files; ruff clean. Not numerics-adjacent (wiring
  is pre-MCMC, warn-only): no GPU fingerprint re-run.

Carry-forwards:
- §7 must wire `_warn_if_no_cuda()` into the L1 internal `_fit_round`
  (task 3.5's fourth entry point; the three public entries are done).
- Install copy tasks 2.10 (install.md) / 2.11 (README) pair with this
  batch's surface — first up in §2.

## Batch 4a (2026-06-11) — §2 install copy [tasks 2.10, 2.11]

Main-thread (small, encodes the just-settled D14). installation.md:
GPU-recommended lead (`uv add 'pytyche[gpu]'`), CPU-only section with
warn-once + suppression, check_setup() verify section, not-on-PyPI-yet
admonition, frontmatter depends-on += src/pytyche/setup.py. README:
uv-led GPU-first install block + check_setup verify line. Docs gates 68
passed. Carry-forward: README Quick start still shows folded-away
fit_joint_hurdle_bcf + non-runnable unpack placeholder — fix with the
2.1 tutorial/quickstart re-audit.

## Batch 4b-i (2026-06-11) — §2 stubs rebase [tasks 2.2, 2.3]

Stub copied from the ARCHIVED L2 folder (docs/scratch source path was
stale) into the change folder; owner downgraded its status from
"binding" to NON-BINDING convenience digest (deltas are the contract;
stub = single-file implementer view; dies at archive). Reconciled to
the refreshed deltas: param `data_source=` → `generator=` (alias was
already `Generator`), + `min_segment_share=0.10`, Calibration =
shipped class + skip() sentinel only (from_sweep → calibration track),
SetupReport/check_setup mirror shipped code, CIs 80% (D6), Experiment
posterior-identity property, from_generator contract pinned (§8),
power marked deferred-v0.3+.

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

NEXT: §4 calibration wiring — 4.1 Calibration.skip() sentinel
(l2-analysis-primitives delta: module-level singleton;
apply_calibration(sentinel) raises TypeError), 4.2 fit-kwarg sugar
(remove the three NotImplementedError guards; kwarg delegates to
apply_calibration; equivalence test pins bit-identical sample arrays —
that test IS the numerics guarantee, no GPU fingerprint), 4.3 engine
on-path wiring deferred to §6/§7 (engine doesn't exist yet) — 4.4 K=2
artifact tests via LayeredCalibrationCorrection.from_directory.
