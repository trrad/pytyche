# Next-session carry-forward — 2026-05-26

Concise pickup notes for the post-compact session. Companion to
`perturb-investigation-2026-05-26.md` (the detailed post-mortem) and
`large-n-calibration-literature-2026-05-26.md` (the literature survey).

## What's settled

1. **Stage B (subtree-scoped lml refactor) is dead** — slower than
   Stage A (1374s vs 1116s at n=5k Pratola matched, 5 seeds), no cov90
   benefit (mean Δ = −0.017 ± 0.023, not significant). Revert + commit
   Stage A keeper tests.
2. **Stage A perturb depth-by-depth restructure (`bartz-ref@4253a6a`)
   stays**. Real ~2.9× speedup over `fef9dae` heap scan; byte-equivalent
   chain output. The depth-parallel vmap-over-same-depth-positions IS
   the canonical Pratola-survey-2021 parallelism — keep it.
3. **Calibration architecture**: SBC + scale/knob-aware R(p) at recorded
   nominal levels, with multiplicative width inflation
   (conformal-style) for the extremes. Empirically validated within-DGP-
   family at n=250k: corrected cov within 0.001 of nominal for cov ≤
   0.80.
4. **Causal isotonic calibration** (van der Laan 2023) — adjacent
   capability, NOT primary. Pytche's miscalibration is variance, not
   bias; causal isotonic targets bias. Documented opt-in for users with
   point-bias-dominated DGPs from their own simulator.
5. **Cross-channel EIF for p·m** — closed. Algebraically equivalent to
   `gate_rpv` in `correction.py` per math subagent + verified algebra.
   Inherits the same IPW-noise-blowup failure mode. Not a path forward.
6. **CUTE-DSL perturb kernel** — closed. Wrong workload shape for
   tensor-core specialization (gather/scatter heavy, no GEMM
   substructure). Realistic ceiling 1.5-2.5× for CUTE-DSL specifically;
   Pallas would dominate it on this workload anyway. Engineering cost
   2-8 weeks for partial gain on a step whose cov90 ceiling at n=250k
   is already known to fall short of nominal.
7. **The Friedman/bartz n-sweep table** is a genuinely publishable
   empirical contribution — no fixed-DGP (n, coverage) scan for
   BART/BCF at production n exists in the literature.

## Active deferrals (visible, not abandoned)

These are research directions to track but explicitly behind the
calibration work in priority:

- **Pallas perturb kernel** — if the cross-DGP SBC sweep reveals
  perturb specifically helps R(p) transfer, revisit. ~2-4× speedup
  ceiling; ~2-8 weeks engineering. Don't build speculatively.
- **TwiggyBART (Kim & Rockova 2025)** — subtree-level attach/detach
  moves; polynomial mixing without "hierarchical connectivity" (the
  regime causal DGPs operate in). Conceptually similar cost to perturb
  but addresses a different mixing pathology. Not yet implemented in
  any production library.
- **PG-BART / particle Gibbs** — global tree proposals via SMC.
  Mixing-targeted alternative.
- **OpenBT at n=50k as calibration reference** — would tell us whether
  the cov ceiling we observe is BART-class or implementation-specific.
  Cheap experiment, not on critical path.
- **Per-fit kernel-launch-overhead profiling of Stage A perturb**
  (`jax.profiler.trace`) — would tell us how much fusion vs sparse
  rewrite would buy. Half-day exercise; only worth doing if perturb
  returns to the critical path via #1.

## What the next session should actually do

User's framing: "openspec change down the line, and some overall code
and doc cleanup before writing new code. but many of the parts
required for the SBC sweep are already written."

Order of operations:

1. **Cleanup phase** (no new feature code):
   - Stage B revert in `bartz-ref` + commit Stage A keepers
     (`TestStepPerturbSubtreeLmlAtMaxDepth`,
     `tests/_stage_a_perturb_reference.py`).
   - Fold this session's findings into
     `docs/concepts/bcf-calibration-at-scale.md` — replace the
     binary Donsker/mixing framing with the multi-mechanism picture;
     record the empirical n-sweep data; note causal isotonic is
     opt-in not primary; record the R(p) ceiling finding.
   - Cleanup `docs/scratch/` — the three session docs (perturb
     investigation, literature, this carry-forward) should probably
     be promoted or archived after the openspec change lands.

2. **OpenSpec change** (probably `pytyche-calibration-architecture`):
   - Spec the layered correction primitive (R(p) + multiplicative
     inflation).
   - Spec the deployment-time application path.
   - Spec the DGP-class matcher.
   - Spec the user-facing concepts hierarchy.
   - Spec what the shipped pre-built correction set contains.

3. **Implementation prerequisites** before any SBC sweep:
   - Multiplicative width-inflation correction (~50 LoC in
     `fit_sbc_correction.py` + a deployment primitive in
     `pytyche.calibrate`).
   - `LayeredCalibration` primitive integrating both stages.

4. **Pilot SBC sweep** (after the above): single-DGP train + cross-DGP
   test at one scale (n=250k). Tells us whether the calibration object
   generalizes off-distribution. Multi-DGP train is the long-term goal
   per the user's framing, but single-DGP-train-with-cross-DGP-test is
   the right starting point.

5. **Iterate on architecture** based on what the pilot shows.

## Open API/concept questions to settle in next session

1. Does the library ship pre-fit calibration curves with the package
   (and what taxonomy of standard DGPs)?
2. How does the user's simulator interact with shipped curves? DGP-
   class matcher mechanics?
3. Does SBC sweep run automatically on first `fit()` call, or as a
   separate explicit step?
4. Where do `scale_features` (n, estimated_sigma, etc.) come from at
   deployment?
5. What does the DGP-class matcher do for OOD — hard reject, soft
   warning, confidence weighting?
6. How is `ClaimLevel` provenance surfaced for layered calibration?
7. Causal isotonic positioning — adjacent doc-only mention, OR a real
   opt-in primitive with API surface?

## Longer-term research framings (user's notes)

The library's user-facing workflow concept:

> Step 1: simulate your DGP
> Step 2: scale/knob-aware SBC calibration
> Step 3: use in HTE discovery / sequential targeting loop

Includes:
- Shipping pre-built correction curves for standard DGP sets.
- Flexible utilities for users to simulate their own DGPs via
  programmatic AND agentic methods (small LLMs etc.).

The multi-DGP SBC training approach is the long-term goal (more
robust, better generalization). Single-DGP starting point is just a
pilot to validate the architecture; the production library should
naturally extend to multi-DGP training.

## Open questions explicitly NOT settled

These came up but weren't resolved this session and are worth flagging:

1. **Whether the 0.83 R(p) ceiling is "thin posterior tails" vs
   "recording limit imposed by the fixed quantile list."** Posterior
   draws aren't saved per-fit, so we can't introspect from existing
   data. Switching to multiplicative inflation makes this question
   academic for shipping, but it's worth answering for understanding
   what perturb actually does at scale.
2. **Severity-channel vs binary-channel calibration patterns at
   production scale.** I over-claimed severity was the catastrophic
   channel; across 25 configs the medians are similar (~0.6 for both).
   The composed RPV cov90 isn't dominated by severity narrowness in
   the typical case. Open question: what DGP knobs predict the
   severity-cov collapse on the worst configs?
3. **Whether R(p) trained on one DGP family transfers to another.**
   The pilot SBC sweep is designed to answer this. Until it runs we
   don't know if per-family R(p) + DGP matcher is needed, or whether
   a single robust R(p) covers most cases.

## Branch state at compact

- `pytyche feat/hurdle-bcf-nonlocal-mh-moves`: uncommitted
  - `docs/scratch/perturb-investigation-2026-05-26.md`
  - `docs/scratch/large-n-calibration-literature-2026-05-26.md`
  - `docs/scratch/next-session-carry-forward-2026-05-26.md` (this file)
  - `scripts/expl/` — multiple exploration scripts from this session
    (`stage_a_longchain_perturb_scale.py`,
    `stage_a_scale_bench_with_cov90.py`,
    `perturb_multiseed_runner.py`,
    `perturb_multiseed_orchestrate.sh`,
    `pratola_n5000_perturb_stageA.py`,
    `pratola_n5000_perturb_fef9dae.py`,
    `perturb_clean_parity.py`,
    `leaf_actual_consistency.py`,
    `stage_b_parity_at_production.py`,
    `perturb_speed_benchmark.py`,
    `pratola_n5000_noperturb.py`)
  - `runs/` — multiple sweep artifacts:
    `perturb-multiseed-stageA-vs-B-2026-05-26/`,
    `stage-a-scale-bench-2026-05-26/`,
    `stage-a-longchain-2026-05-26/`,
    plus extended dirs under
    `pratola-n5000-matched-2026-05-15/bartz-adapt-{fef9dae,stageA}/`
    and fresh R(p) corrections under
    `cal_sweep_v2_20260509_*/corrections/`.

- `bartz-ref feat/hurdle-bcf-nonlocal-mh-moves`: uncommitted
  - `src/bartz/mcmcstep/_step.py` — Stage B subtree-scoped refactor
    (to be REVERTED).
  - `tests/test_step_nonlocal.py` —
    `TestStepPerturbSubtreeLmlAtMaxDepth` (keep),
    `TestStepPerturbChainRegression` docstring update (keep),
    `TestStepPerturbStageBParityVsStageA` (decide on revert).
  - `tests/_stage_a_perturb_reference.py` (keep).
  - `/tmp/bartz-fef9dae` and `/tmp/bartz-4253a6a` git worktrees —
    can be cleaned up after revert.
