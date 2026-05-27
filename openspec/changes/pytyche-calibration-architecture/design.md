## Context

**Empirical anchor.** Session-6 work (`docs/scratch/perturb-investigation-2026-05-26.md:185-216`, `docs/scratch/next-session-carry-forward-2026-05-26.md`) measured perturb's cov90 lift across scales:

| n        | chain (a+s+d) | no-perturb cov90 | +perturb cov90 | Δ      |
|----------|---------------|------------------|----------------|--------|
| 5,000    | 500+5k+5k     | 0.687            | ~0.88          | +0.19  |
| 250,000  | 500+5k+5k     | 0.60             | 0.748          | +0.15  |
| 500,000  | 100+100+200   | 0.55             | 0.55           | ~0.00  |

Perturb is a real algorithmic gain at small n but caps below nominal at production n; at n=500k short-chain the lift evaporates. The session-6 brief concludes "the cov90 gap at large n is not a perturb-shaped problem end-to-end. There's a residual gap that this MCMC move cannot close."

**Mechanism framing.** `docs/concepts/bcf-calibration-at-scale.md:13-32` describes two competing hypotheses for the cause:
- Hypothesis A: Donsker-class failure of piecewise-constant ensembles (originally posited).
- Hypothesis B (added 2026-05-17): tree-structure mixing failure.

The session-6 brief: "The remaining gap ... looks structural. Posterior overconcentration ... is not addressed by perturb-on-cutpoints. This is consistent with the docs' Working Hypothesis A but the evidence is indirect." The calibration architecture explicitly does NOT take a position on which hypothesis dominates — both produce the same observable (posterior too narrow at production n), and the calibration response works regardless.

**Existing infrastructure.** Pytyche already has:
- `scripts/fit_sbc_correction.py:44-71` — `fit_coverage_correction` produces non-parametric R(p) via sklearn isotonic, validated to <0.001 corrected coverage gap on sub-ceiling levels per session-6 SBC validation.
- `scripts/calibration_sweep_v2.py` — SBC sweep harness with `--resume`, variable-DGP sampling via `run_dgp_sweep.sample_config()`, per-fit `summary.json` + per-sweep `aggregate.csv`.
- `src/pytyche/target/sequential.py:540-557` — `_apply_coverage_correction` consumer at sequential-targeting fit time.
- `src/pytyche/bcf/config.py:207-252` — `JointGPUBCFResult` with full posterior draws `rpv_cate_samples: (n, S)` in float32 (the natural calibration target).

The missing pieces are: (1) past-ceiling handling, (2) a post-fit deployment primitive for general consumers, (3) versioned artifact tracking for the sweeps that produce corrections.

## Goals / Non-Goals

**Goals:**
- Ship a deployment-ready post-fit calibration primitive (`apply_layered_calibration`) usable from any `JointGPUBCFResult` consumer, not just sequential targeting.
- Provide past-ceiling extrapolation via a 1-parameter Gaussian scale family fit against the observed R(p) curve so the parametric form respects empirical non-Gaussianity at recorded levels before extrapolating.
- Establish versioned experiment tracking (dvclive + DVC + manifest schema) for SBC sweeps from day 1, with reserved per-capability extension keys so future workflows (Thompson sampling sweeps, microbenches) share the manifest layer.
- Validate within-family transfer empirically via a 100-train + 10-test DGP pilot at n=250k with a pre-registered decision rule and diagnostic plot as the primary acceptance artifact.

**Non-Goals (this change):**
- Cross-family transfer (Friedman synthetic, new generator templates). Requires building a generator-family abstraction; deferred.
- DGP-class matcher for arbitrary user DGPs. Greenfield (`src/pytyche/generate/` only has the v2 family); deferred.
- Auto-SBC-on-fit() integration. The pilot validates the primitive standalone; integrating SBC into `fit_joint_hurdle_bcf` is a separate API question.
- Scale-aware R(p) (conditioning on n, num_trees as features). The pilot is single-scale (n=250k); scale conditioning becomes interesting once we have multiple validated scales.
- `ClaimLevel` provenance surfacing at calibration time.
- Causal isotonic adjunct (van der Laan 2023) — adjacent capability that calibrates bias, not variance; closed in session 6 as not the primary fix for our use case.
- Bridging the existing `_apply_coverage_correction` consumer in sequential targeting to the new layered API. Sequential targeting's consumer continues using the existing R(p) JSON contract unchanged; bridging is a separate task.
- Pre-fit calibration curves shipped with the package. The pilot produces a correction for one specific DGP family; package-shipped curves require a taxonomy decision.
- Remote DVC storage configuration (S3 / GCS / GitLab artifacts). Pure local DVC in minimum-viable scope.
- Interactive exploration dashboards (Aim, Panel, Plotly). Pilot relies on matplotlib outputs read directly from dvclive files.

## Decisions

### D1: Non-parametric R(p) + parametric scale-family inflation, not unified

**Decision:** Layer 1 is non-parametric R(p) inversion (existing infrastructure). Layer 2 is parametric 1-parameter Gaussian scale family. Hard switch at the R(p) ceiling. No unified or layered-everywhere approach.

**Why:** R(p) is mechanism-agnostic and doesn't assume posterior shape; it works empirically where data exists (validated at <0.001 gap below ceiling). The R(p) ceiling is structural — at production n the posterior is so concentrated that no quantile reaches the desired coverage; reaching past requires artificially widening, which is necessarily parametric. The two tools target two regimes; combining them as a single tool (e.g., parametric everywhere) throws away the non-parametric calibration's empirical guarantee where it works.

**Alternatives considered:**
- **Joint parametric replacement** (drop R(p), use only multiplicative inflation): simpler API, but throws away the non-parametric calibration on the range where it's empirically validated. At moderate quantiles where the posterior may be non-Gaussian (e.g., hurdle p×m products), the parametric assumption degrades calibration quality. Rejected.
- **Layered everywhere** (both apply at every level): risk of double-counting; hard to attribute. The carry-forward doc explicitly frames the two as separate regimes ("SBC R(p) at recorded levels + multiplicative correction at extremes"). Rejected.

### D2: 1-parameter Gaussian scale family for inflation, fit against the observed R(p) curve

**Decision:** Use a 1-parameter scale family where the model `actual(p) = 2Φ(c·Φ⁻¹((1+p)/2)) − 1` is fit by least-squares against the observed (nominal, actual) pairs from the recorded levels in `aggregate.csv`. The fitted `c` is the only learned parameter; extrapolation past the ceiling uses this fitted shape.

**Why:** BvM concentration at production n gives approximately-Gaussian posteriors as the natural starting model. Other sources of error (DGP misspecification, MCMC noise, finite-sample variance) dominate ±1pp; the parametric simplification's error is in the noise floor for production use. Fitting `c` against the recorded R(p) curve (rather than assuming pure Gaussian c=1) lets the parametric form respect whatever non-Gaussianity is empirically observed at moderate quantiles before extrapolating.

**Alternatives considered:**
- **Zero-parameter Gaussian (c=1)**: simplest, no fit needed. Rejected because it doesn't respect empirical non-Gaussianity at recorded levels and would force the parametric form through arbitrary anchor points.
- **2-parameter (Gaussian scale + t-distribution df)**: more expressive, captures heavier tails. Rejected for the pilot because 12 (sparse-at-extreme) recorded points per fit are probably too few to identify both parameters robustly; risk of overfitting in the extreme regime where the parameters most matter.

### D3: Hard switch at the R(p) ceiling, with mandatory diagnostic plot

**Decision:** Below the empirically-observed R(p) ceiling (`max_recorded_actual` in the fitted correction): use R(p) inversion + naive quantile read. At/above the ceiling: anchor at `(max_recorded_nominal, max_recorded_actual)`, apply Gaussian z-score ratio multiplier to the half-width. The transition is a hard switch. A matplotlib diagnostic plot showing the R(p) curve + parametric extrapolation + boundary marker is the primary acceptance artifact for the pilot.

**Why:** Hard switch is the simplest design; the diagnostic plot lets us verify the boundary behaviour empirically rather than designing speculatively. User noted decision-rule artifacts (sequential targeting allocates by interval inclusion; a discontinuous correction at the boundary could cause small input changes to produce large output changes) are a real concern — the plot is the gate. If the plot reveals pathological discontinuity, the follow-up is a smooth-blend variant (logistic blend in a transition window).

**Alternatives considered:**
- **Smooth blend in a transition zone**: cleaner conceptually; eliminates the discontinuity-risk by construction. Rejected as the starting point because (a) the simpler hard switch may be sufficient given the parametric form is fit against the R(p) curve (continuity at the boundary is a fitting goal); (b) we don't yet know empirically whether the discontinuity is in the noise floor or pathological. Diagnostic-first.
- **Parametric everywhere with R(p) as sanity check**: discussed in D1; rejected.

### D4: Operate on `rpv_cate_samples` directly, return endpoints + provenance

**Decision:** `apply_layered_calibration(result, correction, desired_coverage) → CalibratedIntervals` reads `result.rpv_cate_samples` directly. R(p) regime: compute `np.quantile(rpv_cate_samples, [(1-n*)/2, 1-(1-n*)/2])` at the R(p)-inverted nominal `n*`. Scale-family regime: anchor at the recorded ceiling's `(q_low, q_high)`, compute multiplier `s` from desired-coverage and recorded-actual-at-ceiling via Gaussian z-score ratio, return `mean ± s·half_width`. The returned `CalibratedIntervals` carries `(lower, upper, desired_coverage, achieved_actual_coverage, method, applied_corrections)` for provenance.

**Why:** `rpv_cate_samples: (n, S)` are the natural calibration target — operating on draws preserves the per-test-point structure (each point gets its own posterior-derived endpoint). Operating on aggregate scalars (e.g., posterior mean ± posterior std) would lose the per-point heterogeneity. The stateless-function form (no class, no result mutation) keeps the primitive composable and matches the user's preference. Provenance fields in the return type let downstream consumers know which regime fired and what corrections were applied.

**Alternatives considered:**
- **Stateful class with `.calibrate()` method**: heavier API; useful if future per-instance config (DGP-class matcher state) is needed. Rejected for pilot as not needed; the matcher question is deferred.
- **New result subtype `CalibratedJointGPUBCFResult`**: more invasive (touches `config.py`, contracts surface). Rejected for pilot; offers single-object passing but the blast radius is too big for a pilot.

### D5: Two new capabilities (calibration + experiment-tracking), one OpenSpec change

**Decision:** The pilot opens one OpenSpec change (`pytyche-calibration-architecture`) but introduces two distinct new capabilities under it: `bcf-calibration-architecture` and `experiment-tracking`. Two separate spec files under `specs/`.

**Why:** Per user direction during planning ("plausibly integrate into the existing change — just land it in a different standing spec"). The capabilities are coupled by timing (the pilot wants experiment-tracking from day 1) but independent in scope: experiment-tracking is cross-cutting (future Thompson sampling sweeps, microbenches use the same manifest schema). Carving them into separate standing specs keeps each one focused; coupling them into a single change avoids the timing risk of running pilot artifacts under untracked harnesses.

**Alternatives considered:**
- **Two separate OpenSpec changes (calibration + experiment-tracking)**: more bookkeeping, more open changes, sequencing risk (which lands first; what if calibration lands first and pilot artifacts go untracked). Rejected.
- **One capability covering both (e.g., `calibration-with-tracking`)**: forces non-calibration future consumers to depend on a calibration-named spec. Rejected.

### D6: dvclive + DVC for experiment tracking; manifest schema with reserved per-capability extension keys

**Decision:** Use dvclive + DVC for experiment tracking. Define a versioned JSON manifest schema (`manifest_schema_version`, `experiment_id`, `git`, `env`, `data_hashes`, `params`) with reserved per-capability extension-key namespace (`pytyche.calibration`, future `pytyche.targeting`, etc.). Logger discipline: ~200 LoC target in `src/pytyche/experiments/manifest.py`, with complexity in query/viz scripts that read the files directly.

**Why:** File-based discipline (TSV / JSON / images inspectable via `cat`/`grep`/`pandas`) matches the user's stated preferences for unix-philosophy tooling. dvclive is the closest mainstream tool to this shape; DVC handles content-addressed data versioning with git as source of truth. The manifest schema as a first-class artifact (with extension-key namespacing) means future capabilities don't reinvent the manifest layer — they extend it under their own key. The ~200 LoC discipline target keeps the logger small and the query/viz complexity per-project.

**Alternatives considered:**
- **MLflow with file:// backend**: mature, well-documented, recognizable. Rejected: SDK is heavier, the storage layer is less inspectable, and gravity pulls toward the UI as source of truth.
- **wandb / Neptune / ClearML / Comet**: SaaS-first or full-platform. Rejected: closed-core dynamics, enterprise pricing for self-hosted, lock-in.
- **Aim (local-first)**: good fit but storage layer is its own format (less inspectable than dvclive's plain files). Worth considering as a future overlay; not pilot scope.
- **Roll-our-own (~200 LoC logger writing the same manifest+JSONL+artifacts shape)**: keeps everything we want without an external dep. Rejected for pilot as we'd still want the data-versioning story (DVC) anyway; using dvclive piggybacks. Worth re-evaluating if dvclive's conventions become annoying.

### D7: Within-family pilot first, cross-family deferred

**Decision:** First wave is within-family — 100 train + 10 test DGPs both sampled from `run_dgp_sweep.sample_config()` with different `--master-seed` values. Cross-family pilot (different generator template) deferred behind within-family green.

**Why:** Within-family transfer is the easier generalization step; cross-family requires building a generator-family abstraction in `src/pytyche/generate/` (currently only the v2 family exists). If within-family fails, cross-family will also fail (cross-family is a strictly harder generalization). Starting with within-family lets us validate the layered correction mechanic before committing to the generator-abstraction work.

**Alternatives considered:**
- **Cross-family first**: more informative if it works, but requires generator-abstraction prerequisite. Rejected for ordering.
- **Both in pilot**: ~11 GPU-hr vs ~10; only ~1 hr more. But adds the generator-abstraction prerequisite. Rejected for pilot; eligible for second wave.

## Risks / Trade-offs

- **R1: Gaussian assumption breaks at hurdle product posteriors.** p×m posteriors can be skewed/multimodal at low-conversion-rate channels. → Mitigation: diagnostic plot will show whether the parametric fit's predicted curve matches recorded (nominal, actual) pairs at moderate quantiles; large residuals are the signal to revisit. Follow-up via a 2-parameter (scale + tail) family if needed.

- **R2: Hard switch at boundary causes sequential-targeting decision-rule artifacts.** Discontinuous correction → small change in desired coverage produces large change in interval width → affects allocation policy. → Mitigation: diagnostic plot is the primary gate. If the boundary discontinuity exceeds the noise floor, switch to smooth-blend variant. Sequential targeting consumer is NOT bridged in this wave anyway, so the discontinuity risk only affects post-pilot integration.

- **R3: Within-family transfer succeeds but cross-family fails.** The correction generalizes within v2 but not to Friedman / other templates. → Mitigation: explicitly scoped as out-of-pilot. If within-family is green, cross-family becomes the second-wave deliverable. The architecture supports per-DGP-family corrections + a matcher (deferred); within-family results don't preclude that path.

- **R4: dvclive + DVC adds dependency weight + onboarding friction.** New contributors need to learn `dvc repro`, manifest schema, etc. → Mitigation: minimum-viable scope (no remotes, no DAG complexity beyond 3 stages). The ~200 LoC logger discipline keeps the surface small. If friction proves real, fall back to roll-our-own manifest+JSONL writer with the same shape.

- **R5: Pilot wall budget (~10 GPU-hr) blocks other work.** The train sweep can't be interrupted without `--resume`-friendly checkpointing. → Mitigation: existing harness already supports `--resume` (skips configs with existing `summary.json`). Run in the background with `nohup` / a tmux session; dvclive logs let us monitor progress externally.

- **R6: Manifest schema design choices lock in.** Once `pytyche.calibration` namespace is reserved + populated, changing field names = breaking change. → Mitigation: bump `manifest_schema_version` for any breaking change. Pilot schema kept minimal; expand additively as future capabilities need their own extension keys.

- **R7: Diagnostic plot is subjective.** "Median achieved-actual within ±0.02 of desired" is a numerical rule, but the plot is the primary artifact. Different reviewers may read the plot differently. → Mitigation: the pre-registered numerical decision rule is the binding gate; the plot is supporting visualization for context. Plot reviews happen against the threshold, not aesthetics.

## Migration Plan

This change is additive: no existing functionality removed, no existing artifact contracts changed. Deployment:

1. Land Z (experiment-tracking) first. Existing `runs/cal_sweep_v2_20260509_*/` directories are not migrated retroactively; new sweeps get tracked from this point forward. Older sweeps remain consumable as-is.
2. Land A (multiplicative inflation in `fit_sbc_correction.py`). Existing 4 correction JSON files are produced as before; the 5th `scale_family_correction.json` is new and optional from the consumer side (`LayeredCalibration` defaults to no-inflation if absent).
3. Land B (`LayeredCalibration` primitive). New module, no existing-code touch.
4. Land C (pilot sweep + evaluation). Runs the new pipeline end-to-end. Diagnostic plots + decision-rule output to `runs/{train_id}/corrections/plots/`.

**Rollback:** All changes are additive. Rollback = revert the commits; existing infrastructure continues working with the pre-change R(p) consumer in sequential targeting.

## Open Questions

The 7 carry-forward API questions from `docs/scratch/next-session-carry-forward-2026-05-26.md:105-119` are deferred to post-pilot:

1. **Pre-fit calibration curves shipping** — taxonomy of standard DGPs to ship with the package. Answer depends on whether within-family transfer is robust enough that a single shipped correction works for typical users, or whether per-family curves + matcher are needed.
2. **User-simulator integration / DGP-class matcher** — mechanics for arbitrary user DGPs. Answer depends on the cross-family pilot result.
3. **SBC-on-fit()** — automatic sweep on first `fit()` vs explicit step. Answer depends on whether the deployed correction is "good enough" without per-fit recalibration.
4. **`scale_features` at deployment** — adding n, num_trees, etc. as conditioning variables for scale-aware R(p). Answer depends on multi-scale empirical results (this pilot is single-scale).
5. **DGP matcher OOD behaviour** — hard reject vs soft warning vs confidence weighting. Answer depends on whether matcher exists at all (depends on #2).
6. **`ClaimLevel` provenance** — surfacing layer at calibration time vs fit time. Architectural question, not blocked by pilot results; can be designed in a follow-up change.
7. **Causal isotonic positioning** — adjunct doc-only mention vs opt-in primitive with API surface. Per session-6 brief, this calibrates bias not variance; positioning is a doc decision in the calibration concept doc.

Two additional questions emerged during planning:

- **Q8: Does the experiment-tracking spec live in this change forever, or migrate to its own change once stable?** The capability is independent enough that a future contributor might want to consume it without depending on calibration. Answer: standing spec lives at `openspec/specs/experiment-tracking/` after this change archives, consumable by any future change. No migration needed.
- **Q9: When does sequential targeting's `_apply_coverage_correction` consumer bridge to `LayeredCalibration`?** Not this wave. Probably a small follow-up change once `LayeredCalibration` is validated. Sequential targeting's existing R(p) JSON contract is unchanged.

Three more emerged during the n=500k longchain experiment + perturb deep-dive (2026-05-27):

- **Q10: Does 4-chain vs 1-chain at n=500k longchain close more of the baseline cov90 gap than the +0.122 perturb lift we measured?** The 2026-05-27 longchain run was single-chain. Prior no-perturb tests at production scale suggested 4-chain typically improves cov90 over 1-chain by reducing within-chain dependence. If the 4-chain perturb effect is substantial (e.g., another +0.05 lift), the gap calibration needs to cover at n=500k could be ~0.20 rather than ~0.26. Worth measuring as part of perturb-optimization track validation. Doesn't change the pilot scope.
- **Q11: Sampler-conditional corrections — single correction or per-sampler corrections?** Once perturb optimization makes perturb-enabled SBC sweeps tractable, the resulting corrections will differ from no-perturb corrections (different posterior shape → different R(p) curve + different scale-family fit). Should `LayeredCalibrationCorrection` carry a sampler tag so consumers load the right correction for their fit, or do we expect a single calibration to apply across samplers? Deferred until perturb-baseline sweeps are run.
- **Q12: Agentic-control surface for experiment-tracking enforcement.** The `experiment-tracking` capability defines how sweeps SHOULD log; nothing in the codebase prevents future contributors (human or LLM-driven) from running `python scripts/calibration_sweep_v2.py ...` without the dvclive wrapping. Three layers of defense to consider during implementation: (a) update CLAUDE.md with an explicit "when running any sweep, use dvc repro or the wrapped invocation" instruction; (b) make the sweep script REFUSE to run without dvclive context (hard gate at script entry); (c) document the pattern in a `docs/concepts/experiment-tracking.md`. Final design TBD during implementation; flagged as a Z-section deliverable so it lands with the rest of the experiment-tracking work.
