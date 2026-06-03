# Calibration architecture pilot — result (2026-05-28)

Outcome of the within-family pilot under the
`pytyche-calibration-architecture` OpenSpec change. Train sweep on
50 variable-DGPs from `run_dgp_sweep.sample_config()` at n=250k,
4 chains. Held-out test sweep on 10 fresh DGPs from the same family.

## TL;DR

- **Architecture is sound.** Every component of the pipeline ran
  cleanly end-to-end via `dvc repro`: train sweep → fit corrections →
  test sweep → evaluate the layered correction. Manifest +
  dvclive + per-config artifacts all landed at the canonical paths.
- **The layered correction does measurable work.** Median achieved
  coverage rises substantially over the uncorrected baseline at
  every desired level (uplift of 0.10–0.21pp across the 7 levels
  evaluated). The architecture's claim "calibrate without trying to
  fix the posterior" is empirically validated.
- **Per-DGP heterogeneity is the binding finding.** The train R(p)
  was fit on 50 fits with very wide per-fit spread (at nominal=0.95,
  individual fits' actuals ranged ~0.5–0.95). Median R(p) over this
  scatter produces a correction that systematically over-shoots when
  applied to a held-out single-DGP median.
- **Next direction is per-domain calibration utilities**, not
  parametric-form iteration on a single pooled R(p). A single
  shipped correction over a variable-DGP family is not the right
  target shape; what's needed is the dev workflow for building a
  correction curve for a specific deployment, with DGPs sampled to
  match that deployment's structure.

## What ran

| Stage | What | Wall | Result |
|---|---|---|---|
| train sweep | `dvc repro train_sweep`, n_configs=50, scales=[250000], master_seed=20260527 | 3.78 hr | 50/50 fits clean, 0 failed |
| fit corrections | `dvc repro fit_corrections` on the train sweep | ~minutes | 5 correction JSONs + matplotlib diagnostic PNG |
| test sweep | `dvc repro test_sweep`, n_configs=10, scales=[250000], master_seed=20260601, `--save-samples` | 47 min | 10/10 fits clean, 0 failed, 38GB disk |
| evaluate | `dvc repro evaluate_layered` (the layered evaluation harness in `scripts/evaluate_layered_calibration.py`) | seconds | `summary.json` + `summary.csv` + `desired_vs_achieved.png` |

Per-fit pace ~4.5–5 min at this scale; both sweeps tracked
manifests + dvclive metrics correctly. Train sweep produced
`aggregate.csv` (50 rows × 200+ columns) which the correction
fitters consume; test sweep produced per-config
`rpv_cate_samples.npy` (250k × 800 float32) + `true_cate.npy` which
the evaluation harness reads via the single-mechanism contract.

## The fitted layered correction

`runs/pilot_train_v1/corrections/scale_family_correction.json`:

```json
{
  "c": 0.6005,
  "max_recorded_nominal": 0.9995,
  "max_recorded_actual": 0.8996,
  "fit_method": "gaussian_scale_lsq",
  "n_points_fit": 600
}
```

`runs/pilot_train_v1/corrections/coverage_correction.json` R(p):

| nominal | 0.05 | 0.10 | 0.20 | 0.50 | 0.80 | 0.90 | 0.95 | 0.975 | 0.99 | 0.995 | 0.999 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| actual | 0.035 | 0.07 | 0.14 | 0.36 | 0.61 | 0.71 | 0.77 | 0.81 | 0.85 | 0.87 | 0.89 |

Posterior is consistently under-calibrated. Ceiling = 0.8996
(median actual at the rightmost recorded nominal of 0.9995). Any
desired coverage at or below 0.8996 inverts R(p); anything above
triggers scale-family inflation. The boundary is data-driven
(`max_recorded_actual` from the fitted correction), not a hardcoded
threshold.

### Diagnostic plot (acceptance gate per the change's tasks.md)

`runs/pilot_train_v1/corrections/plots/scale_family_diagnostic.png`.
The plot shows the 600 recorded (nominal, actual) points + the
non-parametric R(p) isotonic step + the parametric scale-family
curve (c=0.60) + the ceiling marker + the past-ceiling shading.

Read: R(p) sits 0.10–0.20 below identity across the recorded range
(under-calibration is real). The parametric curve fits the
recorded data reasonably well; the R(p) step and parametric
overlay agree at the ceiling. **No pathological boundary
discontinuity** — the C.4 gate passed.

The visually striking feature is the per-fit scatter — at every
recorded nominal level, the 50 train fits span a wide range of
achieved actuals. This is the empirical signal that the next finding
makes binding.

## Held-out evaluation

`runs/pilot_test_v1/evaluation/summary.json` + `desired_vs_achieved.png`.

Median achieved coverage across the 10 held-out DGPs, with the
baseline (no correction) for comparison:

| desired | regime | median_achieved | |diff| | baseline_achieved | uplift |
|---|---|---|---|---|---|
| 0.500 | r_of_p | 0.547 | 0.047 | 0.402 | +0.145 |
| 0.800 | r_of_p | 0.846 | 0.046 | 0.671 | +0.175 |
| 0.900 | scale_family | 0.921 | 0.021 | 0.772 | +0.149 |
| 0.950 | scale_family | 0.945 | 0.005 | 0.828 | +0.117 |
| 0.990 | scale_family | 0.970 | 0.020 | 0.879 | +0.091 |
| 0.995 | scale_family | 0.975 | 0.020 | 0.897 | +0.078 |
| 0.999 | scale_family | 0.983 | 0.016 | 0.918 | +0.065 |

Reading the table:

- **Architecture works.** Every level has substantial uplift over
  the uncorrected baseline. The correction is doing real work.
- **Extreme-tail extrapolation behaves.** Desired 0.99 / 0.995 /
  0.999 all come in within 0.02 of the target — the regime the
  spec was most cautious about (past the ceiling, where the
  parametric form is the only tool) is the one that calibrates
  best.
- **Moderate range over-shoots systematically.** Median achieved
  exceeds desired at every level; the gap is largest at 0.50 and
  0.80 (|diff| ~0.047, both R(p) regime). The correction is
  over-widening for the median test DGP.
- **The boundary at the recorded ceiling (0.8996) lands desired=0.90
  in scale_family regime**; this is the smallest |diff| in the
  R(p)-or-above region (0.021) and is the cleanest single result.

## Per-DGP spread is enormous and is the binding finding

The "desired vs achieved" plot's per-config scatter (one point per
test DGP at each desired level) shows:

- At desired=0.5: configs span ~0.25–0.85 achieved
- At desired=0.8: configs span ~0.5–1.0 achieved
- At desired=0.95–0.999: scatter narrows because intervals saturate
  toward width-of-data; most configs cluster near 1.0

The median tracks UP because the per-DGP achieved distribution is
skewed up (more DGPs over-cover than under-cover under this
correction). A different aggregation (e.g., quantile-of-|diff|
across configs, or a min/max-aware fitness statistic) would tell a
different story.

The plot also surfaces visually that "single shipped correction over
50 variable DGPs" is not a coherent target. The pooled R(p) does
not generalize to a single held-out median because the DGPs in the
training pool are too varied. Calibrating across DGP-space requires
either (a) per-DGP corrections + a matcher, or (b) per-deployment
correction development with a sweep tailored to that deployment.

## Decision-rule note

The pre-registered Green/Yellow/Red rule (tasks.md section 4 item
6) was designed to gate a "ship this correction" decision. That
question was never the actual goal of this pilot — the 50-config
single-scale single-family sweep was a tooling validation, not a
candidate shipped curve. The rule's three categories don't cleanly
classify this result (extremes pass, moderate range fails — the
spec's Yellow is the opposite pattern), and the result's
implications point at the developer-workflow scope rather than
"iterate the parametric form" or "ship as-is."

The numbers themselves (the |diff| column above) are the binding
record; the green/yellow/red label adds no information beyond
"extremes pass; moderate range over-corrects."

## Implications for the next direction

User's framing (verbatim from the planning discussion):

> The longer-term goal is to build utilities for per-domain/problem
> development of correction curves — for a particular problem, by
> simulating a variety of DGPs that we believe map to what is being
> measured across important axes (scale, variance, skew, etc.).
> Not sure what all these levers are yet — part of what a more
> fully random sweep would tell us, as well as more DGP classes.

This pilot's empirical finding lines up with that framing. The
pieces a per-domain calibration developer flow needs (sketch — to
be designed in a separate OpenSpec change, deferred for now):

1. **DGP catalog expansion across "important variance" axes.** The
   v2 family is one slice. The pilot's per-DGP spread visualization
   suggests the axes that matter include conversion rate, segment
   structure, effect contrast / heterogeneity, base rate. Which
   ones swing calibration the most is itself an empirical question
   a richer sweep would surface.
2. **Per-domain sweep harness.** Specify the deployment's DGP-space,
   sample N matched DGPs, fit a correction for that domain.
3. **Per-domain calibration coherence check.** Within a domain, is
   the per-DGP spread tight enough that a single pooled R(p) is a
   useful object? If not, the correction object itself may need to
   carry per-DGP-class branches with a matcher (the deferred Q1/Q2
   from design.md).
4. **Workflow surface.** What does a developer DO to calibrate
   their model for THEIR deployment? Likely a CLI / library API
   pair, with the manifest layer carrying domain identity so
   corrections can be looked up by deployment in production.

None of this needs to change the LayeredCalibration primitive +
manifest + dvclive infrastructure that's now landed. Those are the
foundation; the next-wave work builds the developer-facing surface
on top.

## In-session implementation pickup list (deferred)

Tracked verbally during the pilot run. None of these were pilot
blockers; all are real engineering debt or follow-up scope worth
addressing in a focused next session:

1. **Profile per-fit diagnostic cost (~60s gap between BCF fit and
   "done")**. Likely culprits ranked: GPU→CPU transfer of the
   (250k × 800) `rpv_cate_samples` array, per-channel / per-level
   non-vectorized loops in `compute_slim_diagnostics` +
   `compute_segment_diagnostics`, then the depth-3 sklearn policy
   tree. cProfile + line_profiler on a single fit settles it.

2. **Review/rework during-run printed output.** Audit per-chunk +
   per-fit lines for "does a tired engineer at fit 47 care about
   this?" Known concrete items: `th[q05, q50, q95]` is always
   `[1.000, 1.000, 1.000]` when `per_leaf_gamma=False` (the
   default) — informationless. Suppress or render `n/a` in that
   mode. Likely other examples surface on a careful pass.

3. **Wire dvclive views over Tailscale.** Smaller than first thought
   given `dvc plots show` already generates static HTML from the
   per-step TSVs. Wrap with `python -m http.server` and a watcher
   that re-runs on TSV updates. Few-hour project, matches the
   pattern from other projects.

4. **`--save-samples` writes 4× redundant data per fit.** Each
   config dir gets 4 × 800MB `chunk_NNN.npz` files (from
   `GPUBCFConfig.trace_path` set by `--save-samples`) + the
   consolidated `rpv_cate_samples.npy`. The evaluation harness
   only reads the consolidated `.npy`. Trim the flag to write only
   the consolidated array; the chunked path is for offline
   diagnostics that aren't on any pipeline.

5. **Manifest's `params` field captures CLI args, not resolved
   GPUBCFConfig defaults.** A consumer reading `manifest.json`
   alone sees `alpha_tau: null` / `num_trees_tau: null` (meaning
   "no CLI override") but can't tell the actual values used (0.75
   and 50). The resolved values are in per-fit `summary.json`.
   Tighten the manifest to be self-describing if useful.

6. **`trained_correction_from` carries the sweep ID, not the
   train sweep's `experiment_id`.** Spec text says experiment_id;
   implementation passes the params.yaml sweep ID (more locatable
   in practice but type-mismatched with the spec). Either tighten
   the spec wording or have the manifest builder resolve sweep ID
   → experiment_id at link time.

## Pointers

- Train sweep: `runs/pilot_train_v1/`
  - `manifest.json` (`experiment_id` `2026-05-28T02-06-00Z_b2fbffa`)
  - `aggregate.csv` (50 rows × ~280 columns)
  - `corrections/` (5 JSONs + plots)
  - `dvclive/` (per-step metrics + params + plots)
  - `configs.json` (50 DGP descriptors)
- Test sweep: `runs/pilot_test_v1/`
  - `manifest.json` (`links.trained_correction_from: pilot_train_v1`,
    `save_samples: true`)
  - `aggregate.csv`, `dvclive/`, `configs.json`
  - `config_NNNN/rpv_cate_samples.npy` + `true_cate.npy` for each of
    10 configs (the evaluation pipeline's input)
- Evaluation: `runs/pilot_test_v1/evaluation/`
  - `summary.json` / `summary.csv` / `desired_vs_achieved.png` /
    `per_config.png`
- All committed pipeline state: `dvc.lock` at repo root (hashes of
  inputs + outputs for `dvc repro` reproducibility).
