# Pytyche Roadmap

Lightweight pointer to the current state and active work. Detailed plans live in OpenSpec changes (`openspec/changes/`).

## Current State (2026-05-07)

**Status:** alpha, 0.1.0.dev0. API not yet stable.

The library was just extracted from stoa-stack with development history preserved. Source code is at `pytyche.v2.*` (the namespace it had in stoa); the canonical shape is being established now via the active OpenSpec change.

## Active Work

- **`establish-canonical-api`** ([proposal](openspec/changes/establish-canonical-api/proposal.md), [design](openspec/changes/establish-canonical-api/design.md), [tasks](openspec/changes/establish-canonical-api/tasks.md)) — establishes the canonical public API: namespace flatten (`pytyche.v2.*` → `pytyche.*`), orchestrator sub-decomposition into `bcf/hurdle/*`, suffix drops on public API (`_v2`, `_gpu`), public `__init__.py`, 5 spec migrations from stoa, RunPod default switch to variable-DGP sweep, research/diagnostics module relocation. Concept doc curation and Sphinx framework split out to `pytyche-docs-bootstrap` to keep this change focused on structural rename + spec migration.

## Next-Direction Queue

After `establish-canonical-api` lands, the queue splits into immediate follow-ups (sequencing-dependent) and longer-horizon items (no committed sequencing). Detailed scope for each lives in the corresponding `openspec/changes/<name>/` folder once scaffolded; the entries below are pointers + one-line context to keep the durable plan visible without re-reading every change folder.

**Immediate follow-ups (in priority order):**

1. **`pytyche-docs-bootstrap`** — Sphinx framework + mechanical concept-doc curation (autodoc on the public surface, `docs/research/` and `docs/vision/` tier scaffolds, light cleanup of stoa-ported file:line refs that won't survive the path/name changes). Split out from `establish-canonical-api` to keep scope manageable. Runs after structural moves so doc paths are stable.
2. **`bcf-benchmark-suite`** — Publication-prep runtime-comparison artifact for the README, alongside the SBC calibration graph and e2e sequential-scenario proof-of-function plots. Compares pytyche hurdle (joint, GPU) vs custom `stochtree.hurdle_bcf.HurdleBCFModel` (CPU implementation of same algorithmic shape), AND pytyche binary/continuous vs upstream stochtree native binary/continuous, side-by-side. Non-hurdle comparisons rule out "speedup is an artifact of hurdle composition." Citation chain: pytyche → stochtree (Krantsevich-He-Hahn AISTATS 2023, the 15-100x-over-original-`bcf` baseline).
3. **`concept-doc-rewrites`** — 3 substantial rewrites: `statistical-honesty.md` (reframe BCF as current state, not future direction), `hurdle-bcf-research.md` (drop publication strategy + obsolete StochTree pre-implementation framing; integrate prototype validation findings), `bartz-bcf-gpu-plan.md` (rewrite as "why bartz + what we built"). Runs after `pytyche-docs-bootstrap`.
4. **`simulation-framework` split** — Paired stoa+pytyche change. Pytyche-side: statistical-core scenarios (binary with segments, revenue with lognormal AOV, reproducibility-via-seed, CausalML integration, revenue HTE via dual effect functions, semantic-label invariants). Stoa-side: "Umami-shaped event rows that flow through the full dbt pipeline" — the integration adapter contract.
5. **`experiment-reporting` partial migration** — Paired. Pytyche-side: `ExperimentReport` dataclass contract (numpy arrays, `ComparisonResult`, `SegmentComparison`, `DecompositionSamples`, `cate_distribution`, monitoring metadata), `export_report()` JSON serialization, data-shape invariants. Stoa-side: Plotly visualizations + marimo notebook integration patterns.
6. **`v2-hte` evaluation** — Review parked stoa change. `BcfEstimator` wrapper concept + HTE-discovery contract are pytyche-natural; integration glue (analyze → persist) stays stoa.

**Longer-horizon (no committed sequencing):**

- **Notebooks triage** — `notebooks/` has 3 v2-prefixed notebooks surviving with a banner after `establish-canonical-api` (the v1 notebooks were deleted there). Triage: port salvageable v2 ones to `docs/tutorials/`, archive the rest.
- **`bcf-deterministic-sweeps`** — Opt-in deterministic XLA flag + multi-seed averaging investigation. Surfaced during gpu-bcf-decomposition; matters for SBC R(p) training data quality.
- **CPU backend heteroscedastic parity** — StochTree path needs Normal-Gamma per-leaf precision to match GPU path. Without parity, CPU mode silently produces different posteriors at the same config.
- **Port v1 calibration sweep's `--sweep-hyperparams` mechanism into v2** — Would let v1 (`calibration_sweep.py`) be deprecated; v1 currently stays alive as the prior-sensitivity specialist (per `establish-canonical-api` D11/D12).
- **VALOR focal weighting / MCMC change-swap proposals** — Algorithmic improvements in the BCF kernel.
- **0.1.0 PyPI release** — Separate decision once the public surface stabilizes after `establish-canonical-api` + `pytyche-docs-bootstrap` + `bcf-benchmark-suite` land.

## Background Strategy

- **Open source as credibility loss-leader.** The defensible value is calibration apparatus + operational understanding (in writing, not in code). Publishing pytyche supports consulting + FTE conversations + Stoa Stack as integrated demonstration.
- **SBC as regression metric, not publication artifact.** Cheap-sweep cadence (100 seeds × 3-4 DGPs, 1-2 hours on a single GPU) runs after every methodology change. The 1000-seed publication sweep is the final commit, not the gating one.
- **Speed isn't the contribution.** Speed is what unlocks the contribution: BCF posterior calibration validated via SBC at scale across realistic e-commerce DGPs.

## Repository Layout

| Directory | Purpose |
|---|---|
| `src/pytyche/` | Library source. Currently at `v2/*` namespace; `establish-canonical-api` flattens. |
| `tests/` | Test suite. Four-layer contract suite at `tests/test_v2/test_gpu_bcf_contract.py` is the behavioral lock for the BCF code. |
| `docs/concepts/` | Diátaxis explanation tier. 9 docs ported from stoa pytyche; curation in active change. |
| `docs/{tutorials,how-to,reference}/` | Rest of Diátaxis. Tutorials + how-to written **alongside use** (not upfront). Reference auto-generated by Sphinx (setup pending). |
| `scripts/` | Dev tooling: sweep runners, diagnostics, profiling. Triaged from 45 → 30 in the bootstrap. |
| `openspec/{specs,changes}/` | OpenSpec workflow artifacts. |
| `containers/` | (placeholder — `Containerfile.gpu` lives at repo root currently) |

## Provenance

Pytyche was extracted from `stoa-stack/pytyche/` via `git filter-repo --subdirectory-filter pytyche` followed by merge with the bootstrap commits. Development history is preserved — `git log --follow src/pytyche/v2/gpu_bcf.py` shows the full gpu-bcf-decomposition stage history and earlier development.
