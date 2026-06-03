# Pytyche Roadmap

Lightweight pointer to the current state, active work, and durable findings. Detailed plans live in OpenSpec changes (`openspec/changes/`) where applicable. Infrastructure work (benchmarks, dev tooling) may live outside OpenSpec when it doesn't define library behavior.

## Current State (2026-05-07)

**Status:** alpha, 0.1.0.dev0. API surface canonical and locked.

`establish-canonical-api` is archived ([archive](openspec/changes/archive/2026-05-07-establish-canonical-api/)). The public surface is `pytyche.*` (flat namespace), the orchestrator is decomposed into `bcf/preprocess.py` + `bcf/hurdle/{compose,correction,model,orchestration,proposals,step}.py` siblings, suffix-stripped callables (`fit_continuous_bcf`, `compare_variants`, `generate`, `calibrate`, etc.), explicit `__all__` with 33 entries. 5 standing specs at `openspec/specs/{bcf-public-api,calibration-dashboard,generator-core,power-loop,test-performance}/spec.md`.

Behavior locked by the four-layer BCF contract suite at `tests/test_bcf/test_contract.py` (Layer 0+1 CPU, Layer 2+3 GPU): 20/20 passing in 291.70s, Layer 2 fingerprints within 1e-3 of pre-refactor baselines. Standard tier: 657/657 in 17:23.

## Active Work

(none in flight — `bcf-benchmark-suite` data collection complete 2026-05-08; results landed in `bench/results.csv` + `bench/results/chart.png`. Ready for review + commit.)

## Empirical Performance Snapshot (2026-05-08 — bench publication grid)

Hardware: Quadro RTX 5000 16GB / Xeon Gold 6130 / 192GB. Source of truth: [`bench/results.csv`](bench/results.csv); chart: [`bench/results/chart.png`](bench/results/chart.png); methodology: [`bench/README.md`](bench/README.md). Depth-fair (`max_depth=6` on both sides), default budget (`num_gfr=10, num_burnin=100, num_mcmc=200`).

| algorithm        | n         | n_chains | gpu_s | cpu_s | speedup |
| ---------------- | --------- | -------- | ----: | ----: | ------: |
| continuous       |       50k |    1     |    30 |   157 |   5.2×  |
| continuous       |      250k |    1     |    44 |   776 |  17.6×  |
| continuous       |        1M |    1     |    77 |  3575 |  46.4×  |
| continuous       |        2M |    1     |   129 |  8107 | **62.7×** |
| binary           |       50k |    1     |    26 |   160 |   6.2×  |
| binary           |      250k |    1     |    40 |   778 |  19.4×  |
| joint hurdle     |       50k |    4     |   181 |   426 |   2.4×  |
| joint hurdle     |      250k |    4     |   309 |  1230 |   4.0×  |
| joint hurdle     |      500k |    4     |   514 |  2341 |   4.55× |
| joint hurdle     |      750k |    4     |   748 |  3392 |   4.53× |
| joint hurdle     |      250k |    1     |   158 |   756 |   4.78× |
| joint hurdle     |      500k |    1     |   223 |  1571 |   7.04× |
| joint hurdle     |      750k |    1     |   285 |  2453 |   8.61× |

**Scaling laws observed:**
- **Continuous BCF speedup grows ~strongly with n** (5× → 63× over 40× n). Bandwidth ceiling on the Xeon side, kernel scaling on the GPU side.
- **Joint hurdle 4ch speedup plateaus near 4.5×** above 250k. GPU vmap saturation (~70% per-chain) and CPU multi-chain efficiency *improving* with n (34% per-chain at 50k → 72% at 750k as per-iteration compute amortizes OMP-oversubscription cost) cancel above 500k.
- **Joint hurdle 1ch speedup keeps climbing** (4.8× → 8.6× at 250k → 750k). Kernel-speed indicator with parallelism overhead removed.
- **CPU near-linear in n with modest super-linearity above 250k** (cache effects). Hurdle 1ch: linear×1.04 at 250k, ×1.08 at 500k, ×1.12 at 750k.

Skipped intentionally: `binary 1M/2M` (binary tracks continuous within 10% in measured tiers; not worth ~3 hr of CPU wallclock for a confirmation point).

## Next-Direction Queue

**Immediate next chunk:**

1. **`pytyche-docs-bootstrap`** (OpenSpec change) — Sphinx framework + mechanical concept-doc curation (autodoc on the public surface, `docs/research/` and `docs/vision/` tier scaffolds, light cleanup of stoa-ported file:line refs that won't survive the path/name changes). Split out from `establish-canonical-api` to keep scope manageable. Runs after structural moves so doc paths are stable.

**Follow-ups (in priority order):**

2. **`pytyche-ci-bootstrap`** (OpenSpec change) — `.gitlab-ci.yml` test/build/publish pipeline + relocate Containerfile from repo root to `containers/Containerfile.gpu`. Per the bootstrap-plan steps 12-14 we never finished. Unblocks: 0.0.1-dev tag, then 0.1.0 publish.
3. **`concept-doc-rewrites`** (OpenSpec change) — 3 substantial rewrites: `statistical-honesty.md` (reframe BCF as current state, not future direction), `hurdle-bcf-research.md` (drop publication strategy + obsolete StochTree pre-implementation framing; integrate prototype validation findings), `bartz-bcf-gpu-plan.md` (rewrite as "why bartz + what we built"). Runs after `pytyche-docs-bootstrap`.
4. **`simulation-framework` split** (paired stoa+pytyche change). Pytyche-side: statistical-core scenarios (binary with segments, revenue with lognormal AOV, reproducibility-via-seed, CausalML integration, revenue HTE via dual effect functions, semantic-label invariants). Stoa-side: "Umami-shaped event rows that flow through the full dbt pipeline" — the integration adapter contract.
5. **`experiment-reporting` partial migration** (paired). Pytyche-side: `ExperimentReport` dataclass contract (numpy arrays, `ComparisonResult`, `SegmentComparison`, `DecompositionSamples`, `cate_distribution`, monitoring metadata), `export_report()` JSON serialization, data-shape invariants. Stoa-side: Plotly visualizations + marimo notebook integration patterns.
6. **`v2-hte` evaluation** — Review parked stoa change. `BcfEstimator` wrapper concept + HTE-discovery contract are pytyche-natural; integration glue (analyze → persist) stays stoa.

**Longer-horizon (no committed sequencing):**

- **Notebooks triage** — `notebooks/` has 3 v2-prefixed notebooks surviving with a banner after `establish-canonical-api` (the v1 notebooks were deleted there). Triage: port salvageable v2 ones to `docs/tutorials/`, archive the rest.
- **`bcf-deterministic-sweeps`** — Opt-in deterministic XLA flag + multi-seed averaging investigation. Surfaced during gpu-bcf-decomposition; matters for SBC R(p) training data quality. Could absorb the "GPU long-chain without GFR" mode investigation (research thread: GPU enables longer-chain MCMC without GFR warm-start that still converges, since per-iter cost is much smaller).
- **CPU backend heteroscedastic parity** — StochTree path needs Normal-Gamma per-leaf precision to match GPU path. Without parity, CPU mode silently produces different posteriors at the same config. Stage 1 leftover from the original extraction roadmap. Unblocks: `pip install pytyche` (no [gpu] extra) being a useful thing for OSS users without a GPU.
- **Port v1 calibration sweep's `--sweep-hyperparams` mechanism into v2** — Would let v1 (`calibration_sweep.py`) be deprecated; v1 currently stays alive as the prior-sensitivity specialist (per `establish-canonical-api` D11/D12).
- **TEMPLATES vs variable-DGP unified interface** — `pytyche.generators.scenarios.TEMPLATES` (discrete catalog of 9 named DGPs) and `scripts/run_dgp_sweep.py::sample_config` (continuous variable-DGP sampler used by `calibration_sweep_v2.py`) are parallel mechanisms. A future change should reconcile to a unified DGP-construction interface — likely by exposing variable-DGP sampling as a first-class library API and demoting TEMPLATES to either a thin wrapper or scenario-presets-for-variable-sampling.
- **`diag_multichain.py` bug fix** — script's MCMC fan-out via `ThreadPoolExecutor` is broken by the GIL-or-bandwidth combo (effectively serialized at ~1× single-chain throughput, not the 4× claimed). Replace with `multiprocessing.Pool` per stochtree's own `parallel_multi_chain.py` pattern. Note: even fixed, the pattern caps at ~62% per-proc efficiency at 2 chains and ~40% at 4 chains on this 32-core box due to memory bandwidth contention.
- **VALOR focal weighting / MCMC change-swap proposals** — Algorithmic improvements in the BCF kernel.
- **Slow-test profiling** — standard tier 17:23 is too long; profile + tier-rebalance. Likely candidates: `test_gpu_bcf.py` (~20 GPU fits) + `test_research/test_hurdle_proto.py` (CPU MCMC).
- **Editable install env fix** — `~/.local/.../site-packages/pytyche-0.1.0.dist-info` points at `/var/home/tim/projects/stoa-stack/pytyche` (the in-tree mirror). pytest's `pythonpath = ["src"]` works around this for tests, but `python -c "import pytyche"` outside pytest still resolves to stoa-stack. Run `pip install -e /var/home/tim/projects/pytyche` after the canonical refactor stabilizes (will override the existing install used by stoa-side tooling, so coordinate before flipping).
- **0.1.0 PyPI release** — Separate decision once the public surface stabilizes after `pytyche-docs-bootstrap` + `pytyche-ci-bootstrap` land.

## Methodology Notes

Empirical findings worth preserving for future work:

- **GFR + 300 MCMC iters is the converged sweet spot.** Beyond ~300 total burnin+mcmc, longer MCMC has very low proposal acceptance rate; chain structure is locked in by GFR. Production sweeps standardize on 100 burnin + 200 MCMC. The bench grid uses the same.
- **GPU enables long-chain-no-GFR mode** — converges through pure MCMC without the GFR warm-start. Tested previously, performance not significantly different in practice but conceptually distinct. Worth following up via `bcf-deterministic-sweeps`.
- **Custom stochtree modifications** in [`tradcliffe2/stochtreehurdle`](https://gitlab.com/tradcliffe2/stochtreehurdle) (fork on top of upstream `StochasticTree/stochtree`): adds `HurdleBCFModel` (the joint hurdle BCF, no upstream equivalent), two-phase API for parallel chains, `sample_sigma2_leaf` support, progress callback for `run_mcmc`, prediction num_samples bug fix, and 2 hot-loop perf opts (replace `norm.cdf/ppf` with `ndtr/ndtri`; pre-allocate scratch buffers for in-place ops). The benchmark CPU baseline runs with these modifications applied — comparison is "shipped CPU code vs GPU", not "vanilla upstream CPU vs GPU".
- **Stochtree v0.4.0 upstream + 6 local commits** is the canonical CPU baseline build. Citation chain for the README: pytyche → stochtree (Krantsevich-He-Hahn AISTATS 2023, ~15-100× over original `bcf` CPU baseline).
- **CPU multi-chain bandwidth ceiling** — on this 32-core 2-NUMA-node dev box, multi-chain via separate processes is bandwidth-bound. Empirically: 2 procs run at ~62% each (1.24× aggregate throughput vs solo), 4 procs project to ~40% each (~1.5-1.8× aggregate). GPU `vmap` doesn't have this issue because GPU memory bandwidth is ~10× host DRAM. Hardware-specific; results need re-measurement on different machines.
- **VRAM observation requires `XLA_PYTHON_CLIENT_PREALLOCATE=false`** — otherwise `nvidia-smi memory.used` shows JAX's reservation pool (~75% of card), not actual algorithmic working set. Use `pytyche.diagnostics.run_monitor.probe_jax_peak_memory_mb()` for real numbers.

## Background Strategy

- **Open source as credibility loss-leader.** The defensible value is calibration apparatus + operational understanding (in writing, not in code). Publishing pytyche supports consulting + FTE conversations + Stoa Stack as integrated demonstration.
- **SBC as regression metric, not publication artifact.** Cheap-sweep cadence (100 seeds × 3-4 DGPs, 1-2 hours on a single GPU) runs after every methodology change. The 1000-seed publication sweep is the final commit, not the gating one.
- **Speed isn't the contribution.** Speed is what unlocks the contribution: BCF posterior calibration validated via SBC at scale across realistic e-commerce DGPs. The benchmark artifact demonstrates the speed unlock; SBC sweeps demonstrate the calibration story; sequential-targeting sims demonstrate the operational payoff.

## Repository Layout

| Directory | Purpose |
|---|---|
| `src/pytyche/` | Library source. Canonical post-rename: `bcf/`, `bcf/hurdle/`, `generate/`, `target/`, `compare/`, `calibrate/`, `diagnostics/`, `research/`, plus top-level `contracts.py`, `metrics.py`, `validation.py`, `summarize.py`, `visual_confidence.py`. |
| `tests/` | Test suite. Four-layer contract suite at `tests/test_bcf/test_contract.py` is the behavioral lock for the BCF code. Per-package subdirs match `src/pytyche/` layout. |
| `docs/concepts/` | Diátaxis explanation tier. 9 docs ported from stoa pytyche; substantial rewrites pending in `concept-doc-rewrites`. |
| `docs/{tutorials,how-to,reference}/` | Rest of Diátaxis. Tutorials + how-to written **alongside use** (not upfront). Reference auto-generated by Sphinx (setup pending in `pytyche-docs-bootstrap`). |
| `scripts/` | Dev tooling: sweep runners, diagnostics, profiling. |
| `bench/` | Runtime-comparison harness (fixtures, runners, harness, analyze), `results.csv`, `results/chart.png`, methodology README. Lives outside `src/pytyche/` because it's infrastructure, not library behavior. |
| `openspec/{specs,changes}/` | OpenSpec workflow artifacts. 5 standing specs after `establish-canonical-api` sync. |
| `containers/` | (placeholder — `Containerfile.gpu` lives at repo root currently; relocates in `pytyche-ci-bootstrap`) |

## Provenance

Pytyche was extracted from `stoa-stack/pytyche/` via `git filter-repo --subdirectory-filter pytyche` followed by merge with the bootstrap commits. Development history is preserved — `git log --follow src/pytyche/bcf/hurdle/model.py` shows full lineage spanning establish-canonical-api Stages B-I + the gpu-bcf-decomposition stages + pre-decomposition GPU BCF history back to the original "Add GPU BCF" commit (`29a1a2a`).
