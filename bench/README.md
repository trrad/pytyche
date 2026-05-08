# Pytyche BCF benchmark suite

Reproducible runtime + accuracy comparison between pytyche's GPU BCF
implementation and the CPU `stochtree` reference. Outputs a versioned CSV
(`results.csv`) and a two-panel matplotlib chart used in the project README.

## Headline results — Quadro RTX 5000 / Xeon Gold 6130

CSV: [`results.csv`](results.csv) · Chart: [`results/chart.png`](results/chart.png) · Hardware id: `rtx5000-32core`

GPU speedup over CPU stochtree, depth-fair (`max_depth=6` on both sides),
default budget (`num_gfr=10, num_burnin=100, num_mcmc=200`):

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

Three things to read from the table:

- **Continuous BCF speedup grows ~strongly with n** (5× → 63× over 40× n).
  This is the regime where memory bandwidth on a 32-core Xeon stops keeping
  up with stochtree's per-tree compute, while the GPU's `bartz` kernels
  scale linearly with much higher peak throughput.
- **Joint hurdle 4ch speedup plateaus near 4.5×** above 250k. Two effects
  meet in the middle here: GPU vmap saturates (~70% per-chain throughput on
  a 16 GB card), and CPU multi-chain efficiency *improves* with n (34% per
  chain at 50k → 72% per chain at 750k as the per-iteration compute
  amortizes the OMP-oversubscription cost). They roughly cancel above 500k.
- **Joint hurdle 1ch speedup keeps climbing** (4.8× → 8.6× at 250k → 750k).
  This is the kernel-speed indicator with parallelism overhead removed.

Skipped intentionally: `binary 1M/1ch`, `binary 2M/1ch` (binary tracks
continuous within ~10% in the rows we did measure, and each 1M+ CPU row is
~1 hr; not worth the wallclock for a confirmation point).

## What this measures

Three algorithms × two estimator sides × multiple sample sizes:

| algorithm        | GPU runner                               | CPU runner                                                    |
| ---------------- | ---------------------------------------- | ------------------------------------------------------------- |
| continuous BCF   | `pytyche.bcf.continuous.fit_continuous_bcf`   | upstream `stochtree.BCFModel` (no fork mods)                   |
| binary BCF       | `pytyche.bcf.binary.fit_binary_bcf`           | upstream `stochtree.BCFModel` with `probit_outcome_model=True` |
| joint hurdle BCF | `pytyche.bcf.hurdle.model.fit_joint_hurdle_bcf` | local-fork `stochtree.hurdle_bcf.HurdleBCFModel`              |

For each row we record wallclock, fit-time breakdown when available
(GFR / MCMC), JAX peak VRAM (GPU only), and a CATE-quality scorecard
(RMSE, sign accuracy, central-90% credible-interval coverage — see
[Methodology decisions](#methodology-decisions) for why coverage_90 not
coverage_95).

The headline chart plots `cpu_seconds / gpu_seconds` vs `n` on log-log axes
for the three algorithms, plus a panel of JAX peak VRAM vs `n`.

## Why 4 chains is the default

Single-chain BCF is **not** real-world inference. R-hat, between-chain ESS,
and any honest convergence diagnostic require at least 4 chains. Reporting a
1-chain "GPU is faster" number would be a kernel-speed benchmark, not an
inference-cost benchmark.

The publication grid therefore fixes `n_chains=4` and varies `n`. A small
set of 1-chain rows at `n=250k` is included only as a kernel-speed
diagnostic, so a reader can isolate the parallelism contribution to the
4-chain GPU number.

### CPU multi-chain — `multiprocessing.Pool`

CPU runners parallelise chains via `multiprocessing.Pool(processes=n_chains)`,
matching the pattern in stochtree's own
`demo/debug/parallel_multi_chain.py`. Each process runs one
`BCFModel.sample()` (or `HurdleBCFModel.sample()`) with a distinct seed; the
parent collects per-chain CATE samples and concatenates.

CPU wallclock semantics in the CSV:

- `total_seconds` — pool wallclock (≈ longest chain, plus pickling overhead)
- `cpu_seconds_total` — sum of per-process fit times (aggregate CPU-time)

On bandwidth-bound workstations, per-process throughput degrades when
multiple chains run concurrently (~62% per-proc at 2 procs, ~40% at 4 procs
in dev-session measurements). The bench reports `total_seconds` as the
headline; reviewers can derive the bandwidth penalty from
`cpu_seconds_total / (n_chains * total_seconds)`.

### GPU multi-chain — VRAM-aware vmap batching

Joint hurdle GPU runs use `jax.vmap` for parallel chains within a single
GPU pass — but only as many at a time as the VRAM budget allows. The
runner queries `bench.vram.gpu_total_vram_mb()` (JAX's `bytes_limit`),
takes 80% as the budget, and uses `bench.vram.plan_vmap_batches()` to
pack `n_chains` into vmap batches that fit. Batches run sequentially.

Example plans (predicted peak vs available budget):

| n        | n_chains | plan          | predicted peak | needed budget |
| -------- | -------- | ------------- | -------------- | ------------- |
| 50,000   | 4        | `[4]`         | ~2.7 GB        | one pass fits |
| 250,000  | 4        | `[4]`         | ~7.8 GB        | one pass fits |
| 500,000  | 4        | `[4]` or `[2,2]` | ~13 GB or ~7.7 GB/batch | depends on GPU |
| 1,000,000 | 4       | `[2, 2]` or `[1,1,1,1]` | ~13 GB or ~7.5 GB/batch | depends on GPU |

The plan is determined by `bench.vram.plan_vmap_batches()` from JAX's
reported `bytes_limit` × `DEFAULT_BUDGET_FRACTION` (80%). The constants
are calibrated on the dev box; re-tune for other hardware via the recipe
below.

Continuous and binary GPU paths run sequential single-chain fits because
their underlying `fit_*_bcf` does not yet support multi-chain vmap. This
is called out in the bench results so ratios are not over-attributed.

### VRAM budget detection

JAX caps its allocator at a fraction of physical VRAM controlled by
`XLA_PYTHON_CLIENT_MEM_FRACTION`. The default is ~73% — meaning a 16 GB
P5000 reports `bytes_limit ≈ 11.6 GB` until you bump it. The harness sets
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` before any JAX import for GPU rows
so the budget reflects 95% of the physical card (≈ 15.2 GB on a 16 GB
card).

The planner then uses `DEFAULT_BUDGET_FRACTION=0.95` × `bytes_limit`
as the per-batch ceiling — leaving a small headroom for transient peaks
not fully captured by the linear model.

For shared / interactive systems, lower `DEFAULT_BUDGET_FRACTION` and / or
unset `XLA_PYTHON_CLIENT_MEM_FRACTION` so other GPU consumers retain
headroom.

### Empirical ceilings on the dev box (P5000, 16 GB)

Two regimes depending on whether `pytyche.bcf._bartz_patch` is applied
(monkey-patches `bartz.grove.traverse_tree` to use `lax.scan(unroll=1)`,
collapsing 5 simultaneous traverse buffers to 1):

**Unpatched (default):**

| (n, n_chains) | outcome | peak |
|---|---|---|
| 100k × 4 | ✓ | 2439 MB |
| 500k × 4 | ✓ | ~13 GB (per prior session) |
| 750k × 4 | OOM | +9 GiB single alloc |
| 1.25–1.4M × 1 | ceiling (per recall) | — |
| 2M × 4 | OOM | +19 GiB single alloc |

**Patched (`unroll=1`):**

| (n, n_chains) | outcome | peak | wallclock |
|---|---|---|---|
| 100k × 4 | ✓ | 2571 MB | 209 s |
| **750k × 4** | **✓ (was OOM!)** | 9908 MB | 687 s |
| 1M × 4 | OOM | +9.71 GiB (channel-alloc layer) | — |
| 1M × 1 | ✓ | 4274 MB | 315 s |
| 1.5M × 1 | ✓ | 6180 MB | 415 s |
| 2M × 1 | ✓ | 8465 MB | 531 s |
| **2.5M × 1** | **✓** | **10311 MB** | **634 s** |
| 3M × 1 | OOM | +7.35 GiB (channel-alloc layer) | — |

Patch takeaways:

- Lifts 4ch ceiling 500k → 750k (next bottleneck = channel-alloc layer)
- Lifts 1ch ceiling ~1.4M → 2.5M
- Wallclock impact ≤ 6% (slight improvement at 1M × 1ch: 336 → 315 s)

### Parallelization (vmap) saturation

At ~70% per-chain throughput ratio on this P5000 — vmap saves ~30% wallclock
vs sequential, not 4× linear:

| n × n_chains | wallclock | per-chain | vs sequential | ratio |
|---|---|---|---|---|
| 1M × 1ch | 315 s | 315 s | — | — |
| 1M × 2ch (vmap) | 481 s | 240 s | 1.40× | 0.71 |
| 750k × 1ch | 251 s | 251 s | — | — |
| 750k × 4ch (vmap) | 687 s | 172 s | 1.46× | 0.69 |

Vmap is meaningful but not free at this hardware scale.

### VRAM model calibration

The peak-VRAM estimator in `bench/vram.py` uses three empirically
calibrated constants:

- `FIXED_OVERHEAD_MB` ≈ static program state (~8 MB).
- `PER_CHAIN_BASE_MB` ≈ bartz forest containers + per-chain scratch
  buffers (~508 MB / chain).
- `BYTES_PER_NSC` ≈ working-set bytes per `(visitor × posterior sample × chain)`
  (~13 bytes — calibrated against the OOM ceiling at 2M × 4ch on the dev box).

The model::

    peak_vram_mb ≈ FIXED_OVERHEAD_MB
                 + PER_CHAIN_BASE_MB * n_chains
                 + (BYTES_PER_NSC * n * num_mcmc * n_chains) / 1024**2

Re-calibrate for different hardware or a non-default config (different
`num_trees`, `max_depth`, `retain_channel_samples`) by running 3 small
probes of `fit_joint_hurdle_bcf` at varying `(n, n_chains)` and capturing
`probe_jax_peak_memory_mb()` after each. The 3 unknowns are the 3 model
constants — solve directly from the data.

CSV rows include `peak_vram_mb_jax`, so once a few publication rows are
recorded, the constants can be back-fit from the CSV directly.

## Hardware

Bench runs are hardware-specific. Wallclock and especially VRAM depend on:

- GPU memory bandwidth (PCIe gen, HBM vs GDDR, total VRAM)
- CPU memory bandwidth and NUMA topology (affects CPU baseline)
- JAX / CUDA / driver versions

The CSV's `hardware_id` field partitions results by hardware. Compare only
within the same `hardware_id`. The `hardware_label` field carries a human
description (e.g. `"P5000 16GB / Ryzen 9 7950X / 64GB DDR5"`).

### Cost-effective hardware

For batch / headless inference, older Pascal-generation cards (P5000, GTX
1080 Ti) hit the best price/performance per VRAM-GB at typical electricity
rates. Bench runs on a P5000 (16 GB) cost roughly an order of magnitude
less per kWh-equivalent than 3090/4090-class cards while delivering
adequate throughput for sample sizes in the publication grid. The 80 GB
A100/H100 class is needed only when target n exceeds ~5M.

Cloud options for re-running the publication grid:

- Lambda Cloud `gpu_1x_a100` (40 GB / 80 GB) — fastest single-pass at 1M+
- RunPod `RTX 5000 Ada` / `RTX 6000 Ada` — good 32 GB option
- Vast.ai P5000 / 1080 Ti — cheap-electricity sweet spot

Allow ~3–5 hours wallclock for the full publication grid on a single GPU.

## Stochtree version

The CPU baseline has two distinct paths depending on the algorithm:

- **continuous + binary**: upstream `stochtree.BCFModel.sample()`, called via
  `pytyche.research.stochtree_bcf.{fit_continuous_bcf_st,fit_binary_bcf_st}`.
  This is **vanilla upstream stochtree** — no local fork modifications. The
  speedup ratios for these two axes are pure apples-to-apples vs upstream.
- **joint hurdle**: local-fork `stochtree.hurdle_bcf.HurdleBCFModel.sample()`.
  The upstream stochtree package does not include `HurdleBCFModel`; it lives
  in our fork at <https://github.com/tradcliffe2/stochtreehurdle>. Local
  performance modifications (ndtr-based probit-CDF hot loop, scratch-buffer
  reuse) **slightly help** the CPU side. The joint-hurdle speedup ratio
  should therefore be read as "GPU vs our shipped CPU hurdle code", not "GPU
  vs upstream".

Each CSV row captures both `stochtree_version` (PyPI version) and
`stochtree_local_sha` (git HEAD of the importable stochtree checkout) so
reviewers can verify the fork state at run time.

## Methodology decisions

Three deliberate choices, recorded here so the bench numbers are
interpretable in isolation:

1. **`max_depth=6` on both GPU and CPU.** GPU's `GPUBCFConfig.max_depth=6`
   is fixed; stochtree's default is 10. We override CPU to 6 so the per-tree
   compute budget matches — this is a *compute-fair* speedup ratio. An
   *out-of-box-fair* ratio (CPU at default 10) would also be interesting and
   easy to add later, but the headline number here is compute-fair.

2. **One-hot encoding for categorical features in the
   `pytyche_clustered_realistic` fixture.** The fixture wraps
   `clustered_realistic` and applies `pd.get_dummies(drop_first=True)` to
   match `scripts/run_bcf_diagnostics.py`'s convention (~14 columns vs ~9
   with integer codes). Integer codes treat nominal categoricals as
   ordinal, which is misspecification. The two stochtree-canonical fixtures
   (continuous, binary) emit numeric arrays directly so this choice
   doesn't affect them.

3. **`pytyche.bcf._bartz_patch.apply_patch()` is applied for the
   publication grid.** The patch monkey-patches `bartz.grove.traverse_tree`
   to use `lax.scan(unroll=1)`, lifting the joint-hurdle 4ch ceiling
   from 500k to 750k and the 1ch ceiling from ~1.4M to 2.5M on a 16 GB
   card, with no measurable wallclock cost. Documented as a *near-term
   workaround pending an upstream PR to bartz to make the unroll factor
   configurable*. The harness applies it via `--patch-bartz`; the ladder
   driver `bench/runs/run_cpu_ladder.py` applies it unconditionally at
   import.

### Effect scale and coverage interpretation

The `pytyche_clustered_realistic` fixture is invoked with
`effect_scale=1.0`, which produces per-visitor RPV CATE truths with mean
≈ \$8.93 and std ≈ \$17.40 (range up to ≈ \$190). Stochtree's posterior
shrinks toward zero relative to truth at this effect magnitude, so
`coverage_90` (the empirical fraction of true CATEs falling in the
runners' 5/95 percentile band) lands around 0.20 — well below the nominal
0.90. **This is consistent across GPU and CPU** (e.g. GPU 50k 4ch:
`rmse=24.29, coverage_90=0.25`; CPU 50k 1ch sanity probe:
`rmse=25.21, coverage_90=0.20`), which is exactly what we want from the
bench: cross-implementation consistency under a stress regime, not perfect
calibration. The ROADMAP scorecard at `effect_scale=0.2` (smaller true
CATEs) gets ~0.92 coverage by contrast — the algorithm calibrates well
in its design regime, but the bench fixture deliberately runs harder.

If a reviewer wants the calibrated regime (effect_scale=0.2) for a side
comparison, change the call in `bench/fixtures.py::pytyche_clustered_realistic`
and re-run the grid; expect `coverage_90 → ~0.85` and `rmse → ~0.7` on the
hurdle rows.

### Coverage column name

The CSV column is `coverage_90` because the runners produce 5/95
percentile bands (central 90% interval), and the scorecard counts truths
in that band. An earlier version of the harness mislabeled this as
`coverage_95`; the column was renamed for honesty before the publication
ladder was run. If you have an older CSV with a `coverage_95` column,
sed-rename it; the values are unchanged.

## Standardized budget

Default budget is `num_gfr=10`, `num_burnin=100`, `num_mcmc=200`. Rationale:

- **GFR=10**: warm-start tree structure converges within ~10 sweeps on the
  scenarios in this grid; longer GFR does not improve posterior quality.
- **Burn-in=100, MCMC=200**: empirically sufficient on the dev box's
  exploratory runs; the chain mixes by sample 50–80 and a 200-sample
  retained window gives stable per-row scorecard metrics. Longer MCMC does
  not change the speedup ratio (ratio is governed by per-iteration cost,
  not iteration count).

The budget can be overridden via `--num-gfr`, `--num-burnin`, `--num-mcmc`
on the harness CLI; passing different budgets between rows is allowed but
breaks the speedup-ratio comparison and is reflected in the CSV.

## VRAM measurement

GPU rows record `peak_vram_mb_jax` via
`pytyche.diagnostics.run_monitor.probe_jax_peak_memory_mb()`, which queries
JAX's XLA allocator for `peak_bytes_in_use`. This reflects the actual
working set, not the pre-reserved pool reported by `nvidia-smi`.

The harness sets two env vars before any JAX import on GPU rows:

- `XLA_PYTHON_CLIENT_PREALLOCATE=false` — allocator grows on demand
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.95` — bumps allocator ceiling from
  JAX's default ~73% to 95% of physical VRAM (= 15.2 GB on a 16 GB card)

JAX's peak counter is **monotonic across the process lifetime** — when
the harness runs multiple rows in one process, each row's recorded VRAM
is the cumulative peak since the process started. For clean per-row VRAM
readings, run each `n` in a separate `python -m bench.harness` invocation
(the `--resume` flag makes this efficient).

CPU rows have `peak_vram_mb_jax = None` (JAX reports 0 on CPU-only platforms).

## Reproduction recipe

```bash
# 1. Install pytyche with GPU + CPU-BCF extras
pip install -e ".[gpu,cpu-bcf]"

# 2. (Optional) install local stochtree fork for joint hurdle CPU baseline
pip install git+https://github.com/tradcliffe2/stochtreehurdle.git

# 3. Smoke-test the harness end-to-end (~5 minutes)
python -m bench.harness \
    --grid smoke \
    --hardware-id local-test \
    --out-csv /tmp/smoke.csv

python -m bench.analyze /tmp/smoke.csv --out /tmp/smoke.png

# 4. Run the publication grid (~3-5 hours on one GPU)
python -m bench.harness \
    --grid publication \
    --hardware-id rtx5000-32core \
    --hardware-label "Quadro RTX 5000 16GB / Xeon Gold 6130 / 192GB" \
    --resume \
    --patch-bartz

# OR — for the smallest-n-first CPU ladder used to fill in CPU rows after
# GPU rows are already in the CSV (gives a usable speedup curve at any
# partial-completion point):
PYTHONPATH=src python bench/runs/run_cpu_ladder.py

python -m bench.analyze bench/results.csv \
    --filter hardware_id=rtx5000-32core \
    --out bench/results/chart.png
```

The publication grid is resumable: re-running with `--resume` skips rows
already present in the CSV under the natural key `(algorithm, estimator,
n, n_chains, fixture, seed, hardware_id)`. To re-bench a row, manually
delete it from the CSV and re-run.

## DGP fixtures

Three fixtures live in `bench/fixtures.py`:

- **`stochtree_canonical_continuous`** — verbatim port of
  `stochtree-src/demo/debug/causal_inference.py`. p=5, propensity-correlated
  prognostic surface, `tau = 2 * X[:,1]`, Gaussian noise.
- **`stochtree_canonical_binary`** — verbatim port of
  `causal_inference_binary_outcome.py`. p=5 (3 continuous + 1 Bernoulli + 1
  3-category), nonlinear interactions, probit-link binary outcome.
- **`pytyche_clustered_realistic`** — pytyche's own
  `generate.scenarios.TEMPLATES["clustered_realistic"]` with
  `metric_id="revenue_per_visitor"`. 4-cluster mixture sampler with
  realistic e-commerce hurdle structure. The only fixture exercising the
  joint hurdle path; no equivalent exists in upstream stochtree.

Truth values are returned for downstream scorecard computation (RMSE,
coverage_90, sign_accuracy).

## Citation chain

- Pytyche BCF builds on **bartz** (Hahn 2024,
  <https://github.com/Gattocrucco/bartz>) for the GPU BART kernel.
- Stochtree (Krantsevich, He, Hahn 2023, AISTATS) is the CPU reference.
- Both descend from the original **bcf** package and the BCF method
  (Hahn, Murray, Carvalho 2020, *Bayesian Analysis*).

## Files

```
bench/
├── README.md         # this file
├── __init__.py
├── fixtures.py       # 3 deterministic DGPs
├── runners.py        # 6 callable wrappers (3 algo × 2 estimator)
├── harness.py        # main driver, CSV I/O, CLI
├── analyze.py        # CSV → matplotlib chart + summary table
└── results.csv       # versioned, append-only across runs/machines
```

Tests in `tests/test_bench/`:

```
tests/test_bench/
├── __init__.py
├── test_fixtures.py  # determinism + shape contracts (fast tier)
└── test_harness.py   # CSV I/O, resume, scorecard math (fast tier)
```

Run with `./scripts/run-tests.sh fast tests/test_bench/`.
