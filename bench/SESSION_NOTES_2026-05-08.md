# bcf-benchmark-suite — Findings & Next-Session Plan

**Status as of 2026-05-08 ~04:35 UTC.** This is a working-state document for the next clean session.

## Outputs delivered this session

- **`bench/` package**: fixtures, runners, harness, analyze chart generator, README
- **`bench/stochtree_workers.py`**: self-contained CPU workers (no JAX import in spawn process — ~25× faster than naive worker that pulls in pytyche/JAX)
- **`bench/vram.py`**: VRAM budget detector + peak model + vmap-batch planner
- **`pytyche.bcf._bartz_patch`**: monkey-patches `bartz.grove.traverse_tree` to `unroll=1` — lifts joint-hurdle 4ch ceiling 500k → 750k, 1ch ceiling 1.4M → 2.5M, no measurable wallclock cost
- **45 fast-tier tests** pass; pyright clean
- **13 GPU rows** landed (continuous/binary 1ch × {50k, 250k, 1M, 2M}, hurdle 4ch × {50k, 250k, 500k, 750k}, hurdle 1ch 2.5M)
- **7 CPU rows landed but with WRONG config** (see issues below — must be discarded)
- **HLO-grounded understanding** of the joint-hurdle peak-VRAM bottleneck (5 simultaneous `(C, T_mu, n, 3)` traverse buffers)
- **Empirical confirmation** that ROADMAP's 50k 1ch CPU = 147s reproduces exactly on this hardware when clean

## Critical bugs / issues found

### 1. CPU worker config mismatch ⚠️ (BLOCKING — invalidates all CPU bench rows from this session)

`bench/stochtree_workers.py` initially didn't pass `alpha_tau` or `max_depth` to `HurdleBCFModel.sample()`, so it used HurdleBCFModel defaults (`alpha_tau=0.25`, `max_depth=10`). The reference script `scripts/run_bcf_diagnostics.py` (which produced the ROADMAP numbers) passes `alpha_tau=0.75` (and uses HurdleBCFModel default `max_depth=10`).

I "fixed" the worker by setting both `alpha_tau=0.75` AND `max_depth=6` (matching GPU's `GPUBCFConfig.max_depth=6`). Need to decide which is the right "fair" comparison:

- **(A) Match GPU's max_depth=6** — compute-fair speedup ratio
- **(B) Match ROADMAP's defaults (max_depth=10 on CPU, 6 on GPU)** — out-of-box-fair, what users actually see

Current `bench/stochtree_workers.py` is (A). Decision pending.

### 2. Fixture encoding differs from ROADMAP

| | columns | encoding |
|---|---:|---|
| `bench/fixtures.py::pytyche_clustered_realistic` | ~9 | integer codes for categoricals |
| `scripts/run_bcf_diagnostics.py` | 14 | `pd.get_dummies(drop_first=True)` |

Same template, different X matrix. One-hot is more correct for nominal categoricals; integer codes treat them as ordinal (misspecification). Bench fixture should be updated to one-hot to match ROADMAP / cleaner statistical practice.

### 3. Continuous BCF GPU CATE de-standardization ✓ FIXED

`run_gpu_continuous` returned tau on standardized scale; now multiplies by `y_std` to get original-scale CATE. RMSE dropped from 0.366 (unfixed) to 0.036 (fixed) at 250k × 4ch.

### 4. Zombie spawn workers from killed runs ⚠️

Pool spawn workers persist past parent kill (use `kill -9 <child_pid>` not just parent). I left zombies running multiple times this session, which contaminated subsequent measurements (e.g. ROADMAP repro #1 showed 181s vs clean 147s — 23% drift purely from zombie contention).

**Mitigation for next session**: always `pkill -9 -f spawn_main` before any new measurement; verify `nvidia-smi memory.used < 100 MB` and `top` shows < 5% non-system CPU before benchmarking.

### 5. Multiprocessing.Pool requires `if __name__ == "__main__":` guard

Spawn workers re-import the script's main module. Without the guard, recursive Pool-in-Pool fork bomb. ✓ Fixed in all our scripts.

### 6. Binary CATE GPU/CPU systematic difference (not a bug, document in README)

GPU binary CATE rmse 0.039 vs CPU 0.087 at 50k. Investigation showed:
- **Both extraction formulas are mathematically equivalent** given the respective parameterizations (GPU midpoint convention; CPU stochtree control-prognostic convention).
- `Corr(GPU, CPU) = 0.94` at n=10k — they estimate the same underlying CATE.
- `Corr(GPU, truth) = 0.95` vs `Corr(CPU, truth) = 0.93` — GPU slightly better.
- **CPU shrinks toward zero more aggressively** (range ±0.37 vs GPU ±0.55 vs truth ±0.87) — bartz has looser tau-leaf prior than stochtree.

This is a posterior-quality difference between bartz and stochtree, not a bench bug. Worth a methodology note in the README.

## What's in `/tmp/bench_full.csv` (do not trust CPU rows)

13 GPU rows (good) + 7 CPU rows (config bug — discard):
- `continuous cpu_stochtree {50k, 250k, 1M}` — wrong alpha_tau
- `binary cpu_stochtree {50k, 250k}` — wrong alpha_tau
- `joint_hurdle cpu_stochtree {50k 4ch, 250k 4ch}` — wrong alpha_tau
- `joint_hurdle cpu_stochtree 50k 1ch` — first attempt at control point, wrong alpha_tau, contaminated by zombie

GPU rows are authoritative and can be reused.

## Plan for fresh session

### Setup
1. **Process hygiene** — boot clean. `pkill -9 -f spawn_main` on entry. Check load avg < 5, nvidia-smi memory < 100 MB.
2. **Verify ROADMAP-script reproduces** (sanity check): run `scripts/run_bcf_diagnostics.py --estimator joint --n 50000 --num-chains 1 --num-burnin 100 --num-mcmc 200 --num-gfr 10 --seed 42` → expect 147s ± 5s.
3. **Decide encoding + max_depth policy**:
   - Recommend: bench fixture switches to **one-hot encoding** to match ROADMAP and standard practice
   - Recommend: keep `max_depth=6` on both sides (compute-fair) and document this clearly in README

### Re-run bench (CPU side only — GPU rows can be reused)
4. **Apply config fixes** to `bench/fixtures.py` (one-hot) and `bench/stochtree_workers.py` (already has alpha_tau=0.75 + max_depth=6).
5. **Run CPU ladder** smallest-first. ~6 hours total wallclock projected:
   - hurdle 50k 1ch (~3 min, validation against ROADMAP 147s)
   - continuous/binary {50k, 250k, 1M, 2M} × 1ch (~4 hr total)
   - hurdle {50k, 250k, 500k, 750k} × 4ch via Pool (~3 hr)
   - hurdle 2.5M × 1ch (skip CPU — GPU-only "max throughput" demo)
6. **Render chart** with `bench/analyze.py`. 3 lines (continuous / binary / hurdle), speedup ratio vs n.

### Stretch (after bench is clean)
7. **Investigate binary CATE shrinkage** — is bartz's tau-leaf prior too loose, or stochtree's too tight? Affects SBC.
8. **Investigate continuous GPU compose memory** — at 2M continuous 1ch GPU was at 6 GB. To go higher (4M+) might need chunked compose like joint_hurdle has.
9. **Upstream the bartz `unroll=1` change** — open PR to bartz to make it configurable, retire the monkey-patch.

## Open methodology questions (decide before fresh session)

1. **Encoding**: integer codes vs one-hot for categorical features. **Recommendation: one-hot, matches ROADMAP and statistical convention.**
2. **max_depth**: GPU=6 fixed; CPU should match (6) or use stochtree default (10)? **Recommendation: 6 on both sides for compute-fair comparison; doc the choice prominently.**
3. **Chain count for continuous/binary**: 1ch only (current bench). Confirmed: pytyche `fit_continuous_bcf` / `fit_binary_bcf` don't support vmap'd multi-chain — 1ch IS the native fast path. **Decision: keep at 1ch.**
4. **Headline metric**: speedup ratio (`cpu/gpu`) vs absolute wallclock. **Recommendation: speedup as headline (3 lines, log-log axes), with absolute wallclock as data labels and methodology section.**
5. **Apply `_bartz_patch` for the bench**: yes/no? Without it, hurdle 4ch capped at 500k. With it, 750k+ available. **Recommendation: yes for the bench; document it as "near-term workaround pending upstream PR".**

## Final speedup numbers we have GPU-only (need CPU re-run for final)

| algo | n | C | GPU wallclock | rmse |
|---|---|---|---:|---:|
| continuous | 50k | 1 | 30.0 | 0.064 |
| continuous | 250k | 1 | 44.2 | 0.043 |
| continuous | 1M | 1 | 77.1 | 0.028 |
| continuous | 2M | 1 | 129.3 | 0.022 |
| binary | 50k | 1 | 25.7 | 0.039 |
| binary | 250k | 1 | 40.1 | 0.027 |
| binary | 1M | 1 | 105.5 | 0.019 |
| binary | 2M | 1 | 188.8 | 0.017 |
| joint_hurdle | 50k | 4 | 181.0 | 24.29 |
| joint_hurdle | 250k | 4 | 309.2 | 24.63 |
| joint_hurdle | 500k | 4 | 514.0 | 24.61 |
| joint_hurdle | 750k | 4 | 748.1 | 24.41 |
| joint_hurdle | 2.5M | 1 | 649.1 | 24.64 |

These are correct and reusable. CPU rows in /tmp/bench_full.csv must be re-run with corrected worker.
