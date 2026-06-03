# Overnight bench + profile session — 2026-05-08

Continuation of the bench-suite work. Earlier-in-day findings (pre-overnight)
are in `bench/SESSION_NOTES_2026-05-08.md`. This doc captures the overnight
bench run, the CPU phase profile, the GPU profile, and the algorithmic
findings that motivated the `gpu-hurdle-parallel-lml` OpenSpec change.

## Reproduction

All commands assume `cd /var/home/tim/projects/pytyche` and a clean process
state (`pgrep -af spawn_main` empty, `nvidia-smi memory.used < 100 MB`).

### Overnight bench grid

```bash
# Phase 1 — CPU ladder (~3.5 hr): hurdle 1ch 250k/500k/750k + continuous 2M.
PYTHONPATH=src python3 bench/runs/run_cpu_ladder.py \
    > bench/runs/cpu_ladder_2026-05-08.log 2>&1 &

# Phase 2 — chained: 4ch hurdle CPU 500k/750k + GPU 1ch hurdle pairings
# 250k/500k/750k + render chart + summary md (~1.8 hr).
# Auto-launches when phase 1's PID exits, polled at 30s intervals:
( while kill -0 <PHASE1_PID> 2>/dev/null; do sleep 30; done; \
  PYTHONPATH=src python3 bench/runs/run_overnight_phase2.py ) \
    >> bench/runs/cpu_ladder_2026-05-08.log 2>&1 &
```

The `--patch-bartz` ceiling lift (`pytyche.bcf._bartz_patch.apply_patch()`)
is applied unconditionally at the top of both ladder scripts — that's what
allows hurdle 4ch at 750k to fit on a 16 GB card.

Hardware: Quadro RTX 5000 16GB / Xeon Gold 6130 (32 cores, 2 NUMA nodes,
192 GB DDR4). One-hot encoded fixture (~14 columns). Default budget
(num_gfr=10, num_burnin=100, num_mcmc=200), max_depth=6 on both sides.

### CPU phase profile (GFR vs MCMC split)

```bash
PYTHONPATH=src python3 bench/runs/run_phase_profile.py \
    > bench/runs/phase_profile_v2_2026-05-08.log 2>&1
```

Configures `EXPERIMENTS = [(50_000,1), (50_000,4), (250_000,1), (250_000,4)]`.
Outputs JSONL at `bench/runs/phase_timings_2026-05-08.jsonl` (per-chain
records with `experiment_id, gfr_seconds, mcmc_seconds`) and summary md.

**Critical pitfall** (fixed in committed version): top-level `os.environ`
assignment + `unlink(JSONL)` MUST live inside `if __name__ == "__main__":`
or inside `main()`. Otherwise spawn workers re-import the script, re-execute
the unlink, and wipe prior experiments' records. Symptom: only the LAST
experiment's records survive, and naive parsers misalign them with prior
experiments.

### Hardware sampler

```bash
# In parallel with the phase profile. Captures per-spawn-worker CPU + NUMA
# placement at 5s intervals.
( echo "ts,exp_id,pid,last_cpu,numa_node,utime,stime,vmrss_kb,state"
  while true; do
    ts=$(date +%s.%N)
    for pid in $(pgrep -f spawn_main 2>/dev/null); do
      [[ -r /proc/$pid/stat ]] || continue
      line=$(tr '\0' ' ' < /proc/$pid/stat 2>/dev/null)
      rest=${line#*)}
      read -ra F <<< "$rest"
      last_cpu=${F[36]}
      numa=$(( last_cpu < 16 ? 0 : 1 ))
      rss=$(awk '/^VmRSS:/ {print $2}' /proc/$pid/status 2>/dev/null)
      exp_id=$(tr '\0' '\n' < /proc/$pid/environ 2>/dev/null \
               | awk -F= '/^BENCH_EXP_ID=/ {print $2}')
      echo "$ts,$exp_id,$pid,$last_cpu,$numa,${F[11]},${F[12]},$rss,${F[0]}"
    done
    sleep 5
  done
) > bench/runs/hw_samples_2026-05-08.csv 2> /tmp/hw_sample_err.log &
```

Same logic available as `bench/runs/sample_hw.py` (Python form, more thorough
— per-NUMA-node CPU% aggregation). Both committed.

### GPU profile (production sizing)

```bash
PYTHONPATH=src python3 bench/runs/run_gpu_profile.py \
    > bench/runs/gpu_profile_2026-05-08.log 2>&1
```

Hardcoded to n=250k 1ch, num_burnin=100, num_mcmc=200, `gfr_backend=cpu`
(skip GFR JIT churn). Warmup uses the SAME params as trace so JIT cache hits
(chunk fns are `@partial(jax.jit, static_argnums=(2,))` on `chunk_length` —
mismatched warmup/trace lengths trigger fresh compilation, polluting the
trace with compile time).

Outputs `bench/runs/gpu_profile_2026-05-08/{continuous,hurdle}_trace/...`
(perfetto + xprof viewable, ~250–390 MB each, **gitignored**). Memory
profiles in pprof format.

### View profile data

```bash
# Top events from the trace JSON (compressed):
zcat bench/runs/gpu_profile_2026-05-08/hurdle_trace/plugins/profile/*/thorium.trace.json.gz \
  | python3 -c '
import json, sys
data = json.load(sys.stdin)
events = data.get("traceEvents", [])
from collections import defaultdict
durs = defaultdict(list)
for e in events:
    if e.get("ph") == "X" and "name" in e and "dur" in e:
        durs[e["name"]].append(float(e["dur"]))
for name, ds in sorted(durs.items(), key=lambda kv: -sum(kv[1]))[:25]:
    print(f"{name[:60]:<60} cnt={len(ds):>6}  total={sum(ds)/1000:>9.1f}ms")
'
```

**Profile gotcha**: trace-event capture truncates at ~1,000,000 events,
which corresponds to roughly the first **2 seconds of wallclock** at our
configuration. Events that START in that window but END later (long
preprocess + first scan body) are still captured fully. Events that START
after the cutoff are entirely missing. So:

- continuous trace's `while.13` count=1 captures one full 6.4s scan covering
  all 300 iters
- hurdle trace's `while.13` count=1 captures one full 6.7s scan covering
  ONE chunk = 50 iters; later chunks aren't captured

This was confusing initially because both traces report `while.13` cnt=1
total≈6.5s, suggesting "same GPU compute time." Actually: same per-chunk
duration, but hurdle's chunk does 50 iters vs continuous's 300, so
**per-iter GPU compute is 6.4× higher for hurdle.**

## Findings

### Bench publication results

GPU/CPU speedup at production sizing (`bench/results.csv`, see
`bench/runs/overnight_summary_2026-05-08.md` for the full table):

| algorithm | n | n_chains | gpu_s | cpu_s | speedup |
|---|---|---|---:|---:|---:|
| continuous | 50k → 2M | 1 | 30 → 129 | 157 → 8107 | **5.2× → 62.7×** |
| binary | 50k → 250k | 1 | 26 → 40 | 160 → 778 | 6.2× → 19.4× |
| joint hurdle | 50k → 750k | 4 | 181 → 748 | 426 → 3392 | **2.4× → 4.5× (plateau)** |
| joint hurdle | 250k → 750k | 1 | 158 → 285 | 756 → 2453 | 4.8× → 8.6× |

Skipped: binary 1M/2M (tracks continuous within 10%, not worth ~3 hr CPU
wallclock). Skipped: hurdle 2.5M 4ch (would take ~10 hr CPU; GPU has the
data point as 2.5M 1ch for max-throughput demo).

### CPU phase profile — GFR vs MCMC split

Per-chain timings (`bench/runs/phase_timings_2026-05-08.jsonl`):

| n | n_chains | wall | per-chain max GFR | per-chain max MCMC | GFR % wall | GFR_4ch/GFR_1ch | MCMC_4ch/MCMC_1ch |
|---|---|---:|---:|---:|---:|---:|---:|
| 50k | 1 | 150s | 15.5s | 128.9s | 10.7% | — | — |
| 50k | 4 | 423s | ~300s | ~134s | 70% | **~19.4×** | **~1.04×** |
| 250k | 1 | 758s | 82.6s | 656.6s | 11.2% | — | — |
| 250k | 4 | (missing — see below) | ~580s | ~660s | (back-solved) | **~7.2×** | **~1.0×** |

The 250k 4ch row was the LAST experiment of the run; we have its
back-solved estimate from `4ch_wall = GFR_ratio × GFR_1ch + MCMC_1ch`
using the bench's prior measurement of 250k 4ch wall = 1247s.

**Confirmed: the user's NUMA bandwidth hypothesis.**

- GFR is OMP-parallel across features (~14 features × n rows → all-cores
  per chain). 4 chains × ~14 OMP threads = ~56 on 32 cores → **massive
  oversubscription** with cache thrashing. Per-chain GFR slowdown ratio
  is **19× at 50k, ~7× at 250k** — shrinks with n because per-region work
  amortizes OMP setup overhead.
- MCMC is mostly single-threaded per chain at our leaf sizes (max_depth=6
  → leaves of size n/64; chunk_size<100 in
  `_step.py:AccumulateSuffStatProposed` falls back to single-thread).
  4 chains run on 4 of 32 cores, OS scheduler spreads them across the
  2 NUMA nodes (verified in `bench/runs/hw_samples_2026-05-08.csv`:
  workers 2474823/2474825 on cpus 16/18 = node 1, workers 2474824/2474826
  on cpus 5/7 = node 0). **Cross-NUMA-node parallelism gives MCMC
  effectively the full 12-channel bandwidth across 4 chains, so per-chain
  MCMC throughput is ~unchanged from solo (1.04× slowdown).**

**Why 4-chain hurdle GPU speedup plateaus at ~4.5×**: as n grows, GFR's
fraction of 1-chain wall stays ~10–11%, but its 4ch slowdown shrinks
(19× → 7× → less). MCMC remains ~free under 4-chain via NUMA. So the
4-chain CPU wall trends toward 1× the 1-chain wall as n grows. The
"plateau" was the bench's 4ch CPU running faster (relative to 1ch) at
larger n while GPU vmap saturation cost stayed flat.

### CPU bench worker uses suboptimal Pool pattern

**Discovered late in session**: the bench's `bench/stochtree_workers.py`
uses `multiprocessing.Pool(processes=n_chains)` to run all N chains'
GFR + MCMC concurrently. This is the worst case from the GFR/MCMC
analysis above — all 4 GFRs fight for cores simultaneously.

The pre-existing pytyche scripts already had a better pattern:

- `scripts/compare_cpu_gpu.py:140-240` — `cpu_fit_hurdle()` — sequential
  GFR (each chain uses all cores), then parallel MCMC via
  `concurrent.futures.ThreadPoolExecutor`
- `scripts/diag_multichain.py:60-220` — same pattern + NUMA pinning per
  MCMC chain via `os.sched_setaffinity(0, numa_cpus)`

The bench docstring (`runners.py:22-25`) cites stochtree's
`demo/debug/parallel_multi_chain.py` as the model — but stochtree's
example runs ONE GFR + N parallel MCMC, not N concurrent (GFR + MCMC).
The bench author imitated the Pool dispatch but missed the GFR/MCMC
phase split.

**Predicted impact** of switching the bench worker to the diag_multichain
pattern (back-solved from phase profile data):

| n | bench 4ch wall (Pool) | predicted 4ch wall (diag_multichain) | predicted speedup vs GPU |
|---|---:|---:|---:|
| 50k | 426s | 4×15.5 + 134 ≈ 197s | 197/181 = **1.09×** (was 2.4×) |
| 250k | 1230s | 4×83 + 657 ≈ 989s | 989/309 = **3.2×** (was 4.0×) |
| 500k | 2341s | 4×155 + 1290 ≈ 1910s | 1910/514 = **3.7×** (was 4.55×) |
| 750k | 3392s | 4×232 + 1935 ≈ 2863s | 2863/748 = **3.8×** (was 4.53×) |

The "plateau at 4.5×" is partly an artifact of the suboptimal CPU pattern.
With the correct pattern, the hurdle 4ch curve looks more like 1.1× → 3.8×
— monotonic-rising, not plateau-shaped.

**Open follow-up**: redo the 4 hurdle 4ch CPU rows using the
diag_multichain pattern. Either (a) update `bench/stochtree_workers.py`
to use the two-phase API + ThreadPoolExecutor + NUMA pinning, or
(b) add a separate runner variant. This isn't blocking the
`gpu-hurdle-parallel-lml` change but should be done before the next bench
publication. Quick fix: ~1 day.

### GPU profile — algorithmic finding

Profile at n=250k 1ch, num_burnin=100, num_mcmc=200 (300 total iters):

| metric | continuous | hurdle | observation |
|---|---:|---:|---|
| `_preprocess_covariates` | 6.4s | 6.7s | identical |
| `quantilized_splits_from_matrix` | 12.7s | 13.1s | identical |
| `while.13` (one scan body invocation) | 6.4s (covers 300 iters) | 6.7s (covers 50 iters of 1 chunk) | **per-iter: 21 vs 134 ms — 6.4× ratio** |
| `loop_dynamic_slice_select_fusion` count | 244,912 | 248,835 | **~same** |
| `input_scatter_fusion` count | 244,911 | 248,833 | ~same |
| `loop_add_fusion` count | 244,911 | 248,832 | ~same |
| `MemcpyD2D` count | 163,283 | 165,879 | ~same |
| traced wall | 132s | 1310s | trace overhead amplifies hurdle 5–6× more |

**Key findings**:

1. **Same number of kernel launches per scan, but hurdle's scan does 50 iters
   while continuous's scan does 300.** So per-iteration: hurdle has ~5000
   kernel launches, continuous has ~800. **6× more kernels per hurdle iter.**
2. **GPU compute itself is identical per kernel launch** (~3.5–4 µs avg).
   Hurdle's per-iter GPU compute is higher purely because it issues more
   kernels per iter, each doing similar amount of work.
3. **The kernel launch overhead is NOT the dominant cost** — it's that the
   custom `_hurdle_step_forest` has more discrete operations per iteration
   than bartz's mature `step_trees`. Most of those operations are real
   compute (sufficient stats, lml current+proposed, leaf samples), not
   wasted launches.

This is the source of the 4× GPU speedup ceiling for hurdle and the
mechanism that the `gpu-hurdle-parallel-lml` OpenSpec change
addresses. See `openspec/changes/gpu-hurdle-parallel-lml/design.md`
for the full restructure.

### bartz vs our hurdle: structural diff

Reference: `bartz-ref/src/bartz/mcmcstep/_step.py`.

bartz BART (which our continuous + binary BCF use unchanged):

- `accept_moves_parallel_stage` (`:285-386`): pre-computes `prelkv`
  (likelihood-ratio factors) and `prelf` (leaf-posterior factors with
  pre-sampled noise) ONCE per iteration via vmap across trees. Depend
  only on proposal structure + hyperparameters, NOT residuals.
- `accept_moves_sequential_stage` (`:859-924`): sequential `lax.scan` over
  trees, body is **~50 lines** (`accept_move_and_sample_leaves`,
  `:976-1068`):
  - 1× `sum_resid` (scatter-add of residuals)
  - 1× `compute_likelihood_ratio` using pre-computed `prelkv`/`prelk`
  - accept/reject
  - posterior leaf sample using pre-computed `prelf`
  - residual update
- `compute_likelihood_ratio` (`:1187-1259`): operates only on the 3 leaves
  whose count/structure changed (move.{node, left, right}). O(1) per tree.

Our `_hurdle_step_forest` (`src/pytyche/bcf/hurdle/step.py:21-206`):

- Stage 1: parallel propose (already vmap'd, like bartz)
- Stage 2: sequential `lax.scan`, body is **~100 lines**:
  - `_log_marginal_hurdle_tree_ng(current)` — 2 scatter-adds + full-tree
    lml sum
  - `_log_marginal_hurdle_tree_ng(proposed)` — same again
  - accept/reject
  - sample alpha leaves (1 more scatter-add)
  - sample beta leaves (1 more scatter-add)
  - **sample gamma leaves** (Gamma posterior — hurdle-specific)
  - multiplicative `tau_hat` backfit (sequential precision dependency)
  - residual backfit
  - tree array updates
- Stage 3: parallel structural updates (already vmap'd, like bartz)

**Per-iter scatter-add count**: bartz ~250 (1/tree), ours ~1000–1500
(4–6/tree). **Per-tree lml work**: bartz O(1) (move-leaves only), ours
O(`tree_size`) (full-tree lml). **Sequential dependency**: bartz none,
ours per-leaf gamma updates `tau_hat` per tree.

The `gpu-hurdle-parallel-lml` change addresses all three:

1. Hoist `prelkv`/`prelf` to a parallel-vmap stage (D2 in design)
2. Replace dual full-tree lml calls with `_log_marginal_hurdle_ratio` (D3)
3. Make per-leaf gamma opt-in (D1) — default off enables full
   parallelization; `True` preserves the +2.2% coverage benefit

### Algorithmic distinction: bartz is BART, not BCF

We import `step_trees` + `step_error_cov_inv` from `bartz.mcmcstep._step`
(bartz BART primitives). Our continuous + binary BCF (`continuous.py:235`,
`binary.py:224,230`) **orchestrate the BCF mu/tau backfitting in our own
wrapper** — bartz operates on a single forest. The hurdle case can't reuse
`step_trees` directly because:

1. bartz's k=1 path is single-channel Gaussian; we need joint
   Normal-Normal (probit binary) + Normal-Gamma (severity) leaves
2. bartz's k=2 multivariate path assumes shared error covariance; our
   hurdle has unit variance for probit + gamma-weighted variance for
   severity
3. (Hurdle-only) per-leaf gamma adds a Normal-Gamma per-leaf precision
   sampler that's not in bartz's primitives

So hurdle was always going to need custom JAX. The optimization is to
write that custom JAX with the same parallel-pre-compute pattern bartz
already proved out for BART.

## Bugs encountered + fixed

### 1. Pool spawn re-imports run_phase_profile.py and re-executes top-level setup

**Symptom**: First profile run produced JSONL with only the LAST
experiment's records. Naive parser (assumed contiguous chunks per
experiment) misassigned them.

**Cause**: `run_phase_profile.py` had at module top level:
```python
if TIMINGS_PATH.exists():
    TIMINGS_PATH.unlink()
os.environ["BENCH_PHASE_TIMINGS"] = str(TIMINGS_PATH)
```
Spawn workers re-import this module on creation, re-executing the unlink
each time. So:
- 50k 1ch worker imports → unlinks → writes 1 record
- 50k 4ch workers import → unlink wipes prior record → write 4 records
- 250k 1ch worker imports → unlinks → writes 1 record
- 250k 4ch workers import → unlink wipes prior → write 4 records

Final state: only 250k 4ch records survived.

**Fix** (committed): move setup inside `main()` so it only runs in the
`if __name__ == "__main__":` branch (which spawn workers don't enter).
Add explicit `experiment_id` field to records for unambiguous parsing
even if write order is unexpected.

### 2. JIT cache miss in initial profile attempt

**Symptom**: First GPU profile attempt at warmup=2/trace=10/20 took 65s
for continuous (vs production 14s for 300 iters). Reported per-iter ratio
was 1.77× (vs production 3.6× ratio).

**Cause**: hurdle chunk fns are `@partial(jax.jit, static_argnums=(2,))`
on `chunk_length`. Warmup compiled chunk_length=2 cache; trace called with
chunk_length=10 (burnin) and chunk_length=20 (sampling), triggering fresh
JIT compilation. Trace was dominated by compile time, not execution time.

**Fix**: use the same `num_burnin` and `num_mcmc` in warmup and trace so
chunk_length matches and JIT cache hits. Production config (100, 200) used
in both.

### 3. Trace event truncation (mentioned above)

Trace captures up to ~1,000,000 events, ~2 seconds of wallclock at our
config. Events truncated silently. Only events that START in the window
are recorded; events that START AFTER are missing entirely.

**Mitigation**: For per-iteration analysis, look at the FIRST scan body
captured (`while.13`) and use kernel-launch counts as the comparable
metric across runs. Don't trust counts of late-starting kernels.

### 4. Earlier session: 4ch hurdle CPU "plateau" was an artifact of suboptimal Pool pattern

See "CPU bench worker uses suboptimal Pool pattern" above. The headline
chart in `bench/results/chart.png` shows hurdle 4ch plateau at ~4.5×;
the underlying cause is partly the bench's wrong CPU pattern. Documented
as an open follow-up.

## Open follow-ups

These came out of this session and aren't yet acted on:

1. **Switch bench's CPU joint-hurdle worker to the diag_multichain pattern**
   (sequential GFR per chain, then parallel MCMC via ThreadPoolExecutor with
   NUMA pinning). Reference: `scripts/diag_multichain.py:60-220`. Will
   meaningfully change the published 4ch hurdle CPU numbers (predicted:
   plateau disappears, monotonic 1.1× → 3.8× curve). **~1 day.**

2. **Implement `gpu-hurdle-parallel-lml`** — see
   `openspec/changes/gpu-hurdle-parallel-lml/`. **~1–2 weeks**, expected
   gain: hurdle 4ch GPU speedup ≥ 12× at n=750k.

3. **Evaluate per-leaf gamma necessity post-SBC pipeline.** Decision
   deferred to one publication cycle of evidence. Note (per user
   2026-05-08): two prior post-hoc coverage fixes have already been tried
   and rolled back: (a) **scale-blind SBC isotonic R(p) correction** —
   doubled the oracle gap (0.46→0.92) in targeting sweeps, reduced TPR
   0.85→0.77; March 22 random-DGP sweep found it a complete no-op
   (`docs/concepts/hurdle-bcf-research.md:387-393`); (b) **Yiu, Fong,
   Holmes & Rousseau (2025) semiparametric posterior correction** —
   implemented, rolled back; failed in the hurdle regime with high
   noise-to-signal ratio on approx-lognormal revenue data
   (`calibration_v2` generator-style fixtures). So per-leaf gamma's +2.2pp
   coverage advantage is currently the ONLY working coverage lever inside
   the BCF inference loop — context shifts the cost-benefit. The opt-in
   flag preserves the lever for users who need it; default-off prioritizes
   GPU parallelization for the bulk of users (and SBC publication numbers,
   where the speedup unlocks larger sweeps).

4. **GPU continuous BCF compose memory** — at 2M continuous 1ch GPU was
   at 6 GB. Going higher (4M+) might need chunked compose like joint_hurdle
   has. Pre-existing finding from prior session, still valid.

5. **Upstream the bartz `unroll=1` change** to retire the
   `pytyche.bcf._bartz_patch` monkey-patch. Pre-existing finding from
   prior session.

6. **Binary 1M/2M GPU/CPU rows** if a reviewer asks. Skipped in this
   session because binary tracks continuous within 10% in the rows we
   measured. ~3 hr CPU wallclock.

## Reference structure of committed bench output

```
bench/
├── results.csv                       # 29 publication rows, primary artifact
├── results/chart.png                 # 2-panel speedup + VRAM
├── README.md                         # methodology + headline numbers
├── SESSION_NOTES_2026-05-08.md       # pre-overnight findings
├── SESSION_NOTES_2026-05-08-overnight.md   # this file
├── runs/
│   ├── overnight_summary_2026-05-08.md   # speedup table per (algo × chains)
│   ├── run_cpu_ladder.py             # phase 1 driver
│   ├── run_overnight_phase2.py       # phase 2 driver (auto-chained)
│   ├── run_phase_profile.py          # CPU GFR/MCMC profile (with fix for
│   │                                 # spawn re-import bug)
│   ├── run_gpu_profile.py            # GPU profile w/ jax.profiler.trace()
│   └── sample_hw.py                  # /proc-based HW sampler
└── (gitignored: *.log, *.jsonl, hw_samples_*.csv, gpu_profile_*/)
```

The .gitignored artifacts are too large or transient for git. Run logs
preserved on the host at the time of the session.
