## Why

Placeholder proposal scaffolded by `establish-canonical-api` (task 18.10). Captures the scope of the publication-prep runtime-comparison artifact so it doesn't get lost. To be expanded via `/opsx:new` or `/opsx:explore` when the work begins.

The README needs runtime-comparison artifact alongside the SBC calibration graph and e2e sequential-scenario proof-of-function plots. Speed isn't the contribution — but speed is what unlocks SBC R(p) at scale, so the comparison matters for credibility.

## What Changes

Three side-by-side comparisons, all on a fixed reference dataset (~250k visitors, clustered_realistic template):

1. **Pytyche hurdle (joint, GPU) vs custom `stochtree.hurdle_bcf.HurdleBCFModel` (CPU)** — the user's own CPU implementation of the same algorithmic shape (joint shared-tree hurdle BCF). Establishes GPU-vs-CPU speedup at large n on the actual hurdle composition.
2. **Pytyche binary (`fit_binary_bcf`) vs upstream stochtree native binary BCF** — non-hurdle baseline at the binary-only level. Rules out "speedup is an artifact of hurdle composition".
3. **Pytyche continuous (`fit_continuous_bcf`) vs upstream stochtree native continuous BCF** — same rule-out argument at the continuous level.

Outputs:
- `bench/results/runtime_comparison.csv` — n, method, wall-clock, vram (where applicable)
- `bench/runtime_comparison.png` — README-tier visual
- `bench/README.md` — methodology, reproduction recipe

Citation chain: pytyche → stochtree (Krantsevich-He-Hahn AISTATS 2023, the 15-100x-over-original-`bcf` baseline); stochtree → original `bcf` package (Hahn-Murray-Carvalho 2020).

## Impact

- README claim is defensible against the strongest CPU baseline (the user's own custom implementation, not just the original `bcf` package).
- Triangulated against upstream stochtree's native binary + continuous primitives — speedup is real, not just a hurdle-composition artifact.
- No behavioural code changes; pure benchmark infrastructure.
