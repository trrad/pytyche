"""GPU-only wallclock at production sizes with the new move-aware NN path.

Runs joint_hurdle GPU at user-requested sizes (1M 1ch, 2M 1ch, and
250k/500k/750k 4ch) and prints a side-by-side table. Skips CPU baselines
(use bench/results.csv 2026-05-08 for those).

Output is appended to bench/results/wallclock_grid_<date>.csv for later
analysis; per-run summaries are printed live.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

import jax  # noqa: E402

import pytyche.bcf._bartz_patch as _bartz_patch  # noqa: E402
_bartz_patch.apply_patch()

from bench.fixtures import pytyche_clustered_realistic  # noqa: E402
from pytyche.bcf.config import GPUBCFConfig  # noqa: E402
from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf  # noqa: E402


SEED = 2026
BUDGET = {"num_gfr": 10, "num_burnin": 100, "num_mcmc": 200}

# (n, num_chains) — production grid, GPU only.
GRID: list[tuple[int, int]] = [
    (1_000_000, 1),
    (2_000_000, 1),
    (250_000, 4),
    (500_000, 4),
    (750_000, 4),
]

OUT_CSV = REPO / "bench" / "results" / f"wallclock_grid_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)


def run_one(n: int, num_chains: int) -> dict:
    label = f"n={n:,} {num_chains}ch"
    print(f"\n=== {label} ===", flush=True)
    fd = pytyche_clustered_realistic(n=n, seed=SEED)

    cfg = GPUBCFConfig(
        random_seed=SEED, num_chains=num_chains,
        num_burnin=BUDGET["num_burnin"], num_mcmc=BUDGET["num_mcmc"],
        num_gfr_sweeps=BUDGET["num_gfr"],
        per_leaf_gamma=False,  # new default
    )
    t = time.perf_counter()
    result = fit_joint_hurdle_bcf(fd.X, fd.Z, fd.y, fd.propensity, cfg)
    wall = time.perf_counter() - t
    n_iters = BUDGET["num_burnin"] + BUDGET["num_mcmc"]

    phase = result.phase_timing or {}
    summary = {
        "n": n,
        "num_chains": num_chains,
        "wall_total": wall,
        "fit_seconds": float(result.wall_clock_seconds),
        "gfr_seconds": phase.get("gfr_seconds"),
        "mcmc_seconds": phase.get("mcmc_seconds"),
        "compose_seconds": phase.get("compose_seconds"),
        "n_iters": n_iters,
        "ms_per_iter_mcmc": (phase.get("mcmc_seconds") or 0.0) * 1000 / n_iters,
        "samples_per_chain_per_sec": (
            n_iters * num_chains / (phase.get("mcmc_seconds") or 1e-9)
        ),
    }
    print(
        f"  wall={summary['wall_total']:.1f}s  "
        f"fit={summary['fit_seconds']:.1f}s  "
        f"gfr={summary['gfr_seconds']:.1f}s  "
        f"mcmc={summary['mcmc_seconds']:.1f}s  "
        f"compose={summary['compose_seconds']:.1f}s  "
        f"mcmc_per_iter={summary['ms_per_iter_mcmc']:.1f} ms",
        flush=True,
    )
    return summary


def main() -> int:
    print(f"[wallclock_bench_grid] device={jax.devices()}  output={OUT_CSV}", flush=True)
    print(f"[wallclock_bench_grid] budget={BUDGET}", flush=True)
    print(f"[wallclock_bench_grid] grid={GRID}", flush=True)

    rows: list[dict] = []
    fields = [
        "n", "num_chains", "wall_total", "fit_seconds", "gfr_seconds",
        "mcmc_seconds", "compose_seconds", "n_iters", "ms_per_iter_mcmc",
        "samples_per_chain_per_sec",
    ]
    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for n, num_chains in GRID:
            try:
                summary = run_one(n, num_chains)
                rows.append(summary)
                writer.writerow(summary)
                f.flush()
            except Exception as exc:
                print(f"  ! row failed: {type(exc).__name__}: {exc}", flush=True)
                raise

    print("\n--- summary table ---", flush=True)
    print(f"{'n':>10} {'ch':>3} {'wall':>7} {'gfr':>6} {'mcmc':>6} {'ms/iter':>8}", flush=True)
    for r in rows:
        print(
            f"{r['n']:>10,} {r['num_chains']:>3} "
            f"{r['wall_total']:>7.1f} {r['gfr_seconds']:>6.1f} {r['mcmc_seconds']:>6.1f} "
            f"{r['ms_per_iter_mcmc']:>8.1f}",
            flush=True,
        )
    print("\nReference (2026-05-08 bench, pre-change, joint_hurdle GPU):", flush=True)
    print(f"  250k 1ch: total=157.5s mcmc=86.2s gfr=62.6s", flush=True)
    print(f"  250k 4ch: total=309.2s mcmc=173.1s gfr=125.7s", flush=True)
    print(f"  2.5M 1ch: total=649.1s mcmc=417.7s gfr=182.4s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
