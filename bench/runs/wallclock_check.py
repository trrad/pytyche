"""Quick wallclock at the publication grid's (n=250k, 1ch) hurdle GPU config.

No profiler — measures real production wall time. Apples-to-apples vs the
bench/results.csv 2026-05-08 row at n=250000, n_chains=1, joint_hurdle gpu.
"""
from __future__ import annotations

import os
import sys
import time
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


N = 250_000
SEED = 2026
# Publication grid — same as bench/results.csv 2026-05-08 row.
BUDGET = {"num_gfr": 10, "num_burnin": 100, "num_mcmc": 200}


def run(per_leaf_gamma: bool, label: str) -> dict:
    print(f"\n=== {label}  per_leaf_gamma={per_leaf_gamma} ===", flush=True)
    fd = pytyche_clustered_realistic(n=N, seed=SEED)

    cfg = GPUBCFConfig(
        random_seed=SEED, num_chains=1,
        num_burnin=BUDGET["num_burnin"], num_mcmc=BUDGET["num_mcmc"],
        num_gfr_sweeps=BUDGET["num_gfr"],
        per_leaf_gamma=per_leaf_gamma,
    )
    t = time.perf_counter()
    result = fit_joint_hurdle_bcf(fd.X, fd.Z, fd.y, fd.propensity, cfg)
    wall = time.perf_counter() - t
    n_iters = BUDGET["num_burnin"] + BUDGET["num_mcmc"]

    phase = result.phase_timing or {}
    summary = {
        "label": label,
        "per_leaf_gamma": per_leaf_gamma,
        "wall_total": wall,
        "fit_seconds": float(result.wall_clock_seconds),
        "gfr_seconds": phase.get("gfr_seconds"),
        "mcmc_seconds": phase.get("mcmc_seconds"),
        "compose_seconds": phase.get("compose_seconds"),
        "n_iters": n_iters,
        "ms_per_iter_mcmc": (phase.get("mcmc_seconds") or 0.0) * 1000 / n_iters,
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
    print(f"[wallclock_check] n={N:,}  budget={BUDGET}  device={jax.devices()}", flush=True)

    # Pre-change behaviour: per_leaf_gamma=True (what bench/results.csv 2026-05-08 used).
    a = run(per_leaf_gamma=True, label="legacy NG path (matches 2026-05-08 bench)")
    # New default behaviour.
    b = run(per_leaf_gamma=False, label="new NN-severity default")

    print("\n--- comparison ---", flush=True)
    print(f"  legacy NG  total wall: {a['wall_total']:.1f}s  mcmc: {a['mcmc_seconds']:.1f}s",
          flush=True)
    print(f"  new NN     total wall: {b['wall_total']:.1f}s  mcmc: {b['mcmc_seconds']:.1f}s",
          flush=True)
    if a["mcmc_seconds"] and b["mcmc_seconds"]:
        speedup = a["mcmc_seconds"] / b["mcmc_seconds"]
        print(f"  MCMC speedup (NG → NN): {speedup:.2f}×", flush=True)
    if a["wall_total"] and b["wall_total"]:
        wall_speedup = a["wall_total"] / b["wall_total"]
        print(f"  wall speedup (NG → NN): {wall_speedup:.2f}×", flush=True)
    print(
        f"\n  bench 2026-05-08 reference (250k 1ch joint_hurdle gpu): "
        f"total=157.5s, mcmc=86.2s, gfr=62.6s, fit=156.0s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
