"""Per-sweep speed benchmark for `step_perturb`.

Times bartz fits at varying n for three configs:
  - no perturb (grow/prune only — baseline cost reference)
  - perturb on (current commit — Stage A or Stage B depending on checkout)

Run twice — once on the Stage B commit, once after `git -C bartz-ref checkout
<stageA>` — to get an A-vs-B comparison.

Output: ms/sweep at each n, plus the implied perturb-overhead multiplier.

Methodology: do two fits per config (short and long), subtract to isolate
per-sweep cost from JIT compile and one-time init. Same JIT cache hits the
second run so it measures pure sweep cost.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/pytyche/src")
sys.path.insert(0, str(Path(__file__).parent))
from pratola_friedman_replication import fit_bartz_nonlocal

NTREE = 200
MAXDEPTH = 6  # via init_kw if needed; bartz default is 6
NS = [5_000, 50_000, 250_000, 500_000]
SHORT_NDPOST = 5
LONG_NDPOST = 25
NSKIP = 0   # we'll bake warmup into the "short" run as the JIT-fill
SEED = 20260513


def friedman_xy(n: int, p: int = 5, *, rng: np.random.Generator):
    X = rng.uniform(0, 1, size=(n, p)).astype(np.float32)
    f = (10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
         + 20.0 * (X[:, 2] - 0.5) ** 2
         + 10.0 * X[:, 3]
         + 5.0 * X[:, 4])
    y = f + rng.normal(0, 1.0, size=n).astype(np.float32)
    return X.astype(np.float32), y.astype(np.float32)


def time_one(*, n: int, perturb: bool, ndpost: int) -> float:
    rng = np.random.default_rng(SEED + n + (1 if perturb else 0))
    X_tr, y_tr = friedman_xy(n, rng=rng)
    X_te = X_tr[:200]  # small test set; predict cost is incidental
    _, elapsed, _ = fit_bartz_nonlocal(
        X_tr, y_tr, X_te,
        ntree=NTREE, ndpost=ndpost, nskip=NSKIP, seed=SEED,
        rotate_prob=0.0, perturb_cv_prob=0.0, perturb=perturb,
        nadapt=0,
    )
    return elapsed


def per_sweep(*, n: int, perturb: bool) -> tuple[float, float]:
    """Returns (ms_per_sweep, total_long_seconds)."""
    t_short = time_one(n=n, perturb=perturb, ndpost=SHORT_NDPOST)
    t_long = time_one(n=n, perturb=perturb, ndpost=LONG_NDPOST)
    ms = (t_long - t_short) * 1000.0 / (LONG_NDPOST - SHORT_NDPOST)
    return ms, t_long


def main():
    print(f"# perturb speed benchmark — ntree={NTREE} maxdepth={MAXDEPTH}",
          flush=True)
    print(f"# short ndpost={SHORT_NDPOST}, long ndpost={LONG_NDPOST}", flush=True)
    print(f"# n,perturb,ms_per_sweep,long_total_s", flush=True)
    for n in NS:
        for perturb in [False, True]:
            try:
                ms, total = per_sweep(n=n, perturb=perturb)
                print(f"{n},{int(perturb)},{ms:.2f},{total:.2f}", flush=True)
            except Exception as e:
                print(f"{n},{int(perturb)},FAILED,{e!r}", flush=True)


if __name__ == "__main__":
    main()
