"""bartz NO-perturb baseline at n=5000 matched config — apples-to-apples
wall-time reference for the Stage B perturb cost.

Identical data, seed, ntree, sigest, nskip, ndpost to `pratola_n5000_perturb.py`
but with perturb=False and nadapt=0. The (perturb wall) − (this wall) divided
by total sweeps gives the marginal per-sweep cost of the plain-perturb step
on top of the grow/prune baseline.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/pytyche/src")
sys.path.insert(0, str(Path(__file__).parent))
from pratola_friedman_replication import fit_bartz_nonlocal

DATA = Path(
    "/var/home/tim/projects/pytyche/runs/pratola-multiseed-2026-05-15"
    "/data/seed_20260513"
)
OUT = Path(
    "/var/home/tim/projects/pytyche/runs/pratola-n5000-matched-2026-05-15"
    "/bartz-noperturb"
)
SEED = 20260513
NTREE = 200
NSKIP = 5000
NDPOST = 5000
SIGEST = 2.4049


def friedman(X):
    return (10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
            + 20.0 * (X[:, 2] - 0.5) ** 2
            + 10.0 * X[:, 3] + 5.0 * X[:, 4])


def cov_at(level, f, draws):
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    ql = np.quantile(draws, lo, axis=0)
    qh = np.quantile(draws, hi, axis=0)
    return float(((f >= ql) & (f <= qh)).mean()), float(np.mean(qh - ql))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X_tr = np.loadtxt(DATA / "x_train.txt")
    y_tr = np.loadtxt(DATA / "y_train.txt")
    X_te = np.loadtxt(DATA / "x_test.txt")
    f_te = friedman(X_te)
    print(f"bartz NO-perturb baseline — matched n=5000 seed {SEED}",
          flush=True)
    print(f"  x_train{X_tr.shape} x_test{X_te.shape} ntree={NTREE} "
          f"nskip={NSKIP} ndpost={NDPOST} sigest={SIGEST}", flush=True)
    print(f"  perturb=False, nadapt=0 (grow/prune only)\n", flush=True)

    t0 = time.time()
    draws, elapsed, _ = fit_bartz_nonlocal(
        X_tr, y_tr, X_te,
        ntree=NTREE, ndpost=NDPOST, nskip=NSKIP, seed=SEED,
        rotate_prob=0.0, perturb_cv_prob=0.0, perturb=False,
        nadapt=0, sigest=SIGEST,
    )
    np.save(OUT / "cell_noperturb.npy", draws.astype(np.float32))
    cov90, w90 = cov_at(0.9, f_te, draws)
    cov50, _ = cov_at(0.5, f_te, draws)
    rmse = float(np.sqrt(((draws.mean(axis=0) - f_te) ** 2).mean()))
    print(f"\n=== bartz NO-perturb (n=5000 matched) ===", flush=True)
    print(f"  fit {elapsed:.0f}s (wall {time.time()-t0:.0f}s)", flush=True)
    print(f"  cov50={cov50:.4f}  cov90={cov90:.4f}  "
          f"mean_w90={w90:.4f}  rmse={rmse:.4f}", flush=True)


if __name__ == "__main__":
    main()
