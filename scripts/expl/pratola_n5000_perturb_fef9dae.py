"""bartz perturb + adaptive-α fit at n=5000 matched config — the real
comparison vs OpenBT.

Runs bartz with perturb_enabled=True (plain per-sweep cutpoint perturbation,
Pratola 2016 §3; rotation OFF, perturb-cv-movetype OFF) AND the adaptive-α
phase (OpenBT brt::adapt: per-tree pertalpha tuned toward 0.44 accept over
nadapt=500 sweeps, adaptevery=100) on the IDENTICAL matched data the OpenBT
golden used (seed 20260513, n_train=5000, n_test=5000).

Config matches OpenBT golden exactly: ntree=200, nadapt=500, adaptevery=100,
nskip=5000, ndpost=5000, sigest=2.4049 (Pratola-HP).

Compare cov90 against (seed 20260513, matched n=5000):
  OpenBT cell A (baseline)        0.650
  OpenBT cell C (rotate+pcv)      0.847
  bartz  cell A (baseline)        0.640
  bartz  perturb, fixed α=0.85    0.762   (prior non-adaptive run)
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
    "/bartz-adapt-fef9dae"
)
SEED = 20260513
NTREE = 200
NADAPT = 500
ADAPTEVERY = 100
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
    X_tr = np.loadtxt(DATA / "x_train.txt")   # full 5000
    y_tr = np.loadtxt(DATA / "y_train.txt")
    X_te = np.loadtxt(DATA / "x_test.txt")
    f_te = friedman(X_te)
    print(f"bartz perturb + adaptive-α fit — matched n=5000 seed {SEED}",
          flush=True)
    print(f"  x_train{X_tr.shape} x_test{X_te.shape} ntree={NTREE} "
          f"nadapt={NADAPT} adaptevery={ADAPTEVERY} nskip={NSKIP} "
          f"ndpost={NDPOST} sigest={SIGEST}", flush=True)
    print(f"  perturb_enabled=True (rotation off, pcv-movetype off)\n",
          flush=True)

    t0 = time.time()
    draws, elapsed, fit = fit_bartz_nonlocal(
        X_tr, y_tr, X_te,
        ntree=NTREE, ndpost=NDPOST, nskip=NSKIP, seed=SEED,
        rotate_prob=0.0, perturb_cv_prob=0.0, perturb=True,
        nadapt=NADAPT, adaptevery=ADAPTEVERY, sigest=SIGEST,
    )
    np.save(OUT / "cell_perturb.npy", draws.astype(np.float32))
    cov90, w90 = cov_at(0.9, f_te, draws)
    cov50, _ = cov_at(0.5, f_te, draws)
    rmse = float(np.sqrt(((draws.mean(axis=0) - f_te) ** 2).mean()))
    pa = np.asarray(fit._bart._mcmc_state.forest.pertalpha)
    print(f"\n=== bartz perturb + adaptive-α (n=5000 matched) ===", flush=True)
    print(f"  fit {elapsed:.0f}s (wall {time.time()-t0:.0f}s)", flush=True)
    print(f"  converged pertalpha: min={pa.min():.4f} max={pa.max():.4f} "
          f"mean={pa.mean():.4f}", flush=True)
    print(f"  cov50={cov50:.4f}  cov90={cov90:.4f}  "
          f"mean_w90={w90:.4f}  rmse={rmse:.4f}", flush=True)
    print(f"\n  reference (seed 20260513, matched n=5000):", flush=True)
    print(f"    OpenBT cell A (baseline)         cov90=0.650", flush=True)
    print(f"    OpenBT cell C (rot+pcv)          cov90=0.847", flush=True)
    print(f"    bartz  cell A (baseline)         cov90=0.640", flush=True)
    print(f"    bartz  perturb, fixed α=0.85     cov90=0.762", flush=True)


if __name__ == "__main__":
    main()
