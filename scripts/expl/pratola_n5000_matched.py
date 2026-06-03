"""Single-seed n=5000 matched-config bartz run — Pratola §2.2/§5.2 exact config.

n_train=5000, n_test=5000, m=200 trees, 5000 burn + 5000 post, sigma^2=0.1,
seed 20260513. Three cells: A grow/prune, B +rotate, C +rotate+pcv.

Prints per-cell wall time and cov90 so the n=5000 cost can be measured
directly (vs the n=1500 extrapolation). Saves draws for calibration analysis.

OpenBT side is driven separately via run_pipeline_pratola.py with
OBT_NTRAIN=5000 OBT_NSKIP=5000 OBT_NDPOST=5000.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/pytyche/src")
sys.path.insert(0, str(Path(__file__).parent))
from pratola_friedman_replication import fit_bartz_nonlocal

DATA = Path("/var/home/tim/projects/pytyche/runs/pratola-multiseed-2026-05-15/data/seed_20260513")
OUT = Path("/var/home/tim/projects/pytyche/runs/pratola-n5000-matched-2026-05-15/bartz")

SEED = 20260513
NTREE = 200
NSKIP = 5000
NDPOST = 5000
SIGEST = 2.4049  # Pratola-HP sigest (OpenBT recomputes its own per-seed)
CELLS = [("a", 0.0, 0.0), ("b", 0.2, 0.0), ("c", 0.2, 0.2)]


def friedman(X):
    return (10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
            + 20.0 * (X[:, 2] - 0.5) ** 2
            + 10.0 * X[:, 3] + 5.0 * X[:, 4])


def cov90(f, draws):
    ql = np.quantile(draws, 0.05, axis=0)
    qh = np.quantile(draws, 0.95, axis=0)
    return float(((f >= ql) & (f <= qh)).mean()), float(np.mean(qh - ql))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X_tr = np.loadtxt(DATA / "x_train.txt")  # full 5000
    y_tr = np.loadtxt(DATA / "y_train.txt")
    X_te = np.loadtxt(DATA / "x_test.txt")
    f_te = friedman(X_te)
    print(f"n=5000 matched run — seed {SEED}", flush=True)
    print(f"  x_train{X_tr.shape}  x_test{X_te.shape}  ntree={NTREE}  "
          f"nskip={NSKIP} ndpost={NDPOST}", flush=True)
    print(f"  config matches Pratola 2016 §2.2 (n=5000, m=200, 5000+5000)\n",
          flush=True)

    overall_t0 = time.time()
    for lbl, rot, pcv in CELLS:
        print(f"=== bartz cell {lbl} (rotate={rot}, pcv={pcv}) ===", flush=True)
        t0 = time.time()
        draws, elapsed, _ = fit_bartz_nonlocal(
            X_tr, y_tr, X_te,
            ntree=NTREE, ndpost=NDPOST, nskip=NSKIP, seed=SEED,
            rotate_prob=rot, perturb_cv_prob=pcv, sigest=SIGEST,
        )
        wall = time.time() - t0
        np.save(OUT / f"cell_{lbl}.npy", draws.astype(np.float32))
        c90, mw = cov90(f_te, draws)
        print(f"  >>> cell {lbl}: fit {elapsed:.0f}s (wall {wall:.0f}s)  "
              f"cov90={c90:.4f}  mean_w90={mw:.4f}\n", flush=True)

    print(f"=== bartz n=5000 total wall: {time.time()-overall_t0:.0f}s ===",
          flush=True)


if __name__ == "__main__":
    main()
