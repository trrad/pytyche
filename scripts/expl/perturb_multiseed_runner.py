"""Parameterised single-fit runner for the multi-seed Stage A vs Stage B
comparison. Reads SEED + OUT_DIR from env vars so the same script works
from both the Stage A worktree (PYTHONPATH override) and the live Stage B
checkout.

Usage:
  SEED=20260514 OUT_DIR=/.../stageA_seed20260514 \\
      PYTHONPATH=/tmp/bartz-4253a6a/src \\
      python perturb_multiseed_runner.py

Saves draws to ${OUT_DIR}/cell_perturb.npy and writes a one-line summary
to ${OUT_DIR}/summary.json with cov50/cov90/mean_w90/rmse/pertalpha stats.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/pytyche/src")
sys.path.insert(0, str(Path(__file__).parent))
from pratola_friedman_replication import fit_bartz_nonlocal

SEED = int(os.environ["SEED"])
OUT = Path(os.environ["OUT_DIR"])
DATA = Path(
    f"/var/home/tim/projects/pytyche/runs/pratola-multiseed-2026-05-15"
    f"/data/seed_{SEED}"
)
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
    X_tr = np.loadtxt(DATA / "x_train.txt")
    y_tr = np.loadtxt(DATA / "y_train.txt")
    X_te = np.loadtxt(DATA / "x_test.txt")
    f_te = friedman(X_te)
    print(f"# SEED={SEED}  OUT={OUT}", flush=True)
    print(f"# x_train{X_tr.shape} ntree={NTREE} sigest={SIGEST}", flush=True)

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

    summary = {
        "seed": SEED,
        "out_dir": str(OUT),
        "fit_seconds": elapsed,
        "wall_seconds": time.time() - t0,
        "cov50": cov50,
        "cov90": cov90,
        "mean_w90": w90,
        "rmse": rmse,
        "pertalpha_min": float(pa.min()),
        "pertalpha_max": float(pa.max()),
        "pertalpha_mean": float(pa.mean()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDONE seed={SEED}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
