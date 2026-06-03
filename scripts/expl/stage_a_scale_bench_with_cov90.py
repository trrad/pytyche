"""Stage A perturb vs no-perturb at production scales (n=5k → 500k) using
pytyche-BCF-realistic chain config.

Config matches pytyche BCF's per-channel BART:
  ntree=200, maxdepth=6, nskip=100, ndpost=200,
  perturb: nadapt=100, adaptevery=20 → 400 total sweeps
  no-perturb: nadapt=0 → 300 total sweeps

Friedman synthetic data with held-out test set so cov90 is measurable.
n_test=5000 throughout so the cov90 estimate is comparable across n.

Reports per-n: cov50, cov90, mean_w90, rmse, wall_seconds, pertalpha range
(for perturb runs).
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

NS = [5_000, 50_000, 250_000, 500_000]
N_TEST = 5_000
NTREE = 200
NSKIP = 100
NDPOST = 200
NADAPT = 100
ADAPTEVERY = 20
SEED = 20260513
OUT = Path("/var/home/tim/projects/pytyche/runs/stage-a-scale-bench-2026-05-26")


def friedman_xy(n: int, p: int = 5, *, rng: np.random.Generator,
                noise_sd: float = 1.0):
    X = rng.uniform(0, 1, size=(n, p)).astype(np.float32)
    f = (10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
         + 20.0 * (X[:, 2] - 0.5) ** 2
         + 10.0 * X[:, 3]
         + 5.0 * X[:, 4])
    y = f + rng.normal(0, noise_sd, size=n).astype(np.float32)
    return X.astype(np.float32), y.astype(np.float32), f.astype(np.float32)


def cov_at(level, f_true, draws):
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    ql = np.quantile(draws, lo, axis=0)
    qh = np.quantile(draws, hi, axis=0)
    return float(((f_true >= ql) & (f_true <= qh)).mean()), float(np.mean(qh - ql))


def run_one(n: int, perturb: bool, rng: np.random.Generator) -> dict:
    X_tr, y_tr, _ = friedman_xy(n, rng=rng)
    X_te, _, f_te = friedman_xy(N_TEST, rng=rng)

    t0 = time.time()
    if perturb:
        draws, elapsed, fit = fit_bartz_nonlocal(
            X_tr, y_tr, X_te,
            ntree=NTREE, ndpost=NDPOST, nskip=NSKIP, seed=SEED,
            rotate_prob=0.0, perturb_cv_prob=0.0, perturb=True,
            nadapt=NADAPT, adaptevery=ADAPTEVERY,
        )
        pa = np.asarray(fit._bart._mcmc_state.forest.pertalpha)
        pa_stats = dict(min=float(pa.min()), max=float(pa.max()),
                        mean=float(pa.mean()))
    else:
        draws, elapsed, _ = fit_bartz_nonlocal(
            X_tr, y_tr, X_te,
            ntree=NTREE, ndpost=NDPOST, nskip=NSKIP, seed=SEED,
            rotate_prob=0.0, perturb_cv_prob=0.0, perturb=False,
            nadapt=0,
        )
        pa_stats = None
    wall = time.time() - t0
    cov90, w90 = cov_at(0.9, f_te, draws)
    cov50, _ = cov_at(0.5, f_te, draws)
    rmse = float(np.sqrt(((draws.mean(axis=0) - f_te) ** 2).mean()))

    return dict(
        n=n,
        perturb=perturb,
        wall_seconds=wall,
        fit_seconds=elapsed,
        cov50=cov50,
        cov90=cov90,
        mean_w90=w90,
        rmse=rmse,
        pertalpha=pa_stats,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"# Stage A scale benchmark with cov90 (n_test={N_TEST})",
          flush=True)
    print(f"# ntree={NTREE} nskip={NSKIP} ndpost={NDPOST} "
          f"nadapt={NADAPT} (perturb only)", flush=True)
    print(f"# bartz: $PYTHONPATH = {os.environ.get('PYTHONPATH', '<default>')}",
          flush=True)

    results = []
    for n in NS:
        for perturb in [False, True]:
            label = f"n={n} perturb={perturb}"
            print(f"\n=== {label} ===", flush=True)
            try:
                rng = np.random.default_rng(SEED + n)
                res = run_one(n, perturb, rng)
                results.append(res)
                tag = ("perturb" if perturb else "noperturb")
                (OUT / f"{tag}_n{n}.json").write_text(json.dumps(res, indent=2))
                print(f"  wall={res['wall_seconds']:.0f}s  "
                      f"cov50={res['cov50']:.4f}  cov90={res['cov90']:.4f}  "
                      f"mean_w90={res['mean_w90']:.4f}  rmse={res['rmse']:.4f}",
                      flush=True)
                if res['pertalpha']:
                    pa = res['pertalpha']
                    print(f"  pertalpha: min={pa['min']:.4f} "
                          f"max={pa['max']:.4f} mean={pa['mean']:.4f}",
                          flush=True)
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
                results.append(dict(n=n, perturb=perturb, error=str(e)))

    (OUT / "all_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n=== SUMMARY ===", flush=True)
    print(f"{'n':>8}  {'perturb':>7}  {'wall_s':>8}  {'cov90':>6}  "
          f"{'cov50':>6}  {'mean_w90':>9}  {'rmse':>6}", flush=True)
    for r in results:
        if 'error' in r:
            print(f"{r['n']:>8}  {str(r['perturb']):>7}  ERROR: {r['error']}",
                  flush=True)
            continue
        print(f"{r['n']:>8}  {str(r['perturb']):>7}  "
              f"{r['wall_seconds']:>8.0f}  {r['cov90']:>6.4f}  "
              f"{r['cov50']:>6.4f}  {r['mean_w90']:>9.4f}  {r['rmse']:>6.4f}",
              flush=True)
    print(f"\nResults saved to {OUT}/", flush=True)


if __name__ == "__main__":
    main()
