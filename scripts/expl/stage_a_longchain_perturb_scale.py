"""Long-chain perturb spot check at n=250k (+ n=500k for short/medium
configs as stretch). Tests whether extending the chain rescues perturb's
cov90 benefit at production scale — the short-chain benchmark
(perturb_speed_benchmark_with_cov90) showed perturb's +0.12/+0.17 cov90
gain at n=5k/50k collapses to +0.03/−0.01 at n=250k/500k with 300-sweep
chains. The hypothesis: without GFR warm-start, trees don't have time to
develop in 300 sweeps so perturb has nothing to mix; longer chains let
the chain reach an equilibrium where perturb actually moves it.

Configs:
  - short  : 100 + 100 + 200 = 400 sweeps  (replicates earlier benchmark)
  - medium : 500 + 1000 + 2000 = 3500 sweeps
  - long   : 500 + 5000 + 5000 = 10500 sweeps (matches Pratola n=5k chain)

All configs run at n=250k. short and medium also at n=500k. Per config and
n, both perturb=True and perturb=False so the perturb delta is measurable.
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

N_TEST = 5_000
NTREE = 200
SEED = 20260513
OUT = Path("/var/home/tim/projects/pytyche/runs/stage-a-longchain-2026-05-26")

# (config_label, nadapt, nskip, ndpost) — total sweeps = nadapt+nskip+ndpost
CONFIGS = [
    ("short",  100,  100,  200),
    ("medium", 500, 1000, 2000),
    ("long",   500, 5000, 5000),
]
# Per config: which n's to run
N_BY_CONFIG = {
    "short":  [250_000, 500_000],
    "medium": [250_000, 500_000],
    "long":   [250_000, 500_000],
}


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
    return (float(((f_true >= ql) & (f_true <= qh)).mean()),
            float(np.mean(qh - ql)))


def run_one(n, perturb, nadapt, nskip, ndpost, *, rng):
    X_tr, y_tr, _ = friedman_xy(n, rng=rng)
    X_te, _, f_te = friedman_xy(N_TEST, rng=rng)
    t0 = time.time()
    if perturb:
        draws, elapsed, fit = fit_bartz_nonlocal(
            X_tr, y_tr, X_te,
            ntree=NTREE, ndpost=ndpost, nskip=nskip, seed=SEED,
            rotate_prob=0.0, perturb_cv_prob=0.0, perturb=True,
            nadapt=nadapt, adaptevery=100,
        )
        pa = np.asarray(fit._bart._mcmc_state.forest.pertalpha)
        pa_stats = dict(min=float(pa.min()), max=float(pa.max()),
                        mean=float(pa.mean()))
    else:
        draws, elapsed, _ = fit_bartz_nonlocal(
            X_tr, y_tr, X_te,
            ntree=NTREE, ndpost=ndpost, nskip=nskip, seed=SEED,
            rotate_prob=0.0, perturb_cv_prob=0.0, perturb=False,
            nadapt=0,
        )
        pa_stats = None
    wall = time.time() - t0
    cov90, w90 = cov_at(0.9, f_te, draws)
    cov50, _ = cov_at(0.5, f_te, draws)
    rmse = float(np.sqrt(((draws.mean(axis=0) - f_te) ** 2).mean()))
    return dict(
        n=n, perturb=perturb,
        nadapt=nadapt, nskip=nskip, ndpost=ndpost,
        wall_seconds=wall, fit_seconds=elapsed,
        cov50=cov50, cov90=cov90, mean_w90=w90, rmse=rmse,
        pertalpha=pa_stats,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"# Stage A long-chain perturb spot check (Friedman, n_test={N_TEST})",
          flush=True)
    print(f"# ntree={NTREE} adaptevery=100", flush=True)
    print(f"# bartz: $PYTHONPATH = {os.environ.get('PYTHONPATH', '<default>')}",
          flush=True)

    results = []
    sweep_t0 = time.time()
    for label, nadapt, nskip, ndpost in CONFIGS:
        for n in N_BY_CONFIG[label]:
            for perturb in [False, True]:
                tag = f"{label}_n{n}_{'perturb' if perturb else 'noperturb'}"
                print(f"\n=== {tag}  nadapt={nadapt} nskip={nskip} "
                      f"ndpost={ndpost} ===", flush=True)
                outf = OUT / f"{tag}.json"
                if outf.exists():
                    print(f"  [skip] {outf} exists", flush=True)
                    res = json.loads(outf.read_text())
                    results.append(res)
                    continue
                try:
                    rng = np.random.default_rng(SEED + n)
                    res = run_one(n, perturb, nadapt, nskip, ndpost, rng=rng)
                    res["config"] = label
                    res["tag"] = tag
                    results.append(res)
                    outf.write_text(json.dumps(res, indent=2))
                    print(f"  wall={res['wall_seconds']:.0f}s  "
                          f"cov90={res['cov90']:.4f}  cov50={res['cov50']:.4f}  "
                          f"mean_w90={res['mean_w90']:.4f}  "
                          f"rmse={res['rmse']:.4f}",
                          flush=True)
                    if res['pertalpha']:
                        pa = res['pertalpha']
                        print(f"  pertalpha: min={pa['min']:.4f} "
                              f"max={pa['max']:.4f} mean={pa['mean']:.4f}",
                              flush=True)
                    print(f"  cumulative wall: "
                          f"{(time.time()-sweep_t0)/60:.1f} min", flush=True)
                except Exception as e:
                    print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
                    results.append(dict(config=label, n=n, perturb=perturb,
                                        error=str(e)))

    (OUT / "all_results.json").write_text(json.dumps(results, indent=2))

    print("\n=== SUMMARY ===", flush=True)
    print(f"{'config':>7}  {'n':>7}  {'perturb':>7}  {'sweeps':>6}  "
          f"{'wall_s':>8}  {'cov90':>6}  {'cov50':>6}  "
          f"{'mean_w90':>9}  {'rmse':>6}", flush=True)
    for r in results:
        if 'error' in r:
            print(f"{r['config']:>7}  {r['n']:>7}  {str(r['perturb']):>7}  "
                  f"ERROR: {r['error']}", flush=True)
            continue
        total_sweeps = r['nadapt'] + r['nskip'] + r['ndpost']
        print(f"{r['config']:>7}  {r['n']:>7}  {str(r['perturb']):>7}  "
              f"{total_sweeps:>6}  {r['wall_seconds']:>8.0f}  "
              f"{r['cov90']:>6.4f}  {r['cov50']:>6.4f}  "
              f"{r['mean_w90']:>9.4f}  {r['rmse']:>6.4f}",
              flush=True)
    print(f"\nResults saved to {OUT}/  "
          f"(total {(time.time()-sweep_t0)/60:.1f} min)",
          flush=True)


if __name__ == "__main__":
    main()
