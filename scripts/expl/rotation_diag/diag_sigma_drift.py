"""Phase B probe: does bartz's σ² stationary distribution differ between
cells A (no rotation) and B (rotation)?

If rotation pushes σ² toward smaller values, then per-leaf posterior
variances V_k = 1/(n_k/σ² + 1/σ_μ²) shrink correspondingly, producing
tighter f̂(x) intervals → lower cov90.

This is the most direct probe of *where* the cov90 narrowing comes
from in bartz. Decisive either way:
  - σ² lower under cell B → over-fitting via rotation → look at why
    the chain finds more confident structures (proposal-ratio,
    structural prior, etc.)
  - σ² same under both → narrowing comes from something else
    (leaf-sampling structure, ensemble-aggregation bias)

Run from /var/home/tim/projects/pytyche:
    PYTHONPATH=src python /tmp/diag_sigma_drift.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

# Make scripts/expl/pratola_friedman_replication.py importable.
sys.path.insert(0, "/var/home/tim/projects/pytyche/scripts/expl")
sys.path.insert(0, "/var/home/tim/projects/pytyche/src")

from pratola_friedman_replication import fit_bartz_nonlocal, make_data  # noqa: E402


def run_one(label, X_train, y_train, X_test, rotate_prob, perturb_cv_prob,
            ntree=200, ndpost=2000, nskip=2000, seed=20260513):
    print(f"--- {label}: rotate={rotate_prob}, pcv={perturb_cv_prob}")
    t0 = time.time()
    yhat_test, elapsed, fit = fit_bartz_nonlocal(
        X_train, y_train, X_test,
        ntree=ntree, ndpost=ndpost, nskip=nskip, seed=seed,
        rotate_prob=rotate_prob, perturb_cv_prob=perturb_cv_prob,
    )
    print(f"  fit: {elapsed:.1f}s")

    main = fit._main_trace  # noqa: SLF001
    burnin = fit._burnin_trace  # noqa: SLF001

    # error_cov_inv shape: (..., nsamples). Squeeze to 1-D.
    eci_burn = np.asarray(burnin.error_cov_inv).squeeze()
    eci_main = np.asarray(main.error_cov_inv).squeeze()
    sigma_burn = np.sqrt(1.0 / eci_burn)
    sigma_main = np.sqrt(1.0 / eci_main)
    print(f"  σ burnin: first 5 = {sigma_burn[:5].round(4)}")
    print(f"  σ burnin: last 5  = {sigma_burn[-5:].round(4)}")
    print(f"  σ main:   mean={sigma_main.mean():.4f}  median={np.median(sigma_main):.4f}  std={sigma_main.std():.4f}")
    print(f"  σ main:   q10={np.quantile(sigma_main, 0.1):.4f}  q90={np.quantile(sigma_main, 0.9):.4f}")
    return sigma_main


def main():
    n = 2000
    p = 5
    sigma2_true = 0.1
    sigma_true = float(np.sqrt(sigma2_true))
    seed = 20260513
    print(f"DGP: Friedman n={n}, p={p}, σ_true={sigma_true:.4f}")
    X_train, y_train, _f_train, X_test, _y_test, _f_test = make_data(n, p, sigma2_true, seed)

    sigma_a = run_one("cell A (no rotation)",  X_train, y_train, X_test, 0.0, 0.0)
    sigma_b = run_one("cell B (rotation)",     X_train, y_train, X_test, 0.2, 0.0)
    sigma_c = run_one("cell C (rot + pcv)",    X_train, y_train, X_test, 0.2, 0.2)

    print()
    print("===== σ stationary comparison =====")
    print(f"  σ_true       = {sigma_true:.4f}")
    print(f"  cell A mean  = {sigma_a.mean():.4f} (Δ vs true = {sigma_a.mean() - sigma_true:+.4f})")
    print(f"  cell B mean  = {sigma_b.mean():.4f} (Δ vs A    = {sigma_b.mean() - sigma_a.mean():+.4f})")
    print(f"  cell C mean  = {sigma_c.mean():.4f} (Δ vs A    = {sigma_c.mean() - sigma_a.mean():+.4f})")
    print()
    if sigma_b.mean() < sigma_a.mean() - 0.01:
        print("  ⚠️  cell B σ runs LOWER than cell A — over-fitting via rotation")
    elif sigma_b.mean() > sigma_a.mean() + 0.01:
        print("  cell B σ runs HIGHER than cell A — under-confident (would WIDEN intervals, not narrow them)")
    else:
        print("  cell B σ ≈ cell A σ — narrowing isn't via σ²; look elsewhere")


if __name__ == "__main__":
    main()
