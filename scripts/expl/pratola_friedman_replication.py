"""Pratola 2016 Friedman replication: PGBART vs grow/prune coverage.

Pratola's empirical claim (Bayesian Analysis 11(3), Table results, σ²=0.1):

| sampler            | accept rate | 90% CI coverage |
|--------------------|-------------|-----------------|
| grow/prune only    | ~4%         | 53%             |
| + rotation         | ~25%        | 96%             |
| + perturb + rotation | ~65%      | 92%             |

We don't have rotation/perturb in pymc-bart, but pymc-bart's default sampler is
Particle Gibbs BART (Lakshminarayanan/Roy/Teh 2015), a different "non-local
kernel" alternative to grow/prune. If PGBART produces meaningfully wider
posteriors than grow/prune on Pratola's exact DGP, the kernel-narrowness
mechanism transfers to a non-Pratola intervention — empirical support for
trying kernel interventions in BCF.

DGP: Friedman (2001) function with d=5 informative covariates + d_total=10:
    f(x) = 10 sin(pi * x1 * x2) + 20 * (x3 - 0.5)^2 + 10 * x4 + 5 * x5
    y = f(x) + N(0, sigma^2)
    x_i ~ Uniform(0, 1)^10  (only first 5 are informative)
    n = 5000
    sigma^2 = 0.1

We split into train / test (n_train = n_test = 5000) per Pratola's setup and
compute the empirical 90% CI coverage on the held-out test set.

Usage:
    PYTHONPATH=src python3 scripts/expl/pratola_friedman_replication.py
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def friedman(X: np.ndarray) -> np.ndarray:
    """Friedman (2001) function f(x) with 5 informative covariates."""
    return (
        10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
    )


def make_data(n: int, p: int, sigma2: float, seed: int):
    """Generate Friedman train/test pair."""
    rng = np.random.default_rng(seed)
    X_train = rng.uniform(0.0, 1.0, size=(n, p))
    f_train = friedman(X_train)
    y_train = f_train + rng.normal(0.0, np.sqrt(sigma2), size=n)
    X_test = rng.uniform(0.0, 1.0, size=(n, p))
    f_test = friedman(X_test)
    y_test = f_test + rng.normal(0.0, np.sqrt(sigma2), size=n)
    return X_train, y_train, f_train, X_test, y_test, f_test


def coverage_and_width(f_test: np.ndarray, posterior_draws: np.ndarray, level: float = 0.9):
    """Compute empirical coverage of f(x) at given level, plus mean CI width.

    posterior_draws: (n_samples, n_test) — posterior samples of f(x_test).
    f_test: (n_test,) — true f(x) at the same x_test (NO noise — comparing to
        latent mean, per Pratola's setup).
    """
    lo = (1.0 - level) / 2.0
    hi = 1.0 - lo
    q_lo = np.quantile(posterior_draws, lo, axis=0)
    q_hi = np.quantile(posterior_draws, hi, axis=0)
    in_ci = (f_test >= q_lo) & (f_test <= q_hi)
    width = q_hi - q_lo
    return float(in_ci.mean()), float(width.mean()), float(np.median(width))


def fit_bartz_grow_prune(X_train, y_train, X_test, ntree, ndpost, nskip, seed):
    """Fit BART via bartz (grow/prune kernel). Returns posterior samples of f(x_test).

    bartz uses (p, n) predictor layout — we transpose from sklearn-style (n, p).
    """
    from bartz.BART import gbart

    t0 = time.perf_counter()
    fit = gbart(
        x_train=X_train.T,   # bartz expects (p, n)
        y_train=y_train,
        x_test=X_test.T,
        type="wbart",
        ntree=ntree,
        ndpost=ndpost,
        nskip=nskip,
        seed=seed,
    )
    elapsed = time.perf_counter() - t0
    # fit.yhat_test: (ndpost, n_test) — posterior draws of f(x_test) (no noise)
    return np.asarray(fit.yhat_test), elapsed


def fit_pymc_bart(X_train, y_train, X_test, ntree, ndpost, nskip, seed,
                  batch=(0.1, 0.1)):
    """Fit BART via pymc-bart (PGBART kernel). Returns posterior samples of f(x_test).

    pymc-bart returns posterior samples of mu(x) at given X. We use mu on the
    test set directly (so we have to pass X_test as well; pymc-bart stores
    train predictions, and we use posterior_predictive for test).

    `batch` controls what fraction of trees PGBART updates per MCMC step
    (tune_fraction, sample_fraction). Default (0.1, 0.1) updates 10% per step;
    set (1.0, 1.0) for full-PG-Gibbs invariance (closer to Lakshminarayanan's
    reference algorithm).
    """
    import pymc as pm
    import pymc_bart as pmb

    # Standardize y for pymc-bart (helps the prior)
    t0 = time.perf_counter()
    with pm.Model() as model:
        # Standard pmb.BART takes X and Y; uses PGBART sampler by default
        X_data = pm.Data("X", X_train)
        mu = pmb.BART("mu", X=X_data, Y=y_train, m=ntree)
        sigma = pm.HalfNormal("sigma", sigma=1.0)
        pm.Normal("y", mu=mu, sigma=sigma, observed=y_train)
        step = pmb.PGBART([mu], batch=batch)
        idata = pm.sample(
            step=[step],
            draws=ndpost,
            tune=nskip,
            chains=1,
            random_seed=seed,
            progressbar=False,
            compute_convergence_checks=False,
        )

    # Get posterior mu at test points
    with model:
        pm.set_data({"X": X_test})
        # posterior_predictive on mu directly
        post_pred = pm.sample_posterior_predictive(
            idata, var_names=["mu"], progressbar=False, random_seed=seed,
        )
    elapsed = time.perf_counter() - t0
    # post_pred.posterior_predictive["mu"]: (chain, draw, n_test) — pick chain 0
    samples = post_pred.posterior_predictive["mu"].values
    # Shape: (1, ndpost, n_test) -> reshape to (ndpost, n_test)
    samples = samples.reshape(-1, X_test.shape[0])
    return samples, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000, help="train + test sample size (each)")
    parser.add_argument("--p", type=int, default=10, help="covariate count (5 informative + 5 noise)")
    parser.add_argument("--sigma2", type=float, default=0.1, help="noise variance (Pratola's small-σ² regime)")
    parser.add_argument("--ntree", type=int, default=200, help="number of trees")
    parser.add_argument("--nskip", type=int, default=5000, help="burn-in (Pratola's 5000)")
    parser.add_argument("--ndpost", type=int, default=5000, help="kept samples (Pratola's 5000)")
    parser.add_argument("--seed", type=int, default=20260512)
    parser.add_argument("--skip-pymc", action="store_true", help="skip pymc-bart fit (just run bartz)")
    parser.add_argument("--skip-bartz", action="store_true", help="skip bartz fit (just run pymc-bart)")
    parser.add_argument("--pymc-batch", type=float, default=0.1,
                        help="pymc-bart PGBART batch fraction (trees updated per step). "
                             "Default 0.1 matches pymc-bart's default; 1.0 = full PG-Gibbs.")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    print(f"Pratola 2016 Friedman replication")
    print(f"  n_train = n_test = {args.n}, p={args.p}, sigma2={args.sigma2}")
    print(f"  ntree={args.ntree}, burnin={args.nskip}, draws={args.ndpost}")
    print(f"  seed={args.seed}")
    print()

    X_train, y_train, f_train, X_test, y_test, f_test = make_data(
        args.n, args.p, args.sigma2, args.seed,
    )
    print(f"  data range: y in [{y_train.min():.2f}, {y_train.max():.2f}]")
    print(f"  signal-to-noise: var(f) / sigma2 = {f_train.var() / args.sigma2:.2f}")
    print()

    results = {}

    # bartz grow/prune
    if not args.skip_bartz:
        print("Fitting bartz (grow/prune)...")
        bartz_samples, bartz_time = fit_bartz_grow_prune(
            X_train, y_train, X_test,
            ntree=args.ntree, ndpost=args.ndpost, nskip=args.nskip,
            seed=args.seed,
        )
        cov90, mean_width, med_width = coverage_and_width(f_test, bartz_samples, 0.9)
        print(f"  bartz fit:    {bartz_time:.1f}s   cov90={cov90:.3f}   mean_width={mean_width:.3f}   med_width={med_width:.3f}")
        results["bartz_grow_prune"] = {
            "time_sec": bartz_time, "cov90": cov90,
            "mean_width": mean_width, "med_width": med_width,
            "n_samples": int(bartz_samples.shape[0]),
        }

    # pymc-bart PGBART
    if not args.skip_pymc:
        batch = (args.pymc_batch, args.pymc_batch)
        print(f"Fitting pymc-bart (PGBART, batch={batch})...")
        try:
            pmb_samples, pmb_time = fit_pymc_bart(
                X_train, y_train, X_test,
                ntree=args.ntree, ndpost=args.ndpost, nskip=args.nskip,
                seed=args.seed, batch=batch,
            )
            cov90, mean_width, med_width = coverage_and_width(f_test, pmb_samples, 0.9)
            print(f"  pymc-bart fit: {pmb_time:.1f}s   cov90={cov90:.3f}   mean_width={mean_width:.3f}   med_width={med_width:.3f}")
            results[f"pymc_bart_pgbart_batch{args.pymc_batch}"] = {
                "time_sec": pmb_time, "cov90": cov90,
                "mean_width": mean_width, "med_width": med_width,
                "n_samples": int(pmb_samples.shape[0]),
                "batch": batch,
            }
        except Exception as e:
            print(f"  pymc-bart fit FAILED: {type(e).__name__}: {e}")
            results[f"pymc_bart_pgbart_batch{args.pymc_batch}"] = {"error": f"{type(e).__name__}: {e}"}

    # Summary
    print()
    print("=" * 60)
    print("Summary (Pratola claimed 53% grow/prune, 96% rotation):")
    print("=" * 60)
    for name, r in results.items():
        if "error" in r:
            print(f"  {name:25s}  ERROR: {r['error']}")
        else:
            print(f"  {name:25s}  cov90={r['cov90']:.3f}  width={r['mean_width']:.3f}  ({r['time_sec']:.0f}s)")

    if args.out:
        import json
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({
            "config": vars(args),
            "results": results,
        }, indent=2))
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
