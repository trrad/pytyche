"""Phase B follow-up: where is bartz's narrowing coming from?

σ² UP under rotation (cell B: 0.351 vs A: 0.331). But cov90 DOWN.
Higher σ² should WIDEN intervals — so the narrowing must come from
posterior MEAN being biased away from truth: tight intervals around
the wrong values.

This diagnostic computes per-test-point posterior bias and width for
cells A and B, and verifies whether bartz's rotation pushes the
posterior mean away from f̂_true.

Run from /var/home/tim/projects/pytyche:
    PYTHONPATH=src python /tmp/diag_posterior_bias.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, "/var/home/tim/projects/pytyche/scripts/expl")
sys.path.insert(0, "/var/home/tim/projects/pytyche/src")

from pratola_friedman_replication import fit_bartz_nonlocal, make_data  # noqa: E402


def diagnose(label, X_train, y_train, X_test, f_test, rotate_prob, perturb_cv_prob,
             ntree=200, ndpost=2000, nskip=2000, seed=20260513):
    print(f"\n--- {label}: rotate={rotate_prob}, pcv={perturb_cv_prob}")
    t0 = time.time()
    yhat_test, elapsed, _fit = fit_bartz_nonlocal(
        X_train, y_train, X_test,
        ntree=ntree, ndpost=ndpost, nskip=nskip, seed=seed,
        rotate_prob=rotate_prob, perturb_cv_prob=perturb_cv_prob,
    )
    # yhat_test shape: (ndpost, n_test). Posterior draws of f(x_test).
    post_mean = yhat_test.mean(axis=0)
    post_std = yhat_test.std(axis=0)
    bias = post_mean - f_test
    width_90 = np.quantile(yhat_test, 0.95, axis=0) - np.quantile(yhat_test, 0.05, axis=0)
    coverage_90 = ((f_test >= np.quantile(yhat_test, 0.05, axis=0))
                   & (f_test <= np.quantile(yhat_test, 0.95, axis=0))).mean()

    print(f"  fit: {elapsed:.1f}s")
    print(f"  posterior bias (post_mean − f_test):")
    print(f"    mean         = {bias.mean():+.4f}")
    print(f"    mean |bias|  = {np.abs(bias).mean():.4f}")
    print(f"    rmse         = {np.sqrt((bias**2).mean()):.4f}")
    print(f"    q05/q50/q95  = {np.quantile(bias, [0.05, 0.5, 0.95]).round(4)}")
    print(f"  posterior std (per test point):")
    print(f"    mean / median  = {post_std.mean():.4f} / {np.median(post_std):.4f}")
    print(f"  posterior 90% width:")
    print(f"    mean / median  = {width_90.mean():.4f} / {np.median(width_90):.4f}")
    print(f"  empirical cov90  = {coverage_90:.4f}")

    # Decompose: at how many test points is the true f outside the CI BECAUSE
    # of bias (true f far from mean) vs narrowness (mean fine but CI too tight)?
    outside = ~((f_test >= np.quantile(yhat_test, 0.05, axis=0))
                & (f_test <= np.quantile(yhat_test, 0.95, axis=0)))
    if outside.any():
        bias_outside = np.abs(bias[outside])
        width_outside = width_90[outside]
        bias_to_half_width = bias_outside / (0.5 * width_outside)
        print(f"  outside-CI points: {int(outside.sum())} / {len(f_test)}")
        print(f"    |bias| / half-width median  = {np.median(bias_to_half_width):.3f}")
        print(f"      (>>1 means mean is far from truth — bias dominates;")
        print(f"       <1 means tight interval — narrowness dominates)")

    return {
        "label": label, "bias": bias, "post_mean": post_mean, "post_std": post_std,
        "width_90": width_90, "cov90": coverage_90, "yhat_test": yhat_test,
    }


def main():
    n = 2000
    p = 5
    sigma2_true = 0.1
    seed = 20260513
    X_train, y_train, _f_train, X_test, _y_test, f_test = make_data(n, p, sigma2_true, seed)
    print(f"DGP: Friedman n={n}, p={p}, σ²={sigma2_true}, σ={np.sqrt(sigma2_true):.4f}")
    print(f"f_test range: [{f_test.min():.2f}, {f_test.max():.2f}], var={f_test.var():.3f}")

    a = diagnose("cell A (no rot)",     X_train, y_train, X_test, f_test, 0.0, 0.0)
    b = diagnose("cell B (rot)",        X_train, y_train, X_test, f_test, 0.2, 0.0)

    print("\n===== Bias vs width attribution =====")
    print(f"  cell A: mean|bias|={np.abs(a['bias']).mean():.4f}, mean width={a['width_90'].mean():.4f}, cov90={a['cov90']:.4f}")
    print(f"  cell B: mean|bias|={np.abs(b['bias']).mean():.4f}, mean width={b['width_90'].mean():.4f}, cov90={b['cov90']:.4f}")
    print()
    print(f"  Δ mean|bias|  (B − A) = {np.abs(b['bias']).mean() - np.abs(a['bias']).mean():+.4f}")
    print(f"  Δ mean width  (B − A) = {b['width_90'].mean() - a['width_90'].mean():+.4f}")
    print()
    if np.abs(b['bias']).mean() > np.abs(a['bias']).mean() + 0.005:
        print("  >>> Bias goes UP under rotation. Posterior MEAN drifts from truth.")
        print("      Rotation finds tree structures that fit the data worse on average.")
    elif b['width_90'].mean() < a['width_90'].mean() - 0.005:
        print("  >>> Width goes DOWN under rotation, bias roughly equal.")
        print("      Posterior over-concentrates around a similar mean — leaf sampler bias.")
    else:
        print("  >>> Mixed signal. Look at per-test-point details.")


if __name__ == "__main__":
    main()
