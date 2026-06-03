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
    """Fit BART via bartz with default grow/prune-only sampler.

    Thin wrapper over `fit_bartz_nonlocal(rotate_prob=0, perturb_cv_prob=0)`
    that preserves the original byte-identical default trace (no
    `cov_correlation` / non-local kwargs threaded through `init_kw`).
    """
    return fit_bartz_nonlocal(
        X_train, y_train, X_test,
        ntree=ntree, ndpost=ndpost, nskip=nskip, seed=seed,
        rotate_prob=0.0, perturb_cv_prob=0.0,
    )


def fit_bartz_nonlocal(
    X_train, y_train, X_test, *,
    ntree, ndpost, nskip, seed,
    rotate_prob: float = 0.0,
    perturb_cv_prob: float = 0.0,
    perturb: bool = False,
    nadapt: int = 500,
    adaptevery: int = 100,
    sigest=None,
):
    """Fit BART via bartz with optional non-local MH proposals (Pratola 2016).

    `rotate_prob` and `perturb_cv_prob` are per-tree per-iter Bernoulli
    probabilities for substituting a rotation (§4) or perturb-CV (§3.1)
    proposal for grow/prune. Both default to 0 (HEAD behaviour).

    bartz uses (p, n) predictor layout — we transpose from sklearn-style (n, p).

    Returns (posterior_draws_of_f, elapsed_seconds, fit_obj) so the caller can
    extract acceptance counts and other diagnostics from the persistent
    state."""
    from bartz.BART import gbart

    nonlocal_enabled = (rotate_prob > 0) or (perturb_cv_prob > 0)
    init_kw: dict[str, object] = {}
    if nonlocal_enabled:
        # Pratola's protocol uses the sample correlation of the realized X
        # (not the population correlation, which would be identity for
        # Friedman by construction). For independent Uniform covariates,
        # the sample correlation is close to identity (~0.01 off-diagonals
        # at n=5000); perturb-CV approximately degenerates to plain
        # perturb (Pratola §3 degenerate case). For real-data BCF
        # use-cases off-diagonals will be non-trivial and perturb-CV will
        # actively swap among correlated dimensions.
        # NB: must be float32 for bartz's downstream JAX ops.
        cov_corr = np.corrcoef(X_train, rowvar=False).astype(np.float32)
        init_kw.update(
            rotate_prob=float(rotate_prob),
            perturb_cv_prob=float(perturb_cv_prob),
            cov_correlation=cov_corr,
        )

    # `bart_kwargs` passes through gbart -> Bart. `init_kw` is merged into
    # `mcmcstep.init`; `n_adapt`/`adapt_every` drive bartz's adapt phase.
    bart_kwargs: dict[str, object] = {}

    if perturb:
        # Pratola §3 plain cutpoint perturbation: a separate per-sweep step
        # over all internal nodes (bartz `step_perturb`). Not a move-type;
        # runs every sweep when enabled.
        init_kw['perturb_enabled'] = True
        # Adapt phase: tune per-tree `pertalpha` toward a 0.44 accept rate
        # (OpenBT `brt::adapt`) before burn-in. OpenBT-matched defaults.
        bart_kwargs['n_adapt'] = nadapt
        bart_kwargs['adapt_every'] = adaptevery

    if init_kw:
        bart_kwargs['init_kw'] = init_kw

    gbart_kw = dict(
        x_train=X_train.T,   # bartz expects (p, n)
        y_train=y_train,
        x_test=X_test.T,
        type="wbart",
        ntree=ntree,
        ndpost=ndpost,
        nskip=nskip,
        seed=seed,
        # gbart itself sets `min_points_per_leaf=5` in init_kw if not
        # provided; everything else falls through.
        bart_kwargs=bart_kwargs,
    )
    if sigest is not None:
        # OpenBT's R-wrapper default is `overallsd=sd(y)`; bartz's default
        # is `sigest='ols-or-variance'`. For Friedman with σ²=0.1 the OLS
        # residual gives sigest ≈ 0.32 (just the noise std) while sd(y) ≈ 5
        # (signal-dominated). That ~15× gap propagates into a much tighter
        # σ prior in bartz, sharper lml ratios, and ~3× lower acceptance.
        # This flag lets us match OpenBT's behaviour for direct comparison.
        gbart_kw["sigest"] = float(sigest)

    t0 = time.perf_counter()
    fit = gbart(**gbart_kw)
    elapsed = time.perf_counter() - t0
    # fit.yhat_test: (ndpost, n_test) — posterior draws of f(x_test) (no noise)
    return np.asarray(fit.yhat_test), elapsed, fit


def extract_accept_rates(fit, ntree: int) -> dict:
    """Pull per-iteration acceptance counts from the bartz fit's burnin +
    main trace and reduce to per-kind accept rates.

    bartz tracks grow/prune/rotate/perturb_cv acc counts in the
    persistent forest state at the end of each step. Each step
    proposes ntree moves (one per tree); the per-kind acc count is
    the number of accepts of that kind in that step. The implied
    accept rate against the per-kind proposal count gives the
    actual MH acceptance probability for that kind.

    Returns mean acc counts plus implied per-kind acceptance rates,
    using the dispatch probabilities to back out per-kind proposal
    counts (assumes a single chain; for multi-chain take mean across
    chains first)."""
    main = fit._main_trace  # noqa: SLF001
    burnin = fit._burnin_trace  # noqa: SLF001
    out: dict = {}
    for label, trace in (("main", main), ("burnin", burnin)):
        if not hasattr(trace, 'grow_acc_count'):
            continue
        gac = np.asarray(trace.grow_acc_count, dtype=np.float64)
        pac = np.asarray(trace.prune_acc_count, dtype=np.float64)
        rac = np.asarray(getattr(trace, 'rotate_acc_count', np.zeros_like(gac)), dtype=np.float64)
        pcac = np.asarray(getattr(trace, 'perturb_cv_acc_count', np.zeros_like(gac)), dtype=np.float64)
        per_step_total_acc = gac + pac + rac + pcac
        out[f"{label}_mean_grow_acc_per_step"] = float(gac.mean())
        out[f"{label}_mean_prune_acc_per_step"] = float(pac.mean())
        out[f"{label}_mean_rotate_acc_per_step"] = float(rac.mean())
        out[f"{label}_mean_perturb_cv_acc_per_step"] = float(pcac.mean())
        out[f"{label}_mean_total_acc_per_step"] = float(per_step_total_acc.mean())
        out[f"{label}_implied_per_tree_accept_rate_total"] = float(
            per_step_total_acc.mean() / ntree
        )
        # Per-kind accept rate against the expected per-kind proposal count.
        # Note: bartz doesn't track per-kind proposal counts, only grow_prop_count.
        # For grow/prune the implied accept rate uses ntree as denominator (rough);
        # for rotate/perturb_cv we'd need to know rotate_prob/perturb_cv_prob from
        # outside this function — kept as raw counts here.
    return out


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
    parser.add_argument(
        "--bartz-rotate-prob", type=float, default=0.0,
        help="Pratola 2016 §4 rotation per-tree per-iter probability "
             "(0 disables; 0.2 matches Pratola's '+ rotation' cell).",
    )
    parser.add_argument(
        "--bartz-perturb-cv-prob", type=float, default=0.0,
        help="Pratola 2016 §3.1 perturb-CV per-tree per-iter probability "
             "(0 disables; 0.2 matches Pratola's '+ perturb + rotation' cell). "
             "Sample correlation of X_train is computed automatically.",
    )
    parser.add_argument(
        "--bartz-sigest", type=float, default=None,
        help="Override bartz's sigest (residual std estimate). Bartz default is "
             "'ols-or-variance' which for high-SNR Friedman gives ~0.32 (the noise "
             "std). Pass 'sdy' to use sd(y_train) instead (mimics OpenBT's R-wrapper "
             "default of overallsd=sd(y)). Pass a float for explicit value.",
    )
    parser.add_argument(
        "--label", type=str, default=None,
        help="Optional label appended to the result key (e.g. 'cell_a'). "
             "Useful when running multiple cells with different --out paths.",
    )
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

    # bartz (grow/prune ± non-local proposals)
    if not args.skip_bartz:
        rot_p = args.bartz_rotate_prob
        pcv_p = args.bartz_perturb_cv_prob
        nonlocal_on = (rot_p > 0) or (pcv_p > 0)
        kernel_desc = (
            f"rotate={rot_p:.2f}, perturb_cv={pcv_p:.2f}"
            if nonlocal_on else "grow/prune only"
        )
        print(f"Fitting bartz ({kernel_desc})...")
        sigest_arg = args.bartz_sigest
        bartz_samples, bartz_time, fit = fit_bartz_nonlocal(
            X_train, y_train, X_test,
            ntree=args.ntree, ndpost=args.ndpost, nskip=args.nskip,
            seed=args.seed,
            rotate_prob=rot_p,
            perturb_cv_prob=pcv_p,
            sigest=sigest_arg,
        )
        cov90, mean_width, med_width = coverage_and_width(f_test, bartz_samples, 0.9)
        accept = extract_accept_rates(fit, args.ntree)
        # Mean per-step accept counts of each kind, normalized by ntree
        # for a per-tree acceptance rate.
        g_pt = accept.get('main_mean_grow_acc_per_step', 0.0) / args.ntree
        p_pt = accept.get('main_mean_prune_acc_per_step', 0.0) / args.ntree
        r_pt = accept.get('main_mean_rotate_acc_per_step', 0.0) / args.ntree
        pcv_pt = accept.get('main_mean_perturb_cv_acc_per_step', 0.0) / args.ntree
        # Estimate per-kind acceptance probability using dispatch probs.
        # rotate_prob * ntree is the expected number of rotation proposals
        # per step; rotate_acc/expected_rotate_props = the MH acceptance
        # probability for rotations.
        n_expected_rot = rot_p * args.ntree if rot_p > 0 else 1.0
        n_expected_pcv = pcv_p * args.ntree if pcv_p > 0 else 1.0
        n_expected_gp = (1.0 - rot_p - pcv_p) * args.ntree
        r_acc_prob = (
            accept.get('main_mean_rotate_acc_per_step', 0.0) / n_expected_rot
            if rot_p > 0 else None
        )
        pcv_acc_prob = (
            accept.get('main_mean_perturb_cv_acc_per_step', 0.0) / n_expected_pcv
            if pcv_p > 0 else None
        )
        gp_acc_prob = (
            (accept.get('main_mean_grow_acc_per_step', 0.0)
             + accept.get('main_mean_prune_acc_per_step', 0.0)) / n_expected_gp
            if n_expected_gp > 0 else None
        )
        accept_msg = (
            f"   acc rates: g+p={gp_acc_prob:.3f}"
            if gp_acc_prob is not None else ""
        )
        if r_acc_prob is not None:
            accept_msg += f", rot={r_acc_prob:.3f}"
        if pcv_acc_prob is not None:
            accept_msg += f", pcv={pcv_acc_prob:.3f}"
        print(
            f"  bartz fit:    {bartz_time:.1f}s   cov90={cov90:.3f}   "
            f"mean_width={mean_width:.3f}   med_width={med_width:.3f}{accept_msg}"
        )
        key = "bartz_grow_prune"
        if nonlocal_on:
            key = (
                f"bartz_rotate{rot_p:.2f}_perturb_cv{pcv_p:.2f}".replace('.', '_')
            )
        if args.label:
            key = f"{key}__{args.label}"
        results[key] = {
            "time_sec": bartz_time, "cov90": cov90,
            "mean_width": mean_width, "med_width": med_width,
            "n_samples": int(bartz_samples.shape[0]),
            "rotate_prob": rot_p,
            "perturb_cv_prob": pcv_p,
            "accept": accept,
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
