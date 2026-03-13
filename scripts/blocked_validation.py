"""Heteroscedastic severity model validation at production scale.

Compare homoscedastic (freeze_gamma=True) vs heteroscedastic (freeze_gamma=False)
BCF at 250k×4ch with GFR warm-start on clustered_realistic scenario.

Prints wall time, tau_0/sigma2, tau_hat quantiles, acceptance rates,
CATE RMSE, and VRAM usage.

Usage:
  # Default: 250k, 4 chains, heteroscedastic vs homoscedastic
  python scripts/blocked_validation.py

  # Quick smoke test
  python scripts/blocked_validation.py --n 5000 --num-burnin 50 --num-mcmc 50

  # Only heteroscedastic (skip baseline)
  python scripts/blocked_validation.py --skip-baseline

  # Choose template
  python scripts/blocked_validation.py --template monotone_gradient
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.stats import spearmanr

console = Console(width=100)


def generate_data(n_visitors: int, seed: int = 42, template: str = "clustered_realistic"):
    """Generate scenario with known ground truth."""
    from pytyche.v2.generate_core import compute_potential_outcomes, sample_features
    from pytyche.v2.generate_scenarios import TEMPLATES

    template_fn = TEMPLATES[template]
    gen_config, _meta = template_fn(
        metric_id="revenue_per_visitor",
        effect_scale=0.4,
        baseline_rate=0.08,
        hte_scale=0.5,
        severity_sigma=0.6,
        seed=seed,
        n_visitors=n_visitors,
        n_nuisance=10,
        n_correlated=5,
    )

    rng = np.random.default_rng(seed + 1)
    features_df = sample_features(gen_config.feature_sampler, rng, n_visitors)

    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    assert truth.p0_values is not None and truth.p1_values is not None
    assert truth.m0_values is not None and truth.m1_values is not None
    assert truth.sigma0_values is not None and truth.sigma1_values is not None

    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
    true_tau = rpv1 - rpv0

    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(
        sorted(features_encoded.columns), axis=1,
    )
    X = features_encoded.values.astype(float)
    Z = rng.integers(0, 2, size=len(X)).astype(float)

    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)
    pi = np.full(len(X), 0.5)

    return X, Z, Y_rev, pi, true_tau


def get_vram_stats() -> dict:
    """Query JAX device memory stats."""
    try:
        dev = jax.local_devices()[0]
        stats = dev.memory_stats()
        if stats is None:
            return {}
        return {
            "peak_bytes": stats.get("peak_bytes_in_use", 0),
            "peak_gb": stats.get("peak_bytes_in_use", 0) / 1e9,
            "bytes_in_use": stats.get("bytes_in_use", 0),
            "gb_in_use": stats.get("bytes_in_use", 0) / 1e9,
        }
    except Exception:
        return {}


def run_fit(
    X, Z, Y_rev, pi, true_tau,
    *,
    label: str,
    num_trees_mu: int,
    num_trees_tau: int,
    num_gfr: int,
    num_burnin: int,
    num_mcmc: int,
    num_chains: int,
    seed: int,
    freeze_gamma: bool = False,
) -> dict:
    """Run a single BCF fit and collect metrics."""
    from pytyche.v2.gpu_bcf import GPUBCFConfig, fit_joint_hurdle_bcf_gpu

    config = GPUBCFConfig(
        num_burnin=num_burnin,
        num_mcmc=num_mcmc,
        num_trees_mu=num_trees_mu,
        num_trees_tau=num_trees_tau,
        random_seed=seed,
        num_chains=num_chains,
        num_gfr_sweeps=num_gfr,
        gfr_backend="gpu",
        diagnostic_interval=50,
        block_size_mu=1,
        block_size_tau=1,
        freeze_gamma=freeze_gamma,
    )

    mode = "homoscedastic" if freeze_gamma else "heteroscedastic"
    console.print(f"\n[bold]{label}[/] ({mode})")
    console.print(f"  Trees: mu={num_trees_mu}, tau={num_trees_tau}")
    console.print(f"  GFR={num_gfr}, burnin={num_burnin}, mcmc={num_mcmc}, chains={num_chains}")

    t0 = time.perf_counter()
    result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, pi, config)
    wall = time.perf_counter() - t0

    # Extract metrics
    cate_hat = result.rpv_cate_samples.mean(axis=1)
    rmse = float(np.sqrt(np.mean((cate_hat - true_tau) ** 2)))
    rho = float(spearmanr(cate_hat, true_tau).statistic)

    tau0_mean = float(result.tau0_samples.mean())
    tau0_std = float(result.tau0_samples.std())
    sigma2_mean = float(result.sigma2_samples.mean())
    sigma2_std = float(result.sigma2_samples.std())
    sigma2_finite = bool(np.all(np.isfinite(result.sigma2_samples)))
    cate_finite = bool(np.all(np.isfinite(result.rpv_cate_samples)))

    diag = result.diagnostics or {}
    mu_ar = diag.get("mu_accept_rate", float("nan"))
    tau_ar = diag.get("tau_accept_rate", float("nan"))

    # Phase timing
    timing = result.phase_timing or {}
    gfr_sec = timing.get("gfr_seconds", 0)
    mcmc_sec = timing.get("mcmc_seconds", 0)

    # tau_hat quantiles
    th_qs = result.tau_hat_quantiles
    th_str = "N/A"
    th_data = {}
    if th_qs is not None:
        th_str = f"[{th_qs[0]:.3f}, {th_qs[2]:.3f}, {th_qs[4]:.3f}]"
        th_data = {
            "tau_hat_q05": round(float(th_qs[0]), 4),
            "tau_hat_q25": round(float(th_qs[1]), 4),
            "tau_hat_q50": round(float(th_qs[2]), 4),
            "tau_hat_q75": round(float(th_qs[3]), 4),
            "tau_hat_q95": round(float(th_qs[4]), 4),
        }

    vram = get_vram_stats()

    metrics = {
        "label": label,
        "freeze_gamma": freeze_gamma,
        "wall_seconds": round(wall, 1),
        "gfr_seconds": round(gfr_sec, 1),
        "mcmc_seconds": round(mcmc_sec, 1),
        "tau0_mean": round(tau0_mean, 6),
        "tau0_std": round(tau0_std, 6),
        "sigma2_mean": round(sigma2_mean, 6),
        "sigma2_std": round(sigma2_std, 6),
        "sigma2_finite": sigma2_finite,
        "cate_finite": cate_finite,
        "cate_rmse": round(rmse, 4),
        "cate_rank_corr": round(float(rho), 4),
        "mu_accept_rate": round(mu_ar, 4),
        "tau_accept_rate": round(tau_ar, 4),
        "vram_peak_gb": round(vram.get("peak_gb", 0), 2),
        **th_data,
    }

    # Print summary
    console.print(f"  Wall: {wall:.1f}s (GFR {gfr_sec:.1f}s, MCMC {mcmc_sec:.1f}s)")
    console.print(f"  tau_0: {tau0_mean:.4f} +/- {tau0_std:.4f}  (sigma2={sigma2_mean:.4f})")
    console.print(f"  tau_hat [q05,q50,q95]: {th_str}")
    console.print(f"  Accept: mu={mu_ar:.3f}, tau={tau_ar:.3f}")
    console.print(f"  CATE RMSE: {rmse:.4f}, rank corr: {rho:.4f} (finite={cate_finite})")
    if vram:
        console.print(f"  VRAM peak: {vram.get('peak_gb', 0):.2f} GB")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Heteroscedastic severity validation",
    )
    parser.add_argument("--n", type=int, default=250_000, help="Number of visitors")
    parser.add_argument("--num-chains", type=int, default=4)
    parser.add_argument("--num-gfr", type=int, default=5)
    parser.add_argument("--num-burnin", type=int, default=200)
    parser.add_argument("--num-mcmc", type=int, default=200)
    parser.add_argument("--num-trees-mu", type=int, default=200)
    parser.add_argument("--num-trees-tau", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--template", type=str, default="clustered_realistic",
                        help="DGP template name")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Skip homoscedastic baseline")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to write JSON results")
    args = parser.parse_args()

    console.rule("[bold]Heteroscedastic Severity Validation[/]")
    console.print(f"n={args.n:,}, chains={args.num_chains}, seed={args.seed}")
    console.print(f"GFR={args.num_gfr}, burnin={args.num_burnin}, mcmc={args.num_mcmc}")
    console.print(f"Trees: mu={args.num_trees_mu}, tau={args.num_trees_tau}")
    console.print(f"Template: {args.template}")

    # Detect GPU
    devs = jax.devices()
    console.print(f"JAX devices: {[str(d) for d in devs]}")

    # Generate data once
    console.rule("Data Generation")
    t0 = time.perf_counter()
    X, Z, Y_rev, pi, true_tau = generate_data(
        args.n, seed=args.seed, template=args.template,
    )
    t_data = time.perf_counter() - t0
    console.print(f"  {args.n:,} visitors, {X.shape[1]} features, {t_data:.1f}s")
    console.print(f"  Conv rate: {(Y_rev > 0).mean():.1%}")
    console.print(f"  True CATE: mean={true_tau.mean():.4f}, std={true_tau.std():.4f}")

    # Common fit kwargs
    common = dict(
        X=X, Z=Z, Y_rev=Y_rev, pi=pi, true_tau=true_tau,
        num_trees_mu=args.num_trees_mu,
        num_trees_tau=args.num_trees_tau,
        num_gfr=args.num_gfr,
        num_burnin=args.num_burnin,
        num_mcmc=args.num_mcmc,
        num_chains=args.num_chains,
        seed=args.seed,
    )

    results = []

    # 1. Homoscedastic baseline (freeze_gamma=True)
    if not args.skip_baseline:
        console.rule("Homoscedastic Baseline (freeze_gamma=True)")
        r = run_fit(**common, label="Homoscedastic", freeze_gamma=True)
        results.append(r)

    # 2. Heteroscedastic (freeze_gamma=False)
    console.rule("Heteroscedastic (freeze_gamma=False)")
    r = run_fit(**common, label="Heteroscedastic", freeze_gamma=False)
    results.append(r)

    # Summary table
    console.rule("Summary")
    table = Table(title="Heteroscedastic Severity Comparison")
    table.add_column("Config", style="bold")
    table.add_column("Wall (s)", justify="right")
    table.add_column("MCMC (s)", justify="right")
    table.add_column("tau_0", justify="right")
    table.add_column("th[q05,q50,q95]", justify="right")
    table.add_column("mu_AR", justify="right")
    table.add_column("tau_AR", justify="right")
    table.add_column("RMSE", justify="right")
    table.add_column("Rank", justify="right")
    table.add_column("VRAM", justify="right")

    for r in results:
        tau0_str = f"{r['tau0_mean']:.4f}"
        if not r["sigma2_finite"]:
            tau0_str = f"[red]{tau0_str} (INF!)[/]"

        th_str = "N/A"
        if "tau_hat_q50" in r:
            th_str = f"[{r['tau_hat_q05']:.3f},{r['tau_hat_q50']:.3f},{r['tau_hat_q95']:.3f}]"

        table.add_row(
            r["label"],
            str(r["wall_seconds"]),
            str(r["mcmc_seconds"]),
            tau0_str,
            th_str,
            f"{r['mu_accept_rate']:.3f}",
            f"{r['tau_accept_rate']:.3f}",
            f"{r['cate_rmse']:.4f}",
            f"{r['cate_rank_corr']:.4f}",
            f"{r['vram_peak_gb']:.1f}G",
        )

    console.print(table)

    # Decision gate
    if len(results) >= 2:
        base = results[0]
        hetero = results[1]

        console.rule("Decision Gate")
        stable = hetero["sigma2_finite"] and hetero["tau0_mean"] > 0
        cate_ok = hetero["cate_finite"]

        # tau_hat divergence check
        th_ok = True
        if "tau_hat_q05" in hetero and "tau_hat_q95" in hetero:
            q05, q95 = hetero["tau_hat_q05"], hetero["tau_hat_q95"]
            if q05 > 0:
                ratio = q95 / q05
                th_ok = ratio < 1000
                if not th_ok:
                    console.print(
                        f"[red]tau_hat divergence: q95/q05 = {ratio:.1f}[/]",
                    )

        passed = stable and cate_ok and th_ok

        if passed:
            console.print("[green bold]PASS[/] — heteroscedastic model stable")
            rmse_delta = hetero["cate_rmse"] - base["cate_rmse"]
            rank_delta = hetero["cate_rank_corr"] - base["cate_rank_corr"]
            console.print(f"  RMSE delta: {rmse_delta:+.4f}")
            console.print(f"  Rank corr delta: {rank_delta:+.4f}")
            if rmse_delta < 0:
                console.print("  [green]Heteroscedastic RMSE improved[/]")
            elif rmse_delta < 0.001:
                console.print("  [yellow]RMSE roughly equivalent[/]")
            else:
                console.print("  [yellow]Heteroscedastic RMSE slightly worse[/]")
        else:
            console.print("[red bold]FAIL[/] — heteroscedastic model unstable")

    # Save results
    output_path = args.output or f"runs/hetero_validation_{args.n}_{args.seed}.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "args": vars(args),
            "data_gen_seconds": round(t_data, 1),
            "results": results,
        }, f, indent=2)
    console.print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
