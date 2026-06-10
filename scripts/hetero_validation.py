"""Homo-vs-hetero BCF diagnostic at production scale.

Compare homoscedastic (freeze_gamma=True) vs heteroscedastic
(freeze_gamma=False) BCF at 250k×4ch with GFR warm-start. Validates
the freeze_gamma switch — not "blocked tree updates" (the old
blocked_validation.py name was misleading).

Produces a summary table (pass/fail decision gate) and, by default, detailed
CATE diagnostics: decile-level RMSE/rank/coverage, posterior interval width,
shrinkage ratio, and tail-recovery breakdown. Results saved as JSON.

Usage:
  # Default: 250k visitors, 4 chains, full diagnostic comparison
  python scripts/hetero_validation.py

  # Quick smoke test
  python scripts/hetero_validation.py --n 5000 --num-burnin 50 --num-mcmc 50

  # Only heteroscedastic (skip homoscedastic baseline)
  python scripts/hetero_validation.py --skip-baseline

  # Suppress detailed CATE analytics (summary table only)
  python scripts/hetero_validation.py --no-detail

  # Choose template
  python scripts/hetero_validation.py --template monotone_gradient

  # Write results to a specific path
  python scripts/hetero_validation.py --output runs/my_validation.json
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
    from pytyche.generators.core import compute_potential_outcomes, sample_features
    from pytyche.generators.scenarios import TEMPLATES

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


def compute_detailed_metrics(rpv_cate_samples: np.ndarray, true_tau: np.ndarray) -> dict:
    """Compute detailed CATE diagnostics from posterior samples.

    Returns a dict covering: CATE quantile comparison, overall RMSE and rank
    correlation, decile-level RMSE/rank/coverage, posterior interval coverage
    and width, shrinkage ratio, and tail recovery (top/bottom 10%).
    """
    cate_hat = rpv_cate_samples.mean(axis=1)

    pcts = [5, 25, 50, 75, 95]
    true_qs = np.percentile(true_tau, pcts)
    hat_qs = np.percentile(cate_hat, pcts)

    rmse_all = float(np.sqrt(np.mean((cate_hat - true_tau) ** 2)))
    rank_all = float(spearmanr(cate_hat, true_tau).statistic)

    # Decile analysis by |true CATE|
    abs_tau = np.abs(true_tau)
    decile_edges = np.percentile(abs_tau, np.arange(0, 110, 10))
    decile_edges[-1] += 1e-6
    decile_labels = [f"D{i}" for i in range(1, 11)]
    decile_rmse = []
    decile_rank = []
    decile_n = []
    decile_coverage = []

    q05_pi = np.quantile(rpv_cate_samples, 0.05, axis=1)
    q95_pi = np.quantile(rpv_cate_samples, 0.95, axis=1)
    covered = (true_tau >= q05_pi) & (true_tau <= q95_pi)

    for i in range(10):
        mask = (abs_tau >= decile_edges[i]) & (abs_tau < decile_edges[i + 1])
        n_in = int(mask.sum())
        decile_n.append(n_in)
        if n_in < 10:
            decile_rmse.append(float("nan"))
            decile_rank.append(float("nan"))
            decile_coverage.append(float("nan"))
        else:
            decile_rmse.append(float(np.sqrt(np.mean((cate_hat[mask] - true_tau[mask]) ** 2))))
            decile_rank.append(float(spearmanr(cate_hat[mask], true_tau[mask]).statistic))
            decile_coverage.append(float(covered[mask].mean()))

    coverage_90 = float(covered.mean())
    interval_widths = q95_pi - q05_pi
    median_width = float(np.median(interval_widths))

    post_std = float(cate_hat.std())
    true_std = float(true_tau.std())
    shrinkage_ratio = post_std / true_std if true_std > 0 else float("nan")

    # Tail recovery (top/bottom 10%)
    top10_mask = true_tau >= np.percentile(true_tau, 90)
    bot10_mask = true_tau <= np.percentile(true_tau, 10)
    tail_mask = top10_mask | bot10_mask

    tail_rmse = float(np.sqrt(np.mean((cate_hat[tail_mask] - true_tau[tail_mask]) ** 2)))
    tail_rank = float(spearmanr(cate_hat[tail_mask], true_tau[tail_mask]).statistic)
    top_rmse = float(np.sqrt(np.mean((cate_hat[top10_mask] - true_tau[top10_mask]) ** 2)))
    top_rank = float(spearmanr(cate_hat[top10_mask], true_tau[top10_mask]).statistic)
    bot_rmse = float(np.sqrt(np.mean((cate_hat[bot10_mask] - true_tau[bot10_mask]) ** 2)))
    bot_rank = float(spearmanr(cate_hat[bot10_mask], true_tau[bot10_mask]).statistic)

    return {
        "pcts": pcts,
        "true_qs": true_qs.tolist(),
        "hat_qs": hat_qs.tolist(),
        "rmse_all": rmse_all,
        "rank_all": rank_all,
        "decile_labels": decile_labels,
        "decile_rmse": decile_rmse,
        "decile_rank": decile_rank,
        "decile_n": decile_n,
        "decile_coverage": decile_coverage,
        "coverage_90": coverage_90,
        "median_width": median_width,
        "shrinkage_ratio": shrinkage_ratio,
        "post_std": post_std,
        "true_std": true_std,
        "tail_rmse": tail_rmse,
        "tail_rank": tail_rank,
        "top_rmse": top_rmse,
        "top_rank": top_rank,
        "bot_rmse": bot_rmse,
        "bot_rank": bot_rank,
    }


def print_detailed_metrics(label: str, m: dict, wall: float) -> None:
    """Print detailed CATE metrics in tabular format."""
    print(f"\n{'=' * 80}")
    print(f"  {label}  (wall: {wall:.1f}s)")
    print(f"{'=' * 80}")

    print(f"\n  CATE Quantiles (posterior mean vs true):")
    print(f"  {'Pct':>6}  {'True':>10}  {'Estimated':>10}  {'Ratio':>8}")
    print(f"  {'-'*6}  {'-'*10}  {'-'*10}  {'-'*8}")
    for i, p in enumerate(m["pcts"]):
        t, h = m["true_qs"][i], m["hat_qs"][i]
        ratio = h / t if abs(t) > 1e-8 else float("nan")
        print(f"  {p:>5}%  {t:>10.4f}  {h:>10.4f}  {ratio:>8.3f}")

    print(f"\n  Overall: RMSE={m['rmse_all']:.4f}, Rank corr={m['rank_all']:.4f}")

    print(f"\n  Shrinkage Diagnostic:")
    print(f"    True CATE std:      {m['true_std']:.4f}")
    print(f"    Posterior CATE std: {m['post_std']:.4f}")
    print(f"    Shrinkage ratio:    {m['shrinkage_ratio']:.4f}  (<1 = over-regularized)")

    print(f"\n  Posterior Interval (90%):")
    print(f"    Coverage:     {m['coverage_90']:.4f}  (nominal: 0.90)")
    print(f"    Median width: {m['median_width']:.4f}")

    print(f"\n  Group-level by |true CATE| decile:")
    print(f"  {'Decile':>6}  {'N':>7}  {'RMSE':>8}  {'Rank':>8}  {'Cov90':>8}")
    print(f"  {'-'*6}  {'-'*7}  {'-'*8}  {'-'*8}  {'-'*8}")
    for i in range(10):
        print(
            f"  {m['decile_labels'][i]:>6}  {m['decile_n'][i]:>7}  "
            f"{m['decile_rmse'][i]:>8.4f}  {m['decile_rank'][i]:>8.4f}  "
            f"{m['decile_coverage'][i]:>8.4f}",
        )

    print(f"\n  Tail Recovery (top/bottom 10% of true CATE):")
    print(f"    Combined: RMSE={m['tail_rmse']:.4f}, Rank corr={m['tail_rank']:.4f}")
    print(f"    Top 10%:  RMSE={m['top_rmse']:.4f}, Rank corr={m['top_rank']:.4f}")
    print(f"    Bot 10%:  RMSE={m['bot_rmse']:.4f}, Rank corr={m['bot_rank']:.4f}")


def print_detailed_comparison(m_homo: dict, m_hetero: dict) -> None:
    """Print side-by-side detailed comparison of homo vs hetero CATE diagnostics."""
    print(f"\n{'=' * 80}")
    print(f"  DETAILED COMPARISON: Heteroscedastic vs Homoscedastic")
    print(f"{'=' * 80}")

    print(f"\n  {'Metric':<30}  {'Homo':>10}  {'Hetero':>10}  {'Delta':>10}  {'%Chg':>8}")
    print(f"  {'-'*30}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}")

    rows = [
        ("Overall RMSE", m_homo["rmse_all"], m_hetero["rmse_all"], False),
        ("Overall Rank Corr", m_homo["rank_all"], m_hetero["rank_all"], True),
        ("Shrinkage Ratio", m_homo["shrinkage_ratio"], m_hetero["shrinkage_ratio"], True),
        ("90% Coverage", m_homo["coverage_90"], m_hetero["coverage_90"], True),
        ("90% Median Width", m_homo["median_width"], m_hetero["median_width"], False),
        ("Tail RMSE", m_homo["tail_rmse"], m_hetero["tail_rmse"], False),
        ("Tail Rank Corr", m_homo["tail_rank"], m_hetero["tail_rank"], True),
        ("Top 10% RMSE", m_homo["top_rmse"], m_hetero["top_rmse"], False),
        ("Top 10% Rank Corr", m_homo["top_rank"], m_hetero["top_rank"], True),
        ("Bot 10% RMSE", m_homo["bot_rmse"], m_hetero["bot_rmse"], False),
        ("Bot 10% Rank Corr", m_homo["bot_rank"], m_hetero["bot_rank"], True),
    ]

    for name, v_h, v_het, higher_better in rows:
        delta = v_het - v_h
        pct = 100 * delta / abs(v_h) if abs(v_h) > 1e-8 else float("nan")
        if higher_better:
            marker = " +" if delta > 0 else " -" if delta < 0 else ""
        else:
            marker = " +" if delta < 0 else " -" if delta > 0 else ""
        print(f"  {name:<30}  {v_h:>10.4f}  {v_het:>10.4f}  {delta:>+10.4f}  {pct:>+7.1f}%{marker}")

    print(f"\n  Decile RMSE comparison:")
    print(f"  {'Decile':>6}  {'Homo':>8}  {'Hetero':>8}  {'Delta':>8}")
    print(f"  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}")
    for i in range(10):
        d = m_hetero["decile_rmse"][i] - m_homo["decile_rmse"][i]
        print(
            f"  {m_homo['decile_labels'][i]:>6}  "
            f"{m_homo['decile_rmse'][i]:>8.4f}  "
            f"{m_hetero['decile_rmse'][i]:>8.4f}  "
            f"{d:>+8.4f}",
        )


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
    """Run a single BCF fit and return summary metrics."""
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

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
        freeze_gamma=freeze_gamma,
    )

    mode = "homoscedastic" if freeze_gamma else "heteroscedastic"
    console.print(f"\n[bold]{label}[/] ({mode})")
    console.print(f"  Trees: mu={num_trees_mu}, tau={num_trees_tau}")
    console.print(f"  GFR={num_gfr}, burnin={num_burnin}, mcmc={num_mcmc}, chains={num_chains}")

    t0 = time.perf_counter()
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, pi, config)
    wall = time.perf_counter() - t0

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

    timing = result.phase_timing or {}
    gfr_sec = timing.get("gfr_seconds", 0)
    mcmc_sec = timing.get("mcmc_seconds", 0)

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

    console.print(f"  Wall: {wall:.1f}s (GFR {gfr_sec:.1f}s, MCMC {mcmc_sec:.1f}s)")
    console.print(f"  tau_0: {tau0_mean:.4f} +/- {tau0_std:.4f}  (sigma2={sigma2_mean:.4f})")
    console.print(f"  tau_hat [q05,q50,q95]: {th_str}")
    console.print(f"  Accept: mu={mu_ar:.3f}, tau={tau_ar:.3f}")
    console.print(f"  CATE RMSE: {rmse:.4f}, rank corr: {rho:.4f} (finite={cate_finite})")
    if vram:
        console.print(f"  VRAM peak: {vram.get('peak_gb', 0):.2f} GB")

    # Attach raw samples for detailed diagnostics (not serialised to JSON)
    metrics["_rpv_cate_samples"] = result.rpv_cate_samples

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Homo-vs-hetero BCF diagnostic (validates freeze_gamma switch)",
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
                        help="Skip homoscedastic baseline (fit hetero only)")
    parser.add_argument("--no-detail", action="store_true",
                        help="Suppress detailed CATE analytics (summary table only)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to write JSON results (default: auto-named in runs/)")
    args = parser.parse_args()

    console.rule("[bold]Hetero Validation[/]")
    console.print(f"n={args.n:,}, chains={args.num_chains}, seed={args.seed}")
    console.print(f"GFR={args.num_gfr}, burnin={args.num_burnin}, mcmc={args.num_mcmc}")
    console.print(f"Trees: mu={args.num_trees_mu}, tau={args.num_trees_tau}")
    console.print(f"Template: {args.template}")

    devs = jax.devices()
    console.print(f"JAX devices: {[str(d) for d in devs]}")

    console.rule("Data Generation")
    t0 = time.perf_counter()
    X, Z, Y_rev, pi, true_tau = generate_data(
        args.n, seed=args.seed, template=args.template,
    )
    t_data = time.perf_counter() - t0
    console.print(f"  {args.n:,} visitors, {X.shape[1]} features, {t_data:.1f}s")
    console.print(f"  Conv rate: {(Y_rev > 0).mean():.1%}")
    console.print(f"  True CATE: mean={true_tau.mean():.4f}, std={true_tau.std():.4f}")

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

    if not args.skip_baseline:
        console.rule("Homoscedastic Baseline (freeze_gamma=True)")
        r = run_fit(**common, label="Homoscedastic", freeze_gamma=True)
        results.append(r)

    console.rule("Heteroscedastic (freeze_gamma=False)")
    r = run_fit(**common, label="Seq Hetero", freeze_gamma=False)
    results.append(r)

    # Summary table
    console.rule("Summary")
    table = Table(title="Heteroscedastic Validation")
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
        console.rule("Decision Gate")

        for hetero in results[1:]:
            console.print(f"\n[bold]{hetero['label']}[/] vs {base['label']}:")
            stable = hetero["sigma2_finite"] and hetero["tau0_mean"] > 0
            cate_ok = hetero["cate_finite"]

            th_ok = True
            if "tau_hat_q05" in hetero and "tau_hat_q95" in hetero:
                q05, q95 = hetero["tau_hat_q05"], hetero["tau_hat_q95"]
                if q05 > 0:
                    ratio = q95 / q05
                    th_ok = ratio < 1000
                    if not th_ok:
                        console.print(
                            f"  [red]tau_hat divergence: q95/q05 = {ratio:.1f}[/]",
                        )

            passed = stable and cate_ok and th_ok
            if passed:
                console.print(f"  [green bold]PASS[/] — {hetero['label']} stable")
                rmse_delta = hetero["cate_rmse"] - base["cate_rmse"]
                rank_delta = hetero["cate_rank_corr"] - base["cate_rank_corr"]
                console.print(f"  RMSE delta: {rmse_delta:+.4f}")
                console.print(f"  Rank corr delta: {rank_delta:+.4f}")
            else:
                console.print(f"  [red bold]FAIL[/] — {hetero['label']} unstable")

    # Detailed CATE analytics (default: on)
    detail_data: dict[str, dict] = {}
    if not args.no_detail and len(results) >= 1:
        console.rule("Detailed CATE Analytics")
        for r in results:
            samples = r.get("_rpv_cate_samples")
            if samples is None:
                continue
            m = compute_detailed_metrics(samples, true_tau)
            detail_data[r["label"]] = m
            print_detailed_metrics(r["label"], m, r["wall_seconds"])

        if len(detail_data) == 2:
            labels = [r["label"] for r in results]
            print_detailed_comparison(detail_data[labels[0]], detail_data[labels[1]])

    # Strip non-serialisable fields before JSON output
    serialisable_results = [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in results
    ]

    output_path = args.output or f"runs/hetero_validation_{args.n}_{args.seed}.json"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "args": vars(args),
            "data_gen_seconds": round(t_data, 1),
            "results": serialisable_results,
            "detailed": {
                k: {
                    dk: (dv if not isinstance(dv, np.ndarray) else dv.tolist())
                    for dk, dv in v.items()
                }
                for k, v in detail_data.items()
            },
        }, f, indent=2)
    console.print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
