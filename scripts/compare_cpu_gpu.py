"""Controlled CPU vs GPU hurdle BCF comparison.

Runs both estimators on identical generated data with matched parameters
to isolate quality differences. Key controls:
- Same seed, n, template, effect_scale, baseline_rate
- Same num_trees, alpha/beta, num_gfr, num_burnin, num_mcmc
- Explicit max_depth matching (CPU default=10, GPU default=6)

Usage:
  python scripts/compare_cpu_gpu.py                       # defaults: n=20k, max_depth=6
  python scripts/compare_cpu_gpu.py --max-depth 10        # test depth=10
  python scripts/compare_cpu_gpu.py --n 50000 --num-mcmc 300
  python scripts/compare_cpu_gpu.py --sweep-depth          # run both depth=6 and depth=10
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.text import Text
from scipy.stats import spearmanr

from pytyche.bcf.diagnostics import (
    BCFDiagnosticData,
    compute_channel_attribution,
    compute_coverage,
    compute_scorecard,
    extract_diagnostics_gpu,
    extract_diagnostics_joint,
)


console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Data generation (shared between estimators)
# ---------------------------------------------------------------------------


def generate_data(
    n_visitors: int,
    template_name: str,
    effect_scale: float,
    baseline_rate: float,
    hte_scale: float,
    n_nuisance: int,
    seed: int,
) -> dict:
    """Generate features, truth, treatment assignment, and outcomes."""
    from pytyche.v2.generate_core import compute_potential_outcomes, sample_features
    from pytyche.v2.generate_scenarios import TEMPLATES
    import pandas as pd

    template_fn = TEMPLATES[template_name]
    gen_config, _meta = template_fn(
        metric_id="revenue_per_visitor",
        effect_scale=effect_scale,
        baseline_rate=baseline_rate,
        hte_scale=hte_scale,
        seed=seed,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        n_correlated=0,
    )

    rng = np.random.default_rng(seed + 1)
    features_df = sample_features(gen_config.feature_sampler, rng, n_visitors)

    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
    true_tau = rpv1 - rpv0

    cluster_id = (
        features_df["cluster_id"].values.copy()
        if "cluster_id" in features_df.columns
        else None
    )

    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(
        sorted(features_encoded.columns), axis=1,
    )
    X = features_encoded.values.astype(float)

    # Treatment assignment + outcomes (deterministic given seed)
    Z = rng.integers(0, 2, size=len(X)).astype(float)
    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)
    pi = np.full(len(X), 0.5)

    return {
        "X": X,
        "Z": Z,
        "Y_rev": Y_rev,
        "pi": pi,
        "true_tau": true_tau,
        "truth": truth,
        "cluster_id": cluster_id,
        "n_features": X.shape[1],
        "conv_rate": float(converted.mean()),
        "mean_rev": float(Y_rev.mean()),
    }


# ---------------------------------------------------------------------------
# Fit routines
# ---------------------------------------------------------------------------


def fit_cpu(
    data: dict,
    num_trees_mu: int,
    num_trees_tau: int,
    alpha_mu: float,
    beta_mu: float,
    alpha_tau: float,
    beta_tau: float,
    num_gfr: int,
    num_burnin: int,
    num_mcmc: int,
    max_depth: int,
    seed: int,
    num_chains: int = 1,
) -> BCFDiagnosticData:
    """Fit CPU (StochTree) hurdle BCF.

    When num_chains == 1, uses the single-call model.sample() path.
    When num_chains > 1, uses two-phase API: sequential GFR (each uses all
    CPU cores via C++ OpenMP) then parallel MCMC (releases GIL).
    """
    from stochtree.hurdle_bcf import HurdleBCFModel

    console.print(f"  [CPU] Fitting: max_depth={max_depth}, "
                  f"trees={num_trees_mu}+{num_trees_tau}, "
                  f"gfr={num_gfr}, burnin={num_burnin}, mcmc={num_mcmc}, "
                  f"chains={num_chains}")

    t0 = time.perf_counter()

    if num_chains == 1:
        # Single-chain: use existing model.sample() path
        model = HurdleBCFModel()
        model.sample(
            X_train=data["X"],
            Z_train=data["Z"],
            y_train=data["Y_rev"],
            pi_train=data["pi"],
            num_trees_mu=num_trees_mu,
            num_trees_tau=num_trees_tau,
            alpha_mu=alpha_mu,
            beta_mu=beta_mu,
            alpha_tau=alpha_tau,
            beta_tau=beta_tau,
            max_depth=max_depth,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            random_seed=seed,
        )
        elapsed = time.perf_counter() - t0
        console.print(f"  [CPU] Done in {elapsed:.1f}s")

        truth = data["truth"]
        diag = extract_diagnostics_joint(
            model, data["Z"], data["Y_rev"],
            num_gfr=num_gfr,
            num_burnin=0,
            true_rpv_cate=data["true_tau"],
            true_p0=truth.p0_values,
            true_p1=truth.p1_values,
            true_m0=truth.m0_values,
            true_m1=truth.m1_values,
            cluster_id=data["cluster_id"],
        )
        diag._timing = {"fit_seconds": round(elapsed, 2)}
        return diag

    # Multi-chain: two-phase API
    from concurrent.futures import ThreadPoolExecutor

    shared_gfr_params = dict(
        X_train=data["X"],
        Z_train=data["Z"],
        y_train=data["Y_rev"],
        pi_train=data["pi"],
        num_trees_mu=num_trees_mu,
        num_trees_tau=num_trees_tau,
        alpha_mu=alpha_mu,
        beta_mu=beta_mu,
        alpha_tau=alpha_tau,
        beta_tau=beta_tau,
        max_depth=max_depth,
        num_gfr=num_gfr,
        expected_mcmc=num_mcmc,
    )

    # Phase 1: Sequential GFR (each uses all CPU cores via C++ OpenMP)
    console.print(f"  [CPU] Phase 1: GFR ({num_chains} chains, sequential)")
    models = []
    for chain_idx in range(num_chains):
        chain_seed = seed + 1000 * (chain_idx + 1)
        gfr_t0 = time.perf_counter()
        model = HurdleBCFModel()
        model.sample_gfr(**shared_gfr_params, random_seed=chain_seed)
        models.append(model)
        console.print(f"    Chain {chain_idx + 1}/{num_chains} GFR: "
                      f"{time.perf_counter() - gfr_t0:.1f}s")

    # Phase 2: Parallel MCMC (C++ releases GIL)
    console.print(f"  [CPU] Phase 2: MCMC ({num_chains} chains, parallel)")
    mcmc_t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_chains) as pool:
        futures = [
            pool.submit(m.run_mcmc, num_mcmc, num_burnin=num_burnin)
            for m in models
        ]
        for f in futures:
            f.result()
    console.print(f"    MCMC phase: {time.perf_counter() - mcmc_t0:.1f}s")

    elapsed = time.perf_counter() - t0
    console.print(f"  [CPU] Done in {elapsed:.1f}s")

    # Build combined BCFDiagnosticData from all chains
    from scipy.stats import norm as sp_norm

    chain_results = []
    for model in models:
        idx = np.arange(num_gfr, model.num_samples)
        chain_results.append({
            "mu_binary": model.mu_binary_samples[:, idx],
            "mu_cont": model.mu_cont_samples[:, idx],
            "tau_binary": model.tau_binary_samples[:, idx],
            "tau_cont": model.tau_cont_samples[:, idx],
            "sigma2": model.sigma2_samples[idx],
        })

    mu_b = np.concatenate([c["mu_binary"] for c in chain_results], axis=1)
    mu_c = np.concatenate([c["mu_cont"] for c in chain_results], axis=1)
    tau_b = np.concatenate([c["tau_binary"] for c in chain_results], axis=1)
    tau_c = np.concatenate([c["tau_cont"] for c in chain_results], axis=1)
    s2 = np.concatenate([c["sigma2"] for c in chain_results])

    b0, b1 = -0.5, 0.5
    p0 = sp_norm.cdf(mu_b + b0 * tau_b)
    p1 = sp_norm.cdf(mu_b + b1 * tau_b)
    sev0 = np.exp(mu_c + b0 * tau_c + s2[np.newaxis, :] / 2.0)
    sev1 = np.exp(mu_c + b1 * tau_c + s2[np.newaxis, :] / 2.0)
    rpv_cate = p1 * sev1 - p0 * sev0

    truth = data["truth"]
    diag = BCFDiagnosticData(
        tau_binary_samples=tau_b,
        tau_cont_samples=tau_c,
        rpv_cate_samples=rpv_cate,
        mu_binary_samples=mu_b,
        mu_cont_samples=mu_c,
        p0_samples=p0,
        p1_samples=p1,
        sigma2_samples=s2,
        Z=data["Z"],
        Y_obs=data["Y_rev"],
        converter_mask=(data["Y_rev"] > 0),
        n_burn=0,
        estimator="joint",
        true_rpv_cate=data["true_tau"],
        true_p0=truth.p0_values,
        true_p1=truth.p1_values,
        true_m0=truth.m0_values,
        true_m1=truth.m1_values,
        cluster_id=data["cluster_id"],
    )
    diag._timing = {"fit_seconds": round(elapsed, 2)}
    return diag


def fit_gpu(
    data: dict,
    num_trees_mu: int,
    num_trees_tau: int,
    alpha_mu: float,
    beta_mu: float,
    alpha_tau: float,
    beta_tau: float,
    num_gfr: int,
    num_burnin: int,
    num_mcmc: int,
    max_depth: int,
    seed: int,
    num_chains: int = 1,
) -> BCFDiagnosticData:
    """Fit GPU (bartz/JAX) hurdle BCF."""
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf

    console.print(f"  [GPU] Fitting: max_depth={max_depth}, "
                  f"trees={num_trees_mu}+{num_trees_tau}, "
                  f"gfr={num_gfr}, burnin={num_burnin}, mcmc={num_mcmc}, "
                  f"chains={num_chains}")

    gpu_config = GPUBCFConfig(
        num_burnin=num_burnin,
        num_mcmc=num_mcmc,
        num_trees_mu=num_trees_mu,
        num_trees_tau=num_trees_tau,
        alpha_mu=alpha_mu,
        beta_mu=beta_mu,
        alpha_tau=alpha_tau,
        beta_tau=beta_tau,
        max_depth=max_depth,
        random_seed=seed,
        num_chains=num_chains,
        num_gfr_sweeps=num_gfr,
    )
    t0 = time.perf_counter()
    gpu_result = fit_joint_hurdle_bcf(
        data["X"], data["Z"], data["Y_rev"], data["pi"], gpu_config,
    )
    elapsed = time.perf_counter() - t0
    console.print(f"  [GPU] Done in {elapsed:.1f}s")

    truth = data["truth"]
    diag = extract_diagnostics_gpu(
        gpu_result, data["Z"], data["Y_rev"],
        true_rpv_cate=data["true_tau"],
        true_p0=truth.p0_values,
        true_p1=truth.p1_values,
        true_m0=truth.m0_values,
        true_m1=truth.m1_values,
        cluster_id=data["cluster_id"],
    )
    diag._timing = {"fit_seconds": round(elapsed, 2)}
    return diag


# ---------------------------------------------------------------------------
# Metrics extraction
# ---------------------------------------------------------------------------


def extract_metrics(diag: BCFDiagnosticData) -> dict:
    """Extract key comparison metrics from a diagnostic object."""
    est_rpv = diag.rpv_cate_samples.mean(axis=1)
    truth = diag.true_rpv_cate

    rmse = float(np.sqrt(np.mean((est_rpv - truth) ** 2)))
    bias = float(np.mean(est_rpv - truth))
    rank_rho = float(spearmanr(est_rpv, truth).statistic)
    sign_acc = float(np.mean(np.sign(est_rpv) == np.sign(truth)))

    cov = compute_coverage(diag.rpv_cate_samples, truth)
    attrib = compute_channel_attribution(diag)

    # Channel-level metrics — use means if available, else full samples
    if diag.p0_mean is not None:
        p0_hat = diag.p0_mean
        p1_hat = diag.p1_mean
    elif diag.p0_samples is not None:
        p0_hat = diag.p0_samples.mean(axis=1)
        p1_hat = diag.p1_samples.mean(axis=1)
    else:
        p0_hat = p1_hat = None

    if p0_hat is not None:
        conv_cate_est = p1_hat - p0_hat
        conv_cate_true = diag.true_p1 - diag.true_p0
        conv_rmse = float(np.sqrt(np.mean((conv_cate_est - conv_cate_true) ** 2)))
        conv_rank = float(spearmanr(conv_cate_est, conv_cate_true).statistic)
    else:
        conv_rmse = float("nan")
        conv_rank = float("nan")

    # Continuous channel (log-severity CATE) — needs full samples
    b0, b1 = -0.5, 0.5
    if diag.tau_cont_samples.shape[1] > 0:
        tau_c_hat = diag.tau_cont_samples.mean(axis=1) * (b1 - b0)
        tau_c_true = np.log(diag.true_m1) - np.log(diag.true_m0)
        sev_rmse = float(np.sqrt(np.mean((tau_c_hat - tau_c_true) ** 2)))
        sev_rank = float(spearmanr(tau_c_hat, tau_c_true).statistic)
    else:
        sev_rmse = float("nan")
        sev_rank = float("nan")

    return {
        "rpv_rmse": rmse,
        "rpv_bias": bias,
        "rpv_rank_rho": rank_rho,
        "rpv_sign_acc": sign_acc,
        "cov_50": cov["coverage_50"],
        "cov_80": cov["coverage_80"],
        "cov_90": cov["coverage_90"],
        "cov_95": cov["coverage_95"],
        "conv_rmse": conv_rmse,
        "conv_rank_rho": conv_rank,
        "sev_rmse": sev_rmse,
        "sev_rank_rho": sev_rank,
        "sigma2_final": float(diag.sigma2_samples[-10:].mean()),
        "fit_seconds": getattr(diag, "_timing", {}).get("fit_seconds", 0),
        "channel_attrib": attrib,
    }


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------


def print_comparison(
    cpu_metrics: dict,
    gpu_metrics: dict,
    label: str,
) -> None:
    """Print side-by-side comparison table."""
    t = Table(
        title=f"CPU vs GPU Comparison — {label}",
        show_header=True,
        header_style="bold",
        border_style="dim",
    )
    t.add_column("Metric", style="bold")
    t.add_column("CPU", justify="right")
    t.add_column("GPU", justify="right")
    t.add_column("Δ (GPU-CPU)", justify="right")
    t.add_column("Winner", justify="center")

    rows = [
        ("RPV RMSE", "rpv_rmse", True),        # lower is better
        ("RPV Bias", "rpv_bias", None),         # closer to 0
        ("Rank ρ", "rpv_rank_rho", False),      # higher is better
        ("Sign Accuracy", "rpv_sign_acc", False),
        ("Coverage 50%", "cov_50", None),
        ("Coverage 90%", "cov_90", None),
        ("Coverage 95%", "cov_95", None),
        ("Conv RMSE", "conv_rmse", True),
        ("Conv Rank ρ", "conv_rank_rho", False),
        ("Sev RMSE", "sev_rmse", True),
        ("Sev Rank ρ", "sev_rank_rho", False),
        ("σ² final", "sigma2_final", None),
        ("Fit time (s)", "fit_seconds", True),
    ]

    for label_str, key, lower_better in rows:
        cpu_val = cpu_metrics[key]
        gpu_val = gpu_metrics[key]
        delta = gpu_val - cpu_val

        if lower_better is None:
            winner = ""
        elif lower_better:
            winner = "CPU" if cpu_val < gpu_val else "GPU" if gpu_val < cpu_val else "tie"
        else:
            winner = "CPU" if cpu_val > gpu_val else "GPU" if gpu_val > cpu_val else "tie"

        style = "green" if winner == "CPU" else "red" if winner == "GPU" else ""

        t.add_row(
            label_str,
            f"{cpu_val:.4f}",
            f"{gpu_val:.4f}",
            Text(f"{delta:+.4f}", style=style),
            Text(winner, style=f"bold {style}" if style else ""),
        )

    console.print(t)

    # Channel attribution comparison
    cpu_attrib = cpu_metrics.get("channel_attrib")
    gpu_attrib = gpu_metrics.get("channel_attrib")
    if cpu_attrib and gpu_attrib:
        console.print()
        t2 = Table(
            title="Channel Attribution",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t2.add_column("Channel", style="bold")
        t2.add_column("CPU RMSE", justify="right")
        t2.add_column("GPU RMSE", justify="right")
        t2.add_column("CPU Bias", justify="right")
        t2.add_column("GPU Bias", justify="right")

        t2.add_row(
            "Conversion",
            f"{cpu_attrib['conv_channel_rmse']:.4f}",
            f"{gpu_attrib['conv_channel_rmse']:.4f}",
            f"{cpu_attrib['conv_channel_bias']:+.4f}",
            f"{gpu_attrib['conv_channel_bias']:+.4f}",
        )
        t2.add_row(
            "AOV",
            f"{cpu_attrib['aov_channel_rmse']:.4f}",
            f"{gpu_attrib['aov_channel_rmse']:.4f}",
            f"{cpu_attrib['aov_channel_bias']:+.4f}",
            f"{gpu_attrib['aov_channel_bias']:+.4f}",
        )
        t2.add_row(
            "Total RPV",
            f"{cpu_attrib['total_rmse']:.4f}",
            f"{gpu_attrib['total_rmse']:.4f}",
            f"{cpu_attrib['total_bias']:+.4f}",
            f"{gpu_attrib['total_bias']:+.4f}",
        )
        console.print(t2)


# ---------------------------------------------------------------------------
# Single comparison run
# ---------------------------------------------------------------------------


def run_comparison(
    n_visitors: int,
    template_name: str,
    effect_scale: float,
    baseline_rate: float,
    hte_scale: float,
    n_nuisance: int,
    num_trees_mu: int,
    num_trees_tau: int,
    alpha_mu: float,
    beta_mu: float,
    alpha_tau: float,
    beta_tau: float,
    num_gfr: int,
    num_burnin: int,
    num_mcmc: int,
    max_depth: int,
    seed: int,
    num_chains: int,
    run_dir: Path,
    label: str = "",
) -> dict:
    """Run one controlled comparison at a specific max_depth."""
    tag = f"depth{max_depth}" + (f"_{label}" if label else "")
    console.print(f"\n[bold]{'=' * 60}[/]")
    console.print(f"[bold]Comparison: n={n_visitors:,d}, max_depth={max_depth}, "
                  f"chains={num_chains}, effect_scale={effect_scale}, seed={seed}[/]")
    console.print(f"[bold]{'=' * 60}[/]\n")

    # Generate data once
    console.print("[bold]Generating data...[/]")
    data = generate_data(
        n_visitors=n_visitors,
        template_name=template_name,
        effect_scale=effect_scale,
        baseline_rate=baseline_rate,
        hte_scale=hte_scale,
        n_nuisance=n_nuisance,
        seed=seed,
    )
    console.print(f"  {n_visitors:,d} visitors, {data['n_features']} features, "
                  f"conv rate={data['conv_rate']:.1%}, mean rev={data['mean_rev']:.4f}\n")

    shared_params = dict(
        data=data,
        num_trees_mu=num_trees_mu,
        num_trees_tau=num_trees_tau,
        alpha_mu=alpha_mu,
        beta_mu=beta_mu,
        alpha_tau=alpha_tau,
        beta_tau=beta_tau,
        num_gfr=num_gfr,
        num_burnin=num_burnin,
        num_mcmc=num_mcmc,
        max_depth=max_depth,
        seed=seed,
    )

    # Fit CPU
    console.print("[bold]── CPU (StochTree) ──[/]")
    cpu_diag = fit_cpu(**shared_params, num_chains=num_chains)
    cpu_metrics = extract_metrics(cpu_diag)

    # Fit GPU
    console.print("\n[bold]── GPU (bartz/JAX) ──[/]")
    gpu_diag = fit_gpu(**shared_params, num_chains=num_chains)
    gpu_metrics = extract_metrics(gpu_diag)

    # Print comparison
    console.print()
    print_comparison(cpu_metrics, gpu_metrics, label=f"max_depth={max_depth}")

    # Save results
    result = {
        "config": {
            "n_visitors": n_visitors,
            "template": template_name,
            "effect_scale": effect_scale,
            "baseline_rate": baseline_rate,
            "max_depth": max_depth,
            "num_trees_mu": num_trees_mu,
            "num_trees_tau": num_trees_tau,
            "alpha_mu": alpha_mu,
            "beta_mu": beta_mu,
            "alpha_tau": alpha_tau,
            "beta_tau": beta_tau,
            "num_gfr": num_gfr,
            "num_burnin": num_burnin,
            "num_mcmc": num_mcmc,
            "seed": seed,
            "num_chains": num_chains,
        },
        "cpu": {k: v for k, v in cpu_metrics.items() if k != "channel_attrib"},
        "gpu": {k: v for k, v in gpu_metrics.items() if k != "channel_attrib"},
    }
    # Include channel attrib if available
    if cpu_metrics.get("channel_attrib"):
        result["cpu_channel_attrib"] = {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in cpu_metrics["channel_attrib"].items()
        }
    if gpu_metrics.get("channel_attrib"):
        result["gpu_channel_attrib"] = {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in gpu_metrics["channel_attrib"].items()
        }

    json_path = run_dir / f"comparison_{tag}.json"
    json_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    console.print(f"\n  Saved: {json_path}")

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled CPU vs GPU hurdle BCF comparison",
    )
    parser.add_argument("--n", type=int, default=20_000)
    parser.add_argument("--template", type=str, default="clustered_realistic")
    parser.add_argument("--effect-scale", type=float, default=0.50)
    parser.add_argument("--baseline-rate", type=float, default=0.05)
    parser.add_argument("--hte-scale", type=float, default=1.0)
    parser.add_argument("--n-nuisance", type=int, default=5)
    parser.add_argument("--num-trees-mu", type=int, default=200)
    parser.add_argument("--num-trees-tau", type=int, default=50)
    parser.add_argument("--alpha-mu", type=float, default=0.95)
    parser.add_argument("--beta-mu", type=float, default=2.0)
    parser.add_argument("--alpha-tau", type=float, default=0.75)
    parser.add_argument("--beta-tau", type=float, default=3.0)
    parser.add_argument("--num-gfr", type=int, default=10)
    parser.add_argument("--num-burnin", type=int, default=100)
    parser.add_argument("--num-mcmc", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=6,
                        help="Max tree depth (default: 6, CPU default is 10)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-chains", type=int, default=1,
                        help="Number of chains (both CPU and GPU)")
    parser.add_argument("--sweep-depth", action="store_true",
                        help="Run at both max_depth=6 and max_depth=10")
    args = parser.parse_args()

    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / f"{timestamp}_cpu_gpu_compare"
    run_dir.mkdir(parents=True, exist_ok=True)

    common = dict(
        n_visitors=args.n,
        template_name=args.template,
        effect_scale=args.effect_scale,
        baseline_rate=args.baseline_rate,
        hte_scale=args.hte_scale,
        n_nuisance=args.n_nuisance,
        num_trees_mu=args.num_trees_mu,
        num_trees_tau=args.num_trees_tau,
        alpha_mu=args.alpha_mu,
        beta_mu=args.beta_mu,
        alpha_tau=args.alpha_tau,
        beta_tau=args.beta_tau,
        num_gfr=args.num_gfr,
        num_burnin=args.num_burnin,
        num_mcmc=args.num_mcmc,
        seed=args.seed,
        num_chains=args.num_chains,
        run_dir=run_dir,
    )

    if args.sweep_depth:
        console.print("[bold]Depth sweep mode: testing max_depth=6 and max_depth=10[/]")
        results = []
        for depth in [6, 10]:
            r = run_comparison(max_depth=depth, **common)
            results.append(r)

        # Summary
        console.print(f"\n[bold]{'=' * 60}[/]")
        console.print("[bold]DEPTH SWEEP SUMMARY[/]")
        console.print(f"[bold]{'=' * 60}[/]\n")

        t = Table(
            title="Depth Impact Summary",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Depth", style="bold", justify="center")
        t.add_column("CPU Rank ρ", justify="right")
        t.add_column("GPU Rank ρ", justify="right")
        t.add_column("CPU Sign", justify="right")
        t.add_column("GPU Sign", justify="right")
        t.add_column("CPU RMSE", justify="right")
        t.add_column("GPU RMSE", justify="right")

        for r in results:
            d = r["config"]["max_depth"]
            t.add_row(
                str(d),
                f"{r['cpu']['rpv_rank_rho']:.3f}",
                f"{r['gpu']['rpv_rank_rho']:.3f}",
                f"{r['cpu']['rpv_sign_acc']:.3f}",
                f"{r['gpu']['rpv_sign_acc']:.3f}",
                f"{r['cpu']['rpv_rmse']:.4f}",
                f"{r['gpu']['rpv_rmse']:.4f}",
            )
        console.print(t)
    else:
        run_comparison(max_depth=args.max_depth, **common)

    console.print(f"\n[bold green]Results:[/] {run_dir}/")


if __name__ == "__main__":
    main()
