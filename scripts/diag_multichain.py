"""Multi-chain HurdleBCFModel: fit N chains from different GFR starts, concatenate.

Uses two-phase API: GFR runs sequentially (uses all cores via C++ OpenMP),
then MCMC fans out across threads (single-threaded per chain, releases GIL).

NUMA-aware: pins chains to sockets for memory-local execution on multi-socket
systems. Disable with --no-numa.

Saves combined BCFDiagnosticData pickle for analysis with diag_channel_coverage.py.

Usage:
  python scripts/diag_multichain.py --chains 4
  python scripts/diag_multichain.py --chains 4 --num-mcmc 500 --num-burnin 100
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from scipy.stats import norm

from pytyche.bcf.diagnostics import BCFDiagnosticData, compute_scorecard
from pytyche.diagnostics.convergence import compute_ess, compute_rhat

console = Console(stderr=True)


def _get_numa_nodes() -> list[list[int]] | None:
    """Parse NUMA topology from /sys. Returns list of CPU sets per node, or None."""
    numa_base = Path("/sys/devices/system/node")
    if not numa_base.exists():
        return None
    nodes = sorted(numa_base.glob("node[0-9]*"))
    if len(nodes) < 2:
        return None
    result = []
    for node_dir in nodes:
        cpulist_path = node_dir / "cpulist"
        if not cpulist_path.exists():
            continue
        cpus = []
        for part in cpulist_path.read_text().strip().split(","):
            if "-" in part:
                lo, hi = part.split("-")
                cpus.extend(range(int(lo), int(hi) + 1))
            else:
                cpus.append(int(part))
        result.append(cpus)
    return result if result else None


def _run_chain_mcmc(model, chain_idx, retained_mcmc, num_burnin, numa_cpus, mcmc_t0):
    """Run MCMC for one chain, with optional NUMA pinning and progress."""
    if numa_cpus is not None:
        os.sched_setaffinity(0, numa_cpus)

    phase_start = [time.perf_counter()]  # mutable for closure
    last_phase = [None]

    def on_progress(cur, total, sigma2):
        phase = "burnin" if total == num_burnin else "mcmc"
        if phase != last_phase[0]:
            phase_start[0] = time.perf_counter()
            last_phase[0] = phase
        elapsed = time.perf_counter() - phase_start[0]
        rate = elapsed / cur if cur > 0 else 0
        eta = rate * (total - cur)
        print(
            f"  Chain {chain_idx + 1} [{phase}]: {cur}/{total} "
            f"σ²={sigma2:.4f} "
            f"({rate:.2f}s/iter, ETA {eta / 60:.0f}m)",
            flush=True,
        )

    model.run_mcmc(retained_mcmc, num_burnin=num_burnin,
                   on_progress=on_progress, progress_every=50)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--keep-every", type=int, default=1,
                        help="Thin MCMC: keep every k-th sample per chain")
    parser.add_argument("--n", type=int, default=250_000)
    parser.add_argument("--effect-scale", type=float, default=0.50)
    parser.add_argument("--baseline-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-gfr", type=int, default=10)
    parser.add_argument("--num-burnin", type=int, default=100)
    parser.add_argument("--num-mcmc", type=int, default=200,
                        help="Retained MCMC samples per chain (after burn-in and thinning)")
    parser.add_argument("--num-trees-mu", type=int, default=200,
                        help="Number of mu (prognostic) trees")
    parser.add_argument("--num-trees-tau", type=int, default=50,
                        help="Number of tau (treatment effect) trees")
    parser.add_argument("--tau-prior-mu", type=float, default=None,
                        help="Leaf prior scale for mu forest (default: 1/num_trees_mu)")
    parser.add_argument("--tau-prior-tau", type=float, default=None,
                        help="Leaf prior scale for tau forest (default: 1/num_trees_tau)")
    parser.add_argument("--learn-leaf-var", action="store_true",
                        help="Adaptively learn leaf variance via Gibbs sampling")
    parser.add_argument("--no-numa", action="store_true",
                        help="Disable NUMA-aware thread pinning")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    from pytyche.v2.generate_core import compute_potential_outcomes, sample_features
    from pytyche.v2.generate_scenarios import TEMPLATES
    from stochtree.hurdle_bcf import HurdleBCFModel

    num_gfr, num_burnin, num_mcmc = args.num_gfr, args.num_burnin, args.num_mcmc

    # --- Run config banner ---
    tp_mu_str = f"{args.tau_prior_mu}" if args.tau_prior_mu else "auto"
    tp_tau_str = f"{args.tau_prior_tau}" if args.tau_prior_tau else "auto"
    console.print(f"\n[bold]Config:[/] n={args.n:,d} chains={args.chains} "
                  f"gfr={num_gfr} burn={num_burnin} mcmc={num_mcmc} thin={args.keep_every} "
                  f"trees_mu={args.num_trees_mu} trees_tau={args.num_trees_tau} "
                  f"leaf_mu={tp_mu_str} leaf_tau={tp_tau_str} "
                  f"learn_leaf_var={args.learn_leaf_var} "
                  f"es={args.effect_scale} br={args.baseline_rate} seed={args.seed}")

    # --- NUMA topology ---
    numa_nodes = None if args.no_numa else _get_numa_nodes()
    if numa_nodes:
        console.print(f"NUMA: {len(numa_nodes)} nodes detected, "
                      f"{[len(cpus) for cpus in numa_nodes]} CPUs each")
    else:
        console.print("NUMA: disabled or single-node system")

    # --- Generate data (shared across chains) ---
    console.print(f"Generating {args.n:,d} visitors...")
    gen_config, _ = TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor",
        effect_scale=args.effect_scale,
        baseline_rate=args.baseline_rate,
        hte_scale=1.0, seed=args.seed, n_visitors=args.n,
        n_nuisance=15, n_correlated=20,
    )
    rng = np.random.default_rng(args.seed + 1)
    features_df = sample_features(gen_config.feature_sampler, rng, args.n)
    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
    true_tau = rpv1 - rpv0

    cluster_id = (
        features_df["cluster_id"].values.copy()
        if "cluster_id" in features_df.columns else None
    )
    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(sorted(features_encoded.columns), axis=1)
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

    console.print(f"  Shape: {X.shape}, conv rate: {converted.mean():.1%}")

    retained_mcmc = num_mcmc * args.keep_every
    total_t0 = time.perf_counter()

    # --- Phase 1: GFR sequentially (each uses all CPU cores) ---
    console.print(f"\n[bold]Phase 1: GFR ({args.chains} chains, sequential)[/]")
    models = []
    for chain_idx in range(args.chains):
        chain_seed = args.seed + 1000 * (chain_idx + 1)
        t0 = time.perf_counter()
        model = HurdleBCFModel()
        model.sample_gfr(
            X_train=X, Z_train=Z, y_train=Y_rev, pi_train=pi,
            num_trees_mu=args.num_trees_mu, num_trees_tau=args.num_trees_tau,
            alpha_mu=0.95, beta_mu=2.0, alpha_tau=0.25, beta_tau=3.0,
            tau_prior_mu=args.tau_prior_mu, tau_prior_tau=args.tau_prior_tau,
            num_gfr=num_gfr, expected_mcmc=retained_mcmc,
            sample_sigma2_leaf=args.learn_leaf_var,
            random_seed=chain_seed,
        )
        models.append(model)
        console.print(f"  Chain {chain_idx + 1}/{args.chains} GFR: {time.perf_counter() - t0:.1f}s (seed={chain_seed})")

    gfr_time = time.perf_counter() - total_t0

    # --- Phase 2: MCMC in parallel (NUMA-pinned, with progress) ---
    console.print(f"\n[bold]Phase 2: MCMC (burn={num_burnin} + {retained_mcmc} iters × {args.chains} chains, parallel)[/]")
    mcmc_t0 = time.perf_counter()

    # Assign chains to NUMA nodes round-robin
    def numa_cpus_for(chain_idx):
        if numa_nodes is None:
            return None
        return numa_nodes[chain_idx % len(numa_nodes)]

    with ThreadPoolExecutor(max_workers=args.chains) as pool:
        futures = [
            pool.submit(_run_chain_mcmc, m, i, retained_mcmc, num_burnin,
                        numa_cpus_for(i), mcmc_t0)
            for i, m in enumerate(models)
        ]
        for f in futures:
            f.result()

    mcmc_time = time.perf_counter() - mcmc_t0
    total_time = time.perf_counter() - total_t0
    console.print(f"\n[bold]Timing: GFR {gfr_time:.1f}s + MCMC {mcmc_time:.1f}s = {total_time:.1f}s[/]")

    # --- Extract and thin samples ---
    # Burnin already discarded by run_mcmc; skip GFR samples, thin retained MCMC
    chain_results = []
    for chain_idx, model in enumerate(models):
        idx = np.arange(num_gfr, model.num_samples, args.keep_every)[:num_mcmc]
        chain_results.append({
            "mu_binary": model.mu_binary_samples[:, idx],
            "mu_cont": model.mu_cont_samples[:, idx],
            "tau_binary": model.tau_binary_samples[:, idx],
            "tau_cont": model.tau_cont_samples[:, idx],
            "sigma2": model.sigma2_samples[idx],
        })
        console.print(f"  Chain {chain_idx + 1}: retained {len(idx)} samples (thin={args.keep_every})")

    # --- Per-chain convergence diagnostics ---
    console.print("\n[bold]Convergence Diagnostics:[/]")

    # R-hat for sigma2
    sigma2_chains = [c["sigma2"] for c in chain_results]
    rhat_s2 = compute_rhat(sigma2_chains)
    style = "green" if rhat_s2 < 1.05 else ("yellow" if rhat_s2 < 1.10 else "red")
    console.print(f"  R-hat(σ²):  [{style}]{rhat_s2:.4f}[/{style}]")

    # Per-chain ESS and sigma2 summary
    for ci, c in enumerate(chain_results):
        ess = compute_ess(c["sigma2"])
        s2_mean = c["sigma2"].mean()
        s2_final = c["sigma2"][-1]
        console.print(
            f"  Chain {ci + 1}: σ² mean={s2_mean:.4f} final={s2_final:.4f} "
            f"ESS={ess:.0f}/{len(c['sigma2'])}"
        )

    # R-hat for mean CATE (subsample 1000 visitors for speed)
    n_visitors = chain_results[0]["tau_binary"].shape[0]
    rhat_subset = min(1000, n_visitors)
    rng_diag = np.random.default_rng(0)
    diag_idx = rng_diag.choice(n_visitors, rhat_subset, replace=False)

    # Compose per-chain RPV CATE means for the subsample
    b0, b1 = -0.5, 0.5
    cate_means_per_chain = []
    for c in chain_results:
        s2_c = c["sigma2"]
        p0_c = norm.cdf(c["mu_binary"][diag_idx] + b0 * c["tau_binary"][diag_idx])
        p1_c = norm.cdf(c["mu_binary"][diag_idx] + b1 * c["tau_binary"][diag_idx])
        sev0_c = np.exp(c["mu_cont"][diag_idx] + b0 * c["tau_cont"][diag_idx] + s2_c[np.newaxis, :] / 2.0)
        sev1_c = np.exp(c["mu_cont"][diag_idx] + b1 * c["tau_cont"][diag_idx] + s2_c[np.newaxis, :] / 2.0)
        rpv_c = (p1_c * sev1_c - p0_c * sev0_c).mean(axis=1)  # per-visitor posterior mean
        cate_means_per_chain.append(rpv_c)

    # Cross-chain agreement on visitor-level posterior means
    cate_corrs = []
    for ci in range(len(cate_means_per_chain)):
        for cj in range(ci + 1, len(cate_means_per_chain)):
            corr = float(np.corrcoef(cate_means_per_chain[ci], cate_means_per_chain[cj])[0, 1])
            cate_corrs.append(corr)
    mean_corr = np.mean(cate_corrs) if cate_corrs else float("nan")
    style = "green" if mean_corr > 0.95 else ("yellow" if mean_corr > 0.85 else "red")
    console.print(f"  Cross-chain CATE correlation (mean): [{style}]{mean_corr:.4f}[/{style}]")

    # Per-chain coverage (if ground truth available)
    for ci, c in enumerate(chain_results):
        s2_c = c["sigma2"]
        p0_c = norm.cdf(c["mu_binary"] + b0 * c["tau_binary"])
        p1_c = norm.cdf(c["mu_binary"] + b1 * c["tau_binary"])
        sev0_c = np.exp(c["mu_cont"] + b0 * c["tau_cont"] + s2_c[np.newaxis, :] / 2.0)
        sev1_c = np.exp(c["mu_cont"] + b1 * c["tau_cont"] + s2_c[np.newaxis, :] / 2.0)
        rpv_c = p1_c * sev1_c - p0_c * sev0_c  # (n, S_per_chain)
        lo = np.percentile(rpv_c, 2.5, axis=1)
        hi = np.percentile(rpv_c, 97.5, axis=1)
        cov = float(np.mean((true_tau >= lo) & (true_tau <= hi)))
        style = "green" if cov >= 0.90 else ("yellow" if cov >= 0.80 else "red")
        console.print(f"  Chain {ci + 1} solo 95% coverage: [{style}]{cov:.1%}[/{style}]")

    # --- Concatenate chains ---
    mu_b = np.concatenate([c["mu_binary"] for c in chain_results], axis=1)
    mu_c = np.concatenate([c["mu_cont"] for c in chain_results], axis=1)
    tau_b = np.concatenate([c["tau_binary"] for c in chain_results], axis=1)
    tau_c = np.concatenate([c["tau_cont"] for c in chain_results], axis=1)
    s2 = np.concatenate([c["sigma2"] for c in chain_results])

    console.print(f"Combined: {mu_b.shape[1]} samples from {args.chains} chains")

    # --- Compose RPV CATEs ---
    b0, b1 = -0.5, 0.5
    p0 = norm.cdf(mu_b + b0 * tau_b)
    p1 = norm.cdf(mu_b + b1 * tau_b)
    sev0 = np.exp(mu_c + b0 * tau_c + s2[np.newaxis, :] / 2.0)
    sev1 = np.exp(mu_c + b1 * tau_c + s2[np.newaxis, :] / 2.0)
    rpv_cate = p1 * sev1 - p0 * sev0

    # --- Build BCFDiagnosticData ---
    diag = BCFDiagnosticData(
        tau_binary_samples=tau_b,
        tau_cont_samples=tau_c,
        rpv_cate_samples=rpv_cate,
        mu_binary_samples=mu_b,
        mu_cont_samples=mu_c,
        p0_samples=p0,
        p1_samples=p1,
        sigma2_samples=s2,
        Z=Z,
        Y_obs=Y_rev,
        converter_mask=(Y_rev > 0),
        n_burn=0,
        estimator="joint",
        true_rpv_cate=true_tau,
        true_p0=truth.p0_values,
        true_p1=truth.p1_values,
        true_m0=truth.m0_values,
        true_m1=truth.m1_values,
        cluster_id=cluster_id,
    )

    # --- Save ---
    n_k = args.n // 1000
    leaf_tag = ""
    if args.tau_prior_tau is not None:
        leaf_tag += f"_lptau{args.tau_prior_tau}"
    if args.learn_leaf_var:
        leaf_tag += "_llv"
    out_path = Path(args.out) if args.out else Path(
        f"runs/diag_{n_k}k_{args.chains}ch_mu{args.num_trees_mu}_tau{args.num_trees_tau}"
        f"_gfr{num_gfr}_burn{num_burnin}_mcmc{num_mcmc}{leaf_tag}.pkl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(diag, f, protocol=pickle.HIGHEST_PROTOCOL)
    console.print(f"Saved: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    # --- Quick scorecard ---
    sc = compute_scorecard(diag)
    console.print("\n[bold]Scorecard:[/]")
    for key in ["coverage_95", "rank_corr", "sign_accuracy", "miscalibration_area"]:
        if key in sc:
            v = sc[key]
            console.print(f"  {key:25s} {v['value']:8.4f}  {v['grade'].upper()}")


if __name__ == "__main__":
    main()
