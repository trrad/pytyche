"""Quick experiment: effect of leaf prior scale on interval calibration.

Tests the joint HurdleBCFModel with different tau_prior_tau values to see if
wider leaf priors fix the under-coverage problem. Same data for all configs.

Usage:
  python scripts/diag_leaf_variance.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from rich.console import Console

from pytyche.v2.bcf_diagnostics import (
    BCFDiagnosticData,
    compute_scorecard,
    compute_channel_attribution,
    extract_diagnostics_joint,
)

console = Console(stderr=True)

# --- Config ---
N = 250_000
EFFECT_SCALE = 0.50
BASELINE_RATE = 0.05
SEED = 42
NUM_GFR = 10
NUM_BURNIN = 100
NUM_MCMC = 200
NUM_TREES_MU = 200
NUM_TREES_TAU = 50


def generate_data():
    """Generate shared data for all configs."""
    from pytyche.v2.generate_core import compute_potential_outcomes, sample_features
    from pytyche.v2.generate_scenarios import TEMPLATES

    console.print(f"Generating {N:,d} visitors...")
    template_fn = TEMPLATES["clustered_realistic"]
    gen_config, _meta = template_fn(
        metric_id="revenue_per_visitor",
        effect_scale=EFFECT_SCALE,
        baseline_rate=BASELINE_RATE,
        hte_scale=1.0,
        seed=SEED,
        n_visitors=N,
        n_nuisance=15,
        n_correlated=20,
    )

    rng = np.random.default_rng(SEED + 1)
    features_df = sample_features(gen_config.feature_sampler, rng, N)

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

    Z = rng.integers(0, 2, size=len(X)).astype(float)
    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)

    console.print(f"  Shape: {X.shape}, conv rate: {converted.mean():.1%}")

    return X, Z, Y_rev, true_tau, truth, cluster_id


def fit_joint(
    X, Z, Y_rev, label: str,
    tau_prior_tau: float | None = None,
    sample_sigma2_leaf: bool = False,
) -> tuple:
    """Fit joint HurdleBCFModel with given config."""
    from stochtree.hurdle_bcf import HurdleBCFModel

    console.print(f"\n[bold]━━━ {label} ━━━[/]")
    t0 = time.perf_counter()

    pi = np.full(len(X), 0.5)
    total_mcmc = NUM_BURNIN + NUM_MCMC

    kwargs: dict = dict(
        X_train=X,
        Z_train=Z,
        y_train=Y_rev,
        pi_train=pi,
        num_trees_mu=NUM_TREES_MU,
        num_trees_tau=NUM_TREES_TAU,
        alpha_mu=0.95,
        beta_mu=2.0,
        alpha_tau=0.25,
        beta_tau=3.0,
        num_gfr=NUM_GFR,
        num_mcmc=total_mcmc,
        random_seed=SEED,
        sample_sigma2_leaf=sample_sigma2_leaf,
    )
    if tau_prior_tau is not None:
        kwargs["tau_prior_tau"] = tau_prior_tau

    model = HurdleBCFModel()
    model.sample(**kwargs)

    fit_time = time.perf_counter() - t0
    console.print(f"  Fit: {fit_time:.1f}s")

    return model, fit_time


def print_results(diag: BCFDiagnosticData, label: str):
    """Print scorecard summary."""
    sc = compute_scorecard(diag)
    attrib = compute_channel_attribution(diag)

    console.print(f"\n[bold]{label}[/]")
    for key in ["sigma2_split_half", "coverage_95", "rank_corr",
                 "sign_accuracy", "miscalibration_area"]:
        if key in sc:
            v = sc[key]
            style = {"green": "bold green", "yellow": "bold yellow",
                     "red": "bold red"}.get(v["grade"], "dim")
            console.print(
                f"  {key:25s} {v['value']:8.4f}  [{style}]{v['grade'].upper()}[/{style}]"
            )

    if "rmse" in sc:
        console.print(f"  {'CATE RMSE':25s} {sc['rmse']['value']:8.4f}")
    if "bias" in sc:
        console.print(f"  {'Mean bias':25s} {sc['bias']['value']:+8.4f}")
    if attrib:
        console.print(f"  {'Conv channel frac':25s} {attrib['conv_channel_frac']:8.1%}")


def main():
    X, Z, Y_rev, true_tau, truth, cluster_id = generate_data()

    # Configs to test
    configs = [
        dict(label="default (fixed leaf var)", sample_sigma2_leaf=False),
        dict(label="learned leaf var (sample_sigma2_leaf=True)", sample_sigma2_leaf=True),
    ]

    results = []
    for cfg in configs:
        label = cfg.pop("label")
        model, fit_time = fit_joint(X, Z, Y_rev, label, **cfg)

        diag = extract_diagnostics_joint(
            model, Z, Y_rev,
            num_gfr=NUM_GFR,
            num_burnin=NUM_BURNIN,
            true_rpv_cate=true_tau,
            true_p0=truth.p0_values,
            true_p1=truth.p1_values,
            true_m0=truth.m0_values,
            true_m1=truth.m1_values,
            cluster_id=cluster_id,
        )
        results.append((label, diag, fit_time))

    # Summary comparison
    console.print("\n[bold]═══ Comparison ═══[/]")
    for label, diag, fit_time in results:
        print_results(diag, f"{label} ({fit_time:.0f}s)")


if __name__ == "__main__":
    main()
