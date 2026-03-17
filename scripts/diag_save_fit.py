"""Save a BCFDiagnosticData object to disk for offline analysis.

Run once to fit + serialize, then iterate on analysis without re-fitting.

Usage:
  python scripts/diag_save_fit.py                    # fit and save
  python scripts/diag_save_fit.py --load runs/diag.pkl  # load and print summary
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console

from pytyche.v2.bcf_diagnostics import (
    BCFDiagnosticData,
    compute_scorecard,
    extract_diagnostics_joint,
)

console = Console(stderr=True)


def generate_and_fit(
    n: int = 250_000,
    effect_scale: float = 0.50,
    baseline_rate: float = 0.05,
    seed: int = 42,
) -> BCFDiagnosticData:
    """Generate data, fit joint hurdle BCF, return diagnostics."""
    from pytyche.v2.generate_core import compute_potential_outcomes, sample_features
    from pytyche.v2.generate_scenarios import TEMPLATES
    from stochtree.hurdle_bcf import HurdleBCFModel

    num_gfr, num_burnin, num_mcmc = 10, 100, 200

    console.print(f"Generating {n:,d} visitors (es={effect_scale}, br={baseline_rate})...")
    gen_config, _ = TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor",
        effect_scale=effect_scale,
        baseline_rate=baseline_rate,
        hte_scale=1.0,
        seed=seed, n_visitors=n,
        n_nuisance=15, n_correlated=20,
    )

    rng = np.random.default_rng(seed + 1)
    features_df = sample_features(gen_config.feature_sampler, rng, n)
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

    console.print(f"  Shape: {X.shape}, conv rate: {converted.mean():.1%}")
    console.print("Fitting joint hurdle BCF...")
    t0 = time.perf_counter()

    model = HurdleBCFModel()
    model.sample(
        X_train=X, Z_train=Z, y_train=Y_rev,
        pi_train=np.full(len(X), 0.5),
        num_trees_mu=200, num_trees_tau=50,
        alpha_mu=0.95, beta_mu=2.0, alpha_tau=0.25, beta_tau=3.0,
        num_gfr=num_gfr, num_mcmc=num_burnin + num_mcmc,
        random_seed=seed,
    )
    console.print(f"  Fit: {time.perf_counter() - t0:.1f}s")

    diag = extract_diagnostics_joint(
        model, Z, Y_rev,
        num_gfr=num_gfr, num_burnin=num_burnin,
        true_rpv_cate=true_tau,
        true_p0=truth.p0_values, true_p1=truth.p1_values,
        true_m0=truth.m0_values, true_m1=truth.m1_values,
        cluster_id=cluster_id,
    )
    return diag


def save_diag(diag: BCFDiagnosticData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(diag, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = path.stat().st_size / 1e6
    console.print(f"Saved: {path} ({size_mb:.1f} MB)")


def load_diag(path: Path) -> BCFDiagnosticData:
    with open(path, "rb") as f:
        diag = pickle.load(f)
    n, s = diag.rpv_cate_samples.shape
    console.print(f"Loaded: {path} ({n:,d} visitors, {s} samples)")
    return diag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load", type=str, default=None, help="Load existing .pkl")
    parser.add_argument("--n", type=int, default=250_000)
    parser.add_argument("--effect-scale", type=float, default=0.50)
    parser.add_argument("--baseline-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=None, help="Output path for .pkl")
    args = parser.parse_args()

    if args.load:
        diag = load_diag(Path(args.load))
    else:
        diag = generate_and_fit(args.n, args.effect_scale, args.baseline_rate, args.seed)
        out_path = Path(args.out) if args.out else Path(
            f"runs/diag_n{args.n}_es{args.effect_scale:.2f}_br{args.baseline_rate:.2f}.pkl"
        )
        save_diag(diag, out_path)

    # Quick summary
    sc = compute_scorecard(diag)
    for key in ["coverage_95", "rank_corr", "sign_accuracy", "miscalibration_area"]:
        if key in sc:
            v = sc[key]
            console.print(f"  {key:25s} {v['value']:8.4f}  {v['grade'].upper()}")


if __name__ == "__main__":
    main()
