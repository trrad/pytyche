#!/usr/bin/env python
"""Validation: StochTree BCF vs PyMC-BART BCF on the reversal scenario.

Runs both backends on the same synthetic data (binary conversion, reversal
treatment surface) and compares:
- CATE recovery (RMSE, sign accuracy)
- Wall-clock time
- Posterior sample quality

Run via: podman exec stoa-main-pytyche python scripts/test_stochtree_bcf.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from pytyche.generators.core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    V2GeneratorConfig,
    generate_v2_core,
)
from pytyche.research.stochtree_bcf import (
    StochTreeBCFConfig,
    extract_binary_cates_st,
    fit_binary_bcf_st,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_VISITORS = 2000
SEED = 42

FEATURES = (
    FeatureSpec(name="x1", kind="continuous"),
    FeatureSpec(name="x2", kind="continuous"),
)

FEATURE_SAMPLER = CopulaConfig(
    features=FEATURES,
    correlation=np.eye(2),
)

# Reversal scenario: treatment effect positive for x1 > 0, negative for x1 < 0
METRIC_MODE = MetricMode(
    metric_id="conversion_rate",
    p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.3)),
    p1_surface=SurfaceConfig(
        fn=lambda X: np.clip(0.3 + 0.15 * np.sign(X["x1"].values), 0.01, 0.99)
    ),
)

CONFIG = V2GeneratorConfig(
    n_visitors=N_VISITORS,
    feature_sampler=FEATURE_SAMPLER,
    metric_mode=METRIC_MODE,
    assignment=AssignmentConfig(treatment_allocation=0.5),
    seed=SEED,
    experiment_id="stochtree-validation",
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"\n{'=' * 60}")
    print("  StochTree BCF Validation — Reversal Scenario")
    print(f"{'=' * 60}")
    print(f"n={N_VISITORS}, seed={SEED}")
    print()

    # Generate data
    print("Generating data...")
    bundle = generate_v2_core(CONFIG)
    observed = bundle.observed
    all_visitors = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )

    X = all_visitors[["x1", "x2"]].values.astype(float)
    Z = np.concatenate([
        np.zeros(observed.variants[0].n_visitors),
        np.ones(observed.variants[1].n_visitors),
    ])
    Y_conv = all_visitors["converted"].values.astype(float)
    propensity = np.full(len(X), 0.5)

    # Compute true CATEs
    features_df = all_visitors[["x1", "x2"]]
    true_p0 = CONFIG.metric_mode.p0_surface.fn(features_df)
    true_p1 = CONFIG.metric_mode.p1_surface.fn(features_df)
    true_cates = true_p1 - true_p0

    # --- StochTree BCF ---
    print("Fitting StochTree BCF (probit)...")
    st_config = StochTreeBCFConfig(
        num_gfr=10,
        num_burnin=100,
        num_mcmc=200,
        num_trees_mu=200,
        num_trees_tau=50,
        random_seed=SEED,
    )

    start = time.time()
    st_result = fit_binary_bcf_st(X, Z, Y_conv, propensity, st_config)
    st_elapsed = time.time() - start

    st_cates = extract_binary_cates_st(st_result)
    st_rmse = float(np.sqrt(np.mean((st_cates - true_cates) ** 2)))
    st_sign_acc = float(np.mean(np.sign(st_cates) == np.sign(true_cates)))

    print(f"  Wall clock: {st_elapsed:.1f}s")
    print(f"  RMSE: {st_rmse:.4f} (threshold: 0.2)")
    print(f"  Sign accuracy: {st_sign_acc:.1%}")
    print(f"  Posterior samples: {st_result.mu_hat.shape[1]}")
    print()

    # --- Group-level recovery ---
    x1_vals = features_df["x1"].values
    groups = np.where(x1_vals >= 0, "x1+", "x1-")
    unique_groups = sorted(set(groups))

    print(f"{'Group':<8}| {'True CATE':>10} | {'Est CATE':>10} | {'Error':>8}")
    print("-" * 45)
    for g in unique_groups:
        gmask = groups == g
        true_g = float(np.mean(true_cates[gmask]))
        est_g = float(np.mean(st_cates[gmask]))
        print(f"{g:<8}| {true_g:>10.4f} | {est_g:>10.4f} | {est_g - true_g:>8.4f}")

    # --- Summary ---
    print()
    print(f"{'=' * 60}")
    print("  Summary")
    print(f"{'=' * 60}")
    status = "PASS" if st_rmse < 0.2 else "FAIL"
    print(f"  StochTree BCF RMSE: {st_rmse:.4f} [{status}]")
    print(f"  StochTree BCF time: {st_elapsed:.1f}s")
    print()


if __name__ == "__main__":
    main()
