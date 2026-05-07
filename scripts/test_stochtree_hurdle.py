#!/usr/bin/env python
"""Validation: StochTree hurdle BCF on heterogeneous RPV scenario.

Same scenario as test_rpv_group_recovery.py but using StochTree backend.
Compares group-level RPV CATE recovery.

Run via: podman exec stoa-main-pytyche python scripts/test_stochtree_hurdle.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from pytyche.v2.bcf import evaluate_group_recovery
from pytyche.v2.generate_core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    V2GeneratorConfig,
    generate_v2_core,
)
from pytyche.v2.stochtree_bcf import (
    StochTreeBCFConfig,
    fit_hurdle_bcf_st,
)


# ---------------------------------------------------------------------------
# Configuration — same as test_rpv_group_recovery.py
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

METRIC_MODE = MetricMode(
    metric_id="revenue_per_visitor",
    p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.25)),
    p1_surface=SurfaceConfig(
        fn=lambda X: 1.0 / (1.0 + np.exp(-0.5 * X["x1"].values))
    ),
    m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 40.0)),
    m1_surface=SurfaceConfig(
        fn=lambda X: 40.0 + 20.0 * (X["x2"].values > 0).astype(float)
    ),
    sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 1.0)),
    sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 1.0)),
)

CONFIG = V2GeneratorConfig(
    n_visitors=N_VISITORS,
    feature_sampler=FEATURE_SAMPLER,
    metric_mode=METRIC_MODE,
    assignment=AssignmentConfig(treatment_allocation=0.5),
    seed=SEED,
    experiment_id="stochtree-hurdle-validation",
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"\n{'=' * 60}")
    print("  StochTree Hurdle BCF — RPV Group Recovery")
    print(f"{'=' * 60}")
    print(f"n={N_VISITORS}, sigma=1.0")
    print()

    # Generate data
    print("Generating data...")
    bundle = generate_v2_core(CONFIG)
    observed = bundle.observed

    # Fit hurdle BCF via StochTree
    st_config = StochTreeBCFConfig(
        num_gfr=10,
        num_burnin=100,
        num_mcmc=200,
        num_trees_mu=200,
        num_trees_tau=50,
        random_seed=SEED,
    )

    print("Fitting hurdle BCF (conversion + severity) via StochTree...")
    decomposition = fit_hurdle_bcf_st(observed, ["x1", "x2"], st_config)
    print(f"Fit complete in {decomposition.wall_clock_seconds:.0f}s")
    print()

    # Compute true RPV CATEs
    all_visitors = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )
    features_df = all_visitors[["x1", "x2"]]
    p0 = CONFIG.metric_mode.p0_surface.fn(features_df)
    p1 = CONFIG.metric_mode.p1_surface.fn(features_df)
    m0 = CONFIG.metric_mode.m0_surface.fn(features_df)
    m1 = CONFIG.metric_mode.m1_surface.fn(features_df)
    true_rpv_cates = (p1 * m1 - p0 * m0).astype(float)

    # Define groups
    x1_vals = features_df["x1"].values
    x2_vals = features_df["x2"].values
    groups = np.array([
        f"x1{'+' if x1 >= 0 else '-'}/x2{'+' if x2 >= 0 else '-'}"
        for x1, x2 in zip(x1_vals, x2_vals)
    ])

    # Group-level evaluation
    result = evaluate_group_recovery(
        decomposition.rpv_cates, true_rpv_cates, groups
    )

    # Print results
    print(
        f"{'Group':<14}| {'True RPV CATE':>13} | {'Est RPV CATE':>13} | "
        f"{'Error':>8}"
    )
    print("-" * 55)
    for g in sorted(result.group_names):
        true_val = result.group_mean_true[g]
        est_val = result.group_mean_estimated[g]
        err = est_val - true_val
        print(f"{g:<14}| {true_val:>13.2f} | {est_val:>13.2f} | {err:>8.2f}")

    print()
    n_sign_correct = sum(
        1
        for g in result.group_names
        if np.sign(result.group_mean_estimated[g])
        == np.sign(result.group_mean_true[g])
    )
    print(f"Sign accuracy: {n_sign_correct}/{len(result.group_names)}")
    print(f"Rank correlation: {result.rank_correlation:.2f}")

    group_errors = np.array([
        result.group_mean_estimated[g] - result.group_mean_true[g]
        for g in result.group_names
    ])
    group_rmse = float(np.sqrt(np.mean(group_errors**2)))
    print(f"Per-group RMSE: {group_rmse:.2f}")

    visitor_rmse = float(
        np.sqrt(np.mean((decomposition.rpv_cates - true_rpv_cates) ** 2))
    )
    print(f"Overall per-visitor RMSE: {visitor_rmse:.2f}")

    print()
    print(f"Wall clock: {decomposition.wall_clock_seconds:.0f}s")

    # Component diagnostics
    print()
    print("--- Component diagnostics ---")
    print(f"Conversion CATE range: [{decomposition.conversion_cates.min():.4f}, "
          f"{decomposition.conversion_cates.max():.4f}]")
    print(f"Severity CATE range (converters): "
          f"[{decomposition.severity_cates[decomposition.converter_mask].min():.4f}, "
          f"{decomposition.severity_cates[decomposition.converter_mask].max():.4f}]")
    print(f"RPV CATE range: [{decomposition.rpv_cates.min():.2f}, "
          f"{decomposition.rpv_cates.max():.2f}]")
    print(f"Converters: {decomposition.converter_mask.sum()}/{len(decomposition.converter_mask)}")

    # Summary comparison with PyMC-BART baseline
    print()
    print(f"{'=' * 60}")
    print("  Comparison with PyMC-BART baseline")
    print(f"{'=' * 60}")
    print(f"  PyMC-BART (n=2000, sigma=1.0): group RMSE=4.27, rank=0.80, ~480s")
    print(f"  StochTree (n=2000, sigma=1.0): group RMSE={group_rmse:.2f}, "
          f"rank={result.rank_correlation:.2f}, {decomposition.wall_clock_seconds:.0f}s")
    ratio = 480 / max(decomposition.wall_clock_seconds, 1)
    print(f"  Speed improvement: ~{ratio:.0f}x")
    print()


if __name__ == "__main__":
    main()
