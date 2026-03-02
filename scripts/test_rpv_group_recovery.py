#!/usr/bin/env python
"""Exploratory script: group-level RPV CATE recovery with heterogeneous hurdle.

Tests whether BCF recovers group-level RPV CATEs when conversion and severity
effects vary by visitor features. This is the key question after per-visitor
RPV CATE recovery failed (RMSE=6.34) on the constant-surface heavy_tail
scenario.

Scenario:
    p0 = 0.25                          (constant baseline conversion)
    p1 = sigmoid(0.5 * x1)             (conversion lift depends on x1)
    m0 = 40                            (constant baseline AOV)
    m1 = 40 + 20 * I(x2 > 0)          (AOV lift for positive-x2 visitors)
    sigma0 = sigma1 = 1.0             (moderate noise)

4 natural groups by (x1 sign) x (x2 sign), each with distinct true RPV CATE:
    x1+/x2+: high conversion lift x high AOV lift -> largest CATE
    x1+/x2-: high conversion lift x no AOV lift  -> moderate
    x1-/x2+: low conversion lift x high AOV lift  -> moderate
    x1-/x2-: low conversion lift x no AOV lift    -> smallest CATE

Run via: podman exec stoa-main-pytyche python scripts/test_rpv_group_recovery.py
Expected runtime: ~7-10 min (two BCF fits: conversion + severity).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from pytyche.v2.analyze import SamplingConfig
from pytyche.v2.bcf import evaluate_group_recovery, fit_hurdle_bcf
from pytyche.v2.generate_core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    V2GeneratorConfig,
    generate_v2_core,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_VISITORS = 2000
SEED = 42
SAMPLING = SamplingConfig(
    draws=1000, tune=500, chains=2, cores=2, random_seed=42
)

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
    experiment_id="rpv-group-recovery",
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print(f"\n{'=' * 55}")
    print("  Heterogeneous Hurdle RPV Group Recovery")
    print(f"{'=' * 55}")
    print(
        f"n={N_VISITORS}, sigma=1.0, draws={SAMPLING.draws}, "
        f"tune={SAMPLING.tune}, chains={SAMPLING.chains}"
    )
    print()

    # Step 1: Generate data
    print("Generating data...")
    bundle = generate_v2_core(CONFIG)
    observed = bundle.observed

    # Step 2: Fit hurdle BCF (conversion + severity)
    print("Fitting hurdle BCF (conversion + severity)...")
    start = time.time()
    decomposition = fit_hurdle_bcf(observed, ["x1", "x2"], SAMPLING)
    elapsed = time.time() - start
    print(f"Fit complete in {elapsed:.0f}s")
    print()

    # Step 3: Compute true RPV CATEs in observed order
    all_visitors = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )
    features_df = all_visitors[["x1", "x2"]]
    p0 = CONFIG.metric_mode.p0_surface.fn(features_df)
    p1 = CONFIG.metric_mode.p1_surface.fn(features_df)
    m0 = CONFIG.metric_mode.m0_surface.fn(features_df)
    m1 = CONFIG.metric_mode.m1_surface.fn(features_df)
    true_rpv_cates = (p1 * m1 - p0 * m0).astype(float)

    # Step 4: Define groups by x1 sign x x2 sign
    x1_vals = features_df["x1"].values
    x2_vals = features_df["x2"].values
    groups = np.array([
        f"x1{'+' if x1 >= 0 else '-'}/x2{'+' if x2 >= 0 else '-'}"
        for x1, x2 in zip(x1_vals, x2_vals)
    ])

    # Step 5: Group-level evaluation
    result = evaluate_group_recovery(
        decomposition.rpv_cates, true_rpv_cates, groups
    )

    # Step 6: Print results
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

    # Sign accuracy
    n_sign_correct = sum(
        1
        for g in result.group_names
        if np.sign(result.group_mean_estimated[g])
        == np.sign(result.group_mean_true[g])
    )
    print(f"Sign accuracy: {n_sign_correct}/{len(result.group_names)}")
    print(f"Rank correlation: {result.rank_correlation:.2f}")

    # Per-group RMSE
    group_errors = np.array([
        result.group_mean_estimated[g] - result.group_mean_true[g]
        for g in result.group_names
    ])
    group_rmse = float(np.sqrt(np.mean(group_errors**2)))
    print(f"Per-group RMSE: {group_rmse:.2f}")

    # Per-visitor RMSE for comparison
    visitor_rmse = float(
        np.sqrt(np.mean((decomposition.rpv_cates - true_rpv_cates) ** 2))
    )
    print(f"Overall per-visitor RMSE: {visitor_rmse:.2f}")

    print()
    print(f"Wall clock: {elapsed:.0f}s")

    # Summary
    print()
    print(f"{'=' * 55}")
    print("  Summary")
    print(f"{'=' * 55}")
    print(
        f"Group-level RMSE ({group_rmse:.2f}) vs "
        f"per-visitor RMSE ({visitor_rmse:.2f})"
    )
    if group_rmse < visitor_rmse:
        ratio = visitor_rmse / group_rmse if group_rmse > 0 else float("inf")
        print(f"  -> Group averaging reduces RMSE by {ratio:.1f}x")
    else:
        print("  -> Group averaging did NOT reduce RMSE")
    print()


if __name__ == "__main__":
    main()
