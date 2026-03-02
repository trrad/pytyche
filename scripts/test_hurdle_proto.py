#!/usr/bin/env python
"""Validation: shared-tree hurdle prototype vs independent decomposition.

Runs the fixed Python hurdle prototype at n=1000 and n=2000 and compares
against prior results from the independent StochTree decomposition and the
buggy shared-tree prototype.

Run via: podman exec stoa-main-pytyche python scripts/test_hurdle_proto.py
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
from pytyche.v2.hurdle_proto import HurdleProtoConfig, fit_hurdle_bcf_proto

SEED = 42


def make_config(n_visitors: int) -> V2GeneratorConfig:
    features = (
        FeatureSpec(name="x1", kind="continuous"),
        FeatureSpec(name="x2", kind="continuous"),
    )
    return V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=CopulaConfig(features=features, correlation=np.eye(2)),
        metric_mode=MetricMode(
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
        ),
        assignment=AssignmentConfig(treatment_allocation=0.5),
        seed=SEED,
        experiment_id="hurdle-proto-test",
    )


def run_one(n_visitors: int) -> dict:
    """Run the shared-tree prototype at a given sample size and return metrics."""
    gen_config = make_config(n_visitors)

    print(f"\n--- n={n_visitors} ---")
    print("Generating data...")
    bundle = generate_v2_core(gen_config)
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
    Y_rev = all_visitors["revenue"].values.astype(float)

    # True RPV CATEs
    features_df = all_visitors[["x1", "x2"]]
    p0 = gen_config.metric_mode.p0_surface.fn(features_df)
    p1 = gen_config.metric_mode.p1_surface.fn(features_df)
    m0 = gen_config.metric_mode.m0_surface.fn(features_df)
    m1 = gen_config.metric_mode.m1_surface.fn(features_df)
    true_rpv_cates = (p1 * m1 - p0 * m0).astype(float)

    # Groups
    x1_vals = features_df["x1"].values
    x2_vals = features_df["x2"].values
    groups = np.array([
        f"x1{'+' if x1 >= 0 else '-'}/x2{'+' if x2 >= 0 else '-'}"
        for x1, x2 in zip(x1_vals, x2_vals)
    ])

    proto_config = HurdleProtoConfig(
        num_trees_mu=50,
        num_trees_tau=25,
        num_gfr=5,
        num_mcmc=30,
        max_depth=4,
        min_samples_leaf=10,
        random_seed=SEED,
    )

    print(f"Fitting shared-tree hurdle prototype "
          f"({proto_config.num_trees_mu}+{proto_config.num_trees_tau} trees, "
          f"{proto_config.num_mcmc} MCMC)...")
    start = time.time()
    result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, proto_config)
    elapsed = time.time() - start
    print(f"Fit complete in {elapsed:.0f}s")

    recovery = evaluate_group_recovery(result.rpv_cates, true_rpv_cates, groups)

    group_errors = np.array([
        recovery.group_mean_estimated[g] - recovery.group_mean_true[g]
        for g in recovery.group_names
    ])
    group_rmse = float(np.sqrt(np.mean(group_errors ** 2)))
    visitor_rmse = float(np.sqrt(np.mean((result.rpv_cates - true_rpv_cates) ** 2)))
    n_sign = sum(
        1 for g in recovery.group_names
        if (recovery.group_mean_estimated[g] > 0) == (recovery.group_mean_true[g] > 0)
    )

    print(f"\n{'Group':<14}| {'True RPV':>10} | {'Est RPV':>10} | {'Error':>8}")
    print("-" * 48)
    for g in sorted(recovery.group_names):
        t = recovery.group_mean_true[g]
        e = recovery.group_mean_estimated[g]
        print(f"{g:<14}| {t:>10.2f} | {e:>10.2f} | {e-t:>8.2f}")

    print(f"\nGroup RMSE: {group_rmse:.2f}")
    print(f"Per-visitor RMSE: {visitor_rmse:.2f}")
    print(f"Rank correlation: {recovery.rank_correlation:.2f}")
    print(f"Sign accuracy: {n_sign}/{len(recovery.group_names)}")
    print(f"sigma^2 posterior mean: {result.sigma2_samples.mean():.3f}")
    print(f"Wall clock: {elapsed:.0f}s")

    return {
        "n": n_visitors,
        "group_rmse": group_rmse,
        "visitor_rmse": visitor_rmse,
        "rank": recovery.rank_correlation,
        "sign": f"{n_sign}/{len(recovery.group_names)}",
        "sigma2": result.sigma2_samples.mean(),
        "time_s": elapsed,
    }


def main() -> None:
    print(f"\n{'=' * 70}")
    print("  Shared-Tree Hurdle Prototype — Fixed (basis-weighted tau stats)")
    print(f"{'=' * 70}")

    results = []
    for n in [1000, 2000]:
        results.append(run_one(n))

    # Comparison table
    print(f"\n\n{'=' * 70}")
    print("  Comparison Table")
    print(f"{'=' * 70}")
    header = f"{'Method':<30} | {'n':>5} | {'Grp RMSE':>8} | {'Vis RMSE':>8} | {'Rank':>5} | {'Sign':>5} | {'sig2':>5} | {'Time':>5}"
    print(header)
    print("-" * len(header))

    # Historical baselines
    print(f"{'Independent (StochTree)':<30} | {'2000':>5} | {'4.82':>8} | {'—':>8} | {'0.80':>5} | {' 4/4':>5} | {'—':>5} | {'11s':>5}")
    print(f"{'Shared-tree (buggy)':<30} | {'1000':>5} | {'1.83':>8} | {'8.57':>8} | {'0.80':>5} | {' 4/4':>5} | {'—':>5} | {'21s':>5}")

    # New results
    for r in results:
        label = "Shared-tree (fixed)"
        print(
            f"{label:<30} | {r['n']:>5} | {r['group_rmse']:>8.2f} | "
            f"{r['visitor_rmse']:>8.2f} | {r['rank']:>5.2f} | {r['sign']:>5} | "
            f"{r['sigma2']:>5.2f} | {r['time_s']:>4.0f}s"
        )

    print()


if __name__ == "__main__":
    main()
