#!/usr/bin/env python
"""Planted-vs-recovered validation for the hurdle BCF prototype.

Runs 4 scenarios x 3 sample sizes to validate that the shared-tree hurdle
prototype correctly decomposes treatment effects into conversion and severity
channels.

Scenarios:
    1. Conversion-only    -- p1 varies with x1, m0=m1=150
    2. Severity-only      -- p0=p1=0.30, m1 varies with x2
    3. Both (orthogonal)  -- p1 varies with x1, m1 varies with x2
    4. Both (correlated)  -- p1 varies with x1, m1 varies with x1

Output per scenario shows planted-vs-recovered decomposition into:
    Conv Comp = (p1-p0)*m0     -- revenue impact of conversion change
    AOV Comp  = p1*(m1-m0)     -- revenue impact of severity change
    RPV CATE  = p1*m1 - p0*m0  -- total revenue per visitor CATE

The identity holds exactly for true values. The estimated decomposition uses
the model's conversion_cates * m0 (known surface) for the conversion component,
and rpv_cates - est_conv_comp for the AOV residual. This lets the scenario
structure validate channel separation: e.g., in Scenario 1 the AOV column
should be ~0, in Scenario 2 the conversion column should be ~0.

Run via: podman exec stoa-main-pytyche python scripts/validate_hurdle_proto.py
"""

from __future__ import annotations

import dataclasses
import time
from typing import Callable

import numpy as np
import pandas as pd
from scipy.special import expit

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

FEATURES = (
    FeatureSpec(name="x1", kind="continuous"),
    FeatureSpec(name="x2", kind="continuous"),
)
COPULA = CopulaConfig(features=FEATURES, correlation=np.eye(2))
ASSIGNMENT = AssignmentConfig(treatment_allocation=0.5)
SIGMA = 1.0  # LogNormal dispersion (log-scale std dev)

SAMPLE_SIZES = [1_000, 10_000, 50_000]


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Scenario:
    """A validation scenario with named surfaces and planted description."""

    name: str
    p0_fn: Callable[[pd.DataFrame], np.ndarray]
    p1_fn: Callable[[pd.DataFrame], np.ndarray]
    m0_fn: Callable[[pd.DataFrame], np.ndarray]
    m1_fn: Callable[[pd.DataFrame], np.ndarray]
    description: str


SCENARIOS = [
    Scenario(
        name="Conversion-only",
        p0_fn=lambda X: np.full(len(X), 0.25),
        p1_fn=lambda X: expit(0.5 * X["x1"].values),
        m0_fn=lambda X: np.full(len(X), 150.0),
        m1_fn=lambda X: np.full(len(X), 150.0),
        description=(
            "p0=0.25 (const), p1=sigmoid(0.5*x1) | m0=m1=150 (no severity effect)"
        ),
    ),
    Scenario(
        name="Severity-only",
        p0_fn=lambda X: np.full(len(X), 0.30),
        p1_fn=lambda X: np.full(len(X), 0.30),
        m0_fn=lambda X: np.full(len(X), 150.0),
        m1_fn=lambda X: 150.0 + 40.0 * np.clip(X["x2"].values, -3, 3),
        description="p0=p1=0.30 (const) | m0=150, m1=150+40*clip(x2,-3,3)",
    ),
    Scenario(
        name="Both (orthogonal)",
        p0_fn=lambda X: np.full(len(X), 0.25),
        p1_fn=lambda X: expit(0.5 * X["x1"].values),
        m0_fn=lambda X: np.full(len(X), 150.0),
        m1_fn=lambda X: 150.0 + 50.0 * (X["x2"].values > 0).astype(float),
        description="p1=sigmoid(0.5*x1), m1=150+50*(x2>0) | orthogonal channels",
    ),
    Scenario(
        name="Both (correlated)",
        p0_fn=lambda X: np.full(len(X), 0.25),
        p1_fn=lambda X: expit(0.5 * X["x1"].values),
        m0_fn=lambda X: np.full(len(X), 150.0),
        m1_fn=lambda X: 150.0 + 40.0 * np.clip(X["x1"].values, -3, 3),
        description="p1=sigmoid(0.5*x1), m1=150+40*clip(x1,-3,3) | correlated channels",
    ),
]


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def make_gen_config(scenario: Scenario, n: int) -> V2GeneratorConfig:
    """Build a V2GeneratorConfig for one scenario x sample size."""
    return V2GeneratorConfig(
        n_visitors=n,
        feature_sampler=COPULA,
        metric_mode=MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=scenario.p0_fn),
            p1_surface=SurfaceConfig(fn=scenario.p1_fn),
            m0_surface=SurfaceConfig(fn=scenario.m0_fn),
            m1_surface=SurfaceConfig(fn=scenario.m1_fn),
            sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), SIGMA)),
            sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), SIGMA)),
        ),
        assignment=ASSIGNMENT,
        seed=SEED,
        experiment_id=f"validate-{scenario.name.lower().replace(' ', '-')}",
    )


def make_proto_config(n: int) -> HurdleProtoConfig:
    """Build model config -- more MCMC iterations for larger samples."""
    return HurdleProtoConfig(
        num_trees_mu=50,
        num_trees_tau=25,
        num_gfr=5,
        num_mcmc=50 if n >= 10_000 else 30,
        max_depth=4,
        min_samples_leaf=10,
        random_seed=SEED,
    )


# ---------------------------------------------------------------------------
# Run one scenario x sample-size
# ---------------------------------------------------------------------------


def run_scenario(scenario: Scenario, n: int) -> dict:
    """Run one scenario x sample-size and print planted-vs-recovered table."""
    gen_config = make_gen_config(scenario, n)
    proto_config = make_proto_config(n)

    # --- Generate data ---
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

    # --- True surfaces ---
    features_df = all_visitors[["x1", "x2"]]
    p0 = scenario.p0_fn(features_df)
    p1 = scenario.p1_fn(features_df)
    m0 = scenario.m0_fn(features_df)
    m1 = scenario.m1_fn(features_df)

    # True RPV decomposition: identity (p1-p0)*m0 + p1*(m1-m0) = p1*m1 - p0*m0
    true_conv_comp = (p1 - p0) * m0
    true_aov_comp = p1 * (m1 - m0)
    true_rpv = p1 * m1 - p0 * m0

    # --- Fit model ---
    print(
        f"  Fitting ({proto_config.num_trees_mu}+{proto_config.num_trees_tau} trees, "
        f"{proto_config.num_mcmc} MCMC)...",
        end="",
        flush=True,
    )
    start = time.time()
    result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, proto_config)
    elapsed = time.time() - start
    print(f" {elapsed:.0f}s")

    # --- Estimated decomposition ---
    # conversion_cates is on probability scale; multiply by m0 (known surface)
    # to get the revenue-scale conversion component.
    est_conv_comp = result.conversion_cates * m0
    est_aov_comp = result.rpv_cates - est_conv_comp

    # --- Groups (x1+/- x x2+/-) ---
    x1_vals = features_df["x1"].values
    x2_vals = features_df["x2"].values
    groups = np.array([
        f"x1{'+' if v1 >= 0 else '-'}/x2{'+' if v2 >= 0 else '-'}"
        for v1, v2 in zip(x1_vals, x2_vals)
    ])

    # --- Recovery metrics ---
    recovery = evaluate_group_recovery(result.rpv_cates, true_rpv, groups)
    visitor_rmse = float(np.sqrt(np.mean((result.rpv_cates - true_rpv) ** 2)))
    group_errors = np.array([
        recovery.group_mean_estimated[g] - recovery.group_mean_true[g]
        for g in recovery.group_names
    ])
    group_rmse = float(np.sqrt(np.mean(group_errors ** 2)))
    n_sign = sum(
        1 for g in recovery.group_names
        if (recovery.group_mean_estimated[g] > 0) == (recovery.group_mean_true[g] > 0)
        or abs(recovery.group_mean_true[g]) < 0.01
    )
    sigma2_mean = float(result.sigma2_samples.mean())

    # --- Print planted-vs-recovered table ---
    print(f"\n=== {scenario.name}, n={n:,} ===")
    print(f"Planted: {scenario.description}")
    print()
    hdr = (
        f"{'Group':<12}| {'Conv Comp (true/est)':>22} | "
        f"{'AOV Comp (true/est)':>22} | {'RPV CATE (true/est)':>22}"
    )
    print(hdr)
    print("-" * len(hdr))
    for g in sorted(recovery.group_names):
        mask = np.array([str(x) == g for x in groups])
        tc = float(true_conv_comp[mask].mean())
        ec = float(est_conv_comp[mask].mean())
        ta = float(true_aov_comp[mask].mean())
        ea = float(est_aov_comp[mask].mean())
        tr = float(true_rpv[mask].mean())
        er = float(result.rpv_cates[mask].mean())
        print(
            f"{g:<12}| {tc:>9.1f} / {ec:>9.1f} | "
            f"{ta:>9.1f} / {ea:>9.1f} | {tr:>9.1f} / {er:>9.1f}"
        )

    print(
        f"\nGrp RMSE: {group_rmse:.1f} | Vis RMSE: {visitor_rmse:.1f} | "
        f"Rank: {recovery.rank_correlation:.2f} | "
        f"Sign: {n_sign}/{len(recovery.group_names)} | "
        f"sig2: {sigma2_mean:.2f} | {elapsed:.0f}s"
    )

    return {
        "scenario": scenario.name,
        "n": n,
        "group_rmse": group_rmse,
        "visitor_rmse": visitor_rmse,
        "rank": recovery.rank_correlation,
        "sign": f"{n_sign}/{len(recovery.group_names)}",
        "sigma2": sigma2_mean,
        "time_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 86)
    print("  Planted-vs-Recovered Validation -- Hurdle BCF Prototype")
    print("=" * 86)

    results = []
    for scenario in SCENARIOS:
        for n in SAMPLE_SIZES:
            print(f"\n--- {scenario.name}, n={n:,} ---")
            results.append(run_scenario(scenario, n))

    # Cross-scenario summary table
    print(f"\n\n{'=' * 100}")
    print("  Cross-Scenario Summary")
    print(f"{'=' * 100}")
    hdr = (
        f"{'Scenario':<22} | {'n':>7} | {'Grp RMSE':>8} | {'Vis RMSE':>8} | "
        f"{'Rank':>5} | {'Sign':>5} | {'sig2':>5} | {'Time':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r['scenario']:<22} | {r['n']:>7,} | {r['group_rmse']:>8.1f} | "
            f"{r['visitor_rmse']:>8.1f} | {r['rank']:>5.2f} | {r['sign']:>5} | "
            f"{r['sigma2']:>5.2f} | {r['time_s']:>4.0f}s"
        )
    print()


if __name__ == "__main__":
    main()
