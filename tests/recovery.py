"""
Calibration/recovery test harness for pytyche models.

The run_calibration function runs a model over many synthetic datasets and
measures how well it recovers true parameters. It checks:
  - Credible interval coverage at 95% and 80%
  - Mean and max absolute error of point estimates

Usage:

    run_calibration(model_fn, generator_fn, n_runs=20, sample_sizes=[500, 2000, 10000], seed_base=42)
    # Returns: {sample_size: {coverage_95, coverage_80, mean_error, max_error}}
    # Asserts: coverage_95 >= 0.85, mean_error < RECOVERY tolerance

Model function contract:

    model_fn(data: ExperimentData) -> dict with keys:
        estimate    — point estimate of the target parameter
        ci_95_low   — lower bound of 95% credible interval
        ci_95_high  — upper bound of 95% credible interval
        ci_80_low   — lower bound of 80% credible interval
        ci_80_high  — upper bound of 80% credible interval
        true_value  — the known ground truth value (from data.ground_truth)

Generator function contract:

    generator_fn(n: int, seed: int) -> ExperimentData
        Must return an ExperimentData with ground_truth populated.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from pytyche.contracts import ExperimentData
from tests.conftest import RECOVERY


def run_calibration(
    model_fn: Callable[[ExperimentData], dict[str, Any]],
    generator_fn: Callable[[int, int], ExperimentData],
    n_runs: int = 20,
    sample_sizes: list[int] | None = None,
    seed_base: int = 42,
) -> dict[int, dict[str, float]]:
    """
    Run a calibration sweep over multiple sample sizes and seeds.

    For each (sample_size, run_index) pair, generates a synthetic dataset using
    generator_fn(n=sample_size, seed=seed_base + run_index), runs model_fn on it,
    and records whether the true value falls within the credible intervals.

    Args:
        model_fn:      Function mapping ExperimentData to a result dict.
                       Must return: estimate, ci_95_low, ci_95_high,
                       ci_80_low, ci_80_high, true_value.
        generator_fn:  Function(n, seed) -> ExperimentData with ground_truth set.
        n_runs:        Number of synthetic datasets per sample size. Default: 20.
        sample_sizes:  List of sample sizes to sweep. Default: [500, 2000, 10000].
        seed_base:     Starting seed; run i uses seed_base + i. Default: 42.

    Returns:
        Dict mapping each sample_size to a metrics dict:
            coverage_95  — fraction of runs where true value fell in 95% CI
            coverage_80  — fraction of runs where true value fell in 80% CI
            mean_error   — mean absolute error of point estimates
            max_error    — max absolute error of point estimates

    Raises:
        AssertionError: If coverage_95 < 0.85 for any sample size.
        AssertionError: If mean_error >= RECOVERY tolerance for any sample size.
    """
    if sample_sizes is None:
        sample_sizes = [500, 2000, 10000]

    results: dict[int, dict[str, float]] = {}

    for n in sample_sizes:
        covered_95 = 0
        covered_80 = 0
        errors: list[float] = []

        for run_idx in range(n_runs):
            seed = seed_base + run_idx
            data = generator_fn(n, seed)
            output = model_fn(data)

            true_value: float = float(output["true_value"])
            estimate: float = float(output["estimate"])
            ci_95_low: float = float(output["ci_95_low"])
            ci_95_high: float = float(output["ci_95_high"])
            ci_80_low: float = float(output["ci_80_low"])
            ci_80_high: float = float(output["ci_80_high"])

            if ci_95_low <= true_value <= ci_95_high:
                covered_95 += 1
            if ci_80_low <= true_value <= ci_80_high:
                covered_80 += 1

            errors.append(abs(estimate - true_value))

        coverage_95 = covered_95 / n_runs
        coverage_80 = covered_80 / n_runs
        mean_error = float(np.mean(errors))
        max_error = float(np.max(errors))

        results[n] = {
            "coverage_95": coverage_95,
            "coverage_80": coverage_80,
            "mean_error": mean_error,
            "max_error": max_error,
        }

        assert coverage_95 >= 0.85, (
            f"Coverage failure at n={n}: coverage_95={coverage_95:.3f} < 0.85"
        )
        assert mean_error < RECOVERY, (
            f"Recovery failure at n={n}: mean_error={mean_error:.4f} >= RECOVERY={RECOVERY}"
        )

    return results
