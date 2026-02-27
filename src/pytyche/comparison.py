"""
Posterior sample comparison functions for pytyche.

All functions are pure — they operate on numpy ndarrays of posterior samples
and return scalar statistics or ComparisonResult dataclasses.

Functions:
    expected_loss(samples_a, samples_b) -> tuple[float, float, np.ndarray, np.ndarray]
    probability_positive(samples_a, samples_b) -> float
    probability_better(samples_a, samples_b, threshold) -> float
    probability_harmful(samples_a, samples_b, threshold) -> float
    lift_ci(samples_a, samples_b, ci_level=0.80) -> tuple[float, float, float]
    lift_dollar_ci(samples_a, samples_b, ci_level=0.80) -> tuple[float, float, float]
    compare_variants(...) -> ComparisonResult
"""

from __future__ import annotations

import numpy as np

from pytyche.contracts import ComparisonResult


def expected_loss(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute expected loss for each variant.

    Args:
        samples_a: Posterior samples for variant A (treatment).
        samples_b: Posterior samples for variant B (control).

    Returns:
        ``(loss_a, loss_b, loss_samples_a, loss_samples_b)`` where:
        - ``loss_a`` = E[max(b - a, 0)] — loss of choosing A when B is better
        - ``loss_b`` = E[max(a - b, 0)] — loss of choosing B when A is better
        - ``loss_samples_a`` = per-sample loss values for variant A (length == len(samples_a))
        - ``loss_samples_b`` = per-sample loss values for variant B (length == len(samples_b))

        ``mean(loss_samples_a) == loss_a`` and ``mean(loss_samples_b) == loss_b`` exactly.
    """
    diff = samples_a - samples_b
    loss_samples_a = np.maximum(-diff, 0.0)
    loss_samples_b = np.maximum(diff, 0.0)
    loss_a = float(np.mean(loss_samples_a))
    loss_b = float(np.mean(loss_samples_b))
    return loss_a, loss_b, loss_samples_a, loss_samples_b


def probability_positive(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
) -> float:
    """Compute P(a > b) across posterior samples.

    Args:
        samples_a: Posterior samples for variant A.
        samples_b: Posterior samples for variant B.

    Returns:
        Proportion of samples where A exceeds B.
    """
    return float(np.mean(samples_a > samples_b))


def probability_better(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    threshold: float,
) -> float:
    """P((a - b) / |b| > threshold) — probability A is meaningfully better than B.

    Args:
        samples_a: Posterior samples for variant A (treatment).
        samples_b: Posterior samples for variant B (control).
        threshold: Minimum relative lift to consider meaningful.

    Returns:
        Proportion of samples where the relative lift exceeds *threshold*.
    """
    relative_effect = (samples_a - samples_b) / np.abs(samples_b)
    return float(np.mean(relative_effect > threshold))


def probability_harmful(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    threshold: float,
) -> float:
    """P((a - b) / |b| < -threshold) — probability A is meaningfully worse than B.

    Args:
        samples_a: Posterior samples for variant A (treatment).
        samples_b: Posterior samples for variant B (control).
        threshold: Minimum relative effect magnitude to count as harmful.

    Returns:
        Proportion of samples where the relative lift is below *-threshold*.
    """
    relative_effect = (samples_a - samples_b) / np.abs(samples_b)
    return float(np.mean(relative_effect < -threshold))


def lift_ci(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    ci_level: float = 0.80,
) -> tuple[float, float, float]:
    """Compute the credible interval for relative lift (a - b) / b.

    Args:
        samples_a: Posterior samples for variant A.
        samples_b: Posterior samples for variant B.
        ci_level: Width of the credible interval (default 0.80).

    Returns:
        ``(mean, low, high)`` of relative lift.
    """
    relative_lift = (samples_a - samples_b) / np.abs(samples_b)
    alpha = (1.0 - ci_level) / 2.0
    low = float(np.quantile(relative_lift, alpha))
    high = float(np.quantile(relative_lift, 1.0 - alpha))
    mean = float(np.mean(relative_lift))
    return mean, low, high


def lift_dollar_ci(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    ci_level: float = 0.80,
) -> tuple[float, float, float]:
    """Compute the credible interval for absolute lift (a - b).

    Args:
        samples_a: Posterior samples for variant A.
        samples_b: Posterior samples for variant B.
        ci_level: Width of the credible interval (default 0.80).

    Returns:
        ``(mean, low, high)`` of absolute lift.
    """
    absolute_lift = samples_a - samples_b
    alpha = (1.0 - ci_level) / 2.0
    low = float(np.quantile(absolute_lift, alpha))
    high = float(np.quantile(absolute_lift, 1.0 - alpha))
    mean = float(np.mean(absolute_lift))
    return mean, low, high


def compare_variants(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    name_a: str,
    name_b: str,
    method: str,
    ci_level: float = 0.80,
    min_practical_effect: float = 0.02,
) -> ComparisonResult:
    """Produce a full ComparisonResult from posterior sample arrays.

    Args:
        samples_a: Posterior samples for variant A.
        samples_b: Posterior samples for variant B.
        name_a: Display name for variant A.
        name_b: Display name for variant B.
        method: Comparison method — ``"compare_to_control"`` or ``"best_of_rest"``.
        ci_level: Width of the credible interval (default 0.80).
        min_practical_effect: Minimum relative effect to count as meaningful.

    Returns:
        A populated :class:`~pytyche.contracts.ComparisonResult`.
    """
    loss_a, loss_b, loss_samples_a, loss_samples_b = expected_loss(samples_a, samples_b)
    p_positive = probability_positive(samples_a, samples_b)
    p_better = probability_better(samples_a, samples_b, threshold=min_practical_effect)
    p_harmful = probability_harmful(samples_a, samples_b, threshold=min_practical_effect)
    lift_mean, lift_low, lift_high = lift_ci(samples_a, samples_b, ci_level=ci_level)

    # Relative lift samples
    lift_pct_samples = (samples_a - samples_b) / np.abs(samples_b) * 100.0
    # Absolute lift samples
    lift_dollar_samples = samples_a - samples_b

    return ComparisonResult(
        variant_a=name_a,
        variant_b=name_b,
        method=method,
        probability_positive=p_positive,
        probability_better=p_better,
        probability_harmful=p_harmful,
        expected_loss_a=loss_a,
        expected_loss_b=loss_b,
        expected_loss_samples_a=loss_samples_a,
        expected_loss_samples_b=loss_samples_b,
        lift_ci_low=lift_low,
        lift_ci_high=lift_high,
        lift_pct_samples=lift_pct_samples,
        lift_dollar_samples=lift_dollar_samples,
        lift_ci_level=ci_level,
    )
