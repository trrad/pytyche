"""
Synthetic data generators for pytyche tests.

Every generated dataset carries ground truth metadata via ExperimentData.ground_truth.
Generators use numpy.random.default_rng(seed) for reproducibility.

Usage:
    make_binary_experiment(n_control, n_treat, p_control, p_treat, seed) -> ExperimentData
    make_revenue_experiment(n, conv_rate, aov_median, aov_sigma, seed, noise) -> ExperimentData
    make_hte_experiment(n, base_effect, hte_feature, hte_map, seed) -> ExperimentData
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from pytyche.contracts import ExperimentData, VariantData

NoiseLevel = Literal["clean", "realistic", "noisy"]

# Noise tier parameters: (measurement_error_pct, outlier_pct)
_NOISE_PARAMS: dict[str, tuple[float, float]] = {
    "clean": (0.0, 0.0),
    "realistic": (0.05, 0.02),
    "noisy": (0.15, 0.05),
}


def _make_visitors_df(
    n: int,
    experiment_id: str,
    variant_name: str,
    converted: np.ndarray,
    revenue: np.ndarray,
    extra_cols: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Build a visitor DataFrame with all required columns."""
    data: dict[str, object] = {
        "visitor_id": [f"{variant_name}-v{i}" for i in range(n)],
        "experiment_id": experiment_id,
        "variant": variant_name,
        "converted": converted.astype(int),
        "revenue": revenue.astype(float),
        "orders_count": converted.astype(int),  # 1 order if converted, else 0
        "sessions_count": np.ones(n, dtype=int),
    }
    if extra_cols:
        data.update(extra_cols)
    return pd.DataFrame(data)


def _make_variant(
    name: str,
    experiment_id: str,
    converted: np.ndarray,
    revenue: np.ndarray,
    extra_cols: dict[str, np.ndarray] | None = None,
) -> VariantData:
    """Construct a VariantData from raw arrays."""
    n = len(converted)
    visitors = _make_visitors_df(n, experiment_id, name, converted, revenue, extra_cols)
    return VariantData(
        name=name,
        visitors=visitors,
        n_visitors=n,
        n_conversions=int(converted.sum()),
        total_revenue=float(revenue.sum()),
    )


def make_binary_experiment(
    n_control: int,
    n_treat: int,
    p_control: float,
    p_treat: float,
    seed: int,
) -> ExperimentData:
    """
    Generate a binary conversion experiment (no revenue).

    Args:
        n_control: Number of visitors in the control group.
        n_treat: Number of visitors in the treatment group.
        p_control: True conversion probability for control.
        p_treat: True conversion probability for treatment.
        seed: RNG seed for reproducibility.

    Returns:
        ExperimentData with ground_truth: {p_control, p_treat, true_lift}.
    """
    rng = np.random.default_rng(seed)
    experiment_id = f"binary-exp-seed{seed}"

    ctrl_converted = rng.binomial(1, p_control, size=n_control)
    ctrl_revenue = np.zeros(n_control)

    treat_converted = rng.binomial(1, p_treat, size=n_treat)
    treat_revenue = np.zeros(n_treat)

    control = _make_variant("control", experiment_id, ctrl_converted, ctrl_revenue)
    treatment = _make_variant("treatment", experiment_id, treat_converted, treat_revenue)

    ground_truth = {
        "p_control": p_control,
        "p_treat": p_treat,
        "true_lift": p_treat - p_control,
    }

    return ExperimentData(
        experiment_id=experiment_id,
        metric="conversion_rate",
        variants=[control, treatment],
        ground_truth=ground_truth,
    )


def make_revenue_experiment(
    n: int,
    conv_rate: float,
    aov_median: float,
    aov_sigma: float,
    seed: int,
    noise: NoiseLevel = "clean",
) -> ExperimentData:
    """
    Generate a revenue experiment using a hurdle model (Bernoulli × LogNormal).

    The total n visitors are split evenly between control and treatment.
    Both variants share the same conv_rate and AOV parameters (no planted lift).

    Noise tiers:
        clean     — no measurement error, no outliers
        realistic — 5% measurement error, 2% outliers
        noisy     — 15% measurement error, 5% outliers

    Args:
        n: Total number of visitors (split evenly between control and treatment).
        conv_rate: Conversion probability (applied to both variants).
        aov_median: Median of the log-normal AOV distribution.
        aov_sigma: Sigma (log-scale std dev) of the log-normal distribution.
        seed: RNG seed for reproducibility.
        noise: Noise tier — 'clean', 'realistic', or 'noisy'.

    Returns:
        ExperimentData with ground_truth: {conv_rate, aov_median, aov_sigma, true_rpv}.
    """
    if noise not in _NOISE_PARAMS:
        raise ValueError(f"Unknown noise tier {noise!r}. Expected one of {list(_NOISE_PARAMS)}")

    rng = np.random.default_rng(seed)
    experiment_id = f"revenue-exp-seed{seed}-noise{noise}"

    # mu for log-normal where median = aov_median
    mu = np.log(aov_median)
    # true RPV = conv_rate × E[lognormal] = conv_rate × exp(mu + sigma²/2)
    true_rpv = conv_rate * np.exp(mu + aov_sigma**2 / 2)

    n_control = n // 2
    n_treat = n - n_control

    measurement_error_pct, outlier_pct = _NOISE_PARAMS[noise]

    def generate_variant(n_visitors: int, variant_rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        converted = variant_rng.binomial(1, conv_rate, size=n_visitors)
        revenue = np.zeros(n_visitors, dtype=float)
        n_conv = int(converted.sum())
        if n_conv > 0:
            conv_idx = np.where(converted == 1)[0]
            raw_revenue = variant_rng.lognormal(mean=mu, sigma=aov_sigma, size=n_conv)

            if measurement_error_pct > 0:
                error = variant_rng.normal(0, measurement_error_pct * raw_revenue)
                raw_revenue = np.abs(raw_revenue + error)

            if outlier_pct > 0:
                n_outliers = max(1, int(n_conv * outlier_pct))
                outlier_idx = variant_rng.choice(n_conv, size=n_outliers, replace=False)
                raw_revenue[outlier_idx] *= variant_rng.uniform(5, 20, size=n_outliers)

            revenue[conv_idx] = raw_revenue

        return converted, revenue

    ctrl_rng = np.random.default_rng(rng.integers(0, 2**32))
    treat_rng = np.random.default_rng(rng.integers(0, 2**32))

    ctrl_converted, ctrl_revenue = generate_variant(n_control, ctrl_rng)
    treat_converted, treat_revenue = generate_variant(n_treat, treat_rng)

    control = _make_variant("control", experiment_id, ctrl_converted, ctrl_revenue)
    treatment = _make_variant("treatment", experiment_id, treat_converted, treat_revenue)

    ground_truth = {
        "conv_rate": conv_rate,
        "aov_median": aov_median,
        "aov_sigma": aov_sigma,
        "true_rpv": true_rpv,
    }

    return ExperimentData(
        experiment_id=experiment_id,
        metric="revenue_per_visitor",
        variants=[control, treatment],
        ground_truth=ground_truth,
    )


def make_hte_experiment(
    n: int,
    base_effect: float,
    hte_feature: str,
    hte_map: dict[str, float],
    seed: int,
) -> ExperimentData:
    """
    Generate an experiment with heterogeneous treatment effects (HTE).

    The feature segments are distributed evenly across visitors. Each segment
    receives a planted treatment effect equal to hte_map[segment_value].
    The base conversion rate for control is 0.10; the treatment adds the
    segment-specific effect on top.

    Args:
        n: Total number of visitors (split evenly between control and treatment).
        base_effect: Overall average treatment effect (used in ground_truth).
        hte_feature: Column name for the feature with heterogeneous effects.
        hte_map: Mapping of feature value -> treatment effect (lift in conversion rate).
        seed: RNG seed for reproducibility.

    Returns:
        ExperimentData with ground_truth: {base_effect, segment_effects: {value: effect}}.
    """
    rng = np.random.default_rng(seed)
    experiment_id = f"hte-exp-seed{seed}"

    n_control = n // 2
    n_treat = n - n_control

    feature_values = list(hte_map.keys())
    n_segments = len(feature_values)
    base_conv_rate = 0.10

    def generate_variant(
        n_visitors: int,
        apply_treatment: bool,
        variant_rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Assign feature values in round-robin order for balanced segments
        segment_indices = np.arange(n_visitors) % n_segments
        feature_array = np.array([feature_values[i] for i in segment_indices])

        converted = np.zeros(n_visitors, dtype=int)
        for seg_idx, seg_value in enumerate(feature_values):
            mask = segment_indices == seg_idx
            n_seg = int(mask.sum())
            if apply_treatment:
                p = base_conv_rate + hte_map[seg_value]
            else:
                p = base_conv_rate
            p = float(np.clip(p, 0.0, 1.0))
            converted[mask] = variant_rng.binomial(1, p, size=n_seg)

        revenue = np.zeros(n_visitors, dtype=float)
        return converted, revenue, feature_array

    ctrl_rng = np.random.default_rng(rng.integers(0, 2**32))
    treat_rng = np.random.default_rng(rng.integers(0, 2**32))

    ctrl_conv, ctrl_rev, ctrl_feat = generate_variant(n_control, False, ctrl_rng)
    treat_conv, treat_rev, treat_feat = generate_variant(n_treat, True, treat_rng)

    control = _make_variant(
        "control",
        experiment_id,
        ctrl_conv,
        ctrl_rev,
        extra_cols={hte_feature: ctrl_feat},
    )
    treatment = _make_variant(
        "treatment",
        experiment_id,
        treat_conv,
        treat_rev,
        extra_cols={hte_feature: treat_feat},
    )

    ground_truth = {
        "base_effect": base_effect,
        "segment_effects": dict(hte_map),
    }

    return ExperimentData(
        experiment_id=experiment_id,
        metric="conversion_rate",
        variants=[control, treatment],
        ground_truth=ground_truth,
    )
