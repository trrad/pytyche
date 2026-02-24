"""
Statistical core for simulation (Layer 1).

Provides low-level statistical primitives: probability distributions,
sampling utilities, and random number generation used by higher layers.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

from pytyche.contracts import ExperimentData, VariantData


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
        "orders_count": converted.astype(int),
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


def generate_segment_experiment(
    n_visitors: int,
    segments: dict[str, dict],
    metric: str = "conversion_rate",
    seed: int = 42,
    experiment_id: str = "sim-exp",
) -> ExperimentData:
    """Generate segment-aware experiment data with known ground truth."""
    _VALID_METRICS = ("conversion_rate", "revenue_per_visitor")
    if metric not in _VALID_METRICS:
        raise ValueError(f"Unknown metric {metric!r}. Expected one of {_VALID_METRICS}")

    rng = np.random.default_rng(seed)

    n_control = n_visitors // 2
    n_treat = n_visitors - n_control

    seg_names = list(segments.keys())
    pcts = np.array([segments[s]["pct"] for s in seg_names])
    # Normalise weights in case they don't sum to exactly 1.0
    pcts = pcts / pcts.sum()

    # Assign segments using a dedicated child RNG
    seg_rng = np.random.default_rng(rng.integers(0, 2**32))
    ctrl_segments = seg_rng.choice(seg_names, size=n_control, p=pcts)
    treat_segments = seg_rng.choice(seg_names, size=n_treat, p=pcts)

    # Pre-generate per-variant, per-segment seeds so the root RNG stream is
    # consumed identically regardless of whether a segment has zero visitors.
    ctrl_seg_seeds = {s: int(rng.integers(0, 2**32)) for s in seg_names}
    treat_seg_seeds = {s: int(rng.integers(0, 2**32)) for s in seg_names}

    def _generate_conversions_and_revenue(
        variant_segments: np.ndarray,
        apply_treatment: bool,
        variant_seg_seeds: dict[str, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(variant_segments)
        converted = np.zeros(n, dtype=int)
        revenue = np.zeros(n, dtype=float)

        for seg_name in seg_names:
            cfg = segments[seg_name]
            mask = variant_segments == seg_name
            n_seg = int(mask.sum())
            if n_seg == 0:
                continue

            # Independent RNG per variant+segment for draw isolation.
            seg_rng_local = np.random.default_rng(variant_seg_seeds[seg_name])

            if apply_treatment:
                p = float(np.clip(cfg["base_conv"] + cfg["treatment_effect"], 0.0, 1.0))
            else:
                p = float(cfg["base_conv"])

            seg_converted = seg_rng_local.binomial(1, p, size=n_seg)
            converted[mask] = seg_converted

            if metric == "revenue_per_visitor":
                aov_mu = cfg["aov_mu"]
                aov_sigma = cfg["aov_sigma"]
                n_conv = int(seg_converted.sum())
                if n_conv > 0:
                    seg_revenue = np.zeros(n_seg, dtype=float)
                    conv_idx = np.where(seg_converted == 1)[0]
                    seg_revenue[conv_idx] = seg_rng_local.lognormal(
                        mean=aov_mu, sigma=aov_sigma, size=n_conv
                    )
                    # Map back into the full revenue array
                    full_indices = np.where(mask)[0]
                    revenue[full_indices] = seg_revenue

        return converted, revenue

    ctrl_converted, ctrl_revenue = _generate_conversions_and_revenue(
        ctrl_segments, False, ctrl_seg_seeds
    )
    treat_converted, treat_revenue = _generate_conversions_and_revenue(
        treat_segments, True, treat_seg_seeds
    )

    control = _make_variant(
        "control",
        experiment_id,
        ctrl_converted,
        ctrl_revenue,
        extra_cols={"segment": ctrl_segments},
    )
    treatment = _make_variant(
        "treatment",
        experiment_id,
        treat_converted,
        treat_revenue,
        extra_cols={"segment": treat_segments},
    )

    # Build ground truth
    segment_effects = {s: segments[s]["treatment_effect"] for s in seg_names}
    ground_truth: dict = {"segment_effects": segment_effects}

    if metric == "revenue_per_visitor":
        segment_rpv: dict = {}
        for seg_name in seg_names:
            cfg = segments[seg_name]
            aov_mu = cfg["aov_mu"]
            aov_sigma = cfg["aov_sigma"]
            e_lognormal = math.exp(aov_mu + aov_sigma ** 2 / 2)
            ctrl_rpv = cfg["base_conv"] * e_lognormal
            treat_conv = float(np.clip(cfg["base_conv"] + cfg["treatment_effect"], 0.0, 1.0))
            treat_rpv = treat_conv * e_lognormal
            segment_rpv[seg_name] = {"control": ctrl_rpv, "treatment": treat_rpv}
        ground_truth["segment_rpv"] = segment_rpv

    return ExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=[control, treatment],
        ground_truth=ground_truth,
    )


def generate_custom_hte_experiment(
    n_visitors: int,
    base_conv: float,
    effect_fn: Callable,
    feature_config: dict,
    seed: int = 42,
    experiment_id: str = "hte-exp",
) -> ExperimentData:
    """Generate experiment with custom heterogeneous treatment effects."""
    rng = np.random.default_rng(seed)

    n_control = n_visitors // 2
    n_treat = n_visitors - n_control

    feature_names = list(feature_config.keys())

    def _assign_features(n: int) -> dict[str, np.ndarray]:
        """Assign feature values to n visitors according to feature_config."""
        features: dict[str, np.ndarray] = {}
        for fname in feature_names:
            cfg = feature_config[fname]
            values = cfg["values"]
            weights = np.array(cfg["weights"], dtype=float)
            weights = weights / weights.sum()
            features[fname] = rng.choice(values, size=n, p=weights)
        return features

    ctrl_features = _assign_features(n_control)
    treat_features = _assign_features(n_treat)

    # Control: uniform base_conv for all visitors
    ctrl_converted = rng.binomial(1, base_conv, size=n_control)
    ctrl_revenue = np.zeros(n_control, dtype=float)

    # Treatment: per-visitor rate = base_conv + effect_fn(visitor_features)
    treat_converted = np.zeros(n_treat, dtype=int)
    treat_revenue = np.zeros(n_treat, dtype=float)
    for i in range(n_treat):
        visitor_features = {fname: treat_features[fname][i] for fname in feature_names}
        p = float(np.clip(base_conv + effect_fn(visitor_features), 0.0, 1.0))
        treat_converted[i] = rng.binomial(1, p)

    control = _make_variant(
        "control",
        experiment_id,
        ctrl_converted,
        ctrl_revenue,
        extra_cols=ctrl_features,
    )
    treatment = _make_variant(
        "treatment",
        experiment_id,
        treat_converted,
        treat_revenue,
        extra_cols=treat_features,
    )

    ground_truth = {
        "effect_fn": effect_fn,
        "base_conv": base_conv,
    }

    return ExperimentData(
        experiment_id=experiment_id,
        metric="conversion_rate",
        variants=[control, treatment],
        ground_truth=ground_truth,
    )
