"""
Statistical core for simulation (Layer 1).

Provides low-level statistical primitives: probability distributions,
sampling utilities, and random number generation used by higher layers.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable

import numpy as np
import pandas as pd

from pytyche.contracts import ExperimentData, VariantData
from pytyche.models.metrics import get_metric_spec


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
                if apply_treatment:
                    aov_mu += cfg.get("treatment_aov_mu_shift", 0.0)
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
            e_lognormal_ctrl = math.exp(aov_mu + aov_sigma ** 2 / 2)
            ctrl_rpv = cfg["base_conv"] * e_lognormal_ctrl
            treat_aov_mu = aov_mu + cfg.get("treatment_aov_mu_shift", 0.0)
            e_lognormal_treat = math.exp(treat_aov_mu + aov_sigma ** 2 / 2)
            treat_conv = float(np.clip(cfg["base_conv"] + cfg["treatment_effect"], 0.0, 1.0))
            treat_rpv = treat_conv * e_lognormal_treat
            segment_rpv[seg_name] = {"control": ctrl_rpv, "treatment": treat_rpv}
        ground_truth["segment_rpv"] = segment_rpv
        # Weighted RPV lift across segments (pcts already normalized at L81)
        truth_lift = sum(
            float(pcts[i]) * (segment_rpv[seg_names[i]]["treatment"] - segment_rpv[seg_names[i]]["control"])
            for i in range(len(seg_names))
        )
    else:
        # Conversion-rate metric: weighted clipped conversion effect across segments
        truth_lift = sum(
            float(pcts[i]) * (
                float(np.clip(
                    segments[seg_names[i]]["base_conv"] + segments[seg_names[i]]["treatment_effect"],
                    0.0, 1.0
                )) - segments[seg_names[i]]["base_conv"]
            )
            for i in range(len(seg_names))
        )

    ground_truth["truth_lift"] = truth_lift

    metric_spec = get_metric_spec(metric)

    if metric == "conversion_rate":
        # For conversion_rate, truth_lift is the weighted conv effect
        effect_components = {"conv_effect": truth_lift}
    elif metric == "revenue_per_visitor":
        # Weighted conv effect across segments
        weighted_conv_effect = sum(
            float(pcts[i]) * (
                float(np.clip(
                    segments[seg_names[i]]["base_conv"] + segments[seg_names[i]]["treatment_effect"],
                    0.0, 1.0
                )) - segments[seg_names[i]]["base_conv"]
            )
            for i in range(len(seg_names))
        )
        # Weighted AOV mu shift across segments
        weighted_aov_effect = sum(
            float(pcts[i]) * segments[seg_names[i]].get("treatment_aov_mu_shift", 0.0)
            for i in range(len(seg_names))
        )
        effect_components = {"conv_effect": weighted_conv_effect, "aov_effect": weighted_aov_effect}
    else:
        raise ValueError(f"Cannot build effect_components for unknown metric {metric!r}")

    ground_truth["effect"] = truth_lift
    ground_truth["metric_id"] = metric
    ground_truth["metric_family"] = metric_spec.metric_family
    ground_truth["effect_components"] = effect_components

    return ExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=[control, treatment],
        ground_truth=ground_truth,
    )


def generate_causalml_experiment(
    n_visitors: int = 5000,
    seed: int = 42,
    experiment_id: str = "causalml-exp",
) -> ExperimentData:
    """Generate experiment data using causalml's synthetic uplift classification dataset.

    Requires the optional ``causalml`` package. Uses
    ``causalml.dataset.make_uplift_classification`` to generate a feature matrix
    with per-observation true treatment effects.

    The dataset is configured with both positive and negative uplift features to
    produce a realistic mix of positive, neutral, and negative individual treatment
    effects (ITE). This ensures oracle dominance holds: routing visitors with
    true_effect > 0 to treatment outperforms both treat-all and treat-none policies.

    Parameters
    ----------
    n_visitors:
        Total number of visitors, split evenly between control and treatment.
        Must be even; causalml generates n_visitors // 2 samples per arm.
    seed:
        Random seed passed to ``make_uplift_classification`` for reproducibility.
    experiment_id:
        Identifier stored on the returned ``ExperimentData``.

    Returns
    -------
    ExperimentData
        Experiment with two variants ("control" and "treatment"). Feature columns
        from causalml (``x*``) are stored as extra columns in each variant's
        visitors DataFrame. Ground truth contains:
        - ``true_effect``: numpy array of per-observation true treatment effects
          from the treatment variant (values: -1, 0, 1).
        - ``source``: ``"causalml"``.

    Raises
    ------
    ValueError
        If ``n_visitors`` is odd.
    ImportError
        If ``causalml`` is not installed.
    """
    if n_visitors % 2 != 0:
        raise ValueError("n_visitors must be even (split evenly between control and treatment)")

    try:
        from causalml.dataset import make_uplift_classification
    except ImportError:
        raise ImportError(
            "causalml is required for generate_causalml_experiment(). "
            "Install it with: pip install pytyche[causalml]"
        )

    n_per_arm = n_visitors // 2

    df, x_names = make_uplift_classification(
        n_samples=n_per_arm,
        treatment_name=["control", "treatment"],
        y_name="conversion",
        n_classification_features=10,
        n_classification_informative=5,
        n_uplift_increase_dict={"treatment": 2},
        n_uplift_decrease_dict={"treatment": 5},
        delta_uplift_increase_dict={"treatment": 0.3},
        delta_uplift_decrease_dict={"treatment": 0.3},
        n_uplift_increase_mix_informative_dict={"treatment": 1},
        n_uplift_decrease_mix_informative_dict={"treatment": 2},
        positive_class_proportion=0.5,
        random_seed=seed,
    )

    ctrl_df = df[df["treatment_group_key"] == "control"].reset_index(drop=True)
    treat_df = df[df["treatment_group_key"] == "treatment"].reset_index(drop=True)

    ctrl_converted = ctrl_df["conversion"].to_numpy(dtype=int)
    ctrl_revenue = np.zeros(len(ctrl_df), dtype=float)
    ctrl_extra: dict[str, np.ndarray] = {
        col: ctrl_df[col].to_numpy() for col in x_names
    }

    treat_converted = treat_df["conversion"].to_numpy(dtype=int)
    treat_revenue = np.zeros(len(treat_df), dtype=float)
    treat_extra: dict[str, np.ndarray] = {
        col: treat_df[col].to_numpy() for col in x_names
    }

    control = _make_variant("control", experiment_id, ctrl_converted, ctrl_revenue, ctrl_extra)
    treatment = _make_variant(
        "treatment", experiment_id, treat_converted, treat_revenue, treat_extra
    )

    true_effect = treat_df["treatment_effect"].to_numpy()
    metric_spec = get_metric_spec("conversion_rate")
    effect = float(np.mean(true_effect))

    ground_truth: dict = {
        "true_effect": true_effect,
        "source": "causalml",
        # Calibration-contract fields
        "effect": effect,
        "metric_id": "conversion_rate",
        "metric_family": metric_spec.metric_family,
        "effect_components": {"conv_effect": effect},
    }

    return ExperimentData(
        experiment_id=experiment_id,
        metric="conversion_rate",
        variants=[control, treatment],
        ground_truth=ground_truth,
    )


def _validate_feature_labels(feature_config: dict) -> None:
    """Validate label maps in feature_config entries.

    Called when any feature_config entry has a ``labels`` key. Raises
    ``ValueError`` on any of:

    1. Label keys don't exactly match the ``values`` set (extra or missing).
    2. Any label value is not a string.
    3. Duplicate label strings within a single feature.
    """
    for fname, cfg in feature_config.items():
        if "labels" not in cfg:
            continue
        labels = cfg["labels"]
        if labels is None:
            raise ValueError(
                f"Feature '{fname}': labels must be a mapping of value->label, got None"
            )
        if not isinstance(labels, dict):
            raise ValueError(
                f"Feature '{fname}': labels must be a mapping, got {type(labels).__name__}"
            )

        values_set = set(cfg["values"])
        label_keys = set(labels.keys())

        # 1. Keys must exactly match values
        extra = label_keys - values_set
        missing = values_set - label_keys
        if extra or missing:
            parts = []
            if extra:
                parts.append(f"extra label keys {extra}")
            if missing:
                parts.append(f"missing label keys {missing}")
            raise ValueError(
                f"Feature '{fname}': label map mismatch — {', '.join(parts)}"
            )

        # 2. All values must be strings
        for val, label in labels.items():
            if not isinstance(label, str):
                raise ValueError(
                    f"Feature '{fname}': label for value {val!r} must be a string, "
                    f"got {type(label).__name__}"
                )

        # 3. No duplicate labels
        seen: set[str] = set()
        for val, label in labels.items():
            if label in seen:
                raise ValueError(
                    f"Feature '{fname}': duplicate label {label!r}"
                )
            seen.add(label)


def generate_custom_hte_experiment(
    n_visitors: int,
    base_conv: float,
    feature_config: dict,
    conv_effect_fn: Callable,
    aov_effect_fn: Callable | None = None,
    base_aov_mu: float | None = None,
    base_aov_sigma: float | None = None,
    metric: str = "conversion_rate",
    seed: int = 42,
    experiment_id: str = "hte-exp",
) -> ExperimentData:
    """Generate experiment with custom heterogeneous treatment effects.

    Parameters
    ----------
    n_visitors:
        Total number of visitors (split evenly between control and treatment).
    base_conv:
        Baseline conversion rate for control visitors.
    feature_config:
        Mapping of feature name to ``{"values": [...], "weights": [...]}``.
    conv_effect_fn:
        Callable ``(features: dict) -> float`` returning the per-visitor
        conversion rate lift for treatment visitors.
    aov_effect_fn:
        Callable ``(features: dict) -> float`` returning the per-visitor shift
        to the LogNormal mu for treatment converters' AOV. Only used when
        ``metric="revenue_per_visitor"``.
    base_aov_mu:
        Mean parameter (log-scale) of the LogNormal AOV distribution. Required
        when ``metric="revenue_per_visitor"``.
    base_aov_sigma:
        Sigma parameter of the LogNormal AOV distribution. Required when
        ``metric="revenue_per_visitor"``.
    metric:
        ``"conversion_rate"`` (default) or ``"revenue_per_visitor"``.
    seed:
        Random seed for reproducibility.
    experiment_id:
        Identifier stored on the returned ``ExperimentData``.
    """
    _VALID_METRICS = ("conversion_rate", "revenue_per_visitor")
    if metric not in _VALID_METRICS:
        raise ValueError(f"Unknown metric {metric!r}. Expected one of {_VALID_METRICS}")

    if metric == "revenue_per_visitor":
        if base_aov_mu is None or base_aov_sigma is None:
            raise ValueError(
                "base_aov_mu and base_aov_sigma are required when metric='revenue_per_visitor'"
            )
        if aov_effect_fn is None:
            raise ValueError(
                "aov_effect_fn is required when metric='revenue_per_visitor'"
            )

    # Validate label maps (fail-closed) before any data generation.
    has_labels = any("labels" in cfg for cfg in feature_config.values())
    if has_labels:
        _validate_feature_labels(feature_config)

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

    # Control: uniform base_conv for all visitors; revenue from LogNormal if RPV metric.
    ctrl_converted = rng.binomial(1, base_conv, size=n_control)
    ctrl_revenue = np.zeros(n_control, dtype=float)

    if metric == "revenue_per_visitor":
        for i in range(n_control):
            if ctrl_converted[i]:
                ctrl_revenue[i] = rng.lognormal(mean=base_aov_mu, sigma=base_aov_sigma)

    # Treatment: per-visitor conversion rate = base_conv + conv_effect_fn(features).
    # For RPV metric, converters also get AOV from LogNormal(base_aov_mu + aov_effect, sigma).
    treat_converted = np.zeros(n_treat, dtype=int)
    treat_revenue = np.zeros(n_treat, dtype=float)
    for i in range(n_treat):
        visitor_features = {fname: treat_features[fname][i] for fname in feature_names}
        p = float(np.clip(base_conv + conv_effect_fn(visitor_features), 0.0, 1.0))
        treat_converted[i] = rng.binomial(1, p)
        if metric == "revenue_per_visitor" and treat_converted[i]:
            aov_mu_shift = aov_effect_fn(visitor_features)
            treat_revenue[i] = rng.lognormal(
                mean=base_aov_mu + aov_mu_shift, sigma=base_aov_sigma
            )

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

    # Build weighted feature combos for truth computation.
    # Handles feature_config={} as one empty combo with weight 1.0.
    if feature_names:
        feature_items: list[list[tuple]] = []
        for fname in feature_names:
            cfg = feature_config[fname]
            vals = cfg["values"]
            raw_wts = cfg.get("weights")
            if raw_wts is None:
                raw_wts = [1.0 / len(vals)] * len(vals)
            # Normalize weights (match generation-side normalization)
            total = sum(raw_wts)
            wts = [w / total for w in raw_wts]
            feature_items.append(list(zip(vals, wts)))
        feature_combos = list(itertools.product(*feature_items))
    else:
        # Empty feature config: single combo, weight 1.0
        feature_combos = [()]

    # Build ground truth: compute weighted-expectation numeric scalars.
    # When labels are configured, also accumulate per-feature-value effects.
    truth_conv_effect = 0.0
    truth_aov_effect = 0.0
    truth_treatment_outcome = 0.0

    # Per-feature-value effect accumulators: {fname: {val: {ce_sum, ae_sum, weight_sum}}}
    _group_effects: dict[str, dict] = {}
    if has_labels:
        for fname in feature_names:
            cfg = feature_config[fname]
            if "labels" in cfg:
                _group_effects[fname] = {
                    val: {"ce_sum": 0.0, "ae_sum": 0.0, "weight_sum": 0.0}
                    for val in cfg["values"]
                }

    for combo in feature_combos:
        features = {fname: vw[0] for fname, vw in zip(feature_names, combo)}
        joint_weight = math.prod(vw[1] for vw in combo) if combo else 1.0

        ce = float(conv_effect_fn(features))
        clipped_ce = float(np.clip(base_conv + ce, 0.0, 1.0)) - base_conv
        truth_conv_effect += joint_weight * clipped_ce

        ae = float(aov_effect_fn(features)) if aov_effect_fn is not None else 0.0
        truth_aov_effect += joint_weight * ae

        if metric == "revenue_per_visitor":
            treat_p = float(np.clip(base_conv + ce, 0.0, 1.0))
            treat_severity = math.exp(base_aov_mu + ae + base_aov_sigma ** 2 / 2)
            truth_treatment_outcome += joint_weight * treat_p * treat_severity

        # Accumulate per-feature-value effects for labeled features.
        for fname in _group_effects:
            val = features[fname]
            acc = _group_effects[fname][val]
            acc["ce_sum"] += joint_weight * clipped_ce
            acc["ae_sum"] += joint_weight * ae
            acc["weight_sum"] += joint_weight

    if metric == "revenue_per_visitor":
        ctrl_severity = math.exp(base_aov_mu + base_aov_sigma ** 2 / 2)
        control_outcome = base_conv * ctrl_severity
        truth_lift = truth_treatment_outcome - control_outcome
    else:
        truth_lift = truth_conv_effect

    # Build semantic label metadata (None when no labels configured).
    if has_labels:
        feature_value_labels: dict | None = {
            fname: dict(feature_config[fname]["labels"])
            for fname in _group_effects
        }
        expected_effects_by_feature_value: dict | None = {
            fname: {
                val: {
                    "conv_effect": (
                        acc["ce_sum"] / acc["weight_sum"]
                        if acc["weight_sum"] > 0.0
                        else 0.0
                    ),
                    "aov_effect": (
                        acc["ae_sum"] / acc["weight_sum"]
                        if acc["weight_sum"] > 0.0
                        else 0.0
                    ),
                }
                for val, acc in vals.items()
            }
            for fname, vals in _group_effects.items()
        }
    else:
        feature_value_labels = None
        expected_effects_by_feature_value = None

    metric_spec = get_metric_spec(metric)

    if metric == "conversion_rate":
        effect_components = {"conv_effect": truth_conv_effect}
    elif metric == "revenue_per_visitor":
        effect_components = {"conv_effect": truth_conv_effect, "aov_effect": truth_aov_effect}
    else:
        raise ValueError(f"Cannot build effect_components for unknown metric {metric!r}")

    ground_truth: dict = {
        # Oracle-ready numeric scalars
        "truth_conv_effect": truth_conv_effect,
        "truth_aov_effect": truth_aov_effect,
        "truth_lift": truth_lift,
        # Callable refs (debug/diagnostic only)
        "conv_effect_fn": conv_effect_fn,
        "aov_effect_fn": aov_effect_fn,
        # Base params
        "base_conv": base_conv,
        "base_aov_mu": base_aov_mu,
        "base_aov_sigma": base_aov_sigma,
        # Semantic label metadata (None when no labels configured)
        "feature_value_labels": feature_value_labels,
        "expected_effects_by_feature_value": expected_effects_by_feature_value,
        # Calibration-contract fields
        "effect": truth_lift,
        "metric_id": metric,
        "metric_family": metric_spec.metric_family,
        "effect_components": effect_components,
    }

    return ExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=[control, treatment],
        ground_truth=ground_truth,
    )
