"""
Business-sense scenario presets for calibration.

Four pre-built scenario configs covering the decision patterns real operators face:

    NEAR_NULL       — False positive anchor: truth is positive but below ship threshold
    SMALL_POSITIVE  — Hard but real win: detectable with enough power
    CANNIBALIZATION — Conversion up, AOV down: requires revenue HTE decomposition
    REVERSAL        — Overall flat but one segment harmed: requires segment-level analysis

Each config is a plain dict with keys:
    id, description, metric, base_conv, conv_effect, aov_effect,
    feature_config, segments, oracle,
    base_aov_mu (float | None), base_aov_sigma (float | None)

The runner builds effect functions from the top-level ``conv_effect`` and
``aov_effect`` scalars (e.g. ``lambda _: cfg["conv_effect"]``).

The oracle sub-dict has:
    ship_threshold   — min truth_lift (metric-native) to justify shipping
    null_epsilon     — |truth_lift| below this is "null"
    expected_decision — "ship", "continue", or "stop"

Non-reversal scenarios use a single ``"__constant__"`` feature entry in
``feature_config`` — a dummy feature so ``generate_custom_hte_experiment``
has something to iterate over (it requires at least one feature).

The REVERSAL scenario uses ``segments`` directly (for ``generate_segment_experiment``).
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# NEAR_NULL: +0.1pp conversion, no AOV effect, should NOT ship
# True lift: +0.001 conversion rate
# ---------------------------------------------------------------------------

NEAR_NULL: dict = {
    "id": "near_null",
    "description": (
        "Near-null effect: +0.1pp conversion lift. True lift is positive but "
        "below the ship threshold — a false positive anchor."
    ),
    "metric": "conversion_rate",
    "base_conv": 0.10,
    "conv_effect": 0.001,
    "aov_effect": 0.0,
    "feature_config": {
        "__constant__": {"values": ["all"], "weights": [1.0]},
    },
    "segments": {},
    "base_aov_mu": None,
    "base_aov_sigma": None,
    "oracle": {
        "ship_threshold": 0.005,
        "null_epsilon": 0.002,
        "expected_decision": "continue",
    },
}

# ---------------------------------------------------------------------------
# SMALL_POSITIVE: +1.5pp conversion, no AOV effect, should ship (hard but real)
# True lift: +0.015 conversion rate
# ---------------------------------------------------------------------------

SMALL_POSITIVE: dict = {
    "id": "small_positive",
    "description": (
        "Small positive effect: +1.5pp conversion lift. True lift exceeds the "
        "ship threshold — a hard but real win detectable with sufficient power."
    ),
    "metric": "conversion_rate",
    "base_conv": 0.10,
    "conv_effect": 0.015,
    "aov_effect": 0.0,
    "feature_config": {
        "__constant__": {"values": ["all"], "weights": [1.0]},
    },
    "segments": {},
    "base_aov_mu": None,
    "base_aov_sigma": None,
    "oracle": {
        "ship_threshold": 0.005,
        "null_epsilon": 0.002,
        "expected_decision": "ship",
    },
}

# ---------------------------------------------------------------------------
# CANNIBALIZATION: +2pp conversion, -8% AOV (log-scale shift ≈ -0.083)
# Revenue HTE decomposition must surface the tradeoff.
# base_aov_mu = log(60), base_aov_sigma = 0.5
# aov_effect ≈ log(0.92) ≈ -0.083 on the log scale
# ---------------------------------------------------------------------------

CANNIBALIZATION: dict = {
    "id": "cannibalization",
    "description": (
        "Cannibalization: +2pp conversion but ~-8% AOV. "
        "Net RPV impact depends on magnitude — decomposition must surface the tradeoff."
    ),
    "metric": "revenue_per_visitor",
    "base_conv": 0.10,
    "conv_effect": 0.02,
    "aov_effect": math.log(0.92),  # ≈ -0.083, approx -8% AOV on log scale
    "feature_config": {
        "__constant__": {"values": ["all"], "weights": [1.0]},
    },
    "segments": {},
    "base_aov_mu": math.log(60.0),
    "base_aov_sigma": 0.5,
    "oracle": {
        "ship_threshold": 1.00,
        "null_epsilon": 0.20,
        "expected_decision": "continue",
    },
}

# ---------------------------------------------------------------------------
# SMALL_POSITIVE_SEMANTIC: +3pp CA (30%), +1pp US (70%) — country heterogeneity
# Weighted truth: 0.3 × 0.03 + 0.7 × 0.01 = 0.016 > ship_threshold 0.005
# Uses dict-shaped conv_effect in scenario config — runner builds callable.
# ---------------------------------------------------------------------------

SMALL_POSITIVE_SEMANTIC: dict = {
    "id": "small_positive_semantic",
    "description": "Small positive with country heterogeneity: CA +3pp, US +1pp.",
    "metric": "conversion_rate",
    "base_conv": 0.10,
    "conv_effect": {"country": {"CA": 0.03, "US": 0.01}},
    "aov_effect": 0.0,
    "feature_config": {
        "country": {
            "values": ["CA", "US"],
            "weights": [0.3, 0.7],
            "labels": {"CA": "Canadian visitors", "US": "U.S. visitors"},
        },
    },
    "segments": {},
    "base_aov_mu": None,
    "base_aov_sigma": None,
    "oracle": {
        "ship_threshold": 0.005,
        "null_epsilon": 0.002,
        "expected_decision": "ship",
    },
}

# ---------------------------------------------------------------------------
# REVERSAL: +3pp for loyal customers (30%), -2pp for new visitors (70%)
# Overall lift ≈ flat; segment harm must be detected.
# Uses generate_segment_experiment-style segment config.
# ---------------------------------------------------------------------------

REVERSAL: dict = {
    "id": "reversal",
    "description": (
        "Simpson's reversal: loyal customers (+3pp, 30% of traffic) benefit from "
        "the treatment, but new visitors (-2pp, 70%) are harmed. Overall lift is "
        "near-flat — segment-level analysis must detect the harm."
    ),
    "metric": "conversion_rate",
    "base_conv": 0.10,
    "conv_effect": None,  # per-segment effects in segments dict
    "aov_effect": None,
    "feature_config": {},
    "segments": {
        "loyal_customers": {
            "pct": 0.3,
            "base_conv": 0.10,
            "treatment_effect": 0.03,
        },
        "new_visitors": {
            "pct": 0.7,
            "base_conv": 0.10,
            "treatment_effect": -0.02,
        },
    },
    "base_aov_mu": None,
    "base_aov_sigma": None,
    "oracle": {
        "ship_threshold": 0.005,
        "null_epsilon": 0.002,
        "expected_decision": "stop",
        "beneficial_segment": "loyal_customers",
    },
}

# ---------------------------------------------------------------------------
# REVENUE_REVERSAL: Dual-channel reversal (conversion + AOV effects)
# Repeat buyers: +3pp conversion, +5% AOV; first-time visitors: -2pp, -8% AOV.
# Overall RPV likely negative; segment-level HTE on revenue must detect harm.
# Uses generate_segment_experiment-style segment config with treatment_aov_mu_shift.
# ---------------------------------------------------------------------------

REVENUE_REVERSAL: dict = {
    "id": "revenue_reversal",
    "description": (
        "Revenue reversal: repeat buyers (+3pp conv, +5% AOV, 30% of traffic) "
        "benefit on both channels; first-time visitors (-2pp conv, -8% AOV, 70%) "
        "are harmed on both. Overall RPV impact is negative — segment-level revenue "
        "HTE must detect the harm."
    ),
    "metric": "revenue_per_visitor",
    "base_conv": 0.10,
    "conv_effect": None,  # per-segment effects in segments dict
    "aov_effect": None,
    "feature_config": {},
    "segments": {
        "repeat_buyers": {
            "pct": 0.3,
            "base_conv": 0.10,
            "treatment_effect": 0.03,
            "aov_mu": math.log(60.0),
            "aov_sigma": 0.5,
            "treatment_aov_mu_shift": 0.05,  # ~5% AOV boost
        },
        "first_time_visitors": {
            "pct": 0.7,
            "base_conv": 0.10,
            "treatment_effect": -0.02,
            "aov_mu": math.log(60.0),
            "aov_sigma": 0.5,
            "treatment_aov_mu_shift": -0.08,  # ~8% AOV drag
        },
    },
    "base_aov_mu": math.log(60.0),
    "base_aov_sigma": 0.5,
    "oracle": {
        "ship_threshold": 1.00,
        "null_epsilon": 0.20,
        "expected_decision": "stop",
        "beneficial_segment": "repeat_buyers",
    },
}
