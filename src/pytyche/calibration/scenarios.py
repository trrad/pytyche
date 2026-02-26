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
# REVERSAL: +3pp for target segment (30%), -2pp for others (70%)
# Overall lift ≈ flat; segment harm must be detected.
# Uses generate_segment_experiment-style segment config.
# ---------------------------------------------------------------------------

REVERSAL: dict = {
    "id": "reversal",
    "description": (
        "Simpson's reversal: target segment (+3pp, 30% of traffic) benefits, "
        "other segments (-2pp, 70%) are harmed. Overall lift is near-flat but "
        "segment-level analysis must detect the harm."
    ),
    "metric": "conversion_rate",
    "base_conv": 0.10,
    "conv_effect": None,  # per-segment effects in segments dict
    "aov_effect": None,
    "feature_config": {},
    "segments": {
        "target": {
            "pct": 0.3,
            "base_conv": 0.10,
            "treatment_effect": 0.03,
        },
        "others": {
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
    },
}
