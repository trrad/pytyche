"""
Iteration-to-iteration config building utilities for the prove loop.

Provides helpers for building iteration-N configs from iteration-(N-1) analysis
results. Extracted here for testability and future expansion (task 8.1).
"""

from __future__ import annotations

from typing import Any


def match_segment_to_config_key(
    feature_rules: dict[str, Any],
    config_segments: dict[str, Any],
) -> str:
    """Match a segment's feature_rules to a key in config_segments.

    Iterates over the feature_rules dict and returns the first string value
    that matches a key in config_segments. Fails closed: raises ValueError if
    no match is found, preventing silent production of an A/A test.

    Args:
        feature_rules: The segment's feature_rules dict, e.g.
            ``{"lifecycle_stage": "new_visitor"}``.
        config_segments: The segments dict from the iteration config, keyed by
            segment name, e.g. ``{"new_visitor": {...}, "returning": {...}}``.

    Returns:
        The matching config key string.

    Raises:
        ValueError: If no string value in feature_rules matches a key in
            config_segments.
    """
    for _feat, _val in feature_rules.items():
        if isinstance(_val, str) and _val in config_segments:
            return _val
    raise ValueError(
        f"Cannot match segment (rules: {feature_rules}) "
        f"to any config key in {list(config_segments)}"
    )
