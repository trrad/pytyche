"""
Iteration-to-iteration config building utilities for the prove loop.

Provides helpers for building iteration-N configs from iteration-(N-1) analysis
results. Extracted here for testability and future expansion (task 8.1).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from pytyche.contracts import (
    AnalysisResult,
    ExperimentReport,
    IterationComparison,
    SegmentResult,
)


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


def select_target_segment(
    report: ExperimentReport,
    strategy: str,
) -> SegmentResult:
    """Select the best segment from an ExperimentReport's segments list.

    Filters to stable segments only (stability_score is not None), then applies
    the selection strategy to pick one.

    Args:
        report: The experiment report containing segment comparisons.
        strategy: Selection strategy — ``"highest_gate"`` returns the segment
            with the maximum ``gate_estimate``; ``"largest"`` returns the
            segment with the maximum ``segment_pct``.

    Returns:
        The selected :class:`SegmentResult`.

    Raises:
        ValueError: If there are no segments, or no stable segments.
    """
    if not report.segments:
        raise ValueError("No segments in report.")

    stable = [
        sc.segment
        for sc in report.segments
        if sc.segment.stability_score is not None
    ]

    if not stable:
        raise ValueError("No stable segments found (all have stability_score=None).")

    if strategy == "highest_gate":
        return max(stable, key=lambda s: s.gate_estimate)
    elif strategy == "largest":
        return max(stable, key=lambda s: s.segment_pct)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")


def build_iteration_config(
    base_config: dict[str, Any],
    suppress_keys: list[str],
    experiment_id: str,
) -> dict[str, Any]:
    """Build an iteration-2 config by suppressing treatment for specified segments.

    Copies the base config, sets the new experiment_id, and zeroes out
    treatment_effect for segments listed in ``suppress_keys``. All other
    segments are preserved unchanged.

    The caller decides which segments to suppress — typically those where
    the posterior analysis discovered a negative treatment effect.

    Args:
        base_config: The base experiment config dict with a ``"segments"`` key.
        suppress_keys: Segment config keys to suppress (zero their treatment_effect).
        experiment_id: The new experiment ID to assign in the output config.

    Returns:
        A new config dict ready for iteration 2.

    Raises:
        ValueError: If any key in ``suppress_keys`` is not found in
            ``base_config["segments"]``.
    """
    config = copy.deepcopy(base_config)
    config["experiment_id"] = experiment_id

    config_segments = config["segments"]
    unknown = set(suppress_keys) - set(config_segments)
    if unknown:
        raise ValueError(
            f"suppress_keys {unknown} not found in config segments "
            f"{list(config_segments)}"
        )

    for key in suppress_keys:
        config_segments[key]["treatment_effect"] = 0.0

    return config


def compare_iterations(
    result_1: AnalysisResult,
    result_2: AnalysisResult,
) -> IterationComparison:
    """Compare two experiment iteration analysis results.

    Args:
        result_1: Analysis result from iteration 1.
        result_2: Analysis result from iteration 2.

    Returns:
        An :class:`IterationComparison` summarising the lift delta, CI width
        change, and expected-loss values across the two iterations.
    """
    if not result_1.comparisons:
        raise ValueError("result_1 has no comparisons.")
    if not result_2.comparisons:
        raise ValueError("result_2 has no comparisons.")

    comp_1 = result_1.comparisons[0]
    comp_2 = result_2.comparisons[0]

    lift_1 = float(np.mean(comp_1.lift_dollar_samples))
    lift_2 = float(np.mean(comp_2.lift_dollar_samples))
    lift_delta = lift_2 - lift_1

    ci_width_1 = comp_1.lift_ci_high - comp_1.lift_ci_low
    ci_width_2 = comp_2.lift_ci_high - comp_2.lift_ci_low
    if ci_width_1 == 0.0:
        raise ValueError(
            "ci_width_1 is zero; cannot compute ci_width_change_pct. "
            "Iteration 1 CI has zero width."
        )
    ci_width_change_pct = (ci_width_2 - ci_width_1) / ci_width_1 * 100

    return IterationComparison(
        lift_1=lift_1,
        lift_2=lift_2,
        lift_delta=lift_delta,
        improved=lift_delta > 0,
        ci_width_1=ci_width_1,
        ci_width_2=ci_width_2,
        ci_width_change_pct=ci_width_change_pct,
        expected_loss_1=result_1.monitoring.expected_loss_control,
        expected_loss_2=result_2.monitoring.expected_loss_control,
    )
