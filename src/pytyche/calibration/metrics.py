"""
Oracle policy and scorecard metrics for the calibration pipeline.

Provides:
    oracle_decision      — ideal decision given truth and practical significance thresholds
    evaluate_decision    — fills decision_correct, regret, regret_cpm on a CalibrationRecord
    compute_scorecard_metrics — per-scenario aggregated metrics across a set of records
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal

from pytyche.calibration.record import CalibrationRecord


def oracle_decision(
    effect: float,
    ship_threshold: float,
    null_epsilon: float,
) -> Literal["ship", "continue", "stop"]:
    """Return the oracle's ideal decision given effect and practical significance thresholds.

    Uses asymmetric boundaries:
        effect > ship_threshold  → "ship"   (strict >)
        effect < -null_epsilon   → "stop"   (strict <)
        otherwise                → "continue"
    """
    if effect > ship_threshold:
        return "ship"
    if effect < -null_epsilon:
        return "stop"
    return "continue"


def evaluate_decision(
    record: CalibrationRecord,
    oracle_config: dict[str, Any],
) -> CalibrationRecord:
    """Fill decision_correct, regret, and regret_cpm on a copy of record.

    Does NOT fill selection_gap — that is runner-level data (task 12.1).
    Preserves whatever selection_gap value already exists on the record.

    Args:
        record: The CalibrationRecord to evaluate.
        oracle_config: Sub-dict with keys ship_threshold and null_epsilon.

    Returns:
        A new CalibrationRecord with decision_correct, regret, and regret_cpm filled.
    """
    ship_threshold: float = oracle_config["ship_threshold"]
    null_epsilon: float = oracle_config["null_epsilon"]

    oracle = oracle_decision(record.effect, ship_threshold, null_epsilon)

    # Decision correctness: oracle "ship" → only "ship" is correct.
    # Oracle "stop" or "continue" → any non-ship decision is correct.
    if oracle == "ship":
        decision_correct = record.decision == "ship"
    else:
        decision_correct = record.decision != "ship"

    # Regret (both branches use ground truth for consistency):
    #   Correct decision    → 0.0
    #   False ship          → max(-truth_lift, 0.0)  (cost of shipping a harmful treatment)
    #   Missed win          → max(truth_lift, 0.0)   (cost of NOT shipping a beneficial one)
    #
    # Edge case: false ship with positive truth_lift → regret = 0.  The oracle says
    # "continue" (below ship_threshold) but shipping a beneficial treatment causes no
    # harm.  Decision correctness and regret measure different things.
    if decision_correct:
        regret = 0.0
    elif record.decision == "ship":
        # False ship — regret is the actual harm from shipping
        regret = max(-record.effect, 0.0)
    else:
        # Missed win (oracle said "ship", decision was not "ship")
        regret = max(record.effect, 0.0)

    regret_cpm = regret * 1000.0

    return dataclasses.replace(
        record,
        decision_correct=decision_correct,
        regret=regret,
        regret_cpm=regret_cpm,
    )


def compute_scorecard_metrics(
    records: list[CalibrationRecord],
) -> dict[str, dict[str, Any]]:
    """Compute per-scenario scorecard metrics across a list of CalibrationRecords.

    Filters to analysis_mode == "honest_estimate" records before computing metrics.
    Groups by scenario_id.

    Returns {} for empty input. Returns None for any metric where the denominator
    is zero. Each per-scenario entry has all 9 keys:
        coverage_rate, bias, rmse, false_ship_rate, missed_win_rate,
        mean_regret, mean_regret_cpm, mean_selection_gap, harm_detection_rate

    Args:
        records: List of CalibrationRecord instances.

    Returns:
        Dict mapping scenario_id → dict of metric name → value.
    """
    if not records:
        return {}

    # Filter to honest_estimate only
    honest = [r for r in records if r.analysis_mode == "honest_estimate"]

    if not honest:
        return {}

    # Group by scenario_id
    groups: dict[str, list[CalibrationRecord]] = {}
    for rec in honest:
        groups.setdefault(rec.scenario_id, []).append(rec)

    result: dict[str, dict[str, Any]] = {}
    for scenario_id, group in groups.items():
        n = len(group)

        # Coverage rate: fraction where ci_low <= effect <= ci_high
        coverage_count = sum(
            1 for r in group if r.ci_low <= r.effect <= r.ci_high
        )
        coverage_rate = coverage_count / n if n > 0 else None

        # Bias: mean(est_lift_mean - effect)
        bias = sum(r.est_lift_mean - r.effect for r in group) / n if n > 0 else None

        # RMSE: sqrt(mean((est_lift_mean - effect)^2))
        rmse = math.sqrt(
            sum((r.est_lift_mean - r.effect) ** 2 for r in group) / n
        ) if n > 0 else None

        # False ship rate: fraction where decision == "ship" and decision_correct is False
        false_ship_rate = (
            sum(1 for r in group if r.decision == "ship" and r.decision_correct is False) / n
            if n > 0 else None
        )

        # Missed win rate: fraction where decision != "ship" and decision_correct is False
        missed_win_rate = (
            sum(1 for r in group if r.decision != "ship" and r.decision_correct is False) / n
            if n > 0 else None
        )

        # Mean regret: mean of non-None regret values
        regret_values = [r.regret for r in group if r.regret is not None]
        mean_regret = sum(regret_values) / len(regret_values) if regret_values else None

        # Mean regret_cpm: mean of non-None regret_cpm values
        regret_cpm_values = [r.regret_cpm for r in group if r.regret_cpm is not None]
        mean_regret_cpm = sum(regret_cpm_values) / len(regret_cpm_values) if regret_cpm_values else None

        # Mean selection_gap: mean of non-None selection_gap values
        selection_gap_values = [r.selection_gap for r in group if r.selection_gap is not None]
        mean_selection_gap = sum(selection_gap_values) / len(selection_gap_values) if selection_gap_values else None

        # Harm detection rate: fraction where harmful_segment_detected is True (None-safe)
        harm_detection_rate = (
            sum(1 for r in group if r.harmful_segment_detected is True) / n
            if n > 0 else None
        )

        result[scenario_id] = {
            "coverage_rate": coverage_rate,
            "bias": bias,
            "rmse": rmse,
            "false_ship_rate": false_ship_rate,
            "missed_win_rate": missed_win_rate,
            "mean_regret": mean_regret,
            "mean_regret_cpm": mean_regret_cpm,
            "mean_selection_gap": mean_selection_gap,
            "harm_detection_rate": harm_detection_rate,
        }

    return result
