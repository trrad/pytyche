"""
Loop calibration — iteration-2 targeting via HTE segment discovery.

Per-seed flow:
    1. Generate full experiment (segment_experiment with revenue metric)
    2. Split into discovery / estimation
    3. Run HTE discovery on discovery sample → select beneficial segment
    4. Build iteration-2 ExperimentData restricted to the target segment
    5. Generate fresh iter2 data with same parameters
    6. Analyze iter2 → emit LoopCalibrationRecord

run_loop_calibration(scenario_config, seeds, analyze_fn, ...) -> list[LoopCalibrationRecord]
compute_loop_summary(records) -> dict
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

import numpy as np
import pandas as pd

from pytyche.calibration.helpers import (
    discover_segments,
    split_experiment_data,
)
from pytyche.calibration.metrics import evaluate_decision
from pytyche.calibration.record import CalibrationRecord
from pytyche.calibration.truth import extract_calibration_truth
from pytyche.contracts import AnalysisResult, ExperimentData, SegmentResult


@dataclasses.dataclass
class LoopCalibrationRecord:
    """Per-seed record from loop calibration.

    Captures the full iteration-1 → segment discovery → iteration-2 pipeline.
    """

    scenario_id: str
    seed: int
    # Iteration 1: overall experiment
    iter1_truth_lift: float
    iter1_est_lift_mean: float
    iter1_decision: str
    # Segment discovery
    beneficial_segment_name: str | None
    target_segment_description: str | None
    target_segment_key: str | None
    target_cate_mean: float | None
    correct_targeting: bool | None
    discovery_cate_mean: float | None
    estimation_cate_mean: float | None
    selection_gap: float | None
    # Iteration 2: targeted experiment
    iter2_truth_lift: float | None
    iter2_est_lift_mean: float | None
    iter2_decision: str | None
    iter2_decision_correct: bool | None
    # Improvement
    lift_improved: bool | None
    lift_delta: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a plain dict suitable for JSON serialization."""
        return dataclasses.asdict(self)


def run_loop_calibration(
    scenario_config: dict,
    seeds: list[int],
    analyze_fn: Callable[[ExperimentData], AnalysisResult],
    n_visitors: int = 5000,
    split_ratio: float = 0.5,
) -> list[LoopCalibrationRecord]:
    """Run the loop calibration pipeline for a scenario over multiple seeds.

    For each seed:
    1. Generate experiment data with segment-level effects
    2. Split into discovery/estimation samples
    3. Run HTE discovery on discovery sample
    4. Select the beneficial segment (from oracle config or highest GATE)
    5. Generate iteration-2 data restricted to target segment parameters
    6. Analyze iteration-2 data
    7. Emit a LoopCalibrationRecord

    Args:
        scenario_config: Scenario preset dict (must have segments with revenue metric).
        seeds: List of random seeds — one full pipeline run per seed.
        analyze_fn: Callable that accepts ExperimentData and returns AnalysisResult.
            Must run with run_hte=False.
        n_visitors: Total visitors to generate per seed.
        split_ratio: Fraction of visitors assigned to the discovery sample.

    Returns:
        List of LoopCalibrationRecord — one per seed.
    """
    from pytyche.simulation.core import generate_segment_experiment

    oracle_config = scenario_config["oracle"]
    beneficial_segment_name = oracle_config.get("beneficial_segment")
    records: list[LoopCalibrationRecord] = []

    for seed in seeds:
        split_seed = seed

        # 1. Generate full experiment data.
        data = generate_segment_experiment(
            n_visitors=n_visitors,
            segments=scenario_config["segments"],
            metric=scenario_config["metric"],
            seed=seed,
            experiment_id=f"{scenario_config['id']}-loop-seed{seed}",
        )

        # 2. Split data.
        discovery_data, estimation_data = split_experiment_data(
            data, split_ratio=split_ratio, split_seed=split_seed
        )

        # 3. Extract ground truth from full data (fail-closed).
        iter1_truth = extract_calibration_truth(data)
        iter1_truth_lift = iter1_truth.effect

        # 4. Analyze iter1 (full experiment, discovery sample).
        iter1_result = analyze_fn(estimation_data)
        if iter1_result.hte_segments is not None:
            raise ValueError(
                "analyze_fn returned non-None hte_segments — the caller must "
                "construct analyze_fn with run_hte=False. HTE discovery is the "
                "loop runner's responsibility."
            )
        comp1 = iter1_result.comparisons[0]
        iter1_est_lift_mean = float(np.mean(comp1.lift_dollar_samples))

        # 5. HTE discovery on discovery sample — get per-observation CATE array.
        discovered_segments, cate_all = discover_segments(discovery_data)

        # 6. Compute per-config-segment mean CATE directly from the CATE array.
        combined = pd.concat(
            [v.visitors for v in discovery_data.variants], ignore_index=True
        )
        if len(cate_all) != len(combined):
            raise ValueError(
                f"CATE array / visitor DataFrame alignment mismatch: "
                f"{len(cate_all)} vs {len(combined)}"
            )
        if "segment" not in combined.columns:
            raise ValueError("discovery data must have 'segment' column")

        config_segments = scenario_config["segments"]
        segment_cate_means: dict[str, float] = {}
        for seg_name in config_segments:
            mask = (combined["segment"] == seg_name).values
            if mask.any():
                segment_cate_means[seg_name] = float(np.mean(cate_all[mask]))

        # 7. Select target segment — prefer oracle-specified, else highest positive CATE mean.
        target_segment_key: str | None = None
        target_cate_mean: float | None = None

        if beneficial_segment_name and beneficial_segment_name in segment_cate_means:
            target_segment_key = beneficial_segment_name
            target_cate_mean = segment_cate_means[beneficial_segment_name]
        else:
            positive = {k: v for k, v in segment_cate_means.items() if v > 0}
            if positive:
                target_segment_key = max(positive, key=positive.get)
                target_cate_mean = positive[target_segment_key]

        if target_segment_key is None:
            # No usable segment found — emit record with None iter2 fields.
            records.append(LoopCalibrationRecord(
                scenario_id=scenario_config["id"],
                seed=seed,
                iter1_truth_lift=iter1_truth_lift,
                iter1_est_lift_mean=iter1_est_lift_mean,
                iter1_decision=iter1_result.monitoring.recommendation,
                beneficial_segment_name=beneficial_segment_name,
                target_segment_description=None,
                target_segment_key=None,
                target_cate_mean=None,
                correct_targeting=None,
                discovery_cate_mean=None,
                estimation_cate_mean=None,
                selection_gap=None,
                iter2_truth_lift=None,
                iter2_est_lift_mean=None,
                iter2_decision=None,
                iter2_decision_correct=None,
                lift_improved=None,
                lift_delta=None,
            ))
            continue

        # 8. Compute selection gap using estimation sample CATE for the target segment.
        est_combined = pd.concat(
            [v.visitors for v in estimation_data.variants], ignore_index=True
        )
        # Re-run HTE on estimation sample to get an independent CATE estimate.
        _est_segments, est_cate_all = discover_segments(estimation_data)
        est_mask = (est_combined["segment"] == target_segment_key).values
        estimation_cate_mean: float | None = None
        if est_mask.any():
            estimation_cate_mean = float(np.mean(est_cate_all[est_mask]))

        discovery_cate_mean = target_cate_mean
        selection_gap: float | None = None
        if discovery_cate_mean is not None and estimation_cate_mean is not None:
            selection_gap = discovery_cate_mean - estimation_cate_mean

        correct_targeting = (
            target_segment_key == beneficial_segment_name
            if beneficial_segment_name is not None
            else None
        )

        # 9. Build iteration-2 experiment using the target segment's parameters.
        iter2_data = _build_iter2_experiment(
            scenario_config=scenario_config,
            target_segment_name=target_segment_key,
            n_visitors=n_visitors,
            seed=seed + 10000,  # Different seed for iter2 data
        )

        # 10. Analyze iteration-2 data (estimation split for apples-to-apples comparison).
        _iter2_discovery_data, iter2_estimation_data = split_experiment_data(
            iter2_data,
            split_ratio=split_ratio,
            split_seed=seed + 10000,
        )
        iter2_result = analyze_fn(iter2_estimation_data)
        if iter2_result.hte_segments is not None:
            raise ValueError(
                "analyze_fn returned non-None hte_segments — the caller must "
                "construct analyze_fn with run_hte=False. HTE discovery is the "
                "loop runner's responsibility."
            )
        comp2 = iter2_result.comparisons[0]
        iter2_est_lift_mean = float(np.mean(comp2.lift_dollar_samples))

        iter2_truth = extract_calibration_truth(iter2_data)
        iter2_truth_lift = iter2_truth.effect

        # 11. Evaluate iter2 decision correctness.
        iter2_decision = iter2_result.monitoring.recommendation

        # Build a temporary CalibrationRecord for oracle evaluation.
        temp_record = CalibrationRecord(
            scenario_id=scenario_config["id"],
            seed=seed,
            analysis_mode="honest_estimate",
            split_seed=split_seed,
            split_ratio=split_ratio,
            effect=iter2_truth_lift,
            metric_id=iter2_truth.metric_id,
            metric_family=iter2_truth.metric_family,
            effect_components=dict(iter2_truth.effect_components),
            estimator_id="causal_forest_dml",
            estimator_config_hash=None,
            est_lift_mean=iter2_est_lift_mean,
            ci_low=float(np.quantile(comp2.lift_dollar_samples, 0.1)),
            ci_high=float(np.quantile(comp2.lift_dollar_samples, 0.9)),
            p_positive=comp2.probability_positive,
            expected_loss=comp2.expected_loss_a,
            decision=iter2_decision,
            decision_correct=None,
            regret=None,
            regret_cpm=None,
            selection_gap=selection_gap,
            harmful_segment_detected=None,
            segment_deployable=None,
        )
        evaluated = evaluate_decision(temp_record, oracle_config)

        records.append(LoopCalibrationRecord(
            scenario_id=scenario_config["id"],
            seed=seed,
            iter1_truth_lift=iter1_truth_lift,
            iter1_est_lift_mean=iter1_est_lift_mean,
            iter1_decision=iter1_result.monitoring.recommendation,
            beneficial_segment_name=beneficial_segment_name,
            target_segment_description=target_segment_key,
            target_segment_key=target_segment_key,
            target_cate_mean=target_cate_mean,
            correct_targeting=correct_targeting,
            discovery_cate_mean=discovery_cate_mean,
            estimation_cate_mean=estimation_cate_mean,
            selection_gap=selection_gap,
            iter2_truth_lift=iter2_truth_lift,
            iter2_est_lift_mean=iter2_est_lift_mean,
            iter2_decision=iter2_decision,
            iter2_decision_correct=evaluated.decision_correct,
            lift_improved=(iter2_est_lift_mean > iter1_est_lift_mean),
            lift_delta=(iter2_est_lift_mean - iter1_est_lift_mean),
        ))

    return records


def compute_loop_summary(records: list[LoopCalibrationRecord]) -> dict[str, Any]:
    """Compute summary metrics across loop calibration records.

    Returns:
        Dict with keys: n_seeds, n_segments_found, segment_discovery_rate,
        mean_selection_gap, mean_lift_delta, lift_improvement_rate,
        iter2_decision_accuracy, correct_targeting_rate.
    """
    n = len(records)
    if n == 0:
        return {}

    found = [r for r in records if r.target_segment_description is not None]
    n_found = len(found)

    # Selection gap (only from records with iter2)
    gaps = [r.selection_gap for r in found if r.selection_gap is not None]
    mean_gap = sum(gaps) / len(gaps) if gaps else None

    # Lift delta and improvement rate
    deltas = [r.lift_delta for r in found if r.lift_delta is not None]
    mean_delta = sum(deltas) / len(deltas) if deltas else None

    improved = [r for r in found if r.lift_improved is True]
    improvement_rate = len(improved) / n_found if n_found > 0 else None

    # Decision accuracy on iter2
    decided = [r for r in found if r.iter2_decision_correct is not None]
    accuracy = (
        sum(1 for r in decided if r.iter2_decision_correct) / len(decided)
        if decided
        else None
    )

    targeted = [r for r in found if r.correct_targeting is not None]
    correct_targeting_rate = (
        sum(1 for r in targeted if r.correct_targeting) / len(targeted)
        if targeted
        else None
    )

    return {
        "n_seeds": n,
        "n_segments_found": n_found,
        "segment_discovery_rate": n_found / n if n > 0 else 0.0,
        "mean_selection_gap": mean_gap,
        "mean_lift_delta": mean_delta,
        "lift_improvement_rate": improvement_rate,
        "iter2_decision_accuracy": accuracy,
        "correct_targeting_rate": correct_targeting_rate,
    }


def _select_target_segment(
    segments: list[SegmentResult],
    beneficial_segment_name: str | None,
) -> SegmentResult | None:
    """Select the target segment for iteration 2.

    If beneficial_segment_name is provided, match by segment description.
    Otherwise, select the segment with the highest positive GATE.
    Returns None if no segments or no positive-GATE segment found.
    """
    if not segments:
        return None

    if beneficial_segment_name is not None:
        for seg in segments:
            if _segment_key_from_description(seg.description) == beneficial_segment_name:
                return seg

    # Fallback: highest positive GATE
    positive = [s for s in segments if s.gate_estimate > 0]
    if not positive:
        return None
    return max(positive, key=lambda s: s.gate_estimate)


def _segment_key_from_description(description: str) -> str:
    """Extract the segment key name from a segment description string.

    Handles descriptions like "segment = loyal_customers" -> "loyal_customers".
    """
    if "=" in description:
        return description.split("=")[-1].strip()
    return description.strip()


def _build_iter2_experiment(
    scenario_config: dict,
    target_segment_name: str,
    n_visitors: int,
    seed: int,
) -> ExperimentData:
    """Build an iteration-2 experiment restricted to the target segment.

    Uses the target segment's parameters as the sole segment (pct=1.0).
    """
    from pytyche.simulation.core import generate_segment_experiment

    all_segments = scenario_config["segments"]
    if target_segment_name not in all_segments:
        raise ValueError(
            f"Target segment {target_segment_name!r} not found in scenario segments. "
            f"Available: {list(all_segments.keys())}"
        )

    target_cfg = dict(all_segments[target_segment_name])
    target_cfg["pct"] = 1.0  # All visitors are in the target segment for iter2

    return generate_segment_experiment(
        n_visitors=n_visitors,
        segments={target_segment_name: target_cfg},
        metric=scenario_config["metric"],
        seed=seed,
        experiment_id=f"{scenario_config['id']}-iter2-seed{seed}",
    )
