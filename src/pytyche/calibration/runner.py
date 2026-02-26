"""
Calibration runner — generates CalibrationRecord lists from scenario configs.

run_calibration(scenario_config, seeds, analyze_fn, ...) -> list[CalibrationRecord]

Per-seed flow:
    1. Generate experiment data (segment or custom HTE)
    2. Split data into discovery / estimation samples
    3. Extract ground truth scalars from full data
    4. Run HTE on discovery sample (if scenario supports it)
    5. Analyze discovery → explore record
    6. Analyze estimation → honest_estimate record (oracle-evaluated)
    7. Emit [explore_record, honest_record]
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from pytyche.calibration.actionability import classify_segment_actionability
from pytyche.calibration.metrics import evaluate_decision
from pytyche.calibration.record import CalibrationRecord
from pytyche.contracts import AnalysisResult, ExperimentData, SegmentResult, VariantData


def _split_experiment_data(
    data: ExperimentData,
    split_ratio: float,
    split_seed: int,
) -> tuple[ExperimentData, ExperimentData]:
    """Split ExperimentData into discovery and estimation samples per variant.

    Each variant is shuffled using a fresh np.random.default_rng(split_seed).
    Because every variant gets the same seed, equal-length variants receive
    the same permutation — this produces balanced splits across arms.

    Args:
        data: Full experiment data.
        split_ratio: Fraction of rows to assign to the discovery sample.
        split_seed: Seed for the numpy RNG controlling the shuffle.

    Returns:
        A (discovery, estimation) tuple of ExperimentData objects preserving
        experiment_id, metric, and ground_truth.
    """
    discovery_variants: list[VariantData] = []
    estimation_variants: list[VariantData] = []

    for variant in data.variants:
        n = len(variant.visitors)
        # Fresh RNG per variant — same seed for determinism regardless of variant count.
        rng = np.random.default_rng(split_seed)
        indices = rng.permutation(n)

        n_discovery = int(n * split_ratio)
        disc_idx = indices[:n_discovery]
        est_idx = indices[n_discovery:]

        disc_df = variant.visitors.iloc[disc_idx].reset_index(drop=True)
        est_df = variant.visitors.iloc[est_idx].reset_index(drop=True)

        discovery_variants.append(
            VariantData(
                name=variant.name,
                visitors=disc_df,
                n_visitors=len(disc_df),
                n_conversions=int(disc_df["converted"].sum()),
                total_revenue=float(disc_df["revenue"].sum()),
            )
        )
        estimation_variants.append(
            VariantData(
                name=variant.name,
                visitors=est_df,
                n_visitors=len(est_df),
                n_conversions=int(est_df["converted"].sum()),
                total_revenue=float(est_df["revenue"].sum()),
            )
        )

    discovery = ExperimentData(
        experiment_id=data.experiment_id,
        metric=data.metric,
        variants=discovery_variants,
        ground_truth=data.ground_truth,
    )
    estimation = ExperimentData(
        experiment_id=data.experiment_id,
        metric=data.metric,
        variants=estimation_variants,
        ground_truth=data.ground_truth,
    )
    return discovery, estimation


def _should_run_hte(scenario_config: dict) -> bool:
    """Return True if the scenario warrants HTE discovery.

    HTE runs only when the scenario has real segment features (REVERSAL).
    Scenarios with only '__constant__' in feature_config or empty feature_config
    cannot be meaningfully split by a causal forest.
    """
    segments = scenario_config.get("segments", {})
    if segments:
        return True

    feature_config = scenario_config.get("feature_config", {})
    real_features = {k for k in feature_config if k != "__constant__"}
    return bool(real_features)


def _discover_segments(data: ExperimentData) -> list[SegmentResult]:
    """Run the HTE discovery pipeline on data. Returns discovered segments.

    Runs: estimate_cates -> extract_segments -> validate_stability.
    Does not generate SQL conditions (runner does not need them).
    Returns empty list if no segments are found.
    """
    import pandas as pd

    from pytyche.hte.estimation import EXCLUDED_COLUMNS, estimate_cates
    from pytyche.hte.segmentation import extract_segments
    from pytyche.hte.validation import validate_stability

    cate_result = estimate_cates(data)

    combined = pd.concat([v.visitors for v in data.variants], ignore_index=True)
    feature_columns = [c for c in combined.columns if c not in EXCLUDED_COLUMNS]
    X_encoded = pd.get_dummies(combined[feature_columns], drop_first=True)

    segments = extract_segments(cate_result, X_encoded)
    segments = validate_stability(data, segments, n_bootstrap=5)

    return segments


def _compute_raw_gate(data: ExperimentData, segment: SegmentResult) -> float | None:
    """Compute raw segment GATE as treatment - control difference-in-means.

    Uses conversion rates for conversion_rate metric,
    revenue per visitor for revenue_per_visitor metric.

    Returns None if either variant has zero visitors in the segment
    (low-support state — 0.0 would mask the support failure).

    Raises ValueError if data does not have exactly 2 variants.
    """
    if len(data.variants) != 2:
        raise ValueError(
            f"_compute_raw_gate requires exactly 2 variants, got {len(data.variants)}"
        )

    from pytyche.analyze import filter_visitors_by_segment

    filtered = filter_visitors_by_segment(data, segment)
    control = filtered.variants[0]
    treatment = filtered.variants[1]

    if control.n_visitors == 0 or treatment.n_visitors == 0:
        return None

    if data.metric == "revenue_per_visitor":
        ctrl_metric = control.total_revenue / control.n_visitors
        treat_metric = treatment.total_revenue / treatment.n_visitors
    else:
        ctrl_metric = control.n_conversions / control.n_visitors
        treat_metric = treatment.n_conversions / treatment.n_visitors

    return treat_metric - ctrl_metric


def _build_record(
    scenario_config: dict,
    seed: int,
    split_seed: int,
    split_ratio: float,
    analysis_mode: str,
    truth_lift: float,
    truth_conv_effect: float,
    truth_aov_effect: float,
    result: AnalysisResult,
    selection_gap: float | None,
    harmful_segment_detected: bool | None,
    segment_deployable: bool | None,
) -> CalibrationRecord:
    """Construct a CalibrationRecord from analysis components.

    decision_correct, regret, and regret_cpm are left None here;
    evaluate_decision fills them for honest_estimate records.
    """
    comp = result.comparisons[0]

    # Recompute absolute CI from lift_dollar_samples rather than using
    # comp.lift_ci_low/lift_ci_high, which are *relative* lift (percentage).
    alpha = (1.0 - comp.lift_ci_level) / 2.0
    ci_low = float(np.quantile(comp.lift_dollar_samples, alpha))
    ci_high = float(np.quantile(comp.lift_dollar_samples, 1.0 - alpha))
    est_lift_mean = float(np.mean(comp.lift_dollar_samples))

    return CalibrationRecord(
        scenario_id=scenario_config["id"],
        seed=seed,
        analysis_mode=analysis_mode,
        split_seed=split_seed,
        split_ratio=split_ratio,
        truth_lift=truth_lift,
        truth_metric=scenario_config["metric"],
        truth_conv_effect=truth_conv_effect,
        truth_aov_effect=truth_aov_effect,
        est_lift_mean=est_lift_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        p_positive=comp.probability_positive,
        expected_loss=comp.expected_loss_a,
        decision=result.monitoring.recommendation,
        decision_correct=None,
        regret=None,
        regret_cpm=None,
        selection_gap=selection_gap,
        harmful_segment_detected=harmful_segment_detected,
        segment_deployable=segment_deployable,
    )


def run_calibration(
    scenario_config: dict,
    seeds: list[int],
    analyze_fn: Callable[[ExperimentData], AnalysisResult],
    n_visitors: int = 2000,
    split_ratio: float = 0.5,
    registry_path: Path | None = None,
) -> list[CalibrationRecord]:
    """Run the calibration pipeline for a scenario over multiple seeds.

    The caller is responsible for constructing analyze_fn with run_hte=False.
    HTE discovery is the runner's responsibility (on the discovery sample only).

    Args:
        scenario_config: Scenario preset dict (e.g., NEAR_NULL, REVERSAL).
        seeds: List of random seeds — one full pipeline run per seed.
        analyze_fn: Callable that accepts ExperimentData and returns AnalysisResult.
            Must run with run_hte=False. The runner raises ValueError if the result
            contains hte_segments (indicating run_hte=True was used).
        n_visitors: Total visitors to generate per seed.
        split_ratio: Fraction of visitors assigned to the discovery sample.
        registry_path: Optional path to segment registry for actionability checks.
            If None, segment_deployable is None on all records.

    Returns:
        Flat list of CalibrationRecord — two records per seed (explore, honest_estimate).
    """
    from pytyche.simulation.core import (
        generate_custom_hte_experiment,
        generate_segment_experiment,
    )

    run_hte = _should_run_hte(scenario_config)
    oracle_config = scenario_config["oracle"]
    records: list[CalibrationRecord] = []

    for seed in seeds:
        split_seed = seed  # Use the experiment seed as the split seed for traceability.

        # 1. Generate experiment data.
        if scenario_config.get("segments"):
            data = generate_segment_experiment(
                n_visitors=n_visitors,
                segments=scenario_config["segments"],
                metric=scenario_config["metric"],
                seed=seed,
                experiment_id=f"{scenario_config['id']}-seed{seed}",
            )
        else:
            ce = scenario_config["conv_effect"]
            ae = scenario_config["aov_effect"]
            data = generate_custom_hte_experiment(
                n_visitors=n_visitors,
                base_conv=scenario_config["base_conv"],
                feature_config=scenario_config["feature_config"],
                conv_effect_fn=lambda _f, _ce=ce: _ce,
                aov_effect_fn=(lambda _f, _ae=ae: _ae) if ae is not None else None,
                base_aov_mu=scenario_config.get("base_aov_mu"),
                base_aov_sigma=scenario_config.get("base_aov_sigma"),
                metric=scenario_config["metric"],
                seed=seed,
                experiment_id=f"{scenario_config['id']}-seed{seed}",
            )

        # 2. Split data.
        discovery_data, estimation_data = _split_experiment_data(
            data, split_ratio=split_ratio, split_seed=split_seed
        )

        # 3. Extract ground truth from full data.
        gt = data.ground_truth or {}
        truth_lift = float(gt.get("truth_lift", 0.0))
        truth_conv_effect = float(gt.get("truth_conv_effect", 0.0))
        truth_aov_effect = float(gt.get("truth_aov_effect", 0.0))

        # 4. HTE discovery — ONCE on discovery sample only.
        discovered_segments: list[SegmentResult] = []
        if run_hte:
            discovered_segments = _discover_segments(discovery_data)

        # 5. Determine harmful_segment_detected.
        if not run_hte:
            harmful_segment_detected: bool | None = None
        elif not discovered_segments:
            harmful_segment_detected = False
        else:
            harmful_segment_detected = any(
                seg.gate_estimate < 0 for seg in discovered_segments
            )

        # 6. Determine segment_deployable.
        if not discovered_segments or registry_path is None:
            segment_deployable: bool | None = None
        else:
            deployable_any = any(
                classify_segment_actionability(seg, registry_path) == "deployable"
                for seg in discovered_segments
            )
            segment_deployable = deployable_any

        # 7. Compute selection_gap (only when HTE segments were discovered).
        # selection_gap = discovery segment GATE − estimation segment GATE (frozen rules).
        # Computed after both samples are analyzed; we defer to after analysis below.

        # 8. Analyze discovery sample → explore record.
        explore_result = analyze_fn(discovery_data)
        if explore_result.hte_segments is not None:
            raise ValueError(
                "analyze_fn returned non-None hte_segments — the caller must "
                "construct analyze_fn with run_hte=False. HTE discovery is the "
                "runner's responsibility."
            )

        # 9. Analyze estimation sample → honest_estimate record.
        honest_result = analyze_fn(estimation_data)
        if honest_result.hte_segments is not None:
            raise ValueError(
                "analyze_fn returned non-None hte_segments — the caller must "
                "construct analyze_fn with run_hte=False. HTE discovery is the "
                "runner's responsibility."
            )

        # 10. Compute selection_gap.
        if discovered_segments:
            # Use the segment with the highest discovery GATE (most inflated by selection bias).
            target_seg = max(discovered_segments, key=lambda s: s.gate_estimate)
            # Both sides use raw difference-in-means (same estimator, different data)
            # so the gap isolates pure selection bias, not estimator difference.
            disc_gate = _compute_raw_gate(discovery_data, target_seg)
            est_gate = _compute_raw_gate(estimation_data, target_seg)
            if disc_gate is not None and est_gate is not None:
                selection_gap: float | None = disc_gate - est_gate
            else:
                selection_gap = None
        else:
            selection_gap = None

        # 11. Build explore record (no oracle evaluation).
        explore_record = _build_record(
            scenario_config=scenario_config,
            seed=seed,
            split_seed=split_seed,
            split_ratio=split_ratio,
            analysis_mode="explore",
            truth_lift=truth_lift,
            truth_conv_effect=truth_conv_effect,
            truth_aov_effect=truth_aov_effect,
            result=explore_result,
            selection_gap=selection_gap,
            harmful_segment_detected=harmful_segment_detected,
            segment_deployable=segment_deployable,
        )

        # 12. Build honest_estimate record and evaluate oracle.
        honest_record_base = _build_record(
            scenario_config=scenario_config,
            seed=seed,
            split_seed=split_seed,
            split_ratio=split_ratio,
            analysis_mode="honest_estimate",
            truth_lift=truth_lift,
            truth_conv_effect=truth_conv_effect,
            truth_aov_effect=truth_aov_effect,
            result=honest_result,
            selection_gap=selection_gap,
            harmful_segment_detected=harmful_segment_detected,
            segment_deployable=segment_deployable,
        )
        honest_record = evaluate_decision(honest_record_base, oracle_config)

        records.extend([explore_record, honest_record])

    return records
