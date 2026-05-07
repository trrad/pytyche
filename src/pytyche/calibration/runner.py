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
from typing import Any, Callable

import numpy as np

from pytyche.calibration.actionability import classify_segment_actionability
from pytyche.calibration.helpers import (
    compute_raw_gate,
    discover_segments,
    split_experiment_data,
)
from pytyche.calibration.metrics import evaluate_decision
from pytyche.calibration.record import CalibrationRecord
from pytyche.calibration.truth import extract_calibration_truth
from pytyche.contracts import AnalysisResult, ExperimentData, SegmentResult, VariantData


# Backward-compatible aliases for existing callers and tests.
_split_experiment_data = split_experiment_data
_compute_raw_gate = compute_raw_gate


def _build_effect_fn(
    spec: Any,
    feature_config: dict,
    effect_name: str,
) -> Callable[[dict], float] | None:
    """Build a per-visitor effect callable from scalar or dict spec.

    Dict specs are validated fail-closed against feature_config to avoid
    opaque KeyError failures during generation.
    """
    if spec is None:
        return None

    if isinstance(spec, dict):
        for fname, value_map in spec.items():
            if fname not in feature_config:
                raise ValueError(
                    f"{effect_name} references unknown feature {fname!r}. "
                    f"Known features: {sorted(feature_config)}"
                )
            if not isinstance(value_map, dict):
                raise ValueError(
                    f"{effect_name}[{fname!r}] must be a mapping of value->effect."
                )

            values = feature_config[fname].get("values", [])
            allowed = set(values)
            value_keys = set(value_map.keys())

            non_string = [k for k in value_map.keys() if not isinstance(k, str)]
            if non_string:
                raise ValueError(
                    f"{effect_name}[{fname!r}] has non-string key(s): {non_string!r}"
                )

            unknown = value_keys - allowed
            if unknown:
                raise ValueError(
                    f"{effect_name}[{fname!r}] has unknown value key(s): {sorted(unknown)}. "
                    f"Allowed: {sorted(allowed)}"
                )

            missing = allowed - value_keys
            if missing:
                raise ValueError(
                    f"{effect_name}[{fname!r}] is missing value key(s): {sorted(missing)}"
                )

            for val, raw_effect in value_map.items():
                try:
                    float(raw_effect)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{effect_name}[{fname!r}][{val!r}] must be numeric; "
                        f"got {raw_effect!r}"
                    ) from exc

        return lambda f, _spec=spec: float(
            sum(float(_spec[fname][f[fname]]) for fname in _spec)
        )

    return lambda _f, _spec=spec: float(_spec)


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


def _build_record(
    scenario_config: dict,
    seed: int,
    split_seed: int,
    split_ratio: float,
    analysis_mode: str,
    effect: float,
    metric_id: str,
    metric_family: str,
    effect_components: dict[str, float],
    estimator_id: str,
    estimator_config_hash: str | None,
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
        effect=effect,
        metric_id=metric_id,
        metric_family=metric_family,
        effect_components=effect_components,
        estimator_id=estimator_id,
        estimator_config_hash=estimator_config_hash,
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
            conv_effect_fn = _build_effect_fn(ce, scenario_config["feature_config"], "conv_effect")
            aov_effect_fn = _build_effect_fn(ae, scenario_config["feature_config"], "aov_effect")

            data = generate_custom_hte_experiment(
                n_visitors=n_visitors,
                base_conv=scenario_config["base_conv"],
                feature_config=scenario_config["feature_config"],
                conv_effect_fn=conv_effect_fn,
                aov_effect_fn=aov_effect_fn,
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

        # 3. Extract ground truth from full data (fail-closed).
        truth = extract_calibration_truth(data)

        # 4. HTE discovery — ONCE on discovery sample only.
        discovered_segments: list[SegmentResult] = []
        if run_hte:
            discovered_segments, _cate_all = discover_segments(discovery_data)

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
            effect=truth.effect,
            metric_id=truth.metric_id,
            metric_family=truth.metric_family,
            effect_components=dict(truth.effect_components),
            estimator_id="causal_forest_dml",
            estimator_config_hash=None,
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
            effect=truth.effect,
            metric_id=truth.metric_id,
            metric_family=truth.metric_family,
            effect_components=dict(truth.effect_components),
            estimator_id="causal_forest_dml",
            estimator_config_hash=None,
            result=honest_result,
            selection_gap=selection_gap,
            harmful_segment_detected=harmful_segment_detected,
            segment_deployable=segment_deployable,
        )
        honest_record = evaluate_decision(honest_record_base, oracle_config)

        records.extend([explore_record, honest_record])

    return records
