"""Variable-DGP sweep over sequential targeting.

Unlike run_targeting_sweep.py (which uses fixed clustered_realistic/complex templates),
this sweep randomizes the cluster structure itself: number of clusters, positive/negative
balance, effect contrast, signal complexity, and cluster weights.

This answers: "how robust is the pipeline when the DGP doesn't look like what we
calibrated on?"

Usage:
  python scripts/run_dgp_sweep.py --n-configs 120 --dry-run
  python scripts/run_dgp_sweep.py --n-configs 120 --correction-path runs/sweep_20260317_031240/corrections/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pytyche.generators.core import (
    MixtureConfig,
    V2GeneratorConfig,
    compute_potential_outcomes,
    sample_features,
)
from pytyche.generators.scenarios import (
    ClusterEffectProfile,
    SignalTerm,
    _build_4cluster_ecommerce,
    _build_6cluster_ecommerce,
    _build_clustered_surfaces,
    _build_scenario,
    _collect_driver_info_for_profiles,
)
from pytyche.target.sequential import (
    SimulationResult,
    TargetingSimConfig,
    run_sequential_targeting,
)
from run_sequential_targeting import build_round_summary


MAX_CUMULATIVE_VISITORS = 500_000

# Signal types that can be randomly assigned
SIGNAL_TYPES_SINGLE = ("linear", "quadratic")  # single-driver
SIGNAL_TYPES_DUAL = ("interaction",)  # two-driver
CONTINUOUS_DRIVERS = ("session_recency", "browse_depth")
# Broader driver sets for prognostic signals — includes binary features
# (is_returning is prognostic-only: strong baseline predictor, not used for HTE)
PROGNOSTIC_CONV_DRIVERS = ("session_recency", "browse_depth", "is_returning")
PROGNOSTIC_SEV_DRIVERS = ("browse_depth", "session_recency")


# ---------------------------------------------------------------------------
# DGP config sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DGPSpec:
    """Specification for a randomly generated DGP."""

    n_clusters: int
    positive_fraction: float  # fraction of cluster MASS with positive mean delta
    effect_contrast: float  # max |conversion_delta| across clusters
    signal_complexity: str  # "none", "linear", "mixed"
    cluster_weights: tuple[float, ...]
    profiles: tuple[ClusterEffectProfile, ...]


@dataclass(frozen=True)
class SweepConfig:
    """One sampled configuration for the variable-DGP sweep."""

    config_id: int
    # DGP parameters
    n_clusters: int
    positive_fraction: float
    effect_contrast: float
    signal_complexity: str
    baseline_rate: float
    effect_scale: float
    hte_scale: float
    prognostic_scale: float
    max_aov_ratio: float  # m0 clamped to [m0_base/ratio, m0_base*ratio]
    # Pipeline parameters
    n_nuisance: int
    n_visitors_per_round: int
    n_rounds: int
    correction: bool
    allocation_basis: str  # "segment_mean" or "individual"
    visitor_schedule: str  # "fixed" or "geometric"
    seed: int
    # Derived
    n_cumulative: int = 0
    # Non-hashable stored separately
    dgp_spec: DGPSpec | None = field(default=None, hash=False, compare=False)

    def __post_init__(self):
        if self.n_cumulative == 0:
            object.__setattr__(self, "n_cumulative", self.n_visitors_per_round * self.n_rounds)


def _random_profile(
    rng: np.random.Generator,
    positive: bool,
    contrast: float,
    complexity: str,
    hte_scale: float,
    prognostic_scale: float = 0.0,
) -> ClusterEffectProfile:
    """Generate a random ClusterEffectProfile.

    Each cluster gets per-cluster prognostic baselines (logit/log shifts from the
    global mean) and within-cluster prognostic signal terms. These are the latent-type
    component of E[Y(0)|X]. Between-cluster baselines are centered in _sample_dgp
    so the weighted mean is 0 (preserving the global baseline_rate / m0_base).
    """
    sign = 1.0 if positive else -1.0

    # Conversion delta: positive clusters get [+0.05, +contrast], negative get [-contrast, -0.05]
    conv_mag = rng.uniform(0.05, contrast)
    conv_delta = sign * conv_mag

    # Severity delta: correlated with conversion but noisier
    sev_mag = rng.uniform(0.0, contrast * 0.8)
    # Occasionally reverse severity (positive conversion but negative severity or vice versa)
    sev_sign = sign if rng.random() > 0.2 else -sign
    sev_delta = sev_sign * sev_mag

    # HTE signal terms
    conv_signals: list[SignalTerm] = []
    sev_signals: list[SignalTerm] = []

    if complexity == "linear" and hte_scale > 0:
        # One linear signal on conversion
        driver = rng.choice(CONTINUOUS_DRIVERS)
        amp = float(rng.uniform(0.2, 0.8)) * sign * hte_scale
        conv_signals.append(SignalTerm(
            signal_type="linear", drivers=(driver,), amplitude=amp,
        ))

    elif complexity == "mixed" and hte_scale > 0:
        # 1-2 signals on conversion, 0-1 on severity
        n_conv_signals = int(rng.choice([1, 2]))
        for _ in range(n_conv_signals):
            sig_type = rng.choice(SIGNAL_TYPES_SINGLE)
            driver = rng.choice(CONTINUOUS_DRIVERS)
            amp = float(rng.uniform(0.1, 0.6)) * (sign if rng.random() > 0.3 else -sign) * hte_scale
            conv_signals.append(SignalTerm(
                signal_type=sig_type, drivers=(driver,), amplitude=amp,
            ))

        if rng.random() > 0.5:
            driver = rng.choice(CONTINUOUS_DRIVERS)
            amp = float(rng.uniform(0.1, 0.5)) * sign * hte_scale
            sev_signals.append(SignalTerm(
                signal_type="linear", drivers=(driver,), amplitude=amp,
            ))

    # Prognostic baselines + within-cluster signals
    # Baselines are un-centered here; _sample_dgp centers them after all profiles are sampled
    prog_conv_base = 0.0
    prog_sev_base = 0.0
    prog_conv_signals: list[SignalTerm] = []
    prog_sev_signals: list[SignalTerm] = []

    if prognostic_scale > 0:
        # Per-cluster baseline shifts (centered later in _sample_dgp)
        prog_conv_base = float(rng.uniform(0.3, 1.5)) * prognostic_scale
        # Random sign: some clusters have higher baseline, some lower
        if rng.random() < 0.5:
            prog_conv_base = -prog_conv_base
        prog_sev_base = float(rng.uniform(0.1, 0.8)) * prognostic_scale
        if rng.random() < 0.5:
            prog_sev_base = -prog_sev_base

        # Within-cluster prognostic conversion signals: 0-2 terms
        n_prog_conv = int(rng.choice([0, 1, 2]))
        for _ in range(n_prog_conv):
            driver = str(rng.choice(PROGNOSTIC_CONV_DRIVERS))
            if driver in CONTINUOUS_DRIVERS:
                sig_type = str(rng.choice(["linear", "quadratic"]))
            else:
                sig_type = "linear"  # binary → contrast coding
            amp = float(rng.uniform(0.2, 1.0)) * prognostic_scale
            prog_conv_signals.append(SignalTerm(
                signal_type=sig_type, drivers=(driver,), amplitude=amp,
            ))

        # Within-cluster prognostic severity signals: 0-1 terms
        n_prog_sev = int(rng.choice([0, 1]))
        for _ in range(n_prog_sev):
            driver = str(rng.choice(PROGNOSTIC_SEV_DRIVERS))
            sig_type = str(rng.choice(["linear", "quadratic"]))
            amp = float(rng.uniform(0.1, 0.5)) * prognostic_scale
            prog_sev_signals.append(SignalTerm(
                signal_type=sig_type, drivers=(driver,), amplitude=amp,
            ))

    return ClusterEffectProfile(
        conversion_delta=round(conv_delta, 3),
        severity_delta=round(sev_delta, 3),
        conversion_signals=tuple(conv_signals),
        severity_signals=tuple(sev_signals),
        prognostic_conv_base=round(prog_conv_base, 4),
        prognostic_sev_base=round(prog_sev_base, 4),
        prognostic_conv_signals=tuple(prog_conv_signals),
        prognostic_sev_signals=tuple(prog_sev_signals),
    )


def _sample_dgp(
    rng: np.random.Generator,
    n_clusters: int,
    positive_fraction: float,
    effect_contrast: float,
    signal_complexity: str,
    hte_scale: float,
    prognostic_scale: float = 0.0,
) -> DGPSpec:
    """Sample a random DGP specification."""
    # Determine which clusters are positive vs negative
    n_positive = max(1, round(n_clusters * positive_fraction))
    n_negative = n_clusters - n_positive
    # Ensure at least 1 negative if positive_fraction < 1
    if positive_fraction < 0.95 and n_negative == 0:
        n_negative = 1
        n_positive = n_clusters - 1

    cluster_signs = [True] * n_positive + [False] * n_negative
    rng.shuffle(cluster_signs)

    # Random weights (Dirichlet)
    raw_weights = rng.dirichlet(np.ones(n_clusters) * 2.0)
    # Ensure positive clusters get `positive_fraction` of total mass
    pos_mask = np.array(cluster_signs)
    neg_mask = ~pos_mask
    if pos_mask.sum() > 0 and neg_mask.sum() > 0:
        pos_total = raw_weights[pos_mask].sum()
        neg_total = raw_weights[neg_mask].sum()
        if pos_total > 0 and neg_total > 0:
            raw_weights[pos_mask] *= positive_fraction / pos_total
            raw_weights[neg_mask] *= (1 - positive_fraction) / neg_total
    weights = tuple(float(w) for w in raw_weights)

    # Generate profiles with prognostic baselines + signals
    profiles = tuple(
        _random_profile(rng, is_pos, effect_contrast, signal_complexity,
                        hte_scale, prognostic_scale)
        for is_pos in cluster_signs
    )

    # Center prognostic baselines so weighted mean = 0 (preserves global baseline_rate / m0_base)
    if prognostic_scale > 0:
        conv_mean = sum(w * p.prognostic_conv_base for w, p in zip(weights, profiles))
        sev_mean = sum(w * p.prognostic_sev_base for w, p in zip(weights, profiles))
        profiles = tuple(
            replace(p,
                    prognostic_conv_base=round(p.prognostic_conv_base - conv_mean, 4),
                    prognostic_sev_base=round(p.prognostic_sev_base - sev_mean, 4))
            for p in profiles
        )

    return DGPSpec(
        n_clusters=n_clusters,
        positive_fraction=positive_fraction,
        effect_contrast=effect_contrast,
        signal_complexity=signal_complexity,
        cluster_weights=weights,
        profiles=profiles,
    )


def sample_config(config_id: int, rng: np.random.Generator) -> SweepConfig:
    """Sample one full sweep config (for sequential-targeting use cases)."""
    for _ in range(1000):
        n_clusters = int(rng.choice([2, 3, 4, 5, 6, 8]))
        positive_fraction = float(rng.uniform(0.10, 0.95))
        effect_contrast = float(rng.uniform(0.05, 0.50))
        signal_complexity = str(rng.choice(["none", "linear", "mixed"]))
        baseline_rate = float(rng.uniform(0.02, 0.12))
        effect_scale = float(np.exp(rng.uniform(np.log(0.2), np.log(5.0))))
        hte_scale = float(rng.uniform(0.0, 1.0))
        prognostic_scale = float(rng.uniform(0.3, 1.0))
        max_aov_ratio = float(rng.uniform(50.0, 200.0))
        n_nuisance = int(rng.choice([0, 3, 5, 8, 12]))
        n_rounds = int(rng.choice([3, 4, 5, 6]))
        visitor_schedule = str(rng.choice(["fixed", "fixed", "geometric"]))  # 2:1 ratio
        if visitor_schedule == "geometric":
            n_rounds = min(n_rounds, 5)  # cap geometric at 5 rounds to fit VRAM
            max_base = MAX_CUMULATIVE_VISITORS // (2**n_rounds - 1)
            n_visitors = int(np.exp(rng.uniform(np.log(10_000), np.log(min(max_base, 200_000)))))
        else:
            n_visitors = int(np.exp(rng.uniform(np.log(30_000), np.log(250_000))))
        n_visitors = max(10_000, round(n_visitors / 10_000) * 10_000)
        correction = bool(rng.random() < 0.65)
        allocation_basis = str(rng.choice(["segment_mean", "individual"]))
        seed = int(rng.integers(20_000, 90_000))

        # Cumulative visitors: fixed = N*K, geometric = N*(2^K - 1)
        if visitor_schedule == "geometric":
            cumulative = n_visitors * (2**n_rounds - 1)
        else:
            cumulative = n_visitors * n_rounds
        if cumulative <= MAX_CUMULATIVE_VISITORS:
            dgp = _sample_dgp(
                rng, n_clusters, positive_fraction, effect_contrast,
                signal_complexity, hte_scale, prognostic_scale,
            )
            return SweepConfig(
                config_id=config_id,
                n_clusters=n_clusters,
                positive_fraction=round(positive_fraction, 3),
                effect_contrast=round(effect_contrast, 3),
                signal_complexity=signal_complexity,
                baseline_rate=round(baseline_rate, 3),
                effect_scale=round(effect_scale, 3),
                hte_scale=round(hte_scale, 3),
                prognostic_scale=round(prognostic_scale, 3),
                max_aov_ratio=round(max_aov_ratio, 1),
                n_nuisance=n_nuisance,
                n_visitors_per_round=n_visitors,
                n_rounds=n_rounds,
                correction=correction,
                allocation_basis=allocation_basis,
                visitor_schedule=visitor_schedule,
                seed=seed,
                dgp_spec=dgp,
            )
    raise RuntimeError("Failed to sample valid config")


def sample_calibration_config(
    config_id: int, rng: np.random.Generator
) -> SweepConfig:
    """Sample a single-fit calibration sweep config.

    Same DGP-class randomization as ``sample_config`` but with no
    sequential-targeting machinery:

    - ``n_rounds`` fixed to 1 (the calibration sweep does one BCF fit
      per config; rounds don't apply).
    - ``visitor_schedule`` fixed to ``"fixed"`` and no geometric branch.
    - ``n_visitors_per_round`` drawn log-uniform [30k, 750k] — the 4-chain
      hardware ceiling, with no cumulative-VRAM rejection.
    - ``correction`` / ``allocation_basis`` set to neutral defaults
      (they're vestigial for single-fit calibration).
    """
    n_clusters = int(rng.choice([2, 3, 4, 5, 6, 8]))
    positive_fraction = float(rng.uniform(0.10, 0.95))
    effect_contrast = float(rng.uniform(0.05, 0.50))
    signal_complexity = str(rng.choice(["none", "linear", "mixed"]))
    baseline_rate = float(rng.uniform(0.02, 0.12))
    effect_scale = float(np.exp(rng.uniform(np.log(0.2), np.log(5.0))))
    hte_scale = float(rng.uniform(0.0, 1.0))
    prognostic_scale = float(rng.uniform(0.3, 1.0))
    max_aov_ratio = float(rng.uniform(50.0, 200.0))
    n_nuisance = int(rng.choice([0, 3, 5, 8, 12]))
    n_visitors = int(np.exp(rng.uniform(np.log(30_000), np.log(750_000))))
    n_visitors = round(n_visitors / 10_000) * 10_000
    seed = int(rng.integers(20_000, 90_000))
    dgp = _sample_dgp(
        rng, n_clusters, positive_fraction, effect_contrast,
        signal_complexity, hte_scale, prognostic_scale,
    )
    return SweepConfig(
        config_id=config_id,
        n_clusters=n_clusters,
        positive_fraction=round(positive_fraction, 3),
        effect_contrast=round(effect_contrast, 3),
        signal_complexity=signal_complexity,
        baseline_rate=round(baseline_rate, 3),
        effect_scale=round(effect_scale, 3),
        hte_scale=round(hte_scale, 3),
        prognostic_scale=round(prognostic_scale, 3),
        max_aov_ratio=round(max_aov_ratio, 1),
        n_nuisance=n_nuisance,
        n_visitors_per_round=n_visitors,
        n_rounds=1,
        correction=False,
        allocation_basis="segment_mean",
        visitor_schedule="fixed",
        seed=seed,
        dgp_spec=dgp,
    )


# ---------------------------------------------------------------------------
# Build V2GeneratorConfig from DGPSpec
# ---------------------------------------------------------------------------


def _build_mixture_sampler(
    n_clusters: int, n_nuisance: int, dgp: DGPSpec,
) -> MixtureConfig:
    """Build a MixtureConfig using the 4-cluster base as scaffold, extended to n_clusters."""
    # Use 4-cluster or 6-cluster base depending on n_clusters
    if n_clusters <= 4:
        base = _build_4cluster_ecommerce(n_nuisance, 0)
    else:
        base = _build_6cluster_ecommerce(n_nuisance, 0)

    # Replicate/truncate cluster_params to match n_clusters
    base_params = list(base.cluster_params)
    while len(base_params) < n_clusters:
        # Cycle through base params
        base_params.append(base_params[len(base_params) % len(base.cluster_params)])
    cluster_params = tuple(base_params[:n_clusters])

    return MixtureConfig(
        features=base.features,
        weights=dgp.cluster_weights,
        cluster_params=cluster_params,
    )


def build_generator_config(
    sc: SweepConfig,
) -> tuple[V2GeneratorConfig, dict]:
    """Build a V2GeneratorConfig from a SweepConfig with random DGP."""
    dgp = sc.dgp_spec
    assert dgp is not None

    mixture_sampler = _build_mixture_sampler(sc.n_clusters, sc.n_nuisance, dgp)
    driver_info_map = _collect_driver_info_for_profiles(dgp.profiles, mixture_sampler)

    p0_surface, m0_surface, p1_surface_fn, m1_surface_fn = _build_clustered_surfaces(
        mixture_sampler,
        dgp.profiles,
        driver_info_map,
        baseline_rate=sc.baseline_rate,
        effect_scale=sc.effect_scale,
        hte_scale=sc.hte_scale,
        max_aov_ratio=sc.max_aov_ratio,
    )

    config, metadata = _build_scenario(
        template_name="dgp_sweep",
        p0_surface=p0_surface,
        p1_surface_fn=p1_surface_fn,
        metric_id="revenue_per_visitor",
        effect_scale=sc.effect_scale,
        severity_sigma=0.5,
        n_visitors=sc.n_visitors_per_round,
        n_nuisance=sc.n_nuisance,
        treatment_allocation=0.5,
        seed=sc.seed,
        baseline_rate=sc.baseline_rate,
        sampler=mixture_sampler,
        m0_surface=m0_surface,
        m1_surface_fn=m1_surface_fn,
        driver="session_recency",
    )
    metadata["n_clusters"] = sc.n_clusters
    metadata["positive_fraction"] = sc.positive_fraction
    metadata["effect_contrast"] = sc.effect_contrast
    metadata["signal_complexity"] = sc.signal_complexity
    metadata["prognostic_scale"] = sc.prognostic_scale
    return config, metadata


# ---------------------------------------------------------------------------
# Compute ground truth positive fraction for a config
# ---------------------------------------------------------------------------


def compute_true_positive_fraction(sc: SweepConfig) -> float:
    """Generate a small sample and compute the true fraction with tau > 0."""
    gen_config, _ = build_generator_config(sc)
    rng = np.random.default_rng(sc.seed)
    features_df = sample_features(gen_config.feature_sampler, rng, 10_000)
    truth = compute_potential_outcomes(features_df, gen_config.metric_mode, gen_config.revenue_model)
    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
    tau = rpv1 - rpv0
    return float((tau > 0).mean())


# ---------------------------------------------------------------------------
# Runner (reuses pattern from run_targeting_sweep.py)
# ---------------------------------------------------------------------------

PARAM_COLUMNS = [
    "config_id", "n_clusters", "positive_fraction", "effect_contrast",
    "signal_complexity", "baseline_rate", "effect_scale", "hte_scale", "prognostic_scale", "max_aov_ratio",
    "n_nuisance", "n_visitors_per_round", "n_rounds", "n_cumulative",
    "correction", "allocation_basis", "visitor_schedule", "seed", "true_positive_fraction",
]

METRIC_COLUMNS = [
    "final_rpv_policy", "final_rpv_oracle", "final_oracle_gap",
    "final_lift_vs_uniform",
    "final_cate_rmse", "final_gate_rmse", "final_rank_corr",
    "final_tpr", "final_fpr", "final_precision", "final_f1",
    "final_treat_pct", "final_sign_accuracy",
    "final_ci_width", "final_segments_ci_x0",
    "final_n_segments", "final_segment_stability",
    "r1_cate_rmse", "r1_rank_corr", "r1_tpr", "r1_fpr",
    "delta_rmse", "delta_rank_corr", "delta_tpr", "delta_fpr",
    "total_seconds", "mean_bcf_seconds",
]


def _safe(val: float | None) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return ""
    return str(val)


def run_one(
    sc: SweepConfig,
    correction_path: str | None,
    log_fn,
    bcf_overrides: dict | None = None,
) -> tuple[dict, SimulationResult]:
    """Run one config."""
    t0 = time.perf_counter()

    # Register our custom template temporarily
    from pytyche.generators.scenarios import TEMPLATES

    # Build the generator config for this DGP
    gen_config, _meta = build_generator_config(sc)

    def _custom_template(**kwargs):
        return gen_config, _meta

    template_key = f"_dgp_sweep_{sc.config_id}"
    TEMPLATES[template_key] = _custom_template

    try:
        config = TargetingSimConfig(
            template_name=template_key,
            n_rounds=sc.n_rounds,
            n_visitors_per_round=sc.n_visitors_per_round,
            effect_scale=sc.effect_scale,
            baseline_rate=sc.baseline_rate,
            hte_scale=sc.hte_scale,
            epsilon=0.10,
            tree_depth=3,
            n_nuisance=sc.n_nuisance,
            n_correlated=0,
            estimator="gpu",
            visitor_schedule=sc.visitor_schedule,
            seed=sc.seed,
            sbc_correction_path=correction_path if sc.correction else None,
            allocation_basis=sc.allocation_basis,
            **(bcf_overrides or {}),
        )

        result = run_sequential_targeting(config, log_fn=log_fn)
    finally:
        del TEMPLATES[template_key]

    total_time = time.perf_counter() - t0
    final = result.metrics[-1]
    first = result.metrics[0]

    row: dict = {col: getattr(sc, col, "") for col in PARAM_COLUMNS if col != "true_positive_fraction"}
    row["n_cumulative"] = sc.n_cumulative
    row["correction"] = sc.correction

    # Compute true positive fraction
    row["true_positive_fraction"] = round(compute_true_positive_fraction(sc), 3)

    row["final_rpv_policy"] = round(final.rpv_policy, 4)
    row["final_rpv_oracle"] = round(final.rpv_oracle, 4)
    row["final_oracle_gap"] = round(final.rpv_oracle - final.rpv_policy, 4)
    row["final_lift_vs_uniform"] = round(final.rpv_policy - final.rpv_uniform, 4)
    row["final_cate_rmse"] = round(final.cate_rmse, 3)
    row["final_gate_rmse"] = round(final.gate_rmse, 3)
    row["final_rank_corr"] = round(final.cate_rank_corr, 3) if np.isfinite(final.cate_rank_corr) else None
    row["final_tpr"] = round(final.tpr, 3) if np.isfinite(final.tpr) else None
    row["final_fpr"] = round(final.fpr, 3) if np.isfinite(final.fpr) else None
    row["final_precision"] = round(final.precision, 3) if np.isfinite(final.precision) else None
    row["final_f1"] = round(final.f1, 3) if np.isfinite(final.f1) else None
    row["final_treat_pct"] = round(final.treat_fraction * 100, 1)
    row["final_sign_accuracy"] = round(final.bcf_diagnostics["sign_acc"], 3) if final.bcf_diagnostics else None
    row["final_ci_width"] = round(final.corrected_ci_width_mean, 2) if final.corrected_ci_width_mean else None
    row["final_segments_ci_x0"] = final.segments_ci_excludes_zero
    row["final_n_segments"] = final.n_segments
    row["final_segment_stability"] = round(final.segment_stability, 3) if np.isfinite(final.segment_stability) else None

    row["r1_cate_rmse"] = round(first.cate_rmse, 3)
    row["r1_rank_corr"] = round(first.cate_rank_corr, 3) if np.isfinite(first.cate_rank_corr) else None
    row["r1_tpr"] = round(first.tpr, 3) if np.isfinite(first.tpr) else None
    row["r1_fpr"] = round(first.fpr, 3) if np.isfinite(first.fpr) else None

    row["delta_rmse"] = round(final.cate_rmse - first.cate_rmse, 3)
    row["delta_rank_corr"] = round(final.cate_rank_corr - first.cate_rank_corr, 3) if np.isfinite(final.cate_rank_corr) and np.isfinite(first.cate_rank_corr) else None
    row["delta_tpr"] = round(final.tpr - first.tpr, 3) if np.isfinite(final.tpr) and np.isfinite(first.tpr) else None
    row["delta_fpr"] = round(final.fpr - first.fpr, 3) if np.isfinite(final.fpr) and np.isfinite(first.fpr) else None

    row["total_seconds"] = round(total_time, 1)
    row["mean_bcf_seconds"] = round(sum(m.wall_time for m in result.metrics) / len(result.metrics), 1)

    return row, result


# ---------------------------------------------------------------------------
# Running summary
# ---------------------------------------------------------------------------


def _print_running_summary(rows: list[dict], completed: int, total: int, t0: float) -> None:
    elapsed_h = (time.perf_counter() - t0) / 3600
    print(f"\n{'=' * 70}", file=sys.stderr)
    print(f"  Progress: {completed}/{total} ({elapsed_h:.1f}h elapsed)", file=sys.stderr)

    # By true_positive_fraction buckets
    for lo, hi, label in [(0, 0.5, "treat<50%"), (0.5, 0.75, "treat 50-75%"), (0.75, 1.0, "treat>75%")]:
        sub = [r for r in rows if r.get("true_positive_fraction") and lo < float(r["true_positive_fraction"]) <= hi]
        if not sub:
            continue
        tprs = [r["final_tpr"] for r in sub if r["final_tpr"] is not None]
        fprs = [r["final_fpr"] for r in sub if r["final_fpr"] is not None]
        if tprs:
            print(f"  {label} (n={len(sub)}): TPR={np.mean(tprs):.3f}  FPR={np.mean(fprs):.3f}", file=sys.stderr)

    # Correction on vs off
    corr_on = [r for r in rows if r["correction"]]
    corr_off = [r for r in rows if not r["correction"]]
    if corr_on and corr_off:
        tpr_on = np.mean([r["final_tpr"] for r in corr_on if r["final_tpr"] is not None])
        fpr_on = np.mean([r["final_fpr"] for r in corr_on if r["final_fpr"] is not None])
        tpr_off = np.mean([r["final_tpr"] for r in corr_off if r["final_tpr"] is not None])
        fpr_off = np.mean([r["final_fpr"] for r in corr_off if r["final_fpr"] is not None])
        print(f"  corr ON  (n={len(corr_on)}): TPR={tpr_on:.3f}  FPR={fpr_on:.3f}", file=sys.stderr)
        print(f"  corr OFF (n={len(corr_off)}): TPR={tpr_off:.3f}  FPR={fpr_off:.3f}", file=sys.stderr)

    print(f"{'=' * 70}\n", file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Variable-DGP sequential targeting sweep")
    parser.add_argument("--n-configs", type=int, default=120)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--correction-path", type=str, default="runs/sweep_20260317_031240/corrections/")
    parser.add_argument("--master-seed", type=int, default=2026_0320)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-from", type=int, default=0)
    parser.add_argument(
        "--paired-allocation", action="store_true",
        help="Run each DGP config twice (segment_mean + individual) for paired comparison",
    )
    parser.add_argument(
        "--paired-correction", action="store_true",
        help="Run each DGP config twice (correction ON + OFF) for paired comparison",
    )
    parser.add_argument(
        "--force-segment-mean", action="store_true",
        help="Force all configs to use segment_mean allocation basis",
    )
    parser.add_argument("--num-burnin", type=int, default=None, help="Override BCF burnin iterations")
    parser.add_argument("--num-mcmc", type=int, default=None, help="Override BCF MCMC iterations")
    parser.add_argument("--num-chains", type=int, default=None, help="Override BCF chain count")
    args = parser.parse_args()

    rng = np.random.default_rng(args.master_seed)

    if args.paired_allocation:
        base_configs = [sample_config(i, rng) for i in range(args.n_configs)]
        configs = []
        for i, bc in enumerate(base_configs):
            configs.append(replace(bc, config_id=i * 2, allocation_basis="segment_mean"))
            configs.append(replace(bc, config_id=i * 2 + 1, allocation_basis="individual"))
    elif args.paired_correction:
        base_configs = [sample_config(i, rng) for i in range(args.n_configs)]
        configs = []
        for i, bc in enumerate(base_configs):
            bc_base = replace(bc, allocation_basis="segment_mean") if args.force_segment_mean else bc
            configs.append(replace(bc_base, config_id=i * 2, correction=True))
            configs.append(replace(bc_base, config_id=i * 2 + 1, correction=False))
    else:
        configs = [sample_config(i, rng) for i in range(args.n_configs)]
        if args.force_segment_mean:
            configs = [replace(c, allocation_basis="segment_mean") for c in configs]

    if args.dry_run:
        print(f"Sampled {len(configs)} variable-DGP configs:\n")
        header = f"{'id':>4} {'clust':>5} {'pos%':>5} {'contr':>5} {'signal':>6} {'eff':>5} {'base':>5} {'hte':>5} {'prog':>5} {'nuis':>4} {'n_vis':>7} {'rnds':>4} {'cum':>8} {'corr':>4} {'alloc':>8} {'seed':>6}"
        print(header)
        print("-" * len(header))
        for sc in configs:
            alloc_short = "seg_m" if sc.allocation_basis == "segment_mean" else "indiv"
            print(
                f"{sc.config_id:4d} {sc.n_clusters:5d} {sc.positive_fraction:5.2f} "
                f"{sc.effect_contrast:5.3f} {sc.signal_complexity:>6} {sc.effect_scale:5.2f} "
                f"{sc.baseline_rate:5.3f} {sc.hte_scale:5.2f} {sc.prognostic_scale:5.2f} {sc.n_nuisance:4d} "
                f"{sc.n_visitors_per_round:7,d} {sc.n_rounds:4d} {sc.n_cumulative:8,d} "
                f"{'Y' if sc.correction else 'N':>4} {alloc_short:>8} {sc.seed:6d}"
            )

        # Stats
        pos_fracs = [sc.positive_fraction for sc in configs]
        n_clusts = [sc.n_clusters for sc in configs]
        cums = [sc.n_cumulative for sc in configs]
        print(f"\nPositive fraction: min={min(pos_fracs):.2f}  median={np.median(pos_fracs):.2f}  max={max(pos_fracs):.2f}")
        print(f"N clusters: {sorted(set(n_clusts))}")
        print(f"Cumulative: min={min(cums):,d}  median={int(np.median(cums)):,d}  max={max(cums):,d}")
        n_seg_mean = sum(1 for sc in configs if sc.allocation_basis == "segment_mean")
        print(f"Allocation: {n_seg_mean} segment_mean / {len(configs) - n_seg_mean} individual")

        # Spot-check: compute true positive fraction for first 5
        print(f"\nTrue positive fraction (first 5 configs):")
        for sc in configs[:5]:
            try:
                tpf = compute_true_positive_fraction(sc)
                print(f"  config {sc.config_id}: pos_frac_param={sc.positive_fraction:.2f}  true_pos_frac={tpf:.3f}")
            except Exception as e:
                print(f"  config {sc.config_id}: ERROR — {e}")
        return

    # Output directory
    if args.output_dir:
        sweep_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        sweep_dir = Path("runs") / f"dgp_sweep_{timestamp}"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    correction_path = args.correction_path
    if any(sc.correction for sc in configs):
        cp = Path(correction_path)
        if not cp.is_dir():
            print(f"ERROR: correction path not found: {cp}", file=sys.stderr)
            sys.exit(1)

    # Save configs (without dgp_spec which has lambdas)
    configs_data = []
    for sc in configs:
        d = {k: v for k, v in asdict(sc).items() if k != "dgp_spec"}
        if sc.dgp_spec:
            d["dgp_profiles"] = [
                {"conv_delta": p.conversion_delta, "sev_delta": p.severity_delta}
                for p in sc.dgp_spec.profiles
            ]
            d["dgp_weights"] = list(sc.dgp_spec.cluster_weights)
        configs_data.append(d)
    (sweep_dir / "configs.json").write_text(json.dumps(configs_data, indent=2, default=str) + "\n")

    all_columns = PARAM_COLUMNS + METRIC_COLUMNS
    csv_path = sweep_dir / "aggregate.csv"
    write_header = not csv_path.exists() or args.resume_from == 0

    # BCF parameter overrides from CLI
    bcf_overrides: dict = {}
    if args.num_burnin is not None:
        bcf_overrides["num_burnin"] = args.num_burnin
    if args.num_mcmc is not None:
        bcf_overrides["num_mcmc"] = args.num_mcmc
    if args.num_chains is not None:
        bcf_overrides["num_chains"] = args.num_chains

    print(f"Variable-DGP Targeting Sweep", file=sys.stderr)
    print(f"  configs: {len(configs)}", file=sys.stderr)
    if bcf_overrides:
        print(f"  bcf overrides: {bcf_overrides}", file=sys.stderr)
    print(f"  output: {sweep_dir}/", file=sys.stderr)
    print(file=sys.stderr)

    completed = 0
    failed = 0
    all_rows: list[dict] = []
    sweep_t0 = time.perf_counter()

    with open(csv_path, "a" if args.resume_from > 0 else "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_columns, extrasaction="ignore")
        if write_header:
            writer.writeheader()
            f.flush()

        for sc in configs:
            if sc.config_id < args.resume_from:
                continue

            elapsed = time.perf_counter() - sweep_t0
            rate = completed / elapsed if elapsed > 0 and completed > 0 else 0
            remaining = len(configs) - sc.config_id
            eta_h = (remaining / rate / 3600) if rate > 0 else 0

            print(
                f"[{sc.config_id + 1}/{len(configs)}] "
                f"{sc.n_clusters}clust pos={sc.positive_fraction:.2f} "
                f"contr={sc.effect_contrast:.3f} {sc.signal_complexity} "
                f"eff={sc.effect_scale:.2f} "
                f"n={sc.n_visitors_per_round:,d}×{sc.n_rounds} "
                f"corr={'Y' if sc.correction else 'N'} "
                f"alloc={'seg_m' if sc.allocation_basis == 'segment_mean' else 'indiv'}"
                f"  (ETA {eta_h:.1f}h)",
                file=sys.stderr,
            )

            def log_fn(round_idx: int, msg: str) -> None:
                print(f"    [{round_idx + 1}/{sc.n_rounds}] {msg}", file=sys.stderr)

            try:
                row, result = run_one(sc, correction_path, log_fn, bcf_overrides=bcf_overrides)

                csv_row = {k: _safe(v) if isinstance(v, (float, type(None))) else v for k, v in row.items()}
                writer.writerow(csv_row)
                f.flush()

                # Per-config JSON
                config_dir = sweep_dir / f"config_{sc.config_id:04d}"
                config_dir.mkdir(exist_ok=True)
                config_summary = {
                    "sweep_config": {k: v for k, v in asdict(sc).items() if k != "dgp_spec"},
                    "true_positive_fraction": row.get("true_positive_fraction"),
                    "rounds": [build_round_summary(rr) for rr in result.rounds],
                }
                (config_dir / "summary.json").write_text(
                    json.dumps(config_summary, indent=2, default=str) + "\n"
                )

                completed += 1
                all_rows.append(row)
                tpf = row.get("true_positive_fraction", "?")
                print(
                    f"    done — true_pos={tpf} gap={row['final_oracle_gap']:.2f} "
                    f"TPR={_safe(row['final_tpr'])} FPR={_safe(row['final_fpr'])} "
                    f"F1={_safe(row['final_f1'])} "
                    f"({row['total_seconds']:.0f}s)",
                    file=sys.stderr,
                )

                if completed % 10 == 0:
                    _print_running_summary(all_rows, completed, len(configs), sweep_t0)

            except Exception as e:
                failed += 1
                print(f"    FAILED: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc(file=sys.stderr)
                error_row = {col: getattr(sc, col, "") for col in PARAM_COLUMNS if hasattr(sc, col)}
                error_row["n_cumulative"] = sc.n_cumulative
                error_row["correction"] = sc.correction
                error_row["total_seconds"] = -1
                writer.writerow(error_row)
                f.flush()

    total_time = time.perf_counter() - sweep_t0
    print(f"\nSweep complete: {completed} ok, {failed} failed, {total_time / 3600:.1f}h", file=sys.stderr)
    print(f"Results: {sweep_dir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
