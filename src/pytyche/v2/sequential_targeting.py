"""Sequential targeting simulator — Thompson sampling on BCF posteriors.

Implements the "flywheel" loop from the sequential-targeting concept doc:
better CATE estimates → better targeting → more informative data → better estimates.

Each round:
1. Generate fresh visitors from the template's feature/outcome surfaces.
2. Assign treatment via a segment-level Thompson rule (or uniform in round 1).
3. Sample observed outcomes from true potential outcomes.
4. Fit joint hurdle BCF on ALL accumulated data (with per-visitor propensities).
5. Fit a shallow policy tree on current-round CATE estimates → segments.
6. Derive per-segment P(τ>0) from full posterior → next round's allocation.

Phase 1 MVP: binary treatment, hurdle (RPV) metric, reversal scenario.

Public API
----------
    run_sequential_targeting(config) -> list[RoundMetrics]
    TargetingSimConfig — simulation parameters
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm as sp_norm, spearmanr
from sklearn.tree import DecisionTreeRegressor

from stochtree.hurdle_bcf import HurdleBCFModel

from pytyche.v2.generate_core import (
    MetricMode,
    V2GeneratorConfig,
    compute_potential_outcomes,
    sample_features,
)
from pytyche.v2.generate_scenarios import TEMPLATES


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TargetingSimConfig:
    """Configuration for the sequential targeting simulation."""

    template_name: str
    n_rounds: int = 5
    n_visitors_per_round: int = 10_000
    effect_scale: float = 1.0
    baseline_rate: float = 0.05
    hte_scale: float = 1.0
    epsilon: float = 0.10
    tree_depth: int = 2
    seed: int = 42
    # Feature space control
    n_nuisance: int = 5
    n_correlated: int = 0
    # Scheduling: "fixed" or "geometric" (visitors double each round)
    visitor_schedule: str = "fixed"
    # BCF params (joint hurdle defaults)
    num_trees_mu: int = 200
    num_trees_tau: int = 50
    num_gfr: int = 10
    num_burnin: int = 100
    num_mcmc: int = 200


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SegmentRule:
    """A fitted policy tree that maps features → treatment probability."""

    tree: DecisionTreeRegressor
    leaf_treat_prob: dict[int, float]  # leaf_id → P(τ>0), clipped
    feature_names: list[str]


@dataclasses.dataclass
class RoundData:
    """Observed and true data for one round."""

    X: np.ndarray             # (n, d) feature matrix
    Z: np.ndarray             # (n,) treatment indicator {0, 1}
    Y_rev: np.ndarray         # (n,) observed revenue
    propensities: np.ndarray  # (n,) per-visitor propensity
    rpv0: np.ndarray          # (n,) true control expected RPV
    rpv1: np.ndarray          # (n,) true treatment expected RPV
    true_tau: np.ndarray      # (n,) true CATE = rpv1 - rpv0


@dataclasses.dataclass
class RoundMetrics:
    """Metrics for one round of the sequential targeting simulation."""

    round_idx: int
    # Lift metrics (from true potential outcomes)
    rpv_policy: float       # mean RPV under this round's policy
    rpv_oracle: float       # mean RPV under oracle policy
    rpv_uniform: float      # mean RPV under 50/50
    realized_mean_rev: float  # mean observed revenue this round
    # Estimation quality
    cate_rmse: float
    cate_rank_corr: float
    gate_rmse: float        # size-weighted RMSE across CATE quartile buckets
    gate_rank_corr: float   # Spearman rho across quartile buckets
    # Policy quality
    policy_accuracy: float  # frac matching oracle assignment
    treat_fraction: float   # frac assigned to treatment
    n_segments: int
    segment_stability: float  # Jaccard vs previous round (NaN for round 1)
    wall_time: float        # BCF fit time in seconds
    n_visitors: int         # visitors this round (varies with geometric schedule)
    tree_depth: int         # policy tree depth this round
    # Propensity diagnostics
    propensity_min: float
    propensity_max: float


@dataclasses.dataclass
class RoundResult:
    """Full round output: metrics + data needed for segment detail charts."""

    metrics: RoundMetrics
    segments: SegmentRule
    round_data: RoundData
    tau_hat: np.ndarray       # (n,) estimated CATEs for this round's visitors


@dataclasses.dataclass
class SimulationResult:
    """Full simulation output."""

    rounds: list[RoundResult]
    config: TargetingSimConfig

    @property
    def metrics(self) -> list[RoundMetrics]:
        return [r.metrics for r in self.rounds]


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def _round_n_visitors(config: TargetingSimConfig, round_idx: int) -> int:
    """Visitor count for this round: fixed or geometric doubling."""
    if config.visitor_schedule == "geometric":
        return config.n_visitors_per_round * (2 ** round_idx)
    return config.n_visitors_per_round


def _get_template_config(
    config: TargetingSimConfig,
) -> tuple[Any, dict[str, Any]]:
    """Get a V2GeneratorConfig from the template, extracting what we need."""
    template_fn = TEMPLATES[config.template_name]
    gen_config, meta = template_fn(
        metric_id="revenue_per_visitor",
        effect_scale=config.effect_scale,
        baseline_rate=config.baseline_rate,
        hte_scale=config.hte_scale,
        seed=config.seed,
        n_visitors=config.n_visitors_per_round,
        n_nuisance=config.n_nuisance,
        n_correlated=config.n_correlated,
    )
    return gen_config, meta


def _assign_uniform(
    n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Round 1: balanced random assignment."""
    Z = rng.integers(0, 2, size=n).astype(float)
    propensities = np.full(n, 0.5)
    return Z, propensities


def _assign_by_segments(
    X: np.ndarray,
    segments: SegmentRule,
    epsilon: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Rounds 2+: segment-level Thompson allocation."""
    leaf_ids = segments.tree.apply(X)
    propensities = np.array([
        segments.leaf_treat_prob[lid] for lid in leaf_ids
    ])
    Z = (rng.random(len(X)) < propensities).astype(float)
    return Z, propensities


def _sample_outcomes(
    Z: np.ndarray,
    truth: Any,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample observed revenue from true potential outcomes.

    Bernoulli conversion × LogNormal severity.
    m0_values/m1_values are E[Y|Y>0] for LogNormal, so:
        log_mu = log(E[Y|Y>0]) - sigma²/2
    """
    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert

    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))

    return np.where(converted, severity, 0.0)


def _fit_bcf(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    pi_train: np.ndarray,
    config: TargetingSimConfig,
) -> dict[str, np.ndarray]:
    """Fit joint hurdle BCF with per-visitor propensities.

    Returns dict with:
        rpv_cates: (n,) posterior mean CATE
        rpv_cate_samples: (n, S) full posterior samples for Thompson rule
    """
    total_mcmc = config.num_burnin + config.num_mcmc

    model = HurdleBCFModel()
    model.sample(
        X_train=X,
        Z_train=Z,
        y_train=Y_rev,
        pi_train=pi_train,
        num_trees_mu=config.num_trees_mu,
        num_trees_tau=config.num_trees_tau,
        alpha_mu=0.95,
        beta_mu=2.0,
        alpha_tau=0.25,
        beta_tau=3.0,
        num_gfr=config.num_gfr,
        num_mcmc=total_mcmc,
        random_seed=config.seed,
    )

    # Discard GFR + burn-in, retain only post-warmup MCMC samples
    burn_in = model.num_gfr + config.num_burnin
    mu_b = model.mu_binary_samples[:, burn_in:]   # (n, S)
    mu_c = model.mu_cont_samples[:, burn_in:]     # (n, S)
    tau_b = model.tau_binary_samples[:, burn_in:]  # (n, S)
    tau_c = model.tau_cont_samples[:, burn_in:]    # (n, S)
    s2 = model.sigma2_samples[burn_in:]            # (S,)

    # Conversion probabilities — raw probit scale
    p0 = sp_norm.cdf(mu_b)
    p1 = sp_norm.cdf(mu_b + tau_b)

    # Expected severity — lognormal E[Y] = exp(mu + sigma²/2)
    sev0 = np.exp(mu_c + s2[np.newaxis, :] / 2.0)
    sev1 = np.exp(mu_c + tau_c + s2[np.newaxis, :] / 2.0)

    # Per-sample RPV CATEs
    rpv_cate_samples = p1 * sev1 - p0 * sev0  # (n, S)

    return {
        "rpv_cates": rpv_cate_samples.mean(axis=1),
        "rpv_cate_samples": rpv_cate_samples,
    }


def _fit_policy_tree(
    X: np.ndarray,
    tau_hat: np.ndarray,
    rpv_cate_samples: np.ndarray,
    depth: int,
    epsilon: float,
    feature_names: list[str],
) -> SegmentRule:
    """Fit a shallow decision tree on estimated CATEs, derive Thompson probs.

    The tree partitions visitors into segments. For each segment (leaf),
    we compute P(τ>0) from the full posterior samples and clip to [ε/2, 1-ε/2].
    """
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=50)
    tree.fit(X, tau_hat)

    leaf_ids = tree.apply(X)
    unique_leaves = np.unique(leaf_ids)
    clip_lo = epsilon / 2
    clip_hi = 1 - epsilon / 2

    leaf_treat_prob: dict[int, float] = {}
    for lid in unique_leaves:
        mask = leaf_ids == lid
        # Mean CATE per posterior sample within this segment
        seg_means_per_sample = rpv_cate_samples[mask].mean(axis=0)  # (S,)
        p_benefit = float((seg_means_per_sample > 0).mean())
        leaf_treat_prob[lid] = float(np.clip(p_benefit, clip_lo, clip_hi))

    return SegmentRule(
        tree=tree,
        leaf_treat_prob=leaf_treat_prob,
        feature_names=feature_names,
    )


def _segment_jaccard(
    X: np.ndarray,
    seg_a: SegmentRule | None,
    seg_b: SegmentRule | None,
) -> float:
    """Jaccard similarity of segment assignments between two policy trees."""
    if seg_a is None or seg_b is None:
        return float("nan")
    ids_a = seg_a.tree.apply(X)
    ids_b = seg_b.tree.apply(X)
    # Compare binary treatment decisions (prob > 0.5 → treat)
    treat_a = np.array([seg_a.leaf_treat_prob[lid] > 0.5 for lid in ids_a])
    treat_b = np.array([seg_b.leaf_treat_prob[lid] > 0.5 for lid in ids_b])
    intersection = (treat_a & treat_b).sum()
    union = (treat_a | treat_b).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def _compute_gate(
    tau_hat: np.ndarray,
    true_tau: np.ndarray,
    n_quantiles: int = 4,
) -> tuple[float, float]:
    """Compute GATE RMSE and rank correlation across quantile buckets.

    Buckets visitors by estimated CATE rank, computes mean true vs. estimated
    CATE per bucket, returns size-weighted RMSE and Spearman rho.
    """
    n = len(tau_hat)
    ranks = np.argsort(np.argsort(tau_hat))
    bucket_ids = np.minimum(ranks * n_quantiles // n, n_quantiles - 1)

    est_gates = []
    true_gates = []
    sizes = []
    for q in range(n_quantiles):
        mask = bucket_ids == q
        size = int(mask.sum())
        if size == 0:
            continue
        est_gates.append(float(tau_hat[mask].mean()))
        true_gates.append(float(true_tau[mask].mean()))
        sizes.append(size)

    est_arr = np.array(est_gates)
    true_arr = np.array(true_gates)
    sizes_arr = np.array(sizes)

    errors = est_arr - true_arr
    gate_rmse = float(np.sqrt(np.average(errors**2, weights=sizes_arr)))

    if len(est_arr) > 2 and np.std(true_arr) > 1e-12:
        corr, _ = spearmanr(est_arr, true_arr)
        gate_rank_corr = float(corr) if np.isfinite(corr) else float("nan")
    else:
        gate_rank_corr = float("nan")

    return gate_rmse, gate_rank_corr


def _compute_round_metrics(
    round_idx: int,
    round_data: RoundData,
    tau_hat: np.ndarray,
    segments: SegmentRule,
    prev_segments: SegmentRule | None,
    wall_time: float,
    n_visitors: int,
    tree_depth: int,
) -> RoundMetrics:
    """Compute all metrics for one round."""
    rpv0 = round_data.rpv0
    rpv1 = round_data.rpv1
    true_tau = round_data.true_tau
    Z = round_data.Z

    # Expected RPV under different policies
    rpv_policy = float(np.mean(Z * rpv1 + (1 - Z) * rpv0))
    rpv_oracle = float(np.mean(np.where(true_tau > 0, rpv1, rpv0)))
    rpv_uniform = float(np.mean(0.5 * rpv1 + 0.5 * rpv0))
    realized_mean_rev = float(np.mean(round_data.Y_rev))

    # CATE estimation quality
    cate_rmse = float(np.sqrt(np.mean((tau_hat - true_tau) ** 2)))
    if np.std(true_tau) > 1e-12:
        corr, _ = spearmanr(tau_hat, true_tau)
        cate_rank_corr = float(corr) if np.isfinite(corr) else float("nan")
    else:
        cate_rank_corr = float("nan")

    # GATE metrics: bucket by estimated CATE quartiles, compare group means
    gate_rmse, gate_rank_corr = _compute_gate(tau_hat, true_tau, n_quantiles=4)

    # Policy quality: fraction matching oracle
    oracle_Z = (true_tau > 0).astype(float)
    policy_accuracy = float(np.mean(Z == oracle_Z))
    treat_fraction = float(np.mean(Z))

    # Segment info
    n_segments = len(segments.leaf_treat_prob)
    stability = _segment_jaccard(round_data.X, prev_segments, segments)

    # Propensity diagnostics
    pi = round_data.propensities

    return RoundMetrics(
        round_idx=round_idx,
        rpv_policy=rpv_policy,
        rpv_oracle=rpv_oracle,
        rpv_uniform=rpv_uniform,
        realized_mean_rev=realized_mean_rev,
        cate_rmse=cate_rmse,
        cate_rank_corr=cate_rank_corr,
        gate_rmse=gate_rmse,
        gate_rank_corr=gate_rank_corr,
        policy_accuracy=policy_accuracy,
        treat_fraction=treat_fraction,
        n_segments=n_segments,
        segment_stability=stability,
        wall_time=wall_time,
        n_visitors=n_visitors,
        tree_depth=tree_depth,
        propensity_min=float(pi.min()),
        propensity_max=float(pi.max()),
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run_sequential_targeting(
    config: TargetingSimConfig,
    log_fn: Any = None,
) -> SimulationResult:
    """Run the sequential targeting simulation.

    Parameters
    ----------
    config : TargetingSimConfig
        Simulation parameters.
    log_fn : callable, optional
        Called with (round_idx, message) for progress logging.

    Returns
    -------
    SimulationResult
        Full results including per-round metrics, segments, and data.
    """
    import time

    gen_config, _meta = _get_template_config(config)

    all_X: list[np.ndarray] = []
    all_Z: list[np.ndarray] = []
    all_Y: list[np.ndarray] = []
    all_pi: list[np.ndarray] = []

    round_results: list[RoundResult] = []
    current_segments: SegmentRule | None = None

    for round_idx in range(config.n_rounds):
        rng = np.random.default_rng(config.seed + round_idx + 1)
        n_this_round = _round_n_visitors(config, round_idx)

        if log_fn:
            log_fn(round_idx, f"generating {n_this_round:,d} visitors")

        # 1. Generate fresh visitors
        features_df = sample_features(
            gen_config.feature_sampler, rng, n_this_round
        )
        truth = compute_potential_outcomes(
            features_df, gen_config.metric_mode, gen_config.revenue_model
        )

        # Drop cluster_id AFTER truth computation (surfaces may reference it)
        features_df = features_df.drop(columns=["cluster_id"], errors="ignore")

        # Encode categoricals (same as extract_hurdle_inputs in calibration)
        features_encoded = pd.get_dummies(features_df, drop_first=True)
        features_encoded = features_encoded.reindex(
            sorted(features_encoded.columns), axis=1
        )
        X = features_encoded.values.astype(float)
        feature_names = list(features_encoded.columns)

        # True expected RPV per visitor
        rpv0 = truth.p0_values * truth.m0_values
        rpv1 = truth.p1_values * truth.m1_values
        true_tau = rpv1 - rpv0

        # 2. Assign treatment
        if round_idx == 0 or current_segments is None:
            Z, pi = _assign_uniform(len(X), rng)
        else:
            Z, pi = _assign_by_segments(X, current_segments, config.epsilon, rng)

        # 3. Sample outcomes
        Y_rev = _sample_outcomes(Z, truth, rng)

        # 4. Accumulate
        all_X.append(X)
        all_Z.append(Z)
        all_Y.append(Y_rev)
        all_pi.append(pi)

        # 5. Fit BCF on ALL accumulated data
        if log_fn:
            log_fn(round_idx, "fitting BCF")

        X_all = np.vstack(all_X)
        Z_all = np.concatenate(all_Z)
        Y_all = np.concatenate(all_Y)
        pi_all = np.concatenate(all_pi)

        t0 = time.perf_counter()
        estimates = _fit_bcf(X_all, Z_all, Y_all, pi_all, config)
        fit_time = time.perf_counter() - t0

        # 6. Policy tree on CURRENT round's visitors
        n_this = len(X)
        tau_hat_this = estimates["rpv_cates"][-n_this:]
        cate_samples_this = estimates["rpv_cate_samples"][-n_this:]

        prev_segments = current_segments
        current_segments = _fit_policy_tree(
            X, tau_hat_this, cate_samples_this,
            config.tree_depth, config.epsilon, feature_names,
        )

        # 7. Metrics
        round_data = RoundData(X, Z, Y_rev, pi, rpv0, rpv1, true_tau)
        m = _compute_round_metrics(
            round_idx, round_data, tau_hat_this,
            current_segments, prev_segments, fit_time,
            n_visitors=n_this_round, tree_depth=config.tree_depth,
        )
        round_results.append(RoundResult(
            metrics=m,
            segments=current_segments,
            round_data=round_data,
            tau_hat=tau_hat_this,
        ))

        if log_fn:
            log_fn(
                round_idx,
                f"done — n={m.n_visitors:,d}, "
                f"RMSE={m.cate_rmse:.3f}, GATE={m.gate_rmse:.3f}, "
                f"lift={m.rpv_policy - m.rpv_uniform:.4f}, "
                f"oracle_gap={m.rpv_oracle - m.rpv_policy:.4f}, "
                f"treat%={m.treat_fraction:.1%}, "
                f"pi=[{m.propensity_min:.2f},{m.propensity_max:.2f}], "
                f"BCF {fit_time:.1f}s",
            )

    return SimulationResult(rounds=round_results, config=config)
