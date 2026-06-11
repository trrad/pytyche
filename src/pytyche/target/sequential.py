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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm as sp_norm
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeClassifier

# `from stochtree.hurdle_bcf import HurdleBCFModel` moved into _fit_joint_hurdle
# (around line 311) — only the "joint" C++ estimator path needs it. Module-level
# import made stochtree a transitive requirement for anyone importing pytyche at
# all (via pytyche/__init__.py's eager `from pytyche.target.sequential import
# run_sequential_targeting, TargetingSimConfig`), which broke pure-GPU consumers
# like the calibration sweep that don't touch the joint estimator.
from pytyche.generators.core import (
    compute_potential_outcomes,
    sample_features,
)
from pytyche.generators.scenarios import TEMPLATES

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
    tree_depth: int = 3
    seed: int = 42
    # Feature space control
    n_nuisance: int = 5
    n_correlated: int = 0
    # Scheduling: "fixed" or "geometric" (visitors double each round)
    visitor_schedule: str = "fixed"
    # Estimator: "joint" (C++ HurdleBCFModel) or "gpu" (JAX GPU hurdle)
    estimator: str = "joint"
    # BCF params (joint hurdle defaults)
    num_trees_mu: int = 200
    num_trees_tau: int = 50
    num_gfr: int = 10
    num_burnin: int = 100
    num_mcmc: int = 200
    num_chains: int = 4
    # Diagnostics: retain fitted model objects for posterior inspection
    return_models: bool = False
    # SBC correction: path to directory with coverage_correction.json and
    # ptau_correction.json from fit_sbc_correction.py
    sbc_correction_path: str | None = None
    # Allocation basis: "segment_mean" (P(segment-mean τ > 0)) or
    # "individual" (fraction of individual posterior samples > 0).
    # segment_mean is correct for segment-level policy evolution;
    # individual is per-visitor Thompson sampling.
    allocation_basis: str = "segment_mean"
    # Adaptive tau tree count: compute T from coverage formula based on n
    adaptive_tau_trees: bool = False
    d_tau_est: float = 3.0       # initial CATE dimensionality estimate
    sigma_tau_est: float = 0.5   # initial CATE heterogeneity estimate
    max_trees_tau: int = 400     # VRAM ceiling for adaptive T


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SegmentRule:
    """A fitted policy tree that maps features → treatment probability."""

    tree: DecisionTreeClassifier
    leaf_treat_prob: dict[int, float]  # leaf_id → P(τ>0), clipped
    feature_names: list[str]
    # Corrected CI per segment: leaf_id → (ci_lo, ci_hi, ci_excludes_zero)
    leaf_corrected_ci: dict[int, tuple[float, float, bool]] = dataclasses.field(
        default_factory=dict,
    )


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
    cluster_ids: np.ndarray | None = None  # (n,) cluster membership (if available)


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
    # Classification quality: treat/hold as binary decision vs oracle
    tpr: float = float("nan")             # true positive rate (correctly treated)
    fpr: float = float("nan")             # false positive rate (treated when should hold)
    precision: float = float("nan")       # of those treated, fraction truly positive
    recall: float = float("nan")          # = TPR
    f1: float = float("nan")
    # BCF CATE recovery diagnostics (None if not computed)
    bcf_diagnostics: dict[str, Any] | None = None
    # Corrected coverage metrics (populated when SBC corrections available)
    corrected_ci_level: float | None = None       # nominal level requested after correction
    corrected_ci_width_mean: float | None = None   # mean corrected CI width across visitors
    segments_ci_excludes_zero: int | None = None    # segments where corrected CI excludes 0
    # Adaptive tau trees (populated when adaptive_tau_trees=True)
    num_trees_tau: int | None = None


@dataclasses.dataclass
class RoundResult:
    """Full round output: metrics + data needed for segment detail charts."""

    metrics: RoundMetrics
    segments: SegmentRule
    round_data: RoundData
    tau_hat: np.ndarray       # (n,) estimated CATEs for this round's visitors
    model_data: dict[str, Any] | None = None  # raw model for diagnostics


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
    *,
    return_model: bool = False,
    d_tau_est: float | None = None,
    sigma_tau_est: float | None = None,
) -> dict[str, Any]:
    """Fit hurdle BCF with per-visitor propensities.

    Branches on config.estimator:
        "joint" — C++ HurdleBCFModel (shared tree structure, Z-weighted tau)
        "gpu"   — JAX GPU joint hurdle BCF (adaptive coding, basis-weighted suff stats)

    Returns dict with:
        rpv_cates: (n,) posterior mean CATE
        rpv_cate_samples: (n, S) full posterior samples for Thompson rule
        model: (optional) fitted model object, only if return_model=True
    """
    if config.estimator == "joint":
        return _fit_bcf_joint(X, Z, Y_rev, pi_train, config, return_model=return_model)
    elif config.estimator == "gpu":
        return _fit_bcf_gpu(
            X, Z, Y_rev, pi_train, config, return_model=return_model,
            d_tau_est=d_tau_est, sigma_tau_est=sigma_tau_est,
        )
    else:
        raise ValueError(f"Unknown estimator: {config.estimator!r}")


def _fit_bcf_joint(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    pi_train: np.ndarray,
    config: TargetingSimConfig,
    *,
    return_model: bool = False,
) -> dict[str, Any]:
    """Fit joint hurdle BCF (C++ HurdleBCFModel)."""
    # Lazy import — stochtree is an optional dep (cpu-bcf extra).
    from stochtree.hurdle_bcf import (  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
        HurdleBCFModel,
    )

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

    # Conversion probabilities — adaptive coding basis
    b0, b1 = -0.5, 0.5
    p0 = sp_norm.cdf(mu_b + b0 * tau_b)
    p1 = sp_norm.cdf(mu_b + b1 * tau_b)

    # Expected severity — lognormal E[Y] = exp(mu + sigma²/2)
    sev0 = np.exp(mu_c + b0 * tau_c + s2[np.newaxis, :] / 2.0)
    sev1 = np.exp(mu_c + b1 * tau_c + s2[np.newaxis, :] / 2.0)

    # Per-sample RPV CATEs
    rpv_cate_samples = p1 * sev1 - p0 * sev0  # (n, S)

    result: dict[str, Any] = {
        "rpv_cates": rpv_cate_samples.mean(axis=1),
        "rpv_cate_samples": rpv_cate_samples,
    }
    if return_model:
        result["model"] = model
    return result


def _fit_bcf_gpu(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    pi_train: np.ndarray,
    config: TargetingSimConfig,
    *,
    return_model: bool = False,
    d_tau_est: float | None = None,
    sigma_tau_est: float | None = None,
) -> dict[str, Any]:
    """Fit GPU joint shared-tree hurdle BCF (JAX)."""
    from pytyche.bcf.config import GPUBCFConfig, compute_num_trees_tau

    # Pre-L1 internal consumer: uses the private raw-array core directly (builds arrays in its round loop).
    # Rebuilt on the public surface by sequential-experiment-api.
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    # Adaptive tau tree count from coverage formula
    num_tau = config.num_trees_tau
    if config.adaptive_tau_trees:
        num_tau = compute_num_trees_tau(
            n=len(X),
            d_tau=d_tau_est if d_tau_est is not None else config.d_tau_est,
            sigma_tau=sigma_tau_est if sigma_tau_est is not None else config.sigma_tau_est,
            ceiling=config.max_trees_tau,
        )

    gpu_config = GPUBCFConfig(
        num_burnin=config.num_burnin,
        num_mcmc=config.num_mcmc,
        num_trees_mu=config.num_trees_mu,
        num_trees_tau=num_tau,
        num_chains=config.num_chains,
        num_gfr_sweeps=config.num_gfr,
        random_seed=config.seed,
        # Pre-L1 loop consumes only the composed RPV contrasts — skip the
        # per-round channel-draw transfer (library default is now True).
        retain_channel_samples=False,
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, pi_train, gpu_config)

    # RPV CATEs already composed on GPU
    out: dict[str, Any] = {
        "rpv_cates": result.rpv_cate_samples.mean(axis=1),
        "rpv_cate_samples": result.rpv_cate_samples,
        "num_trees_tau": gpu_config.num_trees_tau,
    }
    if return_model:
        out["gpu_result"] = result
    return out


def _load_sbc_corrections(
    correction_path: str,
) -> dict[str, dict]:
    """Load isotonic SBC corrections from a directory.

    Returns dict with keys 'ptau' and/or 'coverage', each containing
    x_thresholds and y_values for np.interp.

    Raises FileNotFoundError if the directory doesn't exist.
    Warns if expected correction files are missing.
    """
    import json
    import warnings

    path = Path(correction_path)
    if not path.is_dir():
        raise FileNotFoundError(
            f"SBC correction directory does not exist: {path}"
        )

    corrections: dict[str, dict] = {}

    ptau_path = path / "ptau_correction.json"
    if ptau_path.exists():
        with open(ptau_path) as f:
            corrections["ptau"] = json.load(f)
    else:
        warnings.warn(
            f"P(τ>0) correction file not found: {ptau_path}. "
            "Thompson allocation will use uncorrected posteriors.",
            stacklevel=2,
        )

    cov_path = path / "coverage_correction.json"
    if cov_path.exists():
        with open(cov_path) as f:
            corrections["coverage"] = json.load(f)
    else:
        warnings.warn(
            f"Coverage correction file not found: {cov_path}.",
            stacklevel=2,
        )

    return corrections


def _apply_ptau_correction(
    p_benefit: float,
    corrections: dict[str, dict] | None,
) -> float:
    """Apply P(τ>0) isotonic correction if available."""
    if corrections is None or "ptau" not in corrections:
        return p_benefit
    ptau = corrections["ptau"]
    corrected = np.interp(
        p_benefit,
        ptau["x_thresholds"],
        ptau["y_values"],
    )
    return float(corrected)


def _apply_coverage_correction(
    nominal_level: float,
    corrections: dict[str, dict] | None,
) -> float:
    """Invert coverage correction: desired actual coverage → nominal level to request.

    The coverage correction maps nominal → actual (e.g., 0.95 → 0.76).
    To get a credible interval with *actual* coverage of `nominal_level`,
    we need to request a wider interval. This function finds that wider nominal.

    Returns the input unchanged if no coverage correction is available.
    """
    if corrections is None or "coverage" not in corrections:
        return nominal_level
    cov = corrections["coverage"]
    x_thresh = np.asarray(cov["x_thresholds"])
    y_vals = np.asarray(cov["y_values"])

    # Invert: swap x↔y, interpolate (monotone increasing → well-defined inverse)
    _, unique_idx = np.unique(y_vals, return_index=True)
    y_unique = y_vals[unique_idx]
    x_unique = x_thresh[unique_idx]

    result = float(np.interp(nominal_level, y_unique, x_unique))
    return float(np.clip(result, 0.01, 0.999))


def _fit_policy_tree(
    X: np.ndarray,
    tau_hat: np.ndarray,
    rpv_cate_samples: np.ndarray,
    depth: int,
    epsilon: float,
    feature_names: list[str],
    sbc_corrections: dict[str, dict] | None = None,
    allocation_basis: str = "segment_mean",
) -> SegmentRule:
    """Fit a classification tree on sign(τ̂) to discover treat/hold segments.

    Splits optimize for the binary treat/hold decision (sign boundary),
    not CATE magnitude. For each segment (leaf), we compute P(τ>0) from
    posterior samples and clip to [ε/2, 1-ε/2].

    allocation_basis controls what P(τ>0) means:
        "segment_mean" — P(segment-mean CATE > 0) across posterior draws.
            Correct for segment-level policy evolution: treat the segment
            if its average effect is positive.
        "individual" — fraction of individual posterior samples > 0.
            Per-visitor Thompson sampling: treat proportional to expected
            share of benefiters.
    """
    labels = (tau_hat > 0).astype(int)
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=50)
    tree.fit(X, labels)

    leaf_ids = tree.apply(X)
    unique_leaves = np.unique(leaf_ids)
    clip_lo = epsilon / 2
    clip_hi = 1 - epsilon / 2

    # Corrected CI level: if we want 90% actual coverage, what nominal to request?
    desired_coverage = 0.90
    corrected_nominal = _apply_coverage_correction(desired_coverage, sbc_corrections)

    leaf_treat_prob: dict[int, float] = {}
    leaf_corrected_ci: dict[int, tuple[float, float, bool]] = {}
    for lid in unique_leaves:
        mask = leaf_ids == lid

        # Segment-mean posterior: (S,) mean CATE per posterior draw
        seg_cate_means = rpv_cate_samples[mask].mean(axis=0)

        if allocation_basis == "segment_mean":
            # P(segment-mean τ > 0): is treating this segment net-positive?
            p_benefit = float((seg_cate_means > 0).mean())
        else:
            # Individual-fraction: what share of visitors have τ > 0?
            p_benefit = float((rpv_cate_samples[mask] > 0).mean())

        p_benefit = _apply_ptau_correction(p_benefit, sbc_corrections)
        leaf_treat_prob[lid] = float(np.clip(p_benefit, clip_lo, clip_hi))

        # Corrected credible interval for segment-mean CATE
        alpha = 1.0 - corrected_nominal
        ci_lo = float(np.quantile(seg_cate_means, alpha / 2))
        ci_hi = float(np.quantile(seg_cate_means, 1 - alpha / 2))
        ci_excludes_zero = ci_lo > 0 or ci_hi < 0
        leaf_corrected_ci[lid] = (ci_lo, ci_hi, ci_excludes_zero)

    return SegmentRule(
        tree=tree,
        leaf_treat_prob=leaf_treat_prob,
        feature_names=feature_names,
        leaf_corrected_ci=leaf_corrected_ci,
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
        corr = spearmanr(est_arr, true_arr).statistic  # pyright: ignore[reportAttributeAccessIssue] — scipy stub lacks SignificanceResult.statistic; runtime correct
        gate_rank_corr = float(corr) if np.isfinite(corr) else float("nan")
    else:
        gate_rank_corr = float("nan")

    return gate_rmse, gate_rank_corr


def _compute_bcf_diagnostics(
    tau_hat: np.ndarray,
    true_tau: np.ndarray,
    n_quantiles: int = 10,
    cluster_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Per-quantile CATE recovery diagnostics.

    Buckets visitors by estimated CATE rank (deciles by default) and computes
    sign accuracy, rank correlation, and fraction-negative stats — both
    overall and per-bucket.

    Parameters
    ----------
    tau_hat : array (n,)
        Estimated CATEs.
    true_tau : array (n,)
        True CATEs.
    n_quantiles : int
        Number of quantile buckets.
    cluster_ids : array (n,) or None
        Cluster membership for per-cluster diagnostics.

    Returns
    -------
    dict with keys: rank_corr, sign_acc, frac_neg_true, frac_neg_est,
    quantiles (list of dicts), and optionally clusters (list of dicts).
    """
    n = len(tau_hat)
    # Overall metrics
    if np.std(true_tau) > 1e-12:
        corr = spearmanr(tau_hat, true_tau).statistic  # pyright: ignore[reportAttributeAccessIssue] — scipy stub gap
        rank_corr = float(corr) if np.isfinite(corr) else float("nan")
    else:
        rank_corr = float("nan")

    sign_match = np.sign(tau_hat) == np.sign(true_tau)
    sign_acc = float(sign_match.mean())
    frac_neg_true = float((true_tau < 0).mean())
    frac_neg_est = float((tau_hat < 0).mean())

    # Per-quantile buckets (by estimated CATE rank)
    ranks = np.argsort(np.argsort(tau_hat))
    bucket_ids = np.minimum(ranks * n_quantiles // n, n_quantiles - 1)

    quantiles: list[dict[str, Any]] = []
    for q in range(n_quantiles):
        mask = bucket_ids == q
        size = int(mask.sum())
        if size == 0:
            continue
        quantiles.append({
            "q": q + 1,
            "n": size,
            "est_mean": float(tau_hat[mask].mean()),
            "true_mean": float(true_tau[mask].mean()),
            "frac_neg_true": float((true_tau[mask] < 0).mean()),
            "frac_neg_est": float((tau_hat[mask] < 0).mean()),
        })

    result: dict[str, Any] = {
        "rank_corr": rank_corr,
        "sign_acc": sign_acc,
        "frac_neg_true": frac_neg_true,
        "frac_neg_est": frac_neg_est,
        "quantiles": quantiles,
    }

    # Per-cluster diagnostics (when cluster_ids available)
    if cluster_ids is not None:
        clusters: list[dict[str, Any]] = []
        for cid in np.unique(cluster_ids):
            mask = cluster_ids == cid
            size = int(mask.sum())
            if size < 2:
                continue
            if np.std(true_tau[mask]) > 1e-12:
                c_corr = spearmanr(tau_hat[mask], true_tau[mask]).statistic  # pyright: ignore[reportAttributeAccessIssue] — scipy stub gap
                c_rank = float(c_corr) if np.isfinite(c_corr) else float("nan")
            else:
                c_rank = float("nan")
            clusters.append({
                "cluster_id": int(cid),
                "n": size,
                "true_mean": float(true_tau[mask].mean()),
                "est_mean": float(tau_hat[mask].mean()),
                "rank_corr": c_rank,
                "frac_neg_true": float((true_tau[mask] < 0).mean()),
                "frac_neg_est": float((tau_hat[mask] < 0).mean()),
            })
        result["clusters"] = clusters

    return result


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
        corr = spearmanr(tau_hat, true_tau).statistic  # pyright: ignore[reportAttributeAccessIssue] — scipy stub gap
        cate_rank_corr = float(corr) if np.isfinite(corr) else float("nan")
    else:
        cate_rank_corr = float("nan")

    # GATE metrics: bucket by estimated CATE quartiles, compare group means
    gate_rmse, gate_rank_corr = _compute_gate(tau_hat, true_tau, n_quantiles=4)

    # Policy quality: fraction matching oracle
    oracle_Z = (true_tau > 0).astype(float)
    policy_accuracy = float(np.mean(Z == oracle_Z))
    treat_fraction = float(np.mean(Z))

    # TPR/FPR: "positive" = oracle says treat (true_tau > 0)
    truly_pos = oracle_Z == 1.0
    truly_neg = ~truly_pos
    treated = Z == 1.0
    tp = float((treated & truly_pos).sum())
    fp = float((treated & truly_neg).sum())
    n_pos = float(truly_pos.sum())
    n_neg = float(truly_neg.sum())
    tpr = tp / n_pos if n_pos > 0 else float("nan")
    fpr = fp / n_neg if n_neg > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    f1 = 2 * prec * tpr / (prec + tpr) if (prec + tpr) > 0 else float("nan")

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
        tpr=tpr,
        fpr=fpr,
        precision=prec,
        recall=tpr,
        f1=f1,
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

    # Load SBC corrections if configured
    sbc_corrections: dict[str, dict] | None = None
    if config.sbc_correction_path is not None:
        sbc_corrections = _load_sbc_corrections(config.sbc_correction_path)
        if log_fn:
            keys = list(sbc_corrections.keys())
            log_fn(-1, f"loaded SBC corrections: {keys}")

    all_X: list[np.ndarray] = []
    all_Z: list[np.ndarray] = []
    all_Y: list[np.ndarray] = []
    all_pi: list[np.ndarray] = []

    round_results: list[RoundResult] = []
    current_segments: SegmentRule | None = None

    # Mutable adaptive T estimates (updated between rounds)
    d_tau_running = config.d_tau_est
    sigma_tau_running = config.sigma_tau_est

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

        # Capture cluster_ids before dropping (for diagnostics)
        cluster_ids = (
            features_df["cluster_id"].values.astype(int)
            if "cluster_id" in features_df.columns
            else None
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

        # True expected RPV per visitor. Sequential targeting always uses
        # hurdle truth where p0/m0/p1/m1 are populated; the Optional type on
        # core.TruthResult covers binary-only cases.
        assert truth.p0_values is not None and truth.m0_values is not None
        assert truth.p1_values is not None and truth.m1_values is not None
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
        estimates = _fit_bcf(
            X_all, Z_all, Y_all, pi_all, config,
            return_model=config.return_models,
            d_tau_est=d_tau_running,
            sigma_tau_est=sigma_tau_running,
        )
        fit_time = time.perf_counter() - t0

        # 6. Policy tree on CURRENT round's visitors
        n_this = len(X)
        tau_hat_this = estimates["rpv_cates"][-n_this:]
        cate_samples_this = estimates["rpv_cate_samples"][-n_this:]

        prev_segments = current_segments
        current_segments = _fit_policy_tree(
            X, tau_hat_this, cate_samples_this,
            config.tree_depth, config.epsilon, feature_names,
            sbc_corrections=sbc_corrections,
            allocation_basis=config.allocation_basis,
        )

        # Update adaptive T estimates for next round
        if config.adaptive_tau_trees:
            # d_tau: count unique split features in the policy tree
            tree_features = current_segments.tree.tree_.feature
            d_tau_running = max(
                float(len({f for f in tree_features if f >= 0})),
                1.0,
            )
            # sigma_tau: std of posterior mean CATEs
            sigma_tau_running = float(np.std(tau_hat_this))

        # 7. Metrics
        round_data = RoundData(
            X, Z, Y_rev, pi, rpv0, rpv1, true_tau,
            cluster_ids=cluster_ids,
        )
        m = _compute_round_metrics(
            round_idx, round_data, tau_hat_this,
            current_segments, prev_segments, fit_time,
            n_visitors=n_this_round, tree_depth=config.tree_depth,
        )
        m.bcf_diagnostics = _compute_bcf_diagnostics(
            tau_hat_this, true_tau,
            cluster_ids=cluster_ids,
        )
        if "num_trees_tau" in estimates:
            m.num_trees_tau = estimates["num_trees_tau"]

        # Corrected CI metrics from segment rule
        if current_segments.leaf_corrected_ci:
            ci_data = current_segments.leaf_corrected_ci
            m.segments_ci_excludes_zero = sum(
                1 for _, _, excl in ci_data.values() if excl
            )
            # Per-visitor corrected CI width (use full posterior samples)
            desired_coverage = 0.90
            corrected_nominal = _apply_coverage_correction(
                desired_coverage, sbc_corrections,
            )
            m.corrected_ci_level = corrected_nominal
            alpha = 1.0 - corrected_nominal
            ci_lo = np.quantile(cate_samples_this, alpha / 2, axis=1)
            ci_hi = np.quantile(cate_samples_this, 1 - alpha / 2, axis=1)
            m.corrected_ci_width_mean = float(np.mean(ci_hi - ci_lo))

        # Retain model data for posterior diagnostics if requested
        model_data = None
        if config.return_models:
            model_data = {
                k: v for k, v in estimates.items()
                if k not in ("rpv_cates", "rpv_cate_samples")
            }
            model_data["Z_all"] = Z_all
            model_data["Y_all"] = Y_all

        round_results.append(RoundResult(
            metrics=m,
            segments=current_segments,
            round_data=round_data,
            tau_hat=tau_hat_this,
            model_data=model_data,
        ))

        if log_fn:
            ci_info = ""
            if m.corrected_ci_level is not None:
                ci_info = (
                    f", CI_nom={m.corrected_ci_level:.3f}"
                    f", CI_w={m.corrected_ci_width_mean:.2f}"
                    f", CI_excl0={m.segments_ci_excludes_zero}/{m.n_segments}"
                )
            log_fn(
                round_idx,
                f"done — n={m.n_visitors:,d}, "
                f"RMSE={m.cate_rmse:.3f}, GATE={m.gate_rmse:.3f}, "
                f"lift={m.rpv_policy - m.rpv_uniform:.4f}, "
                f"oracle_gap={m.rpv_oracle - m.rpv_policy:.4f}, "
                f"treat%={m.treat_fraction:.1%}, "
                f"pi=[{m.propensity_min:.2f},{m.propensity_max:.2f}], "
                f"BCF {fit_time:.1f}s{ci_info}",
            )

    return SimulationResult(rounds=round_results, config=config)
