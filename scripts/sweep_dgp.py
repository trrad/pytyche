"""Randomized DGP-class sampling for sweep scripts.

The variable-DGP class: cluster count, positive/negative mass balance,
effect contrast, signal complexity, prognostic structure, and cluster
weights are all sampled, answering "how robust is the pipeline when the
DGP doesn't look like what we calibrated on?".

Consumers: ``calibration_sweep_v2.py`` (the DVC-wired calibration sweep —
``sample_calibration_config`` + ``build_generator_config``) and
``oracle_bias_test.py`` (``sample_config`` + ``build_generator_config``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from pytyche.generators.core import (
    MixtureConfig,
    V2GeneratorConfig,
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
        conv_mean = sum(w * p.prognostic_conv_base for w, p in zip(weights, profiles, strict=True))
        sev_mean = sum(w * p.prognostic_sev_base for w, p in zip(weights, profiles, strict=True))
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
