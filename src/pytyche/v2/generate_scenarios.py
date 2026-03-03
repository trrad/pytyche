"""V2 stress scenario catalog for BCF development.

Public API
----------
Template-based API:
    TEMPLATES: dict[str, Callable] — registered scenario templates.
        Keys: "constant", "reversal", "sparse_benefit", "nonlinear",
              "monotone_gradient", "interaction_only", "clustered"
    Each template callable: (metric_id, effect_scale, **kwargs) -> (V2GeneratorConfig, dict)

    build_catalog(**kwargs) -> list[ScenarioSpec]
        Build a star-sweep catalog of (scenario_fn, kwargs) tuples for run_suite_parallel.

    PROFILES: dict[str, dict] — preset catalog configurations.
        Keys: "validate", "standard", "thorough"

Design
------
- Template callables accept ``seed`` and other knobs as kwargs so that
  ``(template_fn, kwargs)`` pairs are fully reproducible.
- Metadata dicts carry at minimum ``"scenario_class"`` plus all control-knob
  keys so downstream benchmarking loops can group, filter, and compare runs.
- Configs are ready to pass directly to ``generate_v2_core()``.
- No imports from v1 generator internals.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.special import logit

from pytyche.v2.contracts import CartRevenueConfig, ProductCategory
from pytyche.v2.generate_core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    MixtureConfig,
    SurfaceConfig,
    V2GeneratorConfig,
    sigmoid_surface,
    threshold_surface,
)

# Re-export for backward compatibility — callers that import these from
# generate_scenarios continue to work after the move to contracts.py.
__all__ = [
    "CartRevenueConfig",
    "ProductCategory",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _identity_corr(n: int) -> np.ndarray:
    """Return an n×n identity correlation matrix (no inter-feature correlation)."""
    return np.eye(n)


# ---------------------------------------------------------------------------
# Default mixed-type feature schema (Task 3.1)
# ---------------------------------------------------------------------------

#: session_recency distribution parameters — N(_SESSION_RECENCY_MEAN, _SESSION_RECENCY_STD).
#: Must match the values in _build_default_mixture_sampler.
_SESSION_RECENCY_MEAN: float = 2.0
_SESSION_RECENCY_STD: float = 1.5

#: Default core features for non-clustered templates.
#: Semantic e-commerce names, mixed types: 2 continuous + 2 categorical + 1 binary.
_DEFAULT_CORE_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec(name="session_recency", kind="continuous"),
    FeatureSpec(name="browse_depth", kind="continuous"),
    FeatureSpec(name="device_type", kind="categorical"),
    FeatureSpec(name="is_returning", kind="binary"),
    FeatureSpec(name="channel", kind="categorical"),
)


def _build_default_mixture_sampler(n_nuisance: int = 5) -> MixtureConfig:
    """Build the default single-cluster MixtureConfig with realistic e-commerce marginals.

    Schema:
        session_recency — continuous, mean=2.0 std=1.5 (right-skewed recency proxy)
        browse_depth    — continuous, mean=3.0 std=2.0 (pages viewed per session)
        device_type     — categorical, mobile 55% / desktop 35% / tablet 10%
        is_returning    — binary, 35% True (65% new visitors)
        channel         — categorical, organic 40% / paid 30% / social 20% / email 10%
        z0..z{n-1}      — continuous nuisance features, N(0, 1)
    """
    nuisance_features: tuple[FeatureSpec, ...] = tuple(
        FeatureSpec(name=f"z{i}", kind="continuous") for i in range(n_nuisance)
    )
    all_features = _DEFAULT_CORE_FEATURES + nuisance_features

    cluster_params: dict[str, Any] = {
        "session_recency_mean": 2.0,
        "session_recency_std": 1.5,
        "browse_depth_mean": 3.0,
        "browse_depth_std": 2.0,
        "device_type_probs": {"mobile": 0.55, "desktop": 0.35, "tablet": 0.10},
        "is_returning_prob": 0.35,
        "channel_probs": {"organic": 0.40, "paid": 0.30, "social": 0.20, "email": 0.10},
    }
    for i in range(n_nuisance):
        cluster_params[f"z{i}_mean"] = 0.0
        cluster_params[f"z{i}_std"] = 1.0

    return MixtureConfig(
        features=all_features,
        weights=(1.0,),
        cluster_params=(cluster_params,),
    )


def _const_surface(value: float) -> SurfaceConfig:
    """Surface that returns the same scalar for every visitor."""
    return SurfaceConfig(fn=lambda X, v=value: np.full(len(X), v))


def _get_driver_kind(driver: str) -> str:
    """Look up the kind ('continuous', 'binary', 'categorical') for a named driver feature.

    Searches ``_DEFAULT_CORE_FEATURES`` for a matching name.  Raises ``ValueError``
    if the driver is not found in the default feature schema.
    """
    for spec in _DEFAULT_CORE_FEATURES:
        if spec.name == driver:
            return spec.kind
    raise ValueError(
        f"Driver feature {driver!r} not found in the default feature schema. "
        f"Known features: {[s.name for s in _DEFAULT_CORE_FEATURES]}"
    )


# ---------------------------------------------------------------------------
# Shared builder (Task 3.1)
# ---------------------------------------------------------------------------


def _build_scenario(
    *,
    template_name: str,
    p0_surface: SurfaceConfig,
    p1_surface_fn: Callable[[float], SurfaceConfig],
    metric_id: str,
    effect_scale: float,
    severity_sigma: float = 0.5,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    sampler: CopulaConfig | MixtureConfig | None = None,
    revenue_model: str | CartRevenueConfig = "lognormal",
    m1_surface_fn: Callable[[float], SurfaceConfig] | None = None,
    channel_mode: str | None = None,
    prognostic_features: list[str] | None = None,
    prescriptive_features: list[str] | None = None,
    driver: str | None = None,
) -> tuple[V2GeneratorConfig, dict]:
    """Shared wiring for all template-based scenario construction.

    Handles feature list construction, sampler setup, MetricMode assembly,
    hurdle severity mirroring, config assembly, and metadata emission.

    Parameters
    ----------
    template_name:
        Used in metadata as ``scenario_class`` and ``template``.
    p0_surface:
        Baseline conversion surface (control arm probability surface).
    p1_surface_fn:
        Callable of ``effect_scale`` returning the treatment conversion surface.
        Must produce p1 == p0 when effect_scale == 0.
    metric_id:
        ``"conversion_rate"`` or ``"revenue_per_visitor"``.
    effect_scale:
        Controls CATE magnitude. 0 = A/A (p1 = p0).
    severity_sigma:
        LogNormal sigma for hurdle severity surfaces.
    n_visitors:
        Total visitor count.
    n_nuisance:
        Number of additional uncorrelated nuisance features (z0..z{n-1}).
    treatment_allocation:
        Fraction assigned to treatment.
    seed:
        Random seed.
    baseline_rate:
        Baseline conversion probability. Sets logit-additive intercept for
        new shapes; for existing shapes with their own baseline structure,
        this is recorded in metadata but shapes may use their own constants.
    sampler:
        Override the default MixtureConfig sampler. When ``MixtureConfig``
        is provided, ``cluster_id`` is added as an observed feature by the
        generate_core pipeline automatically.
    revenue_model:
        Revenue model type. ``"lognormal"`` (default) or a CartRevenueConfig.
    m1_surface_fn:
        Optional callable of ``effect_scale`` returning the treatment severity
        mean surface for hurdle metrics. When provided, overrides the default
        constant m1 surface (``m0_base + effect_scale * 5``). When ``None``,
        falls back to the constant severity offset. Used by templates that want
        severity surfaces to mirror the conversion spatial pattern.
    channel_mode:
        Controls severity surface construction for hurdle metrics.  Binary
        metrics ignore this parameter.

        - ``None`` / ``"mirror"`` (default): existing behavior — use
          ``m1_surface_fn`` if provided, else constant offset.
        - ``"opposing"``: negate the severity delta.  If ``m1_surface_fn`` is
          provided, wrap its output to flip the sign of the delta around
          ``m0_base``; otherwise ``m1 = m0_base - effect_scale * 5``.
        - ``"conversion_only"``: ``m0 = m1`` (identical severity surfaces,
          zero AOV component).
        - ``"severity_only"``: ``p0 = p1`` (identical conversion surfaces,
          zero conversion component).  Severity varies per the normal
          ``m1_surface_fn`` / constant offset logic.
        - ``"orthogonal"``: conversion uses ``session_recency``, severity uses ``browse_depth``
          (independent features).  The template's ``p1_surface_fn`` is
          preserved; the severity surface becomes
          ``m1 = m0_base + effect_scale * severity_slope * browse_depth``.
    prognostic_features:
        Optional list of feature names that drive only the baseline surfaces
        (``p0``, ``m0``).  When specified, baseline surfaces receive only
        these columns from the feature matrix X.  When ``None``, all features
        are available to baseline surfaces (backward compatible).
    prescriptive_features:
        Optional list of feature names that drive only the treatment delta
        surfaces (``p1 - p0``, ``m1 - m0``).  When specified, treatment
        surfaces receive only these columns.  When ``None``, all features are
        available (backward compatible).
    driver:
        Name of the primary feature driving CATE heterogeneity.  When provided,
        recorded in metadata as ``"driver"``.  When ``None``, the key is absent
        from metadata.

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
        Config ready for ``generate_v2_core()`` and machine-readable metadata.
    """
    # 1. Sampler setup: use provided sampler or build default MixtureConfig.
    # Default is a single-cluster MixtureConfig with semantic mixed-type e-commerce features.
    # CopulaConfig is still available via the sampler override.
    if sampler is None:
        feature_sampler: CopulaConfig | MixtureConfig = _build_default_mixture_sampler(n_nuisance)
    else:
        feature_sampler = sampler

    # 2b. Feature separation: wrap surfaces to zero out non-designated columns in X.
    # When prognostic_features is specified, p0 (baseline) receives X with all other
    # continuous feature columns zeroed — removing their variation.
    # When prescriptive_features is specified, p1 surface receives X with all other
    # continuous feature columns zeroed.
    # When neither is specified, all features are shared (backward compatible).
    # Zeroing (not projection) is used so surface functions that read any column
    # still work — they just receive 0.0 for non-designated features.
    def _zero_non_designated(X: "pd.DataFrame", keep_cols: list[str]) -> "pd.DataFrame":
        """Return a copy of X with continuous (float) feature columns NOT in keep_cols set to 0."""
        X_masked = X.copy()
        for col in X_masked.columns:
            if col not in keep_cols and X_masked[col].dtype == float:
                X_masked[col] = 0.0
        return X_masked

    if prognostic_features is not None:
        _prog_cols = list(prognostic_features)
        _orig_p0_fn = p0_surface.fn
        p0_surface = SurfaceConfig(
            fn=lambda X, _fn=_orig_p0_fn, _cols=_prog_cols: _fn(_zero_non_designated(X, _cols))
        )

    if prescriptive_features is not None:
        _presc_cols = list(prescriptive_features)
        _orig_p1_fn_builder = p1_surface_fn

        def _wrapped_p1_surface_fn(es: float, _builder=_orig_p1_fn_builder, _cols=_presc_cols) -> SurfaceConfig:
            _inner = _builder(es)
            return SurfaceConfig(fn=lambda X, _fn=_inner.fn, _c=_cols: _fn(_zero_non_designated(X, _c)))

        p1_surface_fn = _wrapped_p1_surface_fn

        # Also wrap m1_surface_fn (severity delta) when provided, so hurdle
        # scenarios respect prescriptive feature separation on both channels.
        if m1_surface_fn is not None:
            _orig_m1_fn_builder = m1_surface_fn

            def _wrapped_m1_surface_fn(es: float, _builder=_orig_m1_fn_builder, _cols=_presc_cols) -> SurfaceConfig:
                _inner = _builder(es)
                return SurfaceConfig(fn=lambda X, _fn=_inner.fn, _c=_cols: _fn(_zero_non_designated(X, _c)))

            m1_surface_fn = _wrapped_m1_surface_fn

    # 3. Reject incompatible knobs early.
    if channel_mode is not None and metric_id == "conversion_rate":
        raise ValueError(
            f"channel_mode={channel_mode!r} is not supported for binary metric "
            f"{metric_id!r}; channel_mode applies only to hurdle metrics"
        )

    # 4. Build treatment surface from the callable
    p1_surface = p1_surface_fn(effect_scale)

    # 5. MetricMode assembly
    if metric_id == "conversion_rate":
        metric_mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=p0_surface,
            p1_surface=p1_surface,
        )
    elif metric_id == "revenue_per_visitor":
        # Severity surfaces: constant m0 at 50.0.
        # channel_mode controls how m0/m1/p0/p1 are assembled.
        _m0_base = 50.0
        _severity_slope = 5.0
        sigma0_surface = _const_surface(severity_sigma)
        sigma1_surface = _const_surface(severity_sigma)

        _resolved_mode = channel_mode if channel_mode is not None else "mirror"

        if _resolved_mode == "mirror":
            # Default: use m1_surface_fn if provided, else constant offset.
            m0_surface = _const_surface(_m0_base)
            if m1_surface_fn is not None:
                m1_surface = m1_surface_fn(effect_scale)
            else:
                m1_surface = _const_surface(_m0_base + effect_scale * _severity_slope)
            effective_p0 = p0_surface
            effective_p1 = p1_surface

        elif _resolved_mode == "opposing":
            # Negate severity delta: m1 reflects opposite direction to m1_surface_fn.
            m0_surface = _const_surface(_m0_base)
            if m1_surface_fn is not None:
                # Wrap m1_surface_fn output to negate delta around m0_base:
                # m1_negated = m0_base - (m1_surface_fn(es)(X) - m0_base)
                #            = 2 * m0_base - m1_surface_fn(es)(X)
                _raw_m1 = m1_surface_fn(effect_scale)
                m1_surface = SurfaceConfig(
                    fn=lambda X, _m=_raw_m1, _b=_m0_base: 2.0 * _b - _m.fn(X)
                )
            else:
                m1_surface = _const_surface(_m0_base - effect_scale * _severity_slope)
            effective_p0 = p0_surface
            effective_p1 = p1_surface

        elif _resolved_mode == "conversion_only":
            # m0 == m1 (identical severity surfaces — zero AOV component).
            m0_surface = _const_surface(_m0_base)
            m1_surface = _const_surface(_m0_base)
            effective_p0 = p0_surface
            effective_p1 = p1_surface

        elif _resolved_mode == "severity_only":
            # p0 == p1 (identical conversion surfaces — zero conversion component).
            # Severity varies per the normal m1_surface_fn / constant offset logic.
            m0_surface = _const_surface(_m0_base)
            if m1_surface_fn is not None:
                m1_surface = m1_surface_fn(effect_scale)
            else:
                m1_surface = _const_surface(_m0_base + effect_scale * _severity_slope)
            # Override p1 to equal p0 (no conversion effect).
            effective_p0 = p0_surface
            effective_p1 = p0_surface

        elif _resolved_mode == "orthogonal":
            # Conversion uses session_recency (via p1_surface_fn); severity uses browse_depth.
            # Center browse_depth around its mean so the severity CATE flips sign around 0
            # and is uncorrelated with session_recency-driven conv CATE.
            _BROWSE_DEPTH_MEAN = 3.0  # matches _build_default_mixture_sampler
            m0_surface = _const_surface(_m0_base)
            m1_surface = SurfaceConfig(
                fn=lambda X, _es=effect_scale, _sl=_severity_slope, _b=_m0_base, _mu=_BROWSE_DEPTH_MEAN: (
                    _b + _es * _sl * (X["browse_depth"].values.astype(float) - _mu)
                )
            )
            effective_p0 = p0_surface
            effective_p1 = p1_surface

        else:
            raise ValueError(
                f"_build_scenario: unsupported channel_mode {_resolved_mode!r}. "
                "Must be one of 'mirror', 'opposing', 'conversion_only', "
                "'severity_only', 'orthogonal', or None."
            )

        metric_mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=effective_p0,
            p1_surface=effective_p1,
            m0_surface=m0_surface,
            m1_surface=m1_surface,
            sigma0_surface=sigma0_surface,
            sigma1_surface=sigma1_surface,
        )
    else:
        raise ValueError(
            f"_build_scenario: unsupported metric_id {metric_id!r}. "
            "Must be 'conversion_rate' or 'revenue_per_visitor'."
        )

    # 5. Config assembly
    # Pass CartRevenueConfig to V2GeneratorConfig.revenue_model so generate_core
    # can dispatch to the cart sampler instead of lognormal.
    cart_config: CartRevenueConfig | None = (
        revenue_model if isinstance(revenue_model, CartRevenueConfig) else None
    )
    config = V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=feature_sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=treatment_allocation),
        seed=seed,
        experiment_id=f"{template_name}-es{effect_scale}-seed{seed}",
        revenue_model=cart_config,
    )

    # 6. Metadata
    metadata: dict[str, str | int | float] = {
        "scenario_class": template_name,
        "template": template_name,
        "metric_id": metric_id,
        "effect_scale": effect_scale,
        "n_visitors": n_visitors,
        "seed": seed,
        "treatment_allocation": treatment_allocation,
        "baseline_rate": baseline_rate,
        "n_nuisance": n_nuisance,
    }

    # Record revenue_model in metadata: "lognormal" for default, "cart" for CartRevenueConfig.
    if isinstance(revenue_model, CartRevenueConfig):
        metadata["revenue_model"] = "cart"
    else:
        metadata["revenue_model"] = revenue_model

    # Record driver in metadata when provided.
    if driver is not None:
        metadata["driver"] = driver

    return config, metadata


# ---------------------------------------------------------------------------
# Template surface shapes (Task 3.2)
# ---------------------------------------------------------------------------


def _template_constant(
    metric_id: str,
    effect_scale: float,
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    severity_sigma: float = 0.5,
    sampler: CopulaConfig | MixtureConfig | None = None,
    revenue_model: str | CartRevenueConfig = "lognormal",
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Constant treatment effect: homogeneous CATE across all visitors.

    Uses logit-additive model with constant delta:
        p0 = sigmoid(logit(baseline_rate))
        p1 = sigmoid(logit(baseline_rate) + effect_scale)
    At effect_scale=0, p1 = p0 (A/A condition).
    """
    intercept = float(logit(baseline_rate))
    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X: np.full(len(X), intercept)))

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return sigmoid_surface(
            SurfaceConfig(fn=lambda X, _es=es: np.full(len(X), intercept + _es))
        )

    return _build_scenario(
        template_name="constant",
        p0_surface=p0_surface,
        p1_surface_fn=p1_surface_fn,
        metric_id=metric_id,
        effect_scale=effect_scale,
        severity_sigma=severity_sigma,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        treatment_allocation=treatment_allocation,
        seed=seed,
        baseline_rate=baseline_rate,
        sampler=sampler,
        revenue_model=revenue_model,
    )


def _template_reversal(
    metric_id: str,
    effect_scale: float,
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    severity_sigma: float = 0.5,
    sampler: CopulaConfig | MixtureConfig | None = None,
    driver: str = "session_recency",
    driver_target_level: str | None = None,
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Reversal: CATE flips sign based on the driver feature.

    Uses the logit-additive model with ``baseline_rate`` as the operating point:
        intercept = logit(baseline_rate)
        p0 = sigmoid(intercept)  — constant baseline at baseline_rate
        p1 = sigmoid(intercept + effect_scale * h(X))
    where h(X) is a zero-centered contrast from the driver feature.

    Default driver is ``session_recency`` (continuous), which flips at the
    population mean (session_recency = 2.0):
        h(X) = session_recency - 2.0
    CATE is negative below the driver mean, positive above.

    For categorical drivers (including binary — binary is a two-level categorical):
        h(X) = +0.5 for target level, -0.5 for all others
    This produces symmetric opposite-sign CATEs for the target vs non-target groups.
    For binary drivers (e.g., ``is_returning``), True → +0.5, False → -0.5.

    At effect_scale=0, p1 = sigmoid(intercept) = p0 (A/A condition).
    ``baseline_rate`` controls the operating point (default 0.05 for e-commerce).
    """
    driver_kind = _get_driver_kind(driver)
    intercept = float(logit(baseline_rate))

    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X, _ic=intercept: np.full(len(X), _ic)))

    _severity_slope = 5.0
    _m0_base = 50.0

    if driver_kind == "continuous":
        # Continuous: center around the feature mean so roughly half visitors have
        # positive CATE and half negative.
        _mu = _SESSION_RECENCY_MEAN if driver == "session_recency" else 0.0

        def p1_surface_fn(es: float) -> SurfaceConfig:
            return sigmoid_surface(
                SurfaceConfig(
                    fn=lambda X, _es=es, _ic=intercept, _d=driver, _m=_mu: (
                        _ic + _es * (X[_d].values.astype(float) - _m)
                    )
                )
            )

        def _reversal_m1_surface_fn(es: float) -> SurfaceConfig:
            return SurfaceConfig(
                fn=lambda X, _es=es, _sl=_severity_slope, _d=driver, _m=_mu, _b=_m0_base: (
                    _b + _es * _sl * (X[_d].values.astype(float) - _m)
                )
            )

    else:
        # Categorical dispatch (including binary — binary is a two-level categorical).
        # Contrast: target level → +0.5, all others → -0.5 (zero-centered, symmetric).
        # For binary features, True (1) → +0.5, False (0) → -0.5.
        # For multi-level categoricals, driver_target_level specifies the positive-CATE group.
        if driver_kind == "binary":
            # Binary: True → +0.5, False → -0.5 via (astype(float) - 0.5).
            def _contrast_fn(X: "pd.DataFrame", _d: str = driver) -> "np.ndarray":
                return X[_d].values.astype(float) - 0.5
        else:
            # Multi-level categorical: target level → +0.5, others → -0.5.
            if driver_target_level is None:
                raise ValueError(
                    f"_template_reversal: categorical driver {driver!r} requires "
                    f"driver_target_level to identify the positive-CATE group."
                )
            _target = driver_target_level

            def _contrast_fn(X: "pd.DataFrame", _d: str = driver, _t: str = _target) -> "np.ndarray":
                return np.where(X[_d].values == _t, 0.5, -0.5).astype(float)

        def p1_surface_fn(es: float) -> SurfaceConfig:
            return sigmoid_surface(
                SurfaceConfig(
                    fn=lambda X, _es=es, _ic=intercept, _cf=_contrast_fn: (
                        _ic + _es * _cf(X)
                    )
                )
            )

        def _reversal_m1_surface_fn(es: float) -> SurfaceConfig:
            return SurfaceConfig(
                fn=lambda X, _es=es, _sl=_severity_slope, _b=_m0_base, _cf=_contrast_fn: (
                    _b + _es * _sl * _cf(X)
                )
            )

    config, metadata = _build_scenario(
        template_name="reversal",
        p0_surface=p0_surface,
        p1_surface_fn=p1_surface_fn,
        metric_id=metric_id,
        effect_scale=effect_scale,
        severity_sigma=severity_sigma,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        treatment_allocation=treatment_allocation,
        seed=seed,
        baseline_rate=baseline_rate,
        sampler=sampler,
        m1_surface_fn=_reversal_m1_surface_fn,
        driver=driver,
    )
    if driver_target_level is not None:
        metadata["driver_target_level"] = driver_target_level
    return config, metadata


def _template_sparse_benefit(
    metric_id: str,
    effect_scale: float,
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    severity_sigma: float = 0.5,
    benefit_prevalence: float = 0.15,
    sampler: CopulaConfig | MixtureConfig | None = None,
    driver: str = "session_recency",
    driver_target_level: str | None = None,
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Sparse benefit: only a small fraction of visitors has positive CATE.

    For continuous drivers (default: session_recency):
        p0 = constant at baseline_rate
        p1 = threshold_surface: above cutoff → min(baseline_rate + effect_scale*0.40, 0.99),
             below → baseline_rate (zero CATE for non-benefit visitors)
    Cutoff is set at the (1 - benefit_prevalence) quantile of the driver distribution.

    For categorical/binary drivers:
        p0 = constant at baseline_rate
        p1 = min(baseline_rate + effect_scale*0.40, 0.99) for the target level,
             baseline_rate for all others.
    driver_target_level is required for multi-level categorical drivers.

    At effect_scale=0, p1 = p0 everywhere (A/A condition).
    """
    from scipy import stats

    driver_kind = _get_driver_kind(driver)

    p0_surface = _const_surface(baseline_rate)

    if driver_kind == "continuous":
        # Use empirical mean/std for the driver distribution to set the cutoff.
        if driver == "session_recency":
            _mu = _SESSION_RECENCY_MEAN
            _std = _SESSION_RECENCY_STD
        else:
            _mu = 0.0
            _std = 1.0
        cutoff = float(stats.norm(loc=_mu, scale=_std).ppf(1.0 - benefit_prevalence))

        def p1_surface_fn(es: float) -> SurfaceConfig:
            above_p1 = min(baseline_rate + es * 0.40, 0.99)
            return threshold_surface(
                SurfaceConfig(fn=lambda X, _d=driver: X[_d].values.astype(float)),
                cutoff=cutoff,
                above=above_p1,
                below=baseline_rate,
            )

    else:
        # Categorical/binary: the "sparse" subgroup is the target level.
        if driver_kind == "binary":
            # Binary: True → benefit group, False → no benefit.
            def _benefit_mask_fn(X: "pd.DataFrame", _d: str = driver) -> "np.ndarray":
                return X[_d].values.astype(bool)
        else:
            if driver_target_level is None:
                raise ValueError(
                    f"_template_sparse_benefit: categorical driver {driver!r} requires "
                    f"driver_target_level to identify the benefit subgroup."
                )
            _target = driver_target_level

            def _benefit_mask_fn(X: "pd.DataFrame", _d: str = driver, _t: str = _target) -> "np.ndarray":
                return X[_d].values == _t

        def p1_surface_fn(es: float) -> SurfaceConfig:
            above_p1 = min(baseline_rate + es * 0.40, 0.99)

            def _fn(X: "pd.DataFrame", _es: float = es, _br: float = baseline_rate,
                    _ap: float = above_p1, _mask_fn=_benefit_mask_fn) -> "np.ndarray":
                mask = _mask_fn(X)
                result = np.where(mask, _ap, _br)
                return result.astype(float)

            return SurfaceConfig(fn=_fn)

    config, metadata = _build_scenario(
        template_name="sparse_benefit",
        p0_surface=p0_surface,
        p1_surface_fn=p1_surface_fn,
        metric_id=metric_id,
        effect_scale=effect_scale,
        severity_sigma=severity_sigma,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        treatment_allocation=treatment_allocation,
        seed=seed,
        baseline_rate=baseline_rate,
        sampler=sampler,
        driver=driver,
    )
    metadata["benefit_prevalence"] = benefit_prevalence
    if driver_target_level is not None:
        metadata["driver_target_level"] = driver_target_level
    return config, metadata


def _template_interaction_only(
    metric_id: str,
    effect_scale: float,
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    severity_sigma: float = 0.5,
    sampler: CopulaConfig | MixtureConfig | None = None,
    driver: str = "session_recency",
    driver_secondary: str = "browse_depth",
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Interaction-only: CATE dominated by driver×driver_secondary product term.

    Requires continuous drivers for both driver and driver_secondary. Raises
    ValueError if either is categorical or binary.

    Uses the logit-additive model with a pure interaction delta:
        p0 = sigmoid(logit(baseline_rate))  — constant baseline
        p1 = sigmoid(logit(baseline_rate) + effect_scale × coeff × driver × driver_secondary)

    The coefficient (3.0) is large enough to produce clear interaction effects.
    Due to Jensen's inequality on the sigmoid, the marginal effects of driver and driver_secondary
    are weak but not exactly zero.  The test is whether the estimator can find
    interactions when marginal signals are minimal.

    For hurdle variants:
        m1 = m0_base + effect_scale × severity_coeff × driver × driver_secondary

    At effect_scale=0, p1 = p0 (A/A condition).
    """
    # Validate both drivers are continuous — this shape requires arithmetic operations.
    driver_kind = _get_driver_kind(driver)
    driver_secondary_kind = _get_driver_kind(driver_secondary)
    if driver_kind != "continuous":
        raise ValueError(
            f"interaction_only template requires continuous drivers, but driver={driver!r} has kind={driver_kind!r}. "
            "Use a continuous feature (e.g. 'session_recency', 'browse_depth') for interaction_only."
        )
    if driver_secondary_kind != "continuous":
        raise ValueError(
            f"interaction_only template requires continuous drivers, but driver_secondary={driver_secondary!r} "
            f"has kind={driver_secondary_kind!r}. "
            "Use a continuous feature (e.g. 'session_recency', 'browse_depth') for interaction_only."
        )

    coeff = 3.0
    intercept = float(logit(baseline_rate))

    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X, _ic=intercept: np.full(len(X), _ic)))

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return sigmoid_surface(
            SurfaceConfig(
                fn=lambda X, _es=es, _ic=intercept, _c=coeff, _d=driver, _ds=driver_secondary: (
                    _ic
                    + _es * _c * X[_d].values.astype(float) * X[_ds].values.astype(float)
                )
            )
        )

    config, metadata = _build_scenario(
        template_name="interaction_only",
        p0_surface=p0_surface,
        p1_surface_fn=p1_surface_fn,
        metric_id=metric_id,
        effect_scale=effect_scale,
        severity_sigma=severity_sigma,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        treatment_allocation=treatment_allocation,
        seed=seed,
        baseline_rate=baseline_rate,
        sampler=sampler,
        driver=driver,
    )
    metadata["driver_secondary"] = driver_secondary
    return config, metadata


def _template_nonlinear(
    metric_id: str,
    effect_scale: float,
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    severity_sigma: float = 0.5,
    sampler: CopulaConfig | MixtureConfig | None = None,
    driver: str = "session_recency",
    driver_secondary: str = "browse_depth",
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Nonlinear: quadratic + interaction treatment surface.

    Requires continuous drivers for both driver and driver_secondary. Raises
    ValueError if either is categorical or binary.

    Uses the logit-additive form to guarantee A/A at effect_scale=0:
        p0 = constant(baseline_rate)
        p1 = sigmoid(logit(baseline_rate) + effect_scale * (0.5*driver^2 + 0.5*driver*driver_secondary - 0.5))

    When effect_scale=0, p1 = sigmoid(logit(baseline_rate)) = baseline_rate = p0 (A/A).

    Note: this differs from the original nonlinear_scenario(), which used a fixed
    p0=0.30 and p1=sigmoid(0.5*session_recency^2 + 0.5*session_recency*browse_depth - 0.5) without a shared intercept,
    so that function does NOT satisfy A/A at effect_scale=0.
    """
    # Validate both drivers are continuous — this shape requires arithmetic operations.
    driver_kind = _get_driver_kind(driver)
    driver_secondary_kind = _get_driver_kind(driver_secondary)
    if driver_kind != "continuous":
        raise ValueError(
            f"nonlinear template requires continuous drivers, but driver={driver!r} has kind={driver_kind!r}. "
            "Use a continuous feature (e.g. 'session_recency', 'browse_depth') for nonlinear."
        )
    if driver_secondary_kind != "continuous":
        raise ValueError(
            f"nonlinear template requires continuous drivers, but driver_secondary={driver_secondary!r} "
            f"has kind={driver_secondary_kind!r}. "
            "Use a continuous feature (e.g. 'session_recency', 'browse_depth') for nonlinear."
        )

    # Use logit(baseline_rate) as the intercept for the logit-additive form.
    # This ensures: when es=0, sigmoid(intercept + 0) = baseline_rate = p0.
    intercept = float(logit(baseline_rate))
    p0_surface = _const_surface(baseline_rate)

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return sigmoid_surface(
            SurfaceConfig(
                fn=lambda X, _es=es, _ic=intercept, _d=driver, _ds=driver_secondary: (
                    _ic
                    + _es * (
                        0.5 * X[_d].values.astype(float) ** 2
                        + 0.5 * X[_d].values.astype(float) * X[_ds].values.astype(float)
                        - 0.5
                    )
                )
            )
        )

    config, metadata = _build_scenario(
        template_name="nonlinear",
        p0_surface=p0_surface,
        p1_surface_fn=p1_surface_fn,
        metric_id=metric_id,
        effect_scale=effect_scale,
        severity_sigma=severity_sigma,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        treatment_allocation=treatment_allocation,
        seed=seed,
        baseline_rate=baseline_rate,
        sampler=sampler,
        driver=driver,
    )
    metadata["surface_type"] = "quadratic_interaction"
    metadata["driver_secondary"] = driver_secondary
    return config, metadata


def _template_clustered(
    metric_id: str,
    effect_scale: float,
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    severity_sigma: float = 0.5,
    sampler: CopulaConfig | MixtureConfig | None = None,
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Clustered: monotone_gradient surface shape with MixtureConfig (2 clusters).

    Fixed bundle: 2 clusters with per-cluster logit-additive parameters using
    the standard mixed-type e-commerce feature schema.

    Features:
        session_recency (continuous): how recently visitor last visited
        browse_depth (continuous): pages viewed per session
        device_type (categorical): mobile/desktop/tablet/other
        is_returning (binary): returning visitor flag
        channel (categorical): direct/organic/paid/social
        z0..z{n-1} (continuous): nuisance features

    Per-cluster parameters (distinct distributions make clusters recoverable):
        Cluster 0 (60%): session_recency_mean=+1.5, browse_depth_mean=3.0
                         is_returning_prob=0.45, device_type mobile-heavy
                         baseline = +0.3 + 0.3×session_recency
                         delta    = +0.4 + 0.2×session_recency  (positive treatment)
        Cluster 1 (40%): session_recency_mean=-1.5, browse_depth_mean=1.5
                         is_returning_prob=0.20, device_type desktop-heavy
                         baseline = -0.3 + 0.2×session_recency
                         delta    = -0.4 - 0.1×session_recency  (negative treatment)

    The constant terms in delta (+0.4 and -0.4) ensure per-cluster mean CATEs are
    clearly different (cluster 0 positive, cluster 1 negative), satisfying the
    recoverable subpopulations property. The slope terms add session_recency-monotone
    variation within each cluster.

    Surfaces:
        p0 = sigmoid(baseline(x, cluster_id))
        p1 = sigmoid(baseline(x, cluster_id) + effect_scale × delta(x, cluster_id))

    Composite surface uses np.where(X["cluster_id"] == 0, ...) to dispatch per cluster.
    cluster_id is observed — included automatically by generate_core when MixtureConfig is used.

    Note: does NOT support sampler override — its surface logic depends on cluster_id
    from MixtureConfig, so overriding to CopulaConfig would crash.

    At effect_scale=0, p1 = p0 (A/A condition).
    """
    if sampler is not None:
        raise ValueError(
            "clustered template uses its own MixtureConfig sampler; "
            "external sampler= override is not supported"
        )

    _N_CLUSTERS = 2
    _WEIGHTS = (0.6, 0.4)

    # Mixed-type semantic e-commerce feature schema
    core_features: list[FeatureSpec] = [
        FeatureSpec(name="session_recency", kind="continuous"),
        FeatureSpec(name="browse_depth", kind="continuous"),
        FeatureSpec(name="device_type", kind="categorical"),
        FeatureSpec(name="is_returning", kind="binary"),
        FeatureSpec(name="channel", kind="categorical"),
    ]
    nuisance_features: list[FeatureSpec] = [
        FeatureSpec(name=f"z{i}", kind="continuous") for i in range(n_nuisance)
    ]
    all_feature_specs = tuple(core_features + nuisance_features)

    # Per-cluster feature distributions: clusters differ in session_recency mean and
    # categorical/binary probabilities so cluster_id is recoverable from observed features.
    cluster_params_list: list[dict] = [
        # Cluster 0 (60%): high recency, mobile-heavy, more returning visitors
        {
            "session_recency_mean": 1.5,
            "session_recency_std": 1.0,
            "browse_depth_mean": 3.0,
            "browse_depth_std": 1.0,
            "device_type_probs": {"mobile": 0.60, "desktop": 0.25, "tablet": 0.10, "other": 0.05},
            "is_returning_prob": 0.45,
            "channel_probs": {"direct": 0.40, "organic": 0.30, "paid": 0.20, "social": 0.10},
            **{f"z{i}_mean": 0.0 for i in range(n_nuisance)},
            **{f"z{i}_std": 1.0 for i in range(n_nuisance)},
        },
        # Cluster 1 (40%): low recency, desktop-heavy, fewer returning visitors
        {
            "session_recency_mean": -1.5,
            "session_recency_std": 1.0,
            "browse_depth_mean": 1.5,
            "browse_depth_std": 1.0,
            "device_type_probs": {"mobile": 0.20, "desktop": 0.60, "tablet": 0.15, "other": 0.05},
            "is_returning_prob": 0.20,
            "channel_probs": {"direct": 0.15, "organic": 0.25, "paid": 0.45, "social": 0.15},
            **{f"z{i}_mean": 0.0 for i in range(n_nuisance)},
            **{f"z{i}_std": 1.0 for i in range(n_nuisance)},
        },
    ]

    mixture_sampler = MixtureConfig(
        features=all_feature_specs,
        weights=_WEIGHTS,
        cluster_params=tuple(cluster_params_list),
    )

    # Per-cluster logit-additive parameters using session_recency as the driver:
    # Cluster 0: baseline = +0.3 + 0.3×session_recency, delta = +0.4 + 0.2×session_recency
    # Cluster 1: baseline = -0.3 + 0.2×session_recency, delta = -0.4 - 0.1×session_recency
    def _p0_fn(X: "pd.DataFrame") -> "np.ndarray":
        sr = X["session_recency"].values.astype(float)
        cluster_id = X["cluster_id"].values
        baseline_c0 = 0.3 + 0.3 * sr
        baseline_c1 = -0.3 + 0.2 * sr
        baseline = np.where(cluster_id == 0, baseline_c0, baseline_c1)
        return 1.0 / (1.0 + np.exp(-baseline))

    def _p1_fn(X: "pd.DataFrame", _es: float) -> "np.ndarray":
        sr = X["session_recency"].values.astype(float)
        cluster_id = X["cluster_id"].values
        baseline_c0 = 0.3 + 0.3 * sr
        baseline_c1 = -0.3 + 0.2 * sr
        baseline = np.where(cluster_id == 0, baseline_c0, baseline_c1)
        delta_c0 = 0.4 + 0.2 * sr
        delta_c1 = -0.4 - 0.1 * sr
        delta = np.where(cluster_id == 0, delta_c0, delta_c1)
        logit_val = baseline + _es * delta
        return 1.0 / (1.0 + np.exp(-logit_val))

    p0_surface = SurfaceConfig(fn=_p0_fn)

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return SurfaceConfig(fn=lambda X, _es=es: _p1_fn(X, _es))

    # Severity mirroring for hurdle: per-cluster constant severity delta.
    # Cluster 0 (positive treatment) gets positive severity lift.
    # Cluster 1 (negative treatment) gets negative severity lift.
    _severity_base = 50.0
    _severity_slope = 5.0

    def m1_surface_fn(es: float) -> SurfaceConfig:
        def _m1_fn(X: "pd.DataFrame", _es: float = es) -> "np.ndarray":
            sr = X["session_recency"].values.astype(float)
            cluster_id = X["cluster_id"].values
            delta_c0 = 0.4 + 0.2 * sr
            delta_c1 = -0.4 - 0.1 * sr
            delta = np.where(cluster_id == 0, delta_c0, delta_c1)
            return _severity_base + _es * _severity_slope * delta
        return SurfaceConfig(fn=_m1_fn)

    # Build MetricMode
    if metric_id == "conversion_rate":
        metric_mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=p0_surface,
            p1_surface=p1_surface_fn(effect_scale),
        )
    elif metric_id == "revenue_per_visitor":
        m0_surface = _const_surface(_severity_base)
        m1_surf = m1_surface_fn(effect_scale)
        sigma0_surface = _const_surface(severity_sigma)
        sigma1_surface = _const_surface(severity_sigma)
        metric_mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=p0_surface,
            p1_surface=p1_surface_fn(effect_scale),
            m0_surface=m0_surface,
            m1_surface=m1_surf,
            sigma0_surface=sigma0_surface,
            sigma1_surface=sigma1_surface,
        )
    else:
        raise ValueError(
            f"_template_clustered: unsupported metric_id {metric_id!r}. "
            "Must be 'conversion_rate' or 'revenue_per_visitor'."
        )

    config = V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=mixture_sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=treatment_allocation),
        seed=seed,
        experiment_id=f"clustered-es{effect_scale}-seed{seed}",
    )

    metadata: dict[str, str | int | float] = {
        "scenario_class": "clustered",
        "template": "clustered",
        "metric_id": metric_id,
        "effect_scale": effect_scale,
        "n_visitors": n_visitors,
        "seed": seed,
        "treatment_allocation": treatment_allocation,
        "baseline_rate": baseline_rate,
        "n_nuisance": n_nuisance,
        "n_clusters": _N_CLUSTERS,
    }

    return config, metadata


def _template_monotone_gradient(
    metric_id: str,
    effect_scale: float,
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
    baseline_rate: float = 0.05,
    severity_sigma: float = 0.5,
    sampler: CopulaConfig | MixtureConfig | None = None,
    revenue_model: str | CartRevenueConfig = "lognormal",
    channel_mode: str | None = None,
    prognostic_features: list[str] | None = None,
    prescriptive_features: list[str] | None = None,
    driver: str = "session_recency",
    driver_target_level: str | None = None,
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Monotone gradient: CATE increases smoothly and monotonically with the driver feature.

    Uses the logit-additive model:
        p0 = sigmoid(logit(baseline_rate))  — constant baseline
        p1 = sigmoid(logit(baseline_rate) + effect_scale × h(X))

    For continuous drivers (default: session_recency), h(X) is a centered linear signal:
        h(X) = slope × (X[driver] - mean)
    where slope = 2.0. CATE increases smoothly with the driver (dose-response curve).

    For categorical drivers (including binary), h(X) uses contrast coding:
        h(X) = +1.0 for target level, 0.0 for all others (step function).
    driver_target_level is required for multi-level categorical drivers.

    At effect_scale=0, p1 = p0 (A/A condition).

    For hurdle variants, severity mirrors the conversion spatial pattern using the
    same h(X) signal.
    """
    driver_kind = _get_driver_kind(driver)
    slope = 2.0
    severity_slope = 5.0
    intercept = float(logit(baseline_rate))

    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X, _ic=intercept: np.full(len(X), _ic)))

    if driver_kind == "continuous":
        _mu = _SESSION_RECENCY_MEAN if driver == "session_recency" else 0.0

        def p1_surface_fn(es: float) -> SurfaceConfig:
            return sigmoid_surface(
                SurfaceConfig(
                    fn=lambda X, _es=es, _ic=intercept, _sl=slope, _d=driver, _m=_mu: (
                        _ic + _es * _sl * (X[_d].values.astype(float) - _m)
                    )
                )
            )

        def m1_surface_fn(es: float) -> SurfaceConfig:
            return SurfaceConfig(
                fn=lambda X, _es=es, _sl=severity_slope, _d=driver, _m=_mu: (
                    50.0 + _es * _sl * (X[_d].values.astype(float) - _m)
                )
            )

    else:
        # Categorical dispatch (including binary — binary is a two-level categorical).
        # Contrast: target level → +1.0, all others → 0.0.
        if driver_kind == "binary":
            # Binary: True → +1.0, False → 0.0 via astype(float).
            def _contrast_fn(X: "pd.DataFrame", _d: str = driver) -> "np.ndarray":
                return X[_d].values.astype(float)
        else:
            # Multi-level categorical: target level → +1.0, others → 0.0.
            if driver_target_level is None:
                raise ValueError(
                    f"_template_monotone_gradient: categorical driver {driver!r} requires "
                    f"driver_target_level to identify the positive-CATE group."
                )
            _target = driver_target_level

            def _contrast_fn(X: "pd.DataFrame", _d: str = driver, _t: str = _target) -> "np.ndarray":
                return np.where(X[_d].values == _t, 1.0, 0.0).astype(float)

        def p1_surface_fn(es: float) -> SurfaceConfig:
            return sigmoid_surface(
                SurfaceConfig(
                    fn=lambda X, _es=es, _ic=intercept, _sl=slope, _cf=_contrast_fn: (
                        _ic + _es * _sl * _cf(X)
                    )
                )
            )

        def m1_surface_fn(es: float) -> SurfaceConfig:
            return SurfaceConfig(
                fn=lambda X, _es=es, _sl=severity_slope, _b=50.0, _cf=_contrast_fn: (
                    _b + _es * _sl * _cf(X)
                )
            )

    config, metadata = _build_scenario(
        template_name="monotone_gradient",
        p0_surface=p0_surface,
        p1_surface_fn=p1_surface_fn,
        metric_id=metric_id,
        effect_scale=effect_scale,
        severity_sigma=severity_sigma,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        treatment_allocation=treatment_allocation,
        seed=seed,
        baseline_rate=baseline_rate,
        sampler=sampler,
        revenue_model=revenue_model,
        m1_surface_fn=m1_surface_fn,
        channel_mode=channel_mode,
        prognostic_features=prognostic_features,
        prescriptive_features=prescriptive_features,
        driver=driver,
    )
    if driver_target_level is not None:
        metadata["driver_target_level"] = driver_target_level
    return config, metadata


# ---------------------------------------------------------------------------
# TEMPLATES dict (Task 3.2)
# ---------------------------------------------------------------------------

#: Registered scenario templates.
#: Keys are template names; values are callables accepting
#: ``(metric_id: str, effect_scale: float, **kwargs)`` and returning
#: ``(V2GeneratorConfig, dict)``.
TEMPLATES: dict[str, Callable[..., tuple[V2GeneratorConfig, dict]]] = {
    "constant": _template_constant,
    "reversal": _template_reversal,
    "sparse_benefit": _template_sparse_benefit,
    "nonlinear": _template_nonlinear,
    "monotone_gradient": _template_monotone_gradient,
    "interaction_only": _template_interaction_only,
    "clustered": _template_clustered,
}


# ---------------------------------------------------------------------------
# Canonical sweep contract type alias
# ---------------------------------------------------------------------------

#: Canonical sweep contract: ``(scenario_fn, kwargs)`` tuple.
#:
#: Each tuple can be invoked as ``scenario_fn(seed=seed, **kwargs)`` to produce
#: a ``(V2GeneratorConfig, dict)`` pair.  The kwargs dict MUST NOT include
#: ``seed`` — seed is injected by ``run_suite_parallel``.
ScenarioSpec = tuple[Callable[..., tuple[V2GeneratorConfig, dict]], dict[str, Any]]


# ---------------------------------------------------------------------------
# build_catalog (Tasks 18.1, 9.2)
# ---------------------------------------------------------------------------

# Hurdle metric IDs — channel_mode applies only to these.
_HURDLE_METRICS = {"revenue_per_visitor"}

# Marginal sweep relevance mapping:
# key → (reference_templates, reference_metrics, kwarg_name)
# "both" = all metric_ids provided by the caller.
_MARGINAL_SWEEP_REF: dict[str, tuple[str, str]] = {
    # (reference_template, reference_metric_set)
    # Pairs are (template_name, "hurdle" | "both")
    "severity_sigma_grid": ("constant", "hurdle"),
    "n_nuisance_grid": ("constant", "both"),
    "n_visitors_grid": ("constant", "both"),
    "treatment_allocation_grid": ("constant", "both"),
    "benefit_prevalence_grid": ("sparse_benefit", "both"),
    "baseline_rate_grid": ("constant", "both"),
    "revenue_model_grid": ("constant", "hurdle"),
}

# Maps each marginal grid parameter name to the template kwarg name it controls.
_MARGINAL_GRID_TO_KWARG: dict[str, str] = {
    "severity_sigma_grid": "severity_sigma",
    "n_nuisance_grid": "n_nuisance",
    "n_visitors_grid": "n_visitors",
    "treatment_allocation_grid": "treatment_allocation",
    "benefit_prevalence_grid": "benefit_prevalence",
    "baseline_rate_grid": "baseline_rate",
    "revenue_model_grid": "revenue_model",
}


def build_catalog(
    *,
    templates: list[str] | None = None,
    metric_ids: list[str] | None = None,
    effect_scale_grid: list[float],
    # Optional marginal sweep grids
    severity_sigma_grid: list[float] | None = None,
    n_nuisance_grid: list[int] | None = None,
    n_visitors_grid: list[int] | None = None,
    treatment_allocation_grid: list[float] | None = None,
    benefit_prevalence_grid: list[float] | None = None,
    baseline_rate_grid: list[float] | None = None,
    revenue_model_grid: list[Any] | None = None,
    channel_mode_grid: list[str] | None = None,
    # Defaults for non-swept dimensions
    default_effect_scale: float = 1.0,
    default_n_visitors: int = 1000,
    default_severity_sigma: float = 0.5,
    default_n_nuisance: int = 5,
    default_treatment_allocation: float = 0.5,
    default_benefit_prevalence: float = 0.15,
    default_baseline_rate: float = 0.05,
    # Driver coverage
    categorical_driver: str | None = None,
) -> list[ScenarioSpec]:
    """Build a star-sweep catalog of ``(scenario_fn, kwargs)`` tuples.

    Parameters
    ----------
    templates:
        Template names to include.  Defaults to all 7.
    metric_ids:
        Metric IDs to include.  Defaults to both ``"conversion_rate"`` and
        ``"revenue_per_visitor"``.
    effect_scale_grid:
        Required.  Core grid dimension — all templates × metrics are crossed
        with every value in this list.
    severity_sigma_grid, n_nuisance_grid, n_visitors_grid,
    treatment_allocation_grid, benefit_prevalence_grid, baseline_rate_grid,
    revenue_model_grid:
        Optional marginal sweep grids.  Each grid varies one dimension at a time
        against the relevant reference template / metric (star sweep strategy).
    channel_mode_grid:
        For hurdle metrics, crosses channel_mode into the core grid.
        Defaults to ``["mirror"]`` for backward compatibility.
    default_effect_scale:
        ``effect_scale`` used for marginal sweeps (default 1.0).
    default_n_visitors, default_severity_sigma, default_n_nuisance,
    default_treatment_allocation, default_benefit_prevalence, default_baseline_rate:
        Default values for non-swept dimensions.
    categorical_driver:
        When provided, one additional ``reversal`` spec with this driver is
        appended per metric family (binary and hurdle) before the coverage gate
        is validated.  Must be a categorical or binary feature from the default
        schema (e.g. ``"is_returning"``).  Named profiles set this to
        ``"is_returning"`` so they satisfy the coverage gate by construction.

    Returns
    -------
    list[ScenarioSpec]
        List of ``(scenario_fn, kwargs)`` tuples consumable by
        ``run_suite_parallel``.  The kwargs dicts do NOT include ``seed``.

    Raises
    ------
    ValueError
        If the assembled spec list does not include at least one continuous-driver
        and one categorical-driver (binary counts as categorical) scenario per
        metric family.
    """
    if templates is None:
        templates = list(TEMPLATES.keys())
    if metric_ids is None:
        metric_ids = ["conversion_rate", "revenue_per_visitor"]

    _channel_mode_grid = channel_mode_grid if channel_mode_grid is not None else ["mirror"]

    # Base kwargs shared by all entries (defaults for non-swept dimensions).
    _base_kwargs: dict[str, Any] = {
        "n_visitors": default_n_visitors,
        "severity_sigma": default_severity_sigma,
        "n_nuisance": default_n_nuisance,
        "treatment_allocation": default_treatment_allocation,
        "benefit_prevalence": default_benefit_prevalence,
        "baseline_rate": default_baseline_rate,
    }

    specs: list[ScenarioSpec] = []

    # ------------------------------------------------------------------
    # Core grid: template × metric_id × effect_scale
    # For hurdle metrics, also cross with channel_mode_grid.
    # ------------------------------------------------------------------
    for tmpl_name in templates:
        tmpl_fn = TEMPLATES[tmpl_name]
        for metric_id in metric_ids:
            for es in effect_scale_grid:
                if metric_id in _HURDLE_METRICS:
                    # Cross with channel_mode_grid for hurdle.
                    for cm in _channel_mode_grid:
                        kwargs: dict[str, Any] = {
                            **_base_kwargs,
                            "metric_id": metric_id,
                            "effect_scale": es,
                            "channel_mode": cm,
                        }
                        specs.append((tmpl_fn, kwargs))
                else:
                    kwargs = {
                        **_base_kwargs,
                        "metric_id": metric_id,
                        "effect_scale": es,
                    }
                    specs.append((tmpl_fn, kwargs))

    # ------------------------------------------------------------------
    # Marginal sweeps: one dimension at a time, against relevant ref.
    # ------------------------------------------------------------------
    marginal_grids: dict[str, list[Any] | None] = {
        "severity_sigma_grid": severity_sigma_grid,
        "n_nuisance_grid": n_nuisance_grid,
        "n_visitors_grid": n_visitors_grid,
        "treatment_allocation_grid": treatment_allocation_grid,
        "benefit_prevalence_grid": benefit_prevalence_grid,
        "baseline_rate_grid": baseline_rate_grid,
        "revenue_model_grid": revenue_model_grid,
    }

    for grid_name, grid_values in marginal_grids.items():
        if grid_values is None:
            continue

        ref_tmpl_name, ref_metric_scope = _MARGINAL_SWEEP_REF[grid_name]
        kwarg_name = _MARGINAL_GRID_TO_KWARG[grid_name]

        # Determine which metrics this sweep runs against.
        if ref_metric_scope == "hurdle":
            ref_metrics = [m for m in metric_ids if m in _HURDLE_METRICS]
        else:
            ref_metrics = list(metric_ids)

        # Skip if the reference template is not in the requested templates.
        if ref_tmpl_name not in templates:
            continue

        ref_tmpl_fn = TEMPLATES[ref_tmpl_name]

        for value in grid_values:
            # Skip if this value matches the default (already in core grid).
            default_val = _base_kwargs.get(kwarg_name)
            if default_val is not None and value == default_val:
                continue

            for metric_id in ref_metrics:
                kwargs = {
                    **_base_kwargs,
                    "metric_id": metric_id,
                    "effect_scale": default_effect_scale,
                    kwarg_name: value,
                }
                # For hurdle marginal sweeps, include default channel_mode.
                if metric_id in _HURDLE_METRICS:
                    kwargs["channel_mode"] = _channel_mode_grid[0]
                specs.append((ref_tmpl_fn, kwargs))

    # ------------------------------------------------------------------
    # Categorical driver injection (D5): when categorical_driver is
    # provided, add one reversal spec per metric family with that driver.
    # This ensures profiles satisfy the coverage gate by construction.
    # ------------------------------------------------------------------
    if categorical_driver is not None:
        for metric_id in metric_ids:
            cat_kwargs: dict[str, Any] = {
                **_base_kwargs,
                "metric_id": metric_id,
                "effect_scale": default_effect_scale,
                "driver": categorical_driver,
            }
            if metric_id in _HURDLE_METRICS:
                cat_kwargs["channel_mode"] = _channel_mode_grid[0]
            specs.append((_template_reversal, cat_kwargs))

    # ------------------------------------------------------------------
    # Coverage gate (D5): validate that the assembled specs include at
    # least one continuous-driver and one categorical-driver (binary counts
    # as categorical) scenario per metric family.
    # ------------------------------------------------------------------
    _coverage: dict[str, set[str]] = {
        "binary": set(),   # metric family: metric_id NOT in _HURDLE_METRICS
        "hurdle": set(),   # metric family: metric_id IN _HURDLE_METRICS
    }

    for fn, kw in specs:
        metric_id = kw.get("metric_id", "")
        family = "hurdle" if metric_id in _HURDLE_METRICS else "binary"

        # Determine effective driver and kind.
        explicit_driver = kw.get("driver")
        if explicit_driver is not None:
            raw_kind = _get_driver_kind(explicit_driver)
            # binary counts as categorical for coverage purposes
            driver_coverage_kind = "categorical" if raw_kind in ("binary", "categorical") else "continuous"
            _coverage[family].add(driver_coverage_kind)
        elif fn is _template_constant:
            # constant has no driver — excluded from coverage check.
            pass
        elif fn is _template_clustered:
            # clustered uses session_recency internally → continuous.
            _coverage[family].add("continuous")
        else:
            # All other templates default to session_recency (continuous).
            _coverage[family].add("continuous")

    # Only validate metric families that are actually present in the specs.
    _families_present = {
        ("hurdle" if kw.get("metric_id", "") in _HURDLE_METRICS else "binary")
        for _, kw in specs
    }
    for family in _families_present:
        missing = {"continuous", "categorical"} - _coverage[family]
        if missing:
            raise ValueError(
                f"build_catalog: insufficient driver coverage for {family!r} metric family. "
                f"Missing driver kinds: {sorted(missing)}. "
                "The catalog must include at least one continuous-driver and one "
                "categorical-driver (binary counts as categorical) scenario per metric family. "
                "Use categorical_driver='is_returning' or include templates with categorical drivers."
            )

    return specs


# ---------------------------------------------------------------------------
# Named profiles — preset catalog configurations for build_catalog()
# ---------------------------------------------------------------------------

#: Default 3-category cart config for the thorough profile's revenue_model_grid.
_DEFAULT_CART_CONFIG = CartRevenueConfig(
    categories=[
        ProductCategory(name="budget", base_price=15.0, price_std=3.0, base_purchase_prob=0.6),
        ProductCategory(name="mid", base_price=45.0, price_std=8.0, base_purchase_prob=0.3),
        ProductCategory(name="premium", base_price=120.0, price_std=20.0, base_purchase_prob=0.1),
    ]
)

PROFILES: dict[str, dict] = {
    # ------------------------------------------------------------------
    # validate — minimal smoke test: 1 effect_scale, no marginals, small n.
    # Core grid: 7 templates × 2 metrics × 1 es = 14 binary + 14 hurdle
    # = 14 binary + 14 hurdle (mirror) = 28 total.
    # categorical_driver ensures the coverage gate is satisfied by construction.
    # ------------------------------------------------------------------
    "validate": {
        "effect_scale_grid": [1.0],
        "default_n_visitors": 200,
        "categorical_driver": "is_returning",
    },
    # ------------------------------------------------------------------
    # standard — routine development calibration, ~50 configs.
    # Core: 7 × 2 × 3 es = 42 (binary) + 42 (hurdle) = 84 core.
    # Marginals add ~14–20 more via severity_sigma, n_nuisance, n_visitors,
    # and baseline_rate_grid sweeps.
    # categorical_driver ensures the coverage gate is satisfied by construction.
    # ------------------------------------------------------------------
    "standard": {
        "effect_scale_grid": [0.5, 1.0, 2.0],
        "severity_sigma_grid": [0.3, 1.0],
        "n_nuisance_grid": [0, 10],
        "n_visitors_grid": [500, 2000],
        "baseline_rate_grid": [0.02, 0.05, 0.15],
        "default_n_visitors": 1000,
        "categorical_driver": "is_returning",
    },
    # ------------------------------------------------------------------
    # thorough — pre-release dense coverage, ~150 configs.
    # Denser effect_scale grid + all marginal dimensions including
    # channel_mode_grid, treatment_allocation, benefit_prevalence,
    # and revenue_model_grid.
    # categorical_driver ensures the coverage gate is satisfied by construction.
    # ------------------------------------------------------------------
    "thorough": {
        "effect_scale_grid": [0.25, 0.5, 1.0, 2.0, 4.0],
        "severity_sigma_grid": [0.2, 0.5, 1.0, 2.0],
        "n_nuisance_grid": [0, 5, 15],
        "n_visitors_grid": [250, 500, 1000, 2000, 5000],
        "treatment_allocation_grid": [0.3, 0.5, 0.7],
        "benefit_prevalence_grid": [0.05, 0.15, 0.30],
        "baseline_rate_grid": [0.02, 0.05, 0.10, 0.20],
        "revenue_model_grid": ["lognormal", _DEFAULT_CART_CONFIG],
        "channel_mode_grid": ["mirror", "opposing", "conversion_only", "severity_only"],
        "default_n_visitors": 1000,
        "categorical_driver": "is_returning",
    },
}

