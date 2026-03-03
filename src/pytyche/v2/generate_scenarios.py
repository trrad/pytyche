"""V2 stress scenario catalog for BCF development.

Public API
----------
Template-based API (new):
    TEMPLATES: dict[str, Callable] — registered scenario templates.
        Keys: "constant", "reversal", "sparse_benefit", "nonlinear"
        (further templates added in subsequent tasks)
    Each template callable: (metric_id, effect_scale, **kwargs) -> (V2GeneratorConfig, dict)

Single-scenario functions (return ``(V2GeneratorConfig, dict)``):
    reversal_scenario(*, n_visitors, seed)
    sparse_benefit_scenario(*, n_visitors, benefit_prevalence, seed)
    nonlinear_scenario(*, n_visitors, seed)
    nuisance_inflation_scenario(*, n_visitors, n_nuisance, seed)
    heavy_tail_scenario(*, n_visitors, seed)

Sweep functions (return ``list[tuple[V2GeneratorConfig, dict]]``):
    sample_sweep_scenarios(*, n_visitors_grid, base_seed)
    allocation_sweep_scenarios(*, allocation_grid, n_visitors, base_seed)
    difficulty_sweep_scenarios(*, snr_levels, prevalence_levels,
                               nuisance_dims, allocation_levels,
                               n_visitors, base_seed)

Design
------
- Each function takes a ``seed`` (or ``base_seed`` for sweeps) so that
  ``(function, seed)`` pairs are fully reproducible.
- Metadata dicts carry at minimum ``"scenario_class"`` plus all control-knob
  keys so downstream benchmarking loops can group, filter, and compare runs.
- Configs are ready to pass directly to ``generate_v2_core()``.
- No imports from v1 generator internals.
"""

from __future__ import annotations

import itertools
from typing import Callable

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


def _base_binary_features() -> tuple[FeatureSpec, ...]:
    """Two continuous features used as the causal signal in most scenarios."""
    return (
        FeatureSpec(name="x1", kind="continuous"),
        FeatureSpec(name="x2", kind="continuous"),
    )


def _const_surface(value: float) -> SurfaceConfig:
    """Surface that returns the same scalar for every visitor."""
    return SurfaceConfig(fn=lambda X, v=value: np.full(len(X), v))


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
        Override the default CopulaConfig sampler. When ``MixtureConfig``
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
        - ``"orthogonal"``: conversion uses ``x1``, severity uses ``x2``
          (independent features).  The template's ``p1_surface_fn`` is
          preserved; the severity surface becomes
          ``m1 = m0_base + effect_scale * severity_slope * x2``.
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

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
        Config ready for ``generate_v2_core()`` and machine-readable metadata.
    """
    # 1. Feature list: core features (x1..x5) + n_nuisance noise features
    core_features: list[FeatureSpec] = [
        FeatureSpec(name=f"x{i}", kind="continuous") for i in range(1, 6)
    ]
    nuisance_features: list[FeatureSpec] = [
        FeatureSpec(name=f"z{i}", kind="continuous") for i in range(n_nuisance)
    ]
    all_features = tuple(core_features + nuisance_features)

    # 2. Sampler setup: use provided sampler or default CopulaConfig
    if sampler is None:
        n_total = len(all_features)
        corr = _identity_corr(n_total)
        feature_sampler: CopulaConfig | MixtureConfig = CopulaConfig(
            features=all_features, correlation=corr
        )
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
        """Return a copy of X with all continuous feature columns NOT in keep_cols set to 0."""
        X_masked = X.copy()
        for col in X_masked.columns:
            if col not in keep_cols:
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

    # 3. Build treatment surface from the callable
    p1_surface = p1_surface_fn(effect_scale)

    # 4. MetricMode assembly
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
            # Conversion uses x1 (via p1_surface_fn); severity uses x2.
            m0_surface = _const_surface(_m0_base)
            m1_surface = SurfaceConfig(
                fn=lambda X, _es=effect_scale, _sl=_severity_slope, _b=_m0_base: (
                    _b + _es * _sl * X["x2"].values.astype(float)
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
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Reversal: CATE flips sign at x1 midpoint (x1=0 for standard normal).

    Preserves original surface construction from reversal_scenario:
        p0 = sigmoid(0) = 0.5 constant baseline
        p1 = sigmoid(effect_scale * x1) — flips sign when x1 < 0 vs x1 > 0
    At effect_scale=0, sigmoid(0*x1) = sigmoid(0) = 0.5 = p0 (A/A condition).

    Note: ``baseline_rate`` is NOT used by this template. The baseline is fixed
    at sigmoid(0) = 0.5 to preserve the original reversal surface construction.
    The parameter is still accepted (via **kwargs) and recorded in metadata, but
    does not affect the generated surfaces.
    """
    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X: np.zeros(len(X))))

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return sigmoid_surface(
            SurfaceConfig(
                fn=lambda X, _es=es: _es * X["x1"].values.astype(float)
            )
        )

    # Severity mirroring for hurdle: m1 = m0_base + effect_scale * severity_slope * x1
    # This mirrors the reversal pattern — negative below x1=0, positive above.
    _severity_slope = 5.0

    def _reversal_m1_surface_fn(es: float) -> SurfaceConfig:
        return SurfaceConfig(
            fn=lambda X, _es=es, _sl=_severity_slope: (
                50.0 + _es * _sl * X["x1"].values.astype(float)
            )
        )

    return _build_scenario(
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
    )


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
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Sparse benefit: only visitors above a threshold have positive CATE.

    Preserves original surface construction from sparse_benefit_scenario:
        p0 = constant at baseline_rate (using threshold_surface both above/below=baseline_rate)
        p1 = threshold_surface: above cutoff → min(baseline_rate + effect_scale*0.40, 0.99),
             below → baseline_rate (zero CATE for non-benefit visitors)
    At effect_scale=0, p1 = p0 everywhere (A/A condition).
    """
    from scipy import stats

    cutoff = float(stats.norm.ppf(1.0 - benefit_prevalence))

    p0_surface = _const_surface(baseline_rate)

    def p1_surface_fn(es: float) -> SurfaceConfig:
        above_p1 = min(baseline_rate + es * 0.40, 0.99)
        return threshold_surface(
            SurfaceConfig(fn=lambda X: X["x1"].values.astype(float)),
            cutoff=cutoff,
            above=above_p1,
            below=baseline_rate,
        )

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
    )
    metadata["benefit_prevalence"] = benefit_prevalence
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
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Interaction-only: CATE dominated by x1×x2 product term.

    Uses the logit-additive model with a pure interaction delta:
        p0 = sigmoid(logit(baseline_rate))  — constant baseline
        p1 = sigmoid(logit(baseline_rate) + effect_scale × coeff × x1 × x2)

    The coefficient (3.0) is large enough to produce clear interaction effects.
    Due to Jensen's inequality on the sigmoid, the marginal effects of x1 and x2
    are weak but not exactly zero.  The test is whether the estimator can find
    interactions when marginal signals are minimal.

    For hurdle variants:
        m1 = m0_base + effect_scale × severity_coeff × x1 × x2

    At effect_scale=0, p1 = p0 (A/A condition).
    """
    coeff = 3.0
    intercept = float(logit(baseline_rate))

    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X: np.full(len(X), intercept)))

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return sigmoid_surface(
            SurfaceConfig(
                fn=lambda X, _es=es, _ic=intercept, _c=coeff: (
                    _ic
                    + _es * _c * X["x1"].values.astype(float) * X["x2"].values.astype(float)
                )
            )
        )

    return _build_scenario(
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
    )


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
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Nonlinear: quadratic + interaction treatment surface.

    Uses the logit-additive form to guarantee A/A at effect_scale=0:
        p0 = constant(baseline_rate)
        p1 = sigmoid(logit(baseline_rate) + effect_scale * (0.5*x1^2 + 0.5*x1*x2 - 0.5))

    When effect_scale=0, p1 = sigmoid(logit(baseline_rate)) = baseline_rate = p0 (A/A).

    Note: this differs from the original nonlinear_scenario(), which used a fixed
    p0=0.30 and p1=sigmoid(0.5*x1^2 + 0.5*x1*x2 - 0.5) without a shared intercept,
    so that function does NOT satisfy A/A at effect_scale=0.
    """
    # Use logit(baseline_rate) as the intercept for the logit-additive form.
    # This ensures: when es=0, sigmoid(intercept + 0) = baseline_rate = p0.
    intercept = float(logit(baseline_rate))
    p0_surface = _const_surface(baseline_rate)

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return sigmoid_surface(
            SurfaceConfig(
                fn=lambda X, _es=es, _ic=intercept: (
                    _ic
                    + _es * (
                        0.5 * X["x1"].values.astype(float) ** 2
                        + 0.5 * X["x1"].values.astype(float) * X["x2"].values.astype(float)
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
    )
    metadata["surface_type"] = "quadratic_interaction"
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
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Clustered: monotone_gradient surface shape with MixtureConfig (2 clusters).

    Fixed bundle: 2 clusters with per-cluster logit-additive parameters.

    Per-cluster parameters:
        Cluster 0 (60%): baseline = +0.3 + 0.3×x1
                         delta    = +0.4 + 0.2×x1  (positive treatment effect)
        Cluster 1 (40%): baseline = -0.3 + 0.2×x1
                         delta    = -0.4 - 0.1×x1  (negative treatment effect)

    The constant terms in delta (+0.4 and -0.4) ensure per-cluster mean CATEs are
    clearly different (cluster 0 positive, cluster 1 negative), satisfying the
    recoverable subpopulations property. The slope terms add x1-monotone variation
    within each cluster.

    Surfaces:
        p0 = sigmoid(baseline(x, cluster_id))
        p1 = sigmoid(baseline(x, cluster_id) + effect_scale × delta(x, cluster_id))

    Composite surface uses np.where(X["cluster_id"] == 0, ...) to dispatch per cluster.
    cluster_id is observed — included automatically by generate_core when MixtureConfig is used.

    Both clusters draw x1 from N(+1.0, 1) and N(-1.0, 1) respectively, so cluster_id
    is recoverable from the feature distribution (observable separation in x1).

    Note: does NOT support sampler override — its surface logic depends on cluster_id
    from MixtureConfig, so overriding to CopulaConfig would crash.

    At effect_scale=0, p1 = p0 (A/A condition).
    """
    _N_CLUSTERS = 2
    _WEIGHTS = (0.6, 0.4)

    core_features: list[FeatureSpec] = [
        FeatureSpec(name=f"x{i}", kind="continuous") for i in range(1, 6)
    ]
    nuisance_features: list[FeatureSpec] = [
        FeatureSpec(name=f"z{i}", kind="continuous") for i in range(n_nuisance)
    ]
    all_feature_specs = tuple(core_features + nuisance_features)

    # Per-cluster feature distribution: clusters differ in x1 mean to make cluster_id
    # recoverable from observed features (cluster 0: x1_mean=+1.0, cluster 1: x1_mean=-1.0).
    cluster_params_list = []
    x1_means = [1.0, -1.0]
    for c_idx in range(_N_CLUSTERS):
        params: dict[str, float] = {}
        for feat in all_feature_specs:
            if feat.name == "x1":
                params[f"{feat.name}_mean"] = x1_means[c_idx]
            else:
                params[f"{feat.name}_mean"] = 0.0
            params[f"{feat.name}_std"] = 1.0
        cluster_params_list.append(params)

    mixture_sampler = MixtureConfig(
        features=all_feature_specs,
        weights=_WEIGHTS,
        cluster_params=tuple(cluster_params_list),
    )

    # Per-cluster logit-additive parameters:
    # Cluster 0: baseline = +0.3 + 0.3×x1, delta = +0.4 + 0.2×x1  (positive treatment)
    # Cluster 1: baseline = -0.3 + 0.2×x1, delta = -0.4 - 0.1×x1  (negative treatment)
    def _p0_fn(X: "pd.DataFrame") -> "np.ndarray":
        x1 = X["x1"].values.astype(float)
        cluster_id = X["cluster_id"].values
        baseline_c0 = 0.3 + 0.3 * x1
        baseline_c1 = -0.3 + 0.2 * x1
        baseline = np.where(cluster_id == 0, baseline_c0, baseline_c1)
        return 1.0 / (1.0 + np.exp(-baseline))

    def _p1_fn(X: "pd.DataFrame", _es: float) -> "np.ndarray":
        x1 = X["x1"].values.astype(float)
        cluster_id = X["cluster_id"].values
        baseline_c0 = 0.3 + 0.3 * x1
        baseline_c1 = -0.3 + 0.2 * x1
        baseline = np.where(cluster_id == 0, baseline_c0, baseline_c1)
        delta_c0 = 0.4 + 0.2 * x1
        delta_c1 = -0.4 - 0.1 * x1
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
            x1 = X["x1"].values.astype(float)
            cluster_id = X["cluster_id"].values
            delta_c0 = 0.4 + 0.2 * x1
            delta_c1 = -0.4 - 0.1 * x1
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
    **_kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Monotone gradient: CATE increases smoothly and monotonically with x1.

    Uses the logit-additive model:
        p0 = sigmoid(logit(baseline_rate))  — constant baseline
        p1 = sigmoid(logit(baseline_rate) + effect_scale × slope × x1)
    where slope = 2.0.

    CATE increases smoothly with x1 (dose-response curve).
    At effect_scale=0, p1 = p0 (A/A condition).

    For hurdle variants, severity also follows the same monotone pattern:
        m1 = m0_base + effect_scale × severity_slope × x1
    This mirrors the conversion spatial pattern — severity effect is positive
    for high-x1 visitors and negative for low-x1 visitors.
    """
    slope = 2.0
    severity_slope = 5.0
    intercept = float(logit(baseline_rate))

    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X: np.full(len(X), intercept)))

    def p1_surface_fn(es: float) -> SurfaceConfig:
        return sigmoid_surface(
            SurfaceConfig(
                fn=lambda X, _es=es, _ic=intercept, _sl=slope: (
                    _ic + _es * _sl * X["x1"].values.astype(float)
                )
            )
        )

    def m1_surface_fn(es: float) -> SurfaceConfig:
        return SurfaceConfig(
            fn=lambda X, _es=es, _sl=severity_slope: (
                50.0 + _es * _sl * X["x1"].values.astype(float)
            )
        )

    return _build_scenario(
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
    )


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
# Scenario 1: Reversal
# ---------------------------------------------------------------------------


def reversal_scenario(
    *,
    n_visitors: int = 2000,
    treatment_allocation: float = 0.5,
    seed: int = 42,
) -> tuple[V2GeneratorConfig, dict]:
    """Binary scenario where CATE flips sign based on x1.

    Uses sigmoid surfaces so that p1 < p0 when x1 is small (negative CATE)
    and p1 > p0 when x1 is large (positive CATE).  At least 10% of visitors
    will have negative CATE.

    Parameters
    ----------
    n_visitors:
        Total visitors.
    treatment_allocation:
        Fraction of visitors assigned to treatment.  Default 0.5 (balanced).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
        Config ready for ``generate_v2_core()`` and machine-readable metadata.
    """
    features = _base_binary_features()
    corr = _identity_corr(len(features))
    sampler = CopulaConfig(features=features, correlation=corr)

    # p0: moderate constant baseline ~ 0.50 (sigmoid(0))
    p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X: np.zeros(len(X))))
    # p1: shifted by x1 — positive x1 → higher treatment rate, negative x1 → lower
    # The shift creates reversal: p1 < p0 when x1 < 0
    p1_surface = sigmoid_surface(
        SurfaceConfig(fn=lambda X: X["x1"].values.astype(float))
    )

    metric_mode = MetricMode(
        metric_id="conversion_rate",
        p0_surface=p0_surface,
        p1_surface=p1_surface,
    )

    config = V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=treatment_allocation),
        seed=seed,
        experiment_id=f"reversal-seed{seed}",
    )
    metadata = {
        "scenario_class": "reversal",
        "treatment_allocation": treatment_allocation,
        "seed": seed,
        "n_visitors": n_visitors,
    }
    return config, metadata


# ---------------------------------------------------------------------------
# Scenario 2: Sparse benefit
# ---------------------------------------------------------------------------


def sparse_benefit_scenario(
    *,
    n_visitors: int = 2000,
    benefit_prevalence: float = 0.15,
    treatment_allocation: float = 0.5,
    seed: int = 42,
) -> tuple[V2GeneratorConfig, dict]:
    """Binary scenario where only a small fraction of visitors has positive CATE.

    Uses a threshold surface: visitors above the ``(1 - benefit_prevalence)``
    quantile of x1 get a large positive treatment effect; everyone else gets
    near-zero CATE.  Since x1 is standard-normal, the quantile threshold is
    ``scipy.stats.norm.ppf(1 - benefit_prevalence)``.

    Parameters
    ----------
    n_visitors:
        Total visitors.
    benefit_prevalence:
        Configured fraction of visitors expected to have positive CATE.
    treatment_allocation:
        Fraction of visitors assigned to treatment.  Default 0.5 (balanced).
    seed:
        Random seed for reproducibility.

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
        Config ready for ``generate_v2_core()`` and machine-readable metadata.
    """
    from scipy import stats

    cutoff = float(stats.norm.ppf(1.0 - benefit_prevalence))

    features = _base_binary_features()
    corr = _identity_corr(len(features))
    sampler = CopulaConfig(features=features, correlation=corr)

    # p0: constant baseline ~0.40
    p0_surface = _const_surface(0.40)
    # p1: only visitors with x1 > cutoff (top benefit_prevalence fraction) get lift
    # Threshold: above cutoff → 0.80, below → 0.40 (same as p0 → zero CATE)
    p1_surface = threshold_surface(
        SurfaceConfig(fn=lambda X: X["x1"].values.astype(float)),
        cutoff=cutoff,
        above=0.80,
        below=0.40,
    )

    metric_mode = MetricMode(
        metric_id="conversion_rate",
        p0_surface=p0_surface,
        p1_surface=p1_surface,
    )

    config = V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=treatment_allocation),
        seed=seed,
        experiment_id=f"sparse-benefit-seed{seed}",
    )
    metadata = {
        "scenario_class": "sparse_benefit",
        "benefit_prevalence": benefit_prevalence,
        "treatment_allocation": treatment_allocation,
        "seed": seed,
        "n_visitors": n_visitors,
    }
    return config, metadata


# ---------------------------------------------------------------------------
# Scenario 3: Nonlinear
# ---------------------------------------------------------------------------


def nonlinear_scenario(
    *,
    n_visitors: int = 2000,
    treatment_allocation: float = 0.5,
    seed: int = 42,
) -> tuple[V2GeneratorConfig, dict]:
    """Binary scenario with a quadratic + interaction treatment surface.

    CATE = p1(x) - p0(x) depends nonlinearly on x1 and x2:
    - p0: constant baseline ~0.30
    - p1: sigmoid(0.5*x1^2 + 0.5*x1*x2 - 0.5) — varies with features nonlinearly

    Parameters
    ----------
    n_visitors:
        Total visitors.
    treatment_allocation:
        Fraction of visitors assigned to treatment.  Default 0.5 (balanced).
    seed:
        Random seed.

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
        Config and metadata with ``surface_type`` key.
    """
    features = _base_binary_features()
    corr = _identity_corr(len(features))
    sampler = CopulaConfig(features=features, correlation=corr)

    p0_surface = _const_surface(0.30)
    # Nonlinear: quadratic + interaction + intercept through sigmoid
    p1_surface = sigmoid_surface(
        SurfaceConfig(
            fn=lambda X: (
                0.5 * X["x1"].values.astype(float) ** 2
                + 0.5 * X["x1"].values.astype(float) * X["x2"].values.astype(float)
                - 0.5
            )
        )
    )

    metric_mode = MetricMode(
        metric_id="conversion_rate",
        p0_surface=p0_surface,
        p1_surface=p1_surface,
    )

    config = V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=treatment_allocation),
        seed=seed,
        experiment_id=f"nonlinear-seed{seed}",
    )
    metadata = {
        "scenario_class": "nonlinear",
        "surface_type": "quadratic_interaction",
        "treatment_allocation": treatment_allocation,
        "seed": seed,
        "n_visitors": n_visitors,
    }
    return config, metadata


# ---------------------------------------------------------------------------
# Scenario 4: Nuisance inflation
# ---------------------------------------------------------------------------


def nuisance_inflation_scenario(
    *,
    n_visitors: int = 1000,
    n_nuisance: int = 5,
    treatment_allocation: float = 0.5,
    seed: int = 42,
) -> tuple[V2GeneratorConfig, dict]:
    """Binary scenario with extra uncorrelated nuisance features.

    Uses constant conversion surfaces (p0=0.30, p1=0.35) so that CATE is
    exactly 0.05 per visitor regardless of feature values.  This ensures
    that the population effect is identical across n_nuisance values — even
    though different n_nuisance values change the RNG path through the copula
    sampler, the surfaces don't consume the feature values, so truth is
    invariant to nuisance count.

    ``n_nuisance`` additional continuous features are added with no treatment
    effect contribution.  They appear in observed visitor DataFrames but do
    not appear in the surface computation.

    Parameters
    ----------
    n_visitors:
        Total visitors.
    n_nuisance:
        Number of nuisance features to add (beyond the two causal features).
    treatment_allocation:
        Fraction of visitors assigned to treatment.  Default 0.5 (balanced).
    seed:
        Random seed.

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
        Config and metadata with ``n_nuisance`` key.
    """
    causal_features: list[FeatureSpec] = [
        FeatureSpec(name="x1", kind="continuous"),
        FeatureSpec(name="x2", kind="continuous"),
    ]
    nuisance_features: list[FeatureSpec] = [
        FeatureSpec(name=f"z{i}", kind="continuous") for i in range(n_nuisance)
    ]
    all_features = tuple(causal_features + nuisance_features)
    n_total = len(all_features)
    corr = _identity_corr(n_total)
    sampler = CopulaConfig(features=all_features, correlation=corr)

    # Constant surfaces: CATE = 0.05 for every visitor, regardless of features.
    # This guarantees population effect is identical across n_nuisance values.
    p0_surface = _const_surface(0.30)
    p1_surface = _const_surface(0.35)

    metric_mode = MetricMode(
        metric_id="conversion_rate",
        p0_surface=p0_surface,
        p1_surface=p1_surface,
    )

    config = V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=treatment_allocation),
        seed=seed,
        experiment_id=f"nuisance-n{n_nuisance}-seed{seed}",
    )
    metadata = {
        "scenario_class": "nuisance_inflation",
        "n_nuisance": n_nuisance,
        "treatment_allocation": treatment_allocation,
        "seed": seed,
        "n_visitors": n_visitors,
    }
    return config, metadata


# ---------------------------------------------------------------------------
# Scenario 5: Heavy tail
# ---------------------------------------------------------------------------


def heavy_tail_scenario(
    *,
    n_visitors: int = 2000,
    severity_sigma: float = 2.0,
    treatment_allocation: float = 0.5,
    seed: int = 42,
) -> tuple[V2GeneratorConfig, dict]:
    """Hurdle scenario with configurable LogNormal observation noise.

    Severity mean surfaces (m0, m1) define moderate expected revenue.
    The ``severity_sigma`` parameter controls the LogNormal sigma surfaces,
    determining how heavy-tailed converter revenue draws are around those
    means.  Higher sigma → more extreme revenue outliers, same expected value.

    Parameters
    ----------
    n_visitors:
        Total visitors.
    severity_sigma:
        LogNormal sigma for converter revenue draws.  Controls tail
        heaviness — larger values produce heavier tails around the same
        expected revenue.
    treatment_allocation:
        Fraction of visitors assigned to treatment.  Default 0.5 (balanced).
    seed:
        Random seed.

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
        Config and metadata with ``severity_sigma`` key.
    """
    features = _base_binary_features()
    corr = _identity_corr(len(features))
    sampler = CopulaConfig(features=features, correlation=corr)

    # Conversion surfaces: moderate baseline, small positive lift
    p0_surface = _const_surface(0.30)
    p1_surface = _const_surface(0.35)

    # Severity mean surfaces: moderate expected revenue
    m0_surface = _const_surface(50.0)
    m1_surface = _const_surface(55.0)

    # Sigma surfaces: control tail-heaviness of LogNormal revenue draws
    sigma0_surface = _const_surface(severity_sigma)
    sigma1_surface = _const_surface(severity_sigma)

    metric_mode = MetricMode(
        metric_id="revenue_per_visitor",
        p0_surface=p0_surface,
        p1_surface=p1_surface,
        m0_surface=m0_surface,
        m1_surface=m1_surface,
        sigma0_surface=sigma0_surface,
        sigma1_surface=sigma1_surface,
    )

    config = V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=treatment_allocation),
        seed=seed,
        experiment_id=f"heavy-tail-seed{seed}",
    )
    metadata = {
        "scenario_class": "heavy_tail",
        "severity_sigma": severity_sigma,
        "treatment_allocation": treatment_allocation,
        "seed": seed,
        "n_visitors": n_visitors,
    }
    return config, metadata


# ---------------------------------------------------------------------------
# Sweep 1: Sample sweep
# ---------------------------------------------------------------------------


def sample_sweep_scenarios(
    *,
    n_visitors_grid: list[int],
    base_seed: int = 42,
) -> list[tuple[V2GeneratorConfig, dict]]:
    """Generate configs across a grid of visitor counts.

    Each run gets a unique seed derived from ``base_seed + i`` so runs are
    independently reproducible and comparable.

    Parameters
    ----------
    n_visitors_grid:
        List of visitor counts to sweep over.
    base_seed:
        Base seed; run i uses ``base_seed + i``.

    Returns
    -------
    list of (V2GeneratorConfig, dict)
    """
    results: list[tuple[V2GeneratorConfig, dict]] = []
    for i, n_visitors in enumerate(n_visitors_grid):
        seed = base_seed + i
        features = _base_binary_features()
        corr = _identity_corr(len(features))
        sampler = CopulaConfig(features=features, correlation=corr)

        p0_surface = _const_surface(0.30)
        p1_surface = _const_surface(0.35)

        metric_mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=p0_surface,
            p1_surface=p1_surface,
        )
        config = V2GeneratorConfig(
            n_visitors=n_visitors,
            feature_sampler=sampler,
            metric_mode=metric_mode,
            assignment=AssignmentConfig(treatment_allocation=0.5),
            seed=seed,
            experiment_id=f"sample-sweep-n{n_visitors}-seed{seed}",
        )
        metadata = {
            "scenario_class": "sample_sweep",
            "n_visitors": n_visitors,
            "seed": seed,
        }
        results.append((config, metadata))
    return results


# ---------------------------------------------------------------------------
# Sweep 2: Allocation sweep
# ---------------------------------------------------------------------------


def allocation_sweep_scenarios(
    *,
    allocation_grid: list[float],
    n_visitors: int = 1000,
    base_seed: int = 42,
) -> list[tuple[V2GeneratorConfig, dict]]:
    """Generate configs across a grid of treatment allocation fractions.

    Parameters
    ----------
    allocation_grid:
        List of treatment allocation fractions in (0, 1).
    n_visitors:
        Total visitors (same for all runs in the sweep).
    base_seed:
        Base seed; run i uses ``base_seed + i``.

    Returns
    -------
    list of (V2GeneratorConfig, dict)
    """
    results: list[tuple[V2GeneratorConfig, dict]] = []
    for i, alloc in enumerate(allocation_grid):
        seed = base_seed + i
        features = _base_binary_features()
        corr = _identity_corr(len(features))
        sampler = CopulaConfig(features=features, correlation=corr)

        p0_surface = _const_surface(0.30)
        p1_surface = _const_surface(0.35)

        metric_mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=p0_surface,
            p1_surface=p1_surface,
        )
        config = V2GeneratorConfig(
            n_visitors=n_visitors,
            feature_sampler=sampler,
            metric_mode=metric_mode,
            assignment=AssignmentConfig(treatment_allocation=alloc),
            seed=seed,
            experiment_id=f"alloc-sweep-a{alloc:.2f}-seed{seed}",
        )
        metadata = {
            "scenario_class": "allocation_sweep",
            "treatment_allocation": alloc,
            "n_visitors": n_visitors,
            "seed": seed,
        }
        results.append((config, metadata))
    return results


# ---------------------------------------------------------------------------
# Sweep 3: Difficulty sweep (Task 8.4)
# ---------------------------------------------------------------------------


def difficulty_sweep_scenarios(
    *,
    snr_levels: list[float],
    prevalence_levels: list[float],
    nuisance_dims: list[int],
    allocation_levels: list[float],
    n_visitors: int = 500,
    base_seed: int = 42,
) -> list[tuple[V2GeneratorConfig, dict]]:
    """Parameterized sweep over signal-to-noise, sparsity, nuisance dims, and allocation.

    Generates the full Cartesian product of all four sweep dimensions.
    Each combination gets a unique seed derived from ``base_seed + run_index``.

    The scenario uses a sparse-benefit setup: only visitors above the SNR-scaled
    threshold have positive CATE.  Signal-to-noise is controlled by scaling the
    treatment effect size: higher SNR → larger CATE magnitude (easier recovery).
    Nuisance dimensions add uncorrelated zero-effect features.

    Parameters
    ----------
    snr_levels:
        Signal-to-noise levels (effect scale multipliers).
    prevalence_levels:
        Sparse-benefit prevalence fractions (fraction of visitors with positive CATE).
    nuisance_dims:
        List of nuisance dimensionality values (0 = no nuisance).
    allocation_levels:
        Treatment allocation fractions.
    n_visitors:
        Total visitors per run.
    base_seed:
        Base seed; each run index gets ``base_seed + run_index``.

    Returns
    -------
    list of (V2GeneratorConfig, dict)
        One entry per combination in the full product.
    """
    from scipy import stats

    results: list[tuple[V2GeneratorConfig, dict]] = []

    for run_idx, (snr, prevalence, n_nuisance, alloc) in enumerate(
        itertools.product(snr_levels, prevalence_levels, nuisance_dims, allocation_levels)
    ):
        seed = base_seed + run_idx

        # Build feature list: causal signal + nuisance
        causal_features: list[FeatureSpec] = [
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        ]
        nuisance_features: list[FeatureSpec] = [
            FeatureSpec(name=f"z{i}", kind="continuous") for i in range(n_nuisance)
        ]
        all_features = tuple(causal_features + nuisance_features)
        n_total = len(all_features)
        corr = _identity_corr(n_total)
        sampler = CopulaConfig(features=all_features, correlation=corr)

        # Sparse-benefit threshold for x1 (standard normal)
        cutoff = float(stats.norm.ppf(1.0 - prevalence))

        # SNR controls the effect magnitude: above threshold, CATE = snr * 0.20
        # Higher SNR → larger lift → easier to detect
        above_p1 = min(0.30 + snr * 0.20, 0.99)  # clamp to valid probability
        p0_surface = _const_surface(0.30)
        p1_surface = threshold_surface(
            SurfaceConfig(fn=lambda X: X["x1"].values.astype(float)),
            cutoff=cutoff,
            above=above_p1,
            below=0.30,  # zero CATE for non-benefit visitors
        )

        metric_mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=p0_surface,
            p1_surface=p1_surface,
        )
        config = V2GeneratorConfig(
            n_visitors=n_visitors,
            feature_sampler=sampler,
            metric_mode=metric_mode,
            assignment=AssignmentConfig(treatment_allocation=alloc),
            seed=seed,
            experiment_id=(
                f"difficulty-snr{snr}-prev{prevalence}-nuis{n_nuisance}"
                f"-alloc{alloc:.2f}-seed{seed}"
            ),
        )
        metadata = {
            "scenario_class": "difficulty_sweep",
            "snr": snr,
            "benefit_prevalence": prevalence,
            "n_nuisance": n_nuisance,
            "treatment_allocation": alloc,
            "n_visitors": n_visitors,
            "seed": seed,
        }
        results.append((config, metadata))

    return results
