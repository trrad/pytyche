"""Tests for generate_scenarios: template registry, binary/hurdle config validity,
effect scale controls, baseline rate controls, A/A condition, metadata completeness,
and the preserved TestTreatmentAllocationParameter class.

Test classes
------------
TestTemplateRegistry
    TEMPLATES dict completeness and callable contract for all 7 named templates.
TestBinaryConfigValidity
    Templates produce valid binary configs and CalibrationBundles for conversion_rate.
TestHurdleConfigValidity
    Templates produce valid hurdle configs and CalibrationBundles for revenue_per_visitor.
TestEffectScaleControlsCateMagnitude
    Effect scale monotonically controls CATE magnitude; p0 is unchanged across scales.
TestBaselineRateControlsP0
    baseline_rate parameter controls the p0 surface for templates that respect it.
TestZeroEffectScaleProducesAA
    effect_scale=0 produces zero CATE everywhere for all templates and both metric IDs.
TestMetadataCompleteness
    Metadata dict contains required keys with correct values for all existing templates.
TestTreatmentAllocationParameter
    All five single-scenario builders accept a treatment_allocation parameter.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import BUSINESS, EXACT, NUMERICAL, RECOVERY

from pytyche.v2.generate_core import (
    CopulaConfig,
    FeatureSpec,
    MixtureConfig,
    SurfaceConfig,
    V2GeneratorConfig,
    generate_v2_core,
    sample_features,
    sigmoid_surface,
)
from pytyche.v2.generate_scenarios import (
    PROFILES,
    TEMPLATES,
    ScenarioSpec,
    _HURDLE_METRICS,
    _build_default_mixture_sampler,
    _build_scenario,
    _resolve_driver,
    _template_clustered,
    _template_constant,
    build_catalog,
    DriverInfo,
)
from pytyche.v2.runner import make_scenario_id


# ---------------------------------------------------------------------------
# Template infrastructure (Task 1.1)
# ---------------------------------------------------------------------------

#: The 4 templates present after tasks 3.1/3.2 (before 3.3 adds monotone_gradient,
#: interaction_only, clustered).
TEMPLATE_NAMES_INITIAL = {"constant", "reversal", "sparse_benefit", "nonlinear"}

#: All 9 templates from the full spec (7 original + clustered_realistic + clustered_complex).
TEMPLATE_NAMES_ALL = {
    "constant",
    "reversal",
    "sparse_benefit",
    "nonlinear",
    "monotone_gradient",
    "interaction_only",
    "clustered",
    "clustered_realistic",
    "clustered_complex",
}


def invoke_template(
    template_name: str,
    metric_id: str = "conversion_rate",
    effect_scale: float = 1.0,
    **kwargs,
) -> tuple[V2GeneratorConfig, dict]:
    """Invoke a template from the TEMPLATES dict.

    Parameters
    ----------
    template_name:
        Key into ``TEMPLATES``.
    metric_id:
        Metric ID to pass to the template.
    effect_scale:
        Effect scale to pass to the template.
    **kwargs:
        Additional kwargs forwarded to the template callable.

    Returns
    -------
    tuple[V2GeneratorConfig, dict]
    """
    template_fn = TEMPLATES[template_name]
    return template_fn(metric_id=metric_id, effect_scale=effect_scale, **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Task 2.1 — Template registry: completeness (xfail) and callable signature
# ---------------------------------------------------------------------------


class TestTemplateRegistry:
    """TEMPLATES dict completeness and callable contract for all 7 named templates."""

    def test_templates_contains_all_seven_names(self) -> None:
        """TEMPLATES must contain exactly all 7 names from the full spec."""
        assert set(TEMPLATES.keys()) == TEMPLATE_NAMES_ALL, (
            f"TEMPLATES keys {set(TEMPLATES.keys())} != expected {TEMPLATE_NAMES_ALL}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_existing_template_callable_signature(self, template_name: str) -> None:
        """Each existing template must accept (metric_id, effect_scale, **kwargs) and
        return (V2GeneratorConfig, dict)."""
        config, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert isinstance(config, V2GeneratorConfig), (
            f"Template '{template_name}': first return value must be V2GeneratorConfig, "
            f"got {type(config).__name__}"
        )
        assert isinstance(metadata, dict), (
            f"Template '{template_name}': second return value must be dict, "
            f"got {type(metadata).__name__}"
        )


# ---------------------------------------------------------------------------
# Task 2.2 — Binary config validity for each existing template
# ---------------------------------------------------------------------------


class TestBinaryConfigValidity:
    """Templates produce valid binary configs and CalibrationBundles for conversion_rate."""

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_config_has_correct_metric_id(self, template_name: str) -> None:
        """Template with metric_id='conversion_rate' must return config with
        MetricMode.metric_id='conversion_rate'."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert config.metric_mode.metric_id == "conversion_rate", (
            f"Template '{template_name}': expected metric_id='conversion_rate', "
            f"got {config.metric_mode.metric_id!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_config_has_no_severity_surfaces(self, template_name: str) -> None:
        """Template with metric_id='conversion_rate' must have all severity surfaces as None."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert config.metric_mode.m0_surface is None, (
            f"Template '{template_name}': m0_surface must be None for conversion_rate"
        )
        assert config.metric_mode.m1_surface is None, (
            f"Template '{template_name}': m1_surface must be None for conversion_rate"
        )
        assert config.metric_mode.sigma0_surface is None, (
            f"Template '{template_name}': sigma0_surface must be None for conversion_rate"
        )
        assert config.metric_mode.sigma1_surface is None, (
            f"Template '{template_name}': sigma1_surface must be None for conversion_rate"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_config_produces_valid_calibration_bundle(
        self, template_name: str
    ) -> None:
        """Template with metric_id='conversion_rate' must produce a valid CalibrationBundle."""
        from pytyche.v2.contracts import CalibrationBundle, CalibrationTruth, ObservedExperimentData
        from pytyche.v2.generate_core import generate_v2_core

        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert isinstance(bundle, CalibrationBundle), (
            f"Template '{template_name}': generate_v2_core must return CalibrationBundle"
        )
        assert isinstance(bundle.observed, ObservedExperimentData), (
            f"Template '{template_name}': bundle.observed must be ObservedExperimentData"
        )
        assert isinstance(bundle.truth, CalibrationTruth), (
            f"Template '{template_name}': bundle.truth must be CalibrationTruth"
        )
        assert bundle.observed.metric == "conversion_rate", (
            f"Template '{template_name}': bundle.observed.metric must be 'conversion_rate'"
        )


# ---------------------------------------------------------------------------
# Task 2.3 — Hurdle config validity for each existing template
# ---------------------------------------------------------------------------


class TestHurdleConfigValidity:
    """Templates produce valid hurdle configs and CalibrationBundles for revenue_per_visitor."""

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_config_has_all_six_surfaces_non_none(
        self, template_name: str
    ) -> None:
        """Template with metric_id='revenue_per_visitor' must have all six surfaces non-None
        and must produce metric_id='revenue_per_visitor' on the config."""
        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        assert config.metric_mode.metric_id == "revenue_per_visitor", (
            f"Template '{template_name}': expected metric_id='revenue_per_visitor', "
            f"got {config.metric_mode.metric_id!r}"
        )
        assert config.metric_mode.p0_surface is not None, (
            f"Template '{template_name}': p0_surface must be non-None for revenue_per_visitor"
        )
        assert config.metric_mode.p1_surface is not None, (
            f"Template '{template_name}': p1_surface must be non-None for revenue_per_visitor"
        )
        assert config.metric_mode.m0_surface is not None, (
            f"Template '{template_name}': m0_surface must be non-None for revenue_per_visitor"
        )
        assert config.metric_mode.m1_surface is not None, (
            f"Template '{template_name}': m1_surface must be non-None for revenue_per_visitor"
        )
        assert config.metric_mode.sigma0_surface is not None, (
            f"Template '{template_name}': sigma0_surface must be non-None for revenue_per_visitor"
        )
        assert config.metric_mode.sigma1_surface is not None, (
            f"Template '{template_name}': sigma1_surface must be non-None for revenue_per_visitor"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_config_produces_valid_calibration_bundle(
        self, template_name: str
    ) -> None:
        """Template with metric_id='revenue_per_visitor' must produce a valid CalibrationBundle."""
        from pytyche.v2.contracts import CalibrationBundle, CalibrationTruth, ObservedExperimentData
        from pytyche.v2.generate_core import generate_v2_core

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert isinstance(bundle, CalibrationBundle), (
            f"Template '{template_name}': generate_v2_core must return CalibrationBundle"
        )
        assert isinstance(bundle.observed, ObservedExperimentData), (
            f"Template '{template_name}': bundle.observed must be ObservedExperimentData"
        )
        assert isinstance(bundle.truth, CalibrationTruth), (
            f"Template '{template_name}': bundle.truth must be CalibrationTruth"
        )
        assert bundle.observed.metric == "revenue_per_visitor", (
            f"Template '{template_name}': bundle.observed.metric must be 'revenue_per_visitor'"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_bundle_truth_has_cate_per_visitor(
        self, template_name: str
    ) -> None:
        """Hurdle CalibrationBundle must have cate_per_visitor array in truth."""
        from pytyche.v2.contracts import AlignedVisitorArray
        from pytyche.v2.generate_core import generate_v2_core

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert bundle.truth.cate_per_visitor is not None, (
            f"Template '{template_name}': bundle.truth.cate_per_visitor must be non-None"
        )
        assert isinstance(bundle.truth.cate_per_visitor, AlignedVisitorArray), (
            f"Template '{template_name}': bundle.truth.cate_per_visitor must be AlignedVisitorArray"
        )
        assert len(bundle.truth.cate_per_visitor.values) == config.n_visitors, (
            f"Template '{template_name}': cate_per_visitor length {len(bundle.truth.cate_per_visitor.values)} "
            f"must equal n_visitors={config.n_visitors}"
        )


# ---------------------------------------------------------------------------
# Task 2.4 — Effect scale controls CATE magnitude
# ---------------------------------------------------------------------------


#: Templates where baseline_rate controls p0 (excludes reversal, which always
#: uses sigmoid(0) = 0.5 as its baseline by design, and excludes clustered,
#: which uses hardcoded per-cluster logit-additive parameters independent of baseline_rate).
BASELINE_RATE_TEMPLATES = {"constant", "sparse_benefit", "nonlinear", "monotone_gradient", "interaction_only"}


class TestEffectScaleControlsCateMagnitude:
    """Effect scale monotonically controls CATE magnitude; baseline rates are stable.

    Spec requirement: "Effect scale controls CATE magnitude"
    - effect_scale=0 produces zero CATE for all visitors (A/A condition)
    - Scaling is monotone: mean absolute CATE at effect_scale=0.5 < effect_scale=1.0
    - Baseline rates (p0) are unchanged when effect_scale changes
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_zero_effect_scale_produces_zero_cate_everywhere(
        self, template_name: str
    ) -> None:
        """effect_scale=0 must produce zero per-visitor CATE for all visitors."""
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=0.0,
            n_visitors=300,
            seed=42,
        )
        bundle = generate_v2_core(config)
        cate_values = bundle.truth.cate_per_visitor.values
        max_abs_cate = float(np.max(np.abs(cate_values)))
        assert max_abs_cate < EXACT, (
            f"Template '{template_name}' with effect_scale=0: max |CATE| = {max_abs_cate:.2e}, "
            f"expected < {EXACT:.2e} (A/A condition requires exactly zero CATE everywhere)"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_effect_scale_monotone_half_produces_smaller_mean_abs_cate(
        self, template_name: str
    ) -> None:
        """Mean absolute per-visitor CATE at effect_scale=0.5 must be strictly smaller
        than at effect_scale=1.0."""
        config_half, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=0.5,
            n_visitors=300,
            seed=42,
        )
        config_full, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=300,
            seed=42,
        )
        bundle_half = generate_v2_core(config_half)
        bundle_full = generate_v2_core(config_full)

        mean_abs_half = float(np.mean(np.abs(bundle_half.truth.cate_per_visitor.values)))
        mean_abs_full = float(np.mean(np.abs(bundle_full.truth.cate_per_visitor.values)))

        assert mean_abs_half < mean_abs_full, (
            f"Template '{template_name}': mean |CATE| at effect_scale=0.5 ({mean_abs_half:.6f}) "
            f"must be strictly smaller than at effect_scale=1.0 ({mean_abs_full:.6f})"
        )

    @pytest.mark.parametrize("template_name", sorted(BASELINE_RATE_TEMPLATES))
    def test_baseline_rate_p0_unchanged_across_effect_scales(
        self, template_name: str
    ) -> None:
        """p0 surface values must be identical when only effect_scale differs.

        Uses a fixed feature matrix sampled once and applies the p0 surface from
        both configs to the same features. p0 must not depend on effect_scale.
        """
        rng = np.random.default_rng(99)

        config_half, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=0.5,
            n_visitors=300,
            seed=42,
        )
        config_full, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=300,
            seed=42,
        )

        # Sample a shared feature matrix and evaluate both p0 surfaces.
        X = sample_features(config_half.feature_sampler, rng, n=300)
        p0_half = config_half.metric_mode.p0_surface.fn(X)
        p0_full = config_full.metric_mode.p0_surface.fn(X)

        max_diff = float(np.max(np.abs(p0_half - p0_full)))
        assert max_diff < EXACT, (
            f"Template '{template_name}': p0 surface must be identical for effect_scale=0.5 "
            f"and effect_scale=1.0, but max |p0_half - p0_full| = {max_diff:.2e}"
        )


# ---------------------------------------------------------------------------
# Task 2.4b — Baseline rate controls p0
# ---------------------------------------------------------------------------


class TestBaselineRateControlsP0:
    """baseline_rate parameter controls the p0 surface for templates that support it.

    Only tests templates that respect baseline_rate (constant, sparse_benefit, nonlinear).
    The reversal template is excluded — it always uses sigmoid(0)=0.5 as baseline by design
    (documented in _template_reversal docstring).
    """

    @pytest.mark.parametrize("template_name", sorted(BASELINE_RATE_TEMPLATES))
    def test_baseline_rate_002_produces_p0_near_002(
        self, template_name: str
    ) -> None:
        """Template called with baseline_rate=0.02 must produce p0 centered near 0.02."""
        rng = np.random.default_rng(7)
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=300,
            seed=42,
            baseline_rate=0.02,
        )
        X = sample_features(config.feature_sampler, rng, n=300)
        p0_values = config.metric_mode.p0_surface.fn(X)
        mean_p0 = float(np.mean(p0_values))
        assert abs(mean_p0 - 0.02) < NUMERICAL, (
            f"Template '{template_name}' with baseline_rate=0.02: "
            f"mean p0 = {mean_p0:.6f}, expected near 0.02 (tolerance {NUMERICAL})"
        )

    @pytest.mark.parametrize("template_name", sorted(BASELINE_RATE_TEMPLATES))
    def test_baseline_rate_030_produces_p0_near_030(
        self, template_name: str
    ) -> None:
        """Template called with baseline_rate=0.30 must produce p0 centered near 0.30."""
        rng = np.random.default_rng(7)
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=300,
            seed=42,
            baseline_rate=0.30,
        )
        X = sample_features(config.feature_sampler, rng, n=300)
        p0_values = config.metric_mode.p0_surface.fn(X)
        mean_p0 = float(np.mean(p0_values))
        assert abs(mean_p0 - 0.30) < NUMERICAL, (
            f"Template '{template_name}' with baseline_rate=0.30: "
            f"mean p0 = {mean_p0:.6f}, expected near 0.30 (tolerance {NUMERICAL})"
        )

    @pytest.mark.parametrize("template_name", sorted(BASELINE_RATE_TEMPLATES))
    def test_baseline_rate_002_lower_than_030(
        self, template_name: str
    ) -> None:
        """Mean p0 at baseline_rate=0.02 must be strictly lower than at baseline_rate=0.30."""
        rng = np.random.default_rng(7)
        config_low, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=300,
            seed=42,
            baseline_rate=0.02,
        )
        config_high, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=300,
            seed=42,
            baseline_rate=0.30,
        )
        X = sample_features(config_low.feature_sampler, rng, n=300)
        p0_low = float(np.mean(config_low.metric_mode.p0_surface.fn(X)))
        p0_high = float(np.mean(config_high.metric_mode.p0_surface.fn(X)))
        assert p0_low < p0_high, (
            f"Template '{template_name}': mean p0 at baseline_rate=0.02 ({p0_low:.6f}) "
            f"must be strictly less than at baseline_rate=0.30 ({p0_high:.6f})"
        )


# ---------------------------------------------------------------------------
# Task 2.5 — Zero effect scale produces A/A test (both metric IDs)
# ---------------------------------------------------------------------------


class TestZeroEffectScaleProducesAA:
    """effect_scale=0 produces zero CATE everywhere for all templates and both metric IDs.

    Spec requirement: "Zero effect scale produces A/A test"
    - p1 = p0 exactly for conversion_rate (zero CATE everywhere)
    - truth.cate_per_visitor all near zero (< EXACT = 1e-10) for both metric IDs
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_zero_effect_scale_conversion_rate_zero_cate(
        self, template_name: str
    ) -> None:
        """effect_scale=0 with conversion_rate must yield all-zero per-visitor CATE."""
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=0.0,
            n_visitors=200,
            seed=7,
        )
        bundle = generate_v2_core(config)
        cate_values = bundle.truth.cate_per_visitor.values
        max_abs_cate = float(np.max(np.abs(cate_values)))
        assert max_abs_cate < EXACT, (
            f"Template '{template_name}', metric='conversion_rate', effect_scale=0: "
            f"max |CATE| = {max_abs_cate:.2e}, expected < {EXACT:.2e} (A/A requires zero CATE)"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_zero_effect_scale_revenue_per_visitor_zero_cate(
        self, template_name: str
    ) -> None:
        """effect_scale=0 with revenue_per_visitor must yield all-zero per-visitor CATE."""
        config, _ = invoke_template(
            template_name,
            metric_id="revenue_per_visitor",
            effect_scale=0.0,
            n_visitors=200,
            seed=7,
        )
        bundle = generate_v2_core(config)
        cate_values = bundle.truth.cate_per_visitor.values
        max_abs_cate = float(np.max(np.abs(cate_values)))
        assert max_abs_cate < EXACT, (
            f"Template '{template_name}', metric='revenue_per_visitor', effect_scale=0: "
            f"max |CATE| = {max_abs_cate:.2e}, expected < {EXACT:.2e} (A/A requires zero CATE)"
        )


# ---------------------------------------------------------------------------
# Task 2.6 — Metadata completeness for all existing templates
# ---------------------------------------------------------------------------


REQUIRED_METADATA_KEYS = {"scenario_class", "template", "metric_id", "effect_scale", "n_visitors", "seed"}
"""Minimum set of keys every template metadata dict must contain (spec: Scenario templates support dual metric IDs)."""


class TestMetadataCompleteness:
    """Metadata dict returned by every existing template contains required keys with correct values.

    Spec requirement: "Scenario templates support dual metric IDs" — metadata requirements.
    - scenario_class, template, metric_id, effect_scale, n_visitors, seed are always present
    - scenario_class matches the template name (required by make_scenario_id() in runner.py)
    - template matches the template name
    - metric_id matches what was passed in
    - effect_scale matches what was passed in
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_metadata_contains_all_required_keys(self, template_name: str) -> None:
        """Metadata dict must contain the minimum required keys for both metric IDs."""
        for metric_id in ("conversion_rate", "revenue_per_visitor"):
            _, metadata = invoke_template(
                template_name,
                metric_id=metric_id,
                effect_scale=1.0,
                seed=42,
            )
            missing = REQUIRED_METADATA_KEYS - set(metadata.keys())
            assert not missing, (
                f"Template '{template_name}' with metric_id='{metric_id}': "
                f"metadata missing required keys: {missing}"
            )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_scenario_class_matches_template_name(self, template_name: str) -> None:
        """metadata['scenario_class'] must equal the template name (required by make_scenario_id)."""
        _, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert metadata["scenario_class"] == template_name, (
            f"Template '{template_name}': expected metadata['scenario_class'] == '{template_name}', "
            f"got {metadata['scenario_class']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_template_key_matches_template_name(self, template_name: str) -> None:
        """metadata['template'] must equal the template name."""
        _, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert metadata["template"] == template_name, (
            f"Template '{template_name}': expected metadata['template'] == '{template_name}', "
            f"got {metadata['template']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    @pytest.mark.parametrize("metric_id", ["conversion_rate", "revenue_per_visitor"])
    def test_metric_id_matches_passed_value(self, template_name: str, metric_id: str) -> None:
        """metadata['metric_id'] must match the metric_id argument passed to the template."""
        _, metadata = invoke_template(
            template_name, metric_id=metric_id, effect_scale=1.0, seed=42
        )
        assert metadata["metric_id"] == metric_id, (
            f"Template '{template_name}': expected metadata['metric_id'] == '{metric_id}', "
            f"got {metadata['metric_id']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    @pytest.mark.parametrize("effect_scale", [0.0, 0.5, 1.0, 2.0])
    def test_effect_scale_matches_passed_value(
        self, template_name: str, effect_scale: float
    ) -> None:
        """metadata['effect_scale'] must match the effect_scale argument passed to the template."""
        _, metadata = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=effect_scale,
            seed=42,
        )
        assert metadata["effect_scale"] == effect_scale, (
            f"Template '{template_name}': expected metadata['effect_scale'] == {effect_scale}, "
            f"got {metadata['effect_scale']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    @pytest.mark.parametrize("n_visitors", [100, 500, 2000])
    def test_n_visitors_matches_passed_value(
        self, template_name: str, n_visitors: int
    ) -> None:
        """metadata['n_visitors'] must match the n_visitors argument passed to the template."""
        _, metadata = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=n_visitors,
            seed=42,
        )
        assert metadata["n_visitors"] == n_visitors, (
            f"Template '{template_name}': expected metadata['n_visitors'] == {n_visitors}, "
            f"got {metadata['n_visitors']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    @pytest.mark.parametrize("seed", [0, 7, 99])
    def test_seed_matches_passed_value(
        self, template_name: str, seed: int
    ) -> None:
        """metadata['seed'] must match the seed argument passed to the template."""
        _, metadata = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=seed,
        )
        assert metadata["seed"] == seed, (
            f"Template '{template_name}': expected metadata['seed'] == {seed}, "
            f"got {metadata['seed']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_scenario_class_is_usable_by_make_scenario_id(self, template_name: str) -> None:
        """make_scenario_id must not raise when given the template's metadata dict."""
        _, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        # make_scenario_id accesses metadata["scenario_class"] — must not raise
        scenario_id = make_scenario_id(metadata)
        assert isinstance(scenario_id, str), (
            f"Template '{template_name}': make_scenario_id must return a str, "
            f"got {type(scenario_id).__name__}"
        )
        assert len(scenario_id) > 0, (
            f"Template '{template_name}': make_scenario_id must return a non-empty string"
        )


# ---------------------------------------------------------------------------
# Task 4.1 — Monotone gradient CATE shape tests
# ---------------------------------------------------------------------------


class TestMonotoneGradientShape:
    """monotone_gradient template produces smoothly increasing CATE with session_recency.

    Spec requirement: "Monotone gradient produces smoothly increasing CATE"
    - Visitors with session_recency in top quartile have higher mean CATE than bottom quartile
    - Relationship is monotonically increasing across 4 quartiles
    - Population CATE is non-zero

    Implementation note: CATE is evaluated by applying p0/p1 surfaces to a
    shared feature matrix (via sample_features), which gives correctly-aligned
    (session_recency, CATE) pairs. This avoids alignment issues between cate_per_visitor
    (ordered by original feature draw) and observed visitor DataFrames (which
    interleave control/treatment indices differently).
    """

    def test_top_quartile_session_recency_has_higher_mean_cate_than_bottom_quartile(self) -> None:
        """Top session_recency quartile visitors must have higher mean CATE than bottom quartile."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )

        # Evaluate p0/p1 surfaces on a fresh feature matrix
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        sr_values = X["session_recency"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        # Split by session_recency quartile
        q25 = float(np.percentile(sr_values, 25))
        q75 = float(np.percentile(sr_values, 75))

        bottom_mask = sr_values <= q25
        top_mask = sr_values >= q75

        mean_cate_bottom = float(np.mean(cate_values[bottom_mask]))
        mean_cate_top = float(np.mean(cate_values[top_mask]))

        assert mean_cate_top > mean_cate_bottom, (
            f"monotone_gradient: mean CATE in top session_recency quartile ({mean_cate_top:.6f}) "
            f"must be higher than bottom quartile ({mean_cate_bottom:.6f})"
        )

    def test_cate_is_monotonically_increasing_across_four_session_recency_quartiles(self) -> None:
        """Mean CATE must increase with each successive session_recency quartile."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )

        # Evaluate surfaces on a fresh feature matrix
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        sr_values = X["session_recency"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        # Split into 4 quartiles
        q25 = float(np.percentile(sr_values, 25))
        q50 = float(np.percentile(sr_values, 50))
        q75 = float(np.percentile(sr_values, 75))

        q1_mask = sr_values <= q25
        q2_mask = (sr_values > q25) & (sr_values <= q50)
        q3_mask = (sr_values > q50) & (sr_values <= q75)
        q4_mask = sr_values > q75

        mean_q1 = float(np.mean(cate_values[q1_mask]))
        mean_q2 = float(np.mean(cate_values[q2_mask]))
        mean_q3 = float(np.mean(cate_values[q3_mask]))
        mean_q4 = float(np.mean(cate_values[q4_mask]))

        assert mean_q1 < mean_q2, (
            f"monotone_gradient: Q1 mean CATE ({mean_q1:.6f}) must be less than Q2 ({mean_q2:.6f})"
        )
        assert mean_q2 < mean_q3, (
            f"monotone_gradient: Q2 mean CATE ({mean_q2:.6f}) must be less than Q3 ({mean_q3:.6f})"
        )
        assert mean_q3 < mean_q4, (
            f"monotone_gradient: Q3 mean CATE ({mean_q3:.6f}) must be less than Q4 ({mean_q4:.6f})"
        )

    def test_population_cate_is_nonzero(self) -> None:
        """Population mean CATE must be non-zero (effect_scale=1.0 produces a real effect)."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        bundle = generate_v2_core(config)

        mean_cate = float(np.mean(bundle.truth.cate_per_visitor.values))
        assert abs(mean_cate) > NUMERICAL, (
            f"monotone_gradient: population mean CATE ({mean_cate:.6f}) must be non-zero "
            f"(> {NUMERICAL:.2e}) for effect_scale=1.0"
        )


# ---------------------------------------------------------------------------
# Task 4.3 — Hurdle surface mirroring tests
# ---------------------------------------------------------------------------


class TestHurdleSurfaceMirroring:
    """reversal template with revenue_per_visitor: severity surfaces mirror conversion surfaces.

    Spec requirement: "Hurdle surfaces follow channel mode"
    - reversal template with revenue_per_visitor has severity surfaces that exhibit
      the same spatial reversal as conversion surfaces
    - CATE sign flips across the same feature boundary
    - Conversion CATE sign and severity effect direction agree below session_recency median and flip above
    """

    def test_reversal_hurdle_conversion_and_severity_agree_below_median(self) -> None:
        """Below session_recency median: conversion CATE sign and severity surface direction must agree."""
        config, _ = invoke_template(
            "reversal",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        from pytyche.v2.generate_core import sample_features
        import pandas as pd

        bundle = generate_v2_core(config)
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        sr_values = all_visitors["session_recency"].values.astype(float)
        median_sr = float(np.median(sr_values))

        # Evaluate p0, p1 surfaces on the visitor features to get conversion CATE
        X = all_visitors
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        conv_cate = p1_vals - p0_vals  # conversion CATE per visitor

        # Evaluate m0, m1 surfaces on visitor features to get severity CATE direction
        m0_vals = config.metric_mode.m0_surface.fn(X)
        m1_vals = config.metric_mode.m1_surface.fn(X)
        sev_effect = m1_vals - m0_vals  # severity delta per visitor

        below_mask = sr_values < median_sr

        mean_conv_cate_below = float(np.mean(conv_cate[below_mask]))
        mean_sev_effect_below = float(np.mean(sev_effect[below_mask]))

        # Below median: reversal causes negative conversion CATE
        # Severity surfaces must mirror — same sign direction (both negative or both related)
        assert mean_conv_cate_below < 0, (
            f"reversal template, below median: conversion CATE ({mean_conv_cate_below:.6f}) "
            f"must be negative below session_recency median"
        )
        assert mean_sev_effect_below < 0, (
            f"reversal template, below median: severity effect ({mean_sev_effect_below:.6f}) "
            f"must be negative (mirror pattern), matching conversion CATE direction"
        )

    def test_reversal_hurdle_conversion_and_severity_agree_above_median(self) -> None:
        """Above session_recency median: conversion CATE and severity effect must both be positive."""
        config, _ = invoke_template(
            "reversal",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        import pandas as pd

        bundle = generate_v2_core(config)
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        sr_values = all_visitors["session_recency"].values.astype(float)
        median_sr = float(np.median(sr_values))

        X = all_visitors
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        conv_cate = p1_vals - p0_vals

        m0_vals = config.metric_mode.m0_surface.fn(X)
        m1_vals = config.metric_mode.m1_surface.fn(X)
        sev_effect = m1_vals - m0_vals

        above_mask = sr_values >= median_sr

        mean_conv_cate_above = float(np.mean(conv_cate[above_mask]))
        mean_sev_effect_above = float(np.mean(sev_effect[above_mask]))

        assert mean_conv_cate_above > 0, (
            f"reversal template, above median: conversion CATE ({mean_conv_cate_above:.6f}) "
            f"must be positive above session_recency median"
        )
        assert mean_sev_effect_above > 0, (
            f"reversal template, above median: severity effect ({mean_sev_effect_above:.6f}) "
            f"must be positive (mirror pattern), matching conversion CATE direction"
        )

    def test_reversal_hurdle_cate_sign_flips_at_median(self) -> None:
        """CATE sign must flip at the session_recency median boundary: negative below, positive above."""
        config, _ = invoke_template(
            "reversal",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        import pandas as pd

        bundle = generate_v2_core(config)
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        sr_values = all_visitors["session_recency"].values.astype(float)
        median_sr = float(np.median(sr_values))

        X = all_visitors
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        conv_cate = p1_vals - p0_vals

        below_mask = sr_values < median_sr
        above_mask = sr_values >= median_sr

        mean_conv_below = float(np.mean(conv_cate[below_mask]))
        mean_conv_above = float(np.mean(conv_cate[above_mask]))

        assert mean_conv_below < 0, (
            f"reversal: mean conversion CATE below median ({mean_conv_below:.6f}) must be negative"
        )
        assert mean_conv_above > 0, (
            f"reversal: mean conversion CATE above median ({mean_conv_above:.6f}) must be positive"
        )


# ---------------------------------------------------------------------------
# Task 4.2 — Interaction-only shape: marginal effects are weak, CATE has variance
# ---------------------------------------------------------------------------


class TestInteractionOnlyShape:
    """Interaction-only template has interaction-dominated effects.

    Spec requirement: "Interaction-only template has interaction-dominated effects"
    - marginal effect of session_recency (averaging over browse_depth) is less than BUSINESS (0.2)
      fraction of joint interaction effect variance
    - marginal effect of browse_depth (averaging over session_recency) is less than BUSINESS (0.2)
      fraction of joint interaction effect variance
    - per-visitor CATE variance exceeds NUMERICAL (1e-4) — heterogeneity IS present
    - logit-additive: delta(x) = coeff * session_recency * browse_depth
    - NOTE: marginals are weak but not exactly zero (Jensen's inequality on sigmoid)
    """

    def test_interaction_only_template_is_registered(self) -> None:
        """The 'interaction_only' key must exist in TEMPLATES."""
        assert "interaction_only" in TEMPLATES, (
            "TEMPLATES must contain 'interaction_only' key"
        )

    def test_cate_has_heterogeneity(self) -> None:
        """Per-visitor CATE variance must exceed NUMERICAL (1e-4) — heterogeneity is present."""
        config, _ = invoke_template(
            "interaction_only",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        bundle = generate_v2_core(config)
        cate_values = bundle.truth.cate_per_visitor.values
        cate_var = float(np.var(cate_values))
        assert cate_var > NUMERICAL, (
            f"interaction_only: per-visitor CATE variance = {cate_var:.2e}, "
            f"expected > {NUMERICAL:.2e} (heterogeneity must be present)"
        )

    def test_marginal_effect_session_recency_is_weak_relative_to_joint_variance(self) -> None:
        """Marginal effect of session_recency (averaging over browse_depth) must be less than BUSINESS (0.2)
        fraction of joint interaction effect variance.

        Method:
        1. Generate bundle and get CATE per visitor.
        2. Get feature matrix via sample_features(config, rng, n).
        3. Split visitors into 2 bins by session_recency (above/below median).
        4. Compute mean CATE in each bin — this is the marginal effect of session_recency.
        5. Compute marginal variance: weighted variance of the 2 bin means.
        6. Assert marginal variance < BUSINESS * joint variance.
        """
        config, _ = invoke_template(
            "interaction_only",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        bundle = generate_v2_core(config)
        cate_values = bundle.truth.cate_per_visitor.values

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        sr = X["session_recency"].values.astype(float)

        joint_variance = float(np.var(cate_values))

        sr_median = float(np.median(sr))
        below_mask = sr <= sr_median
        above_mask = sr > sr_median

        mean_cate_below = float(np.mean(cate_values[below_mask]))
        mean_cate_above = float(np.mean(cate_values[above_mask]))

        n_below = int(np.sum(below_mask))
        n_above = int(np.sum(above_mask))
        n_total = n_below + n_above
        grand_mean = (n_below * mean_cate_below + n_above * mean_cate_above) / n_total
        marginal_var_x1 = float(
            (n_below * (mean_cate_below - grand_mean) ** 2
             + n_above * (mean_cate_above - grand_mean) ** 2)
            / n_total
        )

        assert marginal_var_x1 < BUSINESS * joint_variance, (
            f"interaction_only: marginal variance of session_recency ({marginal_var_x1:.6f}) "
            f"must be < BUSINESS ({BUSINESS}) * joint variance ({joint_variance:.6f}) "
            f"= {BUSINESS * joint_variance:.6f}. "
            f"Marginals should be weak relative to the interaction."
        )

    def test_marginal_effect_browse_depth_is_weak_relative_to_joint_variance(self) -> None:
        """Marginal effect of browse_depth (averaging over session_recency) must be less than BUSINESS (0.2)
        fraction of joint interaction effect variance.

        Same method as session_recency test but split by browse_depth.
        """
        config, _ = invoke_template(
            "interaction_only",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        bundle = generate_v2_core(config)
        cate_values = bundle.truth.cate_per_visitor.values

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        bd = X["browse_depth"].values.astype(float)

        joint_variance = float(np.var(cate_values))

        bd_median = float(np.median(bd))
        below_mask = bd <= bd_median
        above_mask = bd > bd_median

        mean_cate_below = float(np.mean(cate_values[below_mask]))
        mean_cate_above = float(np.mean(cate_values[above_mask]))

        n_below = int(np.sum(below_mask))
        n_above = int(np.sum(above_mask))
        n_total = n_below + n_above
        grand_mean = (n_below * mean_cate_below + n_above * mean_cate_above) / n_total
        marginal_var_x2 = float(
            (n_below * (mean_cate_below - grand_mean) ** 2
             + n_above * (mean_cate_above - grand_mean) ** 2)
            / n_total
        )

        assert marginal_var_x2 < BUSINESS * joint_variance, (
            f"interaction_only: marginal variance of browse_depth ({marginal_var_x2:.6f}) "
            f"must be < BUSINESS ({BUSINESS}) * joint variance ({joint_variance:.6f}) "
            f"= {BUSINESS * joint_variance:.6f}. "
            f"Marginals should be weak relative to the interaction."
        )


# ---------------------------------------------------------------------------
# Task 6.1 — Clustered template structure tests
# ---------------------------------------------------------------------------


class TestClusteredTemplateStructure:
    """clustered template uses MixtureConfig with per-cluster CATE heterogeneity.

    Spec requirement: "Clustered template uses MixtureConfig"
    - feature_sampler is MixtureConfig with at least 2 clusters
    - Per-cluster mean CATEs are not all equal (different clusters have different treatment effects)
    - Metadata includes n_clusters key
    - Template uses monotone_gradient surface shape with per-cluster parameters
    """

    def test_clustered_template_is_registered(self) -> None:
        """The 'clustered' key must exist in TEMPLATES."""
        assert "clustered" in TEMPLATES, (
            "TEMPLATES must contain 'clustered' key"
        )

    def test_feature_sampler_is_mixture_config(self) -> None:
        """clustered template must return a V2GeneratorConfig with MixtureConfig as feature_sampler."""
        from pytyche.v2.generate_core import MixtureConfig

        config, _ = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig), (
            f"clustered: feature_sampler must be MixtureConfig, "
            f"got {type(config.feature_sampler).__name__}"
        )

    def test_mixture_has_at_least_two_clusters(self) -> None:
        """MixtureConfig must have at least 2 clusters."""
        from pytyche.v2.generate_core import MixtureConfig

        config, _ = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig)
        n_clusters = len(config.feature_sampler.weights)
        assert n_clusters >= 2, (
            f"clustered: MixtureConfig must have at least 2 clusters, got {n_clusters}"
        )

    def test_per_cluster_mean_cates_are_different(self) -> None:
        """Per-cluster mean CATEs must differ — different clusters have different treatment effects.

        Method:
        1. Generate bundle with clustered template.
        2. Get all visitors and their cluster_id column.
        3. Evaluate p0/p1 surfaces to get per-visitor CATE.
        4. Split by cluster_id, compute mean CATE per cluster.
        5. Assert that not all cluster-level mean CATEs are equal (differ by > RECOVERY).
        """
        from pytyche.v2.generate_core import MixtureConfig, generate_v2_core, sample_features

        config, _ = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig)

        # Sample features and compute CATE directly from surfaces (aligned)
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)

        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        cluster_ids = X["cluster_id"].values
        unique_clusters = np.unique(cluster_ids)
        cluster_mean_cates = [
            float(np.mean(cate_values[cluster_ids == c])) for c in unique_clusters
        ]

        # Assert clusters differ by more than RECOVERY in at least one pair
        max_diff = max(
            abs(cluster_mean_cates[i] - cluster_mean_cates[j])
            for i in range(len(cluster_mean_cates))
            for j in range(i + 1, len(cluster_mean_cates))
        )
        assert max_diff > RECOVERY, (
            f"clustered: per-cluster mean CATEs must differ by > RECOVERY ({RECOVERY}), "
            f"got max diff = {max_diff:.6f}, cluster means = {cluster_mean_cates}"
        )

    def test_metadata_includes_n_clusters(self) -> None:
        """Metadata must include 'n_clusters' key."""
        _, metadata = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        assert "n_clusters" in metadata, (
            f"clustered: metadata must include 'n_clusters' key, got keys: {list(metadata.keys())}"
        )

    def test_metadata_n_clusters_value_is_correct(self) -> None:
        """metadata['n_clusters'] must equal the number of MixtureConfig clusters."""
        from pytyche.v2.generate_core import MixtureConfig

        config, metadata = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig)
        expected = len(config.feature_sampler.weights)
        assert metadata["n_clusters"] == expected, (
            f"clustered: metadata['n_clusters'] = {metadata['n_clusters']}, "
            f"expected {expected}"
        )

    def test_cluster_params_include_all_feature_kinds(self) -> None:
        """cluster_params must include per-cluster distributions for all feature kinds.

        Task 6.1 — Clustered MixtureConfig includes all feature kinds.

        Spec: "MixtureConfig cluster_params SHALL include per-cluster distributions for all
        feature kinds (continuous: mean/std, categorical: level probabilities, binary: probability)."

        Checks:
        - Each cluster_params dict contains continuous entries: session_recency_mean,
          session_recency_std, browse_depth_mean, browse_depth_std
        - Each cluster_params dict contains categorical entries: device_type_probs (dict),
          channel_probs (dict)
        - Each cluster_params dict contains binary entry: is_returning_prob (float)
        - Distributions are distinct across clusters (the whole point of clustering)
        - The mixture has at least 2 clusters
        """
        from pytyche.v2.generate_core import MixtureConfig

        config, _ = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig)
        sampler = config.feature_sampler
        assert len(sampler.cluster_params) >= 2, (
            f"clustered: must have at least 2 cluster_params entries, got {len(sampler.cluster_params)}"
        )

        for c_idx, params in enumerate(sampler.cluster_params):
            # Continuous features: session_recency and browse_depth
            for feat_name in ("session_recency", "browse_depth"):
                mean_key = f"{feat_name}_mean"
                std_key = f"{feat_name}_std"
                assert mean_key in params, (
                    f"clustered cluster {c_idx}: missing '{mean_key}' in cluster_params; "
                    f"got keys: {sorted(params.keys())}"
                )
                assert std_key in params, (
                    f"clustered cluster {c_idx}: missing '{std_key}' in cluster_params; "
                    f"got keys: {sorted(params.keys())}"
                )
                assert isinstance(params[mean_key], (int, float)), (
                    f"clustered cluster {c_idx}: '{mean_key}' must be numeric, "
                    f"got {type(params[mean_key]).__name__}"
                )
                assert isinstance(params[std_key], (int, float)), (
                    f"clustered cluster {c_idx}: '{std_key}' must be numeric, "
                    f"got {type(params[std_key]).__name__}"
                )

            # Categorical features: device_type and channel
            for feat_name in ("device_type", "channel"):
                probs_key = f"{feat_name}_probs"
                assert probs_key in params, (
                    f"clustered cluster {c_idx}: missing '{probs_key}' in cluster_params; "
                    f"got keys: {sorted(params.keys())}"
                )
                assert isinstance(params[probs_key], dict), (
                    f"clustered cluster {c_idx}: '{probs_key}' must be a dict, "
                    f"got {type(params[probs_key]).__name__}"
                )
                assert len(params[probs_key]) > 0, (
                    f"clustered cluster {c_idx}: '{probs_key}' dict must be non-empty"
                )

            # Binary feature: is_returning
            prob_key = "is_returning_prob"
            assert prob_key in params, (
                f"clustered cluster {c_idx}: missing '{prob_key}' in cluster_params; "
                f"got keys: {sorted(params.keys())}"
            )
            assert isinstance(params[prob_key], (int, float)), (
                f"clustered cluster {c_idx}: '{prob_key}' must be numeric, "
                f"got {type(params[prob_key]).__name__}"
            )

        # Distributions must be distinct across clusters (the whole point of clustering)
        # Check that at least one parameter value differs between cluster 0 and cluster 1
        params_0 = sampler.cluster_params[0]
        params_1 = sampler.cluster_params[1]
        any_distinct = any(
            params_0.get(key) != params_1.get(key)
            for key in ("session_recency_mean", "browse_depth_mean", "is_returning_prob")
        )
        assert any_distinct, (
            "clustered: cluster_params must have DISTINCT distributions per cluster "
            "(session_recency_mean, browse_depth_mean, or is_returning_prob must differ "
            f"between cluster 0 and cluster 1). "
            f"Cluster 0: {params_0}, Cluster 1: {params_1}"
        )


# ---------------------------------------------------------------------------
# Task 6.2 — Clustered template observability tests
# ---------------------------------------------------------------------------


class TestClusteredTemplateObservability:
    """cluster_id is latent — NOT visible to the estimator.

    Spec requirement: "Clustered template produces recoverable subpopulations"
    - cluster_id is used internally for surface dispatch but stripped from output
    - The estimator must discover the latent structure from observed features
    - cluster-conditional feature means differ by more than RECOVERY (0.1)
      in at least one feature dimension (structure IS recoverable)
    - Metadata includes n_clusters key
    """

    def test_cluster_id_is_not_in_observed_visitor_features(self) -> None:
        """cluster_id must NOT be a column in the observed visitor DataFrames."""
        config, _ = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        bundle = generate_v2_core(config)
        for variant in bundle.observed.variants:
            assert "cluster_id" not in variant.visitors.columns, (
                f"clustered: cluster_id must NOT be in {variant.name} visitor columns "
                f"(latent structure must be discovered, not handed to estimator)"
            )

    def test_cluster_id_is_not_in_feature_list(self) -> None:
        """cluster_id must NOT appear in the generated bundle's observed features."""
        import pandas as pd

        config, _ = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        bundle = generate_v2_core(config)

        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        assert "cluster_id" not in all_visitors.columns, (
            f"clustered: cluster_id must NOT be in concatenated visitor columns "
            f"(latent structure must be discovered, not handed to estimator)"
        )

    def test_cluster_conditional_feature_means_differ(self) -> None:
        """Feature means must differ across clusters by > RECOVERY in at least one dimension.

        Uses sample_features directly (which still includes cluster_id) to verify
        that the mixture structure creates recoverable separation in observed features.
        The estimator won't see cluster_id, but the feature distributions ARE separable.
        """
        from pytyche.v2.generate_core import MixtureConfig, sample_features

        config, _ = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig)

        # Use sample_features directly — it still has cluster_id for verification.
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        cluster_ids = X["cluster_id"].values
        unique_clusters = np.unique(cluster_ids)

        # Check continuous feature columns (semantic names: session_recency, browse_depth)
        feature_cols = ["session_recency", "browse_depth"]
        present_cols = [c for c in feature_cols if c in X.columns]
        assert len(present_cols) > 0, (
            f"clustered: must have continuous feature columns {feature_cols} in sampled data; "
            f"got columns: {list(X.columns)}"
        )

        found_separating_feature = False
        for col in present_cols:
            col_values = X[col].values.astype(float)
            cluster_means = [
                float(np.mean(col_values[cluster_ids == c])) for c in unique_clusters
            ]
            max_diff = max(
                abs(cluster_means[i] - cluster_means[j])
                for i in range(len(cluster_means))
                for j in range(i + 1, len(cluster_means))
            )
            if max_diff > RECOVERY:
                found_separating_feature = True
                break

        assert found_separating_feature, (
            f"clustered: cluster-conditional feature means must differ by > RECOVERY ({RECOVERY}) "
            f"in at least one feature dimension. Feature columns: {present_cols}"
        )


# ---------------------------------------------------------------------------
# Task 6.3 — Sampler override on non-clustered template
# ---------------------------------------------------------------------------


class TestSamplerOverride:
    """reversal template can be called with sampler=MixtureConfig to override the default MixtureConfig.

    Spec requirement: "Template sampler override"
    - reversal template called with sampler=MixtureConfig(...) produces config with
      feature_sampler as MixtureConfig
    - Generated data does NOT include cluster_id (latent, stripped by generate_v2_core)

    The override MixtureConfig must include session_recency (continuous) since the
    reversal template surface references that feature.
    """

    @staticmethod
    def _make_test_mixture_config():
        """Create a minimal 2-cluster MixtureConfig for testing sampler override.

        Must include session_recency since the reversal template surface references it.
        """
        from pytyche.v2.generate_core import FeatureSpec, MixtureConfig

        features = (
            FeatureSpec(name="session_recency", kind="continuous"),
            FeatureSpec(name="browse_depth", kind="continuous"),
            FeatureSpec(name="device_type", kind="categorical"),
            FeatureSpec(name="is_returning", kind="binary"),
            FeatureSpec(name="channel", kind="categorical"),
            FeatureSpec(name="z0", kind="continuous"),
            FeatureSpec(name="z1", kind="continuous"),
            FeatureSpec(name="z2", kind="continuous"),
            FeatureSpec(name="z3", kind="continuous"),
            FeatureSpec(name="z4", kind="continuous"),
        )
        cluster_params = (
            {
                "session_recency_mean": 3.0, "session_recency_std": 1.5,
                "browse_depth_mean": 4.0, "browse_depth_std": 2.0,
                "device_type_probs": {"mobile": 0.6, "desktop": 0.3, "tablet": 0.1},
                "is_returning_prob": 0.4,
                "channel_probs": {"organic": 0.5, "paid": 0.3, "social": 0.2},
                "z0_mean": 0.0, "z0_std": 1.0,
                "z1_mean": 0.0, "z1_std": 1.0,
                "z2_mean": 0.0, "z2_std": 1.0,
                "z3_mean": 0.0, "z3_std": 1.0,
                "z4_mean": 0.0, "z4_std": 1.0,
            },
            {
                "session_recency_mean": 1.0, "session_recency_std": 1.5,
                "browse_depth_mean": 2.0, "browse_depth_std": 2.0,
                "device_type_probs": {"mobile": 0.5, "desktop": 0.4, "tablet": 0.1},
                "is_returning_prob": 0.3,
                "channel_probs": {"organic": 0.3, "paid": 0.4, "social": 0.3},
                "z0_mean": 0.0, "z0_std": 1.0,
                "z1_mean": 0.0, "z1_std": 1.0,
                "z2_mean": 0.0, "z2_std": 1.0,
                "z3_mean": 0.0, "z3_std": 1.0,
                "z4_mean": 0.0, "z4_std": 1.0,
            },
        )
        return MixtureConfig(
            features=features,
            weights=(0.5, 0.5),
            cluster_params=cluster_params,
        )

    def test_sampler_override_produces_mixture_config(self) -> None:
        """reversal called with sampler=MixtureConfig must have MixtureConfig as feature_sampler."""
        from pytyche.v2.generate_core import MixtureConfig

        mixture = self._make_test_mixture_config()
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
            sampler=mixture,
        )
        assert isinstance(config.feature_sampler, MixtureConfig), (
            f"reversal with sampler override: feature_sampler must be MixtureConfig, "
            f"got {type(config.feature_sampler).__name__}"
        )

    def test_sampler_override_generated_data_hides_cluster_id(self) -> None:
        """reversal with sampler=MixtureConfig must NOT expose cluster_id in observed features."""
        mixture = self._make_test_mixture_config()
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
            sampler=mixture,
        )
        bundle = generate_v2_core(config)
        for variant in bundle.observed.variants:
            assert "cluster_id" not in variant.visitors.columns, (
                f"reversal with sampler override: cluster_id must NOT be in {variant.name} "
                f"visitor columns (latent, not observed)"
            )


# ---------------------------------------------------------------------------
# Task 12.1 — Hurdle truth component arrays are populated
# ---------------------------------------------------------------------------


class TestHurdleTruthComponentArrays:
    """Hurdle CalibrationBundle truth carries all 6 per-visitor component arrays.

    Spec requirement: CalibrationTruth for hurdle metrics carries
    conv_cate_per_visitor, aov_cate_per_visitor, p0/p1/m0/m1_per_visitor.
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_truth_has_conv_cate_per_visitor(self, template_name: str) -> None:
        """Hurdle CalibrationBundle truth.conv_cate_per_visitor must be non-None with shape (n_visitors,)."""
        from pytyche.v2.contracts import AlignedVisitorArray

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert bundle.truth.conv_cate_per_visitor is not None, (
            f"Template '{template_name}': truth.conv_cate_per_visitor must be non-None for hurdle metric"
        )
        assert isinstance(bundle.truth.conv_cate_per_visitor, AlignedVisitorArray), (
            f"Template '{template_name}': truth.conv_cate_per_visitor must be AlignedVisitorArray"
        )
        assert bundle.truth.conv_cate_per_visitor.values.shape == (config.n_visitors,), (
            f"Template '{template_name}': conv_cate_per_visitor shape must be ({config.n_visitors},), "
            f"got {bundle.truth.conv_cate_per_visitor.values.shape}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_truth_has_aov_cate_per_visitor(self, template_name: str) -> None:
        """Hurdle CalibrationBundle truth.aov_cate_per_visitor must be non-None with shape (n_visitors,)."""
        from pytyche.v2.contracts import AlignedVisitorArray

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert bundle.truth.aov_cate_per_visitor is not None, (
            f"Template '{template_name}': truth.aov_cate_per_visitor must be non-None for hurdle metric"
        )
        assert isinstance(bundle.truth.aov_cate_per_visitor, AlignedVisitorArray), (
            f"Template '{template_name}': truth.aov_cate_per_visitor must be AlignedVisitorArray"
        )
        assert bundle.truth.aov_cate_per_visitor.values.shape == (config.n_visitors,), (
            f"Template '{template_name}': aov_cate_per_visitor shape must be ({config.n_visitors},), "
            f"got {bundle.truth.aov_cate_per_visitor.values.shape}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_truth_has_p0_per_visitor(self, template_name: str) -> None:
        """Hurdle CalibrationBundle truth.p0_per_visitor must be non-None with shape (n_visitors,)."""
        from pytyche.v2.contracts import AlignedVisitorArray

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert bundle.truth.p0_per_visitor is not None, (
            f"Template '{template_name}': truth.p0_per_visitor must be non-None for hurdle metric"
        )
        assert isinstance(bundle.truth.p0_per_visitor, AlignedVisitorArray), (
            f"Template '{template_name}': truth.p0_per_visitor must be AlignedVisitorArray"
        )
        assert bundle.truth.p0_per_visitor.values.shape == (config.n_visitors,), (
            f"Template '{template_name}': p0_per_visitor shape must be ({config.n_visitors},), "
            f"got {bundle.truth.p0_per_visitor.values.shape}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_truth_has_p1_per_visitor(self, template_name: str) -> None:
        """Hurdle CalibrationBundle truth.p1_per_visitor must be non-None with shape (n_visitors,)."""
        from pytyche.v2.contracts import AlignedVisitorArray

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert bundle.truth.p1_per_visitor is not None, (
            f"Template '{template_name}': truth.p1_per_visitor must be non-None for hurdle metric"
        )
        assert isinstance(bundle.truth.p1_per_visitor, AlignedVisitorArray), (
            f"Template '{template_name}': truth.p1_per_visitor must be AlignedVisitorArray"
        )
        assert bundle.truth.p1_per_visitor.values.shape == (config.n_visitors,), (
            f"Template '{template_name}': p1_per_visitor shape must be ({config.n_visitors},), "
            f"got {bundle.truth.p1_per_visitor.values.shape}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_truth_has_m0_per_visitor(self, template_name: str) -> None:
        """Hurdle CalibrationBundle truth.m0_per_visitor must be non-None with shape (n_visitors,)."""
        from pytyche.v2.contracts import AlignedVisitorArray

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert bundle.truth.m0_per_visitor is not None, (
            f"Template '{template_name}': truth.m0_per_visitor must be non-None for hurdle metric"
        )
        assert isinstance(bundle.truth.m0_per_visitor, AlignedVisitorArray), (
            f"Template '{template_name}': truth.m0_per_visitor must be AlignedVisitorArray"
        )
        assert bundle.truth.m0_per_visitor.values.shape == (config.n_visitors,), (
            f"Template '{template_name}': m0_per_visitor shape must be ({config.n_visitors},), "
            f"got {bundle.truth.m0_per_visitor.values.shape}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_hurdle_truth_has_m1_per_visitor(self, template_name: str) -> None:
        """Hurdle CalibrationBundle truth.m1_per_visitor must be non-None with shape (n_visitors,)."""
        from pytyche.v2.contracts import AlignedVisitorArray

        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)

        assert bundle.truth.m1_per_visitor is not None, (
            f"Template '{template_name}': truth.m1_per_visitor must be non-None for hurdle metric"
        )
        assert isinstance(bundle.truth.m1_per_visitor, AlignedVisitorArray), (
            f"Template '{template_name}': truth.m1_per_visitor must be AlignedVisitorArray"
        )
        assert bundle.truth.m1_per_visitor.values.shape == (config.n_visitors,), (
            f"Template '{template_name}': m1_per_visitor shape must be ({config.n_visitors},), "
            f"got {bundle.truth.m1_per_visitor.values.shape}"
        )


# ---------------------------------------------------------------------------
# Task 12.2 — Binary truth has None component arrays
# ---------------------------------------------------------------------------


class TestBinaryTruthComponentsAreNone:
    """Binary CalibrationBundle truth has all 6 hurdle component fields as None.

    Spec: binary metrics have no hurdle decomposition.
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_truth_conv_cate_per_visitor_is_none(self, template_name: str) -> None:
        """Binary CalibrationBundle truth.conv_cate_per_visitor must be None."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.conv_cate_per_visitor is None, (
            f"Template '{template_name}': truth.conv_cate_per_visitor must be None for binary metric"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_truth_aov_cate_per_visitor_is_none(self, template_name: str) -> None:
        """Binary CalibrationBundle truth.aov_cate_per_visitor must be None."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.aov_cate_per_visitor is None, (
            f"Template '{template_name}': truth.aov_cate_per_visitor must be None for binary metric"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_truth_p0_per_visitor_is_none(self, template_name: str) -> None:
        """Binary CalibrationBundle truth.p0_per_visitor must be None."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.p0_per_visitor is None, (
            f"Template '{template_name}': truth.p0_per_visitor must be None for binary metric"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_truth_p1_per_visitor_is_none(self, template_name: str) -> None:
        """Binary CalibrationBundle truth.p1_per_visitor must be None."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.p1_per_visitor is None, (
            f"Template '{template_name}': truth.p1_per_visitor must be None for binary metric"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_truth_m0_per_visitor_is_none(self, template_name: str) -> None:
        """Binary CalibrationBundle truth.m0_per_visitor must be None."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.m0_per_visitor is None, (
            f"Template '{template_name}': truth.m0_per_visitor must be None for binary metric"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_binary_truth_m1_per_visitor_is_none(self, template_name: str) -> None:
        """Binary CalibrationBundle truth.m1_per_visitor must be None."""
        config, _ = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.m1_per_visitor is None, (
            f"Template '{template_name}': truth.m1_per_visitor must be None for binary metric"
        )


# ---------------------------------------------------------------------------
# Task 12.3 — RPV composition identity from raw surface arrays
# ---------------------------------------------------------------------------


class TestRPVCompositionIdentity:
    """cate_per_visitor ≈ p1*m1 - p0*m0 computed from raw surface arrays.

    Spec requirement: RPV CATE decomposition identity.
    Uses EXACT tolerance (1e-10) as this is a mathematical identity.
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL))
    def test_rpv_cate_equals_p1m1_minus_p0m0(self, template_name: str) -> None:
        """truth.cate_per_visitor must equal p1*m1 - p0*m0 to EXACT tolerance."""
        config, _ = invoke_template(
            template_name, metric_id="revenue_per_visitor", effect_scale=1.0, seed=42
        )
        bundle = generate_v2_core(config)
        truth = bundle.truth

        cate = truth.cate_per_visitor.values
        p0 = truth.p0_per_visitor.values
        p1 = truth.p1_per_visitor.values
        m0 = truth.m0_per_visitor.values
        m1 = truth.m1_per_visitor.values

        expected_cate = p1 * m1 - p0 * m0
        max_err = float(np.max(np.abs(cate - expected_cate)))
        assert max_err < EXACT, (
            f"Template '{template_name}': cate_per_visitor != p1*m1 - p0*m0; "
            f"max |diff| = {max_err:.2e}, expected < {EXACT:.2e}"
        )


# ---------------------------------------------------------------------------
# Task 8.1 — Mirror backward compat: channel_mode="mirror" == no channel_mode
# ---------------------------------------------------------------------------


class TestChannelModeMirrorBackwardCompat:
    """channel_mode='mirror' produces identical results to omitting channel_mode.

    Spec: mirror is the default/None behavior (existing behavior preserved).
    """

    def test_mirror_cate_equals_no_channel_mode(self) -> None:
        """hurdle with channel_mode='mirror' must produce same cate_per_visitor as without."""
        config_default, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
        )
        config_mirror, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
            channel_mode="mirror",
        )
        bundle_default = generate_v2_core(config_default)
        bundle_mirror = generate_v2_core(config_mirror)

        max_diff = float(np.max(np.abs(
            bundle_default.truth.cate_per_visitor.values
            - bundle_mirror.truth.cate_per_visitor.values
        )))
        assert max_diff < EXACT, (
            f"channel_mode='mirror' must be identical to no channel_mode; "
            f"max |diff| = {max_diff:.2e}"
        )

    def test_mirror_conv_cate_equals_no_channel_mode(self) -> None:
        """channel_mode='mirror' conv_cate_per_visitor must equal no-channel-mode conv_cate."""
        config_default, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
        )
        config_mirror, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
            channel_mode="mirror",
        )
        bundle_default = generate_v2_core(config_default)
        bundle_mirror = generate_v2_core(config_mirror)

        max_diff = float(np.max(np.abs(
            bundle_default.truth.conv_cate_per_visitor.values
            - bundle_mirror.truth.conv_cate_per_visitor.values
        )))
        assert max_diff < EXACT, (
            f"channel_mode='mirror' conv_cate must equal no-channel-mode; "
            f"max |diff| = {max_diff:.2e}"
        )


# ---------------------------------------------------------------------------
# Task 8.2 — Opposing: conv and severity CATEs have opposite signs
# ---------------------------------------------------------------------------


class TestChannelModeOpposing:
    """channel_mode='opposing': severity delta is negated, RPV CATE has smaller magnitude.

    Spec: negate the severity delta; RPV CATE magnitude < either component alone.
    """

    def test_opposing_conv_and_severity_cates_have_opposite_signs(self) -> None:
        """Mean conv CATE and mean AOV CATE must have opposite signs."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="opposing",
        )
        bundle = generate_v2_core(config)
        truth = bundle.truth

        mean_conv = float(np.mean(truth.conv_cate_per_visitor.values))
        mean_aov = float(np.mean(truth.aov_cate_per_visitor.values))

        assert mean_conv * mean_aov < 0, (
            f"channel_mode='opposing': mean conv CATE ({mean_conv:.6f}) and "
            f"mean AOV CATE ({mean_aov:.6f}) must have opposite signs"
        )

    def test_opposing_rpv_cate_magnitude_less_than_conv_alone(self) -> None:
        """Mean |RPV CATE| must be less than mean |conv CATE| with opposing channel."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="opposing",
        )
        bundle = generate_v2_core(config)
        truth = bundle.truth

        mean_abs_rpv = float(np.mean(np.abs(truth.cate_per_visitor.values)))
        mean_abs_conv = float(np.mean(np.abs(truth.conv_cate_per_visitor.values)))

        assert mean_abs_rpv < mean_abs_conv, (
            f"channel_mode='opposing': mean |RPV CATE| ({mean_abs_rpv:.6f}) "
            f"must be < mean |conv CATE| ({mean_abs_conv:.6f})"
        )

    def test_opposing_rpv_cate_smaller_than_mirror(self) -> None:
        """Mean |RPV CATE| with opposing must be smaller than with mirror (cancellation)."""
        config_mirror, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="mirror",
        )
        config_opposing, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="opposing",
        )
        bundle_mirror = generate_v2_core(config_mirror)
        bundle_opposing = generate_v2_core(config_opposing)

        mean_abs_mirror = float(np.mean(np.abs(bundle_mirror.truth.cate_per_visitor.values)))
        mean_abs_opposing = float(np.mean(np.abs(bundle_opposing.truth.cate_per_visitor.values)))

        assert mean_abs_opposing < mean_abs_mirror, (
            f"channel_mode='opposing': mean |RPV CATE| ({mean_abs_opposing:.6f}) "
            f"must be < mirror mean |RPV CATE| ({mean_abs_mirror:.6f}) due to cancellation"
        )


# ---------------------------------------------------------------------------
# Task 8.3 — Conversion-only: m0 == m1 (identical severity surfaces)
# ---------------------------------------------------------------------------


class TestChannelModeConversionOnly:
    """channel_mode='conversion_only': m0 == m1 everywhere, conversion CATEs non-zero.

    Spec: m0 = m1 (identical severity surfaces), conversion varies.
    """

    def test_conversion_only_m0_equals_m1(self) -> None:
        """m0 surface must equal m1 surface everywhere for conversion_only mode."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="conversion_only",
        )
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)

        m0_vals = config.metric_mode.m0_surface.fn(X)
        m1_vals = config.metric_mode.m1_surface.fn(X)
        max_diff = float(np.max(np.abs(m0_vals - m1_vals)))
        assert max_diff < EXACT, (
            f"channel_mode='conversion_only': m0 must equal m1 everywhere; "
            f"max |m0 - m1| = {max_diff:.2e}"
        )

    def test_conversion_only_conv_cates_nonzero(self) -> None:
        """Conversion CATEs must be non-zero (effect_scale=1.0 produces real effect)."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="conversion_only",
        )
        bundle = generate_v2_core(config)
        mean_abs_conv = float(np.mean(np.abs(bundle.truth.conv_cate_per_visitor.values)))
        assert mean_abs_conv > NUMERICAL, (
            f"channel_mode='conversion_only': mean |conv CATE| = {mean_abs_conv:.2e}, "
            f"expected > {NUMERICAL:.2e}"
        )

    def test_conversion_only_aov_cate_is_zero(self) -> None:
        """AOV CATE must be zero when m0 == m1 (conversion_only mode)."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="conversion_only",
        )
        bundle = generate_v2_core(config)
        max_abs_aov = float(np.max(np.abs(bundle.truth.aov_cate_per_visitor.values)))
        assert max_abs_aov < EXACT, (
            f"channel_mode='conversion_only': max |AOV CATE| = {max_abs_aov:.2e}, "
            f"expected < {EXACT:.2e} (m0==m1 means zero AOV component)"
        )


# ---------------------------------------------------------------------------
# Task 8.4 — Severity-only: p0 == p1 (identical conversion surfaces)
# ---------------------------------------------------------------------------


class TestChannelModeSeverityOnly:
    """channel_mode='severity_only': p0 == p1 everywhere, severity CATEs non-zero.

    Spec: p0 = p1 (identical conversion surfaces), severity varies normally.
    """

    def test_severity_only_p0_equals_p1(self) -> None:
        """p0 surface must equal p1 surface everywhere for severity_only mode."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="severity_only",
        )
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)

        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        max_diff = float(np.max(np.abs(p0_vals - p1_vals)))
        assert max_diff < EXACT, (
            f"channel_mode='severity_only': p0 must equal p1 everywhere; "
            f"max |p0 - p1| = {max_diff:.2e}"
        )

    def test_severity_only_aov_cates_nonzero(self) -> None:
        """AOV CATEs must be non-zero (severity varies)."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="severity_only",
        )
        bundle = generate_v2_core(config)
        mean_abs_aov = float(np.mean(np.abs(bundle.truth.aov_cate_per_visitor.values)))
        assert mean_abs_aov > NUMERICAL, (
            f"channel_mode='severity_only': mean |AOV CATE| = {mean_abs_aov:.2e}, "
            f"expected > {NUMERICAL:.2e}"
        )

    def test_severity_only_conv_cate_is_zero(self) -> None:
        """Conversion CATE must be zero when p0 == p1 (severity_only mode)."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="severity_only",
        )
        bundle = generate_v2_core(config)
        max_abs_conv = float(np.max(np.abs(bundle.truth.conv_cate_per_visitor.values)))
        assert max_abs_conv < EXACT, (
            f"channel_mode='severity_only': max |conv CATE| = {max_abs_conv:.2e}, "
            f"expected < {EXACT:.2e} (p0==p1 means zero conversion component)"
        )


# ---------------------------------------------------------------------------
# Task 8.5 — Orthogonal: conv uses session_recency, severity uses browse_depth (independent)
# ---------------------------------------------------------------------------


class TestChannelModeOrthogonal:
    """channel_mode='orthogonal': conversion uses session_recency, severity uses browse_depth.

    Spec: |Pearson corr| between conv and severity CATEs < RECOVERY (0.1).
    """

    def test_orthogonal_conv_and_severity_cates_are_uncorrelated(self) -> None:
        """|Pearson corr| between conv CATE and severity CATE must be < RECOVERY."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            channel_mode="orthogonal",
        )
        bundle = generate_v2_core(config)
        truth = bundle.truth

        conv_cate = truth.conv_cate_per_visitor.values
        aov_cate = truth.aov_cate_per_visitor.values

        # Pearson correlation
        corr = float(np.corrcoef(conv_cate, aov_cate)[0, 1])
        assert abs(corr) < RECOVERY, (
            f"channel_mode='orthogonal': |Pearson corr(conv_cate, aov_cate)| = {abs(corr):.4f}, "
            f"expected < {RECOVERY} (session_recency and browse_depth are independent features)"
        )

    def test_orthogonal_both_channels_nonzero(self) -> None:
        """Both conv and AOV CATEs must be non-zero for orthogonal mode."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            channel_mode="orthogonal",
        )
        bundle = generate_v2_core(config)
        truth = bundle.truth

        mean_abs_conv = float(np.mean(np.abs(truth.conv_cate_per_visitor.values)))
        mean_abs_aov = float(np.mean(np.abs(truth.aov_cate_per_visitor.values)))

        assert mean_abs_conv > NUMERICAL, (
            f"channel_mode='orthogonal': mean |conv CATE| = {mean_abs_conv:.2e}, "
            f"expected > {NUMERICAL:.2e}"
        )
        assert mean_abs_aov > NUMERICAL, (
            f"channel_mode='orthogonal': mean |AOV CATE| = {mean_abs_aov:.2e}, "
            f"expected > {NUMERICAL:.2e}"
        )


# ---------------------------------------------------------------------------
# Tasks 10.1, 10.2, 10.3 — Prognostic vs prescriptive feature separation
# ---------------------------------------------------------------------------


class TestPrognosticVsPrescriptiveFeatures:
    """Prognostic and prescriptive feature separation in _build_scenario().

    Spec requirement: "Prognostic vs prescriptive feature separation"
    - prognostic_features: features that drive p0 (baseline) only
    - prescriptive_features: features that drive CATE (treatment delta) only
    - Default (neither specified): all features shared (backward compatible)

    Uses _build_scenario() directly to construct scenarios with custom surfaces
    where session_recency drives the baseline (p0) and browse_depth drives the
    treatment delta (p1-p0). This makes the separation testable: specifying
    prognostic_features=["session_recency"] and prescriptive_features=["browse_depth"]
    correctly partitions the signal.

    The surfaces used:
        p0 = sigmoid(0.5 * session_recency)   — varies with session_recency
        p1 = sigmoid(0.5 * session_recency + effect_scale * 2.0 * browse_depth)  — varies with both
        With feature separation, delta surface is projected to browse_depth only, so
        CATE = sigmoid(intercept_from_p0 + es * 2.0 * browse_depth) - p0(session_recency), where
        the p1 function only receives browse_depth.
    """

    # Shared surface construction for all tests in this class.
    # Both p0 and p1 surfaces use BOTH session_recency and browse_depth by default.
    # Feature separation wrapping restricts which columns each surface receives.
    _SLOPE_SR = 0.5   # slope on session_recency in both p0 and delta
    _SLOPE_BD = 2.0   # slope on browse_depth in delta

    @staticmethod
    def _make_surfaces() -> tuple:
        """Build (p0_surface, p1_surface_fn) where BOTH p0 and p1 use session_recency and browse_depth.

        Without feature separation:
            p0 = sigmoid(slope_sr * session_recency + slope_sr * browse_depth)  — varies with both
            p1 = sigmoid(slope_sr * session_recency + slope_sr * browse_depth + es * slope_bd * browse_depth)

        With prognostic_features=['session_recency'] applied to p0:
            p0 receives only X[['session_recency']] → sigmoid(slope_sr * session_recency)

        With prescriptive_features=['browse_depth'] applied to p1:
            p1 receives only X[['browse_depth']] → sigmoid(slope_sr * browse_depth + es * slope_bd * browse_depth)

        This design ensures:
        - Without separation: p0 varies with browse_depth (test 10.2 without separation would FAIL)
        - Without separation: p1 varies with session_recency (test 10.1 without separation would FAIL)
        - With separation: p0 projection to session_recency → only session_recency drives p0
        - With separation: p1 projection to browse_depth → only browse_depth drives p1
        """
        slope_sr = TestPrognosticVsPrescriptiveFeatures._SLOPE_SR
        slope_bd = TestPrognosticVsPrescriptiveFeatures._SLOPE_BD

        # p0: uses both session_recency and browse_depth — WITHOUT separation p0 varies with browse_depth
        p0_surface = sigmoid_surface(
            SurfaceConfig(fn=lambda X, _sl=slope_sr: (
                _sl * X["session_recency"].values.astype(float) + _sl * X["browse_depth"].values.astype(float)
            ))
        )

        # p1: uses both session_recency and browse_depth — WITHOUT separation p1 varies with session_recency
        def p1_surface_fn(es: float) -> SurfaceConfig:
            return sigmoid_surface(
                SurfaceConfig(
                    fn=lambda X, _sl1=slope_sr, _sl2=slope_bd, _es=es: (
                        _sl1 * X["session_recency"].values.astype(float)
                        + _sl1 * X["browse_depth"].values.astype(float)
                        + _es * _sl2 * X["browse_depth"].values.astype(float)
                    )
                )
            )

        return p0_surface, p1_surface_fn

    @staticmethod
    def _build_separated_scenario(
        prognostic_features: list[str] | None = None,
        prescriptive_features: list[str] | None = None,
        n_visitors: int = 2000,
        seed: int = 42,
    ) -> V2GeneratorConfig:
        """Build a config with feature separation applied."""
        p0_surface, p1_surface_fn = TestPrognosticVsPrescriptiveFeatures._make_surfaces()
        config, _ = _build_scenario(
            template_name="monotone_gradient",
            p0_surface=p0_surface,
            p1_surface_fn=p1_surface_fn,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=n_visitors,
            seed=seed,
            prognostic_features=prognostic_features,
            prescriptive_features=prescriptive_features,
        )
        return config

    # ----- Task 10.1: p1 surface does not use session_recency when it is prognostic-only -----

    def test_prognostic_sr_p1_surface_does_not_use_session_recency(self) -> None:
        """The p1 surface must not vary with session_recency when prescriptive_features=['browse_depth'].

        With prescriptive_features=['browse_depth'], the p1 surface is projected to browse_depth
        columns only. Holding browse_depth fixed and varying session_recency must produce constant p1.

        Without the implementation, p1 receives full X and varies with session_recency
        (std > NUMERICAL). With implementation, p1 receives only browse_depth (std ≈ 0).
        """
        config = self._build_separated_scenario(
            prognostic_features=["session_recency"],
            prescriptive_features=["browse_depth"],
            n_visitors=2000,
            seed=42,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)

        # Hold browse_depth constant at median, vary session_recency freely
        bd_median = float(np.median(X["browse_depth"].values.astype(float)))
        X_test = X.copy()
        X_test = X_test.assign(browse_depth=bd_median)

        p1_vals = config.metric_mode.p1_surface.fn(X_test)
        # If p1 doesn't use session_recency, all values are identical (browse_depth is constant)
        p1_std = float(np.std(p1_vals))
        assert p1_std < NUMERICAL, (
            f"With prescriptive_features=['browse_depth']: p1 surface must not vary with session_recency. "
            f"std(p1) when browse_depth is held constant = {p1_std:.2e} (expected < {NUMERICAL})"
        )

    def test_prognostic_sr_baseline_varies_with_session_recency(self) -> None:
        """p0 must vary with session_recency when it is prognostic.

        With prognostic_features=['session_recency']:
        - p0 surface receives X projected to session_recency, so p0 varies with session_recency.
        - Top session_recency quartile must have different mean p0 than bottom quartile.
        """
        config = self._build_separated_scenario(
            prognostic_features=["session_recency"],
            prescriptive_features=["browse_depth"],
            n_visitors=2000,
            seed=42,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        sr = X["session_recency"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)

        q25 = float(np.percentile(sr, 25))
        q75 = float(np.percentile(sr, 75))
        bottom_mask = sr <= q25
        top_mask = sr >= q75

        mean_p0_bottom = float(np.mean(p0_vals[bottom_mask]))
        mean_p0_top = float(np.mean(p0_vals[top_mask]))

        # p0 MUST vary with session_recency (it is prognostic, p0_surface uses session_recency)
        diff = abs(mean_p0_top - mean_p0_bottom)
        assert diff > NUMERICAL, (
            f"With prognostic_features=['session_recency']: p0 must vary with session_recency. "
            f"Top quartile mean p0 = {mean_p0_top:.6f}, "
            f"bottom quartile mean p0 = {mean_p0_bottom:.6f}, "
            f"diff = {diff:.6f} (expected > {NUMERICAL})"
        )

    # ----- Task 10.2: Purely prescriptive feature (browse_depth) does not affect baseline -----

    def test_prescriptive_bd_baseline_does_not_vary_with_browse_depth(self) -> None:
        """p0 must not vary with browse_depth when it is prescriptive-only.

        With prognostic_features=['session_recency'], prescriptive_features=['browse_depth']:
        - p0 surface is wrapped to receive only session_recency columns, so p0 is independent of browse_depth.
        - Top browse_depth quartile and bottom browse_depth quartile must have same mean p0
          (difference < RECOVERY tolerance).
        """
        config = self._build_separated_scenario(
            prognostic_features=["session_recency"],
            prescriptive_features=["browse_depth"],
            n_visitors=2000,
            seed=42,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        bd = X["browse_depth"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)

        q25 = float(np.percentile(bd, 25))
        q75 = float(np.percentile(bd, 75))
        bottom_mask = bd <= q25
        top_mask = bd >= q75

        mean_p0_bottom = float(np.mean(p0_vals[bottom_mask]))
        mean_p0_top = float(np.mean(p0_vals[top_mask]))

        # p0 must NOT vary with browse_depth (only session_recency columns passed to p0)
        diff = abs(mean_p0_top - mean_p0_bottom)
        assert diff < RECOVERY, (
            f"With prescriptive_features=['browse_depth']: p0 must not vary with browse_depth. "
            f"Top quartile mean p0 = {mean_p0_top:.6f}, "
            f"bottom quartile mean p0 = {mean_p0_bottom:.6f}, "
            f"diff = {diff:.6f} (expected < {RECOVERY})"
        )

    def test_prescriptive_bd_cate_varies_with_browse_depth(self) -> None:
        """CATE must vary with browse_depth when it is prescriptive.

        With prescriptive_features=['browse_depth']:
        - The p1 surface is projected to browse_depth columns, so CATE is driven by browse_depth.
        - Top browse_depth quartile must have different mean CATE than bottom quartile.
        """
        config = self._build_separated_scenario(
            prognostic_features=["session_recency"],
            prescriptive_features=["browse_depth"],
            n_visitors=2000,
            seed=42,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        bd = X["browse_depth"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        q25 = float(np.percentile(bd, 25))
        q75 = float(np.percentile(bd, 75))
        bottom_mask = bd <= q25
        top_mask = bd >= q75

        mean_cate_bottom = float(np.mean(cate_values[bottom_mask]))
        mean_cate_top = float(np.mean(cate_values[top_mask]))

        # CATE MUST vary with browse_depth (browse_depth is prescriptive)
        diff = abs(mean_cate_top - mean_cate_bottom)
        assert diff > NUMERICAL, (
            f"With prescriptive_features=['browse_depth']: CATE must vary with browse_depth. "
            f"Top quartile mean CATE = {mean_cate_top:.6f}, "
            f"bottom quartile mean CATE = {mean_cate_bottom:.6f}, "
            f"diff = {diff:.6f} (expected > {NUMERICAL})"
        )

    # ----- Task 10.3: Default (no separation) — all features affect both -----

    def test_default_shared_features_p1_varies_with_session_recency(self) -> None:
        """Without feature separation, p1 varies with session_recency (backward compat — full X passed).

        When neither prognostic_features nor prescriptive_features is given,
        _build_scenario passes the full X to all surfaces. The p1_surface_fn
        (which reads both session_recency and browse_depth) therefore varies with session_recency.
        Holding browse_depth constant and varying session_recency must produce non-constant p1.
        """
        # No feature separation — full X available to all surfaces
        config = self._build_separated_scenario(
            prognostic_features=None,
            prescriptive_features=None,
            n_visitors=2000,
            seed=42,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)

        # Hold browse_depth constant at median, vary session_recency freely
        bd_median = float(np.median(X["browse_depth"].values.astype(float)))
        X_test = X.copy()
        X_test = X_test.assign(browse_depth=bd_median)

        p1_vals = config.metric_mode.p1_surface.fn(X_test)
        # Without separation, p1 uses session_recency AND browse_depth, so p1 varies with session_recency
        # even when browse_depth is held constant
        p1_std = float(np.std(p1_vals))
        assert p1_std > NUMERICAL, (
            f"Default (no separation): p1 must vary with session_recency when browse_depth is held constant. "
            f"std(p1) = {p1_std:.2e} (expected > {NUMERICAL})"
        )


# ---------------------------------------------------------------------------
# Task 15.1 — ProductCategory and CartRevenueConfig dataclasses
# ---------------------------------------------------------------------------


class TestCartRevenueConfigDataclasses:
    """ProductCategory and CartRevenueConfig are frozen dataclasses importable from
    generate_scenarios.

    Spec requirement: "Cart-based revenue model for hurdle scenarios" — data contract.
    """

    def test_product_category_is_importable(self) -> None:
        """ProductCategory must be importable from generate_scenarios."""
        from pytyche.v2.generate_scenarios import ProductCategory
        assert ProductCategory is not None

    def test_cart_revenue_config_is_importable(self) -> None:
        """CartRevenueConfig must be importable from generate_scenarios."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig
        assert CartRevenueConfig is not None

    def test_product_category_has_required_fields(self) -> None:
        """ProductCategory must have name, base_price, price_std, base_purchase_prob fields."""
        from pytyche.v2.generate_scenarios import ProductCategory
        cat = ProductCategory(
            name="budget",
            base_price=15.0,
            price_std=2.0,
            base_purchase_prob=0.6,
        )
        assert cat.name == "budget"
        assert cat.base_price == 15.0
        assert cat.price_std == 2.0
        assert cat.base_purchase_prob == 0.6

    def test_product_category_is_frozen(self) -> None:
        """ProductCategory must be a frozen dataclass (immutable)."""
        from pytyche.v2.generate_scenarios import ProductCategory
        cat = ProductCategory(name="budget", base_price=15.0, price_std=2.0, base_purchase_prob=0.6)
        with pytest.raises((AttributeError, TypeError)):
            cat.name = "changed"  # type: ignore[misc]

    def test_cart_revenue_config_has_categories_field(self) -> None:
        """CartRevenueConfig must have a categories field holding a list of ProductCategory."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        categories = [
            ProductCategory(name="budget", base_price=15.0, price_std=2.0, base_purchase_prob=0.6),
            ProductCategory(name="mid", base_price=45.0, price_std=5.0, base_purchase_prob=0.3),
            ProductCategory(name="premium", base_price=120.0, price_std=15.0, base_purchase_prob=0.1),
        ]
        config = CartRevenueConfig(categories=categories)
        assert len(config.categories) == 3
        assert config.categories[0].name == "budget"

    def test_cart_revenue_config_is_frozen(self) -> None:
        """CartRevenueConfig must be a frozen dataclass (immutable)."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        config = CartRevenueConfig(
            categories=[ProductCategory(name="budget", base_price=15.0, price_std=2.0, base_purchase_prob=0.6)]
        )
        with pytest.raises((AttributeError, TypeError)):
            config.categories = []  # type: ignore[misc]

    def test_build_scenario_accepts_cart_revenue_config_as_revenue_model(self) -> None:
        """_build_scenario must accept CartRevenueConfig as revenue_model without raising."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        from scipy.special import logit as _logit

        categories = [
            ProductCategory(name="budget", base_price=15.0, price_std=2.0, base_purchase_prob=0.6),
            ProductCategory(name="mid", base_price=45.0, price_std=5.0, base_purchase_prob=0.3),
        ]
        cart_config = CartRevenueConfig(categories=categories)

        intercept = float(_logit(0.05))
        p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X: np.full(len(X), intercept)))

        def p1_surface_fn(es: float) -> SurfaceConfig:
            return sigmoid_surface(SurfaceConfig(fn=lambda X, _es=es: np.full(len(X), intercept + _es)))

        config, metadata = _build_scenario(
            template_name="constant",
            p0_surface=p0_surface,
            p1_surface_fn=p1_surface_fn,
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            revenue_model=cart_config,
            seed=42,
        )
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(metadata, dict)

    def test_revenue_model_appears_in_metadata_as_string_tag(self) -> None:
        """When CartRevenueConfig is passed as revenue_model, metadata must record it."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        from scipy.special import logit as _logit

        categories = [
            ProductCategory(name="budget", base_price=15.0, price_std=2.0, base_purchase_prob=0.6),
        ]
        cart_config = CartRevenueConfig(categories=categories)

        intercept = float(_logit(0.05))
        p0_surface = sigmoid_surface(SurfaceConfig(fn=lambda X: np.full(len(X), intercept)))

        def p1_surface_fn(es: float) -> SurfaceConfig:
            return sigmoid_surface(SurfaceConfig(fn=lambda X, _es=es: np.full(len(X), intercept + _es)))

        _, metadata = _build_scenario(
            template_name="constant",
            p0_surface=p0_surface,
            p1_surface_fn=p1_surface_fn,
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            revenue_model=cart_config,
            seed=42,
        )
        assert "revenue_model" in metadata, (
            f"metadata must contain 'revenue_model' key when CartRevenueConfig is passed; "
            f"got keys: {list(metadata.keys())}"
        )


# ---------------------------------------------------------------------------
# Task 14.3 — Lognormal default unchanged (backward compatibility)
# ---------------------------------------------------------------------------


class TestLognormalDefaultUnchanged:
    """Hurdle scenario built without revenue_model produces revenue from lognormal.

    Spec: "When a hurdle scenario is built without specifying revenue_model,
    revenue is sampled from lognormal (existing behavior unchanged)."

    This is a backward-compatibility test. The test verifies that the default
    behavior (lognormal) is preserved when revenue_model is not specified.
    We verify this by checking that the bundle is valid and truth.aov_cate_per_visitor
    is non-None (lognormal path computes AOV CATE from the severity surfaces).
    """

    def test_hurdle_without_revenue_model_produces_valid_bundle(self) -> None:
        """Hurdle scenario without revenue_model produces a valid CalibrationBundle."""
        from pytyche.v2.contracts import CalibrationBundle

        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            seed=42,
        )
        bundle = generate_v2_core(config)
        assert isinstance(bundle, CalibrationBundle)

    def test_hurdle_without_revenue_model_has_aov_cate_per_visitor(self) -> None:
        """Hurdle scenario without revenue_model must have non-None aov_cate_per_visitor.

        The lognormal path populates aov_cate_per_visitor from the severity surfaces
        in compute_potential_outcomes. This is the existing behavior.
        """
        from pytyche.v2.contracts import AlignedVisitorArray

        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.aov_cate_per_visitor is not None, (
            "Lognormal hurdle scenario must produce non-None aov_cate_per_visitor"
        )
        assert isinstance(bundle.truth.aov_cate_per_visitor, AlignedVisitorArray)

    def test_hurdle_without_revenue_model_revenue_is_positive_for_converters(self) -> None:
        """Revenue must be positive for converted visitors (lognormal always positive)."""
        import pandas as pd

        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        bundle = generate_v2_core(config)

        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        converters = all_visitors[all_visitors["converted"]]
        if len(converters) > 0:
            assert (converters["revenue"].values > 0).all(), (
                "Lognormal path: all converters must have positive revenue"
            )


# ---------------------------------------------------------------------------
# Task 14.2 — Cart revenue preserves CalibrationBundle validity
# ---------------------------------------------------------------------------


class TestCartRevenuePreservesCalibrationBundle:
    """Hurdle scenario using CartRevenueConfig produces a valid CalibrationBundle
    with truth.aov_cate_per_visitor non-None.

    Spec: "Cart revenue preserves CalibrationBundle validity"
    - The bundle is valid (not raises)
    - truth.aov_cate_per_visitor is non-None

    NOTE: Cart sampling logic (task 15.2) is not yet implemented. The
    CartRevenueConfig is passed through the scenario builder and stored.
    The bundle is valid because aov_cate_per_visitor is derived from the
    severity surfaces (in compute_potential_outcomes), not from the revenue
    sampling distribution.
    """

    @staticmethod
    def _make_default_cart_config():
        """Create a 3-category CartRevenueConfig matching the spec defaults."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        return CartRevenueConfig(categories=[
            ProductCategory(name="budget", base_price=15.0, price_std=2.0, base_purchase_prob=0.6),
            ProductCategory(name="mid", base_price=45.0, price_std=5.0, base_purchase_prob=0.3),
            ProductCategory(name="premium", base_price=120.0, price_std=15.0, base_purchase_prob=0.1),
        ])

    def test_cart_revenue_config_produces_valid_calibration_bundle(self) -> None:
        """Hurdle scenario with CartRevenueConfig must produce a valid CalibrationBundle."""
        from pytyche.v2.contracts import CalibrationBundle
        from pytyche.v2.generate_scenarios import CartRevenueConfig

        cart_config = self._make_default_cart_config()
        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
            revenue_model=cart_config,
        )
        bundle = generate_v2_core(config)
        assert isinstance(bundle, CalibrationBundle), (
            "CartRevenueConfig hurdle scenario must produce a valid CalibrationBundle"
        )

    def test_cart_revenue_config_bundle_has_aov_cate_per_visitor(self) -> None:
        """Hurdle scenario with CartRevenueConfig must have non-None aov_cate_per_visitor."""
        from pytyche.v2.contracts import AlignedVisitorArray
        from pytyche.v2.generate_scenarios import CartRevenueConfig

        cart_config = self._make_default_cart_config()
        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
            revenue_model=cart_config,
        )
        bundle = generate_v2_core(config)
        assert bundle.truth.aov_cate_per_visitor is not None, (
            "CartRevenueConfig hurdle scenario must have non-None truth.aov_cate_per_visitor"
        )
        assert isinstance(bundle.truth.aov_cate_per_visitor, AlignedVisitorArray)

    def test_cart_revenue_config_bundle_metric_is_revenue_per_visitor(self) -> None:
        """Bundle produced with CartRevenueConfig must have metric='revenue_per_visitor'."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig

        cart_config = self._make_default_cart_config()
        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=500,
            seed=42,
            revenue_model=cart_config,
        )
        bundle = generate_v2_core(config)
        assert bundle.observed.metric == "revenue_per_visitor", (
            f"CartRevenueConfig bundle must have metric='revenue_per_visitor', "
            f"got {bundle.observed.metric!r}"
        )


# ---------------------------------------------------------------------------
# Task 14.1 — Cart revenue produces multi-modal distribution
# ---------------------------------------------------------------------------


class TestCartRevenueMultiModalDistribution:
    """Hurdle scenario using CartRevenueConfig with 3 categories at prices $15, $45, $120
    produces revenue distribution with multiple modes from the cart sampler.

    Spec: "Cart-based revenue model for hurdle scenarios" — multi-modal distribution.
    - Revenue for converters is the sum of category prices for categories that fired
    - With no price_std, revenues are DISCRETE (exact combinations of category prices)
    - Distribution is NOT from lognormal (lognormal is continuous)
    - With price_std > 0, spread appears around each mode
    """

    @staticmethod
    def _make_deterministic_cart_config():
        """Cart config with zero price_std: revenues must be exact discrete sums.

        With zero price_std, all budget purchases = exactly $15,
        all mid purchases = exactly $45, all premium = exactly $120.
        Combinations are: $15, $45, $120, $60, $135, $165, $180.
        """
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        return CartRevenueConfig(categories=[
            ProductCategory(name="budget", base_price=15.0, price_std=0.0, base_purchase_prob=0.6),
            ProductCategory(name="mid", base_price=45.0, price_std=0.0, base_purchase_prob=0.3),
            ProductCategory(name="premium", base_price=120.0, price_std=0.0, base_purchase_prob=0.1),
        ])

    @staticmethod
    def _make_noisy_cart_config():
        """Cart config with price_std > 0 for spread-within-modes test."""
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        return CartRevenueConfig(categories=[
            ProductCategory(name="budget", base_price=15.0, price_std=2.0, base_purchase_prob=0.7),
            ProductCategory(name="mid", base_price=45.0, price_std=5.0, base_purchase_prob=0.5),
            ProductCategory(name="premium", base_price=120.0, price_std=15.0, base_purchase_prob=0.2),
        ])

    @staticmethod
    def _get_converter_revenues(bundle) -> "np.ndarray":
        import numpy as np
        import pandas as pd
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        converters = all_visitors[all_visitors["converted"]]
        return converters["revenue"].values

    def test_cart_revenue_with_zero_price_std_produces_discrete_values(self) -> None:
        """Cart sampling with zero price_std produces discrete revenue values.

        All revenue must be exactly one of the valid cart total combinations:
        $15, $45, $120, $60 ($15+$45), $135 ($15+$120), $165 ($45+$120), $180 (all).
        Lognormal sampling would produce a continuous distribution — no exact integers.
        """
        import numpy as np

        cart_config = self._make_deterministic_cart_config()
        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=0.0,
            n_visitors=5000,
            seed=42,
            revenue_model=cart_config,
        )
        bundle = generate_v2_core(config)
        revenues = self._get_converter_revenues(bundle)

        assert len(revenues) > 50, (
            f"Need enough converters to test discreteness; got {len(revenues)}"
        )

        # Valid combinations from {$15, $45, $120}
        valid_cart_totals = {15.0, 45.0, 120.0, 60.0, 135.0, 165.0, 180.0}

        # All revenues must be one of these discrete values (or fallback $15 from empty cart)
        for rev in revenues:
            assert rev in valid_cart_totals, (
                f"Cart revenue with zero price_std must be a discrete sum of category prices; "
                f"got {rev:.6f} which is not in {valid_cart_totals}. "
                f"This indicates lognormal sampling is being used instead of cart sampling."
            )

    def test_cart_revenue_distribution_has_multiple_distinct_values(self) -> None:
        """Cart sampling with 3 categories produces at least 2 distinct revenue levels.

        The discrete combination structure means converters can land at different
        price totals. Lognormal produces continuous values but not at the specific
        discrete cart-total amounts.
        """
        import numpy as np

        cart_config = self._make_deterministic_cart_config()
        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=0.0,
            n_visitors=5000,
            seed=42,
            revenue_model=cart_config,
        )
        bundle = generate_v2_core(config)
        revenues = self._get_converter_revenues(bundle)

        unique_values = np.unique(revenues)
        assert len(unique_values) >= 2, (
            f"Cart sampling must produce at least 2 distinct revenue levels; "
            f"got only {len(unique_values)}: {unique_values}"
        )

    def test_cart_revenue_price_std_produces_spread_within_mode(self) -> None:
        """price_std > 0 produces spread: revenues near $15 should have std > 0.

        With price_std=0, all budget-only purchases = exactly $15.
        With price_std=2.0, budget-only purchases spread around $15.
        This test confirms price_std is applied.
        """
        import numpy as np

        noisy_config = self._make_noisy_cart_config()
        config_noisy, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=0.0,
            n_visitors=5000,
            seed=42,
            revenue_model=noisy_config,
        )
        bundle_noisy = generate_v2_core(config_noisy)
        revenues_noisy = self._get_converter_revenues(bundle_noisy)

        # With noisy config, revenues near $15 should have std around price_std=2.0
        low_revenues = revenues_noisy[revenues_noisy < 25.0]
        assert len(low_revenues) > 10, (
            f"Need enough low-revenue converters to measure spread; got {len(low_revenues)}"
        )
        assert low_revenues.std() > 0.5, (
            f"Cart revenue near $15 should have spread (price_std=2.0); "
            f"got std={low_revenues.std():.4f}. Indicates price_std is not being applied."
        )

    def test_cart_revenue_highest_revenue_reflects_full_cart(self) -> None:
        """Maximum revenue reflects the full-cart combination ($15+$45+$120=$180).

        With large n_visitors, someone should buy all 3 categories.
        Max revenue must be above $120 (proving premium category fires and sums with others).
        Lognormal with m0=50 would put max revenue at a completely different scale.
        """
        import numpy as np

        cart_config = self._make_deterministic_cart_config()
        config, _ = invoke_template(
            "constant",
            metric_id="revenue_per_visitor",
            effect_scale=0.0,
            n_visitors=5000,
            seed=42,
            revenue_model=cart_config,
        )
        bundle = generate_v2_core(config)
        revenues = self._get_converter_revenues(bundle)

        max_revenue = revenues.max()
        assert max_revenue >= 120.0, (
            f"With purchase_prob_premium=0.1 and n=5000, max revenue should reach "
            f"at least $120 (premium category); got max={max_revenue:.2f}. "
            f"Cart sampler may not be implemented."
        )


# ---------------------------------------------------------------------------
# Task 14.4 — Cart + channel_mode combinations
# ---------------------------------------------------------------------------


class TestCartChannelModeCombinations:
    """CartRevenueConfig works correctly with channel_mode combinations.

    Spec: "channel_mode='conversion_only' → cart composition constant between arms;
           channel_mode='severity_only' → conversion identical, cart composition varies"
    """

    @staticmethod
    def _make_cart_config():
        """Create a 3-category CartRevenueConfig for channel mode tests.

        Using zero price_std for deterministic cart behavior in channel mode tests.
        """
        from pytyche.v2.generate_scenarios import CartRevenueConfig, ProductCategory
        return CartRevenueConfig(categories=[
            ProductCategory(name="budget", base_price=15.0, price_std=0.0, base_purchase_prob=0.6),
            ProductCategory(name="mid", base_price=45.0, price_std=0.0, base_purchase_prob=0.3),
            ProductCategory(name="premium", base_price=120.0, price_std=0.0, base_purchase_prob=0.1),
        ])

    def test_conversion_only_produces_discrete_cart_revenues(self) -> None:
        """channel_mode='conversion_only' with CartRevenueConfig must use cart sampling.

        With zero price_std, revenues must be discrete cart totals (not continuous lognormal).
        This verifies cart sampling is triggered even with conversion_only channel mode.
        Uses monotone_gradient template which correctly forwards channel_mode.
        """
        import numpy as np

        cart_config = self._make_cart_config()
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=3000,
            seed=42,
            revenue_model=cart_config,
            channel_mode="conversion_only",
        )
        bundle = generate_v2_core(config)

        import pandas as pd
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        converters = all_visitors[all_visitors["converted"]]
        revenues = converters["revenue"].values

        assert len(revenues) > 20, f"Need converters; got {len(revenues)}"

        valid_cart_totals = {15.0, 45.0, 120.0, 60.0, 135.0, 165.0, 180.0}
        for rev in revenues:
            assert rev in valid_cart_totals, (
                f"conversion_only with CartRevenueConfig: revenue {rev:.4f} is not a "
                f"discrete cart total. Expected values in {valid_cart_totals}. "
                f"Cart sampler not dispatched for conversion_only mode."
            )

    def test_conversion_only_cart_composition_same_in_both_arms(self) -> None:
        """channel_mode='conversion_only': mean revenue per converter is equal between arms.

        conversion_only means m0 == m1 (severity surfaces identical). The cart sampler
        uses severity delta (m1 - m0) as the logit shift — if m0 == m1, the delta is 0
        in both arms, so category purchase probabilities are equal between arms.
        Uses monotone_gradient template which correctly forwards channel_mode.

        Uses baseline_rate=0.30 to get enough converters in the control arm for
        reliable estimation of the mean revenue.
        """
        import numpy as np

        cart_config = self._make_cart_config()
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=5000,
            seed=42,
            revenue_model=cart_config,
            channel_mode="conversion_only",
            baseline_rate=0.30,  # Higher baseline to get more converters in control
        )
        bundle = generate_v2_core(config)

        ctrl_visitors = bundle.observed.variants[0].visitors
        treat_visitors = bundle.observed.variants[1].visitors

        ctrl_converters = ctrl_visitors[ctrl_visitors["converted"]]
        treat_converters = treat_visitors[treat_visitors["converted"]]

        assert len(ctrl_converters) > 100 and len(treat_converters) > 100, (
            f"Need enough converters in both arms to compare cart composition; "
            f"ctrl={len(ctrl_converters)}, treat={len(treat_converters)}"
        )

        ctrl_mean_rev = ctrl_converters["revenue"].mean()
        treat_mean_rev = treat_converters["revenue"].mean()

        # Cart composition constant (delta=0 in both arms) → mean revenue per converter
        # should be similar. Allow BUSINESS tolerance (20%) for sampling variance with
        # discrete revenue values.
        assert abs(ctrl_mean_rev - treat_mean_rev) / ctrl_mean_rev < BUSINESS, (
            f"conversion_only: mean revenue per converter should be similar between arms "
            f"(cart delta=0 in both arms since m0==m1); "
            f"ctrl={ctrl_mean_rev:.2f}, treat={treat_mean_rev:.2f}"
        )

    def test_severity_only_produces_discrete_cart_revenues(self) -> None:
        """channel_mode='severity_only' with CartRevenueConfig must use cart sampling.

        With zero price_std, revenues must be discrete cart totals (not continuous lognormal).
        This verifies cart sampling is triggered even with severity_only channel mode.
        Uses monotone_gradient template which correctly forwards channel_mode.
        """
        import numpy as np

        cart_config = self._make_cart_config()
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=3000,
            seed=42,
            revenue_model=cart_config,
            channel_mode="severity_only",
        )
        bundle = generate_v2_core(config)

        import pandas as pd
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        converters = all_visitors[all_visitors["converted"]]
        revenues = converters["revenue"].values

        assert len(revenues) > 20, f"Need converters; got {len(revenues)}"

        valid_cart_totals = {15.0, 45.0, 120.0, 60.0, 135.0, 165.0, 180.0}
        for rev in revenues:
            assert rev in valid_cart_totals, (
                f"severity_only with CartRevenueConfig: revenue {rev:.4f} is not a "
                f"discrete cart total. Expected values in {valid_cart_totals}. "
                f"Cart sampler not dispatched for severity_only mode."
            )

    def test_severity_only_conversion_rates_identical(self) -> None:
        """With channel_mode='severity_only', conversion gate is constant.

        p0 == p1 means conversion rate should be approximately equal between arms.
        Uses monotone_gradient template which correctly forwards channel_mode.
        """
        import numpy as np

        cart_config = self._make_cart_config()
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=5000,
            seed=42,
            revenue_model=cart_config,
            channel_mode="severity_only",
        )
        bundle = generate_v2_core(config)

        ctrl = bundle.observed.variants[0]
        treat = bundle.observed.variants[1]

        ctrl_rate = ctrl.n_conversions / ctrl.n_visitors
        treat_rate = treat.n_conversions / treat.n_visitors

        # Conversion gate constant → rates should be approximately equal
        assert abs(treat_rate - ctrl_rate) < RECOVERY, (
            f"severity_only: conversion rates should be approximately equal; "
            f"ctrl={ctrl_rate:.3f}, treat={treat_rate:.3f}"
        )

    def test_severity_only_cart_composition_varies_between_arms(self) -> None:
        """With channel_mode='severity_only', cart composition varies between arms.

        Severity surfaces differ (m1 != m0), meaning the logit shift for category
        purchase probabilities differs between arms (treatment gets positive delta).
        Treatment arm converters should have different mean revenue per converter
        than control arm converters.
        Uses monotone_gradient template which correctly forwards channel_mode.
        """
        import numpy as np

        cart_config = self._make_cart_config()
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=5000,
            seed=42,
            revenue_model=cart_config,
            channel_mode="severity_only",
        )
        bundle = generate_v2_core(config)

        ctrl_visitors = bundle.observed.variants[0].visitors
        treat_visitors = bundle.observed.variants[1].visitors

        ctrl_converters = ctrl_visitors[ctrl_visitors["converted"]]
        treat_converters = treat_visitors[treat_visitors["converted"]]

        assert len(ctrl_converters) > 20 and len(treat_converters) > 20, (
            "Need enough converters in both arms to compare cart composition"
        )

        ctrl_mean_rev = ctrl_converters["revenue"].mean()
        treat_mean_rev = treat_converters["revenue"].mean()

        # Cart composition varies → mean revenue per converter must meaningfully differ
        # (treatment gets positive severity delta, increasing higher-price category probs)
        rel_diff = abs(treat_mean_rev - ctrl_mean_rev) / max(ctrl_mean_rev, 1e-12)
        assert rel_diff > NUMERICAL, (
            f"severity_only: mean revenue per converter should meaningfully differ "
            f"between arms (cart composition varies with severity shift); "
            f"ctrl={ctrl_mean_rev:.2f}, treat={treat_mean_rev:.2f}, "
            f"rel_diff={rel_diff:.4f}"
        )


# ---------------------------------------------------------------------------
# build_catalog (Tasks 18.1, 9.2, 17.1)
# ---------------------------------------------------------------------------


class TestBuildCatalogTypeAlias:
    """ScenarioSpec type alias is exported from generate_scenarios."""

    def test_scenario_spec_is_exported(self) -> None:
        """ScenarioSpec can be imported from generate_scenarios."""
        # Just importing it (done at module level) is sufficient.
        assert ScenarioSpec is not None


class TestBuildCatalogBasic:
    """Task 18.1: build_catalog() basic behavior."""

    def test_returns_list(self) -> None:
        """build_catalog() returns a list."""
        result = build_catalog(effect_scale_grid=[1.0], categorical_driver="is_returning")
        assert isinstance(result, list)

    def test_returns_nonempty_with_minimal_args(self) -> None:
        """build_catalog(effect_scale_grid=[1.0]) returns a non-empty list."""
        result = build_catalog(effect_scale_grid=[1.0], categorical_driver="is_returning")
        assert len(result) > 0

    def test_all_templates_and_metrics_represented_with_minimal_args(self) -> None:
        """All 7 templates and both metric IDs appear when using defaults."""
        result = build_catalog(effect_scale_grid=[1.0], categorical_driver="is_returning")
        templates_seen = set()
        metrics_seen = set()
        for fn, kwargs in result:
            # Invoke to get metadata.
            config, meta = fn(seed=42, **kwargs)
            templates_seen.add(meta["template"])
            metrics_seen.add(meta["metric_id"])
        assert templates_seen == TEMPLATE_NAMES_ALL
        assert metrics_seen == {"conversion_rate", "revenue_per_visitor"}

    def test_tuples_invocable_with_seed(self) -> None:
        """Each (fn, kwargs) tuple can be invoked as fn(seed=42, **kwargs)."""
        result = build_catalog(
            templates=["constant", "reversal"],
            metric_ids=["conversion_rate"],
            effect_scale_grid=[1.0],
            categorical_driver="is_returning",
        )
        assert len(result) >= 1
        fn, kwargs = result[0]
        assert "seed" not in kwargs, "kwargs must not include seed"
        config, meta = fn(seed=42, **kwargs)
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(meta, dict)

    def test_kwargs_do_not_include_seed(self) -> None:
        """All returned kwargs dicts must not include 'seed' key."""
        result = build_catalog(
            templates=["constant", "reversal"],
            metric_ids=["conversion_rate"],
            effect_scale_grid=[0.5, 1.0],
            categorical_driver="is_returning",
        )
        for fn, kwargs in result:
            assert "seed" not in kwargs, f"kwargs contains 'seed': {kwargs}"

    def test_core_grid_covered(self) -> None:
        """Core grid: template × metric × effect_scale is fully covered."""
        templates = ["constant", "reversal"]
        metrics = ["conversion_rate", "revenue_per_visitor"]
        effect_scales = [0.5, 1.0, 2.0]
        result = build_catalog(
            templates=templates,
            metric_ids=metrics,
            effect_scale_grid=effect_scales,
            categorical_driver="is_returning",
        )
        # Collect (template, metric, effect_scale) triples from core grid entries.
        # We invoke each to inspect metadata.
        seen = set()
        for fn, kwargs in result:
            config, meta = fn(seed=42, **kwargs)
            seen.add((meta["template"], meta["metric_id"], meta["effect_scale"]))

        for tmpl in templates:
            for metric in metrics:
                for es in effect_scales:
                    assert (tmpl, metric, es) in seen, (
                        f"Core grid entry ({tmpl}, {metric}, {es}) missing from catalog"
                    )

    def test_metadata_includes_required_keys(self) -> None:
        """Metadata from invoked tuple includes template, metric_id, n_visitors, effect_scale, seed."""
        result = build_catalog(
            templates=["constant", "reversal"],
            metric_ids=["conversion_rate"],
            effect_scale_grid=[1.0],
            categorical_driver="is_returning",
        )
        # Use the first spec (constant template spec from core grid).
        fn, kwargs = next(
            (f, k) for f, k in result if k.get("metric_id") == "conversion_rate" and "driver" not in k
        )
        config, meta = fn(seed=99, **kwargs)
        for key in ("template", "metric_id", "n_visitors", "effect_scale", "seed"):
            assert key in meta, f"Metadata missing required key: {key!r}"
        assert meta["seed"] == 99


class TestBuildCatalogStarSweep:
    """Task 17.1: Star sweep grid size properties."""

    def test_star_sweep_smaller_than_cartesian(self) -> None:
        """Star sweep with n_visitors_grid produces fewer configs than full Cartesian."""
        templates = ["constant", "reversal"]
        metrics = ["conversion_rate", "revenue_per_visitor"]
        effect_scales = [0.5, 1.0, 2.0]
        n_visitors_grid = [500, 1000, 2000]

        result = build_catalog(
            templates=templates,
            metric_ids=metrics,
            effect_scale_grid=effect_scales,
            n_visitors_grid=n_visitors_grid,
            categorical_driver="is_returning",
        )

        # Full Cartesian: templates × metrics × effect_scales × n_visitors
        full_cartesian = (
            len(templates) * len(metrics) * len(effect_scales) * len(n_visitors_grid)
        )
        assert len(result) < full_cartesian, (
            f"Star sweep ({len(result)}) should be smaller than full Cartesian "
            f"({full_cartesian}); templates={templates}, metrics={metrics}, "
            f"effect_scales={effect_scales}, n_visitors_grid={n_visitors_grid}"
        )

    def test_core_grid_fully_covered(self) -> None:
        """Core grid (template × metric × effect_scale) is fully covered."""
        templates = ["constant", "reversal"]
        metrics = ["conversion_rate", "revenue_per_visitor"]
        effect_scales = [0.5, 1.0, 2.0]
        n_visitors_grid = [500, 1000, 2000]

        result = build_catalog(
            templates=templates,
            metric_ids=metrics,
            effect_scale_grid=effect_scales,
            n_visitors_grid=n_visitors_grid,
            categorical_driver="is_returning",
        )

        seen = set()
        for fn, kwargs in result:
            config, meta = fn(seed=42, **kwargs)
            seen.add((meta["template"], meta["metric_id"], meta["effect_scale"]))

        for tmpl in templates:
            for metric in metrics:
                for es in effect_scales:
                    assert (tmpl, metric, es) in seen, (
                        f"Core grid entry ({tmpl}, {metric}, {es}) not covered"
                    )

    def test_n_visitors_marginal_sweep_uses_constant_template(self) -> None:
        """n_visitors marginal sweep runs only against 'constant' template."""
        templates = ["constant", "reversal"]
        metrics = ["conversion_rate", "revenue_per_visitor"]
        n_visitors_grid = [500, 1000, 2000]

        result = build_catalog(
            templates=templates,
            metric_ids=metrics,
            effect_scale_grid=[1.0],
            n_visitors_grid=n_visitors_grid,
            categorical_driver="is_returning",
        )

        # Collect marginal sweep entries: those with non-default n_visitors.
        # Default n_visitors is 1000; entries with 500 or 2000 are from the sweep.
        marginal_entries = []
        for fn, kwargs in result:
            config, meta = fn(seed=42, **kwargs)
            if meta["n_visitors"] in (500, 2000):
                marginal_entries.append(meta)

        assert len(marginal_entries) > 0, "Expected marginal sweep entries with n_visitors != 1000"

        # All marginal sweep entries must use 'constant' template only.
        for meta in marginal_entries:
            assert meta["template"] == "constant", (
                f"n_visitors marginal sweep entry uses template {meta['template']!r}; "
                "expected 'constant' only"
            )

    def test_baseline_rate_marginal_sweep_uses_constant_both_metrics(self) -> None:
        """baseline_rate marginal sweep runs against 'constant' template, both metrics."""
        templates = ["constant", "reversal"]
        metrics = ["conversion_rate", "revenue_per_visitor"]
        baseline_rate_grid = [0.02, 0.10, 0.30]

        result = build_catalog(
            templates=templates,
            metric_ids=metrics,
            effect_scale_grid=[1.0],
            baseline_rate_grid=baseline_rate_grid,
            categorical_driver="is_returning",
        )

        # Marginal entries have baseline_rate in {0.02, 0.10, 0.30} (non-default).
        # Default baseline_rate is 0.05.
        marginal_entries = []
        for fn, kwargs in result:
            config, meta = fn(seed=42, **kwargs)
            if abs(meta["baseline_rate"] - 0.05) > 1e-9:
                marginal_entries.append(meta)

        assert len(marginal_entries) > 0, "Expected marginal sweep entries for baseline_rate"

        # All use constant template.
        for meta in marginal_entries:
            assert meta["template"] == "constant", (
                f"baseline_rate marginal sweep uses {meta['template']!r}; expected 'constant'"
            )

        # Both metrics must appear.
        metrics_in_marginal = {m["metric_id"] for m in marginal_entries}
        assert "conversion_rate" in metrics_in_marginal
        assert "revenue_per_visitor" in metrics_in_marginal


class TestBuildCatalogChannelModeGrid:
    """Task 9.2: channel_mode_grid crosses into core grid for hurdle metrics."""

    def test_channel_mode_grid_crosses_hurdle_only(self) -> None:
        """channel_mode_grid adds entries for hurdle metrics but not binary."""
        templates = ["constant", "reversal"]
        metrics = ["conversion_rate", "revenue_per_visitor"]
        effect_scales = [1.0]
        channel_modes = ["mirror", "opposing"]

        result = build_catalog(
            templates=templates,
            metric_ids=metrics,
            effect_scale_grid=effect_scales,
            channel_mode_grid=channel_modes,
            categorical_driver="is_returning",
        )

        # All binary (conversion_rate) entries should not have channel_mode crossing.
        # All hurdle (revenue_per_visitor) entries should have channel_mode in kwargs.
        hurdle_modes_seen: set[str] = set()
        binary_has_channel_mode = False
        for fn, kwargs in result:
            if kwargs.get("metric_id") == "conversion_rate":
                if "channel_mode" in kwargs:
                    binary_has_channel_mode = True
            elif kwargs.get("metric_id") == "revenue_per_visitor":
                if "channel_mode" in kwargs:
                    hurdle_modes_seen.add(kwargs["channel_mode"])

        # Binary entries must not have channel_mode.
        assert not binary_has_channel_mode, (
            "Binary (conversion_rate) entries must not have channel_mode from the grid"
        )

        # Hurdle entries must cover all requested channel_modes.
        assert set(channel_modes).issubset(hurdle_modes_seen), (
            f"Hurdle entries missing channel_modes; expected {channel_modes}, "
            f"got {sorted(hurdle_modes_seen)}"
        )

    def test_channel_mode_default_is_mirror(self) -> None:
        """When channel_mode_grid not provided, hurdle defaults to ['mirror']."""
        result = build_catalog(
            templates=["constant", "reversal"],
            metric_ids=["revenue_per_visitor"],
            effect_scale_grid=[1.0],
            categorical_driver="is_returning",
        )
        # All hurdle specs should be invocable with implicit mirror mode.
        for fn, kwargs in result:
            config, meta = fn(seed=42, **kwargs)
            assert isinstance(config, V2GeneratorConfig)

    def test_channel_mode_in_kwargs(self) -> None:
        """channel_mode appears in kwargs for hurdle entries when channel_mode_grid provided."""
        result = build_catalog(
            templates=["constant", "reversal"],
            metric_ids=["revenue_per_visitor"],
            effect_scale_grid=[1.0],
            channel_mode_grid=["mirror", "conversion_only"],
            categorical_driver="is_returning",
        )
        modes_seen = set()
        for fn, kwargs in result:
            assert "channel_mode" in kwargs, "channel_mode should be in kwargs for hurdle"
            modes_seen.add(kwargs["channel_mode"])
        assert {"mirror", "conversion_only"}.issubset(modes_seen)


# ---------------------------------------------------------------------------
# Task 17.2 — Tuple compatibility: kwargs must not contain seed, tuple invocable
# ---------------------------------------------------------------------------


class TestCatalogTupleCompatibility:
    """Each (scenario_fn, kwargs) from build_catalog() can be invoked as
    scenario_fn(seed=42, **kwargs) to produce a valid (V2GeneratorConfig, dict),
    and kwargs must NOT contain a 'seed' key."""

    _SMALL_CATALOG_ARGS: dict = dict(
        templates=["constant", "reversal"],
        metric_ids=["conversion_rate"],
        effect_scale_grid=[1.0],
        categorical_driver="is_returning",
    )

    def test_kwargs_does_not_contain_seed(self) -> None:
        """kwargs in each ScenarioSpec must not contain the 'seed' key."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        for _fn, kwargs in catalog:
            assert "seed" not in kwargs, (
                f"kwargs must not contain 'seed' (run_suite_parallel injects it), "
                f"got keys: {list(kwargs.keys())}"
            )

    def test_tuple_invocable_returns_config(self) -> None:
        """scenario_fn(seed=42, **kwargs) returns a V2GeneratorConfig as first element."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        fn, kwargs = catalog[0]
        config, metadata = fn(seed=42, **kwargs)
        assert isinstance(config, V2GeneratorConfig), (
            f"First return value must be V2GeneratorConfig, got {type(config).__name__}"
        )

    def test_tuple_invocable_returns_metadata_dict(self) -> None:
        """scenario_fn(seed=42, **kwargs) returns a dict as second element."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        fn, kwargs = catalog[0]
        config, metadata = fn(seed=42, **kwargs)
        assert isinstance(metadata, dict), (
            f"Second return value must be dict, got {type(metadata).__name__}"
        )


# ---------------------------------------------------------------------------
# Task 17.3 — Metadata sweep coordinates: required keys present and correct
# ---------------------------------------------------------------------------


class TestCatalogMetadataSweepCoordinates:
    """Invoking a catalog tuple as scenario_fn(seed=42, **kwargs) produces metadata
    with template, metric_id, n_visitors, effect_scale, and seed keys, and template
    matches the template name."""

    _SMALL_CATALOG_ARGS: dict = dict(
        templates=["constant", "reversal"],
        metric_ids=["conversion_rate"],
        effect_scale_grid=[1.0],
        categorical_driver="is_returning",
    )

    def _constant_spec(self, catalog: list) -> tuple:
        """Return the first constant-template spec (no driver key, constant fn)."""
        return next(
            (fn, kw) for fn, kw in catalog
            if fn is _template_constant
        )

    def test_metadata_contains_required_keys(self) -> None:
        """Metadata must contain template, metric_id, n_visitors, effect_scale, seed."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        fn, kwargs = self._constant_spec(catalog)
        _config, metadata = fn(seed=42, **kwargs)
        required_keys = {"template", "metric_id", "n_visitors", "effect_scale", "seed"}
        missing = required_keys - set(metadata.keys())
        assert not missing, f"Metadata missing required keys: {missing}"

    def test_metadata_template_matches_template_name(self) -> None:
        """metadata['template'] must equal the template name for the constant template."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        fn, kwargs = self._constant_spec(catalog)
        _config, metadata = fn(seed=42, **kwargs)
        assert metadata["template"] == "constant", (
            f"Expected metadata['template']='constant', got {metadata['template']!r}"
        )

    def test_metadata_seed_matches_injected_seed(self) -> None:
        """metadata['seed'] must equal the seed passed at invocation time."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        fn, kwargs = self._constant_spec(catalog)
        _config, metadata = fn(seed=42, **kwargs)
        assert metadata["seed"] == 42, (
            f"Expected metadata['seed']=42, got {metadata['seed']!r}"
        )

    def test_metadata_effect_scale_matches_kwargs(self) -> None:
        """metadata['effect_scale'] must equal the effect_scale in kwargs."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        fn, kwargs = self._constant_spec(catalog)
        _config, metadata = fn(seed=42, **kwargs)
        assert metadata["effect_scale"] == kwargs["effect_scale"], (
            f"metadata['effect_scale']={metadata['effect_scale']!r} != "
            f"kwargs effect_scale={kwargs['effect_scale']!r}"
        )

    def test_metadata_metric_id_matches_kwargs(self) -> None:
        """metadata['metric_id'] must equal the metric_id in kwargs."""
        catalog = build_catalog(**self._SMALL_CATALOG_ARGS)
        assert len(catalog) >= 1
        fn, kwargs = self._constant_spec(catalog)
        _config, metadata = fn(seed=42, **kwargs)
        assert metadata["metric_id"] == kwargs["metric_id"], (
            f"metadata['metric_id']={metadata['metric_id']!r} != "
            f"kwargs metric_id={kwargs['metric_id']!r}"
        )


# ---------------------------------------------------------------------------
# Task 17.4 — Default catalog coverage: all 7 templates × 2 metric IDs
# ---------------------------------------------------------------------------


class TestDefaultCatalogCoverage:
    """build_catalog(effect_scale_grid=[1.0]) returns a non-empty list covering
    all 7 templates and both metric IDs."""

    def test_catalog_is_non_empty(self) -> None:
        """build_catalog with effect_scale_grid=[1.0] must return a non-empty list."""
        catalog = build_catalog(effect_scale_grid=[1.0], categorical_driver="is_returning")
        assert len(catalog) > 0, "build_catalog must return a non-empty list"

    def test_catalog_covers_all_seven_templates(self) -> None:
        """Catalog must contain entries for all 7 template names."""
        catalog = build_catalog(effect_scale_grid=[1.0], categorical_driver="is_returning")
        templates_seen: set[str] = set()
        for fn, kwargs in catalog:
            _config, metadata = fn(seed=42, **kwargs)
            templates_seen.add(metadata["template"])
        assert templates_seen == TEMPLATE_NAMES_ALL, (
            f"Expected all 7 templates {TEMPLATE_NAMES_ALL}, "
            f"got {templates_seen}"
        )

    def test_catalog_covers_both_metric_ids(self) -> None:
        """Catalog must contain entries for both conversion_rate and revenue_per_visitor."""
        expected_metrics = {"conversion_rate", "revenue_per_visitor"}
        catalog = build_catalog(effect_scale_grid=[1.0], categorical_driver="is_returning")
        metrics_seen: set[str] = set()
        for _fn, kwargs in catalog:
            metrics_seen.add(kwargs["metric_id"])
        assert metrics_seen == expected_metrics, (
            f"Expected metric IDs {expected_metrics}, got {metrics_seen}"
        )


# ---------------------------------------------------------------------------
# Task 17.5 — Profile validation: PROFILES dict keys and catalog sizes
# ---------------------------------------------------------------------------


class TestProfiles:
    """PROFILES dict contains required keys; each produces a valid non-empty catalog.

    Spec requirement: "Named profiles provide preset catalog configurations"
    - PROFILES contains 'validate', 'standard', 'thorough' keys
    - Each profile value is valid kwargs for build_catalog()
    - build_catalog(**PROFILES[name]) succeeds and returns a non-empty list
    - Profile sizes ordered: validate < standard < thorough
    """

    def test_profiles_contains_validate_key(self) -> None:
        """PROFILES must contain the 'validate' key."""
        assert "validate" in PROFILES, (
            f"PROFILES must contain 'validate' key, got keys: {list(PROFILES.keys())}"
        )

    def test_profiles_contains_standard_key(self) -> None:
        """PROFILES must contain the 'standard' key."""
        assert "standard" in PROFILES, (
            f"PROFILES must contain 'standard' key, got keys: {list(PROFILES.keys())}"
        )

    def test_profiles_contains_thorough_key(self) -> None:
        """PROFILES must contain the 'thorough' key."""
        assert "thorough" in PROFILES, (
            f"PROFILES must contain 'thorough' key, got keys: {list(PROFILES.keys())}"
        )

    def test_validate_profile_produces_valid_nonempty_catalog(self) -> None:
        """build_catalog(**PROFILES['validate']) must succeed and return a non-empty list."""
        catalog = build_catalog(**PROFILES["validate"])
        assert isinstance(catalog, list), (
            f"build_catalog(**PROFILES['validate']) must return a list, "
            f"got {type(catalog).__name__}"
        )
        assert len(catalog) > 0, (
            "build_catalog(**PROFILES['validate']) must return a non-empty list"
        )

    def test_standard_profile_produces_valid_nonempty_catalog(self) -> None:
        """build_catalog(**PROFILES['standard']) must succeed and return a non-empty list."""
        catalog = build_catalog(**PROFILES["standard"])
        assert isinstance(catalog, list), (
            f"build_catalog(**PROFILES['standard']) must return a list, "
            f"got {type(catalog).__name__}"
        )
        assert len(catalog) > 0, (
            "build_catalog(**PROFILES['standard']) must return a non-empty list"
        )

    def test_thorough_profile_produces_valid_nonempty_catalog(self) -> None:
        """build_catalog(**PROFILES['thorough']) must succeed and return a non-empty list."""
        catalog = build_catalog(**PROFILES["thorough"])
        assert isinstance(catalog, list), (
            f"build_catalog(**PROFILES['thorough']) must return a list, "
            f"got {type(catalog).__name__}"
        )
        assert len(catalog) > 0, (
            "build_catalog(**PROFILES['thorough']) must return a non-empty list"
        )

    def test_profile_sizes_are_ordered_validate_lt_standard(self) -> None:
        """validate catalog must be smaller than standard catalog."""
        n_validate = len(build_catalog(**PROFILES["validate"]))
        n_standard = len(build_catalog(**PROFILES["standard"]))
        assert n_validate < n_standard, (
            f"validate catalog size ({n_validate}) must be less than "
            f"standard catalog size ({n_standard})"
        )

    def test_profile_sizes_are_ordered_standard_lt_thorough(self) -> None:
        """standard catalog must be smaller than thorough catalog."""
        n_standard = len(build_catalog(**PROFILES["standard"]))
        n_thorough = len(build_catalog(**PROFILES["thorough"]))
        assert n_standard < n_thorough, (
            f"standard catalog size ({n_standard}) must be less than "
            f"thorough catalog size ({n_thorough})"
        )


# ---------------------------------------------------------------------------
# Task 2.1 — Default features are mixed-type with semantic names
# ---------------------------------------------------------------------------


class TestDefaultFeaturesAreMixedType:
    """Any template called with defaults produces a MixtureConfig with at least one
    continuous, one categorical, and one binary FeatureSpec with e-commerce names;
    categorical/binary marginals are imbalanced.

    Spec requirement: "Default features are mixed-type with semantic names"
    - feature_sampler is MixtureConfig (not CopulaConfig)
    - features include at least one continuous, one categorical, one binary FeatureSpec
    - feature names are semantic e-commerce terms (not x1, x2, etc.)
    - categorical features have imbalanced level probabilities
    - binary features have non-50/50 probability
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_default_sampler_is_mixture_config(self, template_name: str) -> None:
        """Template called with default settings must use MixtureConfig as feature_sampler."""
        from pytyche.v2.generate_core import MixtureConfig

        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig), (
            f"Template '{template_name}': default feature_sampler must be MixtureConfig, "
            f"got {type(config.feature_sampler).__name__}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_default_features_include_continuous(self, template_name: str) -> None:
        """Template called with defaults must have at least one continuous FeatureSpec."""
        from pytyche.v2.generate_core import FeatureSpec

        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        feature_kinds = {f.kind for f in config.feature_sampler.features}
        assert "continuous" in feature_kinds, (
            f"Template '{template_name}': default features must include at least one continuous FeatureSpec; "
            f"found kinds: {feature_kinds}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_default_features_include_categorical(self, template_name: str) -> None:
        """Template called with defaults must have at least one categorical FeatureSpec."""
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        feature_kinds = {f.kind for f in config.feature_sampler.features}
        assert "categorical" in feature_kinds, (
            f"Template '{template_name}': default features must include at least one categorical FeatureSpec; "
            f"found kinds: {feature_kinds}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_default_features_include_binary(self, template_name: str) -> None:
        """Template called with defaults must have at least one binary FeatureSpec."""
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        feature_kinds = {f.kind for f in config.feature_sampler.features}
        assert "binary" in feature_kinds, (
            f"Template '{template_name}': default features must include at least one binary FeatureSpec; "
            f"found kinds: {feature_kinds}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_default_feature_names_are_semantic(self, template_name: str) -> None:
        """Template called with defaults must use semantic e-commerce feature names, not x1..x5."""
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        feature_names = {f.name for f in config.feature_sampler.features}
        anonymous_names = {n for n in feature_names if n.startswith("x") and n[1:].isdigit()}
        assert not anonymous_names, (
            f"Template '{template_name}': default feature names must be semantic e-commerce terms; "
            f"found anonymous names: {anonymous_names}"
        )
        # Must include at least one of the known semantic names
        semantic_names = {"session_recency", "browse_depth", "device_type", "is_returning", "channel"}
        found_semantic = feature_names & semantic_names
        assert found_semantic, (
            f"Template '{template_name}': default features must include at least one semantic name; "
            f"expected one of {semantic_names}, got: {feature_names}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_default_categorical_features_have_imbalanced_marginals(self, template_name: str) -> None:
        """Categorical features in default MixtureConfig must have imbalanced level probabilities."""
        from pytyche.v2.generate_core import MixtureConfig

        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig)

        # Find categorical features in default schema
        cat_features = [f for f in config.feature_sampler.features if f.kind == "categorical"]
        assert len(cat_features) > 0, f"Template '{template_name}': must have categorical features"

        # Check that at least one cluster's categorical probs are imbalanced
        # Imbalanced means: max_prob is more than 1/(n_levels) away from equal weight
        for feat in cat_features:
            for cluster_params in config.feature_sampler.cluster_params:
                probs_dict = cluster_params.get(f"{feat.name}_probs", {})
                if not probs_dict:
                    continue
                probs = list(probs_dict.values())
                n_levels = len(probs)
                equal_prob = 1.0 / n_levels
                max_prob = max(probs)
                # Imbalanced: max level probability differs from equal by more than 5%
                assert abs(max_prob - equal_prob) > 0.05, (
                    f"Template '{template_name}': categorical feature '{feat.name}' "
                    f"must have imbalanced probabilities; max_prob={max_prob:.3f}, "
                    f"equal_prob={equal_prob:.3f}"
                )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_default_binary_features_have_non_fifty_fifty_probability(self, template_name: str) -> None:
        """Binary features in default MixtureConfig must have non-50/50 probability."""
        from pytyche.v2.generate_core import MixtureConfig

        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert isinstance(config.feature_sampler, MixtureConfig)

        # Find binary features
        binary_features = [f for f in config.feature_sampler.features if f.kind == "binary"]
        assert len(binary_features) > 0, f"Template '{template_name}': must have binary features"

        for feat in binary_features:
            for cluster_params in config.feature_sampler.cluster_params:
                prob = cluster_params.get(f"{feat.name}_prob")
                if prob is None:
                    continue
                # Non-50/50: must differ from 0.5 by more than 0.05
                assert abs(prob - 0.5) > 0.05, (
                    f"Template '{template_name}': binary feature '{feat.name}' "
                    f"must have non-50/50 probability; got prob={prob:.3f}"
                )


# ---------------------------------------------------------------------------
# Task 2.2 — Generated data includes all feature kinds
# ---------------------------------------------------------------------------


class TestGeneratedDataIncludesAllFeatureKinds:
    """Calling generate_v2_core() with default-schema config produces a DataFrame
    with continuous (float), categorical (pd.Categorical), and binary (bool) columns.

    Spec requirement: "Default features are mixed-type with semantic names"
    - generated visitor data has float columns for continuous features
    - generated visitor data has pd.Categorical columns for categorical features
    - generated visitor data has bool columns for binary features
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_generated_data_has_continuous_float_columns(self, template_name: str) -> None:
        """Generated visitor data must include float-dtype columns for continuous features."""
        import pandas as pd

        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=200,
            seed=42,
        )
        bundle = generate_v2_core(config)
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        float_cols = [col for col in all_visitors.columns
                      if all_visitors[col].dtype == float]
        assert len(float_cols) > 0, (
            f"Template '{template_name}': generated data must include float columns "
            f"for continuous features; columns: {list(all_visitors.dtypes.to_dict().items())}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_generated_data_has_categorical_columns(self, template_name: str) -> None:
        """Generated visitor data must include pd.Categorical-dtype columns for categorical features."""
        import pandas as pd

        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=200,
            seed=42,
        )
        bundle = generate_v2_core(config)
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        cat_cols = [col for col in all_visitors.columns
                    if hasattr(all_visitors[col], "cat")]
        assert len(cat_cols) > 0, (
            f"Template '{template_name}': generated data must include pd.Categorical columns "
            f"for categorical features; columns: {list(all_visitors.dtypes.to_dict().items())}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_ALL - {"clustered"}))
    def test_generated_data_has_bool_columns(self, template_name: str) -> None:
        """Generated visitor data must include bool-dtype columns for binary features."""
        import pandas as pd

        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=200,
            seed=42,
        )
        bundle = generate_v2_core(config)
        all_visitors = pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        bool_cols = [col for col in all_visitors.columns
                     if all_visitors[col].dtype == bool]
        assert len(bool_cols) > 0, (
            f"Template '{template_name}': generated data must include bool columns "
            f"for binary features; columns: {list(all_visitors.dtypes.to_dict().items())}"
        )


# ---------------------------------------------------------------------------
# Bug fixes (code review)
# ---------------------------------------------------------------------------


class TestSparseBenefitCutoffUsesActualDistribution:
    """sparse_benefit cutoff must use the actual session_recency distribution N(2.0, 1.5).

    Bug: cutoff was computed as stats.norm.ppf(1 - benefit_prevalence), which uses N(0,1).
    Fix: must use stats.norm(loc=2.0, scale=1.5).ppf(1 - benefit_prevalence).

    N(0,1) 85th percentile ≈ 1.036; N(2.0, 1.5) 85th percentile ≈ 3.554.
    With session_recency ~ N(2.0, 1.5), ~83% of samples exceed 1.036 (wrong cutoff),
    whereas only ~15% exceed 3.554 (correct cutoff).

    We verify by checking that the fraction of visitors receiving elevated p1
    (i.e. with session_recency above the implementation cutoff) matches benefit_prevalence.
    We infer the fraction with elevated p1 by comparing individual p0 and p1 values
    from the truth surfaces exposed on the generated bundle.
    """

    def test_sparse_benefit_elevated_cate_fraction_matches_benefit_prevalence(self) -> None:
        """Fraction of visitors with positive CATE equals benefit_prevalence."""
        benefit_prevalence = 0.15
        effect_scale = 1.0
        baseline_rate = 0.05

        config, _ = invoke_template(
            "sparse_benefit",
            metric_id="conversion_rate",
            effect_scale=effect_scale,
            n_visitors=10_000,
            seed=0,
            benefit_prevalence=benefit_prevalence,
            baseline_rate=baseline_rate,
        )
        bundle = generate_v2_core(config)
        # For sparse_benefit, visitors above the cutoff have positive CATE (p1 > p0).
        # cate_per_visitor holds per-visitor CATE = p1 - p0 for binary metrics.
        cate_vals = bundle.truth.cate_per_visitor.values

        # Visitors with positive CATE are those where p1 > p0 (above the threshold)
        positive_cate_fraction = float((cate_vals > 0).mean())

        assert abs(positive_cate_fraction - benefit_prevalence) < 0.02, (
            f"Fraction with positive CATE ({positive_cate_fraction:.4f}) should be "
            f"~{benefit_prevalence} (benefit_prevalence). "
            f"If N(0,1) quantile is used the cutoff is ~1.04 (capturing ~83% of N(2.0,1.5) "
            f"samples above it), instead of the correct ~3.55 (capturing ~15%)."
        )


class TestZeroNonDesignatedPreservesCategoricalDtype:
    """_zero_non_designated must not convert pd.Categorical columns to float64.

    Bug: the function iterated all columns and applied 0.0 unconditionally.
    Assigning 0.0 to a Categorical column silently converts it to float64,
    which breaks any downstream .cat accessor.
    Fix: only zero columns whose dtype is float.

    We verify by directly calling _zero_non_designated on a DataFrame that
    contains Categorical and float columns, and asserting the Categorical
    columns retain their dtype after the call.
    """

    def test_categorical_column_dtype_not_changed_by_zero_non_designated(self) -> None:
        """_zero_non_designated must leave pd.Categorical columns as Categorical."""
        import pandas as pd
        import numpy as np

        # Import the internal function under test
        # _build_scenario exposes _zero_non_designated as a closure, so we
        # reconstruct the same logic by importing _build_scenario and examining
        # what it does — but it's simpler to extract the function directly.
        # Since _zero_non_designated is defined inside _build_scenario, we
        # test its behavior indirectly: call _build_scenario with
        # prescriptive_features, then assert the masked X passed to the surface
        # still has Categorical dtype. We do this by capturing X inside the fn.
        from pytyche.v2.generate_scenarios import _build_scenario
        from pytyche.v2.generate_core import SurfaceConfig, generate_v2_core, sigmoid_surface

        captured_X: list[pd.DataFrame] = []

        def p1_fn_builder(es: float) -> SurfaceConfig:
            def _fn(X: pd.DataFrame) -> np.ndarray:
                captured_X.append(X)
                return np.full(len(X), 0.5)
            return SurfaceConfig(fn=_fn)

        config, _ = _build_scenario(
            template_name="reversal",
            p0_surface=sigmoid_surface(SurfaceConfig(fn=lambda X: np.zeros(len(X)))),
            p1_surface_fn=p1_fn_builder,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=100,
            seed=42,
            prescriptive_features=["session_recency"],  # triggers _zero_non_designated
        )
        generate_v2_core(config)

        assert len(captured_X) > 0, "p1 surface was never called — test setup broken"
        X_masked = captured_X[0]

        # device_type and channel are categorical features; they must still be Categorical
        # even though they are NOT in prescriptive_features (i.e. they were zeroed)
        cat_cols_in_masked = [
            col for col in ["device_type", "channel"]
            if col in X_masked.columns
        ]
        assert len(cat_cols_in_masked) > 0, (
            "Expected categorical feature columns (device_type, channel) in masked X"
        )
        for col in cat_cols_in_masked:
            assert hasattr(X_masked[col], "cat"), (
                f"Column '{col}' should be pd.Categorical after _zero_non_designated, "
                f"but dtype is {X_masked[col].dtype}. "
                f"Fix: only zero columns with dtype==float."
            )


class TestReversalDocstringFlipPoint:
    """_template_reversal docstring must describe flip at session_recency = 2.0, not 0.

    The docstring previously said 'session_recency=0 for standard normal'.
    After the feature distribution changed to N(2.0, 1.5), the flip point
    is session_recency = 2.0 (the mean), and the formula is:
        p1 = sigmoid(effect_scale * (session_recency - 2.0))
    """

    def test_reversal_docstring_does_not_mention_standard_normal(self) -> None:
        """_template_reversal docstring must not describe the flip as 'session_recency=0'."""
        from pytyche.v2.generate_scenarios import TEMPLATES

        reversal_fn = TEMPLATES["reversal"]
        doc = reversal_fn.__doc__ or ""
        assert "session_recency=0" not in doc, (
            "_template_reversal docstring still references 'session_recency=0 for standard normal'. "
            "Update to reflect flip at session_recency = 2.0."
        )

    def test_reversal_docstring_mentions_actual_flip_point(self) -> None:
        """_template_reversal docstring must mention the flip at session_recency = 2.0."""
        from pytyche.v2.generate_scenarios import TEMPLATES

        reversal_fn = TEMPLATES["reversal"]
        doc = reversal_fn.__doc__ or ""
        assert "2.0" in doc, (
            "_template_reversal docstring must show the flip point at session_recency = 2.0."
        )


# ---------------------------------------------------------------------------
# Task 4.1 — Continuous driver produces gradient heterogeneity in reversal
# ---------------------------------------------------------------------------


class TestReversalContinuousDriverGradient:
    """reversal template with default continuous driver (session_recency) produces
    opposite-sign CATEs across the feature midpoint using logit-additive baseline.

    Spec scenario: "Driver feature controls heterogeneity direction"
    - reversal called with driver="session_recency" (continuous, the default)
    - p0 surface uses baseline_rate (default 0.05), NOT sigmoid(0)=0.5
    - visitors below the session_recency mean have negative mean CATE
    - visitors above the session_recency mean have positive mean CATE
    """

    def test_reversal_continuous_driver_p0_uses_baseline_rate(self) -> None:
        """p0 surface must equal baseline_rate (0.05), not sigmoid(0)=0.5."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            driver="session_recency",
            baseline_rate=0.05,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        p0_vals = config.metric_mode.p0_surface.fn(X)

        mean_p0 = float(np.mean(p0_vals))
        assert abs(mean_p0 - 0.05) < 0.01, (
            f"reversal p0 surface must use baseline_rate=0.05 (logit-additive model), "
            f"but mean p0 = {mean_p0:.4f}. "
            f"Got sigmoid(0)=0.5 — reversal is not using logit-additive model."
        )

    def test_reversal_continuous_driver_cate_negative_below_midpoint(self) -> None:
        """Visitors with session_recency below the mean must have negative mean CATE."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            driver="session_recency",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        sr_values = X["session_recency"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        # session_recency population mean is 2.0 (from default MixtureConfig)
        below_mask = sr_values < 2.0
        mean_cate_below = float(np.mean(cate_values[below_mask]))

        assert mean_cate_below < 0, (
            f"reversal with driver='session_recency': mean CATE below midpoint "
            f"({mean_cate_below:.6f}) must be negative"
        )

    def test_reversal_continuous_driver_cate_positive_above_midpoint(self) -> None:
        """Visitors with session_recency above the mean must have positive mean CATE."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            driver="session_recency",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        sr_values = X["session_recency"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        # session_recency population mean is 2.0 (from default MixtureConfig)
        above_mask = sr_values >= 2.0
        mean_cate_above = float(np.mean(cate_values[above_mask]))

        assert mean_cate_above > 0, (
            f"reversal with driver='session_recency': mean CATE above midpoint "
            f"({mean_cate_above:.6f}) must be positive"
        )

    def test_reversal_continuous_driver_sign_flip_across_midpoint(self) -> None:
        """Mean CATE below midpoint must be negative and above midpoint must be positive."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            driver="session_recency",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        sr_values = X["session_recency"].values.astype(float)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        below_mask = sr_values < 2.0
        above_mask = sr_values >= 2.0
        mean_cate_below = float(np.mean(cate_values[below_mask]))
        mean_cate_above = float(np.mean(cate_values[above_mask]))

        assert mean_cate_below < 0 < mean_cate_above, (
            f"reversal with driver='session_recency': expected negative CATE below midpoint "
            f"({mean_cate_below:.6f}) and positive above ({mean_cate_above:.6f})"
        )


# ---------------------------------------------------------------------------
# Task 4.2 — Binary driver produces step heterogeneity in reversal
# ---------------------------------------------------------------------------


class TestReversalBinaryDriverStep:
    """reversal template with driver="is_returning" (binary, treated as two-level categorical)
    produces opposite-sign mean CATEs for True vs False groups with logit-additive baseline.

    Spec scenario: "Driver feature controls heterogeneity direction"
    - reversal called with driver="is_returning" (binary feature)
    - p0 surface uses baseline_rate (default 0.05), NOT sigmoid(0)=0.5
    - binary is dispatched as categorical (two-level contrast)
    - is_returning=True visitors have opposite-sign mean CATE vs is_returning=False visitors
    """

    def test_reversal_binary_driver_p0_uses_baseline_rate(self) -> None:
        """p0 surface must equal baseline_rate (0.05), not sigmoid(0)=0.5 for binary driver."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            driver="is_returning",
            baseline_rate=0.05,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        p0_vals = config.metric_mode.p0_surface.fn(X)

        mean_p0 = float(np.mean(p0_vals))
        assert abs(mean_p0 - 0.05) < 0.01, (
            f"reversal p0 surface (binary driver) must use baseline_rate=0.05 (logit-additive model), "
            f"but mean p0 = {mean_p0:.4f}. "
            f"Got sigmoid(0)=0.5 — reversal is not using logit-additive model."
        )

    def test_reversal_binary_driver_produces_opposite_sign_cates(self) -> None:
        """is_returning=True and is_returning=False visitors must have opposite-sign mean CATEs."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            driver="is_returning",
            driver_target_level=True,
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        is_ret = X["is_returning"].values.astype(bool)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        mean_cate_true = float(np.mean(cate_values[is_ret]))
        mean_cate_false = float(np.mean(cate_values[~is_ret]))

        assert mean_cate_true * mean_cate_false < 0, (
            f"reversal with driver='is_returning': mean CATE for True ({mean_cate_true:.6f}) "
            f"and False ({mean_cate_false:.6f}) must have opposite signs"
        )

    def test_reversal_binary_driver_nonzero_group_cates(self) -> None:
        """Both is_returning=True and is_returning=False groups must have nonzero mean |CATE|."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            driver="is_returning",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        is_ret = X["is_returning"].values.astype(bool)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        abs_mean_true = float(abs(np.mean(cate_values[is_ret])))
        abs_mean_false = float(abs(np.mean(cate_values[~is_ret])))

        assert abs_mean_true > NUMERICAL, (
            f"reversal with driver='is_returning': |mean CATE| for True group "
            f"({abs_mean_true:.6f}) must exceed {NUMERICAL:.2e}"
        )
        assert abs_mean_false > NUMERICAL, (
            f"reversal with driver='is_returning': |mean CATE| for False group "
            f"({abs_mean_false:.6f}) must exceed {NUMERICAL:.2e}"
        )

    def test_reversal_categorical_driver_produces_opposite_sign_cates(self) -> None:
        """reversal with a multi-level categorical driver must produce opposite-sign mean CATEs.

        Binary is a subset of categorical — the dispatch must handle both under the same code path.
        Using driver="device_type" (categorical) with driver_target_level="mobile".
        """
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            driver="device_type",
            driver_target_level="mobile",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        device = X["device_type"].values
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        mobile_mask = device == "mobile"
        other_mask = ~mobile_mask

        mean_cate_mobile = float(np.mean(cate_values[mobile_mask]))
        mean_cate_other = float(np.mean(cate_values[other_mask]))

        assert mean_cate_mobile * mean_cate_other < 0, (
            f"reversal with driver='device_type', target='mobile': "
            f"mean CATE for mobile ({mean_cate_mobile:.6f}) "
            f"and other ({mean_cate_other:.6f}) must have opposite signs"
        )


# ---------------------------------------------------------------------------
# Task 4.3 — Categorical driver (multi-level) uses contrast coding in
# monotone_gradient
# ---------------------------------------------------------------------------


class TestMonotoneGradientCategoricalDriver:
    """monotone_gradient template with driver="device_type" produces distinct mean
    CATEs per device_type level using contrast coding.

    Spec scenario: "Driver feature with categorical kind uses contrast coding"
    - monotone_gradient called with driver="device_type" (categorical feature)
    - generated data has distinct mean CATEs per device_type level
    - treatment surface maps categorical levels to numeric contrasts (target +1, others 0)
    """

    def test_monotone_gradient_categorical_driver_produces_distinct_cates_per_level(self) -> None:
        """device_type levels must have distinct mean CATEs when used as categorical driver.

        The target level (mobile) receives a positive contrast; all other levels receive 0.
        So mean CATE for mobile must differ from mean CATE for non-mobile levels.
        """
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            driver="device_type",
            driver_target_level="mobile",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        device = X["device_type"].values
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        mobile_mask = device == "mobile"
        other_mask = ~mobile_mask

        mean_cate_mobile = float(np.mean(cate_values[mobile_mask]))
        mean_cate_other = float(np.mean(cate_values[other_mask]))

        # Mobile (target level) gets positive contrast → higher CATE than non-target
        assert mean_cate_mobile > mean_cate_other, (
            f"monotone_gradient with driver='device_type', target='mobile': "
            f"mean CATE for mobile ({mean_cate_mobile:.6f}) must exceed "
            f"mean CATE for other levels ({mean_cate_other:.6f})"
        )

    def test_monotone_gradient_categorical_driver_target_has_nonzero_cate(self) -> None:
        """Target device_type level must have nonzero mean |CATE| at effect_scale=1.0."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
            driver="device_type",
            driver_target_level="mobile",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        device = X["device_type"].values
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        mobile_mask = device == "mobile"
        abs_mean_cate_mobile = float(abs(np.mean(cate_values[mobile_mask])))

        assert abs_mean_cate_mobile > NUMERICAL, (
            f"monotone_gradient with driver='device_type', target='mobile': "
            f"|mean CATE| for mobile = {abs_mean_cate_mobile:.6f}, "
            f"expected > {NUMERICAL:.2e}"
        )

    def test_monotone_gradient_categorical_driver_zero_effect_scale_produces_zero_cate(self) -> None:
        """effect_scale=0 must produce zero CATE regardless of categorical driver."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=0.0,
            n_visitors=1000,
            seed=42,
            driver="device_type",
            driver_target_level="mobile",
        )

        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        max_abs_cate = float(np.max(np.abs(cate_values)))
        assert max_abs_cate < EXACT, (
            f"monotone_gradient with driver='device_type', effect_scale=0: "
            f"max |CATE| = {max_abs_cate:.2e}, expected < {EXACT:.2e} (A/A condition)"
        )

    def test_monotone_gradient_categorical_driver_metadata_includes_driver_target_level(self) -> None:
        """Metadata must include driver_target_level when categorical driver is used."""
        _, metadata = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=1000,
            seed=42,
            driver="device_type",
            driver_target_level="mobile",
        )
        assert "driver_target_level" in metadata, (
            f"monotone_gradient with categorical driver: metadata must include 'driver_target_level', "
            f"got keys: {list(metadata.keys())}"
        )
        assert metadata["driver_target_level"] == "mobile", (
            f"monotone_gradient: metadata['driver_target_level'] = {metadata['driver_target_level']!r}, "
            f"expected 'mobile'"
        )


# ---------------------------------------------------------------------------
# Task 5.2 — Template default drivers (all non-clustered templates)
# ---------------------------------------------------------------------------


class TestTemplateDefaultDrivers:
    """All non-clustered templates bundle a default driver and pass it to _build_scenario.

    Spec: each template has a sensible default driver from the schema. Templates
    pass driver kwarg through to _build_scenario() for metadata inclusion.

    Templates:
        constant         — driver=None (homogeneous CATE, no feature dependence)
        reversal         — driver="session_recency" (ALREADY DONE, regression)
        sparse_benefit   — driver="session_recency"
        nonlinear        — driver="session_recency" (continuous only)
        monotone_gradient — driver="session_recency" (default)
        interaction_only  — driver="session_recency" (continuous only)
    """

    def test_constant_template_passes_no_driver_to_metadata(self) -> None:
        """constant template must not include 'driver' in metadata (homogeneous CATE)."""
        _, metadata = invoke_template(
            "constant",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        # constant has no driver — no feature dependence
        assert "driver" not in metadata, (
            f"constant template: metadata must NOT include 'driver' (homogeneous CATE), "
            f"got metadata keys: {list(metadata.keys())}"
        )

    def test_reversal_template_default_driver_is_session_recency(self) -> None:
        """reversal template default must have driver='session_recency' in metadata."""
        _, metadata = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert metadata.get("driver") == "session_recency", (
            f"reversal default driver must be 'session_recency', got {metadata.get('driver')!r}"
        )

    def test_sparse_benefit_template_default_driver_is_session_recency(self) -> None:
        """sparse_benefit template default must have driver='session_recency' in metadata."""
        _, metadata = invoke_template(
            "sparse_benefit",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert metadata.get("driver") == "session_recency", (
            f"sparse_benefit default driver must be 'session_recency', got {metadata.get('driver')!r}"
        )

    def test_nonlinear_template_default_driver_is_session_recency(self) -> None:
        """nonlinear template default must have driver='session_recency' in metadata."""
        _, metadata = invoke_template(
            "nonlinear",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert metadata.get("driver") == "session_recency", (
            f"nonlinear default driver must be 'session_recency', got {metadata.get('driver')!r}"
        )

    def test_monotone_gradient_template_default_driver_is_session_recency(self) -> None:
        """monotone_gradient template default must have driver='session_recency' in metadata."""
        _, metadata = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert metadata.get("driver") == "session_recency", (
            f"monotone_gradient default driver must be 'session_recency', got {metadata.get('driver')!r}"
        )

    def test_interaction_only_template_default_driver_is_session_recency(self) -> None:
        """interaction_only template default must have driver='session_recency' in metadata."""
        _, metadata = invoke_template(
            "interaction_only",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert metadata.get("driver") == "session_recency", (
            f"interaction_only default driver must be 'session_recency', got {metadata.get('driver')!r}"
        )

    def test_nonlinear_template_rejects_categorical_driver(self) -> None:
        """nonlinear template must raise ValueError when driver is categorical (device_type)."""
        with pytest.raises(ValueError, match="nonlinear"):
            invoke_template(
                "nonlinear",
                metric_id="conversion_rate",
                effect_scale=1.0,
                seed=42,
                driver="device_type",
            )

    def test_interaction_only_template_rejects_categorical_driver(self) -> None:
        """interaction_only template must raise ValueError when driver is categorical (device_type)."""
        with pytest.raises(ValueError, match="interaction_only"):
            invoke_template(
                "interaction_only",
                metric_id="conversion_rate",
                effect_scale=1.0,
                seed=42,
                driver="device_type",
            )

    def test_nonlinear_template_rejects_binary_driver(self) -> None:
        """nonlinear template must raise ValueError when driver is binary (is_returning)."""
        with pytest.raises(ValueError, match="nonlinear"):
            invoke_template(
                "nonlinear",
                metric_id="conversion_rate",
                effect_scale=1.0,
                seed=42,
                driver="is_returning",
            )

    def test_interaction_only_template_rejects_binary_driver(self) -> None:
        """interaction_only template must raise ValueError when driver is binary (is_returning)."""
        with pytest.raises(ValueError, match="interaction_only"):
            invoke_template(
                "interaction_only",
                metric_id="conversion_rate",
                effect_scale=1.0,
                seed=42,
                driver="is_returning",
            )


# ---------------------------------------------------------------------------
# Task 4.5 — effect_scale=0 produces zero CATE for all driver kinds
# ---------------------------------------------------------------------------


class TestZeroEffectScaleAllDriverKinds:
    """effect_scale=0 produces zero CATEs regardless of driver kind.

    Spec: "effect_scale=0 produces zero CATE regardless of driver kind"
    - Any template with effect_scale=0.0 and any valid driver produces approximately zero CATEs.
    Covers: reversal+continuous, reversal+binary, monotone_gradient+categorical
    (monotone_gradient+categorical is also covered in TestMonotoneGradientCategoricalDriver,
     but we include it here for co-location of the spec scenario coverage).
    """

    def test_reversal_continuous_driver_zero_effect_scale_produces_zero_cate(self) -> None:
        """reversal with continuous driver (session_recency) and effect_scale=0 must produce zero CATE."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=0.0,
            n_visitors=1000,
            seed=42,
            driver="session_recency",
        )
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        max_abs_cate = float(np.max(np.abs(cate_values)))
        assert max_abs_cate < EXACT, (
            f"reversal with driver='session_recency' (continuous), effect_scale=0: "
            f"max |CATE| = {max_abs_cate:.2e}, expected < {EXACT:.2e} (A/A condition)"
        )

    def test_reversal_binary_driver_zero_effect_scale_produces_zero_cate(self) -> None:
        """reversal with binary driver (is_returning) and effect_scale=0 must produce zero CATE."""
        config, _ = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=0.0,
            n_visitors=1000,
            seed=42,
            driver="is_returning",
        )
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        max_abs_cate = float(np.max(np.abs(cate_values)))
        assert max_abs_cate < EXACT, (
            f"reversal with driver='is_returning' (binary), effect_scale=0: "
            f"max |CATE| = {max_abs_cate:.2e}, expected < {EXACT:.2e} (A/A condition)"
        )

    def test_monotone_gradient_categorical_driver_zero_effect_scale_produces_zero_cate(self) -> None:
        """monotone_gradient with categorical driver (device_type) and effect_scale=0 must produce zero CATE."""
        config, _ = invoke_template(
            "monotone_gradient",
            metric_id="conversion_rate",
            effect_scale=0.0,
            n_visitors=1000,
            seed=42,
            driver="device_type",
            driver_target_level="mobile",
        )
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=1000)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        cate_values = p1_vals - p0_vals

        max_abs_cate = float(np.max(np.abs(cate_values)))
        assert max_abs_cate < EXACT, (
            f"monotone_gradient with driver='device_type' (categorical), effect_scale=0: "
            f"max |CATE| = {max_abs_cate:.2e}, expected < {EXACT:.2e} (A/A condition)"
        )


# ---------------------------------------------------------------------------
# Task 5.3 — Driver metadata in scenario metadata (all templates)
# ---------------------------------------------------------------------------

#: Templates that must include 'driver' in metadata (all except constant).
DRIVER_METADATA_TEMPLATES = {
    "reversal",
    "sparse_benefit",
    "nonlinear",
    "monotone_gradient",
    "interaction_only",
}

#: Templates that must include 'driver_secondary' in metadata.
DRIVER_SECONDARY_TEMPLATES = {"nonlinear", "interaction_only"}


class TestDriverMetadataInScenarioMetadata:
    """All non-constant templates include driver metadata in the returned metadata dict.

    Spec: "Driver metadata included in scenario metadata"
    - metadata["driver"] is a string naming the primary heterogeneity feature for all
      non-constant templates (constant has no driver by design)
    - metadata["driver_secondary"] is present for templates with secondary drivers
      (nonlinear, interaction_only)
    - metadata["driver_target_level"] is present when driver is categorical
    - clustered template uses latent cluster structure (cluster_id is hidden from estimator)
    """

    @pytest.mark.parametrize("template_name", sorted(DRIVER_METADATA_TEMPLATES))
    def test_non_constant_template_includes_driver_in_metadata(
        self, template_name: str
    ) -> None:
        """Non-constant templates must include 'driver' as a string in metadata."""
        _, metadata = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert "driver" in metadata, (
            f"Template '{template_name}': metadata must include 'driver' key; "
            f"got keys: {sorted(metadata.keys())}"
        )
        assert isinstance(metadata["driver"], str), (
            f"Template '{template_name}': metadata['driver'] must be a string, "
            f"got {type(metadata['driver']).__name__}"
        )
        assert len(metadata["driver"]) > 0, (
            f"Template '{template_name}': metadata['driver'] must be non-empty"
        )

    @pytest.mark.parametrize("template_name", sorted(DRIVER_SECONDARY_TEMPLATES))
    def test_multi_driver_template_includes_driver_secondary_in_metadata(
        self, template_name: str
    ) -> None:
        """Templates with secondary drivers must include 'driver_secondary' in metadata."""
        _, metadata = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert "driver_secondary" in metadata, (
            f"Template '{template_name}': metadata must include 'driver_secondary' key; "
            f"got keys: {sorted(metadata.keys())}"
        )
        assert isinstance(metadata["driver_secondary"], str), (
            f"Template '{template_name}': metadata['driver_secondary'] must be a string, "
            f"got {type(metadata['driver_secondary']).__name__}"
        )

    def test_constant_template_has_no_driver_in_metadata(self) -> None:
        """constant template must not include 'driver' in metadata (homogeneous CATE, no driver)."""
        _, metadata = invoke_template(
            "constant",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert "driver" not in metadata, (
            f"constant template: metadata must NOT include 'driver' (homogeneous CATE); "
            f"got keys: {sorted(metadata.keys())}"
        )

    def test_clustered_template_has_driver_in_metadata(self) -> None:
        """clustered template must include 'driver' in metadata (defaults to session_recency)."""
        _, metadata = invoke_template(
            "clustered",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
        )
        assert "driver" in metadata, (
            f"clustered template: metadata must include 'driver'; "
            f"got keys: {sorted(metadata.keys())}"
        )
        assert metadata["driver"] == "session_recency", (
            f"clustered template: metadata['driver'] = {metadata['driver']!r}, "
            f"expected 'session_recency'"
        )

    def test_reversal_with_categorical_driver_includes_driver_target_level(self) -> None:
        """reversal with categorical driver must include driver_target_level in metadata."""
        _, metadata = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
            driver="device_type",
            driver_target_level="mobile",
        )
        assert "driver_target_level" in metadata, (
            f"reversal with categorical driver: metadata must include 'driver_target_level'; "
            f"got keys: {sorted(metadata.keys())}"
        )
        assert metadata["driver_target_level"] == "mobile", (
            f"reversal: metadata['driver_target_level'] = {metadata['driver_target_level']!r}, "
            f"expected 'mobile'"
        )

    def test_reversal_with_binary_driver_has_auto_driver_target_level(self) -> None:
        """reversal with binary driver must auto-select driver_target_level (most frequent level)."""
        _, metadata = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
            driver="is_returning",
        )
        assert "driver_target_level" in metadata, (
            f"reversal with binary driver: metadata must include 'driver_target_level' "
            f"(binary is unified with categorical path); "
            f"got keys: {sorted(metadata.keys())}"
        )
        assert metadata["driver_target_level"] is False, (
            f"reversal with binary driver: auto-selected target must be False "
            f"(most frequent level at 65%); got {metadata['driver_target_level']!r}"
        )
        assert metadata["driver_target_source"] == "auto", (
            f"reversal with binary driver: driver_target_source must be 'auto'; "
            f"got {metadata.get('driver_target_source')!r}"
        )


# ---------------------------------------------------------------------------
# Task 9.1 — build_catalog rejects insufficient driver coverage
# ---------------------------------------------------------------------------

# Default drivers for each template function — used to determine driver kind
# when a spec's kwargs does not include an explicit "driver" key.
_TEMPLATE_DEFAULT_DRIVERS: dict = {
    _template_constant: None,       # constant has no driver
    _template_clustered: "session_recency",  # uses session_recency internally → continuous
}
# All other templates default to "session_recency" (continuous).
for _tmpl_name, _tmpl_fn in TEMPLATES.items():
    if _tmpl_fn not in _TEMPLATE_DEFAULT_DRIVERS:
        _TEMPLATE_DEFAULT_DRIVERS[_tmpl_fn] = "session_recency"

# Module-level sampler for driver resolution in test helpers.
_default_test_sampler = _build_default_mixture_sampler(5)


def _spec_driver_kind(fn, kwargs: dict) -> str | None:
    """Return the driver kind for a spec, or None if excluded from coverage check.

    Returns None for specs that are excluded from the coverage check (i.e., constant
    has no driver). For clustered: returns "continuous" (uses session_recency internally).
    Uses _resolve_driver against the default test sampler.
    """
    explicit_driver = kwargs.get("driver")
    if explicit_driver is not None:
        kind = _resolve_driver(explicit_driver, _default_test_sampler).kind
        return kind  # "continuous" or "categorical" (binary maps to categorical)

    default_driver = _TEMPLATE_DEFAULT_DRIVERS.get(fn)
    if default_driver is None:
        # constant template: no driver, excluded from coverage
        return None
    kind = _resolve_driver(default_driver, _default_test_sampler).kind
    return kind


class TestBuildCatalogDriverCoverageGate:
    """Task 9.1: build_catalog rejects insufficient driver coverage.

    Spec requirement: "build_catalog rejects insufficient driver coverage"
    - build_catalog() raises ValueError when all assembled specs have only
      continuous-driver scenarios for some metric family.
    - constant template has no driver and is excluded from the coverage check.
    """

    def test_continuous_only_templates_raise_value_error(self) -> None:
        """build_catalog with only continuous-driver templates raises ValueError."""
        # reversal defaults to session_recency (continuous)
        # constant has no driver (excluded from coverage)
        # Together: only continuous drivers for both metric families → should raise
        with pytest.raises(ValueError, match="(?i)categorical|driver"):
            build_catalog(
                templates=["reversal", "constant"],
                effect_scale_grid=[1.0],
            )

    def test_error_message_mentions_categorical(self) -> None:
        """ValueError from insufficient coverage mentions categorical driver coverage."""
        with pytest.raises(ValueError) as exc_info:
            build_catalog(
                templates=["reversal", "constant"],
                effect_scale_grid=[1.0],
            )
        error_msg = str(exc_info.value).lower()
        assert "categorical" in error_msg or "driver" in error_msg, (
            f"ValueError message should mention categorical driver coverage; got: {exc_info.value!r}"
        )

    def test_single_continuous_template_raises_value_error(self) -> None:
        """build_catalog with a single continuous-driver template raises ValueError."""
        # reversal alone: only session_recency (continuous) → insufficient coverage
        with pytest.raises(ValueError):
            build_catalog(
                templates=["reversal"],
                metric_ids=["conversion_rate"],
                effect_scale_grid=[1.0],
            )

    def test_constant_only_raises_value_error(self) -> None:
        """build_catalog with only constant template raises ValueError (no drivers at all)."""
        # constant has no driver — excluded from coverage, so no driver kinds present
        with pytest.raises(ValueError):
            build_catalog(
                templates=["constant"],
                metric_ids=["conversion_rate"],
                effect_scale_grid=[1.0],
            )


# ---------------------------------------------------------------------------
# Task 9.2 — Named profiles satisfy driver coverage gate
# ---------------------------------------------------------------------------


class TestNamedProfilesDriverCoverage:
    """Task 9.2: Named profiles satisfy driver coverage gate.

    Spec requirement: "Named profiles satisfy driver coverage gate"
    - build_catalog(**PROFILES[name]) does not raise ValueError
    - The returned specs include at least one continuous-driver AND one
      categorical-driver (binary counts as categorical) scenario per metric family.

    """

    @pytest.mark.parametrize("profile_name", ["validate", "standard", "thorough"])
    def test_profile_does_not_raise(self, profile_name: str) -> None:
        """Named profile must not raise ValueError."""
        # Will fail RED until task 10.1 adds categorical-driver coverage to profiles.
        build_catalog(**PROFILES[profile_name])

    @pytest.mark.parametrize("profile_name", ["validate", "standard", "thorough"])
    def test_profile_has_continuous_driver_for_binary_metric_family(self, profile_name: str) -> None:
        """Named profile must include at least one continuous-driver spec for binary metrics."""
        specs = build_catalog(**PROFILES[profile_name])
        has_continuous = any(
            _spec_driver_kind(fn, kwargs) == "continuous"
            and kwargs.get("metric_id") not in _HURDLE_METRICS
            for fn, kwargs in specs
        )
        assert has_continuous, (
            f"Profile '{profile_name}': no continuous-driver spec found for binary metric family"
        )

    @pytest.mark.parametrize("profile_name", ["validate", "standard", "thorough"])
    def test_profile_has_categorical_driver_for_binary_metric_family(self, profile_name: str) -> None:
        """Named profile must include at least one categorical-driver spec for binary metrics."""
        # Will fail RED until task 10.1 adds categorical-driver scenarios.
        specs = build_catalog(**PROFILES[profile_name])
        has_categorical = any(
            _spec_driver_kind(fn, kwargs) == "categorical"
            and kwargs.get("metric_id") not in _HURDLE_METRICS
            for fn, kwargs in specs
        )
        assert has_categorical, (
            f"Profile '{profile_name}': no categorical-driver spec found for binary metric family"
        )

    @pytest.mark.parametrize("profile_name", ["validate", "standard", "thorough"])
    def test_profile_has_continuous_driver_for_hurdle_metric_family(self, profile_name: str) -> None:
        """Named profile must include at least one continuous-driver spec for hurdle metrics."""
        specs = build_catalog(**PROFILES[profile_name])
        has_continuous = any(
            _spec_driver_kind(fn, kwargs) == "continuous"
            and kwargs.get("metric_id") in _HURDLE_METRICS
            for fn, kwargs in specs
        )
        assert has_continuous, (
            f"Profile '{profile_name}': no continuous-driver spec found for hurdle metric family"
        )

    @pytest.mark.parametrize("profile_name", ["validate", "standard", "thorough"])
    def test_profile_has_categorical_driver_for_hurdle_metric_family(self, profile_name: str) -> None:
        """Named profile must include at least one categorical-driver spec for hurdle metrics."""
        # Will fail RED until task 10.1 adds categorical-driver scenarios.
        specs = build_catalog(**PROFILES[profile_name])
        has_categorical = any(
            _spec_driver_kind(fn, kwargs) == "categorical"
            and kwargs.get("metric_id") in _HURDLE_METRICS
            for fn, kwargs in specs
        )
        assert has_categorical, (
            f"Profile '{profile_name}': no categorical-driver spec found for hurdle metric family"
        )


# ---------------------------------------------------------------------------
# _resolve_driver unit tests
# ---------------------------------------------------------------------------


class TestResolveDriver:
    """Unit tests for _resolve_driver: schema-agnostic driver resolution."""

    def test_continuous_from_default_sampler(self) -> None:
        """session_recency resolves as continuous with correct population stats."""
        sampler = _build_default_mixture_sampler(5)
        info = _resolve_driver("session_recency", sampler)
        assert info.kind == "continuous"
        assert info.name == "session_recency"
        assert abs(info.mean - 2.0) < 1e-9, f"expected mean=2.0, got {info.mean}"
        assert abs(info.std - 1.5) < 1e-9, f"expected std=1.5, got {info.std}"
        assert info.levels is None

    def test_binary_from_default_sampler(self) -> None:
        """is_returning resolves as categorical with bool levels (False first — more frequent)."""
        sampler = _build_default_mixture_sampler(5)
        info = _resolve_driver("is_returning", sampler)
        assert info.kind == "categorical"
        assert info.levels is not None
        assert set(info.levels) == {True, False}
        # False is 65% (more frequent) → sorted first by (-prob, str)
        assert info.levels[0] is False, (
            f"Expected False as first level (65% > 35%); got {info.levels}"
        )

    def test_categorical_from_default_sampler(self) -> None:
        """device_type resolves as categorical with levels sorted by descending frequency."""
        sampler = _build_default_mixture_sampler(5)
        info = _resolve_driver("device_type", sampler)
        assert info.kind == "categorical"
        assert info.levels is not None
        # mobile 55%, desktop 35%, tablet 10%
        assert info.levels[0] == "mobile", f"expected 'mobile' first; got {info.levels}"
        assert set(info.levels) == {"mobile", "desktop", "tablet"}

    def test_multi_cluster_weighted_stats(self) -> None:
        """Two-cluster MixtureConfig computes population-weighted mean and std."""
        features = (FeatureSpec(name="x", kind="continuous"),)
        sampler = MixtureConfig(
            features=features,
            weights=(0.6, 0.4),
            cluster_params=(
                {"x_mean": 1.5, "x_std": 1.0},
                {"x_mean": -1.5, "x_std": 1.0},
            ),
        )
        info = _resolve_driver("x", sampler)
        assert info.kind == "continuous"
        # pop_mean = 0.6*1.5 + 0.4*(-1.5) = 0.3
        assert abs(info.mean - 0.3) < 1e-9, f"expected mean=0.3, got {info.mean}"
        # pop_var = E[X^2] - E[X]^2
        #   = (0.6*(1.0 + 2.25) + 0.4*(1.0 + 2.25)) - 0.09
        #   = 3.25 - 0.09 = 3.16
        expected_std = float(np.sqrt(3.16))
        assert abs(info.std - expected_std) < 1e-6, (
            f"expected std={expected_std:.6f}, got {info.std:.6f}"
        )

    def test_unknown_driver_raises(self) -> None:
        """_resolve_driver raises ValueError for unknown feature name."""
        sampler = _build_default_mixture_sampler(5)
        with pytest.raises(ValueError, match="not found"):
            _resolve_driver("nonexistent_feature", sampler)

    def test_copula_continuous(self) -> None:
        """CopulaConfig resolves continuous driver with default mean=0, std=1."""
        sampler = CopulaConfig(
            features=(FeatureSpec(name="x", kind="continuous"),),
            correlation=np.eye(1),
        )
        info = _resolve_driver("x", sampler)
        assert info.kind == "continuous"
        assert info.mean == 0.0
        assert info.std == 1.0

    def test_copula_binary(self) -> None:
        """CopulaConfig resolves binary driver as categorical with (False, True) levels."""
        sampler = CopulaConfig(
            features=(FeatureSpec(name="b", kind="binary"),),
            correlation=np.eye(1),
        )
        info = _resolve_driver("b", sampler)
        assert info.kind == "categorical"
        assert info.levels == (False, True)


# ---------------------------------------------------------------------------
# Saturation acceptance: sigmoid clipping should not dominate
# ---------------------------------------------------------------------------


class TestSaturationAcceptance:
    """Templates with nonlinear surfaces must not produce excessive saturation.

    At effect_scale=1.0, the majority of visitors should have p1 values in the
    interior of [0, 1] — not clipped against the sigmoid boundaries.
    """

    @pytest.mark.parametrize("template_name", ["interaction_only", "nonlinear"])
    def test_low_saturation_rate(self, template_name: str) -> None:
        """<20% of visitors should be saturated (p1 < 0.01 or p1 > 0.99)."""
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        pct_saturated = float(np.mean((p1_vals < 0.01) | (p1_vals > 0.99)))
        assert pct_saturated < 0.20, (
            f"{template_name}: {pct_saturated:.1%} of visitors are saturated (p1<0.01 or p1>0.99), "
            f"expected <20%"
        )

    @pytest.mark.parametrize("template_name", ["interaction_only", "nonlinear"])
    def test_mean_abs_cate_bounded(self, template_name: str) -> None:
        """Mean |CATE| should be in a reasonable bounded range (not collapsed or exploded)."""
        config, _ = invoke_template(
            template_name,
            metric_id="conversion_rate",
            effect_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        rng = np.random.default_rng(42)
        X = sample_features(config.feature_sampler, rng, n=2000)
        p0_vals = config.metric_mode.p0_surface.fn(X)
        p1_vals = config.metric_mode.p1_surface.fn(X)
        mean_abs_cate = float(np.mean(np.abs(p1_vals - p0_vals)))
        assert 0.001 < mean_abs_cate < 0.5, (
            f"{template_name}: mean |CATE| = {mean_abs_cate:.6f}, expected in (0.001, 0.5)"
        )


# ---------------------------------------------------------------------------
# build_catalog categorical_driver validation
# ---------------------------------------------------------------------------


class TestCatalogCategoricalDriverValidation:
    """build_catalog must reject continuous features passed as categorical_driver."""

    def test_continuous_feature_as_categorical_driver_raises(self) -> None:
        """categorical_driver='session_recency' must raise (it's continuous)."""
        with pytest.raises(ValueError, match="continuous"):
            build_catalog(
                templates=["reversal"],
                effect_scale_grid=[1.0],
                categorical_driver="session_recency",
            )

    def test_categorical_feature_as_categorical_driver_succeeds(self) -> None:
        """categorical_driver='device_type' must succeed (it's categorical)."""
        specs = build_catalog(
            templates=["reversal"],
            effect_scale_grid=[1.0],
            categorical_driver="device_type",
        )
        assert len(specs) > 0


# ---------------------------------------------------------------------------
# Custom sampler driver smoke test
# ---------------------------------------------------------------------------


class TestCustomSamplerDriverSmoke:
    """reversal with categorical driver auto-selects target and produces valid output."""

    def test_reversal_with_device_type_auto_target(self) -> None:
        """reversal with driver='device_type' (no explicit target) auto-selects and runs."""
        from pytyche.v2.contracts import CalibrationBundle

        config, metadata = invoke_template(
            "reversal",
            metric_id="conversion_rate",
            effect_scale=1.0,
            seed=42,
            driver="device_type",
        )
        bundle = generate_v2_core(config)
        assert isinstance(bundle, CalibrationBundle)
        assert metadata["driver"] == "device_type"
        assert "driver_target_level" in metadata
        assert metadata["driver_target_source"] == "auto"
        # Auto-selected target should be 'mobile' (most frequent at 55%)
        assert metadata["driver_target_level"] == "mobile", (
            f"expected auto-selected target 'mobile'; got {metadata['driver_target_level']!r}"
        )
