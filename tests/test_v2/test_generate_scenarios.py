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

from tests.conftest import EXACT, NUMERICAL

from pytyche.v2.generate_core import V2GeneratorConfig, generate_v2_core, sample_features
from pytyche.v2.generate_scenarios import (
    TEMPLATES,
    heavy_tail_scenario,
    nonlinear_scenario,
    nuisance_inflation_scenario,
    reversal_scenario,
    sparse_benefit_scenario,
)
from pytyche.v2.runner import make_scenario_id


# ---------------------------------------------------------------------------
# Template infrastructure (Task 1.1)
# ---------------------------------------------------------------------------

#: The 4 templates present after tasks 3.1/3.2 (before 3.3 adds monotone_gradient,
#: interaction_only, clustered).
TEMPLATE_NAMES_INITIAL = {"constant", "reversal", "sparse_benefit", "nonlinear"}

#: All 7 templates from the full spec (for future tasks).
TEMPLATE_NAMES_ALL = {
    "constant",
    "reversal",
    "sparse_benefit",
    "nonlinear",
    "monotone_gradient",
    "interaction_only",
    "clustered",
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

ALL_BUILDERS = [
    ("reversal", reversal_scenario, {}),
    ("sparse_benefit", sparse_benefit_scenario, {"benefit_prevalence": 0.15}),
    ("nonlinear", nonlinear_scenario, {}),
    ("nuisance_inflation", nuisance_inflation_scenario, {"n_nuisance": 3}),
    ("heavy_tail", heavy_tail_scenario, {}),
]
"""List of (name, builder_fn, extra_kwargs) for all five scenario builders."""


# ---------------------------------------------------------------------------
# Task 5.1 — All builders accept treatment_allocation parameter
# ---------------------------------------------------------------------------


class TestTreatmentAllocationParameter:
    """All five single-scenario builders accept a treatment_allocation parameter."""

    @pytest.mark.parametrize("name,builder,kwargs", ALL_BUILDERS)
    def test_builder_accepts_treatment_allocation_param(
        self, name: str, builder, kwargs: dict
    ) -> None:
        """Each builder must accept treatment_allocation without raising TypeError."""
        config, metadata = builder(**kwargs, treatment_allocation=0.4, seed=42)
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(metadata, dict)

    @pytest.mark.parametrize("name,builder,kwargs", ALL_BUILDERS)
    def test_default_treatment_allocation_is_0_5(
        self, name: str, builder, kwargs: dict
    ) -> None:
        """Calling without treatment_allocation must result in AssignmentConfig.treatment_allocation=0.5."""
        config, _ = builder(**kwargs, seed=42)
        assert abs(config.assignment.treatment_allocation - 0.5) < NUMERICAL, (
            f"{name}: default treatment_allocation must be 0.5, "
            f"got {config.assignment.treatment_allocation}"
        )

    @pytest.mark.parametrize("name,builder,kwargs", ALL_BUILDERS)
    def test_default_treatment_allocation_in_metadata_is_0_5(
        self, name: str, builder, kwargs: dict
    ) -> None:
        """Calling without treatment_allocation must include treatment_allocation=0.5 in metadata."""
        _, metadata = builder(**kwargs, seed=42)
        assert "treatment_allocation" in metadata, (
            f"{name}: metadata must include 'treatment_allocation' key"
        )
        assert abs(metadata["treatment_allocation"] - 0.5) < NUMERICAL, (
            f"{name}: metadata treatment_allocation must be 0.5 by default, "
            f"got {metadata['treatment_allocation']}"
        )

    @pytest.mark.parametrize("name,builder,kwargs", ALL_BUILDERS)
    def test_custom_treatment_allocation_propagates_to_assignment_config(
        self, name: str, builder, kwargs: dict
    ) -> None:
        """Custom treatment_allocation must be set on AssignmentConfig."""
        config, _ = builder(**kwargs, treatment_allocation=0.3, seed=42)
        assert abs(config.assignment.treatment_allocation - 0.3) < NUMERICAL, (
            f"{name}: expected treatment_allocation=0.3 in AssignmentConfig, "
            f"got {config.assignment.treatment_allocation}"
        )

    @pytest.mark.parametrize("name,builder,kwargs", ALL_BUILDERS)
    def test_custom_treatment_allocation_appears_in_metadata(
        self, name: str, builder, kwargs: dict
    ) -> None:
        """Custom treatment_allocation must appear in the metadata dict."""
        _, metadata = builder(**kwargs, treatment_allocation=0.3, seed=42)
        assert "treatment_allocation" in metadata, (
            f"{name}: metadata must include 'treatment_allocation' key"
        )
        assert abs(metadata["treatment_allocation"] - 0.3) < NUMERICAL, (
            f"{name}: metadata['treatment_allocation'] must be 0.3, "
            f"got {metadata['treatment_allocation']}"
        )

    @pytest.mark.parametrize("name,builder,kwargs", ALL_BUILDERS)
    def test_different_treatment_allocation_produces_different_scenario_id(
        self, name: str, builder, kwargs: dict
    ) -> None:
        """Two calls differing only in treatment_allocation must yield different scenario_ids."""
        _, metadata_05 = builder(**kwargs, treatment_allocation=0.5, seed=42)
        _, metadata_03 = builder(**kwargs, treatment_allocation=0.3, seed=42)

        scenario_id_05 = make_scenario_id(metadata_05)
        scenario_id_03 = make_scenario_id(metadata_03)

        assert scenario_id_05 != scenario_id_03, (
            f"{name}: scenario_id must differ when treatment_allocation differs. "
            f"Both produced: '{scenario_id_05}'"
        )


# ---------------------------------------------------------------------------
# Task 2.1 — Template registry: completeness (xfail) and callable signature
# ---------------------------------------------------------------------------


class TestTemplateRegistry:
    """TEMPLATES dict completeness and callable contract for all 7 named templates."""

    @pytest.mark.xfail(
        reason=(
            "monotone_gradient, interaction_only, and clustered templates are not yet "
            "implemented (added in later tasks)"
        ),
        strict=True,
    )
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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
#: uses sigmoid(0) = 0.5 as its baseline by design).
BASELINE_RATE_TEMPLATES = {"constant", "sparse_benefit", "nonlinear"}


class TestEffectScaleControlsCateMagnitude:
    """Effect scale monotonically controls CATE magnitude; baseline rates are stable.

    Spec requirement: "Effect scale controls CATE magnitude"
    - effect_scale=0 produces zero CATE for all visitors (A/A condition)
    - Scaling is monotone: mean absolute CATE at effect_scale=0.5 < effect_scale=1.0
    - Baseline rates (p0) are unchanged when effect_scale changes
    """

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_scenario_class_matches_template_name(self, template_name: str) -> None:
        """metadata['scenario_class'] must equal the template name (required by make_scenario_id)."""
        _, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert metadata["scenario_class"] == template_name, (
            f"Template '{template_name}': expected metadata['scenario_class'] == '{template_name}', "
            f"got {metadata['scenario_class']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_template_key_matches_template_name(self, template_name: str) -> None:
        """metadata['template'] must equal the template name."""
        _, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert metadata["template"] == template_name, (
            f"Template '{template_name}': expected metadata['template'] == '{template_name}', "
            f"got {metadata['template']!r}"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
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
