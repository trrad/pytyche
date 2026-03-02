"""Tests for generate_scenarios: treatment allocation parameter and TEMPLATES dict.

Tasks:
  1.1  Test infrastructure — TEMPLATE_NAMES list, parametrize fixture, helper
       to invoke templates via the TEMPLATES dict.
  5.1  treatment_allocation parameter tests — verifies all five scenario builder
       functions accept the parameter, default to 0.5, propagate to AssignmentConfig,
       appear in metadata, and produce different scenario_ids for different values.
  3.1/3.2  TEMPLATES dict — verifies that the 4 refactored templates are registered
           and callable with the correct signature.

Design
------
All five single-scenario builders return ``tuple[V2GeneratorConfig, dict]``:
    reversal_scenario
    sparse_benefit_scenario
    nonlinear_scenario
    nuisance_inflation_scenario
    heavy_tail_scenario

Each must:
- Accept ``treatment_allocation: float = 0.5``
- Wire it to ``AssignmentConfig(treatment_allocation=treatment_allocation)``
- Include ``"treatment_allocation": treatment_allocation`` in the returned metadata dict
- Produce a different ``scenario_id`` (via ``make_scenario_id``) when the value differs

TEMPLATES dict (tasks 3.1/3.2):
- Must contain exactly the 4 initially refactored templates: constant, reversal,
  sparse_benefit, nonlinear
- Each template callable must accept (metric_id, effect_scale, **kwargs) and return
  (V2GeneratorConfig, dict)
"""

from __future__ import annotations

import pytest

from tests.conftest import NUMERICAL

from pytyche.v2.generate_core import V2GeneratorConfig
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
# Task 3.1/3.2 — TEMPLATES dict registration and callable signature
# ---------------------------------------------------------------------------


class TestTemplatesDict:
    """TEMPLATES dict exists and contains the 4 initially refactored templates."""

    def test_templates_dict_exists(self) -> None:
        """TEMPLATES must be importable from generate_scenarios."""
        assert isinstance(TEMPLATES, dict), (
            "TEMPLATES must be a dict"
        )

    def test_templates_contains_required_initial_keys(self) -> None:
        """TEMPLATES must contain the 4 initially refactored template keys."""
        for name in TEMPLATE_NAMES_INITIAL:
            assert name in TEMPLATES, (
                f"TEMPLATES must contain '{name}' key after tasks 3.1/3.2"
            )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_template_is_callable(self, template_name: str) -> None:
        """Each template in TEMPLATES must be callable."""
        assert callable(TEMPLATES[template_name]), (
            f"TEMPLATES['{template_name}'] must be callable"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_template_accepts_metric_id_and_effect_scale(
        self, template_name: str
    ) -> None:
        """Each template must accept (metric_id, effect_scale) and return (V2GeneratorConfig, dict)."""
        config, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert isinstance(config, V2GeneratorConfig), (
            f"Template '{template_name}' must return V2GeneratorConfig as first element"
        )
        assert isinstance(metadata, dict), (
            f"Template '{template_name}' must return dict as second element"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_template_metadata_has_scenario_class(self, template_name: str) -> None:
        """Each template's metadata must include 'scenario_class' key (required by make_scenario_id)."""
        _, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=1.0, seed=42
        )
        assert "scenario_class" in metadata, (
            f"Template '{template_name}' metadata must include 'scenario_class'"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_template_supports_revenue_per_visitor(self, template_name: str) -> None:
        """Each template must produce valid config for revenue_per_visitor metric."""
        config, metadata = invoke_template(
            template_name,
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            seed=42,
        )
        assert config.metric_mode.metric_id == "revenue_per_visitor", (
            f"Template '{template_name}' must produce revenue_per_visitor config"
        )
        assert config.metric_mode.m0_surface is not None, (
            f"Template '{template_name}' hurdle config must have m0_surface"
        )
        assert config.metric_mode.m1_surface is not None, (
            f"Template '{template_name}' hurdle config must have m1_surface"
        )
        assert config.metric_mode.sigma0_surface is not None, (
            f"Template '{template_name}' hurdle config must have sigma0_surface"
        )
        assert config.metric_mode.sigma1_surface is not None, (
            f"Template '{template_name}' hurdle config must have sigma1_surface"
        )

    @pytest.mark.parametrize("template_name", sorted(TEMPLATE_NAMES_INITIAL))
    def test_template_zero_effect_scale_produces_aa_condition(
        self, template_name: str
    ) -> None:
        """effect_scale=0 must produce p1 = p0 (A/A condition)."""
        from pytyche.v2.generate_core import generate_v2_core
        config, metadata = invoke_template(
            template_name, metric_id="conversion_rate", effect_scale=0.0, seed=42
        )
        bundle = generate_v2_core(config)
        effect = bundle.truth.effect
        assert abs(effect) < NUMERICAL, (
            f"Template '{template_name}' with effect_scale=0 must have ~zero population effect, "
            f"got {effect}"
        )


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
