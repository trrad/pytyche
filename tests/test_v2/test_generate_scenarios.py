"""Tests for treatment_allocation parameter on all five single-scenario builders.

Tasks:
  5.1  treatment_allocation parameter tests — verifies all five scenario builder
       functions accept the parameter, default to 0.5, propagate to AssignmentConfig,
       appear in metadata, and produce different scenario_ids for different values.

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
"""

from __future__ import annotations

import pytest

from tests.conftest import NUMERICAL

from pytyche.v2.generate_core import V2GeneratorConfig
from pytyche.v2.generate_scenarios import (
    heavy_tail_scenario,
    nonlinear_scenario,
    nuisance_inflation_scenario,
    reversal_scenario,
    sparse_benefit_scenario,
)
from pytyche.v2.runner import make_scenario_id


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
