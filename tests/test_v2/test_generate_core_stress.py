"""Tests for V2 generator stress scenarios.

Tasks:
  8.1  Reversal and sparse-benefit scenarios produce expected true CATE sign
       structure and prevalence.
  8.2  Nonlinear and nuisance-inflation scenarios generate nonlinear signal with
       extra features while preserving the truth contract.
  8.3  Heavy-tail revenue and sample/allocation sweeps emit valid CalibrationBundles
       with machine-readable scenario metadata.
  8.4  Difficulty-knob sweep tests: signal-to-noise, sparse-benefit prevalence,
       nuisance dimensionality, and allocation sweeps are reproducible and
       contract-valid.

RED-phase tests. ``pytyche.v2.generate_scenarios`` does not yet exist.
These MUST fail with ImportError.

Design
------
Each scenario function returns a (config, metadata) pair — or a list of
(config, metadata) pairs for sweeps.  The config is a ``V2GeneratorConfig``
ready to pass to ``generate_v2_core()``.  The metadata is a plain dict with
at minimum a ``"scenario_class"`` key and scenario-specific control-knob keys.

Expected imports:

    from pytyche.v2.generate_scenarios import (
        reversal_scenario,
        sparse_benefit_scenario,
        nonlinear_scenario,
        nuisance_inflation_scenario,
        heavy_tail_scenario,
        sample_sweep_scenarios,
        allocation_sweep_scenarios,
        difficulty_sweep_scenarios,
    )

Each non-sweep function has signature::

    def <name>(...keyword knobs..., seed: int = 42) -> tuple[V2GeneratorConfig, dict]

Each sweep function has signature::

    def <name>(...keyword knobs...) -> list[tuple[V2GeneratorConfig, dict]]
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import EXACT, NUMERICAL

from pytyche.v2.contracts import CalibrationBundle
from pytyche.v2.generate_core import V2GeneratorConfig, generate_v2_core

# --- RED-phase import: this module does not exist yet ---
from pytyche.v2.generate_scenarios import (  # type: ignore[import]
    allocation_sweep_scenarios,
    difficulty_sweep_scenarios,
    heavy_tail_scenario,
    nonlinear_scenario,
    nuisance_inflation_scenario,
    reversal_scenario,
    sample_sweep_scenarios,
    sparse_benefit_scenario,
)


# ---------------------------------------------------------------------------
# Task 8.1 — Reversal scenario: both positive and negative CATE regions
# ---------------------------------------------------------------------------


class TestReversalScenario:
    """Reversal scenario produces true CATEs that span both positive and negative regions."""

    @pytest.fixture(scope="class")
    def reversal_result(self) -> tuple[V2GeneratorConfig, dict]:
        return reversal_scenario(n_visitors=2000, seed=42)

    @pytest.fixture(scope="class")
    def reversal_bundle(
        self, reversal_result: tuple[V2GeneratorConfig, dict]
    ) -> CalibrationBundle:
        config, _ = reversal_result
        return generate_v2_core(config)

    def test_reversal_scenario_returns_config_and_metadata(
        self, reversal_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        config, metadata = reversal_result
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(metadata, dict)

    def test_reversal_config_is_valid_v2_config(
        self, reversal_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        config, _ = reversal_result
        assert config.n_visitors > 0
        assert 0.0 < config.assignment.treatment_allocation < 1.0

    def test_reversal_bundle_is_calibration_bundle(
        self, reversal_bundle: CalibrationBundle
    ) -> None:
        assert isinstance(reversal_bundle, CalibrationBundle)

    def test_reversal_true_cate_has_positive_values(
        self, reversal_bundle: CalibrationBundle
    ) -> None:
        """Some visitors must have positive true CATE."""
        cate = reversal_bundle.truth.cate_per_visitor.values
        assert np.any(cate > 0), (
            "Reversal scenario must include visitors with positive CATE"
        )

    def test_reversal_true_cate_has_negative_values(
        self, reversal_bundle: CalibrationBundle
    ) -> None:
        """Some visitors must have negative true CATE (the reversal)."""
        cate = reversal_bundle.truth.cate_per_visitor.values
        assert np.any(cate < 0), (
            "Reversal scenario must include visitors with negative CATE (sign reversal)"
        )

    def test_reversal_negative_fraction_is_substantial(
        self, reversal_bundle: CalibrationBundle
    ) -> None:
        """At least 10% of visitors should have negative CATE to constitute a reversal."""
        cate = reversal_bundle.truth.cate_per_visitor.values
        frac_negative = np.mean(cate < 0)
        assert frac_negative >= 0.10, (
            f"Reversal scenario: expected >= 10% negative CATE, got {frac_negative:.1%}"
        )

    def test_reversal_metadata_has_scenario_class(
        self, reversal_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = reversal_result
        assert "scenario_class" in metadata, (
            "Scenario metadata must contain 'scenario_class' key"
        )

    def test_reversal_metadata_scenario_class_is_reversal(
        self, reversal_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = reversal_result
        assert metadata["scenario_class"] == "reversal"

    def test_reversal_decomposition_identity_holds(
        self, reversal_bundle: CalibrationBundle
    ) -> None:
        """effect == mean(cate_per_visitor) even when CATEs span both signs."""
        cate = reversal_bundle.truth.cate_per_visitor.values
        assert abs(reversal_bundle.truth.effect - float(np.mean(cate))) < EXACT


# ---------------------------------------------------------------------------
# Task 8.1 — Sparse-benefit scenario: most visitors near-zero, small pocket large positive
# ---------------------------------------------------------------------------


class TestSparseBenefitScenario:
    """Sparse-benefit scenario produces CATEs where most visitors have near-zero effect."""

    @pytest.fixture(scope="class")
    def sparse_result(self) -> tuple[V2GeneratorConfig, dict]:
        # benefit_prevalence: fraction of visitors with large positive CATE
        return sparse_benefit_scenario(n_visitors=2000, benefit_prevalence=0.15, seed=42)

    @pytest.fixture(scope="class")
    def sparse_bundle(
        self, sparse_result: tuple[V2GeneratorConfig, dict]
    ) -> CalibrationBundle:
        config, _ = sparse_result
        return generate_v2_core(config)

    def test_sparse_benefit_returns_config_and_metadata(
        self, sparse_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        config, metadata = sparse_result
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(metadata, dict)

    def test_sparse_bundle_is_calibration_bundle(
        self, sparse_bundle: CalibrationBundle
    ) -> None:
        assert isinstance(sparse_bundle, CalibrationBundle)

    def test_sparse_benefit_most_visitors_have_near_zero_cate(
        self, sparse_bundle: CalibrationBundle
    ) -> None:
        """More than 70% of visitors should have near-zero CATE."""
        cate = sparse_bundle.truth.cate_per_visitor.values
        cate_range = cate.max() - cate.min()
        near_zero_threshold = 0.05 * cate_range  # within 5% of the total CATE range
        frac_near_zero = np.mean(np.abs(cate) <= near_zero_threshold)
        assert frac_near_zero >= 0.70, (
            f"Sparse-benefit: expected >= 70% near-zero CATE, got {frac_near_zero:.1%}"
        )

    def test_sparse_benefit_some_visitors_have_large_positive_cate(
        self, sparse_bundle: CalibrationBundle
    ) -> None:
        """At least a small pocket of visitors should have clearly positive CATE."""
        cate = sparse_bundle.truth.cate_per_visitor.values
        assert np.any(cate > 0), (
            "Sparse-benefit: must have at least some visitors with positive CATE"
        )

    def test_sparse_benefit_metadata_has_scenario_class(
        self, sparse_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = sparse_result
        assert "scenario_class" in metadata

    def test_sparse_benefit_metadata_scenario_class_is_sparse_benefit(
        self, sparse_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = sparse_result
        assert metadata["scenario_class"] == "sparse_benefit"

    def test_sparse_benefit_metadata_includes_configured_prevalence(
        self, sparse_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        """Metadata must record the configured benefit_prevalence."""
        _, metadata = sparse_result
        assert "benefit_prevalence" in metadata, (
            "Sparse-benefit metadata must include 'benefit_prevalence' key"
        )
        assert abs(metadata["benefit_prevalence"] - 0.15) < NUMERICAL

    def test_sparse_benefit_prevalence_reflected_in_positive_cate_fraction(
        self, sparse_bundle: CalibrationBundle, sparse_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        """Fraction of visitors with positive CATE should be approximately the configured prevalence."""
        cate = sparse_bundle.truth.cate_per_visitor.values
        _, metadata = sparse_result
        configured_prevalence = metadata["benefit_prevalence"]
        actual_positive_frac = float(np.mean(cate > 0))
        # Allow ±10pp tolerance for finite sample variation
        assert abs(actual_positive_frac - configured_prevalence) < 0.10, (
            f"Sparse-benefit: configured prevalence={configured_prevalence:.2f}, "
            f"actual positive fraction={actual_positive_frac:.2f}"
        )

    def test_sparse_benefit_effect_equals_mean_cate(
        self, sparse_bundle: CalibrationBundle
    ) -> None:
        cate = sparse_bundle.truth.cate_per_visitor.values
        assert abs(sparse_bundle.truth.effect - float(np.mean(cate))) < EXACT


# ---------------------------------------------------------------------------
# Task 8.2 — Nonlinear scenario: CATE varies nonlinearly with features
# ---------------------------------------------------------------------------


class TestNonlinearScenario:
    """Nonlinear scenario produces CATE that depends nonlinearly on covariates."""

    @pytest.fixture(scope="class")
    def nonlinear_result(self) -> tuple[V2GeneratorConfig, dict]:
        return nonlinear_scenario(n_visitors=2000, seed=42)

    @pytest.fixture(scope="class")
    def nonlinear_bundle(
        self, nonlinear_result: tuple[V2GeneratorConfig, dict]
    ) -> CalibrationBundle:
        config, _ = nonlinear_result
        return generate_v2_core(config)

    def test_nonlinear_scenario_returns_config_and_metadata(
        self, nonlinear_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        config, metadata = nonlinear_result
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(metadata, dict)

    def test_nonlinear_bundle_is_calibration_bundle(
        self, nonlinear_bundle: CalibrationBundle
    ) -> None:
        assert isinstance(nonlinear_bundle, CalibrationBundle)

    def test_nonlinear_cate_is_not_constant(
        self, nonlinear_bundle: CalibrationBundle
    ) -> None:
        """Nonlinear scenario must produce heterogeneous CATEs — not a constant."""
        cate = nonlinear_bundle.truth.cate_per_visitor.values
        assert cate.std() > 0, (
            "Nonlinear scenario must produce varying CATE across visitors"
        )

    def test_nonlinear_cate_has_nonzero_variance(
        self, nonlinear_bundle: CalibrationBundle
    ) -> None:
        """CATE variance must be meaningfully large (not near-zero from numeric noise)."""
        cate = nonlinear_bundle.truth.cate_per_visitor.values
        cate_range = cate.max() - cate.min()
        assert cate_range > 0.01, (
            f"Nonlinear scenario: CATE range {cate_range:.4f} too small — "
            "surface may be degenerate"
        )

    def test_nonlinear_metadata_scenario_class_is_nonlinear(
        self, nonlinear_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = nonlinear_result
        assert metadata.get("scenario_class") == "nonlinear"

    def test_nonlinear_metadata_includes_surface_description(
        self, nonlinear_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        """Metadata must describe the nonlinear surface form."""
        _, metadata = nonlinear_result
        assert "surface_type" in metadata, (
            "Nonlinear scenario metadata must include 'surface_type' key"
        )

    def test_nonlinear_truth_contract_holds(
        self, nonlinear_bundle: CalibrationBundle
    ) -> None:
        """Truth contract: effect == mean(cate_per_visitor)."""
        cate = nonlinear_bundle.truth.cate_per_visitor.values
        assert abs(nonlinear_bundle.truth.effect - float(np.mean(cate))) < EXACT

    def test_nonlinear_cate_alignment_length_matches_total_visitors(
        self, nonlinear_bundle: CalibrationBundle
    ) -> None:
        """cate_per_visitor length must match total observed visitor rows."""
        total_visitors = sum(
            v.n_visitors for v in nonlinear_bundle.observed.variants
        )
        assert nonlinear_bundle.truth.cate_per_visitor.n_visitors == total_visitors


# ---------------------------------------------------------------------------
# Task 8.2 — Nuisance inflation scenario: extra uncorrelated features don't change truth
# ---------------------------------------------------------------------------


class TestNuisanceInflationScenario:
    """Nuisance-inflation scenario adds extra zero-effect features while preserving truth."""

    @pytest.fixture(scope="class")
    def base_result(self) -> tuple[V2GeneratorConfig, dict]:
        """Baseline scenario with no nuisance features."""
        return nuisance_inflation_scenario(n_visitors=1000, n_nuisance=0, seed=42)

    @pytest.fixture(scope="class")
    def inflated_result(self) -> tuple[V2GeneratorConfig, dict]:
        """Inflated scenario with 10 nuisance features added."""
        return nuisance_inflation_scenario(n_visitors=1000, n_nuisance=10, seed=42)

    @pytest.fixture(scope="class")
    def base_bundle(
        self, base_result: tuple[V2GeneratorConfig, dict]
    ) -> CalibrationBundle:
        config, _ = base_result
        return generate_v2_core(config)

    @pytest.fixture(scope="class")
    def inflated_bundle(
        self, inflated_result: tuple[V2GeneratorConfig, dict]
    ) -> CalibrationBundle:
        config, _ = inflated_result
        return generate_v2_core(config)

    def test_nuisance_inflation_returns_config_and_metadata(
        self, inflated_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        config, metadata = inflated_result
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(metadata, dict)

    def test_nuisance_inflated_bundle_is_calibration_bundle(
        self, inflated_bundle: CalibrationBundle
    ) -> None:
        assert isinstance(inflated_bundle, CalibrationBundle)

    def test_nuisance_columns_appear_in_observed_data(
        self, inflated_bundle: CalibrationBundle, inflated_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        """The nuisance feature columns must appear in observed visitor DataFrames."""
        _, metadata = inflated_result
        n_nuisance = metadata["n_nuisance"]
        assert n_nuisance == 10

        for variant in inflated_bundle.observed.variants:
            cols = set(variant.visitors.columns)
            # At least n_nuisance extra columns beyond the standard schema
            from pytyche.v2.contracts import VISITOR_SCHEMA
            schema_cols = set(VISITOR_SCHEMA.keys())
            extra_cols = cols - schema_cols
            assert len(extra_cols) >= n_nuisance, (
                f"Expected at least {n_nuisance} nuisance columns in observed data, "
                f"got {len(extra_cols)} extra columns: {sorted(extra_cols)}"
            )

    def test_nuisance_inflation_metadata_has_scenario_class(
        self, inflated_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = inflated_result
        assert metadata.get("scenario_class") == "nuisance_inflation"

    def test_nuisance_inflation_metadata_includes_n_nuisance(
        self, inflated_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = inflated_result
        assert "n_nuisance" in metadata

    def test_nuisance_inflation_truth_contract_holds(
        self, inflated_bundle: CalibrationBundle
    ) -> None:
        """Truth contract must hold even with nuisance features present."""
        cate = inflated_bundle.truth.cate_per_visitor.values
        assert abs(inflated_bundle.truth.effect - float(np.mean(cate))) < EXACT

    def test_nuisance_columns_do_not_affect_true_cate(
        self,
        base_bundle: CalibrationBundle,
        inflated_bundle: CalibrationBundle,
    ) -> None:
        """Population-level truth effect is the same with and without nuisance features.

        Both scenarios are constructed with the same causal signal and seed,
        so their population effects should match within numerical tolerance.
        """
        base_effect = base_bundle.truth.effect
        inflated_effect = inflated_bundle.truth.effect
        assert abs(base_effect - inflated_effect) < NUMERICAL, (
            f"Nuisance features changed truth effect: base={base_effect:.6f}, "
            f"inflated={inflated_effect:.6f}"
        )


# ---------------------------------------------------------------------------
# Task 8.3 — Heavy-tail scenario: high-variance revenue for converters
# ---------------------------------------------------------------------------


class TestHeavyTailScenario:
    """Heavy-tail scenario produces high-variance positive revenue for converters."""

    @pytest.fixture(scope="class")
    def heavy_tail_result(self) -> tuple[V2GeneratorConfig, dict]:
        return heavy_tail_scenario(n_visitors=2000, seed=42)

    @pytest.fixture(scope="class")
    def heavy_tail_bundle(
        self, heavy_tail_result: tuple[V2GeneratorConfig, dict]
    ) -> CalibrationBundle:
        config, _ = heavy_tail_result
        return generate_v2_core(config)

    def test_heavy_tail_returns_config_and_metadata(
        self, heavy_tail_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        config, metadata = heavy_tail_result
        assert isinstance(config, V2GeneratorConfig)
        assert isinstance(metadata, dict)

    def test_heavy_tail_bundle_is_calibration_bundle(
        self, heavy_tail_bundle: CalibrationBundle
    ) -> None:
        assert isinstance(heavy_tail_bundle, CalibrationBundle)

    def test_heavy_tail_uses_revenue_per_visitor_metric(
        self, heavy_tail_bundle: CalibrationBundle
    ) -> None:
        """Heavy-tail revenue stress must be a hurdle metric."""
        assert heavy_tail_bundle.observed.metric == "revenue_per_visitor", (
            "Heavy-tail scenario must use 'revenue_per_visitor' metric"
        )

    def test_heavy_tail_truth_has_both_components(
        self, heavy_tail_bundle: CalibrationBundle
    ) -> None:
        """Hurdle metric truth must include both conv_effect and aov_effect."""
        components = heavy_tail_bundle.truth.effect_components
        assert "conv_effect" in components
        assert "aov_effect" in components

    def test_heavy_tail_truth_decomposition_identity(
        self, heavy_tail_bundle: CalibrationBundle
    ) -> None:
        """effect == conv_effect + aov_effect within EXACT tolerance."""
        components = heavy_tail_bundle.truth.effect_components
        total = components["conv_effect"] + components["aov_effect"]
        assert abs(heavy_tail_bundle.truth.effect - total) < EXACT

    def test_heavy_tail_truth_effect_equals_mean_cate(
        self, heavy_tail_bundle: CalibrationBundle
    ) -> None:
        cate = heavy_tail_bundle.truth.cate_per_visitor.values
        assert abs(heavy_tail_bundle.truth.effect - float(np.mean(cate))) < EXACT

    def test_heavy_tail_metadata_scenario_class_is_heavy_tail(
        self, heavy_tail_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        _, metadata = heavy_tail_result
        assert metadata.get("scenario_class") == "heavy_tail"

    def test_heavy_tail_metadata_includes_tail_parameter(
        self, heavy_tail_result: tuple[V2GeneratorConfig, dict]
    ) -> None:
        """Metadata must expose the tail-heaviness control knob."""
        _, metadata = heavy_tail_result
        assert "tail_shape" in metadata or "severity_sigma" in metadata, (
            "Heavy-tail metadata must include a tail parameter key "
            "('tail_shape' or 'severity_sigma')"
        )

    def test_heavy_tail_cate_alignment_holds(
        self, heavy_tail_bundle: CalibrationBundle
    ) -> None:
        """cate_per_visitor must be aligned with total observed rows."""
        total_visitors = sum(
            v.n_visitors for v in heavy_tail_bundle.observed.variants
        )
        assert heavy_tail_bundle.truth.cate_per_visitor.n_visitors == total_visitors


# ---------------------------------------------------------------------------
# Task 8.3 — Sample sweep: varying n_visitors produces valid bundles
# ---------------------------------------------------------------------------


class TestSampleSweepScenarios:
    """sample_sweep_scenarios returns valid bundles across a grid of visitor counts."""

    @pytest.fixture(scope="class")
    def sweep_results(self) -> list[tuple[V2GeneratorConfig, dict]]:
        return sample_sweep_scenarios(
            n_visitors_grid=[500, 1000, 2000],
            base_seed=42,
        )

    def test_sample_sweep_returns_list(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        assert isinstance(sweep_results, list)
        assert len(sweep_results) == 3

    def test_sample_sweep_each_item_is_config_metadata_pair(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for config, metadata in sweep_results:
            assert isinstance(config, V2GeneratorConfig)
            assert isinstance(metadata, dict)

    def test_sample_sweep_n_visitors_matches_grid(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each config's n_visitors must match the corresponding grid value."""
        expected_n_visitors = [500, 1000, 2000]
        for (config, _), expected in zip(sweep_results, expected_n_visitors):
            assert config.n_visitors == expected

    def test_sample_sweep_each_config_generates_valid_bundle(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for config, _ in sweep_results:
            bundle = generate_v2_core(config)
            assert isinstance(bundle, CalibrationBundle)

    def test_sample_sweep_bundles_have_correct_visitor_counts(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Total visitors across both arms must match each config's n_visitors."""
        for config, _ in sweep_results:
            bundle = generate_v2_core(config)
            total = sum(v.n_visitors for v in bundle.observed.variants)
            assert total == config.n_visitors

    def test_sample_sweep_metadata_includes_n_visitors(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for config, metadata in sweep_results:
            assert "n_visitors" in metadata
            assert metadata["n_visitors"] == config.n_visitors

    def test_sample_sweep_metadata_scenario_class_is_sample_sweep(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for _, metadata in sweep_results:
            assert metadata.get("scenario_class") == "sample_sweep"

    def test_sample_sweep_runs_are_reproducible_by_seed(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Generating from the same config twice produces identical bundles."""
        config, _ = sweep_results[0]
        bundle_a = generate_v2_core(config)
        bundle_b = generate_v2_core(config)
        cate_a = bundle_a.truth.cate_per_visitor.values
        cate_b = bundle_b.truth.cate_per_visitor.values
        np.testing.assert_array_equal(cate_a, cate_b)

    def test_sample_sweep_metadata_includes_seed(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each run's metadata must include the seed used."""
        for _, metadata in sweep_results:
            assert "seed" in metadata


# ---------------------------------------------------------------------------
# Task 8.3 — Allocation sweep: varying treatment_allocation produces valid bundles
# ---------------------------------------------------------------------------


class TestAllocationSweepScenarios:
    """allocation_sweep_scenarios returns valid bundles across a grid of allocations."""

    @pytest.fixture(scope="class")
    def sweep_results(self) -> list[tuple[V2GeneratorConfig, dict]]:
        return allocation_sweep_scenarios(
            allocation_grid=[0.2, 0.5, 0.8],
            n_visitors=1000,
            base_seed=42,
        )

    def test_allocation_sweep_returns_list(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        assert isinstance(sweep_results, list)
        assert len(sweep_results) == 3

    def test_allocation_sweep_each_item_is_config_metadata_pair(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for config, metadata in sweep_results:
            assert isinstance(config, V2GeneratorConfig)
            assert isinstance(metadata, dict)

    def test_allocation_sweep_treatment_allocation_matches_grid(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each config's treatment_allocation must match the corresponding grid value."""
        expected_allocations = [0.2, 0.5, 0.8]
        for (config, _), expected in zip(sweep_results, expected_allocations):
            assert abs(config.assignment.treatment_allocation - expected) < NUMERICAL

    def test_allocation_sweep_each_config_generates_valid_bundle(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for config, _ in sweep_results:
            bundle = generate_v2_core(config)
            assert isinstance(bundle, CalibrationBundle)

    def test_allocation_sweep_treatment_arm_size_scales_with_allocation(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Higher treatment_allocation -> more treatment visitors (proportionally)."""
        for config, metadata in sweep_results:
            bundle = generate_v2_core(config)
            treatment_variant = next(
                v for v in bundle.observed.variants if v.name == "treatment"
            )
            actual_alloc = treatment_variant.n_visitors / config.n_visitors
            expected_alloc = config.assignment.treatment_allocation
            # Allow ±5% for random binomial variation
            assert abs(actual_alloc - expected_alloc) < 0.05, (
                f"Allocation {expected_alloc:.2f}: actual arm fraction "
                f"{actual_alloc:.2f} outside ±5% tolerance"
            )

    def test_allocation_sweep_metadata_includes_treatment_allocation(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for config, metadata in sweep_results:
            assert "treatment_allocation" in metadata
            assert abs(
                metadata["treatment_allocation"] - config.assignment.treatment_allocation
            ) < NUMERICAL

    def test_allocation_sweep_metadata_scenario_class_is_allocation_sweep(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for _, metadata in sweep_results:
            assert metadata.get("scenario_class") == "allocation_sweep"

    def test_allocation_sweep_bundles_have_correct_total_visitors(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Total visitors across arms must match n_visitors in each config."""
        for config, _ in sweep_results:
            bundle = generate_v2_core(config)
            total = sum(v.n_visitors for v in bundle.observed.variants)
            assert total == config.n_visitors

    def test_allocation_sweep_truth_contract_holds_across_allocations(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Truth contract: effect == mean(cate_per_visitor) regardless of allocation."""
        for config, _ in sweep_results:
            bundle = generate_v2_core(config)
            cate = bundle.truth.cate_per_visitor.values
            assert abs(bundle.truth.effect - float(np.mean(cate))) < EXACT

    def test_allocation_sweep_metadata_includes_seed(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each run's metadata must include the seed used."""
        for _, metadata in sweep_results:
            assert "seed" in metadata


# ---------------------------------------------------------------------------
# Task 8.4 — Difficulty sweep: parameterized sweep over control knobs
# ---------------------------------------------------------------------------


class TestDifficultySweepScenarios:
    """difficulty_sweep_scenarios covers signal-to-noise, sparsity, nuisance dims, allocation."""

    @pytest.fixture(scope="class")
    def sweep_results(self) -> list[tuple[V2GeneratorConfig, dict]]:
        return difficulty_sweep_scenarios(
            snr_levels=[0.5, 1.0, 2.0],
            prevalence_levels=[0.1, 0.3],
            nuisance_dims=[0, 5],
            allocation_levels=[0.3, 0.5],
            n_visitors=500,
            base_seed=42,
        )

    def test_difficulty_sweep_returns_list(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Sweep must return a non-empty list."""
        assert isinstance(sweep_results, list)
        assert len(sweep_results) > 0

    def test_difficulty_sweep_length_is_full_product(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Length must equal the product of all sweep dimensions: 3*2*2*2 = 24."""
        assert len(sweep_results) == 3 * 2 * 2 * 2

    def test_difficulty_sweep_each_item_is_config_metadata_pair(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for config, metadata in sweep_results:
            assert isinstance(config, V2GeneratorConfig)
            assert isinstance(metadata, dict)

    def test_difficulty_sweep_all_configs_generate_valid_bundles(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Every config in the sweep must produce a valid CalibrationBundle."""
        for config, _ in sweep_results:
            bundle = generate_v2_core(config)
            assert isinstance(bundle, CalibrationBundle)

    def test_difficulty_sweep_metadata_has_scenario_class(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for _, metadata in sweep_results:
            assert "scenario_class" in metadata

    def test_difficulty_sweep_metadata_includes_snr(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each run metadata must record the signal-to-noise level."""
        for _, metadata in sweep_results:
            assert "snr" in metadata, (
                "Difficulty sweep metadata must include 'snr' key"
            )

    def test_difficulty_sweep_metadata_includes_prevalence(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each run metadata must record the sparse-benefit prevalence."""
        for _, metadata in sweep_results:
            assert "benefit_prevalence" in metadata, (
                "Difficulty sweep metadata must include 'benefit_prevalence' key"
            )

    def test_difficulty_sweep_metadata_includes_n_nuisance(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each run metadata must record the number of nuisance dimensions."""
        for _, metadata in sweep_results:
            assert "n_nuisance" in metadata, (
                "Difficulty sweep metadata must include 'n_nuisance' key"
            )

    def test_difficulty_sweep_metadata_includes_allocation(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each run metadata must record the treatment allocation."""
        for _, metadata in sweep_results:
            assert "treatment_allocation" in metadata, (
                "Difficulty sweep metadata must include 'treatment_allocation' key"
            )

    def test_difficulty_sweep_metadata_includes_seed(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        for _, metadata in sweep_results:
            assert "seed" in metadata

    def test_difficulty_sweep_snr_levels_covered(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """All configured SNR levels must appear in the metadata."""
        snr_seen = {m["snr"] for _, m in sweep_results}
        assert snr_seen == {0.5, 1.0, 2.0}

    def test_difficulty_sweep_prevalence_levels_covered(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """All configured prevalence levels must appear in the metadata."""
        prevalence_seen = {m["benefit_prevalence"] for _, m in sweep_results}
        assert abs(min(prevalence_seen) - 0.1) < NUMERICAL
        assert abs(max(prevalence_seen) - 0.3) < NUMERICAL

    def test_difficulty_sweep_nuisance_dims_covered(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """All configured nuisance dimensions must appear in the metadata."""
        nuisance_seen = {m["n_nuisance"] for _, m in sweep_results}
        assert nuisance_seen == {0, 5}

    def test_difficulty_sweep_allocation_levels_covered(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """All configured allocation levels must appear in the metadata."""
        alloc_seen = {round(m["treatment_allocation"], 6) for _, m in sweep_results}
        assert any(abs(a - 0.3) < NUMERICAL for a in alloc_seen)
        assert any(abs(a - 0.5) < NUMERICAL for a in alloc_seen)

    def test_difficulty_sweep_all_seeds_unique(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Each run in the sweep uses a unique seed for independent comparison."""
        seeds = [m["seed"] for _, m in sweep_results]
        assert len(seeds) == len(set(seeds)), (
            "All difficulty sweep runs must use unique seeds"
        )

    def test_difficulty_sweep_truth_contract_holds_for_all_runs(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Truth contract: effect == mean(cate_per_visitor) for every run."""
        for config, _ in sweep_results:
            bundle = generate_v2_core(config)
            cate = bundle.truth.cate_per_visitor.values
            assert abs(bundle.truth.effect - float(np.mean(cate))) < EXACT

    def test_difficulty_sweep_reproducibility_by_seed(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Same config generates identical bundle when called twice."""
        config, _ = sweep_results[0]
        bundle_a = generate_v2_core(config)
        bundle_b = generate_v2_core(config)
        np.testing.assert_array_equal(
            bundle_a.truth.cate_per_visitor.values,
            bundle_b.truth.cate_per_visitor.values,
        )

    def test_difficulty_sweep_different_seeds_differ(
        self, sweep_results: list[tuple[V2GeneratorConfig, dict]]
    ) -> None:
        """Configs with different seeds produce different CATE arrays."""
        # Take two runs that differ in seed (they all differ, per previous test)
        config_a, _ = sweep_results[0]
        config_b, _ = sweep_results[1]
        bundle_a = generate_v2_core(config_a)
        bundle_b = generate_v2_core(config_b)
        # CATEs should not be identical (extremely unlikely given different seeds)
        cate_a = bundle_a.truth.cate_per_visitor.values
        cate_b = bundle_b.truth.cate_per_visitor.values
        # They may differ in length too (different n_visitors or n_nuisance doesn't affect
        # cate length, but different configs might). Check if same length first.
        if len(cate_a) == len(cate_b):
            assert not np.array_equal(cate_a, cate_b), (
                "Runs with different seeds must produce different CATE arrays"
            )
