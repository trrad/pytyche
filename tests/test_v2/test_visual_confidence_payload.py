"""Tests for the visual confidence payload builder.

Tasks:
  10.1  Invariant tests: build_visual_confidence_payload() returns correct
        pass/fail for boundary, alignment, decomposition identity,
        effect = mean(CATE), and cross-arm visitor_id uniqueness checks.
  10.2  Payload summary tests: truth_summary, data_summary, and recovery
        comparison values match expected computations for known bundles.
  10.3  Bootstrap SE tests: bootstrap SE bands on empirical lift are finite,
        reproducible given same bootstrap_seed, different with different seed;
        default n_bootstrap=200.

RED-phase tests.  ``pytyche.v2.visual_confidence`` does not yet exist.
These MUST fail with ImportError — not test logic errors.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.conftest import EXACT, TIGHT

from pytyche.v2.generate_core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    V2GeneratorConfig,
    generate_v2_core,
)
from pytyche.v2.contracts import CalibrationBundle

# The module under test — does not exist yet.  All tests MUST fail with
# ImportError until visual_confidence.py is created.
from pytyche.v2.visual_confidence import (  # type: ignore[import]
    VisualConfidencePayload,
    build_visual_confidence_payload,
)


# ---------------------------------------------------------------------------
# Shared fixtures — generate known bundles once per module
# ---------------------------------------------------------------------------


def _make_binary_config(seed: int = 42, n_visitors: int = 800) -> V2GeneratorConfig:
    """V2 config for a binary (conversion_rate) experiment with known surfaces."""
    return V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=CopulaConfig(
            features=(FeatureSpec(name="x", kind="continuous"),),
            correlation=np.eye(1),
        ),
        metric_mode=MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.20)),
            p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.25)),
        ),
        assignment=AssignmentConfig(treatment_allocation=0.5),
        seed=seed,
        experiment_id="vc-test-binary",
    )


def _make_hurdle_config(seed: int = 42, n_visitors: int = 800) -> V2GeneratorConfig:
    """V2 config for a hurdle (revenue_per_visitor) experiment with known surfaces."""
    return V2GeneratorConfig(
        n_visitors=n_visitors,
        feature_sampler=CopulaConfig(
            features=(FeatureSpec(name="x", kind="continuous"),),
            correlation=np.eye(1),
        ),
        metric_mode=MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.20)),
            p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.25)),
            m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 50.0)),
            m1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 60.0)),
            sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
            sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
        ),
        assignment=AssignmentConfig(treatment_allocation=0.5),
        seed=seed,
        experiment_id="vc-test-hurdle",
    )


@pytest.fixture(scope="module")
def binary_bundle() -> CalibrationBundle:
    """A valid binary CalibrationBundle generated with a known config."""
    return generate_v2_core(_make_binary_config())


@pytest.fixture(scope="module")
def hurdle_bundle() -> CalibrationBundle:
    """A valid hurdle CalibrationBundle generated with a known config."""
    return generate_v2_core(_make_hurdle_config())


@pytest.fixture(scope="module")
def binary_payload(binary_bundle: CalibrationBundle) -> VisualConfidencePayload:
    """Binary payload built with a fixed bootstrap seed."""
    return build_visual_confidence_payload(binary_bundle, bootstrap_seed=7)


@pytest.fixture(scope="module")
def hurdle_payload(hurdle_bundle: CalibrationBundle) -> VisualConfidencePayload:
    """Hurdle payload built with a fixed bootstrap seed."""
    return build_visual_confidence_payload(hurdle_bundle, bootstrap_seed=7)


# ---------------------------------------------------------------------------
# Task 10.1 — Invariant checks: expected keys exist
# ---------------------------------------------------------------------------


class TestInvariantKeys:
    """payload.invariants contains all required check names."""

    REQUIRED_INVARIANT_NAMES = {
        "observed_truth_boundary",
        "cate_alignment",
        "decomposition_identity",
        "effect_equals_mean_cate",
        "cross_arm_visitor_id_uniqueness",
    }

    def test_binary_payload_has_all_invariant_keys(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        missing = self.REQUIRED_INVARIANT_NAMES - set(binary_payload.invariants.keys())
        assert not missing, f"Missing invariant keys: {sorted(missing)}"

    def test_hurdle_payload_has_all_invariant_keys(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        missing = self.REQUIRED_INVARIANT_NAMES - set(hurdle_payload.invariants.keys())
        assert not missing, f"Missing invariant keys: {sorted(missing)}"

    def test_invariants_values_are_bool(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        for name, value in binary_payload.invariants.items():
            assert isinstance(value, bool), (
                f"invariants[{name!r}] should be bool, got {type(value).__name__}"
            )


# ---------------------------------------------------------------------------
# Task 10.1 — Invariant checks: all pass for a valid bundle
# ---------------------------------------------------------------------------


class TestInvariantsPassForValidBundle:
    """All invariant checks are True for a correctly generated bundle."""

    def test_binary_observed_truth_boundary_passes(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert binary_payload.invariants["observed_truth_boundary"] is True

    def test_binary_cate_alignment_passes(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert binary_payload.invariants["cate_alignment"] is True

    def test_binary_decomposition_identity_passes(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        # For binary metrics, decomposition_identity is trivially satisfied
        # (single component equals total effect).
        assert binary_payload.invariants["decomposition_identity"] is True

    def test_binary_effect_equals_mean_cate_passes(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert binary_payload.invariants["effect_equals_mean_cate"] is True

    def test_binary_cross_arm_visitor_id_uniqueness_passes(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert binary_payload.invariants["cross_arm_visitor_id_uniqueness"] is True

    def test_hurdle_observed_truth_boundary_passes(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert hurdle_payload.invariants["observed_truth_boundary"] is True

    def test_hurdle_cate_alignment_passes(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert hurdle_payload.invariants["cate_alignment"] is True

    def test_hurdle_decomposition_identity_passes(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert hurdle_payload.invariants["decomposition_identity"] is True

    def test_hurdle_effect_equals_mean_cate_passes(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert hurdle_payload.invariants["effect_equals_mean_cate"] is True

    def test_hurdle_cross_arm_visitor_id_uniqueness_passes(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert hurdle_payload.invariants["cross_arm_visitor_id_uniqueness"] is True


# ---------------------------------------------------------------------------
# Task 10.1 — Payload is a frozen dataclass
# ---------------------------------------------------------------------------


class TestPayloadIsImmutable:
    """VisualConfidencePayload is a frozen dataclass — mutation raises."""

    def test_payload_is_frozen(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        with pytest.raises((TypeError, AttributeError)):
            binary_payload.invariants = {}  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Task 10.2 — truth_summary section
# ---------------------------------------------------------------------------


class TestTruthSummary:
    """payload.truth_summary values match bundle.truth fields."""

    def test_binary_truth_summary_effect_matches_bundle(
        self, binary_bundle: CalibrationBundle, binary_payload: VisualConfidencePayload
    ) -> None:
        assert abs(
            binary_payload.truth_summary["effect"] - binary_bundle.truth.effect
        ) < EXACT

    def test_hurdle_truth_summary_effect_matches_bundle(
        self, hurdle_bundle: CalibrationBundle, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert abs(
            hurdle_payload.truth_summary["effect"] - hurdle_bundle.truth.effect
        ) < EXACT

    def test_binary_truth_summary_effect_components_matches_bundle(
        self, binary_bundle: CalibrationBundle, binary_payload: VisualConfidencePayload
    ) -> None:
        assert (
            binary_payload.truth_summary["effect_components"]
            == binary_bundle.truth.effect_components
        )

    def test_hurdle_truth_summary_effect_components_matches_bundle(
        self, hurdle_bundle: CalibrationBundle, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert (
            hurdle_payload.truth_summary["effect_components"]
            == hurdle_bundle.truth.effect_components
        )

    def test_binary_truth_summary_has_cate_stats(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        """truth_summary contains per-visitor CATE aggregate stats."""
        ts = binary_payload.truth_summary
        assert "cate_mean" in ts or "cate_stats" in ts, (
            "truth_summary should contain CATE statistics "
            "(cate_mean or cate_stats key)"
        )

    def test_hurdle_truth_summary_has_cate_stats(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        ts = hurdle_payload.truth_summary
        assert "cate_mean" in ts or "cate_stats" in ts, (
            "truth_summary should contain CATE statistics "
            "(cate_mean or cate_stats key)"
        )


# ---------------------------------------------------------------------------
# Task 10.2 — data_summary section
# ---------------------------------------------------------------------------


class TestDataSummary:
    """payload.data_summary contains per-variant visitor stats."""

    def test_binary_data_summary_has_per_variant_entries(
        self, binary_bundle: CalibrationBundle, binary_payload: VisualConfidencePayload
    ) -> None:
        """data_summary contains an entry for each variant."""
        variant_names = {v.name for v in binary_bundle.observed.variants}
        for name in variant_names:
            assert name in binary_payload.data_summary, (
                f"data_summary missing entry for variant {name!r}"
            )

    def test_hurdle_data_summary_has_per_variant_entries(
        self, hurdle_bundle: CalibrationBundle, hurdle_payload: VisualConfidencePayload
    ) -> None:
        variant_names = {v.name for v in hurdle_bundle.observed.variants}
        for name in variant_names:
            assert name in hurdle_payload.data_summary, (
                f"data_summary missing entry for variant {name!r}"
            )

    def test_binary_data_summary_visitor_counts_match_bundle(
        self, binary_bundle: CalibrationBundle, binary_payload: VisualConfidencePayload
    ) -> None:
        """Visitor counts in data_summary match VariantData.n_visitors."""
        for variant in binary_bundle.observed.variants:
            entry = binary_payload.data_summary[variant.name]
            assert entry["n_visitors"] == variant.n_visitors, (
                f"Variant {variant.name!r}: data_summary n_visitors "
                f"{entry['n_visitors']} != bundle n_visitors {variant.n_visitors}"
            )

    def test_hurdle_data_summary_visitor_counts_match_bundle(
        self, hurdle_bundle: CalibrationBundle, hurdle_payload: VisualConfidencePayload
    ) -> None:
        for variant in hurdle_bundle.observed.variants:
            entry = hurdle_payload.data_summary[variant.name]
            assert entry["n_visitors"] == variant.n_visitors


# ---------------------------------------------------------------------------
# Task 10.2 — recovery section
# ---------------------------------------------------------------------------


class TestRecoverySection:
    """payload.recovery contains empirical_lift and planted_effect."""

    def test_binary_recovery_has_empirical_lift(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert "empirical_lift" in binary_payload.recovery, (
            "recovery section should contain 'empirical_lift'"
        )

    def test_binary_recovery_has_planted_effect(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert "planted_effect" in binary_payload.recovery, (
            "recovery section should contain 'planted_effect'"
        )

    def test_hurdle_recovery_has_empirical_lift(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert "empirical_lift" in hurdle_payload.recovery

    def test_hurdle_recovery_has_planted_effect(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert "planted_effect" in hurdle_payload.recovery

    def test_binary_recovery_planted_effect_matches_truth(
        self, binary_bundle: CalibrationBundle, binary_payload: VisualConfidencePayload
    ) -> None:
        """Planted effect in recovery matches bundle.truth.effect exactly."""
        assert abs(
            binary_payload.recovery["planted_effect"] - binary_bundle.truth.effect
        ) < EXACT

    def test_hurdle_recovery_planted_effect_matches_truth(
        self, hurdle_bundle: CalibrationBundle, hurdle_payload: VisualConfidencePayload
    ) -> None:
        assert abs(
            hurdle_payload.recovery["planted_effect"] - hurdle_bundle.truth.effect
        ) < EXACT

    def test_hurdle_recovery_has_component_fields(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        """Hurdle recovery includes planted and empirical component fields."""
        expected_keys = {
            "planted_conv_effect",
            "planted_aov_effect",
            "empirical_conv_effect",
            "empirical_aov_effect",
            "empirical_total_effect",
        }
        missing = expected_keys - set(hurdle_payload.recovery.keys())
        assert not missing, f"Missing hurdle component keys: {sorted(missing)}"

    def test_binary_recovery_has_no_component_fields(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        """Binary recovery does NOT include hurdle component fields."""
        component_keys = {
            "planted_conv_effect",
            "planted_aov_effect",
            "empirical_conv_effect",
            "empirical_aov_effect",
            "empirical_total_effect",
        }
        present = component_keys & set(binary_payload.recovery.keys())
        assert not present, f"Binary payload should not have component keys: {sorted(present)}"


# ---------------------------------------------------------------------------
# Task 10.3 — Bootstrap SE: finiteness
# ---------------------------------------------------------------------------


class TestBootstrapSEFiniteness:
    """Bootstrap SE values are finite (not NaN or inf)."""

    def test_binary_bootstrap_se_is_finite(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        se = binary_payload.recovery["bootstrap_se"]
        assert math.isfinite(se), f"bootstrap_se should be finite, got {se}"

    def test_hurdle_bootstrap_se_is_finite(
        self, hurdle_payload: VisualConfidencePayload
    ) -> None:
        se = hurdle_payload.recovery["bootstrap_se"]
        assert math.isfinite(se), f"bootstrap_se should be finite, got {se}"

    def test_binary_bootstrap_se_is_positive(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        se = binary_payload.recovery["bootstrap_se"]
        assert se > 0.0, f"bootstrap_se should be positive, got {se}"


# ---------------------------------------------------------------------------
# Task 10.3 — Bootstrap SE: reproducibility by seed
# ---------------------------------------------------------------------------


class TestBootstrapSEReproducibility:
    """Same bootstrap_seed produces identical SE; different seed produces different SE."""

    def test_binary_same_seed_gives_same_se(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        payload_a = build_visual_confidence_payload(binary_bundle, bootstrap_seed=99)
        payload_b = build_visual_confidence_payload(binary_bundle, bootstrap_seed=99)
        assert payload_a.recovery["bootstrap_se"] == payload_b.recovery["bootstrap_se"]

    def test_hurdle_same_seed_gives_same_se(
        self, hurdle_bundle: CalibrationBundle
    ) -> None:
        payload_a = build_visual_confidence_payload(hurdle_bundle, bootstrap_seed=99)
        payload_b = build_visual_confidence_payload(hurdle_bundle, bootstrap_seed=99)
        assert payload_a.recovery["bootstrap_se"] == payload_b.recovery["bootstrap_se"]

    def test_binary_different_seed_gives_different_se(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        payload_a = build_visual_confidence_payload(binary_bundle, bootstrap_seed=1)
        payload_b = build_visual_confidence_payload(binary_bundle, bootstrap_seed=2)
        assert payload_a.recovery["bootstrap_se"] != payload_b.recovery["bootstrap_se"], (
            "Different bootstrap_seed values should produce different SE values"
        )

    def test_hurdle_different_seed_gives_different_se(
        self, hurdle_bundle: CalibrationBundle
    ) -> None:
        payload_a = build_visual_confidence_payload(hurdle_bundle, bootstrap_seed=1)
        payload_b = build_visual_confidence_payload(hurdle_bundle, bootstrap_seed=2)
        assert payload_a.recovery["bootstrap_se"] != payload_b.recovery["bootstrap_se"]


# ---------------------------------------------------------------------------
# Task 10.3 — Default n_bootstrap is 200
# ---------------------------------------------------------------------------


class TestDefaultNBootstrap:
    """build_visual_confidence_payload defaults to n_bootstrap=200."""

    def test_default_n_bootstrap_produces_valid_payload(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        """Calling without n_bootstrap uses the 200 default and still returns a payload."""
        payload = build_visual_confidence_payload(binary_bundle, bootstrap_seed=42)
        # If default is wrong, the function would either error or return bad SE.
        se = payload.recovery["bootstrap_se"]
        assert math.isfinite(se) and se > 0.0

    def test_explicit_200_matches_default(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        """Explicitly passing n_bootstrap=200 gives the same result as the default."""
        payload_default = build_visual_confidence_payload(
            binary_bundle, bootstrap_seed=123
        )
        payload_explicit = build_visual_confidence_payload(
            binary_bundle, bootstrap_seed=123, n_bootstrap=200
        )
        assert (
            payload_default.recovery["bootstrap_se"]
            == payload_explicit.recovery["bootstrap_se"]
        )

    def test_different_n_bootstrap_changes_se(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        """A substantially different n_bootstrap can produce a different SE value.

        This test uses a very small n_bootstrap (5) to ensure the SE differs from
        the default 200 due to different resampling granularity.  It is possible
        (though unlikely) that SE coincides by chance; seed 7 is chosen to avoid
        this.
        """
        payload_default = build_visual_confidence_payload(
            binary_bundle, bootstrap_seed=7
        )
        payload_small = build_visual_confidence_payload(
            binary_bundle, bootstrap_seed=7, n_bootstrap=5
        )
        # With only 5 bootstrap resamples vs 200, SE values are almost certainly
        # different.  We assert inequality, not a particular direction.
        assert (
            payload_default.recovery["bootstrap_se"]
            != payload_small.recovery["bootstrap_se"]
        ), (
            "n_bootstrap=5 and n_bootstrap=200 should produce different SE values "
            "for the same seed (with overwhelming probability)"
        )


# ---------------------------------------------------------------------------
# Task 10.4 — Payload schema tests
# ---------------------------------------------------------------------------


class TestPayloadSchema:
    """VisualConfidencePayload is a frozen dataclass with 4 required fields."""

    def test_payload_is_frozen_raises_on_mutation(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        """Mutating any field of a frozen dataclass raises TypeError or AttributeError."""
        with pytest.raises((TypeError, AttributeError)):
            binary_payload.invariants = {}  # type: ignore[misc]

    def test_payload_has_invariants_field(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert hasattr(binary_payload, "invariants")

    def test_payload_has_truth_summary_field(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert hasattr(binary_payload, "truth_summary")

    def test_payload_has_data_summary_field(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert hasattr(binary_payload, "data_summary")

    def test_payload_has_recovery_field(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert hasattr(binary_payload, "recovery")

    def test_all_fields_are_dicts(
        self, binary_payload: VisualConfidencePayload
    ) -> None:
        assert isinstance(binary_payload.invariants, dict)
        assert isinstance(binary_payload.truth_summary, dict)
        assert isinstance(binary_payload.data_summary, dict)
        assert isinstance(binary_payload.recovery, dict)

    def test_omitting_invariants_raises_type_error(self) -> None:
        """Omitting a required field raises TypeError."""
        with pytest.raises(TypeError):
            VisualConfidencePayload(  # type: ignore[call-arg]
                truth_summary={},
                data_summary={},
                recovery={},
            )

    def test_omitting_truth_summary_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            VisualConfidencePayload(  # type: ignore[call-arg]
                invariants={},
                data_summary={},
                recovery={},
            )

    def test_omitting_data_summary_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            VisualConfidencePayload(  # type: ignore[call-arg]
                invariants={},
                truth_summary={},
                recovery={},
            )

    def test_omitting_recovery_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            VisualConfidencePayload(  # type: ignore[call-arg]
                invariants={},
                truth_summary={},
                data_summary={},
            )


class TestBootstrapGuard:
    """n_bootstrap < 2 raises ValueError."""

    def test_n_bootstrap_zero_raises(self, binary_bundle: CalibrationBundle) -> None:
        with pytest.raises(ValueError, match="n_bootstrap"):
            build_visual_confidence_payload(binary_bundle, bootstrap_seed=42, n_bootstrap=0)

    def test_n_bootstrap_one_raises(self, binary_bundle: CalibrationBundle) -> None:
        with pytest.raises(ValueError, match="n_bootstrap"):
            build_visual_confidence_payload(binary_bundle, bootstrap_seed=42, n_bootstrap=1)

    def test_n_bootstrap_two_succeeds(self, binary_bundle: CalibrationBundle) -> None:
        payload = build_visual_confidence_payload(binary_bundle, bootstrap_seed=42, n_bootstrap=2)
        assert isinstance(payload, VisualConfidencePayload)
