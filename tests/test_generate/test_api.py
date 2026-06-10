"""Tests for v2 generator.

Pure unit logic — no MCMC, no ML.  Tests verify typed output, schema
compliance, truth correctness, statistical recovery, and determinism.
"""

from __future__ import annotations

import numpy as np
import pytest

from pytyche.contracts import (
    VISITOR_SCHEMA,
    CalibrationBundle,
    CalibrationTruth,
    MetricFamily,
    ObservedExperimentData,
)
from pytyche.generators.api import generate
from pytyche.validation import validate_observed_data
from tests.conftest import RECOVERY, TIGHT

# ---------------------------------------------------------------------------
# Scenario configs (module-level, reused across test classes)
# ---------------------------------------------------------------------------

BINARY_SEGMENTS = {
    "high": {"pct": 0.6, "base_conv": 0.10, "treatment_effect": 0.03},
    "low": {"pct": 0.4, "base_conv": 0.05, "treatment_effect": 0.01},
}

RPV_SEGMENTS = {
    "new_visitor": {
        "pct": 0.55,
        "base_conv": 0.08,
        "treatment_effect": 0.02,
        "aov_mu": 3.8,
        "aov_sigma": 0.5,
        "treatment_aov_mu_shift": 0.1,
    },
    "returning": {
        "pct": 0.30,
        "base_conv": 0.12,
        "treatment_effect": -0.01,
        "aov_mu": 4.2,
        "aov_sigma": 0.4,
        "treatment_aov_mu_shift": 0.0,
    },
    "lapsed": {
        "pct": 0.15,
        "base_conv": 0.03,
        "treatment_effect": 0.005,
        "aov_mu": 3.5,
        "aov_sigma": 0.6,
        "treatment_aov_mu_shift": 0.0,
    },
}


# ---------------------------------------------------------------------------
# Binary metric tests
# ---------------------------------------------------------------------------


class TestGenerateBinary:
    """Tests for conversion_rate metric generation."""

    @pytest.fixture(scope="class")
    def bundle(self) -> CalibrationBundle:
        return generate(
            n_visitors=10_000,
            segments=BINARY_SEGMENTS,
            metric="conversion_rate",
            seed=42,
        )

    def test_returns_calibration_bundle(self, bundle: CalibrationBundle):
        assert isinstance(bundle, CalibrationBundle)

    def test_observed_type(self, bundle: CalibrationBundle):
        assert isinstance(bundle.observed, ObservedExperimentData)

    def test_truth_type(self, bundle: CalibrationBundle):
        assert isinstance(bundle.truth, CalibrationTruth)

    def test_unpackable(self, bundle: CalibrationBundle):
        observed, truth = bundle
        assert isinstance(observed, ObservedExperimentData)
        assert isinstance(truth, CalibrationTruth)

    def test_experiment_id(self, bundle: CalibrationBundle):
        assert bundle.observed.experiment_id == "sim-exp"

    def test_metric(self, bundle: CalibrationBundle):
        assert bundle.observed.metric == "conversion_rate"

    def test_two_variants(self, bundle: CalibrationBundle):
        assert len(bundle.observed.variants) == 2
        assert bundle.observed.variants[0].name == "control"
        assert bundle.observed.variants[1].name == "treatment"

    def test_converted_dtype_is_bool(self, bundle: CalibrationBundle):
        """v2 contract: converted column must be bool, not int."""
        for variant in bundle.observed.variants:
            assert variant.visitors["converted"].dtype == np.dtype("bool")

    def test_all_schema_columns_present(self, bundle: CalibrationBundle):
        for variant in bundle.observed.variants:
            for col in VISITOR_SCHEMA:
                assert col in variant.visitors.columns

    def test_segment_extra_column_present(self, bundle: CalibrationBundle):
        for variant in bundle.observed.variants:
            assert "segment" in variant.visitors.columns

    def test_validation_passes(self, bundle: CalibrationBundle):
        validate_observed_data(bundle.observed)

    def test_truth_metric_family_is_typed_enum(self, bundle: CalibrationBundle):
        assert isinstance(bundle.truth.metric_family, MetricFamily)
        assert bundle.truth.metric_family == MetricFamily.BINARY

    def test_truth_metric_id(self, bundle: CalibrationBundle):
        assert bundle.truth.metric_id == "conversion_rate"

    def test_truth_effect_components_keys(self, bundle: CalibrationBundle):
        assert set(bundle.truth.effect_components) == {"conv_effect"}

    def test_truth_effect_matches_conv_effect(self, bundle: CalibrationBundle):
        assert abs(
            bundle.truth.effect - bundle.truth.effect_components["conv_effect"]
        ) < TIGHT

    def test_truth_effect_closed_form(self, bundle: CalibrationBundle):
        """Truth effect matches the weighted sum of planted effects."""
        pcts = np.array([0.6, 0.4])
        pcts = pcts / pcts.sum()
        effects = [0.03, 0.01]
        expected = sum(p * e for p, e in zip(pcts, effects, strict=False))
        assert abs(bundle.truth.effect - expected) < TIGHT

    def test_cate_per_visitor_aligned(self, bundle: CalibrationBundle):
        """CATE array length matches concatenated visitor rows."""
        n_total = sum(v.n_visitors for v in bundle.observed.variants)
        assert len(bundle.truth.cate_per_visitor.values) == n_total

    def test_cate_mean_recovers_effect(self, bundle: CalibrationBundle):
        """Mean of per-visitor CATEs recovers population effect.

        Uses STATISTICAL tolerance — truth.effect is computed from configured
        segment proportions while the CATE array mean uses realized segment
        assignments from the RNG.
        """
        from tests.conftest import STATISTICAL

        mean_cate = float(bundle.truth.cate_per_visitor.values.mean())
        assert abs(mean_cate - bundle.truth.effect) < STATISTICAL

    def test_statistical_recovery_control(self, bundle: CalibrationBundle):
        """Empirical control conv rate recovers planted value (n=10k)."""
        ctrl = bundle.observed.variants[0]
        empirical_rate = ctrl.n_conversions / ctrl.n_visitors
        # Weighted baseline: 0.6*0.10 + 0.4*0.05 = 0.08
        expected_rate = 0.6 * 0.10 + 0.4 * 0.05
        assert abs(empirical_rate - expected_rate) < RECOVERY

    def test_revenue_zero_for_binary(self, bundle: CalibrationBundle):
        """Binary metric: all revenue should be zero."""
        for variant in bundle.observed.variants:
            assert variant.total_revenue == 0.0

    def test_variant_data_consistency(self, bundle: CalibrationBundle):
        """VariantData summary fields match DataFrame contents."""
        for variant in bundle.observed.variants:
            assert variant.n_visitors == len(variant.visitors)
            assert variant.n_conversions == int(
                variant.visitors["converted"].sum()
            )
            assert abs(
                variant.total_revenue - float(variant.visitors["revenue"].sum())
            ) < TIGHT


# ---------------------------------------------------------------------------
# Revenue metric tests
# ---------------------------------------------------------------------------


class TestGenerateRPV:
    """Tests for revenue_per_visitor metric generation."""

    @pytest.fixture(scope="class")
    def bundle(self) -> CalibrationBundle:
        return generate(
            n_visitors=10_000,
            segments=RPV_SEGMENTS,
            metric="revenue_per_visitor",
            seed=123,
        )

    def test_truth_metric_family(self, bundle: CalibrationBundle):
        assert bundle.truth.metric_family == MetricFamily.HURDLE_REAL

    def test_truth_effect_components_keys(self, bundle: CalibrationBundle):
        assert set(bundle.truth.effect_components) == {
            "conv_effect",
            "aov_effect",
        }

    def test_converters_have_positive_revenue(self, bundle: CalibrationBundle):
        for variant in bundle.observed.variants:
            df = variant.visitors
            converters = df[df["converted"]]
            if len(converters) > 0:
                assert (converters["revenue"] > 0).all()

    def test_non_converters_have_zero_revenue(self, bundle: CalibrationBundle):
        for variant in bundle.observed.variants:
            df = variant.visitors
            non_converters = df[~df["converted"]]
            if len(non_converters) > 0:
                assert (non_converters["revenue"] == 0.0).all()

    def test_total_revenue_positive(self, bundle: CalibrationBundle):
        for variant in bundle.observed.variants:
            assert variant.total_revenue > 0.0

    def test_converted_dtype_is_bool(self, bundle: CalibrationBundle):
        for variant in bundle.observed.variants:
            assert variant.visitors["converted"].dtype == np.dtype("bool")

    def test_segment_column_values(self, bundle: CalibrationBundle):
        """Segment column only contains configured segment names."""
        expected_segments = set(RPV_SEGMENTS.keys())
        for variant in bundle.observed.variants:
            actual_segments = set(variant.visitors["segment"].unique())
            assert actual_segments <= expected_segments


# ---------------------------------------------------------------------------
# Determinism tests
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_seed_same_output(self):
        b1 = generate(n_visitors=200, segments=BINARY_SEGMENTS, seed=99)
        b2 = generate(n_visitors=200, segments=BINARY_SEGMENTS, seed=99)
        for v1, v2 in zip(b1.observed.variants, b2.observed.variants, strict=False):
            assert v1.visitors.equals(v2.visitors)

    def test_different_seeds_different_output(self):
        b1 = generate(n_visitors=200, segments=BINARY_SEGMENTS, seed=1)
        b2 = generate(n_visitors=200, segments=BINARY_SEGMENTS, seed=2)
        ctrl1 = b1.observed.variants[0].visitors
        ctrl2 = b2.observed.variants[0].visitors
        assert not ctrl1["converted"].equals(ctrl2["converted"])


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class TestInputValidation:
    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            generate(n_visitors=100, segments=BINARY_SEGMENTS, metric="bogus")

    def test_custom_experiment_id(self):
        bundle = generate(
            n_visitors=100,
            segments=BINARY_SEGMENTS,
            experiment_id="my-exp-42",
        )
        assert bundle.observed.experiment_id == "my-exp-42"
        for variant in bundle.observed.variants:
            assert (variant.visitors["experiment_id"] == "my-exp-42").all()

    def test_empty_segments_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            generate(n_visitors=100, segments={})

    def test_missing_required_key_raises(self):
        bad = {"seg": {"pct": 0.5, "base_conv": 0.1}}  # no treatment_effect
        with pytest.raises(ValueError, match="missing required keys.*treatment_effect"):
            generate(n_visitors=100, segments=bad)

    def test_negative_pct_raises(self):
        bad = {"seg": {"pct": -0.5, "base_conv": 0.1, "treatment_effect": 0.01}}
        with pytest.raises(ValueError, match="pct must be positive"):
            generate(n_visitors=100, segments=bad)

    def test_zero_pct_raises(self):
        bad = {"seg": {"pct": 0.0, "base_conv": 0.1, "treatment_effect": 0.01}}
        with pytest.raises(ValueError, match="pct must be positive"):
            generate(n_visitors=100, segments=bad)

    def test_rpv_missing_aov_keys_raises(self):
        bad = {"seg": {"pct": 1.0, "base_conv": 0.1, "treatment_effect": 0.01}}
        with pytest.raises(ValueError, match="requires keys.*aov_mu"):
            generate(
                n_visitors=100, segments=bad, metric="revenue_per_visitor"
            )


class TestGeneratorsAttributeAccess:
    """generator-core spec: pt.generators.<name> attribute-access sugar.

    Per the scenarios "Each registered template is callable via
    pt.generators.<name>" and "Attribute-access for an unregistered name
    raises AttributeError".
    """

    def test_every_registered_template_is_callable_attribute(self) -> None:
        import pytyche as pt
        from pytyche.generators.scenarios import TEMPLATES

        for name in TEMPLATES:
            attr = getattr(pt.generators, name)
            assert callable(attr), f"pt.generators.{name} must be callable"
            assert attr is TEMPLATES[name], (
                f"pt.generators.{name} must be the SAME object as "
                f"TEMPLATES[{name!r}] (sugar, not a wrapper)"
            )

    def test_attribute_call_matches_dict_access_call(self) -> None:
        import pytyche as pt
        from pytyche.generators.scenarios import TEMPLATES

        kwargs = {
            "metric_id": "revenue_per_visitor",
            "effect_scale": 1.0,
            "n_visitors": 500,
            "seed": 42,
        }
        cfg, meta = pt.generators.clustered_realistic(**kwargs)
        cfg_dict, meta_dict = TEMPLATES["clustered_realistic"](**kwargs)
        assert type(cfg) is type(cfg_dict)
        assert meta == meta_dict
        assert "scenario_class" in meta

    def test_unregistered_name_raises_attribute_error(self) -> None:
        import pytyche as pt

        with pytest.raises(AttributeError, match=r"TEMPLATES"):
            _ = pt.generators.not_a_real_template
