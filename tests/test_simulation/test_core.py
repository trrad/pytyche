"""
RED phase tests for pytyche.simulation.core — segment-aware experiment generators.

These tests define the contract for generate_segment_experiment() and
generate_custom_hte_experiment(). The functions do not exist yet; tests will
fail with ImportError until the implementation is written.

Tolerance constants used:
    RECOVERY = 0.1   — statistical parameter recovery with n=5000+
    STATISTICAL = 0.01 — tight statistical estimates
"""

from __future__ import annotations

import math
from typing import Callable

import json

import numpy as np
import pandas as pd
import pytest

from tests.conftest import RECOVERY, STATISTICAL
from pytyche.contracts import ExperimentData, VariantData
from pytyche.models.metrics import get_metric_spec
from pytyche.simulation.core import (
    generate_custom_hte_experiment,
    generate_segment_experiment,
)

# ---------------------------------------------------------------------------
# Shared segment configs used across test classes
# ---------------------------------------------------------------------------

BINARY_SEGMENTS = {
    "new": {"pct": 0.6, "base_conv": 0.08, "treatment_effect": 0.02},
    "returning": {"pct": 0.3, "base_conv": 0.15, "treatment_effect": 0.08},
    "lapsed": {"pct": 0.1, "base_conv": 0.04, "treatment_effect": -0.01},
}

REVENUE_SEGMENTS = {
    "new": {
        "pct": 0.6,
        "base_conv": 0.08,
        "treatment_effect": 0.02,
        "aov_mu": math.log(45.0),
        "aov_sigma": 0.5,
    },
    "returning": {
        "pct": 0.3,
        "base_conv": 0.15,
        "treatment_effect": 0.08,
        "aov_mu": math.log(90.0),
        "aov_sigma": 0.4,
    },
    "lapsed": {
        "pct": 0.1,
        "base_conv": 0.04,
        "treatment_effect": -0.01,
        "aov_mu": math.log(30.0),
        "aov_sigma": 0.6,
    },
}

N_VISITORS = 10_000  # large enough for RECOVERY tolerance


# ---------------------------------------------------------------------------
# Task 2.1: Segment-aware binary generation
# ---------------------------------------------------------------------------


class TestSegmentBinary:
    """Tests for generate_segment_experiment() with metric='conversion_rate'."""

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        return generate_segment_experiment(
            n_visitors=N_VISITORS,
            segments=BINARY_SEGMENTS,
            metric="conversion_rate",
            seed=42,
            experiment_id="test-binary-seg",
        )

    def test_returns_experiment_data(self, experiment: ExperimentData) -> None:
        assert isinstance(experiment, ExperimentData)

    def test_has_two_variants(self, experiment: ExperimentData) -> None:
        assert len(experiment.variants) == 2

    def test_variant_names_are_control_and_treatment(self, experiment: ExperimentData) -> None:
        names = {v.name for v in experiment.variants}
        assert names == {"control", "treatment"}

    def test_metric_is_conversion_rate(self, experiment: ExperimentData) -> None:
        assert experiment.metric == "conversion_rate"

    def test_experiment_id_is_set(self, experiment: ExperimentData) -> None:
        assert experiment.experiment_id == "test-binary-seg"

    def test_total_visitor_count(self, experiment: ExperimentData) -> None:
        total = sum(v.n_visitors for v in experiment.variants)
        assert total == N_VISITORS

    def test_control_conversion_rate_approximates_weighted_base_conv(
        self, experiment: ExperimentData
    ) -> None:
        """Overall control rate should be close to pct-weighted average of base_conv values."""
        expected = sum(
            cfg["pct"] * cfg["base_conv"] for cfg in BINARY_SEGMENTS.values()
        )
        control = next(v for v in experiment.variants if v.name == "control")
        observed = control.n_conversions / control.n_visitors
        assert abs(observed - expected) < RECOVERY

    def test_treatment_conversion_rate_approximates_weighted_treatment_rate(
        self, experiment: ExperimentData
    ) -> None:
        """Overall treatment rate should be close to pct-weighted average of (base_conv + effect)."""
        expected = sum(
            cfg["pct"] * (cfg["base_conv"] + cfg["treatment_effect"])
            for cfg in BINARY_SEGMENTS.values()
        )
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        observed = treatment.n_conversions / treatment.n_visitors
        assert abs(observed - expected) < RECOVERY

    def test_control_segment_conversion_rates_match_base_conv(
        self, experiment: ExperimentData
    ) -> None:
        """Per-segment control conversion rates should recover base_conv within RECOVERY."""
        control = next(v for v in experiment.variants if v.name == "control")
        df = control.visitors
        assert "segment" in df.columns, "visitors DataFrame must have a 'segment' column"
        for seg_name, cfg in BINARY_SEGMENTS.items():
            seg_df = df[df["segment"] == seg_name]
            observed = seg_df["converted"].mean()
            assert abs(observed - cfg["base_conv"]) < RECOVERY, (
                f"segment '{seg_name}': observed={observed:.4f}, "
                f"expected={cfg['base_conv']:.4f}, tol={RECOVERY}"
            )

    def test_treatment_segment_conversion_rates_match_base_plus_effect(
        self, experiment: ExperimentData
    ) -> None:
        """Per-segment treatment conversion rates should recover (base_conv + effect) within RECOVERY."""
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        df = treatment.visitors
        assert "segment" in df.columns
        for seg_name, cfg in BINARY_SEGMENTS.items():
            expected_rate = cfg["base_conv"] + cfg["treatment_effect"]
            expected_rate = float(np.clip(expected_rate, 0.0, 1.0))
            seg_df = df[df["segment"] == seg_name]
            observed = seg_df["converted"].mean()
            assert abs(observed - expected_rate) < RECOVERY, (
                f"segment '{seg_name}': observed={observed:.4f}, "
                f"expected={expected_rate:.4f}, tol={RECOVERY}"
            )

    def test_visitor_counts_approximate_segment_pct_weights(
        self, experiment: ExperimentData
    ) -> None:
        """Each segment's share of visitors should be within RECOVERY of its configured pct."""
        for variant in experiment.variants:
            df = variant.visitors
            assert "segment" in df.columns
            n_total = len(df)
            for seg_name, cfg in BINARY_SEGMENTS.items():
                seg_count = (df["segment"] == seg_name).sum()
                observed_pct = seg_count / n_total
                assert abs(observed_pct - cfg["pct"]) < RECOVERY, (
                    f"variant '{variant.name}', segment '{seg_name}': "
                    f"observed_pct={observed_pct:.3f}, expected={cfg['pct']:.3f}"
                )

    def test_ground_truth_is_populated(self, experiment: ExperimentData) -> None:
        assert experiment.ground_truth is not None

    def test_ground_truth_contains_per_segment_effects(
        self, experiment: ExperimentData
    ) -> None:
        """ground_truth must include per-segment true treatment effects."""
        gt = experiment.ground_truth
        assert "segment_effects" in gt
        for seg_name in BINARY_SEGMENTS:
            assert seg_name in gt["segment_effects"], (
                f"segment '{seg_name}' missing from ground_truth['segment_effects']"
            )

    def test_ground_truth_segment_effects_match_input(
        self, experiment: ExperimentData
    ) -> None:
        """Stored segment effects must match the configured treatment_effect values."""
        gt = experiment.ground_truth
        for seg_name, cfg in BINARY_SEGMENTS.items():
            stored = gt["segment_effects"][seg_name]
            assert abs(stored - cfg["treatment_effect"]) < 1e-10, (
                f"segment '{seg_name}': stored={stored}, expected={cfg['treatment_effect']}"
            )

    def test_binary_revenue_is_zero(self, experiment: ExperimentData) -> None:
        """Binary experiment should have no revenue on any visitor."""
        for variant in experiment.variants:
            assert (variant.visitors["revenue"] == 0.0).all()
            assert variant.total_revenue == 0.0

    def test_converted_column_is_binary(self, experiment: ExperimentData) -> None:
        for variant in experiment.variants:
            values = set(variant.visitors["converted"].unique())
            assert values.issubset({0, 1})

    def test_n_conversions_matches_df(self, experiment: ExperimentData) -> None:
        for variant in experiment.variants:
            assert variant.n_conversions == int(variant.visitors["converted"].sum())


# ---------------------------------------------------------------------------
# Task 2.2: Segment-aware revenue generation
# ---------------------------------------------------------------------------


class TestSegmentRevenue:
    """Tests for generate_segment_experiment() with metric='revenue_per_visitor'."""

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        return generate_segment_experiment(
            n_visitors=N_VISITORS,
            segments=REVENUE_SEGMENTS,
            metric="revenue_per_visitor",
            seed=42,
            experiment_id="test-revenue-seg",
        )

    def test_returns_experiment_data(self, experiment: ExperimentData) -> None:
        assert isinstance(experiment, ExperimentData)

    def test_metric_is_revenue_per_visitor(self, experiment: ExperimentData) -> None:
        assert experiment.metric == "revenue_per_visitor"

    def test_has_two_variants(self, experiment: ExperimentData) -> None:
        assert len(experiment.variants) == 2

    def test_converters_have_positive_revenue(self, experiment: ExperimentData) -> None:
        """All converted visitors must have revenue > 0."""
        for variant in experiment.variants:
            df = variant.visitors
            converters = df[df["converted"] == 1]
            assert (converters["revenue"] > 0).all(), (
                f"variant '{variant.name}': some converters have non-positive revenue"
            )

    def test_non_converters_have_zero_revenue(self, experiment: ExperimentData) -> None:
        """All non-converted visitors must have revenue == 0."""
        for variant in experiment.variants:
            df = variant.visitors
            non_converters = df[df["converted"] == 0]
            assert (non_converters["revenue"] == 0.0).all()

    def test_control_segment_rpv_approximates_true_rpv(
        self, experiment: ExperimentData
    ) -> None:
        """Per-segment control RPV should recover base_conv * E[lognormal(aov_mu, aov_sigma)]."""
        control = next(v for v in experiment.variants if v.name == "control")
        df = control.visitors
        assert "segment" in df.columns
        for seg_name, cfg in REVENUE_SEGMENTS.items():
            seg_df = df[df["segment"] == seg_name]
            observed_rpv = seg_df["revenue"].mean()
            # E[lognormal] = exp(aov_mu + aov_sigma^2 / 2)
            expected_rpv = cfg["base_conv"] * math.exp(
                cfg["aov_mu"] + cfg["aov_sigma"] ** 2 / 2
            )
            assert abs(observed_rpv - expected_rpv) / expected_rpv < RECOVERY, (
                f"segment '{seg_name}': observed RPV={observed_rpv:.4f}, "
                f"expected RPV={expected_rpv:.4f}"
            )

    def test_treatment_segment_rpv_approximates_true_rpv(
        self, experiment: ExperimentData
    ) -> None:
        """Per-segment treatment RPV should recover (base_conv + effect) * E[lognormal]."""
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        df = treatment.visitors
        assert "segment" in df.columns
        for seg_name, cfg in REVENUE_SEGMENTS.items():
            seg_df = df[df["segment"] == seg_name]
            observed_rpv = seg_df["revenue"].mean()
            treat_conv = float(
                np.clip(cfg["base_conv"] + cfg["treatment_effect"], 0.0, 1.0)
            )
            expected_rpv = treat_conv * math.exp(
                cfg["aov_mu"] + cfg["aov_sigma"] ** 2 / 2
            )
            assert abs(observed_rpv - expected_rpv) / expected_rpv < RECOVERY, (
                f"segment '{seg_name}': observed RPV={observed_rpv:.4f}, "
                f"expected RPV={expected_rpv:.4f}"
            )

    def test_treatment_aov_mu_shift_affects_segment_truth_rpv(self) -> None:
        """treatment_aov_mu_shift must scale treatment segment RPV in ground truth."""
        segments = {
            "only": {
                "pct": 1.0,
                "base_conv": 0.10,
                "treatment_effect": 0.0,
                "aov_mu": math.log(60.0),
                "aov_sigma": 0.5,
                "treatment_aov_mu_shift": 0.10,
            }
        }
        exp = generate_segment_experiment(
            n_visitors=2000,
            segments=segments,
            metric="revenue_per_visitor",
            seed=7,
            experiment_id="aov-shift-truth",
        )
        gt = exp.ground_truth
        ctrl = gt["segment_rpv"]["only"]["control"]
        treat = gt["segment_rpv"]["only"]["treatment"]
        expected_ratio = math.exp(0.10)

        assert abs((treat / ctrl) - expected_ratio) < 1e-10
        assert abs(gt["truth_lift"] - (treat - ctrl)) < 1e-10

    def test_ground_truth_contains_per_segment_rpv(
        self, experiment: ExperimentData
    ) -> None:
        """ground_truth must include true_rpv per segment per variant."""
        gt = experiment.ground_truth
        assert gt is not None
        assert "segment_rpv" in gt, "ground_truth must contain 'segment_rpv'"
        # Expect nested: segment_rpv[seg_name]["control"] and ["treatment"]
        for seg_name in REVENUE_SEGMENTS:
            assert seg_name in gt["segment_rpv"], (
                f"segment '{seg_name}' missing from ground_truth['segment_rpv']"
            )
            seg_rpv = gt["segment_rpv"][seg_name]
            assert "control" in seg_rpv
            assert "treatment" in seg_rpv

    def test_ground_truth_rpv_values_are_positive(
        self, experiment: ExperimentData
    ) -> None:
        gt = experiment.ground_truth
        for seg_name, seg_rpv in gt["segment_rpv"].items():
            assert seg_rpv["control"] > 0, (
                f"segment '{seg_name}' control RPV should be positive"
            )
            # Treatment RPV may be near zero for negative effects but ground truth
            # should still be stored (not negative, since conv rate is clipped to 0)
            assert seg_rpv["treatment"] >= 0

    def test_ground_truth_rpv_control_matches_formula(
        self, experiment: ExperimentData
    ) -> None:
        """Stored ground-truth control RPV must equal base_conv * E[lognormal]."""
        gt = experiment.ground_truth
        for seg_name, cfg in REVENUE_SEGMENTS.items():
            expected = cfg["base_conv"] * math.exp(
                cfg["aov_mu"] + cfg["aov_sigma"] ** 2 / 2
            )
            stored = gt["segment_rpv"][seg_name]["control"]
            assert abs(stored - expected) < 1e-10, (
                f"segment '{seg_name}': stored RPV={stored:.6f}, formula={expected:.6f}"
            )


# ---------------------------------------------------------------------------
# Task 2.3: Reproducibility
# ---------------------------------------------------------------------------


class TestReproducibility:
    """Tests that the same seed yields identical data and different seeds differ."""

    def test_same_seed_produces_identical_visitor_ids(self) -> None:
        r1 = generate_segment_experiment(
            n_visitors=1000, segments=BINARY_SEGMENTS, seed=7
        )
        r2 = generate_segment_experiment(
            n_visitors=1000, segments=BINARY_SEGMENTS, seed=7
        )
        for v1, v2 in zip(r1.variants, r2.variants):
            assert list(v1.visitors["visitor_id"]) == list(v2.visitors["visitor_id"])

    def test_same_seed_produces_identical_converted_arrays(self) -> None:
        r1 = generate_segment_experiment(
            n_visitors=1000, segments=BINARY_SEGMENTS, seed=7
        )
        r2 = generate_segment_experiment(
            n_visitors=1000, segments=BINARY_SEGMENTS, seed=7
        )
        for v1, v2 in zip(r1.variants, r2.variants):
            np.testing.assert_array_equal(
                v1.visitors["converted"].values,
                v2.visitors["converted"].values,
            )

    def test_same_seed_produces_identical_revenue_arrays(self) -> None:
        r1 = generate_segment_experiment(
            n_visitors=1000, segments=REVENUE_SEGMENTS, metric="revenue_per_visitor", seed=7
        )
        r2 = generate_segment_experiment(
            n_visitors=1000, segments=REVENUE_SEGMENTS, metric="revenue_per_visitor", seed=7
        )
        for v1, v2 in zip(r1.variants, r2.variants):
            np.testing.assert_array_equal(
                v1.visitors["revenue"].values,
                v2.visitors["revenue"].values,
            )

    def test_different_seeds_produce_different_converted_arrays(self) -> None:
        r1 = generate_segment_experiment(
            n_visitors=2000, segments=BINARY_SEGMENTS, seed=1
        )
        r2 = generate_segment_experiment(
            n_visitors=2000, segments=BINARY_SEGMENTS, seed=2
        )
        ctrl1 = next(v for v in r1.variants if v.name == "control")
        ctrl2 = next(v for v in r2.variants if v.name == "control")
        assert not (
            ctrl1.visitors["converted"].values == ctrl2.visitors["converted"].values
        ).all()

    def test_different_seeds_produce_different_revenue_arrays(self) -> None:
        r1 = generate_segment_experiment(
            n_visitors=2000, segments=REVENUE_SEGMENTS, metric="revenue_per_visitor", seed=1
        )
        r2 = generate_segment_experiment(
            n_visitors=2000, segments=REVENUE_SEGMENTS, metric="revenue_per_visitor", seed=2
        )
        ctrl1 = next(v for v in r1.variants if v.name == "control")
        ctrl2 = next(v for v in r2.variants if v.name == "control")
        assert not (
            ctrl1.visitors["revenue"].values == ctrl2.visitors["revenue"].values
        ).all()


# ---------------------------------------------------------------------------
# Task 2.4: Custom HTE pattern generation
# ---------------------------------------------------------------------------


class TestCustomHte:
    """Tests for generate_custom_hte_experiment()."""

    # Feature config: engagement_score drawn from {low, medium, high} with weights
    FEATURE_CONFIG: dict = {
        "engagement_score": {
            "values": [0.2, 0.5, 0.8],
            "weights": [0.5, 0.3, 0.2],
        }
    }

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        effect_fn = lambda features: 0.1 * features["engagement_score"]
        return generate_custom_hte_experiment(
            n_visitors=10_000,
            base_conv=0.10,
            conv_effect_fn=effect_fn,
            feature_config=self.FEATURE_CONFIG,
            seed=42,
            experiment_id="test-hte",
        )

    def test_returns_experiment_data(self, experiment: ExperimentData) -> None:
        assert isinstance(experiment, ExperimentData)

    def test_has_two_variants(self, experiment: ExperimentData) -> None:
        assert len(experiment.variants) == 2

    def test_variant_names_are_control_and_treatment(
        self, experiment: ExperimentData
    ) -> None:
        names = {v.name for v in experiment.variants}
        assert names == {"control", "treatment"}

    def test_experiment_id_is_set(self, experiment: ExperimentData) -> None:
        assert experiment.experiment_id == "test-hte"

    def test_conv_effect_fn_reference_stored_in_ground_truth(
        self, experiment: ExperimentData
    ) -> None:
        """ground_truth must include the conv_effect_fn callable reference."""
        gt = experiment.ground_truth
        assert gt is not None
        assert "conv_effect_fn" in gt
        assert callable(gt["conv_effect_fn"])

    def test_ground_truth_contains_base_conv(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "base_conv" in gt
        assert abs(gt["base_conv"] - 0.10) < 1e-10

    def test_feature_column_present_in_visitor_df(
        self, experiment: ExperimentData
    ) -> None:
        """The feature used by effect_fn must be present in the visitors DataFrame."""
        for variant in experiment.variants:
            assert "engagement_score" in variant.visitors.columns

    def test_feature_values_match_configured_values(
        self, experiment: ExperimentData
    ) -> None:
        """Visitor feature values must be drawn from the configured values list."""
        allowed = set(self.FEATURE_CONFIG["engagement_score"]["values"])
        for variant in experiment.variants:
            actual = set(variant.visitors["engagement_score"].unique())
            assert actual.issubset(allowed)

    def test_proportional_effect_recoverable_at_high_engagement(
        self, experiment: ExperimentData
    ) -> None:
        """High-engagement visitors (score=0.8) should show effect ~= 0.1 * 0.8 = 0.08."""
        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")

        ctrl_high = control.visitors[control.visitors["engagement_score"] == 0.8]
        treat_high = treatment.visitors[treatment.visitors["engagement_score"] == 0.8]

        ctrl_rate = ctrl_high["converted"].mean()
        treat_rate = treat_high["converted"].mean()
        observed_effect = treat_rate - ctrl_rate
        expected_effect = 0.1 * 0.8  # effect_fn(0.8)
        assert abs(observed_effect - expected_effect) < RECOVERY

    def test_proportional_effect_recoverable_at_low_engagement(
        self, experiment: ExperimentData
    ) -> None:
        """Low-engagement visitors (score=0.2) should show effect ~= 0.1 * 0.2 = 0.02."""
        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")

        ctrl_low = control.visitors[control.visitors["engagement_score"] == 0.2]
        treat_low = treatment.visitors[treatment.visitors["engagement_score"] == 0.2]

        ctrl_rate = ctrl_low["converted"].mean()
        treat_rate = treat_low["converted"].mean()
        observed_effect = treat_rate - ctrl_rate
        expected_effect = 0.1 * 0.2  # effect_fn(0.2)
        assert abs(observed_effect - expected_effect) < RECOVERY

    def test_high_engagement_effect_larger_than_low_engagement_effect(
        self, experiment: ExperimentData
    ) -> None:
        """Proportional effect means high engagement should show bigger lift than low."""
        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")

        def seg_effect(score: float) -> float:
            ctrl_df = control.visitors[control.visitors["engagement_score"] == score]
            treat_df = treatment.visitors[treatment.visitors["engagement_score"] == score]
            return treat_df["converted"].mean() - ctrl_df["converted"].mean()

        effect_high = seg_effect(0.8)
        effect_low = seg_effect(0.2)
        assert effect_high > effect_low

    def test_control_converts_at_base_conv_rate(self, experiment: ExperimentData) -> None:
        """Control group overall conversion rate should recover base_conv = 0.10."""
        control = next(v for v in experiment.variants if v.name == "control")
        observed = control.n_conversions / control.n_visitors
        assert abs(observed - 0.10) < RECOVERY

    def test_total_visitor_count(self, experiment: ExperimentData) -> None:
        total = sum(v.n_visitors for v in experiment.variants)
        assert total == 10_000

    def test_same_seed_reproducible(self) -> None:
        effect_fn = lambda features: 0.05 * features["engagement_score"]
        kwargs = dict(
            n_visitors=500,
            base_conv=0.10,
            conv_effect_fn=effect_fn,
            feature_config=self.FEATURE_CONFIG,
            seed=99,
        )
        r1 = generate_custom_hte_experiment(**kwargs)
        r2 = generate_custom_hte_experiment(**kwargs)
        for v1, v2 in zip(r1.variants, r2.variants):
            pd.testing.assert_frame_equal(v1.visitors, v2.visitors)

    def test_different_seeds_produce_different_data(self) -> None:
        effect_fn = lambda features: 0.05 * features["engagement_score"]
        r1 = generate_custom_hte_experiment(
            n_visitors=1000,
            base_conv=0.10,
            conv_effect_fn=effect_fn,
            feature_config=self.FEATURE_CONFIG,
            seed=1,
        )
        r2 = generate_custom_hte_experiment(
            n_visitors=1000,
            base_conv=0.10,
            conv_effect_fn=effect_fn,
            feature_config=self.FEATURE_CONFIG,
            seed=2,
        )
        ctrl1 = next(v for v in r1.variants if v.name == "control")
        ctrl2 = next(v for v in r2.variants if v.name == "control")
        assert not (
            ctrl1.visitors["converted"].values == ctrl2.visitors["converted"].values
        ).all()


# ---------------------------------------------------------------------------
# Task 1.1: Revenue HTE via dual effect functions
# ---------------------------------------------------------------------------


class TestRevenueHte:
    """Tests for generate_custom_hte_experiment() with metric='revenue_per_visitor'."""

    FEATURE_CONFIG: dict = {
        "engagement_score": {
            "values": [0.2, 0.5, 0.8],
            "weights": [0.5, 0.3, 0.2],
        }
    }

    # Constant effect functions simplify ground truth math
    CONV_EFFECT = 0.05
    AOV_EFFECT = 0.3
    BASE_CONV = 0.10
    BASE_AOV_MU = math.log(50.0)
    BASE_AOV_SIGMA = 0.5

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        conv_effect_fn = lambda features: self.CONV_EFFECT  # noqa: E731
        aov_effect_fn = lambda features: self.AOV_EFFECT  # noqa: E731
        return generate_custom_hte_experiment(
            n_visitors=10_000,
            base_conv=self.BASE_CONV,
            conv_effect_fn=conv_effect_fn,
            aov_effect_fn=aov_effect_fn,
            base_aov_mu=self.BASE_AOV_MU,
            base_aov_sigma=self.BASE_AOV_SIGMA,
            feature_config=self.FEATURE_CONFIG,
            metric="revenue_per_visitor",
            seed=42,
            experiment_id="test-revenue-hte",
        )

    def test_returns_experiment_data(self, experiment: ExperimentData) -> None:
        assert isinstance(experiment, ExperimentData)

    def test_metric_is_revenue_per_visitor(self, experiment: ExperimentData) -> None:
        assert experiment.metric == "revenue_per_visitor"

    def test_experiment_id_is_set(self, experiment: ExperimentData) -> None:
        assert experiment.experiment_id == "test-revenue-hte"

    def test_has_two_variants(self, experiment: ExperimentData) -> None:
        assert len(experiment.variants) == 2

    def test_variant_names_are_control_and_treatment(
        self, experiment: ExperimentData
    ) -> None:
        names = {v.name for v in experiment.variants}
        assert names == {"control", "treatment"}

    def test_control_converters_have_positive_revenue(
        self, experiment: ExperimentData
    ) -> None:
        """Control converters must have positive revenue from LogNormal(base_aov_mu, base_aov_sigma)."""
        control = next(v for v in experiment.variants if v.name == "control")
        df = control.visitors
        converters = df[df["converted"] == 1]
        assert (converters["revenue"] > 0).all()

    def test_treatment_converters_have_positive_revenue(
        self, experiment: ExperimentData
    ) -> None:
        """Treatment converters must have positive revenue from LogNormal(base_aov_mu + aov_effect, sigma)."""
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        df = treatment.visitors
        converters = df[df["converted"] == 1]
        assert (converters["revenue"] > 0).all()

    def test_non_converters_have_zero_revenue(self, experiment: ExperimentData) -> None:
        for variant in experiment.variants:
            df = variant.visitors
            non_converters = df[df["converted"] == 0]
            assert (non_converters["revenue"] == 0.0).all()

    def test_control_converts_at_base_conv_rate(self, experiment: ExperimentData) -> None:
        """Control group overall conversion rate should recover base_conv = 0.10."""
        control = next(v for v in experiment.variants if v.name == "control")
        observed = control.n_conversions / control.n_visitors
        assert abs(observed - self.BASE_CONV) < RECOVERY

    def test_treatment_converts_at_base_plus_effect_rate(
        self, experiment: ExperimentData
    ) -> None:
        """Treatment group should convert at base_conv + conv_effect."""
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        observed = treatment.n_conversions / treatment.n_visitors
        expected = self.BASE_CONV + self.CONV_EFFECT
        assert abs(observed - expected) < RECOVERY

    def test_control_aov_approximates_lognormal_mean(
        self, experiment: ExperimentData
    ) -> None:
        """Control AOV (mean revenue among converters) should recover E[LogNormal(base_aov_mu, sigma)]."""
        control = next(v for v in experiment.variants if v.name == "control")
        df = control.visitors
        converters = df[df["converted"] == 1]
        observed_aov = converters["revenue"].mean()
        expected_aov = math.exp(self.BASE_AOV_MU + self.BASE_AOV_SIGMA ** 2 / 2)
        assert abs(observed_aov - expected_aov) / expected_aov < RECOVERY

    def test_treatment_aov_approximates_shifted_lognormal_mean(
        self, experiment: ExperimentData
    ) -> None:
        """Treatment AOV should recover E[LogNormal(base_aov_mu + aov_effect, sigma)]."""
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        df = treatment.visitors
        converters = df[df["converted"] == 1]
        observed_aov = converters["revenue"].mean()
        expected_aov = math.exp(
            self.BASE_AOV_MU + self.AOV_EFFECT + self.BASE_AOV_SIGMA ** 2 / 2
        )
        assert abs(observed_aov - expected_aov) / expected_aov < RECOVERY

    def test_ground_truth_contains_conv_effect_fn(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert gt is not None
        assert "conv_effect_fn" in gt
        assert callable(gt["conv_effect_fn"])

    def test_ground_truth_contains_aov_effect_fn(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "aov_effect_fn" in gt
        assert callable(gt["aov_effect_fn"])

    def test_ground_truth_contains_base_conv(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "base_conv" in gt
        assert abs(gt["base_conv"] - self.BASE_CONV) < 1e-10

    def test_ground_truth_contains_base_aov_mu(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "base_aov_mu" in gt
        assert abs(gt["base_aov_mu"] - self.BASE_AOV_MU) < 1e-10

    def test_ground_truth_contains_base_aov_sigma(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "base_aov_sigma" in gt
        assert abs(gt["base_aov_sigma"] - self.BASE_AOV_SIGMA) < 1e-10

    def test_ground_truth_truth_conv_effect_is_float(
        self, experiment: ExperimentData
    ) -> None:
        """truth_conv_effect must be a float equal to the weighted expectation of conv_effect_fn."""
        gt = experiment.ground_truth
        assert "truth_conv_effect" in gt
        assert isinstance(gt["truth_conv_effect"], float)
        assert abs(gt["truth_conv_effect"] - self.CONV_EFFECT) < 1e-10

    def test_ground_truth_truth_aov_effect_is_float(
        self, experiment: ExperimentData
    ) -> None:
        """truth_aov_effect must be a float equal to the weighted expectation of aov_effect_fn."""
        gt = experiment.ground_truth
        assert "truth_aov_effect" in gt
        assert isinstance(gt["truth_aov_effect"], float)
        assert abs(gt["truth_aov_effect"] - self.AOV_EFFECT) < 1e-10

    def test_ground_truth_contains_truth_lift(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "truth_lift" in gt

    def test_ground_truth_truth_lift_value(self, experiment: ExperimentData) -> None:
        """truth_lift = treatment_rpv - control_rpv using E[LogNormal] formula."""
        gt = experiment.ground_truth
        # control_rpv = base_conv * E[LogNormal(base_aov_mu, sigma)]
        e_ctrl = math.exp(self.BASE_AOV_MU + self.BASE_AOV_SIGMA ** 2 / 2)
        control_rpv = self.BASE_CONV * e_ctrl
        # treatment_rpv = (base_conv + conv_effect) * E[LogNormal(base_aov_mu + aov_effect, sigma)]
        treat_conv = self.BASE_CONV + self.CONV_EFFECT
        e_treat = math.exp(self.BASE_AOV_MU + self.AOV_EFFECT + self.BASE_AOV_SIGMA ** 2 / 2)
        treatment_rpv = treat_conv * e_treat
        expected_lift = treatment_rpv - control_rpv
        assert abs(gt["truth_lift"] - expected_lift) < 1e-10


# ---------------------------------------------------------------------------
# Task 1.3: Revenue HTE decomposition validation
# ---------------------------------------------------------------------------


class TestRevenueHteDecomposition:
    """Tests ground truth decomposition math for RPV with opposing conv/AOV effects."""

    FEATURE_CONFIG: dict = {
        "engagement_score": {
            "values": [0.5],
            "weights": [1.0],
        }
    }

    # Opposing effects: conversion increases, AOV decreases
    BASE_CONV = 0.20
    CONV_EFFECT = 0.05   # positive
    AOV_EFFECT = -0.4    # negative (decreases AOV)
    BASE_AOV_MU = math.log(80.0)
    BASE_AOV_SIGMA = 0.4

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        conv_effect_fn = lambda features: self.CONV_EFFECT  # noqa: E731
        aov_effect_fn = lambda features: self.AOV_EFFECT  # noqa: E731
        return generate_custom_hte_experiment(
            n_visitors=20_000,
            base_conv=self.BASE_CONV,
            conv_effect_fn=conv_effect_fn,
            aov_effect_fn=aov_effect_fn,
            base_aov_mu=self.BASE_AOV_MU,
            base_aov_sigma=self.BASE_AOV_SIGMA,
            feature_config=self.FEATURE_CONFIG,
            metric="revenue_per_visitor",
            seed=42,
            experiment_id="test-decomp",
        )

    def test_truth_lift_formula_with_opposing_effects(
        self, experiment: ExperimentData
    ) -> None:
        """truth_lift = treatment_rpv - control_rpv computed from decomposition."""
        gt = experiment.ground_truth
        # control_rpv = base_conv * E[LogNormal(base_aov_mu, sigma)]
        e_ctrl = math.exp(self.BASE_AOV_MU + self.BASE_AOV_SIGMA ** 2 / 2)
        control_rpv = self.BASE_CONV * e_ctrl
        # treatment_rpv = (base_conv + conv_effect) * E[LogNormal(base_aov_mu + aov_effect, sigma)]
        treat_conv = self.BASE_CONV + self.CONV_EFFECT
        e_treat = math.exp(
            self.BASE_AOV_MU + self.AOV_EFFECT + self.BASE_AOV_SIGMA ** 2 / 2
        )
        treatment_rpv = treat_conv * e_treat
        expected_lift = treatment_rpv - control_rpv
        # With opposing effects, lift may be negative
        assert abs(gt["truth_lift"] - expected_lift) < 1e-10

    def test_conv_effect_increases_treatment_conversion(
        self, experiment: ExperimentData
    ) -> None:
        """With positive conv_effect, treatment conversion > control conversion."""
        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        ctrl_rate = control.n_conversions / control.n_visitors
        treat_rate = treatment.n_conversions / treatment.n_visitors
        assert treat_rate > ctrl_rate

    def test_aov_effect_decreases_treatment_aov(self, experiment: ExperimentData) -> None:
        """With negative aov_effect, treatment AOV < control AOV."""
        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        ctrl_df = control.visitors
        treat_df = treatment.visitors
        ctrl_aov = ctrl_df[ctrl_df["converted"] == 1]["revenue"].mean()
        treat_aov = treat_df[treat_df["converted"] == 1]["revenue"].mean()
        assert treat_aov < ctrl_aov

    def test_observed_lift_rpv_approximates_truth_lift(
        self, experiment: ExperimentData
    ) -> None:
        """Observed RPV lift from simulation should recover truth_lift within RECOVERY (relative)."""
        gt = experiment.ground_truth
        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        ctrl_rpv = control.visitors["revenue"].mean()
        treat_rpv = treatment.visitors["revenue"].mean()
        observed_lift = treat_rpv - ctrl_rpv
        truth_lift = gt["truth_lift"]
        # Use absolute tolerance scaled to the magnitude of control RPV
        e_ctrl = math.exp(self.BASE_AOV_MU + self.BASE_AOV_SIGMA ** 2 / 2)
        control_rpv_true = self.BASE_CONV * e_ctrl
        assert abs(observed_lift - truth_lift) / control_rpv_true < RECOVERY


# ---------------------------------------------------------------------------
# Truth contract: conversion metric, order invariance, empty feature config
# ---------------------------------------------------------------------------


class TestTruthLiftConversionMetric:
    """truth_lift for conversion_rate metric equals truth_conv_effect."""

    def test_ground_truth_truth_lift_for_conversion_metric(self) -> None:
        """With metric='conversion_rate', truth_lift == truth_conv_effect."""
        conv_effect = 0.02
        exp = generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=0.10,
            conv_effect_fn=lambda _: conv_effect,
            feature_config={"__constant__": {"values": ["all"], "weights": [1.0]}},
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        assert "truth_lift" in gt
        assert abs(gt["truth_lift"] - conv_effect) < 1e-10
        assert abs(gt["truth_lift"] - gt["truth_conv_effect"]) < 1e-10


class TestTruthLiftFeatureOrderInvariance:
    """truth_lift must be order-independent (weighted expectation)."""

    def test_ground_truth_truth_lift_feature_order_invariance(self) -> None:
        """truth_lift is identical regardless of value/weight ordering in feature_config."""
        fc_a = {
            "tier": {
                "values": ["gold", "silver", "bronze"],
                "weights": [0.2, 0.5, 0.3],
            }
        }
        fc_b = {
            "tier": {
                "values": ["bronze", "gold", "silver"],
                "weights": [0.3, 0.2, 0.5],
            }
        }
        effects = {"gold": 0.05, "silver": 0.02, "bronze": 0.01}
        conv_fn = lambda f: effects[f["tier"]]  # noqa: E731

        exp_a = generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=0.10,
            conv_effect_fn=conv_fn,
            feature_config=fc_a,
            metric="conversion_rate",
            seed=42,
        )
        exp_b = generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=0.10,
            conv_effect_fn=conv_fn,
            feature_config=fc_b,
            metric="conversion_rate",
            seed=42,
        )
        assert abs(exp_a.ground_truth["truth_lift"] - exp_b.ground_truth["truth_lift"]) < 1e-10


class TestTruthLiftEmptyFeatureConfig:
    """truth_lift with feature_config={} (single empty combo, weight 1.0)."""

    def test_ground_truth_truth_lift_empty_feature_config(self) -> None:
        """With feature_config={}, truth_lift is computed from a single combo."""
        conv_effect = 0.03
        exp = generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=0.10,
            conv_effect_fn=lambda _: conv_effect,
            feature_config={},
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        assert "truth_lift" in gt
        assert abs(gt["truth_lift"] - conv_effect) < 1e-10


class TestTruthLiftClipping:
    """truth_lift must reflect clipped conversion probabilities, not raw effects."""

    FEATURE_CONFIG: dict = {
        "__constant__": {"values": ["all"], "weights": [1.0]}
    }

    def test_truth_lift_clips_when_effect_exceeds_ceiling(self) -> None:
        """base_conv=0.95 + effect=0.20 clips to 1.0 → truth_lift should be 0.05, not 0.20."""
        exp = generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=0.95,
            conv_effect_fn=lambda _: 0.20,
            feature_config=self.FEATURE_CONFIG,
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        assert abs(gt["truth_lift"] - 0.05) < 1e-10

    def test_truth_lift_clips_when_effect_below_floor(self) -> None:
        """base_conv=0.05 + effect=-0.10 clips to 0.0 → truth_lift should be -0.05, not -0.10."""
        exp = generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=0.05,
            conv_effect_fn=lambda _: -0.10,
            feature_config=self.FEATURE_CONFIG,
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        assert abs(gt["truth_lift"] - (-0.05)) < 1e-10

    def test_segment_truth_lift_clips_conversion(self) -> None:
        """generate_segment_experiment truth_lift must reflect clipped probability."""
        segments = {
            "high_conv": {"pct": 1.0, "base_conv": 0.95, "treatment_effect": 0.20},
        }
        exp = generate_segment_experiment(
            n_visitors=1000,
            segments=segments,
            metric="conversion_rate",
            seed=42,
        )
        gt = exp.ground_truth
        assert abs(gt["truth_lift"] - 0.05) < 1e-10


# ---------------------------------------------------------------------------
# Task 3.1: CausalML experiment generation
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestCausalMLExperiment:
    """Tests for generate_causalml_experiment() using the causalml library.

    Uses n_visitors=5000 for statistical power. All tests share a single
    class-scoped fixture to avoid redundant data generation.
    """

    causalml = pytest.importorskip("causalml")

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        from pytyche.simulation.core import generate_causalml_experiment

        return generate_causalml_experiment(n_visitors=5000, seed=42)

    def test_returns_experiment_data(self, experiment: ExperimentData) -> None:
        assert isinstance(experiment, ExperimentData)

    def test_has_two_variants(self, experiment: ExperimentData) -> None:
        assert len(experiment.variants) == 2

    def test_variant_names_are_control_and_treatment(self, experiment: ExperimentData) -> None:
        names = {v.name for v in experiment.variants}
        assert names == {"control", "treatment"}

    def test_total_visitor_count(self, experiment: ExperimentData) -> None:
        """Total visitors should equal n_visitors."""
        total = sum(v.n_visitors for v in experiment.variants)
        assert total == 5000

    def test_feature_columns_present_in_visitors(self, experiment: ExperimentData) -> None:
        """Feature columns (x*) from causalml should appear in visitor DataFrames."""
        for variant in experiment.variants:
            feature_cols = [c for c in variant.visitors.columns if c.startswith("x")]
            assert len(feature_cols) > 0, (
                f"variant '{variant.name}': no feature columns found in visitors DataFrame"
            )

    def test_ground_truth_contains_true_effect(self, experiment: ExperimentData) -> None:
        """ground_truth must include 'true_effect' array."""
        gt = experiment.ground_truth
        assert gt is not None
        assert "true_effect" in gt

    def test_ground_truth_true_effect_is_finite(self, experiment: ExperimentData) -> None:
        """true_effect array must be finite (no NaN or Inf)."""
        gt = experiment.ground_truth
        te = gt["true_effect"]
        assert isinstance(te, np.ndarray)
        assert np.isfinite(te).all(), "true_effect contains non-finite values"

    def test_ground_truth_true_effect_has_variation(self, experiment: ExperimentData) -> None:
        """true_effect array must not be constant — needs variation across visitors."""
        gt = experiment.ground_truth
        te = gt["true_effect"]
        assert te.nunique() > 1 if hasattr(te, "nunique") else len(np.unique(te)) > 1, (
            "true_effect is constant — no variation across visitors"
        )

    def test_ground_truth_source_is_causalml(self, experiment: ExperimentData) -> None:
        """ground_truth must record source='causalml'."""
        gt = experiment.ground_truth
        assert gt.get("source") == "causalml"

    def test_conversion_rates_are_non_degenerate(self, experiment: ExperimentData) -> None:
        """Neither variant should have all-0 or all-1 converted column."""
        for variant in experiment.variants:
            converted = variant.visitors["converted"]
            assert converted.sum() > 0, (
                f"variant '{variant.name}': all conversions are 0"
            )
            assert converted.sum() < len(converted), (
                f"variant '{variant.name}': all conversions are 1"
            )

    def test_revenue_is_zero(self, experiment: ExperimentData) -> None:
        """CausalML experiment uses binary outcome; revenue should be zero for all visitors."""
        for variant in experiment.variants:
            assert (variant.visitors["revenue"] == 0.0).all()
            assert variant.total_revenue == 0.0

    def test_signal_monotonicity_treatment_effect_bins(
        self, experiment: ExperimentData
    ) -> None:
        """Higher true uplift bins should show higher observed treatment-control conversion delta.

        Bins visitors by true_effect value (causalml uses -1, 0, 1).
        Spearman rho between bin rank and observed conversion delta must be > 0.5.
        """
        from scipy import stats

        gt = experiment.ground_truth
        te_arr = gt["true_effect"]

        treatment = next(v for v in experiment.variants if v.name == "treatment")
        ctrl_mean = next(v for v in experiment.variants if v.name == "control").visitors[
            "converted"
        ].mean()

        treat_df = treatment.visitors.copy()
        treat_df["true_effect"] = te_arr

        unique_te = sorted(np.unique(te_arr))
        bin_deltas = []
        bin_ranks = []
        for te_val in unique_te:
            mask = treat_df["true_effect"] == te_val
            if mask.sum() == 0:
                continue
            observed_treat_rate = treat_df.loc[mask, "converted"].mean()
            delta = observed_treat_rate - ctrl_mean
            bin_deltas.append(float(delta))
            bin_ranks.append(float(te_val))

        rho, _ = stats.spearmanr(bin_ranks, bin_deltas)
        assert rho > 0.5, (
            f"Spearman rho={rho:.3f} < 0.5: higher true uplift bins do not show "
            f"monotonically higher observed conversion deltas. "
            f"bins={bin_ranks}, deltas={bin_deltas}"
        )

    def test_oracle_dominance(self, experiment: ExperimentData) -> None:
        """Oracle policy (treat if true_effect > 0) must outperform treat-all and treat-none.

        Oracle assigns treatment-group visitors with true_effect > 0 to treatment
        (keeping their observed outcome), and routes all other visitors to control
        (approximated by the control mean). Treat-none = control mean. Treat-all =
        treatment mean.
        """
        gt = experiment.ground_truth
        te_arr = gt["true_effect"]

        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")

        ctrl_mean = control.visitors["converted"].mean()
        treat_all_mean = treatment.visitors["converted"].mean()
        treat_none_mean = ctrl_mean

        n_total = control.n_visitors + treatment.n_visitors

        # Oracle: route te>0 treatment visitors to treatment, everyone else to control.
        treat_df = treatment.visitors.copy()
        treat_df["true_effect"] = te_arr

        n_te_pos = int((te_arr > 0).sum())
        oracle_outcome = (n_te_pos * 1.0 + (n_total - n_te_pos) * ctrl_mean) / n_total

        assert oracle_outcome > treat_all_mean, (
            f"Oracle ({oracle_outcome:.4f}) does not beat treat-all ({treat_all_mean:.4f})"
        )
        assert oracle_outcome > treat_none_mean, (
            f"Oracle ({oracle_outcome:.4f}) does not beat treat-none ({treat_none_mean:.4f})"
        )

    def test_causalml_odd_n_visitors_raises_valueerror(self) -> None:
        """generate_causalml_experiment with odd n_visitors must raise ValueError."""
        from pytyche.simulation.core import generate_causalml_experiment

        with pytest.raises(ValueError, match="n_visitors must be even"):
            generate_causalml_experiment(n_visitors=5001)


# ---------------------------------------------------------------------------
# Task 7.3: CausalML generator truth contract
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestCausalMLTruthContract:
    """Task 7.3 — ground_truth from generate_causalml_experiment() includes
    the calibration-contract fields: effect, metric_id, metric_family,
    effect_components.

    CausalML generator produces binary conversion data, so:
    - metric_id = "conversion_rate"
    - metric_family = "binary"
    - effect = mean(true_effect) (scalar aggregate of per-observation effects)
    - effect_components = {"conv_effect": effect}
    """

    causalml = pytest.importorskip("causalml")

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        from pytyche.simulation.core import generate_causalml_experiment

        return generate_causalml_experiment(n_visitors=5000, seed=42)

    def test_ground_truth_has_effect(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert gt is not None
        assert "effect" in gt

    def test_effect_is_float(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert isinstance(gt["effect"], float)

    def test_effect_equals_mean_true_effect(self, experiment: ExperimentData) -> None:
        """effect must be the scalar mean of the per-observation true_effect array."""
        gt = experiment.ground_truth
        expected = float(np.mean(gt["true_effect"]))
        assert abs(gt["effect"] - expected) < 1e-10

    def test_ground_truth_has_metric_id(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "metric_id" in gt

    def test_metric_id_is_conversion_rate(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert gt["metric_id"] == "conversion_rate"

    def test_ground_truth_has_metric_family(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "metric_family" in gt

    def test_metric_family_matches_registry(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        expected = get_metric_spec("conversion_rate").metric_family
        assert gt["metric_family"] == expected

    def test_ground_truth_has_effect_components(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        assert "effect_components" in gt

    def test_effect_components_exact_keys(self, experiment: ExperimentData) -> None:
        gt = experiment.ground_truth
        components = gt["effect_components"]
        assert isinstance(components, dict)
        assert set(components.keys()) == {"conv_effect"}

    def test_effect_components_conv_effect_equals_effect(self, experiment: ExperimentData) -> None:
        """For conversion_rate, conv_effect should equal effect."""
        gt = experiment.ground_truth
        assert gt["effect_components"]["conv_effect"] == gt["effect"]

    def test_mean_true_effect_equals_scalar_effect(self, experiment: ExperimentData) -> None:
        """Task 1.5: mean(true_effect) must equal scalar effect in CausalML ground_truth."""
        gt = experiment.ground_truth
        scalar_effect = gt["effect"]
        mean_te = float(np.mean(gt["true_effect"]))
        assert abs(scalar_effect - mean_te) < 1e-10


# ---------------------------------------------------------------------------
# Task 3.2: CausalML import error handling
# ---------------------------------------------------------------------------


class TestCausalMLImportError:
    """Tests that generate_causalml_experiment raises ImportError when causalml is missing."""

    def test_raises_import_error_when_causalml_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Calling generate_causalml_experiment without causalml raises ImportError."""
        import sys

        # Remove causalml from sys.modules and block future imports
        modules_to_remove = [k for k in sys.modules if k.startswith("causalml")]
        for mod in modules_to_remove:
            monkeypatch.delitem(sys.modules, mod)

        import builtins

        real_import = builtins.__import__

        def mock_import(name: str, *args: object, **kwargs: object) -> object:
            if name.startswith("causalml"):
                raise ImportError(f"No module named '{name}'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        # Also remove core module cache so it re-evaluates the lazy import
        core_key = "pytyche.simulation.core"
        if core_key in sys.modules:
            monkeypatch.delitem(sys.modules, core_key)

        from pytyche.simulation.core import generate_causalml_experiment  # noqa: F401 (re-import after patch)

        # Reload to pick up the patched import environment
        import importlib
        import pytyche.simulation.core as core_mod
        importlib.reload(core_mod)
        generate_causalml_experiment_reloaded = core_mod.generate_causalml_experiment

        with pytest.raises(ImportError, match="causalml"):
            generate_causalml_experiment_reloaded(n_visitors=100, seed=42)


# ---------------------------------------------------------------------------
# Task 3.3: CausalML actionability classification
# ---------------------------------------------------------------------------


class TestClassifySegmentActionability:
    """Tests for classify_segment_actionability().

    Segments whose feature_rules keys are all present in the segment registry
    are labeled 'deployable'. Segments with keys absent from the registry are
    labeled 'analysis_only'.
    """

    def _make_segment(self, feature_rules: dict) -> "SegmentResult":
        from pytyche.contracts import SegmentResult

        return SegmentResult(
            description="test segment",
            feature_rules=feature_rules,
            gate_estimate=0.05,
            gate_ci_low=0.01,
            gate_ci_high=0.09,
            segment_size=200,
            segment_pct=0.2,
        )

    def _write_registry_yaml(self, tmp_path: Path, key: str) -> None:
        """Write a minimal valid segment definition YAML for the given key."""
        yaml_content = f"""\
key: {key}
description: Test segment definition for {key}
type: categorical
rules:
  values:
    - a
    - b
"""
        (tmp_path / f"{key}.yaml").write_text(yaml_content)

    def test_deployable_when_all_feature_rules_match_registry(
        self, tmp_path: Path
    ) -> None:
        """A segment whose feature_rules key is in the registry is 'deployable'."""
        from pytyche.calibration.actionability import classify_segment_actionability

        self._write_registry_yaml(tmp_path, "engagement_level")
        segment = self._make_segment({"engagement_level": {"op": ">", "value": 0.5}})
        result = classify_segment_actionability(segment, tmp_path)
        assert result == "deployable"

    def test_analysis_only_when_feature_rules_not_in_registry(
        self, tmp_path: Path
    ) -> None:
        """A segment whose feature_rules key is absent from the registry is 'analysis_only'."""
        from pytyche.calibration.actionability import classify_segment_actionability

        self._write_registry_yaml(tmp_path, "engagement_level")
        segment = self._make_segment({"x1": {"op": ">", "value": 0.3}})
        result = classify_segment_actionability(segment, tmp_path)
        assert result == "analysis_only"

    def test_analysis_only_when_any_feature_rule_not_in_registry(
        self, tmp_path: Path
    ) -> None:
        """If any feature_rules key is missing from the registry, result is 'analysis_only'."""
        from pytyche.calibration.actionability import classify_segment_actionability

        self._write_registry_yaml(tmp_path, "engagement_level")
        segment = self._make_segment(
            {
                "engagement_level": {"op": ">", "value": 0.5},
                "x2": {"op": "==", "value": "high"},
            }
        )
        result = classify_segment_actionability(segment, tmp_path)
        assert result == "analysis_only"

    def test_deployable_when_multiple_feature_rules_all_in_registry(
        self, tmp_path: Path
    ) -> None:
        """All feature_rules keys present in registry → 'deployable'."""
        from pytyche.calibration.actionability import classify_segment_actionability

        self._write_registry_yaml(tmp_path, "engagement_level")
        self._write_registry_yaml(tmp_path, "lifecycle_stage")
        segment = self._make_segment(
            {
                "engagement_level": {"op": ">", "value": 0.5},
                "lifecycle_stage": {"op": "==", "value": "active"},
            }
        )
        result = classify_segment_actionability(segment, tmp_path)
        assert result == "deployable"

    def test_analysis_only_logs_explanation(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """When result is 'analysis_only', a log message is emitted explaining why."""
        import logging

        from pytyche.calibration.actionability import classify_segment_actionability

        self._write_registry_yaml(tmp_path, "engagement_level")
        segment = self._make_segment({"arbitrary_causalml_feature": {"op": ">", "value": 0.1}})
        with caplog.at_level(logging.INFO, logger="pytyche.calibration.actionability"):
            classify_segment_actionability(segment, tmp_path)
        assert any(
            "analysis_only" in record.message or "arbitrary_causalml_feature" in record.message
            for record in caplog.records
        ), f"Expected log about analysis_only or unknown key, got: {[r.message for r in caplog.records]}"

    def test_deployable_returns_literal_string(self, tmp_path: Path) -> None:
        """Return value is the literal string 'deployable', not a truthy object."""
        from pytyche.calibration.actionability import classify_segment_actionability

        self._write_registry_yaml(tmp_path, "lifecycle_stage")
        segment = self._make_segment({"lifecycle_stage": {"op": "==", "value": "new"}})
        result = classify_segment_actionability(segment, tmp_path)
        assert result == "deployable"
        assert isinstance(result, str)

    def test_analysis_only_returns_literal_string(self, tmp_path: Path) -> None:
        """Return value is the literal string 'analysis_only', not a truthy object."""
        from pytyche.calibration.actionability import classify_segment_actionability

        self._write_registry_yaml(tmp_path, "lifecycle_stage")
        segment = self._make_segment({"unknown_col": {"op": "==", "value": "x"}})
        result = classify_segment_actionability(segment, tmp_path)
        assert result == "analysis_only"
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Tasks 14.1–14.4: Semantic feature-vocab, effect linkage, truth metadata,
#                  label-map validation — RED phase
# ---------------------------------------------------------------------------

# Shared feature config with semantic string values and labels for these tasks.
_COUNTRY_FEATURE_CONFIG: dict = {
    "country": {
        "values": ["CA", "US", "GB"],
        "weights": [0.40, 0.50, 0.10],
        "labels": {
            "CA": "Canadian visitors",
            "US": "U.S. visitors",
            "GB": "U.K. visitors",
        },
    }
}

# Per-country conversion effects: CA > US > GB
# Effects are spaced wide enough for reliable ordering with GB at 10% weight.
_COUNTRY_CONV_EFFECT: dict = {
    "country": {"CA": 0.08, "US": 0.04, "GB": 0.005}
}

# Callable equivalent for the callable-path label tests
def _country_conv_effect_fn(features: dict) -> float:
    return {"CA": 0.08, "US": 0.04, "GB": 0.005}[features["country"]]


class TestSemanticFeatureVocab:
    """Task 14.1 — Semantic feature-vocab generation.

    generate_custom_hte_experiment() accepts business-readable categorical
    string values in feature_config. Sampled frequencies roughly align to
    configured weights for large N. Seeded reproducibility preserved.
    """

    N = 10_000

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        return generate_custom_hte_experiment(
            n_visitors=self.N,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=_COUNTRY_FEATURE_CONFIG,
            seed=42,
            experiment_id="test-semantic-vocab",
        )

    def test_returns_experiment_data(self, experiment: ExperimentData) -> None:
        assert isinstance(experiment, ExperimentData)

    def test_feature_column_present_in_visitor_df(
        self, experiment: ExperimentData
    ) -> None:
        """'country' column must appear in both variant visitor DataFrames."""
        for variant in experiment.variants:
            assert "country" in variant.visitors.columns, (
                f"variant '{variant.name}': 'country' column missing"
            )

    def test_feature_values_are_semantic_strings(
        self, experiment: ExperimentData
    ) -> None:
        """All sampled country values must be string members of the configured values list."""
        allowed = {"CA", "US", "GB"}
        for variant in experiment.variants:
            actual = set(variant.visitors["country"].unique())
            assert actual.issubset(allowed), (
                f"variant '{variant.name}': unexpected values {actual - allowed}"
            )

    def test_sampled_frequencies_align_to_weights_within_recovery(
        self, experiment: ExperimentData
    ) -> None:
        """Observed country proportions should be within RECOVERY of configured weights."""
        cfg = _COUNTRY_FEATURE_CONFIG["country"]
        expected = dict(zip(cfg["values"], cfg["weights"]))
        for variant in experiment.variants:
            n = len(variant.visitors)
            for country, weight in expected.items():
                observed = (variant.visitors["country"] == country).sum() / n
                assert abs(observed - weight) < RECOVERY, (
                    f"variant '{variant.name}', country '{country}': "
                    f"observed={observed:.3f}, expected={weight:.3f}, tol={RECOVERY}"
                )

    def test_seeded_reproducibility(self) -> None:
        """Same seed must produce identical visitor DataFrames."""
        kwargs = dict(
            n_visitors=500,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=_COUNTRY_FEATURE_CONFIG,
            seed=7,
            experiment_id="repro-test",
        )
        r1 = generate_custom_hte_experiment(**kwargs)
        r2 = generate_custom_hte_experiment(**kwargs)
        for v1, v2 in zip(r1.variants, r2.variants):
            pd.testing.assert_frame_equal(v1.visitors, v2.visitors)

    def test_different_seeds_produce_different_data(self) -> None:
        """Different seeds must produce different visitor data."""
        r1 = generate_custom_hte_experiment(
            n_visitors=1000,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=_COUNTRY_FEATURE_CONFIG,
            seed=1,
        )
        r2 = generate_custom_hte_experiment(
            n_visitors=1000,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=_COUNTRY_FEATURE_CONFIG,
            seed=2,
        )
        ctrl1 = next(v for v in r1.variants if v.name == "control")
        ctrl2 = next(v for v in r2.variants if v.name == "control")
        assert not (
            ctrl1.visitors["converted"].values == ctrl2.visitors["converted"].values
        ).all()


class TestEffectLinkage:
    """Task 14.2 — Effect-linkage correctness.

    Planted heterogeneous effects tied to semantic feature values are reflected
    in conversion outcomes: CA (effect=0.08) should show larger observed lift
    than US (effect=0.04), and US larger than GB (effect=0.005).
    """

    N = 10_000

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        return generate_custom_hte_experiment(
            n_visitors=self.N,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=_COUNTRY_FEATURE_CONFIG,
            seed=42,
            experiment_id="test-effect-linkage",
        )

    def _observed_lift(
        self,
        experiment: ExperimentData,
        country: str,
    ) -> float:
        control = next(v for v in experiment.variants if v.name == "control")
        treatment = next(v for v in experiment.variants if v.name == "treatment")
        ctrl_df = control.visitors[control.visitors["country"] == country]
        treat_df = treatment.visitors[treatment.visitors["country"] == country]
        return float(treat_df["converted"].mean() - ctrl_df["converted"].mean())

    def test_ca_effect_greater_than_us_effect(
        self, experiment: ExperimentData
    ) -> None:
        """CA has configured effect 0.08 > US effect 0.04; observed lifts must reflect this."""
        ca_lift = self._observed_lift(experiment, "CA")
        us_lift = self._observed_lift(experiment, "US")
        assert ca_lift > us_lift, (
            f"CA lift={ca_lift:.4f} not > US lift={us_lift:.4f}"
        )

    def test_us_effect_greater_than_gb_effect(
        self, experiment: ExperimentData
    ) -> None:
        """US has configured effect 0.04 > GB effect 0.005; observed lifts must reflect this."""
        us_lift = self._observed_lift(experiment, "US")
        gb_lift = self._observed_lift(experiment, "GB")
        assert us_lift > gb_lift, (
            f"US lift={us_lift:.4f} not > GB lift={gb_lift:.4f}"
        )

    def test_ca_observed_lift_recovers_configured_effect(
        self, experiment: ExperimentData
    ) -> None:
        """Observed CA lift should recover configured effect 0.08 within RECOVERY."""
        ca_lift = self._observed_lift(experiment, "CA")
        assert abs(ca_lift - 0.08) < RECOVERY, (
            f"CA observed lift={ca_lift:.4f}, expected ~0.08, tol={RECOVERY}"
        )

    def test_us_observed_lift_recovers_configured_effect(
        self, experiment: ExperimentData
    ) -> None:
        """Observed US lift should recover configured effect 0.04 within RECOVERY."""
        us_lift = self._observed_lift(experiment, "US")
        assert abs(us_lift - 0.04) < RECOVERY, (
            f"US observed lift={us_lift:.4f}, expected ~0.04, tol={RECOVERY}"
        )

    def test_ground_truth_truth_conv_effect_matches_weighted_expectation(
        self, experiment: ExperimentData
    ) -> None:
        """truth_conv_effect must be the weight-averaged clipped per-value effect."""
        gt = experiment.ground_truth
        cfg = _COUNTRY_FEATURE_CONFIG["country"]
        weights = dict(zip(cfg["values"], cfg["weights"]))
        base_conv = 0.10
        expected = sum(
            weights[country] * (
                float(np.clip(base_conv + effect, 0.0, 1.0)) - base_conv
            )
            for country, effect in _COUNTRY_CONV_EFFECT["country"].items()
        )
        assert abs(gt["truth_conv_effect"] - expected) < 1e-10, (
            f"truth_conv_effect={gt['truth_conv_effect']:.8f}, expected={expected:.8f}"
        )


class TestSemanticTruthMetadata:
    """Task 14.3 — Semantic truth metadata contract.

    When semantic labels are configured, ground_truth must include:
    - feature_value_labels: {fname: {val: label}}
    - expected_effects_by_feature_value: {fname: {val: {conv_effect: float, aov_effect: float}}}

    Both must be JSON-serializable.
    When labels are not configured, these keys must be None or absent.
    """

    N = 5_000

    @pytest.fixture(scope="class")
    def experiment_with_labels(self) -> ExperimentData:
        return generate_custom_hte_experiment(
            n_visitors=self.N,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=_COUNTRY_FEATURE_CONFIG,
            seed=42,
            experiment_id="test-truth-meta-labels",
        )

    @pytest.fixture(scope="class")
    def experiment_without_labels(self) -> ExperimentData:
        """Feature config without labels — metadata keys should be None."""
        fc_no_labels: dict = {
            "country": {
                "values": ["CA", "US", "GB"],
                "weights": [0.40, 0.50, 0.10],
                # no 'labels' key
            }
        }
        return generate_custom_hte_experiment(
            n_visitors=self.N,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=fc_no_labels,
            seed=42,
            experiment_id="test-truth-meta-no-labels",
        )

    def test_feature_value_labels_present_when_configured(
        self, experiment_with_labels: ExperimentData
    ) -> None:
        """ground_truth must contain 'feature_value_labels' when labels are configured."""
        gt = experiment_with_labels.ground_truth
        assert "feature_value_labels" in gt, (
            "'feature_value_labels' missing from ground_truth"
        )

    def test_feature_value_labels_structure(
        self, experiment_with_labels: ExperimentData
    ) -> None:
        """feature_value_labels must be a dict keyed by feature name with value→label dicts."""
        gt = experiment_with_labels.ground_truth
        fvl = gt["feature_value_labels"]
        assert isinstance(fvl, dict)
        assert "country" in fvl
        assert fvl["country"]["CA"] == "Canadian visitors"
        assert fvl["country"]["US"] == "U.S. visitors"
        assert fvl["country"]["GB"] == "U.K. visitors"

    def test_expected_effects_by_feature_value_present_when_configured(
        self, experiment_with_labels: ExperimentData
    ) -> None:
        """ground_truth must contain 'expected_effects_by_feature_value' when labels are configured."""
        gt = experiment_with_labels.ground_truth
        assert "expected_effects_by_feature_value" in gt, (
            "'expected_effects_by_feature_value' missing from ground_truth"
        )

    def test_expected_effects_by_feature_value_structure(
        self, experiment_with_labels: ExperimentData
    ) -> None:
        """expected_effects_by_feature_value must have {fname: {val: {conv_effect: float, aov_effect: float}}}."""
        gt = experiment_with_labels.ground_truth
        esv = gt["expected_effects_by_feature_value"]
        assert isinstance(esv, dict)
        assert "country" in esv
        for val in ("CA", "US", "GB"):
            assert val in esv["country"], f"value '{val}' missing from expected_effects_by_feature_value"
            entry = esv["country"][val]
            assert "conv_effect" in entry
            assert "aov_effect" in entry
            assert isinstance(entry["conv_effect"], float)
            assert isinstance(entry["aov_effect"], float)

    def test_effect_surface_uses_clipped_convention(
        self, experiment_with_labels: ExperimentData
    ) -> None:
        """expected_effects_by_feature_value uses clip(base+effect,0,1)-base convention."""
        gt = experiment_with_labels.ground_truth
        esv = gt["expected_effects_by_feature_value"]
        base_conv = 0.10
        for country, raw_effect in _COUNTRY_CONV_EFFECT["country"].items():
            clipped_effect = float(np.clip(base_conv + raw_effect, 0.0, 1.0)) - base_conv
            stored_effect = esv["country"][country]["conv_effect"]
            assert abs(stored_effect - clipped_effect) < 1e-10, (
                f"country '{country}': stored={stored_effect:.8f}, "
                f"expected clipped={clipped_effect:.8f}"
            )

    def test_ca_conv_effect_greater_than_us_in_effect_surface(
        self, experiment_with_labels: ExperimentData
    ) -> None:
        """expected_effects_by_feature_value must reflect ordering: CA > US > GB."""
        esv = experiment_with_labels.ground_truth["expected_effects_by_feature_value"]
        assert esv["country"]["CA"]["conv_effect"] > esv["country"]["US"]["conv_effect"]
        assert esv["country"]["US"]["conv_effect"] > esv["country"]["GB"]["conv_effect"]

    def test_metadata_is_json_serializable_with_labels(
        self, experiment_with_labels: ExperimentData
    ) -> None:
        """feature_value_labels and expected_effects_by_feature_value must serialize to JSON."""
        gt = experiment_with_labels.ground_truth
        payload = {
            "feature_value_labels": gt["feature_value_labels"],
            "expected_effects_by_feature_value": gt["expected_effects_by_feature_value"],
        }
        # Must not raise
        serialized = json.dumps(payload)
        roundtripped = json.loads(serialized)
        assert roundtripped["feature_value_labels"]["country"]["CA"] == "Canadian visitors"

    def test_feature_value_labels_none_when_not_configured(
        self, experiment_without_labels: ExperimentData
    ) -> None:
        """Without labels in feature_config, feature_value_labels must be None (or absent)."""
        gt = experiment_without_labels.ground_truth
        value = gt.get("feature_value_labels")
        assert value is None, (
            f"expected None when labels not configured, got {value!r}"
        )

    def test_effect_surface_none_when_not_configured(
        self, experiment_without_labels: ExperimentData
    ) -> None:
        """Without labels in feature_config, expected_effects_by_feature_value must be None (or absent)."""
        gt = experiment_without_labels.ground_truth
        value = gt.get("expected_effects_by_feature_value")
        assert value is None, (
            f"expected None when labels not configured, got {value!r}"
        )


class TestLabelsWithCallablePath:
    """Task 14.3 (callable path) — labels metadata works with legacy conv_effect_fn= path.

    When feature_config includes 'labels' AND conv_effect_fn is provided (instead of
    conv_effect dict), ground_truth must still include feature_value_labels and
    expected_effects_by_feature_value.
    """

    N = 5_000

    @pytest.fixture(scope="class")
    def experiment(self) -> ExperimentData:
        return generate_custom_hte_experiment(
            n_visitors=self.N,
            base_conv=0.10,
            conv_effect_fn=_country_conv_effect_fn,
            feature_config=_COUNTRY_FEATURE_CONFIG,
            seed=42,
            experiment_id="test-labels-callable",
        )

    def test_feature_value_labels_present_with_callable_path(
        self, experiment: ExperimentData
    ) -> None:
        """Labels metadata must be populated even when using conv_effect_fn= path."""
        gt = experiment.ground_truth
        assert "feature_value_labels" in gt
        fvl = gt["feature_value_labels"]
        assert fvl is not None
        assert fvl["country"]["CA"] == "Canadian visitors"

    def test_expected_effects_by_feature_value_present_with_callable_path(
        self, experiment: ExperimentData
    ) -> None:
        """expected_effects_by_feature_value must be populated when using conv_effect_fn= path."""
        gt = experiment.ground_truth
        assert "expected_effects_by_feature_value" in gt
        esv = gt["expected_effects_by_feature_value"]
        assert esv is not None
        assert "country" in esv
        for val in ("CA", "US", "GB"):
            assert val in esv["country"]


class TestLabelMapValidation:
    """Task 14.4 — Fail-closed label-map validation.

    Invalid label maps must raise ValueError immediately, before any data is
    generated: unknown values, missing value labels, duplicate labels, non-string
    labels.
    """

    BASE_CONV = 0.10
    N = 100

    def _make_experiment(self, feature_config: dict) -> ExperimentData:
        return generate_custom_hte_experiment(
            n_visitors=self.N,
            base_conv=self.BASE_CONV,
            conv_effect_fn=lambda _f: 0.02,
            feature_config=feature_config,
            seed=42,
        )

    def test_unknown_value_in_labels_raises_valueerror(self) -> None:
        """Label map with a value not in 'values' list must raise ValueError."""
        fc = {
            "country": {
                "values": ["CA", "US"],
                "weights": [0.5, 0.5],
                "labels": {
                    "CA": "Canadian visitors",
                    "US": "U.S. visitors",
                    "XX": "Unknown country",  # XX is not in values
                },
            }
        }
        with pytest.raises(ValueError, match="label"):
            self._make_experiment(fc)

    def test_missing_label_for_configured_value_raises_valueerror(self) -> None:
        """Label map that omits a configured value must raise ValueError."""
        fc = {
            "country": {
                "values": ["CA", "US", "GB"],
                "weights": [0.4, 0.5, 0.1],
                "labels": {
                    "CA": "Canadian visitors",
                    "US": "U.S. visitors",
                    # GB is missing
                },
            }
        }
        with pytest.raises(ValueError, match="label"):
            self._make_experiment(fc)

    def test_duplicate_labels_within_feature_raises_valueerror(self) -> None:
        """Two values sharing the same label string must raise ValueError."""
        fc = {
            "country": {
                "values": ["CA", "US"],
                "weights": [0.5, 0.5],
                "labels": {
                    "CA": "North American visitors",
                    "US": "North American visitors",  # duplicate label
                },
            }
        }
        with pytest.raises(ValueError, match="label"):
            self._make_experiment(fc)

    def test_non_string_label_raises_valueerror(self) -> None:
        """A label value that is not a string must raise ValueError."""
        fc = {
            "country": {
                "values": ["CA", "US"],
                "weights": [0.5, 0.5],
                "labels": {
                    "CA": "Canadian visitors",
                    "US": 42,  # not a string
                },
            }
        }
        with pytest.raises(ValueError, match="label"):
            self._make_experiment(fc)

    def test_none_labels_raises_valueerror(self) -> None:
        """labels=None must fail closed with a clear ValueError."""
        fc = {
            "country": {
                "values": ["CA", "US"],
                "weights": [0.5, 0.5],
                "labels": None,
            }
        }
        with pytest.raises(ValueError, match="labels"):
            self._make_experiment(fc)


class TestSemanticMetadataEdgeCases:
    """Edge-case guards for semantic metadata generation."""

    def test_zero_weight_value_does_not_crash_metadata(self) -> None:
        """Zero-weight labeled values should not trigger division-by-zero in metadata."""
        fc = {
            "country": {
                "values": ["CA", "US"],
                "weights": [1.0, 0.0],
                "labels": {
                    "CA": "Canadian visitors",
                    "US": "U.S. visitors",
                },
            }
        }
        exp = generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=0.10,
            conv_effect_fn=lambda f: {"CA": 0.02, "US": 0.04}[f["country"]],
            feature_config=fc,
            seed=42,
        )
        gt = exp.ground_truth
        metadata = gt["expected_effects_by_feature_value"]
        assert isinstance(metadata["country"]["CA"]["conv_effect"], float)
        assert isinstance(metadata["country"]["US"]["conv_effect"], float)
        assert metadata["country"]["US"]["conv_effect"] == 0.0


# ---------------------------------------------------------------------------
# Task 7.1: Custom HTE generator emits contract-compatible truth payload
# ---------------------------------------------------------------------------


class TestCustomHTETruthContract:
    """Task 7.1 — ground_truth from generate_custom_hte_experiment() includes
    the calibration-contract fields: effect, metric_id, metric_family,
    effect_components.

    Tests cover both supported metrics: conversion_rate and revenue_per_visitor.
    """

    FEATURE_CONFIG: dict = {
        "engagement_score": {
            "values": [0.2, 0.5, 0.8],
            "weights": [0.5, 0.3, 0.2],
        }
    }
    CONV_EFFECT = 0.04
    BASE_CONV = 0.10

    # Revenue-specific constants
    AOV_EFFECT = 0.2
    BASE_AOV_MU = math.log(50.0)
    BASE_AOV_SIGMA = 0.5

    @pytest.fixture(scope="class")
    def conv_rate_experiment(self) -> ExperimentData:
        return generate_custom_hte_experiment(
            n_visitors=1_000,
            base_conv=self.BASE_CONV,
            conv_effect_fn=lambda _f: self.CONV_EFFECT,
            feature_config=self.FEATURE_CONFIG,
            metric="conversion_rate",
            seed=42,
        )

    @pytest.fixture(scope="class")
    def revenue_experiment(self) -> ExperimentData:
        return generate_custom_hte_experiment(
            n_visitors=1_000,
            base_conv=self.BASE_CONV,
            conv_effect_fn=lambda _f: self.CONV_EFFECT,
            aov_effect_fn=lambda _f: self.AOV_EFFECT,
            base_aov_mu=self.BASE_AOV_MU,
            base_aov_sigma=self.BASE_AOV_SIGMA,
            feature_config=self.FEATURE_CONFIG,
            metric="revenue_per_visitor",
            seed=42,
        )

    # --- conversion_rate ---

    def test_conversion_rate_ground_truth_has_effect(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect'] must be present for conversion_rate."""
        gt = conv_rate_experiment.ground_truth
        assert gt is not None
        assert "effect" in gt

    def test_conversion_rate_effect_equals_truth_lift(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect'] must equal ground_truth['truth_lift'] for conversion_rate."""
        gt = conv_rate_experiment.ground_truth
        assert gt["effect"] == gt["truth_lift"]

    def test_conversion_rate_ground_truth_has_metric_id(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_id'] must be present for conversion_rate."""
        gt = conv_rate_experiment.ground_truth
        assert "metric_id" in gt

    def test_conversion_rate_metric_id_equals_metric_param(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_id'] must equal 'conversion_rate'."""
        gt = conv_rate_experiment.ground_truth
        assert gt["metric_id"] == "conversion_rate"

    def test_conversion_rate_ground_truth_has_metric_family(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_family'] must be present for conversion_rate."""
        gt = conv_rate_experiment.ground_truth
        assert "metric_family" in gt

    def test_conversion_rate_metric_family_matches_registry(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_family'] must match get_metric_spec('conversion_rate').metric_family."""
        gt = conv_rate_experiment.ground_truth
        expected = get_metric_spec("conversion_rate").metric_family
        assert gt["metric_family"] == expected

    def test_conversion_rate_ground_truth_has_effect_components(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect_components'] must be present for conversion_rate."""
        gt = conv_rate_experiment.ground_truth
        assert "effect_components" in gt

    def test_conversion_rate_effect_components_exact_keys(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """effect_components for conversion_rate must have exactly {'conv_effect'}."""
        gt = conv_rate_experiment.ground_truth
        components = gt["effect_components"]
        assert isinstance(components, dict)
        assert set(components.keys()) == {"conv_effect"}

    def test_conversion_rate_effect_components_conv_effect_value(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """effect_components['conv_effect'] must equal truth_conv_effect."""
        gt = conv_rate_experiment.ground_truth
        assert gt["effect_components"]["conv_effect"] == gt["truth_conv_effect"]

    # --- revenue_per_visitor ---

    def test_revenue_per_visitor_ground_truth_has_effect(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect'] must be present for revenue_per_visitor."""
        gt = revenue_experiment.ground_truth
        assert gt is not None
        assert "effect" in gt

    def test_revenue_per_visitor_effect_equals_truth_lift(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect'] must equal ground_truth['truth_lift'] for revenue_per_visitor."""
        gt = revenue_experiment.ground_truth
        assert gt["effect"] == gt["truth_lift"]

    def test_revenue_per_visitor_metric_id_equals_metric_param(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_id'] must equal 'revenue_per_visitor'."""
        gt = revenue_experiment.ground_truth
        assert gt["metric_id"] == "revenue_per_visitor"

    def test_revenue_per_visitor_metric_family_matches_registry(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_family'] must match get_metric_spec('revenue_per_visitor').metric_family."""
        gt = revenue_experiment.ground_truth
        expected = get_metric_spec("revenue_per_visitor").metric_family
        assert gt["metric_family"] == expected

    def test_revenue_per_visitor_effect_components_exact_keys(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """effect_components for revenue_per_visitor must have exactly {'conv_effect', 'aov_effect'}."""
        gt = revenue_experiment.ground_truth
        components = gt["effect_components"]
        assert isinstance(components, dict)
        assert set(components.keys()) == {"conv_effect", "aov_effect"}

    def test_revenue_per_visitor_effect_components_conv_effect_value(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """effect_components['conv_effect'] must equal truth_conv_effect for revenue_per_visitor."""
        gt = revenue_experiment.ground_truth
        assert gt["effect_components"]["conv_effect"] == gt["truth_conv_effect"]

    def test_revenue_per_visitor_effect_components_aov_effect_value(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """effect_components['aov_effect'] must equal truth_aov_effect for revenue_per_visitor."""
        gt = revenue_experiment.ground_truth
        assert gt["effect_components"]["aov_effect"] == gt["truth_aov_effect"]


# ---------------------------------------------------------------------------
# Task 7.2: Segment generator emits contract-compatible truth payload
# ---------------------------------------------------------------------------


class TestSegmentTruthContract:
    """Task 7.2 — ground_truth from generate_segment_experiment() includes
    the calibration-contract fields: effect, metric_id, metric_family,
    effect_components.

    Implementation (Task 8.2) comes in a later batch. These tests are expected
    to fail RED until that implementation is in place.
    """

    @pytest.fixture(scope="class")
    def conv_rate_experiment(self) -> ExperimentData:
        return generate_segment_experiment(
            n_visitors=2_000,
            segments=BINARY_SEGMENTS,
            metric="conversion_rate",
            seed=42,
            experiment_id="test-seg-truth-conv",
        )

    @pytest.fixture(scope="class")
    def revenue_experiment(self) -> ExperimentData:
        return generate_segment_experiment(
            n_visitors=2_000,
            segments=REVENUE_SEGMENTS,
            metric="revenue_per_visitor",
            seed=42,
            experiment_id="test-seg-truth-rpv",
        )

    # --- conversion_rate ---

    def test_conversion_rate_ground_truth_has_effect(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect'] must be present for conversion_rate segment experiment."""
        gt = conv_rate_experiment.ground_truth
        assert gt is not None
        assert "effect" in gt

    def test_conversion_rate_effect_equals_truth_lift(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect'] must equal ground_truth['truth_lift'] for conversion_rate segment experiment."""
        gt = conv_rate_experiment.ground_truth
        assert gt["effect"] == gt["truth_lift"]

    def test_conversion_rate_metric_id_equals_metric_param(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_id'] must equal 'conversion_rate' for segment experiment."""
        gt = conv_rate_experiment.ground_truth
        assert gt["metric_id"] == "conversion_rate"

    def test_conversion_rate_metric_family_matches_registry(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_family'] must match get_metric_spec('conversion_rate').metric_family."""
        gt = conv_rate_experiment.ground_truth
        expected = get_metric_spec("conversion_rate").metric_family
        assert gt["metric_family"] == expected

    def test_conversion_rate_effect_components_exact_keys(
        self, conv_rate_experiment: ExperimentData
    ) -> None:
        """effect_components for conversion_rate segment experiment must have exactly {'conv_effect'}."""
        gt = conv_rate_experiment.ground_truth
        assert "effect_components" in gt
        components = gt["effect_components"]
        assert isinstance(components, dict)
        assert set(components.keys()) == {"conv_effect"}

    # --- revenue_per_visitor ---

    def test_revenue_per_visitor_ground_truth_has_effect(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """ground_truth['effect'] must be present for revenue_per_visitor segment experiment."""
        gt = revenue_experiment.ground_truth
        assert gt is not None
        assert "effect" in gt

    def test_revenue_per_visitor_metric_id_equals_metric_param(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_id'] must equal 'revenue_per_visitor' for segment experiment."""
        gt = revenue_experiment.ground_truth
        assert gt["metric_id"] == "revenue_per_visitor"

    def test_revenue_per_visitor_metric_family_matches_registry(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """ground_truth['metric_family'] must match get_metric_spec('revenue_per_visitor').metric_family."""
        gt = revenue_experiment.ground_truth
        expected = get_metric_spec("revenue_per_visitor").metric_family
        assert gt["metric_family"] == expected

    def test_revenue_per_visitor_effect_components_exact_keys(
        self, revenue_experiment: ExperimentData
    ) -> None:
        """effect_components for revenue_per_visitor segment experiment must have exactly {'conv_effect', 'aov_effect'}."""
        gt = revenue_experiment.ground_truth
        assert "effect_components" in gt
        components = gt["effect_components"]
        assert isinstance(components, dict)
        assert set(components.keys()) == {"conv_effect", "aov_effect"}

