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

import numpy as np
import pandas as pd
import pytest

from tests.conftest import RECOVERY, STATISTICAL
from pytyche.contracts import ExperimentData, VariantData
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
            effect_fn=effect_fn,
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

    def test_effect_fn_reference_stored_in_ground_truth(
        self, experiment: ExperimentData
    ) -> None:
        """ground_truth must include the effect_fn callable reference."""
        gt = experiment.ground_truth
        assert gt is not None
        assert "effect_fn" in gt
        assert callable(gt["effect_fn"])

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
            effect_fn=effect_fn,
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
            effect_fn=effect_fn,
            feature_config=self.FEATURE_CONFIG,
            seed=1,
        )
        r2 = generate_custom_hte_experiment(
            n_visitors=1000,
            base_conv=0.10,
            effect_fn=effect_fn,
            feature_config=self.FEATURE_CONFIG,
            seed=2,
        )
        ctrl1 = next(v for v in r1.variants if v.name == "control")
        ctrl2 = next(v for v in r2.variants if v.name == "control")
        assert not (
            ctrl1.visitors["converted"].values == ctrl2.visitors["converted"].values
        ).all()
