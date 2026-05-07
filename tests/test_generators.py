"""
Tests for pytyche.tests.generators — synthetic data factories.

TDD: Tests were written before production code.
"""

import numpy as np
import pandas as pd
import pytest

from tests.generators import (
    make_binary_experiment,
    make_hte_experiment,
    make_revenue_experiment,
)
from pytyche.contracts import ExperimentData, VariantData


# ---------------------------------------------------------------------------
# DataFrame column contract
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = {
    "visitor_id",
    "experiment_id",
    "variant",
    "converted",
    "revenue",
    "orders_count",
    "sessions_count",
}


def assert_visitor_df_shape(df: pd.DataFrame, expected_rows: int) -> None:
    """Assert DataFrame has required columns and expected row count."""
    assert isinstance(df, pd.DataFrame)
    assert len(df) == expected_rows
    missing = REQUIRED_COLUMNS - set(df.columns)
    assert missing == set(), f"Missing columns: {missing}"


# ---------------------------------------------------------------------------
# make_binary_experiment
# ---------------------------------------------------------------------------


class TestMakeBinaryExperiment:
    def test_returns_experiment_data(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        assert isinstance(result, ExperimentData)

    def test_has_two_variants(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        assert len(result.variants) == 2

    def test_variant_names(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        names = [v.name for v in result.variants]
        assert "control" in names
        assert "treatment" in names

    def test_control_visitor_count(self) -> None:
        result = make_binary_experiment(
            n_control=200, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        control = next(v for v in result.variants if v.name == "control")
        assert control.n_visitors == 200
        assert len(control.visitors) == 200

    def test_treatment_visitor_count(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=150, p_control=0.10, p_treat=0.12, seed=42
        )
        treatment = next(v for v in result.variants if v.name == "treatment")
        assert treatment.n_visitors == 150
        assert len(treatment.visitors) == 150

    def test_control_df_has_required_columns(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        control = next(v for v in result.variants if v.name == "control")
        assert_visitor_df_shape(control.visitors, 100)

    def test_treatment_df_has_required_columns(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        treatment = next(v for v in result.variants if v.name == "treatment")
        assert_visitor_df_shape(treatment.visitors, 100)

    def test_binary_revenue_is_zero(self) -> None:
        result = make_binary_experiment(
            n_control=500, n_treat=500, p_control=0.10, p_treat=0.12, seed=42
        )
        for variant in result.variants:
            assert (variant.visitors["revenue"] == 0).all()
            assert variant.total_revenue == 0.0

    def test_converted_column_is_binary(self) -> None:
        result = make_binary_experiment(
            n_control=200, n_treat=200, p_control=0.20, p_treat=0.25, seed=42
        )
        for variant in result.variants:
            values = variant.visitors["converted"].unique()
            assert set(values).issubset({0, 1})

    def test_n_conversions_matches_df(self) -> None:
        result = make_binary_experiment(
            n_control=300, n_treat=300, p_control=0.15, p_treat=0.20, seed=42
        )
        for variant in result.variants:
            assert variant.n_conversions == int(variant.visitors["converted"].sum())

    def test_ground_truth_is_populated(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.15, seed=42
        )
        assert result.ground_truth is not None

    def test_ground_truth_contains_p_control(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.15, seed=42
        )
        assert result.ground_truth["p_control"] == 0.10

    def test_ground_truth_contains_p_treat(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.15, seed=42
        )
        assert result.ground_truth["p_treat"] == 0.15

    def test_ground_truth_contains_true_lift(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.15, seed=42
        )
        expected_lift = 0.15 - 0.10
        assert abs(result.ground_truth["true_lift"] - expected_lift) < 1e-10

    def test_seeded_runs_are_reproducible(self) -> None:
        r1 = make_binary_experiment(
            n_control=200, n_treat=200, p_control=0.10, p_treat=0.15, seed=99
        )
        r2 = make_binary_experiment(
            n_control=200, n_treat=200, p_control=0.10, p_treat=0.15, seed=99
        )
        for v1, v2 in zip(r1.variants, r2.variants):
            pd.testing.assert_frame_equal(v1.visitors, v2.visitors)

    def test_different_seeds_produce_different_data(self) -> None:
        r1 = make_binary_experiment(
            n_control=500, n_treat=500, p_control=0.10, p_treat=0.15, seed=1
        )
        r2 = make_binary_experiment(
            n_control=500, n_treat=500, p_control=0.10, p_treat=0.15, seed=2
        )
        control1 = next(v for v in r1.variants if v.name == "control")
        control2 = next(v for v in r2.variants if v.name == "control")
        # Converted arrays should differ for different seeds
        assert not (control1.visitors["converted"].values == control2.visitors["converted"].values).all()

    def test_experiment_id_is_set(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        assert isinstance(result.experiment_id, str)
        assert len(result.experiment_id) > 0

    def test_metric_is_conversion_rate(self) -> None:
        result = make_binary_experiment(
            n_control=100, n_treat=100, p_control=0.10, p_treat=0.12, seed=42
        )
        assert result.metric == "conversion_rate"


# ---------------------------------------------------------------------------
# make_revenue_experiment
# ---------------------------------------------------------------------------


class TestMakeRevenueExperiment:
    def test_returns_experiment_data(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        assert isinstance(result, ExperimentData)

    def test_has_two_variants(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        assert len(result.variants) == 2

    def test_variant_names(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        names = [v.name for v in result.variants]
        assert "control" in names
        assert "treatment" in names

    def test_total_visitor_count(self) -> None:
        result = make_revenue_experiment(
            n=400, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        total = sum(v.n_visitors for v in result.variants)
        assert total == 400

    def test_df_has_required_columns(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        for variant in result.variants:
            assert_visitor_df_shape(variant.visitors, variant.n_visitors)

    def test_converters_have_positive_revenue(self) -> None:
        result = make_revenue_experiment(
            n=1000, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        for variant in result.variants:
            df = variant.visitors
            converters = df[df["converted"] == 1]
            assert (converters["revenue"] > 0).all()

    def test_non_converters_have_zero_revenue(self) -> None:
        result = make_revenue_experiment(
            n=1000, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        for variant in result.variants:
            df = variant.visitors
            non_converters = df[df["converted"] == 0]
            assert (non_converters["revenue"] == 0.0).all()

    def test_ground_truth_is_populated(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        assert result.ground_truth is not None

    def test_ground_truth_contains_conv_rate(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.12, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        assert result.ground_truth["conv_rate"] == 0.12

    def test_ground_truth_contains_aov_median(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=75.0, aov_sigma=0.5, seed=42
        )
        assert result.ground_truth["aov_median"] == 75.0

    def test_ground_truth_contains_aov_sigma(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.8, seed=42
        )
        assert result.ground_truth["aov_sigma"] == 0.8

    def test_ground_truth_contains_true_rpv(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        # true_rpv is E[revenue per visitor] = conv_rate * median (log-normal median = exp(mu))
        assert "true_rpv" in result.ground_truth
        assert result.ground_truth["true_rpv"] > 0

    def test_metric_is_revenue_per_visitor(self) -> None:
        result = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        assert result.metric == "revenue_per_visitor"

    def test_seeded_runs_are_reproducible(self) -> None:
        r1 = make_revenue_experiment(
            n=300, conv_rate=0.15, aov_median=60.0, aov_sigma=0.6, seed=7
        )
        r2 = make_revenue_experiment(
            n=300, conv_rate=0.15, aov_median=60.0, aov_sigma=0.6, seed=7
        )
        for v1, v2 in zip(r1.variants, r2.variants):
            pd.testing.assert_frame_equal(v1.visitors, v2.visitors)

    def test_different_seeds_produce_different_data(self) -> None:
        r1 = make_revenue_experiment(
            n=500, conv_rate=0.20, aov_median=50.0, aov_sigma=0.5, seed=10
        )
        r2 = make_revenue_experiment(
            n=500, conv_rate=0.20, aov_median=50.0, aov_sigma=0.5, seed=11
        )
        c1 = next(v for v in r1.variants if v.name == "control")
        c2 = next(v for v in r2.variants if v.name == "control")
        assert not (c1.visitors["revenue"].values == c2.visitors["revenue"].values).all()

    # Noise tier tests

    def test_default_noise_is_clean(self) -> None:
        """No noise by default — same as noise='clean'."""
        r1 = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        r2 = make_revenue_experiment(
            n=200, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42, noise="clean"
        )
        for v1, v2 in zip(r1.variants, r2.variants):
            pd.testing.assert_frame_equal(v1.visitors, v2.visitors)

    def test_realistic_noise_changes_revenue(self) -> None:
        """realistic noise tier produces different revenue than clean."""
        clean = make_revenue_experiment(
            n=1000, conv_rate=0.20, aov_median=50.0, aov_sigma=0.5, seed=42
        )
        noisy = make_revenue_experiment(
            n=1000, conv_rate=0.20, aov_median=50.0, aov_sigma=0.5, seed=42, noise="realistic"
        )
        c_clean = next(v for v in clean.variants if v.name == "control")
        c_noisy = next(v for v in noisy.variants if v.name == "control")
        # Revenue values should differ (noise was added)
        assert not (c_clean.visitors["revenue"].values == c_noisy.visitors["revenue"].values).all()

    def test_noisy_tier_produces_higher_variance_than_realistic(self) -> None:
        """noisy tier revenue variance > realistic tier revenue variance."""
        n = 2000
        realistic = make_revenue_experiment(
            n=n, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="realistic"
        )
        noisy_exp = make_revenue_experiment(
            n=n, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="noisy"
        )
        # Compare variance across all visitors (revenue column includes zeros for non-converters)
        r_var = np.var(np.concatenate([v.visitors["revenue"].values for v in realistic.variants]))
        n_var = np.var(np.concatenate([v.visitors["revenue"].values for v in noisy_exp.variants]))
        assert n_var > r_var

    def test_clean_noise_tier_lower_variance_than_realistic(self) -> None:
        """clean tier revenue variance < realistic tier variance for large n."""
        n = 2000
        clean = make_revenue_experiment(
            n=n, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="clean"
        )
        realistic = make_revenue_experiment(
            n=n, conv_rate=0.30, aov_median=50.0, aov_sigma=0.5, seed=42, noise="realistic"
        )
        c_var = np.var(np.concatenate([v.visitors["revenue"].values for v in clean.variants]))
        r_var = np.var(np.concatenate([v.visitors["revenue"].values for v in realistic.variants]))
        assert r_var > c_var

    def test_invalid_noise_tier_raises(self) -> None:
        with pytest.raises((ValueError, KeyError)):
            make_revenue_experiment(
                n=100, conv_rate=0.10, aov_median=50.0, aov_sigma=0.5, seed=42, noise="invalid"
            )


# ---------------------------------------------------------------------------
# make_hte_experiment
# ---------------------------------------------------------------------------


class TestMakeHteExperiment:
    def test_returns_experiment_data(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        assert isinstance(result, ExperimentData)

    def test_has_two_variants(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        assert len(result.variants) == 2

    def test_variant_names(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        names = [v.name for v in result.variants]
        assert "control" in names
        assert "treatment" in names

    def test_df_has_required_columns(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        for variant in result.variants:
            assert_visitor_df_shape(variant.visitors, variant.n_visitors)

    def test_hte_feature_column_present_in_df(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        for variant in result.variants:
            assert "device_type" in variant.visitors.columns

    def test_hte_feature_values_match_hte_map_keys(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        for variant in result.variants:
            unique_values = set(variant.visitors["device_type"].unique())
            assert unique_values.issubset({"mobile", "desktop"})

    def test_ground_truth_is_populated(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        assert result.ground_truth is not None

    def test_ground_truth_contains_base_effect(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.07,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        assert result.ground_truth["base_effect"] == 0.07

    def test_ground_truth_contains_segment_effects(self) -> None:
        hte_map = {"mobile": 0.10, "desktop": 0.02}
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map=hte_map,
            seed=42,
        )
        assert "segment_effects" in result.ground_truth
        assert result.ground_truth["segment_effects"] == hte_map

    def test_seeded_runs_are_reproducible(self) -> None:
        kwargs = dict(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=55,
        )
        r1 = make_hte_experiment(**kwargs)
        r2 = make_hte_experiment(**kwargs)
        for v1, v2 in zip(r1.variants, r2.variants):
            pd.testing.assert_frame_equal(v1.visitors, v2.visitors)

    def test_different_seeds_produce_different_data(self) -> None:
        r1 = make_hte_experiment(
            n=600,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=1,
        )
        r2 = make_hte_experiment(
            n=600,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=2,
        )
        c1 = next(v for v in r1.variants if v.name == "control")
        c2 = next(v for v in r2.variants if v.name == "control")
        assert not (c1.visitors["converted"].values == c2.visitors["converted"].values).all()

    def test_treatment_effect_planted_in_data(self) -> None:
        """With large n, treatment should have higher conversion than control for positive effect."""
        result = make_hte_experiment(
            n=4000,
            base_effect=0.10,
            hte_feature="device_type",
            hte_map={"mobile": 0.15, "desktop": 0.08},
            seed=42,
        )
        control = next(v for v in result.variants if v.name == "control")
        treatment = next(v for v in result.variants if v.name == "treatment")
        control_rate = control.n_conversions / control.n_visitors
        treatment_rate = treatment.n_conversions / treatment.n_visitors
        assert treatment_rate > control_rate

    def test_metric_is_conversion_rate(self) -> None:
        result = make_hte_experiment(
            n=400,
            base_effect=0.05,
            hte_feature="device_type",
            hte_map={"mobile": 0.10, "desktop": 0.02},
            seed=42,
        )
        assert result.metric == "conversion_rate"
