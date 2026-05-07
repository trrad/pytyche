"""Tests for V2 generator core — feature sampling stage.

Tasks:
  2.1  Mixed-feature schema: generated DataFrame has correct columns and dtypes
       for continuous, categorical, and binary features in both copula and
       mixture strategies.
  2.2  Gaussian copula correlation: non-identity correlation matrix produces
       measurable pairwise dependency in sampled covariates.
  2.3  Mixture-of-populations: cluster-conditional distributions produce
       cluster-driven covariate correlation with configurable cluster proportions.

These are RED-phase tests.  ``sample_features`` is not yet implemented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.conftest import RECOVERY, STATISTICAL

from pytyche.v2.generate_core import (
    CopulaConfig,
    FeatureSpec,
    MixtureConfig,
    sample_features,
)


# ---------------------------------------------------------------------------
# Task 2.1 — Mixed-feature schema
# ---------------------------------------------------------------------------


class TestCopulaFeatureSchema:
    """Copula-sampled DataFrame has correct columns, dtypes, and shape."""

    @pytest.fixture(scope="class")
    def mixed_copula_config(self) -> CopulaConfig:
        features = (
            FeatureSpec(name="age", kind="continuous"),
            FeatureSpec(name="device", kind="categorical"),
            FeatureSpec(name="is_mobile", kind="binary"),
        )
        # Identity correlation — schema test, not dependency test.
        return CopulaConfig(features=features, correlation=np.eye(3))

    @pytest.fixture(scope="class")
    def copula_df(self, mixed_copula_config: CopulaConfig) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        return sample_features(mixed_copula_config, rng, n=500)

    def test_copula_schema_has_all_feature_columns(
        self, copula_df: pd.DataFrame, mixed_copula_config: CopulaConfig
    ) -> None:
        expected_columns = [f.name for f in mixed_copula_config.features]
        for col in expected_columns:
            assert col in copula_df.columns, f"Missing column: {col}"

    def test_copula_schema_has_no_extra_columns(
        self, copula_df: pd.DataFrame, mixed_copula_config: CopulaConfig
    ) -> None:
        expected_columns = {f.name for f in mixed_copula_config.features}
        actual_columns = set(copula_df.columns)
        assert actual_columns == expected_columns

    def test_copula_continuous_column_is_float(
        self, copula_df: pd.DataFrame
    ) -> None:
        assert pd.api.types.is_float_dtype(copula_df["age"])

    def test_copula_categorical_column_is_categorical_or_object(
        self, copula_df: pd.DataFrame
    ) -> None:
        dtype = copula_df["device"].dtype
        assert pd.api.types.is_categorical_dtype(dtype) or pd.api.types.is_object_dtype(dtype), (
            f"Expected categorical or object dtype for 'device', got {dtype}"
        )

    def test_copula_binary_column_is_bool(
        self, copula_df: pd.DataFrame
    ) -> None:
        assert copula_df["is_mobile"].dtype == np.dtype("bool")

    def test_copula_shape_matches_n(
        self, copula_df: pd.DataFrame
    ) -> None:
        assert copula_df.shape == (500, 3)

    def test_copula_schema_control_arm_matches_treatment_arm(
        self, mixed_copula_config: CopulaConfig
    ) -> None:
        """Both variants (separate rng calls) share the same column set."""
        rng = np.random.default_rng(0)
        df_ctrl = sample_features(mixed_copula_config, rng, n=200)
        df_treat = sample_features(mixed_copula_config, rng, n=200)
        assert set(df_ctrl.columns) == set(df_treat.columns)
        assert df_ctrl.dtypes.to_dict() == df_treat.dtypes.to_dict()


class TestMixtureFeatureSchema:
    """Mixture-sampled DataFrame has correct columns, dtypes, and shape."""

    @pytest.fixture(scope="class")
    def mixed_mixture_config(self) -> MixtureConfig:
        features = (
            FeatureSpec(name="spend", kind="continuous"),
            FeatureSpec(name="category", kind="categorical"),
            FeatureSpec(name="loyalty", kind="binary"),
        )
        cluster_params = (
            {"spend_mean": 50.0, "spend_std": 10.0, "category_probs": {"A": 0.7, "B": 0.3}, "loyalty_prob": 0.8},
            {"spend_mean": 150.0, "spend_std": 30.0, "category_probs": {"A": 0.2, "B": 0.8}, "loyalty_prob": 0.2},
        )
        return MixtureConfig(
            features=features,
            weights=(0.6, 0.4),
            cluster_params=cluster_params,
        )

    @pytest.fixture(scope="class")
    def mixture_df(self, mixed_mixture_config: MixtureConfig) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        return sample_features(mixed_mixture_config, rng, n=500)

    def test_mixture_schema_has_all_feature_columns(
        self, mixture_df: pd.DataFrame, mixed_mixture_config: MixtureConfig
    ) -> None:
        expected_columns = [f.name for f in mixed_mixture_config.features]
        for col in expected_columns:
            assert col in mixture_df.columns, f"Missing column: {col}"

    def test_mixture_schema_has_no_extra_columns(
        self, mixture_df: pd.DataFrame, mixed_mixture_config: MixtureConfig
    ) -> None:
        expected_columns = {f.name for f in mixed_mixture_config.features} | {"cluster_id"}
        actual_columns = set(mixture_df.columns)
        assert actual_columns == expected_columns

    def test_mixture_continuous_column_is_float(
        self, mixture_df: pd.DataFrame
    ) -> None:
        assert pd.api.types.is_float_dtype(mixture_df["spend"])

    def test_mixture_categorical_column_is_categorical_or_object(
        self, mixture_df: pd.DataFrame
    ) -> None:
        dtype = mixture_df["category"].dtype
        assert pd.api.types.is_categorical_dtype(dtype) or pd.api.types.is_object_dtype(dtype), (
            f"Expected categorical or object dtype for 'category', got {dtype}"
        )

    def test_mixture_binary_column_is_bool(
        self, mixture_df: pd.DataFrame
    ) -> None:
        assert mixture_df["loyalty"].dtype == np.dtype("bool")

    def test_mixture_shape_matches_n(
        self, mixture_df: pd.DataFrame
    ) -> None:
        # 3 feature columns + cluster_id column = 4 columns total.
        assert mixture_df.shape == (500, 4)

    def test_mixture_schema_control_arm_matches_treatment_arm(
        self, mixed_mixture_config: MixtureConfig
    ) -> None:
        """Both variants share the same column set."""
        rng = np.random.default_rng(0)
        df_ctrl = sample_features(mixed_mixture_config, rng, n=200)
        df_treat = sample_features(mixed_mixture_config, rng, n=200)
        assert set(df_ctrl.columns) == set(df_treat.columns)
        assert df_ctrl.dtypes.to_dict() == df_treat.dtypes.to_dict()


# ---------------------------------------------------------------------------
# Task 2.2 — Gaussian copula correlation
# ---------------------------------------------------------------------------


class TestCopulaCorrelation:
    """Non-identity correlation matrix produces measurable pairwise dependency."""

    @pytest.fixture(scope="class")
    def correlated_copula_df(self) -> pd.DataFrame:
        """Sample a large DataFrame with a strong positive correlation (r=0.8)."""
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        corr = np.array([[1.0, 0.8], [0.8, 1.0]])
        config = CopulaConfig(features=features, correlation=corr)
        rng = np.random.default_rng(42)
        return sample_features(config, rng, n=5000)

    @pytest.fixture(scope="class")
    def uncorrelated_copula_df(self) -> pd.DataFrame:
        """Sample a large DataFrame with identity (zero) correlation."""
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        config = CopulaConfig(features=features, correlation=np.eye(2))
        rng = np.random.default_rng(42)
        return sample_features(config, rng, n=5000)

    def test_correlated_copula_has_measurable_pairwise_pearson_r(
        self, correlated_copula_df: pd.DataFrame
    ) -> None:
        """Pearson r between x1 and x2 is close to configured 0.8.

        Uses RECOVERY tolerance — empirical r from 5k samples should recover
        the configured rho within 0.1.
        """
        r = float(correlated_copula_df["x1"].corr(correlated_copula_df["x2"]))
        assert abs(r - 0.8) < RECOVERY, (
            f"Expected Pearson r ≈ 0.8 (within {RECOVERY}), got {r:.4f}"
        )

    def test_correlated_copula_r_substantially_above_zero(
        self, correlated_copula_df: pd.DataFrame
    ) -> None:
        """Empirical r is substantially positive — not a near-zero identity result."""
        r = float(correlated_copula_df["x1"].corr(correlated_copula_df["x2"]))
        # With rho=0.8 and n=5000, r should be well above 0.5.
        assert r > 0.5, f"Expected r > 0.5 for configured rho=0.8, got {r:.4f}"

    def test_identity_copula_r_is_near_zero(
        self, uncorrelated_copula_df: pd.DataFrame
    ) -> None:
        """Identity correlation matrix produces near-zero empirical Pearson r.

        With n=5000 the Monte Carlo error on r is ~1/sqrt(5000) ≈ 0.014.
        RECOVERY=0.1 is a generous bound.
        """
        r = float(uncorrelated_copula_df["x1"].corr(uncorrelated_copula_df["x2"]))
        assert abs(r) < RECOVERY, (
            f"Expected |r| < {RECOVERY} for identity copula, got {r:.4f}"
        )

    def test_negative_correlation_is_measurably_negative(self) -> None:
        """Negative configured rho produces measurably negative empirical r."""
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        corr = np.array([[1.0, -0.7], [-0.7, 1.0]])
        config = CopulaConfig(features=features, correlation=corr)
        rng = np.random.default_rng(99)
        df = sample_features(config, rng, n=5000)
        r = float(df["x1"].corr(df["x2"]))
        assert r < -0.4, f"Expected r < -0.4 for configured rho=-0.7, got {r:.4f}"


# ---------------------------------------------------------------------------
# Task 2.3 — Mixture-of-populations
# ---------------------------------------------------------------------------


class TestMixtureClusterCorrelation:
    """Cluster-conditional sampling produces cluster-driven covariate correlation."""

    @pytest.fixture(scope="class")
    def two_cluster_config(self) -> MixtureConfig:
        """Two well-separated clusters: 'bargain hunters' vs 'impulse buyers'.

        Cluster 0 (weight=0.6): low spend, high loyalty.
        Cluster 1 (weight=0.4): high spend, low loyalty.

        This creates negative spend–loyalty correlation driven by cluster membership.
        """
        features = (
            FeatureSpec(name="spend", kind="continuous"),
            FeatureSpec(name="loyalty", kind="continuous"),
        )
        cluster_params = (
            {"spend_mean": 20.0, "spend_std": 5.0, "loyalty_mean": 0.9, "loyalty_std": 0.05},
            {"spend_mean": 200.0, "spend_std": 30.0, "loyalty_mean": 0.1, "loyalty_std": 0.05},
        )
        return MixtureConfig(
            features=features,
            weights=(0.6, 0.4),
            cluster_params=cluster_params,
        )

    @pytest.fixture(scope="class")
    def mixture_df(self, two_cluster_config: MixtureConfig) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        return sample_features(two_cluster_config, rng, n=5000)

    def test_mixture_cluster_membership_column_present(
        self, mixture_df: pd.DataFrame
    ) -> None:
        """Sampled DataFrame includes a cluster_id column for diagnostics."""
        assert "cluster_id" in mixture_df.columns

    def test_mixture_cluster_proportions_match_weights(
        self, mixture_df: pd.DataFrame, two_cluster_config: MixtureConfig
    ) -> None:
        """Realized cluster proportions recover configured weights.

        With n=5000 and weights (0.6, 0.4), realized proportions should be
        within RECOVERY=0.1 of configured values.
        """
        counts = mixture_df["cluster_id"].value_counts(normalize=True).sort_index()
        assert abs(counts.iloc[0] - 0.6) < RECOVERY, (
            f"Cluster 0 proportion {counts.iloc[0]:.3f} not within {RECOVERY} of 0.6"
        )
        assert abs(counts.iloc[1] - 0.4) < RECOVERY, (
            f"Cluster 1 proportion {counts.iloc[1]:.3f} not within {RECOVERY} of 0.4"
        )

    def test_mixture_produces_cluster_driven_correlation(
        self, mixture_df: pd.DataFrame
    ) -> None:
        """Pearson r between spend and loyalty is measurably negative.

        Clusters are separated by design so r should be well below zero.
        """
        r = float(mixture_df["spend"].corr(mixture_df["loyalty"]))
        assert r < -0.3, (
            f"Expected r < -0.3 for well-separated clusters, got {r:.4f}"
        )

    def test_cluster_conditional_means_match_configured_params(
        self, mixture_df: pd.DataFrame, two_cluster_config: MixtureConfig
    ) -> None:
        """Per-cluster empirical means recover configured cluster_params.

        Uses RECOVERY tolerance — should recover within 0.1 for continuous
        features with large n.
        """
        for cluster_idx, params in enumerate(two_cluster_config.cluster_params):
            cluster_rows = mixture_df[mixture_df["cluster_id"] == cluster_idx]
            assert len(cluster_rows) > 0, f"No rows for cluster {cluster_idx}"

            empirical_spend_mean = float(cluster_rows["spend"].mean())
            configured_spend_mean = params["spend_mean"]
            assert abs(empirical_spend_mean - configured_spend_mean) < RECOVERY * 10, (
                f"Cluster {cluster_idx}: empirical spend mean {empirical_spend_mean:.2f} "
                f"not within {RECOVERY * 10} of configured {configured_spend_mean}"
            )

            empirical_loyalty_mean = float(cluster_rows["loyalty"].mean())
            configured_loyalty_mean = params["loyalty_mean"]
            assert abs(empirical_loyalty_mean - configured_loyalty_mean) < RECOVERY, (
                f"Cluster {cluster_idx}: empirical loyalty mean {empirical_loyalty_mean:.3f} "
                f"not within {RECOVERY} of configured {configured_loyalty_mean}"
            )


class TestMixtureClusterProportions:
    """Cluster proportions are configurable and accurately reflected in samples."""

    def test_equal_weight_mixture_has_balanced_clusters(self) -> None:
        """50/50 weights produce roughly balanced cluster membership."""
        features = (FeatureSpec(name="x", kind="continuous"),)
        config = MixtureConfig(
            features=features,
            weights=(0.5, 0.5),
            cluster_params=(
                {"x_mean": 0.0, "x_std": 0.1},
                {"x_mean": 10.0, "x_std": 0.1},
            ),
        )
        rng = np.random.default_rng(7)
        df = sample_features(config, rng, n=4000)
        counts = df["cluster_id"].value_counts(normalize=True).sort_index()
        assert abs(counts.iloc[0] - 0.5) < RECOVERY
        assert abs(counts.iloc[1] - 0.5) < RECOVERY

    def test_skewed_weight_mixture_has_skewed_cluster_membership(self) -> None:
        """90/10 weights produce heavily skewed cluster membership."""
        features = (FeatureSpec(name="x", kind="continuous"),)
        config = MixtureConfig(
            features=features,
            weights=(0.9, 0.1),
            cluster_params=(
                {"x_mean": 0.0, "x_std": 0.1},
                {"x_mean": 10.0, "x_std": 0.1},
            ),
        )
        rng = np.random.default_rng(13)
        df = sample_features(config, rng, n=4000)
        counts = df["cluster_id"].value_counts(normalize=True).sort_index()
        assert abs(counts.iloc[0] - 0.9) < RECOVERY
        assert abs(counts.iloc[1] - 0.1) < RECOVERY

    def test_three_cluster_mixture_proportions(self) -> None:
        """Three clusters with (0.2, 0.5, 0.3) weights produce correct proportions."""
        features = (FeatureSpec(name="x", kind="continuous"),)
        config = MixtureConfig(
            features=features,
            weights=(0.2, 0.5, 0.3),
            cluster_params=(
                {"x_mean": 0.0, "x_std": 0.1},
                {"x_mean": 5.0, "x_std": 0.1},
                {"x_mean": 10.0, "x_std": 0.1},
            ),
        )
        rng = np.random.default_rng(21)
        df = sample_features(config, rng, n=6000)
        counts = df["cluster_id"].value_counts(normalize=True).sort_index()
        for cluster_idx, expected_prop in enumerate([0.2, 0.5, 0.3]):
            assert abs(counts.iloc[cluster_idx] - expected_prop) < RECOVERY, (
                f"Cluster {cluster_idx}: proportion {counts.iloc[cluster_idx]:.3f} "
                f"not within {RECOVERY} of {expected_prop}"
            )


# ---------------------------------------------------------------------------
# Task 2.4 — Reproducibility
# ---------------------------------------------------------------------------


class TestCopulaReproducibility:
    """Same seed yields identical copula feature matrices; different seed differs."""

    @pytest.fixture(scope="class")
    def copula_config(self) -> CopulaConfig:
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="categorical"),
            FeatureSpec(name="x3", kind="binary"),
        )
        corr = np.array([
            [1.0, 0.5, -0.3],
            [0.5, 1.0, 0.2],
            [-0.3, 0.2, 1.0],
        ])
        return CopulaConfig(features=features, correlation=corr)

    def test_same_seed_yields_identical_copula_dataframe(
        self, copula_config: CopulaConfig
    ) -> None:
        """Two calls with the same seed produce byte-identical DataFrames."""
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        df_a = sample_features(copula_config, rng_a, n=200)
        df_b = sample_features(copula_config, rng_b, n=200)
        pd.testing.assert_frame_equal(df_a, df_b)

    def test_different_seed_yields_different_copula_dataframe(
        self, copula_config: CopulaConfig
    ) -> None:
        """Two calls with different seeds produce different DataFrames."""
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(99)
        df_a = sample_features(copula_config, rng_a, n=200)
        df_b = sample_features(copula_config, rng_b, n=200)
        # At least the continuous column must differ.
        assert not df_a["x1"].equals(df_b["x1"]), (
            "Expected different continuous values for different seeds"
        )


class TestMixtureReproducibility:
    """Same seed yields identical mixture feature matrices; different seed differs.

    NOTE: Mixture sampling is not yet implemented (task 3.3).
    These tests will remain RED until mixture sampling is implemented.
    """

    @pytest.fixture(scope="class")
    def mixture_config(self) -> MixtureConfig:
        features = (
            FeatureSpec(name="spend", kind="continuous"),
            FeatureSpec(name="loyalty", kind="binary"),
        )
        cluster_params = (
            {"spend_mean": 50.0, "spend_std": 10.0, "loyalty_prob": 0.8},
            {"spend_mean": 150.0, "spend_std": 30.0, "loyalty_prob": 0.2},
        )
        return MixtureConfig(
            features=features,
            weights=(0.6, 0.4),
            cluster_params=cluster_params,
        )

    def test_same_seed_yields_identical_mixture_dataframe(
        self, mixture_config: MixtureConfig
    ) -> None:
        """Two calls with the same seed produce byte-identical DataFrames."""
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        df_a = sample_features(mixture_config, rng_a, n=200)
        df_b = sample_features(mixture_config, rng_b, n=200)
        pd.testing.assert_frame_equal(df_a, df_b)

    def test_different_seed_yields_different_mixture_dataframe(
        self, mixture_config: MixtureConfig
    ) -> None:
        """Two calls with different seeds produce different DataFrames."""
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(99)
        df_a = sample_features(mixture_config, rng_a, n=200)
        df_b = sample_features(mixture_config, rng_b, n=200)
        assert not df_a["spend"].equals(df_b["spend"]), (
            "Expected different spend values for different seeds"
        )
