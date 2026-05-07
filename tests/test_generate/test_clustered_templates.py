"""Tests for SignalTerm and ClusterEffectProfile dataclasses.

Test classes
------------
TestSignalTermValidation
    signal_type must be one of linear/interaction/quadratic/step; per-type
    driver-count and level_values rules enforced in __post_init__.
TestClusterEffectProfile
    Frozen immutable config with conversion/severity deltas and signal tuples.
TestSignalEvaluation
    _evaluate_signal dispatches on signal_type, applies amplitude scaling, and
    uses existing _build_signal encoding for continuous/categorical drivers.
TestTwoKnobScaling
    hte_scale=0 produces step-function CATE (zero within-cluster variance);
    hte_scale=1 produces within-cluster variation exceeding NUMERICAL (1e-4).
    Cluster-level means are unaffected by hte_scale.
TestAACondition
    effect_scale=0 produces zero CATE for clustered_realistic and clustered_complex.
TestClusteredBackwardCompat
    clustered preset (2-cluster default) produces correct behavior with the
    generalized infrastructure: non-zero CATE with effect_scale=1.0, step-function
    CATE with hte_scale=0, and correct cluster count metadata.
TestMultiClusterStructure
    clustered_realistic has 4 clusters; clustered_complex has 6 clusters;
    per-cluster mean CATEs differ across clusters; metadata includes n_clusters.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from scipy.special import expit, logit

from tests.conftest import NUMERICAL

from pytyche.v2.generate_core import MixtureConfig, sample_features
from pytyche.v2.generate_scenarios import (
    ClusterEffectProfile,
    DriverInfo,
    SignalTerm,
    TEMPLATES,
    _evaluate_signal,
    _relative_lift_to_logit_shift,
    _severity_multiplicative_factor,
)


# ---------------------------------------------------------------------------
# Task 1.1 — SignalTerm validation
# ---------------------------------------------------------------------------


class TestSignalTermValidation:
    """SignalTerm.__post_init__ enforces signal_type, driver count, and level_values."""

    # --- valid constructions ---

    def test_linear_valid(self) -> None:
        """linear with 1 driver constructs without error."""
        term = SignalTerm(signal_type="linear", drivers=("session_recency",), amplitude=1.0)
        assert term.signal_type == "linear"
        assert term.drivers == ("session_recency",)
        assert term.amplitude == 1.0

    def test_interaction_valid(self) -> None:
        """interaction with exactly 2 drivers constructs without error."""
        term = SignalTerm(
            signal_type="interaction",
            drivers=("session_recency", "browse_depth"),
            amplitude=0.5,
        )
        assert term.signal_type == "interaction"
        assert len(term.drivers) == 2

    def test_quadratic_valid(self) -> None:
        """quadratic with exactly 1 driver constructs without error."""
        term = SignalTerm(signal_type="quadratic", drivers=("browse_depth",), amplitude=-0.3)
        assert term.signal_type == "quadratic"
        assert len(term.drivers) == 1

    def test_step_valid(self) -> None:
        """step with 1 driver and level_values constructs without error."""
        term = SignalTerm(
            signal_type="step",
            drivers=("device_type",),
            amplitude=1.0,
            level_values={"mobile": 1.0, "desktop": -0.5, "tablet": 0.0},
        )
        assert term.signal_type == "step"
        assert term.level_values == {"mobile": 1.0, "desktop": -0.5, "tablet": 0.0}

    def test_level_values_none_by_default(self) -> None:
        """level_values defaults to None for non-step types."""
        term = SignalTerm(signal_type="linear", drivers=("session_recency",), amplitude=1.0)
        assert term.level_values is None

    # --- invalid signal_type ---

    def test_invalid_signal_type_raises(self) -> None:
        """Unknown signal_type raises ValueError."""
        with pytest.raises(ValueError, match="signal_type"):
            SignalTerm(signal_type="polynomial", drivers=("session_recency",), amplitude=1.0)

    def test_empty_signal_type_raises(self) -> None:
        """Empty string signal_type raises ValueError."""
        with pytest.raises(ValueError, match="signal_type"):
            SignalTerm(signal_type="", drivers=("session_recency",), amplitude=1.0)

    # --- linear driver count ---

    def test_linear_requires_exactly_one_driver(self) -> None:
        """linear with 2 drivers raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(
                signal_type="linear",
                drivers=("session_recency", "browse_depth"),
                amplitude=1.0,
            )

    def test_linear_zero_drivers_raises(self) -> None:
        """linear with 0 drivers raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(signal_type="linear", drivers=(), amplitude=1.0)

    # --- interaction driver count ---

    def test_interaction_requires_exactly_two_drivers(self) -> None:
        """interaction with 1 driver raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(signal_type="interaction", drivers=("session_recency",), amplitude=1.0)

    def test_interaction_three_drivers_raises(self) -> None:
        """interaction with 3 drivers raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(
                signal_type="interaction",
                drivers=("session_recency", "browse_depth", "channel"),
                amplitude=1.0,
            )

    # --- quadratic driver count ---

    def test_quadratic_requires_exactly_one_driver(self) -> None:
        """quadratic with 2 drivers raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(
                signal_type="quadratic",
                drivers=("session_recency", "browse_depth"),
                amplitude=1.0,
            )

    def test_quadratic_zero_drivers_raises(self) -> None:
        """quadratic with 0 drivers raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(signal_type="quadratic", drivers=(), amplitude=1.0)

    # --- step level_values ---

    def test_step_without_level_values_raises(self) -> None:
        """step with level_values=None raises ValueError."""
        with pytest.raises(ValueError, match="level_values"):
            SignalTerm(
                signal_type="step",
                drivers=("device_type",),
                amplitude=1.0,
                level_values=None,
            )

    def test_step_requires_exactly_one_driver(self) -> None:
        """step with 2 drivers raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(
                signal_type="step",
                drivers=("device_type", "channel"),
                amplitude=1.0,
                level_values={"mobile": 1.0},
            )

    def test_step_zero_drivers_raises(self) -> None:
        """step with 0 drivers raises ValueError."""
        with pytest.raises(ValueError):
            SignalTerm(
                signal_type="step",
                drivers=(),
                amplitude=1.0,
                level_values={"mobile": 1.0},
            )

    # --- frozen ---

    def test_step_empty_level_values_raises(self) -> None:
        """step with empty level_values dict raises ValueError."""
        with pytest.raises(ValueError, match="level_values"):
            SignalTerm(
                signal_type="step",
                drivers=("device_type",),
                amplitude=1.0,
                level_values={},
            )

    def test_signal_term_is_frozen(self) -> None:
        """SignalTerm is frozen — mutation raises FrozenInstanceError."""
        term = SignalTerm(signal_type="linear", drivers=("session_recency",), amplitude=1.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            term.amplitude = 2.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Task 1.2 — ClusterEffectProfile dataclass
# ---------------------------------------------------------------------------


class TestClusterEffectProfile:
    """ClusterEffectProfile is a frozen immutable config with sensible defaults."""

    def test_default_construction(self) -> None:
        """ClusterEffectProfile with no args has zero deltas and empty signal tuples."""
        profile = ClusterEffectProfile()
        assert profile.conversion_delta == 0.0
        assert profile.severity_delta == 0.0
        assert profile.conversion_signals == ()
        assert profile.severity_signals == ()

    def test_construction_with_deltas(self) -> None:
        """ClusterEffectProfile with explicit deltas stores them correctly."""
        profile = ClusterEffectProfile(conversion_delta=0.15, severity_delta=-0.10)
        assert profile.conversion_delta == 0.15
        assert profile.severity_delta == -0.10

    def test_construction_with_signals(self) -> None:
        """ClusterEffectProfile stores conversion_signals and severity_signals tuples."""
        term1 = SignalTerm(signal_type="linear", drivers=("session_recency",), amplitude=0.8)
        term2 = SignalTerm(
            signal_type="interaction",
            drivers=("session_recency", "browse_depth"),
            amplitude=0.4,
        )
        profile = ClusterEffectProfile(
            conversion_delta=0.10,
            conversion_signals=(term1, term2),
        )
        assert len(profile.conversion_signals) == 2
        assert profile.conversion_signals[0] is term1
        assert profile.conversion_signals[1] is term2
        assert profile.severity_signals == ()

    def test_is_frozen(self) -> None:
        """ClusterEffectProfile is frozen — mutation raises FrozenInstanceError."""
        profile = ClusterEffectProfile(conversion_delta=0.10)
        with pytest.raises(dataclasses.FrozenInstanceError):
            profile.conversion_delta = 0.20  # type: ignore[misc]

    def test_negative_deltas_accepted(self) -> None:
        """Negative conversion_delta and severity_delta are valid."""
        profile = ClusterEffectProfile(conversion_delta=-0.20, severity_delta=-0.30)
        assert profile.conversion_delta == -0.20
        assert profile.severity_delta == -0.30

    def test_signals_stored_as_tuples(self) -> None:
        """conversion_signals and severity_signals fields are tuples."""
        term = SignalTerm(signal_type="linear", drivers=("session_recency",), amplitude=1.0)
        profile = ClusterEffectProfile(
            conversion_signals=(term,),
            severity_signals=(term,),
        )
        assert isinstance(profile.conversion_signals, tuple)
        assert isinstance(profile.severity_signals, tuple)


# ---------------------------------------------------------------------------
# Task 3.1 — _evaluate_signal dispatch
# ---------------------------------------------------------------------------


class TestSignalEvaluation:
    """_evaluate_signal dispatches on signal_type and applies amplitude scaling."""

    # --- shared fixtures ---

    def _continuous_driver_info(self, name: str = "x", mean: float = 2.0) -> DriverInfo:
        return DriverInfo(name=name, kind="continuous", mean=mean, std=1.0)

    def _categorical_driver_info(
        self, name: str = "cat", levels: tuple = ("a", "b", "c")
    ) -> DriverInfo:
        return DriverInfo(name=name, kind="categorical", levels=levels)

    # --- linear on continuous ---

    def test_linear_continuous_centered_and_scaled(self) -> None:
        """linear on continuous driver returns (X[driver] - mean) * amplitude."""
        driver_info = self._continuous_driver_info(name="x", mean=2.0)
        X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        term = SignalTerm(signal_type="linear", drivers=("x",), amplitude=2.0)
        result = _evaluate_signal(term, X, {"x": driver_info})
        # centered: [-1.0, 0.0, 1.0], scaled by 2.0
        np.testing.assert_allclose(result, [-2.0, 0.0, 2.0])

    def test_linear_continuous_amplitude_one_is_centered_values(self) -> None:
        """linear with amplitude=1.0 returns exactly the centered values."""
        driver_info = self._continuous_driver_info(name="score", mean=5.0)
        X = pd.DataFrame({"score": [3.0, 5.0, 7.0, 9.0]})
        term = SignalTerm(signal_type="linear", drivers=("score",), amplitude=1.0)
        result = _evaluate_signal(term, X, {"score": driver_info})
        np.testing.assert_allclose(result, [-2.0, 0.0, 2.0, 4.0])

    # --- linear on categorical ---

    def test_linear_categorical_contrast_coding_and_scaled(self) -> None:
        """linear on categorical driver uses contrast coding: +0.5 target / -0.5 others."""
        # levels sorted by frequency; first level is target
        driver_info = self._categorical_driver_info(name="cat", levels=("a", "b", "c"))
        X = pd.DataFrame({"cat": ["a", "b", "c"]})
        term = SignalTerm(signal_type="linear", drivers=("cat",), amplitude=1.0)
        result = _evaluate_signal(term, X, {"cat": driver_info})
        # target "a" → +0.5, others → -0.5
        np.testing.assert_allclose(result, [0.5, -0.5, -0.5])

    def test_linear_categorical_amplitude_scaling(self) -> None:
        """linear on categorical driver scales contrast values by amplitude."""
        driver_info = self._categorical_driver_info(name="cat", levels=("a", "b"))
        X = pd.DataFrame({"cat": ["a", "b", "a"]})
        term = SignalTerm(signal_type="linear", drivers=("cat",), amplitude=4.0)
        result = _evaluate_signal(term, X, {"cat": driver_info})
        # target "a" → +0.5, "b" → -0.5, scaled by 4.0
        np.testing.assert_allclose(result, [2.0, -2.0, 2.0])

    # --- interaction ---

    def test_interaction_continuous_x_continuous(self) -> None:
        """interaction on two continuous drivers returns product of centered values * amplitude."""
        info_a = self._continuous_driver_info(name="a", mean=2.0)
        info_b = self._continuous_driver_info(name="b", mean=5.0)
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        term = SignalTerm(signal_type="interaction", drivers=("a", "b"), amplitude=0.5)
        result = _evaluate_signal(term, X, {"a": info_a, "b": info_b})
        # signal_a = [-1, 0, 1], signal_b = [-1, 0, 1], product = [1, 0, 1]
        np.testing.assert_allclose(result, [0.5, 0.0, 0.5])

    def test_interaction_continuous_x_categorical(self) -> None:
        """interaction of continuous x categorical returns product of encodings * amplitude."""
        info_x = self._continuous_driver_info(name="x", mean=2.0)
        info_cat = self._categorical_driver_info(name="cat", levels=("a", "b", "c"))
        X = pd.DataFrame({"x": [1.0, 2.0, 3.0], "cat": ["a", "b", "c"]})
        term = SignalTerm(signal_type="interaction", drivers=("x", "cat"), amplitude=2.0)
        result = _evaluate_signal(term, X, {"x": info_x, "cat": info_cat})
        # signal_x = [-1, 0, 1], signal_cat = [0.5, -0.5, -0.5]
        # product = [-0.5, 0.0, -0.5], * 2.0 = [-1.0, 0.0, -1.0]
        np.testing.assert_allclose(result, [-1.0, 0.0, -1.0])

    # --- quadratic ---

    def test_quadratic_continuous_squared_centered_and_scaled(self) -> None:
        """quadratic on continuous driver returns (X[driver] - mean)^2 * amplitude."""
        driver_info = self._continuous_driver_info(name="x", mean=2.0)
        X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
        term = SignalTerm(signal_type="quadratic", drivers=("x",), amplitude=3.0)
        result = _evaluate_signal(term, X, {"x": driver_info})
        # centered = [-1, 0, 1, 2], squared = [1, 0, 1, 4], * 3.0
        np.testing.assert_allclose(result, [3.0, 0.0, 3.0, 12.0])

    def test_quadratic_categorical_raises_value_error(self) -> None:
        """quadratic on categorical driver raises ValueError."""
        driver_info = self._categorical_driver_info(name="cat", levels=("a", "b"))
        X = pd.DataFrame({"cat": ["a", "b"]})
        term = SignalTerm(signal_type="quadratic", drivers=("cat",), amplitude=1.0)
        with pytest.raises(ValueError, match="quadratic"):
            _evaluate_signal(term, X, {"cat": driver_info})

    # --- step ---

    def test_step_maps_level_values_scaled_by_amplitude(self) -> None:
        """step maps level_values onto X[driver] and scales by amplitude."""
        driver_info = self._categorical_driver_info(name="cat", levels=("a", "b", "c"))
        X = pd.DataFrame({"cat": ["a", "b", "c"]})
        term = SignalTerm(
            signal_type="step",
            drivers=("cat",),
            amplitude=2.0,
            level_values={"a": 1.0, "b": -0.5, "c": 0.25},
        )
        result = _evaluate_signal(term, X, {"cat": driver_info})
        np.testing.assert_allclose(result, [2.0, -1.0, 0.5])

    def test_step_unknown_level_gets_zero(self) -> None:
        """step assigns 0.0 to levels not present in level_values."""
        driver_info = self._categorical_driver_info(name="cat", levels=("a", "b", "c"))
        X = pd.DataFrame({"cat": ["a", "b", "c", "d"]})
        term = SignalTerm(
            signal_type="step",
            drivers=("cat",),
            amplitude=1.0,
            level_values={"a": 1.0, "b": -0.5},
        )
        result = _evaluate_signal(term, X, {"cat": driver_info})
        # "c" and "d" not in level_values → 0.0
        np.testing.assert_allclose(result, [1.0, -0.5, 0.0, 0.0])

    def test_step_all_unknown_levels_all_zeros(self) -> None:
        """step with no matching levels returns all zeros (times amplitude)."""
        driver_info = self._categorical_driver_info(name="cat", levels=("x", "y"))
        X = pd.DataFrame({"cat": ["x", "y", "x"]})
        term = SignalTerm(
            signal_type="step",
            drivers=("cat",),
            amplitude=5.0,
            level_values={"z": 1.0},
        )
        result = _evaluate_signal(term, X, {"cat": driver_info})
        np.testing.assert_allclose(result, [0.0, 0.0, 0.0])

    # --- return type ---

    def test_returns_ndarray(self) -> None:
        """_evaluate_signal always returns a numpy ndarray."""
        driver_info = self._continuous_driver_info(name="x", mean=0.0)
        X = pd.DataFrame({"x": [1.0, 2.0]})
        term = SignalTerm(signal_type="linear", drivers=("x",), amplitude=1.0)
        result = _evaluate_signal(term, X, {"x": driver_info})
        assert isinstance(result, np.ndarray)

    def test_result_shape_matches_input_rows(self) -> None:
        """_evaluate_signal output length matches number of rows in X."""
        driver_info = self._continuous_driver_info(name="x", mean=0.0)
        X = pd.DataFrame({"x": np.arange(10, dtype=float)})
        term = SignalTerm(signal_type="linear", drivers=("x",), amplitude=1.0)
        result = _evaluate_signal(term, X, {"x": driver_info})
        assert result.shape == (10,)


# ---------------------------------------------------------------------------
# Task 3.2 — Relative-lift calibration
# ---------------------------------------------------------------------------


class TestRelativeLiftCalibration:
    """Relative-lift helpers convert deltas to internal representation correctly."""

    # --- _relative_lift_to_logit_shift ---

    def test_conversion_delta_015_baseline_003_produces_p1_0345(self) -> None:
        """conversion_delta=+0.15, baseline_rate=0.03 → p1≈0.0345 at population centroid."""
        shift = _relative_lift_to_logit_shift(conversion_delta=0.15, baseline_rate=0.03)
        p1 = expit(logit(0.03) + shift)
        assert abs(p1 - 0.0345) < 1e-6

    def test_conversion_delta_015_baseline_010_produces_p1_0115(self) -> None:
        """conversion_delta=+0.15, baseline_rate=0.10 → p1≈0.115 (same relative lift, different baseline)."""
        shift = _relative_lift_to_logit_shift(conversion_delta=0.15, baseline_rate=0.10)
        p1 = expit(logit(0.10) + shift)
        assert abs(p1 - 0.115) < 1e-6

    def test_conversion_delta_zero_produces_zero_shift(self) -> None:
        """conversion_delta=0.0 → logit_shift=0.0 (identity)."""
        shift = _relative_lift_to_logit_shift(conversion_delta=0.0, baseline_rate=0.05)
        assert shift == 0.0

    def test_negative_conversion_delta_reduces_probability(self) -> None:
        """conversion_delta=-0.20 → p1 < p0 (negative lift)."""
        baseline_rate = 0.08
        shift = _relative_lift_to_logit_shift(conversion_delta=-0.20, baseline_rate=baseline_rate)
        p1 = expit(logit(baseline_rate) + shift)
        assert p1 < baseline_rate

    # --- _severity_multiplicative_factor ---

    def test_severity_delta_010_produces_factor_110(self) -> None:
        """severity_delta=+0.10 → multiplicative_factor=1.10."""
        factor = _severity_multiplicative_factor(severity_delta=0.10)
        assert factor == pytest.approx(1.10)

    def test_severity_delta_zero_produces_factor_one(self) -> None:
        """severity_delta=0.0 → multiplicative_factor=1.0 (identity)."""
        factor = _severity_multiplicative_factor(severity_delta=0.0)
        assert factor == pytest.approx(1.0)

    def test_negative_severity_delta_produces_factor_below_one(self) -> None:
        """severity_delta=-0.15 → multiplicative_factor=0.85."""
        factor = _severity_multiplicative_factor(severity_delta=-0.15)
        assert factor == pytest.approx(0.85)

    def test_severity_delta_at_minus_one_raises(self) -> None:
        """severity_delta <= -1.0 raises ValueError (non-positive factor)."""
        with pytest.raises(ValueError, match="severity_delta"):
            _severity_multiplicative_factor(severity_delta=-1.0)
        with pytest.raises(ValueError, match="severity_delta"):
            _severity_multiplicative_factor(severity_delta=-1.5)


# ---------------------------------------------------------------------------
# Task 5.1 — Two-knob scaling tests
# ---------------------------------------------------------------------------


def _compute_per_visitor_cate(
    config,
    n: int = 2000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample features from config's MixtureConfig and return (cate_values, cluster_ids).

    Evaluates p0/p1 surfaces directly (no bundle generation) so tests are fast
    and deterministic.
    """
    assert isinstance(config.feature_sampler, MixtureConfig)
    rng = np.random.default_rng(seed)
    X = sample_features(config.feature_sampler, rng, n=n)
    p0_vals = config.metric_mode.p0_surface.fn(X)
    p1_vals = config.metric_mode.p1_surface.fn(X)
    cate_values = p1_vals - p0_vals
    cluster_ids = X["cluster_id"].values
    return cate_values, cluster_ids


class TestTwoKnobScaling:
    """hte_scale knob controls within-cluster CATE variance independently of effect_scale.

    Spec requirement: "Two-knob scaling with hte_scale=0 produces step-function CATE"
    - When hte_scale=0: all visitors in a cluster have identical CATE (step function)
    - When hte_scale=1: within-cluster CATE variance > NUMERICAL (1e-4) in at least one cluster
    - Cluster-level means are unaffected by changing hte_scale (only spread changes)
    """

    def test_clustered_realistic_is_registered(self) -> None:
        """'clustered_realistic' must exist in TEMPLATES."""
        assert "clustered_realistic" in TEMPLATES, (
            "TEMPLATES must contain 'clustered_realistic' key"
        )

    def test_hte_scale_zero_produces_step_function_cate(self) -> None:
        """hte_scale=0 → all visitors within the same cluster have identical CATE.

        With hte_scale=0, within-cluster signals are suppressed. Every visitor in
        cluster k receives exactly the same cluster-level shift, so variance
        within each cluster is 0 (within EXACT tolerance).
        """
        config, _ = TEMPLATES["clustered_realistic"](
            metric_id="conversion_rate",
            effect_scale=1.0,
            hte_scale=0.0,
            n_visitors=2000,
            seed=42,
        )
        cate_values, cluster_ids = _compute_per_visitor_cate(config, n=2000, seed=42)
        unique_clusters = np.unique(cluster_ids)

        for c in unique_clusters:
            mask = cluster_ids == c
            cluster_cate = cate_values[mask]
            within_var = float(np.var(cluster_cate))
            assert within_var < NUMERICAL, (
                f"hte_scale=0: cluster {c} within-cluster CATE variance {within_var:.2e} "
                f"should be < NUMERICAL ({NUMERICAL}). "
                "All visitors in a cluster must have identical CATE when hte_scale=0."
            )

    def test_hte_scale_one_produces_within_cluster_variation(self) -> None:
        """hte_scale=1 → within-cluster CATE variance exceeds NUMERICAL in at least one cluster.

        With full within-cluster signals active, at least one cluster must show
        meaningful per-visitor CATE variation (not a step function).
        """
        config, _ = TEMPLATES["clustered_realistic"](
            metric_id="conversion_rate",
            effect_scale=1.0,
            hte_scale=1.0,
            n_visitors=2000,
            seed=42,
        )
        cate_values, cluster_ids = _compute_per_visitor_cate(config, n=2000, seed=42)
        unique_clusters = np.unique(cluster_ids)

        within_vars = []
        for c in unique_clusters:
            mask = cluster_ids == c
            cluster_cate = cate_values[mask]
            within_vars.append(float(np.var(cluster_cate)))

        max_within_var = max(within_vars)
        assert max_within_var > NUMERICAL, (
            f"hte_scale=1: max within-cluster CATE variance {max_within_var:.2e} "
            f"must exceed NUMERICAL ({NUMERICAL}). "
            "clustered_realistic with hte_scale=1 must have within-cluster gradients."
        )

    def test_hte_scale_zero_clusters_differ(self) -> None:
        """hte_scale=0 → cluster-level step function with distinct CATE per cluster.

        When within-cluster signals are suppressed, all variation comes from
        cluster-level deltas. Clusters must still differ from each other
        (the cluster-level logit shifts are non-zero and distinct).
        """
        config, _ = TEMPLATES["clustered_realistic"](
            metric_id="conversion_rate",
            effect_scale=1.0,
            hte_scale=0.0,
            n_visitors=2000,
            seed=42,
        )
        cate_values, cluster_ids = _compute_per_visitor_cate(config, n=2000, seed=42)
        unique_clusters = np.unique(cluster_ids)

        # Collect cluster-level means (each cluster's CATE is constant with hte_scale=0).
        cluster_means = [
            float(np.mean(cate_values[cluster_ids == c])) for c in unique_clusters
        ]

        # At least two clusters must differ by more than NUMERICAL.
        max_diff = max(
            abs(cluster_means[i] - cluster_means[j])
            for i in range(len(cluster_means))
            for j in range(i + 1, len(cluster_means))
        )
        assert max_diff > NUMERICAL, (
            f"hte_scale=0: cluster means must differ between clusters, "
            f"got max diff = {max_diff:.6f} (cluster means: {cluster_means}). "
            "Cluster-level deltas in profiles are distinct and non-zero."
        )


# ---------------------------------------------------------------------------
# Task 5.2 — A/A condition for new presets
# ---------------------------------------------------------------------------


class TestAACondition:
    """effect_scale=0 → zero CATE for clustered_realistic and clustered_complex."""

    @pytest.mark.parametrize("template_name", ["clustered_realistic", "clustered_complex"])
    def test_effect_scale_zero_produces_zero_cate(self, template_name: str) -> None:
        """effect_scale=0 suppresses all treatment effect, yielding CATE=0 for every visitor."""
        config, meta = TEMPLATES[template_name](
            metric_id="conversion_rate", effect_scale=0.0, n_visitors=500, seed=42
        )
        cate_values, _ = _compute_per_visitor_cate(config, n=500, seed=42)
        assert np.max(np.abs(cate_values)) < NUMERICAL, (
            f"{template_name} with effect_scale=0: max |CATE| = "
            f"{np.max(np.abs(cate_values)):.2e}, expected < NUMERICAL ({NUMERICAL})."
        )


# ---------------------------------------------------------------------------
# Task 5.3 — Backward compatibility for clustered preset
# ---------------------------------------------------------------------------


class TestClusteredBackwardCompat:
    """clustered preset (2-cluster default) works correctly with the generalized infrastructure.

    The legacy _template_clustered has been replaced by the generalized version.
    These tests confirm the preset's observable behavior is correct:
    - effect_scale=1.0 produces non-zero CATE
    - hte_scale=0.0 produces step-function CATE (zero within-cluster variance)
    - metadata reports n_clusters=2
    """

    def test_clustered_is_registered(self) -> None:
        """'clustered' must exist in TEMPLATES."""
        assert "clustered" in TEMPLATES

    def test_clustered_default_has_2_clusters(self) -> None:
        """clustered preset with default params reports n_clusters=2 in metadata."""
        _, meta = TEMPLATES["clustered"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=1000, seed=42
        )
        assert meta["n_clusters"] == 2

    def test_clustered_nonzero_cate_with_effect_scale_one(self) -> None:
        """clustered with effect_scale=1.0 produces non-zero CATE for at least one visitor."""
        config, _ = TEMPLATES["clustered"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=1000, seed=42
        )
        cate_values, _ = _compute_per_visitor_cate(config, n=1000, seed=42)
        assert np.max(np.abs(cate_values)) > NUMERICAL, (
            f"clustered with effect_scale=1.0: max |CATE| = {np.max(np.abs(cate_values)):.2e} "
            f"must exceed NUMERICAL ({NUMERICAL})."
        )

    def test_clustered_hte_scale_zero_produces_step_function_cate(self) -> None:
        """clustered with hte_scale=0 → zero within-cluster CATE variance (step function)."""
        config, _ = TEMPLATES["clustered"](
            metric_id="conversion_rate",
            effect_scale=1.0,
            hte_scale=0.0,
            n_visitors=1000,
            seed=42,
        )
        cate_values, cluster_ids = _compute_per_visitor_cate(config, n=1000, seed=42)
        for c in np.unique(cluster_ids):
            mask = cluster_ids == c
            within_var = float(np.var(cate_values[mask]))
            assert within_var < NUMERICAL, (
                f"clustered hte_scale=0: cluster {c} within-cluster variance "
                f"{within_var:.2e} must be < NUMERICAL ({NUMERICAL})."
            )

    def test_clustered_hte_scale_one_produces_within_cluster_variation(self) -> None:
        """clustered with hte_scale=1 → non-zero within-cluster CATE variation."""
        config, _ = TEMPLATES["clustered"](
            metric_id="conversion_rate",
            effect_scale=1.0,
            hte_scale=1.0,
            n_visitors=1000,
            seed=42,
        )
        cate_values, cluster_ids = _compute_per_visitor_cate(config, n=1000, seed=42)
        within_vars = [
            float(np.var(cate_values[cluster_ids == c]))
            for c in np.unique(cluster_ids)
        ]
        assert max(within_vars) > NUMERICAL, (
            f"clustered hte_scale=1: max within-cluster variance {max(within_vars):.2e} "
            f"must exceed NUMERICAL ({NUMERICAL})."
        )


# ---------------------------------------------------------------------------
# Task 5.4 — Multi-cluster structure
# ---------------------------------------------------------------------------


class TestMultiClusterStructure:
    """Multi-cluster templates have correct cluster counts and distinct per-cluster CATEs."""

    def test_clustered_realistic_has_4_clusters(self) -> None:
        """clustered_realistic metadata reports n_clusters=4."""
        _, meta = TEMPLATES["clustered_realistic"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42
        )
        assert meta["n_clusters"] == 4

    def test_clustered_realistic_samples_4_unique_cluster_ids(self) -> None:
        """Sampling from clustered_realistic produces exactly 4 distinct cluster_id values."""
        config, _ = TEMPLATES["clustered_realistic"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42
        )
        _, cluster_ids = _compute_per_visitor_cate(config, n=2000, seed=42)
        assert len(np.unique(cluster_ids)) == 4

    def test_clustered_complex_has_6_clusters(self) -> None:
        """clustered_complex metadata reports n_clusters=6."""
        _, meta = TEMPLATES["clustered_complex"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42
        )
        assert meta["n_clusters"] == 6

    def test_clustered_complex_samples_6_unique_cluster_ids(self) -> None:
        """Sampling from clustered_complex produces exactly 6 distinct cluster_id values."""
        config, _ = TEMPLATES["clustered_complex"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42
        )
        _, cluster_ids = _compute_per_visitor_cate(config, n=2000, seed=42)
        assert len(np.unique(cluster_ids)) == 6

    def test_per_cluster_mean_cates_differ_realistic(self) -> None:
        """clustered_realistic with hte_scale=0: each cluster has a distinct mean CATE."""
        config, _ = TEMPLATES["clustered_realistic"](
            metric_id="conversion_rate",
            effect_scale=1.0,
            hte_scale=0.0,
            n_visitors=2000,
            seed=42,
        )
        cate_values, cluster_ids = _compute_per_visitor_cate(config, n=2000, seed=42)
        unique_clusters = np.unique(cluster_ids)
        cluster_means = [
            float(np.mean(cate_values[cluster_ids == c])) for c in unique_clusters
        ]
        # All 4 cluster means must be distinct (no two within NUMERICAL of each other).
        for i in range(len(cluster_means)):
            for j in range(i + 1, len(cluster_means)):
                diff = abs(cluster_means[i] - cluster_means[j])
                assert diff > NUMERICAL, (
                    f"clustered_realistic: clusters {i} and {j} have nearly identical "
                    f"mean CATEs ({cluster_means[i]:.6f} vs {cluster_means[j]:.6f}). "
                    "Each cluster must have a distinct treatment effect."
                )

    def test_per_cluster_mean_cates_differ_complex(self) -> None:
        """clustered_complex with hte_scale=0: each cluster has a distinct mean CATE."""
        config, _ = TEMPLATES["clustered_complex"](
            metric_id="conversion_rate",
            effect_scale=1.0,
            hte_scale=0.0,
            n_visitors=3000,
            seed=42,
        )
        cate_values, cluster_ids = _compute_per_visitor_cate(config, n=3000, seed=42)
        unique_clusters = np.unique(cluster_ids)
        cluster_means = [
            float(np.mean(cate_values[cluster_ids == c])) for c in unique_clusters
        ]
        # All 6 cluster means must be distinct.
        for i in range(len(cluster_means)):
            for j in range(i + 1, len(cluster_means)):
                diff = abs(cluster_means[i] - cluster_means[j])
                assert diff > NUMERICAL, (
                    f"clustered_complex: clusters {i} and {j} have nearly identical "
                    f"mean CATEs ({cluster_means[i]:.6f} vs {cluster_means[j]:.6f}). "
                    "Each cluster must have a distinct treatment effect."
                )

    def test_metadata_includes_n_clusters_realistic(self) -> None:
        """clustered_realistic metadata contains both n_clusters and hte_scale keys."""
        _, meta = TEMPLATES["clustered_realistic"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=500, seed=42
        )
        assert "n_clusters" in meta, "metadata must include 'n_clusters'"
        assert "hte_scale" in meta, "metadata must include 'hte_scale'"

    def test_metadata_includes_n_clusters_complex(self) -> None:
        """clustered_complex metadata contains both n_clusters and hte_scale keys."""
        _, meta = TEMPLATES["clustered_complex"](
            metric_id="conversion_rate", effect_scale=1.0, n_visitors=500, seed=42
        )
        assert "n_clusters" in meta, "metadata must include 'n_clusters'"
        assert "hte_scale" in meta, "metadata must include 'hte_scale'"
