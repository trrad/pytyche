"""Tests for V2 generator core — truth computation stage.

Tasks:
  4.1  Binary truth: per-visitor CATE equals p1(x_i) - p0(x_i); population
       effect equals mean CATE; effect_components exact-set validation.
  4.2  Hurdle truth: per-visitor CATE equals p1*m1 - p0*m0; population effect
       equals mean CATE.
  4.3  Additive decomposition: hurdle decomposition satisfies tau = conv + aov
       per-visitor and in population mean.

These are RED-phase tests.  ``compute_potential_outcomes`` does not yet exist.
They MUST fail with ImportError or AttributeError — not test logic errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytyche.contracts import CalibrationTruth, CartRevenueConfig, MetricFamily
from pytyche.generators.core import (
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    add_surfaces,  # type: ignore[attr-defined]
    build_truth,  # type: ignore[attr-defined]
    compute_potential_outcomes,  # type: ignore[attr-defined]
    multiply_surfaces,  # type: ignore[attr-defined]
    sample_features,
    sigmoid_surface,  # type: ignore[attr-defined]
    threshold_surface,  # type: ignore[attr-defined]
)
from pytyche.generators.scenarios import TEMPLATES
from tests.conftest import EXACT

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_features(n: int = 100) -> pd.DataFrame:
    """Return a small deterministic feature DataFrame for truth tests.

    Uses a single continuous feature so surfaces can reference it easily
    without complexity.  Same seed across all tests for determinism.
    """
    config = CopulaConfig(
        features=(FeatureSpec(name="x", kind="continuous"),),
        correlation=np.eye(1),
    )
    rng = np.random.default_rng(0)
    return sample_features(config, rng, n=n)


def _binary_metric_mode(p0: float, p1: float) -> MetricMode:
    """Binary MetricMode with constant conversion probability surfaces."""
    return MetricMode(
        metric_id="conversion_rate",
        p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p0)),
        p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p1)),
    )


def _hurdle_metric_mode(
    p0: float, p1: float, m0: float, m1: float, sigma: float = 0.5
) -> MetricMode:
    """Hurdle MetricMode with constant probability, severity, and sigma surfaces."""
    return MetricMode(
        metric_id="revenue_per_visitor",
        p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p0)),
        p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p1)),
        m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), m0)),
        m1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), m1)),
        sigma0_surface=SurfaceConfig(fn=lambda X, s=sigma: np.full(len(X), s)),
        sigma1_surface=SurfaceConfig(fn=lambda X, s=sigma: np.full(len(X), s)),
    )


# ---------------------------------------------------------------------------
# Task 4.1 — Binary truth
# ---------------------------------------------------------------------------


class TestBinaryTruth:
    """compute_potential_outcomes produces correct per-visitor and population
    truth for binary (conversion_rate) metrics with constant surfaces."""

    # Constant surfaces make expected values trivially computable.
    P0 = 0.2
    P1 = 0.35

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=200)

    @pytest.fixture(scope="class")
    def binary_mode(self) -> MetricMode:
        return _binary_metric_mode(self.P0, self.P1)

    @pytest.fixture(scope="class")
    def binary_truth(self, features: pd.DataFrame, binary_mode: MetricMode):
        """Call compute_potential_outcomes — this is the function under test."""
        return compute_potential_outcomes(features, binary_mode)

    def test_binary_cate_per_visitor_equals_p1_minus_p0_for_each_row(
        self, binary_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = p1(x_i) - p0(x_i) for every visitor within EXACT tolerance."""
        cate = binary_truth.cate_per_visitor.values
        expected_tau = self.P1 - self.P0
        # With constant surfaces all per-visitor CATEs are identical.
        for i in range(len(features)):
            err = abs(cate[i] - expected_tau)
            assert err <= EXACT, (
                f"Visitor {i}: cate={cate[i]!r} expected={expected_tau!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_binary_population_effect_equals_mean_cate(
        self, binary_truth
    ) -> None:
        """effect == mean(cate_per_visitor) within EXACT tolerance."""
        cate = binary_truth.cate_per_visitor.values
        expected_effect = float(np.mean(cate))
        err = abs(binary_truth.effect - expected_effect)
        assert err <= EXACT, (
            f"effect={binary_truth.effect!r} mean(cate)={expected_effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )

    def test_binary_effect_components_keys_are_exactly_conv_effect(
        self, binary_truth
    ) -> None:
        """effect_components contains exactly {'conv_effect'} for binary metrics."""
        assert set(binary_truth.effect_components.keys()) == {"conv_effect"}, (
            f"Expected exactly {{'conv_effect'}}, "
            f"got {set(binary_truth.effect_components.keys())!r}"
        )

    def test_binary_cate_per_visitor_length_matches_features(
        self, binary_truth, features: pd.DataFrame
    ) -> None:
        """cate_per_visitor.n_visitors matches the number of input rows."""
        assert binary_truth.cate_per_visitor.n_visitors == len(features)

    def test_binary_effect_components_conv_effect_equals_population_effect(
        self, binary_truth
    ) -> None:
        """For binary metrics conv_effect IS the total effect."""
        conv_effect = binary_truth.effect_components["conv_effect"]
        err = abs(conv_effect - binary_truth.effect)
        assert err <= EXACT, (
            f"conv_effect={conv_effect!r} effect={binary_truth.effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )


class TestBinaryTruthHeterogeneousSurfaces:
    """Binary truth with position-varying (non-constant) surfaces.

    Uses a surface that varies by visitor index so we can verify per-row
    correctness independently of the constant-surface case.
    """

    N = 50

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    @pytest.fixture(scope="class")
    def varying_binary_mode(self, features: pd.DataFrame) -> MetricMode:
        """p0 fixed at 0.1; p1 = 0.1 + 0.4 * (row_index / N) — linearly increasing."""
        n = len(features)
        # Capture n in closure for the lambda.
        return MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.1)),
            p1_surface=SurfaceConfig(
                fn=lambda X: np.array([0.1 + 0.4 * (i / (n - 1)) for i in range(len(X))])
            ),
        )

    @pytest.fixture(scope="class")
    def varying_truth(self, features: pd.DataFrame, varying_binary_mode: MetricMode):
        return compute_potential_outcomes(features, varying_binary_mode)

    def test_varying_binary_cate_per_visitor_matches_row_specific_formula(
        self, varying_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = p1(x_i) - p0(x_i) holds per-row with varying surface."""
        cate = varying_truth.cate_per_visitor.values
        n = len(features)
        for i in range(n):
            p0_i = 0.1
            p1_i = 0.1 + 0.4 * (i / (n - 1))
            expected_tau_i = p1_i - p0_i
            err = abs(cate[i] - expected_tau_i)
            assert err <= EXACT, (
                f"Visitor {i}: cate={cate[i]!r} expected={expected_tau_i!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_varying_binary_effect_equals_mean_cate(
        self, varying_truth
    ) -> None:
        """Population effect equals the exact mean of per-visitor CATEs."""
        cate = varying_truth.cate_per_visitor.values
        expected_effect = float(np.mean(cate))
        err = abs(varying_truth.effect - expected_effect)
        assert err <= EXACT, (
            f"effect={varying_truth.effect!r} mean(cate)={expected_effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )


# ---------------------------------------------------------------------------
# Task 4.2 — Hurdle truth
# ---------------------------------------------------------------------------


class TestHurdleTruth:
    """compute_potential_outcomes produces correct per-visitor and population
    truth for hurdle (revenue_per_visitor) metrics with constant surfaces."""

    P0 = 0.3
    P1 = 0.4
    M0 = 50.0
    M1 = 60.0

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=200)

    @pytest.fixture(scope="class")
    def hurdle_mode(self) -> MetricMode:
        return _hurdle_metric_mode(self.P0, self.P1, self.M0, self.M1)

    @pytest.fixture(scope="class")
    def hurdle_truth(self, features: pd.DataFrame, hurdle_mode: MetricMode):
        return compute_potential_outcomes(features, hurdle_mode)

    def test_hurdle_cate_per_visitor_equals_p1_m1_minus_p0_m0_for_each_row(
        self, hurdle_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = p1(x_i)*m1(x_i) - p0(x_i)*m0(x_i) for every visitor."""
        cate = hurdle_truth.cate_per_visitor.values
        expected_tau = self.P1 * self.M1 - self.P0 * self.M0
        for i in range(len(features)):
            err = abs(cate[i] - expected_tau)
            assert err <= EXACT, (
                f"Visitor {i}: cate={cate[i]!r} expected={expected_tau!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_hurdle_population_effect_equals_mean_cate(
        self, hurdle_truth
    ) -> None:
        """effect == mean(cate_per_visitor) within EXACT tolerance."""
        cate = hurdle_truth.cate_per_visitor.values
        expected_effect = float(np.mean(cate))
        err = abs(hurdle_truth.effect - expected_effect)
        assert err <= EXACT, (
            f"effect={hurdle_truth.effect!r} mean(cate)={expected_effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )

    def test_hurdle_effect_components_keys_are_exactly_conv_and_aov(
        self, hurdle_truth
    ) -> None:
        """effect_components contains exactly {'conv_effect', 'aov_effect'}."""
        assert set(hurdle_truth.effect_components.keys()) == {
            "conv_effect",
            "aov_effect",
        }, (
            f"Expected exactly {{'conv_effect', 'aov_effect'}}, "
            f"got {set(hurdle_truth.effect_components.keys())!r}"
        )

    def test_hurdle_cate_per_visitor_length_matches_features(
        self, hurdle_truth, features: pd.DataFrame
    ) -> None:
        """cate_per_visitor.n_visitors matches the number of input rows."""
        assert hurdle_truth.cate_per_visitor.n_visitors == len(features)


class TestHurdleTruthHeterogeneousSurfaces:
    """Hurdle truth with position-varying surfaces so per-row formulas can be
    verified independently of the constant-surface case."""

    N = 50

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    @pytest.fixture(scope="class")
    def varying_hurdle_mode(self, features: pd.DataFrame) -> MetricMode:
        """p0/m0 constant; p1/m1 vary linearly with row index."""
        n = len(features)
        return MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.2)),
            p1_surface=SurfaceConfig(
                fn=lambda X: np.array([0.2 + 0.3 * (i / (n - 1)) for i in range(len(X))])
            ),
            m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 40.0)),
            m1_surface=SurfaceConfig(
                fn=lambda X: np.array([40.0 + 20.0 * (i / (n - 1)) for i in range(len(X))])
            ),
            sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
            sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
        )

    @pytest.fixture(scope="class")
    def varying_hurdle_truth(
        self, features: pd.DataFrame, varying_hurdle_mode: MetricMode
    ):
        return compute_potential_outcomes(features, varying_hurdle_mode)

    def test_varying_hurdle_cate_per_visitor_matches_row_specific_formula(
        self, varying_hurdle_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = p1_i*m1_i - p0_i*m0_i holds per-row."""
        cate = varying_hurdle_truth.cate_per_visitor.values
        n = len(features)
        for i in range(n):
            p0_i = 0.2
            p1_i = 0.2 + 0.3 * (i / (n - 1))
            m0_i = 40.0
            m1_i = 40.0 + 20.0 * (i / (n - 1))
            expected_tau_i = p1_i * m1_i - p0_i * m0_i
            err = abs(cate[i] - expected_tau_i)
            assert err <= EXACT, (
                f"Visitor {i}: cate={cate[i]!r} expected={expected_tau_i!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_varying_hurdle_effect_equals_mean_cate(
        self, varying_hurdle_truth
    ) -> None:
        """Population effect equals the exact mean of per-visitor CATEs."""
        cate = varying_hurdle_truth.cate_per_visitor.values
        expected_effect = float(np.mean(cate))
        err = abs(varying_hurdle_truth.effect - expected_effect)
        assert err <= EXACT, (
            f"effect={varying_hurdle_truth.effect!r} mean(cate)={expected_effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )


# ---------------------------------------------------------------------------
# Task 4.3 — Additive decomposition
# ---------------------------------------------------------------------------


class TestHurdleAdditiveDecomposition:
    """Hurdle truth components satisfy the additive identity tau = conv + aov
    both per-visitor and in the population mean.

    Decomposition (metric-native units, per design doc D2):
        conv_i = (p1 - p0) * m0
        aov_i  = p1 * (m1 - m0)
        tau_i  = conv_i + aov_i
    """

    P0 = 0.25
    P1 = 0.40
    M0 = 30.0
    M1 = 50.0

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=300)

    @pytest.fixture(scope="class")
    def hurdle_mode(self) -> MetricMode:
        return _hurdle_metric_mode(self.P0, self.P1, self.M0, self.M1)

    @pytest.fixture(scope="class")
    def hurdle_truth(self, features: pd.DataFrame, hurdle_mode: MetricMode):
        return compute_potential_outcomes(features, hurdle_mode)

    def test_per_visitor_tau_equals_conv_plus_aov(
        self, hurdle_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = conv_i + aov_i within EXACT tolerance for every visitor.

        The truth object must expose per-visitor decomposition components.
        We expect them in cate_per_visitor_components or a similar attribute
        that returns the per-visitor conv and aov arrays.
        """
        cate = hurdle_truth.cate_per_visitor.values
        conv_per_visitor = hurdle_truth.conv_per_visitor.values
        aov_per_visitor = hurdle_truth.aov_per_visitor.values
        for i in range(len(features)):
            err = abs(cate[i] - (conv_per_visitor[i] + aov_per_visitor[i]))
            assert err <= EXACT, (
                f"Visitor {i}: tau={cate[i]!r} conv={conv_per_visitor[i]!r} "
                f"aov={aov_per_visitor[i]!r} err={err!r} > EXACT={EXACT!r}"
            )

    def test_per_visitor_conv_equals_p1_minus_p0_times_m0(
        self, hurdle_truth, features: pd.DataFrame
    ) -> None:
        """conv_i = (p1 - p0) * m0 for constant surfaces."""
        expected_conv = (self.P1 - self.P0) * self.M0
        conv_per_visitor = hurdle_truth.conv_per_visitor.values
        for i in range(len(features)):
            err = abs(conv_per_visitor[i] - expected_conv)
            assert err <= EXACT, (
                f"Visitor {i}: conv={conv_per_visitor[i]!r} expected={expected_conv!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_per_visitor_aov_equals_p1_times_m1_minus_m0(
        self, hurdle_truth, features: pd.DataFrame
    ) -> None:
        """aov_i = p1 * (m1 - m0) for constant surfaces."""
        expected_aov = self.P1 * (self.M1 - self.M0)
        aov_per_visitor = hurdle_truth.aov_per_visitor.values
        for i in range(len(features)):
            err = abs(aov_per_visitor[i] - expected_aov)
            assert err <= EXACT, (
                f"Visitor {i}: aov={aov_per_visitor[i]!r} expected={expected_aov!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_population_effect_equals_conv_effect_plus_aov_effect(
        self, hurdle_truth
    ) -> None:
        """effect = conv_effect + aov_effect within EXACT tolerance."""
        conv_effect = hurdle_truth.effect_components["conv_effect"]
        aov_effect = hurdle_truth.effect_components["aov_effect"]
        err = abs(hurdle_truth.effect - (conv_effect + aov_effect))
        assert err <= EXACT, (
            f"effect={hurdle_truth.effect!r} conv_effect={conv_effect!r} "
            f"aov_effect={aov_effect!r} err={err!r} > EXACT={EXACT!r}"
        )

    def test_population_conv_effect_equals_mean_conv_per_visitor(
        self, hurdle_truth
    ) -> None:
        """conv_effect in effect_components equals mean(conv_per_visitor)."""
        conv_per_visitor = hurdle_truth.conv_per_visitor.values
        expected_conv_effect = float(np.mean(conv_per_visitor))
        conv_effect = hurdle_truth.effect_components["conv_effect"]
        err = abs(conv_effect - expected_conv_effect)
        assert err <= EXACT, (
            f"conv_effect={conv_effect!r} mean(conv_per_visitor)={expected_conv_effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )

    def test_population_aov_effect_equals_mean_aov_per_visitor(
        self, hurdle_truth
    ) -> None:
        """aov_effect in effect_components equals mean(aov_per_visitor)."""
        aov_per_visitor = hurdle_truth.aov_per_visitor.values
        expected_aov_effect = float(np.mean(aov_per_visitor))
        aov_effect = hurdle_truth.effect_components["aov_effect"]
        err = abs(aov_effect - expected_aov_effect)
        assert err <= EXACT, (
            f"aov_effect={aov_effect!r} mean(aov_per_visitor)={expected_aov_effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )


class TestHurdleDecompositionHeterogeneousSurfaces:
    """Additive decomposition with varying surfaces — ensures the identity holds
    row-by-row when conv_i and aov_i differ across visitors."""

    N = 60

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    @pytest.fixture(scope="class")
    def varying_hurdle_mode(self, features: pd.DataFrame) -> MetricMode:
        n = len(features)
        return MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.15)),
            p1_surface=SurfaceConfig(
                fn=lambda X: np.array([0.15 + 0.5 * (i / (n - 1)) for i in range(len(X))])
            ),
            m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 25.0)),
            m1_surface=SurfaceConfig(
                fn=lambda X: np.array([25.0 + 75.0 * (i / (n - 1)) for i in range(len(X))])
            ),
            sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
            sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
        )

    @pytest.fixture(scope="class")
    def varying_truth(
        self, features: pd.DataFrame, varying_hurdle_mode: MetricMode
    ):
        return compute_potential_outcomes(features, varying_hurdle_mode)

    def test_varying_per_visitor_tau_equals_conv_plus_aov(
        self, varying_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = conv_i + aov_i holds for each visitor when surfaces vary."""
        cate = varying_truth.cate_per_visitor.values
        conv_pv = varying_truth.conv_per_visitor.values
        aov_pv = varying_truth.aov_per_visitor.values
        for i in range(len(features)):
            err = abs(cate[i] - (conv_pv[i] + aov_pv[i]))
            assert err <= EXACT, (
                f"Visitor {i}: tau={cate[i]!r} conv={conv_pv[i]!r} "
                f"aov={aov_pv[i]!r} err={err!r} > EXACT={EXACT!r}"
            )

    def test_varying_population_decomposition_identity_holds(
        self, varying_truth
    ) -> None:
        """Population: effect = conv_effect + aov_effect within EXACT."""
        conv_effect = varying_truth.effect_components["conv_effect"]
        aov_effect = varying_truth.effect_components["aov_effect"]
        err = abs(varying_truth.effect - (conv_effect + aov_effect))
        assert err <= EXACT, (
            f"effect={varying_truth.effect!r} conv_effect+aov_effect="
            f"{conv_effect + aov_effect!r} err={err!r} > EXACT={EXACT!r}"
        )


# ---------------------------------------------------------------------------
# Task 4.4 — Expressive-surface truth tests
# ---------------------------------------------------------------------------


class TestNonlinearBinarySurface:
    """Binary metric with a nonlinear (quadratic) p1 surface.

    Verifies that CATE identities hold when surfaces are arbitrary nonlinear
    callables, not just constants or linear functions.

    Surface: p0 = 0.1 (constant); p1 = clip(x^2, 0, 1) (quadratic in feature).
    """

    N = 100

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    @pytest.fixture(scope="class")
    def nonlinear_binary_mode(self) -> MetricMode:
        return MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.1)),
            p1_surface=SurfaceConfig(
                fn=lambda X: np.clip(X["x"].to_numpy() ** 2, 0.0, 1.0)
            ),
        )

    @pytest.fixture(scope="class")
    def nonlinear_binary_truth(
        self, features: pd.DataFrame, nonlinear_binary_mode: MetricMode
    ):
        return compute_potential_outcomes(features, nonlinear_binary_mode)

    def test_nonlinear_binary_cate_per_visitor_equals_p1_minus_p0_per_row(
        self, nonlinear_binary_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = p1(x_i) - p0(x_i) holds per-row with a nonlinear surface."""
        cate = nonlinear_binary_truth.cate_per_visitor.values
        x = features["x"].to_numpy()
        for i in range(len(features)):
            p0_i = 0.1
            p1_i = float(np.clip(x[i] ** 2, 0.0, 1.0))
            expected_tau_i = p1_i - p0_i
            err = abs(cate[i] - expected_tau_i)
            assert err <= EXACT, (
                f"Visitor {i}: cate={cate[i]!r} expected={expected_tau_i!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_nonlinear_binary_effect_equals_mean_cate(
        self, nonlinear_binary_truth
    ) -> None:
        """Population effect equals mean of per-visitor CATEs for nonlinear surface."""
        cate = nonlinear_binary_truth.cate_per_visitor.values
        expected_effect = float(np.mean(cate))
        err = abs(nonlinear_binary_truth.effect - expected_effect)
        assert err <= EXACT, (
            f"effect={nonlinear_binary_truth.effect!r} "
            f"mean(cate)={expected_effect!r} err={err!r} > EXACT={EXACT!r}"
        )

    def test_nonlinear_binary_effect_components_exact_keys(
        self, nonlinear_binary_truth
    ) -> None:
        """effect_components contains exactly {'conv_effect'} for nonlinear binary."""
        assert set(nonlinear_binary_truth.effect_components.keys()) == {"conv_effect"}


class TestInteractionHurdleSurface:
    """Hurdle metric with interaction surfaces (p1 and m1 both depend on feature x).

    Verifies that the additive decomposition identity tau = conv + aov holds
    when both p and m surfaces depend on the same feature (interaction effect).

    Surfaces:
        p0 = 0.2, m0 = 30.0 (constant controls)
        p1 = clip(0.2 + 0.5 * sigmoid(x), 0, 1)  (feature-dependent)
        m1 = 30.0 + 20.0 * abs(x)                 (feature-dependent)
    """

    N = 80

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    @pytest.fixture(scope="class")
    def interaction_hurdle_mode(self) -> MetricMode:
        def _sigmoid(z: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-z))

        return MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.2)),
            p1_surface=SurfaceConfig(
                fn=lambda X: np.clip(
                    0.2 + 0.5 * _sigmoid(X["x"].to_numpy()), 0.0, 1.0
                )
            ),
            m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 30.0)),
            m1_surface=SurfaceConfig(
                fn=lambda X: 30.0 + 20.0 * np.abs(X["x"].to_numpy())
            ),
            sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
            sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
        )

    @pytest.fixture(scope="class")
    def interaction_hurdle_truth(
        self, features: pd.DataFrame, interaction_hurdle_mode: MetricMode
    ):
        return compute_potential_outcomes(features, interaction_hurdle_mode)

    def test_interaction_hurdle_cate_per_visitor_equals_p1m1_minus_p0m0(
        self, interaction_hurdle_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = p1_i*m1_i - p0_i*m0_i holds per-row with interaction surfaces."""
        cate = interaction_hurdle_truth.cate_per_visitor.values
        x = features["x"].to_numpy()
        def sigmoid(z):
            return 1.0 / (1.0 + np.exp(-z))
        for i in range(len(features)):
            p0_i = 0.2
            p1_i = float(np.clip(0.2 + 0.5 * sigmoid(x[i]), 0.0, 1.0))
            m0_i = 30.0
            m1_i = 30.0 + 20.0 * abs(x[i])
            expected_tau_i = p1_i * m1_i - p0_i * m0_i
            err = abs(cate[i] - expected_tau_i)
            assert err <= EXACT, (
                f"Visitor {i}: cate={cate[i]!r} expected={expected_tau_i!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_interaction_hurdle_per_visitor_tau_equals_conv_plus_aov(
        self, interaction_hurdle_truth, features: pd.DataFrame
    ) -> None:
        """tau = conv + aov holds per-row with nonlinear interaction surfaces."""
        cate = interaction_hurdle_truth.cate_per_visitor.values
        conv = interaction_hurdle_truth.conv_per_visitor.values
        aov = interaction_hurdle_truth.aov_per_visitor.values
        for i in range(len(features)):
            err = abs(cate[i] - (conv[i] + aov[i]))
            assert err <= EXACT, (
                f"Visitor {i}: tau={cate[i]!r} conv={conv[i]!r} "
                f"aov={aov[i]!r} err={err!r} > EXACT={EXACT!r}"
            )

    def test_interaction_hurdle_population_decomposition_identity(
        self, interaction_hurdle_truth
    ) -> None:
        """Population effect = conv_effect + aov_effect with interaction surfaces."""
        conv_effect = interaction_hurdle_truth.effect_components["conv_effect"]
        aov_effect = interaction_hurdle_truth.effect_components["aov_effect"]
        err = abs(interaction_hurdle_truth.effect - (conv_effect + aov_effect))
        assert err <= EXACT, (
            f"effect={interaction_hurdle_truth.effect!r} "
            f"conv_effect+aov_effect={conv_effect + aov_effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )


class TestThresholdBinarySurface:
    """Binary metric with a threshold (step-function) p1 surface.

    A threshold surface is the canonical discontinuous callable — verifies that
    the framework does not assume smooth/differentiable surfaces.

    Surface: p0 = 0.05 (constant); p1 = 0.6 if x > 0 else 0.1 (step function).
    """

    N = 120

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    @pytest.fixture(scope="class")
    def threshold_binary_mode(self) -> MetricMode:
        return MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.05)),
            p1_surface=SurfaceConfig(
                fn=lambda X: np.where(X["x"].to_numpy() > 0.0, 0.6, 0.1)
            ),
        )

    @pytest.fixture(scope="class")
    def threshold_binary_truth(
        self, features: pd.DataFrame, threshold_binary_mode: MetricMode
    ):
        return compute_potential_outcomes(features, threshold_binary_mode)

    def test_threshold_binary_cate_per_visitor_equals_p1_minus_p0_per_row(
        self, threshold_binary_truth, features: pd.DataFrame
    ) -> None:
        """tau_i = p1(x_i) - p0(x_i) holds per-row with a threshold surface."""
        cate = threshold_binary_truth.cate_per_visitor.values
        x = features["x"].to_numpy()
        for i in range(len(features)):
            p0_i = 0.05
            p1_i = 0.6 if x[i] > 0.0 else 0.1
            expected_tau_i = p1_i - p0_i
            err = abs(cate[i] - expected_tau_i)
            assert err <= EXACT, (
                f"Visitor {i}: cate={cate[i]!r} expected={expected_tau_i!r} "
                f"err={err!r} > EXACT={EXACT!r}"
            )

    def test_threshold_binary_effect_equals_mean_cate(
        self, threshold_binary_truth
    ) -> None:
        """Population effect equals mean of per-visitor CATEs for threshold surface."""
        cate = threshold_binary_truth.cate_per_visitor.values
        expected_effect = float(np.mean(cate))
        err = abs(threshold_binary_truth.effect - expected_effect)
        assert err <= EXACT, (
            f"effect={threshold_binary_truth.effect!r} "
            f"mean(cate)={expected_effect!r} err={err!r} > EXACT={EXACT!r}"
        )

    def test_threshold_binary_cate_takes_exactly_two_distinct_values(
        self, threshold_binary_truth, features: pd.DataFrame
    ) -> None:
        """Threshold surface produces exactly two distinct CATE values.

        This verifies that the threshold surface is evaluated correctly and
        not smoothed or averaged — the step function must produce a bimodal
        CATE distribution with exactly two possible values.
        """
        cate = threshold_binary_truth.cate_per_visitor.values
        # With a continuous Gaussian feature, both x>0 and x<=0 will occur.
        unique_values = np.unique(np.round(cate, decimals=10))
        assert len(unique_values) == 2, (
            f"Expected exactly 2 distinct CATE values for threshold surface, "
            f"got {len(unique_values)}: {unique_values!r}"
        )


# ---------------------------------------------------------------------------
# Task 5.3 — Typed truth construction (build_truth)
# ---------------------------------------------------------------------------

class TestBuildTruthBinary:
    """build_truth constructs a CalibrationTruth from a TruthResult for binary metrics."""

    P0 = 0.2
    P1 = 0.35

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=100)

    @pytest.fixture(scope="class")
    def binary_mode(self) -> MetricMode:
        return _binary_metric_mode(self.P0, self.P1)

    @pytest.fixture(scope="class")
    def truth_result(self, features: pd.DataFrame, binary_mode: MetricMode):
        return compute_potential_outcomes(features, binary_mode)

    @pytest.fixture(scope="class")
    def calibration_truth(self, truth_result, binary_mode: MetricMode):
        return build_truth(truth_result, binary_mode)

    def test_build_truth_returns_calibration_truth_instance(
        self, calibration_truth
    ) -> None:
        """build_truth returns a CalibrationTruth instance."""
        assert isinstance(calibration_truth, CalibrationTruth)

    def test_build_truth_binary_effect_matches_truth_result(
        self, calibration_truth, truth_result
    ) -> None:
        """CalibrationTruth.effect equals TruthResult.effect within EXACT."""
        err = abs(calibration_truth.effect - truth_result.effect)
        assert err <= EXACT, (
            f"effect={calibration_truth.effect!r} truth_result.effect={truth_result.effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )

    def test_build_truth_binary_metric_id_matches_mode(
        self, calibration_truth, binary_mode: MetricMode
    ) -> None:
        """CalibrationTruth.metric_id equals the metric_mode.metric_id."""
        assert calibration_truth.metric_id == binary_mode.metric_id

    def test_build_truth_binary_metric_family_is_binary(
        self, calibration_truth
    ) -> None:
        """CalibrationTruth.metric_family is MetricFamily.BINARY for conversion_rate."""
        assert calibration_truth.metric_family == MetricFamily.BINARY

    def test_build_truth_binary_effect_components_match_truth_result(
        self, calibration_truth, truth_result
    ) -> None:
        """CalibrationTruth.effect_components equals TruthResult.effect_components."""
        assert calibration_truth.effect_components == truth_result.effect_components

    def test_build_truth_binary_cate_per_visitor_values_match(
        self, calibration_truth, truth_result
    ) -> None:
        """CalibrationTruth.cate_per_visitor.values matches TruthResult.cate_per_visitor.values."""
        np.testing.assert_array_equal(
            calibration_truth.cate_per_visitor.values,
            truth_result.cate_per_visitor.values,
        )

    def test_build_truth_binary_cate_per_visitor_n_visitors_matches(
        self, calibration_truth, truth_result
    ) -> None:
        """CalibrationTruth.cate_per_visitor.n_visitors matches TruthResult."""
        assert (
            calibration_truth.cate_per_visitor.n_visitors
            == truth_result.cate_per_visitor.n_visitors
        )


class TestBuildTruthHurdle:
    """build_truth constructs a CalibrationTruth from a TruthResult for hurdle metrics."""

    P0 = 0.3
    P1 = 0.4
    M0 = 50.0
    M1 = 60.0

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=100)

    @pytest.fixture(scope="class")
    def hurdle_mode(self) -> MetricMode:
        return _hurdle_metric_mode(self.P0, self.P1, self.M0, self.M1)

    @pytest.fixture(scope="class")
    def truth_result(self, features: pd.DataFrame, hurdle_mode: MetricMode):
        return compute_potential_outcomes(features, hurdle_mode)

    @pytest.fixture(scope="class")
    def calibration_truth(self, truth_result, hurdle_mode: MetricMode):
        return build_truth(truth_result, hurdle_mode)

    def test_build_truth_hurdle_returns_calibration_truth_instance(
        self, calibration_truth
    ) -> None:
        """build_truth returns a CalibrationTruth instance for hurdle metric."""
        assert isinstance(calibration_truth, CalibrationTruth)

    def test_build_truth_hurdle_metric_family_is_hurdle_real(
        self, calibration_truth
    ) -> None:
        """CalibrationTruth.metric_family is MetricFamily.HURDLE_REAL for revenue_per_visitor."""
        assert calibration_truth.metric_family == MetricFamily.HURDLE_REAL

    def test_build_truth_hurdle_metric_id_matches_mode(
        self, calibration_truth, hurdle_mode: MetricMode
    ) -> None:
        """CalibrationTruth.metric_id equals the metric_mode.metric_id."""
        assert calibration_truth.metric_id == hurdle_mode.metric_id

    def test_build_truth_hurdle_effect_components_have_both_keys(
        self, calibration_truth
    ) -> None:
        """CalibrationTruth.effect_components has exactly {'conv_effect', 'aov_effect'}."""
        assert set(calibration_truth.effect_components.keys()) == {
            "conv_effect",
            "aov_effect",
        }

    def test_build_truth_hurdle_effect_matches_truth_result(
        self, calibration_truth, truth_result
    ) -> None:
        """CalibrationTruth.effect equals TruthResult.effect within EXACT."""
        err = abs(calibration_truth.effect - truth_result.effect)
        assert err <= EXACT, (
            f"effect={calibration_truth.effect!r} truth_result.effect={truth_result.effect!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )


# ---------------------------------------------------------------------------
# Task 5.4 — Composable surface helpers
# ---------------------------------------------------------------------------



class TestAddSurfaces:
    """add_surfaces(s1, s2) returns a SurfaceConfig whose output is s1(X) + s2(X)."""

    N = 50

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    def test_add_surfaces_output_equals_sum_of_component_outputs(
        self, features: pd.DataFrame
    ) -> None:
        """add_surfaces produces a surface whose values equal s1(X) + s2(X)."""
        s1 = SurfaceConfig(fn=lambda X: np.full(len(X), 0.3))
        s2 = SurfaceConfig(fn=lambda X: np.full(len(X), 0.1))
        combined = add_surfaces(s1, s2)
        result = combined.fn(features)
        expected = np.full(self.N, 0.4)
        np.testing.assert_allclose(result, expected, atol=EXACT)

    def test_add_surfaces_returns_surface_config(
        self, features: pd.DataFrame
    ) -> None:
        """add_surfaces returns a SurfaceConfig instance."""
        s1 = SurfaceConfig(fn=lambda X: np.full(len(X), 0.2))
        s2 = SurfaceConfig(fn=lambda X: np.full(len(X), 0.1))
        combined = add_surfaces(s1, s2)
        assert isinstance(combined, SurfaceConfig)

    def test_add_surfaces_with_varying_inputs(
        self, features: pd.DataFrame
    ) -> None:
        """add_surfaces works correctly with position-varying surfaces."""
        x = features["x"].to_numpy()
        s1 = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        s2 = SurfaceConfig(fn=lambda X: X["x"].to_numpy() ** 2)
        combined = add_surfaces(s1, s2)
        result = combined.fn(features)
        expected = x + x**2
        np.testing.assert_allclose(result, expected, atol=EXACT)


class TestMultiplySurfaces:
    """multiply_surfaces(s1, s2) returns a SurfaceConfig whose output is s1(X) * s2(X)."""

    N = 50

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    def test_multiply_surfaces_output_equals_product_of_components(
        self, features: pd.DataFrame
    ) -> None:
        """multiply_surfaces produces a surface whose values equal s1(X) * s2(X)."""
        s1 = SurfaceConfig(fn=lambda X: np.full(len(X), 0.4))
        s2 = SurfaceConfig(fn=lambda X: np.full(len(X), 2.5))
        combined = multiply_surfaces(s1, s2)
        result = combined.fn(features)
        expected = np.full(self.N, 1.0)
        np.testing.assert_allclose(result, expected, atol=EXACT)

    def test_multiply_surfaces_returns_surface_config(
        self, features: pd.DataFrame
    ) -> None:
        """multiply_surfaces returns a SurfaceConfig instance."""
        s1 = SurfaceConfig(fn=lambda X: np.full(len(X), 2.0))
        s2 = SurfaceConfig(fn=lambda X: np.full(len(X), 3.0))
        combined = multiply_surfaces(s1, s2)
        assert isinstance(combined, SurfaceConfig)

    def test_multiply_surfaces_with_varying_inputs(
        self, features: pd.DataFrame
    ) -> None:
        """multiply_surfaces works correctly with position-varying surfaces."""
        x = features["x"].to_numpy()
        s1 = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        s2 = SurfaceConfig(fn=lambda X: X["x"].to_numpy() + 1.0)
        combined = multiply_surfaces(s1, s2)
        result = combined.fn(features)
        expected = x * (x + 1.0)
        np.testing.assert_allclose(result, expected, atol=EXACT)


class TestSigmoidSurface:
    """sigmoid_surface(s) returns a SurfaceConfig applying sigmoid to s(X)."""

    N = 50

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    def test_sigmoid_surface_output_is_sigmoid_of_input(
        self, features: pd.DataFrame
    ) -> None:
        """sigmoid_surface applies 1/(1+exp(-s(X))) to the inner surface output."""
        s = SurfaceConfig(fn=lambda X: np.zeros(len(X)))
        result = sigmoid_surface(s).fn(features)
        # sigmoid(0) = 0.5
        expected = np.full(self.N, 0.5)
        np.testing.assert_allclose(result, expected, atol=EXACT)

    def test_sigmoid_surface_returns_surface_config(
        self, features: pd.DataFrame
    ) -> None:
        """sigmoid_surface returns a SurfaceConfig instance."""
        s = SurfaceConfig(fn=lambda X: np.zeros(len(X)))
        result = sigmoid_surface(s)
        assert isinstance(result, SurfaceConfig)

    def test_sigmoid_surface_output_in_unit_interval(
        self, features: pd.DataFrame
    ) -> None:
        """sigmoid_surface output is always in (0, 1)."""
        features["x"].to_numpy()
        s = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        result = sigmoid_surface(s).fn(features)
        assert np.all(result > 0.0) and np.all(result < 1.0), (
            f"sigmoid output outside (0,1): min={result.min()!r} max={result.max()!r}"
        )

    def test_sigmoid_surface_large_positive_approaches_one(
        self, features: pd.DataFrame
    ) -> None:
        """sigmoid applied to large positive values approaches 1."""
        s = SurfaceConfig(fn=lambda X: np.full(len(X), 100.0))
        result = sigmoid_surface(s).fn(features)
        np.testing.assert_allclose(result, np.ones(self.N), atol=1e-6)


class TestThresholdSurface:
    """threshold_surface(s, cutoff, above, below) returns a step-function surface."""

    N = 50

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    def test_threshold_surface_applies_step_function(
        self, features: pd.DataFrame
    ) -> None:
        """threshold_surface returns above where s(X) > cutoff, else below."""
        # Use feature x — with seed 0, both positive and negative values occur.
        s = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        result = threshold_surface(s, cutoff=0.0, above=1.0, below=0.0).fn(features)
        x = features["x"].to_numpy()
        expected = np.where(x > 0.0, 1.0, 0.0)
        np.testing.assert_array_equal(result, expected)

    def test_threshold_surface_returns_surface_config(
        self, features: pd.DataFrame
    ) -> None:
        """threshold_surface returns a SurfaceConfig instance."""
        s = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        result = threshold_surface(s, cutoff=0.0, above=1.0, below=0.0)
        assert isinstance(result, SurfaceConfig)

    def test_threshold_surface_takes_exactly_two_distinct_values(
        self, features: pd.DataFrame
    ) -> None:
        """threshold_surface output has exactly 2 distinct values (above and below)."""
        s = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        result = threshold_surface(s, cutoff=0.0, above=0.7, below=0.1).fn(features)
        unique = np.unique(result)
        assert len(unique) == 2, f"Expected 2 distinct values, got {len(unique)}: {unique!r}"
        assert set(unique) == {0.1, 0.7}

    def test_threshold_surface_works_as_drop_in_for_surface_config(
        self, features: pd.DataFrame
    ) -> None:
        """A threshold_surface can be used directly as a MetricMode surface."""
        s = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        t_surface = threshold_surface(s, cutoff=0.0, above=0.6, below=0.1)
        mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.05)),
            p1_surface=t_surface,
        )
        truth = compute_potential_outcomes(features, mode)
        assert truth.cate_per_visitor.n_visitors == self.N


class TestComposedSurfacesIntegration:
    """Composed surfaces from helpers integrate correctly with compute_potential_outcomes."""

    N = 80

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=self.N)

    def test_add_and_sigmoid_composition_produces_valid_truth(
        self, features: pd.DataFrame
    ) -> None:
        """Combining add_surfaces and sigmoid_surface produces a usable surface for CATE."""
        # p1 = sigmoid(x + x^2) — nonlinear composition without segment assumptions
        inner = add_surfaces(
            SurfaceConfig(fn=lambda X: X["x"].to_numpy()),
            SurfaceConfig(fn=lambda X: X["x"].to_numpy() ** 2),
        )
        p1_surface = sigmoid_surface(inner)
        mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.1)),
            p1_surface=p1_surface,
        )
        truth = compute_potential_outcomes(features, mode)
        cate = truth.cate_per_visitor.values
        # CATE values should vary (not all identical) since p1 is nonlinear
        assert len(np.unique(np.round(cate, 8))) > 1, "Expected varying CATE from composed surface"
        # effect = mean(cate) within EXACT
        err = abs(truth.effect - float(np.mean(cate)))
        assert err <= EXACT

    def test_threshold_surface_truth_invariant_to_nuisance_column(
        self, features: pd.DataFrame
    ) -> None:
        """CATE from a threshold_surface is invariant when a nuisance column is added."""
        # Build features with an extra nuisance column not used by the surface
        features_with_nuisance = features.copy()
        rng = np.random.default_rng(99)
        features_with_nuisance["nuisance"] = rng.standard_normal(self.N)

        s = SurfaceConfig(fn=lambda X: X["x"].to_numpy())
        t = threshold_surface(s, cutoff=0.0, above=0.8, below=0.2)
        mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.1)),
            p1_surface=t,
        )
        truth_base = compute_potential_outcomes(features, mode)
        truth_nuisance = compute_potential_outcomes(features_with_nuisance, mode)

        np.testing.assert_array_equal(
            truth_base.cate_per_visitor.values,
            truth_nuisance.cate_per_visitor.values,
        )


class TestSurfaceValidation:
    """_validate_surface_output catches invalid surface outputs."""

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=50)

    def test_nan_surface_raises(self, features: pd.DataFrame) -> None:
        mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.3)),
            p1_surface=SurfaceConfig(fn=lambda X: np.where(
                np.arange(len(X)) == 0, float("nan"), 0.4
            )),
        )
        with pytest.raises(ValueError, match="non-finite"):
            compute_potential_outcomes(features, mode)

    def test_out_of_bounds_p_raises(self, features: pd.DataFrame) -> None:
        mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 1.5)),
            p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.4)),
        )
        with pytest.raises(ValueError, match="p0"):
            compute_potential_outcomes(features, mode)

    def test_non_positive_m_raises(self, features: pd.DataFrame) -> None:
        mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.3)),
            p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.4)),
            m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.0)),
            m1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 50.0)),
            sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
            sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
        )
        with pytest.raises(ValueError, match="m0"):
            compute_potential_outcomes(features, mode)

    def test_non_positive_sigma_raises(self, features: pd.DataFrame) -> None:
        mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.3)),
            p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.4)),
            m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 50.0)),
            m1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 50.0)),
            sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.0)),
            sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
        )
        with pytest.raises(ValueError, match="sigma0"):
            compute_potential_outcomes(features, mode)

    def test_length_mismatch_raises(self, features: pd.DataFrame) -> None:
        mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X) + 1, 0.3)),
            p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.4)),
        )
        with pytest.raises(ValueError, match="length"):
            compute_potential_outcomes(features, mode)


# ---------------------------------------------------------------------------
# Phase 9.4/9.6: K-arm truth computation
# ---------------------------------------------------------------------------

# N small enough for fast CPU tests; large enough for meaningful surface checks.
_K_ARM_N = 120


def _make_k3_revenue_config(n: int = _K_ARM_N) -> tuple:
    """Return ``(config, rng, N)`` for a K=3 revenue_per_visitor clustered_realistic config.

    Shared by all K=3 hurdle tests so we don't re-build the config in every
    fixture.  The tuple is unpacked by each fixture as needed.
    """
    config, _ = TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor",
        effect_scale=1.0,
        n_visitors=n,
        seed=42,
        K=3,
    )
    rng = np.random.default_rng(42)
    return config, rng, n


def _make_k3_conversion_config(n: int = _K_ARM_N) -> tuple:
    """Return ``(config, rng, N)`` for a K=3 conversion_rate clustered_realistic config."""
    config, _ = TEMPLATES["clustered_realistic"](
        metric_id="conversion_rate",
        effect_scale=1.0,
        n_visitors=n,
        seed=42,
        K=3,
    )
    rng = np.random.default_rng(42)
    return config, rng, n


def _make_k2_revenue_config(n: int = _K_ARM_N) -> tuple:
    """Return ``(config, rng, N)`` for the default K=2 revenue_per_visitor config."""
    config, _ = TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor",
        effect_scale=1.0,
        n_visitors=n,
        seed=42,
    )
    rng = np.random.default_rng(42)
    return config, rng, n


class TestKArmK2PreservationHurdle:
    """Task 9.4 — K=2 path is unchanged (preservation contract).

    compute_potential_outcomes at K=2 must still populate the legacy paired
    fields and leave the new per-arm list fields as None.
    """

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k2_truth(self):
        config, rng, n = _make_k2_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        return compute_potential_outcomes(X, config.metric_mode)

    def test_compute_potential_outcomes_k2_hurdle_unchanged(
        self, k2_truth
    ) -> None:
        """K=2 revenue: legacy paired fields non-None; per-arm list fields None;
        cate_per_visitor non-None.  (Preservation.)"""
        # Legacy paired fields must be populated.
        assert k2_truth.p0_values is not None, "p0_values must be non-None at K=2"
        assert k2_truth.p1_values is not None, "p1_values must be non-None at K=2"
        assert k2_truth.m0_values is not None, "m0_values must be non-None at K=2"
        assert k2_truth.m1_values is not None, "m1_values must be non-None at K=2"
        assert k2_truth.sigma0_values is not None, "sigma0_values must be non-None at K=2"
        assert k2_truth.sigma1_values is not None, "sigma1_values must be non-None at K=2"
        # Per-arm list fields must be absent at K=2.
        assert k2_truth.p_values is None, "p_values must be None at K=2"
        assert k2_truth.m_values is None, "m_values must be None at K=2"
        assert k2_truth.sigma_values is None, "sigma_values must be None at K=2"
        # 1-D CATE must be present.
        assert k2_truth.cate_per_visitor is not None, (
            "cate_per_visitor must be non-None at K=2"
        )


class TestKArmK3HurdlePerTreatmentLists:
    """Task 9.4 — K=3 hurdle revenue: per-arm list fields populated, legacy fields None."""

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k3_truth(self):
        config, rng, n = _make_k3_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        return compute_potential_outcomes(X, config.metric_mode)

    def test_compute_potential_outcomes_k3_hurdle_per_treatment_lists(
        self, k3_truth
    ) -> None:
        """K=3 revenue: p_values/m_values/sigma_values each length 3, each entry
        length n; cate_per_visitor None; all six legacy paired *_values None."""
        # Per-arm list fields present and length-3.
        assert k3_truth.p_values is not None, "p_values must be non-None at K=3"
        assert k3_truth.m_values is not None, "m_values must be non-None at K=3"
        assert k3_truth.sigma_values is not None, "sigma_values must be non-None at K=3"
        assert len(k3_truth.p_values) == 3, (
            f"len(p_values) expected 3, got {len(k3_truth.p_values)}"
        )
        assert len(k3_truth.m_values) == 3, (
            f"len(m_values) expected 3, got {len(k3_truth.m_values)}"
        )
        assert len(k3_truth.sigma_values) == 3, (
            f"len(sigma_values) expected 3, got {len(k3_truth.sigma_values)}"
        )
        # Every per-arm array has length n.
        for k in range(3):
            assert len(k3_truth.p_values[k]) == self.N, (
                f"p_values[{k}] length expected {self.N}, got {len(k3_truth.p_values[k])}"
            )
            assert len(k3_truth.m_values[k]) == self.N, (
                f"m_values[{k}] length expected {self.N}, got {len(k3_truth.m_values[k])}"
            )
            assert len(k3_truth.sigma_values[k]) == self.N, (
                f"sigma_values[{k}] length expected {self.N}, got {len(k3_truth.sigma_values[k])}"
            )
        # 1-D CATE absent at K>=3.
        assert k3_truth.cate_per_visitor is None, (
            "cate_per_visitor must be None at K=3"
        )
        # All six legacy paired fields absent.
        assert k3_truth.p0_values is None, "p0_values must be None at K=3"
        assert k3_truth.p1_values is None, "p1_values must be None at K=3"
        assert k3_truth.m0_values is None, "m0_values must be None at K=3"
        assert k3_truth.m1_values is None, "m1_values must be None at K=3"
        assert k3_truth.sigma0_values is None, "sigma0_values must be None at K=3"
        assert k3_truth.sigma1_values is None, "sigma1_values must be None at K=3"


class TestKArmK3ConversionRate:
    """Task 9.4 — K=3 conversion_rate: p_values populated, m/sigma None."""

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k3_conv_truth(self):
        config, rng, n = _make_k3_conversion_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        return compute_potential_outcomes(X, config.metric_mode)

    def test_compute_potential_outcomes_k3_conversion_rate(
        self, k3_conv_truth
    ) -> None:
        """K=3 conversion_rate: len(p_values)==3; m_values and sigma_values are None."""
        assert k3_conv_truth.p_values is not None, "p_values must be non-None at K=3 conv"
        assert len(k3_conv_truth.p_values) == 3, (
            f"len(p_values) expected 3, got {len(k3_conv_truth.p_values)}"
        )
        assert k3_conv_truth.m_values is None, (
            "m_values must be None for conversion_rate at K=3"
        )
        assert k3_conv_truth.sigma_values is None, (
            "sigma_values must be None for conversion_rate at K=3"
        )


class TestKArmK3CartRevenueRaises:
    """Task 9.4 — K=3 with a non-None revenue_model raises NotImplementedError."""

    N = _K_ARM_N

    def test_compute_potential_outcomes_k3_cart_revenue_raises(self) -> None:
        """K=3 + non-None CartRevenueConfig raises NotImplementedError (cart out of scope)."""
        from pytyche.contracts import ProductCategory

        config, rng, n = _make_k3_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        cart_cfg = CartRevenueConfig(
            categories=[
                ProductCategory(
                    name="widget",
                    base_price=20.0,
                    price_std=1.0,
                    base_purchase_prob=0.3,
                ),
            ]
        )
        with pytest.raises(NotImplementedError):
            compute_potential_outcomes(X, config.metric_mode, revenue_model=cart_cfg)


class TestKArmK3EffectComponents:
    """Task 9.4 — K=3 effect_components keyed by per-treatment label; effect is provisional best."""

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k3_truth(self):
        config, rng, n = _make_k3_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        return compute_potential_outcomes(X, config.metric_mode)

    def test_compute_potential_outcomes_k3_effect_components_per_treatment(
        self, k3_truth
    ) -> None:
        """K=3: effect_components has exactly {'treatment_1_effect', 'treatment_2_effect'};
        effect equals max of the two component values (provisional best-treatment)."""
        expected_keys = {"treatment_1_effect", "treatment_2_effect"}
        actual_keys = set(k3_truth.effect_components.keys())
        assert actual_keys == expected_keys, (
            f"effect_components keys expected {expected_keys!r}, got {actual_keys!r}"
        )
        # effect must be finite.
        assert np.isfinite(k3_truth.effect), (
            f"effect must be finite, got {k3_truth.effect!r}"
        )
        # effect == max of the two component values (provisional best-treatment scalar).
        best = max(k3_truth.effect_components.values())
        err = abs(k3_truth.effect - best)
        assert err <= EXACT, (
            f"effect={k3_truth.effect!r} expected max(components)={best!r} "
            f"err={err!r} > EXACT={EXACT!r}"
        )


class TestBuildTruthK2CatePerVisitor:
    """Task 9.6 — build_truth at K=2: cate_per_visitor carries RPV CATE identity;
    contrast_cate_per_visitor is None.  (Spec scenario: CalibrationTruth derives
    cate_per_visitor for K=2.)"""

    P0 = 0.3
    P1 = 0.4
    M0 = 50.0
    M1 = 60.0

    @pytest.fixture(scope="class")
    def features(self) -> pd.DataFrame:
        return _make_features(n=100)

    @pytest.fixture(scope="class")
    def hurdle_mode(self) -> MetricMode:
        return _hurdle_metric_mode(self.P0, self.P1, self.M0, self.M1)

    @pytest.fixture(scope="class")
    def truth_result(self, features: pd.DataFrame, hurdle_mode: MetricMode):
        return compute_potential_outcomes(features, hurdle_mode)

    @pytest.fixture(scope="class")
    def calibration_truth(self, truth_result, hurdle_mode: MetricMode):
        return build_truth(truth_result, hurdle_mode)

    def test_build_truth_k2_cate_per_visitor(
        self, calibration_truth, truth_result
    ) -> None:
        """cate_per_visitor.values == p1*m1_eff - p0*m0_eff element-wise within 1e-9;
        contrast_cate_per_visitor is None."""
        assert calibration_truth.cate_per_visitor is not None, (
            "cate_per_visitor must be non-None at K=2"
        )
        # Use effective m values consistent with how build_truth wires them
        # (m0_effective if present, otherwise m0_values).
        m0_eff = (
            truth_result.m0_effective
            if truth_result.m0_effective is not None
            else truth_result.m0_values
        )
        m1_eff = (
            truth_result.m1_effective
            if truth_result.m1_effective is not None
            else truth_result.m1_values
        )
        assert m0_eff is not None and m1_eff is not None, (
            "m0_effective/m1_effective must be non-None for a K=2 hurdle TruthResult"
        )
        expected_cate = truth_result.p1_values * m1_eff - truth_result.p0_values * m0_eff
        np.testing.assert_allclose(
            calibration_truth.cate_per_visitor.values,
            expected_cate,
            atol=1e-9,
            err_msg="cate_per_visitor.values != p1*m1_eff - p0*m0_eff at K=2",
        )
        assert calibration_truth.contrast_cate_per_visitor is None, (
            "contrast_cate_per_visitor must be None at K=2"
        )


class TestBuildTruthK3PerContrastCates:
    """Task 9.6 — build_truth at K=3: contrast_cate_per_visitor carries K-1 contrasts.
    (Spec scenario: CalibrationTruth derives K−1 per-contrast CATEs for K=3.)"""

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k3_setup(self):
        config, rng, n = _make_k3_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        truth_result = compute_potential_outcomes(X, config.metric_mode)
        calibration_truth = build_truth(truth_result, config.metric_mode)
        return truth_result, calibration_truth

    def test_build_truth_k3_per_contrast_cates(self, k3_setup) -> None:
        """K=3: contrast_cate_per_visitor is a list of 2 AlignedVisitorArray;
        j-th entry values == p_values[j+1]*m_values[j+1] - p_values[0]*m_values[0]
        element-wise within 1e-9; cate_per_visitor is None."""
        truth_result, calibration_truth = k3_setup

        # cate_per_visitor must be absent at K>=3.
        assert calibration_truth.cate_per_visitor is None, (
            "cate_per_visitor must be None at K=3"
        )
        # contrast_cate_per_visitor must be a list of K-1=2 entries.
        assert calibration_truth.contrast_cate_per_visitor is not None, (
            "contrast_cate_per_visitor must be non-None at K=3"
        )
        assert len(calibration_truth.contrast_cate_per_visitor) == 2, (
            f"Expected 2 contrast entries (K-1=2), "
            f"got {len(calibration_truth.contrast_cate_per_visitor)}"
        )
        # Verify contrast identity for each j in {0, 1}.
        p_vals = truth_result.p_values
        m_vals = truth_result.m_values
        assert p_vals is not None and m_vals is not None
        for j in range(2):
            expected = p_vals[j + 1] * m_vals[j + 1] - p_vals[0] * m_vals[0]
            actual = calibration_truth.contrast_cate_per_visitor[j].values
            np.testing.assert_allclose(
                actual,
                expected,
                atol=1e-9,
                err_msg=(
                    f"contrast_cate_per_visitor[{j}].values mismatch: "
                    f"expected p_values[{j+1}]*m_values[{j+1}] - p_values[0]*m_values[0]"
                ),
            )


class TestBuildTruthK3PerTreatmentChannelTruth:
    """Task 9.6 — build_truth at K=3: p_per_visitor and m_per_visitor populated;
    legacy paired per-visitor fields all None."""

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k3_setup(self):
        config, rng, n = _make_k3_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        truth_result = compute_potential_outcomes(X, config.metric_mode)
        calibration_truth = build_truth(truth_result, config.metric_mode)
        return truth_result, calibration_truth

    def test_build_truth_k3_per_treatment_channel_truth(self, k3_setup) -> None:
        """K=3: p_per_visitor and m_per_visitor each length 3; per-arm values match
        the underlying truth arrays; legacy p0/p1/m0/m1/conv/aov per-visitor fields None."""
        truth_result, calibration_truth = k3_setup

        assert calibration_truth.p_per_visitor is not None, (
            "p_per_visitor must be non-None at K=3"
        )
        assert calibration_truth.m_per_visitor is not None, (
            "m_per_visitor must be non-None at K=3"
        )
        assert len(calibration_truth.p_per_visitor) == 3, (
            f"len(p_per_visitor) expected 3, got {len(calibration_truth.p_per_visitor)}"
        )
        assert len(calibration_truth.m_per_visitor) == 3, (
            f"len(m_per_visitor) expected 3, got {len(calibration_truth.m_per_visitor)}"
        )
        p_vals = truth_result.p_values
        m_vals = truth_result.m_values
        assert p_vals is not None and m_vals is not None
        for k in range(3):
            np.testing.assert_allclose(
                calibration_truth.p_per_visitor[k].values,
                p_vals[k],
                atol=1e-9,
                err_msg=f"p_per_visitor[{k}].values mismatch",
            )
            np.testing.assert_allclose(
                calibration_truth.m_per_visitor[k].values,
                m_vals[k],
                atol=1e-9,
                err_msg=f"m_per_visitor[{k}].values mismatch",
            )
        # Legacy paired per-visitor fields absent at K=3.
        assert calibration_truth.p0_per_visitor is None, (
            "p0_per_visitor must be None at K=3"
        )
        assert calibration_truth.p1_per_visitor is None, (
            "p1_per_visitor must be None at K=3"
        )
        assert calibration_truth.m0_per_visitor is None, (
            "m0_per_visitor must be None at K=3"
        )
        assert calibration_truth.m1_per_visitor is None, (
            "m1_per_visitor must be None at K=3"
        )
        assert calibration_truth.conv_cate_per_visitor is None, (
            "conv_cate_per_visitor must be None at K=3"
        )
        assert calibration_truth.aov_cate_per_visitor is None, (
            "aov_cate_per_visitor must be None at K=3"
        )


class TestBuildTruthK3ContractVersionAndFamily:
    """Task 9.6 — build_truth at K=3: CONTRACT_VERSION==2; metric_family and metric_id correct."""

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k3_calibration_truth(self):
        config, rng, n = _make_k3_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        truth_result = compute_potential_outcomes(X, config.metric_mode)
        return build_truth(truth_result, config.metric_mode)

    def test_build_truth_k3_contract_version_and_family(
        self, k3_calibration_truth
    ) -> None:
        """K=3 CalibrationTruth: CONTRACT_VERSION==2, metric_family==HURDLE_REAL,
        metric_id=='revenue_per_visitor'."""
        assert CalibrationTruth.CONTRACT_VERSION == 2, (
            f"CalibrationTruth.CONTRACT_VERSION expected 2, "
            f"got {CalibrationTruth.CONTRACT_VERSION}"
        )
        assert k3_calibration_truth.metric_family == MetricFamily.HURDLE_REAL, (
            f"metric_family expected HURDLE_REAL, got {k3_calibration_truth.metric_family!r}"
        )
        assert k3_calibration_truth.metric_id == "revenue_per_visitor", (
            f"metric_id expected 'revenue_per_visitor', "
            f"got {k3_calibration_truth.metric_id!r}"
        )


class TestKArmK3EndToEnd:
    """Task 9.4/9.6 — integration: full path from K=3 clustered_realistic config through
    compute_potential_outcomes to build_truth verifies the RPV-contrast identity and shapes."""

    N = _K_ARM_N

    @pytest.fixture(scope="class")
    def k3_end_to_end(self):
        config, rng, n = _make_k3_revenue_config(self.N)
        X = sample_features(config.feature_sampler, rng, n=n)
        truth_result = compute_potential_outcomes(X, config.metric_mode)
        calibration_truth = build_truth(truth_result, config.metric_mode)
        return X, truth_result, calibration_truth, n

    def test_compute_then_build_k3_end_to_end(self, k3_end_to_end) -> None:
        """Full K=3 end-to-end: RPV-contrast identity holds for both contrasts;
        p_per_visitor/m_per_visitor length 3; contrast_cate_per_visitor length 2;
        shapes consistent with n_visitors."""
        X, truth_result, calibration_truth, n = k3_end_to_end

        # --- TruthResult shape checks ---
        assert truth_result.p_values is not None
        assert truth_result.m_values is not None
        assert len(truth_result.p_values) == 3
        assert len(truth_result.m_values) == 3
        for k in range(3):
            assert len(truth_result.p_values[k]) == n, (
                f"p_values[{k}] length mismatch"
            )
            assert len(truth_result.m_values[k]) == n, (
                f"m_values[{k}] length mismatch"
            )

        # --- CalibrationTruth shape checks ---
        assert calibration_truth.contrast_cate_per_visitor is not None
        assert len(calibration_truth.contrast_cate_per_visitor) == 2
        assert calibration_truth.p_per_visitor is not None
        assert len(calibration_truth.p_per_visitor) == 3
        assert calibration_truth.m_per_visitor is not None
        assert len(calibration_truth.m_per_visitor) == 3
        for k in range(3):
            assert calibration_truth.p_per_visitor[k].n_visitors == n, (
                f"p_per_visitor[{k}].n_visitors mismatch"
            )
            assert calibration_truth.m_per_visitor[k].n_visitors == n, (
                f"m_per_visitor[{k}].n_visitors mismatch"
            )

        # --- RPV-contrast identity for both treatment-vs-control contrasts ---
        p_vals = truth_result.p_values
        m_vals = truth_result.m_values
        for j in range(2):
            expected_contrast = p_vals[j + 1] * m_vals[j + 1] - p_vals[0] * m_vals[0]
            actual_contrast = calibration_truth.contrast_cate_per_visitor[j].values
            np.testing.assert_allclose(
                actual_contrast,
                expected_contrast,
                atol=1e-9,
                err_msg=(
                    f"End-to-end: contrast_cate_per_visitor[{j}] RPV identity violated"
                ),
            )
