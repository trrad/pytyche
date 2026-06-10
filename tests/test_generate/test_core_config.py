"""Tests for V2 generator core — config scaffold and public entrypoint.

Tasks:
  1.1  V2GeneratorConfig typed config objects with fail-closed validation.
  1.2  generate_v2_core(config) -> CalibrationBundle public entrypoint (stub).
"""

from __future__ import annotations

import numpy as np
import pytest

from pytyche.generators.core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    MixtureConfig,
    SurfaceConfig,
    V2GeneratorConfig,
    generate_v2_core,
)

# ---------------------------------------------------------------------------
# Task 1.1 — Config scaffold
# ---------------------------------------------------------------------------


class TestFeatureSpec:
    def test_continuous_feature_spec_is_valid(self) -> None:
        spec = FeatureSpec(name="age", kind="continuous")
        assert spec.name == "age"
        assert spec.kind == "continuous"

    def test_categorical_feature_spec_is_valid(self) -> None:
        spec = FeatureSpec(name="device", kind="categorical")
        assert spec.kind == "categorical"

    def test_binary_feature_spec_is_valid(self) -> None:
        spec = FeatureSpec(name="is_mobile", kind="binary")
        assert spec.kind == "binary"

    def test_invalid_kind_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="kind"):
            FeatureSpec(name="x", kind="ordinal")  # type: ignore[arg-type]

    def test_empty_name_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="name"):
            FeatureSpec(name="", kind="continuous")

    def test_feature_spec_is_frozen(self) -> None:
        spec = FeatureSpec(name="age", kind="continuous")
        with pytest.raises(AttributeError):
            spec.name = "other"  # type: ignore[misc]


class TestCopulaConfig:
    def test_minimal_copula_config_is_valid(self) -> None:
        features = (FeatureSpec(name="x1", kind="continuous"),)
        cfg = CopulaConfig(features=features, correlation=np.eye(1))
        assert cfg.features == features
        assert cfg.correlation.shape == (1, 1)

    def test_correlation_shape_must_match_features(self) -> None:
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        with pytest.raises(ValueError, match="correlation"):
            CopulaConfig(features=features, correlation=np.eye(1))

    def test_correlation_is_read_only(self) -> None:
        cfg = CopulaConfig(
            features=(FeatureSpec(name="x1", kind="continuous"),),
            correlation=np.eye(1),
        )
        with pytest.raises(ValueError, match="read-only"):
            cfg.correlation[0, 0] = 99.0

    def test_copula_config_is_frozen(self) -> None:
        cfg = CopulaConfig(
            features=(FeatureSpec(name="x1", kind="continuous"),),
            correlation=np.eye(1),
        )
        with pytest.raises(AttributeError):
            cfg.features = ()  # type: ignore[misc]


class TestMixtureConfig:
    def test_minimal_mixture_config_is_valid(self) -> None:
        features = (FeatureSpec(name="x1", kind="continuous"),)
        cfg = MixtureConfig(
            features=features,
            weights=(0.6, 0.4),
            cluster_params=({"x1_mean": 0.0}, {"x1_mean": 1.0}),
        )
        assert cfg.features == features
        assert len(cfg.weights) == 2
        assert len(cfg.cluster_params) == 2

    def test_weights_must_be_positive(self) -> None:
        features = (FeatureSpec(name="x1", kind="continuous"),)
        with pytest.raises(ValueError, match="weight"):
            MixtureConfig(
                features=features,
                weights=(0.0, 1.0),
                cluster_params=({}, {}),
            )

    def test_weights_and_cluster_params_must_match_length(self) -> None:
        features = (FeatureSpec(name="x1", kind="continuous"),)
        with pytest.raises(ValueError, match="cluster"):
            MixtureConfig(
                features=features,
                weights=(0.5, 0.5),
                cluster_params=({},),  # length mismatch
            )

    def test_mixture_config_is_frozen(self) -> None:
        cfg = MixtureConfig(
            features=(FeatureSpec(name="x1", kind="continuous"),),
            weights=(1.0,),
            cluster_params=({},),
        )
        with pytest.raises(AttributeError):
            cfg.weights = ()  # type: ignore[misc]


class TestSurfaceConfig:
    def test_surface_config_with_callable(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        cfg = SurfaceConfig(fn=fn)
        assert cfg.fn is fn

    def test_surface_config_is_frozen(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        cfg = SurfaceConfig(fn=fn)
        with pytest.raises(AttributeError):
            cfg.fn = fn  # type: ignore[misc]


class TestAssignmentConfig:
    def test_default_allocation_is_balanced(self) -> None:
        cfg = AssignmentConfig()
        assert cfg.treatment_allocation == 0.5

    def test_custom_allocation_is_valid(self) -> None:
        cfg = AssignmentConfig(treatment_allocation=0.3)
        assert cfg.treatment_allocation == 0.3

    def test_allocation_must_be_in_open_unit_interval(self) -> None:
        with pytest.raises(ValueError, match="allocation"):
            AssignmentConfig(treatment_allocation=0.0)
        with pytest.raises(ValueError, match="allocation"):
            AssignmentConfig(treatment_allocation=1.0)

    def test_assignment_config_is_frozen(self) -> None:
        cfg = AssignmentConfig()
        with pytest.raises(AttributeError):
            cfg.treatment_allocation = 0.9  # type: ignore[misc]


class TestMetricMode:
    def test_binary_metric_mode_valid(self) -> None:
        mode = MetricMode(metric_id="conversion_rate", p0_surface=SurfaceConfig(fn=lambda X: np.zeros(len(X))), p1_surface=SurfaceConfig(fn=lambda X: np.zeros(len(X))))  # type: ignore[arg-type]
        assert mode.metric_id == "conversion_rate"
        assert mode.m0_surface is None
        assert mode.m1_surface is None

    def test_hurdle_metric_mode_valid(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=SurfaceConfig(fn=fn),
            p1_surface=SurfaceConfig(fn=fn),
            m0_surface=SurfaceConfig(fn=fn),
            m1_surface=SurfaceConfig(fn=fn),
            sigma0_surface=SurfaceConfig(fn=fn),
            sigma1_surface=SurfaceConfig(fn=fn),
        )
        assert mode.m0_surface is not None
        assert mode.m1_surface is not None
        assert mode.sigma0_surface is not None
        assert mode.sigma1_surface is not None

    def test_unknown_metric_id_raises_value_error(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="metric_id"):
            MetricMode(
                metric_id="unknown_metric",
                p0_surface=SurfaceConfig(fn=fn),
                p1_surface=SurfaceConfig(fn=fn),
            )

    def test_binary_metric_with_hurdle_surfaces_raises_value_error(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="conversion_rate"):
            MetricMode(
                metric_id="conversion_rate",
                p0_surface=SurfaceConfig(fn=fn),
                p1_surface=SurfaceConfig(fn=fn),
                m0_surface=SurfaceConfig(fn=fn),
            )

    def test_hurdle_metric_with_missing_surfaces_raises_value_error(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="revenue_per_visitor"):
            MetricMode(
                metric_id="revenue_per_visitor",
                p0_surface=SurfaceConfig(fn=fn),
                p1_surface=SurfaceConfig(fn=fn),
                m0_surface=SurfaceConfig(fn=fn),
                # m1_surface intentionally missing
            )

    def test_metric_mode_is_frozen(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        mode = MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=fn),
            p1_surface=SurfaceConfig(fn=fn),
        )
        with pytest.raises(AttributeError):
            mode.metric_id = "other"  # type: ignore[misc]


class TestV2GeneratorConfig:
    def _make_copula_config(self) -> CopulaConfig:
        return CopulaConfig(
            features=(FeatureSpec(name="x1", kind="continuous"),),
            correlation=np.eye(1),
        )

    def _make_metric_mode(self) -> MetricMode:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        return MetricMode(
            metric_id="conversion_rate",
            p0_surface=SurfaceConfig(fn=fn),
            p1_surface=SurfaceConfig(fn=fn),
        )

    def test_valid_config_with_copula_sampler(self) -> None:
        cfg = V2GeneratorConfig(
            n_visitors=200,
            feature_sampler=self._make_copula_config(),
            metric_mode=self._make_metric_mode(),
            assignment=AssignmentConfig(),
            seed=42,
        )
        assert cfg.n_visitors == 200
        assert cfg.seed == 42

    def test_valid_config_with_mixture_sampler(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        cfg = V2GeneratorConfig(
            n_visitors=300,
            feature_sampler=MixtureConfig(
                features=(FeatureSpec(name="x1", kind="continuous"),),
                weights=(0.5, 0.5),
                cluster_params=({"x1_mean": 0.0}, {"x1_mean": 1.0}),
            ),
            metric_mode=MetricMode(
                metric_id="conversion_rate",
                p0_surface=SurfaceConfig(fn=fn),
                p1_surface=SurfaceConfig(fn=fn),
            ),
            assignment=AssignmentConfig(),
            seed=0,
        )
        assert cfg.n_visitors == 300

    def test_n_visitors_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="n_visitors"):
            V2GeneratorConfig(
                n_visitors=0,
                feature_sampler=self._make_copula_config(),
                metric_mode=self._make_metric_mode(),
                assignment=AssignmentConfig(),
                seed=42,
            )

    def test_config_is_frozen(self) -> None:
        cfg = V2GeneratorConfig(
            n_visitors=100,
            feature_sampler=self._make_copula_config(),
            metric_mode=self._make_metric_mode(),
            assignment=AssignmentConfig(),
            seed=42,
        )
        with pytest.raises(AttributeError):
            cfg.n_visitors = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Task 1.2 — Public entrypoint contract
# ---------------------------------------------------------------------------


class TestGenerateV2CoreEntrypoint:
    def _make_minimal_config(self) -> V2GeneratorConfig:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        return V2GeneratorConfig(
            n_visitors=200,
            feature_sampler=CopulaConfig(
                features=(FeatureSpec(name="x1", kind="continuous"),),
                correlation=np.eye(1),
            ),
            metric_mode=MetricMode(
                metric_id="conversion_rate",
                p0_surface=SurfaceConfig(fn=fn),
                p1_surface=SurfaceConfig(fn=fn),
            ),
            assignment=AssignmentConfig(),
            seed=42,
        )

    def test_generate_v2_core_returns_calibration_bundle(self) -> None:
        """Entrypoint runs the full pipeline and returns a CalibrationBundle."""
        from pytyche.contracts import CalibrationBundle
        cfg = self._make_minimal_config()
        result = generate_v2_core(cfg)
        assert isinstance(result, CalibrationBundle)


class TestCopulaCorrelationValidation:
    """CopulaConfig validates correlation matrix properties beyond shape."""

    def test_nonsymmetric_raises(self) -> None:
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        bad_corr = np.array([[1.0, 0.5], [0.3, 1.0]])
        with pytest.raises(ValueError, match="symmetric"):
            CopulaConfig(features=features, correlation=bad_corr)

    def test_nonunit_diagonal_raises(self) -> None:
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        bad_corr = np.array([[0.9, 0.0], [0.0, 1.0]])
        with pytest.raises(ValueError, match="diagonal"):
            CopulaConfig(features=features, correlation=bad_corr)

    def test_non_psd_raises(self) -> None:
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        bad_corr = np.array([[1.0, 1.5], [1.5, 1.0]])
        with pytest.raises(ValueError, match="positive semi-definite"):
            CopulaConfig(features=features, correlation=bad_corr)

    def test_valid_non_identity_accepted(self) -> None:
        features = (
            FeatureSpec(name="x1", kind="continuous"),
            FeatureSpec(name="x2", kind="continuous"),
        )
        good_corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        cfg = CopulaConfig(features=features, correlation=good_corr)
        assert cfg.correlation.shape == (2, 2)


class TestMetricModeSigma:
    """MetricMode enforces sigma surface requirements."""

    def test_hurdle_missing_sigma_raises(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="sigma"):
            MetricMode(
                metric_id="revenue_per_visitor",
                p0_surface=SurfaceConfig(fn=fn),
                p1_surface=SurfaceConfig(fn=fn),
                m0_surface=SurfaceConfig(fn=fn),
                m1_surface=SurfaceConfig(fn=fn),
                # sigma0_surface and sigma1_surface intentionally missing
            )

    def test_binary_with_sigma_raises(self) -> None:
        def fn(X: object) -> np.ndarray:
            return np.zeros(len(X))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="conversion_rate"):
            MetricMode(
                metric_id="conversion_rate",
                p0_surface=SurfaceConfig(fn=fn),
                p1_surface=SurfaceConfig(fn=fn),
                sigma0_surface=SurfaceConfig(fn=fn),
            )


# --- Phase 9.1: MetricMode per-arm surfaces ---


def _make_surface() -> SurfaceConfig:
    """Return a minimal SurfaceConfig for use in K-arm surface list tests."""
    return SurfaceConfig(fn=lambda X: np.zeros(len(X)))  # type: ignore[arg-type]


class TestMetricModePerArmSurfaces:
    """Phase 9.1 — MetricMode K-arm surface list fields and n_treatments property."""

    def test_metric_mode_k2_paired_form_unchanged(self) -> None:
        """K=2 revenue_per_visitor with six paired surfaces still constructs; n_treatments==2;
        per-arm list fields are all None."""
        s = _make_surface()
        mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=s,
            p1_surface=s,
            m0_surface=s,
            m1_surface=s,
            sigma0_surface=s,
            sigma1_surface=s,
        )
        assert mode.n_treatments == 2
        assert mode.p_surfaces is None
        assert mode.m_surfaces is None
        assert mode.sigma_surfaces is None

    def test_metric_mode_k2_paired_validation_preserved(self) -> None:
        """Existing __post_init__ validation still fires bit-for-bit after the new fields are added."""
        s = _make_surface()
        # conversion_rate with an m0_surface must still raise
        with pytest.raises(ValueError, match="conversion_rate"):
            MetricMode(
                metric_id="conversion_rate",
                p0_surface=s,
                p1_surface=s,
                m0_surface=s,
            )
        # revenue_per_visitor missing m1_surface must still raise
        with pytest.raises(ValueError, match="revenue_per_visitor"):
            MetricMode(
                metric_id="revenue_per_visitor",
                p0_surface=s,
                p1_surface=s,
                m0_surface=s,
                # m1_surface intentionally absent
            )

    def test_metric_mode_k3_per_arm_surface_lists(self) -> None:
        """revenue_per_visitor with len-3 per-arm surface lists constructs; n_treatments==3."""
        s = _make_surface()
        mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=None,  # type: ignore[arg-type]
            p1_surface=None,  # type: ignore[arg-type]
            p_surfaces=[s, s, s],
            m_surfaces=[s, s, s],
            sigma_surfaces=[s, s, s],
        )
        assert mode.n_treatments == 3

    def test_metric_mode_k10_per_arm_surface_lists(self) -> None:
        """revenue_per_visitor with len-10 per-arm surface lists constructs; n_treatments==10."""
        s = _make_surface()
        mode = MetricMode(
            metric_id="revenue_per_visitor",
            p0_surface=None,  # type: ignore[arg-type]
            p1_surface=None,  # type: ignore[arg-type]
            p_surfaces=[s] * 10,
            m_surfaces=[s] * 10,
            sigma_surfaces=[s] * 10,
        )
        assert mode.n_treatments == 10

    @pytest.mark.parametrize(
        "kwargs,expected_n_arms",
        [
            (
                # paired form → 2
                {
                    "metric_id": "revenue_per_visitor",
                    "p0_surface": _make_surface(),
                    "p1_surface": _make_surface(),
                    "m0_surface": _make_surface(),
                    "m1_surface": _make_surface(),
                    "sigma0_surface": _make_surface(),
                    "sigma1_surface": _make_surface(),
                },
                2,
            ),
            (
                # len-3 list form → 3
                {
                    "metric_id": "revenue_per_visitor",
                    "p0_surface": None,
                    "p1_surface": None,
                    "p_surfaces": [_make_surface(), _make_surface(), _make_surface()],
                    "m_surfaces": [_make_surface(), _make_surface(), _make_surface()],
                    "sigma_surfaces": [_make_surface(), _make_surface(), _make_surface()],
                },
                3,
            ),
            (
                # len-10 list form → 10
                {
                    "metric_id": "revenue_per_visitor",
                    "p0_surface": None,
                    "p1_surface": None,
                    "p_surfaces": [_make_surface()] * 10,
                    "m_surfaces": [_make_surface()] * 10,
                    "sigma_surfaces": [_make_surface()] * 10,
                },
                10,
            ),
        ],
    )
    def test_metric_mode_n_arms_property(
        self, kwargs: dict, expected_n_arms: int
    ) -> None:
        """n_treatments returns 2 for paired form; len(p_surfaces) for list form."""
        mode = MetricMode(**kwargs)  # type: ignore[arg-type]
        assert mode.n_treatments == expected_n_arms

    def test_metric_mode_list_form_requires_k_at_least_3(self) -> None:
        """A 2-entry surface list raises: the truth-computation dispatch routes
        list-form surfaces through the multi-treatment path only at K >= 3, so a
        list-form K=2 would die later on an internal assert — the constructor
        must reject it loudly and point at the paired form."""
        s = _make_surface()
        with pytest.raises(ValueError, match=r"K >= 3"):
            MetricMode(
                metric_id="revenue_per_visitor",
                p0_surface=None,  # type: ignore[arg-type]
                p1_surface=None,  # type: ignore[arg-type]
                p_surfaces=[s, s],
                m_surfaces=[s, s],
                sigma_surfaces=[s, s],
            )

    def test_metric_mode_rejects_mixed_paired_and_list_forms(self) -> None:
        """Populating any paired surface alongside p_surfaces raises."""
        s = _make_surface()
        with pytest.raises(ValueError, match=r"cannot mix"):
            MetricMode(
                metric_id="revenue_per_visitor",
                p0_surface=s,
                p1_surface=None,  # type: ignore[arg-type]
                p_surfaces=[s, s, s],
                m_surfaces=[s, s, s],
                sigma_surfaces=[s, s, s],
            )

    def test_metric_mode_list_form_conversion_rate_rejects_hurdle_surfaces(self) -> None:
        """conversion_rate with m_surfaces/sigma_surfaces raises (no hurdle channel)."""
        s = _make_surface()
        with pytest.raises(ValueError, match=r"conversion_rate"):
            MetricMode(
                metric_id="conversion_rate",
                p0_surface=None,  # type: ignore[arg-type]
                p1_surface=None,  # type: ignore[arg-type]
                p_surfaces=[s, s, s],
                m_surfaces=[s, s, s],
            )

    def test_metric_mode_list_form_rejects_length_mismatch(self) -> None:
        """m_surfaces/sigma_surfaces shorter than p_surfaces raises."""
        s = _make_surface()
        with pytest.raises(ValueError, match=r"same\s+length"):
            MetricMode(
                metric_id="revenue_per_visitor",
                p0_surface=None,  # type: ignore[arg-type]
                p1_surface=None,  # type: ignore[arg-type]
                p_surfaces=[s, s, s],
                m_surfaces=[s, s],
                sigma_surfaces=[s, s, s],
            )
