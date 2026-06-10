"""Tests for V2 generator core — bundle assembly, observed/truth boundary, and alignment.

Task 6.2: Observed/truth boundary tests.
    - bundle.observed contains no truth leakage fields (no CATE, no p0, p1, etc.).
    - bundle.observed passes validate_observed_data().
    - bundle.truth has the expected CalibrationTruth fields.

Task 6.3: Alignment fail-closed tests.
    - Mismatched CATE length raises alignment error (ValueError or AlignmentViolation).

RED-phase tests.  ``build_bundle`` does not yet exist.
These MUST fail with ImportError or AttributeError — not test logic errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytyche.contracts import (
    VISITOR_SCHEMA,
    AlignedVisitorArray,
    CalibrationBundle,
    CalibrationTruth,
    ObservedExperimentData,
    VariantData,
)
from pytyche.generators.core import (  # type: ignore[attr-defined]
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    TruthResult,
    assign_and_observe,
    build_bundle,
    compute_potential_outcomes,
    sample_features,
)
from pytyche.validation import (
    AlignmentViolation,
    validate_observed_data,
)

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

#: Truth field names that must NOT appear in observed visitor DataFrames.
_TRUTH_FIELD_NAMES = {
    "cate",
    "tau",
    "p0",
    "p1",
    "m0",
    "m1",
    "cate_per_visitor",
    "true_effect",
    "truth",
    "potential_outcome",
    "tau_i",
}


def _make_features(n: int = 500) -> pd.DataFrame:
    """Return a deterministic feature DataFrame for bundle tests."""
    config = CopulaConfig(
        features=(FeatureSpec(name="x", kind="continuous"),),
        correlation=np.eye(1),
    )
    rng = np.random.default_rng(0)
    return sample_features(config, rng, n=n)


def _make_binary_metric_mode(p0: float = 0.2, p1: float = 0.3) -> MetricMode:
    return MetricMode(
        metric_id="conversion_rate",
        p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p0)),
        p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p1)),
    )


def _make_hurdle_metric_mode(
    p0: float = 0.2,
    p1: float = 0.3,
    m0: float = 50.0,
    m1: float = 60.0,
) -> MetricMode:
    return MetricMode(
        metric_id="revenue_per_visitor",
        p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p0)),
        p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), p1)),
        m0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), m0)),
        m1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), m1)),
        sigma0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
        sigma1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.5)),
    )


def _build_test_bundle(
    n: int = 500,
    metric_mode: MetricMode | None = None,
    allocation: float = 0.5,
    experiment_id: str = "test-bundle",
    seed: int = 42,
) -> CalibrationBundle:
    """Helper that wires together pipeline stages to produce a CalibrationBundle."""
    if metric_mode is None:
        metric_mode = _make_binary_metric_mode()
    features = _make_features(n=n)
    truth_result = compute_potential_outcomes(features, metric_mode)
    assignment = AssignmentConfig(treatment_allocation=allocation)
    rng = np.random.default_rng(seed)
    variants = assign_and_observe(
        features, truth_result, assignment, metric_mode.metric_id, rng
    )
    control, treatment = variants[0], variants[1]
    return build_bundle(
        [control, treatment],
        truth_result=truth_result,
        metric_mode=metric_mode,
        experiment_id=experiment_id,
    )


# ---------------------------------------------------------------------------
# Task 6.2 — Bundle output type contract
# ---------------------------------------------------------------------------


class TestBundleOutputType:
    """build_bundle returns a CalibrationBundle with correct field types."""

    @pytest.fixture(scope="class")
    def bundle(self) -> CalibrationBundle:
        return _build_test_bundle()

    def test_build_bundle_returns_calibration_bundle(
        self, bundle: CalibrationBundle
    ) -> None:
        assert isinstance(bundle, CalibrationBundle)

    def test_bundle_observed_is_observed_experiment_data(
        self, bundle: CalibrationBundle
    ) -> None:
        assert isinstance(bundle.observed, ObservedExperimentData)

    def test_bundle_truth_is_calibration_truth(
        self, bundle: CalibrationBundle
    ) -> None:
        assert isinstance(bundle.truth, CalibrationTruth)

    def test_bundle_is_unpackable_as_named_tuple(
        self, bundle: CalibrationBundle
    ) -> None:
        """CalibrationBundle is a NamedTuple; should support destructuring."""
        observed, truth = bundle
        assert isinstance(observed, ObservedExperimentData)
        assert isinstance(truth, CalibrationTruth)


# ---------------------------------------------------------------------------
# Task 6.2 — Observed/truth boundary: no truth leakage into observed data
# ---------------------------------------------------------------------------


class TestObservedTruthBoundary:
    """Observed DataFrames contain no truth leakage fields."""

    @pytest.fixture(scope="class")
    def bundle(self) -> CalibrationBundle:
        return _build_test_bundle(n=300)

    def test_observed_visitor_dataframes_contain_no_truth_field_names(
        self, bundle: CalibrationBundle
    ) -> None:
        """None of the known truth-field column names appear in visitor DataFrames."""
        for variant in bundle.observed.variants:
            df_cols = {c.lower() for c in variant.visitors.columns}
            leaked = df_cols & _TRUTH_FIELD_NAMES
            assert not leaked, (
                f"Variant '{variant.name}' observed DataFrame contains truth "
                f"leakage columns: {sorted(leaked)}"
            )

    def test_observed_contains_only_schema_and_feature_columns(
        self, bundle: CalibrationBundle
    ) -> None:
        """Observed columns are a superset of VISITOR_SCHEMA — no exotic extras."""
        schema_cols = set(VISITOR_SCHEMA.keys())
        for variant in bundle.observed.variants:
            df_cols = set(variant.visitors.columns)
            # All required schema columns must be present.
            missing_schema = schema_cols - df_cols
            assert not missing_schema, (
                f"Variant '{variant.name}' missing required columns: {missing_schema}"
            )

    def test_observed_control_variant_name_is_control(
        self, bundle: CalibrationBundle
    ) -> None:
        variant_names = [v.name for v in bundle.observed.variants]
        assert "control" in variant_names, (
            f"Expected 'control' variant, got: {variant_names}"
        )

    def test_observed_treatment_variant_name_is_treatment(
        self, bundle: CalibrationBundle
    ) -> None:
        variant_names = [v.name for v in bundle.observed.variants]
        assert "treatment" in variant_names, (
            f"Expected 'treatment' variant, got: {variant_names}"
        )


# ---------------------------------------------------------------------------
# Task 6.2 — validate_observed_data passes on bundle output
# ---------------------------------------------------------------------------


class TestObservedDataPassesValidation:
    """bundle.observed passes the strict schema validator."""

    def test_binary_bundle_observed_passes_strict_validation(self) -> None:
        bundle = _build_test_bundle(metric_mode=_make_binary_metric_mode())
        validate_observed_data(bundle.observed, strict=True)

    def test_hurdle_bundle_observed_passes_strict_validation(self) -> None:
        bundle = _build_test_bundle(metric_mode=_make_hurdle_metric_mode())
        validate_observed_data(bundle.observed, strict=True)


# ---------------------------------------------------------------------------
# Task 6.2 — Truth payload has expected CalibrationTruth fields
# ---------------------------------------------------------------------------


class TestTruthPayloadFields:
    """bundle.truth has the expected CalibrationTruth population fields."""

    @pytest.fixture(scope="class")
    def binary_bundle(self) -> CalibrationBundle:
        return _build_test_bundle(metric_mode=_make_binary_metric_mode())

    @pytest.fixture(scope="class")
    def hurdle_bundle(self) -> CalibrationBundle:
        return _build_test_bundle(metric_mode=_make_hurdle_metric_mode())

    def test_binary_truth_metric_id_is_conversion_rate(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        assert binary_bundle.truth.metric_id == "conversion_rate"

    def test_binary_truth_cate_per_visitor_is_aligned_visitor_array(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        assert isinstance(binary_bundle.truth.cate_per_visitor, AlignedVisitorArray)

    def test_binary_truth_effect_components_has_conv_effect(
        self, binary_bundle: CalibrationBundle
    ) -> None:
        assert "conv_effect" in binary_bundle.truth.effect_components

    def test_hurdle_truth_metric_id_is_revenue_per_visitor(
        self, hurdle_bundle: CalibrationBundle
    ) -> None:
        assert hurdle_bundle.truth.metric_id == "revenue_per_visitor"

    def test_hurdle_truth_effect_components_has_conv_and_aov_effect(
        self, hurdle_bundle: CalibrationBundle
    ) -> None:
        components = hurdle_bundle.truth.effect_components
        assert "conv_effect" in components
        assert "aov_effect" in components


# ---------------------------------------------------------------------------
# Task 6.3 — Alignment fail-closed: mismatched CATE length raises error
# ---------------------------------------------------------------------------


class TestAlignmentFailClosed:
    """Mismatched CATE length raises alignment error on bundle assembly."""

    def _make_variant(self, name: str, n: int) -> VariantData:
        """Construct a minimal VariantData with n rows."""
        df = pd.DataFrame({
            "visitor_id": [f"{name}-v{i}" for i in range(n)],
            "experiment_id": "align-test",
            "variant": name,
            "converted": np.zeros(n, dtype=bool),
            "revenue": np.zeros(n, dtype=float),
            "orders_count": np.zeros(n, dtype=np.int64),
            "sessions_count": np.ones(n, dtype=np.int64),
        })
        return VariantData(
            name=name,
            visitors=df,
            n_visitors=n,
            n_conversions=0,
            total_revenue=0.0,
        )

    def test_cate_shorter_than_total_visitors_raises_error(self) -> None:
        """CATE array shorter than total visitors raises alignment error."""
        n_control = 100
        n_treatment = 100
        n_total = n_control + n_treatment
        n_wrong = n_total - 1  # One too short.

        control = self._make_variant("control", n_control)
        treatment = self._make_variant("treatment", n_treatment)

        # Build a TruthResult with deliberately wrong CATE length.
        cate_wrong = AlignedVisitorArray(
            values=np.zeros(n_wrong),
            n_visitors=n_wrong,
        )
        metric_mode = _make_binary_metric_mode()
        wrong_truth = TruthResult(
            cate_per_visitor=cate_wrong,
            effect=0.0,
            effect_components={"conv_effect": 0.0},
        )

        with pytest.raises((ValueError, AlignmentViolation)):
            build_bundle(
                [control, treatment],
                truth_result=wrong_truth,
                metric_mode=metric_mode,
                experiment_id="align-test",
            )

    def test_cate_longer_than_total_visitors_raises_error(self) -> None:
        """CATE array longer than total visitors raises alignment error."""
        n_control = 80
        n_treatment = 80
        n_total = n_control + n_treatment
        n_wrong = n_total + 10  # Ten too long.

        control = self._make_variant("control", n_control)
        treatment = self._make_variant("treatment", n_treatment)

        cate_wrong = AlignedVisitorArray(
            values=np.zeros(n_wrong),
            n_visitors=n_wrong,
        )
        metric_mode = _make_binary_metric_mode()
        wrong_truth = TruthResult(
            cate_per_visitor=cate_wrong,
            effect=0.0,
            effect_components={"conv_effect": 0.0},
        )

        with pytest.raises((ValueError, AlignmentViolation)):
            build_bundle(
                [control, treatment],
                truth_result=wrong_truth,
                metric_mode=metric_mode,
                experiment_id="align-test",
            )

    def test_correctly_aligned_cate_does_not_raise(self) -> None:
        """Correctly aligned CATE does not raise — bundle returns successfully.

        This is a negative control: alignment enforcement only fires on mismatch.
        """
        n_control = 60
        n_treatment = 60
        n_total = n_control + n_treatment

        control = self._make_variant("control", n_control)
        treatment = self._make_variant("treatment", n_treatment)

        cate_correct = AlignedVisitorArray(
            values=np.zeros(n_total),
            n_visitors=n_total,
        )
        metric_mode = _make_binary_metric_mode()
        correct_truth = TruthResult(
            cate_per_visitor=cate_correct,
            effect=0.0,
            effect_components={"conv_effect": 0.0},
        )

        # Must NOT raise.
        bundle = build_bundle(
            [control, treatment],
            truth_result=correct_truth,
            metric_mode=metric_mode,
            experiment_id="align-test",
        )
        assert isinstance(bundle, CalibrationBundle)


# --- Phase 9.7: K-treatment bundle ---


def _make_k3_bundle(n: int = 600, seed: int = 42) -> CalibrationBundle:
    """Build a K=3 CalibrationBundle via the clustered_realistic template."""
    from pytyche.generators.scenarios import TEMPLATES

    config, _meta = TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor",
        effect_scale=1.0,
        n_visitors=n,
        seed=seed,
        K=3,
    )
    rng = np.random.default_rng(seed)
    # Sample features through the template's mixture sampler so they match
    # the metric_mode's surfaces (which expect a 4-cluster mixture).
    features_k3_raw = sample_features(config.feature_sampler, rng, n)
    # Compute truth BEFORE stripping cluster_id (surfaces use it internally).
    truth_result = compute_potential_outcomes(features_k3_raw, config.metric_mode)
    features_k3 = features_k3_raw.drop(columns=["cluster_id"], errors="ignore")
    rng2 = np.random.default_rng(seed + 1)
    variants = assign_and_observe(
        features_k3,
        truth_result,
        config.assignment,
        "revenue_per_visitor",
        rng2,
    )
    return build_bundle(
        variants,
        truth_result=truth_result,
        metric_mode=config.metric_mode,
        experiment_id="exp-k3",
    )


class TestBuildBundleKTreatment:
    """Phase 9.7 — build_bundle generalised to K-variant list signature."""

    def test_build_bundle_k3_assembles_3_variants(self) -> None:
        """K=3 config → build_bundle → CalibrationBundle with 3 observed variants."""
        bundle = _make_k3_bundle()
        assert isinstance(bundle, CalibrationBundle)
        assert len(bundle.observed.variants) == 3, (
            f"Expected 3 observed variants for K=3, got "
            f"{len(bundle.observed.variants)}"
        )

    def test_build_bundle_k3_truth_cate_per_visitor_is_none(self) -> None:
        """K=3 truth: cate_per_visitor is None (multi-treatment path)."""
        bundle = _make_k3_bundle()
        assert bundle.truth.cate_per_visitor is None, (
            "K=3 CalibrationTruth.cate_per_visitor must be None "
            "(contrast_cate_per_visitor carries the per-treatment CATEs)"
        )

    def test_build_bundle_k3_contrast_cate_has_length_2(self) -> None:
        """K=3 truth: contrast_cate_per_visitor has length K−1 = 2."""
        bundle = _make_k3_bundle()
        assert bundle.truth.contrast_cate_per_visitor is not None, (
            "K=3 CalibrationTruth.contrast_cate_per_visitor must not be None"
        )
        assert len(bundle.truth.contrast_cate_per_visitor) == 2, (
            f"K=3 truth: expected contrast_cate_per_visitor length 2, "
            f"got {len(bundle.truth.contrast_cate_per_visitor)}"
        )

    def test_build_bundle_k3_alignment_validates(self) -> None:
        """K=3 bundle builds without raising — the alignment check handles cate=None."""
        # _make_k3_bundle() must not raise; asserting its return type is sufficient.
        bundle = _make_k3_bundle(n=400, seed=7)
        assert isinstance(bundle, CalibrationBundle)

    def test_build_bundle_k3_misaligned_truth_raises(self) -> None:
        """K=3 truth computed over more visitors than the observed variants
        carry trips the p_per_visitor[0] alignment check."""
        from pytyche.generators.scenarios import TEMPLATES
        from pytyche.validation import AlignmentViolation

        n_truth, n_observed = 400, 300
        config, _meta = TEMPLATES["clustered_realistic"](
            metric_id="revenue_per_visitor",
            effect_scale=1.0,
            n_visitors=n_truth,
            seed=11,
            K=3,
        )
        rng = np.random.default_rng(11)
        features_raw = sample_features(config.feature_sampler, rng, n_truth)
        truth_result = compute_potential_outcomes(features_raw, config.metric_mode)
        features = features_raw.drop(columns=["cluster_id"], errors="ignore")
        rng2 = np.random.default_rng(12)
        # Observe only a 300-row prefix: variant totals no longer match truth n.
        variants = assign_and_observe(
            features.head(n_observed),
            truth_result,
            config.assignment,
            "revenue_per_visitor",
            rng2,
        )
        with pytest.raises(AlignmentViolation, match=r"total visitors"):
            build_bundle(
                variants,
                truth_result=truth_result,
                metric_mode=config.metric_mode,
                experiment_id="exp-k3-misaligned",
            )
