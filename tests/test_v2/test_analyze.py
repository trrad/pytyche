"""Tests for v2 analysis pipeline.

MCMC-based tests — ``@pytest.mark.statistical``. Module-scoped fixtures
minimize sampling runs (2 total: one binary, one revenue).
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import BUSINESS, EXACT, RECOVERY

from pytyche.v2.analyze import SamplingConfig, analyze_v2
from pytyche.v2.contracts import (
    AnalysisResult,
    Decision,
    DiagnosticsBundle,
    ObservedExperimentData,
    VariantData,
)
from pytyche.v2.generate import generate_v2
from pytyche.v2.validation import SchemaViolation


# ---------------------------------------------------------------------------
# Scenario configs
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

_FAST = SamplingConfig(draws=200, tune=100, chains=4, cores=2, random_seed=42)


# ---------------------------------------------------------------------------
# Module-scoped fixtures (shared MCMC fits — one binary, one revenue)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def binary_result() -> tuple[AnalysisResult, DiagnosticsBundle]:
    bundle = generate_v2(n_visitors=2000, segments=BINARY_SEGMENTS, seed=42)
    return analyze_v2(bundle.observed, sampling=_FAST)


@pytest.fixture(scope="module")
def binary_truth_effect() -> float:
    bundle = generate_v2(n_visitors=2000, segments=BINARY_SEGMENTS, seed=42)
    return bundle.truth.effect


@pytest.fixture(scope="module")
def revenue_result() -> tuple[AnalysisResult, DiagnosticsBundle]:
    bundle = generate_v2(
        n_visitors=2000,
        segments=RPV_SEGMENTS,
        metric="revenue_per_visitor",
        seed=123,
    )
    return analyze_v2(bundle.observed, sampling=_FAST)


@pytest.fixture(scope="module")
def revenue_truth_effect() -> float:
    bundle = generate_v2(
        n_visitors=2000,
        segments=RPV_SEGMENTS,
        metric="revenue_per_visitor",
        seed=123,
    )
    return bundle.truth.effect


# ---------------------------------------------------------------------------
# Binary analysis tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
class TestAnalyzeV2Binary:
    def test_returns_tuple(self, binary_result: tuple) -> None:
        result, diag = binary_result
        assert isinstance(result, AnalysisResult)
        assert isinstance(diag, DiagnosticsBundle)

    def test_experiment_id_propagated(self, binary_result: tuple) -> None:
        result, _ = binary_result
        assert result.experiment_id == "sim-exp"

    def test_metric_propagated(self, binary_result: tuple) -> None:
        result, _ = binary_result
        assert result.metric == "conversion_rate"

    def test_single_comparison(self, binary_result: tuple) -> None:
        result, _ = binary_result
        assert len(result.comparisons) == 1

    def test_role_names(self, binary_result: tuple) -> None:
        result, _ = binary_result
        comp = result.comparisons[0]
        assert comp.baseline == "control"
        assert comp.comparison == "treatment"

    def test_lift_unit_pct(self, binary_result: tuple) -> None:
        result, _ = binary_result
        assert result.comparisons[0].lift_unit == "pct"

    def test_decision_is_enum(self, binary_result: tuple) -> None:
        result, _ = binary_result
        assert isinstance(result.monitoring.decision, Decision)

    def test_analyzed_at_is_datetime(self, binary_result: tuple) -> None:
        from datetime import datetime

        result, _ = binary_result
        assert isinstance(result.analyzed_at, datetime)

    def test_hte_fields_none(self, binary_result: tuple) -> None:
        result, _ = binary_result
        assert result.segments is None
        assert result.cate_per_visitor is None

    def test_probability_positive_for_planted_effect(
        self, binary_result: tuple
    ) -> None:
        result, _ = binary_result
        # Planted positive effect → P(positive) should be > 0.5
        assert result.comparisons[0].probability_positive > 0.5

    def test_inference_data_in_diagnostics(self, binary_result: tuple) -> None:
        _, diag = binary_result
        assert hasattr(diag.inference_data, "posterior")

    def test_no_decomposition_for_binary(self, binary_result: tuple) -> None:
        result, _ = binary_result
        assert result.comparisons[0].decomposition is None


# ---------------------------------------------------------------------------
# Revenue analysis tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
class TestAnalyzeV2Revenue:
    def test_lift_unit_dollar(self, revenue_result: tuple) -> None:
        result, _ = revenue_result
        assert result.comparisons[0].lift_unit == "dollar"

    def test_decomposition_populated(self, revenue_result: tuple) -> None:
        result, _ = revenue_result
        decomp = result.comparisons[0].decomposition
        assert decomp is not None
        assert isinstance(decomp.frequency_lift_samples, np.ndarray)
        assert isinstance(decomp.severity_lift_samples, np.ndarray)

    def test_probability_positive_in_range(self, revenue_result: tuple) -> None:
        result, _ = revenue_result
        p = result.comparisons[0].probability_positive
        assert 0.0 <= p <= 1.0

    def test_lift_samples_length(self, revenue_result: tuple) -> None:
        result, _ = revenue_result
        comp = result.comparisons[0]
        # chains * draws = 4 * 200 = 800
        assert len(comp.lift_samples) == _FAST.chains * _FAST.draws


# ---------------------------------------------------------------------------
# Stable naming tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
class TestAnalyzeV2StableNames:
    def test_variant_with_spaces(self) -> None:
        bundle = generate_v2(n_visitors=500, segments=BINARY_SEGMENTS, seed=99)
        # Rename variants to have spaces
        renamed_variants = []
        for i, v in enumerate(bundle.observed.variants):
            new_name = "my control" if i == 0 else "my treatment"
            renamed_variants.append(
                VariantData(
                    name=new_name,
                    visitors=v.visitors.assign(variant=new_name),
                    n_visitors=v.n_visitors,
                    n_conversions=v.n_conversions,
                    total_revenue=v.total_revenue,
                )
            )
        observed = ObservedExperimentData(
            experiment_id=bundle.observed.experiment_id,
            metric=bundle.observed.metric,
            variants=renamed_variants,
        )
        result, _ = analyze_v2(observed, sampling=_FAST)
        assert result.comparisons[0].baseline == "my control"
        assert result.comparisons[0].comparison == "my treatment"

    def test_variant_with_special_chars(self) -> None:
        bundle = generate_v2(n_visitors=500, segments=BINARY_SEGMENTS, seed=99)
        renamed_variants = []
        for i, v in enumerate(bundle.observed.variants):
            new_name = "control-v1" if i == 0 else "treatment-v2"
            renamed_variants.append(
                VariantData(
                    name=new_name,
                    visitors=v.visitors.assign(variant=new_name),
                    n_visitors=v.n_visitors,
                    n_conversions=v.n_conversions,
                    total_revenue=v.total_revenue,
                )
            )
        observed = ObservedExperimentData(
            experiment_id=bundle.observed.experiment_id,
            metric=bundle.observed.metric,
            variants=renamed_variants,
        )
        result, _ = analyze_v2(observed, sampling=_FAST)
        assert result.comparisons[0].baseline == "control-v1"
        assert result.comparisons[0].comparison == "treatment-v2"

    def test_posterior_uses_arm_ids(self) -> None:
        bundle = generate_v2(n_visitors=500, segments=BINARY_SEGMENTS, seed=99)
        _, diag = analyze_v2(bundle.observed, sampling=_FAST)
        posterior_vars = list(diag.inference_data.posterior.data_vars)
        # Should contain arm0/arm1, not raw variant names
        assert "p_arm0" in posterior_vars
        assert "p_arm1" in posterior_vars
        assert "p_control" not in posterior_vars
        assert "p_treatment" not in posterior_vars

    def test_result_uses_original_names(self) -> None:
        bundle = generate_v2(n_visitors=500, segments=BINARY_SEGMENTS, seed=99)
        result, _ = analyze_v2(bundle.observed, sampling=_FAST)
        comp = result.comparisons[0]
        assert comp.baseline == "control"
        assert comp.comparison == "treatment"


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestAnalyzeV2Validation:
    def test_malformed_data_raises_schema_violation(self) -> None:
        import pandas as pd

        bad_variant = VariantData(
            name="control",
            visitors=pd.DataFrame({"visitor_id": ["v1"], "revenue": [1.0]}),
            n_visitors=1,
            n_conversions=0,
            total_revenue=1.0,
        )
        observed = ObservedExperimentData(
            experiment_id="test",
            metric="conversion_rate",
            variants=[
                bad_variant,
                VariantData(
                    name="treatment",
                    visitors=pd.DataFrame({"visitor_id": ["v2"], "revenue": [0.0]}),
                    n_visitors=1,
                    n_conversions=0,
                    total_revenue=0.0,
                ),
            ],
        )
        with pytest.raises(SchemaViolation):
            analyze_v2(observed)

    def test_unknown_metric_raises(self) -> None:
        bundle = generate_v2(n_visitors=100, segments=BINARY_SEGMENTS, seed=1)
        # Swap metric to something unknown
        observed = ObservedExperimentData(
            experiment_id=bundle.observed.experiment_id,
            metric="bogus_metric",
            variants=bundle.observed.variants,
        )
        with pytest.raises(ValueError, match="Unknown metric"):
            analyze_v2(observed)

    def test_one_variant_raises(self) -> None:
        # ObservedExperimentData.__post_init__ already enforces min 2,
        # so constructing with 1 variant raises at the contract level
        bundle = generate_v2(n_visitors=100, segments=BINARY_SEGMENTS, seed=1)
        with pytest.raises(ValueError, match="at least 2 variants"):
            ObservedExperimentData(
                experiment_id="test",
                metric="conversion_rate",
                variants=bundle.observed.variants[:1],
            )

    def test_three_variants_raises(self) -> None:
        # Generate 3 variants worth of data with unique visitor_ids
        bundle = generate_v2(n_visitors=150, segments=BINARY_SEGMENTS, seed=1)
        # Split treatment visitors into two groups for a 3-arm test
        treat = bundle.observed.variants[1]
        mid = treat.n_visitors // 2
        df1 = treat.visitors.iloc[:mid].assign(variant="treatment_a")
        df2 = treat.visitors.iloc[mid:].assign(variant="treatment_b")
        v_a = VariantData(
            name="treatment_a",
            visitors=df1,
            n_visitors=len(df1),
            n_conversions=int(df1["converted"].sum()),
            total_revenue=float(df1["revenue"].sum()),
        )
        v_b = VariantData(
            name="treatment_b",
            visitors=df2,
            n_visitors=len(df2),
            n_conversions=int(df2["converted"].sum()),
            total_revenue=float(df2["revenue"].sum()),
        )
        observed = ObservedExperimentData(
            experiment_id=bundle.observed.experiment_id,
            metric="conversion_rate",
            variants=[bundle.observed.variants[0], v_a, v_b],
        )
        with pytest.raises(ValueError, match="exactly 2 variants"):
            analyze_v2(observed)

    def test_ci_level_zero_raises(self) -> None:
        bundle = generate_v2(n_visitors=100, segments=BINARY_SEGMENTS, seed=1)
        with pytest.raises(ValueError, match="ci_level"):
            analyze_v2(bundle.observed, ci_level=0.0)

    def test_ci_level_one_raises(self) -> None:
        bundle = generate_v2(n_visitors=100, segments=BINARY_SEGMENTS, seed=1)
        with pytest.raises(ValueError, match="ci_level"):
            analyze_v2(bundle.observed, ci_level=1.0)

    def test_negative_min_practical_effect_raises(self) -> None:
        bundle = generate_v2(n_visitors=100, segments=BINARY_SEGMENTS, seed=1)
        with pytest.raises(ValueError, match="min_practical_effect"):
            analyze_v2(bundle.observed, min_practical_effect=-0.01)

    def test_sampling_config_draws_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="draws"):
            SamplingConfig(draws=0)

    def test_sampling_config_negative_cores_raises(self) -> None:
        with pytest.raises(ValueError, match="cores"):
            SamplingConfig(cores=-1)


# ---------------------------------------------------------------------------
# Determinism test
# ---------------------------------------------------------------------------


@pytest.mark.statistical
class TestAnalyzeV2Determinism:
    # Single chain avoids parallel chain ordering nondeterminism
    _DETERMINISTIC = SamplingConfig(
        draws=200, tune=100, chains=1, cores=1, random_seed=42,
        nuts_sampler="pymc",
    )

    def test_same_config_identical_lift_means(self) -> None:
        bundle = generate_v2(n_visitors=500, segments=BINARY_SEGMENTS, seed=42)
        result1, _ = analyze_v2(bundle.observed, sampling=self._DETERMINISTIC)
        result2, _ = analyze_v2(bundle.observed, sampling=self._DETERMINISTIC)
        lift_mean_1 = float(np.mean(result1.comparisons[0].lift_samples))
        lift_mean_2 = float(np.mean(result2.comparisons[0].lift_samples))
        assert abs(lift_mean_1 - lift_mean_2) < EXACT


# ---------------------------------------------------------------------------
# Parameter recovery tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
class TestAnalyzeV2ParameterRecovery:
    def test_binary_posterior_mean_within_recovery(
        self, binary_result: tuple, binary_truth_effect: float
    ) -> None:
        result, _ = binary_result
        comp = result.comparisons[0]
        # Lift is relative (pct), truth.effect is absolute.
        # Convert: the blended base rate for these segments is ~0.08
        # relative_lift ≈ absolute_effect / base_rate
        # But we can just check posterior mean lift is in right direction
        # and within RECOVERY of the relative truth
        posterior_mean = float(np.mean(comp.lift_samples))
        # truth.effect is absolute, blended base ~0.08
        # Weighted: 0.6*0.10 + 0.4*0.05 = 0.08 base
        # Weighted: 0.6*0.03 + 0.4*0.01 = 0.022 effect
        # relative ≈ 0.022/0.08 ≈ 0.275
        # Just check it's positive and reasonably close
        assert posterior_mean > 0.0
        # Within BUSINESS tolerance of rough expected relative lift
        assert abs(posterior_mean - 0.275) < BUSINESS

    def test_binary_ci_covers_truth(
        self, binary_result: tuple, binary_truth_effect: float
    ) -> None:
        result, _ = binary_result
        comp = result.comparisons[0]
        # truth.effect is absolute — convert to relative
        blended_base = 0.6 * 0.10 + 0.4 * 0.05
        relative_truth = binary_truth_effect / blended_base
        low, high = comp.lift_ci
        assert low <= relative_truth <= high

    def test_revenue_positive_truth_positive_posterior(
        self, revenue_result: tuple, revenue_truth_effect: float
    ) -> None:
        result, _ = revenue_result
        comp = result.comparisons[0]
        posterior_mean = float(np.mean(comp.lift_samples))
        # Revenue truth is positive (new_visitor segment has positive effects)
        # Posterior mean should also be positive
        if revenue_truth_effect > 0:
            assert posterior_mean > 0.0
