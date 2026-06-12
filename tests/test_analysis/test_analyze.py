"""Contract tests for ``posterior.analyze`` (6-IV batch, main-thread).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Posterior result types expose canonical analysis methods"
      (analyze scenarios; kwargs = embedded policy-tree hyperparameters —
       hypothesized_segments was DROPPED from L2, owner decision 2026-06-11)
    "K >= 3 analysis primitives share one best-arm rule"
      (analyze: per-treatment Comparison list; global recommendation for
       the best challenger)
  openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
    "AnalysisResult field inventory pinned" (incl. lift_ci 80% convention
     and Comparison.decomposition hurdle/None split)
  Design: "apply_calibration semantics" (calibrated CIs consult the
    attached artifact via the (1, S) adapter; v0.2 scope = intervals only)
    + "retain_channel_samples default flips to True" (decomposition is
    populated on default fits; explicit opt-out -> None + UserWarning).

These tests define "done". ``analyze`` does NOT exist yet, so the correct
initial red state is AttributeError on the result types.

Mechanics pinned here (the implementation builds exactly this):
- comparisons: one lean Comparison per treatment, in treatment_names
  order. lift draws = per-draw mean contrast over ALL visitors (S,).
  lift_estimate = mean, probability_positive = mean(draws > 0),
  lift_ci = (10th, 90th) percentiles raw; when posterior.calibration is
  attached, lift_ci = the R(p)-remapped quantile pair at desired
  coverage 0.80 instead.
- decomposition (hurdle only): conversion_lift from the per-draw global
  mean conversion contrast, severity_lift from the severity contrast;
  K=2 paired fields (p0/p1/sev0/sev1_samples) or K>=3 per-arm fields
  (p_samples/sev_samples); channel draws absent (explicit
  retain_channel_samples=False opt-out) -> decomposition None + a
  UserWarning naming the flag. Binary/continuous -> None, no warning.
- segments: the embedded fit_policy_tree (kwargs forwarded) — identical
  to calling fit_policy_tree directly with the same kwargs.
- recommendation: posterior.recommendation_summary(best challenger),
  field-for-field; best challenger = argmax of global posterior-mean
  contrast.
- cate_per_visitor: posterior-mean contrasts; (n,) at K=2, (n, K-1) at
  K>=3.
"""

from __future__ import annotations

import dataclasses
import inspect
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from pytyche.bcf.config import (
    BinaryBCFResult,
    ContinuousBCFResult,
    HurdleBCFResult,
)
from pytyche.calibrate import Calibration
from pytyche.calibrate.layered import (
    CoverageCorrection,
    LayeredCalibrationCorrection,
)
from pytyche.contracts import (
    AnalysisResult,
    Comparison,
    Decomposition,
    RecommendationSummary,
)
from tests.test_analysis._builders import (
    K2_VARIANT_NAMES,
    make_binary_posterior,
    make_continuous_posterior,
    make_hurdle_posterior,
    make_k2_device_posterior,
    make_k3_region_posterior,
    make_observed,
    make_uniform_k3_posterior,
)

ALL_RESULT_TYPES = [HurdleBCFResult, ContinuousBCFResult, BinaryBCFResult]


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

#: 8 feature rows x 2 variants = 16 visitors, all sharing identical draws.
_UNIFORM_FEATURES = pd.DataFrame({"device": ["mobile", "desktop"] * 4})


def _uniform_k2_hurdle(lift_draws, **channel_kwargs) -> HurdleBCFResult:
    """K=2 hurdle posterior where EVERY visitor carries *lift_draws*.

    ``channel_kwargs`` (p0_samples, p1_samples, ...) are per-draw (S,)
    vectors broadcast to every visitor, attached via dataclasses.replace.
    """
    draws = np.asarray(lift_draws, dtype=np.float64)
    observed = make_observed(_UNIFORM_FEATURES, K2_VARIANT_NAMES)
    n = len(_UNIFORM_FEATURES) * len(K2_VARIANT_NAMES)
    cate = np.broadcast_to(draws, (n, draws.shape[0])).copy()
    posterior = make_hurdle_posterior(observed, cate)
    if channel_kwargs:
        replaced = {
            name: np.broadcast_to(
                np.asarray(vec, dtype=np.float64), (n, draws.shape[0])
            ).copy()
            for name, vec in channel_kwargs.items()
        }
        posterior = dataclasses.replace(posterior, **replaced)
    return posterior


#: Hand-picked channel draws: conversion contrast +0.02 constant,
#: severity contrast alternating 8/12 (mean 10).
_P0 = np.full(6, 0.10)
_P1 = np.full(6, 0.12)
_SEV0 = np.full(6, 50.0)
_SEV1 = np.array([58.0, 62.0, 58.0, 62.0, 58.0, 62.0])
_LIFT = _P1 * _SEV1 - _P0 * _SEV0  # the composed rpv contrast draws


def _k2_hurdle_with_channels() -> HurdleBCFResult:
    return _uniform_k2_hurdle(
        _LIFT,
        p0_samples=_P0,
        p1_samples=_P1,
        sev0_samples=_SEV0,
        sev1_samples=_SEV1,
    )


def _make_calibration_k2() -> Calibration:
    """r_of_p_only artifact whose curve makes the 0.80-coverage remap
    hand-computable: actual 0.80 inverts (linearly) to nominal 0.875,
    so the calibrated 80% interval reads quantiles (0.0625, 0.9375)."""
    return Calibration(
        correction=LayeredCalibrationCorrection(
            mode="r_of_p_only",
            coverage_correction=CoverageCorrection(
                x_thresholds=(0.5, 0.8, 0.95),
                y_values=(0.45, 0.7, 0.9),
            ),
            scale_family=None,
        ),
        metric="revenue_per_visitor",
        n_treatments=2,
        pooling="joint",
    )


# ---------------------------------------------------------------------------
# Shape and assembly
# ---------------------------------------------------------------------------


class TestAssembly:
    def test_returns_analysis_result_with_documented_fields(self):
        posterior = make_k2_device_posterior()
        with warnings.catch_warnings():
            # Channel draws absent on this builder posterior — the
            # decomposition warning is expected; silence it here (its
            # contract is pinned separately below).
            warnings.simplefilter("ignore", UserWarning)
            analysis = posterior.analyze(n_bootstrap=5)

        assert isinstance(analysis, AnalysisResult)
        assert analysis.experiment_id == posterior.observed.experiment_id
        assert analysis.metric == posterior.observed.metric
        assert isinstance(analysis.analyzed_at, datetime)
        assert analysis.posterior is posterior
        assert analysis.is_calibrated is False
        assert len(analysis.comparisons) == 1
        assert isinstance(analysis.comparisons[0], Comparison)
        assert isinstance(analysis.recommendation, RecommendationSummary)
        assert analysis.segments  # device split discovered
        assert analysis.cate_per_visitor.shape == (
            posterior.rpv_cate_samples.shape[0],
        )

    def test_k3_shapes_and_comparison_order(self):
        posterior = make_k3_region_posterior()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            analysis = posterior.analyze(max_depth=2, n_bootstrap=5)

        n = posterior.rpv_cate_samples.shape[0]
        assert analysis.cate_per_visitor.shape == (n, 2)
        assert [c.treatment for c in analysis.comparisons] == list(
            posterior.observed.treatment_names
        )

    @pytest.mark.parametrize("cls", ALL_RESULT_TYPES)
    def test_method_present_on_all_result_types(self, cls):
        assert callable(inspect.getattr_static(cls, "analyze"))

    def test_observed_none_raises(self):
        posterior = make_hurdle_posterior(
            None, np.full((4, 8), 0.5, dtype=np.float64)
        )
        with pytest.raises(ValueError, match="observed"):
            posterior.analyze()


# ---------------------------------------------------------------------------
# Comparisons (exact values on uniform draws)
# ---------------------------------------------------------------------------


class TestComparisons:
    def test_lift_values_exact_per_contrast(self):
        """Uniform K=3 winners [1]*7 + [0]*3: contrast 0 draws are 0.5
        (7x) / -0.2 (3x); contrast 1 draws 0.1 (7x) / -0.1 (3x)."""
        posterior = make_uniform_k3_posterior(winners=[1] * 7 + [0] * 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            analysis = posterior.analyze(n_bootstrap=0)

        c0, c1 = analysis.comparisons
        draws0 = np.array([0.5] * 7 + [-0.2] * 3)
        draws1 = np.array([0.1] * 7 + [-0.1] * 3)
        assert c0.lift_estimate == pytest.approx(draws0.mean(), abs=1e-12)
        assert c0.probability_positive == pytest.approx(0.7, abs=1e-12)
        assert c0.lift_ci[0] == pytest.approx(
            np.percentile(draws0, 10), abs=1e-9
        )
        assert c0.lift_ci[1] == pytest.approx(
            np.percentile(draws0, 90), abs=1e-9
        )
        assert c1.lift_estimate == pytest.approx(draws1.mean(), abs=1e-12)
        assert c1.probability_positive == pytest.approx(0.7, abs=1e-12)

    def test_cate_per_visitor_is_posterior_mean(self):
        posterior = make_k2_device_posterior()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            analysis = posterior.analyze(n_bootstrap=0)
        expected = posterior.rpv_cate_samples.mean(axis=1)
        np.testing.assert_allclose(
            analysis.cate_per_visitor, expected, atol=1e-12
        )


# ---------------------------------------------------------------------------
# Recommendation (best challenger, field-for-field)
# ---------------------------------------------------------------------------


class TestRecommendation:
    def test_equals_recommendation_summary_for_best_challenger(self):
        """Spec scenario: the AnalysisResult global snapshot IS
        recommendation_summary(best challenger) — the treatment with the
        largest global posterior-mean contrast (arm 1 here)."""
        posterior = make_uniform_k3_posterior(winners=[1] * 7 + [0] * 3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            analysis = posterior.analyze(n_bootstrap=0)

        direct = posterior.recommendation_summary("treatment")
        assert analysis.recommendation.decision == direct.decision
        for name in (
            "expected_loss_baseline",
            "expected_loss_comparison",
            "probability_positive",
            "probability_better",
            "probability_harmful",
            "expected_value_of_one_more_round",
        ):
            assert getattr(analysis.recommendation, name) == getattr(
                direct, name
            ), name
        assert analysis.recommendation.thresholds == direct.thresholds


# ---------------------------------------------------------------------------
# Segments (embedded fit_policy_tree, kwargs forwarded)
# ---------------------------------------------------------------------------


class TestSegments:
    def test_segments_match_direct_fit_policy_tree(self):
        posterior = make_k2_device_posterior()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            analysis = posterior.analyze(
                max_depth=1, n_bootstrap=10, bootstrap_seed=3
            )
        tree = posterior.fit_policy_tree(
            max_depth=1, n_bootstrap=10, bootstrap_seed=3
        )

        assert [s.id for s in analysis.segments] == [
            s.id for s in tree.segments
        ]
        for a, b in zip(analysis.segments, tree.segments, strict=True):
            assert a.rule == b.rule
            assert a.gate_estimate == b.gate_estimate
            assert a.stability_score == b.stability_score
            assert a.arm_best_probabilities == b.arm_best_probabilities


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


class TestDecomposition:
    def test_k2_channel_lifts_exact(self):
        """Conversion lift = mean(p1 - p0) = 0.02; severity lift =
        mean(sev1 - sev0) = 10.0; CIs are the channels' 10/90
        percentiles."""
        posterior = _k2_hurdle_with_channels()
        analysis = posterior.analyze(n_bootstrap=0)

        deco = analysis.comparisons[0].decomposition
        assert isinstance(deco, Decomposition)
        conv_draws = _P1 - _P0
        sev_draws = _SEV1 - _SEV0
        assert deco.conversion_lift.point_estimate == pytest.approx(
            conv_draws.mean(), abs=1e-12
        )
        assert deco.severity_lift.point_estimate == pytest.approx(
            sev_draws.mean(), abs=1e-12
        )
        assert deco.severity_lift.ci[0] == pytest.approx(
            np.percentile(sev_draws, 10), abs=1e-9
        )
        assert deco.severity_lift.ci[1] == pytest.approx(
            np.percentile(sev_draws, 90), abs=1e-9
        )

    def test_k3_per_arm_channels(self):
        """K>=3 uses p_samples/sev_samples (n, S, K): contrast k vs 0."""
        posterior = make_k3_region_posterior()
        n, s_total = posterior.rpv_cate_samples.shape[:2]
        p = np.zeros((n, s_total, 3))
        p[:, :, 0], p[:, :, 1], p[:, :, 2] = 0.10, 0.13, 0.11
        sev = np.zeros((n, s_total, 3))
        sev[:, :, 0], sev[:, :, 1], sev[:, :, 2] = 50.0, 54.0, 58.0
        posterior = dataclasses.replace(
            posterior, p_samples=p, sev_samples=sev
        )

        analysis = posterior.analyze(max_depth=2, n_bootstrap=0)

        c0, c1 = analysis.comparisons
        assert c0.decomposition.conversion_lift.point_estimate == (
            pytest.approx(0.03, abs=1e-9)
        )
        assert c1.decomposition.conversion_lift.point_estimate == (
            pytest.approx(0.01, abs=1e-9)
        )
        assert c1.decomposition.severity_lift.point_estimate == (
            pytest.approx(8.0, abs=1e-9)
        )

    def test_missing_channel_draws_warns_and_yields_none(self):
        """Explicit retain_channel_samples=False opt-out posteriors:
        decomposition None + a UserWarning naming the flag."""
        posterior = make_k2_device_posterior()  # channel fields None
        with pytest.warns(UserWarning, match="retain_channel_samples"):
            analysis = posterior.analyze(n_bootstrap=0)
        assert analysis.comparisons[0].decomposition is None

    @pytest.mark.parametrize("kind", ["continuous", "binary"])
    def test_non_hurdle_posteriors_get_none_without_warning(self, kind):
        features = pd.DataFrame({"device": ["mobile", "desktop"] * 5})
        observed = make_observed(features, K2_VARIANT_NAMES)
        n = len(features) * len(K2_VARIANT_NAMES)
        if kind == "continuous":
            posterior = make_continuous_posterior(
                observed, np.full((n, 8), 0.25), y_std=2.0
            )
        else:
            posterior = make_binary_posterior(
                observed, np.full((n, 8), 0.5)
            )

        # simplefilter("error") turns ANY warning into a failure — use a
        # nonzero n_bootstrap so the legitimate stability warning doesn't
        # trip the net; the pin is "no DECOMPOSITION warning".
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            analysis = posterior.analyze(n_bootstrap=5)
        assert analysis.comparisons[0].decomposition is None


# ---------------------------------------------------------------------------
# Calibrated intervals
# ---------------------------------------------------------------------------


class TestCalibratedIntervals:
    def test_lift_ci_uses_remapped_quantiles_when_calibrated(self):
        """R(p) regime: actual 0.80 inverts to nominal 0.875 on the
        artifact's curve, so the calibrated lift_ci reads quantiles
        (0.0625, 0.9375) of the global lift draws instead of (0.10,
        0.90)."""
        rng = np.random.default_rng(7)
        draws = rng.normal(0.3, 0.2, size=64)
        posterior = _uniform_k2_hurdle(draws)
        calibrated = posterior.apply_calibration(_make_calibration_k2())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            raw = posterior.analyze(n_bootstrap=0)
            cal = calibrated.analyze(n_bootstrap=0)

        expected_raw = (
            np.quantile(draws, 0.10),
            np.quantile(draws, 0.90),
        )
        expected_cal = (
            np.quantile(draws, 0.0625),
            np.quantile(draws, 0.9375),
        )
        assert raw.comparisons[0].lift_ci == pytest.approx(
            expected_raw, abs=1e-9
        )
        # The calibrated path runs through apply_layered_calibration's
        # jnp.quantile (float32 — jax x64 is not enabled in pytyche).
        assert cal.comparisons[0].lift_ci == pytest.approx(
            expected_cal, abs=1e-6
        )
        assert cal.is_calibrated is True

    def test_gate_ci_remapped_in_fit_policy_tree_when_calibrated(self):
        """The same artifact routes fit_policy_tree's gate_ci through the
        remap: per-draw segment-mean quantiles at (0.0625, 0.9375)."""
        posterior = make_k2_device_posterior()
        calibrated = posterior.apply_calibration(_make_calibration_k2())

        raw_tree = posterior.fit_policy_tree(max_depth=1, n_bootstrap=5)
        cal_tree = calibrated.fit_policy_tree(max_depth=1, n_bootstrap=5)

        for raw_seg, cal_seg in zip(
            raw_tree.segments, cal_tree.segments, strict=True
        ):
            # Same membership and point estimate; different interval.
            assert cal_seg.rule == raw_seg.rule
            assert cal_seg.gate_estimate == raw_seg.gate_estimate
            assert cal_seg.gate_ci != raw_seg.gate_ci
            # Calibrated interval is WIDER (the artifact's curve maps
            # nominal above actual: you must request 87.5% nominal to
            # achieve 80% actual).
            assert cal_seg.gate_ci[0] <= raw_seg.gate_ci[0]
            assert cal_seg.gate_ci[1] >= raw_seg.gate_ci[1]
