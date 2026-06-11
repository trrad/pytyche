"""Contract tests for ``evaluate_against_truth`` + capability methods (6-IV).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Posterior result types expose canonical analysis methods"
      (evaluate_against_truth populates sim-mode metrics)
    "K >= 3 analysis primitives share one best-arm rule"
      (evaluate_against_truth pools per-contrast errors at K = 3)
    "Capability detection methods on posterior result types"

These tests define "done". Neither ``evaluate_against_truth`` nor the
capability methods exist yet — the correct initial red state is
AttributeError on the result types (and ImportError for TruthComparison).

Mechanics pinned here (the implementation builds exactly this):
- ``TruthComparison`` is a frozen dataclass in ``pytyche.analysis`` with
  fields cate_rmse / policy_accuracy / rpv_policy / rpv_uniform /
  rpv_oracle / oracle_gap_rpv (all float).
- cate_rmse: RMSE of the posterior-mean contrasts against the truth
  contrasts, pooled over all n x (K-1) entries.
- policy_accuracy: fraction of visitors whose TREE-predicted arm equals
  the truth best arm (shared best-arm rule on the truth contrasts).
- rpv_policy / rpv_uniform / rpv_oracle: realized RPV under the truth
  potential-outcome surfaces (p_a * m_a per arm) for the tree policy /
  uniform random assignment / per-visitor best arm; oracle_gap_rpv =
  rpv_oracle - rpv_policy.
- truth=None -> RuntimeError (real-data mode has no truth); truth missing
  the needed surfaces -> ValueError naming what's missing.
- has_decomposition(): True for HurdleBCFResult, False otherwise.
- has_credible_segments(threshold=0.80): True iff some discovered segment
  (fit_policy_tree at defaults) has stability_score >= threshold.
"""

from __future__ import annotations

import dataclasses
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from pytyche.bcf.config import (
    BinaryBCFResult,
    ContinuousBCFResult,
    HurdleBCFResult,
)
from pytyche.contracts import (
    AlignedVisitorArray,
    CalibrationTruth,
    MetricFamily,
)
from tests.test_analysis._builders import (
    K2_VARIANT_NAMES,
    K3_GROUP_CONTRASTS,
    REGION_PATTERN,
    make_binary_posterior,
    make_continuous_posterior,
    make_k2_device_posterior,
    make_k3_region_posterior,
    make_observed,
    tile_rows,
)

ALL_RESULT_TYPES = [HurdleBCFResult, ContinuousBCFResult, BinaryBCFResult]


# ---------------------------------------------------------------------------
# Truth builders
# ---------------------------------------------------------------------------


def _aligned(values: np.ndarray) -> AlignedVisitorArray:
    return AlignedVisitorArray(
        values=np.asarray(values, dtype=np.float64),
        n_visitors=len(values),
    )


def _k2_truth(p0, p1, m0, m1) -> CalibrationTruth:
    """K=2 hurdle truth from per-visitor surfaces; the contrast is the
    composed identity ``p1*m1 - p0*m0`` so the fixture is internally
    consistent (oracle-from-surfaces agrees with rule-on-contrasts)."""
    p0, p1, m0, m1 = (np.asarray(a, dtype=float) for a in (p0, p1, m0, m1))
    cate = p1 * m1 - p0 * m0
    return CalibrationTruth(
        effect=float(np.mean(cate)),
        metric_id="revenue_per_visitor",
        metric_family=MetricFamily.HURDLE_REAL,
        effect_components={},
        cate_per_visitor=_aligned(cate),
        p0_per_visitor=_aligned(p0),
        p1_per_visitor=_aligned(p1),
        m0_per_visitor=_aligned(m0),
        m1_per_visitor=_aligned(m1),
    )


def _k3_truth(contrasts: np.ndarray, p: list, m: list) -> CalibrationTruth:
    """K=3 truth: contrasts (n, 2); p/m are length-3 lists of (n,)."""
    return CalibrationTruth(
        effect=float(contrasts[:, 0].mean()),
        metric_id="revenue_per_visitor",
        metric_family=MetricFamily.HURDLE_REAL,
        effect_components={},
        cate_per_visitor=None,
        contrast_cate_per_visitor=[
            _aligned(contrasts[:, 0]),
            _aligned(contrasts[:, 1]),
        ],
        p_per_visitor=[_aligned(np.asarray(a, dtype=float)) for a in p],
        m_per_visitor=[_aligned(np.asarray(a, dtype=float)) for a in m],
    )


# ---------------------------------------------------------------------------
# TruthComparison type
# ---------------------------------------------------------------------------


class TestTruthComparisonType:
    def test_frozen_with_six_float_fields(self):
        from pytyche.analysis import TruthComparison

        comparison = TruthComparison(
            cate_rmse=0.1,
            policy_accuracy=0.9,
            rpv_policy=5.0,
            rpv_uniform=4.0,
            rpv_oracle=5.5,
            oracle_gap_rpv=0.5,
        )
        assert comparison.cate_rmse == 0.1
        with pytest.raises(dataclasses.FrozenInstanceError):
            comparison.cate_rmse = 0.2  # type: ignore[misc]
        names = {f.name for f in dataclasses.fields(TruthComparison)}
        assert names == {
            "cate_rmse",
            "policy_accuracy",
            "rpv_policy",
            "rpv_uniform",
            "rpv_oracle",
            "oracle_gap_rpv",
        }


# ---------------------------------------------------------------------------
# K=2 hurdle evaluation (hand-computed)
# ---------------------------------------------------------------------------


class TestEvaluateK2:
    def test_metrics_exact_on_crafted_truth(self):
        """Device posterior (mobile CATE +0.5, others -0.5). Truth
        surfaces are built per-visitor so the composed contrast agrees
        in SIGN with the posterior: mobile r1=5.4 > r0=5.0 (cate +0.4),
        others r1=4.4 < r0=5.0 (cate -0.6). The depth-1 tree policy then
        matches the oracle everywhere: accuracy 1.0, gap 0."""
        posterior = make_k2_device_posterior()
        tree = posterior.fit_policy_tree(max_depth=1, n_bootstrap=5)
        mean_cate = posterior.rpv_cate_samples.mean(axis=1)  # (n,)
        mobile = mean_cate > 0

        p0 = np.full(mobile.size, 0.10)
        m0 = np.full(mobile.size, 50.0)            # r0 = 5.0 everywhere
        p1 = np.where(mobile, 0.12, 0.08)
        m1 = np.where(mobile, 45.0, 55.0)          # r1 = 5.4 / 4.4
        truth = _k2_truth(p0, p1, m0, m1)
        truth_cate = np.asarray(truth.cate_per_visitor.values)

        result = posterior.evaluate_against_truth(tree=tree, truth=truth)

        expected_rmse = float(
            np.sqrt(np.mean((mean_cate - truth_cate) ** 2))
        )
        assert result.cate_rmse == pytest.approx(expected_rmse, abs=1e-9)

        # Tree assigns arm 1 to mobile, arm 0 elsewhere — the truth best
        # arm everywhere: accuracy 1.0 and zero oracle gap.
        assert result.policy_accuracy == pytest.approx(1.0, abs=1e-12)

        r0, r1 = p0 * m0, p1 * m1
        expected_policy = float(np.where(mobile, r1, r0).mean())
        assert result.rpv_policy == pytest.approx(expected_policy, abs=1e-9)
        assert result.rpv_uniform == pytest.approx(
            float(((r0 + r1) / 2).mean()), abs=1e-9
        )
        assert result.rpv_oracle == pytest.approx(
            float(np.maximum(r0, r1).mean()), abs=1e-9
        )
        assert result.oracle_gap_rpv == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# K=3 evaluation (pooled contrasts — spec scenario)
# ---------------------------------------------------------------------------


class TestEvaluateK3:
    def test_pools_errors_over_n_times_k_minus_1(self):
        posterior = make_k3_region_posterior()
        tree = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        n = posterior.rpv_cate_samples.shape[0]

        # Truth: the spec group contrasts shifted by +0.05 on contrast 0.
        base = np.array(
            [K3_GROUP_CONTRASTS[g] for g in REGION_PATTERN], dtype=float
        )
        truth_contrasts = tile_rows(base, 3).copy()
        truth_contrasts[:, 0] += 0.05

        p = [np.full(n, 0.10), np.full(n, 0.12), np.full(n, 0.11)]
        m = [np.full(n, 50.0), np.full(n, 52.0), np.full(n, 60.0)]
        truth = _k3_truth(truth_contrasts, p, m)

        result = posterior.evaluate_against_truth(tree=tree, truth=truth)

        mean_contrasts = posterior.rpv_cate_samples.mean(axis=1)  # (n, 2)
        expected_rmse = float(
            np.sqrt(np.mean((mean_contrasts - truth_contrasts) ** 2))
        )
        assert result.cate_rmse == pytest.approx(expected_rmse, abs=1e-9)
        assert 0.0 <= result.policy_accuracy <= 1.0
        assert result.oracle_gap_rpv >= -1e-12
        assert result.rpv_oracle >= result.rpv_uniform - 1e-12


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


class TestEvaluateGuards:
    def test_truth_none_raises_runtime_error(self):
        """Real-data mode: no truth exists — RuntimeError per the spec."""
        posterior = make_k2_device_posterior()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            tree = posterior.fit_policy_tree(max_depth=1, n_bootstrap=0)
        with pytest.raises(RuntimeError, match="truth"):
            posterior.evaluate_against_truth(tree=tree, truth=None)

    def test_missing_surfaces_raise_value_error(self):
        """A K=2 truth without the potential-outcome surfaces cannot
        realize RPV metrics — ValueError naming the missing fields."""
        posterior = make_k2_device_posterior()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            tree = posterior.fit_policy_tree(max_depth=1, n_bootstrap=0)
        n = posterior.rpv_cate_samples.shape[0]
        truth = CalibrationTruth(
            effect=0.1,
            metric_id="revenue_per_visitor",
            metric_family=MetricFamily.HURDLE_REAL,
            effect_components={},
            cate_per_visitor=_aligned(np.full(n, 0.1)),
            # p0/p1/m0/m1 left None.
        )
        with pytest.raises(ValueError, match="p0_per_visitor"):
            posterior.evaluate_against_truth(tree=tree, truth=truth)

    @pytest.mark.parametrize("cls", ALL_RESULT_TYPES)
    def test_method_present_on_all_result_types(self, cls):
        assert callable(
            inspect.getattr_static(cls, "evaluate_against_truth")
        )


# ---------------------------------------------------------------------------
# Capability methods
# ---------------------------------------------------------------------------


class TestCapabilities:
    def test_has_decomposition_by_type(self):
        features = pd.DataFrame({"device": ["mobile", "desktop"] * 5})
        observed = make_observed(features, K2_VARIANT_NAMES)
        n = len(features) * len(K2_VARIANT_NAMES)

        assert make_k2_device_posterior().has_decomposition() is True
        assert (
            make_continuous_posterior(
                observed, np.full((n, 8), 0.25), y_std=1.0
            ).has_decomposition()
            is False
        )
        assert (
            make_binary_posterior(
                observed, np.full((n, 8), 0.5)
            ).has_decomposition()
            is False
        )

    def test_has_credible_segments_consistent_with_fit_policy_tree(self):
        """The spec definition: True iff some discovered segment's
        stability_score >= threshold.  Pinned against the deterministic
        fit_policy_tree(defaults) scores (bootstrap_seed defaults to 0,
        so the scores are exact, repeatable numbers)."""
        posterior = make_k2_device_posterior()
        tree = posterior.fit_policy_tree()  # defaults — same as the method
        top = max(tree.stability_scores.values())

        assert posterior.has_credible_segments(threshold=top - 1e-9) is True
        assert posterior.has_credible_segments(threshold=top + 1e-9) is False

    def test_default_threshold_is_080(self):
        params = inspect.signature(
            HurdleBCFResult.has_credible_segments
        ).parameters
        assert params["threshold"].default == 0.80

    def test_capability_methods_do_not_mutate_posterior(self):
        posterior = make_k2_device_posterior()
        fields_before = {
            f.name: getattr(posterior, f.name)
            for f in dataclasses.fields(HurdleBCFResult)
        }
        posterior.has_decomposition()
        posterior.has_credible_segments()
        for name, before in fields_before.items():
            assert getattr(posterior, name) is before, name

    @pytest.mark.parametrize("cls", ALL_RESULT_TYPES)
    @pytest.mark.parametrize(
        "method", ["has_credible_segments", "has_decomposition"]
    )
    def test_capability_methods_present(self, cls, method):
        assert callable(inspect.getattr_static(cls, method))
