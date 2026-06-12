"""Contract tests for ``posterior.apply_calibration`` (6-III batch).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Calibration artifact carries the v0.2 minimal contract"
      (regime-mismatch ValueError scenarios; mismatch fires before the
       K >= 3 guard)
    "Posterior result types expose canonical analysis methods"
      (apply_calibration returns new posterior of same type)
    "K >= 3 analysis primitives share one best-arm rule"
      (apply_calibration raises NotImplementedError at K >= 3)
  openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
    "BCF result dataclasses preserve shape and derived properties"
      (is_calibrated becomes True after apply_calibration; original
       posterior untouched)
  openspec/changes/pytyche-l2-power-user-api/specs/l2-result-types/spec.md
    "Observed stashing propagates through derived results"
      (apply_calibration shares observed reference; chained derivations
       preserve observed identity)

These tests define "done". The method does NOT exist yet, so the correct
initial red state is AttributeError (no ``apply_calibration`` on the
result types, no ``calibration`` field) — NOT fixture or builder bugs.

Mechanics pinned here (the implementer builds exactly this):
- Guard order: (a) ``calibration.applies_to(posterior.observed)`` False
  -> ValueError naming the mismatched dimension(s), FIRST; (b) K >= 3
  -> NotImplementedError naming per-contrast recalibration; (c) observed
  None -> ValueError (the shared require_observed guard).
- Success path (K = 2, regime match): ``dataclasses.replace(posterior,
  is_calibrated=True, calibration=calibration)`` — a NEW instance, the
  original untouched, observed shared by identity, every sample array
  THE SAME OBJECT (no copies, no re-views).
- NEW FIELD on all three result types: ``calibration: Calibration | None
  = None`` (kw_only, repr=False).  The field-inventory snapshot in
  tests/test_bcf/test_contract.py moves V3 -> V4 — handled by the
  orchestrator, NOT here.
- v0.2 correction scope: the artifact carries interval corrections only;
  ``recommendation_summary`` probabilities/losses are computed on raw
  draws and are IDENTICAL pre/post calibration (corrected CIs land with
  ``analyze`` in the next batch).
"""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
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
from tests.test_analysis._builders import (
    K2_VARIANT_NAMES,
    device_features,
    make_binary_posterior,
    make_continuous_posterior,
    make_hurdle_posterior,
    make_k2_device_posterior,
    make_k3_region_posterior,
    make_observed,
)

ALL_RESULT_TYPES = [HurdleBCFResult, ContinuousBCFResult, BinaryBCFResult]


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _make_calibration(
    metric: str = "revenue_per_visitor",
    n_treatments: int = 2,
) -> Calibration:
    """Minimal r_of_p_only Calibration artifact (pattern from
    tests/test_analysis/test_contract_types.py)."""
    correction = LayeredCalibrationCorrection(
        mode="r_of_p_only",
        coverage_correction=CoverageCorrection(
            x_thresholds=(0.5, 0.8, 0.95),
            y_values=(0.45, 0.7, 0.9),
        ),
        scale_family=None,
    )
    return Calibration(
        correction=correction,
        metric=metric,
        n_treatments=n_treatments,
        pooling="joint",
    )


def _make_k2_posterior(cls: type):
    """A K=2 posterior of the requested result type over device features."""
    if cls is HurdleBCFResult:
        return make_k2_device_posterior()
    features = device_features()
    observed = make_observed(features, K2_VARIANT_NAMES)
    n = len(features) * len(K2_VARIANT_NAMES)
    if cls is ContinuousBCFResult:
        return make_continuous_posterior(
            observed, np.full((n, 8), 0.25, dtype=np.float64), y_std=2.0
        )
    return make_binary_posterior(
        observed, np.full((n, 8), 0.5, dtype=np.float64)
    )


# ---------------------------------------------------------------------------
# Guards (order pinned: regime mismatch -> K >= 3 -> observed None)
# ---------------------------------------------------------------------------


class TestGuards:
    def test_regime_mismatch_fires_before_k3_guard(self):
        """A K=2 artifact applied to a K=3 posterior fails the regime
        check FIRST: ValueError naming n_treatments, NOT the K >= 3
        NotImplementedError."""
        posterior = make_k3_region_posterior()
        calibration = _make_calibration(n_treatments=2)
        with pytest.raises(ValueError, match="n_treatments"):
            posterior.apply_calibration(calibration)

    def test_metric_mismatch_raises_value_error_naming_metric(self):
        """K=2 posterior on revenue_per_visitor + artifact fitted on
        conversion_rate -> ValueError naming the mismatched metric."""
        posterior = make_k2_device_posterior()
        calibration = _make_calibration(metric="conversion_rate")
        with pytest.raises(ValueError, match="metric"):
            posterior.apply_calibration(calibration)

    def test_k3_with_matching_regime_raises_not_implemented(self):
        """K=3 posterior + REGIME-MATCHING artifact (n_treatments=3, same
        metric): the regime check passes, so the K >= 3 guard fires —
        NotImplementedError naming per-contrast recalibration."""
        posterior = make_k3_region_posterior()
        calibration = _make_calibration(n_treatments=3)
        with pytest.raises(NotImplementedError, match="per-contrast"):
            posterior.apply_calibration(calibration)

    def test_observed_none_raises_value_error(self):
        """Posteriors built by private raw-array helpers carry no observed
        data and cannot be calibrated (no regime to check against)."""
        posterior = make_hurdle_posterior(
            None, np.full((4, 8), 0.5, dtype=np.float64)
        )
        with pytest.raises(ValueError, match="observed"):
            posterior.apply_calibration(_make_calibration())

    def test_pooling_mismatch_raises_on_hurdle_posteriors(self):
        """A correction fitted on independent-pooling sweeps must not
        silently apply to a joint posterior (no silent cross-regime reuse).
        Hurdle posteriors carry ``pooling``, so the artifact's pooling is
        checked against it; binary/continuous have no pooling concept and
        skip this check."""
        posterior = make_k2_device_posterior()  # pooling="joint"
        correction = _make_calibration().correction
        independent_artifact = Calibration(
            correction=correction,
            metric="revenue_per_visitor",
            n_treatments=2,
            pooling="independent",
        )
        with pytest.raises(ValueError, match="pooling"):
            posterior.apply_calibration(independent_artifact)

    def test_pooling_mismatch_fires_before_k3_guard(self):
        """Pooling is part of the REGIME match, so on a K=3 hurdle
        posterior with a pooling-mismatched (but K-matching) artifact the
        pooling ValueError fires before the K >= 3 NotImplementedError —
        same regime-before-K-guard rule as metric/n_treatments."""
        posterior = make_k3_region_posterior()  # pooling="joint"
        artifact = Calibration(
            correction=_make_calibration().correction,
            metric="revenue_per_visitor",
            n_treatments=3,
            pooling="independent",
        )
        with pytest.raises(ValueError, match="pooling"):
            posterior.apply_calibration(artifact)

    def test_none_raises_type_error(self):
        """The no-calibration choice is spelled None at the consumers
        that accept one (sequential-experiment-api delta); here an
        artifact is required — an uncalibrated posterior is one you never
        applied a calibration to. Statically invalid on purpose: the test
        pins the runtime rejection for dynamic callers."""
        posterior = make_k2_device_posterior()
        with pytest.raises(TypeError):
            posterior.apply_calibration(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Success path (K = 2, regime match)
# ---------------------------------------------------------------------------


class TestSuccessPath:
    @pytest.mark.parametrize("cls", ALL_RESULT_TYPES)
    def test_returns_new_instance_of_same_type(self, cls):
        """apply_calibration returns a NEW instance of the same result
        type; the original is untouched (is_calibrated stays False)."""
        posterior = _make_k2_posterior(cls)
        calibrated = posterior.apply_calibration(_make_calibration())

        assert type(calibrated) is cls
        assert calibrated is not posterior
        assert posterior.is_calibrated is False

    def test_calibrated_flag_is_true_on_returned_instance(self):
        posterior = make_k2_device_posterior()
        calibrated = posterior.apply_calibration(_make_calibration())
        assert calibrated.is_calibrated is True

    def test_observed_is_shared_by_identity(self):
        """No re-cloning: the cost of stashing is paid once at fit time."""
        posterior = make_k2_device_posterior()
        calibrated = posterior.apply_calibration(_make_calibration())
        assert calibrated.observed is posterior.observed

    def test_sample_arrays_are_the_same_objects(self):
        """The v0.2 artifact carries interval corrections only — apply
        never touches the draws.  Every ndarray field on the calibrated
        posterior is THE SAME OBJECT as the original's (bit-identity via
        ``is``, not mere equality)."""
        posterior = make_k2_device_posterior()
        calibrated = posterior.apply_calibration(_make_calibration())

        assert calibrated.rpv_cate_samples is posterior.rpv_cate_samples
        for f in dataclasses.fields(HurdleBCFResult):
            original = getattr(posterior, f.name)
            if isinstance(original, np.ndarray):
                assert getattr(calibrated, f.name) is original, f.name

    def test_calibration_attached_and_default_none(self):
        """The returned posterior carries the artifact by identity;
        fresh-built posteriors carry calibration None."""
        posterior = make_k2_device_posterior()
        calibration = _make_calibration()
        calibrated = posterior.apply_calibration(calibration)

        assert calibrated.calibration is calibration
        assert posterior.calibration is None


# ---------------------------------------------------------------------------
# Field + method pins
# ---------------------------------------------------------------------------


class TestFieldAndMethodPins:
    @pytest.mark.parametrize("cls", ALL_RESULT_TYPES)
    def test_calibration_field_pinned(self, cls):
        """calibration: Calibration | None = None — kw_only, repr=False,
        default None — on every result type.  (The full field-inventory
        snapshot moves V3 -> V4 in tests/test_bcf/test_contract.py,
        handled by the orchestrator.)"""
        fields = {f.name: f for f in dataclasses.fields(cls)}
        assert "calibration" in fields, (
            f"{cls.__name__} is missing the calibration field"
        )
        field = fields["calibration"]
        assert field.kw_only is True
        assert field.default is None
        assert field.repr is False

    @pytest.mark.parametrize("cls", ALL_RESULT_TYPES)
    def test_method_present_on_all_three_result_types(self, cls):
        assert callable(inspect.getattr_static(cls, "apply_calibration"))


# ---------------------------------------------------------------------------
# Derivations + v0.2 correction scope
# ---------------------------------------------------------------------------


class TestDerivationsAndScope:
    def test_chained_policy_tree_preserves_observed_identity(self):
        """calibrated.fit_policy_tree(...) -> tree.observed is the ORIGINAL
        posterior's observed (l2-result-types chained-derivation scenario).
        n_bootstrap=0 skips stability (UserWarning per the policy-tree
        contract) to keep the chain cheap."""
        posterior = make_k2_device_posterior()
        calibrated = posterior.apply_calibration(_make_calibration())

        with pytest.warns(UserWarning):
            tree = calibrated.fit_policy_tree(n_bootstrap=0)

        assert tree.observed is posterior.observed

    def test_v02_recommendation_summary_unchanged_by_calibration(self):
        """v0.2 correction scope: the artifact corrects INTERVALS only
        (corrected CIs land with analyze in the next batch), so a
        calibrated posterior's recommendation_summary probabilities and
        expected losses equal the uncalibrated posterior's EXACTLY — both
        are computed on the raw draws."""
        posterior = make_k2_device_posterior()
        calibrated = posterior.apply_calibration(_make_calibration())

        before = posterior.recommendation_summary("treatment")
        after = calibrated.recommendation_summary("treatment")

        assert after.decision == before.decision
        for name in (
            "probability_positive",
            "probability_better",
            "probability_harmful",
            "expected_loss_baseline",
            "expected_loss_comparison",
            "expected_value_of_one_more_round",
        ):
            assert getattr(after, name) == getattr(before, name), name
