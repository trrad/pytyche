"""Contract tests for the section-7 function forms + polymorphic ``pt.analyze``.

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Function-form wrappers for analysis primitives"
    "pt.analyze is polymorphic over data type"

The five primitive function forms ARE the ``pytyche.analysis`` impl
functions re-exported — the posterior methods are lazy delegates to the
same objects — so the delegation scenarios are pinned by IDENTITY (same
function object) plus ONE behavioral smoke, not five output-equality
suites.  The genuinely new code under test:

- the polymorphic ``analyze`` in ``pytyche.analysis._functions``
  (``ObservedExperimentData`` -> ``pt.fit`` with defaults, then
  ``.analyze(**kwargs)``; posterior -> method; anything else ->
  ``TypeError`` naming the four accepted types);
- the wrong-type ``TypeError`` in the shared ``require_observed`` guard
  (names the three posterior result types), which every primitive
  inherits;
- the top-level wiring, including the REPOINT of
  ``pytyche.recommendation_summary`` from the legacy
  ``compare.variants`` producer (which stays importable at its module
  path) to the posterior-first analysis impl.

Correct initial red state: ``AttributeError`` on the missing top-level
names, ``AttributeError`` (not yet ``TypeError``) from ``require_observed``
on non-posterior input, and the repoint assertion failing against the
legacy producer.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

import pytyche
from pytyche.analysis._contrasts import require_observed
from pytyche.contracts import AnalysisResult
from tests.test_analysis._builders import (
    DEVICE_PATTERN,
    K2_DRAW_OFFSETS,
    K2_VARIANT_NAMES,
    device_features,
    make_continuous_posterior,
    make_k2_device_posterior,
    make_observed,
    tile_rows,
)

POSTERIOR_TYPE_NAMES = (
    "HurdleBCFResult",
    "ContinuousBCFResult",
    "BinaryBCFResult",
)


def _continuous_device_posterior(observed=None):
    """Heterogeneous continuous posterior (warning-free ``analyze``)."""
    if observed is None:
        observed = make_observed(device_features(), K2_VARIANT_NAMES)
    base = np.where(np.array(DEVICE_PATTERN) == "mobile", 0.25, -0.25)
    per_row = base[:, None] + K2_DRAW_OFFSETS[None, :]
    tau = tile_rows(per_row, len(K2_VARIANT_NAMES))
    return make_continuous_posterior(observed, tau, y_std=2.0)


# ---------------------------------------------------------------------------
# Top-level wiring
# ---------------------------------------------------------------------------


class TestTopLevelWiring:
    def test_six_function_forms_importable_from_top_level(self):
        from pytyche import (
            analyze,
            apply_calibration,
            evaluate_against_truth,
            fit_policy_tree,
            recommendation_summary,
            thompson_allocation,
        )

        for fn in (
            analyze,
            apply_calibration,
            evaluate_against_truth,
            fit_policy_tree,
            recommendation_summary,
            thompson_allocation,
        ):
            assert callable(fn)

    def test_function_forms_are_the_analysis_impls_by_identity(self):
        """Strongest delegation pin: the top-level name, the
        ``pytyche.analysis`` export, and the object the posterior methods
        delegate to are ONE function object."""
        from pytyche.analysis import (
            _calibrate,
            _functions,
            _policy_tree,
            _recommendation,
            _thompson,
            _truth,
        )

        assert pytyche.analyze is _functions.analyze
        assert pytyche.fit_policy_tree is _policy_tree.fit_policy_tree
        assert pytyche.thompson_allocation is _thompson.thompson_allocation
        assert pytyche.apply_calibration is _calibrate.apply_calibration
        assert (
            pytyche.recommendation_summary
            is _recommendation.recommendation_summary
        )
        assert pytyche.evaluate_against_truth is _truth.evaluate_against_truth

    def test_new_function_forms_in_top_level_all(self):
        assert {
            "analyze",
            "fit_policy_tree",
            "thompson_allocation",
            "apply_calibration",
            "recommendation_summary",
            "evaluate_against_truth",
        } <= set(pytyche.__all__)

    def test_recommendation_summary_repoint_preserves_legacy_producer(self):
        """Top-level name moves to the posterior-first analysis impl; the
        legacy ComparisonResult producer stays importable at its module
        path (back-compat per task 6.6)."""
        from pytyche.compare.variants import (
            recommendation_summary as legacy_producer,
        )

        assert pytyche.recommendation_summary is not legacy_producer
        new_first = next(
            iter(inspect.signature(pytyche.recommendation_summary).parameters)
        )
        assert new_first == "posterior"
        legacy_first = next(
            iter(inspect.signature(legacy_producer).parameters)
        )
        assert legacy_first == "comparison"


# ---------------------------------------------------------------------------
# Function form == method form (one behavioral smoke; identity covers the rest)
# ---------------------------------------------------------------------------


class TestFunctionFormBehavior:
    def test_fit_policy_tree_function_form_matches_method(self):
        posterior = make_k2_device_posterior()
        via_function = pytyche.fit_policy_tree(
            posterior, max_depth=2, n_bootstrap=5
        )
        via_method = posterior.fit_policy_tree(max_depth=2, n_bootstrap=5)
        assert via_function.segments == via_method.segments
        assert via_function.allocation_map == via_method.allocation_map
        assert (
            via_function.tree.tree_.node_count
            == via_method.tree.tree_.node_count
        )

    def test_fit_policy_tree_function_form_rejects_observed_data(self):
        """Spec scenario: pt.fit_policy_tree rejects observed data with a
        TypeError naming the expected posterior result types."""
        observed = make_observed(device_features(), K2_VARIANT_NAMES)
        with pytest.raises(TypeError) as excinfo:
            pytyche.fit_policy_tree(observed, max_depth=3)
        message = str(excinfo.value)
        for name in POSTERIOR_TYPE_NAMES:
            assert name in message

    def test_require_observed_rejects_non_posterior_types(self):
        """The shared guard every primitive calls first: non-posterior
        input is a TypeError naming the three accepted types."""
        observed = make_observed(device_features(), K2_VARIANT_NAMES)
        for bad in (observed, {"not": "a posterior"}):
            with pytest.raises(TypeError) as excinfo:
                require_observed(bad)
            message = str(excinfo.value)
            for name in POSTERIOR_TYPE_NAMES:
                assert name in message


# ---------------------------------------------------------------------------
# Polymorphic pt.analyze
# ---------------------------------------------------------------------------


class TestPolymorphicAnalyze:
    def test_posterior_branch_delegates_to_method(self):
        posterior = _continuous_device_posterior()
        via_function = pytyche.analyze(posterior, max_depth=2, n_bootstrap=5)
        via_method = posterior.analyze(max_depth=2, n_bootstrap=5)
        assert via_function.comparisons == via_method.comparisons
        assert via_function.segments == via_method.segments
        assert via_function.recommendation == via_method.recommendation
        np.testing.assert_array_equal(
            via_function.cate_per_visitor, via_method.cate_per_visitor
        )
        assert via_function.posterior is posterior

    def test_posterior_branch_forwards_tree_kwargs(self):
        """n_bootstrap=0 is observable through the wrapper (NaN-stability
        UserWarning) — pins that kwargs actually reach .analyze()."""
        posterior = _continuous_device_posterior()
        with pytest.warns(UserWarning, match="n_bootstrap=0"):
            analysis = pytyche.analyze(posterior, max_depth=2, n_bootstrap=0)
        assert analysis.segments
        assert all(
            math.isnan(seg.stability_score) for seg in analysis.segments
        )

    def test_observed_branch_fits_with_defaults_then_analyzes(
        self, monkeypatch
    ):
        """ObservedExperimentData branch: pt.fit(data) with NO kwargs, then
        .analyze(**kwargs) on the fitted posterior."""
        import pytyche.bcf.dispatch as dispatch

        observed = make_observed(device_features(), K2_VARIANT_NAMES)
        posterior = _continuous_device_posterior(observed)
        calls: list[tuple[object, dict]] = []

        def fake_fit(data, **kwargs):
            calls.append((data, kwargs))
            return posterior

        monkeypatch.setattr(dispatch, "fit", fake_fit)
        analysis = pytyche.analyze(observed, max_depth=2, n_bootstrap=5)

        assert isinstance(analysis, AnalysisResult)
        assert len(calls) == 1
        fitted_data, fit_kwargs = calls[0]
        assert fitted_data is observed
        assert fit_kwargs == {}
        assert analysis.posterior is posterior

    def test_rejects_unsupported_types(self):
        with pytest.raises(TypeError) as excinfo:
            pytyche.analyze({"rows": 3})
        message = str(excinfo.value)
        assert "ObservedExperimentData" in message
        for name in POSTERIOR_TYPE_NAMES:
            assert name in message
