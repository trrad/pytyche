"""Contract tests for the fit-time ``calibration=`` kwarg.

Spec: sequential-experiment-api `bcf-public-api` delta, Requirement
"Fit entry points apply a supplied calibration post-fit": the kwarg is an
API door onto the SAME post-fit ``apply_calibration`` path — one sampling
implementation, identical numerics either way. The equivalence test here
IS the numerics guarantee for this wiring (apply attaches, never
transforms arrays).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import pytyche as pt
from pytyche.calibrate.layered import (
    CoverageCorrection,
    LayeredCalibrationCorrection,
)
from pytyche.generators.core import generate_v2_core

# Module-scope fixtures run real (tiny) MCMC fits.
pytestmark = pytest.mark.statistical

_SMALL_FIT_KWARGS: dict = {
    "num_burnin": 10,
    "num_mcmc": 10,
    "num_trees_mu": 8,
    "num_trees_tau": 4,
    "num_chains": 1,
}


def _make_calibration(
    metric: str = "revenue_per_visitor", n_treatments: int = 2
) -> pt.Calibration:
    correction = LayeredCalibrationCorrection(
        mode="r_of_p_only",
        coverage_correction=CoverageCorrection(
            x_thresholds=(0.5, 0.8, 0.95),
            y_values=(0.45, 0.7, 0.9),
        ),
        scale_family=None,
    )
    return pt.Calibration(
        correction=correction,
        metric=metric,
        n_treatments=n_treatments,
        pooling="joint",
    )


@pytest.fixture(scope="module")
def observed():
    config, _ = pt.TEMPLATES["clustered_realistic"](
        metric_id="revenue_per_visitor", effect_scale=1.0, seed=11, n_visitors=200
    )
    observed, _truth = generate_v2_core(config)
    return observed


@pytest.fixture(scope="module")
def raw_fit(observed):
    return pt.fit_hurdle_bcf(observed, seed=7, **_SMALL_FIT_KWARGS)


def _array_fields(result) -> dict[str, np.ndarray]:
    out = {}
    for f in dataclasses.fields(result):
        value = getattr(result, f.name)
        if isinstance(value, np.ndarray):
            out[f.name] = value
    return out


def test_calibration_kwarg_is_sugar_over_apply_calibration(observed, raw_fit):
    cal = _make_calibration()

    via_kwarg = pt.fit_hurdle_bcf(
        observed, calibration=cal, seed=7, **_SMALL_FIT_KWARGS
    )
    via_method = raw_fit.apply_calibration(cal)

    for result in (via_kwarg, via_method):
        assert result.is_calibrated is True
        assert result.calibration is cal

    kwarg_arrays = _array_fields(via_kwarg)
    method_arrays = _array_fields(via_method)
    assert kwarg_arrays, "expected sample arrays on the result"
    assert kwarg_arrays.keys() == method_arrays.keys()
    for name in kwarg_arrays:
        np.testing.assert_array_equal(
            kwarg_arrays[name], method_arrays[name], err_msg=name
        )


def test_default_none_returns_raw_posterior(raw_fit):
    assert raw_fit.is_calibrated is False
    assert raw_fit.calibration is None


def test_kwarg_propagates_regime_mismatch_valueerror(observed):
    mismatched = _make_calibration(metric="conversion_rate")
    with pytest.raises(ValueError):
        pt.fit_hurdle_bcf(
            observed, calibration=mismatched, seed=7, **_SMALL_FIT_KWARGS
        )
