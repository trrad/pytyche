"""Contract tests for ``pytyche.calibrate.layered``.

These tests lock down the construction, loader, and deployment contract of
the ``LayeredCalibrationCorrection`` primitive introduced by the
``pytyche-calibration-architecture`` OpenSpec change. They are written
before the implementation and define "done" — the implementer dispatched
after this file lands will make them pass.

Each test maps to a scenario under one of the spec requirements:

- "Two-layer correction artifact contract"
- "LayeredCalibrationCorrection dataclass"
- "apply_layered_calibration deployment primitive"
- "R(p) regime — desired coverage within recorded range"
- "Scale-family regime — desired coverage past the R(p) ceiling"
- "c parameter — diagnostic validation only, not deployment"
- "hard boundary switch with no smoothing"

Pure-function / filesystem tests: no MCMC, no JAX, no GPU. The deployment
tests use a tiny ``SimpleNamespace`` stand-in for ``JointGPUBCFResult`` —
``apply_layered_calibration`` only reads ``result.rpv_cate_samples`` per
the spec contract, so this is sufficient.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.stats

# NOTE: ``pytyche.calibrate.layered`` is imported inside each test function
# rather than at module level. This keeps test *collection* working before
# the implementer creates the module (so the orchestrator can verify the
# test names exist) while still producing the correct RED state — every
# test fails with ``ModuleNotFoundError`` when actually run, until
# ``pytyche.calibrate.layered`` exists.


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_coverage_json(
    path: Path,
    x_thresholds: list[float],
    y_values: list[float],
) -> None:
    """Drop a ``coverage_correction.json`` file at ``path``.

    Matches the existing R(p) schema produced by
    ``scripts/fit_sbc_correction.py`` and consumed by
    ``pytyche.calibrate._correction_io.invert_correction``.
    """
    path.write_text(json.dumps({"x_thresholds": x_thresholds, "y_values": y_values}))


def _write_scale_family_json(
    path: Path,
    c: float,
    max_recorded_nominal: float,
    max_recorded_actual: float,
    fit_method: str = "gaussian_scale_lsq",
    n_points_fit: int = 600,
) -> None:
    """Drop a ``scale_family_correction.json`` file at ``path``.

    Matches the schema declared in spec requirement
    "Two-layer correction artifact contract".
    """
    path.write_text(
        json.dumps(
            {
                "c": c,
                "max_recorded_nominal": max_recorded_nominal,
                "max_recorded_actual": max_recorded_actual,
                "fit_method": fit_method,
                "n_points_fit": n_points_fit,
            }
        )
    )


# ---------------------------------------------------------------------------
# 1. from_directory(mode="layered") loads both files
# ---------------------------------------------------------------------------


def test_from_directory_layered_loads_both(tmp_path: Path) -> None:
    """Spec scenario: ``from_directory in layered mode loads both files``.

    Both JSONs present + ``mode="layered"`` → returns a fully-populated
    ``LayeredCalibrationCorrection`` with typed inner dataclass instances
    (not loose dicts) for both fields.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
    )

    _write_coverage_json(
        tmp_path / "coverage_correction.json",
        x_thresholds=[0.5, 0.90, 0.95, 0.99, 0.999],
        y_values=[0.40, 0.72, 0.78, 0.82, 0.86],
    )
    _write_scale_family_json(
        tmp_path / "scale_family_correction.json",
        c=0.573,
        max_recorded_nominal=0.9995,
        max_recorded_actual=0.86,
    )

    correction = LayeredCalibrationCorrection.from_directory(
        tmp_path, mode="layered"
    )

    assert correction.mode == "layered"
    assert isinstance(correction.coverage_correction, CoverageCorrection)
    assert isinstance(correction.scale_family, ScaleFamilyCorrection)


# ---------------------------------------------------------------------------
# 2. from_directory(mode="layered") raises when scale_family JSON missing
# ---------------------------------------------------------------------------


def test_from_directory_layered_missing_scale_family_raises(
    tmp_path: Path,
) -> None:
    """Spec scenario: ``from_directory in layered mode raises when scale_family
    missing``.

    Coverage JSON present but scale-family JSON absent + ``mode="layered"`` →
    ``FileNotFoundError`` whose message names the missing file. Per design
    D8: no silent fallback to r_of_p_only behavior.
    """
    from pytyche.calibrate.layered import LayeredCalibrationCorrection

    _write_coverage_json(
        tmp_path / "coverage_correction.json",
        x_thresholds=[0.5, 0.90, 0.99],
        y_values=[0.40, 0.72, 0.82],
    )

    with pytest.raises(FileNotFoundError, match=r"scale_family_correction\.json"):
        LayeredCalibrationCorrection.from_directory(tmp_path, mode="layered")


# ---------------------------------------------------------------------------
# 3. from_directory(mode="r_of_p_only") loads coverage only
# ---------------------------------------------------------------------------


def test_from_directory_r_of_p_only_loads_coverage(tmp_path: Path) -> None:
    """Spec scenario: ``from_directory in r_of_p_only mode loads coverage only``.

    Only coverage JSON present + explicit ``mode="r_of_p_only"`` → returns a
    correction with ``scale_family is None``. Models the legacy-sweep
    consumption path per design D8.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
    )

    _write_coverage_json(
        tmp_path / "coverage_correction.json",
        x_thresholds=[0.5, 0.90, 0.99],
        y_values=[0.40, 0.72, 0.82],
    )

    correction = LayeredCalibrationCorrection.from_directory(
        tmp_path, mode="r_of_p_only"
    )

    assert correction.mode == "r_of_p_only"
    assert isinstance(correction.coverage_correction, CoverageCorrection)
    assert correction.scale_family is None


# ---------------------------------------------------------------------------
# 4. from_directory(mode="r_of_p_only") warns when scale_family also present
# ---------------------------------------------------------------------------


def test_from_directory_r_of_p_only_warns_on_extra_file(tmp_path: Path) -> None:
    """Spec scenario: ``from_directory in r_of_p_only mode warns when
    scale_family file present``.

    Both JSONs present but caller asks for ``mode="r_of_p_only"`` → loader
    drops the scale-family file AND emits a ``UserWarning`` naming the
    ignored file. Visible signal, not silent (per design D8).
    """
    from pytyche.calibrate.layered import LayeredCalibrationCorrection

    _write_coverage_json(
        tmp_path / "coverage_correction.json",
        x_thresholds=[0.5, 0.90, 0.99],
        y_values=[0.40, 0.72, 0.82],
    )
    _write_scale_family_json(
        tmp_path / "scale_family_correction.json",
        c=0.573,
        max_recorded_nominal=0.9995,
        max_recorded_actual=0.86,
    )

    with pytest.warns(UserWarning, match=r"scale_family_correction\.json"):
        correction = LayeredCalibrationCorrection.from_directory(
            tmp_path, mode="r_of_p_only"
        )

    assert correction.scale_family is None


# ---------------------------------------------------------------------------
# 5. Construction rejects mode="layered" with scale_family=None
# ---------------------------------------------------------------------------


def test_construction_rejects_inconsistency_layered_missing_scale() -> None:
    """Spec scenario: ``construction rejects mode/scale_family inconsistency``
    (the ``mode="layered"`` half).

    ``LayeredCalibrationCorrection(mode="layered", scale_family=None)`` →
    ``ValueError`` naming both ``mode`` and ``scale_family`` as the
    inconsistent fields.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
    )

    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.99),
        y_values=(0.40, 0.72, 0.82),
    )

    with pytest.raises(ValueError) as exc_info:
        LayeredCalibrationCorrection(
            mode="layered",
            coverage_correction=coverage,
            scale_family=None,
        )

    message = str(exc_info.value)
    assert "mode" in message
    assert "scale_family" in message


# ---------------------------------------------------------------------------
# 5b. Construction rejects mode="r_of_p_only" with non-None scale_family
# ---------------------------------------------------------------------------


def test_construction_rejects_inconsistency_r_of_p_with_scale() -> None:
    """Spec scenario: ``construction rejects mode/scale_family inconsistency``
    (the ``mode="r_of_p_only"`` half, symmetric to test 5).

    ``LayeredCalibrationCorrection(mode="r_of_p_only", scale_family=<non-None>)``
    → ``ValueError`` naming both ``mode`` and ``scale_family``.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
    )

    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.99),
        y_values=(0.40, 0.72, 0.82),
    )
    scale_family = ScaleFamilyCorrection(
        c=0.573,
        max_recorded_nominal=0.9995,
        max_recorded_actual=0.86,
        fit_method="gaussian_scale_lsq",
        n_points_fit=600,
    )

    with pytest.raises(ValueError) as exc_info:
        LayeredCalibrationCorrection(
            mode="r_of_p_only",
            coverage_correction=coverage,
            scale_family=scale_family,
        )

    message = str(exc_info.value)
    assert "mode" in message
    assert "scale_family" in message


# ---------------------------------------------------------------------------
# 6. apply_layered_calibration rejects invalid desired_coverage
# ---------------------------------------------------------------------------


def test_apply_rejects_invalid_desired_coverage() -> None:
    """Spec scenario: ``invalid desired_coverage rejected``.

    ``desired_coverage`` outside the open interval ``(0, 1)`` → ``ValueError``
    naming the invalid value. Tests both endpoints (``<= 0`` and ``>= 1``)
    inline in a single test so the contract maps 1:1 to the spec scenario.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
        apply_layered_calibration,
    )

    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.99),
        y_values=(0.40, 0.72, 0.82),
    )
    scale_family = ScaleFamilyCorrection(
        c=0.573,
        max_recorded_nominal=0.9995,
        max_recorded_actual=0.86,
        fit_method="gaussian_scale_lsq",
        n_points_fit=600,
    )
    correction = LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=coverage,
        scale_family=scale_family,
    )
    result = SimpleNamespace(
        rpv_cate_samples=np.random.RandomState(0).normal(0, 1, size=(10, 500))
    )

    # Lower endpoint (<= 0).
    with pytest.raises(ValueError):
        apply_layered_calibration(result, correction, desired_coverage=0.0)

    # Upper endpoint (>= 1).
    with pytest.raises(ValueError):
        apply_layered_calibration(result, correction, desired_coverage=1.0)


# ---------------------------------------------------------------------------
# 7. r_of_p_only + desired past ceiling raises naming the ceiling
# ---------------------------------------------------------------------------


def test_apply_r_of_p_only_past_ceiling_raises() -> None:
    """Spec scenario: ``scale-family inflation fails loudly in r_of_p_only mode
    past ceiling``.

    ``mode="r_of_p_only"`` + ``desired_coverage`` above ``max(y_values)`` →
    raises a clear error naming the ceiling value the caller exceeded.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        apply_layered_calibration,
    )

    ceiling_actual = 0.82
    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.99),
        y_values=(0.40, 0.72, ceiling_actual),
    )
    correction = LayeredCalibrationCorrection(
        mode="r_of_p_only",
        coverage_correction=coverage,
        scale_family=None,
    )
    result = SimpleNamespace(
        rpv_cate_samples=np.random.RandomState(0).normal(0, 1, size=(10, 500))
    )

    with pytest.raises(Exception) as exc_info:
        apply_layered_calibration(result, correction, desired_coverage=0.95)

    # The error message must name the ceiling value the caller is exceeding
    # so the consumer can debug without spelunking. The error type is
    # intentionally not pinned here — the spec says "clear error" without
    # mandating a specific exception class; what matters is the message
    # surfaces the ceiling.
    assert str(ceiling_actual) in str(exc_info.value)


# ---------------------------------------------------------------------------
# 8. R(p) regime quantiles correct (canonical mapping)
# ---------------------------------------------------------------------------


def test_rp_regime_quantiles_correct() -> None:
    """Spec scenario: ``R(p) regime produces interval at correct quantiles``.

    Given an R(p) correction where ``R(0.90) == 0.80`` (so inverting
    desired=0.80 yields nominal=0.90), ``apply_layered_calibration`` should
    compute the (0.05, 0.95) quantile pair on ``rpv_cate_samples``.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
        apply_layered_calibration,
    )

    rng = np.random.RandomState(0)
    rpv_cate_samples = rng.normal(0.0, 1.0, size=(50, 1000))

    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.95),
        y_values=(0.30, 0.80, 0.85),
    )
    scale_family = ScaleFamilyCorrection(
        c=1.0,
        max_recorded_nominal=0.95,
        max_recorded_actual=0.85,
        fit_method="gaussian_scale_lsq",
        n_points_fit=50,
    )
    correction = LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=coverage,
        scale_family=scale_family,
    )
    result = SimpleNamespace(rpv_cate_samples=rpv_cate_samples)

    calibrated = apply_layered_calibration(
        result, correction, desired_coverage=0.80
    )

    # R(p) regime: invert desired=0.80 → nominal=0.90 → tail mass 0.10 split
    # symmetrically → quantiles (0.05, 0.95).
    expected_lower = np.quantile(rpv_cate_samples, 0.05, axis=1)
    expected_upper = np.quantile(rpv_cate_samples, 0.95, axis=1)

    np.testing.assert_allclose(calibrated.lower, expected_lower, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(calibrated.upper, expected_upper, rtol=1e-6, atol=1e-6)
    assert calibrated.method == "r_of_p"


# ---------------------------------------------------------------------------
# 9. Identity R(p) correction → matches naive quantile
# ---------------------------------------------------------------------------


def test_rp_identity_matches_naive_quantile() -> None:
    """Spec scenario: ``R(p) identity correction matches naive quantile``.

    With an identity R(p) curve (``R(p) == p`` at all recorded p),
    ``apply_layered_calibration(desired_coverage=0.90)`` should return the
    naive ``(0.05, 0.95)`` quantile interval on ``rpv_cate_samples``.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
        apply_layered_calibration,
    )

    rng = np.random.RandomState(1)
    rpv_cate_samples = rng.normal(0.0, 1.0, size=(30, 2000))

    identity_levels = (0.10, 0.30, 0.50, 0.80, 0.90, 0.95, 0.99)
    coverage = CoverageCorrection(
        x_thresholds=identity_levels,
        y_values=identity_levels,
    )
    # Anchor ceiling above 0.90 so this test exercises the R(p) regime.
    scale_family = ScaleFamilyCorrection(
        c=1.0,
        max_recorded_nominal=0.99,
        max_recorded_actual=0.99,
        fit_method="gaussian_scale_lsq",
        n_points_fit=30,
    )
    correction = LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=coverage,
        scale_family=scale_family,
    )
    result = SimpleNamespace(rpv_cate_samples=rpv_cate_samples)

    calibrated = apply_layered_calibration(
        result, correction, desired_coverage=0.90
    )

    expected = np.quantile(rpv_cate_samples, [0.05, 0.95], axis=1)
    np.testing.assert_allclose(calibrated.lower, expected[0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(calibrated.upper, expected[1], rtol=1e-6, atol=1e-6)
    assert calibrated.method == "r_of_p"


# ---------------------------------------------------------------------------
# 10. Scale-family multiplier matches Gaussian z-score ratio
# ---------------------------------------------------------------------------


def test_scale_family_multiplier_matches_z_ratio() -> None:
    """Spec scenario: ``scale-family multiplier matches Gaussian z-score ratio``.

    Past-ceiling regime + ``desired_coverage=0.99``, ``max_recorded_actual=0.83``
    → ``applied_corrections["multiplier_s"]`` equals
    ``Φ⁻¹(0.995) / Φ⁻¹(0.915)`` within float64 precision.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
        apply_layered_calibration,
    )

    rng = np.random.RandomState(2)
    rpv_cate_samples = rng.normal(0.0, 1.0, size=(20, 2000))

    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.999),
        y_values=(0.40, 0.72, 0.83),
    )
    scale_family = ScaleFamilyCorrection(
        c=0.573,
        max_recorded_nominal=0.999,
        max_recorded_actual=0.83,
        fit_method="gaussian_scale_lsq",
        n_points_fit=240,
    )
    correction = LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=coverage,
        scale_family=scale_family,
    )
    result = SimpleNamespace(rpv_cate_samples=rpv_cate_samples)

    calibrated = apply_layered_calibration(
        result, correction, desired_coverage=0.99
    )

    expected_multiplier = scipy.stats.norm.ppf(
        (1.0 + 0.99) / 2.0
    ) / scipy.stats.norm.ppf((1.0 + 0.83) / 2.0)

    assert calibrated.method == "scale_family"
    assert calibrated.applied_corrections["multiplier_s"] == pytest.approx(
        expected_multiplier, rel=0.0, abs=1e-12
    )


# ---------------------------------------------------------------------------
# 11. Scale-family preserves empirical asymmetry
# ---------------------------------------------------------------------------


def test_scale_family_preserves_empirical_asymmetry() -> None:
    """Spec scenario: ``scale-family preserves empirical asymmetry around
    posterior mean``.

    Construct a right-skewed mixture posterior per-point so the empirical
    anchor quantiles ``(q_low, q_high)`` are asymmetric around the mean.
    The scale-family regime should scale both half-widths by the same
    multiplier ``s``, preserving the asymmetry ratio per-point.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
        apply_layered_calibration,
    )

    rng = np.random.RandomState(3)
    n_points = 25
    n_samples = 4000

    # Right-skewed mixture per-point: 70% mass at N(0, 1), 30% at N(5, 2).
    component = rng.binomial(1, 0.3, size=(n_points, n_samples))
    base = rng.normal(0.0, 1.0, size=(n_points, n_samples))
    tail = rng.normal(5.0, 2.0, size=(n_points, n_samples))
    rpv_cate_samples = np.where(component == 1, tail, base)

    max_recorded_nominal = 0.999
    max_recorded_actual = 0.83
    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, max_recorded_nominal),
        y_values=(0.40, 0.72, max_recorded_actual),
    )
    scale_family = ScaleFamilyCorrection(
        c=0.573,
        max_recorded_nominal=max_recorded_nominal,
        max_recorded_actual=max_recorded_actual,
        fit_method="gaussian_scale_lsq",
        n_points_fit=240,
    )
    correction = LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=coverage,
        scale_family=scale_family,
    )
    result = SimpleNamespace(rpv_cate_samples=rpv_cate_samples)

    # desired > ceiling → scale-family fires.
    calibrated = apply_layered_calibration(
        result, correction, desired_coverage=0.99
    )
    assert calibrated.method == "scale_family"

    mean = np.mean(rpv_cate_samples, axis=1)
    q_low, q_high = np.quantile(
        rpv_cate_samples,
        [
            (1.0 - max_recorded_nominal) / 2.0,
            1.0 - (1.0 - max_recorded_nominal) / 2.0,
        ],
        axis=1,
    )

    # By construction the right tail dominates, so each anchor pair should
    # be asymmetric. Belt-and-suspenders sanity check before testing the
    # asymmetry-preservation property — if anchors are symmetric the
    # property reduces to a tautology.
    assert np.all((q_high - mean) > (mean - q_low) + 1e-3)

    upper_ratio = (calibrated.upper - mean) / (q_high - mean)
    lower_ratio = (mean - calibrated.lower) / (mean - q_low)

    np.testing.assert_allclose(upper_ratio, lower_ratio, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 12. applied_corrections does NOT contain c
# ---------------------------------------------------------------------------


def test_applied_corrections_does_not_contain_c() -> None:
    """Spec scenario: ``applied_corrections does not surface c``.

    Per design D2, ``c`` is diagnostic-only and the deployment path never
    reads it. The provenance dict surfaces ``multiplier_s``,
    ``max_recorded_nominal``, ``max_recorded_actual``, and per-point anchor
    quantiles — but NOT ``c``.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
        apply_layered_calibration,
    )

    rng = np.random.RandomState(4)
    rpv_cate_samples = rng.normal(0.0, 1.0, size=(15, 2000))

    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.999),
        y_values=(0.40, 0.72, 0.83),
    )
    scale_family = ScaleFamilyCorrection(
        c=0.573,
        max_recorded_nominal=0.999,
        max_recorded_actual=0.83,
        fit_method="gaussian_scale_lsq",
        n_points_fit=180,
    )
    correction = LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=coverage,
        scale_family=scale_family,
    )
    result = SimpleNamespace(rpv_cate_samples=rpv_cate_samples)

    # desired > ceiling → scale-family fires.
    calibrated = apply_layered_calibration(
        result, correction, desired_coverage=0.99
    )

    applied = calibrated.applied_corrections
    assert calibrated.method == "scale_family"
    assert "c" not in applied
    # Positive lock-down: the keys the spec scenario enumerates MUST be
    # surfaced so a downstream consumer reasoning about provenance has the
    # full picture.
    assert "multiplier_s" in applied
    assert "max_recorded_nominal" in applied
    assert "max_recorded_actual" in applied
    assert "q_low" in applied
    assert "q_high" in applied


# ---------------------------------------------------------------------------
# 13. Boundary: desired_coverage == ceiling uses R(p) regime
# ---------------------------------------------------------------------------


def test_boundary_equal_to_ceiling_uses_rp_regime() -> None:
    """Spec scenario: ``desired_coverage exactly at ceiling uses R(p) regime``.

    Per spec requirement "hard boundary switch with no smoothing", R(p)
    fires on ``<=`` ceiling and scale-family fires strictly on ``>``
    ceiling. ``desired_coverage == max_recorded_actual`` should therefore
    return ``method == "r_of_p"``.
    """
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
        ScaleFamilyCorrection,
        apply_layered_calibration,
    )

    rng = np.random.RandomState(5)
    rpv_cate_samples = rng.normal(0.0, 1.0, size=(10, 2000))

    max_recorded_actual = 0.83
    coverage = CoverageCorrection(
        x_thresholds=(0.5, 0.90, 0.999),
        y_values=(0.40, 0.72, max_recorded_actual),
    )
    scale_family = ScaleFamilyCorrection(
        c=0.573,
        max_recorded_nominal=0.999,
        max_recorded_actual=max_recorded_actual,
        fit_method="gaussian_scale_lsq",
        n_points_fit=120,
    )
    correction = LayeredCalibrationCorrection(
        mode="layered",
        coverage_correction=coverage,
        scale_family=scale_family,
    )
    result = SimpleNamespace(rpv_cate_samples=rpv_cate_samples)

    calibrated = apply_layered_calibration(
        result, correction, desired_coverage=max_recorded_actual
    )

    assert calibrated.method == "r_of_p"
