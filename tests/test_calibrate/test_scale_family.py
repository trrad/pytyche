"""Contract tests for ``pytyche.calibrate._scale_family.fit_scale_family_correction``.

These tests lock down the return-shape and behavioural contract of the
scale-family fitter introduced by the
``pytyche-calibration-architecture`` OpenSpec change. They are written
before the implementation and define "done" — the implementer dispatched
after this file lands will make them pass.

Each test corresponds to one OpenSpec scenario under requirements
"Two-layer correction artifact contract" and
"fit_scale_family_correction fitter".

Pure-function tests: no mocking, no MCMC, no filesystem (test 1 uses an
in-memory ``json.dumps``/``json.loads`` round-trip, not a file).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import scipy.stats

# NOTE: ``pytyche.calibrate._scale_family`` is imported inside each test
# function rather than at module level. This keeps test *collection*
# working before the implementer creates the module (so the orchestrator
# can verify the test names exist) while still producing the correct RED
# state — every test fails with ``ModuleNotFoundError`` when actually
# run, until ``fit_scale_family_correction`` exists.


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Mirror of ``scripts/fit_sbc_correction.py:COVERAGE_LEVELS`` /
# ``scripts/calibration_sweep_v2.py:_COVERAGE_LEVELS``. Defined locally so
# the tests are not coupled to the location of that constant.
COVERAGE_LEVELS: tuple[float, ...] = (
    0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995,
)


def _level_suffix(level: float) -> str:
    """Mirror of ``scripts/fit_sbc_correction.py:_level_suffix``.

    Formats a coverage level as a metric suffix (e.g. ``0.90 → "90"``,
    ``0.975 → "975"``, ``0.9995 → "9995"``).
    """
    pct = level * 100
    return str(int(pct)) if pct == int(pct) else str(pct).replace(".", "")


REQUIRED_KEYS: frozenset[str] = frozenset(
    {"c", "max_recorded_nominal", "max_recorded_actual", "fit_method", "n_points_fit"}
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _row_from_actuals(actuals_by_level: dict[float, float]) -> dict:
    """Build a single ``aggregate.csv``-shaped row from a level→actual mapping.

    The fitter consumes ``metrics.coverage_<suffix>`` keys; other keys
    (e.g. ``config.seed``) are ignored. We include a couple of irrelevant
    keys so the test row mimics the real sweep shape and exercises the
    "ignores extra fields" assumption in the contract.
    """
    row: dict[str, float | str | int] = {
        "config.seed": 0,
        "config.n_visitors": 250_000,
    }
    for level, actual in actuals_by_level.items():
        row[f"metrics.coverage_{_level_suffix(level)}"] = actual
    return row


# ---------------------------------------------------------------------------
# Scenario 1: JSON round-trip
# ---------------------------------------------------------------------------


def test_scale_family_correction_json_round_trips() -> None:
    """Spec scenario: ``scale_family_correction.json`` round-trips through
    ``json.dump`` and ``json.load`` preserving all 5 required keys and
    numerical values within float64 precision.

    Fits a real correction (rather than constructing a dict) so this
    test also locks down "the fitter returns a JSON-serializable dict"
    — a non-serializable type (e.g. ``np.float64`` slipping through a
    field, ``np.int64`` for ``n_points_fit``) would make ``json.dumps``
    raise.
    """
    from pytyche.calibrate._scale_family import fit_scale_family_correction

    # Mildly underconfident curve, identical structure to test 2's input.
    actuals = {
        0.05: 0.04,
        0.10: 0.08,
        0.20: 0.16,
        0.50: 0.40,
        0.80: 0.62,
        0.90: 0.68,
        0.95: 0.72,
        0.975: 0.76,
        0.99: 0.80,
        0.995: 0.82,
        0.999: 0.85,
        0.9995: 0.86,
    }
    original = fit_scale_family_correction([_row_from_actuals(actuals)])

    reloaded = json.loads(json.dumps(original))

    assert set(reloaded.keys()) == REQUIRED_KEYS
    # Numerical values preserved to float64 precision (json round-trips
    # IEEE-754 doubles via 17-significant-digit repr).
    assert reloaded["c"] == pytest.approx(original["c"], rel=0.0, abs=0.0)
    assert reloaded["max_recorded_nominal"] == pytest.approx(
        original["max_recorded_nominal"], rel=0.0, abs=0.0
    )
    assert reloaded["max_recorded_actual"] == pytest.approx(
        original["max_recorded_actual"], rel=0.0, abs=0.0
    )
    assert reloaded["fit_method"] == original["fit_method"]
    assert reloaded["n_points_fit"] == original["n_points_fit"]


# ---------------------------------------------------------------------------
# Scenario 2: fitter handles single-fit input
# ---------------------------------------------------------------------------


def test_fitter_handles_single_fit_input() -> None:
    """Spec scenario: ``fit_scale_family_correction(rows=[single_row])``
    where ``single_row`` contains all 12 levels returns a valid dict with
    ``c`` finite, ``n_points_fit == 12``, and the other required keys
    populated.

    The actuals follow a physically-reasonable underconfident curve
    (actual < nominal across the range), staying well away from the
    ``p == 1.0`` singularity of the model
    ``actual(p) = 2Φ(cΦ⁻¹((1+p)/2)) − 1``.
    """
    from pytyche.calibrate._scale_family import fit_scale_family_correction

    actuals = {
        0.05: 0.04,
        0.10: 0.08,
        0.20: 0.16,
        0.50: 0.40,
        0.80: 0.62,
        0.90: 0.68,
        0.95: 0.72,
        0.975: 0.76,
        0.99: 0.80,
        0.995: 0.82,
        0.999: 0.85,
        0.9995: 0.86,
    }
    row = _row_from_actuals(actuals)

    result = fit_scale_family_correction([row])

    assert set(result.keys()) == REQUIRED_KEYS
    assert isinstance(result["c"], float)
    assert np.isfinite(result["c"]), f"fitted c must be finite, got {result['c']}"
    assert result["n_points_fit"] == 12
    assert result["max_recorded_nominal"] == pytest.approx(0.9995)
    assert result["max_recorded_actual"] == pytest.approx(0.86)
    assert isinstance(result["fit_method"], str) and result["fit_method"]


# ---------------------------------------------------------------------------
# Scenario 3: identity data yields c ≈ 1.0
# ---------------------------------------------------------------------------


def test_fitter_identity_data_yields_c_near_one() -> None:
    """Spec scenario: when ``actual(p) == p`` for all recorded levels (a
    well-calibrated Gaussian posterior), the fitter returns ``c`` within
    ``0.05`` of ``1.0``.

    The model ``actual(p) = 2Φ(cΦ⁻¹((1+p)/2)) − 1`` has zero residual on
    identity data iff ``c == 1``, so the LSQ fit should recover it
    exactly modulo optimizer-level numerical noise. Use multiple
    identical rows to mimic a real sweep (median-of-rows reduction on
    ``max_recorded_actual`` is exercised even though all rows agree).
    """
    from pytyche.calibrate._scale_family import fit_scale_family_correction

    actuals_identity = {level: level for level in COVERAGE_LEVELS}
    rows = [_row_from_actuals(actuals_identity) for _ in range(3)]

    result = fit_scale_family_correction(rows)

    assert result["c"] == pytest.approx(1.0, abs=0.05)
    # Sanity: identity data preserves the ceiling pair.
    assert result["max_recorded_nominal"] == pytest.approx(0.9995)
    assert result["max_recorded_actual"] == pytest.approx(0.9995)
    # Sanity: n_points_fit aggregates across rows.
    assert result["n_points_fit"] == 3 * len(COVERAGE_LEVELS)
    # Belt-and-suspenders: at c=1 the model should reproduce identity
    # exactly at every recorded level (independent of the fitter, this is
    # a property of the model formula and a guard against a future
    # implementer accidentally returning a model that doesn't match the
    # spec's parametric form).
    p = np.asarray(COVERAGE_LEVELS)
    model_at_c1 = 2.0 * scipy.stats.norm.cdf(
        1.0 * scipy.stats.norm.ppf((1.0 + p) / 2.0)
    ) - 1.0
    np.testing.assert_allclose(model_at_c1, p, atol=1e-10)
