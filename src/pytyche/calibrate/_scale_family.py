"""Scale-family correction fitter for past-ceiling SBC extrapolation.

This module fits the 1-parameter Gaussian-scale model
``actual(p) = 2 * Φ(c * Φ⁻¹((1 + p) / 2)) − 1`` against recorded
``(nominal, actual)`` coverage pairs from an SBC sweep, and records the
empirical anchor ``(max_recorded_nominal, max_recorded_actual)`` used by
``pytyche.calibrate.layered.apply_layered_calibration`` for past-ceiling
extrapolation.

Per design D2 of the ``pytyche-calibration-architecture`` OpenSpec change,
the fitted ``c`` is persisted for the matplotlib diagnostic-plot overlay
only — the deployment path does NOT read it. The deployment anchor is
``(max_recorded_nominal, max_recorded_actual)``, a direct measurement
(median across SBC fits at the rightmost recorded level), not a model fit.

The companion artifact ``coverage_correction.json`` (R(p) isotonic
breakpoints) is produced by ``scripts/fit_sbc_correction.py``; the
``scale_family_correction.json`` schema this module produces is the
second of the two-file pair declared in spec requirement "Two-layer
correction artifact contract".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.optimize
import scipy.stats

# Canonical home of these constants: ``scripts/fit_sbc_correction.py``. We
# duplicate them locally because ``scripts/`` is not a real Python package
# (importable only via ad-hoc ``sys.path`` munging) and the suffix
# convention is stable. Keep in sync with that script if it ever changes.
_COVERAGE_LEVELS: tuple[float, ...] = (
    0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995,
)


def _level_suffix(level: float) -> str:
    """Format a coverage level as a ``metrics.coverage_<suffix>`` key suffix.

    Examples: ``0.05 → "5"``, ``0.90 → "90"``, ``0.975 → "975"``,
    ``0.9995 → "9995"``. Mirrors ``scripts/fit_sbc_correction.py:_level_suffix``.
    """
    pct = level * 100
    return str(int(pct)) if pct == int(pct) else str(pct).replace(".", "")


def _model_actual(c: float, p: np.ndarray) -> np.ndarray:
    """Evaluate ``actual(p) = 2 * Φ(c * Φ⁻¹((1 + p) / 2)) − 1`` on a vector."""
    return 2.0 * scipy.stats.norm.cdf(c * scipy.stats.norm.ppf((1.0 + p) / 2.0)) - 1.0


def fit_scale_family_correction(rows: list[dict]) -> dict:
    """Fit the 1-parameter Gaussian-scale model + record the empirical anchor.

    Consumes per-fit metric rows shaped like a single row of
    ``scripts/calibration_sweep_v2.py``'s ``aggregate.csv`` — each row maps
    ``"metrics.coverage_<suffix>"`` keys to actual coverages at the
    corresponding nominal level in ``_COVERAGE_LEVELS``.

    The model ``actual(p) = 2 * Φ(c * Φ⁻¹((1 + p) / 2)) − 1`` is fit by
    bounded least-squares minimization of the residual sum of squares across
    every ``(nominal, actual)`` pair in the input. Rows missing a coverage
    level have that pair dropped from the fit; ``n_points_fit`` reflects the
    actual number of pairs the optimizer consumed.

    The empirical anchor ``(max_recorded_nominal, max_recorded_actual)`` is
    the largest nominal level in ``_COVERAGE_LEVELS`` paired with the
    median of the corresponding ``actual`` values across rows — robust to
    per-fit noise per design D2 of the OpenSpec change.

    Parameters
    ----------
    rows
        List of per-fit metric dicts. Each dict SHOULD contain
        ``"metrics.coverage_<suffix>"`` keys for one or more levels in
        ``_COVERAGE_LEVELS``. Other keys are ignored.

    Returns
    -------
    dict
        JSON-serializable (stdlib ``json``) dict with exactly the keys:

        - ``"c"`` (float): fitted Gaussian-scale parameter.
        - ``"max_recorded_nominal"`` (float): ``max(_COVERAGE_LEVELS)``.
        - ``"max_recorded_actual"`` (float): median ``actual`` across rows
          at ``max_recorded_nominal``.
        - ``"fit_method"`` (str): ``"gaussian_scale_lsq"``.
        - ``"n_points_fit"`` (int): number of (nominal, actual) pairs the
          LSQ fit consumed.
    """
    nominals: list[float] = []
    actuals: list[float] = []
    for row in rows:
        for level in _COVERAGE_LEVELS:
            key = f"metrics.coverage_{_level_suffix(level)}"
            if key not in row:
                continue
            value = row[key]
            if value is None:
                continue
            actual = float(value)
            if not np.isfinite(actual):
                continue
            nominals.append(level)
            actuals.append(actual)

    nominals_arr = np.asarray(nominals, dtype=np.float64)
    actuals_arr = np.asarray(actuals, dtype=np.float64)

    # Bounds rationale: c < 0.05 means the posterior is >20x too narrow,
    # beyond what we'd believably calibrate; c > 5 means wildly overdispersed,
    # also implausible. Bounded brent ("bounded" method) is the right tool —
    # the objective is smooth and 1D.
    def _objective(c: float) -> float:
        residuals = actuals_arr - _model_actual(c, nominals_arr)
        return float(np.sum(residuals * residuals))

    opt_result: Any = scipy.optimize.minimize_scalar(
        _objective,
        bounds=(0.05, 5.0),
        method="bounded",
    )
    c_fit = float(opt_result.x)

    # max_recorded_actual: median across rows at the ceiling level. Robust
    # to per-fit noise per design D2. Rows missing the ceiling level are
    # dropped from the median.
    ceiling_level = max(_COVERAGE_LEVELS)
    ceiling_key = f"metrics.coverage_{_level_suffix(ceiling_level)}"
    ceiling_actuals: list[float] = []
    for row in rows:
        if ceiling_key not in row:
            continue
        value = row[ceiling_key]
        if value is None:
            continue
        actual = float(value)
        if not np.isfinite(actual):
            continue
        ceiling_actuals.append(actual)
    max_recorded_actual = float(np.median(np.asarray(ceiling_actuals, dtype=np.float64)))

    return {
        "c": c_fit,
        "max_recorded_nominal": float(ceiling_level),
        "max_recorded_actual": max_recorded_actual,
        "fit_method": "gaussian_scale_lsq",
        "n_points_fit": int(nominals_arr.size),
    }
