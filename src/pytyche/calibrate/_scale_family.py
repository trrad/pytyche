"""Scale-family correction fitter for past-ceiling SBC extrapolation.

Fits the 1-parameter Gaussian-scale model
``actual(p) = 2 * Φ(c * Φ⁻¹((1 + p) / 2)) − 1`` against recorded
``(nominal, actual)`` coverage pairs from an SBC sweep, and records the
empirical anchor ``(max_recorded_nominal, max_recorded_actual)`` used by
:func:`pytyche.calibrate.layered.apply_layered_calibration` past the R(p)
ceiling.

The fitted ``c`` is persisted for the matplotlib diagnostic-plot overlay
only. The deployment anchor is a direct measurement (median of recorded
actuals at the rightmost evaluated nominal level), not a model fit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.optimize
import scipy.stats

from pytyche.calibrate._coverage_levels import COVERAGE_LEVELS, level_suffix


def _model_actual(c: float, p: np.ndarray) -> np.ndarray:
    """Evaluate ``actual(p) = 2 * Φ(c * Φ⁻¹((1 + p) / 2)) − 1`` on a vector."""
    return 2.0 * scipy.stats.norm.cdf(c * scipy.stats.norm.ppf((1.0 + p) / 2.0)) - 1.0


def fit_scale_family_correction(rows: list[dict]) -> dict:
    """Fit the 1-parameter Gaussian-scale model + record the empirical anchor.

    Consumes per-fit metric rows shaped like a single row of
    ``scripts/calibration_sweep_v2.py``'s ``aggregate.csv`` — each row maps
    ``"metrics.coverage_<suffix>"`` keys to actual coverages at the
    corresponding nominal level in ``COVERAGE_LEVELS``.

    The model ``actual(p) = 2 * Φ(c * Φ⁻¹((1 + p) / 2)) − 1`` is fit by
    bounded least-squares minimization of the residual sum of squares across
    every ``(nominal, actual)`` pair in the input. Rows missing a coverage
    level have that pair dropped from the fit; ``n_points_fit`` reflects the
    actual number of pairs the optimizer consumed.

    The empirical anchor ``(max_recorded_nominal, max_recorded_actual)`` is
    the largest nominal level in ``COVERAGE_LEVELS`` paired with the
    median of the corresponding ``actual`` values across rows — robust to
    per-fit noise.

    Parameters
    ----------
    rows
        List of per-fit metric dicts. Each dict SHOULD contain
        ``"metrics.coverage_<suffix>"`` keys for one or more levels in
        ``COVERAGE_LEVELS``. Other keys are ignored.

    Returns
    -------
    dict
        JSON-serializable (stdlib ``json``) dict with exactly the keys:

        - ``"c"`` (float): fitted Gaussian-scale parameter.
        - ``"max_recorded_nominal"`` (float): ``max(COVERAGE_LEVELS)``.
        - ``"max_recorded_actual"`` (float): median ``actual`` across rows
          at ``max_recorded_nominal``.
        - ``"fit_method"`` (str): ``"gaussian_scale_lsq"``.
        - ``"n_points_fit"`` (int): number of (nominal, actual) pairs the
          LSQ fit consumed.
    """
    nominals: list[float] = []
    actuals: list[float] = []
    for row in rows:
        for level in COVERAGE_LEVELS:
            key = f"metrics.coverage_{level_suffix(level)}"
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

    # max_recorded_actual: median across rows at the ceiling level (robust
    # to per-fit noise). Rows missing the ceiling level are dropped.
    ceiling_level = max(COVERAGE_LEVELS)
    ceiling_key = f"metrics.coverage_{level_suffix(ceiling_level)}"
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
