"""Serialization / inversion helpers for coverage-correction JSON dicts.

These functions are the library-side home for the R(p) correction operations
that the SBC pipeline (``scripts/fit_sbc_correction.py``) produces and that
the deployment primitive (``pytyche.calibrate.layered.apply_layered_calibration``)
consumes.

The correction JSON schema (matching what ``fit_coverage_correction`` writes):

.. code-block:: json

    {
        "x_thresholds": [0.5, 0.6, ..., 0.999],
        "y_values":     [0.32, 0.40, ..., 0.86]
    }

Both arrays are produced from a fitted ``sklearn.isotonic.IsotonicRegression``.
Internally the regression is fully defined by these breakpoints, so the
prediction and inversion operations are exact ``np.interp`` calls.

The deferred sequential-targeting bridge (see design D8 / open question Q8 in
the ``pytyche-calibration-architecture`` OpenSpec change) will delete the
duplicate isotonic-inversion logic at ``src/pytyche/target/sequential.py:466-490``
in favor of :func:`invert_correction` here.
"""

from __future__ import annotations

import numpy as np


def predict_from_dict(correction: dict, x: np.ndarray) -> np.ndarray:
    """Apply a serialized isotonic correction.

    Parameters
    ----------
    correction
        Dict with ``"x_thresholds"`` and ``"y_values"`` keys (the serialized
        isotonic regression breakpoints).
    x
        Nominal coverage levels at which to evaluate the correction.

    Returns
    -------
    np.ndarray
        Actual coverage values predicted by the correction at ``x``.
    """
    return np.interp(
        x,
        correction["x_thresholds"],
        correction["y_values"],
    )


def invert_correction(
    correction: dict, desired_actual: float | np.ndarray
) -> np.ndarray:
    """Invert a coverage correction: given desired actual, find nominal to request.

    The correction maps nominal → actual (e.g., nominal 0.95 → actual 0.76).
    The inverse maps desired actual → nominal (e.g., desired 0.90 actual →
    request nominal ≈ 0.99).

    Uses the isotonic step function with ``x`` and ``y`` swapped. Since the
    isotonic regression is monotone non-decreasing, the inverse is well-defined
    modulo flat regions (which we collapse to a single point via
    ``np.unique`` deduplication on the y values).

    Parameters
    ----------
    correction
        Dict with ``"x_thresholds"`` and ``"y_values"`` keys.
    desired_actual
        Desired actual coverage level(s) in (0, 1).

    Returns
    -------
    np.ndarray
        Nominal coverage level(s) to request, clipped to ``[0.01, 0.999]``.
    """
    x_thresh = np.asarray(correction["x_thresholds"])
    y_vals = np.asarray(correction["y_values"])

    # Swap axes: now maps actual → nominal.
    # np.interp requires strictly increasing xp, so deduplicate flat y regions.
    _, unique_idx = np.unique(y_vals, return_index=True)
    y_unique = y_vals[unique_idx]
    x_unique = x_thresh[unique_idx]

    result = np.interp(
        np.atleast_1d(desired_actual),
        y_unique,
        x_unique,
    )
    return np.clip(result, 0.01, 0.999)
