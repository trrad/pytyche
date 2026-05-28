"""Inversion helper for R(p) isotonic coverage corrections."""

from __future__ import annotations

import numpy as np


def invert_correction(
    x_thresholds: np.ndarray,
    y_values: np.ndarray,
    desired_actual: float | np.ndarray,
) -> np.ndarray:
    """Invert a monotone isotonic correction: desired actual → nominal to request.

    The correction maps nominal → actual (e.g., nominal 0.95 → actual 0.76).
    The inverse maps desired actual → nominal (e.g., desired 0.90 actual →
    request nominal ≈ 0.99).

    Parameters
    ----------
    x_thresholds
        Nominal-coverage breakpoints from the isotonic fit (monotone non-decreasing).
    y_values
        Actual-coverage values at each breakpoint (monotone non-decreasing).
    desired_actual
        Desired actual coverage level(s) in (0, 1).

    Returns
    -------
    np.ndarray
        Nominal coverage level(s) to request, clipped to ``[0.01, 0.999]``.
    """
    x_thresh = np.asarray(x_thresholds)
    y_vals = np.asarray(y_values)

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
