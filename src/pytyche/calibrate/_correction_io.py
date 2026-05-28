"""Inversion helper for serialized R(p) coverage-correction dicts."""

from __future__ import annotations

import numpy as np


def invert_correction(
    correction: dict, desired_actual: float | np.ndarray
) -> np.ndarray:
    """Invert a coverage correction: given desired actual, find nominal to request.

    The correction maps nominal → actual (e.g., nominal 0.95 → actual 0.76).
    The inverse maps desired actual → nominal (e.g., desired 0.90 actual →
    request nominal ≈ 0.99).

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
