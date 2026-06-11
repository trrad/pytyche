"""Credible intervals at the pinned 80% convention, calibration-aware.

The ONE code path every interval-producing summary uses (``Comparison.lift_ci``,
``ChannelLift.ci``, ``DiscoveredSegment.gate_ci``).  Uncalibrated posteriors
read the raw 10th/90th percentiles; posteriors carrying an attached
:class:`~pytyche.calibrate.artifact.Calibration` route through the fitted
layered remap (:func:`pytyche.calibrate.layered.apply_layered_calibration`)
via a single-test-point ``(1, S)`` adapter — the correction logic is never
reimplemented here.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from pytyche.calibrate.artifact import Calibration
from pytyche.calibrate.layered import apply_layered_calibration

#: The pinned credible-interval convention for the L2 summary surface.
_COVERAGE = 0.80


@dataclasses.dataclass
class _OnePointDraws:
    """``(1, S)`` adapter satisfying ``apply_layered_calibration``'s
    ``_HasCateDraws`` protocol for a single draw vector.

    Not frozen: the protocol declares ``rpv_cate_samples`` as a writable
    attribute, and a frozen dataclass's read-only field fails the
    structural match.
    """

    rpv_cate_samples: np.ndarray


def credible_interval_80(
    draws: np.ndarray, calibration: Calibration | None
) -> tuple[float, float]:
    """The 80% credible interval of a 1-D draw vector.

    Args:
        draws: Posterior draw vector, shape ``(S,)``.
        calibration: The posterior's attached artifact, or ``None``.
            ``None`` reads the raw ``(10th, 90th)`` percentiles; an
            artifact remaps the quantile levels through its fitted
            coverage correction at desired coverage 0.80 (the v0.2
            interval-only correction scope).

    Returns:
        ``(lower, upper)`` floats.
    """
    if calibration is None:
        return (
            float(np.percentile(draws, 10)),
            float(np.percentile(draws, 90)),
        )
    intervals = apply_layered_calibration(
        _OnePointDraws(np.asarray(draws)[None, :]),
        calibration.correction,
        desired_coverage=_COVERAGE,
    )
    return (float(intervals.lower[0]), float(intervals.upper[0]))
