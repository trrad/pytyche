"""Credible intervals, calibration-aware.

The ONE code path every interval-producing summary uses (``Comparison.lift_ci``,
``ChannelLift.ci``, ``DiscoveredSegment.gate_ci``).  The library-wide summary
convention is 80% coverage — the ``coverage`` parameter defaults to it and
call sites on the L2 summary surface do not override it.  Uncalibrated
posteriors read the raw symmetric percentiles; posteriors carrying an attached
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


def credible_interval(
    draws: np.ndarray,
    calibration: Calibration | None,
    *,
    coverage: float = _COVERAGE,
) -> tuple[float, float]:
    """The central credible interval of a 1-D draw vector.

    Args:
        draws: Posterior draw vector, shape ``(S,)``.
        calibration: The posterior's attached artifact, or ``None``.
            ``None`` reads the raw symmetric percentiles; an artifact
            remaps the quantile levels through its fitted coverage
            correction at the requested coverage (the v0.2 interval-only
            correction scope).
        coverage: Central coverage level. Defaults to the library-wide
            80% summary convention; L2 summary call sites do not
            override it.

    Returns:
        ``(lower, upper)`` floats.
    """
    lower_pct = (1.0 - coverage) / 2.0 * 100.0
    if calibration is None:
        return (
            float(np.percentile(draws, lower_pct)),
            float(np.percentile(draws, 100.0 - lower_pct)),
        )
    intervals = apply_layered_calibration(
        _OnePointDraws(np.asarray(draws)[None, :]),
        calibration.correction,
        desired_coverage=coverage,
    )
    return (float(intervals.lower[0]), float(intervals.upper[0]))
