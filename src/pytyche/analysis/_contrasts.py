"""Shared analysis-primitive helpers: contrasts, observed guard, best-arm rule.

Every L2 analysis method reduces a posterior to per-visitor treatment
contrasts before doing anything else.  This module owns that reduction —
:func:`contrast_samples` maps each of the three posterior result types to one
canonical metric-native contrast tensor — plus the two helpers every analysis
method shares: :func:`require_observed` (the observed-data guard) and the
single best-arm rule (:func:`best_arm` / :func:`best_arms`) pinned by the
``l2-analysis-primitives`` spec ("K >= 3 analysis primitives share one
best-arm rule").
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from pytyche.bcf.config import (
    BinaryBCFResult,
    ContinuousBCFResult,
    HurdleBCFResult,
)
from pytyche.contracts import ObservedExperimentData

#: The three posterior result types the analysis primitives accept.
AnyBCFResult = HurdleBCFResult | ContinuousBCFResult | BinaryBCFResult


def contrast_samples(posterior: AnyBCFResult) -> np.ndarray:
    """Metric-native per-visitor contrast tensor, always ``(n, S, K - 1)``.

    Contrast ``j`` is treatment ``j + 1`` vs control.  Each posterior type
    maps to its metric-native scale:

    - ``HurdleBCFResult``: ``rpv_cate_samples`` verbatim (already
      revenue-per-visitor scale); the K=2 ``(n, S)`` shape is reshaped to
      ``(n, S, 1)``, the K>=3 ``(n, S, K-1)`` shape passes through.
    - ``ContinuousBCFResult``: ``tau_samples * y_std`` (tau is standardized;
      destandardize back to outcome units) -> ``(n, S, 1)``.
    - ``BinaryBCFResult``: ``norm.cdf(mu + 0.5 * tau) - norm.cdf(mu - 0.5 *
      tau)`` (probability-scale CATE; the ``+/-0.5`` offsets are the adaptive
      basis convention in ``pytyche.bcf.preprocess._compute_basis``) ->
      ``(n, S, 1)``.

    Args:
        posterior: One of the three posterior result types.

    Returns:
        Float array of shape ``(n, S, K - 1)``, metric-native scale.

    Raises:
        TypeError: When *posterior* is not one of the accepted types.
    """
    if isinstance(posterior, HurdleBCFResult):
        samples = np.asarray(posterior.rpv_cate_samples)
        if samples.ndim == 2:
            return samples[:, :, None]
        return samples
    if isinstance(posterior, ContinuousBCFResult):
        tau = np.asarray(posterior.tau_samples) * posterior.y_std
        return tau[:, :, None]
    if isinstance(posterior, BinaryBCFResult):
        mu = np.asarray(posterior.mu_samples)
        tau = np.asarray(posterior.tau_samples)
        cate = np.asarray(
            norm.cdf(mu + 0.5 * tau) - norm.cdf(mu - 0.5 * tau)
        )
        return cate[:, :, None]
    raise TypeError(
        "contrast_samples accepts HurdleBCFResult, ContinuousBCFResult, or "
        f"BinaryBCFResult; got {type(posterior).__name__}"
    )


def require_observed(posterior: AnyBCFResult) -> ObservedExperimentData:
    """Return ``posterior.observed``, raising when it is ``None``.

    The shared guard for every analysis method: private raw-array helpers
    construct posteriors without observed data, and those posteriors cannot
    be analyzed (no visitor rows to route rules over).

    Args:
        posterior: One of the three posterior result types.

    Returns:
        The non-``None`` ``ObservedExperimentData`` stashed on the posterior.

    Raises:
        ValueError: When ``posterior.observed`` is ``None``.
    """
    observed = posterior.observed
    if observed is None:
        raise ValueError(
            "posterior carries no observed data (observed is None). Analysis "
            "methods require a posterior produced by a public fit entry "
            "point, which stashes the ObservedExperimentData on the result."
        )
    return observed


def best_arm(delta: np.ndarray) -> int:
    """The shared best-arm rule for one contrast vector ``delta in R^{K-1}``.

    ``best_arm(delta) = 0`` (control) if ``max_j delta_j <= 0``, else
    ``argmax_j delta_j + 1``.  At K = 2 this reduces to the binary
    ``delta > 0`` decision.

    Args:
        delta: Contrast vector of shape ``(K - 1,)``.

    Returns:
        Best arm index in ``[0, K)``; 0 is control.
    """
    delta = np.asarray(delta)
    if float(delta.max()) <= 0.0:
        return 0
    return int(np.argmax(delta)) + 1


def best_arms(deltas: np.ndarray) -> np.ndarray:
    """Vectorized :func:`best_arm` over the last axis.

    Args:
        deltas: Contrast array of shape ``(..., K - 1)``.

    Returns:
        Integer array of shape ``(...,)`` of best-arm indices in ``[0, K)``;
        0 is control (chosen when every contrast is non-positive).
    """
    deltas = np.asarray(deltas)
    winners = np.argmax(deltas, axis=-1) + 1
    control_wins = deltas.max(axis=-1) <= 0.0
    return np.where(control_wins, 0, winners)
