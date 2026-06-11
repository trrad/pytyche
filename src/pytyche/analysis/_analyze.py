"""The canonical analysis assembly: ``posterior.analyze()``.

Composes the shipped primitives into one :class:`~pytyche.contracts.AnalysisResult`:
per-treatment :class:`~pytyche.contracts.Comparison` summaries (with the
conversion/severity :class:`~pytyche.contracts.Decomposition` for hurdle
posteriors), the embedded policy-tree segmentation, the global
:class:`~pytyche.contracts.RecommendationSummary` for the best challenger,
and the posterior-mean per-visitor CATEs.  Keyword arguments are the
embedded policy tree's hyperparameters — hypothesis-declared segmentation
is NOT an L2 ``analyze`` parameter (declared segments are analyzed
compositionally via ``recommendation_summary(treatment, segment=...)`` /
``thompson_allocation(segments=[...])``; the PM-facing convenience ships
with the L1 surface).
"""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np

from pytyche.analysis._contrasts import (
    AnyBCFResult,
    contrast_samples,
    require_observed,
)
from pytyche.analysis._intervals import credible_interval_80
from pytyche.analysis._policy_tree import fit_policy_tree
from pytyche.analysis._recommendation import recommendation_summary
from pytyche.bcf.config import HurdleBCFResult
from pytyche.contracts import (
    AnalysisResult,
    ChannelLift,
    Comparison,
    Decomposition,
)


def _global_channel_draws(
    posterior: AnyBCFResult, n_contrasts: int
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Per-contrast global (conversion, severity) draw vectors, or None.

    Hurdle posteriors decompose into the conversion and severity channels;
    the per-draw GLOBAL channel contrasts are the visitor-mean of the
    channel sample arrays.  Returns ``None`` (without warning) for
    binary/continuous posteriors — no decomposition exists — and ``None``
    WITH a ``UserWarning`` for hurdle posteriors fit with the explicit
    ``retain_channel_samples=False`` opt-out.
    """
    if not isinstance(posterior, HurdleBCFResult):
        return None
    if n_contrasts == 1 and posterior.p0_samples is not None:
        p0 = np.asarray(posterior.p0_samples, dtype=float)
        p1 = np.asarray(posterior.p1_samples, dtype=float)
        sev0 = np.asarray(posterior.sev0_samples, dtype=float)
        sev1 = np.asarray(posterior.sev1_samples, dtype=float)
        return [((p1 - p0).mean(axis=0), (sev1 - sev0).mean(axis=0))]
    if posterior.p_samples is not None and posterior.sev_samples is not None:
        p = np.asarray(posterior.p_samples, dtype=float)  # (n, S, K)
        sev = np.asarray(posterior.sev_samples, dtype=float)
        return [
            (
                (p[:, :, j + 1] - p[:, :, 0]).mean(axis=0),
                (sev[:, :, j + 1] - sev[:, :, 0]).mean(axis=0),
            )
            for j in range(n_contrasts)
        ]
    warnings.warn(
        "analyze: this hurdle posterior carries no per-draw channel "
        "arrays (fit with retain_channel_samples=False), so "
        "Comparison.decomposition is None. Refit with "
        "retain_channel_samples=True (the default) for the "
        "conversion/severity decomposition.",
        UserWarning,
        stacklevel=3,
    )
    return None


def analyze(
    posterior: AnyBCFResult,
    *,
    max_depth: int = 3,
    min_segment_share: float = 0.10,
    n_bootstrap: int = 50,
    bootstrap_seed: int = 0,
) -> AnalysisResult:
    """Assemble the canonical analysis output for a posterior.

    Args:
        posterior: One of the three posterior result types, carrying
            observed data (raises otherwise).
        max_depth: Embedded policy tree depth (forwarded).
        min_segment_share: Minimum per-leaf population share (forwarded).
        n_bootstrap: Stability bootstrap count (forwarded; ``0`` skips
            stability with a ``UserWarning``).
        bootstrap_seed: Stability bootstrap seed (forwarded).

    Returns:
        :class:`~pytyche.contracts.AnalysisResult` — the SUMMARY surface;
        anything needing posterior samples goes through
        ``analysis.posterior``.

    Raises:
        ValueError: When ``posterior.observed`` is ``None``.
        TypeError: When *posterior* is not an accepted result type.
    """
    observed = require_observed(posterior)
    contrasts = contrast_samples(posterior)  # (n, S, K-1)
    treatment_names = observed.treatment_names
    n_contrasts = contrasts.shape[2]
    global_draws = contrasts.mean(axis=0)  # (S, K-1)

    channel_draws = _global_channel_draws(posterior, n_contrasts)
    comparisons: list[Comparison] = []
    for j, name in enumerate(treatment_names):
        draws = global_draws[:, j]
        decomposition = None
        if channel_draws is not None:
            conversion, severity = channel_draws[j]
            decomposition = Decomposition(
                conversion_lift=ChannelLift(
                    point_estimate=float(conversion.mean()),
                    ci=credible_interval_80(
                        conversion, posterior.calibration
                    ),
                ),
                severity_lift=ChannelLift(
                    point_estimate=float(severity.mean()),
                    ci=credible_interval_80(severity, posterior.calibration),
                ),
            )
        comparisons.append(
            Comparison(
                treatment=name,
                probability_positive=float((draws > 0).mean()),
                lift_estimate=float(draws.mean()),
                lift_ci=credible_interval_80(draws, posterior.calibration),
                decomposition=decomposition,
            )
        )

    tree = fit_policy_tree(
        posterior,
        max_depth=max_depth,
        min_segment_share=min_segment_share,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    best_challenger = treatment_names[
        int(np.argmax(global_draws.mean(axis=0)))
    ]
    recommendation = recommendation_summary(posterior, best_challenger)

    cate_per_visitor = contrasts.mean(axis=1)  # (n, K-1)
    if cate_per_visitor.shape[1] == 1:
        cate_per_visitor = cate_per_visitor[:, 0]

    return AnalysisResult(
        experiment_id=observed.experiment_id,
        metric=observed.metric,
        comparisons=comparisons,
        segments=tree.segments,
        recommendation=recommendation,
        cate_per_visitor=cate_per_visitor,
        analyzed_at=datetime.now(),
        posterior=posterior,
    )
