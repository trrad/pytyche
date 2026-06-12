"""Shared builders for the SequentialExperiment (§7) contract suites.

The fast-tier suite replaces ``SequentialExperiment._fit_round`` — the
documented test seam ``(self, cumulative, round_idx) -> AnalysisResult`` —
with :func:`fake_fit_round`, which builds a hand-crafted posterior FROM the
loop's actual cumulative data, so every row-count and alignment invariant
the loop maintains is exercised for real; only the MCMC is skipped.

The CATE pattern is a deterministic function of the revenue column
(``cate_i = 0.1 * revenue_i``), and :func:`make_truth_for` derives truth
arrays from the same function — so ``evaluate_against_truth`` returns
``cate_rmse == 0`` exactly when the loop's cumulative re-alignment
(variant-major across rounds) is correct, and a strictly positive value
under any mis-ordering.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from pytyche.contracts import (
    AlignedVisitorArray,
    CalibrationTruth,
    MetricFamily,
    ObservedExperimentData,
    VariantData,
)
from tests.test_analysis._builders import make_hurdle_posterior

#: Draws per crafted posterior.
S = 8

#: The CATE pattern both the fake posterior and the truth derive from.
CATE_SCALE = 0.1

K2_NAMES = ("control", "treatment")
K3_NAMES = ("control", "treatment_1", "treatment_2")


def _cate_pattern(revenue: np.ndarray) -> np.ndarray:
    return CATE_SCALE * revenue


def make_round_data(
    round_idx: int,
    *,
    n_per_variant: int,
    variant_names: tuple[str, ...] = K2_NAMES,
    cell_pattern: tuple[str, ...] = ("control", "explore"),
    include_cell_column: bool = True,
    experiment_id: str = "exp-seq-7",
    metric: str = "revenue_per_visitor",
) -> ObservedExperimentData:
    """One round's observed data with distinct, position-coded revenues.

    Revenue for row *i* of variant *j* in round *r* is
    ``100*r + 10*j + i + 1`` — every row in a multi-round, multi-variant
    experiment carries a unique value, so any cumulative mis-ordering
    shifts empirical means and the truth pairing detectably.
    """
    variants = []
    for j, name in enumerate(variant_names):
        n = n_per_variant
        revenue = 100.0 * round_idx + 10.0 * j + np.arange(n) + 1.0
        df = pd.DataFrame(
            {
                "visitor_id": [f"r{round_idx}_{name}_v{i}" for i in range(n)],
                "experiment_id": experiment_id,
                "variant": name,
                "converted": np.ones(n, dtype=bool),
                "revenue": revenue,
                "orders_count": np.ones(n, dtype=np.int64),
                "sessions_count": np.ones(n, dtype=np.int64),
                "age": np.linspace(20.0, 60.0, n),
            }
        )
        if include_cell_column:
            df["cell"] = np.resize(np.array(cell_pattern, dtype=object), n)
        variants.append(
            VariantData(
                name=name,
                visitors=df,
                n_visitors=n,
                n_conversions=n,
                total_revenue=float(revenue.sum()),
            )
        )
    return ObservedExperimentData(
        experiment_id=experiment_id, metric=metric, variants=variants
    )


def make_truth_for(observed: ObservedExperimentData) -> CalibrationTruth:
    """K=2 truth whose arrays follow the round's own revenue pattern.

    Aligned with the ROUND's concatenated rows (variant-list order) — the
    loop is responsible for re-aligning per-round truths to the cumulative
    row order before ``evaluate_against_truth``.
    """
    revenue = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )["revenue"].to_numpy(dtype=np.float64)
    cate = _cate_pattern(revenue)
    n = len(revenue)

    def aligned(values: np.ndarray) -> AlignedVisitorArray:
        return AlignedVisitorArray(values=values, n_visitors=n)

    return CalibrationTruth(
        effect=float(cate.mean()),
        metric_id=observed.metric,
        metric_family=MetricFamily.HURDLE_REAL,
        effect_components={"conv_effect": 0.0, "aov_effect": float(cate.mean())},
        cate_per_visitor=aligned(cate),
        conv_cate_per_visitor=aligned(np.zeros_like(revenue)),
        aov_cate_per_visitor=aligned(cate.copy()),
        p0_per_visitor=aligned(np.ones_like(revenue)),
        p1_per_visitor=aligned(np.ones_like(revenue)),
        m0_per_visitor=aligned(revenue.copy()),
        m1_per_visitor=aligned(revenue + cate),
    )


def fake_fit_round(self, cumulative: ObservedExperimentData, round_idx: int):
    """Drop-in for the ``SequentialExperiment._fit_round`` test seam.

    Builds a crafted posterior FROM the cumulative data the loop hands in
    (n always matches; the cell/level arrays follow the revenue pattern)
    and runs the real ``analyze`` on it. K is taken from the variant count:
    K=2 posteriors carry the channel arrays (``p0/p1 × sev0/sev1``), K>=3
    posteriors carry 3-D ``p_samples``/``sev_samples`` — each shape is what
    the corresponding real fit produces.
    """
    revenue = pd.concat(
        [v.visitors for v in cumulative.variants], ignore_index=True
    )["revenue"].to_numpy(dtype=np.float64)
    n = len(revenue)
    k = len(cumulative.variants)
    if k == 2:
        pattern = _cate_pattern(revenue)
        # Symmetric draw offsets, scaled past the pattern's magnitude:
        # the per-visitor point estimate stays exactly `pattern` (mean
        # zero), while per-draw signs flip — probability_positive sits
        # near 0.5, so the default graduation rule never fires on this
        # data and bounded run_to_completion scenarios complete.
        offsets = np.linspace(-3.0, 3.0, S) * max(float(pattern.mean()), 1.0)
        cate = pattern[:, None] + offsets[None, :]
        posterior = make_hurdle_posterior(cumulative, cate)
        level = np.tile(revenue[:, None], (1, S))
        posterior = dataclasses.replace(
            posterior,
            p0_samples=np.ones((n, S), dtype=np.float64),
            p1_samples=np.ones((n, S), dtype=np.float64),
            sev0_samples=level,
            sev1_samples=level + np.tile(
                _cate_pattern(revenue)[:, None], (1, S)
            ),
        )
    else:
        # Constant contrasts concentrating the Thompson draw on arm 1:
        # +0.5 for treatment_1, -0.5 for treatment_2 — arm 2 starves at
        # the clip floor and drops after sustained rounds.
        contrasts = np.broadcast_to(
            np.array([0.5, -0.5] + [0.0] * (k - 3), dtype=np.float64),
            (n, S, k - 1),
        ).copy()
        posterior = make_hurdle_posterior(cumulative, contrasts)
        sev = np.tile(revenue[:, None, None], (1, S, k)).astype(np.float64)
        sev[:, :, 1] += 0.5
        if k >= 3:
            sev[:, :, 2] -= 0.5
        posterior = dataclasses.replace(
            posterior,
            p_samples=np.ones((n, S, k), dtype=np.float64),
            sev_samples=sev,
        )
    return posterior.analyze(bootstrap_seed=0)


class RecordingGenerator:
    """Generator-contract callable over pre-built rounds; records calls.

    ``rounds`` is a list of ``(observed, truth | None)`` tuples, indexed
    by round. Every invocation is appended to ``calls`` as
    ``(round_idx, plan)``.
    """

    def __init__(self, rounds):
        self.rounds = rounds
        self.calls = []

    def __call__(self, round_idx, plan):
        self.calls.append((round_idx, plan))
        return self.rounds[round_idx]


def k2_rounds(
    n_rounds: int,
    *,
    n_per_variant: int = 6,
    sim: bool = False,
    round_sizes: list[int] | None = None,
) -> list[tuple[ObservedExperimentData, CalibrationTruth | None]]:
    """Pre-built K=2 rounds: round 0 ships control/explore cells, later
    rounds the engine's control/explore/optimized triple."""
    rounds = []
    for r in range(n_rounds):
        pattern = (
            ("control", "explore")
            if r == 0
            else ("control", "explore", "optimized")
        )
        n = round_sizes[r] if round_sizes is not None else n_per_variant
        data = make_round_data(r, n_per_variant=n, cell_pattern=pattern)
        rounds.append((data, make_truth_for(data) if sim else None))
    return rounds
