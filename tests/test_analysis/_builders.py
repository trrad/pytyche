"""Shared builders for the 6-II analysis-method contract tests.

Hand-constructed posteriors over REAL ``ObservedExperimentData`` with
crafted sample arrays, so every assertion in ``test_policy_tree.py`` and
``test_thompson.py`` is hand-computable (constant draws, countable
winner frequencies).

Pattern notes:

- Visitor DataFrames carry the full ``VISITOR_SCHEMA`` plus feature
  columns (categorical ``device`` / ``region``, numeric ``age``) — the
  builder pattern from ``tests/test_analysis/test_contract_types.py``.
- Every variant receives an IDENTICAL copy of the feature frame, so the
  concatenated visitor rows (variant-list order — the extraction-adapter
  row contract) are the feature frame tiled K times, and per-visitor
  sample arrays are crafted per feature row then tiled with
  :func:`tile_rows`.
- Posterior builders fill the required BCF-result fields with dummies
  (the ``_dummy_value_for_field`` pattern) and override only the fields
  the analysis methods actually consume.
- Sample arrays are float64 so the tests' hand-computed expectations
  (percentiles, means, draw frequencies) are exact.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from pytyche.bcf.config import (
    BinaryBCFResult,
    ContinuousBCFResult,
    HurdleBCFResult,
)
from pytyche.contracts import (
    DiscoveredSegment,
    ObservedExperimentData,
    SegmentRule,
    VariantData,
)

K2_VARIANT_NAMES: tuple[str, ...] = ("control", "treatment")
K3_VARIANT_NAMES: tuple[str, ...] = ("control", "treatment", "treatment_2")


# ---------------------------------------------------------------------------
# Observed-data builders
# ---------------------------------------------------------------------------


def make_visitor_df(variant_name: str, features: pd.DataFrame) -> pd.DataFrame:
    """VISITOR_SCHEMA-conforming DataFrame plus the given feature columns."""
    n = len(features)
    df = pd.DataFrame({
        "visitor_id": [f"{variant_name}_v{i}" for i in range(n)],
        "experiment_id": "exp-l2-6ii",
        "variant": variant_name,
        "converted": np.zeros(n, dtype=bool),
        "revenue": np.zeros(n, dtype=np.float64),
        "orders_count": np.zeros(n, dtype=np.int64),
        "sessions_count": np.ones(n, dtype=np.int64),
    })
    for col in features.columns:
        df[col] = features[col].to_numpy()
    return df


def make_observed(
    features: pd.DataFrame,
    variant_names: Sequence[str],
    metric: str = "revenue_per_visitor",
) -> ObservedExperimentData:
    """ObservedExperimentData where every variant gets a copy of *features*."""
    variants = [
        VariantData(
            name=name,
            visitors=make_visitor_df(name, features),
            n_visitors=len(features),
            n_conversions=0,
            total_revenue=0.0,
        )
        for name in variant_names
    ]
    return ObservedExperimentData(
        experiment_id="exp-l2-6ii",
        metric=metric,
        variants=variants,
    )


def concat_visitors(observed: ObservedExperimentData) -> pd.DataFrame:
    """The extraction-adapter row order: variant-list concat."""
    return pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )


def tile_rows(per_feature_row: np.ndarray, k: int) -> np.ndarray:
    """Tile a feature-frame-aligned array along axis 0, once per variant.

    Because every variant carries an identical feature frame, the
    concatenated visitor rows are the feature frame repeated K times —
    this keeps crafted per-visitor sample arrays aligned with them.
    """
    reps = (k,) + (1,) * (per_feature_row.ndim - 1)
    return np.tile(per_feature_row, reps)


# ---------------------------------------------------------------------------
# Posterior builders (dummy required fields + crafted sample arrays)
# ---------------------------------------------------------------------------


def _dummy_value_for_field(f: dataclasses.Field) -> object:  # type: ignore[type-arg]
    """Return a plausible dummy value for a required BCF-result field."""
    type_str = str(f.type)
    if "ndarray" in type_str:
        return np.zeros((4, 8), dtype=np.float64)
    if type_str == "float":
        return 0.0
    if type_str == "int":
        return 1
    if type_str == "bool":
        return False
    return None


def _required_dummy_kwargs(result_cls: type) -> dict[str, Any]:
    return {
        f.name: _dummy_value_for_field(f)
        for f in dataclasses.fields(result_cls)
        if f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    }


def make_hurdle_posterior(
    observed: ObservedExperimentData | None,
    rpv_cate_samples: np.ndarray,
    *,
    pooling: str = "joint",
) -> HurdleBCFResult:
    """HurdleBCFResult carrying crafted ``rpv_cate_samples``.

    ``rpv_cate_samples`` is ``(n, S)`` at K=2 or ``(n, S, K-1)`` at K>=3,
    with n aligned to the concatenated visitor rows of *observed*.
    """
    kwargs = _required_dummy_kwargs(HurdleBCFResult)
    s_total = rpv_cate_samples.shape[1]
    kwargs.update(
        rpv_cate_samples=rpv_cate_samples,
        tau0_samples=np.ones(s_total, dtype=np.float64),
        pooling=pooling,
    )
    return HurdleBCFResult(**kwargs, observed=observed)


def make_continuous_posterior(
    observed: ObservedExperimentData | None,
    tau_samples: np.ndarray,
    *,
    y_std: float = 1.0,
) -> ContinuousBCFResult:
    """ContinuousBCFResult with crafted standardized ``tau_samples``."""
    n, s_total = tau_samples.shape
    kwargs = _required_dummy_kwargs(ContinuousBCFResult)
    kwargs.update(
        mu_samples=np.zeros((n, s_total), dtype=np.float64),
        tau_samples=tau_samples,
        sigma2_samples=np.ones(s_total, dtype=np.float64),
        y_bar=0.0,
        y_std=y_std,
    )
    return ContinuousBCFResult(**kwargs, observed=observed)


def make_binary_posterior(
    observed: ObservedExperimentData | None,
    tau_samples: np.ndarray,
    *,
    mu_samples: np.ndarray | None = None,
) -> BinaryBCFResult:
    """BinaryBCFResult with crafted probit-scale ``tau_samples``."""
    n, s_total = tau_samples.shape
    if mu_samples is None:
        mu_samples = np.zeros((n, s_total), dtype=np.float64)
    kwargs = _required_dummy_kwargs(BinaryBCFResult)
    kwargs.update(mu_samples=mu_samples, tau_samples=tau_samples)
    return BinaryBCFResult(**kwargs, observed=observed)


# ---------------------------------------------------------------------------
# Canonical crafted posteriors
# ---------------------------------------------------------------------------

#: K=2 device posterior — per-variant feature frame (m=20).
DEVICE_PATTERN: list[str] = ["mobile"] * 10 + ["desktop"] * 5 + ["tablet"] * 5

K2_S: int = 16
#: Tiny symmetric per-draw offsets — keeps mobile draws strictly positive
#: and non-mobile draws strictly negative while giving the gate CI width.
K2_DRAW_OFFSETS: np.ndarray = np.linspace(-0.01, 0.01, K2_S)
K2_MOBILE_EFFECT: float = 0.5
K2_OTHER_EFFECT: float = -0.5


def device_features() -> pd.DataFrame:
    return pd.DataFrame({"device": DEVICE_PATTERN})


def k2_device_cate() -> np.ndarray:
    """(n, S) contrast draws: mobile rows +0.5±offsets, others -0.5±offsets."""
    is_mobile = np.array(DEVICE_PATTERN) == "mobile"
    base = np.where(is_mobile[:, None], K2_MOBILE_EFFECT, K2_OTHER_EFFECT)
    per_row = base + K2_DRAW_OFFSETS[None, :]
    return tile_rows(per_row, len(K2_VARIANT_NAMES))


def make_k2_device_posterior() -> HurdleBCFResult:
    observed = make_observed(device_features(), K2_VARIANT_NAMES)
    return make_hurdle_posterior(observed, k2_device_cate())


#: K=3 region posterior — the spec's groups a/b/c with constant contrast
#: vectors (l2-analysis-primitives, "policy-tree labels at K = 3" scenario).
REGION_PATTERN: list[str] = ["a"] * 8 + ["b"] * 8 + ["c"] * 8

K3_S: int = 12
K3_GROUP_CONTRASTS: dict[str, tuple[float, float]] = {
    "a": (-0.3, -0.1),  # control wins (both contrasts non-positive)
    "b": (0.5, 0.2),    # arm 1 wins
    "c": (0.1, 0.4),    # arm 2 wins
}


def region_features() -> pd.DataFrame:
    return pd.DataFrame({"region": REGION_PATTERN})


def k3_region_cate() -> np.ndarray:
    """(n, S, 2) contrast draws, constant per group across draws."""
    base = np.array(
        [K3_GROUP_CONTRASTS[g] for g in REGION_PATTERN], dtype=np.float64
    )  # (m, 2)
    per_row = np.broadcast_to(
        base[:, None, :], (len(REGION_PATTERN), K3_S, 2)
    ).copy()
    return tile_rows(per_row, len(K3_VARIANT_NAMES))


def make_k3_region_posterior() -> HurdleBCFResult:
    observed = make_observed(region_features(), K3_VARIANT_NAMES)
    return make_hurdle_posterior(observed, k3_region_cate())


#: Homogeneous K=2 posterior — every visitor shares one constant CATE.
def make_homogeneous_k2_posterior(effect: float = 0.5) -> HurdleBCFResult:
    features = pd.DataFrame(
        {"device": ["mobile"] * 4 + ["desktop"] * 3 + ["tablet"] * 3}
    )
    observed = make_observed(features, K2_VARIANT_NAMES)
    n = len(features) * len(K2_VARIANT_NAMES)
    cate = np.full((n, 8), effect, dtype=np.float64)
    return make_hurdle_posterior(observed, cate)


#: K=3 posterior where ALL visitors share the same per-draw contrast
#: vectors — segment-level draw winners are then hand-countable.
_K3_WINNER_CONTRASTS: dict[int, tuple[float, float]] = {
    0: (-0.2, -0.1),  # control wins the draw (both non-positive)
    1: (0.5, 0.1),    # arm 1 wins the draw
    2: (0.1, 0.4),    # arm 2 wins the draw
}


def k3_draw_contrasts(winners: Sequence[int]) -> np.ndarray:
    """(S, 2) per-draw contrast vectors with the given per-draw best arm."""
    return np.array(
        [_K3_WINNER_CONTRASTS[w] for w in winners], dtype=np.float64
    )


def make_uniform_k3_posterior(winners: Sequence[int]) -> HurdleBCFResult:
    """K=3 posterior; every visitor carries ``k3_draw_contrasts(winners)``."""
    features = pd.DataFrame({"region": ["a", "b", "c"] * 4})
    observed = make_observed(features, K3_VARIANT_NAMES)
    contrasts = k3_draw_contrasts(winners)  # (S, 2)
    n = len(features) * len(K3_VARIANT_NAMES)
    cate = np.broadcast_to(contrasts, (n, *contrasts.shape)).copy()
    return make_hurdle_posterior(observed, cate)


#: Numeric-feature posterior — CATE flips at age > 40.
AGE_VALUES: np.ndarray = np.concatenate(
    [np.arange(20.0, 40.0, 2.0), np.arange(42.0, 62.0, 2.0)]
)  # 10 below 40, 10 above; straddling values are 38 and 42


def make_age_posterior() -> HurdleBCFResult:
    features = pd.DataFrame({"age": AGE_VALUES})
    observed = make_observed(features, K2_VARIANT_NAMES)
    base = np.where(AGE_VALUES > 40.0, 0.5, -0.5)
    per_row = base[:, None] + K2_DRAW_OFFSETS[None, :]
    cate = tile_rows(per_row, len(K2_VARIANT_NAMES))
    return make_hurdle_posterior(observed, cate)


#: Rare-group posterior — a 5% group with opposite-sign CATE.
RARE_PATTERN: list[str] = ["special"] * 2 + ["common"] * 38


def make_rare_group_posterior() -> HurdleBCFResult:
    features = pd.DataFrame({"device": RARE_PATTERN})
    observed = make_observed(features, K2_VARIANT_NAMES)
    base = np.where(np.array(RARE_PATTERN) == "special", 0.5, -0.5)
    per_row = base[:, None] + K2_DRAW_OFFSETS[None, :]
    cate = tile_rows(per_row, len(K2_VARIANT_NAMES))
    return make_hurdle_posterior(observed, cate)


# ---------------------------------------------------------------------------
# DiscoveredSegment builder (for thompson_allocation inputs)
# ---------------------------------------------------------------------------


def make_segment(
    seg_id: int,
    rule: SegmentRule,
    arm_names: Sequence[str],
) -> DiscoveredSegment:
    """A valid DiscoveredSegment to pass INTO thompson_allocation.

    Only ``id`` and ``rule`` are consumed by the allocation; the
    remaining fields just need to satisfy the contracts validator.
    """
    probabilities = dict.fromkeys(arm_names, 0.0)
    probabilities[arm_names[0]] = 1.0
    return DiscoveredSegment(
        id=seg_id,
        rule=rule,
        gate_estimate=0.0,
        gate_ci=(0.0, 0.0),
        population_share=1.0,
        stability_score=float("nan"),
        arm_best_probabilities=probabilities,
    )
