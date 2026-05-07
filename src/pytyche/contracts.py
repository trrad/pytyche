"""
Typed dataclass contracts for pytyche analysis pipeline.

These dataclasses are the data contracts between analysis stages.
They enable testing, type-checking, and future library extraction.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from arviz import InferenceData


class CausalGateError(Exception):
    """Raised when causally valid pre-experiment data is unavailable."""


@dataclasses.dataclass
class BetaPrior:
    """Prior distribution parameters for a Beta-distributed conversion rate."""

    a: float
    b: float


@dataclasses.dataclass
class RevenuePrior:
    """Prior distribution parameters for the revenue model (mixture model)."""

    psi_a: float
    psi_b: float
    mu_mean: float
    mu_sd: float
    sigma_sd: float


@dataclasses.dataclass
class VariantData:
    """Per-visitor observations for a single experiment variant."""

    name: str
    visitors: pd.DataFrame
    n_visitors: int
    n_conversions: int
    total_revenue: float


@dataclasses.dataclass
class ExperimentData:
    """Input data for a single experiment analysis run."""

    experiment_id: str
    metric: str
    variants: list[VariantData]
    ground_truth: dict[str, Any] | None = None


@dataclasses.dataclass
class ComparisonResult:
    """Posterior comparison between two variants."""

    variant_a: str
    variant_b: str
    method: str  # "compare_to_control" or "best_of_rest"
    probability_positive: float
    probability_better: float
    probability_harmful: float
    expected_loss_a: float
    expected_loss_b: float
    expected_loss_samples_a: np.ndarray
    expected_loss_samples_b: np.ndarray
    lift_ci_low: float
    lift_ci_high: float
    lift_pct_samples: np.ndarray
    lift_dollar_samples: np.ndarray
    lift_ci_level: float = 0.80


@dataclasses.dataclass
class SegmentResult:
    """Heterogeneous treatment effect for a discovered segment."""

    description: str
    feature_rules: dict[str, Any]
    gate_estimate: float
    gate_ci_low: float
    gate_ci_high: float
    segment_size: int
    segment_pct: float
    stability_score: float | None = None
    sql_condition: str | None = None
    experiment_id: str | None = None


@dataclasses.dataclass
class MonitoringRecommendation:
    """Monitoring decision with supporting evidence."""

    recommendation: str  # "ship", "stop", or "continue"
    expected_loss_control: float
    expected_loss_treatment: float
    probability_positive: float
    probability_better: float
    probability_harmful: float
    thresholds: dict[str, float]


@dataclasses.dataclass
class DecompositionSamples:
    """Posterior samples for frequency and severity lift components (revenue metrics)."""

    frequency_lift_samples: np.ndarray
    severity_lift_samples: np.ndarray


@dataclasses.dataclass
class SegmentComparison:
    """Segment metadata paired with its full Bayesian posterior comparison."""

    segment: SegmentResult
    comparison: ComparisonResult
    decomposition: DecompositionSamples | None = None
    cate_distribution: np.ndarray | None = None


@dataclasses.dataclass
class ExperimentReport:
    """Complete experiment analysis results, ready for reporting."""

    experiment_id: str
    metric: str
    analyzed_at: datetime
    overall: list[ComparisonResult]
    segments: list[SegmentComparison]
    monitoring: MonitoringRecommendation


@dataclasses.dataclass
class AnalysisResult:
    """Full output of a single experiment analysis run."""

    experiment_id: str
    metric: str
    inference_data: InferenceData
    comparisons: list[ComparisonResult]
    monitoring: MonitoringRecommendation
    analyzed_at: datetime
    hte_segments: list[SegmentResult] | None = None
    hte_cate_predictions: dict[str, np.ndarray] | None = None
    hte_cate_all: np.ndarray | None = None  # shape (n_samples,), aligned with concat(variants.visitors)


@dataclasses.dataclass
class IterationComparison:
    """Structured comparison between two experiment iterations."""

    lift_1: float  # iter1 mean dollar lift
    lift_2: float  # iter2 mean dollar lift
    lift_delta: float  # lift_2 - lift_1
    improved: bool  # lift_delta > 0
    ci_width_1: float  # iter1 80% CI width
    ci_width_2: float  # iter2 80% CI width
    ci_width_change_pct: float  # (width_2 - width_1) / width_1 * 100
    expected_loss_1: float  # iter1 expected loss (control)
    expected_loss_2: float  # iter2 expected loss (control)
