# pyright: reportUnusedImport=false
"""v0.2 L1 type stubs - NON-BINDING convenience digest for
sequential-experiment-api implementer dispatch (owner decision
2026-06-11: the delta specs are the binding contract; this file is a
single-file view of the target surface so implementers don't stitch it
from seven delta files; on any disagreement the deltas win).

NOT RUNNABLE CODE. Relocated from the archived L2 change folder
(task 2.2) and reconciled to the refreshed deltas (task 2.3). Surfaces
already shipped (SetupReport / check_setup / Schedule / Cell /
policies) mirror the shipped code — read src/ for those, not this.

Conventions:
- Existing types in src/pytyche/contracts.py are imported for clarity
  but not redefined here.
- New types are defined with full signatures + brief docstrings.
- Protocols are sketched where the API needs extension points
  (Policy, Schedule, GraduationRule).
- Open questions are flagged inline with `# OPEN:` comments.
- Stub bodies are `...`; pyright unused-parameter / unused-import
  warnings are suppressed at the module level since this is a design
  artifact, not runnable code.

The killer demo outline (docs/scratch/killer-demo-outline-2026-06-04.md)
is the forcing function for these types: if the demo's cells can be
written against this surface, the design is sufficient.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

# Existing public contracts (already in src/pytyche/contracts.py).
# Some are referenced only in docstrings / glossary entries; imports
# are kept for IDE-jump-to-definition convenience.
from pytyche.contracts import (
    AnalysisResult,
    CalibrationTruth,
    DiscoveredSegment,
    RecommendationSummary,
    ObservedExperimentData,
)


# ============================================================================
# Phase B — install / runtime detection
# ============================================================================


@dataclass(frozen=True)
class SetupReport:
    """Output of ``pt.check_setup()`` — pytyche environment summary.

    Returned by the call and also formatted-printed for human consumption.
    """

    pytyche_version: str
    jax_devices: list[str]          # e.g. ['cuda:0 (NVIDIA T4)']
    cuda_available: bool
    bartz_version: str
    calibration_registry: list[str]  # shipped artifact names; [] if none
    recommended_install: str | None  # populated when something's missing


def check_setup() -> SetupReport:
    """Inspect the pytyche runtime; print a human-readable summary and
    return a structured :class:`SetupReport`.

    SHIPPED (Batch 3): src/pytyche/setup.py. No extra methods on the
    report — the print form lives in a module-private formatter.
    """
    ...


# ============================================================================
# Calibration entry-class (Phase E)
# ============================================================================


class Calibration:
    """Calibration source for a sequential experiment.

    This is the SHIPPED ``pytyche.calibrate.Calibration``
    (calibrate/artifact.py) — the change does not redefine it; it adds
    the ``skip()`` sentinel (`l2-analysis-primitives` delta).

    ``from_sweep(name_or_path)`` + registry resolution are the parallel
    calibration-track change's deliverables (D3) — not stubbed here.
    """

    @classmethod
    def skip(cls) -> "Calibration":
        """Return the module-level skip SENTINEL (singleton). The engine
        passes posteriors through uncorrected, warns once, and labels
        results uncalibrated. ``apply_calibration(sentinel)`` raises
        TypeError — the sentinel is engine-only.
        """
        ...


# ============================================================================
# Schedule (Phase E)
# ============================================================================


class Schedule(Protocol):
    """Per-round visitor-count strategy.

    ``n_rounds`` is optional — None signals "open-ended; operator
    decides when to stop." The iterator stops when ``next_round_size``
    returns None.
    """

    n_rounds: int | None

    def next_round_size(self, rounds_completed: int) -> int | None:
        """Visitor count for the next round; None signals 'done.'"""
        ...


@dataclass(frozen=True)
class GeometricSchedule:
    """Doubling-batch schedule. Round k has ``initial * growth ** k``
    visitors. Matches batched-bandit literature (Perchet 2016 et al.).
    """

    initial: int
    growth: float = 2.0
    n_rounds: int | None = None

    def next_round_size(self, rounds_completed: int) -> int | None: ...


@dataclass(frozen=True)
class FixedSchedule:
    per_round: int
    n_rounds: int

    def next_round_size(self, rounds_completed: int) -> int | None: ...


@dataclass(frozen=True)
class ExplicitSchedule:
    """User-supplied per-round visitor counts."""

    sizes: list[int]

    @property
    def n_rounds(self) -> int:
        return len(self.sizes)

    def next_round_size(self, rounds_completed: int) -> int | None: ...


# ============================================================================
# Policy + Cell (Phase E)
# ============================================================================


class Policy(Protocol):
    """Per-cell routing rule: given a visitor's features, returns the
    treatment index to deliver.

    Operator-defined policies subclass this to inject hypothesis-driven
    routing (covered in the follow-up tutorial).
    """

    def assign(self, features: np.ndarray, rng: np.random.Generator) -> int:
        """Return the treatment integer index (within the experiment's
        treatments universe) for a single visitor.

        OPEN: vectorized assign(features_batch) -> (n,) for performance,
              or trust caller to loop? Probably vectorized.
        """
        ...

    def describe(self) -> str:
        """Human-readable description for prose summaries and logs.

        OPEN: should this be a separate prose-formatter rather than a
              method? Operator-defined policies need it but it bloats
              the Protocol.
        """
        ...


@dataclass(frozen=True)
class BaselinePolicy:
    """Always assigns the control treatment (index 0)."""

    def assign(self, features, rng): ...
    def describe(self) -> str: return "Baseline (control only)"


@dataclass(frozen=True)
class UniformPolicy:
    """Uniform-random over a subset of treatments."""

    over: list[str]                      # treatment names

    def assign(self, features, rng): ...
    def describe(self) -> str: ...


@dataclass(frozen=True)
class TreePolicy:
    """Policy-tree-routed assignment. The tree partitions feature space;
    each leaf has a Thompson allocation over treatments.
    """

    tree: object                          # sklearn DecisionTreeClassifier
                                          # OPEN: typed wrapper?
    allocation_map: dict[int, dict[str, float]]
                                          # leaf_id -> {treatment_name: weight}

    def assign(self, features, rng): ...
    def describe(self) -> str: ...


@dataclass(frozen=True)
class Cell:
    """Assignment cohort within a round of a sequential experiment.

    A cell ships a policy that decides which treatment to deliver per
    visitor in this cell. Cell weights across one round sum to 1.0.
    """

    id: str
    policy: Policy
    weight: float                         # share of round's traffic

    # OPEN: should cells carry a `description: str` field for prose
    #       summaries, or derive from policy.describe()?


# ============================================================================
# Per-cell observed performance (Phase E)
# ============================================================================


@dataclass(frozen=True)
class CellObservation:
    """Observed per-cell performance for one round.

    Surfaces the scoreboard for the cells-as-blend story: when an
    operator ships a hypothesis cell alongside the recommendation
    engine's cell, this is where per-cell RPV and cross-cell lift
    appear.
    """

    id: str                                 # matches the cell's id
    n_visitors: int
    observed_rpv: float
    observed_rpv_ci: tuple[float, float]    # 80% credible (D6: library-wide
                                            # lift_ci/gate_ci convention)
    lift_vs_control: float                   # vs the Control cell
    lift_vs_control_ci: tuple[float, float]
    lift_vs_other_cells: dict[str, float]    # cell_id -> lift
    policy_summary: str                       # human-readable (from
                                              # policy.describe())


# ============================================================================
# Graduation (Phase E)
# ============================================================================


class GraduationRule(Protocol):
    """Decision rule for whether a (treatment, segment) pair is a
    graduation candidate. Default: see :class:`ExpectedLossRule`.
    """

    def is_candidate(
        self,
        treatment: str,
        segment: DiscoveredSegment,
        history: list["Experiment"],
    ) -> bool:
        ...


@dataclass(frozen=True)
class ExpectedLossRule:
    """Default graduation rule.

    Fires when, for this round:
      - expected_loss_comparison < expected_loss_max
      - probability_positive > p_positive_threshold
      - probability_better > p_better_threshold
    AND has been firing for `sustained_rounds` consecutive rounds.

    Defaults match the existing :class:`compare.variants.DecisionThresholds`:
      expected_loss_max=0.005, p_positive_threshold=0.95,
      p_better_threshold=0.80, sustained_rounds=2.

    These are placeholder defaults; calibrate to your domain.
    """

    expected_loss_max: float = 0.005
    p_positive_threshold: float = 0.95
    p_better_threshold: float = 0.80
    sustained_rounds: int = 2

    def is_candidate(self, treatment, segment, history) -> bool: ...


@dataclass(frozen=True)
class GraduationCandidate:
    """A (treatment, segment) pair that's met the graduation rule for
    ≥ sustained_rounds consecutive rounds. The operator decides whether
    to actually ship.
    """

    treatment: str
    segment: DiscoveredSegment             # existing public type
    sustained_rounds: int
    latest_recommendation: RecommendationSummary  # existing public type


# ============================================================================
# Truth comparison (sim-only, Phase E)
# ============================================================================


@dataclass(frozen=True)
class TruthComparison:
    """Per-round truth-vs-estimate metrics. Populated only in sim mode
    (when the data source returns a non-None CalibrationTruth).
    """

    cate_rmse: float
    policy_accuracy: float
    oracle_gap_rpv: float
    rpv_policy: float
    rpv_uniform: float
    rpv_oracle: float


# ============================================================================
# Per-round Experiment (Phase E)
# ============================================================================


@dataclass(frozen=True)
class Experiment:
    """One round of a sequential experiment.

    Composes the existing public single-shot types
    (:class:`ObservedExperimentData`, :class:`AnalysisResult`) with the
    sequential-specific context (cells shipped, per-cell observations,
    next-round recommendation, sim-only truth comparison).
    """

    round_idx: int
    observed: ObservedExperimentData       # existing public type
    analysis: AnalysisResult                # existing public type
    cells_shipped: list[Cell]
    cell_observations: list[CellObservation]
    next_recommendation: "NextRoundPlan"
    truth_comparison: TruthComparison | None  # None in real-data mode

    @property
    def posterior(self):
        """Identity with ``analysis.posterior`` (loop delta:
        ``experiment.analysis.posterior is experiment.posterior``)."""
        ...

    def summary_one_line(self) -> str:
        """One-line human-readable summary for history rendering."""
        ...


# ============================================================================
# Next-round plan (Phase E)
# ============================================================================


@dataclass(frozen=True)
class NextRoundPlan:
    """Recommendation for the next round of a sequential experiment.

    The recommendation engine emits ONE proposed cell structure per
    round. The operator may accept, partially override (add hypothesis
    cells), or fully replace before shipping. JSON serialization is
    deferred to v0.2.x.
    """

    n_visitors: int
    cells: list[Cell]                      # recommended cell structure
    treatments: list[str]                  # active going forward
    dropped_treatments: list[str]          # vs prior round
    prose_summary: str                     # PM-readable rationale


# ============================================================================
# Data source (Phase E)
# ============================================================================


Generator = Callable[
    [int, NextRoundPlan],
    tuple[ObservedExperimentData, CalibrationTruth | None],
]
"""Per-round data provider. Truth is None in real-data mode; populated
in sim mode. Pytyche ships :func:`from_generator` as a convenience for
sim mode; real-data users write their own.
"""


def from_generator(generator: object) -> Generator:
    """Wrap a DGP generator template as a Generator callable.

    Contract pinned by the loop delta's sim-adapter requirement (§8):
    visitors are allocated to the plan's cells by weight, each visitor's
    treatment is drawn via ``policy.assign(features, rng)``, and the
    assignment drives the template's ``assign_and_observe`` through its
    ``treatment_assignment`` hook (no fallback to the templates' fixed
    ``treatment_probabilities`` path). Blended realized propensities
    ``P(Z=k|x,plan) = Σ_c w_c·P_policy_c(k|x)`` are recorded into
    reserved columns (estimators ignore them in v0.2 — D13).
    """
    ...


# ============================================================================
# Sequential experiment (Phase E — the load-bearing class)
# ============================================================================


class SequentialExperiment:
    """Stateful sequential experiment, iterable round-by-round.

    Configuration is fixed at construction with the documented escape
    hatches (treatments can be expanded between rounds via override
    kwargs; cells can be overridden per call to ``advance()``).

    Usage::

        # Sim mode
        exp = pt.sequential_experiment(
            generator=pt.from_generator(my_dgp),
            schedule=pt.GeometricSchedule(initial=10_000, growth=2.0,
                                           n_rounds=3),
            treatments=['control', 'low_promo', 'free_ship'],
            ...
        )
        for r in exp:
            inspect(r)

        # Real-data mode
        def my_generator(round_idx, plan):
            return collect_from_platform(...), None
        exp = pt.sequential_experiment(
            generator=my_generator,
            schedule=...,
            ...
        )
        for r in exp:
            ship_to_platform(r.next_recommendation)
    """

    # ----------------------------- construction -----------------------------

    def __init__(
        self,
        *,
        generator: Generator,
        schedule: Schedule,
        treatments: list[str],
        cells: list[Cell] | None = None,         # initial cells; default
                                                  # = Control + Explore 50/50
        min_control_weight: float = 0.05,        # Control cell never below 5%
        min_explore_weight: float = 0.05,        # Explore cell never below 5%
        max_segment_depth: int = 3,
        min_segment_share: float = 0.10,
        calibration: Calibration = Calibration.skip(),
        graduation_rule: GraduationRule | None = None,
        seed: int = 0,
    ):
        ...

    # ----------------------------- iteration --------------------------------

    def advance(
        self,
        cells: list[Cell] | None = None,
    ) -> Experiment:
        """Advance the experiment by one round.

        Pulls data from the configured data_source, fits on cumulative
        history, builds the resulting Experiment, appends it to
        ``history``, returns it.

        ``cells`` optionally overrides the next-round recommendation
        for this round only — used for operator hypothesis injection
        between rounds.
        """
        ...

    def __iter__(self) -> Iterator[Experiment]:
        return self

    def __next__(self) -> Experiment:
        return self.advance()

    def run_to_completion(self) -> "SequentialExperiment":
        """Babysat full run: iterate until schedule exhausted or
        graduation candidate emerges. Returns self for chaining.
        """
        ...

    # ----------------------------- state accessors --------------------------

    @property
    def history(self) -> list[Experiment]:
        ...

    @property
    def latest(self) -> Experiment | None:
        return self.history[-1] if self.history else None

    @property
    def current_round_idx(self) -> int:
        return len(self.history)

    @property
    def next_recommendation(self) -> NextRoundPlan | None:
        return self.latest.next_recommendation if self.latest else None

    # ----------------------------- capability methods -----------------------
    # All are lazy (caller-controlled thresholds); the babysat
    # accessors (summary, confidence, has_*) use documented defaults.

    def graduation_candidates(
        self,
        sustained_rounds: int = 2,
    ) -> list[GraduationCandidate]:
        ...

    def has_graduation_candidate(self) -> bool:
        return len(self.graduation_candidates()) > 0

    def has_credible_segments(self, stability_threshold: float = 0.80) -> bool:
        ...

    def dropped_treatments(self) -> list[str]:
        """Treatments present in earlier rounds' active set but absent
        from the current round's.
        """
        ...

    # ----------------------------- series-level summary ---------------------

    @property
    def summary(self) -> str:
        """Multi-paragraph prose summary of the latest round in the
        context of the experiment's history.
        """
        ...

    @property
    def confidence(self) -> Literal["high", "medium", "low"]:
        ...


def sequential_experiment(
    *,
    generator: Generator,
    schedule: Schedule,
    treatments: list[str],
    cells: list[Cell] | None = None,
    min_control_weight: float = 0.05,
    min_explore_weight: float = 0.05,
    max_segment_depth: int = 3,
    min_segment_share: float = 0.10,
    calibration: Calibration = Calibration.skip(),
    graduation_rule: GraduationRule | None = None,
    seed: int = 0,
) -> SequentialExperiment:
    """Public entry point — construct and return a SequentialExperiment.

    Thin alias for ``SequentialExperiment(...)``; the function form
    reads more PM-ergonomic ("I want to run a sequential experiment").
    """
    ...


# ============================================================================
# Power simulation (Phase E or deferred — TBD)
# ============================================================================


# RESOLVED (proposal refresh 2026-06-11): deferred to v0.3+ — out of
# this change's scope. Sketch retained for the eventual surface:
#   - pt.power(...)         solver-pattern, single-question napkin math
#   - pt.design.sweep(...)  design-space grid for ranges + Pareto
# Both share an SBC-style harness underneath.

def power(
    *,
    data_source: Generator,            # the DGP being planned against
    n: int | None = None,
    effect: float | None = None,
    power: float | None = None,
    alpha: float = 0.10,
    n_sims: int = 500,
) -> "PowerResult":
    """Solver-pattern power calculation. Set whichever of (n, effect,
    power) you want to solve for to None; root-finds.

    OPEN: precise shape, signature, and whether this ships in v0.2.
    """
    ...


@dataclass(frozen=True)
class PowerResult:
    """OPEN: full shape pending design pass on power simulation."""

    ...
