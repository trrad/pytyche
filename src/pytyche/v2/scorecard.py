"""v2 scorecard — decision accuracy counts and per-scenario aggregation."""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict

from pytyche.v2.contracts import CalibrationRecord, ClaimLevel, Decision


@dataclasses.dataclass(frozen=True)
class DecisionCounts:
    """Counts-only summary of oracle-vs-actual decision accuracy.

    Convenience fields (`n_correct`, `n_false_ship`, `n_missed_win`) are
    derived views of `decision_matrix` for the current 2-arm phase.  When
    multi-arm support lands, the matrix naturally extends without API breakage.

    Fields:
        n_correct: Number of decisions that matched the oracle.
        n_false_ship: Shipped when oracle says don't (oracle != SHIP, actual == SHIP).
        n_missed_win: Didn't ship when oracle says ship (oracle == SHIP, actual != SHIP).
        decision_matrix: {oracle_decision_value: {actual_decision_value: count}}.
            Keys are `Decision` enum values (strings).
    """

    n_correct: int
    n_false_ship: int
    n_missed_win: int
    decision_matrix: dict[str, dict[str, int]]


@dataclasses.dataclass(frozen=True)
class ScenarioScorecard:
    """Per-scenario aggregated calibration metrics.

    All 7 metric fields are `float | None`.  When `n_records_used == 0`,
    all metrics are `None`.

    Fields:
        scenario_id: Scenario identifier (from CalibrationRecord).
        n_records_total: Count of ALL records with this scenario_id (pre-filter).
        n_records_used: Count of HONEST_ESTIMATE records (post-filter).
        decisions: Decision accuracy summary (counts only, no rates).
        coverage_rate: Fraction of CIs containing the true effect [0, 1].
        bias: Mean(estimated_lift - effect) in metric-native units.
        rmse: sqrt(mean((estimated_lift - effect)^2)) in metric-native units.
        false_ship_rate: n_false_ship / n_records_used (total-denominator).
        missed_win_rate: n_missed_win / n_records_used (total-denominator).
        mean_regret: Mean of non-None regret values; None if ALL are None.
        mean_regret_cpm: mean_regret * 1000 if mean_regret is not None, else None.
    """

    scenario_id: str
    n_records_total: int
    n_records_used: int
    decisions: DecisionCounts
    coverage_rate: float | None
    bias: float | None
    rmse: float | None
    false_ship_rate: float | None
    missed_win_rate: float | None
    mean_regret: float | None
    mean_regret_cpm: float | None


def _infer_oracle_decision(record: CalibrationRecord) -> Decision | None:
    """Infer oracle decision from a CalibrationRecord.

    Uses the decision and decision_correct fields to reconstruct what the
    oracle decision must have been.  Returns None when decision_correct is
    None (ambiguous).

    Logic (from _decision_correct in calibrate.py):
        oracle SHIP → only SHIP is correct
        oracle not SHIP → any non-SHIP is correct

    Cases:
        correct=True,  actual=SHIP  → oracle=SHIP
        correct=True,  actual!=SHIP → oracle=actual (CONTINUE or STOP)
        correct=False, actual=SHIP  → false_ship → oracle=CONTINUE
        correct=False, actual!=SHIP → missed_win  → oracle=SHIP
    """
    if record.decision_correct is None:
        return None

    actual = record.decision

    if record.decision_correct:
        if actual == Decision.SHIP:
            return Decision.SHIP
        return actual  # CONTINUE or STOP — oracle is non-SHIP, use actual as proxy
    else:
        if actual == Decision.SHIP:
            # False ship: oracle says don't ship — use CONTINUE as canonical non-SHIP
            return Decision.CONTINUE
        else:
            # Missed win: oracle says ship but didn't
            return Decision.SHIP


def _build_decision_counts(records: list[CalibrationRecord]) -> DecisionCounts:
    """Build DecisionCounts from a list of CalibrationRecords."""
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n_correct = 0
    n_false_ship = 0
    n_missed_win = 0

    for record in records:
        oracle = _infer_oracle_decision(record)
        if oracle is None:
            continue

        actual = record.decision
        oracle_val = oracle.value
        actual_val = actual.value

        matrix[oracle_val][actual_val] += 1

        if record.decision_correct:
            n_correct += 1
        elif actual == Decision.SHIP:
            n_false_ship += 1
        else:
            n_missed_win += 1

    # Convert defaultdicts to plain dicts for the frozen dataclass
    plain_matrix: dict[str, dict[str, int]] = {
        oracle_key: dict(actual_map)
        for oracle_key, actual_map in matrix.items()
    }

    return DecisionCounts(
        n_correct=n_correct,
        n_false_ship=n_false_ship,
        n_missed_win=n_missed_win,
        decision_matrix=plain_matrix,
    )


def compute_scorecard(records: list[CalibrationRecord]) -> list[ScenarioScorecard]:
    """Group CalibrationRecords by scenario_id and compute per-group metrics.

    Filters records to `analysis_mode == ClaimLevel.HONEST_ESTIMATE` before
    computing metrics.  Both `n_records_total` (pre-filter) and
    `n_records_used` (post-filter) are surfaced on each ScenarioScorecard.

    Args:
        records: Flat list of CalibrationRecords from one or more scenarios.

    Returns:
        List of ScenarioScorecards, one per unique scenario_id, sorted by
        scenario_id for consistent ordering.
    """
    if not records:
        return []

    # Group ALL records by scenario_id (for n_records_total)
    all_by_scenario: dict[str, list[CalibrationRecord]] = defaultdict(list)
    for record in records:
        all_by_scenario[record.scenario_id].append(record)

    # Group HONEST_ESTIMATE records by scenario_id (for metrics)
    honest_by_scenario: dict[str, list[CalibrationRecord]] = defaultdict(list)
    for record in records:
        if record.analysis_mode == ClaimLevel.HONEST_ESTIMATE:
            honest_by_scenario[record.scenario_id].append(record)

    scorecards: list[ScenarioScorecard] = []

    for scenario_id in sorted(all_by_scenario.keys()):
        all_records = all_by_scenario[scenario_id]
        honest_records = honest_by_scenario[scenario_id]

        n_records_total = len(all_records)
        n_records_used = len(honest_records)

        decisions = _build_decision_counts(honest_records)

        if n_records_used == 0:
            scorecard = ScenarioScorecard(
                scenario_id=scenario_id,
                n_records_total=n_records_total,
                n_records_used=n_records_used,
                decisions=decisions,
                coverage_rate=None,
                bias=None,
                rmse=None,
                false_ship_rate=None,
                missed_win_rate=None,
                mean_regret=None,
                mean_regret_cpm=None,
            )
        else:
            # coverage_rate: mean(ci_low <= effect <= ci_high)
            coverage_rate = sum(
                1.0 if (r.ci_low <= r.effect <= r.ci_high) else 0.0
                for r in honest_records
            ) / n_records_used

            # bias: mean(estimated_lift - effect)
            bias = sum(
                r.estimated_lift - r.effect for r in honest_records
            ) / n_records_used

            # rmse: sqrt(mean((estimated_lift - effect)^2))
            rmse = math.sqrt(
                sum((r.estimated_lift - r.effect) ** 2 for r in honest_records)
                / n_records_used
            )

            # Decision error rates (total-denominator semantics)
            false_ship_rate = decisions.n_false_ship / n_records_used
            missed_win_rate = decisions.n_missed_win / n_records_used

            # mean_regret: mean of non-None regret values; None if ALL are None
            non_none_regrets = [r.regret for r in honest_records if r.regret is not None]
            if non_none_regrets:
                mean_regret: float | None = sum(non_none_regrets) / len(non_none_regrets)
                mean_regret_cpm: float | None = mean_regret * 1000.0
            else:
                mean_regret = None
                mean_regret_cpm = None

            scorecard = ScenarioScorecard(
                scenario_id=scenario_id,
                n_records_total=n_records_total,
                n_records_used=n_records_used,
                decisions=decisions,
                coverage_rate=coverage_rate,
                bias=bias,
                rmse=rmse,
                false_ship_rate=false_ship_rate,
                missed_win_rate=missed_win_rate,
                mean_regret=mean_regret,
                mean_regret_cpm=mean_regret_cpm,
            )

        scorecards.append(scorecard)

    return scorecards
