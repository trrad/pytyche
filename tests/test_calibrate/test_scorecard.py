"""Tests for v2 scorecard — DecisionSummary, CellRegretStats, ScenarioScorecard, compute_scorecard.

Pure unit tests: no MCMC, no statistical markers needed.
"""

from __future__ import annotations

import dataclasses
import math

import pytest

from pytyche.calibrate.scorecard import (
    CellRegretStats,
    DecisionSummary,
    ScenarioScorecard,
    compute_scorecard,
)
from pytyche.contracts import (
    CalibrationRecord,
    ClaimLevel,
    Decision,
    MetricFamily,
)
from tests.conftest import EXACT

# ---------------------------------------------------------------------------
# Private helpers — minimal CalibrationRecord fixtures
# ---------------------------------------------------------------------------


def _make_record(
    scenario_id: str = "test_scenario",
    seed: int = 1,
    analysis_mode: ClaimLevel = ClaimLevel.HONEST_ESTIMATE,
    effect: float = 0.05,
    estimated_lift: float = 0.05,
    ci_low: float = 0.01,
    ci_high: float = 0.09,
    decision: Decision = Decision.SHIP,
    oracle_decision: Decision = Decision.SHIP,
    decision_correct: bool | None = True,
    regret: float | None = 0.0,
) -> CalibrationRecord:
    """Minimal CalibrationRecord for test fixtures."""
    return CalibrationRecord(
        scenario_id=scenario_id,
        seed=seed,
        analysis_mode=analysis_mode,
        effect=effect,
        metric_id="conversion_rate",
        metric_family=MetricFamily.BINARY,
        effect_components={},
        estimator_id="binary",
        estimated_lift=estimated_lift,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_level=0.80,
        probability_positive=0.85,
        probability_better=0.5,
        probability_harmful=0.5,
        expected_loss_baseline=0.001,
        expected_loss_comparison=0.002,
        decision=decision,
        oracle_decision=oracle_decision,
        decision_correct=decision_correct,
        regret=regret,
    )


def _build_decision_summary_all_correct(total: int = 3) -> DecisionSummary:
    """DecisionSummary where all decisions are correct."""
    from pytyche.calibrate.scorecard import CellRegretStats
    matrix = {
        Decision.SHIP.value: {Decision.SHIP.value: total},
    }
    cell_regret = {
        Decision.SHIP.value: {Decision.SHIP.value: CellRegretStats(mean=0.0, median=0.0)},
    }
    return DecisionSummary(
        n_correct=total,
        n_false_ship=0,
        n_missed_win=0,
        decision_matrix=matrix,
        cell_regret=cell_regret,
    )


def _build_decision_summary_mixed() -> DecisionSummary:
    """DecisionSummary with a mix of correct, false_ship, missed_win."""
    from pytyche.calibrate.scorecard import CellRegretStats
    # 2 correct (SHIP→SHIP), 1 false_ship (CONTINUE→SHIP), 1 missed_win (SHIP→CONTINUE)
    matrix = {
        Decision.SHIP.value: {
            Decision.SHIP.value: 2,
            Decision.CONTINUE.value: 1,
        },
        Decision.CONTINUE.value: {
            Decision.SHIP.value: 1,
        },
    }
    cell_regret = {
        Decision.SHIP.value: {
            Decision.SHIP.value: CellRegretStats(mean=0.0, median=0.0),
            Decision.CONTINUE.value: CellRegretStats(mean=0.0, median=0.0),
        },
        Decision.CONTINUE.value: {
            Decision.SHIP.value: CellRegretStats(mean=0.0, median=0.0),
        },
    }
    return DecisionSummary(
        n_correct=2,
        n_false_ship=1,
        n_missed_win=1,
        decision_matrix=matrix,
        cell_regret=cell_regret,
    )


# ---------------------------------------------------------------------------
# Task 3.1: CellRegretStats construction
# ---------------------------------------------------------------------------


class TestCellRegretStatsConstruction:
    def test_stores_mean_and_median(self) -> None:
        stats = CellRegretStats(mean=0.04, median=0.03)
        assert stats.mean == 0.04
        assert stats.median == 0.03

    def test_single_record_cell_mean_equals_median(self) -> None:
        # Single record: mean and median are both that record's regret value
        stats = CellRegretStats(mean=0.07, median=0.07)
        assert stats.mean == stats.median == 0.07

    def test_frozen_immutable(self) -> None:
        stats = CellRegretStats(mean=0.01, median=0.01)
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            stats.mean = 0.99  # type: ignore[misc]

    def test_mean_can_be_none(self) -> None:
        stats = CellRegretStats(mean=None, median=None)
        assert stats.mean is None
        assert stats.median is None


# ---------------------------------------------------------------------------
# Task 1.1: DecisionSummary construction
# ---------------------------------------------------------------------------


class TestDecisionSummaryConstruction:
    def test_frozen_dataclass(self) -> None:
        summary = _build_decision_summary_all_correct()
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            summary.n_correct = 99  # type: ignore[misc]

    def test_counts_only_no_rates(self) -> None:
        # DecisionSummary must NOT have rate fields — rates belong on ScenarioScorecard
        summary = _build_decision_summary_all_correct()
        assert not hasattr(summary, "false_ship_rate")
        assert not hasattr(summary, "missed_win_rate")
        assert not hasattr(summary, "coverage_rate")

    def test_counts_sum_to_total(self) -> None:
        summary = _build_decision_summary_mixed()
        total = summary.n_correct + summary.n_false_ship + summary.n_missed_win
        assert total == 4

    def test_counts_sum_to_total_all_correct(self) -> None:
        summary = _build_decision_summary_all_correct(total=5)
        total = summary.n_correct + summary.n_false_ship + summary.n_missed_win
        assert total == 5

    def test_decision_matrix_consistency_with_n_correct(self) -> None:
        # Diagonal entries (oracle == actual) sum to n_correct
        summary = _build_decision_summary_mixed()
        diagonal_sum = 0
        for oracle_dec, actual_map in summary.decision_matrix.items():
            if oracle_dec in actual_map:
                diagonal_sum += actual_map[oracle_dec]
        assert diagonal_sum == summary.n_correct

    def test_decision_matrix_total_equals_counts_sum(self) -> None:
        # Sum of all matrix values == n_correct + n_false_ship + n_missed_win
        summary = _build_decision_summary_mixed()
        matrix_total = sum(
            count
            for actual_map in summary.decision_matrix.values()
            for count in actual_map.values()
        )
        assert matrix_total == summary.n_correct + summary.n_false_ship + summary.n_missed_win

    def test_all_correct_decision_matrix_consistent(self) -> None:
        summary = _build_decision_summary_all_correct(total=3)
        matrix_total = sum(
            count
            for actual_map in summary.decision_matrix.values()
            for count in actual_map.values()
        )
        assert matrix_total == summary.n_correct
        assert summary.n_false_ship == 0
        assert summary.n_missed_win == 0


# ---------------------------------------------------------------------------
# Task 1.2: ScenarioScorecard construction
# ---------------------------------------------------------------------------


class TestScenarioScorecardConstruction:
    def _make_scorecard(self) -> ScenarioScorecard:
        """Minimal ScenarioScorecard with all 7 metric fields populated."""
        return ScenarioScorecard(
            scenario_id="reversal",
            n_records_total=5,
            n_records_used=5,
            decision_summary=_build_decision_summary_all_correct(total=5),
            coverage_rate=0.8,
            bias=-0.001,
            rmse=0.005,
            false_ship_rate=0.0,
            missed_win_rate=0.0,
            mean_regret=0.0,
            mean_regret_cpm=0.0,
        )

    def test_frozen_dataclass(self) -> None:
        scorecard = self._make_scorecard()
        with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
            scorecard.scenario_id = "other"  # type: ignore[misc]

    def test_scenario_id_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.scenario_id == "reversal"

    def test_record_count_fields(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.n_records_total == 5
        assert scorecard.n_records_used == 5

    def test_decision_summary_field(self) -> None:
        scorecard = self._make_scorecard()
        assert isinstance(scorecard.decision_summary, DecisionSummary)

    def test_coverage_rate_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.coverage_rate == 0.8

    def test_bias_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.bias == -0.001

    def test_rmse_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.rmse == 0.005

    def test_false_ship_rate_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.false_ship_rate == 0.0

    def test_missed_win_rate_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.missed_win_rate == 0.0

    def test_mean_regret_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.mean_regret == 0.0

    def test_mean_regret_cpm_field(self) -> None:
        scorecard = self._make_scorecard()
        assert scorecard.mean_regret_cpm == 0.0

    def test_all_metrics_none_when_no_records_used(self) -> None:
        # When n_records_used == 0, all metrics must be None
        scorecard = ScenarioScorecard(
            scenario_id="empty",
            n_records_total=3,
            n_records_used=0,
            decision_summary=DecisionSummary(
                n_correct=0,
                n_false_ship=0,
                n_missed_win=0,
                decision_matrix={},
                cell_regret={},
            ),
            coverage_rate=None,
            bias=None,
            rmse=None,
            false_ship_rate=None,
            missed_win_rate=None,
            mean_regret=None,
            mean_regret_cpm=None,
        )
        assert scorecard.coverage_rate is None
        assert scorecard.bias is None
        assert scorecard.rmse is None
        assert scorecard.false_ship_rate is None
        assert scorecard.missed_win_rate is None
        assert scorecard.mean_regret is None
        assert scorecard.mean_regret_cpm is None


# ---------------------------------------------------------------------------
# Task 1.3: compute_scorecard empty input
# ---------------------------------------------------------------------------


class TestComputeScorecardEmpty:
    def test_empty_input_returns_empty_list(self) -> None:
        result = compute_scorecard([])
        assert result == []

    def test_return_type_is_list(self) -> None:
        result = compute_scorecard([])
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# Task 1.4: compute_scorecard single scenario, single record
# ---------------------------------------------------------------------------


class TestComputeScorecardSingleScenarioSingleRecord:
    """All 7 metrics computed from one HONEST_ESTIMATE record; n_records_total == n_records_used."""

    def _get_scorecard(self) -> ScenarioScorecard:
        # effect=0.05, estimated_lift=0.05, ci covers effect, correct decision, zero regret
        record = _make_record(
            scenario_id="single_scenario",
            seed=1,
            analysis_mode=ClaimLevel.HONEST_ESTIMATE,
            effect=0.05,
            estimated_lift=0.05,
            ci_low=0.01,
            ci_high=0.09,
            decision=Decision.SHIP,
            decision_correct=True,
            regret=0.0,
        )
        results = compute_scorecard([record])
        assert len(results) == 1
        return results[0]

    def test_returns_one_scorecard(self) -> None:
        record = _make_record(scenario_id="single_scenario")
        results = compute_scorecard([record])
        assert len(results) == 1

    def test_scenario_id_matches(self) -> None:
        sc = self._get_scorecard()
        assert sc.scenario_id == "single_scenario"

    def test_n_records_total_equals_one(self) -> None:
        sc = self._get_scorecard()
        assert sc.n_records_total == 1

    def test_n_records_used_equals_n_records_total(self) -> None:
        # Single HONEST_ESTIMATE record: no filtering, used == total
        sc = self._get_scorecard()
        assert sc.n_records_used == sc.n_records_total

    def test_coverage_rate(self) -> None:
        # ci_low(0.01) <= effect(0.05) <= ci_high(0.09) → covered → 1/1 = 1.0
        sc = self._get_scorecard()
        assert sc.coverage_rate is not None
        assert abs(sc.coverage_rate - 1.0) < EXACT

    def test_bias(self) -> None:
        # bias = mean(estimated_lift - effect) = 0.05 - 0.05 = 0.0
        sc = self._get_scorecard()
        assert sc.bias is not None
        assert abs(sc.bias - 0.0) < EXACT

    def test_rmse(self) -> None:
        # rmse = sqrt(mean((estimated_lift - effect)^2)) = sqrt(0.0) = 0.0
        sc = self._get_scorecard()
        assert sc.rmse is not None
        assert abs(sc.rmse - 0.0) < EXACT

    def test_false_ship_rate(self) -> None:
        # decision_correct=True, decision=SHIP → no false ship → 0 / 1 = 0.0
        sc = self._get_scorecard()
        assert sc.false_ship_rate is not None
        assert abs(sc.false_ship_rate - 0.0) < EXACT

    def test_missed_win_rate(self) -> None:
        # decision_correct=True → no missed win → 0 / 1 = 0.0
        sc = self._get_scorecard()
        assert sc.missed_win_rate is not None
        assert abs(sc.missed_win_rate - 0.0) < EXACT

    def test_mean_regret(self) -> None:
        # regret=0.0 → mean_regret = 0.0
        sc = self._get_scorecard()
        assert sc.mean_regret is not None
        assert abs(sc.mean_regret - 0.0) < EXACT

    def test_mean_regret_cpm(self) -> None:
        # mean_regret_cpm = mean_regret * 1000 = 0.0
        sc = self._get_scorecard()
        assert sc.mean_regret_cpm is not None
        assert abs(sc.mean_regret_cpm - 0.0) < EXACT


# ---------------------------------------------------------------------------
# Task 1.5: compute_scorecard single scenario, multiple records
# ---------------------------------------------------------------------------


class TestComputeScorecardSingleScenarioMultipleRecords:
    """Correct averages for bias, rmse, coverage across 3 records.

    Hand-computed expected values:
      Record 1: effect=0.05, estimated_lift=0.07, ci=[0.01, 0.09], correct=True, regret=0.0
        coverage: 0.01 <= 0.05 <= 0.09 → True
        bias_term: 0.07 - 0.05 = +0.02
        sq_err: (0.07 - 0.05)^2 = 0.0004
      Record 2: effect=0.05, estimated_lift=0.03, ci=[0.06, 0.09], correct=False (false_ship), regret=0.02
        coverage: 0.06 <= 0.05? → False (ci_low > effect)
        bias_term: 0.03 - 0.05 = -0.02
        sq_err: (0.03 - 0.05)^2 = 0.0004
      Record 3: effect=0.05, estimated_lift=0.05, ci=[0.02, 0.08], correct=True, regret=0.0
        coverage: 0.02 <= 0.05 <= 0.08 → True
        bias_term: 0.05 - 0.05 = 0.0
        sq_err: (0.05 - 0.05)^2 = 0.0

    Expected:
      coverage_rate = 2/3
      bias = (0.02 - 0.02 + 0.0) / 3 = 0.0
      rmse = sqrt((0.0004 + 0.0004 + 0.0) / 3) = sqrt(0.0008/3)
      n_false_ship = 1 (record 2: decision=SHIP, correct=False)
      false_ship_rate = 1/3
      missed_win_rate = 0/3 = 0.0
      mean_regret = (0.0 + 0.02 + 0.0) / 3 = 0.02/3
      mean_regret_cpm = mean_regret * 1000
    """

    def _make_records(self) -> list:
        r1 = _make_record(
            scenario_id="multi_record_scenario",
            seed=1,
            analysis_mode=ClaimLevel.HONEST_ESTIMATE,
            effect=0.05,
            estimated_lift=0.07,
            ci_low=0.01,
            ci_high=0.09,
            decision=Decision.SHIP,
            decision_correct=True,
            regret=0.0,
        )
        r2 = _make_record(
            scenario_id="multi_record_scenario",
            seed=2,
            analysis_mode=ClaimLevel.HONEST_ESTIMATE,
            effect=0.05,
            estimated_lift=0.03,
            ci_low=0.06,
            ci_high=0.09,
            decision=Decision.SHIP,
            oracle_decision=Decision.CONTINUE,
            decision_correct=False,
            regret=0.02,
        )
        r3 = _make_record(
            scenario_id="multi_record_scenario",
            seed=3,
            analysis_mode=ClaimLevel.HONEST_ESTIMATE,
            effect=0.05,
            estimated_lift=0.05,
            ci_low=0.02,
            ci_high=0.08,
            decision=Decision.SHIP,
            decision_correct=True,
            regret=0.0,
        )
        return [r1, r2, r3]

    def _get_scorecard(self) -> ScenarioScorecard:
        results = compute_scorecard(self._make_records())
        assert len(results) == 1
        return results[0]

    def test_returns_one_scorecard(self) -> None:
        results = compute_scorecard(self._make_records())
        assert len(results) == 1

    def test_n_records_total_and_used(self) -> None:
        sc = self._get_scorecard()
        assert sc.n_records_total == 3
        assert sc.n_records_used == 3

    def test_coverage_rate(self) -> None:
        # 2 out of 3 records have the true effect inside the CI
        sc = self._get_scorecard()
        expected = 2.0 / 3.0
        assert sc.coverage_rate is not None
        assert abs(sc.coverage_rate - expected) < EXACT

    def test_bias(self) -> None:
        # mean(+0.02, -0.02, 0.0) = 0.0
        sc = self._get_scorecard()
        assert sc.bias is not None
        assert abs(sc.bias - 0.0) < EXACT

    def test_rmse(self) -> None:
        # sqrt(mean(0.0004, 0.0004, 0.0)) = sqrt(0.0008 / 3)
        expected = math.sqrt(0.0008 / 3.0)
        sc = self._get_scorecard()
        assert sc.rmse is not None
        assert abs(sc.rmse - expected) < EXACT

    def test_false_ship_rate(self) -> None:
        # 1 false ship (record 2: SHIP when incorrect) out of 3 used records
        sc = self._get_scorecard()
        expected = 1.0 / 3.0
        assert sc.false_ship_rate is not None
        assert abs(sc.false_ship_rate - expected) < EXACT

    def test_missed_win_rate(self) -> None:
        # 0 missed wins
        sc = self._get_scorecard()
        assert sc.missed_win_rate is not None
        assert abs(sc.missed_win_rate - 0.0) < EXACT

    def test_mean_regret(self) -> None:
        # mean(0.0, 0.02, 0.0) = 0.02 / 3
        expected = 0.02 / 3.0
        sc = self._get_scorecard()
        assert sc.mean_regret is not None
        assert abs(sc.mean_regret - expected) < EXACT

    def test_mean_regret_cpm(self) -> None:
        # mean_regret_cpm = mean_regret * 1000
        expected = (0.02 / 3.0) * 1000.0
        sc = self._get_scorecard()
        assert sc.mean_regret_cpm is not None
        assert abs(sc.mean_regret_cpm - expected) < EXACT


# ---------------------------------------------------------------------------
# Task 1.6: compute_scorecard multiple scenarios
# ---------------------------------------------------------------------------


class TestComputeScorecardMultipleScenarios:
    """Correct grouping: one ScenarioScorecard per unique scenario_id."""

    def _make_records(self) -> list:
        # 2 records for "scenario_alpha", 2 records for "scenario_beta"
        return [
            _make_record(scenario_id="scenario_alpha", seed=1),
            _make_record(scenario_id="scenario_alpha", seed=2),
            _make_record(scenario_id="scenario_beta", seed=1),
            _make_record(scenario_id="scenario_beta", seed=2),
        ]

    def test_returns_one_scorecard_per_scenario_id(self) -> None:
        results = compute_scorecard(self._make_records())
        assert len(results) == 2

    def test_scenario_ids_are_distinct(self) -> None:
        results = compute_scorecard(self._make_records())
        scenario_ids = {sc.scenario_id for sc in results}
        assert scenario_ids == {"scenario_alpha", "scenario_beta"}

    def test_each_group_has_correct_record_counts(self) -> None:
        results = compute_scorecard(self._make_records())
        by_id = {sc.scenario_id: sc for sc in results}
        assert by_id["scenario_alpha"].n_records_total == 2
        assert by_id["scenario_alpha"].n_records_used == 2
        assert by_id["scenario_beta"].n_records_total == 2
        assert by_id["scenario_beta"].n_records_used == 2

    def test_three_scenario_ids_returns_three_scorecards(self) -> None:
        records = [
            _make_record(scenario_id="s1", seed=1),
            _make_record(scenario_id="s2", seed=1),
            _make_record(scenario_id="s3", seed=1),
        ]
        results = compute_scorecard(records)
        assert len(results) == 3

    def test_single_record_scenario_id_still_grouped(self) -> None:
        # One record per scenario_id — still one scorecard each
        records = [
            _make_record(scenario_id="only_one", seed=1),
            _make_record(scenario_id="also_one", seed=1),
        ]
        results = compute_scorecard(records)
        assert len(results) == 2
        scenario_ids = {sc.scenario_id for sc in results}
        assert scenario_ids == {"only_one", "also_one"}


# ---------------------------------------------------------------------------
# Task 1.7: compute_scorecard all-None regret
# ---------------------------------------------------------------------------


class TestComputeScorecardAllNoneRegret:
    """mean_regret and mean_regret_cpm are None when all records have regret=None.

    Also covers partial-None: mean of non-None regret values only.
    """

    def test_all_none_regret_produces_none_mean_regret(self) -> None:
        # All records have regret=None → mean_regret must be None
        records = [
            _make_record(scenario_id="all_none_regret", seed=1, regret=None),
            _make_record(scenario_id="all_none_regret", seed=2, regret=None),
            _make_record(scenario_id="all_none_regret", seed=3, regret=None),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret is None

    def test_all_none_regret_produces_none_mean_regret_cpm(self) -> None:
        # All records have regret=None → mean_regret_cpm must also be None
        records = [
            _make_record(scenario_id="all_none_regret", seed=1, regret=None),
            _make_record(scenario_id="all_none_regret", seed=2, regret=None),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret_cpm is None

    def test_partial_none_regret_uses_non_none_values(self) -> None:
        # Some records have regret=None — mean should use only non-None values
        # regret values: None, 0.06, None → mean of non-None = 0.06 / 1 = 0.06
        records = [
            _make_record(scenario_id="partial_none_regret", seed=1, regret=None),
            _make_record(scenario_id="partial_none_regret", seed=2, regret=0.06),
            _make_record(scenario_id="partial_none_regret", seed=3, regret=None),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret is not None
        assert abs(sc.mean_regret - 0.06) < EXACT

    def test_partial_none_regret_cpm_consistent(self) -> None:
        # Partial-None: mean_regret_cpm equals mean_regret * 1000
        # regret values: 0.04, None, 0.08 → mean of non-None = (0.04 + 0.08) / 2 = 0.06
        records = [
            _make_record(scenario_id="partial_none_regret_cpm", seed=1, regret=0.04),
            _make_record(scenario_id="partial_none_regret_cpm", seed=2, regret=None),
            _make_record(scenario_id="partial_none_regret_cpm", seed=3, regret=0.08),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret is not None
        assert sc.mean_regret_cpm is not None
        assert abs(sc.mean_regret - 0.06) < EXACT
        assert abs(sc.mean_regret_cpm - sc.mean_regret * 1000) < EXACT


# ---------------------------------------------------------------------------
# Task 1.8: compute_scorecard regret CPM
# ---------------------------------------------------------------------------


class TestComputeScorecardRegretCpm:
    """mean_regret_cpm equals mean_regret * 1000 for non-None regret values."""

    def test_regret_cpm_equals_mean_regret_times_1000_single_record(self) -> None:
        # Single record with regret=0.05 → mean_regret=0.05, mean_regret_cpm=50.0
        record = _make_record(
            scenario_id="cpm_single",
            seed=1,
            regret=0.05,
        )
        results = compute_scorecard([record])
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret is not None
        assert sc.mean_regret_cpm is not None
        assert abs(sc.mean_regret - 0.05) < EXACT
        assert abs(sc.mean_regret_cpm - 50.0) < EXACT

    def test_regret_cpm_equals_mean_regret_times_1000_multiple_records(self) -> None:
        # 3 records: regret=0.01, 0.03, 0.05 → mean_regret=0.03, cpm=30.0
        records = [
            _make_record(scenario_id="cpm_multi", seed=1, regret=0.01),
            _make_record(scenario_id="cpm_multi", seed=2, regret=0.03),
            _make_record(scenario_id="cpm_multi", seed=3, regret=0.05),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret is not None
        assert sc.mean_regret_cpm is not None
        assert abs(sc.mean_regret - 0.03) < EXACT
        assert abs(sc.mean_regret_cpm - 30.0) < EXACT

    def test_regret_cpm_is_exactly_mean_regret_times_1000(self) -> None:
        # Invariant: mean_regret_cpm == mean_regret * 1000 exactly
        # Use a value that is not a round number: regret=0.007
        record = _make_record(
            scenario_id="cpm_invariant",
            seed=1,
            regret=0.007,
        )
        results = compute_scorecard([record])
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret is not None
        assert sc.mean_regret_cpm is not None
        assert abs(sc.mean_regret_cpm - sc.mean_regret * 1000) < EXACT

    def test_zero_regret_cpm_is_zero(self) -> None:
        # Zero regret → mean_regret_cpm is 0.0, not None
        record = _make_record(
            scenario_id="cpm_zero",
            seed=1,
            regret=0.0,
        )
        results = compute_scorecard([record])
        assert len(results) == 1
        sc = results[0]
        assert sc.mean_regret is not None
        assert sc.mean_regret_cpm is not None
        assert abs(sc.mean_regret_cpm - 0.0) < EXACT


# ---------------------------------------------------------------------------
# Task 1.9: compute_scorecard mixed analysis modes
# ---------------------------------------------------------------------------


class TestComputeScorecardMixedAnalysisModes:
    """n_records_total > n_records_used when non-HONEST_ESTIMATE records present."""

    def test_n_records_total_counts_all_records(self) -> None:
        # 2 HONEST_ESTIMATE + 2 EXPLORATORY → n_records_total=4, n_records_used=2
        records = [
            _make_record(scenario_id="mixed_modes", seed=1, analysis_mode=ClaimLevel.HONEST_ESTIMATE),
            _make_record(scenario_id="mixed_modes", seed=2, analysis_mode=ClaimLevel.HONEST_ESTIMATE),
            _make_record(scenario_id="mixed_modes", seed=3, analysis_mode=ClaimLevel.EXPLORATORY),
            _make_record(scenario_id="mixed_modes", seed=4, analysis_mode=ClaimLevel.EXPLORATORY),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.n_records_total == 4

    def test_n_records_used_counts_only_honest_estimate(self) -> None:
        # 2 HONEST_ESTIMATE + 2 EXPLORATORY → n_records_used=2
        records = [
            _make_record(scenario_id="mixed_modes_used", seed=1, analysis_mode=ClaimLevel.HONEST_ESTIMATE),
            _make_record(scenario_id="mixed_modes_used", seed=2, analysis_mode=ClaimLevel.HONEST_ESTIMATE),
            _make_record(scenario_id="mixed_modes_used", seed=3, analysis_mode=ClaimLevel.EXPLORATORY),
            _make_record(scenario_id="mixed_modes_used", seed=4, analysis_mode=ClaimLevel.EXPLORATORY),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.n_records_used == 2

    def test_n_records_total_greater_than_n_records_used(self) -> None:
        # Filtering is explicit: total > used when non-HONEST_ESTIMATE present
        records = [
            _make_record(scenario_id="mixed_gt", seed=1, analysis_mode=ClaimLevel.HONEST_ESTIMATE),
            _make_record(scenario_id="mixed_gt", seed=2, analysis_mode=ClaimLevel.EXPLORATORY),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        assert sc.n_records_total > sc.n_records_used

    def test_metrics_computed_only_from_honest_estimate_records(self) -> None:
        # HONEST_ESTIMATE records: effect=0.05, estimated_lift=0.05 (bias=0)
        # EXPLORATORY record: effect=0.05, estimated_lift=0.20 (would inflate bias if included)
        records = [
            _make_record(
                scenario_id="mixed_metrics",
                seed=1,
                analysis_mode=ClaimLevel.HONEST_ESTIMATE,
                effect=0.05,
                estimated_lift=0.05,
                regret=0.0,
            ),
            _make_record(
                scenario_id="mixed_metrics",
                seed=2,
                analysis_mode=ClaimLevel.HONEST_ESTIMATE,
                effect=0.05,
                estimated_lift=0.05,
                regret=0.0,
            ),
            _make_record(
                scenario_id="mixed_metrics",
                seed=3,
                analysis_mode=ClaimLevel.EXPLORATORY,
                effect=0.05,
                estimated_lift=0.20,
                regret=0.15,
            ),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        sc = results[0]
        # bias from HONEST_ESTIMATE only: mean(0.0, 0.0) = 0.0
        assert sc.bias is not None
        assert abs(sc.bias - 0.0) < EXACT
        # mean_regret from HONEST_ESTIMATE only: mean(0.0, 0.0) = 0.0
        assert sc.mean_regret is not None
        assert abs(sc.mean_regret - 0.0) < EXACT


# ---------------------------------------------------------------------------
# Task 3.2: DecisionSummary cell_regret field
# ---------------------------------------------------------------------------


class TestDecisionSummaryCellRegret:
    """cell_regret field on DecisionSummary via compute_scorecard."""

    def test_correct_decision_cell_has_zero_mean_and_median(self) -> None:
        # SHIP→SHIP is a correct decision; regret for these records is 0.0
        # => cell_regret["ship"]["ship"] must have mean=0.0 and median=0.0
        records = [
            _make_record(
                scenario_id="cell_regret_correct",
                seed=1,
                decision=Decision.SHIP,
                oracle_decision=Decision.SHIP,
                decision_correct=True,
                regret=0.0,
            ),
            _make_record(
                scenario_id="cell_regret_correct",
                seed=2,
                decision=Decision.SHIP,
                oracle_decision=Decision.SHIP,
                decision_correct=True,
                regret=0.0,
            ),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        ds = results[0].decision_summary
        cell = ds.cell_regret[Decision.SHIP.value][Decision.SHIP.value]
        assert cell.mean == 0.0
        assert cell.median == 0.0

    def test_false_ship_cell_mean_and_median_computed_from_regrets(self) -> None:
        # oracle=CONTINUE, actual=SHIP with regret values [0.01, 0.02, 0.03]
        # => mean=0.02, median=0.02
        records = [
            _make_record(
                scenario_id="cell_regret_false_ship",
                seed=1,
                decision=Decision.SHIP,
                oracle_decision=Decision.CONTINUE,
                decision_correct=False,
                regret=0.01,
            ),
            _make_record(
                scenario_id="cell_regret_false_ship",
                seed=2,
                decision=Decision.SHIP,
                oracle_decision=Decision.CONTINUE,
                decision_correct=False,
                regret=0.02,
            ),
            _make_record(
                scenario_id="cell_regret_false_ship",
                seed=3,
                decision=Decision.SHIP,
                oracle_decision=Decision.CONTINUE,
                decision_correct=False,
                regret=0.03,
            ),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        ds = results[0].decision_summary
        cell = ds.cell_regret[Decision.CONTINUE.value][Decision.SHIP.value]
        assert abs(cell.mean - 0.02) < EXACT
        assert abs(cell.median - 0.02) < EXACT

    def test_absent_cell_returns_none_via_get(self) -> None:
        # No records with oracle=STOP, actual=SHIP
        # => cell_regret.get("stop", {}).get("ship") must be None (key absent)
        records = [
            _make_record(
                scenario_id="cell_regret_sparse",
                seed=1,
                decision=Decision.SHIP,
                oracle_decision=Decision.SHIP,
                decision_correct=True,
                regret=0.0,
            ),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        ds = results[0].decision_summary
        result = ds.cell_regret.get(Decision.STOP.value, {}).get(Decision.SHIP.value)
        assert result is None

    def test_cell_regret_keys_match_decision_matrix_keys(self) -> None:
        # cell_regret outer/inner keys must exactly match decision_matrix outer/inner keys
        records = [
            _make_record(
                scenario_id="cell_regret_parity",
                seed=1,
                decision=Decision.SHIP,
                oracle_decision=Decision.SHIP,
                decision_correct=True,
                regret=0.0,
            ),
            _make_record(
                scenario_id="cell_regret_parity",
                seed=2,
                decision=Decision.SHIP,
                oracle_decision=Decision.CONTINUE,
                decision_correct=False,
                regret=0.05,
            ),
            _make_record(
                scenario_id="cell_regret_parity",
                seed=3,
                decision=Decision.CONTINUE,
                oracle_decision=Decision.SHIP,
                decision_correct=False,
                regret=0.03,
            ),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        ds = results[0].decision_summary
        # Outer keys match
        assert set(ds.cell_regret.keys()) == set(ds.decision_matrix.keys())
        # Inner keys match for each outer key
        for oracle_key in ds.decision_matrix:
            assert set(ds.cell_regret[oracle_key].keys()) == set(ds.decision_matrix[oracle_key].keys())

    def test_empty_records_produces_empty_cell_regret(self) -> None:
        # No records → empty decision_matrix and empty cell_regret
        results = compute_scorecard([])
        assert results == []

    def test_cell_regret_values_are_cellregretstats_instances(self) -> None:
        # Values in cell_regret must be CellRegretStats instances
        records = [
            _make_record(
                scenario_id="cell_regret_type_check",
                seed=1,
                decision=Decision.SHIP,
                oracle_decision=Decision.SHIP,
                decision_correct=True,
                regret=0.0,
            ),
        ]
        results = compute_scorecard(records)
        assert len(results) == 1
        ds = results[0].decision_summary
        for actual_map in ds.cell_regret.values():
            for stats in actual_map.values():
                assert isinstance(stats, CellRegretStats)


# ---------------------------------------------------------------------------
# Task 3.4: compute_scorecard cell_regret propagation
# ---------------------------------------------------------------------------


class TestComputeScorecardCellRegretPropagation:
    """Scorecards produced by compute_scorecard include cell_regret from DecisionSummary."""

    def test_scorecard_decision_summary_has_cell_regret_field(self) -> None:
        # Scorecard's decision_summary must have a cell_regret attribute
        record = _make_record(
            scenario_id="propagation_basic",
            seed=1,
            decision=Decision.SHIP,
            oracle_decision=Decision.SHIP,
            decision_correct=True,
            regret=0.0,
        )
        results = compute_scorecard([record])
        assert len(results) == 1
        ds = results[0].decision_summary
        assert hasattr(ds, "cell_regret")

    def test_cell_regret_is_dict_of_dicts(self) -> None:
        # cell_regret must be a dict of dicts
        record = _make_record(
            scenario_id="propagation_type",
            seed=1,
            decision=Decision.SHIP,
            oracle_decision=Decision.SHIP,
            decision_correct=True,
            regret=0.0,
        )
        results = compute_scorecard([record])
        assert len(results) == 1
        ds = results[0].decision_summary
        assert isinstance(ds.cell_regret, dict)
        for v in ds.cell_regret.values():
            assert isinstance(v, dict)

    def test_mixed_scenarios_each_have_independent_cell_regret(self) -> None:
        # Two scenarios with different decision patterns; each gets its own cell_regret
        records = [
            # scenario_alpha: all SHIP→SHIP correct
            _make_record(
                scenario_id="scenario_alpha",
                seed=1,
                decision=Decision.SHIP,
                oracle_decision=Decision.SHIP,
                decision_correct=True,
                regret=0.0,
            ),
            _make_record(
                scenario_id="scenario_alpha",
                seed=2,
                decision=Decision.SHIP,
                oracle_decision=Decision.SHIP,
                decision_correct=True,
                regret=0.0,
            ),
            # scenario_beta: false ship (oracle=CONTINUE, actual=SHIP)
            _make_record(
                scenario_id="scenario_beta",
                seed=1,
                decision=Decision.SHIP,
                oracle_decision=Decision.CONTINUE,
                decision_correct=False,
                regret=0.10,
            ),
        ]
        results = compute_scorecard(records)
        assert len(results) == 2
        by_id = {sc.scenario_id: sc for sc in results}

        # scenario_alpha has only SHIP→SHIP cell
        alpha_cr = by_id["scenario_alpha"].decision_summary.cell_regret
        assert list(alpha_cr.keys()) == [Decision.SHIP.value]
        assert list(alpha_cr[Decision.SHIP.value].keys()) == [Decision.SHIP.value]
        alpha_cell = alpha_cr[Decision.SHIP.value][Decision.SHIP.value]
        assert alpha_cell.mean == 0.0
        assert alpha_cell.median == 0.0

        # scenario_beta has only CONTINUE→SHIP cell
        beta_cr = by_id["scenario_beta"].decision_summary.cell_regret
        assert list(beta_cr.keys()) == [Decision.CONTINUE.value]
        assert list(beta_cr[Decision.CONTINUE.value].keys()) == [Decision.SHIP.value]
        beta_cell = beta_cr[Decision.CONTINUE.value][Decision.SHIP.value]
        assert abs(beta_cell.mean - 0.10) < EXACT
        assert abs(beta_cell.median - 0.10) < EXACT
