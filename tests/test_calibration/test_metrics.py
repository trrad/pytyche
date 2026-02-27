"""
Tests for pytyche.calibration.metrics — oracle policy and scorecard computation.

TDD: Tests were written before production code.
"""

from __future__ import annotations

import pytest

from pytyche.calibration.record import CalibrationRecord
from pytyche.calibration.scenarios import (
    CANNIBALIZATION,
    NEAR_NULL,
    REVERSAL,
    SMALL_POSITIVE,
)
from pytyche.calibration.metrics import (
    compute_scorecard_metrics,
    evaluate_decision,
    oracle_decision,
)
from tests.conftest import EXACT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_record(**kwargs) -> CalibrationRecord:
    """Minimal valid CalibrationRecord with oracle-relevant defaults."""
    defaults = dict(
        scenario_id="scenario-001",
        seed=42,
        analysis_mode="honest_estimate",
        split_seed=7,
        split_ratio=0.5,
        effect=0.05,
        metric_id="conversion_rate",
        metric_family="binary",
        effect_components={"conv_effect": 0.05},
        estimator_id="causal_forest_dml",
        estimator_config_hash=None,
        est_lift_mean=0.048,
        ci_low=0.01,
        ci_high=0.09,
        p_positive=0.92,
        expected_loss=0.003,
        decision="ship",
        decision_correct=None,
        regret=None,
        regret_cpm=None,
        selection_gap=None,
        harmful_segment_detected=False,
        segment_deployable=True,
    )
    defaults.update(kwargs)
    return CalibrationRecord(**defaults)


# ---------------------------------------------------------------------------
# TestOracleDecision
# ---------------------------------------------------------------------------


class TestOracleDecision:
    def test_returns_ship_when_truth_above_threshold(self) -> None:
        result = oracle_decision(effect=0.015, ship_threshold=0.005, null_epsilon=0.002)
        assert result == "ship"

    def test_returns_stop_when_truth_below_negative_epsilon(self) -> None:
        result = oracle_decision(effect=-0.005, ship_threshold=0.005, null_epsilon=0.002)
        assert result == "stop"

    def test_returns_continue_in_null_zone(self) -> None:
        # effect is above -null_epsilon but below ship_threshold
        result = oracle_decision(effect=0.001, ship_threshold=0.005, null_epsilon=0.002)
        assert result == "continue"

    def test_boundary_ship_threshold_exact_is_continue(self) -> None:
        # truth == ship_threshold: strict >, so "continue" not "ship"
        result = oracle_decision(effect=0.005, ship_threshold=0.005, null_epsilon=0.002)
        assert result == "continue"

    def test_boundary_negative_epsilon_exact_is_continue(self) -> None:
        # truth == -null_epsilon: strict <, so "continue" not "stop"
        result = oracle_decision(effect=-0.002, ship_threshold=0.005, null_epsilon=0.002)
        assert result == "continue"


# ---------------------------------------------------------------------------
# TestEvaluateDecisionCorrectness
# ---------------------------------------------------------------------------


class TestEvaluateDecisionCorrectness:
    def test_ship_correct_when_truth_above_threshold(self) -> None:
        # Oracle says "ship", decision is "ship" → correct
        oracle_cfg = SMALL_POSITIVE["oracle"]
        rec = make_record(
            effect=0.015,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is True

    def test_ship_incorrect_when_truth_below_threshold(self) -> None:
        # Critical near_null false-positive test:
        # truth is positive but below ship_threshold → oracle says "continue" → shipping is wrong
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(
            effect=0.001,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False

    def test_continue_correct_in_null_zone(self) -> None:
        # Oracle says "continue", decision is "continue" → correct
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(
            effect=0.001,
            decision="continue",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is True

    def test_stop_correct_in_null_zone(self) -> None:
        # Oracle says "continue", decision is "stop" → conservative → correct
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(
            effect=0.001,
            decision="stop",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is True

    def test_stop_correct_when_truth_negative_beyond_epsilon(self) -> None:
        # Oracle says "stop", decision is "stop" → correct
        oracle_cfg = REVERSAL["oracle"]
        rec = make_record(
            effect=-0.005,
            decision="stop",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is True

    def test_ship_incorrect_when_truth_negative(self) -> None:
        # Oracle says "stop", decision is "ship" → incorrect
        oracle_cfg = REVERSAL["oracle"]
        rec = make_record(
            effect=-0.005,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False

    def test_missed_win_when_truth_positive_but_didnt_ship(self) -> None:
        # Oracle says "ship" (truth > ship_threshold), decision is "continue" → incorrect
        oracle_cfg = SMALL_POSITIVE["oracle"]
        rec = make_record(
            effect=0.015,
            decision="continue",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False

    def test_positive_gap_zone_continue_is_correct(self) -> None:
        # truth_lift between null_epsilon and ship_threshold (positive gap zone)
        # Oracle says "continue". decision "continue" → correct
        oracle_cfg = NEAR_NULL["oracle"]  # ship_threshold=0.005, null_epsilon=0.002
        rec = make_record(
            effect=0.003,  # above null_epsilon (0.002) but below ship_threshold (0.005)
            decision="continue",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is True

    def test_positive_gap_zone_ship_is_incorrect(self) -> None:
        # truth_lift in gap zone → oracle "continue" → shipping incorrect
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(
            effect=0.003,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False

    def test_boundary_truth_equals_ship_threshold_ship_is_incorrect(self) -> None:
        # truth == ship_threshold: oracle says "continue" (strict >), so "ship" is wrong
        oracle_cfg = NEAR_NULL["oracle"]  # ship_threshold=0.005
        rec = make_record(
            effect=0.005,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False

    def test_boundary_truth_equals_negative_epsilon_stop_is_correct(self) -> None:
        # truth == -null_epsilon: oracle says "continue" (strict <) → "stop" is conservative → correct
        oracle_cfg = REVERSAL["oracle"]  # null_epsilon=0.002
        rec = make_record(
            effect=-0.002,
            decision="stop",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is True


# ---------------------------------------------------------------------------
# TestEvaluateDecisionRegret
# ---------------------------------------------------------------------------


class TestEvaluateDecisionRegret:
    def test_zero_regret_when_correct(self) -> None:
        # Correct decision → regret = 0.0
        oracle_cfg = SMALL_POSITIVE["oracle"]
        rec = make_record(
            effect=0.015,
            expected_loss=0.003,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is True
        assert abs(result.regret - 0.0) < EXACT

    def test_regret_zero_on_false_ship_with_positive_truth(self) -> None:
        # False ship with positive truth_lift: oracle says "continue" (below
        # ship_threshold) but shipping a beneficial treatment causes no harm.
        # regret = max(-truth_lift, 0.0) = max(-0.001, 0.0) = 0.0
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(
            effect=0.001,
            expected_loss=0.004,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False
        assert abs(result.regret - 0.0) < EXACT

    def test_regret_equals_negated_truth_on_false_ship_with_negative_truth(self) -> None:
        # False ship with negative truth_lift: shipped a harmful treatment.
        # regret = max(-(-0.005), 0.0) = 0.005
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(
            effect=-0.005,
            expected_loss=0.004,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False
        assert abs(result.regret - 0.005) < EXACT

    def test_regret_equals_effect_on_missed_win(self) -> None:
        # Missed win (truth > ship_threshold, didn't ship) → regret = max(effect, 0.0)
        oracle_cfg = SMALL_POSITIVE["oracle"]
        rec = make_record(
            effect=0.015,
            expected_loss=0.001,
            decision="continue",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert result.decision_correct is False
        assert abs(result.regret - 0.015) < EXACT

    def test_regret_cpm_is_regret_times_1000(self) -> None:
        # False ship with negative truth → regret = 0.005, regret_cpm = 5.0
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(
            effect=-0.005,
            expected_loss=0.004,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert abs(result.regret_cpm - result.regret * 1000.0) < EXACT
        assert abs(result.regret - 0.005) < EXACT

    def test_regret_cpm_is_zero_on_correct_decision(self) -> None:
        oracle_cfg = SMALL_POSITIVE["oracle"]
        rec = make_record(
            effect=0.015,
            expected_loss=0.002,
            decision="ship",
        )
        result = evaluate_decision(rec, oracle_cfg)
        assert abs(result.regret_cpm - 0.0) < EXACT


# ---------------------------------------------------------------------------
# TestEvaluateDecisionContract
# ---------------------------------------------------------------------------


class TestEvaluateDecisionContract:
    def test_returns_calibration_record(self) -> None:
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record()
        result = evaluate_decision(rec, oracle_cfg)
        assert isinstance(result, CalibrationRecord)

    def test_returns_new_object_not_same_reference(self) -> None:
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record()
        result = evaluate_decision(rec, oracle_cfg)
        assert result is not rec

    def test_does_not_mutate_input_record(self) -> None:
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(decision_correct=None, regret=None, regret_cpm=None)
        _ = evaluate_decision(rec, oracle_cfg)
        # Original record must not be modified
        assert rec.decision_correct is None
        assert rec.regret is None
        assert rec.regret_cpm is None

    def test_preserves_selection_gap(self) -> None:
        # evaluate_decision must not overwrite selection_gap
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(selection_gap=0.007)
        result = evaluate_decision(rec, oracle_cfg)
        assert result.selection_gap == 0.007

    def test_preserves_other_fields(self) -> None:
        oracle_cfg = NEAR_NULL["oracle"]
        rec = make_record(scenario_id="my-scenario", seed=99, split_ratio=0.8)
        result = evaluate_decision(rec, oracle_cfg)
        assert result.scenario_id == "my-scenario"
        assert result.seed == 99
        assert abs(result.split_ratio - 0.8) < EXACT


# ---------------------------------------------------------------------------
# TestEvaluateDecisionWithPresets
# ---------------------------------------------------------------------------


class TestEvaluateDecisionWithPresets:
    @pytest.mark.parametrize(
        "scenario, effect, decision, expected_correct",
        [
            # NEAR_NULL: truth=0.001, ship_threshold=0.005, null_epsilon=0.002
            # Oracle: continue. Ship → wrong. Continue → right.
            ("near_null", 0.001, "ship", False),
            ("near_null", 0.001, "continue", True),
            # SMALL_POSITIVE: truth=0.015, ship_threshold=0.005
            # Oracle: ship. Ship → right. Continue → wrong.
            ("small_positive", 0.015, "ship", True),
            ("small_positive", 0.015, "continue", False),
            # CANNIBALIZATION: truth~0.71, ship_threshold=1.00, null_epsilon=0.20
            # Oracle: continue (0.71 > 1.00? No; 0.71 < -0.20? No)
            ("cannibalization", 0.71, "continue", True),
            ("cannibalization", 0.71, "ship", False),
            # REVERSAL: truth=-0.005, ship_threshold=0.005, null_epsilon=0.002
            # Oracle: stop (-0.005 < -0.002? Yes)
            ("reversal", -0.005, "stop", True),
        ],
    )
    def test_preset_scenarios(
        self,
        scenario: str,
        effect: float,
        decision: str,
        expected_correct: bool,
    ) -> None:
        scenario_map = {
            "near_null": NEAR_NULL,
            "small_positive": SMALL_POSITIVE,
            "cannibalization": CANNIBALIZATION,
            "reversal": REVERSAL,
        }
        oracle_cfg = scenario_map[scenario]["oracle"]
        rec = make_record(effect=effect, decision=decision)  # type: ignore[arg-type]
        result = evaluate_decision(rec, oracle_cfg)
        if expected_correct:
            assert result.decision_correct is True
        else:
            assert result.decision_correct is False


# ---------------------------------------------------------------------------
# TestComputeScorecardMetrics
# ---------------------------------------------------------------------------


class TestComputeScorecardMetrics:
    def test_returns_empty_dict_for_empty_input(self) -> None:
        result = compute_scorecard_metrics([])
        assert result == {}

    def test_coverage_rate_all_covering(self) -> None:
        # All records have truth_lift inside [ci_low, ci_high]
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                ci_low=0.01,
                ci_high=0.09,
                est_lift_mean=0.05,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
            for _ in range(3)
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["coverage_rate"] - 1.0) < EXACT

    def test_coverage_rate_none_covering(self) -> None:
        # No records have truth_lift inside CI
        records = [
            make_record(
                scenario_id="s1",
                effect=0.20,
                ci_low=0.01,
                ci_high=0.09,
                est_lift_mean=0.05,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
            for _ in range(3)
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["coverage_rate"] - 0.0) < EXACT

    def test_coverage_rate_partial(self) -> None:
        # 1 of 2 records covers truth
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                ci_low=0.01,
                ci_high=0.09,
                est_lift_mean=0.05,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
            make_record(
                scenario_id="s1",
                effect=0.20,
                ci_low=0.01,
                ci_high=0.09,
                est_lift_mean=0.05,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["coverage_rate"] - 0.5) < EXACT

    def test_bias_zero_when_perfect(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                est_lift_mean=0.05,
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["bias"]) < EXACT

    def test_bias_positive_when_overestimating(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                est_lift_mean=0.08,
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
        ]
        result = compute_scorecard_metrics(records)
        assert result["s1"]["bias"] > 0.0

    def test_bias_negative_when_underestimating(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                est_lift_mean=0.02,
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
        ]
        result = compute_scorecard_metrics(records)
        assert result["s1"]["bias"] < 0.0

    def test_rmse_zero_when_perfect(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                est_lift_mean=0.05,
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["rmse"]) < EXACT

    def test_rmse_positive_when_error(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                est_lift_mean=0.08,
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
        ]
        result = compute_scorecard_metrics(records)
        assert result["s1"]["rmse"] > 0.0

    def test_false_ship_rate(self) -> None:
        # 1 false ship out of 2 records
        records = [
            make_record(
                scenario_id="s1",
                decision="ship",
                decision_correct=False,
                regret=0.003,
                regret_cpm=3.0,
            ),
            make_record(
                scenario_id="s1",
                decision="ship",
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["false_ship_rate"] - 0.5) < EXACT

    def test_missed_win_rate(self) -> None:
        # 1 missed win out of 2 records
        records = [
            make_record(
                scenario_id="s1",
                decision="continue",
                decision_correct=False,
                regret=0.01,
                regret_cpm=10.0,
            ),
            make_record(
                scenario_id="s1",
                decision="ship",
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["missed_win_rate"] - 0.5) < EXACT

    def test_mean_regret_and_regret_cpm(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                decision="ship",
                decision_correct=False,
                regret=0.004,
                regret_cpm=4.0,
            ),
            make_record(
                scenario_id="s1",
                decision="continue",
                decision_correct=True,
                regret=0.002,
                regret_cpm=2.0,
            ),
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["mean_regret"] - 0.003) < EXACT
        assert abs(result["s1"]["mean_regret_cpm"] - 3.0) < EXACT

    def test_harm_detection_rate(self) -> None:
        # 2 detected out of 3
        records = [
            make_record(scenario_id="s1", harmful_segment_detected=True, decision_correct=True, regret=0.0, regret_cpm=0.0),
            make_record(scenario_id="s1", harmful_segment_detected=True, decision_correct=True, regret=0.0, regret_cpm=0.0),
            make_record(scenario_id="s1", harmful_segment_detected=False, decision_correct=True, regret=0.0, regret_cpm=0.0),
        ]
        result = compute_scorecard_metrics(records)
        # 2/3 ≈ 0.6667
        assert abs(result["s1"]["harm_detection_rate"] - 2.0 / 3.0) < 1e-10

    def test_filters_to_honest_estimate_only(self) -> None:
        # explore records should be excluded
        records = [
            make_record(
                scenario_id="s1",
                analysis_mode="honest_estimate",
                effect=0.05,
                est_lift_mean=0.05,
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
            make_record(
                scenario_id="s1",
                analysis_mode="explore",
                effect=0.05,
                est_lift_mean=0.10,  # would inflate bias if included
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
        ]
        result = compute_scorecard_metrics(records)
        # Only the honest_estimate record: bias = 0.05 - 0.05 = 0.0
        assert abs(result["s1"]["bias"]) < EXACT

    def test_mean_selection_gap_none_when_all_none(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                selection_gap=None,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
        ]
        result = compute_scorecard_metrics(records)
        assert result["s1"]["mean_selection_gap"] is None

    def test_unevaluated_records_dilute_rates(self) -> None:
        """Records with decision_correct=None count toward denominator but
        not toward false_ship or missed_win numerators.  This is intentional:
        the scorecard runs after evaluate_decision, so all records should be
        filled.  If they aren't, the diluted rate is conservative (lower)."""
        records = [
            make_record(
                scenario_id="s1",
                decision="ship",
                decision_correct=False,  # false ship
                regret=0.01,
                regret_cpm=10.0,
            ),
            make_record(
                scenario_id="s1",
                decision="ship",
                decision_correct=None,  # unevaluated — not counted as false ship
                regret=None,
                regret_cpm=None,
            ),
        ]
        result = compute_scorecard_metrics(records)
        # 1 false ship out of 2 total records = 0.5, not 1.0
        assert abs(result["s1"]["false_ship_rate"] - 0.5) < EXACT

    def test_returns_all_nine_keys(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            )
        ]
        result = compute_scorecard_metrics(records)
        expected_keys = {
            "coverage_rate",
            "bias",
            "rmse",
            "false_ship_rate",
            "missed_win_rate",
            "mean_regret",
            "mean_regret_cpm",
            "mean_selection_gap",
            "harm_detection_rate",
        }
        assert set(result["s1"].keys()) == expected_keys


# ---------------------------------------------------------------------------
# TestComputeScorecardMetricsGrouping
# ---------------------------------------------------------------------------


class TestComputeScorecardMetricsGrouping:
    def test_groups_by_scenario_id(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                est_lift_mean=0.05,
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
            make_record(
                scenario_id="s2",
                effect=0.10,
                est_lift_mean=0.10,
                ci_low=0.05,
                ci_high=0.15,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
        ]
        result = compute_scorecard_metrics(records)
        assert "s1" in result
        assert "s2" in result

    def test_multiple_scenarios_produce_separate_entries(self) -> None:
        records = [
            make_record(
                scenario_id="s1",
                effect=0.05,
                est_lift_mean=0.08,  # bias = 0.03
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
            make_record(
                scenario_id="s2",
                effect=0.05,
                est_lift_mean=0.05,  # bias = 0.0
                ci_low=0.01,
                ci_high=0.09,
                decision_correct=True,
                regret=0.0,
                regret_cpm=0.0,
            ),
        ]
        result = compute_scorecard_metrics(records)
        assert abs(result["s1"]["bias"] - 0.03) < EXACT
        assert abs(result["s2"]["bias"]) < EXACT
