"""
Tests for pytyche.calibration.runner — Tasks 11.1, 11.3, and 12.1.

TDD: Tests written before production code.

Covers:
    TestSplitExperimentData  — pure unit tests on _split_experiment_data (fast/unmarked)
    TestCalibrationRunner    — @calibration: run_calibration record structure (NEAR_NULL, 2 seeds)
    TestSegmentFreeze        — @calibration: segment freeze guarantee (REVERSAL, 1 seed)
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import sqlalchemy as sa

from pytyche.calibration.record import CalibrationRecord
from pytyche.calibration.helpers import compute_raw_gate, split_experiment_data
from pytyche.calibration.runner import run_calibration

# Backward-compatible aliases
_split_experiment_data = split_experiment_data
_compute_raw_gate = compute_raw_gate
from pytyche.calibration.scenarios import NEAR_NULL, REVERSAL
from pytyche.contracts import ExperimentData, VariantData
from pytyche.db import Base
from pytyche.simulation.core import generate_custom_hte_experiment, generate_segment_experiment


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_sqlite_engine() -> sa.engine.Engine:
    """In-memory SQLite engine with pytyche schema tables."""
    engine = sa.create_engine("sqlite://", echo=False)
    with engine.connect() as conn:
        conn.execute(sa.text("ATTACH ':memory:' AS pytyche"))
        conn.commit()
    Base.metadata.create_all(engine)
    return engine


_FAST_SAMPLE = dict(draws=200, tune=100, chains=2, cores=2, random_seed=42)


def _make_analyze_fn(engine: sa.engine.Engine):
    """Build analyze_fn closure over SQLite engine with fast sampling."""
    from pytyche.analyze import analyze_from_data

    def analyze_fn(data: ExperimentData):
        return analyze_from_data(engine=engine, data=data, run_hte=False, **_FAST_SAMPLE)

    return analyze_fn


# ---------------------------------------------------------------------------
# TestSplitExperimentData — pure unit tests (fast/unmarked, no MCMC)
# ---------------------------------------------------------------------------


class TestSplitExperimentData:
    """Pure unit tests on _split_experiment_data. No MCMC. Fast tier."""

    def _make_experiment(self) -> ExperimentData:
        """Generate a small experiment with known visitor structure."""
        cfg = NEAR_NULL
        ce = cfg["conv_effect"]
        return generate_custom_hte_experiment(
            n_visitors=200,
            base_conv=cfg["base_conv"],
            feature_config=cfg["feature_config"],
            conv_effect_fn=lambda _f: ce,
            metric=cfg["metric"],
            seed=42,
        )

    def test_disjoint_visitor_ids(self) -> None:
        """discovery and estimation visitor_ids are disjoint per variant."""
        data = self._make_experiment()
        discovery, estimation = _split_experiment_data(data, split_ratio=0.5, split_seed=7)

        for disc_v, est_v in zip(discovery.variants, estimation.variants):
            disc_ids = set(disc_v.visitors["visitor_id"])
            est_ids = set(est_v.visitors["visitor_id"])
            assert disc_ids.isdisjoint(est_ids), (
                f"Variant {disc_v.name!r}: visitor_ids overlap between discovery and estimation"
            )

    def test_preserves_all_visitors(self) -> None:
        """len(discovery) + len(estimation) == len(original) per variant."""
        data = self._make_experiment()
        discovery, estimation = _split_experiment_data(data, split_ratio=0.5, split_seed=7)

        for orig_v, disc_v, est_v in zip(data.variants, discovery.variants, estimation.variants):
            total = len(disc_v.visitors) + len(est_v.visitors)
            assert total == len(orig_v.visitors), (
                f"Variant {orig_v.name!r}: {total} != {len(orig_v.visitors)} (visitors lost)"
            )

    def test_deterministic_split(self) -> None:
        """Same split_seed produces the same partition on repeated calls."""
        data = self._make_experiment()

        disc1, est1 = _split_experiment_data(data, split_ratio=0.5, split_seed=99)
        disc2, est2 = _split_experiment_data(data, split_ratio=0.5, split_seed=99)

        for v1, v2 in zip(disc1.variants, disc2.variants):
            ids1 = list(v1.visitors["visitor_id"])
            ids2 = list(v2.visitors["visitor_id"])
            assert ids1 == ids2, (
                f"Variant {v1.name!r}: discovery split is not deterministic"
            )

        for v1, v2 in zip(est1.variants, est2.variants):
            ids1 = list(v1.visitors["visitor_id"])
            ids2 = list(v2.visitors["visitor_id"])
            assert ids1 == ids2, (
                f"Variant {v1.name!r}: estimation split is not deterministic"
            )


# ---------------------------------------------------------------------------
# TestDictEffectSpecValidation — fast unit tests for runner dict-spec guards
# ---------------------------------------------------------------------------


class TestDictEffectSpecValidation:
    """Dict-shaped effect specs should fail closed with clear ValueErrors."""

    @staticmethod
    def _scenario_template() -> dict:
        return {
            "id": "dict-spec-validation",
            "description": "test scenario for dict effect spec validation",
            "metric": "conversion_rate",
            "base_conv": 0.10,
            "conv_effect": {"country": {"CA": 0.02, "US": 0.01}},
            "aov_effect": 0.0,
            "feature_config": {
                "country": {
                    "values": ["CA", "US"],
                    "weights": [0.5, 0.5],
                }
            },
            "segments": {},
            "base_aov_mu": None,
            "base_aov_sigma": None,
            "oracle": {
                "ship_threshold": 0.005,
                "null_epsilon": 0.002,
                "expected_decision": "continue",
            },
        }

    @staticmethod
    def _unused_analyze_fn(_data: ExperimentData):
        raise AssertionError("analyze_fn should not be called for invalid effect specs")

    def test_unknown_feature_in_dict_spec_raises_valueerror(self) -> None:
        cfg = self._scenario_template()
        cfg["conv_effect"] = {"unknown_feature": {"CA": 0.02}}
        with pytest.raises(ValueError, match="unknown feature"):
            run_calibration(
                scenario_config=cfg,
                seeds=[1],
                analyze_fn=self._unused_analyze_fn,
                n_visitors=100,
            )

    def test_unknown_value_in_dict_spec_raises_valueerror(self) -> None:
        cfg = self._scenario_template()
        cfg["conv_effect"] = {"country": {"CA": 0.02, "XX": 0.01}}
        with pytest.raises(ValueError, match="unknown value key"):
            run_calibration(
                scenario_config=cfg,
                seeds=[1],
                analyze_fn=self._unused_analyze_fn,
                n_visitors=100,
            )

    def test_missing_value_in_dict_spec_raises_valueerror(self) -> None:
        cfg = self._scenario_template()
        cfg["conv_effect"] = {"country": {"CA": 0.02}}  # missing US
        with pytest.raises(ValueError, match="missing value key"):
            run_calibration(
                scenario_config=cfg,
                seeds=[1],
                analyze_fn=self._unused_analyze_fn,
                n_visitors=100,
            )


# ---------------------------------------------------------------------------
# Tasks 5.1, 5.2, 5.3: Runner truth boundary tests (fail-closed + contract)
# ---------------------------------------------------------------------------


class TestRunnerTruthBoundary:
    """Tasks 5.1-5.3: Runner fail-closed truth extraction and contract fields.

    Uses a fast stub analyze_fn to avoid MCMC. Focuses on the truth extraction
    boundary, not the analysis quality.
    """

    @staticmethod
    def _stub_analyze_fn(data: ExperimentData) -> "AnalysisResult":
        """Minimal AnalysisResult stub — bypasses MCMC for truth boundary tests."""
        from datetime import datetime, timezone
        from unittest.mock import MagicMock

        from pytyche.contracts import (
            AnalysisResult,
            ComparisonResult,
            MonitoringRecommendation,
        )

        n = 100
        mock_comparison = ComparisonResult(
            variant_a="treatment",
            variant_b="control",
            method="compare_to_control",
            probability_positive=0.5,
            probability_better=0.1,
            probability_harmful=0.1,
            expected_loss_a=0.01,
            expected_loss_b=0.01,
            expected_loss_samples_a=np.zeros(n),
            expected_loss_samples_b=np.zeros(n),
            lift_ci_low=-0.1,
            lift_ci_high=0.1,
            lift_pct_samples=np.zeros(n),
            lift_dollar_samples=np.random.default_rng(42).normal(0.01, 0.02, n),
        )
        mock_monitoring = MonitoringRecommendation(
            recommendation="continue",
            expected_loss_control=0.01,
            expected_loss_treatment=0.01,
            probability_positive=0.5,
            probability_better=0.1,
            probability_harmful=0.1,
            thresholds={},
        )
        return AnalysisResult(
            experiment_id=data.experiment_id,
            metric=data.metric,
            inference_data=MagicMock(),
            comparisons=[mock_comparison],
            monitoring=mock_monitoring,
            analyzed_at=datetime.now(timezone.utc),
            hte_segments=None,
        )

    def test_records_have_effect_field(self) -> None:
        """Task 5.2: Records from runner have 'effect' field (not truth_lift)."""
        records = run_calibration(
            scenario_config=NEAR_NULL,
            seeds=[1],
            analyze_fn=self._stub_analyze_fn,
            n_visitors=200,
        )
        for r in records:
            assert hasattr(r, "effect"), "CalibrationRecord missing 'effect' field"
            assert isinstance(r.effect, float)

    def test_records_have_metric_id(self) -> None:
        """Task 5.2: Records have metric_id matching scenario metric."""
        records = run_calibration(
            scenario_config=NEAR_NULL,
            seeds=[1],
            analyze_fn=self._stub_analyze_fn,
            n_visitors=200,
        )
        for r in records:
            assert r.metric_id == NEAR_NULL["metric"]

    def test_records_have_metric_family(self) -> None:
        """Task 5.2: Records have non-empty metric_family."""
        records = run_calibration(
            scenario_config=NEAR_NULL,
            seeds=[1],
            analyze_fn=self._stub_analyze_fn,
            n_visitors=200,
        )
        for r in records:
            assert isinstance(r.metric_family, str)
            assert r.metric_family != "", "metric_family should not be empty"

    def test_records_have_effect_components(self) -> None:
        """Task 5.2: Records have non-empty effect_components dict."""
        records = run_calibration(
            scenario_config=NEAR_NULL,
            seeds=[1],
            analyze_fn=self._stub_analyze_fn,
            n_visitors=200,
        )
        for r in records:
            assert isinstance(r.effect_components, dict)
            assert len(r.effect_components) > 0, "effect_components should not be empty"

    def test_records_have_estimator_id(self) -> None:
        """Task 5.2: Records have estimator_id field."""
        records = run_calibration(
            scenario_config=NEAR_NULL,
            seeds=[1],
            analyze_fn=self._stub_analyze_fn,
            n_visitors=200,
        )
        for r in records:
            assert isinstance(r.estimator_id, str)
            assert r.estimator_id != ""

    def test_fail_closed_on_missing_truth_fields(self) -> None:
        """Task 5.1 + 5.3: Runner errors when ground_truth lacks contract fields.

        Generators that don't emit 'effect', 'metric_id', etc. must cause
        extract_calibration_truth() to raise ValueError — no silent 0.0 defaults.
        """
        from unittest.mock import patch

        real_gen = generate_custom_hte_experiment

        # Patch the generator to return data without contract fields
        def _broken_generator(**kwargs):
            data = real_gen(**kwargs)
            # Strip contract fields from ground_truth
            gt = dict(data.ground_truth)
            gt.pop("effect", None)
            gt.pop("metric_id", None)
            gt.pop("metric_family", None)
            gt.pop("effect_components", None)
            return ExperimentData(
                experiment_id=data.experiment_id,
                metric=data.metric,
                variants=data.variants,
                ground_truth=gt,
            )

        with patch(
            "pytyche.simulation.core.generate_custom_hte_experiment",
            side_effect=_broken_generator,
        ):
            with pytest.raises(ValueError, match="effect"):
                run_calibration(
                    scenario_config=NEAR_NULL,
                    seeds=[1],
                    analyze_fn=self._stub_analyze_fn,
                    n_visitors=200,
                )

    def test_no_silent_fallback_on_missing_ground_truth(self) -> None:
        """Task 5.3: Runner does not silently produce records with effect=0.0
        when ground_truth is missing — it must raise."""
        from unittest.mock import patch

        real_gen = generate_custom_hte_experiment

        # Patch generator to return data with empty ground_truth
        def _empty_gt_generator(**kwargs):
            data = real_gen(**kwargs)
            return ExperimentData(
                experiment_id=data.experiment_id,
                metric=data.metric,
                variants=data.variants,
                ground_truth={},
            )

        with patch(
            "pytyche.simulation.core.generate_custom_hte_experiment",
            side_effect=_empty_gt_generator,
        ):
            with pytest.raises(ValueError):
                run_calibration(
                    scenario_config=NEAR_NULL,
                    seeds=[1],
                    analyze_fn=self._stub_analyze_fn,
                    n_visitors=200,
                )


# ---------------------------------------------------------------------------
# TestCalibrationRunner — calibration-marked integration tests (NEAR_NULL)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def near_null_records() -> list[CalibrationRecord]:
    """Run calibration on NEAR_NULL with 2 seeds. Module-scope — runs once."""
    engine = _make_sqlite_engine()
    analyze_fn = _make_analyze_fn(engine)
    cfg = NEAR_NULL
    records = run_calibration(
        scenario_config=cfg,
        seeds=[1, 2],
        analyze_fn=analyze_fn,
        n_visitors=400,
        split_ratio=0.5,
    )
    return records


@pytest.mark.calibration
class TestCalibrationRunner:
    """Integration tests for run_calibration using NEAR_NULL scenario (2 seeds)."""

    def test_returns_list_of_records(self, near_null_records: list[CalibrationRecord]) -> None:
        """run_calibration returns a list of CalibrationRecord instances."""
        records = near_null_records
        assert isinstance(records, list)
        assert all(isinstance(r, CalibrationRecord) for r in records)

    def test_emits_two_records_per_seed(self, near_null_records: list[CalibrationRecord]) -> None:
        """With 2 seeds, runner emits exactly 4 records total."""
        assert len(near_null_records) == 4

    def test_each_seed_has_explore_and_honest(self, near_null_records: list[CalibrationRecord]) -> None:
        """Each seed produces one explore record and one honest_estimate record."""
        from collections import defaultdict
        by_seed: dict[int, list[str]] = defaultdict(list)
        for r in near_null_records:
            by_seed[r.seed].append(r.analysis_mode)

        for seed, modes in by_seed.items():
            assert "explore" in modes, f"Seed {seed}: no explore record"
            assert "honest_estimate" in modes, f"Seed {seed}: no honest_estimate record"

    def test_honest_estimate_has_decision_correct(self, near_null_records: list[CalibrationRecord]) -> None:
        """honest_estimate records have decision_correct not None."""
        honest = [r for r in near_null_records if r.analysis_mode == "honest_estimate"]
        assert honest, "No honest_estimate records found"
        for r in honest:
            assert r.decision_correct is not None, (
                f"Seed {r.seed}: honest_estimate has decision_correct=None"
            )

    def test_explore_has_no_decision_correct(self, near_null_records: list[CalibrationRecord]) -> None:
        """explore records have decision_correct=None (not evaluated by oracle)."""
        explore = [r for r in near_null_records if r.analysis_mode == "explore"]
        assert explore, "No explore records found"
        for r in explore:
            assert r.decision_correct is None, (
                f"Seed {r.seed}: explore has decision_correct={r.decision_correct!r} (expected None)"
            )

    def test_scenario_id_matches_config(self, near_null_records: list[CalibrationRecord]) -> None:
        """scenario_id on every record matches NEAR_NULL['id']."""
        for r in near_null_records:
            assert r.scenario_id == NEAR_NULL["id"]

    def test_effect_matches_ground_truth(self, near_null_records: list[CalibrationRecord]) -> None:
        """effect is approximately NEAR_NULL conv_effect (0.001)."""
        for r in near_null_records:
            assert abs(r.effect - NEAR_NULL["conv_effect"]) < 1e-6, (
                f"Seed {r.seed}: effect={r.effect!r}, expected ~{NEAR_NULL['conv_effect']}"
            )

    def test_split_ratio_stored(self, near_null_records: list[CalibrationRecord]) -> None:
        """split_ratio on every record equals 0.5."""
        for r in near_null_records:
            assert r.split_ratio == 0.5

    def test_decision_is_valid_literal(self, near_null_records: list[CalibrationRecord]) -> None:
        """decision field is one of ('ship', 'continue', 'stop')."""
        valid = {"ship", "continue", "stop"}
        for r in near_null_records:
            assert r.decision in valid, f"Seed {r.seed}: invalid decision {r.decision!r}"

    def test_records_are_json_serializable(self, near_null_records: list[CalibrationRecord]) -> None:
        """to_dict() output is JSON-serializable for all records."""
        for r in near_null_records:
            serialized = json.dumps(r.to_dict())
            assert isinstance(serialized, str)


# ---------------------------------------------------------------------------
# TestSegmentFreeze — calibration-marked, REVERSAL segment integrity
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reversal_records() -> list[CalibrationRecord]:
    """Run calibration on REVERSAL with 1 seed. Module-scope — runs once."""
    engine = _make_sqlite_engine()
    analyze_fn = _make_analyze_fn(engine)
    cfg = REVERSAL
    records = run_calibration(
        scenario_config=cfg,
        seeds=[42],
        analyze_fn=analyze_fn,
        n_visitors=600,
        split_ratio=0.5,
    )
    return records


@pytest.mark.calibration
class TestSegmentFreeze:
    """Integration test verifying segment freeze guarantee via REVERSAL scenario."""

    def test_reversal_has_harmful_segment_detected(
        self, reversal_records: list[CalibrationRecord]
    ) -> None:
        """honest_estimate records from REVERSAL have harmful_segment_detected not None.

        This proves HTE ran on the discovery sample and segments were evaluated.
        """
        honest = [r for r in reversal_records if r.analysis_mode == "honest_estimate"]
        assert len(honest) >= 1, "No honest_estimate records in REVERSAL output"
        for r in honest:
            assert r.harmful_segment_detected is not None, (
                "honest_estimate record has harmful_segment_detected=None "
                "(HTE did not run or was not evaluated)"
            )

    def test_reversal_emits_two_records_per_seed(
        self, reversal_records: list[CalibrationRecord]
    ) -> None:
        """With 1 seed, REVERSAL emits exactly 2 records (explore + honest_estimate)."""
        assert len(reversal_records) == 2
        modes = {r.analysis_mode for r in reversal_records}
        assert modes == {"explore", "honest_estimate"}

    def test_reversal_selection_gap_not_none(
        self, reversal_records: list[CalibrationRecord]
    ) -> None:
        """REVERSAL discovers segments, so selection_gap must be non-None."""
        honest = [r for r in reversal_records if r.analysis_mode == "honest_estimate"]
        for r in honest:
            assert r.selection_gap is not None, (
                "honest_estimate record has selection_gap=None despite HTE segments discovered"
            )


# ---------------------------------------------------------------------------
# TestComputeRawGate — fast unit test for segment-level GATE computation
# ---------------------------------------------------------------------------


class TestComputeRawGate:
    """Unit tests for _compute_raw_gate (no MCMC)."""

    def test_raw_gate_matches_conversion_difference(self) -> None:
        """Raw GATE is treatment conv rate minus control conv rate within segment."""
        from pytyche.contracts import SegmentResult

        # Build a small experiment where "segment=loyal_customers" has known conversion rates.
        data = generate_segment_experiment(
            n_visitors=2000,
            segments=REVERSAL["segments"],
            metric="conversion_rate",
            seed=42,
        )
        segment = SegmentResult(
            description="segment = loyal_customers",
            feature_rules={"segment": "loyal_customers"},
            gate_estimate=0.0,  # placeholder — not used by _compute_raw_gate
            gate_ci_low=0.0,
            gate_ci_high=0.0,
            segment_size=0,
            segment_pct=0.0,
        )
        raw_gate = _compute_raw_gate(data, segment)
        assert raw_gate is not None

        # Verify by manual computation
        from pytyche.analyze import filter_visitors_by_segment

        filtered = filter_visitors_by_segment(data, segment)
        ctrl = filtered.variants[0]
        treat = filtered.variants[1]
        expected = (treat.n_conversions / treat.n_visitors) - (ctrl.n_conversions / ctrl.n_visitors)
        assert abs(raw_gate - expected) < 1e-10

    def test_raises_on_non_two_variants(self) -> None:
        """_compute_raw_gate raises ValueError when variants != 2."""
        import pandas as pd

        from pytyche.contracts import SegmentResult

        # Build ExperimentData with 3 variants.
        visitors = pd.DataFrame({
            "visitor_id": range(30),
            "converted": [1] * 15 + [0] * 15,
            "revenue": [10.0] * 15 + [0.0] * 15,
            "segment": ["target"] * 30,
        })
        data = ExperimentData(
            experiment_id="test-3v",
            metric="conversion_rate",
            variants=[
                VariantData(name="control", visitors=visitors[:10], n_visitors=10, n_conversions=5, total_revenue=50.0),
                VariantData(name="treatment_a", visitors=visitors[10:20], n_visitors=10, n_conversions=5, total_revenue=50.0),
                VariantData(name="treatment_b", visitors=visitors[20:], n_visitors=10, n_conversions=5, total_revenue=50.0),
            ],
        )
        segment = SegmentResult(
            description="segment = target",
            feature_rules={"segment": "target"},
            gate_estimate=0.0, gate_ci_low=0.0, gate_ci_high=0.0,
            segment_size=0, segment_pct=0.0,
        )
        with pytest.raises(ValueError, match="exactly 2 variants"):
            _compute_raw_gate(data, segment)

    def test_returns_none_for_zero_support_segment(self) -> None:
        """_compute_raw_gate returns None when segment has zero visitors in a variant."""
        import pandas as pd

        from pytyche.contracts import SegmentResult

        # Build ExperimentData where no visitor matches the segment rule.
        visitors = pd.DataFrame({
            "visitor_id": range(20),
            "converted": [1] * 10 + [0] * 10,
            "revenue": [10.0] * 10 + [0.0] * 10,
            "segment": ["other"] * 20,  # no "target" visitors
        })
        data = ExperimentData(
            experiment_id="test-nosup",
            metric="conversion_rate",
            variants=[
                VariantData(name="control", visitors=visitors[:10], n_visitors=10, n_conversions=5, total_revenue=50.0),
                VariantData(name="treatment", visitors=visitors[10:], n_visitors=10, n_conversions=5, total_revenue=50.0),
            ],
        )
        segment = SegmentResult(
            description="segment = target",
            feature_rules={"segment": "target"},
            gate_estimate=0.0, gate_ci_low=0.0, gate_ci_high=0.0,
            segment_size=0, segment_pct=0.0,
        )
        result = _compute_raw_gate(data, segment)
        assert result is None


# ---------------------------------------------------------------------------
# TestAnalyzeFnGuard — fast unit test for run_hte=True guard
# ---------------------------------------------------------------------------


class TestAnalyzeFnGuard:
    """Unit test: analyze_fn returning hte_segments raises ValueError."""

    def test_raises_when_analyze_fn_returns_hte_segments(self) -> None:
        """run_calibration raises if analyze_fn returns non-None hte_segments."""
        from datetime import datetime, timezone
        from unittest.mock import MagicMock

        import numpy as np

        from pytyche.contracts import (
            AnalysisResult,
            ComparisonResult,
            MonitoringRecommendation,
            SegmentResult,
        )

        # Build a fake AnalysisResult that has hte_segments set (simulating run_hte=True).
        mock_comparison = ComparisonResult(
            variant_a="treatment",
            variant_b="control",
            method="compare_to_control",
            probability_positive=0.5,
            probability_better=0.1,
            probability_harmful=0.1,
            expected_loss_a=0.01,
            expected_loss_b=0.01,
            expected_loss_samples_a=np.zeros(100),
            expected_loss_samples_b=np.zeros(100),
            lift_ci_low=-0.1,
            lift_ci_high=0.1,
            lift_pct_samples=np.zeros(100),
            lift_dollar_samples=np.zeros(100),
        )
        mock_monitoring = MonitoringRecommendation(
            recommendation="continue",
            expected_loss_control=0.01,
            expected_loss_treatment=0.01,
            probability_positive=0.5,
            probability_better=0.1,
            probability_harmful=0.1,
            thresholds={},
        )
        mock_result = AnalysisResult(
            experiment_id="test",
            metric="conversion_rate",
            inference_data=MagicMock(),
            comparisons=[mock_comparison],
            monitoring=mock_monitoring,
            analyzed_at=datetime.now(timezone.utc),
            hte_segments=[SegmentResult(
                description="leaked",
                feature_rules={},
                gate_estimate=0.01,
                gate_ci_low=0.0,
                gate_ci_high=0.02,
                segment_size=100,
                segment_pct=0.5,
            )],
        )

        def bad_analyze_fn(data: ExperimentData) -> AnalysisResult:
            return mock_result

        with pytest.raises(ValueError, match="hte_segments"):
            run_calibration(
                scenario_config=NEAR_NULL,
                seeds=[1],
                analyze_fn=bad_analyze_fn,
                n_visitors=200,
            )
