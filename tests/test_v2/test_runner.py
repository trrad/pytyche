"""Tests for v2 runner — make_scenario_id and run_single pipeline.

Unit tests (no MCMC) and statistical integration tests (real MCMC, @pytest.mark.statistical).
"""

from __future__ import annotations

import functools
from unittest.mock import MagicMock, call, patch

import numpy as np
import pytest

from tests.conftest import RECOVERY, STATISTICAL

from pytyche.v2.analyze import SamplingConfig
from pytyche.v2.calibrate import OracleConfig
from pytyche.v2.contracts import CalibrationRecord
from pytyche.v2.generate_core import (
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    SurfaceConfig,
    V2GeneratorConfig,
)
from pytyche.v2.generate_scenarios import TEMPLATES
from pytyche.v2.runner import make_scenario_id, run_scenario, run_single, run_suite
from pytyche.v2.scorecard import compute_scorecard


def _make_config(seed: int = 1, experiment_id: str = "test-id") -> V2GeneratorConfig:
    """Build a minimal real V2GeneratorConfig for use in run_single tests."""
    features = (FeatureSpec(name="x1", kind="continuous"),)
    sampler = CopulaConfig(features=features, correlation=np.eye(1))
    metric_mode = MetricMode(
        metric_id="conversion_rate",
        p0_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.3)),
        p1_surface=SurfaceConfig(fn=lambda X: np.full(len(X), 0.35)),
    )
    return V2GeneratorConfig(
        n_visitors=100,
        feature_sampler=sampler,
        metric_mode=metric_mode,
        assignment=AssignmentConfig(treatment_allocation=0.5),
        seed=seed,
        experiment_id=experiment_id,
    )


# ---------------------------------------------------------------------------
# Task 3.1: make_scenario_id — single scenario (no extra knobs)
# ---------------------------------------------------------------------------


class TestMakeScenarioIdSingleScenario:
    def test_scenario_class_only_returns_class_name(self) -> None:
        # metadata with only scenario_class (no extra knobs)
        metadata = {"scenario_class": "reversal"}
        assert make_scenario_id(metadata) == "reversal"

    def test_scenario_class_with_seed_only_returns_class_name(self) -> None:
        # seed is excluded from knobs — still treated as single scenario
        metadata = {"scenario_class": "reversal", "seed": 42}
        assert make_scenario_id(metadata) == "reversal"

    def test_different_scenario_class_returns_that_name(self) -> None:
        metadata = {"scenario_class": "heavy_tail", "seed": 7}
        assert make_scenario_id(metadata) == "heavy_tail"


# ---------------------------------------------------------------------------
# Task 3.2: make_scenario_id — sweep metadata (extra knobs present)
# ---------------------------------------------------------------------------


class TestMakeScenarioIdSweepMetadata:
    def test_sweep_with_knobs_produces_sorted_key_val_format(self) -> None:
        # Spec scenario: difficulty_sweep with sorted knobs, seed and
        # scenario_class excluded from knob portion
        metadata = {
            "scenario_class": "difficulty_sweep",
            "seed": 42,
            "snr": 1.0,
            "prev": 0.15,
            "alloc": 0.50,
            "n_nuisance": 5,
        }
        result = make_scenario_id(metadata)
        assert result == "difficulty_sweep|alloc=0.5|n_nuisance=5|prev=0.15|snr=1"

    def test_knobs_sorted_alphabetically(self) -> None:
        # Same knobs in different dict order → same scenario_id
        metadata_a = {
            "scenario_class": "sweep",
            "seed": 1,
            "z_knob": 0.5,
            "a_knob": 2,
        }
        metadata_b = {
            "a_knob": 2,
            "scenario_class": "sweep",
            "z_knob": 0.5,
            "seed": 1,
        }
        assert make_scenario_id(metadata_a) == make_scenario_id(metadata_b)

    def test_float_one_serialized_without_trailing_zero(self) -> None:
        # f"{v:g}" format: 1.0 → "1"
        metadata = {"scenario_class": "s", "seed": 0, "alpha": 1.0}
        result = make_scenario_id(metadata)
        assert result == "s|alpha=1"

    def test_float_half_preserved(self) -> None:
        # 0.5 → "0.5"
        metadata = {"scenario_class": "s", "seed": 0, "alpha": 0.5}
        result = make_scenario_id(metadata)
        assert result == "s|alpha=0.5"

    def test_float_non_round_value_preserved(self) -> None:
        # 0.15 → "0.15"
        metadata = {"scenario_class": "s", "seed": 0, "alpha": 0.15}
        result = make_scenario_id(metadata)
        assert result == "s|alpha=0.15"

    def test_int_serialized_with_str(self) -> None:
        metadata = {"scenario_class": "s", "seed": 0, "n_iter": 10}
        result = make_scenario_id(metadata)
        assert result == "s|n_iter=10"

    def test_seed_excluded_from_knob_portion(self) -> None:
        # Varying seed does not change scenario_id — seed is an identity key, not a knob
        metadata_seed1 = {"scenario_class": "sweep", "seed": 1, "alpha": 0.5}
        metadata_seed2 = {"scenario_class": "sweep", "seed": 99, "alpha": 0.5}
        assert make_scenario_id(metadata_seed1) == make_scenario_id(metadata_seed2)

    def test_scenario_class_excluded_from_knob_portion(self) -> None:
        # scenario_class appears as the prefix only, not repeated in knobs
        metadata = {"scenario_class": "my_scenario", "seed": 0, "x": 1.0}
        result = make_scenario_id(metadata)
        assert result == "my_scenario|x=1"
        assert result.count("my_scenario") == 1

    def test_canonicalization_dict_order_independence(self) -> None:
        # Python 3.7+ dicts maintain insertion order, but make_scenario_id
        # must produce the same output regardless of key insertion order.
        metadata_forward = {
            "scenario_class": "difficulty_sweep",
            "seed": 42,
            "alloc": 0.50,
            "n_nuisance": 5,
            "prev": 0.15,
            "snr": 1.0,
        }
        metadata_reversed = {
            "scenario_class": "difficulty_sweep",
            "snr": 1.0,
            "prev": 0.15,
            "n_nuisance": 5,
            "alloc": 0.50,
            "seed": 42,
        }
        assert make_scenario_id(metadata_forward) == make_scenario_id(metadata_reversed)


# ---------------------------------------------------------------------------
# Task 3.3: run_single — pipeline chaining (mocked dependencies)
# ---------------------------------------------------------------------------


class TestRunSinglePipelineChaining:
    """run_single chains generate_v2_core → analyze_v2 → calibrate_v2 and returns
    a CalibrationRecord with the specified scenario_id and seed."""

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_returns_calibration_record_from_calibrate_v2(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # Arrange: set up mock return values for each pipeline stage
        mock_bundle = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle

        mock_result = MagicMock()
        mock_analyze.return_value = (mock_result, MagicMock())

        mock_record = MagicMock()
        mock_calibrate.return_value = mock_record

        # Act
        result = run_single(
            config=_make_config(),
            oracle=MagicMock(),
            scenario_id="my-scenario",
            seed=42,
            sampling=MagicMock(),
            ci_level=0.80,
            monitoring_thresholds=MagicMock(),
        )

        # Assert: returns exactly what calibrate_v2 returned
        assert result is mock_record

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_generate_called_with_seed_and_experiment_id_overridden(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # Arrange: real V2GeneratorConfig so dataclasses.replace works
        original_config = _make_config(seed=99, experiment_id="original-id")

        mock_bundle = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle
        mock_analyze.return_value = (MagicMock(), MagicMock())
        mock_calibrate.return_value = MagicMock()

        # Act
        run_single(
            config=original_config,
            oracle=MagicMock(),
            scenario_id="test-scenario",
            seed=7,
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # Assert: generate_v2_core was called with a config that has seed=7
        # and experiment_id="test-scenario-seed7" (not the original values)
        mock_generate.assert_called_once()
        called_config = mock_generate.call_args[0][0]
        assert called_config.seed == 7
        assert called_config.experiment_id == "test-scenario-seed7"

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_analyze_called_with_observed_and_forwarded_params(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # Arrange
        mock_bundle = MagicMock()
        mock_observed = MagicMock()
        mock_bundle.observed = mock_observed
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle
        mock_analyze.return_value = (MagicMock(), MagicMock())
        mock_calibrate.return_value = MagicMock()

        mock_sampling = MagicMock()
        mock_thresholds = MagicMock()

        # Act
        run_single(
            config=_make_config(),
            oracle=MagicMock(),
            scenario_id="s",
            seed=1,
            sampling=mock_sampling,
            ci_level=0.90,
            min_practical_effect=0.05,
            monitoring_thresholds=mock_thresholds,
        )

        # Assert: analyze_v2 called with bundle.observed and correct kwargs
        mock_analyze.assert_called_once_with(
            mock_observed,
            sampling=mock_sampling,
            ci_level=0.90,
            min_practical_effect=0.05,
            monitoring_thresholds=mock_thresholds,
        )

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_calibrate_called_with_result_truth_oracle_scenario_id_seed(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # Arrange
        mock_bundle = MagicMock()
        mock_truth = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = mock_truth
        mock_generate.return_value = mock_bundle

        mock_result = MagicMock()
        mock_analyze.return_value = (mock_result, MagicMock())
        mock_calibrate.return_value = MagicMock()

        mock_oracle = MagicMock()

        # Act
        run_single(
            config=_make_config(),
            oracle=mock_oracle,
            scenario_id="calibrate-test",
            seed=99,
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # Assert: calibrate_v2 called with (result, truth, oracle, scenario_id, seed)
        mock_calibrate.assert_called_once_with(
            mock_result,
            mock_truth,
            mock_oracle,
            "calibrate-test",
            99,
        )

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_diagnostics_bundle_discarded(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # analyze_v2 returns (result, diagnostics) — diagnostics must be discarded
        mock_bundle = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle

        mock_result = MagicMock()
        mock_diagnostics = MagicMock()
        mock_analyze.return_value = (mock_result, mock_diagnostics)
        mock_calibrate.return_value = MagicMock()

        # Act
        run_single(
            config=_make_config(),
            oracle=MagicMock(),
            scenario_id="discard-test",
            seed=5,
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # Assert: calibrate_v2 received result, not diagnostics, as its first arg
        call_args = mock_calibrate.call_args[0]
        first_arg = call_args[0]
        assert first_arg is mock_result
        assert first_arg is not mock_diagnostics


# ---------------------------------------------------------------------------
# Task 3.4: run_single — config seed override does not mutate original config
# ---------------------------------------------------------------------------


class TestRunSingleSeedOverride:
    """run_single overrides seed/experiment_id via dataclasses.replace.

    The original config must not be mutated.
    """

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_original_config_not_mutated(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # Arrange: real V2GeneratorConfig so mutation is detectable
        original_config = _make_config(seed=99, experiment_id="original-id")

        mock_bundle = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle
        mock_analyze.return_value = (MagicMock(), MagicMock())
        mock_calibrate.return_value = MagicMock()

        # Act
        run_single(
            config=original_config,
            oracle=MagicMock(),
            scenario_id="my-scenario",
            seed=42,
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # Assert: the original config fields are unchanged
        assert original_config.seed == 99
        assert original_config.experiment_id == "original-id"

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_experiment_id_format_is_scenario_id_dash_seed(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # Verify experiment_id = f"{scenario_id}-seed{seed}"
        config = _make_config(seed=1, experiment_id="old-id")

        mock_bundle = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle
        mock_analyze.return_value = (MagicMock(), MagicMock())
        mock_calibrate.return_value = MagicMock()

        run_single(
            config=config,
            oracle=MagicMock(),
            scenario_id="my-scenario",
            seed=7,
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        mock_generate.assert_called_once()
        called_config = mock_generate.call_args[0][0]
        assert called_config.experiment_id == "my-scenario-seed7"


# ---------------------------------------------------------------------------
# Task 3.5: run_single — analysis parameter forwarding edge cases
# ---------------------------------------------------------------------------


class TestRunSingleAnalysisParameterForwarding:
    """run_single forwards analysis params to analyze_v2.

    The existing test covers explicit sampling/ci_level/min_practical_effect/
    monitoring_thresholds. Task 3.5 covers the None-sampling case (default).
    """

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_none_sampling_forwarded_to_analyze(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # When sampling=None, analyze_v2 must receive sampling=None (not a default
        # substitution). The caller controls sampling — run_single must not fabricate
        # a default SamplingConfig.
        mock_bundle = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle
        mock_analyze.return_value = (MagicMock(), MagicMock())
        mock_calibrate.return_value = MagicMock()

        run_single(
            config=_make_config(),
            oracle=MagicMock(),
            scenario_id="s",
            seed=1,
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # analyze_v2 must have been called with sampling=None explicitly
        _, kwargs = mock_analyze.call_args
        assert kwargs["sampling"] is None

    @patch("pytyche.v2.runner.calibrate_v2")
    @patch("pytyche.v2.runner.analyze_v2")
    @patch("pytyche.v2.runner.generate_v2_core")
    def test_default_min_practical_effect_forwarded(
        self,
        mock_generate: MagicMock,
        mock_analyze: MagicMock,
        mock_calibrate: MagicMock,
    ) -> None:
        # When min_practical_effect is not specified, the default (0.02) is forwarded
        mock_bundle = MagicMock()
        mock_bundle.observed = MagicMock()
        mock_bundle.truth = MagicMock()
        mock_generate.return_value = mock_bundle
        mock_analyze.return_value = (MagicMock(), MagicMock())
        mock_calibrate.return_value = MagicMock()

        run_single(
            config=_make_config(),
            oracle=MagicMock(),
            scenario_id="s",
            seed=1,
            sampling=None,
            ci_level=0.80,
            # min_practical_effect omitted — default is 0.02
            monitoring_thresholds=None,
        )

        _, kwargs = mock_analyze.call_args
        assert kwargs["min_practical_effect"] == 0.02


# ---------------------------------------------------------------------------
# Task 3.6: run_scenario — seed iteration
# ---------------------------------------------------------------------------


class TestRunScenarioSeedIteration:
    """run_scenario calls scenario_fn once per seed and run_single once per seed.

    scenario_fn(seed=seed, **scenario_kwargs) → (config, metadata)
    make_scenario_id(metadata) → scenario_id (from first call)
    run_single(config, oracle, scenario_id, seed, ...) → CalibrationRecord
    Returns list of CalibrationRecords, one per seed.
    """

    @patch("pytyche.v2.runner.run_single")
    @patch("pytyche.v2.runner.make_scenario_id")
    def test_scenario_fn_called_once_per_seed(
        self,
        mock_make_id: MagicMock,
        mock_run_single: MagicMock,
    ) -> None:
        mock_config = MagicMock()
        mock_metadata = {"scenario_class": "test_scenario", "seed": 0}
        mock_scenario_fn = MagicMock(return_value=(mock_config, mock_metadata))
        mock_make_id.return_value = "test_scenario"
        mock_run_single.return_value = MagicMock()

        seeds = [10, 20, 30]
        run_scenario(
            scenario_fn=mock_scenario_fn,
            scenario_kwargs={"n_visitors": 100},
            seeds=seeds,
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        assert mock_scenario_fn.call_count == 3

    @patch("pytyche.v2.runner.run_single")
    @patch("pytyche.v2.runner.make_scenario_id")
    def test_scenario_fn_called_with_correct_seed_and_kwargs(
        self,
        mock_make_id: MagicMock,
        mock_run_single: MagicMock,
    ) -> None:
        mock_config = MagicMock()
        mock_metadata = {"scenario_class": "test_scenario", "seed": 0}
        mock_scenario_fn = MagicMock(return_value=(mock_config, mock_metadata))
        mock_make_id.return_value = "test_scenario"
        mock_run_single.return_value = MagicMock()

        seeds = [10, 20]
        run_scenario(
            scenario_fn=mock_scenario_fn,
            scenario_kwargs={"n_visitors": 500},
            seeds=seeds,
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # Verify each call received the correct seed as a kwarg
        calls = mock_scenario_fn.call_args_list
        assert calls[0] == call(seed=10, n_visitors=500)
        assert calls[1] == call(seed=20, n_visitors=500)

    @patch("pytyche.v2.runner.run_single")
    @patch("pytyche.v2.runner.make_scenario_id")
    def test_run_single_called_once_per_seed(
        self,
        mock_make_id: MagicMock,
        mock_run_single: MagicMock,
    ) -> None:
        mock_config = MagicMock()
        mock_metadata = {"scenario_class": "my_scenario", "seed": 0}
        mock_scenario_fn = MagicMock(return_value=(mock_config, mock_metadata))
        mock_make_id.return_value = "my_scenario"
        mock_run_single.return_value = MagicMock()

        seeds = [1, 2]
        mock_oracle = MagicMock()
        mock_sampling = MagicMock()
        mock_thresholds = MagicMock()

        run_scenario(
            scenario_fn=mock_scenario_fn,
            scenario_kwargs={},
            seeds=seeds,
            oracle=mock_oracle,
            sampling=mock_sampling,
            ci_level=0.90,
            min_practical_effect=0.05,
            monitoring_thresholds=mock_thresholds,
        )

        assert mock_run_single.call_count == 2

    @patch("pytyche.v2.runner.run_single")
    @patch("pytyche.v2.runner.make_scenario_id")
    def test_run_single_called_with_correct_seed_per_call(
        self,
        mock_make_id: MagicMock,
        mock_run_single: MagicMock,
    ) -> None:
        # Each run_single call must receive the seed that corresponds to that iteration,
        # not a reused or defaulted seed value.
        mock_config = MagicMock()
        mock_metadata = {"scenario_class": "my_scenario", "seed": 0}
        mock_scenario_fn = MagicMock(return_value=(mock_config, mock_metadata))
        mock_make_id.return_value = "my_scenario"
        mock_run_single.return_value = MagicMock()

        seeds = [10, 20]

        run_scenario(
            scenario_fn=mock_scenario_fn,
            scenario_kwargs={},
            seeds=seeds,
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # Verify seeds passed to run_single match the input seed list in order.
        # run_single accepts seed as a keyword or positional arg — we check both.
        def extract_seed(call_args: tuple) -> int:
            args, kwargs = call_args
            return kwargs["seed"] if "seed" in kwargs else args[3]

        seeds_passed = [extract_seed(c) for c in mock_run_single.call_args_list]
        assert seeds_passed == [10, 20]

    @patch("pytyche.v2.runner.run_single")
    @patch("pytyche.v2.runner.make_scenario_id")
    def test_returns_one_record_per_seed(
        self,
        mock_make_id: MagicMock,
        mock_run_single: MagicMock,
    ) -> None:
        mock_config = MagicMock()
        mock_metadata = {"scenario_class": "s", "seed": 0}
        mock_scenario_fn = MagicMock(return_value=(mock_config, mock_metadata))
        mock_make_id.return_value = "s"

        record_1 = MagicMock()
        record_2 = MagicMock()
        record_3 = MagicMock()
        mock_run_single.side_effect = [record_1, record_2, record_3]

        seeds = [1, 2, 3]
        result = run_scenario(
            scenario_fn=mock_scenario_fn,
            scenario_kwargs={},
            seeds=seeds,
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        assert len(result) == 3
        assert result[0] is record_1
        assert result[1] is record_2
        assert result[2] is record_3

    @patch("pytyche.v2.runner.run_single")
    @patch("pytyche.v2.runner.make_scenario_id")
    def test_scenario_id_consistent_across_all_records(
        self,
        mock_make_id: MagicMock,
        mock_run_single: MagicMock,
    ) -> None:
        # scenario_id is derived from first call's metadata and used for all seeds
        mock_config = MagicMock()
        mock_metadata = {"scenario_class": "stable_scenario", "seed": 0}
        mock_scenario_fn = MagicMock(return_value=(mock_config, mock_metadata))
        mock_make_id.return_value = "stable_scenario"
        mock_run_single.return_value = MagicMock()

        seeds = [10, 20]

        run_scenario(
            scenario_fn=mock_scenario_fn,
            scenario_kwargs={},
            seeds=seeds,
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # All run_single calls must use the same scenario_id
        for call_args in mock_run_single.call_args_list:
            args, kwargs = call_args
            scenario_id_passed = kwargs.get("scenario_id") or args[2]
            assert scenario_id_passed == "stable_scenario"


# ---------------------------------------------------------------------------
# Task 3.7: run_suite — multiple scenarios (flat list across all scenarios)
# ---------------------------------------------------------------------------


class TestRunSuiteMultipleScenarios:
    """run_suite iterates over (scenario_fn, scenario_kwargs) pairs, calls
    run_scenario for each, and flattens the results into a single list.
    """

    @patch("pytyche.v2.runner.run_scenario")
    def test_two_scenarios_return_flat_list(
        self,
        mock_run_scenario: MagicMock,
    ) -> None:
        # Two scenarios × 3 seeds each → 6 records in a flat list (not nested)
        records_scenario_a = [MagicMock(), MagicMock(), MagicMock()]
        records_scenario_b = [MagicMock(), MagicMock(), MagicMock()]
        mock_run_scenario.side_effect = [records_scenario_a, records_scenario_b]

        scenario_fn_a = MagicMock()
        scenario_fn_b = MagicMock()
        scenarios = [
            (scenario_fn_a, {"n_visitors": 100}),
            (scenario_fn_b, {"n_visitors": 200}),
        ]
        seeds = [1, 2, 3]

        result = run_suite(
            scenarios=scenarios,
            seeds=seeds,
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        # Result must be a flat list of 6 records, not [[...], [...]]
        assert isinstance(result, list)
        assert len(result) == 6
        # Verify it's flat (not nested)
        for item in result:
            assert not isinstance(item, list)

    @patch("pytyche.v2.runner.run_scenario")
    def test_total_record_count_equals_sum_of_per_scenario_records(
        self,
        mock_run_scenario: MagicMock,
    ) -> None:
        # Scenario A produces 2 records, scenario B produces 4 records → total 6
        records_a = [MagicMock(), MagicMock()]
        records_b = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
        mock_run_scenario.side_effect = [records_a, records_b]

        scenarios = [
            (MagicMock(), {}),
            (MagicMock(), {"alpha": 0.5}),
        ]

        result = run_suite(
            scenarios=scenarios,
            seeds=[10, 20],
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        assert len(result) == 6

    @patch("pytyche.v2.runner.run_scenario")
    def test_run_scenario_called_once_per_scenario_spec(
        self,
        mock_run_scenario: MagicMock,
    ) -> None:
        # With 3 scenario specs, run_scenario must be called exactly 3 times
        mock_run_scenario.return_value = [MagicMock()]

        scenario_fn_a = MagicMock()
        scenario_fn_b = MagicMock()
        scenario_fn_c = MagicMock()
        scenarios = [
            (scenario_fn_a, {}),
            (scenario_fn_b, {"k": 1}),
            (scenario_fn_c, {"k": 2}),
        ]

        run_suite(
            scenarios=scenarios,
            seeds=[42],
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        assert mock_run_scenario.call_count == 3

    @patch("pytyche.v2.runner.run_scenario")
    def test_run_scenario_called_with_correct_fn_and_kwargs(
        self,
        mock_run_scenario: MagicMock,
    ) -> None:
        # Verify run_scenario receives the scenario_fn and scenario_kwargs from each tuple
        mock_run_scenario.return_value = [MagicMock()]

        scenario_fn_a = MagicMock()
        scenario_fn_b = MagicMock()
        kwargs_a = {"n_visitors": 100}
        kwargs_b = {"n_visitors": 500, "alpha": 0.1}
        scenarios = [
            (scenario_fn_a, kwargs_a),
            (scenario_fn_b, kwargs_b),
        ]
        mock_oracle = MagicMock()
        mock_sampling = MagicMock()
        mock_thresholds = MagicMock()
        seeds = [1, 2, 3]

        run_suite(
            scenarios=scenarios,
            seeds=seeds,
            oracle=mock_oracle,
            sampling=mock_sampling,
            ci_level=0.95,
            min_practical_effect=0.03,
            monitoring_thresholds=mock_thresholds,
        )

        calls = mock_run_scenario.call_args_list
        # First call: scenario_fn_a with kwargs_a
        first_args, first_kwargs = calls[0]
        assert (first_kwargs.get("scenario_fn") or first_args[0]) is scenario_fn_a
        first_scenario_kwargs = first_kwargs.get("scenario_kwargs") or first_args[1]
        assert first_scenario_kwargs == kwargs_a
        # Second call: scenario_fn_b with kwargs_b
        second_args, second_kwargs = calls[1]
        assert (second_kwargs.get("scenario_fn") or second_args[0]) is scenario_fn_b
        second_scenario_kwargs = second_kwargs.get("scenario_kwargs") or second_args[1]
        assert second_scenario_kwargs == kwargs_b

    @patch("pytyche.v2.runner.run_scenario")
    def test_single_scenario_returns_flat_list(
        self,
        mock_run_scenario: MagicMock,
    ) -> None:
        # Edge case: single scenario — still returns a flat list (not nested)
        records = [MagicMock(), MagicMock()]
        mock_run_scenario.return_value = records

        result = run_suite(
            scenarios=[(MagicMock(), {})],
            seeds=[1, 2],
            oracle=MagicMock(),
            sampling=None,
            ci_level=0.80,
            monitoring_thresholds=None,
        )

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0] is records[0]
        assert result[1] is records[1]


# ---------------------------------------------------------------------------
# Tasks 5.1 / 5.2 / 5.3: Statistical integration tests (real MCMC)
# ---------------------------------------------------------------------------

PINNED_SAMPLING = SamplingConfig(
    draws=500,
    tune=250,
    chains=4,
    cores=2,
    random_seed=42,
    nuts_sampler="pymc",
)

_ORACLE = OracleConfig(ship_threshold=0.02, null_epsilon=0.02)
_CI_LEVEL = 0.80


@pytest.fixture(scope="module")
def multi_seed_records() -> list[CalibrationRecord]:
    """Run nuisance_inflation with 3 seeds — shared across 5.2 and 5.3.

    n_visitors=2000 ensures adequate data for all downstream metric assertions.
    """
    return run_scenario(
        scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="conversion_rate", effect_scale=1.0),
        scenario_kwargs={"n_visitors": 2000},
        seeds=[42, 43, 44],
        oracle=_ORACLE,
        sampling=PINNED_SAMPLING,
        ci_level=_CI_LEVEL,
    )


class TestRunSingleKnownEffectRecovery:
    """Task 5.1: run_single with nuisance_inflation recovers the known effect."""

    @pytest.mark.statistical
    def test_estimated_lift_within_recovery_of_true_effect(self) -> None:
        # nuisance_inflation has constant CATE = 0.05 (p1=0.35 - p0=0.30).
        # n_visitors=2000 gives sufficient data for RECOVERY=0.1 tolerance.
        config, _metadata = TEMPLATES["constant"](metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42)
        record = run_single(
            config=config,
            oracle=_ORACLE,
            scenario_id="nuisance_inflation",
            seed=42,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        true_effect = 0.05
        assert abs(record.estimated_lift - true_effect) < RECOVERY

    @pytest.mark.statistical
    def test_calibration_record_fields_populated(self) -> None:
        config, _metadata = TEMPLATES["constant"](metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42)
        record = run_single(
            config=config,
            oracle=_ORACLE,
            scenario_id="nuisance_inflation",
            seed=42,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        assert record.scenario_id == "nuisance_inflation"
        assert record.seed == 42
        assert record.decision is not None
        assert record.estimated_lift is not None
        assert record.ci_low is not None
        assert record.ci_high is not None


class TestRunScenarioMultiSeed:
    """Task 5.2: run_scenario with 3 seeds produces 3 records with correct metadata."""

    @pytest.mark.statistical
    def test_returns_three_records(
        self, multi_seed_records: list[CalibrationRecord]
    ) -> None:
        assert len(multi_seed_records) == 3

    @pytest.mark.statistical
    def test_all_records_have_same_scenario_id(
        self, multi_seed_records: list[CalibrationRecord]
    ) -> None:
        scenario_ids = {r.scenario_id for r in multi_seed_records}
        assert len(scenario_ids) == 1

    @pytest.mark.statistical
    def test_records_have_distinct_seeds(
        self, multi_seed_records: list[CalibrationRecord]
    ) -> None:
        seeds = [r.seed for r in multi_seed_records]
        assert seeds == [42, 43, 44]


class TestScorecardFromMultiSeedRun:
    """Task 5.3: compute_scorecard on 3-seed output produces valid scorecard."""

    @pytest.mark.statistical
    def test_one_scorecard_returned(
        self, multi_seed_records: list[CalibrationRecord]
    ) -> None:
        scorecards = compute_scorecard(multi_seed_records)
        assert len(scorecards) == 1

    @pytest.mark.statistical
    def test_n_records_used_equals_three(
        self, multi_seed_records: list[CalibrationRecord]
    ) -> None:
        scorecards = compute_scorecard(multi_seed_records)
        assert scorecards[0].n_records_used == 3

    @pytest.mark.statistical
    def test_all_seven_metrics_are_not_none(
        self, multi_seed_records: list[CalibrationRecord]
    ) -> None:
        scorecards = compute_scorecard(multi_seed_records)
        sc = scorecards[0]
        assert sc.coverage_rate is not None
        assert sc.bias is not None
        assert sc.rmse is not None
        assert sc.false_ship_rate is not None
        assert sc.missed_win_rate is not None
        assert sc.mean_regret is not None
        assert sc.mean_regret_cpm is not None


# ---------------------------------------------------------------------------
# Task 5.4: Revenue path integration (heavy_tail / hurdle model)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def heavy_tail_records() -> list[CalibrationRecord]:
    """Run heavy_tail_scenario with 3 seeds — shared across 5.4 assertions.

    n_visitors=1000: enough for hurdle model convergence without being
    excessively slow. heavy_tail uses revenue_per_visitor (hurdle model).
    """
    return run_scenario(
        scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="revenue_per_visitor", effect_scale=1.0),
        scenario_kwargs={"n_visitors": 1000},
        seeds=[42, 43, 44],
        oracle=_ORACLE,
        sampling=PINNED_SAMPLING,
        ci_level=_CI_LEVEL,
    )


class TestRevenuePathIntegration:
    """Task 5.4: heavy_tail_scenario through runner + scorecard, hurdle model completes."""

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_pipeline_completes_and_returns_calibration_records(
        self, heavy_tail_records: list[CalibrationRecord]
    ) -> None:
        # The pipeline must complete without error and return a list of records.
        assert isinstance(heavy_tail_records, list)
        assert len(heavy_tail_records) == 3

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_all_records_are_calibration_record_instances(
        self, heavy_tail_records: list[CalibrationRecord]
    ) -> None:
        for record in heavy_tail_records:
            assert isinstance(record, CalibrationRecord)

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_record_metric_fields_are_not_none(
        self, heavy_tail_records: list[CalibrationRecord]
    ) -> None:
        # estimated_lift, ci_low, ci_high must all be populated (not None).
        for record in heavy_tail_records:
            assert record.estimated_lift is not None
            assert record.ci_low is not None
            assert record.ci_high is not None

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_record_decision_is_not_none(
        self, heavy_tail_records: list[CalibrationRecord]
    ) -> None:
        for record in heavy_tail_records:
            assert record.decision is not None

    @pytest.mark.statistical
    @pytest.mark.slow
    def test_scorecard_metrics_are_not_none(
        self, heavy_tail_records: list[CalibrationRecord]
    ) -> None:
        scorecards = compute_scorecard(heavy_tail_records)
        assert len(scorecards) == 1
        sc = scorecards[0]
        assert sc.coverage_rate is not None
        assert sc.bias is not None
        assert sc.rmse is not None
        assert sc.false_ship_rate is not None
        assert sc.missed_win_rate is not None
        assert sc.mean_regret is not None
        assert sc.mean_regret_cpm is not None


# ---------------------------------------------------------------------------
# Task 5.5: Reproducibility
# ---------------------------------------------------------------------------


class TestReproducibility:
    """Task 5.5: Same config+seeds+sampling produces identical decisions and
    metrics within STATISTICAL tolerance."""

    @pytest.mark.statistical
    def test_decisions_are_identical_across_runs(self) -> None:
        # Run nuisance_inflation twice with the same seeds and sampling.
        records_run1 = run_scenario(
            scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="conversion_rate", effect_scale=1.0),
            scenario_kwargs={"n_visitors": 2000},
            seeds=[42, 43],
            oracle=_ORACLE,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        records_run2 = run_scenario(
            scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="conversion_rate", effect_scale=1.0),
            scenario_kwargs={"n_visitors": 2000},
            seeds=[42, 43],
            oracle=_ORACLE,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        for r1, r2 in zip(records_run1, records_run2):
            assert r1.decision == r2.decision

    @pytest.mark.statistical
    def test_estimated_lift_within_statistical_tolerance_across_runs(self) -> None:
        records_run1 = run_scenario(
            scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="conversion_rate", effect_scale=1.0),
            scenario_kwargs={"n_visitors": 2000},
            seeds=[42, 43],
            oracle=_ORACLE,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        records_run2 = run_scenario(
            scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="conversion_rate", effect_scale=1.0),
            scenario_kwargs={"n_visitors": 2000},
            seeds=[42, 43],
            oracle=_ORACLE,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        for r1, r2 in zip(records_run1, records_run2):
            assert abs(r1.estimated_lift - r2.estimated_lift) < STATISTICAL

    @pytest.mark.statistical
    def test_ci_bounds_within_statistical_tolerance_across_runs(self) -> None:
        records_run1 = run_scenario(
            scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="conversion_rate", effect_scale=1.0),
            scenario_kwargs={"n_visitors": 2000},
            seeds=[42, 43],
            oracle=_ORACLE,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        records_run2 = run_scenario(
            scenario_fn=functools.partial(TEMPLATES["constant"], metric_id="conversion_rate", effect_scale=1.0),
            scenario_kwargs={"n_visitors": 2000},
            seeds=[42, 43],
            oracle=_ORACLE,
            sampling=PINNED_SAMPLING,
            ci_level=_CI_LEVEL,
        )
        for r1, r2 in zip(records_run1, records_run2):
            assert abs(r1.ci_low - r2.ci_low) < STATISTICAL
            assert abs(r1.ci_high - r2.ci_high) < STATISTICAL
