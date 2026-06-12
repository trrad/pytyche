"""End-to-end SequentialExperiment runs with REAL hurdle fits (§7 + §4 engine scenarios).

Statistical tier — everything here runs MCMC. The shared two-round K=2
sim-mode run exercises the full per-round pipeline once (fit on cumulative
data → analyze → cell observations → recommend → truth comparison) and the
tests assert against it; the calibration scenarios (artifact on-path at
K = 2, regime-mismatch propagation) and the loop-path NoCudaWarning ride
the same or single-round runs.

The num_trees_tau adaptation is pinned through a recording spy wrapping
``pytyche.experiment.sequential.fit_hurdle_bcf`` — the spy delegates to the
real fit, so no second code path exists; it only records the kwargs the
loop passed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import pytyche.experiment.sequential as sequential_mod
import pytyche.setup as pytyche_setup
from pytyche.analysis import TruthComparison
from pytyche.calibrate import Calibration
from pytyche.calibrate.layered import (
    CoverageCorrection,
    LayeredCalibrationCorrection,
)
from pytyche.contracts import (
    AlignedVisitorArray,
    CalibrationTruth,
    MetricFamily,
    ObservedExperimentData,
    VariantData,
)
from pytyche.experiment import (
    FixedSchedule,
    SequentialExperiment,
    UncalibratedWarning,
)
from pytyche.experiment.recommendation import next_fit_num_trees_tau
from pytyche.setup import NoCudaWarning

pytestmark = pytest.mark.statistical

K2_NAMES = ("control", "treatment")
K3_NAMES = ("control", "treatment_1", "treatment_2")

#: True potential-outcome parameters of the synthetic DGP below.
_P0, _P1 = 0.30, 0.36
_LOG_MU, _LOG_SIGMA = 2.0, 0.5
_SEV_MEAN = float(np.exp(_LOG_MU + _LOG_SIGMA**2 / 2.0))


def _fit_round_data(
    round_idx: int,
    *,
    n_per_variant: int,
    variant_names: tuple[str, ...] = K2_NAMES,
    cell_pattern: tuple[str, ...],
    seed: int = 11,
) -> ObservedExperimentData:
    """Zero-inflated revenue data a hurdle fit can actually estimate."""
    rng = np.random.default_rng(seed + 1000 * round_idx)
    variants = []
    for j, name in enumerate(variant_names):
        n = n_per_variant
        p = _P0 if j == 0 else _P1
        converted = rng.random(n) < p
        revenue = np.where(
            converted, rng.lognormal(_LOG_MU, _LOG_SIGMA, size=n), 0.0
        )
        df = pd.DataFrame(
            {
                "visitor_id": [f"r{round_idx}_{name}_v{i}" for i in range(n)],
                "experiment_id": "exp-seq-e2e",
                "variant": name,
                "converted": converted,
                "revenue": revenue,
                "orders_count": converted.astype(np.int64),
                "sessions_count": np.ones(n, dtype=np.int64),
                "age": rng.uniform(20.0, 60.0, size=n).round(1),
                "device": rng.choice(["mobile", "desktop"], size=n),
            }
        )
        df["cell"] = np.resize(np.array(cell_pattern, dtype=object), n)
        variants.append(
            VariantData(
                name=name,
                visitors=df,
                n_visitors=n,
                n_conversions=int(converted.sum()),
                total_revenue=float(revenue.sum()),
            )
        )
    return ObservedExperimentData(
        experiment_id="exp-seq-e2e",
        metric="revenue_per_visitor",
        variants=variants,
    )


def _truth_for(observed: ObservedExperimentData) -> CalibrationTruth:
    n = sum(len(v.visitors) for v in observed.variants)
    cate_value = _P1 * _SEV_MEAN - _P0 * _SEV_MEAN

    def aligned(value: float) -> AlignedVisitorArray:
        return AlignedVisitorArray(
            values=np.full(n, value, dtype=np.float64), n_visitors=n
        )

    return CalibrationTruth(
        effect=cate_value,
        metric_id=observed.metric,
        metric_family=MetricFamily.HURDLE_REAL,
        effect_components={
            "conv_effect": (_P1 - _P0) * _SEV_MEAN,
            "aov_effect": 0.0,
        },
        cate_per_visitor=aligned(cate_value),
        conv_cate_per_visitor=aligned((_P1 - _P0) * _SEV_MEAN),
        aov_cate_per_visitor=aligned(0.0),
        p0_per_visitor=aligned(_P0),
        p1_per_visitor=aligned(_P1),
        m0_per_visitor=aligned(_SEV_MEAN),
        m1_per_visitor=aligned(_SEV_MEAN),
    )


def _sim_generator(n_rounds: int, n_per_variant: int):
    def generate(round_idx, plan):
        pattern = tuple(c.id for c in plan.cells)
        data = _fit_round_data(
            round_idx, n_per_variant=n_per_variant, cell_pattern=pattern
        )
        return data, _truth_for(data)

    return generate


def _tiny_artifact(n_treatments: int = 2) -> Calibration:
    correction = LayeredCalibrationCorrection(
        mode="r_of_p_only",
        coverage_correction=CoverageCorrection(
            x_thresholds=(0.5, 0.8, 0.95),
            y_values=(0.45, 0.7, 0.9),
        ),
        scale_family=None,
    )
    return Calibration(
        correction=correction,
        metric="revenue_per_visitor",
        n_treatments=n_treatments,
        pooling="joint",
    )


class _FakeDevice:
    def __init__(self, platform: str):
        self.platform = platform


N_PER_VARIANT = 150


@pytest.fixture(scope="module")
def two_round_run():
    """One shared uncalibrated two-round K=2 sim run.

    Arms the no-CUDA warning (suppress env removed, _warned reset,
    device probe faked CPU-only) and spies on the loop's fit kwargs; the
    tests below assert against the captured state.
    """
    mp = pytest.MonkeyPatch()
    mp.delenv(pytyche_setup.SUPPRESS_GPU_WARNING_VAR, raising=False)
    mp.setattr(pytyche_setup, "_warned", False)
    mp.setattr(
        pytyche_setup, "_devices", lambda: [_FakeDevice("cpu")]
    )

    fit_calls: list[dict] = []
    real_fit = sequential_mod.fit_hurdle_bcf

    def recording_fit(observed, **kwargs):
        fit_calls.append(dict(kwargs))
        return real_fit(observed, **kwargs)

    mp.setattr(sequential_mod, "fit_hurdle_bcf", recording_fit)

    exp = SequentialExperiment(
        generator=_sim_generator(2, N_PER_VARIANT),
        schedule=FixedSchedule(per_round=2 * N_PER_VARIANT, n_rounds=2),
        treatments=list(K2_NAMES),
        seed=0,
    )
    per_round_warnings = []
    for _ in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            next(exp)
        per_round_warnings.append(list(caught))

    mp.undo()
    return exp, fit_calls, per_round_warnings


class TestTwoRoundEndToEnd:
    def test_posterior_fit_on_cumulative_rows(self, two_round_run):
        exp, _, _ = two_round_run
        r0, r1 = exp.history

        def n_rows(obs):
            return sum(len(v.visitors) for v in obs.variants)

        assert n_rows(r0.posterior.observed) == 2 * N_PER_VARIANT
        assert n_rows(r1.posterior.observed) == 4 * N_PER_VARIANT
        assert r1.analysis.posterior is r1.posterior

    def test_uncalibrated_labels_and_warning(self, two_round_run):
        exp, _, per_round = two_round_run
        for r in exp.history:
            assert r.posterior.is_calibrated is False
            assert r.analysis.is_calibrated is False
        uncalibrated = [
            w
            for caught in per_round
            for w in caught
            if issubclass(w.category, UncalibratedWarning)
        ]
        assert len(uncalibrated) == 1

    def test_no_cuda_warning_fires_through_the_loop_fit_path(
        self, two_round_run
    ):
        _, _, per_round = two_round_run
        first = [
            w
            for w in per_round[0]
            if issubclass(w.category, NoCudaWarning)
        ]
        second = [
            w
            for w in per_round[1]
            if issubclass(w.category, NoCudaWarning)
        ]
        assert len(first) == 1
        assert second == []

    def test_cell_observations_cover_each_round_cells(self, two_round_run):
        exp, _, _ = two_round_run
        for r in exp.history:
            assert [o.id for o in r.cell_observations] == [
                c.id for c in r.cells_shipped
            ]
            assert all(o.n_visitors > 0 for o in r.cell_observations)

    def test_truth_comparison_populated_in_sim_mode(self, two_round_run):
        exp, _, _ = two_round_run
        for r in exp.history:
            tc = r.truth_comparison
            assert isinstance(tc, TruthComparison)
            for field in (
                "cate_rmse",
                "policy_accuracy",
                "oracle_gap_rpv",
                "rpv_policy",
                "rpv_uniform",
                "rpv_oracle",
            ):
                assert np.isfinite(getattr(tc, field))
            assert 0.0 <= tc.policy_accuracy <= 1.0
            assert tc.oracle_gap_rpv >= -1e-9

    def test_num_trees_tau_adapts_from_round_evidence(self, two_round_run):
        exp, fit_calls, _ = two_round_run
        assert len(fit_calls) == 2
        # Round 0 has no prior evidence: no explicit num_trees_tau.
        assert "num_trees_tau" not in fit_calls[0]
        r0 = exp.history[0]
        cumulative_n = 4 * N_PER_VARIANT
        expected = next_fit_num_trees_tau(
            r0.posterior, r0.next_recommendation.tree, cumulative_n
        )
        assert fit_calls[1]["num_trees_tau"] == expected

    def test_calibration_none_passed_through_to_fit(self, two_round_run):
        _, fit_calls, _ = two_round_run
        for call in fit_calls:
            assert call.get("calibration") is None

    def test_progress_passed_through_to_fit(self, two_round_run):
        # The loop passes progress= explicitly every round (mirrors the
        # calibration= convention); the constructor default is False.
        _, fit_calls, _ = two_round_run
        for call in fit_calls:
            assert call["progress"] is False


class TestCalibrationOnPath:
    def test_matching_artifact_applied_each_round(self):
        artifact = _tiny_artifact(n_treatments=2)
        exp = SequentialExperiment(
            generator=_sim_generator(1, N_PER_VARIANT),
            schedule=FixedSchedule(per_round=2 * N_PER_VARIANT, n_rounds=1),
            treatments=list(K2_NAMES),
            calibration=artifact,
            seed=0,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = next(exp)
        assert r.posterior.is_calibrated is True
        assert r.posterior.calibration is artifact
        assert r.analysis.is_calibrated is True
        assert not [
            w
            for w in caught
            if issubclass(w.category, UncalibratedWarning)
        ]

    def test_regime_mismatch_propagates_uncaught(self):
        def k3_generator(round_idx, plan):
            pattern = tuple(c.id for c in plan.cells)
            return (
                _fit_round_data(
                    round_idx,
                    n_per_variant=80,
                    variant_names=K3_NAMES,
                    cell_pattern=pattern,
                ),
                None,
            )

        exp = SequentialExperiment(
            generator=k3_generator,
            schedule=FixedSchedule(per_round=3 * 80, n_rounds=1),
            treatments=list(K3_NAMES),
            calibration=_tiny_artifact(n_treatments=2),
            seed=0,
        )
        with pytest.raises(ValueError):
            next(exp)
        assert exp.history == []


def _real_data_generator(n_per_variant: int):
    """Production real-data shape: ``(observed, None)`` — no planted truth."""

    def generate(round_idx, plan):
        pattern = tuple(c.id for c in plan.cells)
        data = _fit_round_data(
            round_idx, n_per_variant=n_per_variant, cell_pattern=pattern
        )
        return data, None

    return generate


class TestRealDataMode:
    """Real-data-mode integration: generator returns ``(data, None)``."""

    @pytest.fixture(scope="class")
    def calibrated_real_run(self):
        exp = SequentialExperiment(
            generator=_real_data_generator(N_PER_VARIANT),
            schedule=FixedSchedule(per_round=2 * N_PER_VARIANT, n_rounds=2),
            treatments=list(K2_NAMES),
            calibration=_tiny_artifact(n_treatments=2),
            seed=3,
        )
        per_round_warnings = []
        for _ in range(2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                next(exp)
            per_round_warnings.append(list(caught))
        return exp, per_round_warnings

    def test_runs_end_to_end_with_no_truth_comparison(
        self, calibrated_real_run
    ):
        exp, _ = calibrated_real_run
        assert len(exp.history) == 2
        for r in exp.history:
            assert r.truth_comparison is None
            assert r.next_recommendation is not None
            assert [o.id for o in r.cell_observations] == [
                c.id for c in r.cells_shipped
            ]

    def test_artifact_applied_with_no_calibration_warning(
        self, calibrated_real_run
    ):
        exp, per_round_warnings = calibrated_real_run
        assert all(r.posterior.is_calibrated for r in exp.history)
        assert not [
            w
            for ws in per_round_warnings
            for w in ws
            if issubclass(w.category, UncalibratedWarning)
        ]

    def test_one_warning_when_calibration_skipped(self):
        exp = SequentialExperiment(
            generator=_real_data_generator(N_PER_VARIANT),
            schedule=FixedSchedule(per_round=2 * N_PER_VARIANT, n_rounds=1),
            treatments=list(K2_NAMES),
            seed=4,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = next(exp)
        assert r.truth_comparison is None
        uncalibrated = [
            w
            for w in caught
            if issubclass(w.category, UncalibratedWarning)
        ]
        assert len(uncalibrated) == 1
