"""Contract tests for ``posterior.recommendation_summary`` (6-III batch).

Specs (authoritative):
  openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
    "Posterior result types expose canonical analysis methods"
      (recommendation_summary scenarios, segment=None global snapshot)
  openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
    "RecommendationSummary field set is pinned ... extended with
     expected_value_of_one_more_round" (the EVOMR scenarios)
  Design: "recommendation_summary dials" + the EVOMR closed-form
    preposterior-EVSI decision (mu/sigma normal approximation, one more
    round halves the variance of the future mean).

These tests define "done". The method does NOT exist yet, so the correct
initial red state is AttributeError (no ``recommendation_summary`` on the
result types) or ImportError on ``pytyche.analysis._recommendation`` —
NOT fixture or builder bugs.

Mechanics pinned here (the implementer builds exactly this):
- Scope draws: contrast column ``j = treatment_names.index(treatment)``
  of the metric-native contrast tensor (n, S, K-1); global (segment=None)
  -> per-draw mean over ALL visitors -> (S,); segment -> per-draw mean
  over apply_rule members.  Zero-member segment -> ValueError.
- Quantities over the (S,) lift draws l: probability_positive =
  mean(l > 0); probability_better = mean(l > min_practical_effect);
  probability_harmful = mean(l < -min_practical_effect);
  expected_loss_baseline = mean(maximum(l, 0)); expected_loss_comparison
  = mean(maximum(-l, 0)).
- Decision: same priority order as compare.variants (SHIP iff loss <
  tolerance AND p_positive AND p_better clear their thresholds; else
  STOP on harm; else STOP on futility; else CONTINUE), DecisionThresholds
  defaults when thresholds=None; the result's thresholds dict mirrors the
  five values under the legacy compare.variants keys.
- EVOMR (closed-form normal-approximation EVSI): mu = l.mean(),
  sigma = l.std(ddof=1), s = sigma/sqrt(2), z = |mu|/s,
  EVOMR = s * (pdf(z) - z * cdf(-z)); sigma == 0 -> 0.0 exactly.
  Always populated — never NaN from this method.

Exactness note: the uniform-K2 builder gives EVERY visitor identical
per-draw CATEs, so the scoped (S,) lift vector is the crafted one; where
quantities are asserted with ``==``, draw values are dyadic rationals
(multiples of powers of two), making every partial sum exact regardless
of numpy's reduction order.
"""

from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from pytyche.bcf.config import (
    BinaryBCFResult,
    ContinuousBCFResult,
    HurdleBCFResult,
)
from pytyche.compare.variants import DecisionThresholds
from pytyche.contracts import Decision, EqRule, RecommendationSummary, SegmentRule
from tests.test_analysis._builders import (
    K2_DRAW_OFFSETS,
    K2_VARIANT_NAMES,
    make_binary_posterior,
    make_continuous_posterior,
    make_hurdle_posterior,
    make_k2_device_posterior,
    make_observed,
    make_segment,
    make_uniform_k3_posterior,
)

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

#: 8 feature rows x 2 variants = 16 visitors.
_UNIFORM_FEATURES = pd.DataFrame({"device": ["mobile", "desktop"] * 4})


def _uniform_observed(metric: str = "revenue_per_visitor"):
    return make_observed(_UNIFORM_FEATURES, K2_VARIANT_NAMES, metric=metric)


def _n_uniform_visitors() -> int:
    return len(_UNIFORM_FEATURES) * len(K2_VARIANT_NAMES)


def _uniform_k2_posterior(lift_draws) -> HurdleBCFResult:
    """K=2 hurdle posterior where EVERY visitor carries *lift_draws*.

    The per-draw mean over any visitor scope is then the crafted draw
    value itself, so the (S,) lift vector entering
    ``recommendation_summary`` is chosen by hand.
    """
    draws = np.asarray(lift_draws, dtype=np.float64)
    n = _n_uniform_visitors()
    cate = np.broadcast_to(draws, (n, draws.shape[0])).copy()
    return make_hurdle_posterior(_uniform_observed(), cate)


# ---------------------------------------------------------------------------
# Return shape + signature
# ---------------------------------------------------------------------------


class TestReturnShapeAndSignature:
    def test_returns_summary_with_default_thresholds_dict(self):
        posterior = _uniform_k2_posterior([0.5625, 0.4375] * 5)

        summary = posterior.recommendation_summary("treatment")

        assert isinstance(summary, RecommendationSummary)
        assert summary.thresholds == {
            "expected_loss_tolerance": 0.01,
            "p_positive_threshold": 0.95,
            "p_better_threshold": 0.80,
            "futility_threshold": 0.05,
            "harm_threshold": 0.90,
        }

    def test_signature_defaults(self):
        """(treatment, segment=None, *, thresholds=None,
        min_practical_effect=0.02) — the established compare.variants
        dial semantics, preserved."""
        params = inspect.signature(
            HurdleBCFResult.recommendation_summary
        ).parameters
        assert params["segment"].default is None
        assert params["thresholds"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["thresholds"].default is None
        assert (
            params["min_practical_effect"].kind
            is inspect.Parameter.KEYWORD_ONLY
        )
        assert params["min_practical_effect"].default == 0.02


# ---------------------------------------------------------------------------
# Quantities (exact, hand-computed)
# ---------------------------------------------------------------------------


class TestQuantities:
    def test_quantities_exact_on_crafted_draws(self):
        """Dyadic draws, min_practical_effect=0.02 default:
        l = [0.5 x6, -0.125 x2, 0.015625, 0.03125] ->
        p_positive 8/10, p_better 7/10 (six 0.5s + 0.03125),
        p_harmful 2/10, e_loss_baseline (3.0 + 0.046875)/10,
        e_loss_comparison 0.25/10."""
        posterior = _uniform_k2_posterior(
            [0.5] * 6 + [-0.125, -0.125, 0.015625, 0.03125]
        )

        summary = posterior.recommendation_summary("treatment")

        assert summary.probability_positive == 0.8
        assert summary.probability_better == 0.7
        assert summary.probability_harmful == 0.2
        assert summary.expected_loss_baseline == 0.3046875
        assert summary.expected_loss_comparison == 0.025

    def test_continuous_losses_are_metric_native(self):
        """Continuous contrasts destandardize by y_std: constant
        standardized tau c=0.25 at y_std=2 -> lift 0.5/draw ->
        expected_loss_baseline == 2c exactly."""
        posterior = make_continuous_posterior(
            _uniform_observed(),
            np.full((_n_uniform_visitors(), 8), 0.25, dtype=np.float64),
            y_std=2.0,
        )

        summary = posterior.recommendation_summary("treatment")

        assert summary.expected_loss_baseline == 0.5
        assert summary.expected_loss_comparison == 0.0
        assert summary.probability_positive == 1.0

    def test_binary_losses_are_probability_scale(self):
        """Binary contrasts are the probit difference on the +/-0.5
        adaptive basis: mu=0, tau=0.5 -> lift cdf(0.25) - cdf(-0.25)
        per draw."""
        posterior = make_binary_posterior(
            _uniform_observed(),
            np.full((_n_uniform_visitors(), 8), 0.5, dtype=np.float64),
        )

        summary = posterior.recommendation_summary("treatment")

        expected_lift = float(norm.cdf(0.25) - norm.cdf(-0.25))
        assert summary.expected_loss_baseline == pytest.approx(
            expected_lift, abs=1e-12
        )
        assert summary.expected_loss_comparison == 0.0
        assert summary.probability_positive == 1.0


# ---------------------------------------------------------------------------
# Decision rule (compare.variants priority order)
# ---------------------------------------------------------------------------


class TestDecisionRule:
    def test_ship_when_all_three_gates_clear(self):
        """Strongly positive draws (0.5 +/- 0.0625): e_loss_comparison
        0.0 < 0.01, p_positive 1.0 > 0.95, p_better 1.0 > 0.80 -> SHIP."""
        posterior = _uniform_k2_posterior([0.5625, 0.4375] * 5)

        summary = posterior.recommendation_summary("treatment")

        assert summary.decision is Decision.SHIP
        assert summary.expected_loss_comparison < 0.01
        assert summary.probability_positive > 0.95
        assert summary.probability_better > 0.80

    def test_stop_on_harm(self):
        """Strongly negative draws: SHIP fails (p_positive 0.0), harm
        gate fires (p_harmful 1.0 > 0.90) -> STOP."""
        posterior = _uniform_k2_posterior([-0.5625, -0.4375] * 5)

        summary = posterior.recommendation_summary("treatment")

        assert summary.decision is Decision.STOP
        assert summary.probability_harmful == 1.0

    def test_stop_on_futility(self):
        """Draws hugging zero from above, inside (0, 0.02):
        l = [2^-9, 2^-7] alternating.
        SHIP gate: e_loss_comparison = 0.0 < 0.01 PASSES and p_positive
        = 1.0 > 0.95 PASSES, but p_better = 0.0 is NOT > 0.80 -> no SHIP.
        Harm gate: p_harmful = 0.0 is NOT > 0.90 -> no harm STOP.
        Futility gate: p_better = 0.0 < 0.05 -> STOP."""
        posterior = _uniform_k2_posterior([0.001953125, 0.0078125] * 5)

        summary = posterior.recommendation_summary("treatment")

        assert summary.decision is Decision.STOP
        assert summary.probability_positive == 1.0
        assert summary.probability_better == 0.0

    def test_continue_when_no_gate_fires(self):
        """Mixed draws (six +0.5, four -0.5): SHIP fails (p_positive 0.6,
        e_loss_comparison 0.2), harm fails (p_harmful 0.4 < 0.90),
        futility fails (p_better 0.6 > 0.05) -> CONTINUE."""
        posterior = _uniform_k2_posterior([0.5] * 6 + [-0.5] * 4)

        summary = posterior.recommendation_summary("treatment")

        assert summary.decision is Decision.CONTINUE

    def test_custom_thresholds_flip_the_decision(self):
        """The CONTINUE fixture SHIPs under looser custom thresholds
        (0.2 < 0.25 tolerance, 0.6 > 0.5 on both probability gates), and
        the result's thresholds dict mirrors the custom values."""
        posterior = _uniform_k2_posterior([0.5] * 6 + [-0.5] * 4)
        thresholds = DecisionThresholds(
            expected_loss_tolerance=0.25,
            p_positive_threshold=0.5,
            p_better_threshold=0.5,
        )

        summary = posterior.recommendation_summary(
            "treatment", thresholds=thresholds
        )

        assert summary.decision is Decision.SHIP
        assert summary.thresholds == {
            "expected_loss_tolerance": 0.25,
            "p_positive_threshold": 0.5,
            "p_better_threshold": 0.5,
            "futility_threshold": 0.05,
            "harm_threshold": 0.90,
        }


# ---------------------------------------------------------------------------
# Scoping (global vs segment, K >= 3 contrast columns)
# ---------------------------------------------------------------------------


class TestScoping:
    def test_global_uses_all_visitors_segment_restricts_to_members(self):
        """Device posterior: mobile rows +0.5+offset, others -0.5+offset,
        balanced 20/20 — the global per-draw mean is the offset alone
        (8 of 16 positive, none clearing +/-0.02), while the mobile
        segment's per-draw mean is 0.5+offset (all positive, all clearing
        +0.02)."""
        posterior = make_k2_device_posterior()
        seg = make_segment(
            1,
            SegmentRule("mobile", (EqRule("device", "mobile"),)),
            K2_VARIANT_NAMES,
        )

        global_summary = posterior.recommendation_summary("treatment")
        mobile_summary = posterior.recommendation_summary(
            "treatment", segment=seg
        )

        assert global_summary.probability_positive == 0.5
        assert global_summary.probability_better == 0.0
        assert global_summary.probability_harmful == 0.0
        # mean(max(offsets, 0)) = 2 * (0.02 / 15) — the symmetric-offset
        # one-sided mean; same value on both loss sides by symmetry.
        expected_global_loss = float(
            np.maximum(K2_DRAW_OFFSETS, 0.0).mean()
        )
        assert global_summary.expected_loss_baseline == pytest.approx(
            expected_global_loss, abs=1e-9
        )
        assert global_summary.expected_loss_comparison == pytest.approx(
            expected_global_loss, abs=1e-9
        )

        assert mobile_summary.probability_positive == 1.0
        assert mobile_summary.probability_better == 1.0
        assert mobile_summary.probability_harmful == 0.0
        assert mobile_summary.expected_loss_comparison == 0.0
        assert mobile_summary.expected_loss_baseline == pytest.approx(
            0.5, abs=1e-9
        )

    def test_k3_treatment_selects_its_contrast_column(self):
        """Per-draw contrast vectors: six draws (0.5, 0.1) and four draws
        (-0.2, -0.1).  'treatment' reads column 0 (losses 0.3 / 0.08),
        'treatment_2' reads column 1 (losses 0.06 / 0.04)."""
        posterior = make_uniform_k3_posterior(winners=[1] * 6 + [0] * 4)

        first = posterior.recommendation_summary("treatment")
        second = posterior.recommendation_summary("treatment_2")

        assert first.probability_positive == 0.6
        assert first.expected_loss_baseline == pytest.approx(0.3, abs=1e-9)
        assert first.expected_loss_comparison == pytest.approx(
            0.08, abs=1e-9
        )
        assert second.probability_positive == 0.6
        assert second.expected_loss_baseline == pytest.approx(
            0.06, abs=1e-9
        )
        assert second.expected_loss_comparison == pytest.approx(
            0.04, abs=1e-9
        )


# ---------------------------------------------------------------------------
# expected_value_of_one_more_round (closed-form normal-approximation EVSI)
# ---------------------------------------------------------------------------


class TestExpectedValueOfOneMoreRound:
    def test_formula_matches_closed_form(self):
        """Alternating dyadic draws (0.375/0.125 -> mu=0.25 exactly):
        EVOMR = s * (pdf(z) - z * cdf(-z)) with s = sigma/sqrt(2),
        z = |mu|/s, sigma = std(ddof=1)."""
        draws = np.array([0.375, 0.125] * 8, dtype=np.float64)
        posterior = _uniform_k2_posterior(draws)

        summary = posterior.recommendation_summary("treatment")

        mu = float(draws.mean())
        sigma = float(draws.std(ddof=1))
        s = sigma / math.sqrt(2.0)
        z = abs(mu) / s
        expected = s * (norm.pdf(z) - z * norm.cdf(-z))
        assert summary.expected_value_of_one_more_round == pytest.approx(
            expected, abs=1e-12
        )

    def test_below_expected_loss_on_mid_experiment_fixture(self):
        """Draws straddling zero (mu=0.05, sigma~0.2): one more round
        reduces decision risk but cannot eliminate it — 0 < EVOMR <
        expected_loss_comparison (= 0.075 here)."""
        posterior = _uniform_k2_posterior([0.25, -0.15] * 8)

        summary = posterior.recommendation_summary("treatment")

        assert summary.expected_loss_comparison == pytest.approx(
            0.075, abs=1e-9
        )
        assert summary.expected_loss_comparison > 0.0
        assert 0.0 < summary.expected_value_of_one_more_round
        assert (
            summary.expected_value_of_one_more_round
            < summary.expected_loss_comparison
        )

    def test_near_zero_at_convergence(self):
        """Tight draws far from zero (mu=0.5, sigma~0.01): the decision
        is unambiguous and another round is worthless (z ~ 70)."""
        posterior = _uniform_k2_posterior([0.51, 0.49] * 8)

        summary = posterior.recommendation_summary("treatment")

        assert summary.expected_value_of_one_more_round < 1e-6

    def test_degenerate_sigma_zero_returns_exact_zero(self):
        """Constant draws -> sigma = 0 -> EVOMR == 0.0 exactly; no NaN,
        no divide-by-zero warning leaks from the method."""
        posterior = _uniform_k2_posterior([0.5] * 8)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            summary = posterior.recommendation_summary("treatment")

        assert summary.expected_value_of_one_more_round == 0.0
        assert not math.isnan(summary.expected_value_of_one_more_round)

    def test_single_draw_posterior_is_warning_free_and_zero(self):
        """S=1: one draw carries no spread information — EVOMR is the
        degenerate 0.0 WITHOUT numpy RuntimeWarnings leaking from
        std(ddof=1) (filterwarnings=error configs must not crash)."""
        posterior = _uniform_k2_posterior([0.5])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            summary = posterior.recommendation_summary("treatment")

        assert summary.expected_value_of_one_more_round == 0.0
        assert not math.isnan(summary.expected_value_of_one_more_round)


# ---------------------------------------------------------------------------
# Polymorphism and guards
# ---------------------------------------------------------------------------


class TestPolymorphismAndGuards:
    @pytest.mark.parametrize(
        "cls", [HurdleBCFResult, ContinuousBCFResult, BinaryBCFResult]
    )
    def test_method_present_on_all_three_result_types(self, cls):
        assert callable(
            inspect.getattr_static(cls, "recommendation_summary")
        )

    def test_unknown_treatment_raises_naming_valid_names(self):
        posterior = make_uniform_k3_posterior(winners=[1] * 4)

        with pytest.raises(ValueError) as excinfo:
            posterior.recommendation_summary("nonexistent")

        message = str(excinfo.value)
        assert "nonexistent" in message
        assert "treatment_2" in message  # the valid names are listed

    def test_zero_member_segment_raises(self):
        """A segment whose rule matches no visitors raises ValueError —
        an empty-scope mean would otherwise produce NaN quantities."""
        posterior = make_k2_device_posterior()
        seg = make_segment(
            3,
            SegmentRule("nobody", (EqRule("device", "tv"),)),
            K2_VARIANT_NAMES,
        )

        with pytest.raises(ValueError, match="segment"):
            posterior.recommendation_summary("treatment", segment=seg)

    def test_observed_none_raises_value_error(self):
        posterior = make_hurdle_posterior(
            None, np.full((4, 8), 0.5, dtype=np.float64)
        )
        with pytest.raises(ValueError, match="observed"):
            posterior.recommendation_summary("treatment")
