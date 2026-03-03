"""Tests for the BCF model builder (binary and continuous variants).

MCMC-based tests — ``@pytest.mark.statistical``. Module-scoped fixtures
run one fit each, shared across all compilation tests in each section.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd
import arviz as az
import pytest
from scipy.special import expit as _expit

pytest.importorskip("pymc_bart", reason="pymc_bart not installed")
pytest.skip(
    "PyMC-BART BCF tests disabled — StochTree replacement pending (feat/bcf-spike)",
    allow_module_level=True,
)

from pytyche.v2.bcf import fit_binary_bcf, fit_continuous_bcf, extract_binary_cates, extract_continuous_cates, extract_cate_ci, _prepare_bcf_data, evaluate_group_recovery, fit_hurdle_bcf, HurdleDecomposition
from tests.conftest import EXACT, TIGHT, BUSINESS, RECOVERY
from pytyche.v2.analyze import SamplingConfig
from pytyche.v2.contracts import ObservedExperimentData
from pytyche.v2.generate_core import V2GeneratorConfig, generate_v2_core
from pytyche.v2.generate_scenarios import TEMPLATES


# ---------------------------------------------------------------------------
# Sampling config — minimal for compilation tests (shapes only, not accuracy)
# ---------------------------------------------------------------------------

_FAST_BCF = SamplingConfig(draws=200, tune=100, chains=2, cores=2, random_seed=42)


# ---------------------------------------------------------------------------
# Module-scoped fixture — single fit shared across all compilation tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reversal_binary_fit() -> tuple[az.InferenceData, ObservedExperimentData]:
    config, _meta = TEMPLATES["reversal"](metric_id="conversion_rate", effect_scale=1.0, n_visitors=500, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed
    idata = fit_binary_bcf(observed, ["x1", "x2"], _FAST_BCF)
    return idata, observed


# ---------------------------------------------------------------------------
# Compilation tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_binary_bcf_produces_inference_data(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    assert isinstance(idata, az.InferenceData)


@pytest.mark.statistical
def test_binary_bcf_has_mu_tau_posteriors(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    posterior_vars = list(idata.posterior.data_vars)
    assert "mu" in posterior_vars
    assert "tau" in posterior_vars


@pytest.mark.statistical
def test_binary_bcf_posterior_shapes(reversal_binary_fit: tuple) -> None:
    idata, observed = reversal_binary_fit
    n_visitors = sum(v.n_visitors for v in observed.variants)
    chains = _FAST_BCF.chains
    draws = _FAST_BCF.draws

    mu_shape = idata.posterior["mu"].shape
    tau_shape = idata.posterior["tau"].shape

    assert mu_shape == (chains, draws, n_visitors)
    assert tau_shape == (chains, draws, n_visitors)


# ---------------------------------------------------------------------------
# Continuous BCF fixture — single fit shared across all continuous tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def continuous_fit() -> tuple[az.InferenceData, int]:
    config, _meta = TEMPLATES["constant"](metric_id="revenue_per_visitor", effect_scale=1.0, n_visitors=500, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    X, Z, Y_conv, Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    mask = Y_conv.astype(bool)
    X_conv, Z_conv = X[mask], Z[mask]
    Y_log = np.log(np.clip(Y_rev[mask], 1e-10, None))

    idata = fit_continuous_bcf(Y_log, X_conv, Z_conv, _FAST_BCF)
    return idata, len(Y_log)


# ---------------------------------------------------------------------------
# Continuous BCF compilation tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_continuous_bcf_produces_inference_data(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    assert isinstance(idata, az.InferenceData)


@pytest.mark.statistical
def test_continuous_bcf_has_mu_tau_sigma_posteriors(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    posterior_vars = list(idata.posterior.data_vars)
    assert "mu" in posterior_vars
    assert "tau" in posterior_vars
    assert "sigma" in posterior_vars


@pytest.mark.statistical
def test_continuous_bcf_posterior_shapes(continuous_fit: tuple) -> None:
    idata, n_converters = continuous_fit
    chains = _FAST_BCF.chains
    draws = _FAST_BCF.draws

    mu_shape = idata.posterior["mu"].shape
    tau_shape = idata.posterior["tau"].shape
    sigma_shape = idata.posterior["sigma"].shape

    assert mu_shape == (chains, draws, n_converters)
    assert tau_shape == (chains, draws, n_converters)
    assert sigma_shape == (chains, draws)


# ---------------------------------------------------------------------------
# Binary CATE extraction tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_binary_cates_shape(reversal_binary_fit: tuple) -> None:
    idata, observed = reversal_binary_fit
    n_visitors = sum(v.n_visitors for v in observed.variants)
    cates = extract_binary_cates(idata)
    assert cates.shape == (n_visitors,)


@pytest.mark.statistical
def test_binary_cates_probability_scale(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    cates = extract_binary_cates(idata)
    # Probability differences must lie in (-1, 1); raw logit-scale tau can be much larger
    assert np.all(cates > -1.0)
    assert np.all(cates < 1.0)


@pytest.mark.statistical
def test_binary_cates_not_raw_tau(reversal_binary_fit: tuple) -> None:
    idata, _ = reversal_binary_fit
    raw_tau_mean = idata.posterior["tau"].values.mean(axis=(0, 1))
    cates = extract_binary_cates(idata)
    # extract_binary_cates applies invlogit transform — result must differ from raw tau mean
    assert not np.allclose(cates, raw_tau_mean)


# ---------------------------------------------------------------------------
# Continuous CATE extraction tests
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_continuous_cates_shape(continuous_fit: tuple) -> None:
    idata, n_converters = continuous_fit
    cates = extract_continuous_cates(idata)
    assert cates.shape == (n_converters,)


@pytest.mark.statistical
def test_continuous_cates_finite(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    cates = extract_continuous_cates(idata)
    assert np.all(np.isfinite(cates))


@pytest.mark.statistical
def test_continuous_cates_is_mean_tau(continuous_fit: tuple) -> None:
    idata, _ = continuous_fit
    raw_tau_mean = idata.posterior["tau"].values.mean(axis=(0, 1))
    cates = extract_continuous_cates(idata)
    # Continuous CATEs are exactly the posterior mean of tau — no transform applied
    np.testing.assert_allclose(cates, raw_tau_mean, atol=EXACT)


# ---------------------------------------------------------------------------
# Recovery test infrastructure
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RecoveryFixture:
    """Pre-fitted BCF results for a scenario, with aligned truth.

    Attributes
    ----------
    idata:
        Posterior samples from fit_binary_bcf.
    cates:
        Estimated per-visitor CATEs from extract_binary_cates (probability scale).
    true_cates:
        Ground-truth CATEs in observed visitor order (control then treatment),
        recomputed from surfaces applied to the observed feature matrix.
    features:
        Feature matrix X in observed visitor order.
    treatment:
        Treatment indicator Z (0=control, 1=treatment).
    """

    idata: az.InferenceData
    cates: np.ndarray
    true_cates: np.ndarray
    features: np.ndarray
    treatment: np.ndarray


# Sampling config for recovery tests — more draws than compilation tests for
# accurate posterior means, but still bounded to stay within the 10-minute budget.
_RECOVERY_SAMPLING = SamplingConfig(draws=1000, tune=500, chains=2, cores=2, random_seed=42)


def _compute_true_cates_in_observed_order(
    config,
    observed: ObservedExperimentData,
) -> np.ndarray:
    """Compute truth CATEs aligned with the observed visitor concatenation order.

    The generator's assign_and_observe splits visitors via random indices so the
    observed DataFrame order (control then treatment) differs from the original
    feature matrix order that CalibrationTruth.cate_per_visitor uses.

    Solution: recompute truth CATEs by applying the config's surfaces to the
    observed-order feature matrix.  Surfaces are deterministic functions of
    features, so this is exact.

    Parameters
    ----------
    config:
        V2GeneratorConfig — provides metric_mode with p0_surface and p1_surface.
    observed:
        ObservedExperimentData — variants[0] is control, variants[1] is treatment.

    Returns
    -------
    np.ndarray
        Per-visitor true CATEs in observed order (control then treatment).
    """
    all_visitors = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )
    features_df = all_visitors[["x1", "x2"]]
    p0 = config.metric_mode.p0_surface.fn(features_df)
    p1 = config.metric_mode.p1_surface.fn(features_df)
    return (p1 - p0).astype(float)


# ---------------------------------------------------------------------------
# Recovery fixtures — one module-scoped fit per scenario
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reversal_recovery() -> RecoveryFixture:
    """Fit binary BCF on reversal template and compute aligned truth CATEs."""
    config, _meta = TEMPLATES["reversal"](metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    idata = fit_binary_bcf(observed, ["x1", "x2"], _RECOVERY_SAMPLING)
    cates = extract_binary_cates(idata)
    true_cates = _compute_true_cates_in_observed_order(config, observed)

    X, Z, _Y_conv, _Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    return RecoveryFixture(
        idata=idata,
        cates=cates,
        true_cates=true_cates,
        features=X,
        treatment=Z,
    )


@pytest.fixture(scope="module")
def sparse_benefit_recovery() -> RecoveryFixture:
    """Fit binary BCF on sparse_benefit template and compute aligned truth CATEs."""
    config, _meta = TEMPLATES["sparse_benefit"](metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    idata = fit_binary_bcf(observed, ["x1", "x2"], _RECOVERY_SAMPLING)
    cates = extract_binary_cates(idata)
    true_cates = _compute_true_cates_in_observed_order(config, observed)

    X, Z, _Y_conv, _Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    return RecoveryFixture(
        idata=idata,
        cates=cates,
        true_cates=true_cates,
        features=X,
        treatment=Z,
    )


@pytest.fixture(scope="module")
def nonlinear_recovery() -> RecoveryFixture:
    """Fit binary BCF on nonlinear template and compute aligned truth CATEs."""
    config, _meta = TEMPLATES["nonlinear"](metric_id="conversion_rate", effect_scale=1.0, n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed

    idata = fit_binary_bcf(observed, ["x1", "x2"], _RECOVERY_SAMPLING)
    cates = extract_binary_cates(idata)
    true_cates = _compute_true_cates_in_observed_order(config, observed)

    X, Z, _Y_conv, _Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    return RecoveryFixture(
        idata=idata,
        cates=cates,
        true_cates=true_cates,
        features=X,
        treatment=Z,
    )


# ---------------------------------------------------------------------------
# Task 4.1: Reversal recovery tests
# ---------------------------------------------------------------------------


class TestReversalRecovery:
    """BCF CATE recovery tests on the reversal scenario (S2 gate)."""

    @pytest.mark.statistical
    def test_rmse_within_business(self, reversal_recovery: RecoveryFixture) -> None:
        rmse = float(np.sqrt(np.mean(
            (reversal_recovery.cates - reversal_recovery.true_cates) ** 2
        )))
        assert rmse < BUSINESS, (
            f"RMSE {rmse:.4f} exceeds BUSINESS={BUSINESS}. "
            f"CATE range: estimated [{reversal_recovery.cates.min():.4f}, "
            f"{reversal_recovery.cates.max():.4f}], "
            f"true [{reversal_recovery.true_cates.min():.4f}, "
            f"{reversal_recovery.true_cates.max():.4f}]"
        )

    @pytest.mark.statistical
    def test_sign_accuracy(self, reversal_recovery: RecoveryFixture) -> None:
        sign_correct = (
            np.sign(reversal_recovery.cates) == np.sign(reversal_recovery.true_cates)
        )
        accuracy = float(sign_correct.mean())
        assert accuracy >= 0.70, (
            f"Sign accuracy {accuracy:.2f} < 0.70. "
            f"Correct: {sign_correct.sum()}/{len(sign_correct)}"
        )

    @pytest.mark.statistical
    def test_identifies_positive_and_negative(
        self, reversal_recovery: RecoveryFixture
    ) -> None:
        has_positive = bool(np.any(reversal_recovery.cates > 0))
        has_negative = bool(np.any(reversal_recovery.cates < 0))
        assert has_positive, (
            f"No positive CATE visitors identified. "
            f"CATE range: [{reversal_recovery.cates.min():.4f}, "
            f"{reversal_recovery.cates.max():.4f}]"
        )
        assert has_negative, (
            f"No negative CATE visitors identified. "
            f"CATE range: [{reversal_recovery.cates.min():.4f}, "
            f"{reversal_recovery.cates.max():.4f}]"
        )


# ---------------------------------------------------------------------------
# Task 4.2: Sparse benefit recovery tests
# ---------------------------------------------------------------------------


class TestSparseBenefitRecovery:
    """BCF CATE recovery tests on the sparse benefit scenario (S2 gate)."""

    @pytest.mark.statistical
    def test_rmse_within_business(
        self, sparse_benefit_recovery: RecoveryFixture
    ) -> None:
        rmse = float(np.sqrt(np.mean(
            (sparse_benefit_recovery.cates - sparse_benefit_recovery.true_cates) ** 2
        )))
        assert rmse < BUSINESS, (
            f"RMSE {rmse:.4f} exceeds BUSINESS={BUSINESS}. "
            f"CATE range: estimated [{sparse_benefit_recovery.cates.min():.4f}, "
            f"{sparse_benefit_recovery.cates.max():.4f}], "
            f"true [{sparse_benefit_recovery.true_cates.min():.4f}, "
            f"{sparse_benefit_recovery.true_cates.max():.4f}]"
        )


# ---------------------------------------------------------------------------
# Task 4.3: Nonlinear recovery tests
# ---------------------------------------------------------------------------


class TestNonlinearRecovery:
    """BCF CATE recovery tests on the nonlinear scenario (S2 gate)."""

    @pytest.mark.statistical
    def test_rmse_within_business(self, nonlinear_recovery: RecoveryFixture) -> None:
        rmse = float(np.sqrt(np.mean(
            (nonlinear_recovery.cates - nonlinear_recovery.true_cates) ** 2
        )))
        assert rmse < BUSINESS, (
            f"RMSE {rmse:.4f} exceeds BUSINESS={BUSINESS}. "
            f"CATE range: estimated [{nonlinear_recovery.cates.min():.4f}, "
            f"{nonlinear_recovery.cates.max():.4f}], "
            f"true [{nonlinear_recovery.true_cates.min():.4f}, "
            f"{nonlinear_recovery.true_cates.max():.4f}]"
        )


# ---------------------------------------------------------------------------
# Task 6.1: Reversal group recovery tests
# ---------------------------------------------------------------------------


class TestReversalGroupRecovery:
    """Group-level CATE recovery tests on the reversal scenario.

    Groups are truth-defined by x1 sign: x1 >= 0 → positive CATE,
    x1 < 0 → negative CATE.
    """

    @pytest.mark.statistical
    def test_group_sign_accuracy(self, reversal_recovery: RecoveryFixture) -> None:
        """Both groups should have the correct CATE sign."""
        groups = np.where(
            reversal_recovery.features[:, 0] >= 0, "x1_positive", "x1_negative"
        )
        result = evaluate_group_recovery(
            reversal_recovery.cates, reversal_recovery.true_cates, groups
        )
        assert result.sign_accuracy == 1.0, (
            f"Sign accuracy {result.sign_accuracy:.2f} < 1.0. "
            f"Group means estimated: {result.group_mean_estimated}, "
            f"true: {result.group_mean_true}"
        )

    @pytest.mark.statistical
    def test_contrast_sign(self, reversal_recovery: RecoveryFixture) -> None:
        """Estimated contrast (positive group − negative group) has same sign as truth."""
        groups = np.where(
            reversal_recovery.features[:, 0] >= 0, "x1_positive", "x1_negative"
        )
        result = evaluate_group_recovery(
            reversal_recovery.cates, reversal_recovery.true_cates, groups
        )
        est_contrast = (
            result.group_mean_estimated["x1_positive"]
            - result.group_mean_estimated["x1_negative"]
        )
        true_contrast = (
            result.group_mean_true["x1_positive"]
            - result.group_mean_true["x1_negative"]
        )
        assert np.sign(est_contrast) == np.sign(true_contrast), (
            f"Contrast sign mismatch: estimated={est_contrast:.4f}, "
            f"true={true_contrast:.4f}"
        )


# ---------------------------------------------------------------------------
# Task 6.2: Sparse benefit group recovery tests
# ---------------------------------------------------------------------------


class TestSparseBenefitGroupRecovery:
    """Group-level CATE recovery tests on the sparse benefit scenario.

    Groups are truth-defined by benefit threshold on x1:
    visitors above norm.ppf(0.85) receive treatment benefit, others do not.
    """

    @pytest.mark.statistical
    def test_no_benefit_near_zero(
        self, sparse_benefit_recovery: RecoveryFixture
    ) -> None:
        """No-benefit group mean CATE should be near zero (< RECOVERY)."""
        from scipy.stats import norm
        cutoff = norm.ppf(1.0 - 0.15)
        groups = np.where(
            sparse_benefit_recovery.features[:, 0] >= cutoff, "benefit", "no_benefit"
        )
        result = evaluate_group_recovery(
            sparse_benefit_recovery.cates, sparse_benefit_recovery.true_cates, groups
        )
        assert abs(result.group_mean_estimated["no_benefit"]) < RECOVERY, (
            f"No-benefit group mean {result.group_mean_estimated['no_benefit']:.4f} "
            f"not near zero (threshold={RECOVERY})"
        )

    @pytest.mark.statistical
    def test_benefit_group_positive(
        self, sparse_benefit_recovery: RecoveryFixture
    ) -> None:
        """Benefit group mean estimated CATE should be positive."""
        from scipy.stats import norm
        cutoff = norm.ppf(1.0 - 0.15)
        groups = np.where(
            sparse_benefit_recovery.features[:, 0] >= cutoff, "benefit", "no_benefit"
        )
        result = evaluate_group_recovery(
            sparse_benefit_recovery.cates, sparse_benefit_recovery.true_cates, groups
        )
        assert result.group_mean_estimated["benefit"] > 0, (
            f"Benefit group mean {result.group_mean_estimated['benefit']:.4f} "
            f"is not positive"
        )

    @pytest.mark.statistical
    def test_contrast_within_business(
        self, sparse_benefit_recovery: RecoveryFixture
    ) -> None:
        """Estimated contrast (benefit − no_benefit) within BUSINESS of true contrast."""
        from scipy.stats import norm
        cutoff = norm.ppf(1.0 - 0.15)
        groups = np.where(
            sparse_benefit_recovery.features[:, 0] >= cutoff, "benefit", "no_benefit"
        )
        result = evaluate_group_recovery(
            sparse_benefit_recovery.cates, sparse_benefit_recovery.true_cates, groups
        )
        est_contrast = (
            result.group_mean_estimated["benefit"]
            - result.group_mean_estimated["no_benefit"]
        )
        true_contrast = (
            result.group_mean_true["benefit"]
            - result.group_mean_true["no_benefit"]
        )
        assert abs(est_contrast - true_contrast) < BUSINESS, (
            f"Contrast error {abs(est_contrast - true_contrast):.4f} "
            f"exceeds BUSINESS={BUSINESS}. "
            f"Estimated contrast={est_contrast:.4f}, true contrast={true_contrast:.4f}"
        )


# ---------------------------------------------------------------------------
# Task 6.3: Rank correlation tests
# ---------------------------------------------------------------------------


class TestRankCorrelation:
    """Spearman rank correlation of group-mean CATEs by true-CATE quartiles.

    Quartiles are defined by true CATE values, so group order is known.
    A correlation >= 0.80 means BCF correctly orders the groups by effect size.
    """

    @pytest.mark.statistical
    def test_reversal_rank_correlation(
        self, reversal_recovery: RecoveryFixture
    ) -> None:
        """Spearman rho of quartile-group means (reversal) >= 0.80."""
        quartiles = np.digitize(
            reversal_recovery.true_cates,
            np.quantile(reversal_recovery.true_cates, [0.25, 0.5, 0.75]),
        )
        groups = np.array([f"Q{q + 1}" for q in quartiles])
        result = evaluate_group_recovery(
            reversal_recovery.cates, reversal_recovery.true_cates, groups
        )
        assert result.rank_correlation >= 0.80, (
            f"Rank correlation {result.rank_correlation:.3f} < 0.80. "
            f"Group means estimated: {result.group_mean_estimated}, "
            f"true: {result.group_mean_true}"
        )

    @pytest.mark.statistical
    def test_nonlinear_rank_correlation(
        self, nonlinear_recovery: RecoveryFixture
    ) -> None:
        """Spearman rho of quartile-group means (nonlinear) >= 0.80."""
        quartiles = np.digitize(
            nonlinear_recovery.true_cates,
            np.quantile(nonlinear_recovery.true_cates, [0.25, 0.5, 0.75]),
        )
        groups = np.array([f"Q{q + 1}" for q in quartiles])
        result = evaluate_group_recovery(
            nonlinear_recovery.cates, nonlinear_recovery.true_cates, groups
        )
        assert result.rank_correlation >= 0.80, (
            f"Rank correlation {result.rank_correlation:.3f} < 0.80. "
            f"Group means estimated: {result.group_mean_estimated}, "
            f"true: {result.group_mean_true}"
        )


# ---------------------------------------------------------------------------
# Tasks 8.1 / 8.2: Hurdle decomposition — heavy_tail scenario
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class HeavyTailBundle:
    """Generated data from heavy_tail_scenario, shared across hurdle fit fixtures.

    Attributes
    ----------
    observed:
        ObservedExperimentData from generate_v2_core.
    config:
        V2GeneratorConfig used to produce observed (for truth surface access).
    X:
        Feature matrix, shape (n_total, 2).
    Z:
        Treatment indicator, shape (n_total,).
    Y_conv:
        Binary conversion outcome, shape (n_total,).
    Y_rev:
        Revenue outcome, shape (n_total,).
    mask:
        Boolean converter mask, shape (n_total,).
    """

    observed: ObservedExperimentData
    config: V2GeneratorConfig
    X: np.ndarray
    Z: np.ndarray
    Y_conv: np.ndarray
    Y_rev: np.ndarray
    mask: np.ndarray


@pytest.fixture(scope="module")
def heavy_tail_bundle() -> HeavyTailBundle:
    """Generate constant revenue_per_visitor scenario data; shared by both hurdle fit fixtures."""
    config, _meta = TEMPLATES["constant"](metric_id="revenue_per_visitor", effect_scale=1.0, n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    observed = bundle.observed
    X, Z, Y_conv, Y_rev, _X_with_prop = _prepare_bcf_data(observed, ["x1", "x2"])
    mask = Y_conv.astype(bool)
    return HeavyTailBundle(
        observed=observed,
        config=config,
        X=X,
        Z=Z,
        Y_conv=Y_conv,
        Y_rev=Y_rev,
        mask=mask,
    )


@pytest.fixture(scope="module")
def heavy_tail_conversion_fit(
    heavy_tail_bundle: HeavyTailBundle,
) -> tuple[az.InferenceData, ObservedExperimentData]:
    """Fit binary BCF on heavy_tail conversion outcome with recovery-quality sampling."""
    idata = fit_binary_bcf(
        heavy_tail_bundle.observed, ["x1", "x2"], _RECOVERY_SAMPLING
    )
    return idata, heavy_tail_bundle.observed


@pytest.fixture(scope="module")
def heavy_tail_severity_fit(
    heavy_tail_bundle: HeavyTailBundle,
) -> tuple[az.InferenceData, int, np.ndarray]:
    """Fit continuous BCF on log-revenue from converters in heavy_tail scenario."""
    mask = heavy_tail_bundle.mask
    X_conv = heavy_tail_bundle.X[mask]
    Z_conv = heavy_tail_bundle.Z[mask]
    Y_log = np.log(np.clip(heavy_tail_bundle.Y_rev[mask], 1e-10, None))
    idata = fit_continuous_bcf(Y_log, X_conv, Z_conv, _RECOVERY_SAMPLING)
    return idata, int(mask.sum()), mask


# ---------------------------------------------------------------------------
# Task 8.1: Conversion BCF on hurdle scenario
# ---------------------------------------------------------------------------


class TestHeavyTailConversionBCF:
    """Binary BCF on heavy_tail conversion outcome.

    True conversion CATE = 0.05 for all visitors (constant surfaces).
    Tests verify that CATEs are finite and on the probability scale.
    """

    @pytest.mark.statistical
    def test_conversion_cates_finite(
        self, heavy_tail_conversion_fit: tuple
    ) -> None:
        """CATEs from extract_binary_cates are all finite."""
        idata, _ = heavy_tail_conversion_fit
        cates = extract_binary_cates(idata)
        assert np.all(np.isfinite(cates)), (
            f"Non-finite CATEs found: {np.sum(~np.isfinite(cates))} out of {len(cates)}"
        )

    @pytest.mark.statistical
    def test_conversion_cates_probability_scale(
        self, heavy_tail_conversion_fit: tuple
    ) -> None:
        """All conversion CATEs lie in the open interval (-1, 1)."""
        idata, _ = heavy_tail_conversion_fit
        cates = extract_binary_cates(idata)
        assert np.all(cates > -1.0), (
            f"Some CATEs <= -1: min={cates.min():.4f}"
        )
        assert np.all(cates < 1.0), (
            f"Some CATEs >= 1: max={cates.max():.4f}"
        )


# ---------------------------------------------------------------------------
# Task 8.2: Severity BCF on hurdle scenario
# ---------------------------------------------------------------------------


class TestHeavyTailSeverityBCF:
    """Continuous BCF on log-revenue from converters in heavy_tail scenario.

    True severity CATE on log scale = log(55/50) ≈ 0.095 for all converters.
    Tests verify that CATEs are finite and exponentiable without overflow.
    """

    @pytest.mark.statistical
    def test_severity_cates_finite(
        self, heavy_tail_severity_fit: tuple
    ) -> None:
        """CATEs from extract_continuous_cates are all finite."""
        idata, _n, _mask = heavy_tail_severity_fit
        cates = extract_continuous_cates(idata)
        assert np.all(np.isfinite(cates)), (
            f"Non-finite severity CATEs found: {np.sum(~np.isfinite(cates))} "
            f"out of {len(cates)}"
        )

    @pytest.mark.statistical
    def test_severity_cates_exponentiable(
        self, heavy_tail_severity_fit: tuple
    ) -> None:
        """np.exp(cates) produces all finite values — no overflow on revenue scale."""
        idata, _n, _mask = heavy_tail_severity_fit
        cates = extract_continuous_cates(idata)
        exp_cates = np.exp(cates)
        assert np.all(np.isfinite(exp_cates)), (
            f"Overflow when exponentiating severity CATEs: "
            f"{np.sum(~np.isfinite(exp_cates))} non-finite out of {len(exp_cates)}. "
            f"CATE range: [{cates.min():.4f}, {cates.max():.4f}]"
        )


# ---------------------------------------------------------------------------
# Task 8.3 / 9.1 / 9.2: RPV composition via fit_hurdle_bcf
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def heavy_tail_hurdle() -> HurdleDecomposition:
    """Fit hurdle BCF on constant revenue_per_visitor scenario using the public API.

    Calls fit_hurdle_bcf directly — tests the public API end-to-end without
    duplicating the intermediate fits from heavy_tail_bundle fixtures.
    """
    config, _meta = TEMPLATES["constant"](metric_id="revenue_per_visitor", effect_scale=1.0, n_visitors=2000, seed=42)
    bundle = generate_v2_core(config)
    return fit_hurdle_bcf(bundle.observed, ["x1", "x2"], _RECOVERY_SAMPLING)


def _compute_true_rpv_cates_in_observed_order(
    config: V2GeneratorConfig,
    observed: ObservedExperimentData,
) -> np.ndarray:
    """Compute truth RPV CATEs aligned with observed visitor concatenation order.

    RPV CATE per visitor = p1 * m1 - p0 * m0.
    For heavy_tail_scenario: p0=0.30, p1=0.35, m0=50, m1=55 for all visitors.
    So truth RPV CATE = 0.35 * 55 - 0.30 * 50 = 4.25 for all visitors.
    """
    all_visitors = pd.concat(
        [v.visitors for v in observed.variants], ignore_index=True
    )
    features_df = all_visitors[["x1", "x2"]]
    p0 = config.metric_mode.p0_surface.fn(features_df)
    p1 = config.metric_mode.p1_surface.fn(features_df)
    m0 = config.metric_mode.m0_surface.fn(features_df)
    m1 = config.metric_mode.m1_surface.fn(features_df)
    return (p1 * m1 - p0 * m0).astype(float)


class TestRPVComposition:
    """RPV CATE composition tests via fit_hurdle_bcf.

    Verifies that conversion and severity BCF posteriors compose correctly
    into per-visitor RPV CATEs that recover the heavy_tail generator truth.

    Truth: RPV CATE = p1*m1 - p0*m0 = 0.35*55 - 0.30*50 = 4.25 for all
    visitors (constant surfaces).
    """

    @pytest.mark.statistical
    def test_rpv_cates_finite(self, heavy_tail_hurdle: HurdleDecomposition) -> None:
        """All composed RPV CATEs are finite."""
        assert np.all(np.isfinite(heavy_tail_hurdle.rpv_cates)), (
            f"Non-finite RPV CATEs: "
            f"{np.sum(~np.isfinite(heavy_tail_hurdle.rpv_cates))} out of "
            f"{len(heavy_tail_hurdle.rpv_cates)}"
        )

    @pytest.mark.statistical
    def test_rpv_cates_aligned(self, heavy_tail_hurdle: HurdleDecomposition) -> None:
        """RPV CATE array length matches total visitor count."""
        config, _meta = TEMPLATES["constant"](metric_id="revenue_per_visitor", effect_scale=1.0, n_visitors=2000, seed=42)
        bundle = generate_v2_core(config)
        n_total = sum(v.n_visitors for v in bundle.observed.variants)
        assert heavy_tail_hurdle.rpv_cates.shape == (n_total,), (
            f"RPV CATE shape {heavy_tail_hurdle.rpv_cates.shape} != ({n_total},)"
        )

    @pytest.mark.statistical
    @pytest.mark.xfail(
        reason="S4 finding: severity_sigma=2.0 produces heavy-tailed revenue, "
        "leaving too few effective observations for per-visitor RPV recovery "
        "within BUSINESS tolerance at n=2000.",
        strict=False,
    )
    def test_rpv_rmse_within_business(
        self, heavy_tail_hurdle: HurdleDecomposition
    ) -> None:
        """RMSE of composed RPV CATEs vs generator truth is less than BUSINESS (0.2).

        Truth RPV CATE = 0.35*55 - 0.30*50 = 4.25 for all visitors.
        BUSINESS=0.2 is an absolute tolerance on values around 4.25.

        Expected to fail with severity_sigma=2.0 — the lognormal amplification
        factor exp(sigma^2/2) ~ 7.4 makes per-visitor recovery infeasible.
        """
        config, _meta = TEMPLATES["constant"](metric_id="revenue_per_visitor", effect_scale=1.0, n_visitors=2000, seed=42)
        bundle = generate_v2_core(config)
        truth = _compute_true_rpv_cates_in_observed_order(config, bundle.observed)
        rmse = float(np.sqrt(np.mean((heavy_tail_hurdle.rpv_cates - truth) ** 2)))
        assert rmse < BUSINESS, (
            f"RPV CATE RMSE {rmse:.4f} exceeds BUSINESS={BUSINESS}. "
            f"Truth mean: {truth.mean():.4f}. "
            f"Estimated RPV CATE range: [{heavy_tail_hurdle.rpv_cates.min():.4f}, "
            f"{heavy_tail_hurdle.rpv_cates.max():.4f}]"
        )

    @pytest.mark.statistical
    def test_decomposition_additivity(
        self, heavy_tail_hurdle: HurdleDecomposition
    ) -> None:
        """Per-sample RPV composition identity holds within TIGHT.

        Recomputes RPV CATEs from stored posteriors at converter positions
        and verifies the result matches rpv_cates[mask].  This checks that
        fit_hurdle_bcf correctly assembled rpv_cates from the posterior
        samples of the two sub-models.

        Identity: rpv_cate[i] = mean_s[ p1(s,i)*sev1(s,i) - p0(s,i)*sev0(s,i) ]
        where p = expit(mu_conv + tau_conv*Z), sev = exp(mu_sev + sigma^2/2).
        """
        result = heavy_tail_hurdle
        mask = result.converter_mask

        # Conversion BCF posteriors (all visitors)
        mu_conv = result.conversion_idata.posterior["mu"].values
        tau_conv = result.conversion_idata.posterior["tau"].values

        # Severity BCF posteriors (converters only)
        mu_sev = result.severity_idata.posterior["mu"].values
        tau_sev = result.severity_idata.posterior["tau"].values
        sigma_sev = result.severity_idata.posterior["sigma"].values[:, :, np.newaxis]

        # Per-sample conversion probabilities at converter positions
        p0_conv = _expit(mu_conv[:, :, mask])
        p1_conv = _expit(mu_conv[:, :, mask] + tau_conv[:, :, mask])

        # Per-sample expected severity on revenue scale (lognormal identity)
        sev0 = np.exp(mu_sev + 0.5 * sigma_sev**2)
        sev1 = np.exp(mu_sev + tau_sev + 0.5 * sigma_sev**2)

        # Recompute RPV CATEs at converter positions from posteriors
        rpv_recomputed = (p1_conv * sev1 - p0_conv * sev0).mean(axis=(0, 1))

        np.testing.assert_allclose(
            result.rpv_cates[mask], rpv_recomputed, atol=TIGHT,
            err_msg="RPV composition identity violated at converter positions",
        )


# ---------------------------------------------------------------------------
# Tasks 10.1 / 11.1: Credible interval coverage tests
# ---------------------------------------------------------------------------


class TestCICalibration:
    """90% credible interval coverage tests across binary BCF scenarios.

    Uses existing module-scoped recovery fixtures (reversal_recovery,
    sparse_benefit_recovery, nonlinear_recovery) — no additional MCMC fits.
    The 90% CI must cover the true CATE for >= 80% of visitors per scenario.
    """

    @pytest.mark.statistical
    @pytest.mark.xfail(
        reason=(
            "S5 finding: PGBART chains at draws=1000, tune=500 produce ESS < 100 "
            "for many per-visitor tau parameters (high autocorrelation at n=2000). "
            "Quantile estimates from correlated samples underestimate the true "
            "posterior spread, yielding CIs that are too narrow. Observed coverage "
            "~77-79% vs the 80% threshold. Fix: increase draws (e.g. draws=3000) "
            "or use thinning to improve effective samples for tail quantile estimation."
        ),
        strict=False,
    )
    def test_ci_coverage_reversal(self, reversal_recovery: RecoveryFixture) -> None:
        """90% CI covers true CATE for >= 80% of visitors on reversal scenario."""
        lower, upper = extract_cate_ci(reversal_recovery.idata, level=0.90)
        covered = (lower <= reversal_recovery.true_cates) & (reversal_recovery.true_cates <= upper)
        coverage = float(covered.mean())
        assert coverage >= 0.80, (
            f"Coverage {coverage:.2%} < 80% on reversal scenario. "
            f"Lower range: [{lower.min():.4f}, {lower.max():.4f}], "
            f"Upper range: [{upper.min():.4f}, {upper.max():.4f}]"
        )

    @pytest.mark.statistical
    def test_ci_coverage_sparse_benefit(
        self, sparse_benefit_recovery: RecoveryFixture
    ) -> None:
        """90% CI covers true CATE for >= 80% of visitors on sparse_benefit scenario."""
        lower, upper = extract_cate_ci(sparse_benefit_recovery.idata, level=0.90)
        covered = (lower <= sparse_benefit_recovery.true_cates) & (sparse_benefit_recovery.true_cates <= upper)
        coverage = float(covered.mean())
        assert coverage >= 0.80, (
            f"Coverage {coverage:.2%} < 80% on sparse_benefit scenario. "
            f"Lower range: [{lower.min():.4f}, {lower.max():.4f}], "
            f"Upper range: [{upper.min():.4f}, {upper.max():.4f}]"
        )

    @pytest.mark.statistical
    @pytest.mark.xfail(
        reason=(
            "S5 finding: PGBART chains at draws=1000, tune=500 produce ESS < 100 "
            "for many per-visitor tau parameters (high autocorrelation at n=2000). "
            "Quantile estimates from correlated samples underestimate the true "
            "posterior spread, yielding CIs that are too narrow. Observed coverage "
            "~79-80% vs the 80% threshold. Fix: increase draws (e.g. draws=3000) "
            "or use thinning to improve effective samples for tail quantile estimation."
        ),
        strict=False,
    )
    def test_ci_coverage_nonlinear(
        self, nonlinear_recovery: RecoveryFixture
    ) -> None:
        """90% CI covers true CATE for >= 80% of visitors on nonlinear scenario."""
        lower, upper = extract_cate_ci(nonlinear_recovery.idata, level=0.90)
        covered = (lower <= nonlinear_recovery.true_cates) & (nonlinear_recovery.true_cates <= upper)
        coverage = float(covered.mean())
        assert coverage >= 0.80, (
            f"Coverage {coverage:.2%} < 80% on nonlinear scenario. "
            f"Lower range: [{lower.min():.4f}, {lower.max():.4f}], "
            f"Upper range: [{upper.min():.4f}, {upper.max():.4f}]"
        )


# ---------------------------------------------------------------------------
# Task 12.1: Wall-clock benchmark — excluded from standard runs
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
@pytest.mark.statistical
class TestBenchmark:
    """S6: Wall-clock feasibility of binary BCF at production-scale n.

    Excluded from standard test runs by default (``addopts`` in pyproject.toml).
    Run explicitly with: ``pytest -m benchmark tests/test_v2/test_bcf.py``

    This test is self-contained — it generates its own data at n=10,000 and
    fits from scratch. It does NOT reuse the module-scoped n=2,000 fixtures.
    """

    def test_binary_bcf_wall_clock_n10k(self) -> None:
        """S6: Binary BCF at n=10,000 completes within 600s wall-clock budget.

        Parameters mirror the spec requirement (draws=500, chains=2) with
        n upgraded to 10,000 — a more realistic e-commerce baseline than
        the spec's n=2,000 floor. Also reports CATE RMSE at n=10k as a
        scaling data point for the findings document.
        """
        # --- Generate reversal scenario at n=10,000 ---
        config, _meta = TEMPLATES["reversal"](metric_id="conversion_rate", effect_scale=1.0, n_visitors=10_000, seed=42)
        bundle = generate_v2_core(config)
        observed = bundle.observed

        # --- Benchmark sampling config ---
        # tune=200 keeps the warm-up phase lean; draws=500 per spec.
        sampling_config = SamplingConfig(
            draws=500, tune=200, chains=2, cores=2, random_seed=42
        )

        # --- Timed fit ---
        start = time.time()
        idata = fit_binary_bcf(observed, ["x1", "x2"], sampling_config)
        elapsed = time.time() - start

        # --- Wall-clock assertion ---
        assert elapsed < 600, (
            f"BCF took {elapsed:.1f}s, budget is 600s"
        )

        # --- Compute CATE RMSE at n=10k (scaling data point for findings doc) ---
        cates = extract_binary_cates(idata)
        all_visitors = pd.concat(
            [v.visitors for v in observed.variants], ignore_index=True
        )
        features_df = all_visitors[["x1", "x2"]]
        p0_true = config.metric_mode.p0_surface.fn(features_df)
        p1_true = config.metric_mode.p1_surface.fn(features_df)
        true_cates = (p1_true - p0_true).astype(float)
        rmse = float(np.sqrt(np.mean((cates - true_cates) ** 2)))

        print(f"\n=== BENCHMARK RESULTS ===")
        print(f"n_visitors: 10,000")
        print(f"draws: 500, tune: 200, chains: 2, cores: 2")
        print(f"wall_clock: {elapsed:.1f}s")
        print(f"cate_rmse_n10k: {rmse:.4f}")
        print(f"========================\n")
