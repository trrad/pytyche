"""Contract tests for the public ``fit_binary_bcf`` and ``fit_continuous_bcf`` wrappers.

Pins the interface defined in:
  - pytyche.bcf.binary.fit_binary_bcf      (observed-based wrapper; does not exist yet)
  - pytyche.bcf.binary._fit_binary_bcf     (renamed private raw-array helper; does not exist yet)
  - pytyche.bcf.continuous.fit_continuous_bcf  (observed-based wrapper; does not exist yet)
  - pytyche.bcf.continuous._fit_continuous_bcf (renamed private raw-array helper; does not exist yet)

Spec: openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
Relevant requirements:
  - "Fit entry points accept observed_copy parameter"
  - "BCF public symbols are reachable at canonical paths"
  - "Multi-arm treatment encodings are validated at the fit entry points"
    (fit_binary/fit_continuous K>=3 rejection bullet)

These tests define "done" for the implementer.  The private helpers do NOT
exist yet — collection-time ImportError is the correct initial red state.

Standard tier only (no @pytest.mark.gpu).  All MCMC runs use the tiny budget
from _record_baselines._SMALL_FIT_KWARGS (num_burnin=10, num_mcmc=10,
num_trees_mu=8, num_trees_tau=4, num_chains=1) so each module-scoped fixture
pays the JIT compile cost once and all tests share it.
"""

from __future__ import annotations

import inspect
import time

import numpy as np
import pandas as pd
import pytest

from pytyche._internal.extraction import extract_fit_arrays

# ----------------------------------------------------------------------------
# Imports under test — collection will raise ImportError until the implementer
# provides these names.  That is the expected RED state.
# ----------------------------------------------------------------------------
from pytyche.bcf.binary import (
    _fit_binary_bcf,  # noqa: F401  — not yet importable
    fit_binary_bcf,  # noqa: F401  — not yet importable (observed-based)
)
from pytyche.bcf.config import BinaryBCFResult, ContinuousBCFResult, GPUBCFConfig
from pytyche.bcf.continuous import (
    _fit_continuous_bcf,  # noqa: F401  — not yet importable
    fit_continuous_bcf,  # noqa: F401  — not yet importable (observed-based)
)
from pytyche.contracts import ObservedExperimentData, VariantData

# Every test in this module runs real (small-budget) MCMC fits — statistical
# tier by definition; keeps the fast tier MCMC-free.
pytestmark = pytest.mark.statistical

# ----------------------------------------------------------------------------
# Small-budget configuration (mirrors _record_baselines._SMALL_FIT_KWARGS)
# ----------------------------------------------------------------------------

_SMALL_FIT_KWARGS: dict = {
    "num_burnin": 10,
    "num_mcmc": 10,
    "num_trees_mu": 8,
    "num_trees_tau": 4,
    "num_chains": 1,
}

# ----------------------------------------------------------------------------
# Fixture builders (mirrored from tests/test_bcf/test_public_fit_hurdle.py)
# ----------------------------------------------------------------------------


def _make_visitor_df(
    variant_name: str,
    n: int,
    revenue_values: list[float] | None = None,
    converted_values: list[bool] | None = None,
    extra_cols: dict | None = None,
    experiment_id: str = "exp-pub-binary-cont",
) -> pd.DataFrame:
    """Build a minimal VISITOR_SCHEMA-conforming DataFrame.

    Args:
        variant_name: String for the 'variant' column.
        n: Number of rows.
        revenue_values: If given, used as the revenue column; else 0.0.
        converted_values: If given, used as the converted column; else False.
        extra_cols: Additional feature columns to include (name -> list/array).
        experiment_id: Experiment identifier string.
    """
    revenue = revenue_values if revenue_values is not None else [0.0] * n
    converted = converted_values if converted_values is not None else [False] * n
    base = {
        "visitor_id": [f"{variant_name}_v{i}" for i in range(n)],
        "experiment_id": experiment_id,
        "variant": variant_name,
        "converted": np.array(converted, dtype=bool),
        "revenue": np.array(revenue, dtype=np.float64),
        "orders_count": np.zeros(n, dtype=np.int64),
        "sessions_count": np.ones(n, dtype=np.int64),
    }
    df = pd.DataFrame(base)
    if extra_cols:
        for col, values in extra_cols.items():
            df[col] = values
    return df


def _make_variant_from_df(name: str, df: pd.DataFrame) -> VariantData:
    """Wrap a DataFrame in a VariantData, computing the summary stats."""
    return VariantData(
        name=name,
        visitors=df,
        n_visitors=len(df),
        n_conversions=int(np.count_nonzero(df["converted"].to_numpy())),
        total_revenue=float(df["revenue"].to_numpy().sum()),
    )


def _make_observed(
    variant_specs: list[tuple[str, int, dict | None]],
    metric: str = "conversion_rate",
    experiment_id: str = "exp-pub-binary-cont",
    revenue_per_variant: list[list[float]] | None = None,
    converted_per_variant: list[list[bool]] | None = None,
) -> ObservedExperimentData:
    """Construct an ObservedExperimentData from a list of (name, n, extra_cols) specs."""
    variants = []
    for i, (name, n, extra_cols) in enumerate(variant_specs):
        rev = revenue_per_variant[i] if revenue_per_variant is not None else None
        conv = converted_per_variant[i] if converted_per_variant is not None else None
        df = _make_visitor_df(
            name, n,
            revenue_values=rev,
            converted_values=conv,
            extra_cols=extra_cols,
            experiment_id=experiment_id,
        )
        variants.append(_make_variant_from_df(name, df))
    return ObservedExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=variants,
    )


def _make_binary_k2_observed(seed: int = 5) -> ObservedExperimentData:
    """Build a deterministic K=2 conversion_rate ObservedExperimentData.

    n=90 visitors (45 control + 45 treatment), 2 numeric feature columns.
    Conversion probability correlates with feature_a, creating genuine
    heterogeneity in the treatment-effect forest.
    """
    rng = np.random.default_rng(seed)
    n_per_arm = 45

    def _arm_data(arm_z: int, n: int) -> tuple[list[bool], dict]:
        feature_a = rng.standard_normal(n).tolist()
        feature_b = rng.uniform(0.0, 1.0, n).tolist()
        p_convert = 1.0 / (1.0 + np.exp(-np.array(feature_a) - 0.4 * arm_z))
        converted = (rng.random(n) < p_convert).tolist()
        extra = {"feature_a": feature_a, "feature_b": feature_b}
        return converted, extra

    ctrl_conv, ctrl_extra = _arm_data(0, n_per_arm)
    treat_conv, treat_extra = _arm_data(1, n_per_arm)

    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, ctrl_extra),
            ("treatment", n_per_arm, treat_extra),
        ],
        metric="conversion_rate",
        converted_per_variant=[ctrl_conv, treat_conv],
    )


def _make_continuous_k2_observed(seed: int = 11) -> ObservedExperimentData:
    """Build a deterministic K=2 revenue_per_visitor ObservedExperimentData.

    n=90 visitors, ALL-POSITIVE revenue (no zeros — genuinely continuous).
    Feature-correlated revenue ensures heterogeneity for tau.
    """
    rng = np.random.default_rng(seed)
    n_per_arm = 45

    def _arm_data(arm_z: int, n: int) -> tuple[list[float], dict]:
        feature_a = rng.standard_normal(n).tolist()
        feature_b = rng.uniform(0.0, 1.0, n).tolist()
        # All-positive revenue: lognormal, shifted by feature_a
        mu_log = 3.0 + 0.3 * np.array(feature_a) + 0.2 * arm_z
        revenue = np.exp(rng.normal(mu_log, 0.2)).tolist()
        extra = {"feature_a": feature_a, "feature_b": feature_b}
        return revenue, extra

    ctrl_rev, ctrl_extra = _arm_data(0, n_per_arm)
    treat_rev, treat_extra = _arm_data(1, n_per_arm)

    # All rows converted=True because revenue is always positive (no zeros).
    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, ctrl_extra),
            ("treatment", n_per_arm, treat_extra),
        ],
        metric="revenue_per_visitor",
        revenue_per_variant=[ctrl_rev, treat_rev],
        converted_per_variant=[[True] * n_per_arm, [True] * n_per_arm],
    )


def _make_k3_observed_full(
    metric: str = "conversion_rate", seed: int = 19,
) -> ObservedExperimentData:
    """K=3 observed with all variants fully populated."""
    rng = np.random.default_rng(seed)
    n_per_arm = 30

    def _arm_data(arm_z: int, n: int) -> tuple[list[bool], list[float], dict]:
        feature_a = rng.standard_normal(n).tolist()
        p_convert = 1.0 / (1.0 + np.exp(-np.array(feature_a) - 0.2 * arm_z))
        converted = (rng.random(n) < p_convert).tolist()
        revenue = [
            float(np.exp(rng.normal(3.0, 0.3))) if c else 0.0
            for c in converted
        ]
        return converted, revenue, {"feature_a": feature_a}

    variants_data = [_arm_data(k, n_per_arm) for k in range(3)]
    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, variants_data[0][2]),
            ("treatment_a", n_per_arm, variants_data[1][2]),
            ("treatment_b", n_per_arm, variants_data[2][2]),
        ],
        metric=metric,
        converted_per_variant=[d[0] for d in variants_data],
        revenue_per_variant=[d[1] for d in variants_data],
    )


def _make_k3_missing_level(
    metric: str = "conversion_rate", seed: int = 23,
) -> ObservedExperimentData:
    """K=3 ObservedExperimentData where the third variant has ZERO rows."""
    rng = np.random.default_rng(seed)
    n_per_arm = 30

    def _arm_data(arm_z: int, n: int) -> tuple[list[bool], dict]:
        feature_a = rng.standard_normal(n).tolist()
        p_convert = 1.0 / (1.0 + np.exp(-np.array(feature_a)))
        converted = (rng.random(n) < p_convert).tolist()
        return converted, {"feature_a": feature_a}

    ctrl_conv, ctrl_extra = _arm_data(0, n_per_arm)
    treat_conv, treat_extra = _arm_data(1, n_per_arm)

    empty_df = _make_visitor_df(
        "treatment_b", 0,
        extra_cols={"feature_a": []},
    )

    return ObservedExperimentData(
        experiment_id="exp-pub-binary-cont",
        metric=metric,
        variants=[
            _make_variant_from_df("control", _make_visitor_df(
                "control", n_per_arm,
                converted_values=ctrl_conv,
                extra_cols=ctrl_extra,
            )),
            _make_variant_from_df("treatment_a", _make_visitor_df(
                "treatment_a", n_per_arm,
                converted_values=treat_conv,
                extra_cols=treat_extra,
            )),
            _make_variant_from_df("treatment_b", empty_df),
        ],
    )


# ----------------------------------------------------------------------------
# Module-scoped fixtures — each expensive fit happens ONCE
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def binary_observed() -> ObservedExperimentData:
    """Deterministic K=2 conversion_rate ObservedExperimentData (90 visitors)."""
    return _make_binary_k2_observed(seed=5)


@pytest.fixture(scope="module")
def continuous_observed() -> ObservedExperimentData:
    """Deterministic K=2 revenue_per_visitor ObservedExperimentData, all-positive revenue."""
    return _make_continuous_k2_observed(seed=11)


@pytest.fixture(scope="module")
def binary_public(binary_observed: ObservedExperimentData) -> BinaryBCFResult:
    """Public fit_binary_bcf called on the binary observed, seed=42."""
    return fit_binary_bcf(
        binary_observed,
        seed=42,
        **_SMALL_FIT_KWARGS,
    )


@pytest.fixture(scope="module")
def binary_private(binary_observed: ObservedExperimentData) -> BinaryBCFResult:
    """Private _fit_binary_bcf invoked on extract_fit_arrays outputs with same budget.

    Bridge fixture: raw private helper invoked directly so the bridge test can
    assert bit-for-bit equality with the public wrapper.
    """
    arrays = extract_fit_arrays(binary_observed)
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS, random_seed=42)
    return _fit_binary_bcf(
        arrays.X, arrays.Z, arrays.Y, arrays.propensity, config,
    )


@pytest.fixture(scope="module")
def continuous_public(continuous_observed: ObservedExperimentData) -> ContinuousBCFResult:
    """Public fit_continuous_bcf called on the continuous observed, seed=42."""
    return fit_continuous_bcf(
        continuous_observed,
        seed=42,
        **_SMALL_FIT_KWARGS,
    )


@pytest.fixture(scope="module")
def continuous_private(continuous_observed: ObservedExperimentData) -> ContinuousBCFResult:
    """Private _fit_continuous_bcf invoked on extract_fit_arrays outputs with same budget.

    Bridge fixture: raw private helper invoked directly so the bridge test can
    assert bit-for-bit equality with the public wrapper.
    """
    arrays = extract_fit_arrays(continuous_observed)
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS, random_seed=42)
    return _fit_continuous_bcf(
        arrays.X, arrays.Z, arrays.Y, arrays.propensity, config,
    )


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------


def test_binary_wrapper_bit_identical_to_private(
    binary_public: BinaryBCFResult,
    binary_private: BinaryBCFResult,
) -> None:
    """Pins spec scenario 'Public wrapper is numerically identical to the private helper'.

    The public fit_binary_bcf wrapper adds extraction, stashing, and provenance
    plumbing but MUST NOT alter the MCMC numerics.  Same seed, same config, same
    arrays → identical PRNG path → identical draws.  Checked bit-for-bit with
    np.array_equal (not allclose).
    """
    assert np.array_equal(
        binary_public.tau_samples,
        binary_private.tau_samples,
    ), "tau_samples differ between public wrapper and private _fit_binary_bcf"
    assert np.array_equal(
        binary_public.mu_samples,
        binary_private.mu_samples,
    ), "mu_samples differ between public wrapper and private _fit_binary_bcf"


def test_continuous_wrapper_bit_identical_to_private(
    continuous_public: ContinuousBCFResult,
    continuous_private: ContinuousBCFResult,
) -> None:
    """Pins spec scenario 'Public wrapper is numerically identical to the private helper'.

    The public fit_continuous_bcf wrapper adds extraction, stashing, and
    provenance plumbing but MUST NOT alter the MCMC numerics.  Same seed, same
    config, same arrays → identical PRNG path → identical draws.  Checked
    bit-for-bit with np.array_equal (not allclose).
    """
    assert np.array_equal(
        continuous_public.tau_samples,
        continuous_private.tau_samples,
    ), "tau_samples differ between public wrapper and private _fit_continuous_bcf"
    assert np.array_equal(
        continuous_public.mu_samples,
        continuous_private.mu_samples,
    ), "mu_samples differ between public wrapper and private _fit_continuous_bcf"
    assert np.array_equal(
        continuous_public.sigma2_samples,
        continuous_private.sigma2_samples,
    ), "sigma2_samples differ between public wrapper and private _fit_continuous_bcf"


def test_binary_wrapper_returns_binary_result_with_stash(
    binary_public: BinaryBCFResult,
    binary_observed: ObservedExperimentData,
) -> None:
    """Pins spec scenario 'observed_copy=view (default): shallow clone with read-only buffers'.

    The public wrapper must return a BinaryBCFResult; observed must be stashed
    (distinct object from input, not None); numeric columns must be read-only and
    share memory with the originals; is_calibrated must be False.
    """
    assert isinstance(binary_public, BinaryBCFResult)
    assert binary_public.is_calibrated is False

    stashed = binary_public.observed
    assert stashed is not None, "BinaryBCFResult.observed must be populated by the public wrapper"
    assert stashed is not binary_observed, (
        "observed_copy='view' must return a clone, not the original object"
    )

    for orig_variant, stashed_variant in zip(
        binary_observed.variants, stashed.variants, strict=True,
    ):
        for col in orig_variant.visitors.columns:
            orig_arr = orig_variant.visitors[col].to_numpy(copy=False)
            stashed_arr = stashed_variant.visitors[col].to_numpy(copy=False)
            if np.issubdtype(orig_arr.dtype, np.number) or orig_arr.dtype == bool:
                assert np.shares_memory(orig_arr, stashed_arr), (
                    f"column {col!r}: view must share memory with original"
                )
                assert not stashed_arr.flags.writeable, (
                    f"column {col!r}: stashed view must be read-only"
                )


def test_continuous_wrapper_returns_continuous_result_with_stash(
    continuous_public: ContinuousBCFResult,
    continuous_observed: ObservedExperimentData,
) -> None:
    """Pins spec scenario 'observed_copy=view (default): shallow clone with read-only buffers'.

    The public wrapper must return a ContinuousBCFResult; observed must be
    stashed (distinct object from input, not None); numeric columns must be
    read-only and share memory with the originals; is_calibrated must be False.
    """
    assert isinstance(continuous_public, ContinuousBCFResult)
    assert continuous_public.is_calibrated is False

    stashed = continuous_public.observed
    assert stashed is not None, "ContinuousBCFResult.observed must be populated by the public wrapper"
    assert stashed is not continuous_observed, (
        "observed_copy='view' must return a clone, not the original object"
    )

    for orig_variant, stashed_variant in zip(
        continuous_observed.variants, stashed.variants, strict=True,
    ):
        for col in orig_variant.visitors.columns:
            orig_arr = orig_variant.visitors[col].to_numpy(copy=False)
            stashed_arr = stashed_variant.visitors[col].to_numpy(copy=False)
            if np.issubdtype(orig_arr.dtype, np.number) or orig_arr.dtype == bool:
                assert np.shares_memory(orig_arr, stashed_arr), (
                    f"column {col!r}: view must share memory with original"
                )
                assert not stashed_arr.flags.writeable, (
                    f"column {col!r}: stashed view must be read-only"
                )


def test_binary_rejects_continuous_outcome() -> None:
    """Pins spec requirement: fit_binary_bcf rejects a non-binary outcome with ValueError.

    A revenue_per_visitor observed (continuous revenue) passed to fit_binary_bcf
    must raise ValueError naming the {0, 1} constraint.  The guard must fire
    BEFORE any MCMC work — wall-clock assertion that it raised in <5s.
    """
    # Use the continuous_observed data (all-positive revenue — clearly non-binary).
    continuous_obs = _make_continuous_k2_observed(seed=11)

    t0 = time.monotonic()
    with pytest.raises(ValueError) as exc_info:
        fit_binary_bcf(continuous_obs, seed=0, **_SMALL_FIT_KWARGS)
    elapsed = time.monotonic() - t0

    msg = str(exc_info.value)
    assert "0" in msg and "1" in msg, (
        f"ValueError must name the {{0, 1}} constraint, got: {msg!r}"
    )
    assert elapsed < 5.0, (
        f"Binary outcome guard took {elapsed:.2f}s — must fire before any sampling"
    )


def test_zero_row_variant_raises() -> None:
    """Pins spec requirement: K=3 observed with empty third variant raises ValueError.

    Both fit_binary_bcf and fit_continuous_bcf must raise ValueError when a
    variant contributes zero rows (missing treatment level guard).
    """
    missing_binary = _make_k3_missing_level(metric="conversion_rate", seed=23)
    missing_continuous = _make_k3_missing_level(metric="revenue_per_visitor", seed=23)

    with pytest.raises(ValueError, match=r"0\.\."):
        fit_binary_bcf(missing_binary, seed=0, **_SMALL_FIT_KWARGS)

    with pytest.raises(ValueError, match=r"0\.\."):
        fit_continuous_bcf(missing_continuous, seed=0, **_SMALL_FIT_KWARGS)


def test_multiarm_rejected() -> None:
    """Pins spec scenario 'Binary and continuous fits reject multi-arm Z'.

    K=3 fully-populated observed must raise NotImplementedError on both
    fit_binary_bcf and fit_continuous_bcf.  The error message must reference
    the hurdle estimator as the only multi-arm surface.
    """
    k3_binary = _make_k3_observed_full(metric="conversion_rate", seed=19)
    k3_continuous = _make_k3_observed_full(metric="revenue_per_visitor", seed=19)

    with pytest.raises(NotImplementedError) as exc_info_bin:
        fit_binary_bcf(k3_binary, seed=0, **_SMALL_FIT_KWARGS)
    assert "hurdle" in str(exc_info_bin.value).lower() or "joint" in str(exc_info_bin.value).lower(), (
        f"NotImplementedError must reference the hurdle estimator, got: {exc_info_bin.value!r}"
    )

    with pytest.raises(NotImplementedError) as exc_info_cont:
        fit_continuous_bcf(k3_continuous, seed=0, **_SMALL_FIT_KWARGS)
    assert "hurdle" in str(exc_info_cont.value).lower() or "joint" in str(exc_info_cont.value).lower(), (
        f"NotImplementedError must reference the hurdle estimator, got: {exc_info_cont.value!r}"
    )


def test_signature_contract_both() -> None:
    """Pins spec requirement 'observed_copy/calibration/seed are KEYWORD_ONLY with correct defaults'.

    observed_copy, calibration, seed must all be KEYWORD_ONLY on BOTH wrappers.
    Defaults: observed_copy='view', calibration=None, seed=0.
    VAR_KEYWORD (**kwargs) must be present on both for GPUBCFConfig field forwarding.
    """
    kw_only = inspect.Parameter.KEYWORD_ONLY
    var_kw = inspect.Parameter.VAR_KEYWORD

    for fn, name in [(fit_binary_bcf, "fit_binary_bcf"), (fit_continuous_bcf, "fit_continuous_bcf")]:
        sig = inspect.signature(fn)
        params = sig.parameters

        assert "observed_copy" in params, f"observed_copy parameter missing from {name}"
        assert params["observed_copy"].kind == kw_only, f"observed_copy must be KEYWORD_ONLY on {name}"
        assert params["observed_copy"].default == "view", f"observed_copy default must be 'view' on {name}"

        assert "calibration" in params, f"calibration parameter missing from {name}"
        assert params["calibration"].kind == kw_only, f"calibration must be KEYWORD_ONLY on {name}"
        assert params["calibration"].default is None, f"calibration default must be None on {name}"

        assert "seed" in params, f"seed parameter missing from {name}"
        assert params["seed"].kind == kw_only, f"seed must be KEYWORD_ONLY on {name}"
        assert params["seed"].default == 0, f"seed default must be 0 on {name}"

        var_kw_params = [p for p in params.values() if p.kind == var_kw]
        assert var_kw_params, f"{name} must accept **kwargs for GPUBCFConfig field forwarding"


def test_calibration_kwarg_delegates_regime_guards_both() -> None:
    """Pins the bcf-public-api delta: the calibration kwarg on both wrappers
    delegates to apply_calibration, so its regime-mismatch ValueError
    propagates (naming the mismatched dimension) rather than the parameter
    being silently ignored.
    """
    from pytyche.calibrate import Calibration
    from pytyche.calibrate.layered import (
        CoverageCorrection,
        LayeredCalibrationCorrection,
    )

    mismatched = Calibration(
        correction=LayeredCalibrationCorrection(
            mode="r_of_p_only",
            coverage_correction=CoverageCorrection(
                x_thresholds=(0.5, 0.8, 0.95),
                y_values=(0.45, 0.7, 0.9),
            ),
            scale_family=None,
        ),
        metric="revenue_per_visitor",
        n_treatments=7,
        pooling="joint",
    )

    binary_obs = _make_binary_k2_observed(seed=5)
    with pytest.raises(ValueError) as exc_info_bin:
        fit_binary_bcf(
            binary_obs, calibration=mismatched, seed=0, **_SMALL_FIT_KWARGS
        )
    assert "n_treatments" in str(exc_info_bin.value), (
        f"regime-mismatch ValueError must name the dimension, got: "
        f"{exc_info_bin.value!r}"
    )

    continuous_obs = _make_continuous_k2_observed(seed=11)
    with pytest.raises(ValueError) as exc_info_cont:
        fit_continuous_bcf(
            continuous_obs, calibration=mismatched, seed=0, **_SMALL_FIT_KWARGS
        )
    assert "n_treatments" in str(exc_info_cont.value), (
        f"regime-mismatch ValueError must name the dimension, got: "
        f"{exc_info_cont.value!r}"
    )


def test_top_level_exports_are_the_wrappers() -> None:
    """Pins spec requirement 'BCF public symbols are reachable at canonical paths'.

    pytyche.fit_binary_bcf must be the same object (is-comparison) as
    pytyche.bcf.binary.fit_binary_bcf.  Same for fit_continuous_bcf.
    """
    import pytyche

    assert pytyche.fit_binary_bcf is fit_binary_bcf, (
        "pytyche.fit_binary_bcf must be the same object as pytyche.bcf.binary.fit_binary_bcf"
    )
    assert pytyche.fit_continuous_bcf is fit_continuous_bcf, (
        "pytyche.fit_continuous_bcf must be the same object as pytyche.bcf.continuous.fit_continuous_bcf"
    )


def test_observed_copy_ref_identity() -> None:
    """Pins spec scenario 'observed_copy=ref: posterior.observed IS the input'.

    For each wrapper, one additional tiny fit with observed_copy='ref' must
    stash the exact input object (identity, not a copy).

    NOTE: These two fits are additional small fits beyond the module fixtures.
    At the _SMALL_FIT_KWARGS budget each is fast but distinct from the shared
    fixtures — ref semantics are not shared with other tests.
    """
    binary_obs = _make_binary_k2_observed(seed=5)
    continuous_obs = _make_continuous_k2_observed(seed=11)

    result_bin = fit_binary_bcf(
        binary_obs,
        observed_copy="ref",
        seed=2,
        **_SMALL_FIT_KWARGS,
    )
    assert result_bin.observed is binary_obs, (
        "fit_binary_bcf observed_copy='ref' must stash the exact input object (identity)"
    )

    result_cont = fit_continuous_bcf(
        continuous_obs,
        observed_copy="ref",
        seed=2,
        **_SMALL_FIT_KWARGS,
    )
    assert result_cont.observed is continuous_obs, (
        "fit_continuous_bcf observed_copy='ref' must stash the exact input object (identity)"
    )
