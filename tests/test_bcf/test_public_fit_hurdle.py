"""Contract tests for the public ``fit_hurdle_bcf`` wrapper.

Pins the interface defined in:
  - pytyche.bcf.hurdle.fit_hurdle_bcf  (does not exist yet)
  - pytyche.bcf.hurdle.model._fit_joint_hurdle_bcf  (renamed private helper; does not exist yet)

Spec: openspec/changes/pytyche-l2-power-user-api/specs/bcf-public-api/spec.md
Relevant requirements:
  - "fit_hurdle_bcf accepts pooling kwarg with default 'joint'"
  - "Fit entry points accept observed_copy parameter"
  - "Multi-arm treatment encodings are validated at the fit entry points"
Relevant scenarios:
  - "Public wrapper is numerically identical to the private helper"
  - "observed_copy is forwarded through independent-pooling composition with single deep-copy"

These tests define "done" for the implementer.  The module under test does NOT
exist yet — collection-time ImportError is the correct initial red state.

Standard tier only (no @pytest.mark.gpu).  All MCMC runs use the tiny budget
from _record_baselines._SMALL_FIT_KWARGS (num_burnin=20, num_mcmc=30,
num_trees_mu=20, num_trees_tau=10, num_chains=1) so each module-scoped fixture
pays the JIT compile cost once and all tests share it.
"""

from __future__ import annotations

import inspect
import time

import numpy as np
import pandas as pd
import pytest

from pytyche._internal.extraction import extract_fit_arrays
from pytyche.bcf.config import GPUBCFConfig, HurdleBCFResult

# ----------------------------------------------------------------------------
# Imports under test — collection will raise ImportError until the implementer
# provides these names.  That is the expected RED state.
# ----------------------------------------------------------------------------
from pytyche.bcf.hurdle import fit_hurdle_bcf  # noqa: F401  — not yet importable
from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf  # noqa: F401  — not yet importable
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
# Fixture builders (copied from tests/test_bcf/test_extraction.py idiom)
# ----------------------------------------------------------------------------


def _make_visitor_df(
    variant_name: str,
    n: int,
    revenue_values: list[float] | None = None,
    converted_values: list[bool] | None = None,
    extra_cols: dict | None = None,
    experiment_id: str = "exp-pub-hurdle",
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
    metric: str = "revenue_per_visitor",
    experiment_id: str = "exp-pub-hurdle",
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


def _make_hurdle_k2_observed(seed: int = 7) -> ObservedExperimentData:
    """Build a deterministic K=2 hurdle-shaped ObservedExperimentData.

    n=90 visitors (45 control + 45 treatment), 2 numeric feature columns
    with real heterogeneity.  Revenue is lognormal for converters, zero
    for non-converters.  Conversion correlates with feature_a.
    """
    rng = np.random.default_rng(seed)
    n_per_arm = 45

    def _arm_data(arm_z: int, n: int) -> tuple[list[float], list[bool], dict]:
        feature_a = rng.standard_normal(n).tolist()
        feature_b = rng.uniform(0.0, 1.0, n).tolist()
        # Conversion probability correlates with feature_a
        p_convert = 1.0 / (1.0 + np.exp(-np.array(feature_a) - 0.3 * arm_z))
        converted = (rng.random(n) < p_convert).tolist()
        revenue = [
            float(np.exp(rng.normal(3.5, 0.3))) if c else 0.0
            for c in converted
        ]
        extra = {"feature_a": feature_a, "feature_b": feature_b}
        return revenue, converted, extra

    ctrl_rev, ctrl_conv, ctrl_extra = _arm_data(0, n_per_arm)
    treat_rev, treat_conv, treat_extra = _arm_data(1, n_per_arm)

    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, ctrl_extra),
            ("treatment", n_per_arm, treat_extra),
        ],
        revenue_per_variant=[ctrl_rev, treat_rev],
        converted_per_variant=[ctrl_conv, treat_conv],
    )


def _make_hurdle_k3_observed_full(seed: int = 13) -> ObservedExperimentData:
    """K=3 hurdle observed with all variants populated (for rejects-independent test)."""
    rng = np.random.default_rng(seed)
    n_per_arm = 30

    def _arm_data(arm_z: int, n: int) -> tuple[list[float], list[bool], dict]:
        feature_a = rng.standard_normal(n).tolist()
        p_convert = 1.0 / (1.0 + np.exp(-np.array(feature_a) - 0.2 * arm_z))
        converted = (rng.random(n) < p_convert).tolist()
        revenue = [
            float(np.exp(rng.normal(3.5, 0.3))) if c else 0.0
            for c in converted
        ]
        return revenue, converted, {"feature_a": feature_a}

    variants_data = [_arm_data(k, n_per_arm) for k in range(3)]
    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, variants_data[0][2]),
            ("treatment_a", n_per_arm, variants_data[1][2]),
            ("treatment_b", n_per_arm, variants_data[2][2]),
        ],
        revenue_per_variant=[d[0] for d in variants_data],
        converted_per_variant=[d[1] for d in variants_data],
    )


def _make_hurdle_k3_missing_level(seed: int = 17) -> ObservedExperimentData:
    """K=3 ObservedExperimentData where the third variant has ZERO rows.

    The first two variants have normal hurdle data; variant index 2 ('treatment_b')
    has zero rows — the missing-level guard at the fit entry point must fire.
    """
    rng = np.random.default_rng(seed)
    n_per_arm = 30

    def _arm_data(arm_z: int, n: int) -> tuple[list[float], list[bool], dict]:
        feature_a = rng.standard_normal(n).tolist()
        p_convert = 1.0 / (1.0 + np.exp(-np.array(feature_a)))
        converted = (rng.random(n) < p_convert).tolist()
        revenue = [
            float(np.exp(rng.normal(3.5, 0.3))) if c else 0.0
            for c in converted
        ]
        return revenue, converted, {"feature_a": feature_a}

    ctrl_rev, ctrl_conv, ctrl_extra = _arm_data(0, n_per_arm)
    treat_rev, treat_conv, treat_extra = _arm_data(1, n_per_arm)

    # Build the third variant with an empty DataFrame (zero rows).
    empty_df = _make_visitor_df(
        "treatment_b", 0,
        extra_cols={"feature_a": []},
    )

    return ObservedExperimentData(
        experiment_id="exp-pub-hurdle",
        metric="revenue_per_visitor",
        variants=[
            _make_variant_from_df("control", _make_visitor_df(
                "control", n_per_arm,
                revenue_values=ctrl_rev,
                converted_values=ctrl_conv,
                extra_cols=ctrl_extra,
            )),
            _make_variant_from_df("treatment_a", _make_visitor_df(
                "treatment_a", n_per_arm,
                revenue_values=treat_rev,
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
def small_hurdle_observed() -> ObservedExperimentData:
    """Deterministic K=2 hurdle-shaped ObservedExperimentData (90 visitors)."""
    return _make_hurdle_k2_observed(seed=7)


@pytest.fixture(scope="module")
def joint_public(small_hurdle_observed: ObservedExperimentData) -> HurdleBCFResult:
    """Public fit_hurdle_bcf at default pooling='joint', seed=42."""
    return fit_hurdle_bcf(
        small_hurdle_observed,
        seed=42,
        **_SMALL_FIT_KWARGS,
    )


@pytest.fixture(scope="module")
def joint_private(small_hurdle_observed: ObservedExperimentData) -> HurdleBCFResult:
    """Private _fit_joint_hurdle_bcf called on extract_fit_arrays outputs with same budget.

    This is the bridge fixture: it invokes the raw private helper directly with
    arrays extracted from the same observed data and the same seed/config, so
    the bridge test can assert bit-for-bit equality with the public wrapper.
    """
    arrays = extract_fit_arrays(small_hurdle_observed)
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS, random_seed=42)
    return _fit_joint_hurdle_bcf(
        arrays.X, arrays.Z, arrays.Y, arrays.propensity, config
    )


@pytest.fixture(scope="module")
def independent_public(small_hurdle_observed: ObservedExperimentData) -> HurdleBCFResult:
    """Public fit_hurdle_bcf with pooling='independent', seed=42."""
    return fit_hurdle_bcf(
        small_hurdle_observed,
        pooling="independent",
        seed=42,
        **_SMALL_FIT_KWARGS,
    )


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------


def test_featureless_observed_raises_before_mcmc() -> None:
    """A feature-less observed (schema columns only) fails loudly at the entry.

    BCF requires at least one covariate; the guard must fire as a clear
    ValueError before any kernel work — NOT a deep bartz binner crash, and
    NEVER a silent dummy-column shim (a synthetic column correlated with
    row order would let the prognostic forest absorb treatment effect).
    """
    bare = _make_observed(
        variant_specs=[("control", 4, None), ("treatment", 3, None)],
        revenue_per_variant=[[0.0, 5.0, 0.0, 7.0], [3.0, 0.0, 9.0]],
        converted_per_variant=[[False, True, False, True], [True, False, True]],
    )
    with pytest.raises(ValueError, match="feature column"):
        fit_hurdle_bcf(bare, **_SMALL_FIT_KWARGS)


def test_independent_wrapper_is_bit_identical_to_private_composer(
    small_hurdle_observed: ObservedExperimentData,
    independent_public: HurdleBCFResult,
) -> None:
    """Pins spec scenario 'pooling=independent matches prior independent-composer fingerprint'.

    The independent-path bridge: the public wrapper's assembled HurdleBCFResult
    must carry rpv_cate_samples bit-identical to the private composer dict's,
    completing the fingerprint-transfer chain (BASELINE_HURDLE validates the
    private composer; this test pins that the public assembly adds no numerics).

    The assembly performs exactly ONE representation change: the composer dict
    is float64, the HurdleBCFResult field convention is float32 (matching the
    joint path's native dtype) — so the comparison is bit-exact AFTER that
    documented cast. Anything beyond the cast fails this test.
    """
    from pytyche.bcf.hurdle.compose import _fit_independent_hurdle_bcf

    arrays = extract_fit_arrays(small_hurdle_observed)
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS, random_seed=42)
    private_dict = _fit_independent_hurdle_bcf(
        arrays.X, arrays.Z, arrays.Y, arrays.propensity, config
    )

    assert independent_public.rpv_cate_samples.dtype == np.float32
    assert np.array_equal(
        independent_public.rpv_cate_samples,
        np.asarray(private_dict["rpv_cate_samples"]).astype(np.float32),
    ), "independent-path rpv_cate_samples differ from the cast private composer output"


def test_wrapper_is_bit_identical_to_private_helper(
    joint_public: HurdleBCFResult,
    joint_private: HurdleBCFResult,
) -> None:
    """Pins spec scenario 'Public wrapper is numerically identical to the private helper'.

    The public wrapper adds extraction, stashing, and provenance plumbing but
    MUST NOT alter the MCMC numerics.  This is the bridge test that transfers
    BASELINE_JOINT_SINGLE's fingerprint guarantee to the public surface.

    bit-for-bit: np.array_equal (not allclose) — same seed, same config,
    same arrays → identical PRNG path → identical draws.
    """
    assert np.array_equal(
        joint_public.rpv_cate_samples,
        joint_private.rpv_cate_samples,
    ), "rpv_cate_samples differ between public wrapper and private helper"
    assert np.array_equal(
        joint_public.tau0_samples,
        joint_private.tau0_samples,
    ), "tau0_samples differ between public wrapper and private helper"


def test_pooling_modes_produce_genuinely_different_posteriors(
    joint_public: HurdleBCFResult,
    independent_public: HurdleBCFResult,
) -> None:
    """Pins spec requirement 'fit_hurdle_bcf accepts pooling kwarg'.

    The two pooling modes run different MCMC estimators, so the posterior
    sample arrays must differ.  Both return a HurdleBCFResult; the pooling
    field reflects which mode was used; both carry is_calibrated=False.
    """
    assert isinstance(joint_public, HurdleBCFResult)
    assert isinstance(independent_public, HurdleBCFResult)

    assert joint_public.pooling == "joint"
    assert independent_public.pooling == "independent"

    assert joint_public.is_calibrated is False
    assert independent_public.is_calibrated is False

    # The two estimators must produce numerically different posteriors.
    assert not np.allclose(
        joint_public.rpv_cate_samples,
        independent_public.rpv_cate_samples,
    ), (
        "joint and independent posteriors are numerically identical — "
        "the two pooling modes must run distinct estimators"
    )


def test_independent_path_populates_real_channel_content(
    independent_public: HurdleBCFResult,
) -> None:
    """Pins spec requirement 'pooling=independent populates channel-specific fields'.

    p0_samples/p1_samples are probabilities in [0,1]; sev0_samples/sev1_samples
    are positive severities.  The RPV composition identity holds globally within
    1e-5: rpv_cate_samples == p1*sev1 - p0*sev0.
    """
    r = independent_public
    assert r.p0_samples is not None, "p0_samples must be populated for independent path"
    assert r.p1_samples is not None, "p1_samples must be populated for independent path"
    assert r.sev0_samples is not None, "sev0_samples must be populated for independent path"
    assert r.sev1_samples is not None, "sev1_samples must be populated for independent path"

    p0 = np.asarray(r.p0_samples)
    p1 = np.asarray(r.p1_samples)
    sev0 = np.asarray(r.sev0_samples)
    sev1 = np.asarray(r.sev1_samples)

    assert np.all((p0 >= 0.0) & (p0 <= 1.0)), "p0_samples must lie in [0, 1]"
    assert np.all((p1 >= 0.0) & (p1 <= 1.0)), "p1_samples must lie in [0, 1]"
    assert np.all(sev0 > 0.0), "sev0_samples must be strictly positive"
    assert np.all(sev1 > 0.0), "sev1_samples must be strictly positive"

    composed = p1 * sev1 - p0 * sev0
    np.testing.assert_allclose(
        np.asarray(r.rpv_cate_samples),
        composed,
        atol=1e-5,
        err_msg=(
            "RPV composition identity rpv_cate_samples == p1*sev1 - p0*sev0 "
            "does not hold within 1e-5"
        ),
    )


def test_observed_stash_view_default(
    joint_public: HurdleBCFResult,
    small_hurdle_observed: ObservedExperimentData,
) -> None:
    """Pins spec scenario 'observed_copy=view (default): shallow clone with read-only buffers'.

    The stashed observed must be a DIFFERENT object from the input (not the
    same reference), but the column arrays must share memory with the originals
    (zero-copy view semantics).  Numeric columns must be read-only.
    """
    stashed = joint_public.observed
    assert stashed is not None, "HurdleBCFResult.observed must be populated by the public wrapper"
    assert stashed is not small_hurdle_observed, (
        "observed_copy='view' must return a clone, not the original object"
    )

    # Check read-only + memory-sharing on numeric columns per variant.
    for orig_variant, stashed_variant in zip(
        small_hurdle_observed.variants, stashed.variants, strict=True):
        for col in orig_variant.visitors.columns:
            orig_arr = orig_variant.visitors[col].to_numpy(copy=False)
            stashed_arr = stashed_variant.visitors[col].to_numpy(copy=False)
            # Numeric columns: must share buffers and be read-only.
            if np.issubdtype(orig_arr.dtype, np.number) or orig_arr.dtype == bool:
                assert np.shares_memory(orig_arr, stashed_arr), (
                    f"column {col!r}: view must share memory with original"
                )
                assert not stashed_arr.flags.writeable, (
                    f"column {col!r}: stashed view must be read-only"
                )


def test_fit_time_and_analysis_time_extraction_cannot_drift(
    joint_public: HurdleBCFResult,
    small_hurdle_observed: ObservedExperimentData,
) -> None:
    """Pins design principle: single adapter so fit-time and analysis-time encodings match.

    extract_fit_arrays on the stashed observed must reproduce the same arrays
    as extract_fit_arrays on the original — if the implementer swaps the
    extraction path between fit and analysis, this catches it immediately.
    """
    stashed = joint_public.observed
    assert stashed is not None

    orig = extract_fit_arrays(small_hurdle_observed)
    from_stash = extract_fit_arrays(stashed)

    assert np.array_equal(orig.X, from_stash.X), "X differs between original and stashed observed"
    assert np.array_equal(orig.Z, from_stash.Z), "Z differs between original and stashed observed"
    assert np.array_equal(orig.Y, from_stash.Y), "Y differs between original and stashed observed"
    assert orig.feature_names == from_stash.feature_names, (
        "feature_names differ between original and stashed observed"
    )


def test_observed_copy_deep_and_ref(small_hurdle_observed: ObservedExperimentData) -> None:
    """Pins spec scenario 'observed_copy=deep produces independent buffers; ref is a pass-through'.

    Deep-copy: mutating the original DataFrame after fitting must NOT change
    the stashed observed (buffers are independent).
    Ref: the stashed observed IS the input object (identity).

    NOTE: These two fits are additional small joint fits beyond the module
    fixtures.  At the _SMALL_FIT_KWARGS budget (~10 burnin + 10 mcmc) each
    takes roughly the same time as the module-scope fits — acceptable here
    because observed_copy semantics are not shared with other tests.
    """
    # --- ref mode: stashed observed IS the input ---
    result_ref = fit_hurdle_bcf(
        small_hurdle_observed,
        observed_copy="ref",
        seed=1,
        **_SMALL_FIT_KWARGS,
    )
    assert result_ref.observed is small_hurdle_observed, (
        "observed_copy='ref' must stash the exact input object (identity)"
    )

    # --- deep mode: stashed observed is independent from original ---
    # Make a mutable copy of the observed to mutate safely.
    import copy
    mutable_observed = copy.deepcopy(small_hurdle_observed)

    result_deep = fit_hurdle_bcf(
        mutable_observed,
        observed_copy="deep",
        seed=1,
        **_SMALL_FIT_KWARGS,
    )
    assert result_deep.observed is not mutable_observed, (
        "observed_copy='deep' must produce a distinct object"
    )

    # Capture a value from the stashed copy before mutation.
    stashed_variant = result_deep.observed.variants[0]  # type: ignore[union-attr]
    first_revenue_before = float(stashed_variant.visitors["revenue"].iloc[0])

    # Mutate the original's first revenue cell.
    mutable_observed.variants[0].visitors.loc[
        mutable_observed.variants[0].visitors.index[0], "revenue"
    ] = 9999.0

    # The stash must not have changed.
    first_revenue_after = float(
        result_deep.observed.variants[0].visitors["revenue"].iloc[0]  # type: ignore[union-attr]
    )
    assert first_revenue_before == first_revenue_after, (
        "observed_copy='deep': mutating the original must not affect the stash"
    )


def test_missing_treatment_level_raises_before_mcmc() -> None:
    """Pins spec scenario 'Missing treatment level raises at the hurdle entry point'.

    K=3 observed whose third variant has ZERO rows → ValueError naming
    observed levels and expected range.  The guard must fire BEFORE any
    GFR/MCMC work — wall-clock assertion that it raised in <5s.
    """
    observed = _make_hurdle_k3_missing_level(seed=17)
    t0 = time.monotonic()
    with pytest.raises(ValueError, match=r"0\.\.") as exc_info:
        fit_hurdle_bcf(observed, seed=0, **_SMALL_FIT_KWARGS)
    elapsed = time.monotonic() - t0

    # The error message must name the observed levels and the expected range.
    msg = str(exc_info.value)
    # Should mention the expected contiguous range (e.g. "0..2" or "0..K-1")
    # and the observed levels (e.g. "[0, 1]" not "[0, 1, 2]").
    assert "0" in msg and "1" in msg, (
        f"ValueError message must name observed levels, got: {msg!r}"
    )

    assert elapsed < 5.0, (
        f"Missing-level guard took {elapsed:.2f}s — must fire before any sampling"
    )


def test_independent_rejects_multiarm() -> None:
    """Pins spec scenario 'pooling=independent rejects multi-arm Z'.

    K=3 observed (all variants populated) + pooling='independent' →
    NotImplementedError whose message points at pooling='joint'.
    """
    observed = _make_hurdle_k3_observed_full(seed=13)
    with pytest.raises(NotImplementedError, match="joint") as exc_info:
        fit_hurdle_bcf(observed, pooling="independent", seed=0, **_SMALL_FIT_KWARGS)
    # The error must mention the joint path as the multi-arm alternative.
    assert "joint" in str(exc_info.value).lower(), (
        f"NotImplementedError must mention 'joint', got: {exc_info.value!r}"
    )


def test_invalid_pooling_raises() -> None:
    """Pins spec requirement: invalid pooling string raises ValueError.

    pooling='both' is not a valid literal; a ValueError naming the valid
    options ('joint', 'independent') must be raised.
    """
    observed = _make_hurdle_k2_observed(seed=7)
    with pytest.raises(ValueError) as exc_info:
        fit_hurdle_bcf(observed, pooling="both", seed=0, **_SMALL_FIT_KWARGS)  # type: ignore[arg-type]
    msg = str(exc_info.value)
    assert "joint" in msg or "independent" in msg, (
        f"ValueError for invalid pooling must name valid options, got: {msg!r}"
    )


def test_calibration_kwarg_guard() -> None:
    """Pins spec requirement: calibration=non-None raises NotImplementedError loudly.

    The calibration surface lands in a later task (apply_calibration).  Until
    then, passing a non-None calibration must raise NotImplementedError with a
    message that mentions 'calibration' or 'apply_calibration', not silently
    ignore the parameter.
    """
    observed = _make_hurdle_k2_observed(seed=7)
    with pytest.raises(NotImplementedError) as exc_info:
        fit_hurdle_bcf(observed, calibration=object(), seed=0, **_SMALL_FIT_KWARGS)
    msg = str(exc_info.value).lower()
    assert "calibration" in msg or "apply_calibration" in msg, (
        f"NotImplementedError must mention 'calibration', got: {exc_info.value!r}"
    )


def test_signature_contract() -> None:
    """Pins spec requirement 'fit_hurdle_bcf signature has keyword-only params with correct defaults'.

    pooling, observed_copy, calibration, seed must all be KEYWORD_ONLY.
    Defaults: pooling='joint', observed_copy='view', calibration=None, seed=0.
    VAR_KEYWORD (**kwargs) must be present.
    """
    sig = inspect.signature(fit_hurdle_bcf)
    params = sig.parameters

    kw_only = inspect.Parameter.KEYWORD_ONLY
    var_kw = inspect.Parameter.VAR_KEYWORD

    assert "pooling" in params, "pooling parameter missing from fit_hurdle_bcf"
    assert params["pooling"].kind == kw_only, "pooling must be KEYWORD_ONLY"
    assert params["pooling"].default == "joint", "pooling default must be 'joint'"

    assert "observed_copy" in params, "observed_copy parameter missing from fit_hurdle_bcf"
    assert params["observed_copy"].kind == kw_only, "observed_copy must be KEYWORD_ONLY"
    assert params["observed_copy"].default == "view", "observed_copy default must be 'view'"

    assert "calibration" in params, "calibration parameter missing from fit_hurdle_bcf"
    assert params["calibration"].kind == kw_only, "calibration must be KEYWORD_ONLY"
    assert params["calibration"].default is None, "calibration default must be None"

    assert "seed" in params, "seed parameter missing from fit_hurdle_bcf"
    assert params["seed"].kind == kw_only, "seed must be KEYWORD_ONLY"
    assert params["seed"].default == 0, "seed default must be 0"

    # VAR_KEYWORD (**kwargs) must be present for GPUBCFConfig field forwarding.
    var_kw_params = [p for p in params.values() if p.kind == var_kw]
    assert var_kw_params, "fit_hurdle_bcf must accept **kwargs for GPUBCFConfig field forwarding"


def test_top_level_export_is_the_wrapper() -> None:
    """Pins spec requirement 'pytyche.fit_hurdle_bcf is the same object as pytyche.bcf.hurdle.fit_hurdle_bcf'.

    The canonical home is pytyche.bcf.hurdle; the top-level re-export must be
    the SAME object (is-comparison), not a copy or re-implementation.
    """
    from pytyche import fit_hurdle_bcf as top_level
    from pytyche.bcf.hurdle import fit_hurdle_bcf as canonical

    assert top_level is canonical, (
        "pytyche.fit_hurdle_bcf must be the same object as pytyche.bcf.hurdle.fit_hurdle_bcf"
    )


def test_unknown_kwarg_raises_typeerror() -> None:
    """Pins spec requirement: unknown **kwargs raises TypeError via GPUBCFConfig rejection.

    Config construction with an unrecognised keyword must raise TypeError before
    any MCMC work is done (GPUBCFConfig is a frozen dataclass with no extra fields).
    """
    observed = _make_hurdle_k2_observed(seed=7)
    with pytest.raises(TypeError):
        fit_hurdle_bcf(observed, nonexistent_knob=3, seed=0, **_SMALL_FIT_KWARGS)
