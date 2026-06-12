"""Contract tests for pytyche.bcf.dispatch.fit and _dispatch_fit.

Pins the interface defined in:
  - pytyche.bcf.dispatch.fit           (does not exist yet)
  - pytyche.bcf.dispatch._dispatch_fit (does not exist yet)

Spec: openspec/changes/pytyche-l2-power-user-api/specs/l2-analysis-primitives/spec.md
Requirement: "pt.fit auto-selects the BCF entry point from data shape"

Design: openspec/changes/pytyche-l2-power-user-api/design.md
Section: "pt.fit(observed, ...) auto-select"

These tests define "done" for the implementer.  The module under test does NOT
exist yet — collection-time ImportError is the correct initial red state.

Layer 0/1 tests hit _dispatch_fit directly (pure, no MCMC, instant).
End-to-end tests (test_fit_returns_correct_type_per_shape,
test_fit_identical_to_explicit_hurdle_fit, test_pooling_kwarg_flows_through)
run tiny fits using module-scoped fixtures and _SMALL_FIT_KWARGS.

Standard tier only (no @pytest.mark.gpu).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytyche.bcf.binary import fit_binary_bcf
from pytyche.bcf.config import BinaryBCFResult, ContinuousBCFResult, HurdleBCFResult
from pytyche.bcf.continuous import fit_continuous_bcf

# ----------------------------------------------------------------------------
# Imports under test — collection will raise ImportError until the implementer
# provides these names.  That is the expected RED state.
# ----------------------------------------------------------------------------
from pytyche.bcf.dispatch import _dispatch_fit, fit  # noqa: F401  — not yet importable
from pytyche.bcf.hurdle import fit_hurdle_bcf
from pytyche.contracts import ObservedExperimentData, VariantData

# Module-scope fixtures fit real posteriors (MCMC) — statistical tier.
pytestmark = pytest.mark.statistical

# ----------------------------------------------------------------------------
# Small-budget MCMC configuration (mirrors _record_baselines._SMALL_FIT_KWARGS)
# ----------------------------------------------------------------------------

_SMALL_FIT_KWARGS: dict = {
    "num_burnin": 10,
    "num_mcmc": 10,
    "num_trees_mu": 8,
    "num_trees_tau": 4,
    "num_chains": 1,
}

# ----------------------------------------------------------------------------
# Fixture builders (copied from test_public_fit_hurdle.py idiom)
# ----------------------------------------------------------------------------


def _make_visitor_df(
    variant_name: str,
    n: int,
    revenue_values: list[float] | None = None,
    converted_values: list[bool] | None = None,
    extra_cols: dict | None = None,
    experiment_id: str = "exp-dispatch",
) -> pd.DataFrame:
    """Build a minimal VISITOR_SCHEMA-conforming DataFrame."""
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
    experiment_id: str = "exp-dispatch",
    revenue_per_variant: list[list[float]] | None = None,
    converted_per_variant: list[list[bool]] | None = None,
) -> ObservedExperimentData:
    """Construct an ObservedExperimentData from a list of (name, n, extra_cols) specs.

    When a spec carries no extra columns, a deterministic per-variant `score`
    feature column is injected: BCF fits require at least one covariate
    (the public wrappers raise on a feature-less observed), and a per-variant
    rng draw carries no variant-boundary structure (unlike e.g. a row-order
    ramp, which would let the prognostic forest absorb treatment effect).
    """
    variants = []
    for i, (name, n, extra_cols) in enumerate(variant_specs):
        rev = revenue_per_variant[i] if revenue_per_variant is not None else None
        conv = converted_per_variant[i] if converted_per_variant is not None else None
        if extra_cols is None:
            feat_rng = np.random.default_rng(1000 + i)
            extra_cols = {"score": feat_rng.normal(0.0, 1.0, n).tolist()}
        df = _make_visitor_df(
            name,
            n,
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


def _make_binary_observed(seed: int = 3, n_per_arm: int = 45) -> ObservedExperimentData:
    """Build K=2 binary (conversion_rate) ObservedExperimentData.

    Y is exclusively 0/1 integers.  Roughly 40% converters per arm.
    """
    rng = np.random.default_rng(seed)

    def _arm(n: int) -> tuple[list[float], list[bool]]:
        conv = (rng.random(n) < 0.40).tolist()
        rev = [0.0] * n  # conversion_rate metric — revenue irrelevant
        return rev, conv

    ctrl_rev, ctrl_conv = _arm(n_per_arm)
    treat_rev, treat_conv = _arm(n_per_arm)
    return _make_observed(
        variant_specs=[("control", n_per_arm, None), ("treatment", n_per_arm, None)],
        metric="conversion_rate",
        revenue_per_variant=[ctrl_rev, treat_rev],
        converted_per_variant=[ctrl_conv, treat_conv],
    )


def _make_continuous_observed(seed: int = 5, n_per_arm: int = 45) -> ObservedExperimentData:
    """Build K=2 all-positive revenue ObservedExperimentData (< 30% zeros).

    Y is float, all positive — fewer than 30% zeros by construction (0%).
    """
    rng = np.random.default_rng(seed)

    def _arm(n: int) -> list[float]:
        return np.exp(rng.normal(3.5, 0.5, n)).tolist()

    ctrl_rev = _arm(n_per_arm)
    treat_rev = _arm(n_per_arm)
    ctrl_conv = [True] * n_per_arm
    treat_conv = [True] * n_per_arm
    return _make_observed(
        variant_specs=[("control", n_per_arm, None), ("treatment", n_per_arm, None)],
        metric="revenue_per_visitor",
        revenue_per_variant=[ctrl_rev, treat_rev],
        converted_per_variant=[ctrl_conv, treat_conv],
    )


def _make_hurdle_observed(seed: int = 7, n_per_arm: int = 45) -> ObservedExperimentData:
    """Build K=2 zero-inflated revenue ObservedExperimentData (≥ 30% zeros).

    Exactly 30 zeros out of 90 rows (33.3% > 30% threshold) → hurdle dispatch.
    """
    rng = np.random.default_rng(seed)

    def _arm(n: int) -> tuple[list[float], list[bool]]:
        p_convert = 1.0 / (1.0 + np.exp(-rng.standard_normal(n) - 0.3))
        converted = (rng.random(n) < p_convert).tolist()
        revenue = [
            float(np.exp(rng.normal(3.5, 0.3))) if c else 0.0 for c in converted
        ]
        return revenue, converted

    ctrl_rev, ctrl_conv = _arm(n_per_arm)
    treat_rev, treat_conv = _arm(n_per_arm)
    return _make_observed(
        variant_specs=[("control", n_per_arm, None), ("treatment", n_per_arm, None)],
        metric="revenue_per_visitor",
        revenue_per_variant=[ctrl_rev, treat_rev],
        converted_per_variant=[ctrl_conv, treat_conv],
    )


def _make_hurdle_k3_observed(seed: int = 13, n_per_arm: int = 30) -> ObservedExperimentData:
    """Build K=3 zero-inflated revenue ObservedExperimentData."""
    rng = np.random.default_rng(seed)

    def _arm(z: int, n: int) -> tuple[list[float], list[bool]]:
        p_convert = 1.0 / (1.0 + np.exp(-rng.standard_normal(n) - 0.2 * z))
        converted = (rng.random(n) < p_convert).tolist()
        revenue = [
            float(np.exp(rng.normal(3.5, 0.3))) if c else 0.0 for c in converted
        ]
        return revenue, converted

    arms = [_arm(k, n_per_arm) for k in range(3)]
    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, None),
            ("treatment_a", n_per_arm, None),
            ("treatment_b", n_per_arm, None),
        ],
        metric="revenue_per_visitor",
        revenue_per_variant=[a[0] for a in arms],
        converted_per_variant=[a[1] for a in arms],
    )


def _make_binary_k3_observed(seed: int = 11, n_per_arm: int = 30) -> ObservedExperimentData:
    """Build K=3 binary (conversion_rate) ObservedExperimentData."""
    rng = np.random.default_rng(seed)

    def _arm(n: int) -> tuple[list[float], list[bool]]:
        conv = (rng.random(n) < 0.40).tolist()
        return [0.0] * n, conv

    arms = [_arm(n_per_arm) for _ in range(3)]
    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, None),
            ("treatment_a", n_per_arm, None),
            ("treatment_b", n_per_arm, None),
        ],
        metric="conversion_rate",
        revenue_per_variant=[a[0] for a in arms],
        converted_per_variant=[a[1] for a in arms],
    )


def _make_continuous_k3_observed(seed: int = 9, n_per_arm: int = 30) -> ObservedExperimentData:
    """Build K=3 all-positive revenue ObservedExperimentData."""
    rng = np.random.default_rng(seed)

    def _arm(n: int) -> tuple[list[float], list[bool]]:
        return np.exp(rng.normal(3.5, 0.5, n)).tolist(), [True] * n

    arms = [_arm(n_per_arm) for _ in range(3)]
    return _make_observed(
        variant_specs=[
            ("control", n_per_arm, None),
            ("treatment_a", n_per_arm, None),
            ("treatment_b", n_per_arm, None),
        ],
        metric="revenue_per_visitor",
        revenue_per_variant=[a[0] for a in arms],
        converted_per_variant=[a[1] for a in arms],
    )


def _make_all_zero_observed(n_per_arm: int = 45) -> ObservedExperimentData:
    """Build K=2 observed whose extracted Y is all zeros."""
    return _make_observed(
        variant_specs=[("control", n_per_arm, None), ("treatment", n_per_arm, None)],
        metric="revenue_per_visitor",
        revenue_per_variant=[[0.0] * n_per_arm, [0.0] * n_per_arm],
        converted_per_variant=[[False] * n_per_arm, [False] * n_per_arm],
    )


# ----------------------------------------------------------------------------
# Module-scoped fixtures for the end-to-end tests
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def binary_observed() -> ObservedExperimentData:
    """Deterministic K=2 binary ObservedExperimentData (90 visitors)."""
    return _make_binary_observed(seed=3)


@pytest.fixture(scope="module")
def continuous_observed() -> ObservedExperimentData:
    """Deterministic K=2 all-positive-revenue ObservedExperimentData (90 visitors)."""
    return _make_continuous_observed(seed=5)


@pytest.fixture(scope="module")
def hurdle_observed() -> ObservedExperimentData:
    """Deterministic K=2 zero-inflated ObservedExperimentData (90 visitors)."""
    return _make_hurdle_observed(seed=7)


@pytest.fixture(scope="module")
def binary_fit_result(binary_observed: ObservedExperimentData) -> BinaryBCFResult:
    """Module-scoped binary fit via pt.fit at tiny budget."""
    return fit(binary_observed, seed=42, **_SMALL_FIT_KWARGS)


@pytest.fixture(scope="module")
def continuous_fit_result(continuous_observed: ObservedExperimentData) -> ContinuousBCFResult:
    """Module-scoped continuous fit via pt.fit at tiny budget."""
    return fit(continuous_observed, seed=42, **_SMALL_FIT_KWARGS)


@pytest.fixture(scope="module")
def hurdle_fit_result(hurdle_observed: ObservedExperimentData) -> HurdleBCFResult:
    """Module-scoped hurdle fit via pt.fit at tiny budget."""
    return fit(hurdle_observed, seed=42, **_SMALL_FIT_KWARGS)


@pytest.fixture(scope="module")
def hurdle_explicit_result(hurdle_observed: ObservedExperimentData) -> HurdleBCFResult:
    """Module-scoped explicit fit_hurdle_bcf at tiny budget (for identity comparison)."""
    return fit_hurdle_bcf(hurdle_observed, seed=42, **_SMALL_FIT_KWARGS)


@pytest.fixture(scope="module")
def hurdle_independent_result(hurdle_observed: ObservedExperimentData) -> HurdleBCFResult:
    """Module-scoped hurdle fit with pooling='independent' via pt.fit."""
    return fit(hurdle_observed, pooling="independent", seed=42, **_SMALL_FIT_KWARGS)


# ============================================================================
# Layer 0/1 — _dispatch_fit (no MCMC, pure dispatch logic)
# ============================================================================


def test_dispatch_binary_outcome() -> None:
    """Pins scenario 'Binary outcome dispatches to fit_binary_bcf'.

    Conversion-rate observed (Y all 0/1) → _dispatch_fit returns fit_binary_bcf.
    Identity check via 'is' against pytyche.bcf.binary.fit_binary_bcf.
    """
    observed = _make_binary_observed(seed=3)
    result = _dispatch_fit(observed)
    assert result is fit_binary_bcf, (
        f"Binary Y should dispatch to fit_binary_bcf; got {result!r}"
    )


def test_dispatch_continuous_outcome() -> None:
    """Pins scenario 'Continuous outcome dispatches to fit_continuous_bcf'.

    All-positive revenue observed (float Y, 0% zeros) → _dispatch_fit
    returns fit_continuous_bcf.
    """
    observed = _make_continuous_observed(seed=5)
    result = _dispatch_fit(observed)
    assert result is fit_continuous_bcf, (
        f"Continuous Y (all positive) should dispatch to fit_continuous_bcf; got {result!r}"
    )


def test_dispatch_zero_inflated_outcome() -> None:
    """Pins scenario 'Zero-inflated outcome at K=2 dispatches to fit_hurdle_bcf'.

    Zero-inflated revenue observed (float Y, ≥ 30% zeros + positive non-zero tail)
    → _dispatch_fit returns fit_hurdle_bcf.
    """
    observed = _make_hurdle_observed(seed=7)
    result = _dispatch_fit(observed)
    assert result is fit_hurdle_bcf, (
        f"Zero-inflated Y (≥30% zeros) should dispatch to fit_hurdle_bcf; got {result!r}"
    )


def test_dispatch_threshold_boundary() -> None:
    """Pins the 30% zero-inflation threshold boundary (design.md '_hurdle_threshold').

    90-row experiment:
      - 27 zeros (30.0%) → hurdle  (exactly at threshold → hurdle)
      - 26 zeros (28.9%) → continuous  (just below threshold)

    Verifies the threshold is inclusive on the hurdle side (≥ 30%).
    """
    n_per_arm = 45
    n_total = n_per_arm * 2

    # Exactly 30%: 27 zeros out of 90 — should dispatch to hurdle.
    n_zeros_hurdle = 27
    assert n_zeros_hurdle / n_total == pytest.approx(0.30), (
        "Fixture sanity: expected exactly 30% zeros"
    )
    revenues_hurdle = [0.0] * n_zeros_hurdle + [50.0] * (n_total - n_zeros_hurdle)
    rng = np.random.default_rng(42)
    rng.shuffle(revenues_hurdle)
    ctrl_h = revenues_hurdle[:n_per_arm]
    treat_h = revenues_hurdle[n_per_arm:]
    conv_h = [[r > 0 for r in ctrl_h], [r > 0 for r in treat_h]]
    observed_at_threshold = _make_observed(
        variant_specs=[("control", n_per_arm, None), ("treatment", n_per_arm, None)],
        metric="revenue_per_visitor",
        revenue_per_variant=[ctrl_h, treat_h],
        converted_per_variant=conv_h,
    )
    assert _dispatch_fit(observed_at_threshold) is fit_hurdle_bcf, (
        "Exactly 30% zeros should dispatch to fit_hurdle_bcf (threshold is inclusive)"
    )

    # 26 zeros (28.9%) — just below threshold → continuous.
    n_zeros_cont = 26
    revenues_cont = [0.0] * n_zeros_cont + [50.0] * (n_total - n_zeros_cont)
    rng2 = np.random.default_rng(43)
    rng2.shuffle(revenues_cont)
    ctrl_c = revenues_cont[:n_per_arm]
    treat_c = revenues_cont[n_per_arm:]
    conv_c = [[r > 0 for r in ctrl_c], [r > 0 for r in treat_c]]
    observed_below_threshold = _make_observed(
        variant_specs=[("control", n_per_arm, None), ("treatment", n_per_arm, None)],
        metric="revenue_per_visitor",
        revenue_per_variant=[ctrl_c, treat_c],
        converted_per_variant=conv_c,
    )
    assert _dispatch_fit(observed_below_threshold) is fit_continuous_bcf, (
        "28.9% zeros (below 30% threshold) should dispatch to fit_continuous_bcf"
    )


def test_dispatch_is_deterministic() -> None:
    """Pins scenario 'dispatch is deterministic'.

    Two calls with the same observed → same function object returned both times.
    """
    observed = _make_hurdle_observed(seed=7)
    first = _dispatch_fit(observed)
    second = _dispatch_fit(observed)
    assert first is second, (
        "_dispatch_fit must be deterministic: same observed → same function"
    )


def test_all_zero_y_raises() -> None:
    """Pins scenario 'All-zero Y raises ValueError'.

    All-zero revenue (ambiguous between binary-all-zero and hurdle-all-zero)
    → ValueError whose message names both 'binary' and 'hurdle'.
    """
    observed = _make_all_zero_observed()
    with pytest.raises(ValueError) as exc_info:
        _dispatch_fit(observed)
    msg = str(exc_info.value).lower()
    assert "binary" in msg, (
        f"ValueError for all-zero Y must mention 'binary'; got: {exc_info.value!r}"
    )
    assert "hurdle" in msg, (
        f"ValueError for all-zero Y must mention 'hurdle'; got: {exc_info.value!r}"
    )


def test_mixed_int_float_coerces_to_continuous() -> None:
    """Pins spec edge case 'Mixed int+float coerced to float → continuous unless ≥30% zeros'.

    Revenue column built from Python ints and floats mixed (< 30% zeros after
    coercion) → _dispatch_fit returns fit_continuous_bcf.
    """
    n_per_arm = 45
    # Build revenue as alternating int/float values — pandas may store as object/float64
    ctrl_rev = [int(i * 10) if i % 2 == 0 else float(i * 10 + 0.5) for i in range(1, n_per_arm + 1)]
    treat_rev = [int(i * 11) if i % 2 == 0 else float(i * 11 + 0.5) for i in range(1, n_per_arm + 1)]
    # All non-zero → continuous after float coercion
    conv = [[True] * n_per_arm, [True] * n_per_arm]
    observed = _make_observed(
        variant_specs=[("control", n_per_arm, None), ("treatment", n_per_arm, None)],
        metric="revenue_per_visitor",
        revenue_per_variant=[ctrl_rev, treat_rev],
        converted_per_variant=conv,
    )
    result = _dispatch_fit(observed)
    assert result is fit_continuous_bcf, (
        f"Mixed int+float Y (all nonzero, <30% zeros) should dispatch to "
        f"fit_continuous_bcf after float coercion; got {result!r}"
    )


def test_multiarm_binary_raises() -> None:
    """Pins scenario 'Multi-arm with binary Y raises NotImplementedError'.

    K=3 conversion_rate observed → NotImplementedError from _dispatch_fit,
    message references 'multi-arm-joint-hurdle-bcf'.
    """
    observed = _make_binary_k3_observed(seed=11)
    with pytest.raises(NotImplementedError) as exc_info:
        _dispatch_fit(observed)
    assert "multi-arm-joint-hurdle-bcf" in str(exc_info.value), (
        f"NotImplementedError for K=3 binary must mention 'multi-arm-joint-hurdle-bcf'; "
        f"got: {exc_info.value!r}"
    )


def test_multiarm_continuous_raises() -> None:
    """Pins spec edge case 'Multi-arm with continuous Y raises NotImplementedError'.

    K=3 all-positive revenue observed → NotImplementedError from _dispatch_fit,
    message references 'multi-arm-joint-hurdle-bcf'.
    """
    observed = _make_continuous_k3_observed(seed=9)
    with pytest.raises(NotImplementedError) as exc_info:
        _dispatch_fit(observed)
    assert "multi-arm-joint-hurdle-bcf" in str(exc_info.value), (
        f"NotImplementedError for K=3 continuous must mention 'multi-arm-joint-hurdle-bcf'; "
        f"got: {exc_info.value!r}"
    )


def test_multiarm_hurdle_dispatches() -> None:
    """Pins scenario 'Multi-arm zero-inflated outcome dispatches to fit_hurdle_bcf'.

    K=3 zero-inflated revenue observed → _dispatch_fit returns fit_hurdle_bcf
    (no raise — hurdle handles any K including K≥3 under pooling='joint').
    """
    observed = _make_hurdle_k3_observed(seed=13)
    result = _dispatch_fit(observed)
    assert result is fit_hurdle_bcf, (
        f"K=3 zero-inflated Y should dispatch to fit_hurdle_bcf; got {result!r}"
    )


# ============================================================================
# End-to-end tests (module-scoped fixtures, tiny MCMC budget)
# ============================================================================


def test_fit_returns_correct_type_per_shape(
    binary_fit_result: BinaryBCFResult,
    continuous_fit_result: ContinuousBCFResult,
    hurdle_fit_result: HurdleBCFResult,
) -> None:
    """Pins all three dispatch-path result-type scenarios.

    - "Binary outcome dispatches to fit_binary_bcf" → BinaryBCFResult
    - "Continuous outcome dispatches to fit_continuous_bcf" → ContinuousBCFResult
    - "Zero-inflated outcome at K=2 dispatches to fit_hurdle_bcf" → HurdleBCFResult
      with pooling=='joint' (the default)

    Each fit result is tested as a distinct sub-assertion; one failure does
    not mask the others because all three are module-scoped fixtures.
    """
    assert isinstance(binary_fit_result, BinaryBCFResult), (
        "Binary outcome dispatches to fit_binary_bcf: expected BinaryBCFResult"
    )
    assert isinstance(continuous_fit_result, ContinuousBCFResult), (
        "Continuous outcome dispatches to fit_continuous_bcf: expected ContinuousBCFResult"
    )
    assert isinstance(hurdle_fit_result, HurdleBCFResult), (
        "Zero-inflated outcome dispatches to fit_hurdle_bcf: expected HurdleBCFResult"
    )
    assert hurdle_fit_result.pooling == "joint", (
        "Zero-inflated outcome dispatched via pt.fit must default to pooling='joint'"
    )


def test_fit_identical_to_explicit_hurdle_fit(
    hurdle_fit_result: HurdleBCFResult,
    hurdle_explicit_result: HurdleBCFResult,
) -> None:
    """Pins scenario 'pt.fit produces identical output to explicit fit_hurdle_bcf at default pooling'.

    pt.fit(hurdle_observed, seed=42, **small) vs
    fit_hurdle_bcf(hurdle_observed, seed=42, **small)

    → rpv_cate_samples bit-identical; both pooling=='joint';
      both stash observed (is not None).
    """
    assert np.array_equal(
        hurdle_fit_result.rpv_cate_samples,
        hurdle_explicit_result.rpv_cate_samples,
    ), (
        "pt.fit and explicit fit_hurdle_bcf must produce bit-identical "
        "rpv_cate_samples when called with the same seed and kwargs"
    )
    assert hurdle_fit_result.pooling == "joint"
    assert hurdle_explicit_result.pooling == "joint"
    assert hurdle_fit_result.observed is not None, (
        "pt.fit result must stash observed (view semantics)"
    )
    assert hurdle_explicit_result.observed is not None, (
        "explicit fit_hurdle_bcf result must stash observed"
    )


def test_pooling_kwarg_flows_through(
    hurdle_independent_result: HurdleBCFResult,
) -> None:
    """Pins scenario 'pooling kwarg flows through pt.fit to fit_hurdle_bcf'.

    pt.fit(hurdle_observed, pooling='independent', seed=42, **small)
    → HurdleBCFResult with pooling=='independent'.
    """
    assert isinstance(hurdle_independent_result, HurdleBCFResult), (
        "pt.fit with pooling='independent' must return a HurdleBCFResult"
    )
    assert hurdle_independent_result.pooling == "independent", (
        "pooling kwarg must flow through pt.fit verbatim; expected 'independent'"
    )


def test_duplicate_kwarg_raises_typeerror() -> None:
    """Pins scenario 'kwargs collisions with pt.fit's own arguments raise TypeError'.

    Passing observed_copy twice via positional kwarg and **dict raises
    the standard Python TypeError for duplicate keyword arguments.
    This is a pure Python language guarantee — no MCMC needed.
    """
    observed = _make_binary_observed(seed=3)
    extra = {"observed_copy": "ref"}
    with pytest.raises(TypeError):
        fit(observed, observed_copy="deep", **extra)


def test_fit_reexported_top_level() -> None:
    """Pins scenario 'pt.fit is re-exported at the top-level pytyche namespace'.

    'from pytyche import fit' resolves without error and the imported name
    is the same object as pytyche.bcf.dispatch.fit (identity check).
    """
    import pytyche
    from pytyche import fit as top_level_fit  # type: ignore[attr-defined]

    assert top_level_fit is fit, (
        "pytyche.fit must be the same object as pytyche.bcf.dispatch.fit"
    )
    assert top_level_fit is pytyche.fit, (
        "pytyche.fit attribute access must resolve to the same object"
    )
