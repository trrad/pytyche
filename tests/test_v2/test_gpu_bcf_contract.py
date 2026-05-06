"""
Contract tests for `pytyche.v2.gpu_bcf` — locks in the public surface and numerical
behavior of the GPU BCF inference engine across the gpu-bcf-decomposition refactor.

Tests are organized into four layers, each catching a different class of regression:

- **Layer 0: Public surface** — Pure import and attribute checks. CPU only (no JAX
  backend required); runs in seconds. Catches missing re-exports, signature drift,
  and dataclass-field-set drift after module moves.

- **Layer 1: Pure-math characterization** — Hand-constructed inputs with known
  outputs for `_solve_gamma_prior`, `compute_num_trees_tau`, `_log_marginal_*`, and
  `_hurdle_sufficient_stats*`. CPU JAX, runs in seconds. Catches off-by-one bugs in
  array reshaping and conjugate-formula breaks.

- **Layer 2: End-to-end numerical fingerprints** — Tiny seeded fits whose aggregate
  statistics are pinned to baseline values within `1e-3` tolerance. GPU required;
  marked `@pytest.mark.gpu` and skipped at collection time when no CUDA-capable JAX
  backend is present. Catches behavioral regression — the killer case for a refactor.

- **Layer 3: Module-level invariants** — JIT cache hit on identical config, RPV
  decomposition identity, probability bounds, variance positivity, multi-chain shape.
  GPU required; marked `@pytest.mark.gpu`. Catches "subtle thing the move broke that
  recovery tests would still pass."

JAX is NOT imported at module top — Layer 0 is pure CPU and we don't want JAX import
overhead bleeding into the fast tier. Layer 1+ imports JAX inside the test body or via
fixtures.
"""

from __future__ import annotations

import dataclasses
import inspect
import math

import pytest
from scipy.special import digamma

# ============== BASELINE constants — populated by Stage 0 (group 6 of the change) ==============
# These dicts are filled in by `_record_gpu_bcf_baselines.py` (or its fixture form,
# activated by `RECORD_BASELINES=1`) running on the canonical dev GPU. Each dict holds
# the aggregate statistics and first-five-element fingerprints captured from a single
# seeded fit; the Layer 2 tests assert post-refactor results match within `1e-3`.

BASELINE_CONTINUOUS: dict = {}  # populated by Stage 0
BASELINE_BINARY: dict = {}  # populated by Stage 0
BASELINE_HURDLE: dict = {}  # populated by Stage 0
BASELINE_JOINT_SINGLE: dict = {}  # populated by Stage 0
BASELINE_JOINT_MULTI: dict = {}  # populated by Stage 0


# ============== Snapshot constants — captured at change-start ==============
# These pin the public API shape: callable signatures (parameter names, kinds,
# defaults, annotations) and the GPUBCFConfig dataclass field inventory (name,
# type, default, ordering). Captured by introspecting current code in the
# pytyche-gpu container before any extraction begins. Layer 0 tests in this
# file assert the post-refactor introspection matches these snapshots verbatim.

SIGNATURE_SNAPSHOTS: dict[str, str] = {
    "fit_continuous_bcf_gpu": (
        "(X: 'np.ndarray', Z: 'np.ndarray', y: 'np.ndarray', "
        "propensity: 'np.ndarray', config: 'GPUBCFConfig') -> 'ContinuousGPUBCFResult'"
    ),
    "fit_binary_bcf_gpu": (
        "(X: 'np.ndarray', Z: 'np.ndarray', y_binary: 'np.ndarray', "
        "propensity: 'np.ndarray', config: 'GPUBCFConfig') -> 'BinaryGPUBCFResult'"
    ),
    "fit_hurdle_bcf_gpu": (
        "(X: 'np.ndarray', Z: 'np.ndarray', Y_rev: 'np.ndarray', "
        "propensity: 'np.ndarray', config: 'GPUBCFConfig') -> 'dict'"
    ),
    "fit_joint_hurdle_bcf_gpu": (
        "(X: 'np.ndarray', Z: 'np.ndarray', Y_rev: 'np.ndarray', "
        "propensity: 'np.ndarray', config: 'GPUBCFConfig') -> 'JointGPUBCFResult'"
    ),
    "compute_channel_correction_gpu": (
        "(p0: 'jax.Array', p1: 'jax.Array', sev0: 'jax.Array', sev1: 'jax.Array', "
        "Y: 'jax.Array', Z: 'jax.Array', pi: 'jax.Array', leaf_ids: 'jax.Array', "
        "key: 'jax.Array', num_segments: 'int', sigma2: 'jax.Array | None' = None)"
        " -> 'dict[str, jax.Array]'"
    ),
    "compute_num_trees_tau": (
        "(n: 'int', d_tau: 'float' = 3.0, sigma_tau: 'float' = 0.5, "
        "coverage: 'float' = 0.9, floor: 'int' = 50, ceiling: 'int' = 400) -> 'int'"
    ),
}

# Each entry is (name, str(field.type), repr(field.default)) in the order
# `dataclasses.fields(GPUBCFConfig)` returns them. Matches the non-exhaustive
# snapshot in the spec (gpu-bcf-public-api line 39).
CONFIG_FIELDS_SNAPSHOT: list[tuple[str, str, str]] = [
    ("num_burnin", "int", "200"),
    ("num_mcmc", "int", "200"),
    ("num_trees_mu", "int", "200"),
    ("num_trees_tau", "int", "50"),
    ("max_depth", "int", "6"),
    ("alpha_mu", "float", "0.95"),
    ("beta_mu", "float", "2.0"),
    ("alpha_tau", "float", "0.75"),
    ("beta_tau", "float", "3.0"),
    ("num_cuts", "int", "100"),
    ("random_seed", "int", "42"),
    ("num_chains", "int", "1"),
    ("diagnostic_interval", "int", "50"),
    ("thin_factor", "int", "1"),
    ("num_gfr_sweeps", "int", "5"),
    ("min_samples_leaf", "int", "5"),
    ("gfr_backend", "str", "'gpu'"),
    ("trace_path", "str | None", "None"),
    ("var_tau_sev", "float", "0.5"),
    ("kappa_sev", "float", "1.0"),
    ("tau0_a_prior", "float", "1.0"),
    ("tau0_b_prior", "float", "1.0"),
    ("freeze_gamma", "bool", "False"),
    ("retain_channel_samples", "bool", "False"),
    ("focal_severity", "bool", "False"),
]


# Each entry is a list of (name, str(field.type), default_repr) in the order
# `dataclasses.fields()` returns them. Convention: fields without a default get
# the literal string `"<no_default>"` (cleaner than `repr(dataclasses.MISSING)`,
# whose representation includes a process-specific memory address).
RESULT_FIELDS_SNAPSHOTS: dict[str, list[tuple[str, str, str]]] = {
    "ContinuousGPUBCFResult": [
        ("mu_samples", "np.ndarray", "<no_default>"),
        ("tau_samples", "np.ndarray", "<no_default>"),
        ("sigma2_samples", "np.ndarray", "<no_default>"),
        ("y_bar", "float", "<no_default>"),
        ("y_std", "float", "<no_default>"),
        ("wall_clock_seconds", "float", "<no_default>"),
    ],
    "BinaryGPUBCFResult": [
        ("mu_samples", "np.ndarray", "<no_default>"),
        ("tau_samples", "np.ndarray", "<no_default>"),
        ("wall_clock_seconds", "float", "<no_default>"),
    ],
    "JointGPUBCFResult": [
        ("rpv_cate_samples", "np.ndarray", "<no_default>"),
        ("p0_mean", "np.ndarray", "<no_default>"),
        ("p1_mean", "np.ndarray", "<no_default>"),
        ("sev0_mean", "np.ndarray", "<no_default>"),
        ("sev1_mean", "np.ndarray", "<no_default>"),
        ("tau0_samples", "np.ndarray", "<no_default>"),
        ("tau_hat_quantiles", "np.ndarray | None", "<no_default>"),
        ("wall_clock_seconds", "float", "<no_default>"),
        ("num_chains", "int", "1"),
        ("num_gfr_sweeps", "int", "0"),
        ("diagnostics", "dict | None", "None"),
        ("phase_timing", "dict | None", "None"),
        ("p0_samples", "Any | None", "None"),
        ("p1_samples", "Any | None", "None"),
        ("sev0_samples", "Any | None", "None"),
        ("sev1_samples", "Any | None", "None"),
    ],
}


# Snapshot of `compute_num_trees_tau(n)` at default parameters, captured at
# change-start in the pytyche-gpu container. The Layer 1 table-snapshot test
# asserts post-refactor introspection matches these values exactly. Keys are
# inserted in increasing-`n` order so the monotone non-decreasing check below
# can iterate `sorted(NUM_TREES_TAU_SNAPSHOT.items())` without re-sorting noise.
NUM_TREES_TAU_SNAPSHOT: dict[int, int] = {
    1_000: 50,
    10_000: 50,
    100_000: 50,
    1_000_000: 60,
}

# Snapshot of `_solve_gamma_prior(num_trees_total=50, var_tau=0.5)` captured at
# change-start. The function's git history shows a single commit (`6fe9d37`),
# never modified — this snapshot reflects the implementation since inception.
# The earlier spec scenario hardcoded `(99.26, 98.89)` but the implementation
# always returned `(100.50, 100.00)`; the spec was updated to lock against this
# captured snapshot rather than the (incorrect) hand-calculated values.
GAMMA_PRIOR_SNAPSHOT: tuple[float, float] = (100.4991666819432, 99.9995833456586)


# Snapshot of `_log_marginal_leaves` summed over the hand-constructed two-leaf
# scenario described in the gpu-bcf-public-api spec (scenario "Hurdle sufficient
# statistics are linear in basis"'s sibling, the `_log_marginal_leaves` closed-
# form fingerprint). The fingerprint test below recomputes the expected value
# analytically from the Normal-Normal conjugate formula in the function's
# docstring and asserts both the implementation and the analytic result agree
# with this snapshot within `1e-5`.
#
# Scenario inputs (per leaf):
#   leaf 0: sum_hr=4.0, sum_h2=2.0, sum_r2=8.0, count=2  (e.g., basis=1, r=[2, 2])
#   leaf 1: sum_hr=-1.0, sum_h2=1.0, sum_r2=1.0, count=1 (e.g., basis=1, r=[-1])
#   sigma2=1.0, tau_prior=1.0
#
# Closed form: lml = -0.5*log(precision*tau) - sum_r2/(2*sigma2)
#                    + sum_hr^2/(2*sigma2^2*precision)
#                    - count/2 * log(2*pi*sigma2)
#   where precision = sum_h2/sigma2 + 1/tau.
LOG_MARGINAL_LEAVES_SNAPSHOT: float = -5.236022472381592


# ============== Layer 0: Public Surface ==============
# Pure import / attribute / signature / dataclass-field checks. CPU only, no JAX.
# Tests added in group 2 of the change.


# Names that `pytyche.v2.gpu_bcf` must expose after decomposition. Defined by the
# "Public symbol surface preservation" requirement in the gpu-bcf-public-api spec.
_PUBLIC_SYMBOLS: tuple[str, ...] = (
    # Configuration and result dataclasses
    "GPUBCFConfig",
    "ContinuousGPUBCFResult",
    "BinaryGPUBCFResult",
    "JointGPUBCFResult",
    # Public callables
    "compute_num_trees_tau",
    "compute_channel_correction_gpu",
    "fit_continuous_bcf_gpu",
    "fit_binary_bcf_gpu",
    "fit_hurdle_bcf_gpu",
    "fit_joint_hurdle_bcf_gpu",
    # Underscore-prefixed helpers consumed externally (tests, ad-hoc scripts)
    "_fused_scatter_add",
    "_compute_basis",
    "_preprocess_covariates",
    "_init_hurdle_forest",
)


def test_public_symbols_importable() -> None:
    """Every locked-in public symbol is reachable via `pytyche.v2.gpu_bcf`.

    Catches missing re-exports after a module move. Imports the module lazily
    inside the test body so a broken import does not prevent collection of the
    other Layer 0/1 tests in this file.
    """
    import pytyche.v2.gpu_bcf as gpu_bcf

    missing: list[str] = []
    for name in _PUBLIC_SYMBOLS:
        if not hasattr(gpu_bcf, name):
            missing.append(name)
    assert not missing, (
        f"pytyche.v2.gpu_bcf is missing {len(missing)} public symbol(s): {missing}. "
        "These names must be re-exported from gpu_bcf.py per the "
        "gpu-bcf-public-api spec."
    )


def test_exported_callable_signatures() -> None:
    """Exported callables retain their pre-refactor signatures bit-for-bit.

    Compares `str(inspect.signature(f))` (which encodes parameter names, kinds,
    defaults, and annotations) against snapshots captured at change-start. On
    mismatch, the failure message shows both snapshot and current signature so
    the regression diagnostic is one read away.
    """
    import pytyche.v2.gpu_bcf as gpu_bcf

    mismatches: list[str] = []
    for name, expected in SIGNATURE_SNAPSHOTS.items():
        f = getattr(gpu_bcf, name)
        actual = str(inspect.signature(f))
        if actual != expected:
            mismatches.append(
                f"\n  {name}:\n    expected: {expected}\n    actual:   {actual}"
            )
    assert not mismatches, (
        "Exported callable signature(s) drifted from change-start snapshot:"
        + "".join(mismatches)
    )


def test_gpubcf_config_field_inventory() -> None:
    """`GPUBCFConfig` retains every field with the same name, type, default, ordering.

    The dataclass remains `frozen=True` per the spec. On mismatch, the failure
    message highlights the first differing index plus both tuples to localize
    the regression.
    """
    import pytyche.v2.gpu_bcf as gpu_bcf

    config_cls = gpu_bcf.GPUBCFConfig
    # `__dataclass_params__` is set by dataclasses on every dataclass class but is
    # not in the public type stubs — access via getattr to keep pyright quiet.
    dc_params = getattr(config_cls, "__dataclass_params__")
    assert dc_params.frozen is True, (
        "GPUBCFConfig must remain frozen=True per the gpu-bcf-public-api spec."
    )

    actual = [
        (f.name, str(f.type), repr(f.default))
        for f in dataclasses.fields(config_cls)
    ]

    if actual != CONFIG_FIELDS_SNAPSHOT:
        # Find first divergence for a focused error message.
        diff_lines: list[str] = []
        max_len = max(len(actual), len(CONFIG_FIELDS_SNAPSHOT))
        for i in range(max_len):
            exp = CONFIG_FIELDS_SNAPSHOT[i] if i < len(CONFIG_FIELDS_SNAPSHOT) else None
            act = actual[i] if i < len(actual) else None
            if exp != act:
                diff_lines.append(f"  index {i}: expected={exp!r}  actual={act!r}")
                if len(diff_lines) >= 3:  # show at most 3 diffs
                    break
        pytest.fail(
            "GPUBCFConfig field inventory drifted from change-start snapshot "
            f"(expected {len(CONFIG_FIELDS_SNAPSHOT)} fields, got {len(actual)}):\n"
            + "\n".join(diff_lines)
        )


def test_result_dataclass_field_inventories() -> None:
    """The three GPU BCF result dataclasses retain field shape and sigma2 property.

    Locks in: every field's name, type, default, and ordering for
    `ContinuousGPUBCFResult`, `BinaryGPUBCFResult`, and `JointGPUBCFResult`;
    each remains `frozen=True`; `JointGPUBCFResult.sigma2_samples` is still a
    property whose body computes `1 / tau0_samples`. The runtime equality
    `result.sigma2_samples == 1.0 / result.tau0_samples` is verified in
    Layer 3 (group 5) when joint hurdle fits actually run; here we only
    assert the descriptor exists and its source mentions `1` and
    `tau0_samples` so a refactor can't silently swap the formula.
    """
    import pytyche.v2.gpu_bcf as gpu_bcf

    # Per-class field-inventory check, with focused diff diagnostics.
    for cls_name, expected_fields in RESULT_FIELDS_SNAPSHOTS.items():
        cls = getattr(gpu_bcf, cls_name)
        dc_params = getattr(cls, "__dataclass_params__")
        assert dc_params.frozen is True, (
            f"{cls_name} must remain frozen=True per the gpu-bcf-public-api spec."
        )

        actual = [
            (
                f.name,
                str(f.type),
                "<no_default>" if f.default is dataclasses.MISSING else repr(f.default),
            )
            for f in dataclasses.fields(cls)
        ]

        if actual != expected_fields:
            diff_lines: list[str] = []
            max_len = max(len(actual), len(expected_fields))
            for i in range(max_len):
                exp = expected_fields[i] if i < len(expected_fields) else None
                act = actual[i] if i < len(actual) else None
                if exp != act:
                    diff_lines.append(
                        f"  index {i}: expected={exp!r}  actual={act!r}"
                    )
                    if len(diff_lines) >= 3:
                        break
            pytest.fail(
                f"{cls_name} field inventory drifted from change-start snapshot "
                f"(expected {len(expected_fields)} fields, got {len(actual)}):\n"
                + "\n".join(diff_lines)
            )

    # `sigma2_samples` is a property/descriptor on JointGPUBCFResult.
    sigma2_descriptor = inspect.getattr_static(
        gpu_bcf.JointGPUBCFResult, "sigma2_samples"
    )
    assert isinstance(sigma2_descriptor, property), (
        "JointGPUBCFResult.sigma2_samples must be a `property` per the spec — "
        f"got {type(sigma2_descriptor).__name__}."
    )
    assert sigma2_descriptor.fget is not None, (
        "JointGPUBCFResult.sigma2_samples property must have a getter."
    )

    # Structural source check: the getter body computes 1/tau0_samples. The
    # Layer 3 invariant test verifies the runtime equality on real fits; here
    # we only guard against a refactor that silently swaps the formula.
    src = inspect.getsource(sigma2_descriptor.fget)
    assert "1" in src and "tau0_samples" in src, (
        "JointGPUBCFResult.sigma2_samples getter must compute 1/tau0_samples "
        f"per the gpu-bcf-public-api spec; got:\n{src}"
    )


# ============== Layer 1: Pure-Math Characterization ==============
# CPU-runnable JAX tests for `_solve_gamma_prior`, `compute_num_trees_tau`,
# `_log_marginal_*`, `_hurdle_sufficient_stats*`. Import JAX inside the test body.
# Tests added in group 3 of the change.


def test_solve_gamma_prior_fingerprint() -> None:
    """`_solve_gamma_prior(num_trees_total=50, var_tau=0.5)` is deterministic.

    Pins the moment-matching root finder per the gpu-bcf-public-api spec
    scenario "Gamma prior moment-matching is deterministic":
    - returns the same `(a, b)` on every call (deterministic root finder)
    - the returned `(a, b)` matches `GAMMA_PRIOR_SNAPSHOT` within `0.05` per element
    - the invariant `b ≈ exp(digamma(a))` holds within `1e-4`
    """
    from pytyche.v2.gpu_bcf import _solve_gamma_prior

    a, b = _solve_gamma_prior(num_trees_total=50, var_tau=0.5)
    expected_a, expected_b = GAMMA_PRIOR_SNAPSHOT

    # Determinism: same inputs → same outputs on a second call.
    a2, b2 = _solve_gamma_prior(num_trees_total=50, var_tau=0.5)
    assert (a, b) == (a2, b2), (
        f"_solve_gamma_prior should be deterministic but returned "
        f"({a!r}, {b!r}) then ({a2!r}, {b2!r})."
    )

    # Snapshot fingerprint (captured at change-start, see GAMMA_PRIOR_SNAPSHOT).
    assert abs(a - expected_a) < 0.05, (
        f"_solve_gamma_prior(50, 0.5) returned a={a!r}; "
        f"snapshot locks `a ≈ {expected_a!r}` within 0.05."
    )
    assert abs(b - expected_b) < 0.05, (
        f"_solve_gamma_prior(50, 0.5) returned b={b!r}; "
        f"snapshot locks `b ≈ {expected_b!r}` within 0.05."
    )

    # Invariant: by construction the solver sets b = exp(digamma(a)) so that
    # E[log(gamma)] = 0 (Linero's choice). Tighter tolerance than the value
    # fingerprint above.
    assert abs(b - math.exp(digamma(a))) < 1e-4, (
        f"Invariant `b ≈ exp(digamma(a))` violated: a={a!r}, b={b!r}, "
        f"exp(digamma(a))={math.exp(digamma(a))!r}"
    )


def test_compute_num_trees_tau_table() -> None:
    """`compute_num_trees_tau(n)` returns the change-start table at default params.

    Locks in the formula at four representative `n` values per the spec
    scenario "compute_num_trees_tau returns table values":
    - returned values match `NUM_TREES_TAU_SNAPSHOT` exactly (integer-returning
      function, so equality is the right comparison)
    - values are monotone non-decreasing in `n`
    """
    from pytyche.v2.gpu_bcf import compute_num_trees_tau

    mismatches: list[str] = []
    for n, expected in NUM_TREES_TAU_SNAPSHOT.items():
        actual = compute_num_trees_tau(n)
        if actual != expected:
            mismatches.append(f"  n={n}: expected={expected}, actual={actual}")
    assert not mismatches, (
        "compute_num_trees_tau drifted from change-start snapshot:\n"
        + "\n".join(mismatches)
    )

    # Monotone non-decreasing in n. Sort by key so we don't depend on dict
    # iteration order even though insertion order would suffice on 3.7+.
    sorted_items = sorted(NUM_TREES_TAU_SNAPSHOT.items())
    for (n_prev, t_prev), (n_curr, t_curr) in zip(sorted_items, sorted_items[1:]):
        assert t_curr >= t_prev, (
            f"compute_num_trees_tau is not monotone non-decreasing: "
            f"n={n_prev} -> {t_prev}, but n={n_curr} -> {t_curr}."
        )


def test_hurdle_sufficient_stats_basis_linearity() -> None:
    """`_hurdle_sufficient_stats` scales linearly in basis for `sum_hr`, quadratically for `sum_h2`.

    Locks in the basis linearity invariant per the gpu-bcf-public-api spec
    scenario "Hurdle sufficient statistics are linear in basis":
    - `sum_hr_2 == 2 * sum_hr_1` (basis-weighted residual sum is linear)
    - `sum_h2_2 == 4 * sum_h2_1` (basis-squared sum is quadratic)

    Calls the function twice on identical residuals/leaf-assignments/mask but
    with `basis` and `2*basis`; checks the linearity/quadraticity element-wise
    over the per-leaf output arrays within `1e-5` absolute tolerance.

    `sum_r2` and `count` are basis-independent and therefore not asserted on
    here — the spec scenario covers only the basis-weighted and basis-squared
    sums.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.v2.gpu_bcf import _hurdle_sufficient_stats

    # Hand-constructed scenario: 8 observations across 4 leaves, deterministic
    # values. Mask is all-True so every observation contributes (matches the
    # conversion-channel call site in `_log_marginal_hurdle_tree`).
    leaf_indices = jnp.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=jnp.int32)
    resid = jnp.array([1.0, -2.0, 0.5, 3.0, -1.5, 2.5, -0.25, 1.25], dtype=jnp.float32)
    mask = jnp.ones(8, dtype=bool)
    basis = jnp.array(
        [0.7, -0.3, 1.1, -0.9, 0.4, 0.8, -1.2, 0.5], dtype=jnp.float32
    )
    tree_size = 4

    sum_hr_1, sum_h2_1, sum_r2_1, count_1 = _hurdle_sufficient_stats(
        leaf_indices, resid, mask, basis, tree_size,
    )
    sum_hr_2, sum_h2_2, sum_r2_2, count_2 = _hurdle_sufficient_stats(
        leaf_indices, resid, mask, 2.0 * basis, tree_size,
    )

    # Basis-weighted sum is linear in basis: doubling basis doubles sum_hr.
    np.testing.assert_allclose(
        np.asarray(sum_hr_2),
        2.0 * np.asarray(sum_hr_1),
        atol=1e-5,
        err_msg=(
            "sum_hr should scale linearly with basis: doubling basis must "
            "double the basis-weighted residual sum element-wise."
        ),
    )

    # Basis-squared sum is quadratic in basis: doubling basis quadruples sum_h2.
    np.testing.assert_allclose(
        np.asarray(sum_h2_2),
        4.0 * np.asarray(sum_h2_1),
        atol=1e-5,
        err_msg=(
            "sum_h2 should scale quadratically with basis: doubling basis "
            "must quadruple the basis-squared sum element-wise."
        ),
    )

    # Sanity: the basis-independent outputs should be identical between calls.
    # Not part of the spec scenario but cheap to assert and catches scatter-add
    # nondeterminism (which would invalidate the linearity assertions above).
    np.testing.assert_array_equal(
        np.asarray(sum_r2_1),
        np.asarray(sum_r2_2),
        err_msg="sum_r2 is basis-independent and must be identical across calls.",
    )
    np.testing.assert_array_equal(
        np.asarray(count_1),
        np.asarray(count_2),
        err_msg="count is basis-independent and must be identical across calls.",
    )


def test_log_marginal_leaves_closed_form_fingerprint() -> None:
    """`_log_marginal_leaves` matches the Normal-Normal conjugate closed form.

    Locks in the per-leaf log-marginal formula per the gpu-bcf-public-api spec
    Layer 1 requirement (closed-form fingerprint test for `_log_marginal_leaves`).

    Hand-constructed two-leaf scenario:
      leaf 0: sum_hr=4.0, sum_h2=2.0, sum_r2=8.0, count=2
      leaf 1: sum_hr=-1.0, sum_h2=1.0, sum_r2=1.0, count=1
      sigma2=1.0, tau_prior=1.0

    Asserts:
    1. The implementation total (summed across leaves) matches the snapshot
       `LOG_MARGINAL_LEAVES_SNAPSHOT` within `1e-5` absolute tolerance.
    2. The analytic Normal-Normal conjugate closed form (computed independently
       with `math.log`) matches the implementation total within `1e-5`. This
       guards against the snapshot accidentally locking in a buggy formula.
    """
    import jax.numpy as jnp

    from pytyche.v2.gpu_bcf import _log_marginal_leaves

    # Per-leaf vectorized inputs (length 2 — one entry per leaf).
    sum_hr = jnp.array([4.0, -1.0], dtype=jnp.float32)
    sum_h2 = jnp.array([2.0, 1.0], dtype=jnp.float32)
    sum_r2 = jnp.array([8.0, 1.0], dtype=jnp.float32)
    count = jnp.array([2.0, 1.0], dtype=jnp.float32)
    sigma2 = jnp.float32(1.0)
    tau_prior = jnp.float32(1.0)

    per_leaf = _log_marginal_leaves(sum_hr, sum_h2, sum_r2, count, sigma2, tau_prior)
    impl_total = float(jnp.sum(per_leaf))

    # Snapshot fingerprint — locks the implementation output bit-stable across
    # the upcoming module decomposition.
    assert abs(impl_total - LOG_MARGINAL_LEAVES_SNAPSHOT) < 1e-5, (
        f"_log_marginal_leaves total ({impl_total!r}) drifted from the "
        f"change-start snapshot ({LOG_MARGINAL_LEAVES_SNAPSHOT!r}); "
        f"diff={impl_total - LOG_MARGINAL_LEAVES_SNAPSHOT!r}."
    )

    # Independent analytic recomputation using the documented closed form:
    #     precision = sum_h2/sigma2 + 1/tau_prior
    #     log_det = -0.5 * log(precision * tau_prior)
    #     data_fit = -sum_r2/(2*sigma2) + sum_hr^2/(2*sigma2^2*precision)
    #     normalizer = -count/2 * log(2*pi*sigma2)
    #     lml = log_det + data_fit + normalizer  (zero where count==0)
    sigma2_v, tau_v = 1.0, 1.0
    sums = [
        (4.0, 2.0, 8.0, 2.0),  # leaf 0
        (-1.0, 1.0, 1.0, 1.0),  # leaf 1
    ]
    analytic_total = 0.0
    for s_hr, s_h2, s_r2, c in sums:
        prec = s_h2 / sigma2_v + 1.0 / tau_v
        log_det = -0.5 * math.log(prec * tau_v)
        data_fit = -s_r2 / (2.0 * sigma2_v) + s_hr ** 2 / (2.0 * sigma2_v ** 2 * prec)
        normalizer = -c / 2.0 * math.log(2.0 * math.pi * sigma2_v)
        analytic_total += log_det + data_fit + normalizer

    assert abs(impl_total - analytic_total) < 1e-5, (
        f"_log_marginal_leaves implementation total ({impl_total!r}) disagrees "
        f"with independent analytic Normal-Normal closed form ({analytic_total!r}); "
        f"diff={impl_total - analytic_total!r}. The docstring's documented "
        "formula and the implementation have drifted apart."
    )


# ============== Layer 2: End-to-End Numerical Fingerprints ==============
# `@pytest.mark.gpu` — skipped at collection time when no CUDA-capable JAX backend
# is present. Locks aggregate statistics from tiny seeded fits to BASELINE_* within
# `1e-3` tolerance. Tests added in group 4 of the change.


# ============== Layer 3: Module-Level Invariants ==============
# `@pytest.mark.gpu` — JIT cache hit, RPV decomposition identity, probability bounds,
# variance positivity, multi-chain shape. Tests added in group 5 of the change.
