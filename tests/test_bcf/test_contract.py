"""
Contract tests for the BCF public surface — locks in the public symbols and numerical
behavior of the GPU BCF inference engine across the establish-canonical-api refactor
(originally written for gpu-bcf-decomposition; migrated here at change-start).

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

import numpy as np
import pytest
from scipy.special import digamma

# ============== BASELINE constants — populated by Stage 0 (group 6 of the change) ==============
# These dicts are filled in by `_record_baselines.py` (or its fixture form,
# activated by `RECORD_BASELINES=1`) running on the canonical dev GPU. Each dict holds
# the aggregate statistics and first-five-element fingerprints captured from a single
# seeded fit; the Layer 2 tests assert post-refactor results match within `1e-3`.

BASELINE_CONTINUOUS: dict = {
    "tau_mean": 0.4198019207,
    "tau_std": 0.2359005213,
    "mu_first5": np.array([-0.7412909269, 1.190177798, -0.09451934695, 0.2724478245, -0.2619576156], dtype=np.float32),
    "sigma2_mean": 0.07343154401,
}

BASELINE_BINARY: dict = {
    "tau_mean": 0.2260295749,
    "tau_std": 0.2297384888,
    "mu_first5": np.array([-0.7749548554, -0.3359378576, 0.1744225621, -0.1481308192, 0.8583193421], dtype=np.float32),
}

BASELINE_HURDLE: dict = {
    "rpv_cate_mean": 6.534084026,
    "rpv_cate_std": 3.671299789,
    "rpv_cate_first5": np.array([2.39401412, 6.731520653, 7.875614643, 8.945425034, 5.702384472], dtype=np.float32),
}

BASELINE_JOINT_SINGLE: dict = {
    # Captured at default `per_leaf_gamma=False` — see the docstring on
    # `BASELINE_JOINT_SINGLE_NG` below for the legacy `True` baseline.
    "rpv_cate_mean": 8.991653442,
    "rpv_cate_std": 8.68981266,
    "rpv_cate_first5": np.array([-4.175003052, 7.721179962, 7.845097542, 5.859951019, 21.07295036], dtype=np.float32),
    "tau0_mean": 12.13070679,
    "p0_first5": np.array([0.4135223925, 0.6764889956, 0.4407669008, 0.3713783622, 0.4311722815], dtype=np.float32),
    "p1_first5": np.array([0.4114254415, 0.676797092, 0.4715856016, 0.5030084848, 0.5805687308], dtype=np.float32),
    "sev0_first5": np.array([28.82816696, 28.81012535, 31.62696075, 31.43951225, 22.4830246], dtype=np.float32),
    "sev1_first5": np.array([34.04325867, 35.30105972, 36.32989883, 44.48461533, 39.91298294], dtype=np.float32),
}

BASELINE_JOINT_MULTI: dict = {
    # Captured at default `per_leaf_gamma=False`.
    "rpv_cate_mean": 9.411773682,
    "rpv_cate_std": 8.292996407,
    "rpv_cate_first5": np.array([-4.175003052, 7.721179962, 7.845090866, 5.859945297, 21.07294464], dtype=np.float32),
    "rpv_cate_shape": (200, 120),
}

# Legacy Normal-Gamma (per_leaf_gamma=True) fingerprints — captured before the
# gpu-hurdle-parallel-lml change. Preserves the per-leaf precision behaviour
# accessible via `GPUBCFConfig(per_leaf_gamma=True)`.
BASELINE_JOINT_SINGLE_NG: dict = {
    "rpv_cate_mean": 7.750570297,
    "rpv_cate_std": 8.723360062,
    "rpv_cate_first5": np.array([0.2808818817, 3.576171875, 9.403691292, 7.637253284, 18.60096169], dtype=np.float32),
    "tau0_mean": 11.77742958,
    "p0_first5": np.array([0.4408337474, 0.7006208301, 0.3916338086, 0.3978553414, 0.402248174], dtype=np.float32),
    "p1_first5": np.array([0.4100252092, 0.7425776124, 0.4948867261, 0.4389463365, 0.4851101041], dtype=np.float32),
    "sev0_first5": np.array([28.56898308, 29.77160454, 30.93128777, 27.93446732, 22.83191109], dtype=np.float32),
    "sev1_first5": np.array([38.12156677, 37.53290558, 39.24950027, 40.11262131, 41.52558136], dtype=np.float32),
}

BASELINE_JOINT_MULTI_NG: dict = {
    "rpv_cate_mean": 9.387649536,
    "rpv_cate_std": 7.597405434,
    "rpv_cate_first5": np.array([0.280921936, 3.576171875, 9.403690338, 7.637246132, 18.60095215], dtype=np.float32),
    "rpv_cate_shape": (200, 120),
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
    ("retain_channel_samples", "bool", "True"),
    ("focal_severity", "bool", "False"),
    ("per_leaf_gamma", "bool", "False"),
    ("retain_topology_history", "bool", "False"),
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
}


# JointGPUBCFResult's field inventory grew for the multi-arm change (per-arm
# ``p_samples``/``sev_samples`` added; the paired means retyped Optional). It is
# pinned in a SEPARATE V2 snapshot so the Continuous/Binary loop above asserts only
# the unchanged original inventories, while the Joint inventory is checked against
# this updated entry (per the bcf-public-api spec: two distinct scenarios).
RESULT_FIELDS_SNAPSHOTS_V2: dict[str, list[tuple[str, str, str]]] = {
    "JointGPUBCFResult": [
        ("rpv_cate_samples", "np.ndarray", "<no_default>"),
        ("p0_mean", "np.ndarray | None", "<no_default>"),
        ("p1_mean", "np.ndarray | None", "<no_default>"),
        ("sev0_mean", "np.ndarray | None", "<no_default>"),
        ("sev1_mean", "np.ndarray | None", "<no_default>"),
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
        ("p_samples", "Any | None", "None"),
        ("sev_samples", "Any | None", "None"),
        ("topology_history", "'TopologyHistory | None'", "None"),
    ],
}


# V4 snapshot: all three result classes with their canonical names and the
# fields added by pytyche-l2-power-user-api (tasks 3a.8 + 3.2 + 6.5).
# ``observed``, ``is_calibrated``, and ``calibration`` are kw_only on all
# three (``calibration`` also repr=False — the apply_calibration artifact
# attach); ``pooling`` is kw_only with NO default on HurdleBCFResult only.
RESULT_FIELDS_SNAPSHOTS_V4: dict[str, list[tuple[str, str, str]]] = {
    "ContinuousBCFResult": [
        ("mu_samples", "np.ndarray", "<no_default>"),
        ("tau_samples", "np.ndarray", "<no_default>"),
        ("sigma2_samples", "np.ndarray", "<no_default>"),
        ("y_bar", "float", "<no_default>"),
        ("y_std", "float", "<no_default>"),
        ("wall_clock_seconds", "float", "<no_default>"),
        ("observed", "ObservedExperimentData | None", "None"),
        ("is_calibrated", "bool", "False"),
        ("calibration", "Calibration | None", "None"),
    ],
    "BinaryBCFResult": [
        ("mu_samples", "np.ndarray", "<no_default>"),
        ("tau_samples", "np.ndarray", "<no_default>"),
        ("wall_clock_seconds", "float", "<no_default>"),
        ("observed", "ObservedExperimentData | None", "None"),
        ("is_calibrated", "bool", "False"),
        ("calibration", "Calibration | None", "None"),
    ],
    "HurdleBCFResult": [
        ("rpv_cate_samples", "np.ndarray", "<no_default>"),
        ("p0_mean", "np.ndarray | None", "<no_default>"),
        ("p1_mean", "np.ndarray | None", "<no_default>"),
        ("sev0_mean", "np.ndarray | None", "<no_default>"),
        ("sev1_mean", "np.ndarray | None", "<no_default>"),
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
        ("p_samples", "Any | None", "None"),
        ("sev_samples", "Any | None", "None"),
        ("topology_history", "'TopologyHistory | None'", "None"),
        ("observed", "ObservedExperimentData | None", "None"),
        ("is_calibrated", "bool", "False"),
        ("calibration", "Calibration | None", "None"),
        ("pooling", "Literal['joint', 'independent']", "<no_default>"),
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
#
# The 4 original orchestrator-walking Layer 0 tests (test_public_symbols_importable,
# test_exported_callable_signatures, test_gpubcf_config_field_inventory,
# test_result_dataclass_field_inventories) were deleted at Stage I when
# pytyche.v2.gpu_bcf was removed. The post-rename equivalents below replace them.


# ============== Layer 0 (post-rename): canonical shape lock ==============
# Tests for the establish-canonical-api refactor — describe the post-rename
# canonical shape per design D5/D6 (no `_v2` or `_gpu` suffix on public callables;
# bcf/ subpackage with hurdle/ substructure; suffix-stripped names; explicit
# __all__ in the top-level __init__.py).
#
# These tests are marked `xfail(strict=True)` until the rename lands. They xfail
# now (the canonical paths don't exist yet — the v2/* shape is still live).
# After Stages B–I land the source moves and Stage K writes __init__.py, the
# xfail markers are removed in task 12.18.
#
# Imports MUST live inside the test bodies (not at module top) so collection
# isn't blocked by the missing post-rename shape — xfail catches the ImportError
# at run time, marking the test as expected-to-fail (i.e., suite-passing).

# Suffix-stripped public-symbol set (per D5 + l2-power-user-api rename).
# Includes new canonical result names and legacy aliases (both in __all__).
_POSTRENAME_PUBLIC_SYMBOLS: tuple[str, ...] = (
    # Configuration and result dataclasses — new canonical names (l2-power-user-api)
    "GPUBCFConfig",
    "ContinuousBCFResult",
    "BinaryBCFResult",
    "HurdleBCFResult",
    # Legacy GPU-qualified aliases (deprecated, still in __all__ for compat)
    "ContinuousGPUBCFResult",
    "BinaryGPUBCFResult",
    "JointGPUBCFResult",
    # Public callables (suffix-stripped per D5)
    "compute_num_trees_tau",
    "fit_continuous_bcf",
    "fit_binary_bcf",
    "fit_hurdle_bcf",
)

# Signature snapshots keyed by suffix-stripped callable names. Updated for
# l2-power-user-api (task 3.3): fit_continuous_bcf and fit_binary_bcf are now
# observed-based wrappers (observed_copy/calibration/seed/kwargs); fit_hurdle_bcf
# is unchanged; return types use canonical (non-GPU-suffix) class names.
_POSTRENAME_SIGNATURE_SNAPSHOTS: dict[str, str] = {
    "fit_continuous_bcf": (
        '(observed: \'ObservedExperimentData\', *, observed_copy: "Literal[\'view\', \'deep\', \'ref\']" = \'view\', calibration: \'object\' = None, seed: \'int\' = 0, **kwargs) -> \'ContinuousBCFResult\''
    ),
    "fit_binary_bcf": (
        '(observed: \'ObservedExperimentData\', *, observed_copy: "Literal[\'view\', \'deep\', \'ref\']" = \'view\', calibration: \'object\' = None, seed: \'int\' = 0, **kwargs) -> \'BinaryBCFResult\''
    ),
    "fit_hurdle_bcf": (
        '(observed: \'ObservedExperimentData\', *, pooling: "Literal[\'joint\', \'independent\']" = \'joint\', observed_copy: "Literal[\'view\', \'deep\', \'ref\']" = \'view\', calibration: \'object\' = None, seed: \'int\' = 0, **kwargs) -> \'HurdleBCFResult\''
    ),
    "compute_num_trees_tau": (
        "(n: 'int', d_tau: 'float' = 3.0, sigma_tau: 'float' = 0.5, "
        "coverage: 'float' = 0.9, floor: 'int' = 50, ceiling: 'int' = 400) -> 'int'"
    ),
}

# Per-canonical-module home for each underscore-prefixed helper (per
# bcf-public-api/spec.md "Underscore-prefixed helpers" requirement).
_POSTRENAME_CANONICAL_HELPERS: tuple[tuple[str, str], ...] = (
    ("_compute_basis", "pytyche.bcf.preprocess"),
    ("_preprocess_covariates", "pytyche.bcf.preprocess"),
    ("_fused_scatter_add", "pytyche.bcf.kernels"),
    ("_solve_gamma_prior", "pytyche.bcf.lml"),
    ("_log_marginal_leaves", "pytyche.bcf.lml"),
    ("_hurdle_sufficient_stats", "pytyche.bcf.lml"),
    ("_init_hurdle_forest", "pytyche.bcf.hurdle.proposals"),
    ("_hurdle_propose_grow", "pytyche.bcf.hurdle.proposals"),
    ("_hurdle_propose_prune", "pytyche.bcf.hurdle.proposals"),
    ("_propose_single_tree", "pytyche.bcf.hurdle.proposals"),
    ("_hurdle_step_forest", "pytyche.bcf.hurdle.step"),
)


def test_postrename_top_level_public_imports_resolve() -> None:
    """Every name from the verified D6 export list resolves via top-level pytyche.

    Anchors on `pytyche` (not the dead `pytyche.v2.gpu_bcf` orchestrator) per
    bcf-public-api/spec.md scenario "Top-level package imports succeed" and
    design D6's `__init__.py` shape. Updated for l2-power-user-api: new canonical
    result class names are the primary exports; legacy aliases are exercised in
    tests/test_bcf/test_result_type_renames.py.
    """
    from pytyche import (  # noqa: F401  # pyright: ignore[reportAttributeAccessIssue]
        PROFILES,
        TEMPLATES,
        AnalysisResult,
        BinaryBCFResult,
        CalibrationBundle,
        CalibrationRecord,
        CalibrationTruth,
        ClaimLevel,
        ComparisonResult,
        ContinuousBCFResult,
        Decision,
        DecisionThresholds,
        GPUBCFConfig,
        HurdleBCFResult,
        ObservedExperimentData,
        OracleConfig,
        RecommendationSummary,
        ScenarioScorecard,
        TargetingSimConfig,
        build_catalog,
        calibrate,
        compare_variants,
        compute_num_trees_tau,
        compute_scorecard,
        fit_binary_bcf,
        fit_continuous_bcf,
        fit_hurdle_bcf,
        generate,
        recommendation_summary,
        run_sequential_targeting,
    )


def test_postrename_top_level_callable_signatures() -> None:
    """Suffix-stripped callables retain their pre-rename signatures bit-for-bit.

    Anchored on top-level `pytyche` per the D6 export shape. Signatures are the
    same as `SIGNATURE_SNAPSHOTS`'s `_gpu`-suffixed entries — D5's strip is
    name-only, no parameter changes.
    """
    import pytyche

    mismatches: list[str] = []
    for name, expected in _POSTRENAME_SIGNATURE_SNAPSHOTS.items():
        f = getattr(pytyche, name)
        actual = str(inspect.signature(f))
        if actual != expected:
            mismatches.append(
                f"\n  {name}:\n    expected: {expected}\n    actual:   {actual}"
            )
    assert not mismatches, (
        "Post-rename suffix-stripped callable signature(s) drifted from "
        "change-start snapshot:" + "".join(mismatches)
    )


def test_postrename_gpubcf_config_field_inventory() -> None:
    """`GPUBCFConfig` keeps its frozen-dataclass field inventory at the top level.

    Same shape as the orchestrator-anchored test, anchored on `pytyche` instead.
    """
    import pytyche

    config_cls = pytyche.GPUBCFConfig
    dc_params = config_cls.__dataclass_params__
    assert dc_params.frozen is True, (
        "GPUBCFConfig must remain frozen=True per the bcf-public-api spec."
    )
    actual = [
        (f.name, str(f.type), repr(f.default))
        for f in dataclasses.fields(config_cls)
    ]
    assert actual == CONFIG_FIELDS_SNAPSHOT, (
        "GPUBCFConfig field inventory drifted from change-start snapshot."
    )


def test_per_leaf_gamma_default_and_construction() -> None:
    """`per_leaf_gamma` flag defaults to False and accepts True opt-in.

    Pinned by the gpu-hurdle-parallel-lml change: the new default routes the
    severity channel through the parallel-LML Normal-Normal path; `True` opts
    into the legacy per-leaf Normal-Gamma path with the multiplicative tau_hat
    update.
    """
    from pytyche.bcf.config import GPUBCFConfig

    default_cfg = GPUBCFConfig()
    assert default_cfg.per_leaf_gamma is False
    assert isinstance(default_cfg.per_leaf_gamma, bool)

    opt_in_cfg = GPUBCFConfig(per_leaf_gamma=True)
    assert opt_in_cfg.per_leaf_gamma is True

    field_map = {f.name: f for f in dataclasses.fields(GPUBCFConfig)}
    assert "per_leaf_gamma" in field_map
    assert str(field_map["per_leaf_gamma"].type) == "bool"


def test_postrename_result_dataclass_field_inventories() -> None:
    """All three result dataclasses match the V4 field inventory snapshots.

    Updated for l2-power-user-api (tasks 3a.8 + 3.2): checks the new canonical
    names (ContinuousBCFResult, BinaryBCFResult, HurdleBCFResult) with the
    new fields (observed, is_calibrated, calibration; pooling on HurdleBCFResult).

    The ``sigma2_samples`` property check stays here (Layer-0: it must remain a
    ``property`` computing the scalar inverse; the Layer-3 ``1/tau0`` identity is
    asserted on the actual K=2/K=3 fits in the Phase-6b end-to-end tests).
    """
    import pytyche

    assert set(RESULT_FIELDS_SNAPSHOTS_V4) == {
        "ContinuousBCFResult", "BinaryBCFResult", "HurdleBCFResult",
    }, "V4 snapshot must cover exactly the three renamed result classes."

    for cls_name, expected_fields in RESULT_FIELDS_SNAPSHOTS_V4.items():
        cls = getattr(pytyche, cls_name)
        dc_params = cls.__dataclass_params__
        assert dc_params.frozen is True, f"{cls_name} must remain frozen=True."

        actual = [
            (
                f.name,
                str(f.type),
                "<no_default>" if f.default is dataclasses.MISSING else repr(f.default),
            )
            for f in dataclasses.fields(cls)
        ]
        assert actual == expected_fields, (
            f"{cls_name} field inventory drifted from the V4 snapshot."
        )

    sigma2_descriptor = inspect.getattr_static(
        pytyche.HurdleBCFResult, "sigma2_samples"
    )
    assert isinstance(sigma2_descriptor, property)
    assert sigma2_descriptor.fget is not None
    src = inspect.getsource(sigma2_descriptor.fget)
    assert "tau0_samples" in src


def test_postrename_hurdle_result_field_inventory_matches_v4() -> None:
    """HurdleBCFResult field inventory matches the updated V4 snapshot.

    Per pytyche-l2-power-user-api spec: the hurdle dataclass carries the legacy
    fields AND the new per-arm fields AND the three new kw_only fields
    (observed, is_calibrated, calibration, pooling). Pinned against ``RESULT_FIELDS_SNAPSHOTS_V4``.
    """
    import pytyche

    # getattr (-> Any) avoids a pyright false-positive on __dataclass_params__.
    cls = getattr(pytyche, "HurdleBCFResult")  # noqa: B009
    assert cls.__dataclass_params__.frozen is True, (
        "HurdleBCFResult must remain frozen=True."
    )
    actual = [
        (
            f.name,
            str(f.type),
            "<no_default>" if f.default is dataclasses.MISSING else repr(f.default),
        )
        for f in dataclasses.fields(cls)
    ]
    assert actual == RESULT_FIELDS_SNAPSHOTS_V4["HurdleBCFResult"], (
        "HurdleBCFResult field inventory drifted from the updated V4 snapshot."
    )


def test_postrename_canonical_submodule_helpers_resolve() -> None:
    """Underscore helpers resolve at their canonical submodule paths (D2 + D6).

    Per bcf-public-api/spec.md scenario "Canonical submodule paths resolve".
    """
    import importlib

    missing: list[str] = []
    for sym, mod_path in _POSTRENAME_CANONICAL_HELPERS:
        try:
            mod = importlib.import_module(mod_path)
        except ImportError:
            missing.append(f"{mod_path} (module not importable)")
            continue
        if not hasattr(mod, sym):
            missing.append(f"{mod_path}.{sym} (attribute missing)")
    assert not missing, (
        "Canonical submodule paths missing expected helpers:\n  "
        + "\n  ".join(missing)
    )


def test_postrename_v2_namespace_is_gone() -> None:
    """`pytyche.v2.*` and the removed correction module MUST NOT be importable.

    Per bcf-public-api/spec.md scenario "Old namespace and removed module are
    gone": `pytyche.v2` was flattened, and `pytyche.bcf.hurdle.correction` was
    deleted by the multi-arm change (failed semiparametric-correction prototype).
    """
    with pytest.raises(ModuleNotFoundError):
        import pytyche.v2  # noqa: F401

    with pytest.raises(ModuleNotFoundError):
        import pytyche.bcf.hurdle.correction  # noqa: F401


def test_postrename_top_level_dunder_all_matches_d6() -> None:
    """`pytyche.__all__` matches the D6 export list (updated for l2-power-user-api).

    Every name in `__all__` MUST also be a real attribute on the `pytyche`
    module (no orphan entries pointing nowhere). Per design D6 + tasks 13.1/13.2.
    Updated for l2-power-user-api: new canonical result names required in __all__;
    legacy GPU-qualified names must also remain (backward compat).
    """
    import pytyche

    expected_in_all = {
        # FIT
        "fit_continuous_bcf", "fit_binary_bcf", "fit_hurdle_bcf",
        "GPUBCFConfig",
        # New canonical result class names (l2-power-user-api)
        "ContinuousBCFResult", "BinaryBCFResult", "HurdleBCFResult",
        # Legacy GPU-qualified aliases (deprecated, backward compat)
        "ContinuousGPUBCFResult", "BinaryGPUBCFResult", "JointGPUBCFResult",
        "compute_num_trees_tau",
        # COMPARE
        "compare_variants", "recommendation_summary", "DecisionThresholds",
        # GENERATE
        "generate", "TEMPLATES", "PROFILES", "build_catalog",
        # CALIBRATE
        "calibrate", "OracleConfig", "ScenarioScorecard", "compute_scorecard",
        # TARGET
        "run_sequential_targeting", "TargetingSimConfig",
        # CONTRACTS
        "ClaimLevel", "Decision", "ObservedExperimentData", "AnalysisResult",
        "CalibrationRecord", "CalibrationTruth", "CalibrationBundle",
        "ComparisonResult", "RecommendationSummary",
    }
    actual = set(pytyche.__all__)
    missing = expected_in_all - actual
    assert not missing, f"D6-required exports missing from __all__: {sorted(missing)}"
    # Removed by the multi-arm change (spec scenario "Top-level package imports
    # succeed (compute_channel_correction removed)").
    assert "compute_channel_correction" not in actual, (
        "compute_channel_correction was removed from the public surface by "
        "multi-arm-joint-hurdle-bcf and must not reappear in __all__."
    )
    # `DecisionSummary` and `CellRegretStats` are submodule-only by D6 design.
    assert "DecisionSummary" not in actual, (
        "DecisionSummary must NOT be in pytyche.__all__ — submodule-only per D6."
    )
    assert "CellRegretStats" not in actual, (
        "CellRegretStats must NOT be in pytyche.__all__ — submodule-only per D6."
    )
    # Every entry in __all__ must resolve as a module attribute.
    # Note: the deprecated GPU-qualified names are in __all__ but route through
    # __getattr__ — hasattr() is sufficient here (it calls __getattr__).
    orphan = [name for name in pytyche.__all__ if not hasattr(pytyche, name)]
    assert not orphan, f"`__all__` entries with no corresponding attribute: {orphan}"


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
    from pytyche.bcf.lml import _solve_gamma_prior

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
    from pytyche.bcf.config import compute_num_trees_tau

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
    for (n_prev, t_prev), (n_curr, t_curr) in zip(sorted_items, sorted_items[1:], strict=False):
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

    from pytyche.bcf.lml import _hurdle_sufficient_stats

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

    from pytyche.bcf.lml import _log_marginal_leaves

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


def test_log_marginal_hurdle_ratio_ng_matches_dual_lml() -> None:
    """`_log_marginal_hurdle_ratio_ng` equals the dual `_log_marginal_hurdle_tree_ng`.

    Pinned by the gpu-hurdle-parallel-lml change: the new ratio function fuses
    conv+sev sufficient stats into one scatter-add per tree state, so it must
    produce a value mathematically equivalent to::

        _log_marginal_hurdle_tree_ng(prop_li, ...) - _log_marginal_hurdle_tree_ng(old_li, ...)

    Tolerance `1e-4` (float32 ordering effects can introduce ~1e-5 drift on
    the difference of two large lml sums; behavioural lock).
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import (
        _log_marginal_hurdle_ratio_ng,
        _log_marginal_hurdle_tree_ng,
    )

    rng = np.random.default_rng(20260508)
    n = 64
    tree_size = 8

    # Synthetic forest: assign observations to leaves under two distinct
    # structures (current vs proposed). Use distinct distributions so the
    # ratio is non-trivial.
    old_li = jnp.asarray(rng.integers(0, tree_size, size=n), dtype=jnp.uint8)
    prop_li = jnp.asarray(rng.integers(0, tree_size, size=n), dtype=jnp.uint8)
    resid_conv = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    resid_sev = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) < 0.6, dtype=bool)
    basis = jnp.asarray(np.where(rng.random(n) < 0.5, -0.5, 0.5), dtype=jnp.float32)
    precision = jnp.asarray(np.exp(0.3 * rng.standard_normal(n)), dtype=jnp.float32)
    tau_conv = jnp.float32(0.05)
    a_tau = jnp.float32(2.5)
    b_tau = jnp.float32(1.7)
    kappa = jnp.float32(1.2)
    sev_weight = 1.0

    lml_old = _log_marginal_hurdle_tree_ng(
        old_li, resid_conv, resid_sev, conv_mask, basis,
        precision, tau_conv, a_tau, b_tau, kappa, tree_size, n, sev_weight,
    )
    lml_prop = _log_marginal_hurdle_tree_ng(
        prop_li, resid_conv, resid_sev, conv_mask, basis,
        precision, tau_conv, a_tau, b_tau, kappa, tree_size, n, sev_weight,
    )
    expected = float(lml_prop - lml_old)

    actual = float(_log_marginal_hurdle_ratio_ng(
        old_li, prop_li, resid_conv, resid_sev, conv_mask, basis,
        precision, tau_conv, a_tau, b_tau, kappa, tree_size, sev_weight,
    ))

    assert abs(actual - expected) < 1e-4, (
        f"_log_marginal_hurdle_ratio_ng ({actual!r}) disagrees with dual "
        f"_log_marginal_hurdle_tree_ng difference ({expected!r}); "
        f"diff={actual - expected!r}."
    )


def test_hurdle_move_log_lk_ratio_grow_matches_full_lml_diff() -> None:
    """`_hurdle_move_log_lk_ratio_grow` reproduces the per-channel lml diff for a known move.

    Construct a synthetic two-leaf split: ``move.node`` is a parent leaf in
    the current tree with all observations; in the proposed tree those
    observations split into ``move.left`` and ``move.right``. The O(1)
    move-aware ratio (using only counts at left/right/total + sum_hr at the
    same three leaves) must agree within `1e-4` with the full
    Normal-Normal lml diff computed via per-leaf scatter sums.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import (
        _hurdle_move_log_lk_ratio_grow,
        _hurdle_move_resids_and_counts,
        _hurdle_sufficient_stats,
        _log_marginal_leaves,
    )

    rng = np.random.default_rng(20260508)
    n = 80
    tree_size = 8
    move_node = 1
    move_left = 2
    move_right = 3

    # OLD tree: all observations at move.node.
    old_li = np.full(n, move_node, dtype=np.uint8)
    # PROPOSED tree: split into move_left vs move_right.
    prop_li = np.where(rng.random(n) < 0.45, move_left, move_right).astype(np.uint8)
    old_li_j = jnp.asarray(old_li)
    prop_li_j = jnp.asarray(prop_li)

    resid = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    basis = jnp.asarray(np.full(n, 0.5, dtype=np.float32))  # uniform-magnitude basis
    all_true = jnp.ones(n, dtype=bool)

    sigma2 = jnp.float32(1.0)
    tau_prior = jnp.float32(0.05)
    basis_sq = jnp.float32(0.25)  # 0.5²

    # Full per-leaf lml diff via scatter-add.
    sh_old, s2_old, sr_old, c_old = _hurdle_sufficient_stats(
        old_li_j, resid, all_true, basis, tree_size,
    )
    sh_prop, s2_prop, sr_prop, c_prop = _hurdle_sufficient_stats(
        prop_li_j, resid, all_true, basis, tree_size,
    )
    lml_old = float(jnp.sum(_log_marginal_leaves(sh_old, s2_old, sr_old, c_old, sigma2, tau_prior)))
    lml_prop = float(jnp.sum(_log_marginal_leaves(sh_prop, s2_prop, sr_prop, c_prop, sigma2, tau_prior)))
    expected_diff = lml_prop - lml_old

    # O(1) move-aware ratio. Uses li_deep = prop_li (post-grow, deeper).
    sum_hr_c, count_c, _, _ = _hurdle_move_resids_and_counts(
        prop_li_j, resid, jnp.zeros(n, jnp.float32), all_true, basis, tree_size,
    )
    L = jnp.int32(move_left)
    R = jnp.int32(move_right)
    log_lk_grow = float(_hurdle_move_log_lk_ratio_grow(
        sum_hr_c[L], sum_hr_c[R], sum_hr_c[L] + sum_hr_c[R],
        count_c[L], count_c[R], count_c[L] + count_c[R],
        sigma2, tau_prior, basis_sq,
    ))

    assert abs(log_lk_grow - expected_diff) < 1e-4, (
        f"O(1) move-grow lml ratio ({log_lk_grow!r}) disagrees with full "
        f"per-leaf lml diff ({expected_diff!r}); diff={log_lk_grow - expected_diff!r}."
    )


def test_precompute_likelihood_terms_hurdle_matches_inline_formula() -> None:
    """`_precompute_likelihood_terms_hurdle` reproduces the inline T/log_sqrt formulas.

    Pinned by tasks.md §6.1: the parallel-stage prelkv factors must equal
    what the per-tree sequential path would compute given the proposal
    structure and hyperparameters. Tolerance `1e-5` (pure arithmetic
    equivalence; no float-ordering noise expected).
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _precompute_likelihood_terms_hurdle

    rng = np.random.default_rng(20260509)
    num_trees = 5
    tree_size = 8

    count_conv = jnp.asarray(rng.integers(0, 30, size=(num_trees, tree_size)), dtype=jnp.float32)
    count_sev = jnp.asarray(rng.integers(0, 15, size=(num_trees, tree_size)), dtype=jnp.float32)
    moves_left = jnp.asarray(rng.integers(2, tree_size, size=num_trees), dtype=jnp.int32)
    moves_right = jnp.asarray(rng.integers(2, tree_size, size=num_trees), dtype=jnp.int32)

    tau_conv = jnp.float32(0.05)
    tau_sev = jnp.float32(0.10)
    sigma2_sev = jnp.float32(2.5)  # = 1/tau_0 for some tau_0
    basis_sq = jnp.float32(0.25)

    prelkv_conv, prelkv_sev = _precompute_likelihood_terms_hurdle(
        count_conv, count_sev, moves_left, moves_right,
        tau_conv, tau_sev, sigma2_sev, basis_sq,
    )

    for t in range(num_trees):
        L = int(moves_left[t])
        R = int(moves_right[t])
        # Conv channel (sigma2 = 1.0)
        cL = float(count_conv[t, L])
        cR = float(count_conv[t, R])
        sigma2 = 1.0
        T_L = sigma2 + cL * 0.25 * 0.05
        T_R = sigma2 + cR * 0.25 * 0.05
        T_T = sigma2 + (cL + cR) * 0.25 * 0.05
        log_sqrt = 0.5 * np.log(sigma2 * T_T / max(T_L * T_R, 1e-30))
        exp_factor = 0.05 / (2.0 * sigma2)

        assert abs(float(prelkv_conv.T_left[t]) - T_L) < 1e-5
        assert abs(float(prelkv_conv.T_right[t]) - T_R) < 1e-5
        assert abs(float(prelkv_conv.T_total[t]) - T_T) < 1e-5
        assert abs(float(prelkv_conv.log_sqrt_term[t]) - log_sqrt) < 1e-5
        assert abs(float(prelkv_conv.exp_factor) - exp_factor) < 1e-6

        # Sev channel (sigma2 = sigma2_sev)
        cL_s = float(count_sev[t, L])
        cR_s = float(count_sev[t, R])
        sigma2_s = 2.5
        T_L_s = sigma2_s + cL_s * 0.25 * 0.10
        T_R_s = sigma2_s + cR_s * 0.25 * 0.10
        T_T_s = sigma2_s + (cL_s + cR_s) * 0.25 * 0.10
        log_sqrt_s = 0.5 * np.log(sigma2_s * T_T_s / max(T_L_s * T_R_s, 1e-30))
        exp_factor_s = 0.10 / (2.0 * sigma2_s)

        assert abs(float(prelkv_sev.T_left[t]) - T_L_s) < 1e-5
        assert abs(float(prelkv_sev.T_right[t]) - T_R_s) < 1e-5
        assert abs(float(prelkv_sev.T_total[t]) - T_T_s) < 1e-5
        assert abs(float(prelkv_sev.log_sqrt_term[t]) - log_sqrt_s) < 1e-5
        assert abs(float(prelkv_sev.exp_factor) - exp_factor_s) < 1e-6


def test_precompute_leaf_terms_hurdle_deterministic_and_correct() -> None:
    """`_precompute_leaf_terms_hurdle` is deterministic and reproduces the per-leaf posterior.

    Pinned by tasks.md §6.2: same `(noise, count_trees, priors)` inputs produce
    bit-identical outputs; per-leaf factors satisfy
    ``new_leaf = mean_factor * sum_hr + centered_leaves`` matching the
    sequential body's posterior sample. Empty leaves get zero factors.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _precompute_leaf_terms_hurdle

    rng = np.random.default_rng(20260510)
    num_trees = 3
    tree_size = 8

    # Some leaves zero on purpose to exercise the populated-mask branch.
    count_conv_raw = rng.integers(0, 25, size=(num_trees, tree_size))
    count_conv_raw[0, 0] = 0  # explicit empty
    count_conv_raw[1, 4] = 0
    count_conv = jnp.asarray(count_conv_raw, dtype=jnp.float32)
    count_sev = jnp.asarray(
        rng.integers(0, 12, size=(num_trees, tree_size)), dtype=jnp.float32,
    )
    noise_alpha = jax.random.normal(jax.random.key(7), (num_trees, tree_size))
    noise_beta = jax.random.normal(jax.random.key(8), (num_trees, tree_size))

    tau_conv = jnp.float32(0.05)
    tau_sev = jnp.float32(0.10)
    sigma2_sev = jnp.float32(2.5)
    basis_sq = jnp.float32(0.25)

    prelf_alpha_a, prelf_beta_a = _precompute_leaf_terms_hurdle(
        count_conv, count_sev, tau_conv, tau_sev, sigma2_sev, basis_sq,
        noise_alpha, noise_beta,
    )
    # Determinism: same inputs → same outputs.
    prelf_alpha_b, prelf_beta_b = _precompute_leaf_terms_hurdle(
        count_conv, count_sev, tau_conv, tau_sev, sigma2_sev, basis_sq,
        noise_alpha, noise_beta,
    )
    np.testing.assert_array_equal(
        np.asarray(prelf_alpha_a.mean_factor),
        np.asarray(prelf_alpha_b.mean_factor),
    )
    np.testing.assert_array_equal(
        np.asarray(prelf_alpha_a.centered_leaves),
        np.asarray(prelf_alpha_b.centered_leaves),
    )

    # Empty leaves zero out.
    assert float(prelf_alpha_a.mean_factor[0, 0]) == 0.0
    assert float(prelf_alpha_a.centered_leaves[0, 0]) == 0.0
    assert float(prelf_alpha_a.mean_factor[1, 4]) == 0.0
    assert float(prelf_alpha_a.centered_leaves[1, 4]) == 0.0

    # Spot-check populated-leaf formula on conv channel (sigma2 = 1).
    for t, leaf in [(0, 1), (2, 5)]:
        c = float(count_conv[t, leaf])
        if c == 0:
            continue
        T = 1.0 + c * 0.25 * 0.05
        var_post = 1.0 * 0.05 / T
        expected_mf = 0.05 / T
        expected_cl = float(noise_alpha[t, leaf]) * np.sqrt(var_post)
        assert abs(float(prelf_alpha_a.mean_factor[t, leaf]) - expected_mf) < 1e-6
        assert abs(float(prelf_alpha_a.centered_leaves[t, leaf]) - expected_cl) < 1e-5


def test_log_marginal_hurdle_ratio_matches_inline_path() -> None:
    """`_log_marginal_hurdle_ratio` (prelkv-driven) matches the inline-formula reference.

    Verifies the spec'd ratio function (proposal.md:54-58, design.md:233-240)
    composes prelkv_conv and prelkv_sev into the same scalar log-ratio that
    the inline-arithmetic path produces.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import (
        _hurdle_move_log_lk_ratio_grow,
        _log_marginal_hurdle_ratio,
        _precompute_lk_one_channel,
    )

    rng = np.random.default_rng(20260511)
    sum_hr_c_L = jnp.float32(rng.standard_normal())
    sum_hr_c_R = jnp.float32(rng.standard_normal())
    sum_hr_c_T = sum_hr_c_L + sum_hr_c_R
    sum_hr_s_L = jnp.float32(rng.standard_normal())
    sum_hr_s_R = jnp.float32(rng.standard_normal())
    sum_hr_s_T = sum_hr_s_L + sum_hr_s_R

    count_c_L = jnp.float32(8.0)
    count_c_R = jnp.float32(11.0)
    count_s_L = jnp.float32(5.0)
    count_s_R = jnp.float32(7.0)

    sigma2_one = jnp.float32(1.0)
    sigma2_sev = jnp.float32(2.5)
    tau_conv = jnp.float32(0.05)
    tau_sev = jnp.float32(0.10)
    basis_sq = jnp.float32(0.25)

    prelkv_conv = _precompute_lk_one_channel(
        count_c_L, count_c_R, sigma2_one, tau_conv, basis_sq,
    )
    prelkv_sev = _precompute_lk_one_channel(
        count_s_L, count_s_R, sigma2_sev, tau_sev, basis_sq,
    )

    composed = float(_log_marginal_hurdle_ratio(
        sum_hr_c_L, sum_hr_c_R, sum_hr_c_T,
        sum_hr_s_L, sum_hr_s_R, sum_hr_s_T,
        prelkv_conv, prelkv_sev, sev_weight=1.0,
    ))

    # Reference: the inline-arithmetic ratio used by the existing per-tree body.
    inline_conv = float(_hurdle_move_log_lk_ratio_grow(
        sum_hr_c_L, sum_hr_c_R, sum_hr_c_T,
        count_c_L, count_c_R, count_c_L + count_c_R,
        sigma2_one, tau_conv, basis_sq,
    ))
    inline_sev = float(_hurdle_move_log_lk_ratio_grow(
        sum_hr_s_L, sum_hr_s_R, sum_hr_s_T,
        count_s_L, count_s_R, count_s_L + count_s_R,
        sigma2_sev, tau_sev, basis_sq,
    ))
    expected = inline_conv + inline_sev

    assert abs(composed - expected) < 1e-5, (
        f"prelkv-driven ratio {composed!r} disagrees with inline ratio {expected!r}; "
        f"diff={composed - expected!r}"
    )


def test_log_marginal_hurdle_ratio_ng_zero_when_structures_match() -> None:
    """`_log_marginal_hurdle_ratio_ng` returns zero when prop_li == old_li.

    Edge case: identity move. The lml(proposed) - lml(current) must be exactly
    zero when the leaf assignments are identical.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _log_marginal_hurdle_ratio_ng

    rng = np.random.default_rng(20260509)
    n = 50
    tree_size = 4
    li = jnp.asarray(rng.integers(0, tree_size, size=n), dtype=jnp.uint8)
    resid_conv = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    resid_sev = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) < 0.5, dtype=bool)
    basis = jnp.asarray(np.where(rng.random(n) < 0.5, -0.5, 0.5), dtype=jnp.float32)
    precision = jnp.ones(n, dtype=jnp.float32)

    actual = float(_log_marginal_hurdle_ratio_ng(
        li, li, resid_conv, resid_sev, conv_mask, basis, precision,
        jnp.float32(0.05), jnp.float32(2.0), jnp.float32(1.0), jnp.float32(1.0),
        tree_size, sev_weight=1.0,
    ))
    assert abs(actual) < 1e-5, (
        f"identity move should give zero log-ratio, got {actual!r}"
    )


def test_compute_basis_binary_arm_coding_k2() -> None:
    """`_compute_basis` maps K=2 arms to {-0.5, +0.5} and matches the pre-change snapshot.

    Preservation guard (passes before and after the multi-arm dispatch change).
    Locks two things:
    1. Shape, dtype, and value contract for K=2 inputs: result is (n,) float32
       with +0.5 where Z > 0.5 and -0.5 otherwise.
    2. Bit-identity against the pre-change baseline snapshot
       (tests/test_bcf/baselines/compute_basis_pre_k2.json), so any regression
       in the binary-arm path is caught even after the dispatch branch lands.

    Per multi-arm-joint-hurdle-bcf spec scenario
    "Binary-arm basis is unchanged (K=2 preservation)".
    """
    import json
    from pathlib import Path

    import numpy as np

    from pytyche.bcf.preprocess import _compute_basis

    # Small explicit array covering both arm values.
    Z = np.array([0, 1, 1, 0, 1], dtype=np.float32)
    result = _compute_basis(Z)

    # Shape and dtype.
    assert result.shape == (5,), (
        f"K=2 _compute_basis must return shape (n,), got {result.shape}"
    )
    assert result.dtype == np.float32, (
        f"K=2 _compute_basis must return float32, got {result.dtype}"
    )

    # Value contract: +0.5 where treated, -0.5 where control.
    np.testing.assert_array_equal(
        result,
        np.array([-0.5, 0.5, 0.5, -0.5, 0.5], dtype=np.float32),
        err_msg=(
            "K=2 _compute_basis must return -0.5 for control (Z==0) and "
            "+0.5 for treated (Z==1)."
        ),
    )

    # Bit-identity against the pre-change baseline snapshot.
    baseline_path = Path(__file__).parent / "baselines" / "compute_basis_pre_k2.json"
    with baseline_path.open() as fh:
        d = json.load(fh)
    Z_snap = np.array(d["Z"], dtype=np.float32)
    expected = np.array(d["basis"], dtype=np.float32)
    np.testing.assert_array_equal(
        _compute_basis(Z_snap),
        expected,
        err_msg=(
            "K=2 _compute_basis output must be bit-identical to the "
            "compute_basis_pre_k2.json snapshot."
        ),
    )


def test_compute_basis_reference_contrast_k3() -> None:
    """`_compute_basis` returns a (n, 2) reference-contrast matrix for K=3 arms.

    Must FAIL before the multi-arm dispatch is implemented (current code returns
    shape (n,) regardless of K).

    Contract for K=3:
    - result shape is (n, 2), dtype float32
    - column 0 encodes arm 1 vs control: +0.5 where Z==1, -0.5 where Z==0, 0 where Z==2
    - column 1 encodes arm 2 vs control: +0.5 where Z==2, -0.5 where Z==0, 0 where Z==1

    Per multi-arm-joint-hurdle-bcf spec scenario
    "Multi-arm reference-contrast coding (K=3)".
    """
    import numpy as np

    from pytyche.bcf.preprocess import _compute_basis

    # Explicit array containing all three arm values (control=0, arm1=1, arm2=2).
    Z = np.array([0, 1, 2, 1, 0, 2, 0, 1], dtype=np.float32)
    n = len(Z)  # 8

    result = _compute_basis(Z)

    # Shape: must be (n, K-1) = (8, 2) for K=3.
    assert result.shape == (n, 2), (
        f"K=3 _compute_basis must return shape ({n}, 2), got {result.shape}"
    )
    assert result.dtype == np.float32, (
        f"K=3 _compute_basis must return float32, got {result.dtype}"
    )

    # Column 0: arm 1 vs control reference contrast.
    expected_col0 = np.where(
        Z == 1, 0.5, np.where(Z == 0, -0.5, 0.0)
    ).astype(np.float32)
    np.testing.assert_array_equal(
        result[:, 0],
        expected_col0,
        err_msg=(
            "K=3 column 0 must be +0.5 where Z==1, -0.5 where Z==0, 0.0 where Z==2."
        ),
    )

    # Column 1: arm 2 vs control reference contrast.
    expected_col1 = np.where(
        Z == 2, 0.5, np.where(Z == 0, -0.5, 0.0)
    ).astype(np.float32)
    np.testing.assert_array_equal(
        result[:, 1],
        expected_col1,
        err_msg=(
            "K=3 column 1 must be +0.5 where Z==2, -0.5 where Z==0, 0.0 where Z==1."
        ),
    )


def test_compute_basis_stress_shape_k10() -> None:
    """`_compute_basis` returns a (n, 9) reference-contrast matrix for K=10 arms.

    Must FAIL before the multi-arm dispatch is implemented (current code returns
    shape (n,) regardless of K).

    Contract for K=10:
    - result shape is (n, 9), dtype float32
    - for each visitor v with Z[v] > 0: column Z[v]-1 is +0.5; all other columns are 0
    - for each visitor v with Z[v] == 0 (control): every column is -0.5

    Per multi-arm-joint-hurdle-bcf spec scenario
    "Multi-arm stress: K=10 shape and value contract".
    """
    import numpy as np

    from pytyche.bcf.preprocess import _compute_basis

    # Explicit array with at least one observation per arm 0–9 (20 observations).
    # Arm values 0..9 appear in order; repeat a few to make n > K.
    Z = np.array(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 3, 5, 7, 9, 2, 4, 6, 8],
        dtype=np.float32,
    )
    n = len(Z)  # 20
    K = 10

    result = _compute_basis(Z)

    # Shape: must be (n, K-1) = (20, 9).
    assert result.shape == (n, K - 1), (
        f"K=10 _compute_basis must return shape ({n}, {K - 1}), got {result.shape}"
    )
    assert result.dtype == np.float32, (
        f"K=10 _compute_basis must return float32, got {result.dtype}"
    )

    # Value contract, checked per-visitor.
    for v in range(n):
        arm = int(Z[v])
        if arm == 0:
            # Control: every column is -0.5.
            np.testing.assert_array_equal(
                result[v, :],
                np.full(K - 1, -0.5, dtype=np.float32),
                err_msg=(
                    f"K=10 visitor {v} (Z=0, control): all columns must be -0.5, "
                    f"got {result[v, :]}"
                ),
            )
        else:
            # Treated: column arm-1 is +0.5; all others are 0.
            expected_row = np.zeros(K - 1, dtype=np.float32)
            expected_row[arm - 1] = 0.5
            np.testing.assert_array_equal(
                result[v, :],
                expected_row,
                err_msg=(
                    f"K=10 visitor {v} (Z={arm}): column {arm - 1} must be +0.5 "
                    f"and all others 0, got {result[v, :]}"
                ),
            )


def test_hurdle_suff_stats_scalar_path_preserved_k2() -> None:
    """`_hurdle_resid_sums` (scalar path) is unperturbed by the multivariate extension.

    Preservation guard — passes before AND after the multi-arm extension lands.
    Calls the existing scalar `_hurdle_resid_sums` on a fully explicit K=2
    example (6 observations, 3 leaves, scalar basis in {-0.5, +0.5}) and asserts
    `sum_hr_conv` / `sum_hr_sev` match a numpy reference computed by an independent
    per-leaf loop.

    Hand-constructed inputs
    -----------------------
    n=6, tree_size=3.  leaf_indices=[0,1,2,0,1,2].
    basis (scalar): obs 0,2,4 → -0.5 (control); obs 1,3,5 → +0.5 (treated).
    resid_conv=[1,2,3,4,5,6] (all float32).
    resid_sev=[0.5,1.5,2.5,3.5,4.5,5.5] (all float32).
    conv_mask=[T,T,F,F,T,T].

    Per-leaf reference (computed inline, independent of the function under test):
      leaf 0 (obs 0,3): sum_hr_conv= (-0.5)*1 + 0.5*4 = 1.5
                         sum_hr_sev = T*(-0.5)*0.5 + F*0.5*3.5 = -0.25
      leaf 1 (obs 1,4): sum_hr_conv= 0.5*2 + (-0.5)*5 = -1.5
                         sum_hr_sev = T*0.5*1.5 + T*(-0.5)*4.5 = -1.5
      leaf 2 (obs 2,5): sum_hr_conv= (-0.5)*3 + 0.5*6 = 1.5
                         sum_hr_sev = F*(-0.5)*2.5 + T*0.5*5.5 = 2.75

    Per multi-arm-joint-hurdle-bcf spec scenario "Scalar path preservation guard (K=2)".
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _hurdle_resid_sums

    leaf_indices = jnp.array([0, 1, 2, 0, 1, 2], dtype=jnp.int32)
    basis = jnp.array([-0.5, 0.5, -0.5, 0.5, -0.5, 0.5], dtype=jnp.float32)
    resid_conv = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=jnp.float32)
    resid_sev = jnp.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], dtype=jnp.float32)
    conv_mask = jnp.array([True, True, False, False, True, True], dtype=bool)
    tree_size = 3

    sum_hr_conv, sum_hr_sev = _hurdle_resid_sums(
        leaf_indices, resid_conv, resid_sev, conv_mask, basis, tree_size,
    )

    # Reference: independent per-leaf numpy scatter (not via the function under test).
    leaf_idx_np = np.array([0, 1, 2, 0, 1, 2])
    basis_np = np.array([-0.5, 0.5, -0.5, 0.5, -0.5, 0.5], dtype=np.float32)
    rc_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
    rs_np = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], dtype=np.float32)
    mask_np = np.array([True, True, False, False, True, True])

    ref_conv = np.zeros(tree_size, dtype=np.float32)
    ref_sev = np.zeros(tree_size, dtype=np.float32)
    np.add.at(ref_conv, leaf_idx_np, basis_np * rc_np)
    np.add.at(ref_sev, leaf_idx_np, mask_np.astype(np.float32) * basis_np * rs_np)

    # Expected values derived from the hand calculation above.
    np.testing.assert_allclose(
        np.asarray(sum_hr_conv),
        ref_conv,
        atol=1e-5,
        err_msg=(
            "sum_hr_conv (scalar path) must equal the per-leaf basis·resid_conv sum; "
            "expected [1.5, -1.5, 1.5]."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(sum_hr_sev),
        ref_sev,
        atol=1e-5,
        err_msg=(
            "sum_hr_sev (scalar path) must equal the per-leaf mask·basis·resid_sev "
            "sum (converters only); expected [-0.25, -1.5, 2.75]."
        ),
    )


def test_hurdle_suff_stats_multivariate_k3() -> None:
    """`_hurdle_resid_sums_mv` returns correct per-leaf first- and second-order stats for K=3.

    Must FAIL before the multivariate function is implemented (AttributeError
    on import since `_hurdle_resid_sums_mv` does not yet exist in lml.py).

    Hand-constructed K=3 example
    ----------------------------
    n=9, tree_size=3, K-1=2.  Three observations per leaf, one per arm value.
    Basis rows:
      control (Z=0): (-0.5, -0.5)
      arm 1   (Z=1): ( 0.5,  0.0)
      arm 2   (Z=2): ( 0.0,  0.5)
    Leaf assignments and data:
      obs 0: leaf=0, basis=(-0.5,-0.5), resid_conv=1.0, resid_sev=0.5,  mask=True
      obs 1: leaf=0, basis=(+0.5, 0.0), resid_conv=2.0, resid_sev=1.0,  mask=True
      obs 2: leaf=0, basis=( 0.0,+0.5), resid_conv=3.0, resid_sev=2.0,  mask=False
      obs 3: leaf=1, basis=(-0.5,-0.5), resid_conv=2.0, resid_sev=1.5,  mask=False
      obs 4: leaf=1, basis=(+0.5, 0.0), resid_conv=1.0, resid_sev=0.5,  mask=True
      obs 5: leaf=1, basis=( 0.0,+0.5), resid_conv=4.0, resid_sev=3.0,  mask=True
      obs 6: leaf=2, basis=(-0.5,-0.5), resid_conv=3.0, resid_sev=2.5,  mask=True
      obs 7: leaf=2, basis=(+0.5, 0.0), resid_conv=5.0, resid_sev=4.0,  mask=False
      obs 8: leaf=2, basis=( 0.0,+0.5), resid_conv=2.0, resid_sev=1.0,  mask=True

    Shape contract:
      sum_hr_conv : (tree_size, 2)     first-order conv (all visitors)
      sum_hr_sev  : (tree_size, 2)     first-order sev  (converters only)
      sum_h2_conv : (tree_size, 2, 2)  second-order conv (all visitors)
      sum_h2_sev  : (tree_size, 2, 2)  second-order sev  (converters only)

    Key second-order invariant verified inline:
      Each leaf sees exactly one of each arm type, so sum_h2_conv[L] is the
      same for all three leaves:
        [[0.25+0.25, 0.25], [0.25, 0.25+0.25]] = [[0.5, 0.25],[0.25, 0.5]]
      The control row contributes 0.25 to ALL four entries (both diagonal and
      off-diagonal entries receive basis_i*basis_j = (-0.5)*(-0.5) = 0.25).
      An arm-1 row contributes 0.25 to [0,0] only; arm-2 row to [1,1] only.

    Per multi-arm-joint-hurdle-bcf spec scenario
    "Multivariate sufficient statistics — K=3 shape and value contract".
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _hurdle_resid_sums_mv  # does not exist yet → RED

    # ---- inputs ----
    leaf_indices = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=jnp.int32)
    basis = jnp.array(
        [
            [-0.5, -0.5],  # obs 0: control
            [ 0.5,  0.0],  # obs 1: arm 1
            [ 0.0,  0.5],  # obs 2: arm 2
            [-0.5, -0.5],  # obs 3: control
            [ 0.5,  0.0],  # obs 4: arm 1
            [ 0.0,  0.5],  # obs 5: arm 2
            [-0.5, -0.5],  # obs 6: control
            [ 0.5,  0.0],  # obs 7: arm 1
            [ 0.0,  0.5],  # obs 8: arm 2
        ],
        dtype=jnp.float32,
    )
    resid_conv = jnp.array([1.0, 2.0, 3.0, 2.0, 1.0, 4.0, 3.0, 5.0, 2.0], dtype=jnp.float32)
    resid_sev  = jnp.array([0.5, 1.0, 2.0, 1.5, 0.5, 3.0, 2.5, 4.0, 1.0], dtype=jnp.float32)
    conv_mask  = jnp.array([True, True, False, False, True, True, True, False, True], dtype=bool)
    tree_size = 3

    sum_hr_conv, sum_hr_sev, sum_h2_conv, sum_h2_sev = _hurdle_resid_sums_mv(
        leaf_indices, resid_conv, resid_sev, conv_mask, basis, tree_size,
    )

    # ---- shape contract ----
    assert sum_hr_conv.shape == (tree_size, 2), (
        f"sum_hr_conv must have shape (tree_size, 2) = (3, 2), got {sum_hr_conv.shape}"
    )
    assert sum_hr_sev.shape == (tree_size, 2), (
        f"sum_hr_sev must have shape (tree_size, 2) = (3, 2), got {sum_hr_sev.shape}"
    )
    assert sum_h2_conv.shape == (tree_size, 2, 2), (
        f"sum_h2_conv must have shape (tree_size, 2, 2) = (3, 2, 2), got {sum_h2_conv.shape}"
    )
    assert sum_h2_sev.shape == (tree_size, 2, 2), (
        f"sum_h2_sev must have shape (tree_size, 2, 2) = (3, 2, 2), got {sum_h2_sev.shape}"
    )

    # ---- independent numpy reference (per-leaf loop, not re-deriving the fn) ----
    leaf_idx_np = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    basis_np = np.array(basis, dtype=np.float32)  # (9, 2)
    rc_np = np.array(resid_conv, dtype=np.float32)
    rs_np = np.array(resid_sev, dtype=np.float32)
    mask_np = np.array([True, True, False, False, True, True, True, False, True])

    ref_hr_conv = np.zeros((tree_size, 2), dtype=np.float32)
    ref_hr_sev  = np.zeros((tree_size, 2), dtype=np.float32)
    ref_h2_conv = np.zeros((tree_size, 2, 2), dtype=np.float32)
    ref_h2_sev  = np.zeros((tree_size, 2, 2), dtype=np.float32)

    for v in range(len(leaf_idx_np)):
        L = leaf_idx_np[v]
        b = basis_np[v]        # (2,)
        ref_hr_conv[L] += b * rc_np[v]
        ref_h2_conv[L] += np.outer(b, b)
        if mask_np[v]:
            ref_hr_sev[L] += b * rs_np[v]
            ref_h2_sev[L] += np.outer(b, b)

    np.testing.assert_allclose(
        np.asarray(sum_hr_conv),
        ref_hr_conv,
        atol=1e-5,
        err_msg=(
            "sum_hr_conv must equal per-leaf Σ basis_v * resid_conv_v (all visitors). "
            "Expected leaf 0: [0.5, 1.0], leaf 1: [-0.5, 1.0], leaf 2: [1.0, -0.5]."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(sum_hr_sev),
        ref_hr_sev,
        atol=1e-5,
        err_msg=(
            "sum_hr_sev must equal per-leaf Σ conv_mask_v * basis_v * resid_sev_v "
            "(converters only). "
            "Expected leaf 0: [0.25, -0.25], leaf 1: [0.25, 1.5], leaf 2: [-1.25, -0.75]."
        ),
    )

    # Second-order: all three leaves see one control + one arm1 + one arm2 obs,
    # so sum_h2_conv must equal [[0.5, 0.25],[0.25, 0.5]] for every leaf.
    np.testing.assert_allclose(
        np.asarray(sum_h2_conv),
        ref_h2_conv,
        atol=1e-5,
        err_msg=(
            "sum_h2_conv must equal per-leaf Σ outer(basis_v, basis_v) (all visitors). "
            "All three leaves see one control + one arm-1 + one arm-2 observation:\n"
            "  control row (-0.5,-0.5) contributes 0.25 to ALL four 2×2 entries "
            "(off-diagonals included, since (-0.5)×(-0.5)=0.25);\n"
            "  arm-1 row (0.5,0.0) contributes 0.25 to entry [0,0] only;\n"
            "  arm-2 row (0.0,0.5) contributes 0.25 to entry [1,1] only.\n"
            "Expected sum_h2_conv[L] = [[0.5,0.25],[0.25,0.5]] for every leaf L."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(sum_h2_sev),
        ref_h2_sev,
        atol=1e-5,
        err_msg=(
            "sum_h2_sev must equal per-leaf Σ conv_mask_v * outer(basis_v, basis_v) "
            "(converters only). Masks differ per leaf so sev matrices vary."
        ),
    )

    # Inline spot-check of the documented off-diagonal invariant for sum_h2_conv:
    # In every leaf the control row contributes outer((-0.5,-0.5),(-0.5,-0.5)),
    # which populates ALL four entries with 0.25 (diagonals AND off-diagonals).
    for L in range(tree_size):
        h2 = np.asarray(sum_h2_conv[L])
        assert h2[0, 1] == pytest.approx(0.25, abs=1e-5), (
            f"sum_h2_conv[{L}][0,1] must be 0.25 (off-diagonal from control row), "
            f"got {h2[0,1]!r}."
        )
        assert h2[1, 0] == pytest.approx(0.25, abs=1e-5), (
            f"sum_h2_conv[{L}][1,0] must be 0.25 (off-diagonal from control row), "
            f"got {h2[1,0]!r}."
        )


def test_hurdle_suff_stats_multivariate_linearity() -> None:
    """`_hurdle_resid_sums_mv` first-order stats scale linearly in basis; second-order quadratically.

    Must FAIL before the multivariate function is implemented (AttributeError
    on import since `_hurdle_resid_sums_mv` does not yet exist in lml.py).

    Uses the same K=3 hand-constructed example as `test_hurdle_suff_stats_multivariate_k3`:
    9 observations across 3 leaves with a (9,2) basis, residuals, and converter mask.
    The basis is scaled by alpha=3.0; residuals and mask are held fixed.

    Asserts:
      sum_hr_*(alpha·basis)   ≈ alpha   * sum_hr_*(basis)    (linear in basis)
      sum_h2_*(alpha·basis)   ≈ alpha²  * sum_h2_*(basis)    (quadratic in basis)

    This mirrors the scalar-path linearity test (`test_hurdle_sufficient_stats_basis_linearity`)
    but extended to the multivariate case and verifies both channels independently.

    Per multi-arm-joint-hurdle-bcf spec scenario
    "Multivariate sufficient statistics — basis-linearity invariant (K=3)".
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _hurdle_resid_sums_mv  # does not exist yet → RED

    leaf_indices = jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=jnp.int32)
    basis = jnp.array(
        [
            [-0.5, -0.5],
            [ 0.5,  0.0],
            [ 0.0,  0.5],
            [-0.5, -0.5],
            [ 0.5,  0.0],
            [ 0.0,  0.5],
            [-0.5, -0.5],
            [ 0.5,  0.0],
            [ 0.0,  0.5],
        ],
        dtype=jnp.float32,
    )
    resid_conv = jnp.array([1.0, 2.0, 3.0, 2.0, 1.0, 4.0, 3.0, 5.0, 2.0], dtype=jnp.float32)
    resid_sev  = jnp.array([0.5, 1.0, 2.0, 1.5, 0.5, 3.0, 2.5, 4.0, 1.0], dtype=jnp.float32)
    conv_mask  = jnp.array([True, True, False, False, True, True, True, False, True], dtype=bool)
    tree_size = 3
    alpha = jnp.float32(3.0)

    hr_conv_1, hr_sev_1, h2_conv_1, h2_sev_1 = _hurdle_resid_sums_mv(
        leaf_indices, resid_conv, resid_sev, conv_mask, basis, tree_size,
    )
    hr_conv_a, hr_sev_a, h2_conv_a, h2_sev_a = _hurdle_resid_sums_mv(
        leaf_indices, resid_conv, resid_sev, conv_mask, alpha * basis, tree_size,
    )

    # First-order stats scale linearly with basis (alpha × basis → alpha × sum_hr).
    np.testing.assert_allclose(
        np.asarray(hr_conv_a),
        float(alpha) * np.asarray(hr_conv_1),
        atol=1e-5,
        err_msg=(
            "sum_hr_conv must scale linearly in basis: alpha·basis must produce "
            "alpha·sum_hr_conv element-wise (all-visitor conv channel)."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(hr_sev_a),
        float(alpha) * np.asarray(hr_sev_1),
        atol=1e-5,
        err_msg=(
            "sum_hr_sev must scale linearly in basis: alpha·basis must produce "
            "alpha·sum_hr_sev element-wise (converter-only sev channel)."
        ),
    )

    # Second-order stats scale quadratically with basis (alpha · basis → alpha² · sum_h2).
    np.testing.assert_allclose(
        np.asarray(h2_conv_a),
        float(alpha) ** 2 * np.asarray(h2_conv_1),
        atol=1e-5,
        err_msg=(
            "sum_h2_conv must scale quadratically in basis: alpha·basis must produce "
            "alpha²·sum_h2_conv element-wise (all-visitor outer-product matrix, "
            "conv channel). outer(alpha·b, alpha·b) = alpha² · outer(b, b)."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(h2_sev_a),
        float(alpha) ** 2 * np.asarray(h2_sev_1),
        atol=1e-5,
        err_msg=(
            "sum_h2_sev must scale quadratically in basis: alpha·basis must produce "
            "alpha²·sum_h2_sev element-wise (converter-only outer-product matrix, "
            "sev channel)."
        ),
    )


def test_log_marginal_leaves_mv_reduces_to_scalar_at_k2() -> None:
    """`_log_marginal_leaves_mv` matches the scalar `_log_marginal_leaves` at K-1=1.

    Must FAIL before `_log_marginal_leaves_mv` is implemented (ImportError /
    AttributeError since the function does not yet exist in lml.py).

    The multivariate Normal-Normal log-marginal must reduce exactly to the
    scalar form when K-1=1.  The scalar `_log_marginal_leaves` is the oracle
    (already in lml.py; never been modified since its original commit).

    At K-1=1:
      P = sum_h2[...,0,0] / sigma2 + 1/tau_prior  (scalar precision)
      b = sum_hr[...,0] / sigma2
      lml_mv = -0.5*log(det(P)) - 0.5*(K-1)*log(tau_prior)
               - 0.5*sum_r2/sigma2 + 0.5*b^T P^{-1} b
               - 0.5*count*log(2*pi*sigma2)
             = -0.5*log(P) - 0.5*log(tau_prior)
               - sum_r2/(2*sigma2) + sum_hr[0]^2/(2*sigma2^2*P)
               - count/2*log(2*pi*sigma2)

    The scalar formula uses  -0.5*log(P*tau)  which equals
    -0.5*log(P) - 0.5*log(tau) — bit-identical to the MV formula at K-1=1.

    Batch of L=6 leaves; one leaf has count=0 to exercise the zero-guard.

    Per multi-arm-joint-hurdle-bcf change, batch 5a spec.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import (  # does not exist yet → RED
        _log_marginal_leaves,
        _log_marginal_leaves_mv,
    )

    rng = np.random.default_rng(20260609_01)
    L = 6

    # Positive sum_h2 scalars (one per leaf) reshaped as (L, 1, 1).
    sum_h2_raw = rng.uniform(0.5, 3.0, size=L).astype(np.float32)
    sum_h2_mv = jnp.asarray(sum_h2_raw[:, None, None])       # (L, 1, 1)

    sum_hr_raw = rng.standard_normal(L).astype(np.float32)
    sum_hr_mv = jnp.asarray(sum_hr_raw[:, None])              # (L, 1)

    # Ensure sum_r2 > sum_hr^2/sum_h2 so the residual SSE is non-negative.
    sum_r2 = jnp.asarray(
        (sum_hr_raw ** 2 / sum_h2_raw + rng.uniform(0.1, 1.0, size=L)).astype(np.float32)
    )

    # One zero-count leaf (index 3) to exercise the zero-guard path.
    count_raw = rng.integers(1, 15, size=L).astype(np.float32)
    count_raw[3] = 0.0
    count = jnp.asarray(count_raw)

    sigma2 = jnp.float32(1.0)
    tau_prior = jnp.float32(0.05)

    mv_result = _log_marginal_leaves_mv(sum_hr_mv, sum_h2_mv, sum_r2, count, sigma2, tau_prior)
    scalar_result = _log_marginal_leaves(
        jnp.asarray(sum_hr_raw),
        jnp.asarray(sum_h2_raw),
        sum_r2,
        count,
        sigma2,
        tau_prior,
    )

    assert mv_result.shape == (L,), (
        f"_log_marginal_leaves_mv must return shape ({L},) for L leaves at K-1=1, "
        f"got {mv_result.shape}"
    )

    np.testing.assert_allclose(
        np.asarray(mv_result),
        np.asarray(scalar_result),
        atol=1e-5,
        err_msg=(
            "_log_marginal_leaves_mv at K-1=1 must match scalar _log_marginal_leaves "
            "element-wise within 1e-5; the two formulas are algebraically identical."
        ),
    )

    # Zero-count leaf must return exactly 0.0 (not NaN, not a non-zero value).
    assert float(mv_result[3]) == 0.0, (
        f"_log_marginal_leaves_mv must return exactly 0.0 for a zero-count leaf, "
        f"got {float(mv_result[3])!r}"
    )


@pytest.mark.parametrize("sigma2_value", [1.0, 0.37])
def test_log_marginal_leaves_mv_matches_handcrafted_k3(sigma2_value: float) -> None:
    """`_log_marginal_leaves_mv` matches the hand-computed closed form for one K=3 leaf.

    Must FAIL before `_log_marginal_leaves_mv` is implemented.

    Parameterized over sigma2 ∈ {1.0, 0.37}: the non-unit case pins the error-scale
    division (the severity channel runs with sigma2_sev = 1/tau_0 ≠ 1, and a
    mis-scaled sum_h2/sigma2 or sum_hr/sigma2 term is invisible at sigma2 = 1).

    The closed form for one leaf (K-1=2):
        P    = sum_h2 / sigma2 + (1/tau_prior) * I_2         (2x2 precision matrix)
        b    = sum_hr / sigma2                                (2-vector)
        lml  = -0.5*logdet(P) - 0.5*(K-1)*log(tau_prior)
               - 0.5*sum_r2/sigma2 + 0.5 * b^T P^{-1} b
               - 0.5*count*log(2*pi*sigma2)

    sum_h2 is constructed as the sum of outer products of three contrast rows
    (control (-0.5,-0.5), arm1 (0.5,0), arm2 (0,0.5)) so it resembles a
    realistic leaf matrix:
        H = outer((-0.5,-0.5),(-0.5,-0.5)) + outer((0.5,0),(0.5,0))
            + outer((0,0.5),(0,0.5))
          = [[0.5, 0.25],[0.25, 0.5]]

    The reference is computed with plain NumPy so it is fully independent of
    the JAX implementation.

    Per multi-arm-joint-hurdle-bcf change, batch 5a spec.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _log_marginal_leaves_mv  # does not exist yet → RED

    # sum_h2: the K=3 leaf Gram matrix from one control + one arm1 + one arm2 obs.
    control = np.array([-0.5, -0.5], dtype=np.float32)
    arm1    = np.array([ 0.5,  0.0], dtype=np.float32)
    arm2    = np.array([ 0.0,  0.5], dtype=np.float32)
    sum_h2_np = (
        np.outer(control, control)
        + np.outer(arm1, arm1)
        + np.outer(arm2, arm2)
    ).astype(np.float32)   # [[0.5, 0.25],[0.25, 0.5]]

    sum_hr_np = np.array([0.75, -0.25], dtype=np.float32)
    sum_r2_np = np.float32(4.5)
    count_np  = np.float32(3.0)
    sigma2_v  = np.float32(sigma2_value)
    tau_v     = np.float32(0.05)

    # JAX inputs: add batch dim (1,) for the single-leaf case.
    sum_h2_j = jnp.asarray(sum_h2_np)[None]   # (1, 2, 2)
    sum_hr_j = jnp.asarray(sum_hr_np)[None]   # (1, 2)
    sum_r2_j = jnp.asarray([sum_r2_np])       # (1,)
    count_j  = jnp.asarray([count_np])        # (1,)

    mv_result = _log_marginal_leaves_mv(
        sum_hr_j, sum_h2_j, sum_r2_j, count_j,
        jnp.float32(sigma2_v), jnp.float32(tau_v),
    )

    assert mv_result.shape == (1,), (
        f"_log_marginal_leaves_mv must return shape (1,) for a single leaf, "
        f"got {mv_result.shape}"
    )

    # Independent numpy reference using the documented closed form.
    K_minus_1 = 2
    P = sum_h2_np / float(sigma2_v) + (1.0 / float(tau_v)) * np.eye(K_minus_1, dtype=np.float32)
    b = sum_hr_np / float(sigma2_v)
    sign, logdet_P = np.linalg.slogdet(P)
    assert sign > 0, "precision matrix P must be positive definite"
    log_det_term  = -0.5 * logdet_P - 0.5 * K_minus_1 * np.log(float(tau_v))
    data_fit_term = (-0.5 * float(sum_r2_np) / float(sigma2_v)
                     + 0.5 * float(b @ np.linalg.solve(P, b)))
    normalizer    = -0.5 * float(count_np) * np.log(2.0 * np.pi * float(sigma2_v))
    expected = float(log_det_term + data_fit_term + normalizer)

    assert abs(float(mv_result[0]) - expected) < 1e-5, (
        f"_log_marginal_leaves_mv at K=3 ({float(mv_result[0])!r}) disagrees with "
        f"independent numpy closed form ({expected!r}); "
        f"diff={float(mv_result[0]) - expected!r}"
    )


@pytest.mark.parametrize("sigma2_value", [1.0, 0.37])
def test_mv_leaf_draw_recovers_conjugate_mean_and_covariance(sigma2_value: float) -> None:
    """`_mv_leaf_draw` returns the conjugate posterior mean at zero noise, and P^{-1} covariance.

    Must FAIL before `_mv_leaf_draw` is implemented.

    Parameterized over sigma2 ∈ {1.0, 0.37}: the non-unit case pins the error-scale
    division in both the precision (sum_h2/sigma2) and the mean (sum_hr/sigma2) —
    a severity-channel scaling bug (sigma2_sev = 1/tau_0) is invisible at sigma2 = 1.

    The conjugate posterior for a multivariate Normal-Normal leaf is:
        P    = sum_h2 / sigma2 + (1/tau_prior) * I_{K-1}
        mean = P^{-1} @ (sum_hr / sigma2)
        draw = mean + L^{-T} @ noise   where  L = chol(P) (lower triangular)

    so  cov(draw) = L^{-T} L^{-1} = P^{-1}.

    Test structure (K=3, K-1=2):
    1. noise = zeros(2): draw must equal the numpy conjugate mean within 1e-5.
    2. Unit-vector noises e_0, e_1: form the matrix S with columns
       (draw_e_i - mean); S @ S.T must equal np.linalg.inv(P) within 1e-4,
       must be symmetric (allclose(M, M.T)), and positive-definite (all
       np.linalg.eigvalsh > 0).
    3. K-1=1 sub-case: scalar inputs (1,1) sum_h2, (1,) sum_hr, (1,) noise;
       draw must match mean + noise/sqrt(sum_h2/sigma2 + 1/tau_prior) within 1e-5.

    Per multi-arm-joint-hurdle-bcf change, batch 5a spec.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import _mv_leaf_draw  # does not exist yet → RED

    rng = np.random.default_rng(20260609_02)

    # K=3 (K-1=2) setup.
    control = np.array([-0.5, -0.5], dtype=np.float32)
    arm1    = np.array([ 0.5,  0.0], dtype=np.float32)
    arm2    = np.array([ 0.0,  0.5], dtype=np.float32)
    sum_h2_np = (
        np.outer(control, control) * 5
        + np.outer(arm1, arm1) * 7
        + np.outer(arm2, arm2) * 6
    ).astype(np.float32)   # weighted sum to make a non-trivial SPD matrix

    sum_hr_np = np.array([1.3, -0.4], dtype=np.float32)
    sigma2_v  = np.float32(sigma2_value)
    tau_v     = np.float32(0.05)

    sum_h2_j = jnp.asarray(sum_h2_np)
    sum_hr_j = jnp.asarray(sum_hr_np)

    # 1. Zero-noise draw == conjugate mean.
    zero_noise = jnp.zeros(2, dtype=jnp.float32)
    draw_zero = _mv_leaf_draw(sum_hr_j, sum_h2_j, jnp.float32(sigma2_v), jnp.float32(tau_v), zero_noise)

    K_minus_1 = 2
    P = sum_h2_np / float(sigma2_v) + (1.0 / float(tau_v)) * np.eye(K_minus_1, dtype=np.float32)
    mean_np = np.linalg.solve(P, sum_hr_np / float(sigma2_v))

    assert draw_zero.shape == (K_minus_1,), (
        f"_mv_leaf_draw must return shape ({K_minus_1},), got {draw_zero.shape}"
    )
    np.testing.assert_allclose(
        np.asarray(draw_zero),
        mean_np,
        atol=1e-5,
        err_msg=(
            "_mv_leaf_draw with noise=zeros must equal the conjugate posterior mean "
            "P^{-1} @ (sum_hr / sigma2) within 1e-5."
        ),
    )

    # 2. Unit-vector noises → check implied covariance equals P^{-1}.
    e0 = jnp.array([1.0, 0.0], dtype=jnp.float32)
    e1 = jnp.array([0.0, 1.0], dtype=jnp.float32)
    col0 = np.asarray(_mv_leaf_draw(sum_hr_j, sum_h2_j, jnp.float32(sigma2_v), jnp.float32(tau_v), e0)) - mean_np
    col1 = np.asarray(_mv_leaf_draw(sum_hr_j, sum_h2_j, jnp.float32(sigma2_v), jnp.float32(tau_v), e1)) - mean_np

    S = np.column_stack([col0, col1])   # (2, 2)
    cov_implied = S @ S.T               # (2, 2)

    P_inv = np.linalg.inv(P)

    np.testing.assert_allclose(
        cov_implied,
        P_inv,
        atol=1e-4,
        err_msg=(
            "Column-wise draw deviations S must satisfy S@S.T = P^{-1} within 1e-4. "
            "L^{-T} e_i are the columns of L^{-T}, and L^{-T}L^{-1} = P^{-1}."
        ),
    )

    # Must be symmetric.
    np.testing.assert_allclose(
        cov_implied,
        cov_implied.T,
        atol=1e-7,
        err_msg="Implied covariance S@S.T must be symmetric.",
    )

    # Must be positive-definite.
    eigvals = np.linalg.eigvalsh(cov_implied)
    assert np.all(eigvals > 0), (
        f"Implied covariance S@S.T must be positive-definite; eigenvalues={eigvals!r}"
    )

    # 3. K-1=1 scalar sub-case.
    sum_h2_1d = jnp.asarray([[float(rng.uniform(0.5, 3.0))]], dtype=jnp.float32)  # (1,1)
    sum_hr_1d = jnp.asarray([float(rng.standard_normal())], dtype=jnp.float32)    # (1,)
    noise_1d  = jnp.asarray([float(rng.standard_normal())], dtype=jnp.float32)    # (1,)

    draw_1d = _mv_leaf_draw(sum_hr_1d, sum_h2_1d, jnp.float32(sigma2_v), jnp.float32(tau_v), noise_1d)

    scalar_prec = float(sum_h2_1d[0, 0]) / float(sigma2_v) + 1.0 / float(tau_v)
    expected_1d = float(sum_hr_1d[0]) / float(sigma2_v) / scalar_prec + float(noise_1d[0]) / np.sqrt(scalar_prec)

    assert draw_1d.shape == (1,), (
        f"_mv_leaf_draw at K-1=1 must return shape (1,), got {draw_1d.shape}"
    )
    assert abs(float(draw_1d[0]) - expected_1d) < 1e-5, (
        f"_mv_leaf_draw at K-1=1 ({float(draw_1d[0])!r}) must match "
        f"mean + noise/sqrt(P) ({expected_1d!r}) within 1e-5; "
        f"diff={float(draw_1d[0]) - expected_1d!r}"
    )


@pytest.mark.parametrize("sigma2_value", [1.0, 0.37])
def test_mv_log_lk_ratio_grow_reduces_to_scalar_at_k2(sigma2_value: float) -> None:
    """`_mv_log_lk_ratio_grow` matches the scalar `_hurdle_move_log_lk_ratio_grow` at K-1=1.

    Must FAIL before `_mv_log_lk_ratio_grow` is implemented.

    Parameterized over sigma2 ∈ {1.0, 0.37}: at K-1=1 the scalar oracle takes the
    same sigma2, so the non-unit case pins the MV formula's error-scale handling
    directly against the validated scalar path.

    At K-1=1, with sum_h2 = count * 0.25 as (1,1) matrices, the multivariate
    formula must reproduce the scalar `_hurdle_move_log_lk_ratio_grow` exactly.

    Using M = tau_prior * sum_h2 + sigma2 * I_{K-1}:
      logdet_diff = 0.5*(logdet(M_total) - logdet(M_left) - logdet(M_right))
                   + 0.5*(K-1)*log(sigma2)
      datafit_diff = 0.5*(tau_prior/sigma2)*(hr_L^T M_L^{-1} hr_L
                                             + hr_R^T M_R^{-1} hr_R
                                             - hr_T^T M_T^{-1} hr_T)

    At K-1=1 this is algebraically equivalent to the scalar formula in
    `_hurdle_move_log_lk_ratio_grow` with basis_sq=0.25.

    Per multi-arm-joint-hurdle-bcf change, batch 5a spec.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import (
        _hurdle_move_log_lk_ratio_grow,
        _mv_log_lk_ratio_grow,  # does not exist yet → RED
    )

    rng = np.random.default_rng(20260609_03)

    count_left  = int(rng.integers(5, 20))
    count_right = int(rng.integers(5, 20))

    # Scalar sum_hr values drawn at random.
    sum_hr_left_scalar  = float(rng.standard_normal())
    sum_hr_right_scalar = float(rng.standard_normal())

    # sum_h2 = count * 0.25 (uniform ±0.5 basis squared), shaped as (1,1).
    sum_h2_left  = jnp.asarray([[count_left  * 0.25]], dtype=jnp.float32)
    sum_h2_right = jnp.asarray([[count_right * 0.25]], dtype=jnp.float32)

    sum_hr_left  = jnp.asarray([sum_hr_left_scalar],  dtype=jnp.float32)  # (1,)
    sum_hr_right = jnp.asarray([sum_hr_right_scalar], dtype=jnp.float32)  # (1,)

    sigma2     = jnp.float32(sigma2_value)
    tau_prior  = jnp.float32(0.05)

    mv_ratio = float(_mv_log_lk_ratio_grow(
        sum_hr_left, sum_h2_left,
        sum_hr_right, sum_h2_right,
        sigma2, tau_prior,
    ))

    # Reference: the existing scalar oracle.
    sum_hr_total_scalar = sum_hr_left_scalar + sum_hr_right_scalar
    count_total = count_left + count_right
    scalar_ratio = float(_hurdle_move_log_lk_ratio_grow(
        jnp.float32(sum_hr_left_scalar),
        jnp.float32(sum_hr_right_scalar),
        jnp.float32(sum_hr_total_scalar),
        jnp.float32(count_left),
        jnp.float32(count_right),
        jnp.float32(count_total),
        sigma2,
        tau_prior,
        jnp.float32(0.25),  # basis_sq = 0.25 for ±0.5 basis
    ))

    assert abs(mv_ratio - scalar_ratio) < 1e-4, (
        f"_mv_log_lk_ratio_grow at K-1=1 ({mv_ratio!r}) must match the scalar "
        f"_hurdle_move_log_lk_ratio_grow ({scalar_ratio!r}) within 1e-4; "
        f"diff={mv_ratio - scalar_ratio!r}"
    )


@pytest.mark.parametrize("sigma2_value", [1.0, 0.37])
def test_mv_log_lk_ratio_grow_matches_full_mv_lml_diff(sigma2_value: float) -> None:
    """`_mv_log_lk_ratio_grow` equals the full `_log_marginal_leaves_mv` diff for a known split.

    Must FAIL before either `_mv_log_lk_ratio_grow` or `_log_marginal_leaves_mv` is
    implemented.

    Parameterized over sigma2 ∈ {1.0, 0.37}: the non-unit case verifies the
    derivation's sigma2 terms (the 0.5·(K−1)·log σ² logdet correction and the
    τ/σ² datafit scale) against the full lml difference, not just at σ² = 1.

    This is the K=3 multivariate analogue of
    `test_hurdle_move_log_lk_ratio_grow_matches_full_lml_diff`.

    Setup: n=80 observations, tree_size=8, move_node=1, move_left=2, move_right=3.
    OLD tree: all observations land at move_node (leaf 1).
    PROP tree: observations split 45/55 between move_left and move_right.

    Basis is a (n, 2) reference-contrast matrix (K=3 coding):
      arm 0 (control): (-0.5, -0.5)
      arm 1:           ( 0.5,  0.0)
      arm 2:           ( 0.0,  0.5)

    The O(1) ratio is:
        _mv_log_lk_ratio_grow(sum_hr_conv[L], sum_h2_conv[L],
                              sum_hr_conv[R], sum_h2_conv[R],
                              sigma2=1.0, tau_prior=0.05)
    where L=move_left, R=move_right are read from the PROP scatter.

    The full diff is:
        sum(_log_marginal_leaves_mv(prop_leaves)) - sum(_log_marginal_leaves_mv(old_leaves))
    summed over all tree leaves (only three have non-zero count; the rest cancel).

    Both must agree within 1e-4 (float32 precision on sums of ~80 scatter values).

    The sum_r2 and count per leaf are scattered independently with plain jnp.zeros.at.

    Per multi-arm-joint-hurdle-bcf change, batch 5a spec.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.lml import (
        _hurdle_resid_sums_mv,
        _log_marginal_leaves_mv,  # does not exist yet → RED
        _mv_log_lk_ratio_grow,  # does not exist yet → RED
    )

    rng = np.random.default_rng(20260609_04)
    n = 80
    tree_size = 8
    move_node  = 1
    move_left  = 2
    move_right = 3

    # OLD tree: all observations at move_node.
    old_li = jnp.full(n, move_node, dtype=jnp.int32)

    # PROP tree: ~45% go left, rest go right.
    prop_arr = np.where(rng.random(n) < 0.45, move_left, move_right).astype(np.int32)
    prop_li  = jnp.asarray(prop_arr)

    # K=3 (K-1=2) reference-contrast basis: arm values in {0,1,2} cycling.
    arm_values = (np.arange(n) % 3).astype(np.int32)
    basis_np = np.zeros((n, 2), dtype=np.float32)
    basis_np[arm_values == 0] = [-0.5, -0.5]
    basis_np[arm_values == 1] = [ 0.5,  0.0]
    basis_np[arm_values == 2] = [ 0.0,  0.5]
    basis_j = jnp.asarray(basis_np)

    resid_np = rng.standard_normal(n).astype(np.float32)
    resid_j  = jnp.asarray(resid_np)

    all_true = jnp.ones(n, dtype=bool)
    zeros_n  = jnp.zeros(n, dtype=jnp.float32)
    sigma2     = jnp.float32(sigma2_value)
    tau_prior  = jnp.float32(0.05)

    # Scatter sum_hr and sum_h2 for OLD tree using _hurdle_resid_sums_mv.
    # Use resid_j as resid_conv; zeros as resid_sev (we only need conv channel here).
    sum_hr_old, _, sum_h2_old, _ = _hurdle_resid_sums_mv(
        old_li, resid_j, zeros_n, all_true, basis_j, tree_size,
    )

    # Scatter sum_hr and sum_h2 for PROP tree.
    sum_hr_prop, _, sum_h2_prop, _ = _hurdle_resid_sums_mv(
        prop_li, resid_j, zeros_n, all_true, basis_j, tree_size,
    )

    # Scatter sum_r2 = sum of residuals^2 per leaf, count = obs per leaf.
    resid_sq_j = resid_j ** 2

    sum_r2_old = jnp.zeros(tree_size).at[old_li].add(resid_sq_j)
    count_old  = jnp.zeros(tree_size).at[old_li].add(1.0)

    sum_r2_prop = jnp.zeros(tree_size).at[prop_li].add(resid_sq_j)
    count_prop  = jnp.zeros(tree_size).at[prop_li].add(1.0)

    # Full per-leaf lml diff.
    lml_old  = float(jnp.sum(_log_marginal_leaves_mv(sum_hr_old,  sum_h2_old,  sum_r2_old,  count_old,  sigma2, tau_prior)))
    lml_prop = float(jnp.sum(_log_marginal_leaves_mv(sum_hr_prop, sum_h2_prop, sum_r2_prop, count_prop, sigma2, tau_prior)))
    expected_diff = lml_prop - lml_old

    # O(1) move-aware ratio (reads left/right leaf stats from PROP scatter).
    L = move_left
    R = move_right
    mv_ratio = float(_mv_log_lk_ratio_grow(
        sum_hr_prop[L], sum_h2_prop[L],
        sum_hr_prop[R], sum_h2_prop[R],
        sigma2, tau_prior,
    ))

    assert abs(mv_ratio - expected_diff) < 1e-4, (
        f"O(1) _mv_log_lk_ratio_grow ({mv_ratio!r}) must agree with the full "
        f"_log_marginal_leaves_mv difference ({expected_diff!r}) within 1e-4; "
        f"diff={mv_ratio - expected_diff!r}. "
        "This validates the ratio derivation: sum_r2/count*log(2pi*sigma2) terms "
        "cancel in the split diff, leaving only the logdet and datafit terms."
    )


# ============== Layer 1 continued: _hurdle_step_forest MV dispatch (batch 5b) ==============
# These tests cover the `basis.ndim == 2` (K>=3 multi-arm) dispatch branch of
# `_hurdle_step_forest` added in multi-arm-joint-hurdle-bcf batch 5b.
#
# Test 1 (`test_hurdle_step_forest_scalar_dispatch_preserved_1d_basis`) is a
# GUARD test that must pass both before and after the MV branch is implemented —
# it pins that the existing scalar (basis.ndim==1) path is untouched.
#
# Tests 2-4 are RED tests: they fail before the MV branch is implemented because
# the current function body does not handle `basis.ndim==2` (shape crash / wrong
# alpha/beta shapes).
#
# ALL tests run CPU-only (JAX_PLATFORMS=cpu).  No `@pytest.mark.gpu`.


def _build_mv_step_inputs(
    rng: np.random.Generator,
    n: int = 200,
    p: int = 4,
    num_trees: int = 8,
    max_depth: int = 4,
    num_cuts: int = 32,
    tau_0: float = 1.0,
) -> dict:
    """Build a minimal set of inputs for one `_hurdle_step_forest` call with a
    K=3 (2-D, (n, 2)) basis matrix and `(num_trees, tree_size, 2)` alpha/beta
    trees.

    This is an analogue of `_step_inputs()` in `test_topology.py` (lines 385-459),
    written independently so this file does not couple to test_topology's fixture.

    The ONLY deltas vs the scalar `_step_inputs`:
    - ``basis``: ``(n, 2)`` reference-contrast matrix built from K=3 arm assignment.
    - ``alpha_trees`` / ``beta_trees``: ``(num_trees, tree_size, 2)`` float32 zeros.
    - ``per_leaf_gamma=False`` (always for the MV path).

    All other args (var/split trees, leaf_indices, X_binned, residuals, conv_mask,
    tau_*, p_nonterminal, n) are identical in structure to the scalar setup.
    """
    import jax
    import jax.numpy as jnp

    from pytyche.bcf.hurdle.proposals import _init_hurdle_forest
    from pytyche.bcf.preprocess import _compute_basis

    p_local = p
    X_binned = jnp.asarray(rng.integers(0, num_cuts, size=(p_local, n)), dtype=jnp.uint8)
    max_split = jnp.asarray(np.full(p_local, num_cuts, dtype=np.uint8))

    z_init = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) > 0.5)

    # K=3 arm assignment: ensure all three arms are present.
    Z_arms = np.concatenate([np.arange(3), rng.integers(0, 3, n - 3)]).astype(int)
    rng.shuffle(Z_arms)
    basis = jnp.asarray(_compute_basis(Z_arms))  # (n, 2) float32

    # Forest init via bartz scaffolding.
    state = _init_hurdle_forest(
        X_binned, max_split, np.asarray(z_init), n, num_trees,
        alpha=0.95, beta=2.0, leaf_prior_inv=float(num_trees),
        max_depth=max_depth,
    )
    var_trees = state.forest.var_tree
    split_trees = state.forest.split_tree
    tree_size = 2 ** max_depth
    # MV alpha/beta: trailing K-1=2 axis.
    alpha_trees = jnp.zeros((num_trees, tree_size, 2), jnp.float32)
    beta_trees = jnp.zeros((num_trees, tree_size, 2), jnp.float32)
    gamma_trees = jnp.ones((num_trees, tree_size), jnp.float32)
    leaf_indices = state.forest.leaf_indices.astype(jnp.uint8)
    p_nonterminal = state.forest.p_nonterminal

    return {
        "key": jax.random.key(20260609_05),
        "var_trees": var_trees,
        "split_trees": split_trees,
        "alpha_trees": alpha_trees,
        "beta_trees": beta_trees,
        "gamma_trees": gamma_trees,
        "leaf_indices_all": leaf_indices,
        "X_binned": X_binned,
        "max_split": max_split,
        "resid_conv": z_init,
        "resid_sev": jnp.asarray(rng.standard_normal(n), dtype=jnp.float32),
        "conv_mask": conv_mask,
        "basis": basis,
        "tau_hat": jnp.ones(n, jnp.float32),
        "tau_0": jnp.float32(tau_0),
        "tau_conv": jnp.float32(1.0 / num_trees),
        "tau_sev": jnp.float32(1.0 / num_trees),
        "a_gamma": jnp.float32(1.0),
        "b_gamma": jnp.float32(1.0),
        "a_tau": jnp.float32(1.0),
        "b_tau": jnp.float32(1.0),
        "kappa": jnp.float32(1.0),
        "p_nonterminal": p_nonterminal,
        "n": n,
        "num_trees": num_trees,
        "tree_size": tree_size,
    }


def test_hurdle_step_forest_scalar_dispatch_preserved_1d_basis() -> None:
    """GUARD: `_hurdle_step_forest` with a 1-D (scalar) basis returns scalar-shaped leaves.

    This test must pass both BEFORE and AFTER the MV dispatch branch is added (batch 5b).
    It pins that introducing the `basis.ndim==2` MV path leaves the `basis.ndim==1`
    scalar path byte-shape-identical to the pre-5b code.

    Setup mirrors `_step_inputs()` in test_topology.py: n=200, num_trees=8,
    max_depth=4, basis is a `(n,)` float32 array drawn from {-0.5, +0.5},
    alpha_trees / beta_trees are `(num_trees, tree_size)` zeros (NO trailing axis).
    `per_leaf_gamma=False` (the current default NN path).

    Assertions:
    - Return is an 8-tuple.
    - `new_alpha_trees.shape == (num_trees, tree_size)` — no trailing K-1 axis.
    - `new_beta_trees.shape == (num_trees, tree_size)`.
    - Calling twice with the same PRNG key gives `jnp.array_equal` outputs
      (determinism of the scalar NN path).

    Per multi-arm-joint-hurdle-bcf change, batch 5b spec.
    """
    import jax
    import jax.numpy as jnp

    from pytyche.bcf.hurdle.proposals import _init_hurdle_forest
    from pytyche.bcf.hurdle.step import _hurdle_step_forest

    rng = np.random.default_rng(20260609_51)
    n = 200
    p = 4
    num_trees = 8
    max_depth = 4
    num_cuts = 32

    X_binned = jnp.asarray(rng.integers(0, num_cuts, size=(p, n)), dtype=jnp.uint8)
    max_split = jnp.asarray(np.full(p, num_cuts, dtype=np.uint8))
    z_init = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    # 1-D scalar basis (binary ±0.5 treatment coding).
    basis_1d = jnp.asarray(rng.choice([-0.5, 0.5], size=n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) > 0.5)

    state = _init_hurdle_forest(
        X_binned, max_split, np.asarray(z_init), n, num_trees,
        alpha=0.95, beta=2.0, leaf_prior_inv=float(num_trees),
        max_depth=max_depth,
    )
    var_trees = state.forest.var_tree
    split_trees = state.forest.split_tree
    tree_size = 2 ** max_depth
    # Scalar alpha/beta: NO trailing axis.
    alpha_trees = jnp.zeros((num_trees, tree_size), jnp.float32)
    beta_trees = jnp.zeros((num_trees, tree_size), jnp.float32)
    gamma_trees = jnp.ones((num_trees, tree_size), jnp.float32)
    leaf_indices = state.forest.leaf_indices.astype(jnp.uint8)
    p_nonterminal = state.forest.p_nonterminal

    key = jax.random.key(20260609_51)
    common_args = (
        key,
        var_trees, split_trees,
        alpha_trees, beta_trees, gamma_trees,
        leaf_indices,
        X_binned, max_split,
        z_init,
        jnp.asarray(rng.standard_normal(n), dtype=jnp.float32),
        conv_mask,
        basis_1d,
        jnp.ones(n, jnp.float32),   # tau_hat
        jnp.float32(1.0),            # tau_0
        jnp.float32(1.0 / num_trees),  # tau_conv
        jnp.float32(1.0 / num_trees),  # tau_sev
        jnp.float32(1.0),            # a_gamma
        jnp.float32(1.0),            # b_gamma
        jnp.float32(1.0),            # a_tau
        jnp.float32(1.0),            # b_tau
        jnp.float32(1.0),            # kappa
        p_nonterminal,
        n,
    )
    kwargs = {
        "min_samples_leaf": jnp.int32(5),
        "freeze_gamma": False,
        "sev_weight": 1.0,
        "per_leaf_gamma": False,
    }

    result1 = _hurdle_step_forest(*common_args, **kwargs)
    result2 = _hurdle_step_forest(*common_args, **kwargs)

    assert isinstance(result1, tuple) and len(result1) == 8, (
        f"_hurdle_step_forest must return an 8-tuple; got {type(result1)} len={len(result1)}"
    )
    new_alpha_trees = result1[2]
    new_beta_trees = result1[3]

    assert new_alpha_trees.shape == (num_trees, tree_size), (
        f"Scalar (1-D basis) path must produce alpha_trees shape {(num_trees, tree_size)!r}; "
        f"got {new_alpha_trees.shape!r}. The basis.ndim==1 dispatch must be shape-identical "
        "to the pre-5b scalar path."
    )
    assert new_beta_trees.shape == (num_trees, tree_size), (
        f"Scalar (1-D basis) path must produce beta_trees shape {(num_trees, tree_size)!r}; "
        f"got {new_beta_trees.shape!r}."
    )
    # Determinism: same key → same outputs.
    for i, (a, b) in enumerate(zip(result1, result2, strict=False)):
        assert jnp.array_equal(a, b), (
            f"Scalar path must be deterministic: output tuple element {i} differs "
            "between two calls with the same PRNG key."
        )


def test_hurdle_step_forest_mv_output_shapes_and_finite_k3() -> None:
    """RED: `_hurdle_step_forest` with a 2-D (K=3) basis returns MV-shaped leaves.

    Must FAIL before the `basis.ndim==2` MV dispatch branch is implemented (batch 5b).

    The MV dispatch branch routes to a new multivariate Normal-Normal body where the
    tau leaves carry a trailing K-1=2 axis: `alpha_trees` / `beta_trees` have shape
    `(num_trees, tree_size, 2)`.

    Setup: K=3 arm assignment, `(n, 2)` basis from `_compute_basis`, `(num_trees,
    tree_size, 2)` alpha/beta zeros, `per_leaf_gamma=False`.

    Assertions:
    - Return is an 8-tuple.
    - `new_alpha_trees.shape == (num_trees, tree_size, 2)`.
    - `new_beta_trees.shape == (num_trees, tree_size, 2)`.
    - `new_leaf_indices.shape == (num_trees, n)`.
    - `jnp.all(jnp.isfinite(new_alpha_trees))` (no NaN/Inf from Cholesky/solve).
    - `jnp.all(jnp.isfinite(new_beta_trees))`.
    - Determinism: two calls with the same PRNG key give identical outputs.

    Per multi-arm-joint-hurdle-bcf change, batch 5b spec.
    """
    import jax.numpy as jnp

    from pytyche.bcf.hurdle.step import _hurdle_step_forest

    rng = np.random.default_rng(20260609_52)
    inp = _build_mv_step_inputs(rng)

    common_args = (
        inp["key"],
        inp["var_trees"], inp["split_trees"],
        inp["alpha_trees"], inp["beta_trees"], inp["gamma_trees"],
        inp["leaf_indices_all"],
        inp["X_binned"], inp["max_split"],
        inp["resid_conv"], inp["resid_sev"], inp["conv_mask"],
        inp["basis"],
        inp["tau_hat"],
        inp["tau_0"], inp["tau_conv"], inp["tau_sev"],
        inp["a_gamma"], inp["b_gamma"],
        inp["a_tau"], inp["b_tau"],
        inp["kappa"],
        inp["p_nonterminal"],
        inp["n"],
    )
    kwargs = {
        "min_samples_leaf": jnp.int32(5),
        "freeze_gamma": False,
        "sev_weight": 1.0,
        "per_leaf_gamma": False,
    }

    result1 = _hurdle_step_forest(*common_args, **kwargs)
    result2 = _hurdle_step_forest(*common_args, **kwargs)

    num_trees = inp["num_trees"]
    tree_size = inp["tree_size"]
    n = inp["n"]

    assert isinstance(result1, tuple) and len(result1) == 8, (
        f"_hurdle_step_forest must return an 8-tuple; got len={len(result1)}"
    )
    new_alpha_trees = result1[2]
    new_beta_trees = result1[3]
    new_leaf_indices = result1[5]

    assert new_alpha_trees.shape == (num_trees, tree_size, 2), (
        f"MV (K=3) path must produce alpha_trees shape {(num_trees, tree_size, 2)!r}; "
        f"got {new_alpha_trees.shape!r}. The basis.ndim==2 dispatch must produce a "
        "trailing K-1=2 axis on alpha_trees."
    )
    assert new_beta_trees.shape == (num_trees, tree_size, 2), (
        f"MV (K=3) path must produce beta_trees shape {(num_trees, tree_size, 2)!r}; "
        f"got {new_beta_trees.shape!r}."
    )
    assert new_leaf_indices.shape == (num_trees, n), (
        f"new_leaf_indices must have shape {(num_trees, n)!r}; got {new_leaf_indices.shape!r}."
    )
    assert bool(jnp.all(jnp.isfinite(new_alpha_trees))), (
        "new_alpha_trees must be fully finite (no NaN/Inf from Cholesky/solve in MV leaf draw)."
    )
    assert bool(jnp.all(jnp.isfinite(new_beta_trees))), (
        "new_beta_trees must be fully finite (no NaN/Inf from Cholesky/solve in MV leaf draw)."
    )
    # Determinism: identical key -> identical outputs. The MV leaf draw routes
    # through jnp.linalg (Cholesky/solve) in `_mv_leaf_draw`; multithreaded CPU
    # BLAS has non-associative reduction order, giving ~1-ULP (float32) run-to-run
    # jitter on the leaf-value arrays. Structural/integer outputs (var/split trees,
    # leaf_indices, accept mask) must stay bit-exact; the float leaf arrays are
    # asserted deterministic to float32 tolerance. (The scalar path is pure
    # arithmetic and stays bit-exact -- see the scalar-dispatch preservation test.)
    for i, (a, b) in enumerate(zip(result1, result2, strict=False)):
        a_np, b_np = np.asarray(a), np.asarray(b)
        if np.issubdtype(a_np.dtype, np.floating):
            assert np.allclose(a_np, b_np, rtol=1e-5, atol=1e-6), (
                f"MV step element {i} not deterministic within tol: max|diff|="
                f"{np.abs(a_np.astype(np.float64) - b_np.astype(np.float64)).max():.2e}"
            )
        else:
            assert np.array_equal(a_np, b_np), (
                f"MV step structural element {i} (dtype {a_np.dtype}) must be "
                "bit-exact between two same-key calls."
            )


def test_hurdle_step_forest_mv_empty_leaves_are_zero_k3() -> None:
    """RED: MV path zeros leaf vectors of leaves never reached by the structure.

    Must FAIL before the `basis.ndim==2` MV dispatch branch is implemented (batch 5b).

    The MV body must zero-out leaf vectors for leaves with no observations, matching
    the scalar NN path's `jnp.where(count > 0, ..., 0.0)` semantics generalized to
    `(K-1,)` vectors. The robust, scalar-consistent observable for this is a
    forced-stump forest: with `min_samples_leaf = n + 1` every grow proposal is
    rejected, so each tree stays a stump (all visitors at root, heap index 1) and the
    move-aware path only ever touches the root (1) and its two proposed children
    (heap indices 2, 3 — the deep `leaf_indices_deep` the scatter keys off, exactly
    as the scalar fast path does). Therefore EVERY leaf with heap index >= 4 (and the
    unused index 0) is never assigned an observation under any structure and MUST have
    an exactly-zero `(2,)` alpha AND beta vector.

    We deliberately do NOT assert leaves 2 and 3 are zero: the move-aware path
    scatters into and samples the deeper proposed children even when the grow is
    rejected, leaving dead-but-nonzero values there — that mirrors the scalar fast
    path. Only never-reached leaves (idx 0 and idx >= 4) are required to be zero.

    Per multi-arm-joint-hurdle-bcf change, batch 5b spec.
    """
    import jax.numpy as jnp

    from pytyche.bcf.hurdle.step import _hurdle_step_forest

    rng = np.random.default_rng(20260609_53)
    inp = _build_mv_step_inputs(rng)
    n = inp["n"]

    result = _hurdle_step_forest(
        inp["key"],
        inp["var_trees"], inp["split_trees"],
        inp["alpha_trees"], inp["beta_trees"], inp["gamma_trees"],
        inp["leaf_indices_all"],
        inp["X_binned"], inp["max_split"],
        inp["resid_conv"], inp["resid_sev"], inp["conv_mask"],
        inp["basis"],
        inp["tau_hat"],
        inp["tau_0"], inp["tau_conv"], inp["tau_sev"],
        inp["a_gamma"], inp["b_gamma"],
        inp["a_tau"], inp["b_tau"],
        inp["kappa"],
        inp["p_nonterminal"],
        n,
        # Force every grow to be rejected → forest stays a stump (all visitors at root).
        min_samples_leaf=jnp.int32(n + 1),
        freeze_gamma=False,
        sev_weight=1.0,
        per_leaf_gamma=False,
    )

    new_alpha_trees = result[2]   # (num_trees, tree_size, 2)
    new_beta_trees = result[3]    # (num_trees, tree_size, 2)

    num_trees = inp["num_trees"]
    tree_size = inp["tree_size"]

    alpha_np = np.array(new_alpha_trees)
    beta_np = np.array(new_beta_trees)

    # Leaves never reached by a single-level grow of the root: heap index 0 (unused)
    # and every index >= 4. These must be exactly zero across all trees.
    for t in range(num_trees):
        for leaf in range(tree_size):
            if leaf == 0 or leaf >= 4:
                assert np.all(alpha_np[t, leaf] == 0.0), (
                    f"Tree {t}, never-reached leaf {leaf}: alpha vector must be exactly "
                    f"zero; got {alpha_np[t, leaf]!r}. Empty leaves must be zeroed by the "
                    "MV body (matches scalar `where(count>0, ..., 0)`)."
                )
                assert np.all(beta_np[t, leaf] == 0.0), (
                    f"Tree {t}, never-reached leaf {leaf}: beta vector must be exactly "
                    f"zero; got {beta_np[t, leaf]!r}."
                )

    # Sanity: the root leaf (heap index 1) is occupied by all visitors → nonzero draw.
    assert np.any(alpha_np[:, 1] != 0.0), (
        "Root leaf (index 1) holds all visitors on the forced stump; its alpha draw "
        "must not be all-zero across trees."
    )


def test_hurdle_step_forest_mv_recovers_posterior_mean_on_stump_k3() -> None:
    """RED: MV leaf draw recovers the conjugate posterior mean on a forced-stump forest.

    Must FAIL before the `basis.ndim==2` MV dispatch branch is implemented (batch 5b).

    This test verifies that the MV leaf draw is wired correctly (spec item 5.7)
    via a Monte-Carlo average over 150 distinct PRNG keys. It uses a SINGLE tree
    (`num_trees=1`): with one tree there is no inter-tree backfit cascade, so the
    tree sees the full residuals and its root-leaf draw is exactly the full-data
    conjugate posterior. (With `num_trees>1` the additive-tree sweep backfits
    residuals between trees within a single sweep — tree 0 sees full residuals,
    tree 1 sees `resid - alpha_0·basis`, etc. — so the per-tree average shrinks
    far below the single-tree posterior mean. Multi-tree backfit behavior is
    covered by the shape/finiteness tests above and the Phase-10 K=3 fingerprint;
    this test isolates the leaf-draw posterior recovery.) By forcing
    `min_samples_leaf = n + 1`, every grow proposal is rejected, so all n visitors
    stay at the root leaf (heap index 1) and the forest stays a stump. Under this
    setup the posterior mean has a closed-form reference (`tau_conv = 1/num_trees
    = 1.0`):

    Conversion (alpha) channel — sigma2_conv = 1.0:
        sum_hr_conv = sum_v basis_v * resid_conv_v   (K-1=2 vector, all visitors)
        sum_h2_conv = sum_v outer(basis_v, basis_v)  (2x2 matrix)
        P_conv = sum_h2_conv / 1.0 + (1/tau_conv) * I_2
        mean_conv = solve(P_conv, sum_hr_conv / 1.0)

    Severity (beta) channel — sigma2_sev = 1/tau_0:
        sum_hr_sev = sum_{v: conv_mask_v} basis_v * resid_sev_v
        sum_h2_sev = sum_{v: conv_mask_v} outer(basis_v, basis_v)
        P_sev = sum_h2_sev / sigma2_sev + (1/tau_sev) * I_2
        mean_sev = solve(P_sev, sum_hr_sev / sigma2_sev)

    The MC average of the root-leaf alpha vector over 150 keys AND num_trees trees
    must be within 0.05 of mean_conv; similarly for beta and mean_sev.

    This is a statistical (Monte-Carlo) test: tolerance 0.05 is chosen to be
    reliable over 150 × num_trees = 1200 independent draws. Use 150 keys (not 200)
    to keep CPU wall-clock under ~60 s; this count is noted here so the implementer
    can adjust if needed.

    Per multi-arm-joint-hurdle-bcf change, batch 5b spec.
    """
    import jax
    import jax.numpy as jnp

    from pytyche.bcf.hurdle.step import _hurdle_step_forest

    rng = np.random.default_rng(20260609_54)
    n = 200
    num_trees = 1  # single tree: no inter-tree backfit, so the root draw is the full-data posterior
    # tau_0 = 2.7 (sigma2_sev = 1/2.7 ≈ 0.37, non-unit) so the severity channel's
    # error-scale wiring through the in-scan MV body is actually pinned — at
    # tau_0 = 1.0 a dropped sigma2_sev factor is invisible.
    inp = _build_mv_step_inputs(rng, n=n, num_trees=num_trees, tau_0=2.7)

    basis_np = np.array(inp["basis"])          # (n, 2)
    resid_conv_np = np.array(inp["resid_conv"])  # (n,)
    resid_sev_np = np.array(inp["resid_sev"])    # (n,)
    conv_mask_np = np.array(inp["conv_mask"])    # (n,) bool

    # ---- Reference posterior mean (NumPy) ----
    # Conversion channel: all visitors.
    sum_hr_conv_ref = np.einsum("vi,v->i", basis_np, resid_conv_np)   # (2,)
    sum_h2_conv_ref = np.einsum("vi,vj->ij", basis_np, basis_np)      # (2,2)
    tau_conv_f = float(inp["tau_conv"])
    sigma2_conv = 1.0
    P_conv = sum_h2_conv_ref / sigma2_conv + (1.0 / tau_conv_f) * np.eye(2)
    mean_conv_ref = np.linalg.solve(P_conv, sum_hr_conv_ref / sigma2_conv)  # (2,)

    # Severity channel: converters only.
    mask_f = conv_mask_np.astype(np.float32)
    sum_hr_sev_ref = np.einsum("vi,v->i", basis_np * mask_f[:, None], resid_sev_np)  # (2,)
    sum_h2_sev_ref = np.einsum("vi,vj->ij", basis_np * mask_f[:, None], basis_np)   # (2,2)
    tau_0_f = float(inp["tau_0"])
    tau_sev_f = float(inp["tau_sev"])
    sigma2_sev = 1.0 / max(tau_0_f, 1e-10)
    P_sev = sum_h2_sev_ref / sigma2_sev + (1.0 / tau_sev_f) * np.eye(2)
    mean_sev_ref = np.linalg.solve(P_sev, sum_hr_sev_ref / sigma2_sev)  # (2,)

    # ---- Monte-Carlo: vmap over 150 keys, all with stump-only forest ----
    n_mc = 150
    mc_keys = jax.random.split(jax.random.key(20260609_54), n_mc)

    # Force stump by setting min_samples_leaf > n so every grow is rejected.
    min_sl = jnp.int32(n + 1)

    def _one_step(k: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Run one MV step and return root-leaf (alpha, beta) vectors."""
        res = _hurdle_step_forest(
            k,
            inp["var_trees"], inp["split_trees"],
            inp["alpha_trees"], inp["beta_trees"], inp["gamma_trees"],
            inp["leaf_indices_all"],
            inp["X_binned"], inp["max_split"],
            inp["resid_conv"], inp["resid_sev"], inp["conv_mask"],
            inp["basis"],
            inp["tau_hat"],
            inp["tau_0"], inp["tau_conv"], inp["tau_sev"],
            inp["a_gamma"], inp["b_gamma"],
            inp["a_tau"], inp["b_tau"],
            inp["kappa"],
            inp["p_nonterminal"],
            n,
            min_samples_leaf=min_sl,
            freeze_gamma=False,
            sev_weight=1.0,
            per_leaf_gamma=False,
        )
        # new_alpha_trees: (num_trees, tree_size, 2); new_beta_trees: same shape.
        new_alpha = res[2]  # (num_trees, tree_size, 2)
        new_beta = res[3]   # (num_trees, tree_size, 2)
        # Root leaf is at heap index 1 (bartz 1-indexed heap).
        return new_alpha[:, 1, :], new_beta[:, 1, :]  # each (num_trees, 2)

    # Batch the step over 150 keys via vmap + jit.
    batched_step = jax.jit(jax.vmap(_one_step))
    alpha_mc, beta_mc = batched_step(mc_keys)
    # alpha_mc: (n_mc, num_trees, 2); beta_mc: (n_mc, num_trees, 2).

    # Average over MC seeds and trees.
    alpha_mean = np.array(jnp.mean(alpha_mc, axis=(0, 1)))  # (2,)
    beta_mean = np.array(jnp.mean(beta_mc, axis=(0, 1)))    # (2,)

    tol = 0.05
    for k_idx in range(2):
        assert abs(float(alpha_mean[k_idx]) - float(mean_conv_ref[k_idx])) < tol, (
            f"MC-averaged root alpha[{k_idx}] ({float(alpha_mean[k_idx]):.4f}) must be "
            f"within {tol} of the conjugate posterior mean ({float(mean_conv_ref[k_idx]):.4f}). "
            f"Diff = {abs(float(alpha_mean[k_idx]) - float(mean_conv_ref[k_idx])):.4f}. "
            "This verifies the MV leaf draw is correctly wired to the posterior. "
            f"(MC average over {n_mc} keys × {num_trees} trees = {n_mc * num_trees} draws.)"
        )
    for k_idx in range(2):
        assert abs(float(beta_mean[k_idx]) - float(mean_sev_ref[k_idx])) < tol, (
            f"MC-averaged root beta[{k_idx}] ({float(beta_mean[k_idx]):.4f}) must be "
            f"within {tol} of the conjugate posterior mean ({float(mean_sev_ref[k_idx]):.4f}). "
            f"Diff = {abs(float(beta_mean[k_idx]) - float(mean_sev_ref[k_idx])):.4f}. "
            "This verifies the MV severity leaf draw is correctly wired to the posterior. "
            f"(MC average over {n_mc} keys × {num_trees} trees = {n_mc * num_trees} draws.)"
        )


# ============== Layer 1 continued: GPU GFR MV dispatch (batch 5c) ==============
# These tests cover the `basis.ndim == 2` (K>=3 multi-arm) dispatch path of the GPU
# GFR warm-start added in multi-arm-joint-hurdle-bcf batch 5c.
#
# The implementer will add FOUR new MV functions to `pytyche.bcf.gfr`:
#   `_gfr_level_split_logps_mv` — vectorized split scorer for (K-1)-vector tau leaves
#   `_gfr_sample_leaves_mv`     — conjugate MV leaf draw via `_mv_leaf_draw`
#   `_gfr_grow_tree_mv`         — top-down BFS growth using the MV scorer
#   `_gfr_sweep_forest_mv`      — backfitting sweep over the MV forest
# and an early `if basis.ndim == 2:` dispatch in `_gfr_sweep_forest`.
#
# The scalar (binary-arm K=2) functions MUST remain byte-identical; tests here pin that.
#
# Test 1 (`test_gfr_level_split_logps_mv_reduces_to_scalar_at_k2`) is the KILLER ANCHOR:
#   at K-1=1 the MV split scorer must reproduce the scalar one exactly.  RED on import.
#
# Tests 2-4 are also RED on import (the _mv symbols do not exist yet).
#
# ALL tests run CPU-only (JAX_PLATFORMS=cpu).  No `@pytest.mark.gpu`.


def test_gfr_level_split_logps_mv_reduces_to_scalar_at_k2() -> None:
    """KILLER ANCHOR (RED on import): MV split scorer reproduces the scalar at K-1=1.

    At K-1=1 the multivariate Normal-Normal model collapses to the scalar model.
    Therefore `_gfr_level_split_logps_mv(..., basis_2d, ...)` with a `(n, 1)` basis
    must produce results numerically identical (within 1e-4) to
    `_gfr_level_split_logps(..., basis_1d, ...)` with the same data as a `(n,)` basis.

    This test verifies the MV split scorer is correctly derived from the scalar formula
    rather than having an off-by-one sign or factor-of-K error in its quadratic form.

    Setup (all at root, depth=0, num_nodes=1):
    - n=200, p=4, num_cuts=32, depth=0, level_start=1, num_nodes=1
    - `node_assignments = jnp.ones(n, int32)` — all observations at root node
    - `X_binned` shape `(p, n)` uint8, values in [0, num_cuts)
    - `max_split` shape `(p,)` uint8 = num_cuts (all cuts valid)
    - `max_cuts = int(num_cuts)` (Python int, as passed to the scalar GFR)
    - `resid_conv`, `resid_sev`: `(n,)` float32 standard normal
    - `conv_mask`: `(n,)` bool (random ~50%)
    - `sigma2_sev = float32(1.0)`, `tau_conv = tau_sev = float32(1/8)`
    - `alpha = 0.95`, `beta = 2.0`
    - `basis_1d = rng.choice([-0.5, 0.5], n)` float32  — the scalar basis
    - `basis_2d = basis_1d[:, None]` shape `(n, 1)` — the MV view

    Assertions:
    - `split_logps` (num_nodes=1, p*max_cuts): MV within 1e-4 of scalar for finite
      entries; `-inf` mask (invalid cuts) must be identical.
    - `no_split_logps` (num_nodes=1,): MV within 1e-4 of scalar.
    - `node_counts` (num_nodes=1,): MV within 1e-4 of scalar.

    Per multi-arm-joint-hurdle-bcf change, batch 5c spec.
    """
    import jax.numpy as jnp

    from pytyche.bcf.gfr import (
        _gfr_level_split_logps,
        _gfr_level_split_logps_mv,  # RED: does not exist yet
    )

    rng = np.random.default_rng(20260609_5301)
    n = 200
    p = 4
    num_cuts = 32
    max_cuts = int(num_cuts)

    X_binned = jnp.asarray(rng.integers(0, num_cuts, size=(p, n)), dtype=jnp.uint8)
    max_split = jnp.asarray(np.full(p, num_cuts, dtype=np.uint8))
    resid_conv = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    resid_sev = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) > 0.5)
    sigma2_sev = jnp.float32(1.0)
    tau_conv = jnp.float32(1.0 / 8.0)
    tau_sev = jnp.float32(1.0 / 8.0)
    alpha = 0.95
    beta = 2.0

    # Scalar basis (n,) and its MV view (n, 1).
    basis_1d = jnp.asarray(rng.choice([-0.5, 0.5], n), dtype=jnp.float32)
    basis_2d = basis_1d[:, None]  # (n, 1)

    # All observations at root (node 1); depth=0 → level_start=1, num_nodes=1.
    node_assignments = jnp.ones(n, dtype=jnp.int32)
    depth = 0
    level_start = 1
    num_nodes = 1

    scalar_split, scalar_nosplit, scalar_counts = _gfr_level_split_logps(
        node_assignments, level_start, num_nodes,
        X_binned, resid_conv, resid_sev, conv_mask,
        basis_1d,
        sigma2_sev, tau_conv, tau_sev,
        max_split, depth, alpha, beta, max_cuts,
    )

    mv_split, mv_nosplit, mv_counts = _gfr_level_split_logps_mv(
        node_assignments, level_start, num_nodes,
        X_binned, resid_conv, resid_sev, conv_mask,
        basis_2d,
        sigma2_sev, tau_conv, tau_sev,
        max_split, depth, alpha, beta, max_cuts,
    )

    # Output shapes must match the scalar outputs.
    assert mv_split.shape == scalar_split.shape, (
        f"MV split_logps shape {mv_split.shape!r} must equal scalar shape {scalar_split.shape!r}. "
        "The K-1 axis is internal; the output contracts to (num_nodes, p*max_cuts)."
    )
    assert mv_nosplit.shape == scalar_nosplit.shape, (
        f"MV no_split_logps shape {mv_nosplit.shape!r} must equal scalar shape "
        f"{scalar_nosplit.shape!r}."
    )
    assert mv_counts.shape == scalar_counts.shape, (
        f"MV node_counts shape {mv_counts.shape!r} must equal scalar shape "
        f"{scalar_counts.shape!r}."
    )

    # -inf mask identity: invalid cut positions must be -inf in both.
    scalar_split_np = np.array(scalar_split)
    mv_split_np = np.array(mv_split)
    scalar_neg_inf_mask = np.isneginf(scalar_split_np)
    mv_neg_inf_mask = np.isneginf(mv_split_np)
    assert np.array_equal(scalar_neg_inf_mask, mv_neg_inf_mask), (
        "The -inf mask (invalid cut positions) must be identical between the scalar and MV "
        "split_logps. An entry is invalid if fewer than 5 obs fall in either child or the "
        "cut index exceeds max_split[f]. Mismatch means the MV scorer uses a different "
        "validity criterion than the scalar one."
    )

    # Finite entries must agree within 1e-4.
    finite_mask = ~scalar_neg_inf_mask
    np.testing.assert_allclose(
        mv_split_np[finite_mask],
        scalar_split_np[finite_mask],
        rtol=0,
        atol=1e-4,
        err_msg=(
            "MV split_logps (K-1=1) must match scalar split_logps within 1e-4 for finite "
            "entries. At K-1=1 the multivariate Normal-Normal reduces to the scalar model "
            "exactly. A larger diff indicates a formula error in the MV log-marginal."
        ),
    )

    # no_split_logps: scalar vs MV.
    np.testing.assert_allclose(
        np.array(mv_nosplit),
        np.array(scalar_nosplit),
        rtol=0,
        atol=1e-4,
        err_msg=(
            "MV no_split_logps (K-1=1) must match scalar within 1e-4. "
            "The no-split scorer uses the same log-marginal formula as the split scorer."
        ),
    )

    # node_counts: must be exactly equal (counts are integer-valued, dtype-cast floats).
    np.testing.assert_allclose(
        np.array(mv_counts),
        np.array(scalar_counts),
        rtol=0,
        atol=1e-4,
        err_msg=(
            "MV node_counts must equal scalar node_counts within 1e-4. "
            "Counts are pure scatter-adds over integer 0/1 mask values and must be identical."
        ),
    )


def test_gfr_level_split_logps_mv_shapes_and_finite_k3() -> None:
    """RED on import: MV split scorer output shapes and finiteness at K=3.

    Verifies that `_gfr_level_split_logps_mv` with a `(n, 2)` basis (K=3 arms)
    produces outputs of the correct shapes and without NaN values (though -inf
    is allowed for invalid cut positions).

    The MV split scorer accumulates per-(node, cut) `(K-1)` first-order stats
    (sum_hr) and `(K-1, K-1)` second-order stats (sum_h2), then scores splits
    with `_log_marginal_leaves_mv`. The K-1 axis is internal: the output shape
    is identical to the scalar function (`(num_nodes, p*max_cuts)` for
    split_logps, `(num_nodes,)` for no_split_logps and node_counts).

    Setup: n=200, p=4, num_cuts=32, depth=0, num_nodes=1, K=3 basis from
    `_compute_basis` with Z in {0,1,2} (all three arms present).

    Assertions:
    - `split_logps.shape == (1, p * max_cuts)`.
    - `no_split_logps.shape == (1,)`.
    - `node_counts.shape == (1,)`.
    - No NaN anywhere: `not jnp.any(jnp.isnan(split_logps))` (−inf OK for invalid cuts).
    - `no_split_logps` and `node_counts` are fully finite (no -inf, no NaN).

    Per multi-arm-joint-hurdle-bcf change, batch 5c spec.
    """
    import jax.numpy as jnp

    from pytyche.bcf.gfr import _gfr_level_split_logps_mv  # RED: does not exist yet
    from pytyche.bcf.preprocess import _compute_basis

    rng = np.random.default_rng(20260609_5302)
    n = 200
    p = 4
    num_cuts = 32
    max_cuts = int(num_cuts)

    X_binned = jnp.asarray(rng.integers(0, num_cuts, size=(p, n)), dtype=jnp.uint8)
    max_split = jnp.asarray(np.full(p, num_cuts, dtype=np.uint8))
    resid_conv = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    resid_sev = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)

    # K=3: ensure all three arms present.
    Z_arms = np.concatenate([np.arange(3), rng.integers(0, 3, n - 3)]).astype(int)
    rng.shuffle(Z_arms)
    basis = jnp.asarray(_compute_basis(Z_arms))  # (n, 2)

    conv_mask = jnp.asarray(rng.random(n) > 0.5)
    sigma2_sev = jnp.float32(1.0)
    tau_conv = jnp.float32(1.0 / 8.0)
    tau_sev = jnp.float32(1.0 / 8.0)
    alpha = 0.95
    beta = 2.0

    node_assignments = jnp.ones(n, dtype=jnp.int32)
    depth = 0
    level_start = 1
    num_nodes = 1

    split_logps, no_split_logps, node_counts = _gfr_level_split_logps_mv(
        node_assignments, level_start, num_nodes,
        X_binned, resid_conv, resid_sev, conv_mask,
        basis,
        sigma2_sev, tau_conv, tau_sev,
        max_split, depth, alpha, beta, max_cuts,
    )

    assert split_logps.shape == (num_nodes, p * max_cuts), (
        f"split_logps shape must be (num_nodes={num_nodes}, p*max_cuts={p * max_cuts}); "
        f"got {split_logps.shape!r}. The K-1 axis must be contracted internally."
    )
    assert no_split_logps.shape == (num_nodes,), (
        f"no_split_logps shape must be ({num_nodes},); got {no_split_logps.shape!r}."
    )
    assert node_counts.shape == (num_nodes,), (
        f"node_counts shape must be ({num_nodes},); got {node_counts.shape!r}."
    )

    # NaN check: -inf is valid for invalid cuts, NaN is not.
    assert not bool(jnp.any(jnp.isnan(split_logps))), (
        "split_logps must contain no NaN values. Invalid cut positions must be -inf, "
        "not NaN. A NaN indicates a numerical issue in the MV log-marginal (e.g., "
        "singular precision matrix or log(0) from an empty leaf)."
    )
    assert bool(jnp.all(jnp.isfinite(no_split_logps))), (
        f"no_split_logps must be fully finite (no NaN, no ±inf); got {no_split_logps!r}. "
        "The no-split scorer sums the total-node log-marginal and a cutpoint-count "
        "adjustment — both must be finite for a non-empty root node."
    )
    assert bool(jnp.all(jnp.isfinite(node_counts))), (
        f"node_counts must be fully finite; got {node_counts!r}."
    )


def test_gfr_sample_leaves_mv_k3() -> None:
    """RED on import: MV leaf draw output shapes, empty-leaf zeroing, and posterior recovery.

    Verifies three properties of `_gfr_sample_leaves_mv` with a K=3 `(n, 2)` basis:

    (a) **Output shapes**: `alpha_leaves.shape == (tree_size, 2)` and
        `beta_leaves.shape == (tree_size, 2)`.

    (b) **Posterior mean recovery** (Monte-Carlo over ~150 keys): with all visitors
        at leaf index 1 (root-only forced stump via `leaf_indices = ones(n, uint8)`),
        the MC average of `alpha_leaves[1]` must be within 0.05 of the NumPy conjugate
        posterior mean for the conversion channel:

            sum_hr_conv = sum_v basis_v * resid_conv_v    (K-1=2 vector)
            sum_h2_conv = sum_v outer(basis_v, basis_v)   (2x2 matrix)
            P_conv = sum_h2_conv / 1.0 + (1/tau_conv) * I_2
            mean_conv = solve(P_conv, sum_hr_conv / 1.0)

        Similarly for `beta_leaves[1]` and the severity channel
        (sum only over converters; P_sev uses sigma2_sev):

            sum_hr_sev = sum_{v: conv_mask_v} basis_v * resid_sev_v
            sum_h2_sev = sum_{v: conv_mask_v} outer(basis_v, basis_v)
            P_sev = sum_h2_sev / sigma2_sev + (1/tau_sev) * I_2
            mean_sev = solve(P_sev, sum_hr_sev / sigma2_sev)

        Uses `tau_conv = tau_sev = float32(1.0)` (well-conditioned posterior) and
        a non-unit `sigma2_sev = float32(0.37)` (pins the error-scale division).

    (c) **Empty-leaf zeroing**: every leaf with heap index != 1 (i.e., idx 0 and
        idx >= 2, never occupied by this all-at-root assignment) must have an
        exactly-zero `(2,)` alpha AND beta vector.

    Setup: n=200, p=4 (unused), num_trees=8 (for tree_size), tree_size=16,
    `leaf_indices = jnp.ones(n, dtype=jnp.uint8)` (all at root heap index 1),
    `tau_conv = tau_sev = float32(1.0)`, `sigma2_sev = float32(0.37)`.

    Per multi-arm-joint-hurdle-bcf change, batch 5c spec.
    """
    import jax
    import jax.numpy as jnp

    from pytyche.bcf.gfr import _gfr_sample_leaves_mv  # RED: does not exist yet
    from pytyche.bcf.preprocess import _compute_basis

    rng = np.random.default_rng(20260609_5303)
    n = 200
    tree_size = 16  # = 2^max_depth with max_depth=4

    # K=3: ensure all three arms present.
    Z_arms = np.concatenate([np.arange(3), rng.integers(0, 3, n - 3)]).astype(int)
    rng.shuffle(Z_arms)
    basis = jnp.asarray(_compute_basis(Z_arms))  # (n, 2)

    resid_conv = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    resid_sev = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) > 0.5)

    # Non-unit sigma2_sev pins the severity error-scale division in the GFR leaf
    # draw (sum_h2/sigma2_sev and sum_hr/sigma2_sev) — invisible at sigma2_sev = 1.
    sigma2_sev = jnp.float32(0.37)
    tau_conv = jnp.float32(1.0)   # well-conditioned: tau=1 → prior variance 1
    tau_sev = jnp.float32(1.0)

    # All visitors at root (heap index 1).
    leaf_indices = jnp.ones(n, dtype=jnp.uint8)

    # ---- (a) Shape check: single draw ----
    key = jax.random.key(20260609_5303)
    alpha_leaves, beta_leaves = _gfr_sample_leaves_mv(
        key, leaf_indices, resid_conv, resid_sev, conv_mask, basis,
        sigma2_sev, tau_conv, tau_sev, tree_size, n,
    )

    assert alpha_leaves.shape == (tree_size, 2), (
        f"alpha_leaves must have shape ({tree_size}, 2); got {alpha_leaves.shape!r}. "
        "With a (n, 2) basis the leaf draw is a (K-1=2)-vector per leaf."
    )
    assert beta_leaves.shape == (tree_size, 2), (
        f"beta_leaves must have shape ({tree_size}, 2); got {beta_leaves.shape!r}."
    )

    # ---- (c) Empty-leaf zeroing (from the single draw) ----
    alpha_np = np.array(alpha_leaves)
    beta_np = np.array(beta_leaves)
    for leaf_idx in range(tree_size):
        if leaf_idx != 1:  # every leaf except the occupied root
            assert np.all(alpha_np[leaf_idx] == 0.0), (
                f"Unoccupied leaf {leaf_idx}: alpha vector must be exactly zero; "
                f"got {alpha_np[leaf_idx]!r}. All observations sit at leaf 1 (root), "
                "so every other leaf is empty and its draw must be zeroed by the MV body."
            )
            assert np.all(beta_np[leaf_idx] == 0.0), (
                f"Unoccupied leaf {leaf_idx}: beta vector must be exactly zero; "
                f"got {beta_np[leaf_idx]!r}."
            )

    # ---- (b) Posterior mean recovery via MC over 150 keys ----
    basis_np = np.array(basis)     # (n, 2)
    resid_conv_np = np.array(resid_conv)
    resid_sev_np = np.array(resid_sev)
    conv_mask_np = np.array(conv_mask)

    # Conversion channel reference (all visitors, sigma2_conv = 1.0).
    sum_hr_conv_ref = np.einsum("vi,v->i", basis_np, resid_conv_np)    # (2,)
    sum_h2_conv_ref = np.einsum("vi,vj->ij", basis_np, basis_np)       # (2,2)
    tau_conv_f = float(tau_conv)
    sigma2_conv = 1.0
    P_conv = sum_h2_conv_ref / sigma2_conv + (1.0 / tau_conv_f) * np.eye(2)
    mean_conv_ref = np.linalg.solve(P_conv, sum_hr_conv_ref / sigma2_conv)  # (2,)

    # Severity channel reference (converters only).
    mask_f = conv_mask_np.astype(np.float32)
    sum_hr_sev_ref = np.einsum("vi,v->i", basis_np * mask_f[:, None], resid_sev_np)   # (2,)
    sum_h2_sev_ref = np.einsum("vi,vj->ij", basis_np * mask_f[:, None], basis_np)    # (2,2)
    tau_sev_f = float(tau_sev)
    sigma2_sev_f = float(sigma2_sev)
    P_sev = sum_h2_sev_ref / sigma2_sev_f + (1.0 / tau_sev_f) * np.eye(2)
    mean_sev_ref = np.linalg.solve(P_sev, sum_hr_sev_ref / sigma2_sev_f)  # (2,)

    n_mc = 150
    mc_keys = jax.random.split(jax.random.key(20260609_53031), n_mc)

    def _one_draw(k: jax.Array) -> tuple[jax.Array, jax.Array]:
        a, b = _gfr_sample_leaves_mv(
            k, leaf_indices, resid_conv, resid_sev, conv_mask, basis,
            sigma2_sev, tau_conv, tau_sev, tree_size, n,
        )
        return a[1], b[1]  # root leaf (2,) each

    batched = jax.jit(jax.vmap(_one_draw))
    alpha_mc, beta_mc = batched(mc_keys)
    # alpha_mc: (n_mc, 2); beta_mc: (n_mc, 2)

    alpha_mean = np.array(jnp.mean(alpha_mc, axis=0))  # (2,)
    beta_mean = np.array(jnp.mean(beta_mc, axis=0))    # (2,)

    tol = 0.05
    for k_idx in range(2):
        assert abs(float(alpha_mean[k_idx]) - float(mean_conv_ref[k_idx])) < tol, (
            f"MC-averaged root alpha[{k_idx}] ({float(alpha_mean[k_idx]):.4f}) must be within "
            f"{tol} of the conjugate posterior mean ({float(mean_conv_ref[k_idx]):.4f}). "
            f"Diff = {abs(float(alpha_mean[k_idx]) - float(mean_conv_ref[k_idx])):.4f}. "
            "This verifies the MV leaf draw in _gfr_sample_leaves_mv is correctly wired "
            f"to the posterior. (MC average over {n_mc} draws.)"
        )
    for k_idx in range(2):
        assert abs(float(beta_mean[k_idx]) - float(mean_sev_ref[k_idx])) < tol, (
            f"MC-averaged root beta[{k_idx}] ({float(beta_mean[k_idx]):.4f}) must be within "
            f"{tol} of the conjugate posterior mean ({float(mean_sev_ref[k_idx]):.4f}). "
            f"Diff = {abs(float(beta_mean[k_idx]) - float(mean_sev_ref[k_idx])):.4f}. "
            "This verifies the MV severity leaf draw is correctly wired to the posterior. "
            f"(MC average over {n_mc} draws.)"
        )


def test_gfr_sweep_forest_mv_smoke_and_dispatch_k3() -> None:
    """RED (MV branch) on import: `_gfr_sweep_forest` dispatches correctly for K=3.

    Verifies two properties of the `basis.ndim == 2` dispatch added in batch 5c:

    (a) SCALAR GUARD — `_gfr_sweep_forest` with a 1-D `(n,)` basis and `(num_trees,
        tree_size)` alpha/beta trees produces outputs with the correct scalar shapes and
        all-finite values. This sub-check is expected to PASS both before and after the
        MV dispatch is implemented; it guards that adding `if basis.ndim == 2:` does not
        break the scalar path.

    (b) MV RED — `_gfr_sweep_forest` with a 2-D `(n, 2)` basis and `(num_trees,
        tree_size, 2)` alpha/beta trees (K=3) produces:
        - `new_ats.shape == (num_trees, tree_size, 2)` — MV leaves with K-1 trailing axis.
        - `new_bts.shape == (num_trees, tree_size, 2)`.
        - `r_conv_out.shape == (n,)` — residuals contracted back to per-visitor scalars.
        - `r_sev_out.shape == (n,)`.
        - All outputs finite (no NaN/Inf from the MV linear-algebra ops).
        - Deterministic: two calls with the same PRNG key give `jnp.array_equal` outputs.
        This sub-check FAILS RED until `_gfr_sweep_forest_mv` is implemented and wired.

    Setup: n=200, p=4, num_trees=8, max_depth=4, num_cuts=32. Forest initialized via
    `_init_hurdle_forest` (same recipe as `_build_mv_step_inputs`). The scalar guard
    uses a `(n,)` float32 basis drawn from {-0.5, +0.5}. The MV check builds a K=3
    `(n, 2)` basis via `_compute_basis`.

    Note: the whole test function imports `_gfr_sweep_forest_mv` at collection time
    (via the import block inside the function body), so both sub-checks fail with
    `ImportError` until `_gfr_sweep_forest_mv` is added to `pytyche.bcf.gfr`.

    Per multi-arm-joint-hurdle-bcf change, batch 5c spec.
    """
    import jax
    import jax.numpy as jnp

    from pytyche.bcf.gfr import (
        _gfr_sweep_forest,  # RED: does not exist yet
    )
    from pytyche.bcf.hurdle.proposals import _init_hurdle_forest
    from pytyche.bcf.preprocess import _compute_basis

    rng = np.random.default_rng(20260609_5304)
    n = 200
    p = 4
    num_trees = 8
    max_depth = 4
    num_cuts = 32

    X_binned = jnp.asarray(rng.integers(0, num_cuts, size=(p, n)), dtype=jnp.uint8)
    max_split = jnp.asarray(np.full(p, num_cuts, dtype=np.uint8))
    max_cuts_int = int(max_split.max()) + 1

    z_init = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    resid_conv = z_init
    resid_sev = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) > 0.5)

    state = _init_hurdle_forest(
        X_binned, max_split, np.asarray(z_init), n, num_trees,
        alpha=0.95, beta=2.0, leaf_prior_inv=float(num_trees),
        max_depth=max_depth,
    )
    var_trees = state.forest.var_tree
    split_trees = state.forest.split_tree
    tree_size = 2 ** max_depth
    leaf_indices = state.forest.leaf_indices.astype(jnp.uint8)

    sigma2_sev = jnp.float32(1.0)
    tau_conv_scalar = jnp.float32(1.0 / num_trees)
    tau_sev_scalar = jnp.float32(1.0 / num_trees)
    alpha = 0.95
    beta = 2.0

    # ---- (a) SCALAR GUARD ----
    basis_1d = jnp.asarray(rng.choice([-0.5, 0.5], n), dtype=jnp.float32)
    alpha_trees_scalar = jnp.zeros((num_trees, tree_size), jnp.float32)
    beta_trees_scalar = jnp.zeros((num_trees, tree_size), jnp.float32)
    key_scalar = jax.random.key(20260609_53041)

    scalar_result = _gfr_sweep_forest(
        key_scalar,
        var_trees, split_trees,
        alpha_trees_scalar, beta_trees_scalar, leaf_indices,
        X_binned, max_split,
        resid_conv, resid_sev, conv_mask,
        basis_1d,
        sigma2_sev, tau_conv_scalar, tau_sev_scalar,
        alpha, beta, max_depth, n, max_cuts_int,
    )
    new_vts_s, new_sts_s, new_ats_s, new_bts_s, new_lis_s, r_conv_s, r_sev_s = scalar_result

    assert new_ats_s.shape == (num_trees, tree_size), (
        f"SCALAR GUARD: new_ats shape must be ({num_trees}, {tree_size}); "
        f"got {new_ats_s.shape!r}. Adding the basis.ndim==2 dispatch must leave "
        "the scalar (basis.ndim==1) path shape-identical."
    )
    assert new_bts_s.shape == (num_trees, tree_size), (
        f"SCALAR GUARD: new_bts shape must be ({num_trees}, {tree_size}); "
        f"got {new_bts_s.shape!r}."
    )
    assert r_conv_s.shape == (n,), (
        f"SCALAR GUARD: r_conv_out shape must be ({n},); got {r_conv_s.shape!r}."
    )
    assert r_sev_s.shape == (n,), (
        f"SCALAR GUARD: r_sev_out shape must be ({n},); got {r_sev_s.shape!r}."
    )
    assert bool(jnp.all(jnp.isfinite(new_ats_s))), (
        "SCALAR GUARD: new_ats must be fully finite (no NaN/Inf)."
    )
    assert bool(jnp.all(jnp.isfinite(new_bts_s))), (
        "SCALAR GUARD: new_bts must be fully finite."
    )
    assert bool(jnp.all(jnp.isfinite(r_conv_s))), (
        "SCALAR GUARD: r_conv_out must be fully finite."
    )
    assert bool(jnp.all(jnp.isfinite(r_sev_s))), (
        "SCALAR GUARD: r_sev_out must be fully finite."
    )

    # ---- (b) MV K=3 ----
    Z_arms = np.concatenate([np.arange(3), rng.integers(0, 3, n - 3)]).astype(int)
    rng.shuffle(Z_arms)
    basis_2d = jnp.asarray(_compute_basis(Z_arms))  # (n, 2)
    alpha_trees_mv = jnp.zeros((num_trees, tree_size, 2), jnp.float32)
    beta_trees_mv = jnp.zeros((num_trees, tree_size, 2), jnp.float32)
    key_mv = jax.random.key(20260609_53042)

    mv_result1 = _gfr_sweep_forest(
        key_mv,
        var_trees, split_trees,
        alpha_trees_mv, beta_trees_mv, leaf_indices,
        X_binned, max_split,
        resid_conv, resid_sev, conv_mask,
        basis_2d,
        sigma2_sev, tau_conv_scalar, tau_sev_scalar,
        alpha, beta, max_depth, n, max_cuts_int,
    )
    mv_result2 = _gfr_sweep_forest(
        key_mv,
        var_trees, split_trees,
        alpha_trees_mv, beta_trees_mv, leaf_indices,
        X_binned, max_split,
        resid_conv, resid_sev, conv_mask,
        basis_2d,
        sigma2_sev, tau_conv_scalar, tau_sev_scalar,
        alpha, beta, max_depth, n, max_cuts_int,
    )
    new_vts_m, new_sts_m, new_ats_m, new_bts_m, new_lis_m, r_conv_m, r_sev_m = mv_result1

    assert new_ats_m.shape == (num_trees, tree_size, 2), (
        f"MV (K=3): new_ats shape must be ({num_trees}, {tree_size}, 2); "
        f"got {new_ats_m.shape!r}. The MV dispatch must produce a trailing K-1=2 axis."
    )
    assert new_bts_m.shape == (num_trees, tree_size, 2), (
        f"MV (K=3): new_bts shape must be ({num_trees}, {tree_size}, 2); "
        f"got {new_bts_m.shape!r}."
    )
    assert r_conv_m.shape == (n,), (
        f"MV (K=3): r_conv_out shape must be ({n},) — residuals are per-visitor scalars; "
        f"got {r_conv_m.shape!r}. The dot product `alpha[leaf] · basis_row` must produce "
        "a scalar per observation."
    )
    assert r_sev_m.shape == (n,), (
        f"MV (K=3): r_sev_out shape must be ({n},); got {r_sev_m.shape!r}."
    )
    assert bool(jnp.all(jnp.isfinite(new_ats_m))), (
        "MV (K=3): new_ats must be fully finite (no NaN/Inf from Cholesky/solve in "
        "MV leaf draw or log-marginal computation)."
    )
    assert bool(jnp.all(jnp.isfinite(new_bts_m))), (
        "MV (K=3): new_bts must be fully finite."
    )
    assert bool(jnp.all(jnp.isfinite(r_conv_m))), (
        "MV (K=3): r_conv_out must be fully finite."
    )
    assert bool(jnp.all(jnp.isfinite(r_sev_m))), (
        "MV (K=3): r_sev_out must be fully finite."
    )

    # Determinism: identical key -> identical outputs. As in the MCMC MV body, the
    # leaf draw routes through jnp.linalg (Cholesky/solve); multithreaded CPU BLAS
    # gives ~1-ULP float32 jitter on leaf-value arrays. Structural/integer outputs
    # stay bit-exact; float arrays are asserted deterministic to float32 tolerance.
    for i, (a, b) in enumerate(zip(mv_result1, mv_result2, strict=False)):
        a_np, b_np = np.asarray(a), np.asarray(b)
        if np.issubdtype(a_np.dtype, np.floating):
            assert np.allclose(a_np, b_np, rtol=1e-5, atol=1e-6), (
                f"MV (K=3) element {i} not deterministic within tol: max|diff|="
                f"{np.abs(a_np.astype(np.float64) - b_np.astype(np.float64)).max():.2e}"
            )
        else:
            assert np.array_equal(a_np, b_np), (
                f"MV (K=3) structural element {i} (dtype {a_np.dtype}) must be "
                "bit-exact between two same-key calls."
            )


# ============== Layer 1 continued: residual contraction + CPU-GFR guard (batch 5d) ==============
# Three tests for the D10 design decision: the tau-forest channel predictions are
# (n, K-1) at K>=3, so `tau_pred * basis` is a (n, K-1) elementwise product that
# must be CONTRACTED over the contrast axis to produce a per-visitor scalar (n,)
# residual. An unconditional `jnp.sum(..., axis=-1)` would silently collapse the n-axis
# at K=2 (silent-broadcast trap), so the contraction is basis.ndim-aware.
#
# The implementer will add `_contract_tau_basis(tau_pred, basis)` to
# `src/pytyche/bcf/kernels.py` and apply it at every `tau_* * basis` residual site
# in `_single_chain_step` (model.py) and `_gfr_single_chain_sweep` (gfr.py). The
# CPU-GFR guard raises `NotImplementedError` for K>=3 early in `fit_joint_hurdle_bcf`.
#
# ALL tests run CPU-only (JAX_PLATFORMS=cpu). No `@pytest.mark.gpu`.


def test_contract_tau_basis_k2_and_k3() -> None:
    """RED: `_contract_tau_basis` is missing from `pytyche.bcf.kernels` — ImportError before impl.

    Pure-math unit test of the contraction helper added in multi-arm-joint-hurdle-bcf
    batch 5d (design decision D10).

    At K=2, `basis.ndim == 1`: the helper is the IDENTITY of `tau_pred * basis` —
    an exact elementwise product (n,). The byte-identity guarantee ensures that
    the K=2 MCMC path is unchanged after the helper is introduced.

    At K>=3, `basis.ndim == 2`: the helper contracts the K-1 contrast axis, producing
    a per-visitor scalar (n,) = sum over j of tau_pred[v,j]*basis[v,j].

    Negative guard: the K=3 result must NOT have shape (n, 2) — the contraction must
    actually fire, not silently broadcast.

    Per multi-arm-joint-hurdle-bcf change, batch 5d spec (design decision D10).
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.kernels import _contract_tau_basis  # does not exist yet → RED

    rng = np.random.default_rng(20260609_5401)
    n = 50

    # ---- K=2 path: both arrays are (n,) ----
    tau_pred_k2 = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    basis_k2 = jnp.asarray(rng.choice([-0.5, 0.5], size=n), dtype=jnp.float32)

    result_k2 = _contract_tau_basis(tau_pred_k2, basis_k2)

    assert result_k2.shape == (n,), (
        f"K=2: _contract_tau_basis must return shape ({n},) for 1-D inputs; "
        f"got {result_k2.shape!r}"
    )
    # Byte-identity guarantee: at ndim==1, result is EXACTLY tau_pred * basis.
    assert bool(jnp.array_equal(result_k2, tau_pred_k2 * basis_k2)), (
        "K=2: _contract_tau_basis(tau_pred, basis) must be EXACTLY tau_pred * basis "
        "element-wise when basis.ndim == 1 (byte-identical, not just close)."
    )

    # ---- K=3 path: both arrays are (n, 2) ----
    tau_pred_k3 = jnp.asarray(rng.standard_normal((n, 2)), dtype=jnp.float32)
    basis_k3 = jnp.asarray(rng.standard_normal((n, 2)), dtype=jnp.float32)

    result_k3 = _contract_tau_basis(tau_pred_k3, basis_k3)

    assert result_k3.shape == (n,), (
        f"K=3: _contract_tau_basis must return shape ({n},) for 2-D inputs "
        f"(contrast axis contracted); got {result_k3.shape!r}"
    )

    # Per-visitor dot product: sum over j of tau_pred[v,j] * basis[v,j].
    expected_k3 = np.sum(np.asarray(tau_pred_k3) * np.asarray(basis_k3), axis=-1)
    np.testing.assert_allclose(
        np.asarray(result_k3),
        expected_k3,
        atol=1e-6,
        err_msg=(
            "K=3: _contract_tau_basis must compute jnp.sum(tau_pred * basis, axis=-1) "
            "— the per-visitor dot product over the contrast axis — within 1e-6."
        ),
    )

    # Negative guard: the K=3 result must NOT be (n, 2) — contraction must fire.
    assert result_k3.shape != (n, 2), (
        "K=3: _contract_tau_basis must NOT return shape (n, 2). "
        "The contraction over the contrast axis must produce (n,), not broadcast (n, 2). "
        "This is the silent-broadcast-trap guard."
    )


def test_single_chain_step_k3_runs_and_keeps_tau0_scalar() -> None:
    """RED: K=3 `_single_chain_step` crashes today on the un-contracted residual.

    Fails before the `_contract_tau_basis` fix lands in model.py (batch 5d): the
    current `tau_conv * basis` at K=3 is `(n, 2) * (n, 2) -> (n, 2)`, and feeding
    that shape into the scalar mu-sweep and Albert-Chib residuals causes a shape error.

    After the fix, `_single_chain_step` with a K=3 `(n, 2)` basis must:
    - run end-to-end without error
    - return mu-channel arrays as scalar `(n,)` at every K (mu forest is always scalar)
    - return tau-channel arrays as `(n, 2)` (MV tau forest)
    - return tau_0 at index 13 (carry) and index 20 (output duplicate) as a SCALAR
      with shape () and strictly positive value — Stage-2 precision stays scalar at K>=3

    Per multi-arm-joint-hurdle-bcf change, batch 5d spec (design decision D10).
    """
    import jax
    import jax.numpy as jnp

    from pytyche.bcf.hurdle.model import _single_chain_step
    from pytyche.bcf.hurdle.proposals import _init_hurdle_forest
    from pytyche.bcf.preprocess import _compute_basis

    rng = np.random.default_rng(20260609_5402)
    n = 200
    p = 4
    num_mu = 10
    num_tau = 10
    max_depth = 4
    num_cuts = 32
    tree_size = 2 ** max_depth  # 16

    X_binned = jnp.asarray(rng.integers(0, num_cuts, size=(p, n)), dtype=jnp.uint8)
    max_split = jnp.asarray(np.full(p, num_cuts, dtype=np.uint8))

    z_init = rng.standard_normal(n).astype(np.float32)

    # Build mu forest (scalar leaves: no trailing K-1 axis)
    mu_state = _init_hurdle_forest(
        X_binned, max_split, z_init, n,
        num_mu, 0.95, 2.0, float(num_mu), max_depth,
    )
    # Build tau forest (scalar structure; MV leaves will be created separately)
    tau_state = _init_hurdle_forest(
        X_binned, max_split, z_init, n,
        num_tau, 0.75, 3.0, float(num_tau) * 4.0, max_depth,
    )

    mu_vt = mu_state.forest.var_tree
    mu_st = mu_state.forest.split_tree
    mu_at = jnp.zeros((num_mu, tree_size), jnp.float32)         # scalar conv leaves
    mu_bt = jnp.zeros((num_mu, tree_size), jnp.float32)         # scalar sev leaves
    mu_gt = jnp.ones((num_mu, tree_size), jnp.float32)          # gamma trees (scalar)
    mu_li = mu_state.forest.leaf_indices.astype(jnp.uint8)

    tau_vt = tau_state.forest.var_tree
    tau_st = tau_state.forest.split_tree
    tau_at = jnp.zeros((num_tau, tree_size, 2), jnp.float32)    # MV conv leaves (K-1=2)
    tau_bt = jnp.zeros((num_tau, tree_size, 2), jnp.float32)    # MV sev leaves (K-1=2)
    tau_gt = jnp.ones((num_tau, tree_size), jnp.float32)        # gamma trees (scalar)
    tau_li = tau_state.forest.leaf_indices.astype(jnp.uint8)

    # K=3 arm assignment (all three arms present)
    Z_arms = np.concatenate([np.arange(3), rng.integers(0, 3, n - 3)]).astype(int)
    rng.shuffle(Z_arms)
    basis = jnp.asarray(_compute_basis(Z_arms), dtype=jnp.float32)  # (n, 2)

    z = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    tau_0 = jnp.float32(1.0)
    tau_hat = jnp.ones(n, jnp.float32)
    key = jax.random.key(20260609_5402)

    y_log = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) > 0.5)

    mu_pnt = mu_state.forest.p_nonterminal
    tau_pnt = tau_state.forest.p_nonterminal

    min_samples_leaf = jnp.int32(5)
    a_gamma = b_gamma = a_tau_ng = b_tau_ng = kappa_ng = jnp.float32(1.0)
    tau0_a_prior = tau0_b_prior = jnp.float32(1.0)

    # Call _single_chain_step with retain_topology_history=False → 24-element tuple.
    # Signature (lines 54-66 of model.py):
    #   (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
    #    tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
    #    z, tau_0, tau_hat, key,
    #    X_binned, max_split, y_log, basis, conv_mask,
    #    mu_pnt, tau_pnt, min_samples_leaf,
    #    a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
    #    tau0_a_prior, tau0_b_prior,
    #    freeze_gamma=False, sev_weight=1.0, per_leaf_gamma=False,
    #    retain_topology_history=False)
    result = _single_chain_step(
        mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
        tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
        z, tau_0, tau_hat, key,
        X_binned, max_split, y_log, basis, conv_mask,
        mu_pnt, tau_pnt, min_samples_leaf,
        a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
        tau0_a_prior, tau0_b_prior,
        freeze_gamma=False,
        sev_weight=1.0,
        per_leaf_gamma=False,
        retain_topology_history=False,
    )

    # Return tuple (retain_topology_history=False): 24 elements.
    # Indices per model.py lines 232-236:
    #   0..5  : mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li
    #   6..11 : tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li
    #   12    : z
    #   13    : tau_0          (carry scalar)
    #   14    : tau_hat
    #   15    : key
    #   16    : mu_conv_new    (n,)
    #   17    : tau_conv_new   (n, 2)
    #   18    : mu_sev_new     (n,)
    #   19    : tau_sev_new    (n, 2)
    #   20    : tau_0          (output duplicate, same as index 13)
    #   21    : th_q
    #   22    : mu_accept_rate
    #   23    : tau_accept_rate
    assert len(result) == 24, (
        f"_single_chain_step with retain_topology_history=False must return a "
        f"24-element tuple; got {len(result)}"
    )

    mu_conv_new = result[16]
    tau_conv_new = result[17]
    mu_sev_new = result[18]
    tau_sev_new = result[19]
    tau_0_carry = result[13]
    tau_0_out = result[20]
    returned_tau_at = result[8]  # index 8 = tau_at in the carry fields

    # Mu forest is always scalar (basis=ones(n) at every K).
    assert mu_conv_new.shape == (n,), (
        f"mu_conv_new must be shape ({n},) at K=3 — mu forest uses scalar basis; "
        f"got {mu_conv_new.shape!r}"
    )
    assert mu_sev_new.shape == (n,), (
        f"mu_sev_new must be shape ({n},) at K=3; got {mu_sev_new.shape!r}"
    )

    # Tau forest is MV: leaves carry K-1=2 trailing axis.
    assert tau_conv_new.shape == (n, 2), (
        f"tau_conv_new must be shape ({n}, 2) at K=3 — tau forest has MV leaves; "
        f"got {tau_conv_new.shape!r}"
    )
    assert tau_sev_new.shape == (n, 2), (
        f"tau_sev_new must be shape ({n}, 2) at K=3; got {tau_sev_new.shape!r}"
    )

    # MV tau leaves threaded through the carry.
    assert returned_tau_at.shape == (num_tau, tree_size, 2), (
        f"returned tau_at (index 8) must have shape ({num_tau}, {tree_size}, 2); "
        f"got {returned_tau_at.shape!r}"
    )

    # tau_0 must be a SCALAR (shape ()) and strictly positive.
    # Stage-2 (conjugate Gamma update for global severity precision) stays scalar
    # at every K: each visitor observes one log-revenue value.
    assert jnp.ndim(tau_0_carry) == 0, (
        f"tau_0 at index 13 (carry) must be a scalar (ndim==0, shape ()); "
        f"got ndim={jnp.ndim(tau_0_carry)}, shape={jnp.shape(tau_0_carry)!r}. "
        "Stage-2 precision is scalar at K>=3 — not a (K-1, K-1) matrix."
    )
    assert float(tau_0_carry) > 0, (
        f"tau_0 at index 13 must be strictly positive (Gamma draw); "
        f"got {float(tau_0_carry)!r}"
    )
    assert jnp.ndim(tau_0_out) == 0, (
        f"tau_0 at index 20 (output duplicate) must also be scalar (ndim==0); "
        f"got ndim={jnp.ndim(tau_0_out)}, shape={jnp.shape(tau_0_out)!r}."
    )

    # All four channel arrays must be finite (no NaN/Inf from shape errors).
    assert bool(jnp.all(jnp.isfinite(mu_conv_new))), (
        "mu_conv_new must be fully finite after K=3 step."
    )
    assert bool(jnp.all(jnp.isfinite(tau_conv_new))), (
        "tau_conv_new must be fully finite after K=3 step."
    )
    assert bool(jnp.all(jnp.isfinite(mu_sev_new))), (
        "mu_sev_new must be fully finite after K=3 step."
    )
    assert bool(jnp.all(jnp.isfinite(tau_sev_new))), (
        "tau_sev_new must be fully finite after K=3 step."
    )


def test_fit_joint_hurdle_bcf_cpu_gfr_raises_at_k3() -> None:
    """RED: `fit_joint_hurdle_bcf` with `gfr_backend="cpu"` and K>=3 must raise NotImplementedError.

    No such early guard exists today — calling `fit_joint_hurdle_bcf` with K=3 and
    `gfr_backend="cpu"` currently proceeds past the K-detection point and either
    fails deep in StochTree (which doesn't understand the multi-arm basis) or silently
    produces wrong results. The guard must fire EARLY (before any GPU or StochTree
    work), so this test is fast on CPU.

    The CPU GFR backend (StochTree) is K=2-only. K>=3 with `gfr_backend="cpu"` must
    raise `NotImplementedError` with a message that references K>=3, cpu, or multi-arm.

    Per multi-arm-joint-hurdle-bcf change, batch 5d spec.
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    rng = np.random.default_rng(20260609_5403)
    n = 60
    p = 3

    X = rng.standard_normal((n, p)).astype(np.float32)
    # K=3: treatment vector in {0, 1, 2} with all arms present.
    Z_base = np.array([0, 1, 2], dtype=int)
    Z = np.concatenate([Z_base, rng.integers(0, 3, n - 3)]).astype(int)
    rng.shuffle(Z)
    Y_rev = rng.exponential(scale=20.0, size=n).astype(np.float32)
    # ~half non-converters (zero revenue).
    Y_rev[rng.random(n) < 0.5] = 0.0
    propensity = np.full(n, 0.5, dtype=np.float32)

    config = GPUBCFConfig(
        gfr_backend="cpu",
        num_gfr_sweeps=1,
        num_burnin=2,
        num_mcmc=2,
        num_chains=1,
        diagnostic_interval=2,
    )

    with pytest.raises(NotImplementedError, match=r"K=2|K>=3|multi-arm|cpu"):
        _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)


def _make_tiny_joint_inputs(
    Z: np.ndarray, seed: int = 20260610_01
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tiny (X, Y_rev, propensity) for entry-point guard tests.

    The guards under test fire before any GFR/MCMC work, so the data only
    needs valid shapes/dtypes — never a meaningful fit.
    """
    rng = np.random.default_rng(seed)
    n = len(Z)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    Y_rev = rng.exponential(scale=20.0, size=n).astype(np.float32)
    Y_rev[rng.random(n) < 0.5] = 0.0
    propensity = np.full(n, 0.5, dtype=np.float32)
    return X, Y_rev, propensity


def test_fit_joint_hurdle_bcf_rejects_missing_treatment_level() -> None:
    """Z with a gap in its levels (e.g. {0, 2}) must raise ValueError at entry.

    Per bcf-public-api spec scenario "Missing treatment level raises at the
    joint hurdle entry point": K is inferred as int(Z.max()) + 1, so Z={0, 2}
    would otherwise fit a phantom arm 1 whose contrast column is informed only
    by the prior — silently returning numbers for a treatment that has no data.
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    Z = np.tile(np.array([0, 2], dtype=int), 30)  # level 1 absent; K inferred = 3
    X, Y_rev, propensity = _make_tiny_joint_inputs(Z)
    config = GPUBCFConfig(num_burnin=2, num_mcmc=2, num_chains=1, diagnostic_interval=2)

    with pytest.raises(ValueError, match=r"every treatment level"):
        _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)


def test_fit_joint_hurdle_bcf_rejects_per_leaf_gamma_at_k3() -> None:
    """per_leaf_gamma=True at K>=3 must raise NotImplementedError at entry.

    Per bcf-public-api spec scenario "per_leaf_gamma is rejected at K >= 3":
    the NG per-leaf precision body exists only on the scalar (binary-arm) path,
    and the basis.ndim dispatch fires before the per_leaf_gamma branch — so
    without the guard a K>=3 NG request silently runs an incoherent hybrid
    (NG mu forest, NN tau forest).
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    Z = np.tile(np.array([0, 1, 2], dtype=int), 20)
    X, Y_rev, propensity = _make_tiny_joint_inputs(Z)
    config = GPUBCFConfig(
        num_burnin=2, num_mcmc=2, num_chains=1, diagnostic_interval=2,
        per_leaf_gamma=True,
    )

    with pytest.raises(NotImplementedError, match=r"per_leaf_gamma"):
        _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)


def test_compute_basis_rejects_constant_z() -> None:
    """Constant Z (a single treatment level) must raise ValueError.

    Per bcf-public-api spec scenario "Constant Z raises in _compute_basis":
    K = int(Z.max()) + 1 = 1 would otherwise produce a degenerate (n, 0) basis
    that crashes deep in the kernels with an unguided broadcast error.
    """
    from pytyche.bcf.preprocess import _compute_basis

    with pytest.raises(ValueError, match=r"at least two treatment levels"):
        _compute_basis(np.zeros(50, dtype=int))


def test_binary_and_continuous_bcf_reject_multi_arm_z() -> None:
    """_fit_binary_bcf / _fit_continuous_bcf with K>=3 Z must raise NotImplementedError.

    Per bcf-public-api spec scenario "Binary and continuous fits reject
    multi-arm Z": these estimators are binary-treatment-only; without the guard
    the (n, K-1) basis from the shared _compute_basis propagates into a
    confusing shape error deep inside the fit.
    """
    from pytyche.bcf.binary import _fit_binary_bcf
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.continuous import _fit_continuous_bcf

    rng = np.random.default_rng(20260610_02)
    n = 60
    Z = np.tile(np.array([0, 1, 2], dtype=int), n // 3)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    config = GPUBCFConfig(num_burnin=2, num_mcmc=2, num_chains=1, diagnostic_interval=2)

    y_binary = (rng.random(n) < 0.5).astype(np.float32)
    with pytest.raises(NotImplementedError, match=r"fit_hurdle_bcf"):
        _fit_binary_bcf(X, Z, y_binary, propensity, config)

    y_cont = rng.standard_normal(n).astype(np.float32)
    with pytest.raises(NotImplementedError, match=r"fit_hurdle_bcf"):
        _fit_continuous_bcf(X, Z, y_cont, propensity, config)


# ============== Layer 2: End-to-End Numerical Fingerprints ==============
# `@pytest.mark.gpu` — skipped at collection time when no CUDA-capable JAX backend
# is present. Locks aggregate statistics from tiny seeded fits to BASELINE_* within
# `1e-3` tolerance. Tests added in group 4 of the change.
#
# Single source of truth for synthetic data: each test imports the canonical
# `_generate_*_data` helpers from `_record_baselines.py`. Stage 0 uses
# the same helpers when capturing baselines, so the post-refactor fits below
# are seeded identically to whatever the BASELINE_* dicts captured.
#
# When the BASELINE_* dicts are still empty placeholders (i.e., Stage 0 has not
# yet been run), each test fails loudly with a clear "run Stage 0" message
# rather than skipping silently — this preserves the "zero skipped tests"
# stage-gate rule.


@pytest.mark.gpu
def test_continuous_bcf_fingerprint() -> None:
    """`fit_continuous_bcf_gpu` aggregate statistics match the change-start baseline.

    Locks the four aggregate metrics defined by the gpu-bcf-public-api spec
    scenario "Continuous BCF fingerprint matches baseline" and task 4.1:
    `tau_samples.mean()`, `tau_samples.std()`, the first five elements of
    `mu_samples[:, 0]`, and `sigma2_samples.mean()`. Each compared against the
    pinned `BASELINE_CONTINUOUS` value within absolute tolerance `1e-3`.
    """
    if not BASELINE_CONTINUOUS:
        pytest.fail(
            "BASELINE_CONTINUOUS is empty — run Stage 0 (task 6.1) to capture "
            "baselines via `_record_baselines.py` and paste the output "
            "into BASELINE_CONTINUOUS at the top of this file before this test "
            "can verify against the lock."
        )

    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.continuous import _fit_continuous_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_continuous_data,
    )

    X, Z, y, propensity = _generate_continuous_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = _fit_continuous_bcf(X, Z, y, propensity, config)

    actual_tau_mean = float(result.tau_samples.mean())
    expected_tau_mean = BASELINE_CONTINUOUS["tau_mean"]
    assert abs(actual_tau_mean - expected_tau_mean) < 1e-3, (
        f"continuous tau_samples.mean() drifted: actual={actual_tau_mean!r}, "
        f"baseline={expected_tau_mean!r}, diff={actual_tau_mean - expected_tau_mean!r}."
    )

    actual_tau_std = float(result.tau_samples.std())
    expected_tau_std = BASELINE_CONTINUOUS["tau_std"]
    assert abs(actual_tau_std - expected_tau_std) < 1e-3, (
        f"continuous tau_samples.std() drifted: actual={actual_tau_std!r}, "
        f"baseline={expected_tau_std!r}, diff={actual_tau_std - expected_tau_std!r}."
    )

    actual_mu_first5 = np.asarray(result.mu_samples[:5, 0], dtype=np.float32)
    expected_mu_first5 = np.asarray(BASELINE_CONTINUOUS["mu_first5"], dtype=np.float32)
    np.testing.assert_allclose(
        actual_mu_first5,
        expected_mu_first5,
        atol=1e-3,
        err_msg=(
            f"continuous mu_samples[:5, 0] drifted from baseline: "
            f"actual={actual_mu_first5!r}, baseline={expected_mu_first5!r}."
        ),
    )

    actual_sigma2_mean = float(result.sigma2_samples.mean())
    expected_sigma2_mean = BASELINE_CONTINUOUS["sigma2_mean"]
    assert abs(actual_sigma2_mean - expected_sigma2_mean) < 1e-3, (
        f"continuous sigma2_samples.mean() drifted: actual={actual_sigma2_mean!r}, "
        f"baseline={expected_sigma2_mean!r}, "
        f"diff={actual_sigma2_mean - expected_sigma2_mean!r}."
    )


@pytest.mark.gpu
def test_binary_bcf_fingerprint() -> None:
    """`fit_binary_bcf_gpu` aggregate statistics match the change-start baseline.

    Locks the three aggregate metrics defined by the gpu-bcf-public-api spec
    scenario "Binary BCF fingerprint matches baseline" and task 4.2:
    `tau_samples.mean()`, `tau_samples.std()`, and the first five elements of
    `mu_samples[:, 0]`. Each compared against the pinned `BASELINE_BINARY`
    value within absolute tolerance `1e-3`.
    """
    if not BASELINE_BINARY:
        pytest.fail(
            "BASELINE_BINARY is empty — run Stage 0 (task 6.1) to capture "
            "baselines via `_record_baselines.py` and paste the output "
            "into BASELINE_BINARY at the top of this file before this test "
            "can verify against the lock."
        )

    import numpy as np

    from pytyche.bcf.binary import _fit_binary_bcf
    from pytyche.bcf.config import GPUBCFConfig

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_binary_data,
    )

    X, Z, y_binary, propensity = _generate_binary_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = _fit_binary_bcf(X, Z, y_binary, propensity, config)

    actual_tau_mean = float(result.tau_samples.mean())
    expected_tau_mean = BASELINE_BINARY["tau_mean"]
    assert abs(actual_tau_mean - expected_tau_mean) < 1e-3, (
        f"binary tau_samples.mean() drifted: actual={actual_tau_mean!r}, "
        f"baseline={expected_tau_mean!r}, diff={actual_tau_mean - expected_tau_mean!r}."
    )

    actual_tau_std = float(result.tau_samples.std())
    expected_tau_std = BASELINE_BINARY["tau_std"]
    assert abs(actual_tau_std - expected_tau_std) < 1e-3, (
        f"binary tau_samples.std() drifted: actual={actual_tau_std!r}, "
        f"baseline={expected_tau_std!r}, diff={actual_tau_std - expected_tau_std!r}."
    )

    actual_mu_first5 = np.asarray(result.mu_samples[:5, 0], dtype=np.float32)
    expected_mu_first5 = np.asarray(BASELINE_BINARY["mu_first5"], dtype=np.float32)
    np.testing.assert_allclose(
        actual_mu_first5,
        expected_mu_first5,
        atol=1e-3,
        err_msg=(
            f"binary mu_samples[:5, 0] drifted from baseline: "
            f"actual={actual_mu_first5!r}, baseline={expected_mu_first5!r}."
        ),
    )


@pytest.mark.gpu
def test_hurdle_bcf_composed_fingerprint() -> None:
    """`fit_hurdle_bcf_gpu` (composed-from-independent path) fingerprint.

    Locks the three aggregate metrics defined by the gpu-bcf-public-api spec
    scenario "Composed hurdle BCF fingerprint matches baseline" and task 4.3:
    `rpv_cate_samples.mean()`, `rpv_cate_samples.std()`, and the first five
    elements of `rpv_cate_samples[:, 0]`. Each compared against the pinned
    `BASELINE_HURDLE` value within absolute tolerance `1e-3`.

    `fit_hurdle_bcf_gpu` returns a `dict` (the composed Phase-3 path, distinct
    from the joint-tree Phase-4 `fit_joint_hurdle_bcf_gpu` which returns a
    `JointGPUBCFResult` dataclass), so we access `result["rpv_cate_samples"]`
    via dict subscript rather than attribute access.
    """
    if not BASELINE_HURDLE:
        pytest.fail(
            "BASELINE_HURDLE is empty — run Stage 0 (task 6.1) to capture "
            "baselines via `_record_baselines.py` and paste the output "
            "into BASELINE_HURDLE at the top of this file before this test "
            "can verify against the lock."
        )

    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.compose import _fit_independent_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = _fit_independent_hurdle_bcf(X, Z, Y_rev, propensity, config)
    rpv_samples = np.asarray(result["rpv_cate_samples"])

    actual_mean = float(rpv_samples.mean())
    expected_mean = BASELINE_HURDLE["rpv_cate_mean"]
    assert abs(actual_mean - expected_mean) < 1e-3, (
        f"hurdle rpv_cate_samples.mean() drifted: actual={actual_mean!r}, "
        f"baseline={expected_mean!r}, diff={actual_mean - expected_mean!r}."
    )

    actual_std = float(rpv_samples.std())
    expected_std = BASELINE_HURDLE["rpv_cate_std"]
    assert abs(actual_std - expected_std) < 1e-3, (
        f"hurdle rpv_cate_samples.std() drifted: actual={actual_std!r}, "
        f"baseline={expected_std!r}, diff={actual_std - expected_std!r}."
    )

    actual_first5 = np.asarray(rpv_samples[:5, 0], dtype=np.float32)
    expected_first5 = np.asarray(
        BASELINE_HURDLE["rpv_cate_first5"], dtype=np.float32
    )
    np.testing.assert_allclose(
        actual_first5,
        expected_first5,
        atol=1e-3,
        err_msg=(
            f"hurdle rpv_cate_samples[:5, 0] drifted from baseline: "
            f"actual={actual_first5!r}, baseline={expected_first5!r}."
        ),
    )


@pytest.mark.gpu
def test_joint_hurdle_bcf_single_chain_fingerprint() -> None:
    """`fit_joint_hurdle_bcf_gpu` (single chain) aggregate statistics match the baseline.

    Locks the eight aggregate metrics defined by the gpu-bcf-public-api spec
    scenario "Joint hurdle BCF fingerprint matches baseline" and task 4.4:
    `rpv_cate_samples.mean()`, `rpv_cate_samples.std()`, the first five elements
    of `rpv_cate_samples[:, 0]`, `tau0_samples.mean()`, and the first five
    elements of `p0_mean`, `p1_mean`, `sev0_mean`, `sev1_mean`. Each compared
    against the pinned `BASELINE_JOINT_SINGLE` value within absolute tolerance
    `1e-3`.

    Config matches `record_joint_single` in `_record_baselines.py`:
    `num_chains=1`, `retain_channel_samples=True` (the latter is required so
    `p*_mean` / `sev*_mean` are populated on the result).
    """
    if not BASELINE_JOINT_SINGLE:
        pytest.fail(
            "BASELINE_JOINT_SINGLE is empty — run Stage 0 (task 6.1) to capture "
            "baselines via `_record_baselines.py` and paste the output "
            "into BASELINE_JOINT_SINGLE at the top of this file before this test "
            "can verify against the lock."
        )

    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        **_SMALL_FIT_KWARGS, num_chains=1, retain_channel_samples=True
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    rpv_samples = np.asarray(result.rpv_cate_samples)

    actual_mean = float(rpv_samples.mean())
    expected_mean = BASELINE_JOINT_SINGLE["rpv_cate_mean"]
    assert abs(actual_mean - expected_mean) < 1e-3, (
        f"joint single rpv_cate_samples.mean() drifted: actual={actual_mean!r}, "
        f"baseline={expected_mean!r}, diff={actual_mean - expected_mean!r}."
    )

    actual_std = float(rpv_samples.std())
    expected_std = BASELINE_JOINT_SINGLE["rpv_cate_std"]
    assert abs(actual_std - expected_std) < 1e-3, (
        f"joint single rpv_cate_samples.std() drifted: actual={actual_std!r}, "
        f"baseline={expected_std!r}, diff={actual_std - expected_std!r}."
    )

    actual_first5 = np.asarray(rpv_samples[:5, 0], dtype=np.float32)
    expected_first5 = np.asarray(
        BASELINE_JOINT_SINGLE["rpv_cate_first5"], dtype=np.float32
    )
    np.testing.assert_allclose(
        actual_first5,
        expected_first5,
        atol=1e-3,
        err_msg=(
            f"joint single rpv_cate_samples[:5, 0] drifted from baseline: "
            f"actual={actual_first5!r}, baseline={expected_first5!r}."
        ),
    )

    actual_tau0_mean = float(np.asarray(result.tau0_samples).mean())
    expected_tau0_mean = BASELINE_JOINT_SINGLE["tau0_mean"]
    assert abs(actual_tau0_mean - expected_tau0_mean) < 1e-3, (
        f"joint single tau0_samples.mean() drifted: actual={actual_tau0_mean!r}, "
        f"baseline={expected_tau0_mean!r}, "
        f"diff={actual_tau0_mean - expected_tau0_mean!r}."
    )

    for key, attr in (
        ("p0_first5", "p0_mean"),
        ("p1_first5", "p1_mean"),
        ("sev0_first5", "sev0_mean"),
        ("sev1_first5", "sev1_mean"),
    ):
        actual_arr = np.asarray(getattr(result, attr)[:5], dtype=np.float32)
        expected_arr = np.asarray(BASELINE_JOINT_SINGLE[key], dtype=np.float32)
        np.testing.assert_allclose(
            actual_arr,
            expected_arr,
            atol=1e-3,
            err_msg=(
                f"joint single result.{attr}[:5] drifted from baseline: "
                f"actual={actual_arr!r}, baseline={expected_arr!r}."
            ),
        )


@pytest.mark.gpu
def test_joint_hurdle_bcf_multi_chain_fingerprint() -> None:
    """`fit_joint_hurdle_bcf_gpu` (4 chains) shape lock and aggregate fingerprint.

    Locks the metrics defined by the gpu-bcf-public-api spec scenario
    "Multi-chain output preserves expected shape" and task 4.5:
    - `result.rpv_cate_samples.shape == BASELINE_JOINT_MULTI["rpv_cate_shape"]`
      (the spec lock is `(n, num_mcmc * num_chains)`; we use the BASELINE shape
      rather than a hardcoded tuple so the lock follows canonical-data/config
      drift consistently)
    - `result.num_chains == 4`
    - `rpv_cate_samples.mean()`, `rpv_cate_samples.std()`, and
      `rpv_cate_samples[:5, 0]` match `BASELINE_JOINT_MULTI` within `1e-3`.

    Config matches `record_joint_multi` in `_record_baselines.py`:
    same as the single-chain fingerprint above but with `num_chains=4`.
    """
    if not BASELINE_JOINT_MULTI:
        pytest.fail(
            "BASELINE_JOINT_MULTI is empty — run Stage 0 (task 6.1) to capture "
            "baselines via `_record_baselines.py` and paste the output "
            "into BASELINE_JOINT_MULTI at the top of this file before this test "
            "can verify against the lock."
        )

    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        **_SMALL_FIT_KWARGS, num_chains=4, retain_channel_samples=True
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    rpv_samples = np.asarray(result.rpv_cate_samples)

    expected_shape = tuple(BASELINE_JOINT_MULTI["rpv_cate_shape"])
    actual_shape = tuple(rpv_samples.shape)
    assert actual_shape == expected_shape, (
        f"joint multi rpv_cate_samples.shape drifted: actual={actual_shape!r}, "
        f"baseline={expected_shape!r}. The spec locks shape "
        "(n, num_mcmc * num_chains) — n=200 from canonical hurdle data, "
        "num_mcmc=30 from _SMALL_FIT_KWARGS, num_chains=4 → expected (200, 120)."
    )

    assert result.num_chains == 4, (
        f"joint multi result.num_chains drifted: actual={result.num_chains!r}, "
        "expected 4 (config explicitly sets num_chains=4)."
    )

    actual_mean = float(rpv_samples.mean())
    expected_mean = BASELINE_JOINT_MULTI["rpv_cate_mean"]
    assert abs(actual_mean - expected_mean) < 1e-3, (
        f"joint multi rpv_cate_samples.mean() drifted: actual={actual_mean!r}, "
        f"baseline={expected_mean!r}, diff={actual_mean - expected_mean!r}."
    )

    actual_std = float(rpv_samples.std())
    expected_std = BASELINE_JOINT_MULTI["rpv_cate_std"]
    assert abs(actual_std - expected_std) < 1e-3, (
        f"joint multi rpv_cate_samples.std() drifted: actual={actual_std!r}, "
        f"baseline={expected_std!r}, diff={actual_std - expected_std!r}."
    )

    actual_first5 = np.asarray(rpv_samples[:5, 0], dtype=np.float32)
    expected_first5 = np.asarray(
        BASELINE_JOINT_MULTI["rpv_cate_first5"], dtype=np.float32
    )
    np.testing.assert_allclose(
        actual_first5,
        expected_first5,
        atol=1e-3,
        err_msg=(
            f"joint multi rpv_cate_samples[:5, 0] drifted from baseline: "
            f"actual={actual_first5!r}, baseline={expected_first5!r}."
        ),
    )


@pytest.mark.gpu
def test_joint_hurdle_bcf_legacy_per_leaf_gamma_single_chain() -> None:
    """`fit_joint_hurdle_bcf` with explicit `per_leaf_gamma=True` matches the legacy NG baseline.

    Pinned by the gpu-hurdle-parallel-lml change, scenario "Joint hurdle BCF
    (legacy per_leaf_gamma=True path) fingerprint matches preserved baseline".
    Same canonical fixture as the single-chain default test, but config sets
    `per_leaf_gamma=True` so the result must reproduce `BASELINE_JOINT_SINGLE_NG`
    (the pre-change Normal-Gamma per-leaf precision behaviour).
    """
    if not BASELINE_JOINT_SINGLE_NG:
        pytest.fail("BASELINE_JOINT_SINGLE_NG is empty; capture via _record_baselines.py.")

    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        **_SMALL_FIT_KWARGS, num_chains=1, retain_channel_samples=True,
        per_leaf_gamma=True,
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    rpv_samples = np.asarray(result.rpv_cate_samples)

    assert abs(float(rpv_samples.mean()) - BASELINE_JOINT_SINGLE_NG["rpv_cate_mean"]) < 1e-3
    assert abs(float(rpv_samples.std()) - BASELINE_JOINT_SINGLE_NG["rpv_cate_std"]) < 1e-3
    np.testing.assert_allclose(
        np.asarray(rpv_samples[:5, 0], dtype=np.float32),
        np.asarray(BASELINE_JOINT_SINGLE_NG["rpv_cate_first5"], dtype=np.float32),
        atol=1e-3,
    )
    assert abs(float(np.asarray(result.tau0_samples).mean())
               - BASELINE_JOINT_SINGLE_NG["tau0_mean"]) < 1e-3
    for key, attr in (
        ("p0_first5", "p0_mean"),
        ("p1_first5", "p1_mean"),
        ("sev0_first5", "sev0_mean"),
        ("sev1_first5", "sev1_mean"),
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(result, attr)[:5], dtype=np.float32),
            np.asarray(BASELINE_JOINT_SINGLE_NG[key], dtype=np.float32),
            atol=1e-3,
        )


@pytest.mark.gpu
def test_joint_hurdle_bcf_legacy_per_leaf_gamma_multi_chain() -> None:
    """`fit_joint_hurdle_bcf` (4 chains) with `per_leaf_gamma=True` matches `BASELINE_JOINT_MULTI_NG`."""
    if not BASELINE_JOINT_MULTI_NG:
        pytest.fail("BASELINE_JOINT_MULTI_NG is empty; capture via _record_baselines.py.")

    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        **_SMALL_FIT_KWARGS, num_chains=4, retain_channel_samples=True,
        per_leaf_gamma=True,
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    rpv_samples = np.asarray(result.rpv_cate_samples)

    assert tuple(rpv_samples.shape) == tuple(BASELINE_JOINT_MULTI_NG["rpv_cate_shape"])
    assert result.num_chains == 4
    assert abs(float(rpv_samples.mean()) - BASELINE_JOINT_MULTI_NG["rpv_cate_mean"]) < 1e-3
    assert abs(float(rpv_samples.std()) - BASELINE_JOINT_MULTI_NG["rpv_cate_std"]) < 1e-3
    np.testing.assert_allclose(
        np.asarray(rpv_samples[:5, 0], dtype=np.float32),
        np.asarray(BASELINE_JOINT_MULTI_NG["rpv_cate_first5"], dtype=np.float32),
        atol=1e-3,
    )


# ============== Layer 3: Module-Level Invariants ==============
# `@pytest.mark.gpu` — JIT cache hit, RPV decomposition identity, probability bounds,
# variance positivity, multi-chain shape. Tests added in group 5 of the change.


@pytest.mark.gpu
def test_chunk_function_cache_hits_on_identical_config() -> None:
    """Calling `fit_joint_hurdle_bcf_gpu` twice with identical config and shape
    does not grow the module-level chunk function cache.

    Locks the invariant per the gpu-bcf-public-api spec scenario "Chunk function
    cache hits on identical config" and task 5.1: the JIT-compiled chunk
    functions are keyed by config + input shape, so a second call with the same
    inputs must reuse the cached pair (no recompilation).

    Implementation: run two fits with identical config and inputs, assert the
    cache size after the second equals the size after the first. This is the
    literal spec scenario — no recompilation on identical second call. We do
    NOT assert that the first call grows the cache, because earlier Layer 2
    tests in the same session populate the cache with the same canonical
    config, so the first call here is itself a cache hit (which is fine and
    actually demonstrates the cache works across tests). All we need is: a
    second call with the same config does not add to the cache.

    Unlike the Layer 2 fingerprint tests, this test does not depend on the
    `BASELINE_*` dicts — it exercises module-level invariants on real fits.
    """
    import pytyche.bcf.hurdle.orchestration as _orch
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        **_SMALL_FIT_KWARGS, num_chains=1, retain_channel_samples=True
    )

    _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    size_after_first = len(_orch._chunk_fn_cache)

    _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    size_after_second = len(_orch._chunk_fn_cache)

    assert size_after_second == size_after_first, (
        f"chunk function cache grew on the second fit with identical config "
        f"and input shape (size_after_first={size_after_first}, "
        f"size_after_second={size_after_second}); the cache key in "
        "`_get_chunk_fns` is no longer stable across identical calls — "
        "spec scenario 'Chunk function cache hits on identical config' violated."
    )


# Shared joint-hurdle fit for the Layer 3 invariant tests below (5.2/5.3/5.4).
# A single `fit_joint_hurdle_bcf_gpu` call costs ~30–60s on the canonical dev
# GPU; running three independent fits would multiply that ~3x for the same
# invariants. Module-scoped fixture amortizes one fit across the three tests.
#
# The fit is configured to mirror `record_joint_single` in
# `_record_baselines.py` (single chain, retain_channel_samples=True) so
# the channel-sample fields used by tests 5.2 and 5.3 are populated.
#
# Fixtures don't inherit pytest markers, so this fixture is "GPU-only" by
# virtue of being consumed exclusively from `@pytest.mark.gpu` tests below.
# pytest will only instantiate it when those tests are selected — i.e., inside
# the GPU container. The lazy imports keep CPU collection cheap.
@pytest.fixture(scope="module")
def _joint_hurdle_with_channels():  # pyright: ignore  # pytest fixture discovered by name
    """One joint-hurdle fit shared across Layer 3 invariant tests 5.2/5.3/5.4.

    Returns a `JointGPUBCFResult` with `retain_channel_samples=True` so callers
    can assert on `p0_samples`, `p1_samples`, `sev0_samples`, `sev1_samples` in
    addition to `rpv_cate_samples` and `tau0_samples`.
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        **_SMALL_FIT_KWARGS, num_chains=1, retain_channel_samples=True
    )
    return _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)


@pytest.mark.gpu
def test_rpv_decomposition_identity_per_draw(_joint_hurdle_with_channels) -> None:
    """`rpv_cate_samples` equals `p1*sev1 - p0*sev0` exactly, per-draw and per-visitor.

    Locks the algebraic identity per the gpu-bcf-public-api spec scenario
    "RPV decomposition identity holds in joint hurdle fit (exact per-draw)" and
    task 5.2: this is not a Jensen approximation — the joint hurdle fit composes
    `rpv_cate_samples` from the retained channel samples by construction, so the
    identity must hold within float32 numerical precision (`1e-5` absolute).

    A failure here means either:
    1. The composition no longer happens at the per-draw level (e.g., it now
       collapses through posterior means somewhere), or
    2. `retain_channel_samples=True` returns a different set of samples than the
       ones used to compose `rpv_cate_samples`.

    Either way, this is a real contract violation, not a tolerance-tuning issue.
    """
    import numpy as np

    result = _joint_hurdle_with_channels
    expected = (
        np.asarray(result.p1_samples) * np.asarray(result.sev1_samples)
        - np.asarray(result.p0_samples) * np.asarray(result.sev0_samples)
    )
    np.testing.assert_allclose(
        np.asarray(result.rpv_cate_samples),
        expected,
        atol=1e-5,
        err_msg=(
            "Per-draw RPV decomposition identity violated: "
            "result.rpv_cate_samples must equal "
            "result.p1_samples * result.sev1_samples "
            "- result.p0_samples * result.sev0_samples "
            "within 1e-5 absolute tolerance for every draw and every visitor "
            "(spec: 'RPV decomposition identity holds in joint hurdle fit "
            "(exact per-draw)'). The composition is exact at the per-draw level "
            "by construction — a mismatch indicates a real implementation drift."
        ),
    )


@pytest.mark.gpu
def test_probability_samples_in_unit_interval(_joint_hurdle_with_channels) -> None:
    """`p0_samples`, `p1_samples`, `p0_mean`, `p1_mean` are all in `[0, 1]`.

    Locks the unit-interval invariant per the gpu-bcf-public-api spec scenario
    "Probability outputs stay in unit interval" and task 5.3: the probit-CDF
    construction guarantees this mathematically; if it fails, something has
    bypassed the CDF (e.g., raw latent values leaking into `p*_samples`).
    """
    import numpy as np

    result = _joint_hurdle_with_channels

    p0_samples = np.asarray(result.p0_samples)
    p1_samples = np.asarray(result.p1_samples)
    p0_mean = np.asarray(result.p0_mean)
    p1_mean = np.asarray(result.p1_mean)

    p0_smin, p0_smax = float(p0_samples.min()), float(p0_samples.max())
    assert p0_smin >= 0.0 and p0_smax <= 1.0, (
        f"p0_samples out of [0, 1]: min={p0_smin!r}, max={p0_smax!r}. "
        "Probability draws must lie in the unit interval (probit CDF output)."
    )

    p1_smin, p1_smax = float(p1_samples.min()), float(p1_samples.max())
    assert p1_smin >= 0.0 and p1_smax <= 1.0, (
        f"p1_samples out of [0, 1]: min={p1_smin!r}, max={p1_smax!r}. "
        "Probability draws must lie in the unit interval (probit CDF output)."
    )

    p0_mmin, p0_mmax = float(p0_mean.min()), float(p0_mean.max())
    assert p0_mmin >= 0.0 and p0_mmax <= 1.0, (
        f"p0_mean out of [0, 1]: min={p0_mmin!r}, max={p0_mmax!r}. "
        "Posterior-mean conversion probabilities must lie in [0, 1]."
    )

    p1_mmin, p1_mmax = float(p1_mean.min()), float(p1_mean.max())
    assert p1_mmin >= 0.0 and p1_mmax <= 1.0, (
        f"p1_mean out of [0, 1]: min={p1_mmin!r}, max={p1_mmax!r}. "
        "Posterior-mean conversion probabilities must lie in [0, 1]."
    )


@pytest.mark.gpu
def test_variance_traces_strictly_positive(_joint_hurdle_with_channels) -> None:
    """`tau0_samples > 0` and `sigma2_samples = 1/tau0_samples > 0` strictly.

    Locks the variance positivity invariant per the gpu-bcf-public-api spec
    scenario "Variance traces are strictly positive" and task 5.4: `tau0` is a
    Gamma-distributed precision parameter and must be strictly positive at every
    posterior draw. `sigma2_samples` is a property returning `1.0 / tau0_samples`;
    its strict positivity is implied by `tau0 > 0` but we assert it directly so
    the failure mode (if it ever occurs) is unambiguous.

    This test reuses `_joint_hurdle_with_channels` even though it doesn't need
    channel samples — sharing the fixture amortizes the fit cost across all
    three Layer 3 invariant tests.
    """
    import numpy as np

    result = _joint_hurdle_with_channels

    tau0 = np.asarray(result.tau0_samples)
    tau0_min = float(tau0.min())
    assert tau0_min > 0.0, (
        f"tau0_samples min was {tau0_min!r}, expected > 0. "
        "tau0 is a Gamma-distributed precision and must be strictly positive "
        "at every posterior draw."
    )

    sigma2 = np.asarray(result.sigma2_samples)
    sigma2_min = float(sigma2.min())
    assert sigma2_min > 0.0, (
        f"sigma2_samples min was {sigma2_min!r}, expected > 0. "
        "sigma2_samples = 1/tau0_samples must be strictly positive — implied by "
        "tau0 > 0 but asserted directly to disambiguate failure mode."
    )


# --- Phase 6a: per-arm composition kernel ---
# Sub-batch 6a covers THREE deliverables:
#
# (A) JointGPUBCFResult dataclass scaffold — `p_samples`, `sev_samples` fields added
#     AFTER `sev1_samples`, and the four paired-mean fields typed as
#     `np.ndarray | None`.  The inventory snapshot update above (RESULT_FIELDS_SNAPSHOTS)
#     makes `test_postrename_result_dataclass_field_inventories` go RED until the
#     dataclass is changed.
#
# (B) `_hurdle_evaluate_dual_forest` shape-polymorphism confirmation — the gather
#     `at[li]` on (num_trees, tree_size, K-1) trees already returns (n, K-1); this
#     test CONFIRMS that (GREEN both before and after 6a impl).
#
# (C) `_compose_rpv_cate_jax` MV path — a new `_compose_rpv_cate_jax_mv` function
#     dispatched when `tau_b.ndim == 4`.  Three tests: K=2 byte-identity guard
#     (GREEN before and after), reduction-to-scalar at K=2 (RED before impl),
#     K=3 properties (RED before impl).


def test_hurdle_evaluate_dual_forest_returns_kminus1_vector() -> None:
    """CONFIRMATION (GREEN before and after 6a): `_hurdle_evaluate_dual_forest` is shape-polymorphic.

    The gather `jax.vmap(lambda at, li: at[li])(alpha_trees, leaf_indices)` already
    handles a trailing K-1 axis without changes because `at[li]` gathers ROWS from
    `at`, and if `at` has shape `(tree_size, K-1)` then `at[li]` has shape `(n, K-1)`.
    Summing over axis=0 contracts the tree axis, leaving `(n, K-1)`.

    This test is intentionally a CONFIRMATION (expected to pass even before any 6a
    implementation): it verifies that the existing gather is already polymorphic, so
    the implementer does NOT need to change `_hurdle_evaluate_dual_forest` itself.
    If this test turns RED something else has regressed.

    Two sub-cases:
    1. MV trees `(num_trees, tree_size, K-1)` → output `(n, K-1)` with correct values.
    2. Scalar trees `(num_trees, tree_size)` → output `(n,)` with correct values (regression guard).

    Hand-built arrays: num_trees=3, tree_size=4, n=5, K-1=2.
    All float32 (production dtype).
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.kernels import _hurdle_evaluate_dual_forest

    num_trees = 3
    tree_size = 4
    n = 5
    K_minus_1 = 2

    # Hand-construct alpha_trees (num_trees, tree_size, K-1) with distinct values.
    # Values chosen so the manual gather sum is easy to verify.
    alpha_np = np.arange(num_trees * tree_size * K_minus_1, dtype=np.float32).reshape(
        num_trees, tree_size, K_minus_1
    )
    beta_np = (alpha_np + 100.0).astype(np.float32)

    # leaf_indices (num_trees, n): each tree assigns observations to leaves.
    # Deterministic: tree t assigns obs i to leaf (i + t) % tree_size.
    leaf_idx_np = np.array(
        [[(i + t) % tree_size for i in range(n)] for t in range(num_trees)],
        dtype=np.uint8,
    )

    alpha_trees = jnp.asarray(alpha_np)
    beta_trees = jnp.asarray(beta_np)
    leaf_indices = jnp.asarray(leaf_idx_np)

    conv_pred, sev_pred = _hurdle_evaluate_dual_forest(leaf_indices, alpha_trees, beta_trees)

    # ---- MV output shape: (n, K-1) ----
    assert conv_pred.shape == (n, K_minus_1), (
        f"MV alpha_trees (num_trees, tree_size, K-1): conv_pred shape must be "
        f"({n}, {K_minus_1}), got {conv_pred.shape!r}. The gather `at[li]` returns "
        f"(n, K-1) per tree; summing over tree axis gives (n, K-1)."
    )
    assert sev_pred.shape == (n, K_minus_1), (
        f"MV beta_trees: sev_pred shape must be ({n}, {K_minus_1}), got {sev_pred.shape!r}."
    )

    # ---- MV output values: manual gather sum ----
    # For each obs i, conv_pred[i] = sum_t alpha_np[t, leaf_idx_np[t, i], :]
    expected_conv = np.zeros((n, K_minus_1), dtype=np.float32)
    expected_sev = np.zeros((n, K_minus_1), dtype=np.float32)
    for t in range(num_trees):
        for i in range(n):
            leaf = leaf_idx_np[t, i]
            expected_conv[i] += alpha_np[t, leaf]
            expected_sev[i] += beta_np[t, leaf]

    np.testing.assert_allclose(
        np.asarray(conv_pred),
        expected_conv,
        atol=1e-5,
        err_msg=(
            "MV conv_pred must equal the manually-summed gathered leaves "
            "(sum over trees of alpha_trees[t, leaf_indices[t, i], :] for each obs i)."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(sev_pred),
        expected_sev,
        atol=1e-5,
        err_msg=(
            "MV sev_pred must equal the manually-summed gathered leaves "
            "(sum over trees of beta_trees[t, leaf_indices[t, i], :] for each obs i)."
        ),
    )

    # ---- Scalar sub-case: trees (num_trees, tree_size) → output (n,) ----
    alpha_scalar = jnp.asarray(
        np.arange(num_trees * tree_size, dtype=np.float32).reshape(num_trees, tree_size)
    )
    beta_scalar = alpha_scalar + 100.0

    conv_s, sev_s = _hurdle_evaluate_dual_forest(leaf_indices, alpha_scalar, beta_scalar)

    assert conv_s.shape == (n,), (
        f"Scalar alpha_trees (num_trees, tree_size): conv_pred shape must be ({n},), "
        f"got {conv_s.shape!r}."
    )
    assert sev_s.shape == (n,), (
        f"Scalar beta_trees: sev_pred shape must be ({n},), got {sev_s.shape!r}."
    )

    expected_conv_s = np.zeros(n, dtype=np.float32)
    expected_sev_s = np.zeros(n, dtype=np.float32)
    alpha_scalar_np = np.asarray(alpha_scalar)
    beta_scalar_np = np.asarray(beta_scalar)
    for t in range(num_trees):
        for i in range(n):
            leaf = leaf_idx_np[t, i]
            expected_conv_s[i] += alpha_scalar_np[t, leaf]
            expected_sev_s[i] += beta_scalar_np[t, leaf]

    np.testing.assert_allclose(
        np.asarray(conv_s),
        expected_conv_s,
        atol=1e-5,
        err_msg=(
            "Scalar conv_pred must equal the manually-summed gathered scalar leaves."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(sev_s),
        expected_sev_s,
        atol=1e-5,
        err_msg=(
            "Scalar sev_pred must equal the manually-summed gathered scalar leaves."
        ),
    )


def test_compose_rpv_cate_k2_guard() -> None:
    """GUARD (GREEN before and after 6a): `_compose_rpv_cate_jax` K=2 path returns the existing 9-tuple.

    Pins the K=2 path's arity, shapes, and structural bounds after the MV dispatch
    is added. tau_b.ndim == 3 (S, C, n) → the existing code path is followed; the
    new MV dispatch `if tau_b.ndim == 4` does NOT fire. (Value-level K=2
    preservation is pinned by the GPU Layer-2 fingerprints, not here.)

    Asserts:
    - Return is a 9-tuple.
    - rpv_cate.shape == (S, C, n).
    - p0.shape == p1.shape == (S, C, n).
    - sev0.shape == sev1.shape == (S, C, n).
    - p0_sum.shape == p1_sum.shape == sev0_sum.shape == sev1_sum.shape == (n,).
    - 0 <= p0, p1 <= 1 element-wise (probability bounds).
    - sev0, sev1 > 0 element-wise (positive severity).

    Hand-built float32 inputs: S=2, C=2, n=4.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.hurdle.compose import _compose_rpv_cate_jax

    rng = np.random.default_rng(202606096001)
    S, C, n = 2, 2, 4

    mu_b = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    tau_b = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    mu_c = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    tau_c = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    s2 = jnp.asarray(np.abs(rng.standard_normal((S, C))), dtype=jnp.float32)

    result = _compose_rpv_cate_jax(mu_b, tau_b, mu_c, tau_c, s2)

    assert isinstance(result, tuple) and len(result) == 9, (
        f"K=2 path must return a 9-tuple; got type={type(result)!r} len={len(result)}"
    )
    rpv_cate, p0, p1, sev0, sev1, p0_sum, p1_sum, sev0_sum, sev1_sum = result

    assert rpv_cate.shape == (S, C, n), (
        f"K=2 rpv_cate must have shape ({S}, {C}, {n}); got {rpv_cate.shape!r}"
    )
    assert p0.shape == (S, C, n), f"K=2 p0 shape must be ({S},{C},{n}); got {p0.shape!r}"
    assert p1.shape == (S, C, n), f"K=2 p1 shape must be ({S},{C},{n}); got {p1.shape!r}"
    assert sev0.shape == (S, C, n), f"K=2 sev0 shape must be ({S},{C},{n}); got {sev0.shape!r}"
    assert sev1.shape == (S, C, n), f"K=2 sev1 shape must be ({S},{C},{n}); got {sev1.shape!r}"
    assert p0_sum.shape == (n,), f"K=2 p0_sum must be ({n},); got {p0_sum.shape!r}"
    assert p1_sum.shape == (n,), f"K=2 p1_sum must be ({n},); got {p1_sum.shape!r}"
    assert sev0_sum.shape == (n,), f"K=2 sev0_sum must be ({n},); got {sev0_sum.shape!r}"
    assert sev1_sum.shape == (n,), f"K=2 sev1_sum must be ({n},); got {sev1_sum.shape!r}"

    # Probability bounds.
    p0_np = np.asarray(p0)
    p1_np = np.asarray(p1)
    assert np.all(p0_np >= 0.0) and np.all(p0_np <= 1.0), (
        "K=2: p0 must satisfy 0 <= p0 <= 1 element-wise."
    )
    assert np.all(p1_np >= 0.0) and np.all(p1_np <= 1.0), (
        "K=2: p1 must satisfy 0 <= p1 <= 1 element-wise."
    )

    # Positive severity.
    assert np.all(np.asarray(sev0) > 0.0), "K=2: sev0 must be > 0 element-wise."
    assert np.all(np.asarray(sev1) > 0.0), "K=2: sev1 must be > 0 element-wise."


def test_compose_rpv_cate_mv_reduces_to_scalar_at_k2() -> None:
    """KILLER RED: MV path at K-1=1 (K=2 in MV form) reproduces the scalar K=2 contrast.

    Must FAIL before `_compose_rpv_cate_jax_mv` is implemented: calling
    `_compose_rpv_cate_jax` with a 4-D tau (tau_b.ndim==4) currently errors or
    broadcasts incorrectly.

    This is the DEGENERATE REDUCTION TEST: wrapping the scalar K=2 tau as a (S,C,n,1)
    tensor and routing through the MV dispatch must yield a result mathematically
    identical to the scalar path.  If the MV math is wrong (wrong sign on b0/b1,
    wrong sum axis, wrong s2 broadcast), this test will catch it because the oracle
    (scalar path) is already validated.

    Construction:
    - Use the same (S, C, n) inputs as `test_compose_rpv_cate_k2_guard`.
    - tau_b_mv = tau_b[..., None]  shape (S, C, n, 1)  — single contrast column
    - tau_c_mv = tau_c[..., None]  shape (S, C, n, 1)

    Call `_compose_rpv_cate_jax(mu_b, tau_b_mv, mu_c, tau_c_mv, s2)` — the
    `tau_b.ndim == 4` guard routes to the MV path.

    MV path at K-1=1:
      arm 0 (control): tau-contrib = -0.5 * sum(tau, axis=-1) = -0.5 * tau_b[...,0]
        → p_mv[...,0] = ndtr(mu_b - 0.5*tau_b[...,0]) = p0_scalar
      arm 1 (single treatment): tau-contrib = +0.5 * tau_b[..., 0]
        → p_mv[...,1] = ndtr(mu_b + 0.5*tau_b[...,0]) = p1_scalar
      rpv_cate_mv[..., 0] = p_mv[...,1]*sev_mv[...,1] - p_mv[...,0]*sev_mv[...,0]
                           = p1_scalar*sev1_scalar - p0_scalar*sev0_scalar
                           = rpv_cate_scalar

    All assertions within atol=1e-5 (float32 arithmetic).

    Per multi-arm-joint-hurdle-bcf sub-batch 6a spec.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.hurdle.compose import _compose_rpv_cate_jax

    rng = np.random.default_rng(202606096002)
    S, C, n = 2, 2, 4

    mu_b = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    tau_b = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    mu_c = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    tau_c = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    s2 = jnp.asarray(np.abs(rng.standard_normal((S, C))), dtype=jnp.float32)

    # Scalar reference (K=2 path): ndim==3 tau → existing 9-tuple.
    scalar_result = _compose_rpv_cate_jax(mu_b, tau_b, mu_c, tau_c, s2)
    rpv_cate_scalar, p0_scalar, p1_scalar, sev0_scalar, sev1_scalar, _, _, _, _ = scalar_result

    # MV form at K-1=1: wrap tau with a trailing size-1 axis.
    tau_b_mv = tau_b[..., None]  # (S, C, n, 1)
    tau_c_mv = tau_c[..., None]  # (S, C, n, 1)

    # This call must route through the `if tau_b.ndim == 4` dispatch.
    mv_result = _compose_rpv_cate_jax(mu_b, tau_b_mv, mu_c, tau_c_mv, s2)

    # MV path returns a 5-tuple: (rpv_cate, p, sev, p_sum, sev_sum).
    assert isinstance(mv_result, tuple) and len(mv_result) == 5, (
        f"MV path (tau_b.ndim==4) must return a 5-tuple; got len={len(mv_result)}"
    )
    rpv_cate_mv, p_mv, sev_mv, p_sum_mv, sev_sum_mv = mv_result

    # Shapes.
    assert rpv_cate_mv.shape == (S, C, n, 1), (
        f"rpv_cate_mv at K-1=1 must have shape ({S},{C},{n},1); got {rpv_cate_mv.shape!r}"
    )
    assert p_mv.shape == (S, C, n, 2), (
        f"p_mv at K-1=1 must have shape ({S},{C},{n},2); got {p_mv.shape!r}. "
        "The MV path stacks K arms, so p has trailing axis K=K-1+1=2."
    )
    assert sev_mv.shape == (S, C, n, 2), (
        f"sev_mv at K-1=1 must have shape ({S},{C},{n},2); got {sev_mv.shape!r}."
    )
    assert p_sum_mv.shape == (n, 2), (
        f"p_sum_mv at K-1=1 must have shape ({n},2); got {p_sum_mv.shape!r}."
    )
    assert sev_sum_mv.shape == (n, 2), (
        f"sev_sum_mv at K-1=1 must have shape ({n},2); got {sev_sum_mv.shape!r}."
    )

    # Degenerate reduction: arm 0 = control, arm 1 = single treatment.
    np.testing.assert_allclose(
        np.asarray(p_mv[..., 0]),
        np.asarray(p0_scalar),
        atol=1e-5,
        err_msg=(
            "MV p[...,0] (control arm) at K-1=1 must equal p0 from the scalar path "
            "within 1e-5. Control arm contrib = -0.5 * tau_b[...,0] = -0.5 * tau_b_scalar."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(p_mv[..., 1]),
        np.asarray(p1_scalar),
        atol=1e-5,
        err_msg=(
            "MV p[...,1] (treatment arm) at K-1=1 must equal p1 from the scalar path "
            "within 1e-5. Treatment arm contrib = +0.5 * tau_b[..., 0] = +0.5 * tau_b_scalar."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(sev_mv[..., 0]),
        np.asarray(sev0_scalar),
        atol=1e-5,
        err_msg=(
            "MV sev[...,0] (control arm) at K-1=1 must equal sev0 from the scalar path within 1e-5."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(sev_mv[..., 1]),
        np.asarray(sev1_scalar),
        atol=1e-5,
        err_msg=(
            "MV sev[...,1] (treatment arm) at K-1=1 must equal sev1 from the scalar path within 1e-5."
        ),
    )
    np.testing.assert_allclose(
        np.asarray(rpv_cate_mv[..., 0]),
        np.asarray(rpv_cate_scalar),
        atol=1e-5,
        err_msg=(
            "MV rpv_cate[...,0] at K-1=1 must equal the scalar rpv_cate within 1e-5. "
            "rpv_cate_mv[...,0] = p[...,1]*sev[...,1] - p[...,0]*sev[...,0] "
            "= p1*sev1 - p0*sev0 = rpv_cate_scalar."
        ),
    )


def test_compose_rpv_cate_mv_k3_properties() -> None:
    """RED: MV path at K=3 (K-1=2) has correct shapes and satisfies the RPV-contrast identity.

    Must FAIL before `_compose_rpv_cate_jax_mv` is implemented.

    For K=3 (K-1=2), with tau_b shape (S, C, n, 2):
      - p.shape   == (S, C, n, 3)      — K arms stacked
      - sev.shape == (S, C, n, 3)
      - rpv_cate.shape == (S, C, n, 2)  — K-1 contrasts
      - p_sum.shape  == (n, 3)          — sum over (S, C)
      - sev_sum.shape == (n, 3)

    Probability bounds: 0 <= p <= 1 element-wise.
    Positive severity: sev > 0 element-wise.

    RPV contrast identity (per j=0,1):
      rpv_cate[..., j] ≈ p[..., j+1]*sev[..., j+1] - p[..., 0]*sev[..., 0]

    All within atol=1e-5.

    Hand-built float32 inputs: S=2, C=2, n=4.

    Per multi-arm-joint-hurdle-bcf sub-batch 6a spec.
    """
    import jax.numpy as jnp
    import numpy as np

    from pytyche.bcf.hurdle.compose import _compose_rpv_cate_jax

    rng = np.random.default_rng(202606096003)
    S, C, n = 2, 2, 4
    K_minus_1 = 2
    K = K_minus_1 + 1  # 3 arms

    mu_b = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    tau_b = jnp.asarray(rng.standard_normal((S, C, n, K_minus_1)), dtype=jnp.float32)
    mu_c = jnp.asarray(rng.standard_normal((S, C, n)), dtype=jnp.float32)
    tau_c = jnp.asarray(rng.standard_normal((S, C, n, K_minus_1)), dtype=jnp.float32)
    s2 = jnp.asarray(np.abs(rng.standard_normal((S, C))), dtype=jnp.float32)

    # tau_b.ndim == 4 → MV dispatch fires.
    mv_result = _compose_rpv_cate_jax(mu_b, tau_b, mu_c, tau_c, s2)

    assert isinstance(mv_result, tuple) and len(mv_result) == 5, (
        f"K=3 MV path must return a 5-tuple; got len={len(mv_result)}"
    )
    rpv_cate, p, sev, p_sum, sev_sum = mv_result

    # ---- Shape assertions ----
    assert p.shape == (S, C, n, K), (
        f"p must have shape ({S},{C},{n},{K}); got {p.shape!r}. "
        "K arms are stacked in the trailing axis."
    )
    assert sev.shape == (S, C, n, K), (
        f"sev must have shape ({S},{C},{n},{K}); got {sev.shape!r}."
    )
    assert rpv_cate.shape == (S, C, n, K_minus_1), (
        f"rpv_cate must have shape ({S},{C},{n},{K_minus_1}); got {rpv_cate.shape!r}."
    )
    assert p_sum.shape == (n, K), (
        f"p_sum must have shape ({n},{K}); got {p_sum.shape!r}."
    )
    assert sev_sum.shape == (n, K), (
        f"sev_sum must have shape ({n},{K}); got {sev_sum.shape!r}."
    )

    p_np = np.asarray(p)
    sev_np = np.asarray(sev)
    rpv_cate_np = np.asarray(rpv_cate)

    # ---- Probability bounds ----
    assert np.all(p_np >= 0.0) and np.all(p_np <= 1.0), (
        "K=3: p must satisfy 0 <= p <= 1 element-wise for all arms."
    )

    # ---- Positive severity ----
    assert np.all(sev_np > 0.0), (
        "K=3: sev must be > 0 element-wise for all arms (lognormal E[Y] = exp(...))."
    )

    # ---- RPV contrast identity ----
    # rpv_cate[..., j] = p[..., j+1]*sev[..., j+1] - p[..., 0]*sev[..., 0]  for j=0,1
    for j in range(K_minus_1):
        expected_j = p_np[..., j + 1] * sev_np[..., j + 1] - p_np[..., 0] * sev_np[..., 0]
        np.testing.assert_allclose(
            rpv_cate_np[..., j],
            expected_j,
            atol=1e-5,
            err_msg=(
                f"K=3 RPV contrast identity failed for j={j}: "
                f"rpv_cate[...,{j}] must equal p[...,{j+1}]*sev[...,{j+1}] - p[...,0]*sev[...,0] "
                f"within 1e-5."
            ),
        )

    # ---- Value-level pin of the reference-contrast coding (independent NumPy) ----
    # The arm-evaluation semantics are part of the spec, not an implementation
    # detail: a control visitor's basis row is (-0.5, ..., -0.5), so the control
    # potential outcome is mu - 0.5*SUM over all contrast columns; arm k uses
    # mu + 0.5*tau[..., k-1] only. The identity check above cannot distinguish
    # "sum over columns" from "per-column" coding — this pin can.
    from scipy.stats import norm

    mu_b_np = np.asarray(mu_b, dtype=np.float64)
    tau_b_np = np.asarray(tau_b, dtype=np.float64)
    mu_c_np = np.asarray(mu_c, dtype=np.float64)
    tau_c_np = np.asarray(tau_c, dtype=np.float64)
    s2_np = np.asarray(s2, dtype=np.float64)[:, :, None]

    p_ctrl_ref = norm.cdf(mu_b_np - 0.5 * tau_b_np.sum(axis=-1))
    sev_ctrl_ref = np.exp(mu_c_np - 0.5 * tau_c_np.sum(axis=-1) + s2_np / 2.0)
    np.testing.assert_allclose(
        p_np[..., 0], p_ctrl_ref, atol=1e-5,
        err_msg=(
            "Control-arm conversion must be ndtr(mu_b - 0.5 * sum_j tau_b[..., j]) "
            "— the control basis row loads -0.5 on EVERY contrast column."
        ),
    )
    np.testing.assert_allclose(
        sev_np[..., 0], sev_ctrl_ref, rtol=1e-5,
        err_msg=(
            "Control-arm severity must be exp(mu_c - 0.5 * sum_j tau_c[..., j] + s2/2)."
        ),
    )
    for k in range(1, K):
        p_k_ref = norm.cdf(mu_b_np + 0.5 * tau_b_np[..., k - 1])
        sev_k_ref = np.exp(mu_c_np + 0.5 * tau_c_np[..., k - 1] + s2_np / 2.0)
        np.testing.assert_allclose(
            p_np[..., k], p_k_ref, atol=1e-5,
            err_msg=(
                f"Arm {k} conversion must be ndtr(mu_b + 0.5 * tau_b[..., {k - 1}]) "
                "(single-column loading for treated arms)."
            ),
        )
        np.testing.assert_allclose(
            sev_np[..., k], sev_k_ref, rtol=1e-5,
            err_msg=(
                f"Arm {k} severity must be exp(mu_c + 0.5 * tau_c[..., {k - 1}] + s2/2)."
            ),
        )


# --- Phase 6b: end-to-end K>=3 fit ---
# Sub-batch 6b wires the END-TO-END seam so that a K>=3 `fit_joint_hurdle_bcf`
# call runs to completion and returns populated per-arm result arrays.
#
# Before the 6b implementation, a K>=3 fit CRASHES (the orchestration transpose
# is a 3-perm that breaks on the 4-D `(num_chains, chunk, n, K-1)` tau arrays,
# and the tau leaf-tree init is scalar).  The implementer fixes the shape wiring
# without touching K=2 behaviour.
#
# Two tests:
#   (1) `test_fit_joint_hurdle_bcf_k3_end_to_end`      — MILESTONE; RED before impl
#   (2) `test_fit_joint_hurdle_bcf_k2_integration_regression` — GUARD;  GREEN before and after


def test_fit_joint_hurdle_bcf_k3_end_to_end() -> None:
    """MILESTONE (RED before 6b impl): fit_joint_hurdle_bcf runs to completion for K=3.

    Builds a small, deterministic K=3 dataset (3 balanced arms, n=90) and runs a tiny
    fit (10 burn-in, 10 MCMC, thin=1, 1 chain → S_total=10) with retain_channel_samples=True.

    Contract (K>=3 path):
    - rpv_cate_samples.shape == (n, S_total, 2)   (K-1 = 2 contrasts)
    - p_samples is not None, shape (n, S_total, 3) (K=3 arms)
    - sev_samples is not None, shape (n, S_total, 3)
    - p0_mean/p1_mean/sev0_mean/sev1_mean are all None  (legacy paired means absent at K>=3)
    - p0_samples/p1_samples/sev0_samples/sev1_samples are all None  (legacy paired samples absent)
    - tau0_samples.shape == (S_total,) and all > 0
    - probability bounds: 0 <= p_samples <= 1 element-wise
    - positive severity: sev_samples > 0 element-wise
    - rpv_cate_samples, p_samples, sev_samples are all finite
    - RPV decomposition identity (atol=1e-4, float32 full-fit path):
        for j in {0, 1}:
          rpv_cate_samples[:, :, j] ≈ p_samples[:, :, j+1]*sev_samples[:, :, j+1]
                                     - p_samples[:, :, 0]*sev_samples[:, :, 0]

    This test is expected RED before the 6b implementation (K>=3 orchestration crashes).
    After the implementation it becomes the 6b milestone green.
    """
    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    rng = np.random.default_rng(20260609_61)
    n, p = 90, 3
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = np.tile(np.array([0, 1, 2]), n // 3).astype(np.int32)  # balanced; all 3 arms present
    convert = rng.random(n) < 0.5
    Y_rev = np.where(
        convert,
        np.exp(rng.standard_normal(n)).astype(np.float32),
        0.0,
    ).astype(np.float32)
    propensity = np.full(n, 1.0 / 3.0, dtype=np.float32)  # reserved/unused; any (n,) is fine
    config = GPUBCFConfig(
        num_burnin=10,
        num_mcmc=10,
        num_trees_mu=10,
        num_trees_tau=5,
        num_gfr_sweeps=2,
        random_seed=42,
        diagnostic_interval=10,
        retain_channel_samples=True,
    )

    # Derive S_total from config — do NOT hardcode.
    S_total = (config.num_mcmc // config.thin_factor) * config.num_chains
    K = 3  # int(Z.max()) + 1

    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    # ---- RPV shape: (n, S_total, K-1) ----
    rpv = np.asarray(result.rpv_cate_samples)
    assert rpv.shape == (n, S_total, K - 1), (
        f"K=3 rpv_cate_samples.shape must be ({n}, {S_total}, {K - 1}); got {rpv.shape!r}. "
        "At K>=3 the trailing arm-contrast axis has size K-1."
    )

    # ---- Per-arm channel samples populated ----
    assert result.p_samples is not None, (
        "p_samples must not be None at K>=3 when retain_channel_samples=True."
    )
    assert result.sev_samples is not None, (
        "sev_samples must not be None at K>=3 when retain_channel_samples=True."
    )

    p_arr = np.asarray(result.p_samples)
    sev_arr = np.asarray(result.sev_samples)

    assert p_arr.shape == (n, S_total, K), (
        f"p_samples.shape must be ({n}, {S_total}, {K}); got {p_arr.shape!r}. "
        "K arms are stacked in the trailing axis."
    )
    assert sev_arr.shape == (n, S_total, K), (
        f"sev_samples.shape must be ({n}, {S_total}, {K}); got {sev_arr.shape!r}."
    )

    # ---- Legacy paired means absent at K>=3 ----
    assert result.p0_mean is None, (
        "p0_mean must be None at K>=3 (legacy paired mean absent)."
    )
    assert result.p1_mean is None, (
        "p1_mean must be None at K>=3 (legacy paired mean absent)."
    )
    assert result.sev0_mean is None, (
        "sev0_mean must be None at K>=3 (legacy paired mean absent)."
    )
    assert result.sev1_mean is None, (
        "sev1_mean must be None at K>=3 (legacy paired mean absent)."
    )

    # ---- Legacy paired samples absent at K>=3 ----
    assert result.p0_samples is None, (
        "p0_samples must be None at K>=3."
    )
    assert result.p1_samples is None, (
        "p1_samples must be None at K>=3."
    )
    assert result.sev0_samples is None, (
        "sev0_samples must be None at K>=3."
    )
    assert result.sev1_samples is None, (
        "sev1_samples must be None at K>=3."
    )

    # ---- tau0_samples: (S_total,) and all positive ----
    tau0 = np.asarray(result.tau0_samples)
    assert tau0.shape == (S_total,), (
        f"tau0_samples.shape must be ({S_total},); got {tau0.shape!r}."
    )
    assert np.all(tau0 > 0), (
        "tau0_samples must be > 0 element-wise (global precision is strictly positive)."
    )

    # ---- sigma2_samples = 1/tau0_samples at K=3 (scalar property, unchanged in K) ----
    # bcf-public-api spec scenario "sigma2_samples is a property computing the scalar
    # inverse at every K" (Layer-3 K=3 leg): tau0 stays scalar (S_total,) at K>=3.
    sigma2_k3 = np.asarray(result.sigma2_samples)
    assert sigma2_k3.shape == (S_total,), (
        f"sigma2_samples.shape must be ({S_total},) at K=3; got {sigma2_k3.shape!r}."
    )
    np.testing.assert_allclose(
        sigma2_k3, 1.0 / tau0, rtol=1e-6, atol=1e-9,
        err_msg="sigma2_samples must equal 1/tau0_samples element-wise at K=3.",
    )

    # ---- Probability bounds: 0 <= p <= 1 ----
    assert np.all(p_arr >= 0.0) and np.all(p_arr <= 1.0), (
        "p_samples must satisfy 0 <= p <= 1 element-wise for all arms."
    )

    # ---- Positive severity: sev > 0 ----
    assert np.all(sev_arr > 0.0), (
        "sev_samples must be > 0 element-wise (lognormal conditional mean is always positive)."
    )

    # ---- Finiteness ----
    assert np.all(np.isfinite(rpv)), (
        "rpv_cate_samples must be finite (no NaN or Inf)."
    )
    assert np.all(np.isfinite(p_arr)), (
        "p_samples must be finite (no NaN or Inf)."
    )
    assert np.all(np.isfinite(sev_arr)), (
        "sev_samples must be finite (no NaN or Inf)."
    )

    # ---- RPV decomposition identity ----
    # For each contrast j in {0, 1}:
    #   rpv_cate_samples[:, :, j] ≈ p_samples[:, :, j+1]*sev_samples[:, :, j+1]
    #                              - p_samples[:, :, 0]*sev_samples[:, :, 0]
    # atol=1e-4: float32 full-fit path (accumulated rounding over many MCMC draws).
    for j in range(K - 1):
        expected_j = p_arr[:, :, j + 1] * sev_arr[:, :, j + 1] - p_arr[:, :, 0] * sev_arr[:, :, 0]
        np.testing.assert_allclose(
            rpv[:, :, j],
            expected_j,
            atol=1e-4,
            err_msg=(
                f"RPV decomposition identity failed for contrast j={j}: "
                f"rpv_cate_samples[:,:,{j}] must equal "
                f"p_samples[:,:,{j + 1}]*sev_samples[:,:,{j + 1}] - p_samples[:,:,0]*sev_samples[:,:,0] "
                f"within atol=1e-4."
            ),
        )


def test_fit_joint_hurdle_bcf_k3_retain_channel_samples_false() -> None:
    """K=3 with EXPLICIT retain_channel_samples=False runs and dispatches fields.

    The opt-out invocation (sweep-scale memory) takes a distinct result-
    assembly branch at K>=3 (per-arm channel sample lists stay None while
    rpv_cate_samples is still produced); the K=3 end-to-end test above runs
    with retain_channel_samples=True (now also the config DEFAULT — the
    decomposition is the hurdle approach's headline output), so the False
    branch needs its own explicit coverage.

    Contract: rpv_cate_samples (n, S_total, K-1) populated and finite;
    p_samples/sev_samples None; legacy paired samples/means None;
    tau0_samples (S_total,) strictly positive.
    """
    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    rng = np.random.default_rng(20260609_61)
    n, p = 90, 3
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = np.tile(np.array([0, 1, 2]), n // 3).astype(np.int32)
    convert = rng.random(n) < 0.5
    Y_rev = np.where(
        convert,
        np.exp(rng.standard_normal(n)).astype(np.float32),
        0.0,
    ).astype(np.float32)
    propensity = np.full(n, 1.0 / 3.0, dtype=np.float32)
    config = GPUBCFConfig(
        num_burnin=10,
        num_mcmc=10,
        num_trees_mu=10,
        num_trees_tau=5,
        num_gfr_sweeps=2,
        random_seed=42,
        diagnostic_interval=10,
        # Explicit opt-out: the default flipped to True (decomposition is
        # the headline output); this test covers the False branch.
        retain_channel_samples=False,
    )
    S_total = (config.num_mcmc // config.thin_factor) * config.num_chains
    K = 3

    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    rpv = np.asarray(result.rpv_cate_samples)
    assert rpv.shape == (n, S_total, K - 1), (
        f"default-retain K=3 rpv_cate_samples must be ({n}, {S_total}, {K - 1}); "
        f"got {rpv.shape!r}"
    )
    assert np.all(np.isfinite(rpv)), "rpv_cate_samples must be finite"

    assert result.p_samples is None and result.sev_samples is None, (
        "per-arm channel samples must be None when retain_channel_samples=False"
    )
    for field in ("p0_samples", "p1_samples", "sev0_samples", "sev1_samples",
                  "p0_mean", "p1_mean", "sev0_mean", "sev1_mean"):
        assert getattr(result, field) is None, (
            f"legacy paired field {field} must be None at K>=3"
        )

    tau0 = np.asarray(result.tau0_samples)
    assert tau0.shape == (S_total,) and np.all(tau0 > 0), (
        "tau0_samples must stay scalar (S_total,) and strictly positive"
    )


def test_fit_joint_hurdle_bcf_k2_integration_regression() -> None:
    """GUARD (GREEN before and after 6b): K=2 fit_joint_hurdle_bcf contract is unchanged.

    Runs the same tiny config used for the K=3 milestone test but with a K=2 dataset
    (n=90, Z ∈ {0,1} balanced).  Verifies that the K=2 integration path — which was
    working end-to-end before the 6b implementation — remains unbroken after the
    swapaxes / K-branch wiring changes.

    This test is a regression guard: it is expected to be GREEN both before and after
    the 6b implementation.  If it turns RED something in the K=2 path has been broken
    by the multi-arm wiring changes.

    Contract (K=2 path):
    - rpv_cate_samples.shape == (n, S_total)  (2-D; no arm axis at K=2)
    - p0_mean/p1_mean/sev0_mean/sev1_mean populated as (n,) float32 arrays (not None)
    - p_samples is None and sev_samples is None  (K=2 does not populate MV channel arrays)
    - p0_samples/p1_samples/sev0_samples/sev1_samples are (n, S_total) when retain_channel_samples=True
    - tau0_samples.shape == (S_total,)
    """
    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    rng = np.random.default_rng(20260609_62)
    n, p = 90, 3
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = np.tile(np.array([0, 1]), n // 2).astype(np.int32)  # balanced binary arms
    convert = rng.random(n) < 0.5
    Y_rev = np.where(
        convert,
        np.exp(rng.standard_normal(n)).astype(np.float32),
        0.0,
    ).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    config = GPUBCFConfig(
        num_burnin=10,
        num_mcmc=10,
        num_trees_mu=10,
        num_trees_tau=5,
        num_gfr_sweeps=2,
        random_seed=42,
        diagnostic_interval=10,
        retain_channel_samples=True,
    )

    # Derive S_total from config — do NOT hardcode.
    S_total = (config.num_mcmc // config.thin_factor) * config.num_chains

    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    # ---- RPV shape: 2-D (n, S_total) at K=2 — no arm axis ----
    rpv = np.asarray(result.rpv_cate_samples)
    assert rpv.shape == (n, S_total), (
        f"K=2 rpv_cate_samples.shape must be ({n}, {S_total}); got {rpv.shape!r}. "
        "At K=2 the RPV CATE is a scalar per observation per draw (no trailing arm axis)."
    )

    # ---- Legacy paired means populated at K=2 ----
    assert result.p0_mean is not None, "p0_mean must not be None at K=2."
    assert result.p1_mean is not None, "p1_mean must not be None at K=2."
    assert result.sev0_mean is not None, "sev0_mean must not be None at K=2."
    assert result.sev1_mean is not None, "sev1_mean must not be None at K=2."

    assert np.asarray(result.p0_mean).shape == (n,), (
        f"K=2 p0_mean.shape must be ({n},); got {np.asarray(result.p0_mean).shape!r}."
    )
    assert np.asarray(result.p1_mean).shape == (n,), (
        f"K=2 p1_mean.shape must be ({n},); got {np.asarray(result.p1_mean).shape!r}."
    )
    assert np.asarray(result.sev0_mean).shape == (n,), (
        f"K=2 sev0_mean.shape must be ({n},); got {np.asarray(result.sev0_mean).shape!r}."
    )
    assert np.asarray(result.sev1_mean).shape == (n,), (
        f"K=2 sev1_mean.shape must be ({n},); got {np.asarray(result.sev1_mean).shape!r}."
    )

    # ---- MV channel samples absent at K=2 ----
    assert result.p_samples is None, (
        "p_samples must be None at K=2 (MV channel samples only populated at K>=3)."
    )
    assert result.sev_samples is None, (
        "sev_samples must be None at K=2."
    )

    # ---- Legacy paired samples populated when retain_channel_samples=True ----
    assert result.p0_samples is not None, (
        "p0_samples must not be None at K=2 when retain_channel_samples=True."
    )
    assert result.p1_samples is not None, (
        "p1_samples must not be None at K=2 when retain_channel_samples=True."
    )
    assert np.asarray(result.p0_samples).shape == (n, S_total), (
        f"K=2 p0_samples.shape must be ({n}, {S_total}); got {np.asarray(result.p0_samples).shape!r}."
    )
    assert np.asarray(result.p1_samples).shape == (n, S_total), (
        f"K=2 p1_samples.shape must be ({n}, {S_total}); got {np.asarray(result.p1_samples).shape!r}."
    )

    # ---- tau0_samples: (S_total,) ----
    tau0 = np.asarray(result.tau0_samples)
    assert tau0.shape == (S_total,), (
        f"K=2 tau0_samples.shape must be ({S_total},); got {tau0.shape!r}."
    )

    # ---- sigma2_samples = 1/tau0_samples at K=2 (scalar property identity) ----
    # bcf-public-api spec scenario "sigma2_samples is a property computing the scalar
    # inverse at every K" (Layer-3 K=2 leg).
    np.testing.assert_allclose(
        np.asarray(result.sigma2_samples), 1.0 / tau0, rtol=1e-6, atol=1e-9,
        err_msg="sigma2_samples must equal 1/tau0_samples element-wise at K=2.",
    )


@pytest.mark.gpu
def test_fit_joint_hurdle_bcf_k3_recovers_planted_effects() -> None:
    """CORRECTNESS ANCHOR — the K>=3 estimator recovers the per-treatment effects we plant.

    The shape / RPV-identity / fingerprint tests verify the K>=3 fit is well-formed and
    *stable*; this test verifies it is *correct* — that the multivariate leaf draw actually
    separates and recovers distinct per-treatment effects. It is the K>=3 analogue of the
    binary-arm SBC recovery validation, and the most basic guarantee the method owes.

    Design — a deliberately SEPARABLE plant on a single driver ``x1`` (the BCF sees features
    only, never the segments, so it must learn the split):
      - treatment 1 acts only where ``x1 > 0`` (conversion 0.15 -> 0.40, severity 50 -> 70);
      - treatment 2 acts only where ``x1 < 0`` (same lift, disjoint half-space);
      - control is flat.
    The planted RPV CATEs are ``plant_j = p_j*m_j - p_0*m_0``.

    Recovery contract on the jointly-sampled posterior contrasts
    ``rpv_cate_samples[:, :, j]`` (treatment j+1 vs control), averaged over draws:
      1. RECOVERY — each treatment's posterior tracks ITS OWN plant: corr >= 0.7.
      2. DISCRIMINATION — it tracks its own plant far more than the other's
         (corr(own) - corr(other) >= 0.5): the contrasts are not confused.
      3. SEGMENT — the effect concentrates in its planted half-space (mean >= 10 inside,
         <= 6 outside), recovering the location, not just the magnitude.

    Observed at authoring (seed 20260609 / random_seed=42): corr 0.89/0.89, cross -0.89,
    segment +18 vs +0.1 — well clear of every threshold (margin absorbs the ~1e-7 MV-path
    BLAS jitter). Thresholds are deliberately loose vs. the observed signal so the test
    fails only on a genuine recovery regression, not sampling noise.
    """
    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    rng = np.random.default_rng(20260609)
    n = 6000
    x1 = rng.standard_normal(n)
    X = np.column_stack([x1, rng.standard_normal((n, 3))]).astype(np.float32)

    # Planted, separable structure (disjoint half-spaces on x1).
    p0 = np.full(n, 0.15)
    m0 = np.full(n, 50.0)
    sigma = np.full(n, 0.5)
    seg1 = x1 > 0.0
    seg2 = x1 < 0.0
    p1 = np.where(seg1, 0.40, 0.15)
    m1 = np.where(seg1, 70.0, 50.0)
    p2 = np.where(seg2, 0.40, 0.15)
    m2 = np.where(seg2, 70.0, 50.0)
    plant1 = p1 * m1 - p0 * m0
    plant2 = p2 * m2 - p0 * m0

    # Uniform assignment over {control, t1, t2}; observe hurdle outcomes.
    Z = rng.integers(0, 3, n).astype(np.int32)
    pk = np.choose(Z, [p0, p1, p2])
    mk = np.choose(Z, [m0, m1, m2])
    convert = rng.random(n) < pk
    Y_rev = np.where(
        convert, np.exp(rng.normal(np.log(mk) - sigma**2 / 2, sigma)), 0.0
    ).astype(np.float32)
    propensity = np.full(n, 1.0 / 3.0, dtype=np.float32)

    config = GPUBCFConfig(
        num_burnin=200,
        num_mcmc=200,
        num_trees_mu=50,
        num_trees_tau=50,
        num_gfr_sweeps=5,
        random_seed=42,
        num_chains=2,
        retain_channel_samples=True,
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    rpv = np.asarray(result.rpv_cate_samples)  # (n, S_total, K-1=2)
    assert rpv.shape[2] == 2, f"expected 2 contrasts at K=3, got {rpv.shape[2]}"
    post1 = rpv[:, :, 0].mean(axis=1)  # treatment 1 vs control
    post2 = rpv[:, :, 1].mean(axis=1)  # treatment 2 vs control

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.corrcoef(a, b)[0, 1])

    # 1. RECOVERY — each posterior contrast tracks its own planted CATE.
    r11, r22 = _corr(post1, plant1), _corr(post2, plant2)
    assert r11 >= 0.7, f"treatment 1 posterior failed to recover its plant: corr={r11:.3f} < 0.7"
    assert r22 >= 0.7, f"treatment 2 posterior failed to recover its plant: corr={r22:.3f} < 0.7"

    # 2. DISCRIMINATION — tracks its own plant far more than the other's.
    r12, r21 = _corr(post1, plant2), _corr(post2, plant1)
    assert r11 - r12 >= 0.5, (
        f"treatment 1 posterior does not discriminate: corr(own)={r11:.3f}, "
        f"corr(other)={r12:.3f}, margin={r11 - r12:.3f} < 0.5 — the contrasts are confused"
    )
    assert r22 - r21 >= 0.5, (
        f"treatment 2 posterior does not discriminate: corr(own)={r22:.3f}, "
        f"corr(other)={r21:.3f}, margin={r22 - r21:.3f} < 0.5 — the contrasts are confused"
    )

    # 3. SEGMENT — the effect concentrates in its planted half-space.
    assert post1[seg1].mean() >= 10.0 and post1[~seg1].mean() <= 6.0, (
        f"treatment 1 effect not localized: mean@x1>0={post1[seg1].mean():.2f} (>=10?), "
        f"mean@x1<0={post1[~seg1].mean():.2f} (<=6?)"
    )
    assert post2[seg2].mean() >= 10.0 and post2[~seg2].mean() <= 6.0, (
        f"treatment 2 effect not localized: mean@x1<0={post2[seg2].mean():.2f} (>=10?), "
        f"mean@x1>0={post2[~seg2].mean():.2f} (<=6?)"
    )


# ---------------------------------------------------------------------------
# K>=3 stability fingerprints (tasks 10.2 / 10.3 / 10.4)
#
# Permanent Layer-2 regression anchors for the multi-arm fit. The DGP is a
# small synthetic balanced K-treatment hurdle dataset (NOT the generator) so a
# generator change cannot move the kernel fingerprint. Compared within 1e-3 —
# the MV (K>=3) leaf draw goes through jnp.linalg, whose multithreaded-BLAS
# reduction order gives ~1e-7 sub-ULP jitter run-to-run; 1e-3 absorbs it and
# still catches any real drift. Baselines captured post-change (the K>=3 path
# is new) by ``_capture_joint_kn_fingerprints`` below.
# ---------------------------------------------------------------------------


def _make_joint_kn_inputs(K: int, n: int, seed: int):
    """Synthetic balanced K-treatment hurdle dataset (all K levels present)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    Z = np.tile(np.arange(K), n // K).astype(np.int32)
    m = len(Z)
    X = rng.standard_normal((m, 3)).astype(np.float32)
    convert = rng.random(m) < 0.4
    Y_rev = np.where(
        convert, np.exp(rng.standard_normal(m)).astype(np.float32), 0.0
    ).astype(np.float32)
    propensity = np.full(m, 1.0 / K, dtype=np.float32)
    return X, Z, Y_rev, propensity


# (K, n, seed, baseline file, fit-config kwargs) for the two stress shapes.
_K3_FP = {
    "K": 3, "n": 300, "seed": 31337, "baseline": "baseline_joint_k3.json",
    "config": {"num_burnin": 200, "num_mcmc": 200, "num_trees_mu": 20, "num_trees_tau": 10,
               "num_gfr_sweeps": 5, "random_seed": 42, "num_chains": 1,
               "retain_channel_samples": True},
}
_K10_FP = {
    "K": 10, "n": 500, "seed": 101010, "baseline": "baseline_joint_k10.json",
    "config": {"num_burnin": 100, "num_mcmc": 100, "num_trees_mu": 20, "num_trees_tau": 10,
               "num_gfr_sweeps": 5, "random_seed": 42, "num_chains": 1,
               "retain_channel_samples": True},
}


def _joint_fingerprint(spec: dict) -> dict:
    """Fit the synthetic K-arm DGP for ``spec`` and return its fingerprint dict."""
    import numpy as np

    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    X, Z, Y_rev, propensity = _make_joint_kn_inputs(spec["K"], spec["n"], spec["seed"])
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, GPUBCFConfig(**spec["config"]))
    rpv = np.asarray(result.rpv_cate_samples)
    p = np.asarray(result.p_samples)
    sev = np.asarray(result.sev_samples)
    tau0 = np.asarray(result.tau0_samples)
    return {
        "rpv_shape": list(rpv.shape), "p_shape": list(p.shape),
        "sev_shape": list(sev.shape), "tau0_shape": list(tau0.shape),
        "rpv_mean_first5": rpv.mean(axis=1)[:5].tolist(),   # (5, K-1)
        "p_mean_first5": p.mean(axis=1)[:5].tolist(),       # (5, K)
        "sev_mean_first5": sev.mean(axis=1)[:5].tolist(),   # (5, K)
        "tau0_first5": tau0[:5].tolist(),
    }


def _check_joint_fingerprint(spec: dict) -> None:
    import json
    from pathlib import Path

    import numpy as np

    path = Path(__file__).resolve().parent / "baselines" / spec["baseline"]
    if not path.exists():
        pytest.fail(
            f"{spec['baseline']} missing — capture it first via "
            "`_capture_joint_kn_fingerprints()` (tasks 10.2/10.3)."
        )
    ref = json.loads(path.read_text())
    now = _joint_fingerprint(spec)
    for shp in ("rpv_shape", "p_shape", "sev_shape", "tau0_shape"):
        assert now[shp] == ref[shp], (
            f"K={spec['K']} {shp} drifted: {now[shp]} vs baseline {ref[shp]}"
        )
    for key in ("rpv_mean_first5", "p_mean_first5", "sev_mean_first5", "tau0_first5"):
        np.testing.assert_allclose(
            np.asarray(now[key]), np.asarray(ref[key]), atol=1e-3, rtol=0,
            err_msg=f"K={spec['K']} fingerprint {key} drifted beyond 1e-3 from baseline",
        )


def _capture_joint_kn_fingerprints() -> None:
    """One-off capture of the K=3 / K=10 fingerprint baselines (tasks 10.2/10.3).

    Not a test. Run on the local GPU::

        python -c "from tests.test_bcf.test_contract import _capture_joint_kn_fingerprints as c; c()"
    """
    import json
    from pathlib import Path

    for spec in (_K3_FP, _K10_FP):
        fp = _joint_fingerprint(spec)
        path = Path(__file__).resolve().parent / "baselines" / spec["baseline"]
        path.write_text(json.dumps(fp, indent=1))
        print(f"wrote {path} rpv_shape={fp['rpv_shape']} tau0_shape={fp['tau0_shape']}")


@pytest.mark.gpu
def test_joint_hurdle_bcf_k3_fingerprint() -> None:
    """K=3 multi-arm fit is stable vs the pinned baseline (task 10.4)."""
    _check_joint_fingerprint(_K3_FP)


@pytest.mark.gpu
def test_joint_hurdle_bcf_k10_fingerprint() -> None:
    """K=10 stress-shape fit is stable vs the pinned baseline (task 10.4)."""
    _check_joint_fingerprint(_K10_FP)
