"""
Record the Layer 2 fingerprint baselines for `test_gpu_bcf_contract.py`.

This script runs the four canonical small-fit scenarios from
`openspec/changes/gpu-bcf-decomposition/specs/gpu-bcf-public-api/spec.md`
and prints `BASELINE_*` dict literals in copy-paste-ready form. The output
is meant to be pasted verbatim into the `BASELINE_*` placeholders at the
top of `test_gpu_bcf_contract.py`. The Layer 2 tests then assert that
post-refactor results match these constants within `1e-3`.

This file is **not a test**: it has the leading underscore so pytest's
default `python_files = ["test_*.py"]` collection skips it, and the
`if __name__ == "__main__":` driver at the bottom ensures importing it
does not invoke any GPU work.

The canonical synthetic-data patterns are cribbed from the existing
`_generate_continuous_data`, `_generate_binary_data`, and
`_generate_hurdle_data` helpers in `test_gpu_bcf.py` — same shapes, same
seed convention, same dtypes — only the `n=200, p=3, seed=2026` arguments
are pinned to match the spec's Layer 2 scenarios.

To capture baselines (run on a GPU host with the `pytyche-gpu` image):

    podman run --rm --device nvidia.com/gpu=all --security-opt label=disable \\
      -v /var/home/tim/projects/stoa-stack:/workspace \\
      -w /workspace/pytyche \\
      -e PYTHONPATH=/workspace/pytyche/src \\
      --entrypoint /bin/bash \\
      localhost/pytyche-gpu:latest \\
      -c "python tests/test_bcf/_record_baselines.py"

Pipe the output into the `BASELINE_*` blocks of `tests/test_bcf/test_contract.py`.
"""

from __future__ import annotations

from typing import SupportsFloat

import numpy as np
from scipy.stats import norm

# Canonical-fit configuration shared by the continuous, binary, and
# composed-hurdle Layer 2 scenarios. The spec pins this exactly.
_SMALL_FIT_KWARGS: dict = {
    "num_burnin": 20,
    "num_mcmc": 30,
    "num_trees_mu": 20,
    "num_trees_tau": 10,
    "random_seed": 42,
}


# ---------------------------------------------------------------------------
# Canonical synthetic-data generators (n=200, p=3, seed=2026).
#
# Match the patterns in `test_gpu_bcf.py:_generate_continuous_data`,
# `_generate_binary_data`, and `_generate_hurdle_data` — same DGP, same
# dtypes, same propensity. Only the (n, p, seed) defaults differ.
# ---------------------------------------------------------------------------


def _generate_continuous_data(n: int = 200, p: int = 3, seed: int = 2026):
    """Continuous-outcome data with known CATE.

    Mirrors `test_gpu_bcf.py:_generate_continuous_data` exactly (same
    formulas, same dtypes); only defaults are pinned to the Layer 2 spec.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)

    mu_true = 2.0 * X[:, 0] + np.sin(X[:, 1])
    tau_true = 1.0 + 0.5 * X[:, 2]

    basis = np.where(Z > 0.5, 0.5, -0.5).astype(np.float32)
    sigma = 0.5
    y = mu_true + basis * tau_true + sigma * rng.standard_normal(n).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    return X, Z, y, propensity


def _generate_binary_data(n: int = 200, p: int = 3, seed: int = 2026):
    """Binary-outcome data with known CATE.

    Mirrors `test_gpu_bcf.py:_generate_binary_data` exactly.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)

    mu_probit = 0.5 * X[:, 0]
    tau_probit = 0.3 + 0.2 * X[:, 1]

    basis = np.where(Z > 0.5, 0.5, -0.5).astype(np.float32)
    latent = mu_probit + basis * tau_probit + rng.standard_normal(n).astype(np.float32)
    y_binary = (latent > 0).astype(bool)
    propensity = np.full(n, 0.5, dtype=np.float32)
    return X, Z, y_binary, propensity


def _generate_hurdle_data(n: int = 200, p: int = 3, seed: int = 2026):
    """Hurdle revenue data with known RPV CATE.

    Mirrors `test_gpu_bcf.py:_generate_hurdle_data` exactly.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)

    mu_conv = 0.3 * X[:, 0]
    tau_conv = 0.2 + 0.1 * X[:, 1]
    basis = np.where(Z > 0.5, 0.5, -0.5).astype(np.float32)

    p_convert = norm.cdf(mu_conv + basis * tau_conv)
    converted = rng.random(n) < p_convert

    mu_sev = 3.5
    tau_sev = 0.3
    sigma_sev = 0.3
    log_severity = (
        mu_sev + basis * tau_sev + sigma_sev * rng.standard_normal(n).astype(np.float32)
    )
    severity = np.exp(log_severity)

    Y_rev = np.where(converted, severity, 0.0).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    return X, Z, Y_rev, propensity


# ---------------------------------------------------------------------------
# Pretty-printing helpers
# ---------------------------------------------------------------------------


def _fmt_float(x: SupportsFloat) -> str:
    """Format a scalar with 10 significant digits — enough for `1e-3` tolerance
    headroom while keeping the literal compact and stable."""
    return f"{float(x):.10g}"


def _fmt_array(arr: np.ndarray) -> str:
    """Format a 1-D float array as `np.array([...], dtype=np.float32)`.

    Use 10 significant digits per element so the round-trip preserves enough
    precision to not collide with the `1e-3` test tolerance.
    """
    elems = ", ".join(_fmt_float(v) for v in np.asarray(arr).ravel())
    return f"np.array([{elems}], dtype=np.float32)"


def _print_baseline_dict(
    name: str, entries: dict[str, np.ndarray | tuple | SupportsFloat]
) -> None:
    """Print a `BASELINE_<NAME>: dict = { ... }` literal.

    `entries` values are either `float`-coercible (printed as a plain float
    literal) or numpy arrays (printed as `np.array(...)`).
    """
    print(f"{name}: dict = {{")
    for key, val in entries.items():
        if isinstance(val, np.ndarray):
            print(f'    "{key}": {_fmt_array(val)},')
        elif isinstance(val, tuple):
            # Used for shape literals
            print(f'    "{key}": {val!r},')
        else:
            print(f'    "{key}": {_fmt_float(val)},')
    print("}")
    print()


# ---------------------------------------------------------------------------
# One recorder per Layer 2 scenario
# ---------------------------------------------------------------------------


def record_continuous() -> None:
    """Record BASELINE_CONTINUOUS — _fit_continuous_bcf fingerprint."""
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.continuous import _fit_continuous_bcf

    X, Z, y, propensity = _generate_continuous_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = _fit_continuous_bcf(X, Z, y, propensity, config)

    entries = {
        "tau_mean": float(result.tau_samples.mean()),
        "tau_std": float(result.tau_samples.std()),
        "mu_first5": np.asarray(result.mu_samples[:5, 0], dtype=np.float32),
        "sigma2_mean": float(result.sigma2_samples.mean()),
    }
    _print_baseline_dict("BASELINE_CONTINUOUS", entries)


def record_binary() -> None:
    """Record BASELINE_BINARY — _fit_binary_bcf fingerprint."""
    from pytyche.bcf.binary import _fit_binary_bcf
    from pytyche.bcf.config import GPUBCFConfig

    X, Z, y_binary, propensity = _generate_binary_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = _fit_binary_bcf(X, Z, y_binary, propensity, config)

    entries = {
        "tau_mean": float(result.tau_samples.mean()),
        "tau_std": float(result.tau_samples.std()),
        "mu_first5": np.asarray(result.mu_samples[:5, 0], dtype=np.float32),
    }
    _print_baseline_dict("BASELINE_BINARY", entries)


def record_hurdle() -> None:
    """Record BASELINE_HURDLE — fit_hurdle_bcf (composed) fingerprint.

    `fit_hurdle_bcf` returns a dict with keys `rpv_cates` and
    `rpv_cate_samples` (not a dataclass); we read the samples directly.
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.compose import _fit_independent_hurdle_bcf

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = _fit_independent_hurdle_bcf(X, Z, Y_rev, propensity, config)
    rpv_samples = np.asarray(result["rpv_cate_samples"])

    entries = {
        "rpv_cate_mean": float(rpv_samples.mean()),
        "rpv_cate_std": float(rpv_samples.std()),
        "rpv_cate_first5": np.asarray(rpv_samples[:5, 0], dtype=np.float32),
    }
    _print_baseline_dict("BASELINE_HURDLE", entries)


def _record_joint_single(name: str, per_leaf_gamma: bool) -> None:
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        num_burnin=20,
        num_mcmc=30,
        num_trees_mu=20,
        num_trees_tau=10,
        random_seed=42,
        num_chains=1,
        retain_channel_samples=True,
        per_leaf_gamma=per_leaf_gamma,
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    # This recorder runs the K=2 joint fit, where the paired means are always
    # populated (typed Optional only because they are None on the K>=3 path).
    assert result.p0_mean is not None and result.p1_mean is not None
    assert result.sev0_mean is not None and result.sev1_mean is not None
    entries = {
        "rpv_cate_mean": float(np.asarray(result.rpv_cate_samples).mean()),
        "rpv_cate_std": float(np.asarray(result.rpv_cate_samples).std()),
        "rpv_cate_first5": np.asarray(
            result.rpv_cate_samples[:5, 0], dtype=np.float32
        ),
        "tau0_mean": float(np.asarray(result.tau0_samples).mean()),
        "p0_first5": np.asarray(result.p0_mean[:5], dtype=np.float32),
        "p1_first5": np.asarray(result.p1_mean[:5], dtype=np.float32),
        "sev0_first5": np.asarray(result.sev0_mean[:5], dtype=np.float32),
        "sev1_first5": np.asarray(result.sev1_mean[:5], dtype=np.float32),
    }
    _print_baseline_dict(name, entries)


def _record_joint_multi(name: str, per_leaf_gamma: bool) -> None:
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        num_burnin=20,
        num_mcmc=30,
        num_trees_mu=20,
        num_trees_tau=10,
        random_seed=42,
        num_chains=4,
        retain_channel_samples=True,
        per_leaf_gamma=per_leaf_gamma,
    )
    result = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    rpv_samples = np.asarray(result.rpv_cate_samples)

    entries = {
        "rpv_cate_mean": float(rpv_samples.mean()),
        "rpv_cate_std": float(rpv_samples.std()),
        "rpv_cate_first5": np.asarray(rpv_samples[:5, 0], dtype=np.float32),
        "rpv_cate_shape": tuple(int(d) for d in rpv_samples.shape),
    }
    _print_baseline_dict(name, entries)


def record_joint_single() -> None:
    """Record BASELINE_JOINT_SINGLE — new default (per_leaf_gamma=False)."""
    _record_joint_single("BASELINE_JOINT_SINGLE", per_leaf_gamma=False)


def record_joint_multi() -> None:
    """Record BASELINE_JOINT_MULTI — new default (per_leaf_gamma=False)."""
    _record_joint_multi("BASELINE_JOINT_MULTI", per_leaf_gamma=False)


def record_joint_single_ng() -> None:
    """Record BASELINE_JOINT_SINGLE_NG — legacy per_leaf_gamma=True path."""
    _record_joint_single("BASELINE_JOINT_SINGLE_NG", per_leaf_gamma=True)


def record_joint_multi_ng() -> None:
    """Record BASELINE_JOINT_MULTI_NG — legacy per_leaf_gamma=True path."""
    _record_joint_multi("BASELINE_JOINT_MULTI_NG", per_leaf_gamma=True)


def main() -> None:
    """Run all five recorders in dependency order, printing baseline dicts.

    Each function is independent; they can be re-run individually if a single
    baseline needs to be refreshed. We import the fit functions lazily inside
    each recorder so a partial-import failure on one entry point does not
    block the others.
    """
    print("# ============================================================")
    print("# Generated by tests/test_bcf/_record_baselines.py")
    print("# Paste these dicts into the BASELINE_* placeholders at the top")
    print("# of tests/test_bcf/test_contract.py.")
    print("# ============================================================")
    print()

    record_continuous()
    record_binary()
    record_hurdle()
    record_joint_single()
    record_joint_multi()
    record_joint_single_ng()
    record_joint_multi_ng()


if __name__ == "__main__":
    main()
