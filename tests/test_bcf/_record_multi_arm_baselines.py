"""
Pre-change baseline capture for the multi-arm-joint-hurdle-bcf change (Phase 1).

Captures *complete* pre-change reference snapshots so that, post-change, the
K = 2 dispatch path can be verified bit-identical at every output array (not
just the eight aggregate metrics pinned inline in ``test_contract.py``). This
is the safety net the change's "K = 2 stays binary-arm" guarantee rests on
(design.md §`Binary-arm fingerprint preservation`).

Three artifacts (tasks 1.2 / 1.3 / 1.4):
  - tests/test_bcf/baselines/multi_arm_pre_binary_arm.json
        every output array of ``fit_joint_hurdle_bcf`` at the locked
        BASELINE_JOINT_SINGLE / BASELINE_JOINT_MULTI configs.
  - tests/test_bcf/baselines/compute_basis_pre_k2.json
        ``_compute_basis(Z)`` on a small seeded K = 2 Z array.
  - tests/test_generate/baselines/clustered_realistic_pre.json
        realized ``clustered_realistic`` bundle at seed=42 (no K kwarg).

Run on the local dev GPU::

    uv run python tests/test_bcf/_record_multi_arm_baselines.py

Not a test (leading underscore — pytest skips it; importing it does no GPU work).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Run as a plain script (no parent package), so import the sibling recorder by
# putting this file's directory on sys.path — reuses the locked hurdle DGP.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _record_baselines import _generate_hurdle_data  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BCF_BASELINES = _REPO_ROOT / "tests" / "test_bcf" / "baselines"
_GEN_BASELINES = _REPO_ROOT / "tests" / "test_generate" / "baselines"

# Canonical K = 2 / no-K invocation pinned for the clustered_realistic snapshot
# (task 1.4). Task 9.3's "K = 2 bit-identical" test must re-run THIS invocation.
_CLUSTERED_REALISTIC_INVOCATION: dict = {
    "metric_id": "revenue_per_visitor",
    "effect_scale": 1.0,
    "seed": 42,
}


def _ser(obj: Any) -> Any:
    """Recursively convert arrays / typed containers to JSON-serializable form.

    float32 -> Python float widens exactly, so the round-trip preserves the
    float32 value for bit-identity comparison after casting back to float32.
    """
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # AlignedVisitorArray and any object exposing a numpy `.values`
    values = getattr(obj, "values", None)
    if isinstance(values, np.ndarray):
        return values.tolist()
    if isinstance(obj, dict):
        return {str(k): _ser(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_ser(v) for v in obj]
    # pandas Series / Index
    to_numpy = getattr(obj, "to_numpy", None)
    if callable(to_numpy):
        return np.asarray(to_numpy()).tolist()
    # jax.Array (and anything else array-like) -> numpy
    return np.asarray(obj).tolist()


def _fields_to_dict(obj: Any) -> dict:
    """Snapshot every dataclass field of `obj`, serialized."""
    import dataclasses

    return {f.name: _ser(getattr(obj, f.name)) for f in dataclasses.fields(obj)}


def _result_to_dict(result: Any) -> dict:
    """Snapshot every array-bearing field of a HurdleBCFResult.

    Non-deterministic wall-clock fields are excluded so the artifact is a clean
    bit-identity reference for the post-change K = 2 verification (task 10.1).
    """
    out = _fields_to_dict(result)
    for non_deterministic in ("wall_clock_seconds", "phase_timing"):
        out.pop(non_deterministic, None)
    # The sigma2_samples property is the locked scalar view — capture it too.
    out["sigma2_samples"] = _ser(result.sigma2_samples)
    return out


def _capture_binary_arm() -> None:
    """Task 1.2 — full pre-change fingerprints for fit_joint_hurdle_bcf."""
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

    X, Z, Y_rev, propensity = _generate_hurdle_data()

    def _config(num_chains: int) -> GPUBCFConfig:
        return GPUBCFConfig(
            num_burnin=20,
            num_mcmc=30,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            num_chains=num_chains,
            retain_channel_samples=True,
            per_leaf_gamma=False,
        )

    snapshot: dict = {
        "_config": "num_burnin=20,num_mcmc=30,num_trees_mu=20,num_trees_tau=10,"
        "random_seed=42,retain_channel_samples=True,per_leaf_gamma=False",
        "_dgp": "_generate_hurdle_data(n=200,p=3,seed=2026)",
    }

    single = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, _config(num_chains=1))
    snapshot["BASELINE_JOINT_SINGLE"] = _result_to_dict(single)

    multi = _fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, _config(num_chains=4))
    snapshot["BASELINE_JOINT_MULTI"] = _result_to_dict(multi)

    path = _BCF_BASELINES / "multi_arm_pre_binary_arm.json"
    path.write_text(json.dumps(snapshot, indent=1))
    print(f"[1.2] wrote {path} (single + multi full result inventory)")


def _capture_compute_basis() -> None:
    """Task 1.3 — _compute_basis(Z) on a small seeded K = 2 Z array."""
    from pytyche.bcf.preprocess import _compute_basis

    rng = np.random.default_rng(2026)
    Z = rng.binomial(1, 0.5, 20).astype(np.float32)
    basis = _compute_basis(Z)

    snapshot = {
        "Z": _ser(Z),
        "basis": _ser(np.asarray(basis)),
        "basis_shape": list(np.asarray(basis).shape),
        "_dgp": "default_rng(2026).binomial(1, 0.5, 20).astype(float32)",
    }
    path = _BCF_BASELINES / "compute_basis_pre_k2.json"
    path.write_text(json.dumps(snapshot, indent=1))
    print(f"[1.3] wrote {path}  basis.shape={snapshot['basis_shape']}")


def _capture_compute_basis_multi_arm() -> None:
    """Task 3.5 — snapshot K=3 / K=10 _compute_basis outputs (fingerprint tracking).

    `Z` is built as ``arange(K)`` (guaranteeing every arm 0..K-1 is present, so
    ``K = int(Z.max()) + 1`` is deterministically correct) concatenated with a
    seeded random tail.
    """
    from pytyche.bcf.preprocess import _compute_basis

    snapshot: dict = {}
    for K, n, seed in [(3, 30, 2026), (10, 50, 2026)]:
        rng = np.random.default_rng(seed)
        Z = np.concatenate([np.arange(K), rng.integers(0, K, n - K)]).astype(np.float32)
        basis = np.asarray(_compute_basis(Z))
        snapshot[f"K{K}"] = {
            "Z": _ser(Z),
            "basis": _ser(basis),
            "basis_shape": list(basis.shape),
            "_dgp": f"concat(arange({K}), default_rng({seed}).integers(0,{K},{n - K})).astype(float32)",
        }
    path = _BCF_BASELINES / "compute_basis_multi_arm.json"
    path.write_text(json.dumps(snapshot, indent=1))
    print(
        f"[3.5] wrote {path}  K3 shape={snapshot['K3']['basis_shape']} "
        f"K10 shape={snapshot['K10']['basis_shape']}"
    )


def _capture_clustered_realistic() -> None:
    """Task 1.4 — realized clustered_realistic bundle at seed=42 (no K kwarg)."""
    from pytyche.generators.core import generate_v2_core
    from pytyche.generators.scenarios import TEMPLATES

    config, metadata = TEMPLATES["clustered_realistic"](**_CLUSTERED_REALISTIC_INVOCATION)
    observed, truth = generate_v2_core(config)

    variants = []
    for v in observed.variants:
        variants.append(
            {
                "name": v.name,
                "n_visitors": v.n_visitors,
                "n_conversions": v.n_conversions,
                "total_revenue": float(v.total_revenue),
                "visitors": {c: _ser(v.visitors[c]) for c in v.visitors.columns},
            }
        )

    snapshot = {
        "_invocation": _CLUSTERED_REALISTIC_INVOCATION,
        "metadata": _ser(metadata),
        "observed": {
            "experiment_id": observed.experiment_id,
            "metric": observed.metric,
            "variants": variants,
        },
        "truth": _fields_to_dict(truth),
        "truth_contract_version": truth.CONTRACT_VERSION,
    }
    path = _GEN_BASELINES / "clustered_realistic_pre.json"
    path.write_text(json.dumps(snapshot, indent=1))
    print(
        f"[1.4] wrote {path}  variants={[v['name'] for v in variants]} "
        f"contract_version={truth.CONTRACT_VERSION}"
    )


def _capture_clustered_realistic_k3() -> None:
    """Task 9.8 — realized clustered_realistic bundle at seed=42, K=3 (pinned snapshot).

    The K = 3 multi-treatment analogue of the §1.4 snapshot: a full, deterministic
    bundle the post-change regression test re-runs and compares bit-identically.
    """
    from pytyche.generators.core import generate_v2_core
    from pytyche.generators.scenarios import TEMPLATES

    invocation = {**_CLUSTERED_REALISTIC_INVOCATION, "K": 3}
    config, metadata = TEMPLATES["clustered_realistic"](**invocation)
    observed, truth = generate_v2_core(config)

    variants = []
    for v in observed.variants:
        variants.append(
            {
                "name": v.name,
                "n_visitors": v.n_visitors,
                "n_conversions": v.n_conversions,
                "total_revenue": float(v.total_revenue),
                "visitors": {c: _ser(v.visitors[c]) for c in v.visitors.columns},
            }
        )

    snapshot = {
        "_invocation": invocation,
        "metadata": _ser(metadata),
        "observed": {
            "experiment_id": observed.experiment_id,
            "metric": observed.metric,
            "variants": variants,
        },
        "truth": _fields_to_dict(truth),
        "truth_contract_version": truth.CONTRACT_VERSION,
    }
    path = _GEN_BASELINES / "clustered_realistic_k3.json"
    path.write_text(json.dumps(snapshot, indent=1))
    print(
        f"[9.8] wrote {path}  variants={[v['name'] for v in variants]} "
        f"contract_version={truth.CONTRACT_VERSION}"
    )


def main() -> None:
    print("# Pre-change baseline capture — multi-arm-joint-hurdle-bcf Phase 1")
    _capture_compute_basis()       # cheap, CPU (1.3 — pre-change K=2)
    _capture_compute_basis_multi_arm()  # cheap, CPU (3.5 — K=3 / K=10)
    _capture_clustered_realistic()  # cheap, CPU
    _capture_clustered_realistic_k3()  # cheap, CPU (9.8 — K=3 pinned)
    _capture_binary_arm()          # GPU fits — slowest, last
    print("# done")


if __name__ == "__main__":
    main()
