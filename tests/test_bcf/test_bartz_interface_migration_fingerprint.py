"""
Temporary regression gate for the `bartz-interface-migration` OpenSpec change.

This file exists only for the duration of the bartz-interface migration. It
captures pre-migration outputs of `fit_continuous_bcf`, `fit_binary_bcf`, and
`fit_joint_hurdle_bcf` on the same seeded scenarios that Layer 2 of
`tests/test_bcf/test_contract.py` exercises, and asserts post-migration runs
match within ``1e-3`` per element (``rtol=atol=1e-3``). Tolerance matches
Layer 2's existing contract.

Why tolerance not bit-exact? The continuous and binary fits invoke XLA
reductions (``evaluate_forest(..., sum_batch_axis=0)``) which are not
bit-deterministic on GPU run-to-run — floating-point addition isn't
associative, and XLA may reorder the reduction tree across runs. The hurdle
fit IS bit-deterministic via its custom scan-based dual-forest kernel, but
this gate uses uniform tolerance across all three for simplicity. See
``openspec/changes/bartz-interface-migration/design.md`` §"Fingerprint
preservation: the verification gate" for the full rationale.

After the migration archives, Task 6.1 deletes this file and the companion
baseline ``.npz`` archive; the four-layer contract suite carries the
permanent fingerprint coverage.

Coverage (one test per fit entry point; single representative fit each,
since the migration is per-module):

- ``test_continuous_fingerprint`` — `fit_continuous_bcf` on the Layer 2
  `BASELINE_CONTINUOUS` scenario.
- ``test_binary_fingerprint`` — `fit_binary_bcf` on the Layer 2
  `BASELINE_BINARY` scenario.
- ``test_hurdle_fingerprint`` — `fit_joint_hurdle_bcf` (single chain) on the
  Layer 2 `BASELINE_JOINT_SINGLE` scenario.

Each test serializes every numpy/JAX array field on the result dataclass to
the baseline ``.npz`` archive (one section per fit), and compares with
``numpy.testing.assert_allclose(rtol=1e-3, atol=1e-3)``. Non-array metadata
fields (e.g. ``diagnostics``, ``phase_timing``, ``wall_clock_seconds``) are
skipped — they are not fingerprints.

All three tests are marked ``@pytest.mark.gpu`` because the underlying fits
require a CUDA-capable JAX backend.

Usage
-----

Record the pre-migration baseline (run once on the migration branch before
any kernel changes land)::

    PYTYCHE_FINGERPRINT_RECORD=1 \\
      uv run pytest tests/test_bcf/test_bartz_interface_migration_fingerprint.py \\
      -m gpu --override-ini='addopts='

In record mode each test writes its arrays into the baseline ``.npz`` and
then ``skip``s with a clear message. Commit the resulting ``.npz`` alongside
this test.

Verify a migration is within tolerance against the pre-migration baseline
(default mode, no env var)::

    uv run pytest tests/test_bcf/test_bartz_interface_migration_fingerprint.py \\
      -m gpu --override-ini='addopts='

The post-archive cleanup task (Task 6.1 of the change) deletes this file and
the baseline archive.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_BASELINE_PATH = (
    Path(__file__).parent / "baselines" / "bartz_migration_pre.npz"
)
_RECORD_ENV_VAR = "PYTYCHE_FINGERPRINT_RECORD"
_RTOL = 1e-3
_ATOL = 1e-3


def _is_array_like(value: Any) -> bool:
    """Return True if `value` is a numpy or JAX array we should fingerprint.

    We use duck-typing on ``__array__`` / ``shape`` / ``dtype`` rather than
    importing JAX at module top, so this module stays cheap to collect under
    the fast tier even though the tests themselves are gpu-marked.
    """
    if value is None:
        return False
    if isinstance(value, np.ndarray):
        return True
    return hasattr(value, "__array__") and hasattr(value, "shape") and hasattr(
        value, "dtype"
    )


def _arrays_from_result(result: Any) -> dict[str, np.ndarray]:
    """Collect every array field on a result dataclass as a dict.

    Non-array fields (floats, ints, dicts, None) are silently skipped — they
    are metadata, not fingerprints. The keys are the dataclass field names;
    the values are numpy arrays (JAX arrays converted via ``np.asarray``).
    """
    out: dict[str, np.ndarray] = {}
    for field in dataclasses.fields(result):
        value = getattr(result, field.name)
        if _is_array_like(value):
            out[field.name] = np.ascontiguousarray(np.asarray(value))
    return out


def _load_baseline_section(section: str) -> dict[str, np.ndarray] | None:
    """Return the baseline arrays for `section`, or None if missing.

    The ``.npz`` archive uses keys of the form ``"{section}/{field_name}"``.
    """
    if not _BASELINE_PATH.exists():
        return None
    with np.load(_BASELINE_PATH, allow_pickle=False) as archive:
        prefix = f"{section}/"
        keys = [k for k in archive.files if k.startswith(prefix)]
        if not keys:
            return None
        return {k[len(prefix):]: archive[k] for k in keys}


def _write_baseline_section(section: str, arrays: dict[str, np.ndarray]) -> None:
    """Merge `arrays` into the baseline archive under `section`.

    Preserves any previously-recorded sections so a single test re-run only
    updates its own section.
    """
    _BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, np.ndarray] = {}
    # Preserve other sections' existing data.
    if _BASELINE_PATH.exists():
        with np.load(_BASELINE_PATH, allow_pickle=False) as archive:
            for key in archive.files:
                if not key.startswith(f"{section}/"):
                    merged[key] = archive[key]
    # Add the new section's arrays.
    for name, arr in arrays.items():
        merged[f"{section}/{name}"] = arr
    # **merged unpacks dict[str, ndarray] as keyword arguments; pyright
    # warns because savez_compressed declares allow_pickle as keyword-only.
    # Our keys all carry a "{section}/" prefix so cannot collide with that.
    np.savez_compressed(_BASELINE_PATH, **merged)  # type: ignore[arg-type]


def _check_or_record(section: str, arrays: dict[str, np.ndarray]) -> None:
    """Compare `arrays` against the baseline archive under `section`.

    In record mode (``PYTYCHE_FINGERPRINT_RECORD=1``), write the arrays to
    disk and ``skip`` the test with a clear message. In default mode, assert
    that the baseline exists and that the recorded arrays match within
    ``1e-3`` per element.
    """
    record_mode = os.environ.get(_RECORD_ENV_VAR) == "1"
    if record_mode:
        _write_baseline_section(section, arrays)
        pytest.skip(
            f"Recorded baseline for '{section}' to {_BASELINE_PATH}. "
            f"Re-run without {_RECORD_ENV_VAR}=1 to verify."
        )

    baseline = _load_baseline_section(section)
    if baseline is None:
        pytest.fail(
            f"Baseline archive not found at {_BASELINE_PATH} or missing "
            f"'{section}' section. Populate it by running this test with "
            f"{_RECORD_ENV_VAR}=1 on the pre-migration code (see module "
            f"docstring for the exact command)."
        )

    # Field-set drift: a migration that adds or drops an array field on the
    # result dataclass is itself a behavioral change and should fail loudly
    # BEFORE the per-element comparison.
    expected_keys = set(baseline.keys())
    actual_keys = set(arrays.keys())
    assert actual_keys == expected_keys, (
        f"Result array-field set drifted for '{section}'. "
        f"Baseline fields: {sorted(expected_keys)}. "
        f"Post-migration fields: {sorted(actual_keys)}. "
        f"Added: {sorted(actual_keys - expected_keys)}. "
        f"Dropped: {sorted(expected_keys - actual_keys)}."
    )

    # Per-array tolerance comparison. We surface the field name in the
    # error so a failing migration points at the affected array directly.
    failures: list[str] = []
    for name in sorted(expected_keys):
        expected = baseline[name]
        actual = arrays[name]
        if expected.shape != actual.shape:
            failures.append(
                f"  {name}: shape {actual.shape} != baseline shape {expected.shape}"
            )
            continue
        if expected.dtype != actual.dtype:
            # Different dtype is a behavioral change; allclose would coerce
            # silently, so flag it before comparing values.
            failures.append(
                f"  {name}: dtype {actual.dtype} != baseline dtype {expected.dtype}"
            )
            continue
        try:
            np.testing.assert_allclose(
                actual, expected, rtol=_RTOL, atol=_ATOL,
                err_msg=f"field='{name}'",
            )
        except AssertionError as exc:
            failures.append(f"  {name}: {exc.args[0].splitlines()[1] if exc.args else exc}")

    assert not failures, (
        f"Fingerprint mismatch for '{section}' "
        f"(rtol={_RTOL}, atol={_ATOL}):\n"
        + "\n".join(failures)
        + "\nThe migrated code path is no longer within tolerance of the "
        "pre-migration baseline. Investigate the source of the divergence "
        "before merging."
    )


# ---------------------------------------------------------------------------
# Fingerprint tests — one per fit entry point
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_continuous_fingerprint() -> None:
    """`fit_continuous_bcf` produces output arrays within 1e-3 of baseline.

    Inputs are the Layer 2 `BASELINE_CONTINUOUS` scenario: synthetic data from
    ``_generate_continuous_data`` (n=200, p=3, seed=2026) and a config built
    from ``_SMALL_FIT_KWARGS`` (num_burnin=20, num_mcmc=30, num_trees_mu=20,
    num_trees_tau=10, random_seed=42).

    Requires a CUDA-capable JAX backend (``@pytest.mark.gpu``).
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.continuous import fit_continuous_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_continuous_data,
    )

    X, Z, y, propensity = _generate_continuous_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = fit_continuous_bcf(X, Z, y, propensity, config)

    arrays = _arrays_from_result(result)
    _check_or_record("continuous", arrays)


@pytest.mark.gpu
def test_binary_fingerprint() -> None:
    """`fit_binary_bcf` produces output arrays within 1e-3 of baseline.

    Inputs are the Layer 2 `BASELINE_BINARY` scenario: synthetic data from
    ``_generate_binary_data`` (n=200, p=3, seed=2026) and a config built from
    ``_SMALL_FIT_KWARGS`` (num_burnin=20, num_mcmc=30, num_trees_mu=20,
    num_trees_tau=10, random_seed=42).

    Requires a CUDA-capable JAX backend (``@pytest.mark.gpu``).
    """
    from pytyche.bcf.binary import fit_binary_bcf
    from pytyche.bcf.config import GPUBCFConfig

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_binary_data,
    )

    X, Z, y_binary, propensity = _generate_binary_data()
    config = GPUBCFConfig(**_SMALL_FIT_KWARGS)
    result = fit_binary_bcf(X, Z, y_binary, propensity, config)

    arrays = _arrays_from_result(result)
    _check_or_record("binary", arrays)


@pytest.mark.gpu
def test_hurdle_fingerprint() -> None:
    """`fit_joint_hurdle_bcf` (single chain) produces output arrays within 1e-3.

    Inputs are the Layer 2 `BASELINE_JOINT_SINGLE` scenario: synthetic data
    from ``_generate_hurdle_data`` (n=200, p=3, seed=2026) and a config built
    from ``_SMALL_FIT_KWARGS`` plus ``num_chains=1`` and
    ``retain_channel_samples=True`` (so ``p*_mean`` / ``sev*_mean`` and the
    per-draw ``p*_samples`` / ``sev*_samples`` are populated).

    This is the single representative joint-hurdle fit; the multi-chain
    variant is intentionally omitted — the migration is per-module, so one
    representative fit per entry point is sufficient gate coverage.

    Requires a CUDA-capable JAX backend (``@pytest.mark.gpu``).
    """
    from pytyche.bcf.config import GPUBCFConfig
    from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf

    from ._record_baselines import (  # pyright: ignore[reportMissingImports]
        _SMALL_FIT_KWARGS,
        _generate_hurdle_data,
    )

    X, Z, Y_rev, propensity = _generate_hurdle_data()
    config = GPUBCFConfig(
        **_SMALL_FIT_KWARGS, num_chains=1, retain_channel_samples=True
    )
    result = fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)

    arrays = _arrays_from_result(result)
    _check_or_record("hurdle", arrays)
