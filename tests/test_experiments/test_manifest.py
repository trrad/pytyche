"""Contract tests for the pytyche.experiments.manifest builder library.

These tests lock down the behavior described in
``openspec/changes/pytyche-calibration-architecture/specs/experiment-tracking/spec.md``
under the "Versioned manifest JSON schema" and "Manifest builder library"
requirements (Z.6 of the change). They are written before the implementation
exists; until the implementer creates ``src/pytyche/experiments/manifest.py``
they will fail with ``ImportError``. That is the correct RED state for a brand
new module — the implementer makes the module exist, then the behavioral
assertions become meaningful.

Design notes:
- Test 1 ("git and env auto-populated") uses a hermetic temporary git repo
  via ``tmp_path`` so the assertion ``git.dirty is False`` never flakes on
  a dirty working tree (CI, pre-commit hooks, in-flight edits). The test
  ``chdir``s into the temp repo because the public ``build_manifest`` signature
  takes no ``cwd`` argument — it resolves the repo via the process's current
  working directory.
- Tests 2-5 reuse a single valid-manifest helper and then mutate the result
  for each negative case. Building from a known-valid baseline keeps the
  negative tests focused on the one field they intend to break.
- No heavy ML deps imported: ``pytyche.experiments.manifest`` is required by
  the spec to be importable without JAX / bartz so it can be used in
  evaluation scripts and microbenches.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from pytyche.experiments.manifest import build_manifest, validate_manifest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _init_clean_git_repo(repo_dir: Path) -> str:
    """Initialize a git repo at ``repo_dir`` and create one commit.

    Returns the HEAD sha (40-char lowercase hex). The working tree is clean
    after this returns, so ``git.dirty`` should be ``False`` for any manifest
    built while ``cwd == repo_dir``.

    Identity is set per-repo (not globally) so the test does not depend on or
    mutate the user's git config.
    """
    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
        )

    run("init", "--initial-branch=main")
    run("config", "user.email", "test@example.com")
    run("config", "user.name", "Test User")
    run("config", "commit.gpgsign", "false")
    (repo_dir / "README").write_text("hermetic test repo\n")
    run("add", "README")
    run("commit", "-m", "initial commit")
    sha = run("rev-parse", "HEAD").stdout.strip()
    assert len(sha) == 40, f"expected 40-char sha, got {sha!r}"
    return sha


def _valid_manifest() -> dict[str, Any]:
    """Build a known-valid manifest via the public builder.

    Used by the negative tests as a stable baseline to mutate. The builder
    resolves git/env/timestamp from the ambient environment at call time, so
    the resulting dict has every required top-level field populated.
    """
    return build_manifest(
        experiment_id="2026-05-27T12-34-56Z_abc1234",
        params={},
        pytyche_extensions={
            "calibration": {
                "master_seed": 42,
                "n_configs": 1,
                "scales": [250000],
                "generator_family": "v2",
                "sweep_kind": "train",
                "save_samples": False,
            }
        },
        data_provenance={"kind": "synthetic", "seed": 0},
    )


# ---------------------------------------------------------------------------
# Test 1 — build_manifest populates git and env automatically
# ---------------------------------------------------------------------------


def test_build_manifest_populates_git_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec scenario: build_manifest populates git and env automatically.

    A manifest built in a clean git repo SHALL have:
    - ``git.sha`` matching ``git rev-parse HEAD`` of the current repo
    - ``git.dirty == False``
    - ``git.branch`` set (non-empty string)
    - ``env.python`` equal to ``sys.version``
    - ``env.platform`` equal to ``platform.platform()`` (or ``sys.platform``)
    - ``timestamp_utc`` parseable as ISO 8601, within the last 60 seconds
    """
    expected_sha = _init_clean_git_repo(tmp_path)
    monkeypatch.chdir(tmp_path)

    before = datetime.now(timezone.utc)
    manifest = build_manifest(
        experiment_id="2026-05-27T12-34-56Z_abc1234",
        params={},
        pytyche_extensions={},
        data_provenance={"kind": "synthetic", "seed": 0},
    )
    after = datetime.now(timezone.utc)

    # git
    assert manifest["git"]["sha"] == expected_sha
    assert manifest["git"]["dirty"] is False
    assert isinstance(manifest["git"]["branch"], str)
    assert manifest["git"]["branch"] != ""

    # env
    assert manifest["env"]["python"] == sys.version
    env_platform = manifest["env"]["platform"]
    assert isinstance(env_platform, str)
    assert env_platform in {platform.platform(), sys.platform}

    # timestamp_utc — parseable ISO 8601, captured during the call
    ts = manifest["timestamp_utc"]
    assert isinstance(ts, str)
    # fromisoformat handles "...+00:00"; also handle a trailing "Z" by swapping.
    parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    # Allow a small clock-skew window on either side of the call.
    assert (before - timedelta(seconds=5)) <= parsed <= (after + timedelta(seconds=60))


# ---------------------------------------------------------------------------
# Test 2 — validate_manifest raises on missing required fields
# ---------------------------------------------------------------------------


def test_validate_manifest_raises_on_missing_field() -> None:
    """Spec scenario: validate_manifest raises on missing required field.

    ``validate_manifest({"experiment_id": "x"})`` SHALL raise. The error
    message SHALL name at least 3 of the missing required fields so a
    human reading the failure can immediately see what is wrong (no silent
    catch-all "invalid manifest" message).
    """
    with pytest.raises(Exception) as excinfo:
        validate_manifest({"experiment_id": "x"})

    message = str(excinfo.value)
    candidates = [
        "manifest_schema_version",
        "timestamp_utc",
        "git",
        "env",
        "params",
        "data_provenance",
    ]
    named = [field for field in candidates if field in message]
    assert len(named) >= 3, (
        f"expected error to name at least 3 missing required fields; "
        f"named only {named}. Full message: {message!r}"
    )


# ---------------------------------------------------------------------------
# Test 3 — pytyche extensions land under the reserved nested key
# ---------------------------------------------------------------------------


def test_build_manifest_nests_pytyche_extensions() -> None:
    """Spec scenario: build_manifest nests pytyche extensions under reserved key.

    Extensions passed via ``pytyche_extensions={"calibration": {...}}`` SHALL
    appear at ``manifest["pytyche"]["calibration"]`` (nested namespace), NOT
    as a dotted top-level key like ``manifest["pytyche.calibration"]``.
    """
    calibration_payload = {
        "master_seed": 42,
        "n_configs": 50,
        "scales": [250000],
        "generator_family": "v2",
        "sweep_kind": "train",
        "save_samples": False,
    }
    manifest = build_manifest(
        experiment_id="2026-05-27T12-34-56Z_abc1234",
        params={},
        pytyche_extensions={"calibration": calibration_payload},
        data_provenance={"kind": "synthetic", "seed": 42},
    )

    # Nested structure under the reserved top-level key.
    assert "pytyche" in manifest
    assert isinstance(manifest["pytyche"], dict)
    assert "calibration" in manifest["pytyche"]
    assert manifest["pytyche"]["calibration"]["master_seed"] == 42
    assert manifest["pytyche"]["calibration"]["n_configs"] == 50
    assert manifest["pytyche"]["calibration"]["scales"] == [250000]
    assert manifest["pytyche"]["calibration"]["generator_family"] == "v2"
    assert manifest["pytyche"]["calibration"]["sweep_kind"] == "train"
    assert manifest["pytyche"]["calibration"]["save_samples"] is False

    # Explicitly reject the dotted-key flattening.
    assert "pytyche.calibration" not in manifest


# ---------------------------------------------------------------------------
# Test 4 — foreign top-level keys are rejected (no silent-permit fallback)
# ---------------------------------------------------------------------------


def test_validate_manifest_rejects_foreign_top_level_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec scenario: manifest with foreign top-level key rejected.

    A manifest valid in all other respects but carrying one extra top-level
    key not in the required-fields set and not equal to ``pytyche`` SHALL be
    rejected with an error message that names the unexpected key. The library
    must NOT silently permit unknown fields — that is the "no silent-permit"
    contract from the spec.
    """
    _init_clean_git_repo(tmp_path)
    monkeypatch.chdir(tmp_path)

    manifest = _valid_manifest()
    # Sanity: baseline manifest validates cleanly.
    validate_manifest(manifest)

    manifest["my_extension"] = {"some": "data"}

    with pytest.raises(Exception) as excinfo:
        validate_manifest(manifest)

    assert "my_extension" in str(excinfo.value), (
        f"validator must name the unexpected top-level key; "
        f"got message: {excinfo.value!r}"
    )


# ---------------------------------------------------------------------------
# Test 5 — data_provenance discriminator is enforced
# ---------------------------------------------------------------------------


def test_validate_manifest_rejects_malformed_data_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec scenario: data_provenance discriminator enforced.

    Two malformed shapes SHALL both raise, and both error messages SHALL
    name ``data_provenance``:

    (a) ``data_provenance == {}`` — missing the ``kind`` discriminator
    (b) ``data_provenance == {"kind": "external", "hashes": {}}`` — empty
        hashes object for an external-kind provenance (spec requires at
        least one hash entry; ``minProperties: 1`` in the JSON Schema)
    """
    _init_clean_git_repo(tmp_path)
    monkeypatch.chdir(tmp_path)

    # (a) missing kind
    manifest_a = _valid_manifest()
    manifest_a["data_provenance"] = {}
    with pytest.raises(Exception) as excinfo_a:
        validate_manifest(manifest_a)
    assert "data_provenance" in str(excinfo_a.value), (
        f"validator must name data_provenance in the error for missing "
        f"kind; got: {excinfo_a.value!r}"
    )

    # (b) external kind with empty hashes
    manifest_b = _valid_manifest()
    manifest_b["data_provenance"] = {"kind": "external", "hashes": {}}
    with pytest.raises(Exception) as excinfo_b:
        validate_manifest(manifest_b)
    assert "data_provenance" in str(excinfo_b.value), (
        f"validator must name data_provenance in the error for empty "
        f"hashes; got: {excinfo_b.value!r}"
    )
