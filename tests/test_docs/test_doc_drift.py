"""Drift detector contract tests.

Builds synthetic git history fixtures (a fresh `git init` in `tmp_path`
with `GIT_AUTHOR_DATE` / `GIT_COMMITTER_DATE` set per commit) and asserts
the detector reports the right structured records. Covers the
"Drift Detector" requirement scenarios from
`openspec/changes/pytyche-docs-site/specs/documentation-sdlc-integration/spec.md`:
identifies stale docs, fresh docs are not flagged, drift report is
structured, multiple depends-on paths partition correctly, no commits
since review means no drift, and the verify-phase `at_rev` hook used by
`opsx:verify` for pre-vs-post drift comparison.
"""

from __future__ import annotations

import os
import subprocess
from datetime import date
from pathlib import Path

import pytest

from tools.docs import doc_drift


def _run_git(args: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    full_env = os.environ.copy()
    # Force deterministic identity + UTC dates so the fixture is reproducible.
    full_env["GIT_AUTHOR_NAME"] = "Test"
    full_env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    full_env["GIT_COMMITTER_NAME"] = "Test"
    full_env["GIT_COMMITTER_EMAIL"] = "test@example.com"
    if env is not None:
        full_env.update(env)
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=full_env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _run_git(["init", "-q", "-b", "main"], cwd=repo)
    _run_git(["config", "commit.gpgsign", "false"], cwd=repo)


def _commit_file(
    repo: Path,
    rel_path: str,
    content: str,
    iso_date: str,
    message: str,
) -> str:
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _run_git(["add", rel_path], cwd=repo)
    env = {
        "GIT_AUTHOR_DATE": f"{iso_date}T12:00:00+0000",
        "GIT_COMMITTER_DATE": f"{iso_date}T12:00:00+0000",
    }
    _run_git(["commit", "-q", "-m", message], cwd=repo, env=env)
    return _run_git(["rev-parse", "HEAD"], cwd=repo)


def _doc(title: str, last_review: str, depends_on: list[str]) -> str:
    deps = "\n".join(f"  - {p}" for p in depends_on) if depends_on else ""
    deps_block = "depends-on:\n" + deps if deps else "depends-on: []"
    return (
        "---\n"
        f"title: {title}\n"
        "review-state: drafting\n"
        f"last-human-review: \"{last_review}\"\n"
        f"{deps_block}\n"
        "owner: tradcliffe\n"
        "---\n\n"
        f"# {title}\n"
    )


def test_drift_detector_identifies_stale_docs(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)

    # Initial commit creating the source file, dated BEFORE the review.
    _commit_file(
        repo,
        "src/foo.py",
        "# v1\n",
        "2025-12-01",
        "initial src/foo.py",
    )
    # Doc reviewed on 2026-01-01.
    _commit_file(
        repo,
        "docs/concept.md",
        _doc("Concept", "2026-01-01", ["src/foo.py"]),
        "2026-01-02",
        "add concept doc",
    )
    # Source edited AFTER the review — this is the drift-triggering commit.
    triggering_sha = _commit_file(
        repo,
        "src/foo.py",
        "# v2\n",
        "2026-03-15",
        "edit src/foo.py after review",
    )

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    assert len(records) == 1
    rec = records[0]
    assert rec.doc_path == (repo / "docs" / "concept.md").resolve()
    assert rec.review_state == "drafting"
    assert rec.last_human_review == date(2026, 1, 1)
    assert rec.triggering_source_paths == ["src/foo.py"]
    assert triggering_sha in rec.triggering_commit_shas


def test_fresh_doc_not_flagged(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)

    # Source edited BEFORE the review; nothing after.
    _commit_file(repo, "src/foo.py", "# v1\n", "2026-01-01", "src foo")
    _commit_file(repo, "src/foo.py", "# v2\n", "2026-02-15", "edit src foo")
    _commit_file(
        repo,
        "docs/fresh.md",
        _doc("Fresh", "2026-03-01", ["src/foo.py"]),
        "2026-03-02",
        "add fresh doc",
    )

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    assert records == []


def test_drift_report_is_structured(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)

    _commit_file(repo, "src/a.py", "# a\n", "2025-12-01", "src a")
    _commit_file(
        repo,
        "docs/c.md",
        _doc("C", "2026-01-01", ["src/a.py"]),
        "2026-01-02",
        "add c doc",
    )
    _commit_file(repo, "src/a.py", "# a v2\n", "2026-04-01", "edit a")

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    assert len(records) == 1
    rec = records[0]
    # Required fields per spec.
    assert hasattr(rec, "doc_path")
    assert hasattr(rec, "review_state")
    assert hasattr(rec, "last_human_review")
    assert hasattr(rec, "triggering_source_paths")
    assert hasattr(rec, "triggering_commit_shas")
    assert isinstance(rec.triggering_source_paths, list)
    assert isinstance(rec.triggering_commit_shas, list)
    assert all(isinstance(s, str) for s in rec.triggering_source_paths)
    assert all(isinstance(s, str) for s in rec.triggering_commit_shas)


def test_multiple_depends_on_paths(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)

    # Two source files, both created before the review.
    _commit_file(repo, "src/changed.py", "# v1\n", "2025-12-01", "create changed")
    _commit_file(repo, "src/stable.py", "# v1\n", "2025-12-02", "create stable")
    _commit_file(
        repo,
        "docs/multi.md",
        _doc("Multi", "2026-01-01", ["src/changed.py", "src/stable.py"]),
        "2026-01-02",
        "add multi doc",
    )
    # Only `changed.py` is edited after the review.
    _commit_file(repo, "src/changed.py", "# v2\n", "2026-03-01", "edit changed")

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    assert len(records) == 1
    rec = records[0]
    assert rec.triggering_source_paths == ["src/changed.py"]
    assert "src/stable.py" not in rec.triggering_source_paths


def test_no_commits_since_review_means_no_drift(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)

    _commit_file(repo, "src/foo.py", "# v1\n", "2026-06-01", "src foo")
    # Doc reviewed AFTER the latest source commit.
    _commit_file(
        repo,
        "docs/today.md",
        _doc("Today", "2026-06-02", ["src/foo.py"]),
        "2026-06-03",
        "add today doc",
    )

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    assert records == []


def test_drift_detector_at_rev(tmp_path: Path) -> None:
    """Verify-phase hook: at a prior rev, drift state reflects that rev.

    This is the backstop opsx:verify uses to compare drift counts pre-vs-post
    a change. We construct: source created → doc reviewed → source edited
    (introduces drift) → source reverted/edited again. Then we ask the
    detector for drift state at the rev *before* the drift-introducing commit
    and at HEAD, and assert they differ.
    """
    repo = tmp_path
    _init_repo(repo)

    _commit_file(repo, "src/foo.py", "# v1\n", "2025-12-01", "src foo")
    pre_rev = _commit_file(
        repo,
        "docs/d.md",
        _doc("D", "2026-01-01", ["src/foo.py"]),
        "2026-01-02",
        "add doc",
    )
    # Source edit after review introduces drift.
    _commit_file(repo, "src/foo.py", "# v2\n", "2026-03-15", "edit foo")

    head_records = doc_drift.detect_drift(repo / "docs", repo_root=repo)
    assert len(head_records) == 1

    # At the rev BEFORE the source edit, no drift.
    pre_records = doc_drift.detect_drift(
        repo / "docs", repo_root=repo, at_rev=pre_rev
    )
    assert pre_records == []


def test_unresolved_depends_on_raises(tmp_path: Path) -> None:
    """CLAUDE.md: errors must be visible. A depends-on path that doesn't
    resolve to any file in git history should not be silently skipped."""
    repo = tmp_path
    _init_repo(repo)

    # Need at least one commit so HEAD exists.
    _commit_file(repo, "README.md", "# r\n", "2025-12-01", "readme")
    # Doc declares a depends-on path that was never committed.
    (repo / "docs").mkdir(exist_ok=True)
    (repo / "docs" / "bad.md").write_text(
        _doc("Bad", "2026-01-01", ["src/never_committed.py"]),
        encoding="utf-8",
    )

    with pytest.raises(Exception) as exc_info:
        doc_drift.detect_drift(repo / "docs", repo_root=repo)

    msg = str(exc_info.value)
    assert "bad.md" in msg or "never_committed" in msg
