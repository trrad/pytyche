"""Polished-tier gating regression test.

This file is the live CI gate: it runs the drift detector against the
actual `docs/` tree at HEAD. Polished-tier drift FAILS this test (and
therefore the `docs-tests` CI job). Drifting `drafting` or `reviewed`
docs emit warnings naming the offenders but do not fail.

Three unit tests use synthetic git histories to lock in the gate semantics
(polished fails, lower tiers warn). One live test runs against the real
`docs/` corpus.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from pathlib import Path

import pytest

from tools.docs import doc_drift

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"


def _run_git(args: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    full_env = os.environ.copy()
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
) -> None:
    target = repo / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _run_git(["add", rel_path], cwd=repo)
    env = {
        "GIT_AUTHOR_DATE": f"{iso_date}T12:00:00+0000",
        "GIT_COMMITTER_DATE": f"{iso_date}T12:00:00+0000",
    }
    _run_git(["commit", "-q", "-m", message], cwd=repo, env=env)


def _doc(title: str, state: str, last_review: str, depends_on: list[str]) -> str:
    deps = "\n".join(f"  - {p}" for p in depends_on) if depends_on else ""
    deps_block = "depends-on:\n" + deps if deps else "depends-on: []"
    return (
        "---\n"
        f"title: {title}\n"
        f"review-state: {state}\n"
        f"last-human-review: \"{last_review}\"\n"
        f"{deps_block}\n"
        "owner: tradcliffe\n"
        "---\n\n"
        f"# {title}\n"
    )


def _assert_polished_drift_fails(records: list[doc_drift.DriftRecord]) -> None:
    """Gate semantics: polished drift fails CI, lower tiers warn only.

    Helper used both by the synthetic-fixture tests and the live-corpus
    test. Polished drift causes a pytest failure; drafting/reviewed drift
    emits a warning naming the offenders.
    """
    polished_drift = [r for r in records if r.review_state == "polished"]
    warn_drift = [
        r for r in records if r.review_state in ("drafting", "reviewed")
    ]
    if warn_drift:
        names = ", ".join(str(r.doc_path) for r in warn_drift)
        warnings.warn(
            f"{len(warn_drift)} doc(s) in drafting/reviewed tier have drifted: {names}",
            stacklevel=2,
        )
    if polished_drift:
        names = "\n".join(
            f"  - {r.doc_path} (triggered by {r.triggering_source_paths} "
            f"@ {r.triggering_commit_shas})"
            for r in polished_drift
        )
        pytest.fail(
            f"{len(polished_drift)} polished-tier doc(s) have drifted "
            f"against their depends-on source files:\n{names}"
        )


def test_polished_drift_fails(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)
    _commit_file(repo, "src/foo.py", "# v1\n", "2025-12-01", "src foo")
    _commit_file(
        repo,
        "docs/polished.md",
        _doc("Polished", "polished", "2026-01-01", ["src/foo.py"]),
        "2026-01-02",
        "add polished doc",
    )
    _commit_file(repo, "src/foo.py", "# v2\n", "2026-03-15", "edit foo")

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    with pytest.raises(pytest.fail.Exception):
        _assert_polished_drift_fails(records)


def test_drafting_drift_warns_only(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)
    _commit_file(repo, "src/foo.py", "# v1\n", "2025-12-01", "src foo")
    _commit_file(
        repo,
        "docs/drafting.md",
        _doc("Drafting", "drafting", "2026-01-01", ["src/foo.py"]),
        "2026-01-02",
        "add drafting doc",
    )
    _commit_file(repo, "src/foo.py", "# v2\n", "2026-03-15", "edit foo")

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _assert_polished_drift_fails(records)
    # Drafting drift produced a warning.
    assert any("drafting.md" in str(w.message) for w in caught)


def test_reviewed_drift_warns_only(tmp_path: Path) -> None:
    repo = tmp_path
    _init_repo(repo)
    _commit_file(repo, "src/foo.py", "# v1\n", "2025-12-01", "src foo")
    _commit_file(
        repo,
        "docs/reviewed.md",
        _doc("Reviewed", "reviewed", "2026-01-01", ["src/foo.py"]),
        "2026-01-02",
        "add reviewed doc",
    )
    _commit_file(repo, "src/foo.py", "# v2\n", "2026-03-15", "edit foo")

    records = doc_drift.detect_drift(repo / "docs", repo_root=repo)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _assert_polished_drift_fails(records)
    assert any("reviewed.md" in str(w.message) for w in caught)


def test_live_corpus_polished_tier_has_no_drift() -> None:
    """The CI gate: run the drift detector against the actual `docs/`.

    Today the corpus has zero polished docs (everything is `drafting`
    post-migration), so this passes trivially. As docs are promoted to
    `polished`, drift in those docs starts failing CI per D11 / D12.
    """
    records = doc_drift.detect_drift(DOCS_ROOT, repo_root=REPO_ROOT)
    _assert_polished_drift_fails(records)
