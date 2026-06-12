"""Polish-score reporter contract tests.

Covers the "Polish-Score Reporter" requirement scenarios: counts per
review-state plus a total, count of `owner == unowned`, and a per-quadrant
breakdown for the health dashboard.
"""

from __future__ import annotations

from pathlib import Path

from tools.docs import doc_polish


def _doc(
    title: str,
    state: str,
    owner: str = "tradcliffe",
    quadrant: str | None = None,
) -> str:
    quad = f"quadrant: {quadrant}\n" if quadrant else ""
    return (
        "---\n"
        f"title: {title}\n"
        f"review-state: {state}\n"
        "last-human-review: \"2026-06-03\"\n"
        "depends-on: []\n"
        f"owner: {owner}\n"
        f"{quad}"
        "---\n\n"
        f"# {title}\n"
    )


def _write_corpus(
    docs_root: Path,
    entries: list[tuple[str, str, str, str | None]],
) -> None:
    """entries: list of (relative path, state, owner, quadrant)."""
    for rel_path, state, owner, quadrant in entries:
        target = docs_root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_doc(target.stem, state, owner, quadrant), encoding="utf-8")


def test_reporter_counts_per_state(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    _write_corpus(
        docs_root,
        [
            ("a.md", "drafting", "tradcliffe", None),
            ("b.md", "drafting", "tradcliffe", None),
            ("c.md", "reviewed", "tradcliffe", None),
            ("d.md", "polished", "tradcliffe", None),
        ],
    )

    summary = doc_polish.summarize(docs_root, repo_root=tmp_path)

    assert summary.total == 4
    assert summary.polished == 1
    assert summary.reviewed == 1
    assert summary.drafting == 2


def test_reporter_counts_unowned(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    _write_corpus(
        docs_root,
        [
            ("a.md", "drafting", "tradcliffe", None),
            ("b.md", "drafting", "tradcliffe", None),
            ("c.md", "drafting", "tradcliffe", None),
            ("d.md", "drafting", "unowned", None),
            ("e.md", "drafting", "unowned", None),
        ],
    )

    summary = doc_polish.summarize(docs_root, repo_root=tmp_path)

    assert summary.total == 5
    assert summary.unowned_count == 2


def test_reporter_quadrant_breakdown(tmp_path: Path) -> None:
    """Quadrant inferred from path when not explicitly set in frontmatter."""
    docs_root = tmp_path / "docs"
    _write_corpus(
        docs_root,
        [
            ("tutorials/first.md", "drafting", "tradcliffe", None),
            ("tutorials/second.md", "drafting", "tradcliffe", None),
            ("how-to/x.md", "drafting", "tradcliffe", None),
            ("concepts/intended-use.md", "drafting", "tradcliffe", None),
            ("reference/public.md", "drafting", "tradcliffe", None),
        ],
    )

    summary = doc_polish.summarize(docs_root, repo_root=tmp_path)

    assert summary.by_quadrant["tutorial"] == 2
    assert summary.by_quadrant["how-to"] == 1
    assert summary.by_quadrant["concept"] == 1
    assert summary.by_quadrant["reference"] == 1
