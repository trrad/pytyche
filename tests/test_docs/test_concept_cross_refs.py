"""Doc reachability — orphan check across the whole site.

One contract: every doc built into the site has at least one inbound
reference from another doc. A doc with zero inbound references —
neither a markdown link, an RST `:doc:`/`:ref:`, nor a toctree entry
naming its stem — is an orphan and fails the test.

Section indexes (`docs/**/index.md`) are exempt because they're
toctree roots, not toctree entries; they don't need to be linked
*to*. Everything else does.

The previous version of this test enforced a different contract — that
every concept doc must cross-reference `intended-use.md` — which was
dropped along with the cross-ref-line-on-every-page pattern. The
intent (concepts should be reachable) lives on, but as a universal
reachability check, not as a forced link to one specific anchor doc.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"

# Skip Sphinx build artifacts, scratch, schemas, and auto-generated
# reference stubs (those are toctree entries rather than independent
# pages and the autosummary directive registers them itself).
_EXCLUDED_PATH_PARTS = frozenset({"_build", "scratch", "_schemas", ".doctrees"})
_EXCLUDED_PREFIXES = (
    ("reference", "_autosummary"),
)

# Section indexes are toctree roots — exempt from "must be referenced".
_INDEX_FILENAMES = frozenset({"index.md"})


@functools.cache
def _conf_excluded_files() -> frozenset[str]:
    """File-path entries of ``exclude_patterns`` in ``docs/conf.py``.

    The orphan contract covers docs *built into the site*; pages Sphinx
    excludes (e.g. internal concept drafts held off the published site)
    are not built and so are not subject to it. Only plain file-path
    entries are honored here — the directory/glob entries are already
    covered by the static exclusions above.
    """
    namespace: dict = {"__file__": str(DOCS_ROOT / "conf.py")}
    exec(  # noqa: S102 — our own conf.py, not external input
        (DOCS_ROOT / "conf.py").read_text(encoding="utf-8"),
        namespace,
    )
    return frozenset(
        pattern
        for pattern in namespace["exclude_patterns"]
        if pattern.endswith((".md", ".rst")) and "*" not in pattern
    )


def _is_excluded(rel: Path) -> bool:
    if any(part in _EXCLUDED_PATH_PARTS for part in rel.parts):
        return True
    if rel.as_posix() in _conf_excluded_files():
        return True
    return any(rel.parts[: len(prefix)] == prefix for prefix in _EXCLUDED_PREFIXES)


def _site_docs() -> list[Path]:
    """Every .md / .rst doc included in the Sphinx build."""
    out: list[Path] = []
    for pattern in ("*.md", "*.rst"):
        for path in sorted(DOCS_ROOT.rglob(pattern)):
            rel = path.relative_to(DOCS_ROOT)
            if _is_excluded(rel):
                continue
            out.append(path)
    return out


def _orphan_candidates() -> list[Path]:
    """Docs subject to the orphan check (everything except section indexes)."""
    return [p for p in _site_docs() if p.name not in _INDEX_FILENAMES]


@pytest.mark.parametrize(
    "doc",
    _orphan_candidates(),
    ids=lambda p: str(p.relative_to(REPO_ROOT)),
)
def test_doc_has_inbound_reference(doc: Path) -> None:
    """Each non-index doc has at least one inbound reference from elsewhere."""
    stem = doc.stem
    md_link_re = re.compile(rf"\]\([^)]*?{re.escape(stem)}(\.md|\.rst)?(#[^)]*)?\)")
    doc_ref_re = re.compile(rf":doc:`[^`]*?{re.escape(stem)}[^`]*?`")
    toctree_line_re = re.compile(rf"^\s*{re.escape(stem)}\s*$", re.MULTILINE)

    for other in _site_docs():
        if other.resolve() == doc.resolve():
            continue
        try:
            text = other.read_text(encoding="utf-8")
        except OSError:
            continue
        if (md_link_re.search(text)
                or doc_ref_re.search(text)
                or toctree_line_re.search(text)):
            return

    pytest.fail(
        f"{doc.relative_to(REPO_ROOT)} is an orphan — no other doc under "
        f"docs/ references it via markdown link, RST `:doc:`, or toctree "
        f"entry. Either link to it from the appropriate section index "
        f"(or another relevant page), or move it to `docs/scratch/`."
    )


def test_site_docs_collection_is_non_empty() -> None:
    """Sanity: the doc-discovery walk finds at least one doc to check."""
    assert _site_docs(), "Expected to find at least one in-scope doc under docs/"


def test_section_indexes_are_exempt() -> None:
    """Sanity: index.md files are excluded from the orphan check."""
    candidates = _orphan_candidates()
    for doc in candidates:
        assert doc.name != "index.md", (
            f"index.md should be exempt: {doc.relative_to(REPO_ROOT)}"
        )
