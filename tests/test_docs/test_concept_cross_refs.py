"""Concept-doc cross-reference health.

Two contracts:

1. **Every concept doc references intended-use.** For each
   `docs/concepts/*.md` other than `intended-use.md` itself (and the
   section index `index.md`), assert the body contains at least one
   cross-reference to `intended-use.md`. We accept either form:
   - MyST markdown link: `[intended-use](intended-use.md)` or
     `[any text](intended-use.md)` (the migration subagent added the
     italicized `*Context: see [intended-use](intended-use.md) ...*`
     pattern at the top of each migrated concept).
   - RST cross-reference: `:doc:\\`intended-use\\``, or display form
     `:doc:\\`Intended Use <intended-use>\\``.

2. **Orphan check — warning only during grace period.** For each
   concept doc, scan the rest of `docs/` for inbound references TO it.
   A doc with zero inbound references (markdown link, `:doc:`, or
   toctree entry from a parent index) is flagged via `warnings.warn`.
   Per the spec scenario "Orphan concept docs are flagged", this is a
   WARNING for now, not a failure — the spec calls out a grace period
   before the warning converts to a failure.

The migration subagent left several concept docs orphaned. That's a
known state, surfaced here so a reviewer cleaning up the corpus has
the list.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"
CONCEPTS_ROOT = DOCS_ROOT / "concepts"

# Section index files are not subject to the "cross-reference intended-use"
# rule — they're navigation, not content.
_CONCEPT_INDEX_FILES = frozenset({"index.md"})
# `intended-use.md` is the anchor itself, exempt from the back-reference rule.
_INTENDED_USE = "intended-use.md"

# Match a markdown link whose target is `intended-use.md` (with or without
# a leading path) — covers both the migration form and ad-hoc references.
_INTENDED_USE_MD_LINK_RE = re.compile(
    r"\]\([^)]*?intended-use(\.md)?(#[^)]*)?\)"
)
# Match RST `:doc:` references to intended-use, in either bare or display form.
_INTENDED_USE_DOC_REF_RE = re.compile(
    r":doc:`[^`]*?intended-use[^`]*?`"
)


def _concept_docs() -> list[Path]:
    """Every concept doc that's subject to the cross-ref rule."""
    out: list[Path] = []
    for p in sorted(CONCEPTS_ROOT.glob("*.md")):
        if p.name in _CONCEPT_INDEX_FILES:
            continue
        if p.name == _INTENDED_USE:
            continue
        out.append(p)
    return out


@pytest.mark.parametrize(
    "concept_doc",
    _concept_docs(),
    ids=lambda p: p.name,
)
def test_concept_doc_references_intended_use(concept_doc: Path) -> None:
    """Each non-anchor concept doc body cross-references intended-use.md."""
    text = concept_doc.read_text(encoding="utf-8")
    body = _strip_frontmatter(text)

    md_match = _INTENDED_USE_MD_LINK_RE.search(body)
    rst_match = _INTENDED_USE_DOC_REF_RE.search(body)

    if md_match is None and rst_match is None:
        pytest.fail(
            f"{concept_doc.relative_to(REPO_ROOT)} does not cross-reference "
            f"`intended-use.md` (neither a markdown `[...](intended-use.md)` "
            f"link nor a `:doc:` reference was found in the body). "
            f"Add `*Context: see [intended-use](intended-use.md) ...*` near "
            f"the top per the migration convention."
        )


def test_orphan_concept_docs_emit_warnings() -> None:
    """Concept docs with zero inbound refs from elsewhere in `docs/` warn."""
    orphans = _find_orphan_concept_docs()

    if not orphans:
        return  # nothing to warn about — the cleanest possible state

    # Surface every orphan in a single warning so a reviewer sees them
    # together. Using warnings.warn rather than pytest.warns means the
    # test PASSES with the warning surfaced — orphan check is grace-
    # period WARN-only per the spec.
    joined = ", ".join(sorted(p.name for p in orphans))
    warnings.warn(
        f"{len(orphans)} orphan concept doc(s) (no inbound references "
        f"from elsewhere in docs/): {joined}. The orphan check will "
        f"convert from warning to failure after the grace period.",
        stacklevel=2,
    )


def _strip_frontmatter(text: str) -> str:
    """Remove a leading YAML `---`...`---` block, returning just the body."""
    if not text.startswith("---"):
        return text
    rest = text[3:]
    if rest.startswith("\n"):
        rest = rest[1:]
    end = rest.find("\n---")
    if end == -1:
        return text  # malformed; let the frontmatter test catch this
    after = rest[end + 4 :]
    if after.startswith("\n"):
        after = after[1:]
    return after


def _find_orphan_concept_docs() -> list[Path]:
    """Return concept docs with zero inbound references from elsewhere."""
    concepts = list(CONCEPTS_ROOT.glob("*.md"))

    # Build the full set of files we search for inbound references — any
    # file under `docs/` other than the concept itself. Include the
    # toctree-bearing index docs (a toctree entry IS an inbound reference
    # for the purpose of "is this doc reachable").
    all_docs: list[Path] = []
    for path in sorted(DOCS_ROOT.rglob("*.md")):
        rel = path.relative_to(DOCS_ROOT)
        if any(part in {"_build", "scratch", "_schemas", ".doctrees"} for part in rel.parts):
            continue
        if rel.parts[:1] == ("reference",) and len(rel.parts) > 1 and rel.parts[1] == "_autosummary":
            continue
        all_docs.append(path)
    for path in sorted(DOCS_ROOT.rglob("*.rst")):
        rel = path.relative_to(DOCS_ROOT)
        if any(part in {"_build", "scratch", "_schemas", ".doctrees"} for part in rel.parts):
            continue
        if rel.parts[:1] == ("reference",) and len(rel.parts) > 1 and rel.parts[1] == "_autosummary":
            continue
        all_docs.append(path)

    orphans: list[Path] = []
    for concept in concepts:
        if concept.name in _CONCEPT_INDEX_FILES:
            continue
        stem = concept.stem  # e.g. "intended-use"
        if _has_inbound(concept, stem, all_docs):
            continue
        orphans.append(concept)
    return orphans


def _has_inbound(target: Path, stem: str, all_docs: list[Path]) -> bool:
    """Does any non-self doc in `all_docs` reference `target` (by stem)?

    We match a markdown link `(...stem.md)` or `(...stem)`, a `:doc:`
    reference, or a toctree entry naming the stem on its own line. The
    self-file is excluded from the scan.
    """
    # Compile per-target so unrelated stems don't false-positive.
    md_link_re = re.compile(rf"\]\([^)]*?{re.escape(stem)}(\.md)?(#[^)]*)?\)")
    doc_ref_re = re.compile(rf":doc:`[^`]*?{re.escape(stem)}[^`]*?`")
    toctree_line_re = re.compile(rf"^\s*{re.escape(stem)}\s*$", re.MULTILINE)

    for d in all_docs:
        if d.resolve() == target.resolve():
            continue
        try:
            text = d.read_text(encoding="utf-8")
        except OSError:
            continue
        if md_link_re.search(text):
            return True
        if doc_ref_re.search(text):
            return True
        if toctree_line_re.search(text):
            return True
    return False


def test_intended_use_anchor_doc_exists() -> None:
    """Sanity: the intended-use anchor doc exists. Other tests assume this."""
    anchor = CONCEPTS_ROOT / _INTENDED_USE
    assert anchor.exists(), (
        f"Expected anchor doc at {anchor.relative_to(REPO_ROOT)} — without it "
        f"every other concept doc fails the cross-reference rule."
    )


def test_strip_frontmatter_removes_yaml_block() -> None:
    """Sanity: frontmatter stripper leaves only the body."""
    text = """---
title: t
---

# Body
"""
    assert _strip_frontmatter(text).strip() == "# Body"


def test_intended_use_link_regex_matches_migration_form() -> None:
    """Sanity: the regex catches the migration subagent's link form."""
    body = (
        "*Context: see [intended-use](intended-use.md) for the "
        "design-target framing every concept doc inherits.*"
    )
    assert _INTENDED_USE_MD_LINK_RE.search(body) is not None


def test_intended_use_link_regex_matches_relative_path() -> None:
    """Relative path forms (`../concepts/intended-use.md`) also match."""
    body = "See [intended-use](../concepts/intended-use.md) for context."
    assert _INTENDED_USE_MD_LINK_RE.search(body) is not None


def test_intended_use_doc_ref_regex_matches_rst_form() -> None:
    """Sanity: RST `:doc:` form is accepted as a cross-reference."""
    body = "See :doc:`intended-use` for context."
    assert _INTENDED_USE_DOC_REF_RE.search(body) is not None
