"""Frontmatter schema test — every in-scope doc must conform.

The test exists to keep the doc corpus honest: the drift detector, the
polish-score reporter, and the opsx Documentation-Impact dispatch all
consume frontmatter, so the substrate has to be valid before any of
that machinery becomes meaningful. See
`openspec/changes/pytyche-docs-site/specs/documentation-sdlc-integration/spec.md`
under "Per-Doc Frontmatter Schema" for the scenarios this test covers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.docs import doc_frontmatter

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"


def test_every_in_scope_doc_has_valid_frontmatter() -> None:
    errors = doc_frontmatter.validate_corpus(DOCS_ROOT, repo_root=REPO_ROOT)
    if errors:
        # Report every offender at once so a maintainer fixing several
        # docs sees the full set, not one-at-a-time.
        joined = "\n".join(f"  - {e}" for e in errors)
        pytest.fail(
            f"{len(errors)} doc(s) failed frontmatter validation:\n{joined}"
        )


def test_iter_docs_skips_build_dir(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    (docs_root / "_build").mkdir(parents=True)
    (docs_root / "_build" / "stale.md").write_text("no frontmatter here\n")
    (docs_root / "real.md").write_text(_minimal_frontmatter("Real") + "\n# Body\n")

    discovered = sorted(p.name for p in doc_frontmatter.iter_docs(docs_root))

    assert discovered == ["real.md"]


def test_iter_docs_skips_autosummary(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    autosum = docs_root / "reference" / "_autosummary"
    autosum.mkdir(parents=True)
    (autosum / "pytyche.bcf.continuous.md").write_text("no frontmatter\n")
    (docs_root / "kept.md").write_text(_minimal_frontmatter("Kept") + "\n# Body\n")

    discovered = sorted(p.name for p in doc_frontmatter.iter_docs(docs_root))

    assert discovered == ["kept.md"]


def test_iter_docs_skips_meta_health(tmp_path: Path) -> None:
    docs_root = tmp_path / "docs"
    meta = docs_root / "meta"
    meta.mkdir(parents=True)
    (meta / "health.md").write_text("templated; no author frontmatter\n")
    (meta / "index.md").write_text(_minimal_frontmatter("Meta") + "\n# Body\n")

    discovered = sorted(p.name for p in doc_frontmatter.iter_docs(docs_root))

    assert discovered == ["index.md"]


def test_missing_required_field_fails_with_named_offender(tmp_path: Path) -> None:
    # depends-on is required; we omit it.
    doc = tmp_path / "missing_field.md"
    doc.write_text(
        """---
title: A doc missing depends-on
review-state: drafting
last-human-review: "2026-06-03"
owner: tradcliffe
---

# Body
""",
    )

    with pytest.raises(doc_frontmatter.FrontmatterError) as exc_info:
        doc_frontmatter.validate(doc, repo_root=tmp_path)

    msg = str(exc_info.value)
    assert "missing_field.md" in msg
    assert "depends-on" in msg


def test_invalid_review_state_value_fails(tmp_path: Path) -> None:
    doc = tmp_path / "bad_state.md"
    doc.write_text(
        """---
title: A doc with an invalid review-state value
review-state: in-progress
last-human-review: "2026-06-03"
depends-on: []
owner: tradcliffe
---

# Body
""",
    )

    with pytest.raises(doc_frontmatter.FrontmatterError) as exc_info:
        doc_frontmatter.validate(doc, repo_root=tmp_path)

    msg = str(exc_info.value)
    assert "bad_state.md" in msg
    assert "review-state" in msg
    assert "in-progress" in msg


def test_depends_on_unresolved_path_fails(tmp_path: Path) -> None:
    doc = tmp_path / "bad_dep.md"
    doc.write_text(
        """---
title: A doc declaring a depends-on that doesn't exist
review-state: drafting
last-human-review: "2026-06-03"
depends-on:
  - src/pytyche/this_module_does_not_exist.py
owner: tradcliffe
---

# Body
""",
    )

    with pytest.raises(doc_frontmatter.FrontmatterError) as exc_info:
        doc_frontmatter.validate(doc, repo_root=tmp_path)

    msg = str(exc_info.value)
    assert "bad_dep.md" in msg
    assert "src/pytyche/this_module_does_not_exist.py" in msg


def test_depends_on_existing_path_passes(tmp_path: Path) -> None:
    # Create a real file the doc can depend on.
    src = tmp_path / "src" / "thing.py"
    src.parent.mkdir(parents=True)
    src.write_text("# real source\n")

    doc = tmp_path / "good_dep.md"
    doc.write_text(
        """---
title: A valid doc
review-state: drafting
last-human-review: "2026-06-03"
depends-on:
  - src/thing.py
owner: tradcliffe
---

# Body
""",
    )

    # Should not raise.
    doc_frontmatter.validate(doc, repo_root=tmp_path)


def test_no_frontmatter_block_fails(tmp_path: Path) -> None:
    doc = tmp_path / "no_block.md"
    doc.write_text("# Just a body, no YAML up top\n")

    with pytest.raises(doc_frontmatter.FrontmatterError) as exc_info:
        doc_frontmatter.validate(doc, repo_root=tmp_path)

    assert "no_block.md" in str(exc_info.value)


def test_invalid_date_format_fails(tmp_path: Path) -> None:
    doc = tmp_path / "bad_date.md"
    doc.write_text(
        """---
title: A doc with a malformed date
review-state: drafting
last-human-review: not-a-date
depends-on: []
owner: tradcliffe
---

# Body
""",
    )

    with pytest.raises(doc_frontmatter.FrontmatterError) as exc_info:
        doc_frontmatter.validate(doc, repo_root=tmp_path)

    msg = str(exc_info.value)
    assert "bad_date.md" in msg
    assert "last-human-review" in msg


def test_unquoted_yaml_date_fails(tmp_path: Path) -> None:
    """A bare ``2026-06-03`` parses as a YAML date and must be rejected:
    myst-nb cannot JSON-serialize date objects in notebook metadata, so an
    unquoted date crashes the sphinx build for any doc with executed code
    cells (observed 2026-06-12)."""
    doc = tmp_path / "unquoted_date.md"
    doc.write_text(
        """---
title: A doc with an unquoted YAML-native date
review-state: drafting
last-human-review: 2026-06-03
depends-on: []
owner: tradcliffe
---

# Body
""",
    )

    with pytest.raises(doc_frontmatter.FrontmatterError) as exc_info:
        doc_frontmatter.validate(doc, repo_root=tmp_path)

    msg = str(exc_info.value)
    assert "unquoted_date.md" in msg
    assert "quoted string" in msg


def _minimal_frontmatter(title: str) -> str:
    return f"""---
title: {title}
review-state: drafting
last-human-review: "2026-06-03"
depends-on: []
owner: tradcliffe
---"""
