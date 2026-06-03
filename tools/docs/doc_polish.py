"""Doc polish-score reporter.

Walks `docs/`, reads frontmatter, and produces an aggregate `PolishSummary`:
per-review-state counts, a total, the count of `owner == unowned` docs, and
a per-quadrant breakdown for the health dashboard. The `pages` job's
`docs-health` step runs this alongside `doc_drift` and writes the combined
output to `docs/meta/_health_data.json`. CLI:
`python -m tools.docs.doc_polish --docs-root docs/ [--json-out PATH]`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tools.docs.doc_frontmatter import _parse_frontmatter, iter_docs

_QUADRANT_FROM_PATH = {
    "tutorials": "tutorial",
    "how-to": "how-to",
    "concepts": "concept",
    "reference": "reference",
}


@dataclass(frozen=True)
class PolishSummary:
    """Aggregate polish-state counts across the doc corpus."""

    total: int
    polished: int
    reviewed: int
    drafting: int
    unowned_count: int
    by_quadrant: dict[str, int] = field(default_factory=dict)


def summarize(
    docs_root: Path,
    repo_root: Path | None = None,
) -> PolishSummary:
    """Walk `docs_root`, parse each in-scope doc's frontmatter, return
    aggregate counts. `repo_root` is accepted for API symmetry with
    `doc_drift.detect_drift` but is currently unused — the reporter does
    not resolve `depends-on` paths."""
    docs_root = docs_root.resolve()
    del repo_root  # accepted for API symmetry; not currently used

    total = 0
    polished = 0
    reviewed = 0
    drafting = 0
    unowned = 0
    by_quadrant: dict[str, int] = {}

    for doc_path in iter_docs(docs_root):
        data = _parse_frontmatter(doc_path)
        total += 1

        state = data["review-state"]
        if state == "polished":
            polished += 1
        elif state == "reviewed":
            reviewed += 1
        elif state == "drafting":
            drafting += 1
        # Schema validation elsewhere guarantees one of these three; any
        # other value would be caught by `test_frontmatter_schema.py`.

        if data.get("owner") == "unowned":
            unowned += 1

        quadrant = _infer_quadrant(doc_path, docs_root, data)
        if quadrant is not None:
            by_quadrant[quadrant] = by_quadrant.get(quadrant, 0) + 1

    return PolishSummary(
        total=total,
        polished=polished,
        reviewed=reviewed,
        drafting=drafting,
        unowned_count=unowned,
        by_quadrant=by_quadrant,
    )


# ---- internals --------------------------------------------------------


def _infer_quadrant(
    doc_path: Path, docs_root: Path, data: dict[str, object]
) -> str | None:
    explicit = data.get("quadrant")
    if isinstance(explicit, str):
        return explicit
    rel = doc_path.relative_to(docs_root)
    if rel.parts:
        return _QUADRANT_FROM_PATH.get(rel.parts[0])
    return None


# ---- CLI --------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.docs.doc_polish",
        description="Aggregate review-state counts across the doc corpus.",
    )
    parser.add_argument(
        "--docs-root",
        type=Path,
        required=True,
        help="Path to the docs/ tree to scan.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="If set, write the summary as JSON to this path.",
    )
    args = parser.parse_args(argv)

    summary = summarize(args.docs_root)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(asdict(summary), indent=2),
            encoding="utf-8",
        )

    print(
        f"polish summary for {args.docs_root}:\n"
        f"  total:     {summary.total}\n"
        f"  polished:  {summary.polished}\n"
        f"  reviewed:  {summary.reviewed}\n"
        f"  drafting:  {summary.drafting}\n"
        f"  unowned:   {summary.unowned_count}\n"
        f"  by quadrant: {summary.by_quadrant}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
