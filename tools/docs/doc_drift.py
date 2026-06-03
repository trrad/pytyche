"""Doc drift detector.

For each in-scope doc under `docs/`, compares its frontmatter
`last-human-review` date against the git log of its `depends-on` source
paths. Returns a structured `DriftRecord` for each doc whose dependencies
have any commit dated after the review date. Supports an `at_rev` hook so
`opsx:verify` can run the detector twice (pre-rev vs HEAD) and compare
drifted-polished-doc counts. CLI:
`python -m tools.docs.doc_drift --docs-root docs/ [--json-out PATH] [--at-rev SHA]`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tools.docs.doc_frontmatter import (
    FrontmatterError,
    _parse_frontmatter,
    iter_docs,
)


@dataclass(frozen=True)
class DriftRecord:
    """One drifted doc: the doc's identifying frontmatter plus the
    triggering source paths and commit SHAs."""

    doc_path: Path
    review_state: str
    last_human_review: datetime.date
    triggering_source_paths: list[str] = field(default_factory=list)
    triggering_commit_shas: list[str] = field(default_factory=list)


def detect_drift(
    docs_root: Path,
    repo_root: Path | None = None,
    at_rev: str | None = None,
) -> list[DriftRecord]:
    """Scan `docs_root` and return drift records for every drifted doc.

    `repo_root` is the directory `depends-on` paths are resolved against
    (defaults to `docs_root.parent`). `at_rev` is an optional git revision;
    when provided, the detector queries `git log <at_rev> -- <path>` rather
    than HEAD — i.e., reports drift state as of that rev. This is the
    backstop hook the `opsx:verify` skill uses to compare drift counts
    before vs after a change.
    """
    docs_root = docs_root.resolve()
    if repo_root is None:
        repo_root = docs_root.parent
    repo_root = repo_root.resolve()

    records: list[DriftRecord] = []
    for doc_path in iter_docs(docs_root):
        data = _parse_frontmatter(doc_path)
        review_state = data["review-state"]
        last_review_str = data["last-human-review"]
        last_review = _parse_iso_date(doc_path, last_review_str)

        depends_on = data.get("depends-on", [])
        triggering_paths: list[str] = []
        triggering_shas: list[str] = []

        for entry in depends_on:
            commits = _git_log_since(
                repo_root=repo_root,
                path=entry,
                since=last_review,
                at_rev=at_rev,
                doc_path=doc_path,
            )
            if commits:
                triggering_paths.append(entry)
                triggering_shas.extend(sha for sha, _date in commits)

        if triggering_paths:
            records.append(
                DriftRecord(
                    doc_path=doc_path,
                    review_state=review_state,
                    last_human_review=last_review,
                    triggering_source_paths=triggering_paths,
                    triggering_commit_shas=triggering_shas,
                )
            )

    return records


# ---- internals --------------------------------------------------------


def _parse_iso_date(doc_path: Path, value: str) -> datetime.date:
    try:
        return datetime.date.fromisoformat(value)
    except (TypeError, ValueError) as e:
        raise FrontmatterError(
            doc_path,
            f"last-human-review is not an ISO date: {value!r}",
        ) from e


def _git_log_since(
    *,
    repo_root: Path,
    path: str,
    since: datetime.date,
    at_rev: str | None,
    doc_path: Path,
) -> list[tuple[str, str]]:
    """Return (sha, iso_date) for commits on `path` strictly after `since`.

    Uses `git log --since=<L+1day>` so the boundary is "anything dated
    after the review day." Date comparison is then explicit per-commit so
    the boundary is correct regardless of timezone-induced fuzz in
    `--since`.

    Errors are surfaced (per CLAUDE.md): if git fails for a path (e.g.,
    the path is invalid), raise with the doc + path named rather than
    silently skipping.
    """
    cmd = ["git", "log", "--format=%H %ai"]
    if at_rev is not None:
        cmd.append(at_rev)
    cmd.extend(["--", path])

    try:
        result = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"git log failed for {doc_path}'s depends-on entry {path!r} "
            f"(at_rev={at_rev}): {e.stderr.strip() or e}"
        ) from e

    out = result.stdout.strip()
    if not out:
        # No commits found at all for this path. If the path was never
        # committed (typo, renamed, deleted) the frontmatter schema's
        # depends-on existence check should have caught it; but we don't
        # silently treat "no commits ever" the same as "no commits after
        # the review" — escalate explicitly.
        if not (repo_root / path).exists():
            raise RuntimeError(
                f"{doc_path}: depends-on entry {path!r} has no git history "
                "and does not exist on disk"
            )
        return []

    triggering: list[tuple[str, str]] = []
    for line in out.splitlines():
        sha, _, date_part = line.partition(" ")
        # date_part looks like '2026-03-15 12:00:00 +0000'
        date_str = date_part.split()[0]
        commit_date = datetime.date.fromisoformat(date_str)
        if commit_date > since:
            triggering.append((sha, date_str))
    return triggering


# ---- CLI --------------------------------------------------------------


def _record_to_json(rec: DriftRecord) -> dict[str, object]:
    payload = asdict(rec)
    payload["doc_path"] = str(rec.doc_path)
    payload["last_human_review"] = rec.last_human_review.isoformat()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.docs.doc_drift",
        description="Detect drifted docs by comparing last-human-review "
        "to the git log of each doc's depends-on paths.",
    )
    parser.add_argument(
        "--docs-root",
        type=Path,
        required=True,
        help="Path to the docs/ tree to scan.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repo root for depends-on resolution. Defaults to docs-root's parent.",
    )
    parser.add_argument(
        "--at-rev",
        type=str,
        default=None,
        help="Optional git revision to query drift state at (vs HEAD).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="If set, write structured drift records to this path as JSON.",
    )
    args = parser.parse_args(argv)

    records = detect_drift(
        docs_root=args.docs_root,
        repo_root=args.repo_root,
        at_rev=args.at_rev,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps([_record_to_json(r) for r in records], indent=2),
            encoding="utf-8",
        )

    if not records:
        print(f"No drift detected across {args.docs_root}.")
        return 0

    print(f"{len(records)} drifted doc(s):")
    for rec in records:
        print(
            f"  - {rec.doc_path} [{rec.review_state}, reviewed "
            f"{rec.last_human_review.isoformat()}]"
        )
        for src, sha in zip(
            rec.triggering_source_paths, rec.triggering_commit_shas, strict=False
        ):
            print(f"      triggered by {src} @ {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
