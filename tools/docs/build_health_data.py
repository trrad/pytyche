"""Build the combined `_health_data.json` consumed by the doc-health dashboard.

Runs `tools.docs.doc_polish` and `tools.docs.doc_drift` against a docs root,
combines their outputs into a single JSON payload with the shape:

    {
      "generated_at": "<ISO UTC timestamp>",
      "polish": {<doc_polish.PolishSummary as dict>},
      "drift":  [<doc_drift.DriftRecord as dict>, ...]
    }

Used by the `pages` job's `docs-health` step. The `health-dashboard`
Sphinx directive in `docs/_ext/health_dashboard.py` then consumes the
file during the same job's `sphinx-build`. CLI:
`python -m tools.docs.build_health_data --docs-root docs/ --out docs/meta/_health_data.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from dataclasses import asdict
from pathlib import Path

from tools.docs.doc_drift import detect_drift
from tools.docs.doc_polish import summarize


def build_payload(docs_root: Path, repo_root: Path | None = None) -> dict[str, object]:
    """Run the polish reporter and drift detector and return the combined payload."""
    polish = summarize(docs_root)
    drift = detect_drift(docs_root, repo_root=repo_root)

    return {
        "generated_at": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "polish": asdict(polish),
        "drift": [_drift_to_json(rec) for rec in drift],
    }


def _drift_to_json(rec: object) -> dict[str, object]:
    """Mirror `doc_drift._record_to_json` without taking a private dependency."""
    payload = asdict(rec)  # type: ignore[call-overload]
    payload["doc_path"] = str(payload["doc_path"])
    review = payload["last_human_review"]
    if isinstance(review, datetime.date):
        payload["last_human_review"] = review.isoformat()
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tools.docs.build_health_data",
        description="Combine polish + drift reports into one JSON for the dashboard.",
    )
    parser.add_argument(
        "--docs-root",
        type=Path,
        required=True,
        help="Path to the docs/ tree.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repo root for depends-on resolution. Defaults to docs-root's parent.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to write the combined JSON.",
    )
    args = parser.parse_args(argv)

    payload = build_payload(docs_root=args.docs_root, repo_root=args.repo_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
