"""
CLI entry point for segment registry validation.

Usage:
    python -m pytyche.segments validate [--path PATH]

Exits 0 on success (no errors; warnings are OK).
Exits 1 on validation errors, with human-readable messages.
Reports count of valid definitions on success.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    """Walk up from start until a directory containing .git/ is found.

    Raises RuntimeError if no git root is found.
    """
    current = start.resolve()
    while True:
        if (current / ".git").exists():
            return current
        parent = current.parent
        if parent == current:
            raise RuntimeError(
                f"Could not locate git repository root starting from {start}. "
                "Pass --path explicitly to specify the definitions directory."
            )
        current = parent


def _default_definitions_path() -> Path:
    """Return the default definitions path: <repo_root>/segments/definitions/."""
    repo_root = _find_repo_root(Path(__file__))
    return repo_root / "segments" / "definitions"


def _run_validate(path: Path) -> int:
    """Run validation and print results. Returns exit code (0 or 1)."""
    from pytyche.segments.schema import load_definitions

    try:
        definitions = load_definitions(path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    count = len(definitions)
    noun = "definition" if count == 1 else "definitions"
    print(f"OK: {count} valid {noun}")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pytyche.segments",
        description="Validate segment definition YAML files.",
    )
    subparsers = parser.add_subparsers(dest="command")

    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate all definition files in the registry.",
    )
    validate_parser.add_argument(
        "--path",
        type=Path,
        default=None,
        help=(
            "Path to the definitions directory. "
            "Defaults to <repo_root>/segments/definitions/."
        ),
    )

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    # command == "validate"
    path = args.path if args.path is not None else _default_definitions_path()

    if not path.is_dir():
        print(f"ERROR: definitions path is not a directory: {path}", file=sys.stderr)
        sys.exit(1)

    sys.exit(_run_validate(path))


if __name__ == "__main__":
    main()
