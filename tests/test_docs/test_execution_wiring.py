"""Notebook-execution wiring — every `{code-cell}` tutorial executes at build.

The executed-tutorial contract closes through `docs/conf.py`: the global
`nb_execution_mode = "cache"` executes a tutorial whenever its cells
change, and an entry in `nb_execution_excludepatterns` silently opts a
tutorial out of that gate. This pins the wiring so an exclusion can't
reappear unnoticed (the canonical adaptive tutorial shipped excluded
until its surface existed; the closure removed it).
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_conf() -> dict:
    namespace: dict = {"__file__": str(REPO_ROOT / "docs" / "conf.py")}
    exec(  # noqa: S102 — our own conf.py, not external input
        (REPO_ROOT / "docs" / "conf.py").read_text(encoding="utf-8"),
        namespace,
    )
    return namespace


def test_execution_mode_is_cache():
    conf = _load_conf()
    assert conf["nb_execution_mode"] == "cache"


def test_no_tutorial_is_excluded_from_execution():
    conf = _load_conf()
    assert conf["nb_execution_excludepatterns"] == []
