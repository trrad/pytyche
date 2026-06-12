"""Public API docstring coverage — the curated public surface must stay documented.

The curated Public surface is D3 from the `pytyche-docs-site` design:
the modules a typical user is expected to reach for. This test enumerates
every public symbol defined in those modules (and their non-private
submodules, since several entries are packages), counts how many carry a
non-trivial docstring, and asserts the coverage ratio is at least the
floor committed to `docs/coverage-baseline.json`.

What counts as "documented":
- `inspect.getdoc(sym)` is non-None.
- Its character length is at least 32.
- Its first line, stripped, is not identical to the symbol's name
  (a one-liner that just repeats the class name is no docstring at all
  in practice).

What counts as a "public symbol of module M":
- Defined IN M (i.e. `getattr(sym, "__module__", None) == M`). Re-exports
  from other modules don't double-count.
- Name does not start with an underscore.
- Is not itself a module (submodule references don't count as a symbol).

The curated list is **packages and modules**; for packages we recurse one
level into non-private submodules. We do not import `_private` submodules
(those are explicitly internal), and we do not walk transitive sub-packages
unless a user would obviously land there (none of the curated entries
have nested sub-packages on this list).
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_PATH = REPO_ROOT / "docs" / "coverage-baseline.json"

# D3 — the curated Public surface (extended by pytyche-l2-power-user-api
# tasks 2.7/2.9: pt.fit dispatch, result types + methods, the analysis
# package, viz; hurdle.compose widened to the bcf.hurdle package whose
# __init__ now hosts the public fit_hurdle_bcf). This list is
# load-bearing; do not edit it without a corresponding change delta.
PUBLIC_MODULES: tuple[str, ...] = (
    "pytyche.bcf.continuous",
    "pytyche.bcf.binary",
    "pytyche.bcf.hurdle",
    "pytyche.bcf.dispatch",
    "pytyche.bcf.config",
    "pytyche.analysis",
    "pytyche.viz",
    "pytyche.calibrate",
    "pytyche.target.sequential",
    "pytyche.generators",
    "pytyche.contracts",
    "pytyche.diagnostics.run_monitor",
    "pytyche.experiment.schedule",
    "pytyche.experiment.cells",
    "pytyche.experiment.sequential",
    "pytyche.experiment.experiment",
    "pytyche.experiment.recommendation",
    "pytyche.experiment.simulate",
    "pytyche.setup",
)

# Minimum docstring length (chars) for a symbol to count as documented.
# 32 chars is enough to require something beyond a one-word stub like
# "Full simulation output." (22 chars) but short enough that a tight
# one-line "Apply isotonic R(p) recalibration to posterior intervals."
# (~55 chars) still passes.
_MIN_DOCSTRING_CHARS = 32


@dataclass(frozen=True)
class SymbolRecord:
    """Single public symbol with its module home and doc state."""

    qualname: str  # e.g. "pytyche.contracts.AnalysisResult"
    module: str  # e.g. "pytyche.contracts"
    name: str  # e.g. "AnalysisResult"
    documented: bool

    def __str__(self) -> str:
        return self.qualname


def _expand_modules(top_names: tuple[str, ...]) -> list[str]:
    """Expand each curated entry; recurse one level into packages."""
    out: list[str] = []
    for top in top_names:
        mod = importlib.import_module(top)
        out.append(top)
        if hasattr(mod, "__path__"):
            # Package — walk non-private submodules at depth 1.
            for info in pkgutil.iter_modules(mod.__path__, prefix=top + "."):
                short = info.name.rsplit(".", 1)[-1]
                if short.startswith("_"):
                    continue
                # Skip sub-packages; the curated list doesn't include any
                # nested-sub-package cases, so walking deeper would just
                # bloat coverage with internal trees that aren't curated.
                if info.ispkg:
                    continue
                out.append(info.name)
    return out


def _iter_public_symbols(module_name: str) -> Iterator[tuple[str, Any]]:
    """Yield (name, value) for every public symbol defined IN this module."""
    mod = importlib.import_module(module_name)
    for sym_name, sym in inspect.getmembers(mod):
        if sym_name.startswith("_"):
            continue
        if inspect.ismodule(sym):
            continue
        try:
            home = getattr(sym, "__module__", None)
        except Exception:  # noqa: BLE001 — defensive against odd descriptors
            home = None
        if home is None:
            continue
        if home != module_name:
            # Re-export from another module — credit that module.
            continue
        yield sym_name, sym


def _is_documented(sym: Any, sym_name: str) -> bool:
    """Apply the spec's three docstring rules."""
    doc = inspect.getdoc(sym)
    if doc is None:
        return False
    if len(doc) < _MIN_DOCSTRING_CHARS:
        return False
    first_line = doc.split("\n", 1)[0].strip()
    if first_line == sym_name:
        return False
    return True


def _collect_records() -> list[SymbolRecord]:
    """Collect a flat list of every public symbol record."""
    records: list[SymbolRecord] = []
    for module_name in _expand_modules(PUBLIC_MODULES):
        for sym_name, sym in _iter_public_symbols(module_name):
            qualname = f"{module_name}.{sym_name}"
            records.append(
                SymbolRecord(
                    qualname=qualname,
                    module=module_name,
                    name=sym_name,
                    documented=_is_documented(sym, sym_name),
                )
            )
    return records


def _load_baseline() -> float:
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    raw = data["public_api_docstring_coverage"]
    if not isinstance(raw, (int, float)):
        raise TypeError(
            f"public_api_docstring_coverage must be numeric; got {type(raw).__name__}"
        )
    return float(raw)


@pytest.fixture(scope="module")
def coverage_records() -> list[SymbolRecord]:
    """All public-API symbol records, collected once per test session."""
    return _collect_records()


def test_curated_public_modules_are_importable() -> None:
    """Every curated module imports cleanly — surfaces broken curation."""
    for name in PUBLIC_MODULES:
        importlib.import_module(name)  # raises ImportError on bad entry


def test_public_api_docstring_coverage_meets_baseline(
    coverage_records: list[SymbolRecord],
) -> None:
    """Coverage ratio is at least the value committed in coverage-baseline.json."""
    if not coverage_records:
        pytest.fail(
            "No public symbols collected — the curated list expansion produced "
            "an empty corpus. Investigate _expand_modules / _iter_public_symbols."
        )
    documented = sum(1 for r in coverage_records if r.documented)
    total = len(coverage_records)
    ratio = documented / total
    baseline = _load_baseline()

    if ratio < baseline:
        undoc = [r.qualname for r in coverage_records if not r.documented]
        joined = "\n".join(f"  - {q}" for q in undoc)
        pytest.fail(
            f"Public API docstring coverage regressed: "
            f"{documented}/{total} = {ratio:.4f} < baseline {baseline:.4f}.\n"
            f"Undocumented symbols ({len(undoc)}):\n{joined}"
        )

    # Emit a single human-readable summary line so the docs-tests CI job
    # log surfaces the measured ratio without parsing JSON.
    print(
        f"[doc-coverage] public_api_docstring_coverage = "
        f"{ratio:.4f} ({documented}/{total}) "
        f"passes baseline {baseline:.4f}"
    )


def test_public_api_coverage_emits_per_module_breakdown(
    coverage_records: list[SymbolRecord],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Per-module breakdown — what's covered, what isn't, surfaced for CI summary."""
    by_module: dict[str, list[SymbolRecord]] = {}
    for r in coverage_records:
        by_module.setdefault(r.module, []).append(r)

    print()  # readability in -v output
    for module_name in sorted(by_module):
        records = by_module[module_name]
        doc_count = sum(1 for r in records if r.documented)
        total = len(records)
        undoc = [r.name for r in records if not r.documented]
        line = f"[doc-coverage] {module_name}: {doc_count}/{total}"
        if undoc:
            line += f" undocumented={undoc}"
        print(line)

    captured = capsys.readouterr()
    # Sanity: the output is non-empty (the loop ran at least once).
    assert "[doc-coverage]" in captured.out


def test_trivial_docstring_is_not_counted_documented() -> None:
    """Symbol whose docstring is shorter than 32 chars or equals its name fails."""

    class _Stub:
        """short"""

    class _NameStub:
        """_NameStub"""

    class _ProperlyDocumented:
        """A meaningful docstring that meets the 32-character floor."""

    assert _is_documented(_Stub, "_Stub") is False
    assert _is_documented(_NameStub, "_NameStub") is False
    assert _is_documented(_ProperlyDocumented, "_ProperlyDocumented") is True


def test_expand_modules_includes_curated_top_level() -> None:
    """Sanity: expansion contains every curated entry verbatim."""
    expanded = set(_expand_modules(PUBLIC_MODULES))
    for top in PUBLIC_MODULES:
        assert top in expanded, f"curated entry {top!r} missing from expansion"
