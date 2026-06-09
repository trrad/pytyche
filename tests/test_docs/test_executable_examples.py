"""Executable example test — every `{testcode}` block in `docs/` must run.

The doc site uses MyST `{testcode}` directives to mark code blocks that
are intended to be executable. The contract this test enforces:

1. Every `{testcode}` block under `docs/` (excluding `_build/`, `scratch/`,
   `_schemas/`) executes without raising in a fresh Python namespace per
   containing file. Blocks within one file share their namespace (so
   block 2 can use names defined in block 1); blocks across files don't.

2. When a `{testcode}` block is followed by a `{testoutput}` block, the
   stdout produced by the testcode must match the testoutput content
   exactly, modulo trailing whitespace.

JAX device: the test forces `JAX_PLATFORMS=cpu` BEFORE any block runs so
the tutorial's CPU-only example assumption holds in CI. The env var is
set at import time of this module — re-running tests in the same Python
process keeps the setting.

Wall-clock note: Tutorial 1 has 6 testcode blocks; the heaviest one
fits a joint hurdle BCF at small sizing. On JAX-CPU the total runs in
~20 seconds. If this test starts taking >2 minutes, profile rather
than disabling — the blocks are intentionally small.
"""

from __future__ import annotations

import io
import os
import re
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import pytest

# Set JAX_PLATFORMS BEFORE any test imports JAX. Tutorial 1's first
# {testcode} block does `os.environ["JAX_PLATFORMS"] = "cpu"`; we want
# the same effect across all blocks regardless of order.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = REPO_ROOT / "docs"

# Mirror the existing frontmatter validator's exclusion set so the
# executable-example walker sees the same corpus as the rest of the
# docs-tests suite. (Hardcoded here to keep the test module free of a
# cross-module import dependency on doc_frontmatter; the lists are
# stable and tracked together.)
_EXCLUDED_DIR_PARTS = frozenset({"_build", ".doctrees", "_schemas", "scratch"})


# MyST testcode/testoutput blocks render like:
#   ```{testcode}
#   <code>
#   ```
# Capture only the inner content. Use re.DOTALL so the body can span
# multiple lines. Anchor the fences on their own lines to avoid matching
# stray backtick sequences inside prose.
_TESTCODE_RE = re.compile(
    r"^```\{testcode\}\s*\n(.*?)\n```\s*$",
    re.DOTALL | re.MULTILINE,
)
_TESTOUTPUT_RE = re.compile(
    r"^```\{testoutput\}\s*\n(.*?)\n```\s*$",
    re.DOTALL | re.MULTILINE,
)


@dataclass(frozen=True)
class Block:
    """One testcode block plus optional expected-output companion."""

    source: str  # the code itself
    expected_output: str | None  # captured from a directly-adjacent {testoutput}
    span: tuple[int, int]  # (start, end) in the file text for sort + adjacency


def _iter_doc_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root)
        if any(part in _EXCLUDED_DIR_PARTS for part in rel.parts):
            continue
        files.append(path)
    return files


def _parse_blocks(text: str) -> list[Block]:
    """Parse testcode + adjacent testoutput pairs from a single doc body."""
    testcode_matches = list(_TESTCODE_RE.finditer(text))
    testoutput_matches = list(_TESTOUTPUT_RE.finditer(text))

    # An output is associated with a testcode block if it immediately follows
    # that block (only whitespace between them). Implement by walking the
    # outputs once and looking for a testcode whose end is the closest prior
    # block start above the output's start.
    output_by_idx: dict[int, str] = {}
    for out in testoutput_matches:
        # Find the testcode block this output is paired with: the latest
        # testcode whose end is <= the output's start, with only whitespace
        # in between.
        for idx, tc in enumerate(testcode_matches):
            if tc.end() > out.start():
                break
            between = text[tc.end() : out.start()]
            if between.strip() == "":
                # Adjacent — pair this output with that testcode.
                output_by_idx[idx] = out.group(1)
                # Don't break — a later testcode may sit closer, override.
        # Loop completes; the "last seen adjacent" wins. The body of the
        # above loop overwrites output_by_idx[idx] only when a tc is found
        # adjacent to `out`; the latest such idx is the correct pairing.

    blocks: list[Block] = []
    for idx, tc in enumerate(testcode_matches):
        expected = output_by_idx.get(idx)
        blocks.append(
            Block(
                source=tc.group(1),
                expected_output=expected,
                span=(tc.start(), tc.end()),
            )
        )
    blocks.sort(key=lambda b: b.span[0])
    return blocks


def _collect_doc_files_with_blocks() -> list[tuple[Path, list[Block]]]:
    out: list[tuple[Path, list[Block]]] = []
    for path in _iter_doc_files(DOCS_ROOT):
        text = path.read_text(encoding="utf-8")
        blocks = _parse_blocks(text)
        if blocks:
            out.append((path, blocks))
    return out


_FILES_WITH_BLOCKS = _collect_doc_files_with_blocks()


# Docs whose {testcode} forward-references an API that is not yet implemented.
# Keyed by repo-relative path -> reason. Marked xfail(strict=True): once the
# enabling change lands and the block starts passing, the xpass fails the suite,
# forcing this entry's removal — the "flip expectation when the API lands" gate.
_XFAIL_DOCS: dict[str, str] = {
    "docs/tutorials/first-hurdle-bcf-fit.md": (
        "Uses the L2 public surface (fit_hurdle_bcf -> HurdleBCFResult carrying "
        ".rpv_cate_samples) from openspec change pytyche-l2-power-user-api, not yet "
        "implemented. Remove this entry when that change lands."
    ),
    "docs/concepts/multi-arm-hurdle-bcf.md": (
        "The K = 3 worked example is the executable acceptance target for the "
        "multi-arm joint hurdle BCF path (openspec change multi-arm-joint-hurdle-bcf). "
        "It asserts rpv_cate_samples (n, S, K-1) and p_samples/sev_samples (n, S, K) "
        "shapes that fail against today's binary-collapse behavior (a K=3 Z currently "
        "routes to the binary path). Remove this entry when the K >= 3 path lands and "
        "the block passes — the strict xpass will force it."
    ),
}


def _params_for_files() -> list:
    if not _FILES_WITH_BLOCKS:
        return [pytest.param(None, [], id="no-doc-files-with-testcode")]
    params = []
    for path, blocks in _FILES_WITH_BLOCKS:
        rel = str(path.relative_to(REPO_ROOT))
        reason = _XFAIL_DOCS.get(rel)
        marks = [pytest.mark.xfail(reason=reason, strict=True)] if reason else []
        params.append(pytest.param(path, blocks, marks=marks, id=rel))
    return params


@pytest.mark.parametrize("doc_path,blocks", _params_for_files())
def test_doc_testcode_blocks_execute(
    doc_path: Path, blocks: list[Block]
) -> None:
    """Every testcode block in `doc_path` runs in one shared per-file namespace."""
    if not blocks:
        pytest.skip("no testcode blocks in this doc")

    # Fresh namespace per file — block isolation guarantee from the spec.
    ns: dict[str, object] = {"__name__": "__pytyche_doc_test__"}

    for idx, block in enumerate(blocks):
        captured = io.StringIO()
        try:
            with redirect_stdout(captured):
                # Compile so SyntaxError gets a useful filename + lineno.
                code_obj = compile(
                    block.source,
                    str(doc_path) + f"[block {idx}]",
                    "exec",
                )
                exec(code_obj, ns)
        except Exception as exc:
            pytest.fail(
                f"Testcode block {idx} in {doc_path.relative_to(REPO_ROOT)} "
                f"raised {type(exc).__name__}: {exc}\n"
                f"--- block source ---\n{block.source}\n--- end ---"
            )

        if block.expected_output is not None:
            actual = captured.getvalue().rstrip()
            expected = block.expected_output.rstrip()
            if actual != expected:
                pytest.fail(
                    f"Testcode block {idx} in {doc_path.relative_to(REPO_ROOT)} "
                    f"produced stdout that does not match the adjacent "
                    f"`{{testoutput}}` block.\n"
                    f"--- expected ---\n{expected}\n"
                    f"--- actual ---\n{actual}\n--- end ---"
                )


def test_parser_extracts_simple_block() -> None:
    """Sanity: the regex parser actually captures a testcode body."""
    text = """# Title

```{testcode}
x = 1 + 1
```

Some prose.
"""
    blocks = _parse_blocks(text)
    assert len(blocks) == 1
    assert blocks[0].source == "x = 1 + 1"
    assert blocks[0].expected_output is None


def test_parser_pairs_adjacent_testoutput() -> None:
    """An immediately following testoutput is paired with its testcode."""
    text = """# Title

```{testcode}
print("hello")
```

```{testoutput}
hello
```
"""
    blocks = _parse_blocks(text)
    assert len(blocks) == 1
    assert blocks[0].source == 'print("hello")'
    assert blocks[0].expected_output == "hello"


def test_parser_ignores_non_adjacent_testoutput() -> None:
    """An output separated from its testcode by prose is NOT auto-paired."""
    text = """# Title

```{testcode}
print("hello")
```

Some prose in between.

```{testoutput}
hello
```
"""
    blocks = _parse_blocks(text)
    assert len(blocks) == 1
    assert blocks[0].expected_output is None


def test_corpus_contains_at_least_one_executable_block() -> None:
    """Make sure we're not silently passing because the parser found nothing.

    Tutorial 1 is hand-authored with 6 testcode blocks today. If this assertion
    fails it means either the migration changed Tutorial 1 or the regex broke.
    Either way the test must surface, not silently pass on empty corpus.
    """
    total_blocks = sum(len(blocks) for _, blocks in _FILES_WITH_BLOCKS)
    assert total_blocks > 0, (
        "No {testcode} blocks discovered under docs/. Tutorial 1 should have "
        "at least 6. Check the regex or the migration."
    )
