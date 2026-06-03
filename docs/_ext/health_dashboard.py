"""Sphinx extension rendering the doc-health dashboard from CI JSON.

Registers the `health-dashboard` directive used by `docs/meta/health.md`.
The directive reads a JSON file (default `meta/_health_data.json`,
relative to `app.srcdir`) produced by the `pages` CI job's `docs-health`
step (`tools.docs.doc_polish` + `tools.docs.doc_drift` combined into a
single payload with a `generated_at` ISO timestamp). When the JSON is
present, the directive emits a polish-score summary table plus a drift
list grouped by `review-state`. When the JSON is absent (local builds
before CI has run), it emits a "no data yet" note. When the JSON exists
but is malformed, it raises `ExtensionError` with the offending file
named — per CLAUDE.md's "errors must be visible" rule, silent fallback
to a placeholder is not acceptable in that case.

Nodes are built directly with docutils rather than emitted as RST or
MyST source. The directive can be called from either parser; the host
file `docs/meta/health.md` happens to be MyST, but MyST does not
recognize `.. list-table::` RST syntax inside a nested_parse, so we
construct `nodes.table` programmatically and skip the parser hop.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.application import Sphinx
from sphinx.errors import ExtensionError
from sphinx.util.docutils import SphinxDirective

_STATE_ORDER = ("polished", "reviewed", "drafting")


class HealthDashboardDirective(SphinxDirective):
    """Render the doc-health dashboard from `_health_data.json`.

    Usage in MyST::

        ```{health-dashboard}
        :data: meta/_health_data.json
        ```

    The `:data:` path is resolved against `app.srcdir` (i.e., the docs
    source root) so the directive works regardless of where
    `sphinx-build` is invoked from. Defaults to `meta/_health_data.json`.
    """

    has_content = False
    required_arguments = 0
    optional_arguments = 0
    option_spec = {
        "data": directives.unchanged,
    }

    def run(self) -> list[nodes.Node]:
        rel = self.options.get("data", "meta/_health_data.json")
        data_path = Path(self.env.app.srcdir) / rel

        if not data_path.exists():
            return [self._missing_note(data_path.name)]

        try:
            payload = json.loads(data_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ExtensionError(
                f"health-dashboard: {data_path} is not valid JSON: {e}"
            ) from e

        if not isinstance(payload, dict):
            raise ExtensionError(
                f"health-dashboard: {data_path} must contain a JSON object at "
                f"the top level; got {type(payload).__name__}"
            )

        for required in ("polish", "drift"):
            if required not in payload:
                raise ExtensionError(
                    f"health-dashboard: {data_path} is missing required key "
                    f"{required!r}"
                )

        polish = payload["polish"]
        if not isinstance(polish, dict):
            raise ExtensionError(
                f"health-dashboard: {data_path} `polish` must be an object; "
                f"got {type(polish).__name__}"
            )

        drift = payload["drift"]
        if not isinstance(drift, list):
            raise ExtensionError(
                f"health-dashboard: {data_path} `drift` must be a list; "
                f"got {type(drift).__name__}"
            )

        children: list[nodes.Node] = []
        generated_at = payload.get("generated_at")
        if generated_at:
            ts_para = nodes.paragraph()
            ts_para += nodes.emphasis(text=f"Generated at {generated_at}.")
            children.append(ts_para)

        children.extend(self._render_polish(polish))
        children.extend(self._render_drift(drift))
        return children

    # ---- missing-data fallback ----------------------------------------

    @staticmethod
    def _missing_note(filename: str) -> nodes.note:
        note = nodes.note()
        para = nodes.paragraph()
        para += nodes.Text("No health data found at ")
        para += nodes.literal(text=filename)
        para += nodes.Text(
            ". The dashboard refreshes on the next push to main — the "
            "pages CI job writes the JSON before the Sphinx build "
            "consumes it. Local builds without CI data render this "
            "placeholder."
        )
        note += para
        return note

    # ---- polish summary -----------------------------------------------

    def _render_polish(self, polish: dict[str, Any]) -> list[nodes.Node]:
        total = int(polish.get("total", 0))
        polished = int(polish.get("polished", 0))
        reviewed = int(polish.get("reviewed", 0))
        drafting = int(polish.get("drafting", 0))
        unowned = int(polish.get("unowned_count", 0))
        by_quadrant = polish.get("by_quadrant", {}) or {}

        out: list[nodes.Node] = []
        out.append(self._heading("Polish summary"))
        out.append(
            self._make_table(
                ("Metric", "Count"),
                [
                    ("Total docs", str(total)),
                    ("Polished", str(polished)),
                    ("Reviewed", str(reviewed)),
                    ("Drafting", str(drafting)),
                    ("Unowned", str(unowned)),
                ],
            )
        )

        if by_quadrant:
            sub = nodes.paragraph()
            sub += nodes.Text("By quadrant:")
            out.append(sub)
            out.append(
                self._make_table(
                    ("Quadrant", "Count"),
                    [
                        (str(quadrant), str(by_quadrant[quadrant]))
                        for quadrant in sorted(by_quadrant)
                    ],
                )
            )

        return out

    # ---- drift list ---------------------------------------------------

    def _render_drift(self, drift: list[Any]) -> list[nodes.Node]:
        out: list[nodes.Node] = [self._heading("Drift")]

        if not drift:
            empty = nodes.paragraph()
            empty += nodes.Text("No drifted docs detected.")
            out.append(empty)
            return out

        # Group by review-state: polished first, then reviewed, then drafting.
        by_state: dict[str, list[dict[str, Any]]] = {s: [] for s in _STATE_ORDER}
        other: list[dict[str, Any]] = []
        for rec in drift:
            if not isinstance(rec, dict):
                continue
            state = rec.get("review_state", "")
            if state in by_state:
                by_state[state].append(rec)
            else:
                other.append(rec)

        for state in _STATE_ORDER:
            recs = by_state[state]
            if not recs:
                continue
            out.append(self._subheading(f"{state.capitalize()} ({len(recs)})"))
            out.append(self._make_drift_list(recs))

        if other:
            out.append(self._subheading(f"Other ({len(other)})"))
            out.append(self._make_drift_list(other))

        return out

    def _make_drift_list(self, recs: list[dict[str, Any]]) -> nodes.bullet_list:
        blist = nodes.bullet_list()
        for rec in recs:
            blist += self._make_drift_item(rec)
        return blist

    @staticmethod
    def _make_drift_item(rec: dict[str, Any]) -> nodes.list_item:
        doc_path = str(rec.get("doc_path", "<unknown>"))
        last_review = str(rec.get("last_human_review", "<unknown>"))
        sources = rec.get("triggering_source_paths", []) or []
        shas = rec.get("triggering_commit_shas", []) or []

        item = nodes.list_item()
        head = nodes.paragraph()
        head += nodes.literal(text=doc_path)
        head += nodes.Text(f" (last reviewed {last_review})")
        item += head

        if sources:
            sub_label = nodes.paragraph()
            sub_label += nodes.Text("Triggering sources:")
            item += sub_label
            src_list = nodes.bullet_list()
            for src in sources:
                src_item = nodes.list_item()
                src_para = nodes.paragraph()
                src_para += nodes.literal(text=str(src))
                src_item += src_para
                src_list += src_item
            item += src_list

        if shas:
            shas_para = nodes.paragraph()
            short = ", ".join(str(s)[:8] for s in shas)
            shas_para += nodes.Text(f"Triggering commits: {short}")
            item += shas_para

        return item

    # ---- node helpers -------------------------------------------------

    @staticmethod
    def _heading(text: str) -> nodes.rubric:
        # `rubric` is the standard docutils "bold heading-like label not
        # entered in the TOC" node — appropriate for sub-labels inside a
        # directive's output where we don't want to pollute the page TOC
        # with auto-generated section anchors.
        return nodes.rubric(text=text)

    @staticmethod
    def _subheading(text: str) -> nodes.paragraph:
        para = nodes.paragraph()
        para += nodes.strong(text=text)
        return para

    @staticmethod
    def _make_table(
        headers: tuple[str, ...],
        rows: list[tuple[str, ...]],
    ) -> nodes.table:
        ncols = len(headers)
        table = nodes.table(classes=["doc-health-table"])
        tgroup = nodes.tgroup(cols=ncols)
        table += tgroup
        for _ in range(ncols):
            tgroup += nodes.colspec(colwidth=1)

        thead = nodes.thead()
        thead += _table_row(headers, header=True)
        tgroup += thead

        tbody = nodes.tbody()
        for row in rows:
            tbody += _table_row(row)
        tgroup += tbody

        return table


def _table_row(cells: tuple[str, ...], header: bool = False) -> nodes.row:
    row = nodes.row()
    for cell_text in cells:
        entry = nodes.entry()
        para = nodes.paragraph()
        if header:
            para += nodes.strong(text=cell_text)
        else:
            para += nodes.Text(cell_text)
        entry += para
        row += entry
    return row


def register(app: Sphinx) -> None:
    """Register the `health-dashboard` directive with Sphinx.

    Called from `docs/conf.py`'s `setup()` if this module is importable.
    """
    app.add_directive("health-dashboard", HealthDashboardDirective)
