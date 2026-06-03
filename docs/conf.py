"""Sphinx configuration for the pytyche doc site.

See https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make src/ and tools/ importable so autodoc and the health-dashboard
# build hook can find them without an editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

project = "pytyche"
author = "Tim Radcliffe"
copyright = f"2026, {author}"  # noqa: A001

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.doctest",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_sitemap",
]

# Intersphinx is intentionally NOT enabled in v0.1 — it requires network
# access at build time to fetch upstream `objects.inv` files. CI runners on
# GitLab have network, but local builds in offline environments do not, and
# the strict `-W` mode promotes the "failed to reach inventory" warning to a
# fatal error. A follow-up doc-polish change can add intersphinx back with
# pre-cached inventories.

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

# MyST configuration — keep small and explicit. Enable colon-fence so
# `:::{note}` style admonitions work, and `deflist` for definition lists.
myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "linkify",
    "substitution",
    "tasklist",
]
myst_heading_anchors = 3

# Autodoc / autosummary
autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}
autodoc_typehints = "description"
typehints_fully_qualified = False
always_document_param_types = True

# Strictness — warn on missing cross-references; convert warnings to errors via
# the `-W` flag in CI. nitpick_ignore lives here so suppressions are centrally
# tracked; each entry below requires a `#` comment naming the rationale on the
# preceding line.
nitpicky = True
nitpick_ignore: list[tuple[str, str]] = [
    # No suppressions yet; add entries as `("py:class", "FullyQualifiedName")`
    # with a comment above explaining why the reference cannot be resolved.
]

# Warning suppressions for legacy migrated concept docs whose bodies the
# doc-cleanup follow-up change owns. Each entry below has a rationale.
suppress_warnings: list[str] = [
    # sharedforest-research-agent.md is the raw output of a research agent
    # containing 18 H1 headings and mixed-language code blocks (R/Rcpp tagged
    # as cpp). The body structure is preserved per the migration contract; the
    # follow-up doc-cleanup change rewrites it.
    "myst.header",
    # Same doc — the cpp-tagged code blocks contain Rcpp / R idioms that the
    # cpp Pygments lexer cannot tokenize. The build still renders correctly in
    # relaxed mode. Doc-cleanup change retags or rewrites.
    "misc.highlighting_failure",
    # statistical-honesty.md is migrated from a previous (Stoa) doc tree and
    # contains cross-references to documents that were never carried over
    # (commerce-intelligence, experiment-decision-journey, etc.). Doc-cleanup
    # change reworks these references.
    "myst.xref_missing",
]

# HTML output
html_theme = "furo"
html_title = "pytyche"
html_static_path = ["_static"]
html_baseurl = "https://tradcliffe2.gitlab.io/tyche/"
sitemap_url_scheme = "{link}"

# Exclude scratch, build dirs, schemas, the autosummary stub dir, and the
# legacy `bcf-spike-findings.md` at docs/ root (pre-existing research note;
# the doc-cleanup follow-up change decides whether to migrate it into
# concepts/ or move it to docs/scratch/).
exclude_patterns = [
    "_build",
    ".doctrees",
    "scratch",
    "_schemas",
    "**/.ipynb_checkpoints",
    "reference/_autosummary",
    "bcf-spike-findings.md",
]

# Default role lets bare `backtick` references render as cross-refs.
default_role = "any"


def setup(app):  # noqa: ARG001
    """Register the doc-health dashboard hook if it is importable.

    The hook reads `docs/meta/_health_data.json` (written by the CI
    `docs-health` step) and renders the doc-health page at build time.
    Absent in local builds without a prior health step; the page falls
    back to a "no data yet" placeholder body.
    """
    # Lazy import so a missing _ext directory does not break local builds
    # before the dashboard ships.
    ext_root = _REPO_ROOT / "docs" / "_ext"
    if ext_root.is_dir():
        sys.path.insert(0, str(ext_root))
        try:
            import health_dashboard  # type: ignore[import-not-found]

            health_dashboard.register(app)
        except ImportError:
            # Dashboard helper not yet built; silently skip — the page
            # still renders its static placeholder body.
            pass
