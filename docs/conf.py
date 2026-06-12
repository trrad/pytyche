"""Sphinx configuration for the pytyche doc site.

See https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Make src/ and tools/ importable so autodoc and the health-dashboard
# build hook can find them without an editable install.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

# JAX allocates GPU memory on demand throughout the build. Two processes
# touch JAX here: the sphinx process (autodoc imports reach modules with
# import-time jnp constants, which initialize the backend) and the
# executed-tutorial kernel (real GPU fits). With JAX's default 75%
# preallocation the first one starves the second — observed as a
# CUDA_ERROR_OUT_OF_MEMORY in the tutorial's largest fit. The kernel
# inherits this env var from the build process. setdefault so a caller
# can still override.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

# XLA's C++ advisory logging (slow-compile alarms etc.) is captured into
# executed cells' stderr and would render in the published pages as
# error-looking noise. FATAL-only for the build; real failures still
# surface as Python exceptions, which fail the build loudly.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

project = "pytyche"
author = "Tim Radcliffe"
copyright = f"2026, {author}"  # noqa: A001

extensions = [
    # myst_nb supersedes myst_parser and adds {code-cell} / notebook
    # execution support. Do NOT list myst_parser separately.
    "myst_nb",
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
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

# myst-nb — notebook execution policy.
#
# "cache" executes code-cells at build time and memoizes results in
# .jupyter_cache: a cell re-executes only when its content changes, so
# local doc iteration doesn't re-pay the tutorial's MCMC fits on every
# build (a fresh checkout pays once). Outputs in the built site are
# always real executions — never hand-written.
#
nb_execution_mode = "cache"
# Pin the cache location independent of the sphinx output dir: docs-build
# (outdir docs/_build/html) and pages (outdir public/) must hit the SAME
# cache or the CI cache entry is useless for one of them.
nb_execution_cache_path = str(Path(__file__).parent / "_build" / ".jupyter_cache")
nb_execution_excludepatterns = []
# Generous per-cell ceiling. The canonical adaptive tutorial fits on GPU
# at semi-real sizes — its largest round (350k cumulative visitors)
# measures ~600s on the dev RTX 5000; the L2 tutorial's CPU fits run
# minutes. Building this site requires a CUDA-capable machine until the
# GPU CI runner exists.
nb_execution_timeout = 900
nb_merge_streams = True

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
# `autosummary_ignore_module_all = True` is the default; we keep it so the
# generated stubs list every public symbol on a module regardless of whether
# `__all__` is declared (some modules use `__all__` only for re-export
# bookkeeping and we still want autodoc to render the in-module definitions).
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "member-order": "bysource",
    # Mirror autosummary's behavior on the autodoc side so `__all__` does
    # not silently hide in-module definitions. Without this, autosummary
    # lists symbols autodoc then refuses to document, producing dangling
    # references.
    "ignore-module-all": True,
}
autodoc_typehints = "description"
typehints_fully_qualified = False
always_document_param_types = True

# Napoleon — recognize `Fields:` as an alias for the standard `Attributes`
# section. Many dataclass docstrings in `pytyche.contracts` use `Fields:`
# (a more natural term for dataclass fields). Aliasing to `Attributes`
# (instead of the `params_style` custom rendering) lets napoleon parse the
# section body with its tolerant attributes parser, which handles the
# `name: description` lines without tripping docutils' def-list rules.
napoleon_custom_sections = [
    ("Fields", "Attributes"),
]

# Strictness — warn on missing cross-references; convert warnings to errors via
# the `-W` flag in CI. nitpick_ignore lives here so suppressions are centrally
# tracked; each entry below requires a `#` comment naming the rationale on the
# preceding line.
nitpicky = True
nitpick_ignore: list[tuple[str, str]] = [
    # `_HasCateDraws` is a private Protocol used as a structural-typing
    # bound on `apply_layered_calibration`'s `result` argument. It is not
    # autodoc-rendered (leading underscore), so the cross-ref from the
    # function signature cannot resolve. The signature still renders the
    # type name as plain text, which is the desired user-facing behavior.
    ("py:class", "pytyche.calibrate.layered._HasCateDraws"),
]

# Regex-based ignores for external library types. Intersphinx is intentionally
# disabled (see the comment above `extensions`), so any cross-reference into
# numpy / pandas / jax / sklearn / stdlib typing or pathlib cannot resolve.
# These are suppressed here rather than in source docstrings because they
# arise from type annotations on documented signatures — the annotations are
# correct; only the cross-reference resolution is unavailable.
nitpick_ignore_regex: list[tuple[str, str]] = [
    # numpy types referenced in annotations (numpy.ndarray, numpy.uint32, etc.
    # and the `np.ndarray` short form that survives via napoleon parsing).
    (r"py:class", r"numpy\..*"),
    (r"py:class", r"np\.ndarray"),
    # pandas types (DataFrame, Series) in annotations.
    (r"py:class", r"pandas\..*"),
    # jax / xarray types in annotations.
    (r"py:class", r"jax\..*"),
    (r"py:class", r"xarray\..*"),
    # sklearn types in annotations (DecisionTreeClassifier in sequential
    # targeting signatures).
    (r"py:class", r"sklearn\..*"),
    # matplotlib types in annotations (Axes on every pt.viz primitive).
    (r"py:class", r"matplotlib\..*"),
    # stdlib typing / pathlib / datetime / collections / enum — annotated
    # types that need intersphinx to resolve to the Python docs.
    (r"py:class", r"pathlib\..*"),
    (r"py:class", r"datetime\..*"),
    (r"py:class", r"collections\..*"),
    (r"py:class", r"enum\..*"),
    (r"py:data", r"typing\..*"),
    (r"py:data", r"Ellipsis"),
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
html_css_files = ["pytyche.css"]
html_baseurl = "https://tradcliffe2.gitlab.io/tyche/"
sitemap_url_scheme = "{link}"

# Exclude build dirs, schemas, and the scratch tree (research notes,
# session writeups, and other content that isn't ready for the
# published site).
#
# Note: `reference/_autosummary/` is intentionally NOT excluded — those
# are autosummary-generated module stubs that need to be built so the
# autosummary tables in public.rst / internal.rst have valid xref
# targets. The directory is gitignored (docs/_build, docs/.doctrees,
# and reference/_autosummary stubs are regenerated each build).
exclude_patterns = [
    "_build",
    ".doctrees",
    "scratch",
    "_schemas",
    "**/.ipynb_checkpoints",
    # Internal concept drafts: valid concept docs kept under version
    # control and doc-health tracking, but off the published site until
    # the dev/main branch publishing split lands. Full file paths so
    # the orphan-check test can mirror this list verbatim.
    "concepts/severity-calibration-decision-framework.md",
    "concepts/synthetic-pre-optimization.md",
    # Sketch-state drafts for the experiment-structures change: written
    # against the proposed API before implementation (plain fences, no
    # execution); they enter the build when the surface imports.
    "tutorials/batched-thompson-experiment.md",
    "how-to/custom-experiment-structures.md",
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
