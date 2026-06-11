"""L2 power-user analysis surface.

This package owns the L2 analysis-method implementations (policy-tree
fitting, Thompson allocation, recommendation summaries) — the methods land in
tasks of the ``pytyche-l2-power-user-api`` change.  Currently exports the
:class:`PolicyTreeResult` result type.
"""

from pytyche.analysis._policy_tree import PolicyTreeResult

__all__ = ["PolicyTreeResult"]
