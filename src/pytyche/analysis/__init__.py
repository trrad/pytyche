"""L2 power-user analysis surface.

This package owns the L2 analysis-method implementations (the canonical
``analyze`` assembly, policy-tree fitting, Thompson allocation,
recommendation summaries, calibration attach, sim-mode truth evaluation)
behind the methods on the three posterior result types.  Exports the
:class:`PolicyTreeResult` and :class:`TruthComparison` result types.
"""

from pytyche.analysis._policy_tree import PolicyTreeResult
from pytyche.analysis._truth import TruthComparison

__all__ = ["PolicyTreeResult", "TruthComparison"]
