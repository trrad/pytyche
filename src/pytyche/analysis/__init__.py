"""L2 power-user analysis surface.

This package owns the L2 analysis-method implementations (the canonical
``analyze`` assembly, policy-tree fitting, Thompson allocation,
recommendation summaries, calibration attach, sim-mode truth evaluation)
behind the methods on the three posterior result types, and exports them
as the public function forms (the methods are lazy delegates to these
same objects).  ``analyze`` here is the POLYMORPHIC form — it also
accepts raw ``ObservedExperimentData`` (fit-then-analyze).  Result types
exported: :class:`PolicyTreeResult` and :class:`TruthComparison`.
"""

from pytyche.analysis._calibrate import apply_calibration
from pytyche.analysis._functions import analyze
from pytyche.analysis._policy_tree import PolicyTreeResult, fit_policy_tree
from pytyche.analysis._recommendation import recommendation_summary
from pytyche.analysis._thompson import thompson_allocation
from pytyche.analysis._truth import TruthComparison, evaluate_against_truth

__all__ = [
    "PolicyTreeResult",
    "TruthComparison",
    "analyze",
    "apply_calibration",
    "evaluate_against_truth",
    "fit_policy_tree",
    "recommendation_summary",
    "thompson_allocation",
]
