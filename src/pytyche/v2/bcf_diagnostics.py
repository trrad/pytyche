"""Legacy re-export shim for BCF diagnostics.

This module forwards to the canonical homes during the establish-canonical-api
transition:
    - BCF-specific diagnostics → pytyche.bcf.diagnostics
    - General convergence (ESS, R-hat, stability) → pytyche.diagnostics.convergence

The 9 scripts that still import via `pytyche.v2.bcf_diagnostics` keep working;
Stage J (task 12.17) re-points them to canonical paths, and Stage L (task 14.2)
removes this shim along with the rest of the pytyche.v2 namespace.
"""

from __future__ import annotations

# BCF-specific diagnostics: BCFDiagnosticData, extract_diagnostics_*,
# compute_segment_diagnostics, compute_slim_diagnostics,
# compute_channel_attribution, compute_coverage, compute_miscalibration_area,
# presort_samples, compute_calibration_curve, compute_chain_diagnostics,
# compute_scorecard (the diagnostics traffic-light variant), etc.
from pytyche.bcf.diagnostics import *  # noqa: F401,F403

# General convergence (also referenced from a few diagnostic scripts):
from pytyche.diagnostics.convergence import (  # noqa: F401
    compute_ess,
    compute_posterior_stability,
    compute_rhat,
)
