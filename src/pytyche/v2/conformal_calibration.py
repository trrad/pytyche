"""Doubly-robust pseudo-outcomes for BCF posterior calibration.

Provides unbiased individual CATE estimates from observed data via the
DR-learner formula (Kennedy 2023, Alaa et al. NeurIPS 2023).  These serve
as ground truth surrogates for assessing posterior calibration without
access to true CATEs.

Status
------
The DR pseudo-outcome computation is validated and production-ready.

Split-conformal calibration of BCF intervals (the intended next step) is
**blocked**: DR pseudo-outcomes on zero-inflated revenue have variance
~100x the BCF posterior width due to IPW noise amplification on the
hurdle outcome.  Standard conformal nonconformity scores are dominated
by this noise, producing scale factors of 20-60x (should be ~1.2-1.4x)
and 100% overcoverage.

This is a fundamental mismatch between conformal meta-learners (designed
for continuous outcomes) and hurdle/zero-inflated data.  Possible paths
forward:
- Group-level calibration (aggregate DR pseudo-outcomes within segments
  to reduce variance before computing nonconformity scores)
- Channel-level conformal (calibrate conversion and severity channels
  separately — each is continuous, avoiding the zero-inflation problem)
- Variance-aware scoring (decompose DR variance into estimation error vs.
  IPW noise, calibrate only the estimation component)

Public API
----------
    compute_dr_pseudo_outcomes — DR CATE pseudo-outcomes from observed data
"""

from __future__ import annotations

import numpy as np


def compute_dr_pseudo_outcomes(
    Y_obs: np.ndarray,
    Z: np.ndarray,
    mu_hat_0: np.ndarray,
    mu_hat_1: np.ndarray,
    tau_hat: np.ndarray,
    propensity: np.ndarray,
) -> np.ndarray:
    """Compute doubly-robust CATE pseudo-outcomes.

    Formula:
        Y_DR_i = tau_hat_i + Z_i/e_i * (Y_i - mu_hat_1_i)
                           - (1 - Z_i)/(1 - e_i) * (Y_i - mu_hat_0_i)

    This is unbiased for tau(x) under standard CATE assumptions
    (unconfoundedness, overlap).  The "doubly robust" property means it
    remains consistent if either the outcome model (mu_hat) or the
    propensity model is correctly specified.

    Parameters
    ----------
    Y_obs : (n,)
        Observed outcome (revenue, 0 for non-converters).
    Z : (n,)
        Treatment indicator {0, 1}.
    mu_hat_0 : (n,)
        Estimated E[Y|X, Z=0] — posterior mean RPV under control.
    mu_hat_1 : (n,)
        Estimated E[Y|X, Z=1] — posterior mean RPV under treatment.
    tau_hat : (n,)
        CATE point estimate (posterior mean RPV CATE = mu_hat_1 - mu_hat_0).
    propensity : (n,)
        P(Z=1|X) — per-visitor propensity scores.

    Returns
    -------
    (n,) DR pseudo-outcomes, unbiased estimates of individual CATEs.
    """
    return (
        tau_hat
        + Z / propensity * (Y_obs - mu_hat_1)
        - (1 - Z) / (1 - propensity) * (Y_obs - mu_hat_0)
    )
