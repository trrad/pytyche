"""Planted DGPs + recovery scoring for the partial-pool experiment.

Two structural knobs:
  - participation (conversion rate): low (~5%) vs high (~40%)
  - alignment: severity treatment effect driven by the SAME feature as
    conversion ("aligned") or a DIFFERENT feature ("orthogonal").

The quantity under test is the per-visitor LOG-SEVERITY treatment effect
``true_sev_cate = sev_amp * sev_feat`` — what the tau severity forest(s) should
recover. On the aligned DGP the shared (conversion-dominated) partition already
splits on the right feature; on the orthogonal DGP it does not, and only a
severity-dedicated pool can carve that structure.
"""

from __future__ import annotations

import numpy as np


def make_dgp(n, conv_rate, alignment, *, p=6, sev_amp=0.5, conv_te=0.1,
             sev_sigma=0.3, seed=0):
    """Planted zero-inflated revenue DGP. Returns (X, Z, Yrev, true_sev_cate)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    Z = rng.integers(0, 2, n)

    # Conversion: prognostic on X[0], small treatment effect; intercept tuned
    # to the target marginal rate.
    intercept = np.log(conv_rate / (1.0 - conv_rate))
    conv_lin = intercept + 0.6 * X[:, 0] + Z * conv_te
    pconv = 1.0 / (1.0 + np.exp(-conv_lin))
    conv = rng.uniform(size=n) < pconv

    # Severity treatment effect on the aligned (X0) or orthogonal (X1) feature.
    sev_feat = X[:, 0] if alignment == "aligned" else X[:, 1]
    true_sev_cate = (sev_amp * sev_feat).astype(np.float32)

    sev_base = 3.0 + 0.3 * X[:, 2]            # prognostic severity
    sev_mean = sev_base + Z * true_sev_cate    # treated converters spend per CATE
    logrev = sev_mean + rng.normal(0.0, sev_sigma, n)
    Yrev = np.where(conv, np.exp(logrev), 0.0).astype(np.float32)
    return X, Z, Yrev, true_sev_cate


def score_recovery(est_sev_cate, true_sev_cate):
    """Recovery of the per-visitor log-severity treatment effect."""
    est = np.asarray(est_sev_cate, np.float64)
    tru = np.asarray(true_sev_cate, np.float64)
    rmse = float(np.sqrt(np.mean((est - tru) ** 2)))
    # centered correlation (truth has mean ~0)
    if est.std() < 1e-9 or tru.std() < 1e-9:
        corr = 0.0
    else:
        corr = float(np.corrcoef(est, tru)[0, 1])
    return {"rmse": rmse, "corr": corr,
            "est_std": float(est.std()), "true_std": float(tru.std())}
