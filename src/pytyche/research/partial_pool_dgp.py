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


def make_dgp(n, conv_rate, alignment, *, p=6, sev_amp=0.5, conv_te_amp=0.6,
             sev_sigma=0.3, seed=0):
    """Planted zero-inflated revenue DGP. Returns (X, Z, Yrev, true_sev_cate).

    The conversion TREATMENT effect is HETEROGENEOUS on X0 (amplitude
    ``conv_te_amp``) so the tau forest has a real conversion-driven reason to
    split on X0 — this is what competes with the severity HTE for splits. The
    severity treatment effect is on X0 (aligned) or X1 (orthogonal). The
    suppression concern is tested by making ``sev_amp`` small relative to
    ``conv_te_amp`` (weak orthogonal severity signal vs strong competing
    conversion signal) at low conversion (few converters).
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)).astype(np.float32)
    Z = rng.integers(0, 2, n)

    # Conversion: prognostic on X[0] + a HETEROGENEOUS treatment effect on X[0].
    intercept = np.log(conv_rate / (1.0 - conv_rate))
    conv_lin = intercept + 0.6 * X[:, 0] + Z * (conv_te_amp * X[:, 0])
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


def inputs_from_gen_config(gen_config, n, seed):
    """Validated v2-core pipeline -> (X, Z, Yrev, true_sev_cate, true_rpv_cate).

    Reuses ``sample_features`` + ``compute_potential_outcomes`` (validated truth)
    and mirrors the standard observe step (scripts/hetero_validation.py). The
    per-visitor true log-severity treatment effect is ``log(m1) - log(m0)``,
    which equals the shift in mean log-revenue the runner's tau_sev recovers
    (the generator samples log-rev ~ N(log(m) - sigma^2/2, sigma), so the
    mean-log shift between arms is log(m1) - log(m0) at equal sigma).
    """
    import pandas as pd

    from pytyche.generators.core import compute_potential_outcomes, sample_features

    rng = np.random.default_rng(seed)
    feats = sample_features(gen_config.feature_sampler, rng, n)
    truth = compute_potential_outcomes(
        feats, gen_config.metric_mode, gen_config.revenue_model)
    feats = feats.drop(columns=["cluster_id"], errors="ignore")
    enc = pd.get_dummies(feats, drop_first=True)
    enc = enc.reindex(sorted(enc.columns), axis=1)
    X = enc.values.astype(np.float32)
    Z = rng.integers(0, 2, n)
    p = np.where(Z, truth.p1_values, truth.p0_values)
    conv = rng.random(n) < p
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    s_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    sev = np.exp(rng.normal(np.log(m_z) - s_z ** 2 / 2, s_z))
    Yrev = np.where(conv, sev, 0.0).astype(np.float32)
    true_sev = (np.log(truth.m1_values) - np.log(truth.m0_values)).astype(np.float32)
    true_rpv = (truth.p1_values * truth.m1_values
                - truth.p0_values * truth.m0_values).astype(np.float32)
    return X, Z, Yrev, true_sev, true_rpv


def make_controlled_gen_config(n, conv_rate, alignment, *, p=8, sev_amp=0.2,
                               conv_te_amp=0.6, sev_sigma=0.4):
    """Controlled orthogonality scenario built on the VALIDATED v2-core surfaces.

    iid standard-normal features (Gaussian copula, identity correlation).
    Conversion: prognostic + HETEROGENEOUS treatment effect both on x0.
    Severity: prognostic on x2; treatment effect on x0 (aligned) or x1
    (orthogonal). Truth is derived by ``compute_potential_outcomes``; only the
    surface *specification* is ours. Returns a ``V2GeneratorConfig``.
    """
    from scipy.special import expit

    from pytyche.generators.core import (
        AssignmentConfig,
        CopulaConfig,
        FeatureSpec,
        MetricMode,
        SurfaceConfig,
        V2GeneratorConfig,
    )

    feats = tuple(FeatureSpec(f"x{i}", "continuous") for i in range(p))
    sampler = CopulaConfig(features=feats, correlation=np.eye(p))
    intercept = float(np.log(conv_rate / (1.0 - conv_rate)))
    sev_col = "x0" if alignment == "aligned" else "x1"

    def p0(X):
        return expit(intercept + 0.6 * X["x0"].to_numpy())

    def p1(X):
        x0 = X["x0"].to_numpy()
        return expit(intercept + 0.6 * x0 + conv_te_amp * x0)

    def m0(X):
        return np.exp(3.0 + 0.3 * X["x2"].to_numpy())

    def m1(X):
        return np.exp(3.0 + 0.3 * X["x2"].to_numpy() + sev_amp * X[sev_col].to_numpy())

    def sig(X):
        return np.full(len(X), sev_sigma)

    metric = MetricMode(
        metric_id="revenue_per_visitor",
        p0_surface=SurfaceConfig(fn=p0), p1_surface=SurfaceConfig(fn=p1),
        m0_surface=SurfaceConfig(fn=m0), m1_surface=SurfaceConfig(fn=m1),
        sigma0_surface=SurfaceConfig(fn=sig), sigma1_surface=SurfaceConfig(fn=sig),
    )
    return V2GeneratorConfig(
        n_visitors=n, feature_sampler=sampler, metric_mode=metric,
        assignment=AssignmentConfig(treatment_allocation=0.5), seed=0)
