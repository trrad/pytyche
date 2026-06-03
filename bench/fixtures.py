"""Deterministic DGP fixtures for BCF benchmarking.

Three fixtures, each ``(n, seed) -> FixtureData``:

- ``stochtree_canonical_continuous``: cribbed verbatim from
  ``stochtree-src/demo/debug/causal_inference.py``. Continuous outcome with
  ``mu_X = pi_X * 5``, ``tau_X = X[:,1] * 2``, Gaussian noise, p=5.
- ``stochtree_canonical_binary``: cribbed from
  ``causal_inference_binary_outcome.py``. Binary outcome via probit link,
  ``mu_x = (1 + g(x5) + x1*x3)*0.25``, ``tau_x = (1 + 2*x2*x4)*0.5``, p=5.
- ``pytyche_clustered_realistic``: pytyche's own joint-hurdle DGP via
  ``pytyche.generators.scenarios.TEMPLATES["clustered_realistic"]`` with
  ``metric_id="revenue_per_visitor"``.

All three return numpy arrays only — no pandas, no I/O. Truth values are
returned for downstream scorecard computation (RMSE, coverage_90,
sign_accuracy).
"""

from __future__ import annotations

import dataclasses

import numpy as np
from scipy.stats import norm


@dataclasses.dataclass(frozen=True)
class FixtureData:
    """Output of a bench fixture: arrays for fitting + truth for scoring.

    ``true_cate`` is the ground-truth conditional average treatment effect on
    the metric-native scale (probability for binary, revenue for hurdle, raw
    units for continuous). ``y_for_binary`` is the boolean outcome for binary
    fixtures and ``None`` otherwise; ``Y_rev`` is the revenue outcome for the
    hurdle fixture and ``None`` otherwise.
    """

    X: np.ndarray
    Z: np.ndarray
    y: np.ndarray
    propensity: np.ndarray
    true_cate: np.ndarray


def stochtree_canonical_continuous(n: int, seed: int) -> FixtureData:
    """Continuous BCF DGP cribbed from stochtree-src/demo/debug/causal_inference.py.

    Pure verbatim port of the ``# Generate sample data`` block (the commented-
    out path that does not load the test CSV). p=5 covariates, propensity
    scores in [0.25, 0.75], Gaussian noise, sigma=1.
    """
    rng = np.random.default_rng(seed)
    p_X = 5
    X = rng.uniform(0, 1, (n, p_X))
    pi_X = 0.25 + 0.5 * X[:, 0]
    Z = rng.binomial(1, pi_X, n).astype(float)

    mu_X = pi_X * 5
    tau_X = X[:, 1] * 2

    epsilon = rng.normal(0, 1, n)
    y = mu_X + tau_X * Z + epsilon

    return FixtureData(
        X=X.astype(np.float64),
        Z=Z.astype(np.float64),
        y=y.astype(np.float64),
        propensity=pi_X.astype(np.float64),
        true_cate=tau_X.astype(np.float64),
    )


def stochtree_canonical_binary(n: int, seed: int) -> FixtureData:
    """Binary BCF DGP cribbed from causal_inference_binary_outcome.py.

    Probit-link binary outcome. p=5 covariates (3 continuous Normal, 1
    Bernoulli, 1 categorical {0,1,2}). The categorical features x4, x5 are
    represented as numeric columns here (not pd.Categorical) so the bench
    interface stays array-only — both stochtree's BCFModel and pytyche's
    fit_binary_bcf accept numeric arrays. CATE is on the probability scale.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(loc=0.0, scale=1.0, size=(n,))
    x2 = rng.normal(loc=0.0, scale=1.0, size=(n,))
    x3 = rng.normal(loc=0.0, scale=1.0, size=(n,))
    x4 = rng.binomial(n=1, p=0.5, size=(n,))
    x5 = rng.choice(a=[0, 1, 2], size=(n,), replace=True)

    def g(v: np.ndarray) -> np.ndarray:
        return np.where(v == 0, 2.0, np.where(v == 1, -1.0, -4.0))

    mu_x = (1.0 + g(x5) + x1 * x3) * 0.25
    tau_x = (1.0 + 2 * x2 * x4) * 0.5

    pi_x = (
        0.8 * norm.cdf(3.0 * mu_x / float(np.std(mu_x)) - 0.5 * x1)
        + 0.05
        + rng.uniform(low=0.0, high=0.1, size=(n,))
    )
    Z = rng.binomial(n=1, p=pi_x, size=(n,))
    E_XZ = mu_x + tau_x * Z
    w = E_XZ + rng.normal(loc=0.0, scale=1.0, size=(n,))
    y = (w > 0).astype(np.int64)

    # CATE on probability scale: P(y=1 | Z=1, X) - P(y=1 | Z=0, X).
    delta_x = norm.cdf(mu_x + tau_x) - norm.cdf(mu_x)

    X = np.column_stack([x1, x2, x3, x4.astype(float), x5.astype(float)])

    return FixtureData(
        X=X.astype(np.float64),
        Z=Z.astype(np.float64),
        y=y.astype(np.float64),
        propensity=pi_x.astype(np.float64),
        true_cate=delta_x.astype(np.float64),
    )


def pytyche_clustered_realistic(n: int, seed: int) -> FixtureData:
    """Joint hurdle DGP from pytyche's own clustered_realistic scenario.

    Wraps ``pytyche.generators.scenarios.TEMPLATES["clustered_realistic"]`` with
    ``metric_id="revenue_per_visitor"`` and pulls the resulting
    ``CalibrationBundle`` apart into bench-compatible arrays.

    Concatenation order: control rows first, treatment rows second. ``Z`` is
    a step vector of [0]*n_control + [1]*n_treatment, matching the convention
    used in ``pytyche.research.stochtree_bcf._prepare_bcf_data``. ``true_cate``
    is the ground-truth RPV CATE per visitor on the revenue scale (dollars).
    """
    from pytyche.generators.core import generate_v2_core
    from pytyche.generators.scenarios import TEMPLATES

    template = TEMPLATES["clustered_realistic"]
    config, _ = template(
        metric_id="revenue_per_visitor",
        effect_scale=1.0,
        n_visitors=n,
        seed=seed,
    )
    bundle = generate_v2_core(config)

    observed = bundle.observed
    truth = bundle.truth

    # Concatenate control + treatment visitor rows in canonical order.
    control_visitors = observed.variants[0].visitors
    treatment_visitors = observed.variants[1].visitors
    feature_cols = [
        c for c in control_visitors.columns
        if c not in ("visitor_id", "experiment_id", "variant",
                     "converted", "revenue", "orders_count", "sessions_count")
    ]
    if not feature_cols:
        raise RuntimeError(
            "pytyche_clustered_realistic: no feature columns found in visitor "
            f"DataFrame. Columns: {list(control_visitors.columns)}"
        )

    import pandas as pd
    all_visitors = pd.concat(
        [control_visitors, treatment_visitors], ignore_index=True
    )
    # Match scripts/run_bcf_diagnostics.py:510-517 (ROADMAP convention):
    # drop cluster_id (latent, not a real feature), then one-hot encode
    # categoricals via pd.get_dummies(drop_first=True), then sort columns
    # for determinism. ~14 columns vs ~9 with integer codes.
    feat = all_visitors[feature_cols].drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(feat, drop_first=True)
    features_encoded = features_encoded.reindex(
        sorted(features_encoded.columns), axis=1,
    )
    X = features_encoded.to_numpy(dtype=np.float64)
    Z = np.concatenate([
        np.zeros(observed.variants[0].n_visitors),
        np.ones(observed.variants[1].n_visitors),
    ])
    Y_rev = all_visitors["revenue"].to_numpy(dtype=np.float64)
    propensity = np.full(len(X), 0.5, dtype=np.float64)

    true_cate = np.asarray(truth.cate_per_visitor.values, dtype=np.float64)
    if true_cate.shape[0] != X.shape[0]:
        raise RuntimeError(
            f"pytyche_clustered_realistic: truth alignment broken — "
            f"true_cate has {true_cate.shape[0]} rows but X has {X.shape[0]}"
        )

    return FixtureData(
        X=X,
        Z=Z,
        y=Y_rev,
        propensity=propensity,
        true_cate=true_cate,
    )


FIXTURES: dict[str, "object"] = {
    "stochtree_canonical_continuous": stochtree_canonical_continuous,
    "stochtree_canonical_binary": stochtree_canonical_binary,
    "pytyche_clustered_realistic": pytyche_clustered_realistic,
}
