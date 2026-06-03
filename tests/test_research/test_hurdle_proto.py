"""Tests for the hurdle BCF prototype sampler."""

from __future__ import annotations

import numpy as np
import pytest

from pytyche.research.hurdle_proto import (
    HurdleProtoConfig,
    fit_hurdle_bcf_proto,
)


@pytest.mark.statistical
def test_revenue_decomposition_identity() -> None:
    """rpv_cates ≈ conv_revenue_cates + aov_revenue_cates within tolerance."""
    rng = np.random.default_rng(42)
    n, p = 200, 3
    X = rng.standard_normal((n, p))
    Z = rng.binomial(1, 0.5, n).astype(float)
    # Conversion ~50%, revenue for converters ~lognormal
    latent = 0.3 + 0.2 * X[:, 0] + 0.1 * Z
    Y_conv = (rng.standard_normal(n) + latent > 0).astype(float)
    Y_rev = Y_conv * rng.lognormal(2.0, 0.5, n)

    config = HurdleProtoConfig(
        num_trees_mu=10,
        num_trees_tau=5,
        num_gfr=3,
        num_mcmc=10,
        random_seed=42,
    )
    result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, config)

    # Shape checks
    assert result.conv_revenue_cates.shape == (n,)
    assert result.aov_revenue_cates.shape == (n,)

    # Decomposition identity: RPV = conv_revenue + aov_revenue
    reconstructed = result.conv_revenue_cates + result.aov_revenue_cates
    np.testing.assert_allclose(result.rpv_cates, reconstructed, atol=1e-10)
