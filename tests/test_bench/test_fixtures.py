"""Bench fixture tests — determinism + shape contracts.

Fast-tier: no MCMC, no GPU. Each fixture should be deterministic given
``(n, seed)`` and produce arrays of the expected shape and dtype. The
``pytyche_clustered_realistic`` fixture exercises the generator pipeline,
so we keep ``n`` small (200) — still enough to catch shape regressions.
"""

from __future__ import annotations

import numpy as np
import pytest

from bench.fixtures import (
    FIXTURES,
    FixtureData,
    pytyche_clustered_realistic,
    stochtree_canonical_binary,
    stochtree_canonical_continuous,
)


@pytest.mark.parametrize(
    "fn,n",
    [
        (stochtree_canonical_continuous, 500),
        (stochtree_canonical_binary, 500),
        (pytyche_clustered_realistic, 200),
    ],
)
def test_fixture_is_deterministic(fn, n: int) -> None:
    """Same (n, seed) → same arrays, byte-for-byte."""
    a = fn(n, seed=2026)
    b = fn(n, seed=2026)
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.Z, b.Z)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_array_equal(a.propensity, b.propensity)
    np.testing.assert_array_equal(a.true_cate, b.true_cate)


@pytest.mark.parametrize(
    "fn,n",
    [
        (stochtree_canonical_continuous, 500),
        (stochtree_canonical_binary, 500),
        (pytyche_clustered_realistic, 200),
    ],
)
def test_fixture_shapes(fn, n: int) -> None:
    """X is (n,p) p>=1; Z, y, propensity, true_cate are (n,)."""
    data: FixtureData = fn(n, seed=2026)
    assert data.X.ndim == 2
    assert data.X.shape[0] == n
    assert data.X.shape[1] >= 1
    assert data.Z.shape == (n,)
    assert data.y.shape == (n,)
    assert data.propensity.shape == (n,)
    assert data.true_cate.shape == (n,)
    # Z is binary 0/1.
    assert set(np.unique(data.Z).tolist()) <= {0.0, 1.0}
    # propensity is in (0, 1) range.
    assert 0.0 <= float(data.propensity.min())
    assert float(data.propensity.max()) <= 1.0


def test_continuous_fixture_dgp_matches_stochtree_demo() -> None:
    """Continuous DGP matches stochtree-src/demo/debug/causal_inference.py.

    Verifies the cribbed formulas: ``mu_X = pi_X * 5``, ``tau_X = X[:,1] * 2``,
    Gaussian noise, p=5, propensity = 0.25 + 0.5*X[:,0].
    """
    data = stochtree_canonical_continuous(n=2000, seed=101)
    assert data.X.shape[1] == 5
    # Propensity recoverable from X[:,0].
    expected_pi = 0.25 + 0.5 * data.X[:, 0]
    np.testing.assert_allclose(data.propensity, expected_pi)
    # true_cate = X[:,1] * 2.
    expected_tau = data.X[:, 1] * 2.0
    np.testing.assert_allclose(data.true_cate, expected_tau)


def test_binary_fixture_cate_on_probability_scale() -> None:
    """Binary fixture's true_cate is bounded in [-1, 1] (probability scale)."""
    data = stochtree_canonical_binary(n=2000, seed=101)
    assert data.X.shape[1] == 5
    assert float(data.true_cate.min()) >= -1.0
    assert float(data.true_cate.max()) <= 1.0
    # y is 0/1.
    assert set(np.unique(data.y).tolist()) <= {0.0, 1.0}


def test_fixtures_dict_has_three_entries() -> None:
    """FIXTURES registry has exactly the 3 documented fixtures."""
    assert set(FIXTURES.keys()) == {
        "stochtree_canonical_continuous",
        "stochtree_canonical_binary",
        "pytyche_clustered_realistic",
    }


def test_different_seeds_give_different_data() -> None:
    """Two different seeds should produce visibly different X."""
    a = stochtree_canonical_continuous(n=500, seed=1)
    b = stochtree_canonical_continuous(n=500, seed=2)
    assert not np.allclose(a.X, b.X)
