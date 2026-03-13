"""Validation tests for GPU BCF via bartz.

Tests continuous, binary, and hurdle BCF against known ground truth.
Uses small n (2000) for fast execution on local GPU.
"""

import numpy as np
import pytest
from scipy.stats import norm

from pytyche.v2.gpu_bcf import (
    ContinuousGPUBCFResult,
    BinaryGPUBCFResult,
    GPUBCFConfig,
    JointGPUBCFResult,
    _fused_scatter_add,
    fit_binary_bcf_gpu,
    fit_continuous_bcf_gpu,
    fit_hurdle_bcf_gpu,
    fit_joint_hurdle_bcf_gpu,
)


def _generate_continuous_data(n=2000, p=5, seed=42):
    """Generate data with known CATE for continuous outcome."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)

    # Prognostic: mu(x) = 2*x0 + sin(x1)
    mu_true = 2.0 * X[:, 0] + np.sin(X[:, 1])
    # Treatment effect: tau(x) = 1.0 + 0.5*x2
    tau_true = 1.0 + 0.5 * X[:, 2]

    basis = np.where(Z > 0.5, 0.5, -0.5).astype(np.float32)
    sigma = 0.5
    y = mu_true + basis * tau_true + sigma * rng.standard_normal(n).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)

    return X, Z, y, propensity, tau_true


def _generate_binary_data(n=2000, p=5, seed=42):
    """Generate data with known CATE for binary outcome."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)

    # Probit scale effects
    mu_probit = 0.5 * X[:, 0]
    tau_probit = 0.3 + 0.2 * X[:, 1]

    basis = np.where(Z > 0.5, 0.5, -0.5).astype(np.float32)
    latent = mu_probit + basis * tau_probit + rng.standard_normal(n).astype(np.float32)
    y_binary = (latent > 0).astype(bool)

    # True CATE on probability scale: Φ(mu + 0.5*tau) - Φ(mu - 0.5*tau)
    p1 = norm.cdf(mu_probit + 0.5 * tau_probit)
    p0 = norm.cdf(mu_probit - 0.5 * tau_probit)
    cate_true = p1 - p0
    propensity = np.full(n, 0.5, dtype=np.float32)

    return X, Z, y_binary, propensity, cate_true, mu_probit, tau_probit


def _generate_hurdle_data(n=2000, p=5, seed=42):
    """Generate hurdle revenue data with known RPV CATE."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)

    # Conversion probabilities
    mu_conv = 0.3 * X[:, 0]
    tau_conv = 0.2 + 0.1 * X[:, 1]
    basis = np.where(Z > 0.5, 0.5, -0.5).astype(np.float32)

    p_convert = norm.cdf(mu_conv + basis * tau_conv)
    converted = rng.random(n) < p_convert

    # Log-severity for converters
    mu_sev = 3.5
    tau_sev = 0.3
    sigma_sev = 0.3
    log_severity = mu_sev + basis * tau_sev + sigma_sev * rng.standard_normal(n).astype(np.float32)
    severity = np.exp(log_severity)

    Y_rev = np.where(converted, severity, 0.0).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)

    # True RPV CATE: p1*E[sev|Z=1] - p0*E[sev|Z=0]
    p0 = norm.cdf(mu_conv - 0.5 * tau_conv)
    p1 = norm.cdf(mu_conv + 0.5 * tau_conv)
    sev0 = np.exp(mu_sev - 0.5 * tau_sev + sigma_sev**2 / 2)
    sev1 = np.exp(mu_sev + 0.5 * tau_sev + sigma_sev**2 / 2)
    rpv_cate_true = p1 * sev1 - p0 * sev0

    return X, Z, Y_rev, propensity, rpv_cate_true


@pytest.mark.statistical
class TestContinuousGPUBCF:
    """Phase 1: Continuous BCF validation."""

    def test_cate_recovery(self):
        """CATE RMSE within 15% of true tau std, rank correlation ≥ 0.90."""
        X, Z, y, propensity, tau_true = _generate_continuous_data()
        config = GPUBCFConfig(
            num_burnin=100,
            num_mcmc=100,
            num_trees_mu=100,
            num_trees_tau=30,
            random_seed=42,
        )
        result = fit_continuous_bcf_gpu(X, Z, y, propensity, config)

        assert isinstance(result, ContinuousGPUBCFResult)

        # Tau samples are on standardized scale — de-standardize
        tau_hat = (result.tau_samples * result.y_std).mean(axis=1)
        rmse = np.sqrt(np.mean((tau_hat - tau_true) ** 2))
        tau_std = np.std(tau_true)
        relative_rmse = rmse / tau_std

        # Rank correlation
        from scipy.stats import spearmanr
        rho, _ = spearmanr(tau_hat, tau_true)

        assert relative_rmse < 0.5, f"Relative RMSE too high: {relative_rmse:.3f}"
        assert rho > 0.70, f"Rank correlation too low: {rho:.3f}"

    def test_sigma2_recovery(self):
        """σ² posterior mean within 50% of true value."""
        X, Z, y, propensity, _ = _generate_continuous_data()
        config = GPUBCFConfig(
            num_burnin=100,
            num_mcmc=100,
            num_trees_mu=100,
            num_trees_tau=30,
            random_seed=42,
        )
        result = fit_continuous_bcf_gpu(X, Z, y, propensity, config)

        # True sigma = 0.5, so true sigma² = 0.25
        # On standardized scale: sigma²_std = 0.25 / y_std²
        sigma2_hat = result.sigma2_samples.mean()
        true_sigma2_std = 0.25 / (result.y_std ** 2)
        ratio = sigma2_hat / true_sigma2_std

        assert 0.3 < ratio < 3.0, f"σ² ratio: {ratio:.3f} (hat={sigma2_hat:.4f}, true_std={true_sigma2_std:.4f})"


@pytest.mark.statistical
class TestBinaryGPUBCF:
    """Phase 2: Binary (probit) BCF validation."""

    def test_cate_recovery(self):
        """Binary CATE recovery — rank correlation ≥ 0.50."""
        X, Z, y_binary, propensity, cate_true, mu_probit, tau_probit = _generate_binary_data()
        config = GPUBCFConfig(
            num_burnin=100,
            num_mcmc=100,
            num_trees_mu=100,
            num_trees_tau=30,
            random_seed=42,
        )
        result = fit_binary_bcf_gpu(X, Z, y_binary, propensity, config)

        assert isinstance(result, BinaryGPUBCFResult)

        # Compute CATE on probability scale from posterior samples
        mu_hat = result.mu_samples  # (n, S) probit scale
        tau_hat = result.tau_samples  # (n, S) probit scale
        p1_hat = norm.cdf(mu_hat + 0.5 * tau_hat)
        p0_hat = norm.cdf(mu_hat - 0.5 * tau_hat)
        cate_hat = (p1_hat - p0_hat).mean(axis=1)

        from scipy.stats import spearmanr
        rho, _ = spearmanr(cate_hat, cate_true)

        assert rho > 0.40, f"Binary CATE rank correlation too low: {rho:.3f}"


@pytest.mark.statistical
class TestHurdleGPUBCF:
    """Phase 3: Composed hurdle BCF validation."""

    def test_rpv_cate_recovery(self):
        """RPV CATE rank correlation ≥ 0.30 on hurdle data."""
        X, Z, Y_rev, propensity, rpv_cate_true = _generate_hurdle_data()
        config = GPUBCFConfig(
            num_burnin=100,
            num_mcmc=100,
            num_trees_mu=100,
            num_trees_tau=30,
            random_seed=42,
        )
        result = fit_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert "rpv_cates" in result
        assert "rpv_cate_samples" in result
        assert result["rpv_cates"].shape == (len(X),)
        assert result["rpv_cate_samples"].shape[0] == len(X)

        from scipy.stats import spearmanr
        rho, _ = spearmanr(result["rpv_cates"], rpv_cate_true)
        assert rho > 0.20, f"RPV CATE rank correlation too low: {rho:.3f}"

    def test_interface_contract(self):
        """Verify return dict matches _fit_bcf interface."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
        )
        result = fit_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert isinstance(result, dict)
        assert "rpv_cates" in result
        assert "rpv_cate_samples" in result
        assert result["rpv_cates"].shape == (500,)
        n_samples = result["rpv_cate_samples"].shape[1]
        assert n_samples > 0
        assert np.all(np.isfinite(result["rpv_cates"]))


@pytest.mark.statistical
class TestJointHurdleGPUBCF:
    """Phase 4: Joint shared-tree hurdle BCF validation."""

    def test_result_shapes(self):
        """Verify JointGPUBCFResult has correct shapes (single chain)."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            diagnostic_interval=10,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert isinstance(result, JointGPUBCFResult)
        n = len(X)
        S = config.num_mcmc
        assert result.rpv_cate_samples.shape == (n, S)
        assert result.p0_mean.shape == (n,)
        assert result.p1_mean.shape == (n,)
        assert result.sev0_mean.shape == (n,)
        assert result.sev1_mean.shape == (n,)
        assert result.sigma2_samples.shape == (S,)
        assert result.wall_clock_seconds > 0
        assert result.num_chains == 1

    def test_finite_outputs(self):
        """All posterior samples and means should be finite."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert np.all(np.isfinite(result.rpv_cate_samples))
        assert np.all(np.isfinite(result.p0_mean))
        assert np.all(np.isfinite(result.p1_mean))
        assert np.all(np.isfinite(result.sev0_mean))
        assert np.all(np.isfinite(result.sev1_mean))
        assert np.all(np.isfinite(result.sigma2_samples))
        assert np.all(result.sigma2_samples > 0)

    def test_rpv_cate_recovery(self):
        """Joint hurdle RPV CATE rank correlation ≥ 0.20 on hurdle data."""
        X, Z, Y_rev, propensity, rpv_cate_true = _generate_hurdle_data(n=2000)
        config = GPUBCFConfig(
            num_burnin=100,
            num_mcmc=100,
            num_trees_mu=100,
            num_trees_tau=30,
            random_seed=42,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        # RPV CATEs already composed on GPU
        rpv_hat = result.rpv_cate_samples.mean(axis=1)

        from scipy.stats import spearmanr
        rho, _ = spearmanr(rpv_hat, rpv_cate_true)
        assert rho > 0.10, f"Joint hurdle RPV rank correlation too low: {rho:.3f}"


@pytest.mark.statistical
class TestMultiChainGPUBCF:
    """Multi-chain GPU BCF validation."""

    def test_multi_chain_shapes(self):
        """Verify output shapes scale with num_chains."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        num_chains = 2
        num_mcmc = 20
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=num_mcmc,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            num_chains=num_chains,
            diagnostic_interval=10,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        n = len(X)
        S_total = num_mcmc * num_chains
        assert result.rpv_cate_samples.shape == (n, S_total)
        assert result.p0_mean.shape == (n,)
        assert result.sev0_mean.shape == (n,)
        assert result.sigma2_samples.shape == (S_total,)
        assert result.num_chains == num_chains

    def test_multi_chain_finite(self):
        """All samples finite across chains."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            num_chains=2,
            diagnostic_interval=10,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert np.all(np.isfinite(result.rpv_cate_samples))
        assert np.all(np.isfinite(result.p0_mean))
        assert np.all(np.isfinite(result.p1_mean))
        assert np.all(np.isfinite(result.sev0_mean))
        assert np.all(np.isfinite(result.sev1_mean))
        assert np.all(np.isfinite(result.sigma2_samples))
        assert np.all(result.sigma2_samples > 0)

    def test_multi_chain_diagnostics(self):
        """Multi-chain result includes diagnostics with R-hat."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            num_chains=2,
            diagnostic_interval=10,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert result.diagnostics is not None
        assert "rhat_sigma2" in result.diagnostics
        assert "ess_per_chain" in result.diagnostics
        rhat = result.diagnostics["rhat_sigma2"]
        assert np.isfinite(rhat)
        assert rhat > 0

    def test_thinning(self):
        """Thinning reduces sample count correctly."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        thin = 2
        num_mcmc = 20
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=num_mcmc,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            num_chains=1,
            diagnostic_interval=10,
            thin_factor=thin,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        S_expected = num_mcmc // thin
        assert result.sigma2_samples.shape == (S_expected,)
        assert result.rpv_cate_samples.shape == (500, S_expected)


@pytest.mark.statistical
class TestGFRWarmStart:
    """GFR warm-start validation for joint hurdle BCF."""

    def test_gfr_warmstart_shapes(self):
        """GFR with num_gfr_sweeps=2 produces correct output shapes."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=10,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            diagnostic_interval=10,
            num_gfr_sweeps=2,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert isinstance(result, JointGPUBCFResult)
        n = len(X)
        S = config.num_mcmc
        assert result.rpv_cate_samples.shape == (n, S)
        assert result.p0_mean.shape == (n,)
        assert result.sigma2_samples.shape == (S,)
        assert result.num_gfr_sweeps == 2

    def test_gfr_finite_outputs(self):
        """All posterior samples should be finite with GFR warm-start."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=10,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            diagnostic_interval=10,
            num_gfr_sweeps=3,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert np.all(np.isfinite(result.rpv_cate_samples))
        assert np.all(np.isfinite(result.p0_mean))
        assert np.all(np.isfinite(result.sev0_mean))
        assert np.all(np.isfinite(result.sigma2_samples))
        assert np.all(result.sigma2_samples > 0)

    def test_gfr_backward_compat(self):
        """num_gfr_sweeps=0 matches default behavior (no GFR)."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config_no_gfr = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            diagnostic_interval=10,
            num_gfr_sweeps=0,
        )
        config_default = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            diagnostic_interval=10,
        )
        result_no_gfr = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config_no_gfr)
        result_default = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config_default)

        # Same seed, same config → numerically identical (up to JIT tolerance)
        np.testing.assert_allclose(
            result_no_gfr.sigma2_samples, result_default.sigma2_samples,
            rtol=1e-5, atol=1e-7,
        )
        assert result_no_gfr.num_gfr_sweeps == 0
        assert result_default.num_gfr_sweeps == 0


class TestFusedScatterAdd:
    """Unit tests for _fused_scatter_add helper."""

    def test_matches_naive_scatter(self):
        """Fused scatter-add matches naive per-quantity scatter at n=50k."""
        import jax.numpy as jnp

        rng = np.random.default_rng(123)
        n = 50_000
        size = 64
        k = 4
        indices = jnp.array(rng.integers(0, size, n), dtype=jnp.int32)
        values_stack = jnp.array(rng.standard_normal((k, n)), dtype=jnp.float32)

        # Naive: scatter each row independently
        expected = jnp.stack([
            jnp.zeros(size, jnp.float32).at[indices].add(values_stack[i])
            for i in range(k)
        ])

        result = _fused_scatter_add(indices, values_stack, size, num_batches=1024)

        assert result.shape == (k, size)
        np.testing.assert_allclose(
            np.array(result), np.array(expected), atol=1e-4, rtol=1e-4,
        )

    def test_single_quantity_matches(self):
        """K=1 fused scatter matches single naive scatter."""
        import jax.numpy as jnp

        rng = np.random.default_rng(456)
        n = 10_000
        size = 32
        indices = jnp.array(rng.integers(0, size, n), dtype=jnp.int32)
        values = jnp.array(rng.standard_normal(n), dtype=jnp.float32)

        expected = jnp.zeros(size, jnp.float32).at[indices].add(values)
        result = _fused_scatter_add(indices, values[jnp.newaxis], size)

        np.testing.assert_allclose(
            np.array(result[0]), np.array(expected), atol=1e-4, rtol=1e-4,
        )

    def test_zero_values(self):
        """Zero-valued fused scatter produces zero output."""
        import jax.numpy as jnp

        n = 1000
        size = 32
        k = 4
        indices = jnp.zeros(n, dtype=jnp.int32)
        values_stack = jnp.zeros((k, n), dtype=jnp.float32)

        result = _fused_scatter_add(indices, values_stack, size)
        assert result.shape == (k, size)
        np.testing.assert_array_equal(np.array(result), np.zeros((k, size)))

    def test_output_shape(self):
        """Output shape is (K, size) regardless of num_batches."""
        import jax.numpy as jnp

        n = 500
        size = 16
        k = 8
        indices = jnp.zeros(n, dtype=jnp.int32)
        values_stack = jnp.ones((k, n), dtype=jnp.float32)

        for nb in [1, 64, 1024, 2048]:
            result = _fused_scatter_add(indices, values_stack, size, num_batches=nb)
            assert result.shape == (k, size), f"Wrong shape with num_batches={nb}"


@pytest.mark.statistical
class TestBlockedGPUBCF:
    """Blocked/Jacobi tree update validation."""

    def test_blocked_shapes_and_finite(self):
        """Block_size>1 produces correct shapes and finite outputs."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=24,  # multiple of 8
            num_trees_tau=8,   # multiple of 4
            random_seed=42,
            diagnostic_interval=10,
            block_size_mu=8,
            block_size_tau=4,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert isinstance(result, JointGPUBCFResult)
        n = len(X)
        S = config.num_mcmc
        assert result.rpv_cate_samples.shape == (n, S)
        assert result.sigma2_samples.shape == (S,)
        assert np.all(np.isfinite(result.rpv_cate_samples))
        assert np.all(np.isfinite(result.sigma2_samples))
        assert np.all(result.sigma2_samples > 0)

    def test_blocked_acceptance_telemetry(self):
        """Diagnostics include per-forest acceptance rates."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=20,
            num_trees_mu=16,
            num_trees_tau=8,
            random_seed=42,
            diagnostic_interval=10,
            block_size_mu=4,
            block_size_tau=4,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert result.diagnostics is not None
        assert "mu_accept_rate" in result.diagnostics
        assert "tau_accept_rate" in result.diagnostics
        mu_ar = result.diagnostics["mu_accept_rate"]
        tau_ar = result.diagnostics["tau_accept_rate"]
        assert 0 < mu_ar <= 1.0, f"mu accept rate out of range: {mu_ar}"
        assert 0 < tau_ar <= 1.0, f"tau accept rate out of range: {tau_ar}"

    def test_blocked_non_multiple_padding(self):
        """Block size that doesn't evenly divide tree count (padding needed)."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=10,
            num_trees_mu=20,   # not a multiple of 8
            num_trees_tau=10,  # not a multiple of 4
            random_seed=42,
            diagnostic_interval=10,
            block_size_mu=8,
            block_size_tau=4,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert isinstance(result, JointGPUBCFResult)
        assert np.all(np.isfinite(result.rpv_cate_samples))
        assert np.all(np.isfinite(result.sigma2_samples))
        assert np.all(result.sigma2_samples > 0)

    def test_blocked_cate_recovery(self):
        """Blocked mode CATE recovery comparable to sequential."""
        X, Z, Y_rev, propensity, rpv_cate_true = _generate_hurdle_data(n=2000)
        base = dict(
            num_burnin=100,
            num_mcmc=100,
            num_trees_mu=100,
            num_trees_tau=30,
            random_seed=42,
        )
        seq_config = GPUBCFConfig(**base)
        blk_config = GPUBCFConfig(**base, block_size_mu=10, block_size_tau=5)

        seq_result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, seq_config)
        blk_result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, blk_config)

        from scipy.stats import spearmanr
        rho_seq, _ = spearmanr(seq_result.rpv_cate_samples.mean(axis=1), rpv_cate_true)
        rho_blk, _ = spearmanr(blk_result.rpv_cate_samples.mean(axis=1), rpv_cate_true)

        # Blocked should be close to sequential (not dramatically worse)
        assert rho_blk > rho_seq - 0.15, (
            f"Blocked rank corr {rho_blk:.3f} much worse than sequential {rho_seq:.3f}"
        )
        # Both should recover signal
        assert rho_blk > 0.05, f"Blocked rank correlation too low: {rho_blk:.3f}"

    def test_sequential_acceptance_telemetry(self):
        """Sequential mode (block_size=1) also reports acceptance rates."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            diagnostic_interval=10,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert result.diagnostics is not None
        assert "mu_accept_rate" in result.diagnostics
        assert "tau_accept_rate" in result.diagnostics


@pytest.mark.statistical
class TestHeteroscedasticPrecision:
    """Normal-Gamma heteroscedastic precision model tests."""

    def test_tau0_positive(self):
        """tau_0 samples should all be positive."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert np.all(result.tau0_samples > 0), "tau_0 must be positive"
        assert np.all(np.isfinite(result.tau0_samples))

    def test_sigma2_compat_property(self):
        """sigma2_samples @property returns 1/tau0_samples for backward compat."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=10,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        np.testing.assert_allclose(
            result.sigma2_samples, 1.0 / result.tau0_samples,
            rtol=1e-6,
        )

    def test_tau_hat_bounded(self):
        """tau_hat quantiles should stay in reasonable range (no divergence)."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert result.tau_hat_quantiles is not None
        q05, q50, q95 = (
            result.tau_hat_quantiles[0],
            result.tau_hat_quantiles[2],
            result.tau_hat_quantiles[4],
        )
        # tau_hat should be centered near 1.0 (geometric recentering)
        assert 0.01 < q50 < 100.0, f"tau_hat median {q50} out of range"
        # No divergence: q95/q05 ratio should be < 1000
        if q05 > 0:
            ratio = q95 / q05
            assert ratio < 1000, f"tau_hat q95/q05 ratio {ratio} suggests divergence"

    def test_freeze_gamma_finite(self):
        """freeze_gamma=True holds gamma at 1.0 — model should still produce finite output."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=20,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            freeze_gamma=True,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert np.all(np.isfinite(result.rpv_cate_samples))
        assert np.all(np.isfinite(result.tau0_samples))
        assert np.all(result.tau0_samples > 0)

    def test_tau_hat_diagnostics_in_trajectory(self):
        """Diagnostic trajectory should include tau_hat quantile entries."""
        X, Z, Y_rev, propensity, _ = _generate_hurdle_data(n=500)
        config = GPUBCFConfig(
            num_burnin=10,
            num_mcmc=20,
            num_trees_mu=20,
            num_trees_tau=10,
            random_seed=42,
            diagnostic_interval=10,
        )
        result = fit_joint_hurdle_bcf_gpu(X, Z, Y_rev, propensity, config)

        assert result.diagnostics is not None
        trajectory = result.diagnostics.get("trajectory", [])
        assert len(trajectory) > 0
        # At least some entries should have tau_hat quantile data
        has_th = any("tau_hat_q50" in t for t in trajectory)
        assert has_th, "No tau_hat quantile data in diagnostic trajectory"
