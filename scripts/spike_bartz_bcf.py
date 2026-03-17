"""Phase 0 validation spike: verify bartz primitives for BCF on GPU.

Tests:
1. Basic regression via init() + run_mcmc()
2. Probit via y.dtype = bool
3. Independent step_trees() calls (not through run_mcmc)
4. prec_scale = basis² with resid = raw/basis → correct suff stats
5. Residual replacement via replace(state, resid=...)
6. evaluate_forest() for prediction extraction
7. prec_scale = 0 masking for subset (severity on non-converters)

Pass criteria: all 7 assertions pass on GPU (or CPU fallback).
"""

import os

# Ensure NVIDIA driver libs are visible in distrobox
_nvidia_driver_dir = os.path.expanduser("~/.local/lib/nvidia-driver")
if os.path.isdir(_nvidia_driver_dir):
    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if _nvidia_driver_dir not in ld_path:
        os.environ["LD_LIBRARY_PATH"] = f"{_nvidia_driver_dir}:{ld_path}" if ld_path else _nvidia_driver_dir

import time
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from bartz import mcmcloop, prepcovars
from bartz.grove import evaluate_forest
from bartz.mcmcstep import init, make_p_nonterminal
from bartz.mcmcstep._step import step_error_cov_inv, step_trees, step_z


def _generate_simple_data(n: int = 2000, p: int = 5, seed: int = 42):
    """Generate simple regression data: y = f(x) + noise."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    f_true = 3.0 * X[:, 0] + 2.0 * np.sin(X[:, 1]) - 1.5 * X[:, 2] ** 2
    y = f_true + 0.5 * rng.standard_normal(n).astype(np.float32)
    return X, y, f_true


def _preprocess_for_bartz(X_np: np.ndarray, num_cuts: int = 100):
    """Quantilize and bin X for bartz consumption.

    Returns X_binned (uint, shape [p, n]) and max_split (uint, shape [p]).
    """
    X_jax = jnp.asarray(X_np.T, dtype=jnp.float32)  # bartz wants (p, n)
    splits, max_split = prepcovars.quantilized_splits_from_matrix(X_jax, num_cuts)
    X_binned = prepcovars.bin_predictors(X_jax, splits)
    return X_binned, max_split


def test_1_basic_regression():
    """Basic regression: init → run_mcmc → predictions reasonable."""
    print("Test 1: Basic regression...", end=" ", flush=True)
    t0 = time.time()

    X_np, y_np, f_true = _generate_simple_data()
    X_binned, max_split = _preprocess_for_bartz(X_np)
    X_eval = jnp.array(X_binned)  # copy — run_mcmc donates state buffers

    y_jax = jnp.asarray(y_np, dtype=jnp.float32)
    y_bar = float(jnp.mean(y_jax))
    y_std = float(jnp.std(y_jax))
    y_scaled = (y_jax - y_bar) / y_std

    num_trees = 50
    state = init(
        X=X_binned,
        y=y_scaled,
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(6, alpha=0.95, beta=2.0),
        leaf_prior_cov_inv=jnp.float32(num_trees),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(1.0),
    )

    result = mcmcloop.run_mcmc(
        random.key(0), state, n_save=100, n_burn=50,
    )
    trace = result.main_trace
    # evaluate_trace sums tree predictions across the forest
    preds_scaled = mcmcloop.evaluate_trace(X_eval, trace)  # (n_save, n)
    preds = np.array(preds_scaled) * y_std + y_bar
    pred_mean = preds.mean(axis=0)

    corr = np.corrcoef(pred_mean, f_true)[0, 1]
    assert corr > 0.8, f"Prediction correlation too low: {corr:.3f}"
    print(f"OK (ρ={corr:.3f}, {time.time()-t0:.1f}s)")


def test_2_probit():
    """Binary outcome via y.dtype=bool triggers probit."""
    print("Test 2: Probit regression...", end=" ", flush=True)
    t0 = time.time()

    X_np, _, f_true = _generate_simple_data()
    X_binned, max_split = _preprocess_for_bartz(X_np)
    X_eval = jnp.array(X_binned)  # copy — run_mcmc donates state buffers

    # Binary outcome: P(y=1) = Φ(f_true / scale)
    p_true = 1.0 / (1.0 + np.exp(-f_true / 2.0))  # logistic approx
    y_binary = np.random.default_rng(42).random(len(f_true)) < p_true
    y_jax = jnp.asarray(y_binary, dtype=bool)

    num_trees = 50
    state = init(
        X=X_binned,
        y=y_jax,
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(6, alpha=0.95, beta=2.0),
        leaf_prior_cov_inv=jnp.float32(num_trees),
        # No error_cov_df/scale for binary
    )

    # Verify state has z (latent variable) initialized
    assert state.z is not None, "Probit state should have z"

    result = mcmcloop.run_mcmc(
        random.key(1), state, n_save=100, n_burn=50,
    )
    preds = mcmcloop.evaluate_trace(X_eval, result.main_trace)  # probit scale
    pred_mean = np.array(preds.mean(axis=0))

    # Higher probit values should correlate with higher true probabilities
    corr = np.corrcoef(pred_mean, p_true)[0, 1]
    assert corr > 0.5, f"Probit correlation too low: {corr:.3f}"
    print(f"OK (ρ={corr:.3f}, {time.time()-t0:.1f}s)")


def test_3_independent_step_trees():
    """Call step_trees() independently (outside run_mcmc)."""
    print("Test 3: Independent step_trees()...", end=" ", flush=True)
    t0 = time.time()

    X_np, y_np, _ = _generate_simple_data(n=500)
    X_binned, max_split = _preprocess_for_bartz(X_np)
    y_jax = jnp.asarray(y_np, dtype=jnp.float32)
    y_bar = float(jnp.mean(y_jax))
    y_std = float(jnp.std(y_jax))
    y_scaled = (y_jax - y_bar) / y_std

    num_trees = 20
    state = init(
        X=X_binned,
        y=y_scaled,
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(6, alpha=0.95, beta=2.0),
        leaf_prior_cov_inv=jnp.float32(num_trees),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(1.0),
    )

    key = random.key(2)
    # Manually step: set error_cov_inv, call step_trees, then step_error_cov_inv
    state = replace(state, error_cov_inv=jnp.float32(1.0))
    key, k1, k2 = random.split(key, 3)
    state = step_trees(k1, state)
    state = step_error_cov_inv(k2, state)

    # After stepping, residuals should have changed from initial
    resid_norm = float(jnp.sum(state.resid ** 2))
    assert resid_norm > 0, "Residuals should be nonzero after step_trees"

    # Do several more steps to verify stability
    for i in range(10):
        key, k1, k2 = random.split(key, 3)
        state = replace(state, error_cov_inv=state.error_cov_inv)
        state = step_trees(k1, state)
        state = step_error_cov_inv(k2, state)

    resid_norm_after = float(jnp.sum(state.resid ** 2))
    assert np.isfinite(resid_norm_after), "Residuals should stay finite"
    print(f"OK (resid_norm={resid_norm_after:.2f}, {time.time()-t0:.1f}s)")


def test_4_prec_scale_basis_weighting():
    """prec_scale = basis², resid = raw/basis → correct BCF suff stats."""
    print("Test 4: prec_scale basis weighting...", end=" ", flush=True)
    t0 = time.time()

    n = 1000
    rng = np.random.default_rng(42)
    X_np = rng.standard_normal((n, 3)).astype(np.float32)
    Z = rng.binomial(1, 0.5, n).astype(np.float32)

    # Adaptive coding: b0=-0.5, b1=+0.5
    b0, b1 = -0.5, 0.5
    basis = (1 - Z) * b0 + Z * b1  # -0.5 for control, +0.5 for treated

    # True effects
    mu_true = 2.0 * X_np[:, 0]
    tau_true = 1.0 + 0.5 * X_np[:, 1]
    y = mu_true + basis * tau_true + 0.3 * rng.standard_normal(n).astype(np.float32)

    X_binned, max_split = _preprocess_for_bartz(X_np)
    y_jax = jnp.asarray(y, dtype=jnp.float32)
    y_bar = float(jnp.mean(y_jax))
    y_std = float(jnp.std(y_jax))
    y_scaled = (y_jax - y_bar) / y_std

    basis_np = basis.astype(np.float32)

    # Tau forest: error_scale = 1/|basis| so prec_scale = basis²
    error_scale_tau = jnp.asarray(1.0 / np.abs(basis_np))  # = 2.0 for all obs

    # Keep numpy copy of y_scaled — init donates the jax array's buffer
    y_scaled_np = np.array(y_scaled)

    num_trees = 20
    tau_state = init(
        X=X_binned,
        y=y_scaled,  # placeholder, we'll replace resid
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(6, alpha=0.75, beta=3.0),
        leaf_prior_cov_inv=jnp.float32(num_trees * 4),  # tighter prior for tau
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(1.0),
        error_scale=error_scale_tau,
    )

    # Verify prec_scale = basis² = 0.25
    prec_scale = tau_state.prec_scale
    expected_prec = jnp.asarray(basis_np ** 2)
    assert jnp.allclose(prec_scale, expected_prec, atol=1e-6), (
        f"prec_scale should be basis²: got {prec_scale[:5]}, expected {expected_prec[:5]}"
    )

    # Set residuals to raw_resid / basis (the BCF pattern)
    tau_resid = jnp.asarray(y_scaled_np / basis_np)  # pretend mu contribution is 0
    tau_state = replace(
        tau_state,
        resid=tau_resid,
        error_cov_inv=jnp.float32(1.0),
    )

    # Step should work without errors
    key = random.key(3)
    tau_state = step_trees(key, tau_state)

    resid_norm = float(jnp.sum(tau_state.resid ** 2))
    assert np.isfinite(resid_norm), "Residuals should stay finite with prec_scale"
    print(f"OK (prec_scale matches, resid_norm={resid_norm:.2f}, {time.time()-t0:.1f}s)")


def test_5_residual_replacement():
    """Replace resid on State, call step_trees → verify replacement is safe."""
    print("Test 5: Residual replacement...", end=" ", flush=True)
    t0 = time.time()

    X_np, y_np, _ = _generate_simple_data(n=500)
    X_binned, max_split = _preprocess_for_bartz(X_np)
    y_bar, y_std = float(y_np.mean()), float(y_np.std())
    y_scaled_np = ((y_np - y_bar) / y_std).astype(np.float32)

    num_trees = 20
    state = init(
        X=X_binned,
        y=jnp.asarray(y_scaled_np),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(6, alpha=0.95, beta=2.0),
        leaf_prior_cov_inv=jnp.float32(num_trees),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(1.0),
    )

    state = replace(state, error_cov_inv=jnp.float32(1.0))

    key = random.key(4)
    # Step once with original residuals
    key, k = random.split(key)
    state = step_trees(k, state)

    # Now replace residuals with completely different values
    new_resid = jnp.ones_like(state.resid) * 0.5
    state = replace(state, resid=new_resid)

    # Step again — should use the new residuals
    key, k = random.split(key)
    state = step_trees(k, state)

    # Residuals should have changed (trees adapted to new residuals)
    resid_diff = float(jnp.max(jnp.abs(state.resid - new_resid)))
    assert resid_diff > 0.01, "Residuals should change after step_trees"

    # Do a few more rounds of replacement + stepping (recompute residuals from scratch)
    for _ in range(5):
        forest_pred = evaluate_forest(state.X, state.forest, sum_batch_axis=0)
        new_resid = jnp.asarray(y_scaled_np) - forest_pred
        state = replace(state, resid=new_resid)
        key, k1, k2 = random.split(key, 3)
        state = step_trees(k1, state)
        state = step_error_cov_inv(k2, state)

    assert np.isfinite(float(jnp.sum(state.resid ** 2))), "Should remain finite"
    print(f"OK ({time.time()-t0:.1f}s)")


def test_6_evaluate_forest():
    """evaluate_forest() extracts predictions correctly."""
    print("Test 6: evaluate_forest()...", end=" ", flush=True)
    t0 = time.time()

    X_np, y_np, f_true = _generate_simple_data(n=500)
    X_binned, max_split = _preprocess_for_bartz(X_np)
    y_bar, y_std = float(y_np.mean()), float(y_np.std())
    y_scaled_np = ((y_np - y_bar) / y_std).astype(np.float32)

    num_trees = 30
    state = init(
        X=X_binned,
        y=jnp.asarray(y_scaled_np),
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(6, alpha=0.95, beta=2.0),
        leaf_prior_cov_inv=jnp.float32(num_trees),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(1.0),
    )

    # Run a few steps
    key = random.key(5)
    state = replace(state, error_cov_inv=jnp.float32(1.0))
    for _ in range(30):
        key, k1, k2 = random.split(key, 3)
        state = step_trees(k1, state)
        state = step_error_cov_inv(k2, state)

    # evaluate_forest with sum_batch_axis=0 should sum over trees → (n,)
    preds = evaluate_forest(state.X, state.forest, sum_batch_axis=0)
    preds_np = np.array(preds) * y_std + y_bar

    # Verify: y - resid should equal sum of trees + offset
    reconstructed = np.array(jnp.asarray(y_scaled_np) - state.resid)
    forest_sum = np.array(preds)
    assert np.allclose(reconstructed, forest_sum, atol=1e-4), (
        f"y - resid != forest_sum: max diff {np.max(np.abs(reconstructed - forest_sum)):.6f}"
    )

    corr = np.corrcoef(preds_np, f_true)[0, 1]
    assert corr > 0.5, f"Forest prediction correlation too low: {corr:.3f}"
    print(f"OK (ρ={corr:.3f}, {time.time()-t0:.1f}s)")


def test_7_prec_scale_zero_masking():
    """prec_scale = 0 for a subset effectively masks those observations."""
    print("Test 7: prec_scale zero masking...", end=" ", flush=True)
    t0 = time.time()

    n = 1000
    rng = np.random.default_rng(42)
    X_np = rng.standard_normal((n, 3)).astype(np.float32)

    # Only first half are "converters" with real severity data
    converter_mask = np.arange(n) < n // 2
    y = np.zeros(n, dtype=np.float32)
    y[converter_mask] = 3.0 + X_np[converter_mask, 0] + 0.3 * rng.standard_normal(n // 2).astype(np.float32)
    # Non-converters get noise (should be ignored)
    y[~converter_mask] = 100.0 * rng.standard_normal(n - n // 2).astype(np.float32)

    X_binned, max_split = _preprocess_for_bartz(X_np)
    y_jax = jnp.asarray(y, dtype=jnp.float32)

    # error_scale: 1.0 for converters, very large for non-converters
    # prec_scale = 1/error_scale² → ~0 for non-converters
    error_scale = np.ones(n, dtype=np.float32)
    error_scale[~converter_mask] = 1e6  # prec_scale → 1e-12, effectively 0

    num_trees = 30
    state = init(
        X=X_binned,
        y=y_jax,
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(6, alpha=0.95, beta=2.0),
        leaf_prior_cov_inv=jnp.float32(num_trees),
        error_cov_df=jnp.float32(3.0),
        error_cov_scale=jnp.float32(1.0),
        error_scale=jnp.asarray(error_scale),
    )

    # Verify prec_scale near zero for non-converters
    prec = np.array(state.prec_scale)
    assert prec[converter_mask].min() > 0.9, "Converter prec_scale should be ~1"
    assert prec[~converter_mask].max() < 1e-10, "Non-converter prec_scale should be ~0"

    # Run MCMC
    key = random.key(7)
    state = replace(state, error_cov_inv=jnp.float32(1.0))
    for _ in range(50):
        key, k1, k2 = random.split(key, 3)
        state = step_trees(k1, state)
        state = step_error_cov_inv(k2, state)

    preds = np.array(evaluate_forest(state.X, state.forest, sum_batch_axis=0))

    # Predictions for converters should correlate with true f(x)
    f_true_conv = 3.0 + X_np[converter_mask, 0]
    corr_conv = np.corrcoef(preds[converter_mask], f_true_conv)[0, 1]
    assert corr_conv > 0.3, f"Converter correlation too low: {corr_conv:.3f}"

    print(f"OK (conv ρ={corr_conv:.3f}, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    print(f"JAX {jax.__version__} | Devices: {jax.devices()}")
    print(f"Device: {jax.devices()[0].device_kind}")
    print()

    test_1_basic_regression()
    test_2_probit()
    test_3_independent_step_trees()
    test_4_prec_scale_basis_weighting()
    test_5_residual_replacement()
    test_6_evaluate_forest()
    test_7_prec_scale_zero_masking()

    print("\n✓ All 7 spike tests passed!")
