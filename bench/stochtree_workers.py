"""Self-contained stochtree-only Pool workers.

These functions are invoked via ``multiprocessing.Pool(processes=n_chains)``
in ``bench.runners`` for the CPU-side rows. Importing this module must NOT
trigger any JAX initialization — spawn workers re-import the worker module,
and pulling in ``pytyche.research.stochtree_bcf`` would transitively load
``pytyche/__init__.py`` (which imports ``fit_continuous_bcf`` and thus
``jax``). JAX init in a CPU-only worker observably caused 25× slowdown
(50k × 1ch took ~95 min vs ~4 min baseline).

So: this module imports only ``numpy``, ``scipy.stats``, ``stochtree``.
No ``pytyche`` imports. The fit logic is duplicated from
``pytyche.research.stochtree_bcf`` (~30 LOC each) — small enough that
duplication is cheaper than restructuring the import graph.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import norm

from stochtree import BCFModel  # type: ignore[import-not-found]


# Default forest + tree-shape config matching GPU's GPUBCFConfig defaults
# AND scripts/compare_cpu_gpu.py (which produced the ROADMAP numbers).
# Not setting max_depth explicitly defaults to stochtree's 10 vs GPU's 6 —
# 16× more max leaves per tree, ~2× more CPU work per iteration. Setting
# this explicitly is necessary for fair speedup comparisons.
NUM_TREES_MU = 200
NUM_TREES_TAU = 50
MAX_DEPTH = 6
ALPHA_MU = 0.95
BETA_MU = 2.0
ALPHA_TAU = 0.75
BETA_TAU = 3.0


def _pool_fit_continuous_st(
    X: np.ndarray, Z: np.ndarray, y: np.ndarray, propensity: np.ndarray,
    budget: dict, seed: int,
) -> tuple[float, np.ndarray]:
    """One continuous BCF chain on CPU. Returns ``(elapsed_s, tau_samples)``.

    Mirrors ``pytyche.research.stochtree_bcf.fit_continuous_bcf_st`` but
    without the pytyche import chain. ``tau_hat`` from stochtree is already
    de-standardized, so it's the original-scale CATE.
    """
    t0 = time.perf_counter()
    bcf = BCFModel()
    bcf.sample(
        X_train=X, Z_train=Z, y_train=y, propensity_train=propensity,
        num_gfr=budget["num_gfr"],
        num_burnin=budget["num_burnin"],
        num_mcmc=budget["num_mcmc"],
        general_params={
            "sample_sigma2_global": True,
            "adaptive_coding": True,
            "random_seed": seed,
        },
        prognostic_forest_params={
            "num_trees": NUM_TREES_MU,
            "alpha": ALPHA_MU, "beta": BETA_MU,
            "max_depth": MAX_DEPTH,
        },
        treatment_effect_forest_params={
            "num_trees": NUM_TREES_TAU,
            "alpha": ALPHA_TAU, "beta": BETA_TAU,
            "max_depth": MAX_DEPTH,
        },
    )
    elapsed = time.perf_counter() - t0
    tau_hat = np.squeeze(bcf.tau_hat_train)
    if tau_hat.ndim == 1:
        tau_hat = tau_hat[:, np.newaxis]
    return elapsed, np.asarray(tau_hat)


def _pool_fit_binary_st(
    X: np.ndarray, Z: np.ndarray, y_binary: np.ndarray, propensity: np.ndarray,
    budget: dict, seed: int,
) -> tuple[float, np.ndarray]:
    """One binary (probit) BCF chain on CPU. Returns ``(elapsed_s, cate_samples)``.

    CATE is on the probability scale — composed from the model's standardized
    probit-scale ``mu_hat`` / ``tau_hat`` via the
    ``Phi(mu+tau) - Phi(mu)`` identity, matching
    ``pytyche.research.stochtree_bcf.extract_binary_cates_st``.
    """
    t0 = time.perf_counter()
    bcf = BCFModel()
    bcf.sample(
        X_train=X, Z_train=Z, y_train=y_binary, propensity_train=propensity,
        num_gfr=budget["num_gfr"],
        num_burnin=budget["num_burnin"],
        num_mcmc=budget["num_mcmc"],
        general_params={
            "probit_outcome_model": True,
            "sample_sigma2_global": False,
            "adaptive_coding": True,
            "random_seed": seed,
        },
        prognostic_forest_params={
            "num_trees": NUM_TREES_MU,
            "alpha": ALPHA_MU, "beta": BETA_MU,
            "max_depth": MAX_DEPTH,
        },
        treatment_effect_forest_params={
            "num_trees": NUM_TREES_TAU,
            "alpha": ALPHA_TAU, "beta": BETA_TAU,
            "max_depth": MAX_DEPTH,
        },
    )
    elapsed = time.perf_counter() - t0

    mu_hat = np.squeeze(bcf.mu_hat_train)
    tau_hat = np.squeeze(bcf.tau_hat_train)
    if mu_hat.ndim == 1:
        mu_hat = mu_hat[:, np.newaxis]
        tau_hat = tau_hat[:, np.newaxis]

    y_bar = bcf.y_bar
    y_std = bcf.y_std
    mu_p = (np.asarray(mu_hat) - y_bar) / y_std
    tau_p = np.asarray(tau_hat) / y_std
    cate_samples = norm.cdf(mu_p + tau_p) - norm.cdf(mu_p)
    return elapsed, cate_samples.astype(np.float64)


def _pool_fit_joint_hurdle_custom(
    X: np.ndarray, Z: np.ndarray, Y_rev: np.ndarray, propensity: np.ndarray,
    budget: dict, seed: int,
) -> tuple[float, np.ndarray]:
    """One joint-hurdle BCF chain on CPU via local-fork ``HurdleBCFModel``.

    Returns ``(elapsed_s, rpv_samples)`` — rpv_samples is ``(n, num_mcmc)``
    on the revenue scale. Logic mirrors
    ``pytyche.research.stochtree_bcf.fit_hurdle_bcf_joint_st``.

    Uses the two-phase API (``sample_gfr`` + ``run_mcmc``) instead of
    ``sample()`` so per-phase wallclock can be captured. Times are recorded
    on ``os.environ["BENCH_PHASE_TIMINGS"]`` (a JSON-encoded list path) when
    set — see ``bench.runs.run_phase_profile``.
    """
    import json
    import os
    from stochtree.hurdle_bcf import HurdleBCFModel  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    model = HurdleBCFModel()
    t_gfr_start = time.perf_counter()
    model.sample_gfr(
        X_train=X,
        Z_train=Z,
        y_train=Y_rev,
        pi_train=propensity,
        num_trees_mu=NUM_TREES_MU,
        num_trees_tau=NUM_TREES_TAU,
        alpha_mu=ALPHA_MU, beta_mu=BETA_MU,
        alpha_tau=ALPHA_TAU, beta_tau=BETA_TAU,
        max_depth=MAX_DEPTH,
        num_gfr=budget["num_gfr"],
        expected_mcmc=budget["num_burnin"] + budget["num_mcmc"],
        random_seed=seed,
    )
    t_gfr_end = time.perf_counter()
    model.run_mcmc(
        num_mcmc=budget["num_mcmc"],
        num_burnin=budget["num_burnin"],
    )
    t_mcmc_end = time.perf_counter()
    elapsed = t_mcmc_end - t0

    # Optional: write per-phase timings to a path provided via env var.
    timings_path = os.environ.get("BENCH_PHASE_TIMINGS")
    exp_id = os.environ.get("BENCH_EXP_ID", "unknown")
    print(
        f"[worker pid={os.getpid()} seed={seed} n={X.shape[0]} exp={exp_id}] "
        f"timings_path={timings_path}",
        flush=True,
    )
    if timings_path:
        record = {
            "experiment_id": exp_id,
            "pid": os.getpid(),
            "seed": seed,
            "n": int(X.shape[0]),
            "gfr_seconds": t_gfr_end - t_gfr_start,
            "mcmc_seconds": t_mcmc_end - t_gfr_end,
            "total_seconds": elapsed,
            "timestamp": time.time(),
        }
        # Append-only JSON-lines (each chain writes one line).
        with open(timings_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"[worker pid={os.getpid()} exp={exp_id}] "
            f"wrote record: gfr={record['gfr_seconds']:.1f}s "
            f"mcmc={record['mcmc_seconds']:.1f}s",
            flush=True,
        )

    burn_in = model.num_gfr
    mu_b = np.asarray(model.mu_binary_samples[:, burn_in:])
    mu_c = np.asarray(model.mu_cont_samples[:, burn_in:])
    tau_b = np.asarray(model.tau_binary_samples[:, burn_in:])
    tau_c = np.asarray(model.tau_cont_samples[:, burn_in:])
    s2 = np.asarray(model.sigma2_samples[burn_in:])

    b0, b1 = -0.5, 0.5
    p0 = norm.cdf(mu_b + b0 * tau_b)
    p1 = norm.cdf(mu_b + b1 * tau_b)
    sev0 = np.exp(mu_c + b0 * tau_c + s2[np.newaxis, :] / 2.0)
    sev1 = np.exp(mu_c + b1 * tau_c + s2[np.newaxis, :] / 2.0)
    return elapsed, (p1 * sev1 - p0 * sev0).astype(np.float64)
