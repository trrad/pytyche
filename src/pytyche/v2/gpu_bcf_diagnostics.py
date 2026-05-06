"""Convergence diagnostics for the GPU BCF MCMC orchestrator.

This module holds the pure post-sampling diagnostic functions consumed by the
orchestrator's MCMC loop: split-R-hat (Vehtari et al. 2021 basic form), bulk
ESS via initial positive autocorrelation, tau-hat quantile extraction from a
chain carry tuple, the per-chunk diagnostic accumulator (``_between_chunk_diagnostics``),
and the final-trajectory compiler (``_compile_diagnostics``). All functions
operate on numpy arrays — no JAX jit, no GPU device handles, no module-level
state. Importing this module is cheap and triggers no GPU work.

Import graph
------------
``gpu_bcf_diagnostics`` depends only on numpy. It does not import from any
sibling ``gpu_bcf_*`` module. The orchestrator imports FROM here, never the
other way around.

Contents
--------
``_split_rhat`` — split-R-hat for a (num_samples, num_chains) trace.
``_bulk_ess`` — per-chain bulk effective sample size via initial positive autocorrelation.
``_tau_hat_quantiles_from_carry`` — extract [q05, q25, q50, q75, q95] of tau_hat from carry tuple.
``_between_chunk_diagnostics`` — per-chunk diagnostic entry with R-hat/ESS print side effect.
``_compile_diagnostics`` — final diagnostics dict with chunk-by-chunk trajectory.
"""

from __future__ import annotations

import numpy as np


def _split_rhat(chains: np.ndarray) -> float:
    """Compute split-R-hat for a (num_samples, num_chains) array.

    Uses the rank-normalized split-R-hat from Vehtari et al. (2021).
    For simplicity, uses the basic split-R-hat (split each chain in half).
    """
    S, C = chains.shape
    if S < 4 or C < 2:
        return float("nan")

    # Split each chain in half
    half = S // 2
    split_chains = np.concatenate(
        [chains[:half, :], chains[half:2*half, :]], axis=1,
    )  # (half, 2*C)

    M = 2 * C
    N = half
    chain_means = split_chains.mean(axis=0)  # (M,)
    grand_mean = chain_means.mean()
    B = N * np.var(chain_means, ddof=1)
    W = np.mean(np.var(split_chains, axis=0, ddof=1))

    if W < 1e-15:
        return 1.0

    var_hat = (N - 1) / N * W + B / N
    return float(np.sqrt(var_hat / W))


def _bulk_ess(chains: np.ndarray) -> np.ndarray:
    """Compute bulk ESS per chain using the initial positive autocorrelation.

    Returns array of shape (num_chains,).
    """
    S, C = chains.shape
    ess = np.zeros(C)
    for c in range(C):
        x = chains[:, c]
        x = x - x.mean()
        var = np.var(x, ddof=0)
        if var < 1e-15:
            ess[c] = float(S)
            continue
        # Compute autocorrelations up to lag S//2
        max_lag = S // 2
        rho = np.zeros(max_lag)
        for lag in range(1, max_lag):
            rho[lag] = np.mean(x[:-lag] * x[lag:]) / var
        # Sum positive pairs of autocorrelations
        tau = 1.0
        for lag in range(1, max_lag - 1, 2):
            pair = rho[lag] + rho[lag + 1]
            if pair < 0:
                break
            tau += 2 * pair
        ess[c] = S / tau
    return ess


def _tau_hat_quantiles_from_carry(carry) -> np.ndarray:
    """Extract tau_hat quantiles from carry tuple.

    carry[14] is tau_hat with shape (num_chains, n).
    Returns (5,) array: [q05, q25, q50, q75, q95] averaged across chains.
    """
    tau_hat_arr = np.array(carry[14])  # (num_chains, n)
    qs = np.quantile(tau_hat_arr, [0.05, 0.25, 0.5, 0.75, 0.95], axis=1)  # (5, C)
    return qs.mean(axis=1)  # (5,) averaged across chains


def _between_chunk_diagnostics(
    sigma2_trace: np.ndarray,
    chunk_idx: int,
    total_chunks: int,
    phase: str,
    history: list,
    tau_hat_quantiles: np.ndarray | None = None,
) -> dict:
    """Compute and print between-chunk diagnostics.

    sigma2_trace: (chunk_length, num_chains)
    tau_hat_quantiles: (5,) — [q05, q25, q50, q75, q95] of tau_hat product
    """
    num_chains = sigma2_trace.shape[1]
    entry = {
        "chunk": chunk_idx,
        "phase": phase,
        "sigma2_mean": float(sigma2_trace.mean()),
    }

    # tau_hat quantile spread
    th_suffix = ""
    if tau_hat_quantiles is not None:
        entry["tau_hat_q05"] = float(tau_hat_quantiles[0])
        entry["tau_hat_q50"] = float(tau_hat_quantiles[2])
        entry["tau_hat_q95"] = float(tau_hat_quantiles[4])
        q05, q95 = tau_hat_quantiles[0], tau_hat_quantiles[4]
        th_suffix = f"  th[{q05:.3f},{tau_hat_quantiles[2]:.3f},{q95:.3f}]"
        if q05 > 0 and q95 / q05 > 1000:
            th_suffix += " ⚠ DIVERGENT"

    if num_chains >= 2:
        # Accumulate sigma2 within current phase for R-hat
        # (reset at burnin→MCMC boundary so burnin non-stationarity
        # doesn't inflate MCMC-phase R-hat)
        same_phase = [
            h.get("_sigma2_raw", np.empty((0, num_chains)))
            for h in history if h.get("phase") == phase
        ]
        all_s2 = np.concatenate(same_phase + [sigma2_trace], axis=0)
        entry["_sigma2_raw"] = sigma2_trace  # store for accumulation
        rhat = _split_rhat(all_s2)
        ess = _bulk_ess(all_s2)
        entry["rhat_sigma2"] = rhat
        entry["ess_per_chain"] = ess.tolist()

        converged = rhat < 1.05
        mark = "  converged" if converged else ""
        ess_str = "[" + ", ".join(f"{e:.0f}" for e in ess) + "]"
        print(
            f"  [{chunk_idx}/{total_chunks}] "
            f"R-hat(sigma2)={rhat:.3f}  "
            f"ESS={ess_str}"
            f"{th_suffix}{mark}",
            flush=True,
        )
    else:
        entry["_sigma2_raw"] = sigma2_trace
        s2_mean = float(sigma2_trace.mean())
        print(
            f"  [{chunk_idx}/{total_chunks}] sigma2={s2_mean:.4f}"
            f"{th_suffix}",
            flush=True,
        )

    return entry


def _compile_diagnostics(diag_log: list, s2_all: np.ndarray) -> dict:
    """Compile final diagnostics dict from chunk log.

    s2_all: (S_per_chain, num_chains) — the full MCMC sigma2 trace.
    Preserves the chunk-by-chunk trajectory for ESS accumulation curves
    and burn-in adequacy assessment.
    """
    result = {}
    C = s2_all.shape[1]

    if C >= 2:
        result["rhat_sigma2"] = _split_rhat(s2_all)
        result["ess_per_chain"] = _bulk_ess(s2_all).tolist()
    result["sigma2_mean"] = float(s2_all.mean())
    result["sigma2_std"] = float(s2_all.std())
    result["num_chunks"] = len(diag_log)

    # Chunk-by-chunk trajectory (strip raw arrays, keep scalars)
    trajectory = []
    for entry in diag_log:
        t = {
            "chunk": entry["chunk"],
            "phase": entry["phase"],
            "sigma2_mean": entry["sigma2_mean"],
        }
        if "rhat_sigma2" in entry:
            t["rhat_sigma2"] = entry["rhat_sigma2"]
        if "ess_per_chain" in entry:
            t["ess_per_chain"] = entry["ess_per_chain"]
        if "mu_accept_rate" in entry:
            t["mu_accept_rate"] = entry["mu_accept_rate"]
        if "tau_accept_rate" in entry:
            t["tau_accept_rate"] = entry["tau_accept_rate"]
        for k in ("tau_hat_q05", "tau_hat_q50", "tau_hat_q95"):
            if k in entry:
                t[k] = entry[k]
        trajectory.append(t)
    result["trajectory"] = trajectory

    # Acceptance rate summaries (mean over MCMC chunks only)
    mcmc_entries = [e for e in diag_log if e["phase"] == "mcmc"]
    if mcmc_entries and "mu_accept_rate" in mcmc_entries[0]:
        result["mu_accept_rate"] = float(np.mean(
            [e["mu_accept_rate"] for e in mcmc_entries],
        ))
        result["tau_accept_rate"] = float(np.mean(
            [e["tau_accept_rate"] for e in mcmc_entries],
        ))

    return result
