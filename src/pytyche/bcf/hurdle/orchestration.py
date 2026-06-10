"""Hurdle BCF chunk machinery and PPC summary.

Extracted from ``pytyche.v2.gpu_bcf`` at Stage F of establish-canonical-api.
These are internal helpers used by the joint hurdle MCMC orchestrator.

The module-level ``_chunk_fn_cache`` dict holds JIT-compiled chunk functions
keyed by (n, hyperparams, freeze_gamma, sev_weight) tuples. Keyed lookups
avoid re-tracing the JAX scan across chunks with identical config.

The cache key includes ``retain_topology_history`` so a fit with retention
on compiles to a separate XLA variant; default-off code paths inherit
the same key shape as pre-change HEAD (byte-identical XLA codegen).

``_single_chain_step`` lives at ``pytyche.bcf.hurdle.model`` (moved at Stage G);
imported lazily inside ``_make_chunk_fn`` to avoid a circular import
(model.py imports orchestration.py for ``_run_chunk`` / ``_run_sampling_chunk``).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

# Module-level cache for chunk functions keyed by config hash
_chunk_fn_cache: dict[tuple, tuple] = {}


def _compute_ppc_summary(
    p0_mean: np.ndarray,
    p1_mean: np.ndarray,
    sev0_mean: np.ndarray,
    sev1_mean: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    converter_mask: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Vectorized mean-level posterior predictive check.

    Compares posterior mean predictions against observed data using binned
    summaries. Computed on CPU from (n,) channel means — no GPU transfer.

    Binary PPC: bin visitors by predicted conversion probability, compare
    predicted vs observed conversion rate per bin.

    Continuous PPC: bin converters by predicted log-severity, compare
    predicted vs observed mean log-revenue per bin.
    """
    # --- Binary PPC ---
    p_pred = np.where(Z > 0.5, p1_mean, p0_mean)
    bin_edges = np.quantile(p_pred, np.linspace(0, 1, n_bins + 1))
    bin_edges[-1] += 1e-10  # include max
    bin_idx = np.clip(np.digitize(p_pred, bin_edges) - 1, 0, n_bins - 1)

    observed_conv = converter_mask.astype(np.float64)
    bin_counts = np.bincount(bin_idx, minlength=n_bins)
    bin_pred_sum = np.bincount(bin_idx, weights=p_pred, minlength=n_bins)
    bin_obs_sum = np.bincount(bin_idx, weights=observed_conv, minlength=n_bins)

    # Mask out empty bins
    nonempty = bin_counts > 0
    bin_pred_rate = np.where(nonempty, bin_pred_sum / bin_counts, 0.0)
    bin_obs_rate = np.where(nonempty, bin_obs_sum / bin_counts, 0.0)

    binary_mae = float(np.abs(bin_pred_rate[nonempty] - bin_obs_rate[nonempty]).mean())

    # --- Continuous PPC (converters only) ---
    n_converters = int(converter_mask.sum())
    continuous_result: dict = {
        "continuous_mae": float("nan"),
        "continuous_log_pred": [],
        "continuous_log_obs": [],
        "continuous_bin_sizes": [],
        "n_converters": n_converters,
    }

    if n_converters >= n_bins:
        sev_pred = np.where(
            Z[converter_mask] > 0.5,
            sev1_mean[converter_mask],
            sev0_mean[converter_mask],
        )
        log_pred = np.log(np.clip(sev_pred, 1e-10, None))
        log_obs = np.log(np.clip(Y_rev[converter_mask], 1e-10, None))

        c_edges = np.quantile(log_pred, np.linspace(0, 1, n_bins + 1))
        c_edges[-1] += 1e-10
        c_idx = np.clip(np.digitize(log_pred, c_edges) - 1, 0, n_bins - 1)

        c_counts = np.bincount(c_idx, minlength=n_bins)
        c_pred_sum = np.bincount(c_idx, weights=log_pred, minlength=n_bins)
        c_obs_sum = np.bincount(c_idx, weights=log_obs, minlength=n_bins)

        c_nonempty = c_counts > 0
        c_pred_mean = np.where(c_nonempty, c_pred_sum / c_counts, 0.0)
        c_obs_mean = np.where(c_nonempty, c_obs_sum / c_counts, 0.0)

        continuous_mae = float(
            np.abs(c_pred_mean[c_nonempty] - c_obs_mean[c_nonempty]).mean()
        )
        continuous_result = {
            "continuous_mae": continuous_mae,
            "continuous_log_pred": c_pred_mean[c_nonempty].tolist(),
            "continuous_log_obs": c_obs_mean[c_nonempty].tolist(),
            "continuous_bin_sizes": c_counts[c_nonempty].tolist(),
            "n_converters": n_converters,
        }

    return {
        "binary_mae": binary_mae,
        "binary_predicted": bin_pred_rate[nonempty].tolist(),
        "binary_observed": bin_obs_rate[nonempty].tolist(),
        "binary_bin_sizes": bin_counts[nonempty].tolist(),
        **continuous_result,
    }


def _make_chunk_fn(
    n: int,
    a_gamma: float = 1.0,
    b_gamma: float = 1.0,
    a_tau_ng: float = 1.0,
    b_tau_ng: float = 1.0,
    kappa_ng: float = 1.0,
    tau0_a_prior: float = 1.0,
    tau0_b_prior: float = 1.0,
    freeze_gamma: bool = False,
    sev_weight: float = 1.0,
    per_leaf_gamma: bool = False,
    retain_topology_history: bool = False,
):
    """Build JIT-compiled chunk functions for burnin and sampling.

    Returns (run_burnin_chunk, run_sampling_chunk) — both JIT'd with
    static chunk_length so they're compiled once per unique length.

    The inner vmap maps across chains (axis 0 of carry), while shared
    data (X_binned, priors, etc.) is broadcast.

    NG hyperparams are captured in the closure and used as Python
    constants at trace time.

    Carry format (16 elements):
        (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
         tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
         z, tau_0, tau_hat, key)
    """
    # Import lazily to avoid circular import: model.py imports orchestration.py
    # for _run_chunk/_run_sampling_chunk; orchestration.py needs _single_chain_step
    # from model.py. Lazy import breaks the cycle.
    from pytyche.bcf.hurdle.model import _single_chain_step  # noqa: PLC0415

    # Convert NG hyperparams to JAX scalars once (captured in closure)
    _a_gamma = jnp.float32(a_gamma)
    _b_gamma = jnp.float32(b_gamma)
    _a_tau_ng = jnp.float32(a_tau_ng)
    _b_tau_ng = jnp.float32(b_tau_ng)
    _kappa_ng = jnp.float32(kappa_ng)
    _tau0_a = jnp.float32(tau0_a_prior)
    _tau0_b = jnp.float32(tau0_b_prior)

    @partial(jax.jit, static_argnums=(2,))
    def run_burnin_chunk(carry, shared, chunk_length):
        """Run chunk_length burnin iterations, return carry + traces.

        When ``retain_topology_history=True``, also emits per-iter per-tree
        retention channels (hash_lo, hash_hi, move_type, internal_node_count,
        accepted) of shape ``(num_chains, chunk_length, num_trees_total)``.
        """
        (X_binned, max_split, y_log, basis, conv_mask,
         mu_pnt, tau_pnt, msl) = shared

        def one_iter(carry, _):
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k) = carry
            if retain_topology_history:
                # _single_chain_step returns a 29-tuple here vs 24-tuple in
                # the else; pyright can't track the branch-conditional arity.
                (mvt, mst, mat, mbt, mgt, mli,  # pyright: ignore[reportAssignmentType]
                 tvt, tst, tat, tbt, tgt, tli,
                 z_, tau0_, th_, k,
                 _, _, _, _, tau0_out,
                 _th_q, mu_ar, tau_ar,
                 hash_lo, hash_hi, move_type, internal_node_count,
                 accepted_forest) = _single_chain_step(
                    mvt, mst, mat, mbt, mgt, mli,
                    tvt, tst, tat, tbt, tgt, tli,
                    z_, tau0_, th_, k,
                    X_binned, max_split, y_log, basis, conv_mask,
                    mu_pnt, tau_pnt, msl,
                    _a_gamma, _b_gamma, _a_tau_ng, _b_tau_ng, _kappa_ng,
                    _tau0_a, _tau0_b,
                    freeze_gamma, sev_weight, per_leaf_gamma,
                    retain_topology_history=True,
                )
                return (mvt, mst, mat, mbt, mgt, mli,
                        tvt, tst, tat, tbt, tgt, tli,
                        z_, tau0_, th_, k), (
                    tau0_out, mu_ar, tau_ar,
                    hash_lo, hash_hi, move_type, internal_node_count,
                    accepted_forest,
                )
            (mvt, mst, mat, mbt, mgt, mli,  # pyright: ignore[reportAssignmentType] — branch-conditional arity
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k,
             _, _, _, _, tau0_out,
             _th_q, mu_ar, tau_ar) = _single_chain_step(
                mvt, mst, mat, mbt, mgt, mli,
                tvt, tst, tat, tbt, tgt, tli,
                z_, tau0_, th_, k,
                X_binned, max_split, y_log, basis, conv_mask,
                mu_pnt, tau_pnt, msl,
                _a_gamma, _b_gamma, _a_tau_ng, _b_tau_ng, _kappa_ng,
                _tau0_a, _tau0_b,
                freeze_gamma, sev_weight, per_leaf_gamma,
            )
            return (mvt, mst, mat, mbt, mgt, mli,
                    tvt, tst, tat, tbt, tgt, tli,
                    z_, tau0_, th_, k), (tau0_out, mu_ar, tau_ar)

        # vmap across chains: carry elements have chain axis 0, shared None
        def chain_scan(chain_carry, _dummy):
            return lax.scan(one_iter, chain_carry, None, length=chunk_length)

        vmapped_scan = jax.vmap(chain_scan, in_axes=(0, None))
        if retain_topology_history:
            new_carry, (  # pyright: ignore[reportAssignmentType] — branch-conditional arity
                tau0_trace, mu_ar_trace, tau_ar_trace,
                hash_lo_trace, hash_hi_trace, move_type_trace,
                internal_node_count_trace, accepted_trace,
            ) = vmapped_scan(carry, None)
            # tau0_trace: (num_chains, chunk_length); transpose to (chunk_length, num_chains).
            # Retention traces are already (num_chains, chunk_length, num_trees_total).
            return (new_carry, tau0_trace.T,
                    mu_ar_trace.T, tau_ar_trace.T,
                    hash_lo_trace, hash_hi_trace, move_type_trace,
                    internal_node_count_trace, accepted_trace)
        new_carry, (tau0_trace, mu_ar_trace, tau_ar_trace) = vmapped_scan(  # pyright: ignore[reportAssignmentType] — branch-conditional arity
            carry, None,
        )
        # tau0_trace: (num_chains, chunk_length)
        # mu_ar_trace/tau_ar_trace: (num_chains, chunk_length)
        return (new_carry, tau0_trace.T,
                mu_ar_trace.T, tau_ar_trace.T)

    @partial(jax.jit, static_argnums=(2, 3))
    def run_sampling_chunk(carry, shared, chunk_length, thin_factor):
        """Run chunk_length sampling iterations, return carry + thinned samples.

        When ``retain_topology_history=True``, appends per-iter per-tree
        retention traces (hash_lo, hash_hi, move_type, internal_node_count,
        accepted) to the return tuple. Retention covers every iter pre-thin
        (the metrics aggregate over the full per-iter history, not the
        thinned posterior draws).
        """
        (X_binned, max_split, y_log, basis, conv_mask,
         mu_pnt, tau_pnt, msl) = shared

        def one_iter(carry, iter_idx):
            (mvt, mst, mat, mbt, mgt, mli,
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k) = carry
            if retain_topology_history:
                (mvt, mst, mat, mbt, mgt, mli,  # pyright: ignore[reportAssignmentType] — branch-conditional arity
                 tvt, tst, tat, tbt, tgt, tli,
                 z_, tau0_, th_, k,
                 mu_conv, tau_conv, mu_sev, tau_sev, tau0_out,
                 th_q, mu_ar, tau_ar,
                 hash_lo, hash_hi, move_type, internal_node_count,
                 accepted_forest) = _single_chain_step(
                    mvt, mst, mat, mbt, mgt, mli,
                    tvt, tst, tat, tbt, tgt, tli,
                    z_, tau0_, th_, k,
                    X_binned, max_split, y_log, basis, conv_mask,
                    mu_pnt, tau_pnt, msl,
                    _a_gamma, _b_gamma, _a_tau_ng, _b_tau_ng, _kappa_ng,
                    _tau0_a, _tau0_b,
                    freeze_gamma, sev_weight, per_leaf_gamma,
                    retain_topology_history=True,
                )
                return (
                    (mvt, mst, mat, mbt, mgt, mli,
                     tvt, tst, tat, tbt, tgt, tli,
                     z_, tau0_, th_, k),
                    (mu_conv, tau_conv, mu_sev, tau_sev, tau0_out,
                     mu_ar, tau_ar,
                     hash_lo, hash_hi, move_type, internal_node_count,
                     accepted_forest),
                )
            (mvt, mst, mat, mbt, mgt, mli,  # pyright: ignore[reportAssignmentType] — branch-conditional arity
             tvt, tst, tat, tbt, tgt, tli,
             z_, tau0_, th_, k,
             mu_conv, tau_conv, mu_sev, tau_sev, tau0_out,
             th_q, mu_ar, tau_ar) = _single_chain_step(
                mvt, mst, mat, mbt, mgt, mli,
                tvt, tst, tat, tbt, tgt, tli,
                z_, tau0_, th_, k,
                X_binned, max_split, y_log, basis, conv_mask,
                mu_pnt, tau_pnt, msl,
                _a_gamma, _b_gamma, _a_tau_ng, _b_tau_ng, _kappa_ng,
                _tau0_a, _tau0_b,
                freeze_gamma, sev_weight, per_leaf_gamma,
            )
            return (
                (mvt, mst, mat, mbt, mgt, mli,
                 tvt, tst, tat, tbt, tgt, tli,
                 z_, tau0_, th_, k),
                (mu_conv, tau_conv, mu_sev, tau_sev, tau0_out,
                 mu_ar, tau_ar),
            )

        def chain_scan(chain_carry, _dummy):
            return lax.scan(
                one_iter, chain_carry,
                jnp.arange(chunk_length), length=chunk_length,
            )

        vmapped_scan = jax.vmap(chain_scan, in_axes=(0, None))
        if retain_topology_history:
            new_carry, (  # pyright: ignore[reportAssignmentType] — branch-conditional arity
                mu_b, tau_b, mu_c, tau_c, tau0, mu_ar, tau_ar,
                hash_lo_trace, hash_hi_trace, move_type_trace,
                internal_node_count_trace, accepted_trace,
            ) = vmapped_scan(carry, None)
        else:
            new_carry, (mu_b, tau_b, mu_c, tau_c, tau0,  # pyright: ignore[reportAssignmentType] — branch-conditional arity
                        mu_ar, tau_ar) = vmapped_scan(carry, None)
        # Shapes: mu_b etc. = (num_chains, chunk_length, n)
        #         tau0 = (num_chains, chunk_length)
        #         mu_ar/tau_ar = (num_chains, chunk_length)

        # Thin: keep every thin_factor-th sample
        keep_idx = jnp.arange(0, chunk_length, thin_factor)
        mu_b = mu_b[:, keep_idx, :]
        tau_b = tau_b[:, keep_idx, :]
        mu_c = mu_c[:, keep_idx, :]
        tau_c = tau_c[:, keep_idx, :]
        tau0_kept = tau0[:, keep_idx]

        # Transpose to (S_kept, num_chains, n[, K-1]) and (S_kept, num_chains).
        # jnp.swapaxes(_, 0, 1) is shape-polymorphic: equivalent to
        # transpose((1,0,2)) for 3-D mu_b/mu_c and correct transpose((1,0,2,3))
        # for 4-D tau_b/tau_c at K>=3.
        mu_b = jnp.swapaxes(mu_b, 0, 1)
        tau_b = jnp.swapaxes(tau_b, 0, 1)
        mu_c = jnp.swapaxes(mu_c, 0, 1)
        tau_c = jnp.swapaxes(tau_c, 0, 1)
        tau0_kept = tau0_kept.T

        tau0_trace = tau0.T  # (chunk_length, num_chains) for diagnostics
        mu_ar_trace = mu_ar.T  # (chunk_length, num_chains)
        tau_ar_trace = tau_ar.T
        if retain_topology_history:
            # Retention traces remain (num_chains, chunk_length, num_trees_total)
            # — unthinned, so all iters are kept for metric aggregation.
            # hash_*_trace / move_type_trace / accepted_trace are bound only in
            # the matching retain_topology_history branch above; pyright can't
            # cross-link the two branches.
            return (new_carry, tau0_trace, mu_b, tau_b, mu_c, tau_c, tau0_kept,
                    mu_ar_trace, tau_ar_trace,
                    hash_lo_trace, hash_hi_trace, move_type_trace,  # pyright: ignore[reportPossiblyUnboundVariable]
                    internal_node_count_trace, accepted_trace)  # pyright: ignore[reportPossiblyUnboundVariable]
        return (new_carry, tau0_trace, mu_b, tau_b, mu_c, tau_c, tau0_kept,
                mu_ar_trace, tau_ar_trace)

    return run_burnin_chunk, run_sampling_chunk


def _get_chunk_fns(
    n: int,
    a_gamma: float = 1.0,
    b_gamma: float = 1.0,
    a_tau_ng: float = 1.0,
    b_tau_ng: float = 1.0,
    kappa_ng: float = 1.0,
    tau0_a_prior: float = 1.0,
    tau0_b_prior: float = 1.0,
    freeze_gamma: bool = False,
    sev_weight: float = 1.0,
    per_leaf_gamma: bool = False,
    retain_topology_history: bool = False,
):
    """Get or create cached chunk functions for given params."""
    cache_key = (n, a_gamma, b_gamma,
                 a_tau_ng, b_tau_ng, kappa_ng, tau0_a_prior, tau0_b_prior,
                 freeze_gamma, sev_weight, per_leaf_gamma,
                 retain_topology_history)
    if cache_key not in _chunk_fn_cache:
        _chunk_fn_cache[cache_key] = _make_chunk_fn(
            n,
            a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
            tau0_a_prior, tau0_b_prior, freeze_gamma, sev_weight,
            per_leaf_gamma, retain_topology_history,
        )
    return _chunk_fn_cache[cache_key]


def _run_chunk(carry, shared, chunk_length, n,
               a_gamma=1.0, b_gamma=1.0, a_tau_ng=1.0, b_tau_ng=1.0,
               kappa_ng=1.0, tau0_a_prior=1.0, tau0_b_prior=1.0,
               freeze_gamma=False, sev_weight=1.0, per_leaf_gamma=False,
               retain_topology_history=False):
    """Run a burnin chunk, return (new_carry, tau0_trace, accept_traces)."""
    burnin_fn, _ = _get_chunk_fns(
        n,
        a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
        tau0_a_prior, tau0_b_prior, freeze_gamma, sev_weight,
        per_leaf_gamma, retain_topology_history,
    )
    return burnin_fn(carry, shared, chunk_length)


def _run_sampling_chunk(carry, shared, chunk_length, thin, n,
                        a_gamma=1.0, b_gamma=1.0, a_tau_ng=1.0, b_tau_ng=1.0,
                        kappa_ng=1.0, tau0_a_prior=1.0, tau0_b_prior=1.0,
                        freeze_gamma=False, sev_weight=1.0,
                        per_leaf_gamma=False,
                        retain_topology_history=False):
    """Run a sampling chunk, return (carry, tau0_trace, samples..., accept_traces)."""
    _, sampling_fn = _get_chunk_fns(
        n,
        a_gamma, b_gamma, a_tau_ng, b_tau_ng, kappa_ng,
        tau0_a_prior, tau0_b_prior, freeze_gamma, sev_weight,
        per_leaf_gamma, retain_topology_history,
    )
    return sampling_fn(carry, shared, chunk_length, thin)
