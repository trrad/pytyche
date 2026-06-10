"""Configuration dataclass, result types, and small utilities for the GPU BCF.

This module holds the user-facing configuration object (``GPUBCFConfig``), the
three result dataclasses returned by the ``fit_*`` entry points, the
formula-driven ``compute_num_trees_tau`` helper, and the leaf-index dtype
selector used to size heap-layout tree arrays. Pure types and utilities — no
JIT-compiled code, no GPU device handles, no module-level state. Importing
this module is cheap and triggers no GPU work.

Import graph
------------
``gpu_bcf_config`` depends on JAX (for the leaf-index dtype helper),
numpy (for result-array typing), and scipy.stats (for the inverse-normal
quantile in ``compute_num_trees_tau``). It does not import from any sibling
``gpu_bcf_*`` module. The orchestrator and downstream modules import FROM
here, never the other way around.

Contents
--------
``_leaf_index_dtype`` — smallest unsigned int dtype for heap node indices at a given tree depth.
``GPUBCFConfig`` — frozen dataclass of MCMC and prior hyperparameters for the GPU BCF.
``compute_num_trees_tau`` — formula for the minimum tau-forest tree count at a target CI coverage.
``ContinuousGPUBCFResult`` — result container for ``fit_continuous_bcf_gpu``.
``BinaryGPUBCFResult`` — result container for ``fit_binary_bcf_gpu``.
``JointGPUBCFResult`` — result container for ``fit_joint_hurdle_bcf_gpu``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from scipy.stats import norm as sp_norm

if TYPE_CHECKING:
    from pytyche.bcf.diagnostics.topology import TopologyHistory


# ---------------------------------------------------------------------------
# Leaf index dtype selection (VRAM optimization)
# ---------------------------------------------------------------------------


def _leaf_index_dtype(max_depth: int) -> jnp.dtype:
    """Smallest unsigned int dtype for heap node indices at given tree depth.

    bartz uses 1-indexed heap layout (root=1, left=2i, right=2i+1).
    Max node ID at depth d is 2^d - 1 (e.g., 63 at depth 6).
    """
    max_node = 2 ** max_depth - 1
    if max_node <= 255:     # max_depth <= 7
        return jnp.uint8
    if max_node <= 65535:   # max_depth <= 15
        return jnp.uint16
    return jnp.int32


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class GPUBCFConfig:
    """Sampling configuration for GPU BCF via bartz.

    Attributes
    ----------
    num_burnin:
        Number of MCMC burn-in iterations (discarded).
    num_mcmc:
        Number of MCMC samples to retain for posterior inference.
    num_trees_mu:
        Number of trees in the prognostic (mu) forest.
    num_trees_tau:
        Number of trees in the treatment effect (tau) forest.
    max_depth:
        Maximum tree depth (controls p_nonterminal array length).
    alpha_mu / beta_mu:
        Tree prior hyperparameters for mu forest.
    alpha_tau / beta_tau:
        Tree prior hyperparameters for tau forest (tighter = more regularized).
    num_cuts:
        Number of quantile-based split cutpoints per covariate.
    random_seed:
        Seed for JAX PRNG.
    num_chains:
        Number of parallel MCMC chains (vmapped). 1 = single-chain (legacy).
    diagnostic_interval:
        Iterations per chunk for between-chunk diagnostics. Must divide both
        num_burnin and num_mcmc evenly.
    thin_factor:
        Keep every thin_factor-th sample during MCMC (1 = keep all).
    retain_topology_history:
        If True, retain per-iter per-tree topology hashes and move metadata on
        ``JointGPUBCFResult.topology_history`` for mobility diagnostics. Default
        False (no retention, byte-identical to pre-feature behaviour).
    """

    num_burnin: int = 200
    num_mcmc: int = 200
    num_trees_mu: int = 200
    num_trees_tau: int = 50
    max_depth: int = 6
    alpha_mu: float = 0.95
    beta_mu: float = 2.0
    alpha_tau: float = 0.75
    beta_tau: float = 3.0
    num_cuts: int = 100
    random_seed: int = 42
    num_chains: int = 1
    diagnostic_interval: int = 50
    thin_factor: int = 1
    num_gfr_sweeps: int = 5
    min_samples_leaf: int = 5
    gfr_backend: str = "gpu"  # "gpu" = JAX GFR, "cpu" = StochTree GFR
    trace_path: str | None = None  # If set, write raw channel .npz per chunk
    # Heteroscedastic severity (per-leaf precision) hyperparameters
    var_tau_sev: float = 0.5  # Signal-to-noise for gamma prior moment-matching (Linero default)
    kappa_sev: float = 1.0  # Normal-Gamma prior precision scaling for beta
    tau0_a_prior: float = 1.0  # Global precision shape prior
    tau0_b_prior: float = 1.0  # Global precision rate prior
    freeze_gamma: bool = False  # Debug: hold gamma at init, skip recentering
    retain_channel_samples: bool = False  # Retain per-draw p0/p1/sev0/sev1 on CPU

    focal_severity: bool = False  # Upweight severity LML by n/n_conv so each converter contributes equally to splits

    # When True, severity channel uses per-leaf Normal-Gamma sampling with a
    # multiplicative tau_hat update. When False (default), severity uses the
    # parallel-LML Normal-Normal path mirroring bartz; tau_hat stays at 1.0
    # and the global tau_0 absorbs all severity precision. The False path is
    # ~3-5x faster per iteration on GPU; the True path is preserved for
    # backward compatibility and rarely needed in practice.
    per_leaf_gamma: bool = False

    # Retain per-iter per-tree topology hashes + move metadata across the full
    # burn-in + MCMC trace. When True, ``JointGPUBCFResult.topology_history`` is
    # populated with a ``TopologyHistory`` instance for downstream mobility
    # diagnostics; when False (default), it stays ``None`` and the fit's
    # wall-clock + PRNG behaviour is bitwise-identical to HEAD pre-this-change.
    # Memory cost: ~14 bytes per (chain, iter, tree) entry — ~4 MB at the
    # production default of 4 chains x 300 iters x 250 trees, ~140 MB at
    # 10000 iters with the same shape. Opt-in for predictability.
    retain_topology_history: bool = False


def compute_num_trees_tau(
    n: int,
    d_tau: float = 3.0,
    sigma_tau: float = 0.5,
    coverage: float = 0.90,
    floor: int = 50,
    ceiling: int = 400,
) -> int:
    """Formula-driven tau tree count for target CI coverage.

    T_min = ceil((d_tau * sigma_tau * sqrt(n) / (2 * z))^(2/3))

    The tau forest's piecewise-constant approximation has O(1) bias that
    dominates the posterior at large n (O(1/sqrt(n)) concentration). This
    formula computes the minimum T to keep bias below the CI half-width
    at the target coverage level.

    Parameters
    ----------
    n : cumulative sample size
    d_tau : effective CATE dimensionality (treatment effect modifiers)
    sigma_tau : CATE heterogeneity on standardized/probit scale
    coverage : target CI coverage level (0.90 = 90%)
    floor : minimum tree count (BCF needs some for variable selection)
    ceiling : maximum tree count (VRAM bound)
    """
    z = sp_norm.ppf(1 - (1 - coverage) / 2)
    t_min = (d_tau * sigma_tau * math.sqrt(n) / (2 * z)) ** (2 / 3)
    return int(min(max(math.ceil(t_min), floor), ceiling))


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ContinuousGPUBCFResult:
    """Result from continuous GPU BCF."""

    mu_samples: np.ndarray  # (n, num_mcmc) prognostic predictions (standardized)
    tau_samples: np.ndarray  # (n, num_mcmc) treatment effects (standardized)
    sigma2_samples: np.ndarray  # (num_mcmc,) error variance (standardized)
    y_bar: float
    y_std: float
    wall_clock_seconds: float


@dataclasses.dataclass(frozen=True)
class BinaryGPUBCFResult:
    """Result from binary (probit) GPU BCF."""

    mu_samples: np.ndarray  # (n, num_mcmc) prognostic predictions (probit scale)
    tau_samples: np.ndarray  # (n, num_mcmc) treatment effects (probit scale)
    wall_clock_seconds: float


@dataclasses.dataclass(frozen=True)
class JointGPUBCFResult:
    """Result from joint shared-tree hurdle BCF on GPU.

    Each tree simultaneously estimates conversion (probit) and severity
    (log-revenue) parameters via shared tree structure. This couples the
    two channels so splits are jointly informative.

    RPV CATEs are composed on-GPU (float32) and transferred to CPU for
    policy tree fitting. Channel-level per-draw arrays (p0, p1, sev0, sev1)
    are optionally retained as JAX arrays on GPU for semiparametric correction.

    When num_chains > 1, samples are concatenated across chains:
    S_total = (num_mcmc / thin_factor) * num_chains.

    **Arm-count dispatch** (``K = int(Z.max()) + 1``). At K = 2 (binary arm) the
    legacy paired fields are populated — ``p0_mean``/``p1_mean``/``sev0_mean``/
    ``sev1_mean`` ``(n,)`` and, when ``retain_channel_samples=True``,
    ``p0_samples``/``p1_samples``/``sev0_samples``/``sev1_samples`` ``(n, S_total)``
    — ``rpv_cate_samples`` is ``(n, S_total)``, and the per-arm fields
    ``p_samples``/``sev_samples`` are ``None``. At K >= 3 (multi-arm) the per-arm
    fields are populated instead — ``p_samples``/``sev_samples`` ``(n, S_total, K)``
    (when retained) and ``rpv_cate_samples`` ``(n, S_total, K - 1)`` (the jointly
    sampled contrast posterior) — and the legacy paired fields are ``None``. The
    two field families are never populated together. ``tau0_samples`` ``(S_total,)``
    and the ``sigma2_samples = 1 / tau0_samples`` property are scalar at every K
    (each visitor sees one outcome, so the severity residual is scalar per visitor
    — there is no per-arm severity precision).

    The ``topology_history`` field is populated only when the producing fit
    set ``GPUBCFConfig.retain_topology_history=True``. When the flag is off
    (default), the field is ``None`` and the fit's wall-clock + PRNG state is
    bitwise-identical to HEAD pre-this-change.
    """

    rpv_cate_samples: np.ndarray    # (n, S_total) float32 — composed on GPU, transferred to CPU
    p0_mean: np.ndarray | None      # (n,) float32 — E[Φ(μ_b + b₀·τ_b)]; None at K>=3
    p1_mean: np.ndarray | None      # (n,) float32 — E[Φ(μ_b + b₁·τ_b)]; None at K>=3
    sev0_mean: np.ndarray | None    # (n,) float32 — E[exp(μ_c + b₀·τ_c + σ²/2)]; None at K>=3
    sev1_mean: np.ndarray | None    # (n,) float32 — E[exp(μ_c + b₁·τ_c + σ²/2)]; None at K>=3
    tau0_samples: np.ndarray        # (S_total,) float32 — global precision
    tau_hat_quantiles: np.ndarray | None  # (S_total, 5) [q05,q25,q50,q75,q95] or None
    wall_clock_seconds: float
    num_chains: int = 1
    num_gfr_sweeps: int = 0
    diagnostics: dict | None = None  # rhat_tau0, per_chain_ess, etc.
    phase_timing: dict | None = None  # per-phase wall-clock breakdown
    # Per-draw channel arrays — JAX arrays on GPU, or None if not retained
    p0_samples: Any | None = None   # jax.Array (n, S_total) — P(convert|control) per draw
    p1_samples: Any | None = None   # jax.Array (n, S_total) — P(convert|treated) per draw
    sev0_samples: Any | None = None  # jax.Array (n, S_total) — E[sev|control,convert] per draw
    sev1_samples: Any | None = None  # jax.Array (n, S_total) — E[sev|treated,convert] per draw
    p_samples: Any | None = None   # jax.Array (n, S_total, K) — per-arm P(convert) per draw; None at K=2
    sev_samples: Any | None = None  # jax.Array (n, S_total, K) — per-arm E[sev|convert] per draw; None at K=2
    # Optional retained topology trace, populated only when the producing fit
    # set ``GPUBCFConfig.retain_topology_history=True``. ``None`` otherwise.
    topology_history: "TopologyHistory | None" = None  # noqa: UP037 — string form pinned by RESULT_FIELDS_SNAPSHOTS contract

    @property
    def sigma2_samples(self) -> np.ndarray:
        """Return ``1 / tau0_samples`` as a sigma² view.

        Backward-compat shim for downstream code that consumes the
        variance parameterisation rather than the precision one.
        """
        return 1.0 / self.tau0_samples
