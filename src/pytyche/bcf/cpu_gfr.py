"""StochTree-based CPU fallback for GFR warm-start.

This module provides the CPU-side GFR (Grow-From-Root) warm-start path for
the joint hurdle BCF orchestrator. When ``GPUBCFConfig.gfr_backend == "cpu"``,
the orchestrator runs StochTree's HurdleBCFModel for the warm-start sweeps,
converts the resulting forests to bartz's heap-indexed format, and assembles
a carry tuple in identical shape to the native GPU GFR path.

Optional dependency
-------------------
StochTree is an OPTIONAL dependency. This module imports successfully even
when ``stochtree`` is not installed — the ``_HAS_STOCHTREE`` flag guards the
actual function calls. Callers must check the flag (or rely on
``_run_cpu_gfr`` raising ``ImportError`` with an actionable message) before
invoking any function in this module that requires StochTree.

Contents
--------
``_HAS_STOCHTREE`` — boolean indicating whether the StochTree backend is available.
``_convert_stochtree_forest_to_bartz`` — translate a StochTree ForestContainer to bartz heap arrays.
``_run_cpu_gfr`` — run StochTree GFR warm-start for all chains sequentially.
``_assemble_carry_from_cpu_gfr`` — build the orchestrator's 16-element carry tuple from CPU results.
"""

from __future__ import annotations

import json
import warnings
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
from bartz.grove import traverse_forest as _traverse_forest
from jax import random
from tqdm.auto import tqdm

from pytyche.bcf.config import GPUBCFConfig, _leaf_index_dtype

try:
    # stochtree is optional (research/CPU-BCF path). Pyright in CI doesn't have
    # it installed; gated at runtime by _HAS_STOCHTREE.
    from stochtree.hurdle_bcf import HurdleBCFModel  # pyright: ignore[reportMissingImports]
    _HAS_STOCHTREE = True
except ImportError:
    HurdleBCFModel = None  # type: ignore[misc,assignment]
    _HAS_STOCHTREE = False


def _convert_stochtree_forest_to_bartz(
    container,
    forest_num: int,
    num_trees: int,
    splits_np: np.ndarray,
    max_split_np: np.ndarray,
    half_size: int,
    tree_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a StochTree ForestContainer to bartz's heap-indexed arrays.

    Uses ``container.dump_json_string()`` to bulk-export the entire forest in
    one call (~50ms), then walks the JSON in pure Python. This replaces the
    previous per-node C++ API approach (~30k calls, ~13s per chain).

    StochTree JSON structure per tree:
        internal_nodes, leaves: lists of node IDs
        left[nid], right[nid]: child pointers (-1 for leaves)
        split_index[nid]: feature index (-1 for leaves)
        threshold[nid]: float threshold
        leaf_vector[k]: flattened leaf values (stride = output_dim)

    bartz heap layout: root=1, left=2i, right=2i+1.
    StochTree layout: root=0, children via left[nid]/right[nid].

    Returns (var_trees, split_trees, alpha_trees, beta_trees).
    """
    data = json.loads(container.dump_json_string())
    forest = data[f"forest_{forest_num}"]

    var_trees = np.zeros((num_trees, half_size), dtype=np.int32)
    split_trees = np.zeros((num_trees, half_size), dtype=np.int32)
    alpha_trees = np.zeros((num_trees, tree_size), dtype=np.float32)
    beta_trees = np.zeros((num_trees, tree_size), dtype=np.float32)

    for t in range(num_trees):
        tree = forest[f"tree_{t}"]
        left = tree["left"]        # list[int], indexed by node ID
        right = tree["right"]      # list[int]
        split_idx = tree["split_index"]  # list[int]
        thresh_arr = tree["threshold"]   # list[float]
        leaf_vector = tree.get("leaf_vector")  # list[float], stride=output_dim
        lv_begin = tree.get("leaf_vector_begin")  # list[int], per-node offsets
        leaves_set = set(tree["leaves"])

        # BFS walk: (stochtree_node_id, bartz_heap_index)
        queue = deque([(0, 1)])

        while queue:
            st_node, bartz_idx = queue.popleft()

            if st_node in leaves_set:
                if (
                    bartz_idx < tree_size
                    and leaf_vector is not None
                    and lv_begin is not None
                ):
                    start = lv_begin[st_node]  # offset into leaf_vector
                    alpha_trees[t, bartz_idx] = leaf_vector[start]
                    beta_trees[t, bartz_idx] = leaf_vector[start + 1]
                continue

            if bartz_idx >= half_size:
                # Tree deeper than bartz max_depth — truncate to leaf
                if bartz_idx < tree_size and leaf_vector is not None and lv_begin is not None:
                    start = lv_begin[st_node]
                    alpha_trees[t, bartz_idx] = leaf_vector[start]
                    beta_trees[t, bartz_idx] = leaf_vector[start + 1]
                warnings.warn(
                    f"Tree {t} node {st_node} at bartz index {bartz_idx} "
                    f"exceeds half_size {half_size}; truncated to leaf.",
                    stacklevel=2,
                )
                continue

            # Internal node: map threshold to bartz bin index
            feat = split_idx[st_node]
            thresh = thresh_arr[st_node]

            n_valid = int(max_split_np[feat])
            bin_idx = int(np.searchsorted(
                splits_np[feat, :n_valid], thresh, side='right',
            ))
            bin_idx = max(1, min(bin_idx, n_valid))

            var_trees[t, bartz_idx] = feat
            split_trees[t, bartz_idx] = bin_idx

            queue.append((left[st_node], 2 * bartz_idx))
            queue.append((right[st_node], 2 * bartz_idx + 1))

    return var_trees, split_trees, alpha_trees, beta_trees


def _run_cpu_gfr(
    X: np.ndarray,
    Z: np.ndarray,
    Y_rev: np.ndarray,
    splits_np: np.ndarray,
    max_split_np: np.ndarray,
    config: GPUBCFConfig,
    *,
    progress: bool = False,
) -> list[dict]:
    """Run GFR warm-start on CPU via StochTree for all chains sequentially.

    Each chain uses all CPU cores via OpenMP (StochTree's C++ backend).
    Returns per-chain dicts with converted tree arrays and latent state.
    ``progress`` renders a tqdm chain bar on stderr; silent when False.
    """
    if not _HAS_STOCHTREE:
        raise ImportError(
            "gfr_backend='cpu' requires the stochtree package "
            "(feat/hurdle-bcf-two-phase branch). Install from "
            "stochtree-src or set gfr_backend='gpu'."
        )
    # Narrows HurdleBCFModel from `type | None` to `type` for pyright.
    # _HAS_STOCHTREE guarantees the import succeeded above.
    assert HurdleBCFModel is not None

    half_size = 2 ** (config.max_depth - 1)
    tree_size = 2 ** config.max_depth

    # Reproducible per-chain seeds
    seq = np.random.SeedSequence(config.random_seed)
    chain_seeds = seq.spawn(config.num_chains)

    chain_results = []
    bar = tqdm(
        total=config.num_chains, desc="GFR warm-start (StochTree)",
        disable=not progress, leave=False,
    )
    for c in range(config.num_chains):
        seed = int(chain_seeds[c].generate_state(1)[0]) % (2**31)

        model = HurdleBCFModel()
        model.sample_gfr(
            X_train=X,
            Z_train=Z,
            y_train=Y_rev,
            pi_train=None,  # No propensity — keeps feature space aligned with bartz
            num_trees_mu=config.num_trees_mu,
            num_trees_tau=config.num_trees_tau,
            alpha_mu=config.alpha_mu,
            beta_mu=config.beta_mu,
            alpha_tau=config.alpha_tau,
            beta_tau=config.beta_tau,
            min_samples_leaf=config.min_samples_leaf,
            max_depth=config.max_depth - 1,  # StochTree counts splits, bartz counts levels
            cutpoint_grid_size=config.num_cuts,
            num_gfr=config.num_gfr_sweeps,
            expected_mcmc=0,  # We only want GFR, MCMC runs on GPU
            random_seed=seed,
        )

        # Convert last GFR forest to bartz format
        last_forest = model._container_mu.num_samples() - 1
        mu_var, mu_split, mu_alpha, mu_beta = _convert_stochtree_forest_to_bartz(
            model._container_mu, last_forest, config.num_trees_mu,
            splits_np, max_split_np, half_size, tree_size,
        )
        tau_var, tau_split, tau_alpha, tau_beta = _convert_stochtree_forest_to_bartz(
            model._container_tau, last_forest, config.num_trees_tau,
            splits_np, max_split_np, half_size, tree_size,
        )

        chain_results.append({
            "mu_var": mu_var,
            "mu_split": mu_split,
            "mu_alpha": mu_alpha,
            "mu_beta": mu_beta,
            "tau_var": tau_var,
            "tau_split": tau_split,
            "tau_alpha": tau_alpha,
            "tau_beta": tau_beta,
            "z_star": np.asarray(model._z_star, dtype=np.float32),
            "sigma2_cont": np.float32(model._sigma2_cont),
        })

        if progress:
            bar.set_postfix(sigma2=f"{model._sigma2_cont:.4f}")
        bar.update(1)

    bar.close()
    return chain_results


def _assemble_carry_from_cpu_gfr(
    chain_results: list[dict],
    X_binned: jax.Array,
    config: GPUBCFConfig,
    n: int,
) -> tuple:
    """Construct the 16-element carry tuple from per-chain CPU GFR results.

    Stacks per-chain tree arrays, computes leaf_indices by traversing the
    converted trees on GPU via bartz's traverse_forest, and assembles the
    carry in identical format to the GPU GFR path.

    Carry format: (mu_vt, mu_st, mu_at, mu_bt, mu_gt, mu_li,
                   tau_vt, tau_st, tau_at, tau_bt, tau_gt, tau_li,
                   z, tau_0, tau_hat, keys)
    """
    num_chains = config.num_chains

    # Stack per-chain arrays → (num_chains, num_trees, ...)
    mu_var_trees = jnp.array(np.stack([r["mu_var"] for r in chain_results]))
    mu_split_trees = jnp.array(np.stack([r["mu_split"] for r in chain_results]))
    mu_alpha_trees = jnp.array(np.stack([r["mu_alpha"] for r in chain_results]))
    mu_beta_trees = jnp.array(np.stack([r["mu_beta"] for r in chain_results]))

    tau_var_trees = jnp.array(np.stack([r["tau_var"] for r in chain_results]))
    tau_split_trees = jnp.array(np.stack([r["tau_split"] for r in chain_results]))
    tau_alpha_trees = jnp.array(np.stack([r["tau_alpha"] for r in chain_results]))
    tau_beta_trees = jnp.array(np.stack([r["tau_beta"] for r in chain_results]))

    # Compute leaf_indices on GPU by traversing the converted trees.
    # _traverse_forest expects (num_trees, half_size) and returns (num_trees, n).
    # We vmap over chains.
    @jax.jit
    @jax.vmap
    def traverse_all_chains(var_trees, split_trees):
        return _traverse_forest(X_binned, var_trees, split_trees)

    li_dtype = _leaf_index_dtype(config.max_depth)
    mu_leaf_indices = traverse_all_chains(mu_var_trees, mu_split_trees).astype(li_dtype)
    tau_leaf_indices = traverse_all_chains(tau_var_trees, tau_split_trees).astype(li_dtype)

    # Transfer latent state; convert sigma2_cont → tau_0
    z_all = jnp.array(np.stack([r["z_star"] for r in chain_results]))
    sigma2_cpu = np.array([r["sigma2_cont"] for r in chain_results])
    tau0_all = jnp.array((1.0 / np.maximum(sigma2_cpu, 1e-10)).astype(np.float32))

    # Initialize gamma trees at 1.0 (neutral) — CPU GFR doesn't run gamma sampling
    mu_tree_size = mu_alpha_trees.shape[2]
    tau_tree_size = tau_alpha_trees.shape[2]
    mu_gamma_trees = jnp.ones((num_chains, config.num_trees_mu, mu_tree_size), jnp.float32)
    tau_gamma_trees = jnp.ones((num_chains, config.num_trees_tau, tau_tree_size), jnp.float32)

    # Initialize tau_hat at 1.0 (uniform precision) — CPU GFR is homoscedastic
    tau_hat_all = jnp.ones((num_chains, n), jnp.float32)

    # Generate chain PRNG keys (offset from GFR seeds to avoid collision)
    key = random.key(config.random_seed + 1_000_000)
    chain_keys = random.split(key, num_chains)

    return (
        mu_var_trees, mu_split_trees, mu_alpha_trees, mu_beta_trees,
        mu_gamma_trees, mu_leaf_indices,
        tau_var_trees, tau_split_trees, tau_alpha_trees, tau_beta_trees,
        tau_gamma_trees, tau_leaf_indices,
        z_all, tau0_all, tau_hat_all, chain_keys,
    )
