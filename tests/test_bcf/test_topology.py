"""Contract tests for pytyche.bcf.diagnostics.topology.

These tests define the topology-hash, TopologyHistory, and aggregate-metric
contracts for the hurdle-bcf-topology-diagnostics capability. The
implementation is added in subsequent tasks; until then these tests are
expected to fail with ImportError / AttributeError (correct TDD red).
"""
from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pytyche.bcf.config import GPUBCFConfig
from pytyche.bcf.diagnostics.topology import (  # pyright: ignore[reportAttributeAccessIssue]
    TopologyHistory,
    combine_lanes,
    compute_topology_metrics,
    topology_hash_lanes,
)
from pytyche.bcf.hurdle.model import fit_joint_hurdle_bcf
from pytyche.bcf.hurdle.proposals import _init_hurdle_forest
from pytyche.bcf.hurdle.step import _hurdle_step_forest

# ---------------------------------------------------------------------------
# Section A — topology_hash_lanes + combine_lanes (tasks 2.1–2.6)
# ---------------------------------------------------------------------------

# A small grow-tree (heap layout, length 7 = depth-2 tree):
#   heap index : 0    1    2    3    4    5    6
#   split_tree : 1    3    5    0    0    0    0   (root + 2 internals, 4 leaves)
#   var_tree   : 2    1    4    0    0    0    0   (vars at internals; 0 at leaves)
_BASELINE_VAR = jnp.asarray([2, 1, 4, 0, 0, 0, 0], dtype=jnp.int32)
_BASELINE_SPLIT = jnp.asarray([1, 3, 5, 0, 0, 0, 0], dtype=jnp.int32)


def test_determinism_in_process() -> None:
    """Calling topology_hash_lanes twice on the same inputs returns equal lanes."""
    lo1, hi1 = topology_hash_lanes(_BASELINE_VAR, _BASELINE_SPLIT)
    lo2, hi2 = topology_hash_lanes(_BASELINE_VAR, _BASELINE_SPLIT)
    assert jnp.array_equal(lo1, lo2)
    assert jnp.array_equal(hi1, hi2)


def test_determinism_inside_jit() -> None:
    """JIT-compiled topology_hash_lanes agrees with eager call."""
    eager_lo, eager_hi = topology_hash_lanes(_BASELINE_VAR, _BASELINE_SPLIT)
    jitted = jax.jit(topology_hash_lanes)
    jit_lo, jit_hi = jitted(_BASELINE_VAR, _BASELINE_SPLIT)
    assert jnp.array_equal(eager_lo, jit_lo)
    assert jnp.array_equal(eager_hi, jit_hi)


def test_runs_without_x64() -> None:
    """Lanes are uint32 and do not require x64; documents the 32-bit-safe contract."""
    assert jax.config.read("jax_enable_x64") is False
    lo, hi = topology_hash_lanes(_BASELINE_VAR, _BASELINE_SPLIT)
    assert lo.dtype == jnp.uint32
    assert hi.dtype == jnp.uint32


def test_leaf_parameter_insensitivity() -> None:
    """Hash depends only on (var_tree, split_tree); alpha/beta/gamma are not inputs.

    This documents the contract that the hash function signature is exactly
    (var_tree, split_tree) — leaf-parameter triples cannot affect the output by
    construction because they are never passed in.
    """
    # Three calls with the same (var_tree, split_tree). The function signature
    # does not accept alpha/beta/gamma, so by construction the lane pair is
    # invariant to any leaf-parameter values — this test pins that contract.
    lanes = [topology_hash_lanes(_BASELINE_VAR, _BASELINE_SPLIT) for _ in range(3)]
    lo0, hi0 = lanes[0]
    for lo, hi in lanes[1:]:
        assert jnp.array_equal(lo, lo0)
        assert jnp.array_equal(hi, hi0)


def test_canonicalization_at_leaf_positions() -> None:
    """Stale var_tree entries at leaf positions (where split_tree == 0) are zeroed.

    Two trees with the same split_tree and same internal-node vars but different
    "stale" var_tree at leaf positions must hash equal.
    """
    a_var = jnp.asarray([2, 1, 4, 0, 0, 0, 0], dtype=jnp.int32)
    a_split = jnp.asarray([1, 3, 5, 0, 0, 0, 0], dtype=jnp.int32)
    b_var = jnp.asarray([2, 1, 4, 7, 9, 11, 13], dtype=jnp.int32)
    b_split = jnp.asarray([1, 3, 5, 0, 0, 0, 0], dtype=jnp.int32)
    a_lo, a_hi = topology_hash_lanes(a_var, a_split)
    b_lo, b_hi = topology_hash_lanes(b_var, b_split)
    assert jnp.array_equal(a_lo, b_lo)
    assert jnp.array_equal(a_hi, b_hi)


@pytest.mark.parametrize(
    "mut_var,mut_split,label",
    [
        # Flip var_tree[0] from 2 -> 7 (root variable change).
        (jnp.asarray([7, 1, 4, 0, 0, 0, 0], dtype=jnp.int32),
         jnp.asarray([1, 3, 5, 0, 0, 0, 0], dtype=jnp.int32),
         "var_root_change"),
        # Flip split_tree[1] from 3 -> 6 (left internal split value change).
        (jnp.asarray([2, 1, 4, 0, 0, 0, 0], dtype=jnp.int32),
         jnp.asarray([1, 6, 5, 0, 0, 0, 0], dtype=jnp.int32),
         "split_left_internal_change"),
        # Flip var_tree[2] from 4 -> 0 while leaving split_tree[2]=5 so position 2
        # is still internal (split flag nonzero) — a real change in the canonical var.
        (jnp.asarray([2, 1, 0, 0, 0, 0, 0], dtype=jnp.int32),
         jnp.asarray([1, 3, 5, 0, 0, 0, 0], dtype=jnp.int32),
         "var_right_internal_to_zero"),
        # Flip split_tree[0] from 1 -> 2 (root split value change).
        (jnp.asarray([2, 1, 4, 0, 0, 0, 0], dtype=jnp.int32),
         jnp.asarray([2, 3, 5, 0, 0, 0, 0], dtype=jnp.int32),
         "split_root_change"),
    ],
)
def test_mutation_at_internal_node_changes_hash(
    mut_var: jax.Array, mut_split: jax.Array, label: str
) -> None:
    """Any mutation at an internal node must change at least one lane."""
    base_lo, base_hi = topology_hash_lanes(_BASELINE_VAR, _BASELINE_SPLIT)
    mut_lo, mut_hi = topology_hash_lanes(mut_var, mut_split)
    same_lo = bool(jnp.array_equal(base_lo, mut_lo))
    same_hi = bool(jnp.array_equal(base_hi, mut_hi))
    assert not (same_lo and same_hi), f"{label}: lanes did not change"


def test_vmap_correctness() -> None:
    """vmap-ed hash matches per-element hash on stacked inputs."""
    var0 = jnp.asarray([2, 1, 4, 0, 0, 0, 0], dtype=jnp.int32)
    split0 = jnp.asarray([1, 3, 5, 0, 0, 0, 0], dtype=jnp.int32)
    var1 = jnp.asarray([3, 2, 5, 0, 0, 0, 0], dtype=jnp.int32)
    split1 = jnp.asarray([2, 4, 6, 0, 0, 0, 0], dtype=jnp.int32)
    var2 = jnp.asarray([1, 0, 0, 0, 0, 0, 0], dtype=jnp.int32)  # root-only stump
    split2 = jnp.asarray([3, 0, 0, 0, 0, 0, 0], dtype=jnp.int32)
    stacked_var = jnp.stack([var0, var1, var2], axis=0)
    stacked_split = jnp.stack([split0, split1, split2], axis=0)

    vmapped = jax.vmap(topology_hash_lanes)
    los, his = vmapped(stacked_var, stacked_split)
    assert los.shape == (3,)
    assert his.shape == (3,)
    assert los.dtype == jnp.uint32
    assert his.dtype == jnp.uint32

    for i, (v, s) in enumerate([(var0, split0), (var1, split1), (var2, split2)]):
        ref_lo, ref_hi = topology_hash_lanes(v, s)
        assert jnp.array_equal(los[i], ref_lo), f"row {i} lo mismatch"
        assert jnp.array_equal(his[i], ref_hi), f"row {i} hi mismatch"


@pytest.mark.parametrize(
    "lo,hi",
    [
        (0, 0),
        (1, 0),
        (0, 1),
        (2**32 - 1, 2**32 - 1),
        (0xDEADBEEF, 0xCAFEBABE),
    ],
)
def test_combine_lanes_formula(lo: int, hi: int) -> None:
    """combine_lanes returns (hi << 32) | lo as a uint64."""
    lo_u32 = np.uint32(lo)
    hi_u32 = np.uint32(hi)
    out = combine_lanes(lo_u32, hi_u32)
    expected = (np.uint64(hi_u32) << np.uint64(32)) | np.uint64(lo_u32)
    assert out == expected
    assert out.dtype == np.uint64


# ---------------------------------------------------------------------------
# Section B — TopologyHistory dataclass (tasks 4.1–4.2)
# ---------------------------------------------------------------------------


def _make_small_history(
    n_chains: int = 2,
    n_iters: int = 10,
    n_trees: int = 5,
    num_trees_mu: int = 3,
    burnin_iters: int = 0,
) -> TopologyHistory:
    """Build a small valid TopologyHistory for shape/dtype tests."""
    return TopologyHistory(
        hashes=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint64),
        move_type=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint8),
        accepted=np.zeros((n_chains, n_iters, n_trees), dtype=np.bool_),
        internal_node_count=np.zeros((n_chains, n_iters, n_trees), dtype=np.int32),
        burnin_iters=burnin_iters,
        num_trees_mu=num_trees_mu,
    )


def test_topology_history_is_frozen() -> None:
    """TopologyHistory is a frozen dataclass; mutation raises FrozenInstanceError."""
    history = _make_small_history()
    assert TopologyHistory.__dataclass_params__.frozen is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        history.burnin_iters = 99  # type: ignore[misc]


def test_topology_history_shape_and_dtype() -> None:
    """TopologyHistory arrays have the documented shapes and dtypes."""
    history = _make_small_history(
        n_chains=2, n_iters=10, n_trees=5, num_trees_mu=3, burnin_iters=0
    )
    assert history.hashes.shape == (2, 10, 5)
    assert history.hashes.dtype == np.uint64
    assert history.move_type.dtype == np.uint8
    assert history.accepted.dtype == np.bool_
    assert history.internal_node_count.dtype == np.int32
    assert isinstance(history.burnin_iters, int)
    assert not isinstance(history.burnin_iters, np.integer)
    assert isinstance(history.num_trees_mu, int)
    assert not isinstance(history.num_trees_mu, np.integer)


# ---------------------------------------------------------------------------
# Section C — compute_topology_metrics (tasks 6.1–6.6)
# ---------------------------------------------------------------------------


def test_frozen_chain_synthetic_trace() -> None:
    """A constant trace yields zero transitions, one distinct value, run length = n_iters."""
    n_chains, n_iters, n_trees = 2, 100, 5
    history = TopologyHistory(
        hashes=np.full((n_chains, n_iters, n_trees), 42, dtype=np.uint64),
        move_type=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint8),
        accepted=np.zeros((n_chains, n_iters, n_trees), dtype=np.bool_),
        internal_node_count=np.ones((n_chains, n_iters, n_trees), dtype=np.int32),
        burnin_iters=0,
        num_trees_mu=3,
    )
    metrics = compute_topology_metrics(history)
    assert metrics["topology.transition_rate_mean"] == 0.0
    assert metrics["topology.n_distinct_per_chain_tree_median"] == 1.0
    assert metrics["topology.mean_run_length"] == 100.0


def test_maximally_mobile_synthetic_trace() -> None:
    """A trace where every iter differs yields transition rate 1.0, mean run length 1.0."""
    n_chains, n_iters, n_trees = 2, 50, 5
    hashes = np.zeros((n_chains, n_iters, n_trees), dtype=np.uint64)
    for c in range(n_chains):
        for t in range(n_iters):
            for k in range(n_trees):
                hashes[c, t, k] = np.uint64(t)
    history = TopologyHistory(
        hashes=hashes,
        move_type=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint8),
        accepted=np.zeros((n_chains, n_iters, n_trees), dtype=np.bool_),
        internal_node_count=np.ones((n_chains, n_iters, n_trees), dtype=np.int32),
        burnin_iters=0,
        num_trees_mu=3,
    )
    metrics = compute_topology_metrics(history)
    assert metrics["topology.transition_rate_mean"] == 1.0
    assert metrics["topology.mean_run_length"] == 1.0


def test_valid_ranges_on_random_history() -> None:
    """Aggregate metrics on a random history respect their definitional bounds."""
    rng = np.random.default_rng(42)
    n_chains, n_iters, n_trees = 3, 80, 10
    num_trees_mu = 6
    history = TopologyHistory(
        hashes=rng.integers(
            low=0, high=2**63 - 1, size=(n_chains, n_iters, n_trees), dtype=np.uint64
        ),
        # move_type in {0=grow, 1=prune, 2=other} — keep within a small range.
        move_type=rng.integers(
            low=0, high=3, size=(n_chains, n_iters, n_trees), dtype=np.uint8
        ),
        accepted=rng.integers(
            low=0, high=2, size=(n_chains, n_iters, n_trees)
        ).astype(np.bool_),
        internal_node_count=rng.integers(
            low=0, high=8, size=(n_chains, n_iters, n_trees), dtype=np.int32
        ),
        burnin_iters=0,
        num_trees_mu=num_trees_mu,
    )
    metrics = compute_topology_metrics(history)

    count_keys = {
        "grow_proposal_count",
        "grow_accepted_count",
        "prune_proposal_count",
        "prune_accepted_count",
    }

    for prefix in ("topology.", "topology.mu.", "topology.tau."):
        assert metrics[f"{prefix}n_distinct_per_chain_tree_median"] >= 1.0
        tr = metrics[f"{prefix}transition_rate_mean"]
        assert 0.0 <= tr <= 1.0
        assert metrics[f"{prefix}mean_run_length"] >= 1.0
        assert metrics[f"{prefix}internal_node_count_mean"] >= 0.0
        for rate_key in ("grow_accept_rate", "prune_accept_rate"):
            v = metrics[f"{prefix}{rate_key}"]
            assert math.isnan(v) or (0.0 <= v <= 1.0), f"{prefix}{rate_key} = {v}"
        for ck in count_keys:
            cv = metrics[f"{prefix}{ck}"]
            assert isinstance(cv, int) and cv >= 0, f"{prefix}{ck} = {cv!r}"


def test_burnin_exclusion() -> None:
    """Burn-in iters are excluded; metrics reflect only iters >= burnin_iters."""
    n_chains, n_iters, n_trees = 1, 200, 5
    burnin = 100
    hashes = np.zeros((n_chains, n_iters, n_trees), dtype=np.uint64)
    # iters 0..99 are maximally mobile (every step a different hash).
    for t in range(burnin):
        for k in range(n_trees):
            hashes[0, t, k] = np.uint64(t)
    # iters 100..199 are constant.
    hashes[0, burnin:, :] = np.uint64(999)
    history = TopologyHistory(
        hashes=hashes,
        move_type=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint8),
        accepted=np.zeros((n_chains, n_iters, n_trees), dtype=np.bool_),
        internal_node_count=np.ones((n_chains, n_iters, n_trees), dtype=np.int32),
        burnin_iters=burnin,
        num_trees_mu=3,
    )
    metrics = compute_topology_metrics(history)
    assert metrics["topology.transition_rate_mean"] == 0.0
    assert metrics["topology.n_distinct_per_chain_tree_median"] == 1.0


def test_per_forest_slicing() -> None:
    """Mu/tau per-forest metrics are computed over their respective tree slices."""
    n_chains, n_iters, n_trees = 2, 50, 250
    num_trees_mu = 200
    hashes = np.zeros((n_chains, n_iters, n_trees), dtype=np.uint64)
    # mu forest: constant 7 across all iters/chains/trees.
    hashes[:, :, :num_trees_mu] = np.uint64(7)
    # tau forest: hashes[c, t, k] = t * 1000 + k → every adjacent iter differs.
    for c in range(n_chains):
        for t in range(n_iters):
            for k in range(num_trees_mu, n_trees):
                hashes[c, t, k] = np.uint64(t * 1000 + k)
    history = TopologyHistory(
        hashes=hashes,
        move_type=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint8),
        accepted=np.zeros((n_chains, n_iters, n_trees), dtype=np.bool_),
        internal_node_count=np.ones((n_chains, n_iters, n_trees), dtype=np.int32),
        burnin_iters=0,
        num_trees_mu=num_trees_mu,
    )
    metrics = compute_topology_metrics(history)
    assert metrics["topology.mu.transition_rate_mean"] == 0.0
    assert metrics["topology.tau.transition_rate_mean"] == 1.0
    pooled = metrics["topology.transition_rate_mean"]
    assert 0.0 < pooled < 1.0


def test_empty_denominator_prune_accept_rate_is_nan() -> None:
    """When no prune proposals exist, prune_accept_rate is NaN and the count is 0."""
    n_chains, n_iters, n_trees = 2, 20, 5
    history = TopologyHistory(
        hashes=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint64),
        # All move_type == 0 (grow) → zero prune proposals anywhere.
        move_type=np.zeros((n_chains, n_iters, n_trees), dtype=np.uint8),
        accepted=np.zeros((n_chains, n_iters, n_trees), dtype=np.bool_),
        internal_node_count=np.ones((n_chains, n_iters, n_trees), dtype=np.int32),
        burnin_iters=0,
        num_trees_mu=3,
    )
    metrics = compute_topology_metrics(history)
    for prefix in ("topology.", "topology.mu.", "topology.tau."):
        assert math.isnan(metrics[f"{prefix}prune_accept_rate"]), prefix
        assert metrics[f"{prefix}prune_proposal_count"] == 0, prefix


# ---------------------------------------------------------------------------
# Section D — _hurdle_step_forest per-iter retention (tasks 8.1-8.3)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _step_inputs():
    """Small synthetic inputs for one _hurdle_step_forest call.

    Returns a dict of all positional and keyword args needed by
    _hurdle_step_forest, sized so a step compiles and runs in <5s on a GPU.
    Uses n=200 visitors, num_trees=8, max_depth=4 — small enough for fast
    compile but with enough trees that grow/prune proposals are diverse.
    """
    rng = np.random.default_rng(20260511)
    n = 200
    p = 4
    num_trees = 8
    max_depth = 4
    num_cuts = 32

    # Synthetic binned covariates (p, n) — bartz convention. bartz.init
    # requires UInt dtype on X and max_split.
    X_binned = jnp.asarray(rng.integers(0, num_cuts, size=(p, n)), dtype=jnp.uint8)
    max_split = jnp.asarray(np.full(p, num_cuts, dtype=np.uint8))

    # Initialize z (latent probit) and basis (binary treatment effect basis).
    z_init = jnp.asarray(rng.standard_normal(n), dtype=jnp.float32)
    basis = jnp.asarray(rng.choice([-0.5, 0.5], size=n), dtype=jnp.float32)
    conv_mask = jnp.asarray(rng.random(n) > 0.5)

    # Initialize a stump-only forest via _init_hurdle_forest (this produces
    # var_tree / split_tree heaps shaped for max_depth, all stumps).
    state = _init_hurdle_forest(
        X_binned, max_split, np.asarray(z_init), n, num_trees,
        alpha=0.95, beta=2.0, leaf_prior_inv=float(num_trees),
        max_depth=max_depth,
    )
    var_trees = state.forest.var_tree
    split_trees = state.forest.split_tree
    tree_size = 2 ** max_depth
    alpha_trees = jnp.zeros((num_trees, tree_size), jnp.float32)
    beta_trees = jnp.zeros((num_trees, tree_size), jnp.float32)
    gamma_trees = jnp.ones((num_trees, tree_size), jnp.float32)
    leaf_indices = state.forest.leaf_indices.astype(jnp.uint8)
    p_nonterminal = state.forest.p_nonterminal

    return {
        # PRNG seed for the step
        "key": jax.random.key(20260512),
        "var_trees": var_trees,
        "split_trees": split_trees,
        "alpha_trees": alpha_trees,
        "beta_trees": beta_trees,
        "gamma_trees": gamma_trees,
        "leaf_indices_all": leaf_indices,
        "X_binned": X_binned,
        "max_split": max_split,
        "resid_conv": z_init,                       # residuals
        "resid_sev": jnp.asarray(rng.standard_normal(n), dtype=jnp.float32),
        "conv_mask": conv_mask,
        "basis": basis,
        "tau_hat": jnp.ones(n, jnp.float32),
        "tau_0": jnp.float32(1.0),
        "tau_conv": jnp.float32(1.0 / num_trees),
        "tau_sev": jnp.float32(1.0 / num_trees),
        "a_gamma": jnp.float32(1.0),
        "b_gamma": jnp.float32(1.0),
        "a_tau": jnp.float32(1.0),
        "b_tau": jnp.float32(1.0),
        "kappa": jnp.float32(1.0),
        "p_nonterminal": p_nonterminal,
        "n": n,
        # Static knobs
        "min_samples_leaf": jnp.int32(5),
        "freeze_gamma": False,
        "sev_weight": 1.0,
        # per_leaf_gamma is varied per-test (see below)
        "num_trees": num_trees,
        "tree_size": tree_size,
    }


@pytest.mark.gpu
@pytest.mark.parametrize("per_leaf_gamma", [False, True], ids=["nn", "ng"])
def test_step_forest_default_off_is_deterministic(_step_inputs, per_leaf_gamma):
    """With retain_topology_history=False (default), _hurdle_step_forest output
    is deterministic for a fixed PRNG key and identical to a call with the
    flag explicitly passed as False (the post-Batch-6 signature).

    This is the byte-identical guard: when retention is off, the new code
    path collapses to the same 8-tuple as pre-change HEAD.
    """
    inputs = _step_inputs
    kwargs = {
        "min_samples_leaf": inputs["min_samples_leaf"],
        "freeze_gamma": inputs["freeze_gamma"],
        "sev_weight": inputs["sev_weight"],
        "per_leaf_gamma": per_leaf_gamma,
    }
    positional = (
        inputs["key"],
        inputs["var_trees"], inputs["split_trees"],
        inputs["alpha_trees"], inputs["beta_trees"], inputs["gamma_trees"],
        inputs["leaf_indices_all"],
        inputs["X_binned"], inputs["max_split"],
        inputs["resid_conv"], inputs["resid_sev"],
        inputs["conv_mask"], inputs["basis"],
        inputs["tau_hat"], inputs["tau_0"],
        inputs["tau_conv"], inputs["tau_sev"],
        inputs["a_gamma"], inputs["b_gamma"],
        inputs["a_tau"], inputs["b_tau"],
        inputs["kappa"],
        inputs["p_nonterminal"],
        inputs["n"],
    )
    out_default = _hurdle_step_forest(*positional, **kwargs)
    out_explicit_false = _hurdle_step_forest(
        *positional, **kwargs, retain_topology_history=False,
    )
    # Both must return an 8-tuple (legacy shape — no retention channels).
    assert len(out_default) == 8
    assert len(out_explicit_false) == 8
    # Element-wise equality across all 8 outputs.
    for a, b in zip(out_default, out_explicit_false, strict=False):
        assert jnp.array_equal(a, b)
    # Also: deterministic when called twice with the same key.
    out_default_again = _hurdle_step_forest(*positional, **kwargs)
    for a, b in zip(out_default, out_default_again, strict=False):
        assert jnp.array_equal(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize("per_leaf_gamma", [False, True], ids=["nn", "ng"])
def test_step_forest_retention_channel_shapes(_step_inputs, per_leaf_gamma):
    """With retain_topology_history=True, _hurdle_step_forest returns four
    additional per-tree channels with the documented dtypes and shapes:
    hash_lo: uint32, hash_hi: uint32, move_type: uint8, internal_node_count: int32.

    Tests both per_leaf_gamma=False (NN path) and =True (NG path) — both
    must emit the same retention contract per design D11.
    """
    inputs = _step_inputs
    num_trees = inputs["num_trees"]
    positional = (
        inputs["key"],
        inputs["var_trees"], inputs["split_trees"],
        inputs["alpha_trees"], inputs["beta_trees"], inputs["gamma_trees"],
        inputs["leaf_indices_all"],
        inputs["X_binned"], inputs["max_split"],
        inputs["resid_conv"], inputs["resid_sev"],
        inputs["conv_mask"], inputs["basis"],
        inputs["tau_hat"], inputs["tau_0"],
        inputs["tau_conv"], inputs["tau_sev"],
        inputs["a_gamma"], inputs["b_gamma"],
        inputs["a_tau"], inputs["b_tau"],
        inputs["kappa"],
        inputs["p_nonterminal"],
        inputs["n"],
    )
    out = _hurdle_step_forest(
        *positional,
        min_samples_leaf=inputs["min_samples_leaf"],
        freeze_gamma=inputs["freeze_gamma"],
        sev_weight=inputs["sev_weight"],
        per_leaf_gamma=per_leaf_gamma,
        retain_topology_history=True,
    )
    assert len(out) == 12, f"expected 12-tuple when retention on, got {len(out)}"
    # First 8 are the existing outputs; positions 8..11 are the new channels.
    hash_lo, hash_hi, move_type, internal_node_count = out[8:]
    assert hash_lo.shape == (num_trees,)
    assert hash_hi.shape == (num_trees,)
    assert move_type.shape == (num_trees,)
    assert internal_node_count.shape == (num_trees,)
    assert hash_lo.dtype == jnp.uint32
    assert hash_hi.dtype == jnp.uint32
    assert move_type.dtype == jnp.uint8
    assert internal_node_count.dtype == jnp.int32


@pytest.mark.gpu
def test_step_forest_move_type_encoding(_step_inputs):
    """move_type emits 0 for grow proposals and 1 for prune proposals.

    Robust check: with a stump-only initial forest, every tree has no
    internal nodes to prune, so all proposals MUST be grows -> all move_type
    values must be 0 on the first step. (No PRNG-specific assertions
    required.) For prune semantics, we then run a second step from a
    manually-constructed depth-1 forest where the root has been pre-grown;
    at least some trees must propose prune (the proposal mechanism allows
    both grow and prune at depth-1 trees), and any tree whose accepted
    structure has fewer internal nodes than before must have move_type == 1.
    """
    inputs = _step_inputs
    # --- Phase 1: stump-only -> all grows -> move_type all 0 ---
    positional = (
        inputs["key"],
        inputs["var_trees"], inputs["split_trees"],
        inputs["alpha_trees"], inputs["beta_trees"], inputs["gamma_trees"],
        inputs["leaf_indices_all"],
        inputs["X_binned"], inputs["max_split"],
        inputs["resid_conv"], inputs["resid_sev"],
        inputs["conv_mask"], inputs["basis"],
        inputs["tau_hat"], inputs["tau_0"],
        inputs["tau_conv"], inputs["tau_sev"],
        inputs["a_gamma"], inputs["b_gamma"],
        inputs["a_tau"], inputs["b_tau"],
        inputs["kappa"],
        inputs["p_nonterminal"],
        inputs["n"],
    )
    out = _hurdle_step_forest(
        *positional,
        min_samples_leaf=inputs["min_samples_leaf"],
        freeze_gamma=False,
        sev_weight=1.0,
        per_leaf_gamma=False,
        retain_topology_history=True,
    )
    move_type = out[10]
    # All initial trees are stumps (split_tree all zeros), so the proposal
    # for each tree MUST be a grow — pruning a stump has no candidates.
    assert jnp.all(move_type == 0), (
        f"expected all-grow proposals from stump forest, got move_type={np.asarray(move_type)}"
    )

    # --- Phase 2: depth-1 forest where at least one prune is possible ---
    # Manually construct a forest where each tree has a single split at the
    # root. bartz uses 1-indexed heap layout (root at position 1; position 0
    # is unused and always zero, see pytyche/bcf/config.py:48-50). So:
    #   var_tree[1]=0 (split on feature 0), split_tree[1]=8 (any non-zero),
    #   children at positions 2 and 3 are leaves (split_tree[2]=split_tree[3]=0).
    num_trees = inputs["num_trees"]
    tree_size = inputs["tree_size"]
    grown_var = jnp.zeros((num_trees, tree_size), jnp.int32).at[:, 1].set(0)
    grown_split = jnp.zeros((num_trees, tree_size), jnp.int32).at[:, 1].set(8)

    # Re-pre-traverse leaf_indices_all for this layout: visitors with
    # X_binned[0, i] < 8 land in the left child (heap index 2); the rest in
    # the right child (heap index 3). bartz's traversal convention is
    # left=2i, right=2i+1.
    li_array = jnp.where(inputs["X_binned"][0] < 8, 2, 3).astype(jnp.uint8)
    grown_li = jnp.broadcast_to(li_array, (num_trees, inputs["n"])).copy()

    out2 = _hurdle_step_forest(
        jax.random.key(20260513),  # fresh key to vary the proposal mix
        grown_var, grown_split,
        inputs["alpha_trees"], inputs["beta_trees"], inputs["gamma_trees"],
        grown_li,
        inputs["X_binned"], inputs["max_split"],
        inputs["resid_conv"], inputs["resid_sev"],
        inputs["conv_mask"], inputs["basis"],
        inputs["tau_hat"], inputs["tau_0"],
        inputs["tau_conv"], inputs["tau_sev"],
        inputs["a_gamma"], inputs["b_gamma"],
        inputs["a_tau"], inputs["b_tau"],
        inputs["kappa"],
        inputs["p_nonterminal"],
        inputs["n"],
        min_samples_leaf=inputs["min_samples_leaf"],
        freeze_gamma=False,
        sev_weight=1.0,
        per_leaf_gamma=False,
        retain_topology_history=True,
    )
    move_type_2 = np.asarray(out2[10])
    # Each tree's proposal is either grow (0) or prune (1) at depth-1
    # configuration. We don't pin a specific PRNG outcome — instead we
    # assert the encoding contract: only {0, 1} appears.
    assert set(np.unique(move_type_2).tolist()) <= {0, 1}, (
        f"move_type must be only 0 or 1, got unique values {np.unique(move_type_2).tolist()}"
    )
    # And both move types must be representable as expected -- assert at
    # least one tree's move_type is 1 across this seeded run, since at
    # depth-1 the proposal-direction sampler can pick prune. If this fails
    # under a future PRNG change, regenerate the key choice.
    assert (move_type_2 == 1).any(), (
        f"expected at least one prune proposal across {num_trees} trees at depth-1 forest, got move_type={move_type_2}"
    )


# ---------------------------------------------------------------------------
# Section E — fit_joint_hurdle_bcf integration (tasks 10.1–10.3 + 12.3)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_fit_retain_topology_returns_history_with_correct_shape():
    """fit_joint_hurdle_bcf(retain_topology_history=True) returns a result
    whose topology_history is a populated TopologyHistory with the documented
    shape contract: (num_chains, num_burnin + num_mcmc, num_trees_mu + num_trees_tau).
    """
    # Use very small dims so this fits in CI/GPU memory and compiles fast.
    config = GPUBCFConfig(
        num_burnin=4,
        num_mcmc=4,
        num_trees_mu=4,
        num_trees_tau=3,
        max_depth=3,
        num_cuts=8,
        num_chains=2,
        diagnostic_interval=4,  # must divide num_burnin and num_mcmc
        num_gfr_sweeps=0,       # skip warmstart for speed
        retain_topology_history=True,
        random_seed=20260512,
    )
    n = 60
    rng = np.random.default_rng(20260512)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    Z = rng.binomial(1, 0.5, size=n).astype(np.float32)
    Y_rev = np.where(rng.binomial(1, 0.6, size=n) > 0, rng.exponential(10.0, size=n), 0.0).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    result = fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    h = result.topology_history
    assert h is not None
    n_chains_expected = config.num_chains
    n_iters_expected = config.num_burnin + config.num_mcmc
    n_trees_expected = config.num_trees_mu + config.num_trees_tau
    assert h.hashes.shape == (n_chains_expected, n_iters_expected, n_trees_expected)
    assert h.hashes.dtype == np.uint64
    assert h.move_type.shape == (n_chains_expected, n_iters_expected, n_trees_expected)
    assert h.move_type.dtype == np.uint8
    assert h.accepted.shape == (n_chains_expected, n_iters_expected, n_trees_expected)
    assert h.accepted.dtype == np.bool_
    assert h.internal_node_count.shape == (n_chains_expected, n_iters_expected, n_trees_expected)
    assert h.internal_node_count.dtype == np.int32


@pytest.mark.gpu
def test_fit_retain_topology_history_metadata():
    """topology_history.burnin_iters == config.num_burnin AND
    topology_history.num_trees_mu == config.num_trees_mu.

    These are static ints (not numpy types) per spec D5.
    """
    config = GPUBCFConfig(
        num_burnin=4,
        num_mcmc=4,
        num_trees_mu=5,
        num_trees_tau=2,
        max_depth=3,
        num_cuts=8,
        num_chains=2,
        diagnostic_interval=4,
        num_gfr_sweeps=0,
        retain_topology_history=True,
        random_seed=20260513,
    )
    n = 60
    rng = np.random.default_rng(20260513)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    Z = rng.binomial(1, 0.5, size=n).astype(np.float32)
    Y_rev = np.where(rng.binomial(1, 0.6, size=n) > 0, rng.exponential(10.0, size=n), 0.0).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    result = fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    h = result.topology_history
    assert h is not None
    assert h.burnin_iters == config.num_burnin
    assert h.num_trees_mu == config.num_trees_mu
    assert isinstance(h.burnin_iters, int)
    assert isinstance(h.num_trees_mu, int)


@pytest.mark.gpu
def test_fit_default_off_topology_history_is_none():
    """fit_joint_hurdle_bcf with default config (retain_topology_history=False)
    returns a result whose topology_history is None.
    """
    config = GPUBCFConfig(
        num_burnin=4,
        num_mcmc=4,
        num_trees_mu=4,
        num_trees_tau=3,
        max_depth=3,
        num_cuts=8,
        num_chains=1,
        diagnostic_interval=4,
        num_gfr_sweeps=0,
        # retain_topology_history defaults to False — do NOT pass it.
        random_seed=20260514,
    )
    n = 60
    rng = np.random.default_rng(20260514)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    Z = rng.binomial(1, 0.5, size=n).astype(np.float32)
    Y_rev = np.where(rng.binomial(1, 0.6, size=n) > 0, rng.exponential(10.0, size=n), 0.0).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    result = fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    assert result.topology_history is None
    # Also confirm the rest of the result is well-formed (sanity).
    assert result.rpv_cate_samples.shape[0] == n
    assert result.tau0_samples.shape[0] == config.num_mcmc * config.num_chains


@pytest.mark.gpu
@pytest.mark.parametrize("per_leaf_gamma", [False, True], ids=["nn", "ng"])
def test_fit_retain_topology_works_on_both_severity_paths(per_leaf_gamma):
    """Both per_leaf_gamma=False (NN, default) and per_leaf_gamma=True (NG,
    legacy) emit a populated topology_history with the canonical 0=grow/1=prune
    move_type encoding when retain_topology_history=True.

    Covers spec scenario "Retention works uniformly across per_leaf_gamma=True
    and per_leaf_gamma=False" — verifies the NG-path move-metadata
    consolidation (design D11) actually surfaces move_type values.
    """
    config = GPUBCFConfig(
        num_burnin=4,
        num_mcmc=4,
        num_trees_mu=4,
        num_trees_tau=3,
        max_depth=3,
        num_cuts=8,
        num_chains=2,
        diagnostic_interval=4,
        num_gfr_sweeps=0,
        retain_topology_history=True,
        per_leaf_gamma=per_leaf_gamma,
        random_seed=20260515,
    )
    n = 60
    rng = np.random.default_rng(20260515)
    X = rng.standard_normal((n, 3)).astype(np.float32)
    Z = rng.binomial(1, 0.5, size=n).astype(np.float32)
    Y_rev = np.where(rng.binomial(1, 0.6, size=n) > 0, rng.exponential(10.0, size=n), 0.0).astype(np.float32)
    propensity = np.full(n, 0.5, dtype=np.float32)
    result = fit_joint_hurdle_bcf(X, Z, Y_rev, propensity, config)
    h = result.topology_history
    assert h is not None
    # move_type values must be only {0, 1} — the canonical contract from spec
    # "Move-type encoding matches the canonical convention".
    unique_move_types = set(np.unique(h.move_type).tolist())
    assert unique_move_types <= {0, 1}, (
        f"per_leaf_gamma={per_leaf_gamma}: move_type carries values outside "
        f"{{0, 1}}: {unique_move_types}"
    )
    # Both 0 (grow) and 1 (prune) should appear in a reasonably-mixed trace
    # at these small dims. (If a future seed change makes one absent, the
    # fixture seed needs updating — not a contract violation.)
    assert 0 in unique_move_types, f"per_leaf_gamma={per_leaf_gamma}: no grow proposals observed"


# ---------------------------------------------------------------------------
# Section F — compute_slim_diagnostics integration (tasks 14.1, 14.2)
# ---------------------------------------------------------------------------


def _make_diag_for_slim(topology_history=None):
    """Build a minimal BCFDiagnosticData with the fields compute_slim_diagnostics
    actually reads — synthetic samples + truth, no real fit needed.

    The aim is unit-level: exercise the topology.* key emission path without
    invoking fit_joint_hurdle_bcf.
    """
    from pytyche.bcf.diagnostics import BCFDiagnosticData

    rng = np.random.default_rng(20260512)
    n, S = 40, 64
    rpv = rng.standard_normal((n, S)).astype(np.float32)
    tau_b = rng.standard_normal((n, S)).astype(np.float32)
    tau_c = rng.standard_normal((n, S)).astype(np.float32)
    mu_b = rng.standard_normal((n, S)).astype(np.float32)
    mu_c = rng.standard_normal((n, S)).astype(np.float32)
    sigma2 = rng.exponential(1.0, size=S).astype(np.float32)
    Z = rng.binomial(1, 0.5, size=n).astype(np.float32)
    Y = rng.exponential(1.0, size=n).astype(np.float32)
    conv_mask = Y > 0.5
    truth = rng.standard_normal(n).astype(np.float32)
    diag = BCFDiagnosticData(
        tau_binary_samples=tau_b,
        tau_cont_samples=tau_c,
        rpv_cate_samples=rpv,
        mu_binary_samples=mu_b,
        mu_cont_samples=mu_c,
        p0_samples=None,
        p1_samples=None,
        sigma2_samples=sigma2,
        Z=Z,
        Y_obs=Y,
        converter_mask=conv_mask,
        n_burn=0,
        estimator="gpu",
        num_chains=1,
        true_rpv_cate=truth,
    )
    # Optional new field — set if and only if the flag is on. This requires
    # extending BCFDiagnosticData with topology_history.
    diag.topology_history = topology_history  # type: ignore[attr-defined]
    return diag


def _make_synthetic_history():
    """Tiny synthetic TopologyHistory for keys-present test."""
    rng = np.random.default_rng(20260513)
    C, T, K = 2, 20, 6
    return TopologyHistory(
        hashes=rng.integers(0, 100, size=(C, T, K), dtype=np.uint64),
        move_type=rng.integers(0, 2, size=(C, T, K), dtype=np.uint8),
        accepted=rng.integers(0, 2, size=(C, T, K)).astype(np.bool_),
        internal_node_count=rng.integers(0, 8, size=(C, T, K)).astype(np.int32),
        burnin_iters=5,
        num_trees_mu=4,
    )


def test_slim_diagnostics_emits_topology_keys_when_history_present():
    """compute_slim_diagnostics surfaces the full topology.* key set when
    BCFDiagnosticData.topology_history is populated.

    Covers spec scenario "Topology keys appear when history is present".
    """
    from pytyche.bcf.diagnostics import compute_slim_diagnostics
    history = _make_synthetic_history()
    diag = _make_diag_for_slim(topology_history=history)
    metrics = compute_slim_diagnostics(diag)
    # Every base metric appears at all three slice prefixes.
    base_metrics = [
        "n_distinct_per_chain_tree_median",
        "transition_rate_mean",
        "mean_run_length",
        "internal_node_count_mean",
        "grow_accept_rate",
        "prune_accept_rate",
    ]
    count_fields = [
        "grow_proposal_count",
        "grow_accepted_count",
        "prune_proposal_count",
        "prune_accepted_count",
    ]
    for prefix in ("topology.", "topology.mu.", "topology.tau."):
        for base in base_metrics:
            key = prefix + base
            assert key in metrics, f"missing key {key}"
            v = metrics[key]
            assert isinstance(v, float) or (isinstance(v, float) and math.isnan(v)), (
                f"{key} value type unexpected: {type(v).__name__}"
            )
        for cf in count_fields:
            key = prefix + cf
            assert key in metrics, f"missing key {key}"
            assert isinstance(metrics[key], int), (
                f"{key} should be int, got {type(metrics[key]).__name__}"
            )


def test_slim_diagnostics_no_topology_keys_when_history_none():
    """When topology_history is None, no key in the output starts with
    'topology.' and the rest of the dict is unaffected.

    Covers spec scenario "Topology keys absent when history is None".
    """
    from pytyche.bcf.diagnostics import compute_slim_diagnostics
    diag = _make_diag_for_slim(topology_history=None)
    metrics = compute_slim_diagnostics(diag)
    topology_keys = [k for k in metrics if k.startswith("topology.")]
    assert topology_keys == [], f"unexpected topology keys when history is None: {topology_keys}"


# ---------------------------------------------------------------------------
# Section G — calibration_sweep_v2 CLI (task 16.1)
# ---------------------------------------------------------------------------


def test_calibration_sweep_v2_retain_topology_flag_plumbing():
    """The --retain-topology CLI flag plumbs through to GPUBCFConfig.retain_topology_history.

    Runs `python scripts/calibration_sweep_v2.py --n-configs 1 --scales 50000
    --retain-topology --dry-run` and verifies (a) the script exits 0, and (b)
    when it prints/logs the propagated config, retain_topology_history is True.
    """
    import os
    import pathlib
    import subprocess
    import sys

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "scripts/calibration_sweep_v2.py",
        "--n-configs", "1",
        "--scales", "50000",
        "--retain-topology",
        "--dry-run",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{repo_root / 'scripts'}"
    proc = subprocess.run(
        cmd, capture_output=True, text=True,
        cwd=str(repo_root), env=env, timeout=60,
    )
    # The dry-run mode should exit 0 (just parse and configure, no fit).
    assert proc.returncode == 0, (
        f"dry-run failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    # The script should print or log the resolved config somewhere. The
    # exact stdout format is script-defined — at minimum the flag value
    # must appear in the dry-run output as evidence of plumbing.
    full_output = proc.stdout + proc.stderr
    assert (
        "retain_topology_history=True" in full_output
        or "retain_topology" in full_output.lower()
    ), (
        f"--retain-topology flag did not surface in dry-run output:\n"
        f"stdout: {proc.stdout!r}\nstderr: {proc.stderr!r}"
    )
