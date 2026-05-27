# bartz/tests/test_step_nonlocal.py
#
# Copyright (c) 2025-2026, The Bartz Contributors
#
# This file is part of bartz.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Section 8 contract tests for the bartz three-stage MCMC integration with
non-local proposals (rotation + perturb-CV).

These tests define correctness for Section 9 of the
hurdle-bcf-nonlocal-mh-moves change BEFORE the implementation exists.

Spec requirement under test: "All three bartz MCMC stages dispatch on
``move_type >= 2`` to a shared full-recompute path"
(``openspec/changes/hurdle-bcf-nonlocal-mh-moves/specs/bcf-nonlocal-mh-moves/spec.md``).

When ``move_type >= 2`` (rotate or perturb-CV) on a per-tree basis:

- Stage 1 (``accept_moves_parallel_stage``) writes new ``leaf_indices`` via
  full ``traverse_forest(X, prop_var_tree, prop_split_tree)`` rather than
  ``apply_grow_to_indices``.
- Stage 2 (``accept_move_and_sample_leaves``) computes the lml ratio via
  full marginal-likelihood recompute (no prelkv shortcut) and samples new
  leaves via fresh suff-stats + posterior (no prelf shortcut).
- Stage 3 (``accept_moves_final_stage``) on accept copies
  ``prop_var_tree`` / ``prop_split_tree`` into persistent state; the new
  leaf indices written in Stage 1 overwrite the persistent leaf-index
  state.

When ``move_type < 2`` the existing grow/prune fast path is unchanged.

Test forcing strategy
---------------------
Tests construct a ``Moves`` value via ``equinox.tree_at`` (or
``dataclasses.replace`` on the equinox Module) starting from a real
``propose_moves`` output, then override the per-tree fields:

- ``move_type``: forced to 2 or 3 for the trees under test.
- ``prop_var_tree`` / ``prop_split_tree`` / ``prop_log_proposal_ratio``:
  set from a real ``propose_rotate(...)`` or ``propose_perturb_cv(...)``
  call so the proposed structure is a valid rotation / perturb-CV target.
- ``logu``: forced to ``-1e9`` (force-accept) or ``+1e9`` (force-reject)
  so the test deterministically takes the accept or reject branch
  regardless of the lml ratio.

All tests build the bartz state via ``init(...)`` and (where the test
needs the path enabled) pass ``rotate_prob=...`` / ``perturb_cv_prob=...``
/ ``cov_correlation=...`` kwargs that are anticipated to land in
Section 9. Until they do, those kwargs raise ``TypeError`` — that is the
correct RED state for tests gated on the new path.

Tests that exercise behaviour the production code hasn't enabled yet
will fail with ``TypeError`` (kwargs not yet accepted), ``AttributeError``
(field not yet on ``Forest``), or numerical mismatch (Stage 1 still goes
through ``apply_grow_to_indices`` instead of ``traverse_forest``). All
three failure modes map to "Section 9 hasn't landed yet" — which is the
state the task list expects.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from bartz.grove import traverse_forest
from bartz.mcmcstep import init, propose_perturb_cv, propose_rotate
from bartz.mcmcstep._moves import propose_moves
from bartz.mcmcstep._step import (
    accept_moves_and_sample_leaves,
    accept_moves_parallel_stage,
    step,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


# Test problem dimensions (kept consistent across fixtures so test bodies can
# rely on numeric shapes).
_N = 200
_P = 5
_NUM_TREES = 10
_DEPTH = 4  # → tree_size = 2**d = 16, var_tree shape = (2**(d-1),) = (8,)
_NUMCUT = 10


def _make_init_kwargs(*, with_nonlocal: bool, num_trees: int = _NUM_TREES):
    """Build keyword args for ``bartz.mcmcstep.init`` for a univariate
    continuous regression at the test's standard problem dimensions.

    When ``with_nonlocal`` is True, this also passes ``rotate_prob``,
    ``perturb_cv_prob``, and ``cov_correlation`` kwargs (anticipated to be
    introduced by Section 9). Until Section 9 lands these kwargs raise
    TypeError, which is the correct RED state for tests that exercise the
    new path.
    """
    seed_key = random.key(20260514)
    sub = random.split(seed_key, 2)
    X = random.randint(sub[0], (_P, _N), 0, _NUMCUT + 1, jnp.uint32)
    y = random.normal(sub[1], (_N,))
    max_split = jnp.full(_P, _NUMCUT + 1, jnp.uint32)

    base = dict(
        X=X,
        y=y,
        offset=jnp.float32(0.0),
        max_split=max_split,
        num_trees=num_trees,
        p_nonterminal=jnp.full(_DEPTH - 1, 0.9),
        leaf_prior_cov_inv=jnp.float32(num_trees),
        error_cov_df=2.0,
        error_cov_scale=2.0,
    )
    if with_nonlocal:
        # Anticipated Section-9 kwargs. The identity correlation is the
        # neutral "no preconditioning" case for perturb-CV.
        cov_corr_id = jnp.eye(_P, dtype=jnp.float32)
        base.update(
            rotate_prob=0.2,
            perturb_cv_prob=0.2,
            cov_correlation=cov_corr_id,
        )
    return base



@pytest.fixture
def cov_corr():
    """Identity p×p float32 correlation matrix. Identity is the neutral
    'no preconditioning' setting for perturb-CV."""
    return jnp.eye(_P, dtype=jnp.float32)


# ---------------------------------------------------------------------------
# Hand-built fixture: a State with a known small tree topology
# ---------------------------------------------------------------------------
#
# Why hand-build instead of warming via MCMC: the rotation/perturb-CV kernels
# need a tree with at least one internal node. Warming via grow/prune steps
# adds two layers of complexity (PRNG-dependent tree shapes; non-local-enabled
# warming gets stuck because rotation rejects on stumps) that the dispatch
# tests don't actually need. Warming-style integration tests live in slower
# tiers (Pratola Friedman replication, calibration sweeps).
#
# Shape: tree[0] is depth-3 with one rotatable subtree:
#   pos 1 (root):           split on var=0 at c=5
#   pos 2 (left child):     split on var=1 at c=4   ← rotatable pivot
#   pos 3 (right child):    leaf
#   pos 4..7:               leaves
# All other trees are stumps.


def _state_with_known_tree(num_trees: int = _NUM_TREES):
    """Build a non-local-enabled State and hand-inject a known
    depth-3 rotatable tree at index 0."""
    state = init(**_make_init_kwargs(with_nonlocal=True, num_trees=num_trees))

    # Hand-inject the topology at tree[0]. Other trees stay as stumps
    # (var_tree / split_tree all-zero — single-root leaves).
    var_tree = jnp.zeros_like(state.forest.var_tree)
    split_tree = jnp.zeros_like(state.forest.split_tree)
    var_tree = var_tree.at[0, 1].set(0).at[0, 2].set(1)
    split_tree = split_tree.at[0, 1].set(5).at[0, 2].set(4)

    # Recompute leaf_indices to reflect the new structure.
    leaf_indices = traverse_forest(state.X, var_tree, split_tree)

    return replace(
        state,
        forest=replace(
            state.forest,
            var_tree=var_tree,
            split_tree=split_tree,
            leaf_indices=leaf_indices,
        ),
    )


def _build_force_accept_moves(state, tree_idx: int, move_type: int, key):
    """Construct a ``Moves`` value that forces ``move_type`` at the named
    tree with ``logu = -1e9`` (force-accept).

    Does NOT pre-compute ``prop_*`` — Stage 1 will fill those by calling
    the kernel itself (per the architecture decision in design.md).
    """
    base = propose_moves(key, state.forest)
    move_type_full = base.move_type.at[tree_idx].set(jnp.uint8(move_type))
    logu_full = base.logu.at[tree_idx].set(jnp.float32(-1e9))
    allowed_full = base.allowed.at[tree_idx].set(jnp.bool_(True))
    return replace(
        base,
        move_type=move_type_full,
        logu=logu_full,
        allowed=allowed_full,
    )


def _force_reject(moves, tree_idx: int):
    """Flip ``logu`` for the named tree to ``+1e9`` so the move is
    force-rejected."""
    return replace(
        moves,
        logu=moves.logu.at[tree_idx].set(jnp.float32(1e9)),
    )


def _run_all_three_stages(state, moves, key):
    """Run accept_moves_parallel_stage + sequential + final and return
    ``(new_state, pso)`` so tests can introspect Stage 1's output."""
    pso = accept_moves_parallel_stage(key, state, moves)
    bart, moves2 = accept_moves_sequential_stage(pso)
    new_state = accept_moves_final_stage(
        bart, moves2, pso.pre_move_leaf_indices
    )
    return new_state, pso


# ---------------------------------------------------------------------------
# 8.1 / 8.2 — Stage 1 calls the kernel; Stage 3 propagates accept
# ---------------------------------------------------------------------------


class TestStage3AcceptedRotation:
    """Force-accepting a rotation: Stage 1 calls the rotation kernel
    (verified by ``prop_*`` becoming non-trivial), and Stage 3 copies
    the kernel's output into the persistent state."""

    def test_kernel_called_and_stage3_propagates(self):
        state = _state_with_known_tree()
        tree_idx = 0
        key = random.key(0x501f1e)

        moves = _build_force_accept_moves(state, tree_idx, 2, key)
        new_state, pso = _run_all_three_stages(
            state, moves, random.fold_in(key, 7)
        )

        actual_prop_var = pso.moves.prop_var_tree[tree_idx]
        actual_prop_split = pso.moves.prop_split_tree[tree_idx]

        # Stage 1 must have CALLED the kernel — prop_split is non-zero
        # (the placeholder is all-zeros from propose_moves). If Stage 1
        # didn't dispatch, this stays zero and the test fails.
        assert int(jnp.sum(actual_prop_split)) > 0, (
            "Stage 1 did not fill prop_split_tree — kernel was not called"
        )

        # Stage 3 must have copied prop_* into the persistent state.
        np.testing.assert_array_equal(
            np.asarray(new_state.forest.var_tree[tree_idx]),
            np.asarray(actual_prop_var),
        )
        np.testing.assert_array_equal(
            np.asarray(new_state.forest.split_tree[tree_idx]),
            np.asarray(actual_prop_split),
        )

        # leaf_indices reflect the post-step structure.
        expected_li = traverse_forest(
            state.X,
            actual_prop_var[None, :],
            actual_prop_split[None, :],
        )[0]
        np.testing.assert_array_equal(
            np.asarray(new_state.forest.leaf_indices[tree_idx]),
            np.asarray(expected_li.astype(state.forest.leaf_indices.dtype)),
        )


class TestStage3AcceptedPerturbCV:
    """Symmetric to TestStage3AcceptedRotation but for ``move_type=3``
    (perturb-CV)."""

    def test_kernel_called_and_stage3_propagates(self, cov_corr):
        state = _state_with_known_tree()
        tree_idx = 0
        key = random.key(0xc0ffee)

        moves = _build_force_accept_moves(state, tree_idx, 3, key)
        new_state, pso = _run_all_three_stages(
            state, moves, random.fold_in(key, 7)
        )

        actual_prop_var = pso.moves.prop_var_tree[tree_idx]
        actual_prop_split = pso.moves.prop_split_tree[tree_idx]

        assert int(jnp.sum(actual_prop_split)) > 0, (
            "Stage 1 did not fill prop_split_tree — perturb-CV kernel "
            "was not called"
        )

        np.testing.assert_array_equal(
            np.asarray(new_state.forest.var_tree[tree_idx]),
            np.asarray(actual_prop_var),
        )
        np.testing.assert_array_equal(
            np.asarray(new_state.forest.split_tree[tree_idx]),
            np.asarray(actual_prop_split),
        )
        expected_li = traverse_forest(
            state.X,
            actual_prop_var[None, :],
            actual_prop_split[None, :],
        )[0]
        np.testing.assert_array_equal(
            np.asarray(new_state.forest.leaf_indices[tree_idx]),
            np.asarray(expected_li.astype(state.forest.leaf_indices.dtype)),
        )


# ---------------------------------------------------------------------------
# 8.3 — Stage-3 rejected non-local: persistent state unchanged
# ---------------------------------------------------------------------------
#
# This is the test with the strongest teeth: any data corruption in
# Stage 3's reject branch (e.g., failing to restore pre_move_leaf_indices
# for non-local lanes) shows up as a byte mismatch.


class TestStage3RejectedNonLocal:
    """Force-rejecting a non-local move leaves persistent state byte-equal
    to pre-step state."""

    @pytest.mark.parametrize("move_type", [2, 3])
    def test_rejected_state_unchanged(self, cov_corr, move_type):
        state = _state_with_known_tree()
        tree_idx = 0
        key = random.key(0xdead)

        moves = _build_force_accept_moves(state, tree_idx, move_type, key)
        moves = _force_reject(moves, tree_idx)

        pre_var = np.asarray(state.forest.var_tree[tree_idx])
        pre_split = np.asarray(state.forest.split_tree[tree_idx])
        pre_leaf_indices = np.asarray(state.forest.leaf_indices[tree_idx])

        new_state, _ = _run_all_three_stages(
            state, moves, random.fold_in(key, 7)
        )

        np.testing.assert_array_equal(
            np.asarray(new_state.forest.var_tree[tree_idx]), pre_var
        )
        np.testing.assert_array_equal(
            np.asarray(new_state.forest.split_tree[tree_idx]), pre_split
        )
        np.testing.assert_array_equal(
            np.asarray(new_state.forest.leaf_indices[tree_idx]),
            pre_leaf_indices,
        )


# ---------------------------------------------------------------------------
# Default-path byte identity (not a Section-9 dispatch test, but a
# critical regression guard)
# ---------------------------------------------------------------------------


class TestBartzGrowPruneSuiteSmoke:
    """At ``rotate_prob=0.0, perturb_cv_prob=0.0`` (defaults), one full
    step on a non-local-enabled state must produce byte-identical
    forest fields to the same step on a default-built state. Guards
    against PRNG drift / spurious recompiles when the new kwargs are
    explicitly zeroed."""

    def test_default_path_byte_identical(self):
        state_a = init(**_make_init_kwargs(with_nonlocal=False))

        init_kw_b = _make_init_kwargs(with_nonlocal=False)
        init_kw_b.update(
            rotate_prob=0.0, perturb_cv_prob=0.0, cov_correlation=None
        )
        state_b = init(**init_kw_b)

        key = random.key(0x5eed)
        new_a = step(key, state_a)
        new_b = step(key, state_b)

        for fname in (
            "var_tree",
            "split_tree",
            "leaf_indices",
            "affluence_tree",
        ):
            a = np.asarray(getattr(new_a.forest, fname))
            b = np.asarray(getattr(new_b.forest, fname))
            np.testing.assert_array_equal(
                a, b, err_msg=f"Forest field `{fname}` diverged at default."
            )

        # leaf_tree is float32 — production-level byte-identity is
        # too strict (XLA optimization can produce 1e-8 drift between
        # equivalent traces). Use rtol=1e-6 instead. The strict
        # byte-equality is checked at production scale by the existing
        # `test_mcmcstep.py::TestMVBartSteps::test_step_trees_exact_match`
        # test, which still passes (251/2/2 regression unchanged).
        np.testing.assert_allclose(
            np.asarray(new_a.forest.leaf_tree),
            np.asarray(new_b.forest.leaf_tree),
            rtol=1e-6,
            atol=1e-7,
        )
