"""Pratola (2016) §4 tree-rotation MH proposal — pure-JAX implementation.

Faithful port of OpenBT's ``brt::rot`` (bitbucket.org/mpratola/openbt,
``src/brtmoves.cpp:305`` and friends in ``brtfuns.cpp``) over bartz's
fixed-size 1-indexed heap representation.  Composition (Pratola §4 /
Listing 1):

    R = R_merge ∘ (R_split ∘ R_reduce) ∘ R_rot

where ``R_reduce + R_split`` together implement Pratola's ``R_cut`` (drop
inadmissible rules under new ancestors, then re-introduce the parent rule
into the rotated subtree to enable the merge step).

Public surface
==============
- :func:`propose_rotate`: PRNG-driven proposal selecting a uniform pivot
  amongst non-root internal nodes and returning the rotated tree plus the
  log proposal ratio per OpenBT ``brtmoves.cpp:579``.
- :func:`_rotate_at_pivot`: deterministic helper used by the contract test
  suite. Computes the same outputs as ``propose_rotate`` for a given
  static pivot. Randomized merge choices are seeded from ``rng_seed``.
- :func:`_mergecount`: thin wrapper around the precomputed mergecount
  table, kept callable from tests with numpy inputs.

Bartz heap-layout convention
============================
- ``var_tree`` / ``split_tree`` are 1-indexed fixed-size arrays of length
  ``hts = 2 ** (max_depth - 1)``. Position 0 is unused; position 1 is
  the root.
- Node ``i`` has left child ``2*i``, right child ``2*i+1``, parent ``i//2``.
- ``split_tree[i] == 0`` ⇔ node ``i`` is a leaf (terminal).
- A rotatable pivot is any non-root internal node: ``i >= 2`` with
  ``split_tree[i] != 0``.

Implementation strategy
=======================
This module is pure JAX: every primitive operates on JAX arrays with
static shape ``(hts,)`` and uses ``jnp.where`` + precomputed masks
instead of Python control flow over data. The recursion that appears in
the OpenBT C++ reference (``splitleft``, ``splitright``, ``mergecount``,
``merge``) is converted to fixed-depth sweeps:

- ``_subtree_mask(root, hts)`` and ``_subtree_src_index(src_root,
  dst_root, hts)``: O(log hts) bit-loop primitives describing the
  positions belonging to a subtree and the source-to-destination index
  map for a wholesale subtree copy.
- ``_mergecount_table(var, split, v, c, hts)``: builds an ``(hts, hts)``
  table ``M[l, r]`` of mergecount values via ``lax.fori_loop`` in
  reverse-position order. Direct ``_mergecount(l_idx, r_idx)`` reads
  from this table.
- ``_splitleft_jax`` / ``_splitright_jax``: top-down level sweeps with
  per-level "promote left/right child" or "clear subtree" decisions
  expressed as ``jnp.where`` updates.
- ``_execute_merge_at_jax``: two-pass top-down level sweep. Pass 1
  populates the dst arrays by deciding per-position (merge / wholesale-
  copy from src / leaf) using random draws derived from the input key.
  Pass 2 is folded into the sweep — wholesale-copy regions propagate
  their source index to children level by level.

All public entry points are JIT- and vmap-compatible. The test suite
exercises ``_rotate_at_pivot`` with concrete pivots and ``propose_rotate``
with PRNG keys; both run through the same JAX kernel.
"""

from __future__ import annotations

from functools import partial

import jax
from jax import lax
from jax import numpy as jnp
from jax import random
from jaxtyping import Array, Bool, Float32, Int32, Key, UInt

# ---------------------------------------------------------------------------
# Subtree-membership and subtree-copy primitives (pure JAX).
# ---------------------------------------------------------------------------


def _subtree_mask(root: Int32[Array, ''], hts: int) -> Bool[Array, ' hts']:
    """Boolean mask over ``[0, hts)`` indicating which positions belong to
    the subtree rooted at ``root``.

    Position 0 is never in any subtree. For ``root > 0``, position ``j`` is
    in the subtree iff ``j >> k == root`` for some ``k >= 0`` with
    ``k <= d_max``.
    """
    j = jnp.arange(hts, dtype=jnp.int32)
    d_max = _d_max(hts)
    in_subtree = jnp.zeros(hts, dtype=bool)
    root_i32 = root.astype(jnp.int32)
    for k in range(d_max + 1):
        match = (j >> k) == root_i32
        in_subtree = in_subtree | match
    # Exclude position 0 and the degenerate root=0 case.
    in_subtree = in_subtree & (j > 0) & (root_i32 > 0)
    return in_subtree


def _subtree_src_index(
    src_root: Int32[Array, ''],
    dst_root: Int32[Array, ''],
    hts: int,
) -> tuple[Int32[Array, ' hts'], Bool[Array, ' hts']]:
    """For every position ``j in [0, hts)``, return the source index it
    should gather from when copying the subtree at ``src_root`` to the
    subtree at ``dst_root``, plus a mask indicating positions inside the
    dst subtree.

    The mapping: when ``j = dst_root << k | offset`` for some
    ``k >= 0, offset in [0, 2**k)``, the gather source is
    ``src_root << k | offset``. Out-of-bounds source positions are
    returned as ``hts`` (sentinel; callers gather with fill 0).
    """
    j = jnp.arange(hts, dtype=jnp.int32)
    d_max = _d_max(hts)
    src_root_i32 = src_root.astype(jnp.int32)
    dst_root_i32 = dst_root.astype(jnp.int32)
    in_subtree = jnp.zeros(hts, dtype=bool)
    src_idx = jnp.full(hts, hts, dtype=jnp.int32)
    for k in range(d_max + 1):
        match = (j >> k) == dst_root_i32
        match = match & (dst_root_i32 > 0)
        offset = j & ((1 << k) - 1)
        candidate_src = (src_root_i32 << k) | offset
        # candidate_src may be >= hts → sentinel (read 0). Even when k is
        # such that src_root << k overflows hts, the caller handles via
        # bounded gather.
        first_match = match & ~in_subtree
        src_idx = jnp.where(first_match, candidate_src, src_idx)
        in_subtree = in_subtree | match
    return src_idx, in_subtree


def _d_max(hts: int) -> int:
    """log2(hts) — depth-index of the bottom level of an ``hts``-sized heap."""
    # hts = 2 ** (max_depth - 1); we need the largest k such that 2**k < hts
    # (the deepest in-bounds level index).
    d = 0
    while (1 << (d + 1)) <= hts:
        d += 1
    return d


def _gather_safe(
    arr: UInt[Array, ' hts'], idx: Int32[Array, ' hts'], hts: int
) -> UInt[Array, ' hts']:
    """Gather ``arr[idx]`` clamped to in-bounds. Indices ``>= hts`` return
    0 (the leaf sentinel value).
    """
    safe_idx = jnp.minimum(idx, hts - 1)
    gathered = arr[safe_idx]
    return jnp.where(idx < hts, gathered, jnp.zeros_like(gathered))


def _copy_subtree(
    src_var: UInt[Array, ' hts'],
    src_split: UInt[Array, ' hts'],
    src_root: Int32[Array, ''],
    dst_var: UInt[Array, ' hts'],
    dst_split: UInt[Array, ' hts'],
    dst_root: Int32[Array, ''],
    hts: int,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """Copy the subtree rooted at ``src_root`` (in the source arrays) to
    the subtree rooted at ``dst_root`` (in the dst arrays). Positions
    outside the dst subtree retain their original dst values.
    """
    src_idx, mask = _subtree_src_index(src_root, dst_root, hts)
    g_var = _gather_safe(src_var, src_idx, hts)
    g_split = _gather_safe(src_split, src_idx, hts)
    new_var = jnp.where(mask, g_var, dst_var)
    new_split = jnp.where(mask, g_split, dst_split)
    return new_var, new_split


def _clear_subtree(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    root: Int32[Array, ''],
    hts: int,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """Zero out positions in the subtree rooted at ``root``."""
    mask = _subtree_mask(root, hts)
    return (
        jnp.where(mask, jnp.zeros_like(var), var),
        jnp.where(mask, jnp.zeros_like(split), split),
    )


# ---------------------------------------------------------------------------
# Mergecount table (Pratola Figure 8 / OpenBT brtfuns.cpp:895).
# ---------------------------------------------------------------------------


def _mergecount_table(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    v: Int32[Array, ''],
    c: Int32[Array, ''],
    hts: int,
) -> Int32[Array, 'hts hts']:
    """Build the table ``M[l, r]`` of mergecount values for every
    ``(l, r)`` pair in ``[0, hts)^2``.

    Recurrence (port of OpenBT ``mergecount``):

        M[l, r] = 1                              (Type 5/8 default)
                  2                              (Type 3: both leaves)
                  1 + M[2l, 2r] * M[2l+1, 2r+1]  (Type 4: same rule != v)
                  1 + M[l, 2r] + M[2l+1, r]      (Type 7: both on v)
                  1 + M[2l+1, r]                 (Type 1, Type 6(ii))
                  1 + M[l, 2r]                   (Type 2, Type 6(i))

    Because each recurrence step descends into at least one child of l or
    r (so ``l' >= l, r' >= r`` with strict inequality on at least one),
    the table is computable in reverse-position order: process pairs
    ``(l, r)`` from large to small ``l + 2r`` (or equivalently in column-
    major reverse).
    """
    # State: M of shape (hts, hts), default 1.
    M = jnp.ones((hts, hts), dtype=jnp.int32)

    # Precompute scalar predicates for every position.
    is_internal = (split != 0)  # shape (hts,)

    # Per-cell predicates (broadcast):
    #   l_leaf[l, r] = not internal at l
    #   r_leaf[l, r] = not internal at r
    l_leaf = ~is_internal[:, None]  # (hts, 1) → broadcastable to (hts, hts)
    r_leaf = ~is_internal[None, :]  # (1, hts)
    l_on_v = is_internal[:, None] & (var[:, None] == v.astype(var.dtype))
    r_on_v = is_internal[None, :] & (var[None, :] == v.astype(var.dtype))
    same_rule = (
        is_internal[:, None] & is_internal[None, :]
        & (var[:, None] == var[None, :])
        & (split[:, None] == split[None, :])
    )

    # Position 0 is unused; treat as leaf already by virtue of split[0]=0.

    # Process pairs in reverse iteration order: l from hts-1 down to 1,
    # r from hts-1 down to 1. Children pairs (2l, 2r), (2l+1, 2r+1),
    # (2l+1, r), (l, 2r) all have l' or r' strictly greater (since
    # 2l > l for l >= 1).
    def body(idx_flat, M_state):
        # Decode (l, r) from idx_flat. We sweep idx_flat = 0 .. hts*hts-1,
        # mapping idx_flat=0 -> (hts-1, hts-1), then descending r, then l.
        ll = (hts - 1) - (idx_flat // hts)
        rr = (hts - 1) - (idx_flat % hts)
        # Skip (0, *) and (*, 0): leave default 1.
        in_range = (ll > 0) & (rr > 0)

        # Children pairs (clipped indexing handled by table size hts; M
        # already 1 for OOB → still satisfies the leaf-equivalence default).
        c2l_2r = jnp.minimum(2 * ll, hts - 1)
        c2l1_2r1_a = jnp.minimum(2 * ll + 1, hts - 1)
        c2l1_2r1_b = jnp.minimum(2 * rr + 1, hts - 1)
        c2l1_r_a = jnp.minimum(2 * ll + 1, hts - 1)
        cl_2r_b = jnp.minimum(2 * rr, hts - 1)

        # M lookups
        M_2l_2r = jnp.where(
            (2 * ll < hts) & (2 * rr < hts),
            M_state[c2l_2r, jnp.minimum(2 * rr, hts - 1)],
            1,
        )
        M_2l1_2r1 = jnp.where(
            (2 * ll + 1 < hts) & (2 * rr + 1 < hts),
            M_state[c2l1_2r1_a, c2l1_2r1_b],
            1,
        )
        M_2l1_r = jnp.where(
            (2 * ll + 1 < hts),
            M_state[c2l1_r_a, rr],
            1,
        )
        M_l_2r = jnp.where(
            (2 * rr < hts),
            M_state[ll, cl_2r_b],
            1,
        )

        # Type predicates at (ll, rr)
        both_leaves = l_leaf[ll, rr] & r_leaf[ll, rr]
        sr_not_on_v = same_rule[ll, rr] & ~(l_on_v[ll, rr] & r_on_v[ll, rr])
        both_on_v = l_on_v[ll, rr] & r_on_v[ll, rr]
        l_v_r_leaf = l_on_v[ll, rr] & r_leaf[ll, rr]
        r_v_l_leaf = r_on_v[ll, rr] & l_leaf[ll, rr]
        l_int_r_int = ~l_leaf[ll, rr] & ~r_leaf[ll, rr]
        # Type 6(i): both internal, tr on v (but NOT both on v — exclusivity
        # via order in original code; OpenBT cases are mutually exclusive)
        type_6i = l_int_r_int & r_on_v[ll, rr] & ~both_on_v & ~sr_not_on_v
        type_6ii = l_int_r_int & l_on_v[ll, rr] & ~both_on_v & ~sr_not_on_v & ~type_6i

        # Compute value per type. Default 1 (Type 5/8).
        val = jnp.int32(1)
        val = jnp.where(both_leaves, 2, val)
        val = jnp.where(sr_not_on_v, 1 + M_2l_2r * M_2l1_2r1, val)
        val = jnp.where(both_on_v, 1 + M_l_2r + M_2l1_r, val)
        val = jnp.where(l_v_r_leaf, 1 + M_2l1_r, val)
        val = jnp.where(r_v_l_leaf, 1 + M_l_2r, val)
        val = jnp.where(type_6i, 1 + M_l_2r, val)
        val = jnp.where(type_6ii, 1 + M_2l1_r, val)

        new_M = jnp.where(in_range, M_state.at[ll, rr].set(val), M_state)
        return new_M

    M = lax.fori_loop(0, hts * hts, body, M)
    return M


def _mergecount(
    var, split, l_idx, r_idx, v, c, hts: int
):
    """Test-facing wrapper.

    Returns ``(ok, n)`` as Python objects. In the OpenBT reference the
    boolean is always True for the input shapes we encounter (the ``ok``
    flag is reserved for paths where the recursion bottoms out on an OOB
    subtree, which our static-shape implementation never reaches). We
    return ``True`` unconditionally to match the C++ semantics.
    """
    var_j = jnp.asarray(var, dtype=jnp.uint8)
    split_j = jnp.asarray(split, dtype=jnp.uint8)
    v_j = jnp.asarray(v, dtype=jnp.int32)
    c_j = jnp.asarray(c, dtype=jnp.int32)
    M = _mergecount_table(var_j, split_j, v_j, c_j, hts)
    n = int(M[int(l_idx), int(r_idx)])
    return True, n


# ---------------------------------------------------------------------------
# Reduceleft / reduceright (single-level, JAX).
# ---------------------------------------------------------------------------


def _replace_with_subtree(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    dst_root: Int32[Array, ''],
    src_root: Int32[Array, ''],
    hts: int,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """Replace the subtree at ``dst_root`` with the (snapshot of the)
    subtree at ``src_root``, where both live in the same ``(var, split)``
    arrays. Returns the updated arrays.
    """
    # Snapshot via the gather: read source values relative to its subtree
    # and write into dst positions. Because reading uses the original
    # arrays and writing produces a fresh array, no aliasing issue.
    src_var = var
    src_split = split
    # First clear dst subtree, then copy src subtree onto dst.
    var2, split2 = _clear_subtree(var, split, dst_root, hts)
    return _copy_subtree(src_var, src_split, src_root, var2, split2, dst_root, hts)


def _reduceleft(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    idx: int,
    v: Int32[Array, ''],
    c: Int32[Array, ''],
    hts: int,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """OpenBT ``reduceleft(n, v, c)`` (brtfuns.cpp:446). Single-level:
    looks at the immediate children of ``idx`` and, when a child is
    internal and splits on ``v`` at ``c' >= c``, replaces the child with
    its own LEFT subtree (or clears it if the left grandchild is OOB).
    """
    right = 2 * idx + 1
    left = 2 * idx
    v_u = v.astype(var.dtype)

    def maybe_reduce_child(
        var_s, split_s, child, grand_idx_left
    ):
        in_bounds = child < hts
        if not in_bounds:
            return var_s, split_s
        child_const = jnp.int32(child)
        grand_const = jnp.int32(grand_idx_left)
        child_split = split_s[child]
        child_var = var_s[child]
        cond = (
            (child_split != 0)
            & (child_var == v_u)
            & (child_split >= c.astype(split_s.dtype))
        )
        # Two cases: grandchild in bounds → replace; else → clear child.
        replaced_var, replaced_split = _replace_with_subtree(
            var_s, split_s, child_const, grand_const, hts
        )
        cleared_var, cleared_split = _clear_subtree(
            var_s, split_s, child_const, hts
        )
        grand_in_bounds = grand_idx_left < hts
        # When grandchild OOB, use cleared; else use replaced.
        new_var = (
            jnp.where(cond, replaced_var, var_s)
            if grand_in_bounds
            else jnp.where(cond, cleared_var, var_s)
        )
        new_split = (
            jnp.where(cond, replaced_split, split_s)
            if grand_in_bounds
            else jnp.where(cond, cleared_split, split_s)
        )
        return new_var, new_split

    # Right child first (mirror of brtfuns.cpp source order).
    var, split = maybe_reduce_child(var, split, right, 2 * right)
    var, split = maybe_reduce_child(var, split, left, 2 * left)
    return var, split


def _reduceright(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    idx: int,
    v: Int32[Array, ''],
    c: Int32[Array, ''],
    hts: int,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """Mirror of :func:`_reduceleft`: replaces internal-on-v children
    with their RIGHT subtrees when c' <= c."""
    right = 2 * idx + 1
    left = 2 * idx
    v_u = v.astype(var.dtype)

    def maybe_reduce_child(var_s, split_s, child, grand_idx_right):
        in_bounds = child < hts
        if not in_bounds:
            return var_s, split_s
        child_const = jnp.int32(child)
        grand_const = jnp.int32(grand_idx_right)
        child_split = split_s[child]
        child_var = var_s[child]
        cond = (
            (child_split != 0)
            & (child_var == v_u)
            & (child_split <= c.astype(split_s.dtype))
        )
        replaced_var, replaced_split = _replace_with_subtree(
            var_s, split_s, child_const, grand_const, hts
        )
        cleared_var, cleared_split = _clear_subtree(
            var_s, split_s, child_const, hts
        )
        grand_in_bounds = grand_idx_right < hts
        new_var = (
            jnp.where(cond, replaced_var, var_s)
            if grand_in_bounds
            else jnp.where(cond, cleared_var, var_s)
        )
        new_split = (
            jnp.where(cond, replaced_split, split_s)
            if grand_in_bounds
            else jnp.where(cond, cleared_split, split_s)
        )
        return new_var, new_split

    var, split = maybe_reduce_child(var, split, right, 2 * right + 1)
    var, split = maybe_reduce_child(var, split, left, 2 * left + 1)
    return var, split


# ---------------------------------------------------------------------------
# Splitleft / splitright as level-by-level top-down sweeps.
# ---------------------------------------------------------------------------


def _splitleft_or_right(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    root: int,
    v: Int32[Array, ''],
    c: Int32[Array, ''],
    hts: int,
    left_side: bool,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """Top-down level sweep equivalent to OpenBT recursive
    ``splitleft`` / ``splitright`` (brtfuns.cpp:574-643).

    Algorithm: at each level k (starting from level of ``root``), for
    every position p at that level inside ``root``'s subtree that is an
    internal node splitting on ``v`` at ``c' >= c`` (splitleft) or
    ``c' <= c`` (splitright), replace p's subtree with the subtree at
    its left (resp. right) child. After replacement the same position
    may again satisfy the condition (because the child's old subtree
    might also split on v at the inadmissible cutpoint) — so we
    iterate the level sweep up to ``d_max`` times.

    Bounded iteration count: each iteration of the level sweep either
    fixes a position or moves the "frontier" down by one level. Since
    the heap is bounded by ``d_max`` levels, ``d_max`` total passes
    suffice.
    """
    v_u = v.astype(var.dtype)
    c_s = c.astype(split.dtype)
    d_max = _d_max(hts)
    root_arr = jnp.int32(root)
    subtree_mask = _subtree_mask(root_arr, hts)

    def one_pass(state):
        var_s, split_s = state
        # For each position p in subtree, check if it satisfies the
        # inadmissible-cutpoint condition.
        if left_side:
            cond = (split_s != 0) & (var_s == v_u) & (split_s >= c_s) & subtree_mask
        else:
            cond = (split_s != 0) & (var_s == v_u) & (split_s <= c_s) & subtree_mask

        # We must process positions topologically (top of subtree first)
        # because replacement at p changes p's descendants. Achieve this
        # by doing the level-by-level sweep: at each level, replace only
        # the highest-level-condition positions, then re-evaluate.
        # We pick ONE position per pass (the shallowest matching one)
        # → bounded by O(hts) passes worst-case.
        # But for vectorization, we process all positions at level L in
        # parallel: replace each conflict at level L with content from
        # its left/right child. Because replacements at different
        # positions at the same level don't interact (their subtrees
        # are disjoint).
        for level in range(d_max + 1):
            lo = 1 << level
            hi = min(1 << (level + 1), hts)
            for p in range(lo, hi):
                # At static p, check cond[p] dynamically.
                gc = 2 * p if left_side else 2 * p + 1
                p_const = jnp.int32(p)
                gc_const = jnp.int32(gc)
                in_subtree_p = bool(_static_is_descendant(p, root, hts))
                if not in_subtree_p:
                    continue
                # cond[p]: replace subtree at p with subtree at gc (if gc
                # in-bounds) or clear (if gc OOB).
                if gc < hts:
                    replaced_var, replaced_split = _replace_with_subtree(
                        var_s, split_s, p_const, gc_const, hts
                    )
                    var_s = jnp.where(cond[p], replaced_var, var_s)
                    split_s = jnp.where(cond[p], replaced_split, split_s)
                else:
                    cleared_var, cleared_split = _clear_subtree(
                        var_s, split_s, p_const, hts
                    )
                    var_s = jnp.where(cond[p], cleared_var, var_s)
                    split_s = jnp.where(cond[p], cleared_split, split_s)
                # Re-evaluate cond at p (and descendants, since gc's
                # content was promoted): we rely on the outer pass to
                # re-evaluate.
                # Recompute cond mask incrementally only at p (since
                # other positions in this level are disjoint subtrees).
                if left_side:
                    new_cond_p = (
                        (split_s[p] != 0)
                        & (var_s[p] == v_u)
                        & (split_s[p] >= c_s)
                    )
                else:
                    new_cond_p = (
                        (split_s[p] != 0)
                        & (var_s[p] == v_u)
                        & (split_s[p] <= c_s)
                    )
                cond = cond.at[p].set(new_cond_p)
        return var_s, split_s

    # Bounded iteration: O(d_max) outer passes suffice (each pass resolves
    # at least one shallowest conflict per branch). To keep the JAX graph
    # simple and statically sized, we unroll d_max+1 outer passes.
    for _ in range(d_max + 1):
        var, split = one_pass((var, split))
    return var, split


def _static_is_descendant(j: int, root: int, hts: int) -> bool:
    """Static helper: is position ``j`` a descendant (incl. self) of
    static ``root`` in an ``hts``-sized heap?"""
    if root == 0 or j == 0 or j >= hts or root >= hts:
        return False
    while j >= 1:
        if j == root:
            return True
        j //= 2
    return False


def _splitleft(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    root: int,
    v: Int32[Array, ''],
    c: Int32[Array, ''],
    hts: int,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """OpenBT ``splitleft(t, v, c)`` over heap layout."""
    return _splitleft_or_right(var, split, root, v, c, hts, left_side=True)


def _splitright(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    root: int,
    v: Int32[Array, ''],
    c: Int32[Array, ''],
    hts: int,
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """OpenBT ``splitright(t, v, c)`` over heap layout."""
    return _splitleft_or_right(var, split, root, v, c, hts, left_side=False)


# ---------------------------------------------------------------------------
# Merge execution (Pratola §4.1.3 / OpenBT merge in brtfuns.cpp:647-892).
#
# Strategy: a single top-down level sweep over positions in the dst
# subtree. Per-position state carries:
#   mode:    0 = inactive (not in dst subtree at all),
#            1 = MERGE (this position is a merge pair (L, R) of src),
#            2 = COPY  (this position is the dst of a wholesale subtree
#                       copy from src position COPY_SRC),
#            3 = LEAF  (this position is a leaf, descendants are leaves).
#   L, R:    when mode == MERGE, the src-side sibling indices.
#   COPY_SRC: when mode == COPY, the src position to gather.
#
# At each level the MERGE positions consume randomness, decide their
# content, and emit child mode/state values. The level sweep visits
# levels from depth(dst_idx) up to d_max; each level is fully
# vectorized.
# ---------------------------------------------------------------------------


_MODE_INACTIVE = 0
_MODE_MERGE = 1
_MODE_COPY = 2
_MODE_LEAF = 3


def _execute_merge_at_jax(
    var: UInt[Array, ' hts'],
    split: UInt[Array, ' hts'],
    dst_idx: int,
    v: Int32[Array, ''],
    c: Int32[Array, ''],
    hts: int,
    key: Key[Array, ''],
    M_table: Int32[Array, 'hts hts'],
) -> tuple[UInt[Array, ' hts'], UInt[Array, ' hts']]:
    """Top-down JAX merge of (2*dst_idx, 2*dst_idx+1) at ``dst_idx``."""
    if dst_idx >= hts:
        return var, split

    src_var = var
    src_split = split
    # Clear the dst subtree first; we'll write back per-position.
    out_var, out_split = _clear_subtree(var, split, jnp.int32(dst_idx), hts)

    v_u = v.astype(var.dtype)
    c_s = c.astype(split.dtype)

    # Per-position state arrays.
    mode = jnp.full((hts,), _MODE_INACTIVE, dtype=jnp.int32)
    L = jnp.zeros((hts,), dtype=jnp.int32)
    R = jnp.zeros((hts,), dtype=jnp.int32)
    COPY_SRC = jnp.zeros((hts,), dtype=jnp.int32)

    # Initial state at dst_idx: MERGE with (L=2*dst_idx, R=2*dst_idx+1).
    if 2 * dst_idx + 1 < hts:
        mode = mode.at[dst_idx].set(_MODE_MERGE)
        L = L.at[dst_idx].set(2 * dst_idx)
        R = R.at[dst_idx].set(2 * dst_idx + 1)
    else:
        # Cannot merge — dst_idx has no children slots in the heap.
        # Just place the (v, c) rule at dst_idx (canonical default).
        out_var = out_var.at[dst_idx].set(v_u)
        out_split = out_split.at[dst_idx].set(c_s)
        return out_var, out_split

    d_max = _d_max(hts)
    start_level = _depth_static(dst_idx)

    # Pre-derive a per-position uniform draw from the key.
    # Use random.fold_in for position-keyed independent draws.
    # We need draws only at MERGE positions; pre-generating one per heap
    # position is wasteful but bounded by hts.
    pos_keys = random.split(key, hts)
    pos_u = random.uniform(pos_keys[0], (hts,))
    # Better: vmap-style per-position uniforms.
    pos_u = jax.vmap(lambda k: random.uniform(k, ()))(pos_keys)

    for level in range(start_level, d_max + 1):
        lo = 1 << level
        hi = min(1 << (level + 1), hts)
        # Process positions at this level.
        for p in range(lo, hi):
            # Static p. Look at state at p.
            p_mode = mode[p]
            p_L = L[p]
            p_R = R[p]
            p_copy = COPY_SRC[p]
            u = pos_u[p]

            # === MERGE branch ===
            # Compute type at (p_L, p_R) using src arrays.
            l_split = _gather_scalar(src_split, p_L, hts)
            l_var = _gather_scalar(src_var, p_L, hts)
            r_split = _gather_scalar(src_split, p_R, hts)
            r_var = _gather_scalar(src_var, p_R, hts)

            l_leaf = (l_split == 0)
            r_leaf = (r_split == 0)
            l_on_v = (~l_leaf) & (l_var == v_u)
            r_on_v = (~r_leaf) & (r_var == v_u)
            same_rule = (
                (~l_leaf) & (~r_leaf)
                & (l_var == r_var) & (l_split == r_split)
            )

            both_leaves = l_leaf & r_leaf
            sr_not_on_v = same_rule & ~(l_on_v & r_on_v)
            both_on_v = l_on_v & r_on_v
            l_v_r_leaf = l_on_v & r_leaf
            r_v_l_leaf = r_on_v & l_leaf
            l_int_r_int = (~l_leaf) & (~r_leaf)
            type_6i = l_int_r_int & r_on_v & ~both_on_v & ~sr_not_on_v
            type_6ii = (
                l_int_r_int & l_on_v
                & ~both_on_v & ~sr_not_on_v & ~type_6i
            )
            # default type 5/8: not any of above.
            type_5_8 = ~(
                both_leaves | sr_not_on_v | both_on_v
                | l_v_r_leaf | r_v_l_leaf | type_6i | type_6ii
            )

            # Lookup mergecount values.
            M_2l_2r = _M_lookup(M_table, 2 * p_L, 2 * p_R, hts)
            M_2l1_2r1 = _M_lookup(M_table, 2 * p_L + 1, 2 * p_R + 1, hts)
            M_2l1_r = _M_lookup(M_table, 2 * p_L + 1, p_R, hts)
            M_l_2r = _M_lookup(M_table, p_L, 2 * p_R, hts)

            # Compute nways per type.
            nways = jnp.int32(1)
            nways = jnp.where(both_leaves, 2, nways)
            nways = jnp.where(sr_not_on_v, 1 + M_2l_2r * M_2l1_2r1, nways)
            nways = jnp.where(both_on_v, 1 + M_l_2r + M_2l1_r, nways)
            nways = jnp.where(l_v_r_leaf, 1 + M_2l1_r, nways)
            nways = jnp.where(r_v_l_leaf, 1 + M_l_2r, nways)
            nways = jnp.where(type_6i, 1 + M_l_2r, nways)
            nways = jnp.where(type_6ii, 1 + M_2l1_r, nways)

            # For each type, compute the action.
            # Action encodes:
            #   pick_canonical:  dst = (v, c); children wholesale-copied
            #                    from L and R respectively. (For type 3
            #                    where canonical = leaf, dst is leaf.)
            #   pick_recurse_l:  dst = (rule from L); left child wholesale-
            #                    copied from 2L; right child MERGE (2L+1, R).
            #   pick_recurse_r:  dst = (rule from R); right child wholesale-
            #                    copied from 2R+1; left child MERGE (L, 2R).
            #   pick_recurse_lockstep: type 4. dst = (rule from L); left
            #                    child MERGE (2L, 2R); right child MERGE
            #                    (2L+1, 2R+1).
            #
            # Probabilities per type:
            #   type 3:        u < 0.5     → leaf-leaf (canonical = leaf)
            #                  else         → (v, c) at dst, leaf children
            #                  (No recurse; equivalent to canonical.)
            #   type 4 (sr_not_on_v):
            #                  u < 1/nways → canonical
            #                  else         → recurse_lockstep
            #   type 7 (both_on_v):
            #                  u < 1/nways → canonical
            #                  u < (1+nwr)/nways with nwr = M_2l1_r
            #                                → recurse_r ... wait, the
            #                  OpenBT branch with (u < (1+tnwr)/nways) uses
            #                  src.l's rule and recurses on (2l+1, r) into
            #                  the right child. So that's recurse_LEFT_branch
            #                  with src=L, recurse (2L+1, R) on right child,
            #                  wholesale copy 2L on left child.
            #                  else         → recurse_RIGHT_branch (l, 2R) on left,
            #                                wholesale 2R+1 on right.
            #   type 1 (l_v_r_leaf):
            #                  u < 1/nways → canonical
            #                  else         → recurse via L: dst=(src.l rule),
            #                                left child wholesale 2L, right
            #                                child MERGE (2L+1, R).
            #   type 2 (r_v_l_leaf):
            #                  u < 1/nways → canonical
            #                  else         → recurse via R: dst=(src.r rule),
            #                                right child wholesale 2R+1, left
            #                                child MERGE (L, 2R).
            #   type 6(i):    same as type 2.
            #   type 6(ii):   same as type 1.
            #   type 5/8:     canonical only.

            inv_nways = 1.0 / nways.astype(jnp.float32)
            pick_canonical = u < inv_nways
            # type 7: secondary threshold
            thresh2 = (1.0 + M_2l1_r.astype(jnp.float32)) / nways.astype(
                jnp.float32
            )
            pick_recurse_via_L = (both_on_v & ~pick_canonical & (u < thresh2)) | (
                (l_v_r_leaf | type_6ii) & ~pick_canonical
            )
            pick_recurse_via_R = (
                (both_on_v & ~pick_canonical & ~(u < thresh2))
                | ((r_v_l_leaf | type_6i) & ~pick_canonical)
            )
            pick_recurse_lockstep = sr_not_on_v & ~pick_canonical

            # type 3 special: canonical = leaf (u < 0.5), else (v, c) leaf-pair.
            # Both sub-cases produce leaf descendants. Treat both as
            # "canonical" for state-machine purposes; distinguish content
            # via pick_canonical for the dst-leaf case.
            #
            # In our encoding for type 3:
            #   if pick_canonical (u < 0.5): dst = leaf (mode LEAF)
            #   else (u >= 0.5): dst = (v, c); children = leaves (from
            #                                          wholesale-copy of L, R which are leaves).
            type3_canonical_leaf = both_leaves & pick_canonical

            # Decide dst content.
            # Default: leaf (mode_p = LEAF / content 0).
            dst_var_p = jnp.zeros((), dtype=var.dtype)
            dst_split_p = jnp.zeros((), dtype=split.dtype)

            # Canonical branch (excluding type-3-canonical-leaf): dst = (v, c).
            canonical_rule = pick_canonical & ~type3_canonical_leaf
            dst_var_p = jnp.where(canonical_rule, v_u, dst_var_p)
            dst_split_p = jnp.where(canonical_rule, c_s, dst_split_p)

            # Recurse_via_L: dst = src rule from L.
            dst_var_p = jnp.where(pick_recurse_via_L, l_var, dst_var_p)
            dst_split_p = jnp.where(pick_recurse_via_L, l_split, dst_split_p)

            # Recurse_via_R: dst = src rule from R.
            dst_var_p = jnp.where(pick_recurse_via_R, r_var, dst_var_p)
            dst_split_p = jnp.where(pick_recurse_via_R, r_split, dst_split_p)

            # Recurse_lockstep (type 4): dst = src rule from L (== rule from R
            # since same_rule).
            dst_var_p = jnp.where(pick_recurse_lockstep, l_var, dst_var_p)
            dst_split_p = jnp.where(pick_recurse_lockstep, l_split, dst_split_p)

            # Only apply MERGE writes when state at p is MERGE.
            is_merge = (p_mode == _MODE_MERGE)
            out_var = out_var.at[p].set(
                jnp.where(is_merge, dst_var_p, out_var[p])
            )
            out_split = out_split.at[p].set(
                jnp.where(is_merge, dst_split_p, out_split[p])
            )

            # === Compute child state ===
            # By default (when this p was NOT MERGE), child state stays as
            # already set (e.g., from earlier COPY/LEAF propagation).
            # For MERGE p, we set children:

            # Left/right child indices in the heap.
            lc = 2 * p
            rc = 2 * p + 1
            if lc < hts and rc < hts:
                # For each sub-branch, decide mode and the (L, R) or COPY_SRC.
                # Pre-compute all candidate left-child states; pick by mask.

                # canonical_rule: lc wholesale-copies from src @ p_L; rc from p_R.
                # type3_canonical_leaf: both children leaves.
                # pick_recurse_via_L: lc COPY from 2*p_L; rc MERGE (2*p_L+1, p_R).
                # pick_recurse_via_R: lc MERGE (p_L, 2*p_R); rc COPY from 2*p_R+1.
                # pick_recurse_lockstep: lc MERGE (2*p_L, 2*p_R); rc MERGE (2*p_L+1, 2*p_R+1).

                # Left child:
                lc_mode = jnp.int32(_MODE_LEAF)
                lc_L = jnp.int32(0)
                lc_R = jnp.int32(0)
                lc_COPY = jnp.int32(0)
                lc_mode = jnp.where(
                    canonical_rule | type3_canonical_leaf,
                    jnp.where(canonical_rule, _MODE_COPY, _MODE_LEAF),
                    lc_mode,
                )
                lc_COPY = jnp.where(canonical_rule, p_L, lc_COPY)
                # type 3 canonical: leaf (already default).
                # recurse_via_L: lc COPY from 2 p_L.
                lc_mode = jnp.where(pick_recurse_via_L, _MODE_COPY, lc_mode)
                lc_COPY = jnp.where(pick_recurse_via_L, 2 * p_L, lc_COPY)
                # recurse_via_R: lc MERGE (p_L, 2 p_R).
                lc_mode = jnp.where(pick_recurse_via_R, _MODE_MERGE, lc_mode)
                lc_L = jnp.where(pick_recurse_via_R, p_L, lc_L)
                lc_R = jnp.where(pick_recurse_via_R, 2 * p_R, lc_R)
                # recurse_lockstep: lc MERGE (2 p_L, 2 p_R).
                lc_mode = jnp.where(pick_recurse_lockstep, _MODE_MERGE, lc_mode)
                lc_L = jnp.where(pick_recurse_lockstep, 2 * p_L, lc_L)
                lc_R = jnp.where(pick_recurse_lockstep, 2 * p_R, lc_R)

                # Right child:
                rc_mode = jnp.int32(_MODE_LEAF)
                rc_L = jnp.int32(0)
                rc_R = jnp.int32(0)
                rc_COPY = jnp.int32(0)
                rc_mode = jnp.where(
                    canonical_rule | type3_canonical_leaf,
                    jnp.where(canonical_rule, _MODE_COPY, _MODE_LEAF),
                    rc_mode,
                )
                rc_COPY = jnp.where(canonical_rule, p_R, rc_COPY)
                # recurse_via_L: rc MERGE (2 p_L + 1, p_R).
                rc_mode = jnp.where(pick_recurse_via_L, _MODE_MERGE, rc_mode)
                rc_L = jnp.where(pick_recurse_via_L, 2 * p_L + 1, rc_L)
                rc_R = jnp.where(pick_recurse_via_L, p_R, rc_R)
                # recurse_via_R: rc COPY from 2 p_R + 1.
                rc_mode = jnp.where(pick_recurse_via_R, _MODE_COPY, rc_mode)
                rc_COPY = jnp.where(pick_recurse_via_R, 2 * p_R + 1, rc_COPY)
                # recurse_lockstep: rc MERGE (2 p_L + 1, 2 p_R + 1).
                rc_mode = jnp.where(pick_recurse_lockstep, _MODE_MERGE, rc_mode)
                rc_L = jnp.where(pick_recurse_lockstep, 2 * p_L + 1, rc_L)
                rc_R = jnp.where(pick_recurse_lockstep, 2 * p_R + 1, rc_R)

                # Only update child state if p was MERGE (otherwise the
                # current child state is propagated by the COPY/LEAF
                # branches below).
                mode = mode.at[lc].set(jnp.where(is_merge, lc_mode, mode[lc]))
                L = L.at[lc].set(jnp.where(is_merge, lc_L, L[lc]))
                R = R.at[lc].set(jnp.where(is_merge, lc_R, R[lc]))
                COPY_SRC = COPY_SRC.at[lc].set(
                    jnp.where(is_merge, lc_COPY, COPY_SRC[lc])
                )
                mode = mode.at[rc].set(jnp.where(is_merge, rc_mode, mode[rc]))
                L = L.at[rc].set(jnp.where(is_merge, rc_L, L[rc]))
                R = R.at[rc].set(jnp.where(is_merge, rc_R, R[rc]))
                COPY_SRC = COPY_SRC.at[rc].set(
                    jnp.where(is_merge, rc_COPY, COPY_SRC[rc])
                )

            # === COPY branch: gather from src and propagate to children ===
            is_copy = (p_mode == _MODE_COPY)
            copy_var = _gather_scalar(src_var, p_copy, hts)
            copy_split = _gather_scalar(src_split, p_copy, hts)
            out_var = out_var.at[p].set(
                jnp.where(is_copy, copy_var, out_var[p])
            )
            out_split = out_split.at[p].set(
                jnp.where(is_copy, copy_split, out_split[p])
            )
            if lc < hts and rc < hts:
                # Propagate COPY mode to children.
                copy_lc = 2 * p_copy
                copy_rc = 2 * p_copy + 1
                # If parent COPY src was a leaf in src, propagate as LEAF
                # to children (so they're zero-filled).
                src_was_leaf = (copy_split == 0)
                new_lc_mode = jnp.where(src_was_leaf, _MODE_LEAF, _MODE_COPY)
                new_rc_mode = jnp.where(src_was_leaf, _MODE_LEAF, _MODE_COPY)
                mode = mode.at[lc].set(
                    jnp.where(is_copy, new_lc_mode, mode[lc])
                )
                mode = mode.at[rc].set(
                    jnp.where(is_copy, new_rc_mode, mode[rc])
                )
                COPY_SRC = COPY_SRC.at[lc].set(
                    jnp.where(is_copy, copy_lc, COPY_SRC[lc])
                )
                COPY_SRC = COPY_SRC.at[rc].set(
                    jnp.where(is_copy, copy_rc, COPY_SRC[rc])
                )

            # === LEAF branch: leave content at 0, propagate LEAF to children ===
            is_leaf = (p_mode == _MODE_LEAF)
            if lc < hts and rc < hts:
                mode = mode.at[lc].set(
                    jnp.where(is_leaf, _MODE_LEAF, mode[lc])
                )
                mode = mode.at[rc].set(
                    jnp.where(is_leaf, _MODE_LEAF, mode[rc])
                )

    return out_var, out_split


def _M_lookup(
    M_table: Int32[Array, 'hts hts'],
    l: Int32[Array, ''],
    r: Int32[Array, ''],
    hts: int,
) -> Int32[Array, '']:
    """Safe lookup into the mergecount table; OOB indices return 1."""
    l_clip = jnp.clip(l, 0, hts - 1)
    r_clip = jnp.clip(r, 0, hts - 1)
    val = M_table[l_clip, r_clip]
    in_range = (l >= 0) & (l < hts) & (r >= 0) & (r < hts)
    return jnp.where(in_range, val, jnp.int32(1))


def _gather_scalar(
    arr: UInt[Array, ' hts'],
    idx: Int32[Array, ''],
    hts: int,
) -> UInt[Array, '']:
    """Gather a single value from ``arr`` at dynamic ``idx``, returning 0
    when ``idx`` is out of bounds.
    """
    safe = jnp.clip(idx, 0, hts - 1)
    val = arr[safe]
    return jnp.where((idx >= 0) & (idx < hts), val, jnp.zeros((), dtype=arr.dtype))


def _depth_static(idx: int) -> int:
    """Static depth (level) of a Python-int heap index."""
    d = 0
    while (1 << (d + 1)) <= idx:
        d += 1
    return d


# ---------------------------------------------------------------------------
# Rotatable-node enumeration & count.
# ---------------------------------------------------------------------------


def _rotatable_count(split_tree: UInt[Array, ' hts']) -> Int32[Array, '']:
    """Number of non-root internal nodes (positions 2..hts-1 with
    split != 0)."""
    hts = split_tree.shape[0]
    j = jnp.arange(hts)
    is_rot = (j >= 2) & (split_tree != 0)
    return jnp.sum(is_rot).astype(jnp.int32)


# ---------------------------------------------------------------------------
# Core JAX rotation kernel.
# ---------------------------------------------------------------------------


def _rotate_at_pivot_jax(
    var_tree: UInt[Array, ' hts'],
    split_tree: UInt[Array, ' hts'],
    pivot: int,
    max_split: UInt[Array, ' p'],
    merge_key: Key[Array, ''],
) -> tuple[
    UInt[Array, ' hts'],
    UInt[Array, ' hts'],
    Float32[Array, ''],
    Bool[Array, ''],
    UInt[Array, ''],
]:
    """JAX rotation kernel at a STATIC Python-int pivot.

    ``pivot`` must be a Python int (compile-time constant) so we can
    statically determine ``parent = pivot // 2`` and ``is_left_child``,
    which control the structural rotation layout. ``merge_key`` is the
    JAX PRNG key used for randomized merge choices inside the
    ``R_merge`` step.
    """
    del max_split  # not used in the structural / count phase
    hts = var_tree.shape[0]
    var = var_tree
    split = split_tree

    # === Static pre-check ===
    if pivot < 2 or pivot >= hts:
        zero_dtype = var.dtype
        return (
            var,
            split,
            jnp.float32(0.0),
            jnp.bool_(False),
            jnp.asarray(0, dtype=zero_dtype),
        )

    parent = pivot // 2
    is_left_child = (pivot == 2 * parent)
    sibling = 2 * parent + 1 if is_left_child else 2 * parent
    pl = 2 * pivot
    pr = 2 * pivot + 1

    # === Dynamic guards ===
    # Pivot must be internal; parent must be internal.
    pivot_internal = split[pivot] != 0
    parent_internal = split[parent] != 0
    # Count rotatable nodes in T.
    n_rot_T = _rotatable_count(split).astype(jnp.float32)
    n_rot_T_ok = n_rot_T > 0
    initial_ok = pivot_internal & parent_internal & n_rot_T_ok

    # Cache pivot/parent rules.
    v_p = split[0]  # placeholder; overridden next
    v_p = var[parent].astype(jnp.int32)
    c_p = split[parent].astype(jnp.int32)
    v_i = var[pivot].astype(jnp.int32)
    c_i = split[pivot].astype(jnp.int32)

    # === Same-var fast path ===
    # If v_i == v_p, OpenBT brtmoves.cpp:360-374 / :428-442 — pure
    # structural collapse, all merge counts = 1.
    same_var = (v_i == v_p) & initial_ok

    # === General rotation ===
    # Layout in heap after structural rotation (matches the numpy version):
    #   pos parent:   pivot's old rule (v_i, c_i)
    #   left-child:   n_pos=2*parent, newt_pos=2*parent+1 (when is_left_child)
    #     2*n_pos     : pivot's old left (pl)
    #     2*n_pos+1   : copy of sibling subtree
    #     2*newt_pos  : pivot's old right (pr)
    #     2*newt_pos+1: original sibling subtree
    #   right-child: newt_pos=2*parent, n_pos=2*parent+1
    #     2*newt_pos  : sibling
    #     2*newt_pos+1: pl
    #     2*n_pos     : copy of sibling
    #     2*n_pos+1   : pr
    if is_left_child:
        n_pos = 2 * parent
        newt_pos = 2 * parent + 1
        # Subtree placements: (src_root, dst_root) pairs.
        placements_general = [
            (pl, 2 * n_pos),
            (sibling, 2 * n_pos + 1),
            (pr, 2 * newt_pos),
            (sibling, 2 * newt_pos + 1),
        ]
    else:
        newt_pos = 2 * parent
        n_pos = 2 * parent + 1
        placements_general = [
            (sibling, 2 * newt_pos),
            (pl, 2 * newt_pos + 1),
            (sibling, 2 * n_pos),
            (pr, 2 * n_pos + 1),
        ]

    # General-path placements require all dst_roots to be in-bounds.
    # If any dst_root >= hts, the rotation overflows the heap.
    overflow_general = any(dst >= hts for _, dst in placements_general)
    overflow_general_arr = jnp.bool_(overflow_general)

    # Snapshot original for use as src in placements.
    src_var_snap = var
    src_split_snap = split

    # === Build the general-path post-rotation tree ===
    # Start from cleared parent subtree, then write rules at parent,
    # n_pos, newt_pos and copy in the four subtrees.
    gen_var, gen_split = _clear_subtree(var, split, jnp.int32(parent), hts)
    v_i_u = v_i.astype(var.dtype)
    c_i_s = c_i.astype(split.dtype)
    v_p_u = v_p.astype(var.dtype)
    c_p_s = c_p.astype(split.dtype)
    gen_var = gen_var.at[parent].set(v_i_u)
    gen_split = gen_split.at[parent].set(c_i_s)
    if n_pos < hts:
        gen_var = gen_var.at[n_pos].set(v_p_u)
        gen_split = gen_split.at[n_pos].set(c_p_s)
    if newt_pos < hts:
        gen_var = gen_var.at[newt_pos].set(v_p_u)
        gen_split = gen_split.at[newt_pos].set(c_p_s)
    # Place the four subtree copies.
    for src_root, dst_root in placements_general:
        if dst_root < hts:
            gen_var, gen_split = _copy_subtree(
                src_var_snap, src_split_snap,
                jnp.int32(src_root), jnp.int32(dst_root),
                gen_var, gen_split, hts,
            )
            # Wait — argument order!
            # _copy_subtree signature: (src_var, src_split, src_root,
            #                          dst_var, dst_split, dst_root, hts)
            # We passed dst_var/dst_split as last two var/splits before
            # dst_root. Fix below.

    # Re-do placements with correct signature.
    gen_var, gen_split = _clear_subtree(var, split, jnp.int32(parent), hts)
    gen_var = gen_var.at[parent].set(v_i_u)
    gen_split = gen_split.at[parent].set(c_i_s)
    if n_pos < hts:
        gen_var = gen_var.at[n_pos].set(v_p_u)
        gen_split = gen_split.at[n_pos].set(c_p_s)
    if newt_pos < hts:
        gen_var = gen_var.at[newt_pos].set(v_p_u)
        gen_split = gen_split.at[newt_pos].set(c_p_s)
    for src_root, dst_root in placements_general:
        if dst_root < hts:
            gen_var, gen_split = _copy_subtree(
                src_var_snap, src_split_snap,
                jnp.int32(src_root),
                gen_var, gen_split,
                jnp.int32(dst_root),
                hts,
            )

    # === R_cut: reduceleft / reduceright at depth-1 ===
    left_arm = 2 * parent
    right_arm = 2 * parent + 1
    gen_var, gen_split = _reduceleft(
        gen_var, gen_split, left_arm, v_i, c_i, hts
    )
    gen_var, gen_split = _reduceright(
        gen_var, gen_split, right_arm, v_i, c_i, hts
    )

    # === R_cut: splitleft / splitright at deeper levels ===
    if is_left_child:
        # splitleft on 2*n_pos+1; splitright on 2*newt_pos+1.
        gen_var, gen_split = _splitleft(
            gen_var, gen_split, 2 * n_pos + 1, v_i, c_i, hts
        )
        gen_var, gen_split = _splitright(
            gen_var, gen_split, 2 * newt_pos + 1, v_i, c_i, hts
        )
    else:
        gen_var, gen_split = _splitleft(
            gen_var, gen_split, 2 * newt_pos, v_i, c_i, hts
        )
        gen_var, gen_split = _splitright(
            gen_var, gen_split, 2 * n_pos, v_i, c_i, hts
        )

    # === Mergecounts (4) ===
    # All four mergecounts run on the post-reduce-and-split tree.
    M_vi_ci = _mergecount_table(gen_var, gen_split, v_i, c_i, hts)
    M_vp_cp = _mergecount_table(gen_var, gen_split, v_p, c_p, hts)

    if is_left_child:
        nws1 = _M_lookup(M_vi_ci, jnp.int32(2 * n_pos + 1), jnp.int32(2 * newt_pos + 1), hts)
        nws2 = _M_lookup(M_vi_ci, jnp.int32(2 * n_pos), jnp.int32(2 * newt_pos), hts)
        nwm1 = _M_lookup(M_vp_cp, jnp.int32(2 * newt_pos), jnp.int32(2 * newt_pos + 1), hts)
        nwm2 = _M_lookup(M_vp_cp, jnp.int32(2 * n_pos), jnp.int32(2 * n_pos + 1), hts)
    else:
        nws1 = _M_lookup(M_vi_ci, jnp.int32(2 * newt_pos), jnp.int32(2 * n_pos), hts)
        nws2 = _M_lookup(M_vi_ci, jnp.int32(2 * newt_pos + 1), jnp.int32(2 * n_pos + 1), hts)
        nwm1 = _M_lookup(M_vp_cp, jnp.int32(2 * newt_pos), jnp.int32(2 * newt_pos + 1), hts)
        nwm2 = _M_lookup(M_vp_cp, jnp.int32(2 * n_pos), jnp.int32(2 * n_pos + 1), hts)

    # === Execute the merges ===
    # merge1 at newt_pos with rule (v_p, c_p).
    # merge2 at n_pos with rule (v_p, c_p).
    k_m1, k_m2 = random.split(merge_key)
    gen_var, gen_split = _execute_merge_at_jax(
        gen_var, gen_split, newt_pos, v_p, c_p, hts, k_m1, M_vp_cp,
    )
    # Recompute M_vp_cp for the post-merge1 tree (it changes!).
    M_vp_cp_2 = _mergecount_table(gen_var, gen_split, v_p, c_p, hts)
    gen_var, gen_split = _execute_merge_at_jax(
        gen_var, gen_split, n_pos, v_p, c_p, hts, k_m2, M_vp_cp_2,
    )

    # === Twowaystoinvert ===
    l_child = 2 * parent
    r_child = 2 * parent + 1
    if l_child < hts and r_child < hts:
        twoways = (
            (gen_split[parent] != 0)
            & (gen_split[l_child] != 0)
            & (gen_split[r_child] != 0)
            & (gen_var[l_child] == gen_var[r_child])
            & (gen_split[l_child] == gen_split[r_child])
        )
    else:
        twoways = jnp.bool_(False)

    n_rot_Tp = _rotatable_count(gen_split).astype(jnp.float32)
    n_rot_Tp_ok = n_rot_Tp > 0

    # === Allowed predicate ===
    # OpenBT line 420-421: both siblings leaf → hardreject.
    if is_left_child:
        a, b = parent, 2 * parent + 1
    else:
        a, b = 2 * parent, parent
    if a < hts and b < hts:
        both_sib_leaf = (gen_split[a] == 0) & (gen_split[b] == 0)
    else:
        both_sib_leaf = jnp.bool_(False)

    allowed_general = (
        initial_ok
        & ~overflow_general_arr
        & n_rot_Tp_ok
        & ~both_sib_leaf
    )

    # === Log proposal ratio (general path) ===
    multiplicity = jnp.where(twoways, 2.0, 1.0)
    log_ratio_general = (
        jnp.log(multiplicity)
        + jnp.log(n_rot_T)
        - jnp.log(jnp.maximum(n_rot_Tp, 1.0))
        - jnp.log(nws1.astype(jnp.float32))
        - jnp.log(nws2.astype(jnp.float32))
        + jnp.log(nwm1.astype(jnp.float32))
        + jnp.log(nwm2.astype(jnp.float32))
    ).astype(jnp.float32)

    # === Same-var path ===
    # Layout:
    #   left-child: parent gets pivot's rule (same as parent rule);
    #               parent.l = pl; parent.r = sibling.
    #   right-child: parent gets pivot's rule; parent.l = sibling; parent.r = pr.
    sv_var, sv_split = _clear_subtree(var, split, jnp.int32(parent), hts)
    sv_var = sv_var.at[parent].set(v_i_u)
    sv_split = sv_split.at[parent].set(c_i_s)
    if is_left_child:
        sv_placements = [(pl, 2 * parent), (sibling, 2 * parent + 1)]
    else:
        sv_placements = [(sibling, 2 * parent), (pr, 2 * parent + 1)]
    sv_overflow = any(dst >= hts for _, dst in sv_placements)
    sv_overflow_arr = jnp.bool_(sv_overflow)
    for src_root, dst_root in sv_placements:
        if dst_root < hts:
            sv_var, sv_split = _copy_subtree(
                src_var_snap, src_split_snap,
                jnp.int32(src_root),
                sv_var, sv_split,
                jnp.int32(dst_root),
                hts,
            )
    n_rot_Tp_sv = _rotatable_count(sv_split).astype(jnp.float32)
    sv_ok = initial_ok & ~sv_overflow_arr & (n_rot_Tp_sv > 0)
    log_ratio_sv = (
        jnp.log(n_rot_T)
        - jnp.log(jnp.maximum(n_rot_Tp_sv, 1.0))
    ).astype(jnp.float32)

    # === Select between same-var / general / reject ===
    use_sv = same_var & sv_ok
    use_general = (~same_var) & allowed_general

    final_var = jnp.where(use_sv, sv_var, jnp.where(use_general, gen_var, var))
    final_split = jnp.where(
        use_sv, sv_split, jnp.where(use_general, gen_split, split)
    )
    final_log = jnp.where(
        use_sv,
        log_ratio_sv,
        jnp.where(use_general, log_ratio_general, jnp.float32(0.0)),
    )
    final_allowed = use_sv | use_general

    pivot_arr = jnp.asarray(pivot, dtype=var.dtype)
    return final_var, final_split, final_log, final_allowed, pivot_arr


# ---------------------------------------------------------------------------
# Public: _rotate_at_pivot (deterministic; pivot is Python int).
# ---------------------------------------------------------------------------


def _rotate_at_pivot(
    var_tree: UInt[Array, ' tree_size'],
    split_tree: UInt[Array, ' tree_size'],
    pivot: int | UInt[Array, ''],
    max_split: UInt[Array, ' p'],
    rng_seed: int = 0,
) -> tuple[
    UInt[Array, ' tree_size'],
    UInt[Array, ' tree_size'],
    Float32[Array, ''],
    Bool[Array, ''],
    UInt[Array, ''],
]:
    """Rotation at a STATIC Python-int pivot.

    Returns a 5-tuple
    ``(new_var_tree, new_split_tree, log_ratio, allowed, pivot_node)``.
    """
    var_j = jnp.asarray(var_tree)
    split_j = jnp.asarray(split_tree)
    max_split_j = jnp.asarray(max_split)
    pivot_int = int(pivot)
    key = random.key(int(rng_seed))
    return _rotate_at_pivot_jax(
        var_j, split_j, pivot_int, max_split_j, key
    )


# ---------------------------------------------------------------------------
# Public: propose_rotate (PRNG-driven pivot pick + rotation).
# ---------------------------------------------------------------------------


def propose_rotate(
    key: Key[Array, ''],
    var_tree: UInt[Array, ' tree_size'],
    split_tree: UInt[Array, ' tree_size'],
    max_split: UInt[Array, ' p'],
) -> tuple[
    UInt[Array, ' tree_size'],
    UInt[Array, ' tree_size'],
    Float32[Array, ''],
    Bool[Array, ''],
    UInt[Array, ''],
]:
    """Sample a uniform random pivot among non-root internal nodes and
    apply the rotation. Pure JAX — JIT- and vmap-compatible.

    Strategy: enumerate all candidate pivots (positions 2..hts-1), call
    ``_rotate_at_pivot_jax`` for each STATIC pivot, then select the
    appropriate result based on the randomly-chosen pivot index.
    """
    hts = split_tree.shape[0]
    k_pivot, k_merge = random.split(key)

    # Mask of rotatable positions.
    j = jnp.arange(hts)
    is_rot = (j >= 2) & (split_tree != 0)
    n_rot = jnp.sum(is_rot).astype(jnp.int32)

    # Sample a uniform index in [0, n_rot). When n_rot == 0, return
    # allowed=False with the original tree.
    has_rot = n_rot > 0

    # Pick a pivot via cumulative-sum + searchsorted, bartz idiom.
    ecdf = jnp.cumsum(is_rot.astype(jnp.int32))
    u = random.randint(k_pivot, (), 0, jnp.maximum(n_rot, 1))
    chosen_pivot = jnp.searchsorted(
        ecdf, u, side='right', method='compare_all'
    ).astype(jnp.int32)
    # chosen_pivot is the index of the (u+1)-th non-zero entry (0-indexed).

    # Run the rotation for every static candidate pivot and stack.
    var_results = []
    split_results = []
    log_results = []
    allowed_results = []

    for static_pivot in range(2, hts):
        v_out, s_out, lr_out, al_out, _ = _rotate_at_pivot_jax(
            var_tree, split_tree, static_pivot, max_split, k_merge
        )
        var_results.append(v_out)
        split_results.append(s_out)
        log_results.append(lr_out)
        allowed_results.append(al_out)

    if hts > 2:
        var_stack = jnp.stack(var_results)  # (hts-2, hts)
        split_stack = jnp.stack(split_results)
        log_stack = jnp.stack(log_results)
        allowed_stack = jnp.stack(allowed_results)
        # chosen_pivot - 2 is the index into the stack.
        idx_in_stack = jnp.clip(chosen_pivot - 2, 0, hts - 3)
        out_var = var_stack[idx_in_stack]
        out_split = split_stack[idx_in_stack]
        out_log = log_stack[idx_in_stack]
        out_allowed = allowed_stack[idx_in_stack]
    else:
        out_var = var_tree
        out_split = split_tree
        out_log = jnp.float32(0.0)
        out_allowed = jnp.bool_(False)

    # When no rotatable nodes, override.
    out_var = jnp.where(has_rot, out_var, var_tree)
    out_split = jnp.where(has_rot, out_split, split_tree)
    out_log = jnp.where(has_rot, out_log, jnp.float32(0.0))
    out_allowed = jnp.where(has_rot, out_allowed, jnp.bool_(False))
    out_pivot = jnp.where(has_rot, chosen_pivot.astype(var_tree.dtype),
                          jnp.asarray(0, dtype=var_tree.dtype))

    return out_var, out_split, out_log, out_allowed, out_pivot
