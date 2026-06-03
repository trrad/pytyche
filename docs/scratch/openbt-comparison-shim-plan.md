# Bartz vs OpenBT case-by-case comparison — shim plan

## Why

Two real bugs in bartz's rotation/prior were identified and fixed by the
2026-05-14 term-by-term audit, but only ~20% of the cell B cov90 gap to
OpenBT closed. Median cell C unchanged. **The dominant driver of bartz's
incorrect directional behavior under rotation/perturb-CV is still
unidentified.**

Direct side-by-side comparison on identical inputs is the next probe.
The audit found two bugs in the math; we now need to find what the *chain
dynamics* are doing differently in practice. That requires running both
implementations on the same state and looking at where they diverge.

## Reference locations (post 2026-05-14 relocation)

- OpenBT source: `/var/home/tim/projects/openbt/src/`
- OpenBT binaries: `/var/home/tim/projects/openbt/bin/openbtcli`,
  `/var/home/tim/projects/openbt/bin/openbtpred`
- OpenBT golden runs: `/var/home/tim/projects/pytyche/runs/openbt-golden/`
- Pratola 2016 text extract: `/var/home/tim/projects/openbt/docs/pratola-2016.txt`

## Comparison scope tiers

### Tier 1 — single rotation, hand-crafted fixture

Input: a specific (var_tree, split_tree, X, y, σ², pivot, RNG state).

Output (both implementations):
- Post-rotation tree (structurally, position by position)
- log_ratio components: prior, proposal (rotation-node prob, mergecount factors), lml
- accept/reject decision
- Component subvalues: nws_1, nws_2, nwm_1, nwm_2, twowaystoinvert flag, allowed flag

Compare term by term. **Find the first numerical divergence.**

### Tier 2 — sweep across small/medium fixtures

Run tier 1 over a sweep of:
- d=3, d=4, d=5 trees
- All pivots admissible at each tree
- Several X/y data configurations (random + structured)

This catches bugs that only manifest at specific tree shapes or data
configurations.

### Tier 3 — chain-level synchronized comparison

Start both implementations from the same initial tree and the same data.
Step both chains forward. After each step, compare the full forest state.

Challenge: bartz and OpenBT have completely different RNG protocols. To
synchronize, either:
- **Replay**: log OpenBT's per-step decisions (which tree, which move,
  which pivot, accept/reject), feed those decisions into bartz as forced
  moves, compare per-step bartz state to OpenBT state.
- **Force-accept divergence**: at each step force both chains to make the
  same algorithmic decision (e.g., both rotate at the same pivot,
  both accept), compare state.

Replay is more faithful to OpenBT but requires logging instrumentation.
Force-accept divergence is simpler but only tests a deterministic subset
of the chain dynamics.

## Implementation architecture

### Driver program

`/var/home/tim/projects/openbt/shim/compare_rotation.cpp` — a small C++
program that links against OpenBT's compiled sources. Takes JSON input on
stdin, emits JSON output on stdout.

Input JSON schema:
```json
{
  "var_tree": [0, 1, 2, ...],       // heap-encoded, var per position
  "split_tree": [0, 5, 3, ...],     // heap-encoded, cutpoint per position
  "X": [[...], [...]],              // p × n predictors (uint cutpoint encoding)
  "y": [...],                       // n responses
  "sigma2": 0.1,
  "leaf_prior_var": 0.245,
  "p_nonterminal_alpha": 0.95,
  "p_nonterminal_beta": 2.0,
  "max_split": [10, 10, ...],       // per-variable max cutpoint
  "pivot": 4                         // which node to rotate at
}
```

Output JSON schema:
```json
{
  "rotated_var_tree": [...],
  "rotated_split_tree": [...],
  "log_ratio": -1.234,
  "log_ratio_components": {
    "prior_ratio": -0.5,
    "proposal_rotation_node": 0.1,
    "proposal_merge": 0.0,
    "lml_ratio": -0.8
  },
  "merge_counts": {"nws_1": 2, "nws_2": 1, "nwm_1": 1, "nwm_2": 1},
  "twowaystoinvert": false,
  "allowed": true,
  "n_rot_T": 3,
  "n_rot_Tp": 4
}
```

### Bartz side

`/var/home/tim/projects/pytyche/scripts/expl/compare_rotation_bartz.py` —
takes the same JSON input, builds the bartz state, calls `propose_rotate`
at the given pivot, emits the same JSON output structure.

For pivot-specific control bartz already supports: `_rotate_at_pivot`
takes a pivot integer directly.

### Comparison harness

`/var/home/tim/projects/pytyche/scripts/expl/compare_rotation.py` —
generates fixture cases, invokes both bartz and the C++ driver, computes
per-term diffs, prints a structured summary.

## Build & dependencies

- OpenBT compiles with `make` in `/var/home/tim/projects/openbt/src/`
  (already verified). The driver just needs `g++ -I.` against those
  headers and to link against the relevant `.o` files.
- The driver doesn't need MPI — single-threaded is fine for comparisons.
  May need to `#undef _OPENMPI` or build without MPI.
- JSON parsing: use a header-only library like `nlohmann/json.hpp` (single
  include, no link). Add as a vendored header in `openbt/shim/vendor/`.

## OpenBT's tree API — what we need

From scanning `/var/home/tim/projects/openbt/src/tree.cpp`:

- `tree` class is pointer-based. Nodes have `l`, `r`, `p`, `v`, `c` members.
- `tree::tree_p` is a typedef for `tree *`.
- `birth(node_id, v, c)` grows a node into an internal split.
- Building a tree from a heap encoding: traverse the heap in BFS order,
  call `birth` on each internal slot.

OpenBT's `brt::rot` (brtmoves.cpp:305-596) picks a random pivot from the
rotatable-nodes list. To control the pivot deterministically, either:
- Mock the RNG to force `gen.uniform()` to return a specific value such
  that `floor(u * rnodes.size()) == target_index`, OR
- Extract the rotation logic to a `rot_at_pivot(target_pivot, ...)` helper
  that we call directly. Cleaner.

The bulk of `brt::rot` is post-pivot-selection (lines 357-596); we can
factor that out without modifying the chain-level behavior.

## Risks / unknowns

- OpenBT's compile may need `_OPENMPI` define removal to build without MPI.
  Check the Makefile.
- OpenBT's `brt` class has many virtual methods — we may need to use
  `mbrt` (the regression-specific subclass) directly with stub data
  structures.
- The `sigma2` plumbing in OpenBT is via `mbrt`'s `t.tp.sigma2_y` or
  similar — need to trace where it lives.
- Building `brt::rot` to take a pivot directly requires understanding the
  full state setup (xinfo, data, sigma, prior params). This is more code
  than just calling a function.

## Order

1. Read OpenBT's brt + mbrt construction to understand the minimal state
   setup needed.
2. Build a tier-1 driver that calls `brt::rot` (with mocked RNG to force
   a specific pivot) on a hand-built input. Verify the output makes sense
   against the existing bartz d=5 same-var fixture
   (`/tmp/diag_samevar_deep.py`).
3. Extend to JSON input/output for sweep automation.
4. Run tier-2 sweep.
5. Build tier 3 if tier 2 hasn't surfaced the bug.

## Out of scope (for this comparison)

- Multi-tree chain dynamics (we'd be running 200-tree forests in tier 3
  but the comparison is per-step, not full-chain).
- σ² Gibbs update — assumed identical for now; revisit if tier 1/2 results
  point that way.
- pymc-bart comparison.
