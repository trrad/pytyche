"""LML parity test: bartz vs OpenBT log_lk_ratio over random rotations.

For each of N_FIXTURES random rotation fixtures:
1. Generate synthetic data (n=2000 Friedman-like).
2. Build a pre-rotation tree (heap-encoded).
3. Run rotation kernel to get a post-rotation tree.
4. Assign each obs to a leaf in BOTH pre and post trees.
5. Compute per-leaf sufficient stats (n_j, s_j) for both trees.
6. Compute lml(pre), lml(post) using:
   (a) bartz's _full_marginal_lml_uv formula.
   (b) OpenBT mbrt::lm() via shim.
7. log_lk_ratio = lml(post) - lml(pre) in each implementation.
8. Compare; catalog disagreements.

Repeated across multiple seeds to ensure differences aren't PRNG noise
but reflect real formula divergence.
"""
from __future__ import annotations

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._step import _full_marginal_lml_uv
from bartz.mcmcstep._rotate import _rotate_at_pivot_jax

SHIM = "/var/home/tim/projects/openbt/shim/lml_compare"
HTS = 32           # max_depth=6 → 32 internal slots
TREE_SIZE = 64     # leaf_tree size = 2 * HTS for max_depth=6
N_OBS = 2000
P = 4  # number of variables (use small p like our other tests)
SIGMA = 0.32  # std dev of residual noise (Friedman σ² = 0.1)
TAU = 0.5    # leaf prior std
N_FIXTURES = 30
N_SEEDS = 4

# Random data
rng_global = np.random.default_rng(20260515)


def gen_random_tree(rng, n_internals):
    """Generate a random heap-encoded tree."""
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.integers(0, P)
    split[1] = rng.integers(1, 9)
    cnt = 1
    while cnt < n_internals:
        leaves = [i for i in range(2, HTS)
                  if split[i // 2] != 0 and split[i] == 0]
        if not leaves:
            break
        pos = rng.choice(leaves)
        var[pos] = rng.integers(0, P)
        split[pos] = rng.integers(1, 9)
        cnt += 1
    return var, split


def assign_leaves(var, split, X):
    """For each row of X, return the heap position of the leaf reached.
    Positions >= HTS are leaves (in leaf_tree); positions < HTS with
    split==0 are also leaves."""
    n = X.shape[0]
    hts = var.shape[0]
    pos = np.ones(n, dtype=np.int32)
    while True:
        in_internal = pos < hts
        active_idx = np.where(in_internal)[0]
        if active_idx.size == 0:
            break
        # For positions in [0, hts), check if split != 0 (still internal)
        still_internal = (split[pos[active_idx]] != 0)
        active_idx = active_idx[still_internal]
        if active_idx.size == 0:
            break
        # Descend one level
        for i in active_idx:
            p = pos[i]
            v_p = var[p]
            c_p = split[p]
            # bartz convention: x[v] >= split → right
            pos[i] = 2 * p + (1 if X[i, v_p] >= c_p else 0)
    return pos


def per_leaf_stats(leaf_assign, partial, hts):
    """Compute (n_per_leaf, s_per_leaf) of length hts."""
    n = np.zeros(hts, dtype=np.int64)
    s = np.zeros(hts, dtype=np.float64)
    for i, leaf in enumerate(leaf_assign):
        n[leaf] += 1
        s[leaf] += partial[i]
    return n, s


def call_shim_batch(specs):
    """Run lml_compare on multiple specs at once."""
    res = subprocess.run(
        [SHIM], input="\n".join(specs) + "\n",
        capture_output=True, text=True, check=False, timeout=60,
    )
    lines = res.stdout.strip().splitlines()
    out = []
    for line in lines:
        if line.startswith("total_lml="):
            out.append(float(line.split("=")[1]))
        else:
            out.append(float("nan"))
    return out


def bartz_lml(n_per_leaf, s_per_leaf, sigma, tau):
    """Compute bartz's _full_marginal_lml_uv on per-leaf stats."""
    n_jnp = jnp.asarray(n_per_leaf.astype(np.float32))
    s_jnp = jnp.asarray(s_per_leaf.astype(np.float32))
    error_cov_inv = jnp.float32(1.0 / (sigma ** 2))
    leaf_prior_cov_inv = jnp.float32(1.0 / (tau ** 2))
    return float(_full_marginal_lml_uv(
        s_jnp, n_jnp, error_cov_inv, leaf_prior_cov_inv,
    ))


def openbt_lml(n_per_leaf, s_per_leaf, sigma, tau):
    """Build shim spec and call. Only includes leaves with n_j > 0."""
    leaves = [(int(n), float(s)) for n, s in zip(n_per_leaf, s_per_leaf)
              if n > 0]
    n_leaves = len(leaves)
    if n_leaves == 0:
        return 0.0
    parts = [f"{sigma}", f"{tau}", str(n_leaves)]
    for n_j, s_j in leaves:
        parts.append(f"{s_j} {n_j}")
    spec = " ".join(parts)
    res = call_shim_batch([spec])
    return res[0]


def main():
    print(f"LML parity test: {N_FIXTURES} fixtures × {N_SEEDS} seeds")
    print(f"  n={N_OBS}, p={P}, sigma={SIGMA}, tau={TAU}, hts={HTS}")
    print()

    # Synthetic data: random X, random partial residual r.
    X = rng_global.uniform(0, 10, size=(N_OBS, P)).astype(np.float32)
    r = rng_global.normal(0, 1, size=N_OBS).astype(np.float32)

    max_split = jnp.full(P, 10, dtype=jnp.uint8)
    rotate_fn = jax.jit(_rotate_at_pivot_jax)

    cases_analyzed = 0
    cases_agree = 0
    disagreements = []

    for fi in range(N_FIXTURES):
        rng = np.random.default_rng(20260515 + fi)
        n_int = rng.integers(3, 10)
        var, split = gen_random_tree(rng, n_int)
        pivots = [i for i in range(2, HTS) if split[i] != 0]
        if not pivots:
            continue
        pivot = int(rng.choice(pivots))

        # Pre-rotation: stats from this tree
        leaf_pre = assign_leaves(var, split, X)
        n_pre, s_pre = per_leaf_stats(leaf_pre, r, TREE_SIZE)
        lml_b_pre = bartz_lml(n_pre, s_pre, SIGMA, TAU)
        lml_o_pre = openbt_lml(n_pre, s_pre, SIGMA, TAU)
        diff_pre = lml_b_pre - lml_o_pre

        for seed in range(N_SEEDS):
            key = jax.random.key(seed)
            nv, ns, _, ok, _ = rotate_fn(
                jnp.asarray(var), jnp.asarray(split),
                jnp.int32(pivot), max_split, key,
            )
            if not bool(ok):
                continue
            nv_np = np.asarray(nv)
            ns_np = np.asarray(ns)
            leaf_post = assign_leaves(nv_np, ns_np, X)
            n_post, s_post = per_leaf_stats(leaf_post, r, TREE_SIZE)
            lml_b_post = bartz_lml(n_post, s_post, SIGMA, TAU)
            lml_o_post = openbt_lml(n_post, s_post, SIGMA, TAU)
            diff_post = lml_b_post - lml_o_post

            ratio_b = lml_b_post - lml_b_pre
            ratio_o = lml_o_post - lml_o_pre
            ratio_diff = ratio_b - ratio_o

            cases_analyzed += 1
            disagreements.append({
                "fi": fi, "pivot": pivot, "seed": seed,
                "lml_b_pre": lml_b_pre, "lml_o_pre": lml_o_pre,
                "diff_pre": diff_pre,
                "lml_b_post": lml_b_post, "lml_o_post": lml_o_post,
                "diff_post": diff_post,
                "ratio_b": ratio_b, "ratio_o": ratio_o,
                "ratio_diff": ratio_diff,
                "n_pre_nonzero": int((n_pre > 0).sum()),
                "n_post_nonzero": int((n_post > 0).sum()),
            })
            agrees = abs(ratio_diff) < 1e-3
            if agrees:
                cases_agree += 1
            if not agrees:
                pass

        if (fi + 1) % 5 == 0:
            print(f"  [{fi+1}/{N_FIXTURES}] analyzed={cases_analyzed} agree={cases_agree} "
                  f"disagree={cases_analyzed - cases_agree}", flush=True)

    print()
    print(f"=== AGGREGATE ===")
    print(f"  cases analyzed:        {cases_analyzed}")
    print(f"  ratio agreement (<1e-3): {cases_agree}/{cases_analyzed} "
          f"({100*cases_agree/max(cases_analyzed,1):.2f}%)")

    # All cases' absolute ratio diffs
    all_diffs = [abs(d["ratio_diff"]) for d in disagreements]
    if all_diffs:
        print(f"  ratio_diff stats: mean={np.mean(all_diffs):.6e} "
              f"median={np.median(all_diffs):.6e} "
              f"max={max(all_diffs):.6e}")
        thresholds = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
        for thr in thresholds:
            agree_n = sum(1 for d in all_diffs if d < thr)
            print(f"    agreement < {thr:.0e}: {agree_n}/{len(all_diffs)} "
                  f"({100*agree_n/len(all_diffs):.1f}%)")

    bad_disagreements = [d for d in disagreements if abs(d["ratio_diff"]) >= 1e-3]
    if bad_disagreements:
        diffs = [abs(d["ratio_diff"]) for d in bad_disagreements]
        print(f"  bad disagreement diffs: mean={np.mean(diffs):.6f} "
              f"max={max(diffs):.6f}")
        print()
        print(f"=== TOP 10 BAD DISAGREEMENTS ===")
        for d in sorted(bad_disagreements, key=lambda x: -abs(x["ratio_diff"]))[:10]:
            print(f"  fi={d['fi']} pivot={d['pivot']} seed={d['seed']}: "
                  f"ratio_b={d['ratio_b']:.5f} ratio_o={d['ratio_o']:.5f} "
                  f"Δ={d['ratio_diff']:+.5f}")
            print(f"    pre:  lml_b={d['lml_b_pre']:.4f} lml_o={d['lml_o_pre']:.4f} "
                  f"diff={d['diff_pre']:+.4f}  n_leaves={d['n_pre_nonzero']}")
            print(f"    post: lml_b={d['lml_b_post']:.4f} lml_o={d['lml_o_post']:.4f} "
                  f"diff={d['diff_post']:+.4f}  n_leaves={d['n_post_nonzero']}")


if __name__ == "__main__":
    main()
