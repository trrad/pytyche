"""End-to-end LML wrapper parity test.

For each of N_FIXTURES random rotations:
1. Generate synthetic data (X, leaf_tree, resid).
2. Build a pre-rotation tree.
3. Apply rotation kernel to get a post-rotation tree.
4. Compute pre_leaf_indices and post_leaf_indices.
5. Run bartz's `_full_recompute_log_lk_ratio_uv` end-to-end → `bartz_ratio`.
6. Compute an independent NumPy reference of the same ratio.
7. Send per-leaf stats through OpenBT shim → `openbt_ratio`.
8. Three-way compare bartz_ratio vs numpy_ref vs openbt_ratio.

Catalog disagreements with case detail. Varies σ, τ, n_obs, leaf_tree
across fixtures so we sample diverse inputs to the wrapper.
"""
from __future__ import annotations

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._step import _full_recompute_log_lk_ratio_uv
from bartz.mcmcstep._rotate import _rotate_at_pivot_jax

SHIM = "/var/home/tim/projects/openbt/shim/lml_compare"
HTS = 32
TREE_SIZE = 64
P = 4
N_FIXTURES = 50
SEEDS_PER_FIXTURE = 8

rng_global = np.random.default_rng(20260515)


def gen_random_tree(rng, n_internals):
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
    n = X.shape[0]
    hts = var.shape[0]
    pos = np.ones(n, dtype=np.int32)
    while True:
        in_internal = pos < hts
        active_idx = np.where(in_internal)[0]
        if active_idx.size == 0:
            break
        still_internal = (split[pos[active_idx]] != 0)
        active_idx = active_idx[still_internal]
        if active_idx.size == 0:
            break
        for i in active_idx:
            p = pos[i]
            v_p = var[p]
            c_p = split[p]
            pos[i] = 2 * p + (1 if X[i, v_p] >= c_p else 0)
    return pos


def per_leaf_stats(leaf_assign, partial, tree_size):
    n = np.zeros(tree_size, dtype=np.int64)
    s = np.zeros(tree_size, dtype=np.float64)
    for i in range(len(leaf_assign)):
        leaf = leaf_assign[i]
        n[leaf] += 1
        s[leaf] += partial[i]
    return n, s


def numpy_lml_ratio(n_pre, s_pre, n_post, s_post, sigma, tau):
    """Reference NumPy computation of log_lk_ratio = lml(post) - lml(pre).

    Uses bartz's formula (which drops +0.5*log(sigma^2) per leaf):
      sigma2_eff = sigma2 + n_j * sigma_mu2
      log_m_j = -0.5*log(sigma2_eff) + 0.5*(sigma_mu2/sigma2)*s^2/sigma2_eff
    Sum over all tree_size positions (empty leaves with n=0 contribute
    -0.5*log(sigma2) — constant that cancels in same-tree-size ratio).
    """
    sigma2 = sigma ** 2
    sigma_mu2 = tau ** 2

    def lml(n_arr, s_arr):
        sigma2_eff = sigma2 + n_arr * sigma_mu2
        log_det = -0.5 * np.log(sigma2_eff)
        data = 0.5 * (sigma_mu2 / sigma2) * (s_arr ** 2) / sigma2_eff
        return float(np.sum(log_det + data))

    return lml(n_post, s_post) - lml(n_pre, s_pre)


def openbt_lml(n_per_leaf, s_per_leaf, sigma, tau):
    """Build shim spec and call. OpenBT's formula keeps +0.5*log(sigma^2)
    per leaf, which differs from bartz's by a constant when leaf counts
    differ. For SAME tree size, the ratio matches bartz exactly."""
    leaves = [(int(n), float(s)) for n, s in zip(n_per_leaf, s_per_leaf)
              if n > 0]
    if not leaves:
        return 0.0
    n_leaves = len(leaves)
    parts = [f"{sigma}", f"{tau}", str(n_leaves)]
    for n_j, s_j in leaves:
        parts.append(f"{s_j} {n_j}")
    spec = " ".join(parts)
    res = subprocess.run(
        [SHIM], input=spec + "\n", capture_output=True, text=True,
        check=False, timeout=30,
    )
    line = res.stdout.strip()
    if not line.startswith("total_lml="):
        return float("nan")
    return float(line.split("=")[1])


def main():
    print(f"LML wrapper parity test: {N_FIXTURES} fixtures × "
          f"{SEEDS_PER_FIXTURE} seeds")
    print()

    rotate_fn = jax.jit(_rotate_at_pivot_jax)
    max_split_jax = jnp.full(P, 10, dtype=jnp.uint8)

    cases_analyzed = 0
    cases_skipped = 0
    bn_diffs = []  # bartz vs numpy reference
    bo_diffs = []  # bartz vs openbt shim ratio
    no_diffs = []  # numpy vs openbt shim ratio
    worst_cases = []  # for display

    for fi in range(N_FIXTURES):
        rng = np.random.default_rng(20260515 + fi)

        # Vary fixture parameters
        n_obs = int(rng.integers(200, 3000))
        sigma = float(rng.uniform(0.1, 1.0))
        tau = float(rng.uniform(0.1, 0.8))
        n_int = int(rng.integers(3, 11))

        X = rng.uniform(0, 10, size=(n_obs, P)).astype(np.float32)
        resid = rng.normal(0, sigma, size=n_obs).astype(np.float32)
        leaf_tree = rng.normal(0, tau, size=TREE_SIZE).astype(np.float32)

        var, split = gen_random_tree(rng, n_int)
        pivots = [i for i in range(2, HTS) if split[i] != 0]
        if not pivots:
            cases_skipped += SEEDS_PER_FIXTURE
            continue
        pivot = int(rng.choice(pivots))

        pre_leaf_idx = assign_leaves(var, split, X)

        error_cov_inv = float(1.0 / (sigma ** 2))
        leaf_prior_cov_inv = float(1.0 / (tau ** 2))

        for seed in range(SEEDS_PER_FIXTURE):
            key = jax.random.key(seed)
            nv, ns, _, ok, _ = rotate_fn(
                jnp.asarray(var), jnp.asarray(split),
                jnp.int32(pivot), max_split_jax, key,
            )
            if not bool(ok):
                cases_skipped += 1
                continue
            nv_np = np.asarray(nv)
            ns_np = np.asarray(ns)
            post_leaf_idx = assign_leaves(nv_np, ns_np, X)

            # --- BARTZ wrapper end-to-end ---
            bartz_ratio = float(_full_recompute_log_lk_ratio_uv(
                resid=jnp.asarray(resid),
                leaf_tree=jnp.asarray(leaf_tree),
                pre_leaf_indices=jnp.asarray(pre_leaf_idx.astype(np.uint32)),
                post_leaf_indices=jnp.asarray(post_leaf_idx.astype(np.uint32)),
                prec_scale=None,
                tree_size=TREE_SIZE,
                resid_num_batches=None,
                mesh=None,
                error_cov_inv=jnp.float32(error_cov_inv),
                leaf_prior_cov_inv=jnp.float32(leaf_prior_cov_inv),
            ))

            # --- NUMPY reference (independent) ---
            full_partial = resid + leaf_tree[pre_leaf_idx]
            n_pre, s_pre = per_leaf_stats(pre_leaf_idx, full_partial, TREE_SIZE)
            n_post, s_post = per_leaf_stats(post_leaf_idx, full_partial, TREE_SIZE)
            numpy_ratio = numpy_lml_ratio(n_pre, s_pre, n_post, s_post, sigma, tau)

            # --- OPENBT shim ratio ---
            lml_o_pre = openbt_lml(n_pre, s_pre, sigma, tau)
            lml_o_post = openbt_lml(n_post, s_post, sigma, tau)
            openbt_ratio = lml_o_post - lml_o_pre

            cases_analyzed += 1
            bn = abs(bartz_ratio - numpy_ratio)
            bo = abs(bartz_ratio - openbt_ratio)
            no = abs(numpy_ratio - openbt_ratio)
            bn_diffs.append(bn)
            bo_diffs.append(bo)
            no_diffs.append(no)

            if bn > 1e-3:
                worst_cases.append({
                    "fi": fi, "pivot": pivot, "seed": seed,
                    "n_obs": n_obs, "sigma": sigma, "tau": tau,
                    "bartz_ratio": bartz_ratio,
                    "numpy_ratio": numpy_ratio,
                    "openbt_ratio": openbt_ratio,
                    "bn_diff": bartz_ratio - numpy_ratio,
                    "bo_diff": bartz_ratio - openbt_ratio,
                    "no_diff": numpy_ratio - openbt_ratio,
                })

        if (fi + 1) % 10 == 0:
            print(f"  [{fi+1}/{N_FIXTURES}] analyzed={cases_analyzed} "
                  f"skipped={cases_skipped}", flush=True)

    print()
    print(f"=== AGGREGATE ({cases_analyzed} cases, {cases_skipped} skipped) ===")
    if not cases_analyzed:
        return

    for name, diffs in [("bartz - numpy", bn_diffs),
                         ("bartz - openbt", bo_diffs),
                         ("numpy - openbt", no_diffs)]:
        print(f"\n  {name}:")
        print(f"    mean={np.mean(diffs):.6e}  median={np.median(diffs):.6e}  "
              f"max={max(diffs):.6e}")
        for thr in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]:
            agree = sum(1 for d in diffs if d < thr)
            print(f"    agree < {thr:.0e}: {agree}/{len(diffs)} "
                  f"({100*agree/len(diffs):.1f}%)")

    if worst_cases:
        print(f"\n=== WORST CASES (|bartz - numpy| > 1e-3) ===")
        for c in sorted(worst_cases, key=lambda x: -abs(x["bn_diff"]))[:10]:
            print(f"  fi={c['fi']} pivot={c['pivot']} seed={c['seed']} "
                  f"n={c['n_obs']} σ={c['sigma']:.3f} τ={c['tau']:.3f}")
            print(f"    bartz={c['bartz_ratio']:+.4f} numpy={c['numpy_ratio']:+.4f} "
                  f"openbt={c['openbt_ratio']:+.4f}")
            print(f"    bn_diff={c['bn_diff']:+.6f} bo_diff={c['bo_diff']:+.6f} "
                  f"no_diff={c['no_diff']:+.6f}")


if __name__ == "__main__":
    main()
