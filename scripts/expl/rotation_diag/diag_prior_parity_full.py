"""Prior parity test over real rotations.

For each of N_FIXTURES random rotations:
1. Generate random pre-rotation tree (heap-encoded, 0-based vars).
2. Apply rotation kernel to get a post-rotation tree.
3. Compute bartz's log_prior(pre), log_prior(post) via
   `_log_prior_for_tree`; ratio = post - pre.
4. Compute OpenBT's log_prior via `prior_compare` shim; ratio = post - pre.
5. Three-way compare (bartz, openbt) — looking for systematic bias.
"""
from __future__ import annotations

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/var/home/tim/projects/bartz-ref/src")
from bartz.mcmcstep._step import _log_prior_for_tree
from bartz.mcmcstep._state import make_p_nonterminal
from bartz.mcmcstep._rotate import _rotate_at_pivot_jax
from bartz.grove import tree_depths

SHIM = "/var/home/tim/projects/openbt/shim/prior_compare"
HTS = 32  # max_depth=6 → 32 internal slots
TREE_SIZE = 64  # leaf_tree size = 2*HTS
P = 4
ALPHA = 0.95
BETA = 2.0
MAX_DEPTH = 6
NUM_CUTS = 10  # 10 distinct cutpoint indices

N_FIXTURES = 100
SEEDS_PER_FIXTURE = 4


def gen_random_tree(rng, n_internals):
    """Generate random tree with 0-based vars."""
    var = np.zeros(HTS, dtype=np.uint8)
    split = np.zeros(HTS, dtype=np.uint8)
    var[1] = rng.integers(0, P)
    split[1] = rng.integers(1, NUM_CUTS + 1)
    cnt = 1
    while cnt < n_internals:
        leaves = [i for i in range(2, HTS)
                  if split[i // 2] != 0 and split[i] == 0]
        if not leaves:
            break
        pos = rng.choice(leaves)
        var[pos] = rng.integers(0, P)
        split[pos] = rng.integers(1, NUM_CUTS + 1)
        cnt += 1
    return var, split


def to_openbt_spec(var, split):
    """Build prior_compare shim spec. Converts 0-based var → 1-based."""
    internals = []
    for i in range(1, HTS):
        if split[i] != 0:
            internals.append((int(var[i]) + 1, int(split[i]), i))
    internals.sort(key=lambda x: x[2])
    parts = [str(len(internals)), str(P), str(NUM_CUTS),
             str(ALPHA), str(BETA)]
    for v, c, id_ in internals:
        parts.append(f"{v} {c} {id_}")
    return " ".join(parts)


def call_shim_batch(specs):
    """Call prior_compare on multiple specs, return total log_prior per spec."""
    res = subprocess.run(
        [SHIM], input="\n".join(specs) + "\n",
        capture_output=True, text=True, check=False, timeout=300,
    )
    out = res.stdout.strip()
    results = []
    current_total = None
    for line in out.splitlines():
        if line.startswith("TOTAL log_prior="):
            current_total = float(line.split("=")[1])
        elif line == "---":
            results.append(current_total if current_total is not None
                           else float("nan"))
            current_total = None
    # Pad if fewer outputs than expected
    while len(results) < len(specs):
        results.append(float("nan"))
    return results


_log_prior_jit = jax.jit(_log_prior_for_tree)


def bartz_log_prior(var, split, max_split_jax, p_propose_grow):
    """Compute bartz's _log_prior_for_tree (JIT'd for speed)."""
    return float(_log_prior_jit(
        jnp.asarray(var), jnp.asarray(split),
        max_split_jax, p_propose_grow,
    ))


def main():
    print(f"Prior parity over real rotations: {N_FIXTURES} fixtures × "
          f"{SEEDS_PER_FIXTURE} seeds")
    print()

    rotate_fn = jax.jit(_rotate_at_pivot_jax)
    max_split_jax = jnp.full(P, NUM_CUTS, dtype=jnp.uint8)
    p_nonterminal = make_p_nonterminal(MAX_DEPTH, ALPHA, BETA)
    p_propose_grow = p_nonterminal[tree_depths(HTS)]

    cases_analyzed = 0
    cases_skipped = 0
    ratio_diffs = []  # bartz_ratio - openbt_ratio
    worst_cases = []

    # Collect all pre/post specs upfront and run shim in one batch
    all_pre_specs = []
    all_post_specs = []
    case_metadata = []  # (fi, pivot, seed, bartz_pre, bartz_post)

    for fi in range(N_FIXTURES):
        rng = np.random.default_rng(20260515 + fi)
        n_int = int(rng.integers(3, 11))
        var, split = gen_random_tree(rng, n_int)
        pivots = [i for i in range(2, HTS) if split[i] != 0]
        if not pivots:
            cases_skipped += SEEDS_PER_FIXTURE
            continue
        pivot = int(rng.choice(pivots))

        bartz_pre = bartz_log_prior(var, split, max_split_jax, p_propose_grow)
        pre_spec = to_openbt_spec(var, split)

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
            # Heap may include OOB positions (>=HTS) for over-depth rotations;
            # truncate (only positions 0..HTS-1 matter for prior).
            bartz_post = bartz_log_prior(
                nv_np[:HTS], ns_np[:HTS], max_split_jax, p_propose_grow,
            )
            post_spec = to_openbt_spec(nv_np[:HTS], ns_np[:HTS])

            all_pre_specs.append(pre_spec)
            all_post_specs.append(post_spec)
            case_metadata.append({
                "fi": fi, "pivot": pivot, "seed": seed,
                "bartz_pre": bartz_pre, "bartz_post": bartz_post,
                "n_pre_internals": int((split != 0).sum()),
                "n_post_internals": int((ns_np[:HTS] != 0).sum()),
            })

        if (fi + 1) % 20 == 0:
            print(f"  [{fi+1}/{N_FIXTURES}] queued {len(case_metadata)} cases", flush=True)

    print(f"\nQueued {len(case_metadata)} cases. Calling OpenBT shim in batch...")
    openbt_pre = call_shim_batch(all_pre_specs)
    openbt_post = call_shim_batch(all_post_specs)
    print(f"Shim done. Analyzing...")

    for i, meta in enumerate(case_metadata):
        if not (np.isfinite(openbt_pre[i]) and np.isfinite(openbt_post[i])):
            cases_skipped += 1
            continue
        bartz_ratio = meta["bartz_post"] - meta["bartz_pre"]
        openbt_ratio = openbt_post[i] - openbt_pre[i]
        diff = bartz_ratio - openbt_ratio

        cases_analyzed += 1
        ratio_diffs.append(diff)

        if abs(diff) > 0.05:
            worst_cases.append({
                **meta,
                "openbt_pre": openbt_pre[i],
                "openbt_post": openbt_post[i],
                "bartz_ratio": bartz_ratio,
                "openbt_ratio": openbt_ratio,
                "diff": diff,
            })

    print(f"\n=== AGGREGATE ({cases_analyzed} cases, {cases_skipped} skipped) ===")
    if not cases_analyzed:
        return

    diffs_abs = [abs(d) for d in ratio_diffs]
    diffs_signed = ratio_diffs

    print(f"\n  |bartz_ratio - openbt_ratio|:")
    print(f"    mean={np.mean(diffs_abs):.4e}  median={np.median(diffs_abs):.4e}  "
          f"max={max(diffs_abs):.4e}")
    for thr in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5]:
        agree = sum(1 for d in diffs_abs if d < thr)
        print(f"    agree < {thr:.0e}: {agree}/{len(diffs_abs)} "
              f"({100*agree/len(diffs_abs):.1f}%)")

    print(f"\n  Signed (bartz - openbt):")
    print(f"    mean={np.mean(diffs_signed):+.4e}  "
          f"std={np.std(diffs_signed):.4e}  "
          f"median={np.median(diffs_signed):+.4e}")
    n_pos = sum(1 for d in diffs_signed if d > 0.01)
    n_neg = sum(1 for d in diffs_signed if d < -0.01)
    n_zero = len(diffs_signed) - n_pos - n_neg
    print(f"    direction: positive(>0.01)={n_pos} negative(<-0.01)={n_neg} "
          f"near-zero={n_zero}")

    # Test for systematic bias significance
    se = np.std(diffs_signed) / np.sqrt(len(diffs_signed))
    t_stat = np.mean(diffs_signed) / se if se > 0 else float("inf")
    print(f"    SE(mean)={se:.4e}  t-statistic={t_stat:+.2f} "
          f"({'systematic' if abs(t_stat) > 3 else 'consistent with zero'})")

    if worst_cases:
        print(f"\n=== WORST CASES (|diff| > 0.05) ===")
        for c in sorted(worst_cases, key=lambda x: -abs(x["diff"]))[:10]:
            print(f"  fi={c['fi']} pivot={c['pivot']} seed={c['seed']}: "
                  f"bartz_ratio={c['bartz_ratio']:+.4f} "
                  f"openbt_ratio={c['openbt_ratio']:+.4f} "
                  f"diff={c['diff']:+.4f}")
            print(f"    n_pre={c['n_pre_internals']} n_post={c['n_post_internals']}")


if __name__ == "__main__":
    main()
