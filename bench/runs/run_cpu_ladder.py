"""CPU-side bench ladder, smallest-n first across algorithms.

The standing harness grid (`bench.harness.PUBLICATION_GRID`) orders rows
algorithm-major (continuous → binary → hurdle), which means partial
completion gives a usable curve only at the small-n end of one algorithm.
This driver re-orders to n-major (50k all algos → 250k all algos → ...) so
that any partial completion still produces a comparable speedup curve at
each tier.

Behaviour:
- CPU-only (skips GPU rows — those are already in `bench/results.csv`).
- Reads existing rows; skips any matching natural key (resume).
- Applies `_bartz_patch.apply_patch()` for joint hurdle 4ch >= 500k.
- Bumps `--max-wallclock-warning` to 8 hrs so 2M CPU continuous (~5 hr) runs.
- Verifies no zombie workers between rows.
- Appends each row to CSV as it completes.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

import pytyche.bcf._bartz_patch as _bartz_patch  # noqa: E402
_bartz_patch.apply_patch()
print("[ladder] applied pytyche.bcf._bartz_patch (unroll=1)")

from bench.harness import (  # noqa: E402
    DEFAULT_BUDGET, append_row, read_existing_keys, run_one,
)

CSV = REPO / "bench" / "results.csv"
HW_ID = "rtx5000-32core"
HW_LABEL = "Quadro RTX 5000 16GB / Xeon Gold 6130 / 192GB"
SEED = 2026
ESTIMATOR = "cpu_stochtree"

# Smallest-first across algorithms. Rows already in the CSV are skipped
# via the natural-key resume check. This list is the *intended* set of
# rows for the publication grid, plus a few diversion rows.
LADDER: list[tuple[str, str, int, int]] = [
    # --- 50k tier (~10 min total) — DONE in initial ladder ---
    ("continuous",   "stochtree_canonical_continuous", 50_000, 1),
    ("binary",       "stochtree_canonical_binary",     50_000, 1),
    ("joint_hurdle", "pytyche_clustered_realistic",    50_000, 4),
    # --- 250k tier (~30 min total) — DONE in initial ladder ---
    ("continuous",   "stochtree_canonical_continuous", 250_000, 1),
    ("binary",       "stochtree_canonical_binary",     250_000, 1),
    ("joint_hurdle", "pytyche_clustered_realistic",    250_000, 4),
    ("continuous",   "stochtree_canonical_continuous", 1_000_000, 1),  # DONE
    # --- DIVERSION: hurdle 1ch CPU scaling at 250k/500k/750k ---
    # These rows have NO GPU counterpart in the publication grid (GPU
    # hurdle is 4ch; only the 2.5M GPU row is 1ch). Their purpose is to
    # measure CPU 1ch scaling so we can compute the 4-chain efficiency
    # ratio at each n and decide whether 500k/750k 4ch is worth the
    # ~50-90 min wallclock per row.
    ("joint_hurdle", "pytyche_clustered_realistic",    250_000, 1),
    ("joint_hurdle", "pytyche_clustered_realistic",    500_000, 1),
    ("joint_hurdle", "pytyche_clustered_realistic",    750_000, 1),
    # --- 2M continuous (only — binary 2M skipped, tracks continuous) ---
    ("continuous",   "stochtree_canonical_continuous", 2_000_000, 1),
    # --- Original 4ch rows: revisit after seeing 1ch numbers ---
    # ("joint_hurdle", "pytyche_clustered_realistic",   500_000, 4),
    # ("joint_hurdle", "pytyche_clustered_realistic",   750_000, 4),
    # ("binary",       "stochtree_canonical_binary",   1_000_000, 1),
    # ("binary",       "stochtree_canonical_binary",   2_000_000, 1),
]


def check_no_zombies() -> None:
    """Verify no leftover spawn workers (would contaminate measurement)."""
    proc = subprocess.run(
        ["pgrep", "-af", "spawn_main"],
        capture_output=True, text=True, check=False,
    )
    leftover = [
        line for line in proc.stdout.splitlines()
        if line and "grep" not in line
    ]
    if leftover:
        print(f"[ladder] WARNING: {len(leftover)} zombie spawn workers:")
        for line in leftover:
            print(f"  {line}")
        # Don't auto-kill — surface to operator.


def main() -> int:
    existing = read_existing_keys(CSV)
    print(f"[ladder] {len(existing)} rows already in {CSV}")

    n_done = 0
    n_skipped = 0
    n_failed = 0
    t_ladder = time.perf_counter()

    for algo, fixture, n, n_chains in LADDER:
        key = (algo, ESTIMATOR, str(n), str(n_chains), fixture, str(SEED), HW_ID)
        if key in existing:
            print(f"[ladder] skip (already done): {algo} n={n:,} ch={n_chains}")
            n_skipped += 1
            continue

        check_no_zombies()
        t0 = time.perf_counter()
        print(f"\n[ladder] === RUN {algo} n={n:,} ch={n_chains} cpu_stochtree ===")
        try:
            row = run_one(
                algorithm=algo,
                fixture=fixture,
                n=n,
                n_chains=n_chains,
                estimator=ESTIMATOR,
                seed=SEED,
                budget=DEFAULT_BUDGET,
                hardware_id=HW_ID,
                hardware_label=HW_LABEL,
            )
        except Exception as e:
            elapsed = time.perf_counter() - t0
            print(f"[ladder] FAILED after {elapsed:.0f}s: {e!r}")
            n_failed += 1
            continue
        elapsed = time.perf_counter() - t0
        append_row(CSV, row)
        print(
            f"[ladder] DONE {algo} n={n:,} ch={n_chains}: "
            f"wall={elapsed:.0f}s fit={row.fit_seconds:.0f}s "
            f"rmse={row.rmse:.4f} cov={row.coverage_90:.3f}"
        )
        n_done += 1

    total = time.perf_counter() - t_ladder
    print(
        f"\n[ladder] FINISHED in {total/60:.1f} min: "
        f"{n_done} new, {n_skipped} skipped, {n_failed} failed"
    )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
