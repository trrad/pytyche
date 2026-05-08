"""Quick GFR-vs-MCMC phase profiler for hurdle BCF CPU.

Question: why does 4-chain CPU per-chain efficiency rise from ~34% (50k)
to ~72% (750k)? Hypothesis: GFR phase (multi-threaded, ~all-cores per
chain) dominates at small n; MCMC phase (mostly single-threaded per chain
at small leaf sizes) dominates at large n. If true, the multi-chain
oversubscription cost is concentrated in GFR — the GFR fraction of total
wallclock is what shrinks with n.

How: bench/stochtree_workers.py is patched to use the two-phase API
(``sample_gfr`` + ``run_mcmc``) and write per-phase timings to a
JSON-lines file. This script sets the env var, runs hurdle 50k (1ch+4ch)
and optionally 250k (1ch+4ch), reads back the timings, and prints the
per-phase breakdown.

Run: ``PYTHONPATH=src python bench/runs/run_phase_profile.py``
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from bench.harness import DEFAULT_BUDGET  # noqa: E402
from bench.runners import run_cpu_joint_hurdle_custom  # noqa: E402
from bench.fixtures import pytyche_clustered_realistic  # noqa: E402

OUT_DIR = REPO / "bench" / "runs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TIMINGS_PATH = OUT_DIR / "phase_timings_2026-05-08.jsonl"
SUMMARY_PATH = OUT_DIR / "phase_profile_2026-05-08.md"

# IMPORTANT: env-var setup and JSONL wipe MUST be inside main(), not at
# module top-level. multiprocessing.Pool with start method "spawn" re-
# imports this module in every worker process — top-level side effects
# (unlink, env var assignment) would run there too, deleting the JSONL
# and losing prior experiments' records each time a new Pool spawns.

# (n, n_chains) — keep small for "quick" mode; can extend.
EXPERIMENTS: list[tuple[int, int]] = [
    (50_000, 1),
    (50_000, 4),
    (250_000, 1),
    (250_000, 4),
]


def main() -> int:
    # Now safe to wipe + set env (we're in __main__, not a spawn-worker import).
    if TIMINGS_PATH.exists():
        TIMINGS_PATH.unlink()
    os.environ["BENCH_PHASE_TIMINGS"] = str(TIMINGS_PATH)
    print(f"[profile] timings file: {TIMINGS_PATH}")
    print(f"[profile] env BENCH_PHASE_TIMINGS={os.environ['BENCH_PHASE_TIMINGS']}")

    results: list[dict] = []
    for n, n_chains in EXPERIMENTS:
        exp_id = f"n{n}_ch{n_chains}"
        os.environ["BENCH_EXP_ID"] = exp_id
        print(f"\n[profile] === RUN hurdle n={n:,} ch={n_chains} cpu_stochtree (exp_id={exp_id}) ===")
        fd = pytyche_clustered_realistic(n=n, seed=2026)
        t_pre = time.perf_counter()
        bench_result = run_cpu_joint_hurdle_custom(
            X=fd.X, Z=fd.Z, Y_rev=fd.y, propensity=fd.propensity,
            n_chains=n_chains, seed=2026, budget=DEFAULT_BUDGET,
        )
        wall = time.perf_counter() - t_pre
        per_chain_max = bench_result.fit_seconds
        per_chain_sum = bench_result.cpu_seconds_total or 0.0
        print(
            f"[profile] DONE exp_id={exp_id} wall={wall:.1f}s  "
            f"per_chain_max={per_chain_max:.1f}s  per_chain_sum={per_chain_sum:.1f}s"
        )
        results.append({
            "exp_id": exp_id, "n": n, "n_chains": n_chains,
            "wall": wall, "per_chain_max": per_chain_max,
            "per_chain_sum": per_chain_sum,
        })

    # Read all phase timing records.
    if not TIMINGS_PATH.exists():
        print("[profile] ERROR: no phase timings recorded")
        return 1
    records: list[dict] = []
    with open(TIMINGS_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    print(f"\n[profile] read {len(records)} per-chain phase records")

    # Group records by experiment_id (set per-experiment via BENCH_EXP_ID
    # env var read by the worker). Unambiguous regardless of write order
    # or partial runs.
    by_exp: dict[tuple[int, int], list[dict]] = {}
    for n, n_chains in EXPERIMENTS:
        exp_id = f"n{n}_ch{n_chains}"
        by_exp[(n, n_chains)] = [
            r for r in records if r.get("experiment_id") == exp_id
        ]

    # Build per-experiment summary.
    summary_lines = [
        f"# Hurdle BCF CPU phase profile — {time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "Question: why does 4-chain CPU per-chain efficiency rise from "
        "~34% (50k) to ~72% (750k)?",
        "",
        ("Method: instrumented `bench/stochtree_workers.py` to use the "
         "two-phase HurdleBCFModel API (`sample_gfr` then `run_mcmc`) and "
         "record per-phase wallclock. Each Pool worker writes one JSONL "
         "line; this script reads them back."),
        "",
        "## Per-phase breakdown",
        "",
        ("| n | chains | wall | per-chain max GFR | per-chain max MCMC | "
         "GFR % of wall | MCMC % of wall | 4ch-vs-1ch GFR ratio | "
         "4ch-vs-1ch MCMC ratio |"),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_n_phase: dict[tuple[int, str], float] = {}  # (n, phase) -> 1ch time
    rows: list[dict] = []
    for (n, n_chains), recs in by_exp.items():
        if not recs:
            print(f"[profile] WARNING: no records for n={n} ch={n_chains}")
            continue
        gfrs = [r["gfr_seconds"] for r in recs]
        mcmcs = [r["mcmc_seconds"] for r in recs]
        max_gfr = max(gfrs)
        max_mcmc = max(mcmcs)
        wall = next(r["wall"] for r in results if r["n"] == n and r["n_chains"] == n_chains)
        gfr_pct = 100 * max_gfr / wall if wall else 0
        mcmc_pct = 100 * max_mcmc / wall if wall else 0
        rows.append({
            "n": n, "n_chains": n_chains, "wall": wall,
            "max_gfr": max_gfr, "max_mcmc": max_mcmc,
            "gfr_pct": gfr_pct, "mcmc_pct": mcmc_pct,
        })
        if n_chains == 1:
            by_n_phase[(n, "gfr")] = max_gfr
            by_n_phase[(n, "mcmc")] = max_mcmc

    for r in rows:
        n, n_chains = r["n"], r["n_chains"]
        gfr_ratio = (
            r["max_gfr"] / by_n_phase[(n, "gfr")]
            if (n, "gfr") in by_n_phase else float("nan")
        )
        mcmc_ratio = (
            r["max_mcmc"] / by_n_phase[(n, "mcmc")]
            if (n, "mcmc") in by_n_phase else float("nan")
        )
        summary_lines.append(
            f"| {n:,} | {n_chains} | {r['wall']:.1f}s | "
            f"{r['max_gfr']:.1f}s | {r['max_mcmc']:.1f}s | "
            f"{r['gfr_pct']:.1f}% | {r['mcmc_pct']:.1f}% | "
            f"{gfr_ratio:.2f}× | {mcmc_ratio:.2f}× |"
        )

    summary = "\n".join(summary_lines) + "\n"
    SUMMARY_PATH.write_text(summary)
    print(f"\n{'-'*60}")
    print(summary)
    print(f"\n[profile] summary written to {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
