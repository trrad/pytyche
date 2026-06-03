"""CSV → matplotlib speedup chart + VRAM panel.

Reads ``bench/results.csv`` (or path given as positional arg), pairs each
``(algorithm, fixture, n, n_chains, hardware_id)`` GPU row with its CPU
counterpart, computes the GPU/CPU wallclock speedup ratio, and renders a
two-panel figure: speedup curves on the top axis, JAX peak VRAM on the
bottom axis. Output PNG path defaults to ``bench/results/chart.png``; a
short summary table is printed to stdout.

Decoupled from the harness — chart regeneration does not require running
any fits.

Usage::

    python -m bench.analyze                         # default CSV + PNG paths
    python -m bench.analyze /path/to/results.csv    # explicit CSV
    python -m bench.analyze --filter hardware_id=rtx5000-32core
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


ALGOS: tuple[str, ...] = ("continuous", "binary", "joint_hurdle")
ALGO_LABEL: dict[str, str] = {
    "continuous": "Continuous BCF",
    "binary": "Binary BCF",
    "joint_hurdle": "Joint hurdle BCF",
}
# Default chain count per algorithm — matches publication grid:
# continuous/binary single-chain (their fits don't vmap), hurdle 4-chain.
ALGO_DEFAULT_CHAINS: dict[str, int] = {
    "continuous": 1,
    "binary": 1,
    "joint_hurdle": 4,
}


def _load_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _apply_filter(rows: list[dict[str, str]], filt: dict[str, str]) -> list[dict[str, str]]:
    if not filt:
        return rows
    return [r for r in rows if all(r.get(k) == v for k, v in filt.items())]


def _parse_filter(spec: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in spec:
        if "=" not in item:
            raise ValueError(f"--filter requires key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _f(s: str) -> float | None:
    return None if s == "" else float(s)


def _pair_speedups(
    rows: list[dict[str, str]],
) -> dict[str, list[tuple[int, float, int]]]:
    """For each algorithm, list ``(n, gpu_seconds / cpu_seconds, n_chains)`` triples.

    Pairs by ``(algorithm, fixture, n, n_chains, seed, hardware_id)``. Returns
    median across any duplicate seeds.
    """
    # Group by (algorithm, estimator, fixture, n, n_chains, seed, hardware_id) → total_seconds
    by_key: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        key = (
            r["algorithm"], r["estimator"], r["fixture"],
            int(r["n"]), int(r["n_chains"]),
            r["seed"], r["hardware_id"],
        )
        by_key[key].append(float(r["total_seconds"]))

    # Pair by dropping the estimator dim.
    pair_buckets: dict[tuple, dict[str, float]] = defaultdict(dict)
    for (algo, estimator, fixture, n, n_chains, seed, hw), times in by_key.items():
        pair_key = (algo, fixture, n, n_chains, seed, hw)
        pair_buckets[pair_key][estimator] = float(np.median(times))

    speedups: dict[str, list[tuple[int, float, int]]] = defaultdict(list)
    for pair_key, pair in pair_buckets.items():
        algo = pair_key[0]
        n = pair_key[2]
        n_chains = pair_key[3]
        gpu = pair.get("gpu")
        cpu = pair.get("cpu_stochtree")
        if gpu is None or cpu is None or gpu <= 0:
            continue
        speedups[algo].append((n, cpu / gpu, n_chains))

    # Sort each algo's list by n (then by chains for tie-break).
    for algo in speedups:
        speedups[algo].sort(key=lambda t: (t[0], t[2]))
    return speedups


def _vram_curve(
    rows: list[dict[str, str]],
) -> dict[str, list[tuple[int, float, int]]]:
    """For each algorithm, list ``(n, peak_vram_mb_jax, n_chains)`` GPU triples."""
    out: dict[str, list[tuple[int, float, int]]] = defaultdict(list)
    for r in rows:
        if r["estimator"] != "gpu":
            continue
        vram = _f(r["peak_vram_mb_jax"])
        if vram is None:
            continue
        out[r["algorithm"]].append((int(r["n"]), vram, int(r["n_chains"])))
    for algo in out:
        out[algo].sort(key=lambda t: (t[0], t[2]))
    return out


def render_chart(
    rows: list[dict[str, str]], out_png: Path,
    chains_per_algo: dict[str, int] | None = None,
) -> None:
    """Render two-panel chart and write to ``out_png``.

    Each algorithm is plotted at its natural chain count (continuous/binary
    at 1, joint_hurdle at 4 by default) since their fit kernels have
    different parallelism stories. Override per-algo via ``chains_per_algo``.
    """
    import matplotlib.pyplot as plt

    chains = dict(ALGO_DEFAULT_CHAINS)
    if chains_per_algo:
        chains.update(chains_per_algo)

    speedups = _pair_speedups(rows)
    vram = _vram_curve(rows)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)

    for algo in ALGOS:
        target_ch = chains[algo]
        pairs = [t for t in speedups.get(algo, []) if t[2] == target_ch]
        if not pairs:
            continue
        ns = [t[0] for t in pairs]
        ratios = [t[1] for t in pairs]
        ax_top.plot(
            ns, ratios, marker="o",
            label=f"{ALGO_LABEL[algo]} ({target_ch}ch)",
        )

    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_top.set_ylabel("GPU speedup vs CPU stochtree (× faster)")
    ax_top.set_title("Pytyche BCF — GPU speedup vs n")
    ax_top.axhline(1.0, color="grey", linestyle="--", linewidth=0.8)
    ax_top.grid(True, which="both", alpha=0.3)
    ax_top.legend(loc="upper left")

    for algo in ALGOS:
        target_ch = chains[algo]
        triples = [t for t in vram.get(algo, []) if t[2] == target_ch]
        if not triples:
            continue
        ns = [t[0] for t in triples]
        v = [t[1] for t in triples]
        ax_bot.plot(
            ns, v, marker="s",
            label=f"{ALGO_LABEL[algo]} ({target_ch}ch)",
        )

    ax_bot.set_xscale("log")
    ax_bot.set_xlabel("n (sample size)")
    ax_bot.set_ylabel("JAX peak VRAM (MB)")
    ax_bot.grid(True, which="both", alpha=0.3)
    ax_bot.legend(loc="upper left")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def print_summary_table(
    rows: list[dict[str, str]], headline_chains: int = 4,
) -> None:
    """Print a tab-separated summary table to stdout."""
    speedups = _pair_speedups(rows)
    print(f"\nSpeedup summary (n_chains={headline_chains}):")
    print("algorithm        \tn         \tgpu_s   \tcpu_s   \tspeedup")
    print("-" * 70)

    by_key: dict[tuple, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if int(r["n_chains"]) != headline_chains:
            continue
        key = (r["algorithm"], int(r["n"]))
        by_key[key][r["estimator"]] = float(r["total_seconds"])

    for algo in ALGOS:
        for n, ratio, n_chains in speedups.get(algo, []):
            if n_chains != headline_chains:
                continue
            pair = by_key.get((algo, n), {})
            gpu_s = pair.get("gpu", float("nan"))
            cpu_s = pair.get("cpu_stochtree", float("nan"))
            print(
                f"{algo:<17}\t{n:<10}\t{gpu_s:<8.1f}\t{cpu_s:<8.1f}\t{ratio:.2f}×"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render bench chart from CSV.")
    parser.add_argument(
        "csv_path", nargs="?", default="bench/results.csv",
        help="Path to results CSV (default: bench/results.csv).",
    )
    parser.add_argument(
        "--out", default="bench/results/chart.png",
        help="Output PNG path (default: bench/results/chart.png).",
    )
    parser.add_argument(
        "--filter", action="append", default=[],
        help="key=value filter, repeatable. Example: --filter hardware_id=rtx5000-32core",
    )
    parser.add_argument(
        "--summary-chains", type=int, default=4,
        help="Chain count to print in the speedup summary table (default: 4 — "
             "joint hurdle's headline). The chart plots every algorithm at "
             "the only chain count it has data for in the publication grid.",
    )
    args = parser.parse_args(argv)

    csv_path = Path(args.csv_path)
    out_png = Path(args.out)

    rows = _load_rows(csv_path)
    rows = _apply_filter(rows, _parse_filter(args.filter))
    if not rows:
        print(f"[analyze] no rows after filter — nothing to render")
        return 1

    render_chart(rows, out_png)
    print(f"[analyze] wrote {out_png}")
    print_summary_table(rows, headline_chains=args.summary_chains)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
