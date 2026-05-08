"""Bench harness driver — grid → run_one() → CSV row.

CSV row schema (column order)::

    algorithm, estimator, n, n_chains, fixture, seed, hardware_id, hardware_label,
    total_seconds, fit_seconds, gfr_seconds, mcmc_seconds,
    peak_vram_mb_jax, peak_vram_mb_nvidia, cpu_seconds_total,
    coverage_90, rmse, sign_accuracy, n_samples_total,
    git_sha, timestamp_iso, pytyche_version, stochtree_version,
    stochtree_local_sha, jax_version

The natural primary key is ``(algorithm, estimator, n, n_chains, fixture,
seed, hardware_id)``. Resume mode (``--resume``) skips rows already present
in the CSV under that key.

Default chain count is **4** — single chain is methodologically inadmissible
for real inference (no R-hat, no between-chain ESS). The publication grid
holds chains fixed and varies n; an optional 1-chain row is included only
as a per-kernel-speed diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as _dt
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from bench.fixtures import FIXTURES, FixtureData
from bench.runners import RUNNERS, BenchResult


# ---------------------------------------------------------------------------
# Grid definitions
# ---------------------------------------------------------------------------


# (algorithm, fixture, n, n_chains, estimator, seed)
GridRow = tuple[str, str, int, int, str, int]


DEFAULT_BUDGET: dict = {"num_gfr": 10, "num_burnin": 100, "num_mcmc": 200}


SMOKE_GRID: list[GridRow] = [
    # End-to-end validation across all 6 runners at moderate n.
    # Already passed once at n=5k (validated all 6 runners produce output);
    # this stays at 5k as a regression check should the harness change.
    # Continuous/binary at 1 chain (native fast path); joint_hurdle at 4
    # chains (exercises both vmap-on-GPU and Pool-on-CPU code paths).
    ("continuous", "stochtree_canonical_continuous", 5_000, 1, "gpu", 2026),
    ("continuous", "stochtree_canonical_continuous", 5_000, 1, "cpu_stochtree", 2026),
    ("binary", "stochtree_canonical_binary", 5_000, 1, "gpu", 2026),
    ("binary", "stochtree_canonical_binary", 5_000, 1, "cpu_stochtree", 2026),
    ("joint_hurdle", "pytyche_clustered_realistic", 5_000, 4, "gpu", 2026),
    ("joint_hurdle", "pytyche_clustered_realistic", 5_000, 4, "cpu_stochtree", 2026),
]


def _publication_grid() -> list[GridRow]:
    """Build the publication grid.

    Two methodological tracks:

    - **Continuous + binary BCF: single-chain GPU vs single-chain CPU**
      across a wide n range. The underlying ``fit_continuous_bcf`` and
      ``fit_binary_bcf`` don't support vmap'd multi-chain; 1ch is the
      native fast path on both sides. Tests "kernel speed" — does the
      GPU advantage hold at the simpler primitives, ruling out
      "speedup is hurdle-composition specific".

    - **Joint hurdle BCF: 4-chain GPU (vmap) vs 4-chain CPU (Pool)**
      at sizes feasible with `_bartz_patch.apply_patch()` applied.
      The headline number for the README — full inference setup with
      proper convergence diagnostics (R-hat, ESS).

    Plus a single-chain joint_hurdle row at the largest n where 1ch fits
    (2.5M with patch) for the "max throughput" demonstration.
    """
    rows: list[GridRow] = []
    seed = 2026

    # Track 1: continuous + binary single-chain.
    # Wide n range — 1ch fits comfortably even at 4M+ on a 16 GB card.
    track1_n = (50_000, 250_000, 1_000_000, 2_000_000)
    for algo, fixture in (
        ("continuous", "stochtree_canonical_continuous"),
        ("binary", "stochtree_canonical_binary"),
    ):
        for n in track1_n:
            for estimator in ("gpu", "cpu_stochtree"):
                rows.append((algo, fixture, n, 1, estimator, seed))

    # Track 2: joint hurdle 4-chain (the headline).
    # Sizes feasible with the unroll=1 patch on a 16 GB P5000:
    # 50k, 250k, 500k, 750k all fit a single vmap'd 4-chain pass.
    track2_n = (50_000, 250_000, 500_000, 750_000)
    for n in track2_n:
        for estimator in ("gpu", "cpu_stochtree"):
            rows.append(
                ("joint_hurdle", "pytyche_clustered_realistic", n, 4, estimator, seed),
            )

    # Track 3: joint hurdle single-chain at max-n for "max throughput" demo.
    # Patched 1ch ceiling on this P5000 = 2.5M.
    rows.append(
        ("joint_hurdle", "pytyche_clustered_realistic", 2_500_000, 1, "gpu", seed),
    )
    # No CPU counterpart at 2.5M — would take 10+ hours sequential.

    return rows


PUBLICATION_GRID: list[GridRow] = _publication_grid()


GRIDS: dict[str, list[GridRow]] = {
    "smoke": SMOKE_GRID,
    "publication": PUBLICATION_GRID,
}


# ---------------------------------------------------------------------------
# Result row dataclass + CSV I/O
# ---------------------------------------------------------------------------


CSV_FIELDS: tuple[str, ...] = (
    "algorithm",
    "estimator",
    "n",
    "n_chains",
    "fixture",
    "seed",
    "hardware_id",
    "hardware_label",
    "total_seconds",
    "fit_seconds",
    "gfr_seconds",
    "mcmc_seconds",
    "peak_vram_mb_jax",
    "peak_vram_mb_nvidia",
    "cpu_seconds_total",
    "vmap_batch_plan",
    "coverage_90",
    "rmse",
    "sign_accuracy",
    "n_samples_total",
    "git_sha",
    "timestamp_iso",
    "pytyche_version",
    "stochtree_version",
    "stochtree_local_sha",
    "jax_version",
)


KEY_FIELDS: tuple[str, ...] = (
    "algorithm",
    "estimator",
    "n",
    "n_chains",
    "fixture",
    "seed",
    "hardware_id",
)


@dataclasses.dataclass(frozen=True)
class ResultsRow:
    """One CSV row — bench result + scorecard + provenance metadata."""

    algorithm: str
    estimator: str
    n: int
    n_chains: int
    fixture: str
    seed: int
    hardware_id: str
    hardware_label: str
    total_seconds: float
    fit_seconds: float
    gfr_seconds: float | None
    mcmc_seconds: float | None
    peak_vram_mb_jax: float | None
    peak_vram_mb_nvidia: float | None
    cpu_seconds_total: float | None
    vmap_batch_plan: str
    coverage_90: float | None
    rmse: float | None
    sign_accuracy: float | None
    n_samples_total: int
    git_sha: str
    timestamp_iso: str
    pytyche_version: str
    stochtree_version: str
    stochtree_local_sha: str
    jax_version: str

    def to_csv_dict(self) -> dict[str, str]:
        d: dict[str, str] = {}
        for f in CSV_FIELDS:
            val = getattr(self, f)
            d[f] = "" if val is None else str(val)
        return d

    @classmethod
    def from_csv_dict(cls, row: dict[str, str]) -> "ResultsRow":
        def _opt_float(v: str) -> float | None:
            return None if v == "" else float(v)

        return cls(
            algorithm=row["algorithm"],
            estimator=row["estimator"],
            n=int(row["n"]),
            n_chains=int(row["n_chains"]),
            fixture=row["fixture"],
            seed=int(row["seed"]),
            hardware_id=row["hardware_id"],
            hardware_label=row["hardware_label"],
            total_seconds=float(row["total_seconds"]),
            fit_seconds=float(row["fit_seconds"]),
            gfr_seconds=_opt_float(row["gfr_seconds"]),
            mcmc_seconds=_opt_float(row["mcmc_seconds"]),
            peak_vram_mb_jax=_opt_float(row["peak_vram_mb_jax"]),
            peak_vram_mb_nvidia=_opt_float(row["peak_vram_mb_nvidia"]),
            cpu_seconds_total=_opt_float(row["cpu_seconds_total"]),
            vmap_batch_plan=row.get("vmap_batch_plan", ""),
            coverage_90=_opt_float(row["coverage_90"]),
            rmse=_opt_float(row["rmse"]),
            sign_accuracy=_opt_float(row["sign_accuracy"]),
            n_samples_total=int(row["n_samples_total"]),
            git_sha=row["git_sha"],
            timestamp_iso=row["timestamp_iso"],
            pytyche_version=row["pytyche_version"],
            stochtree_version=row["stochtree_version"],
            stochtree_local_sha=row["stochtree_local_sha"],
            jax_version=row["jax_version"],
        )


def read_existing_keys(csv_path: Path) -> set[tuple]:
    """Return set of natural-key tuples for rows already in the CSV.

    Returns empty set if the file does not exist. Uses ``csv.DictReader`` and
    pulls only ``KEY_FIELDS`` for the dedupe set.
    """
    if not csv_path.exists():
        return set()
    keys: set[tuple] = set()
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = tuple(row.get(f, "") for f in KEY_FIELDS)
            keys.add(key)
    return keys


def append_row(csv_path: Path, row: ResultsRow) -> None:
    """Append one ResultsRow to the CSV; create with header if missing.

    Atomic in the single-writer / single-process sense — uses ``with open
    (..., "a")`` and writes a complete CSV-encoded line. Concurrent writers
    are not supported (the natural-key dedupe defends against double-write
    on resume, not race conditions).
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDS))
        if is_new:
            writer.writeheader()
        writer.writerow(row.to_csv_dict())


# ---------------------------------------------------------------------------
# Provenance helpers
# ---------------------------------------------------------------------------


def _git_sha(cwd: str | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return ""


def _stochtree_local_sha() -> str:
    """If ``stochtree`` is importable from a git checkout, capture its HEAD SHA."""
    try:
        import stochtree  # type: ignore[import-not-found]
        st_file = stochtree.__file__
        if st_file is None:
            return ""
        path = Path(st_file).resolve().parent
        return _git_sha(cwd=str(path))
    except Exception:
        return ""


def _pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return ""


def _provenance() -> dict[str, str]:
    return {
        "git_sha": _git_sha(),
        "timestamp_iso": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "pytyche_version": _pkg_version("pytyche"),
        "stochtree_version": _pkg_version("stochtree"),
        "stochtree_local_sha": _stochtree_local_sha(),
        "jax_version": _pkg_version("jax"),
    }


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


def compute_scorecard(
    cate_estimates: np.ndarray,
    cate_lower_q05: np.ndarray | None,
    cate_upper_q95: np.ndarray | None,
    true_cate: np.ndarray,
) -> dict[str, float | None]:
    """Pointwise CATE-quality metrics: RMSE, coverage_90, sign_accuracy.

    ``coverage_90`` is the empirical fraction of visitors whose true CATE
    falls in the central 90% credible interval — the runners produce 5/95
    percentiles per visitor (``cate_lower_q05`` / ``cate_upper_q95``), so
    the column nominal target is 0.90, NOT 0.95. If quantile bands aren't
    available, coverage is ``None``.
    """
    rmse = float(np.sqrt(np.mean((cate_estimates - true_cate) ** 2)))
    sign_match = (np.sign(cate_estimates) == np.sign(true_cate)).astype(float)
    sign_accuracy = float(sign_match.mean())

    coverage: float | None = None
    if cate_lower_q05 is not None and cate_upper_q95 is not None:
        in_band = (true_cate >= cate_lower_q05) & (true_cate <= cate_upper_q95)
        coverage = float(in_band.mean())

    return {
        "rmse": rmse,
        "sign_accuracy": sign_accuracy,
        "coverage_90": coverage,
    }


# ---------------------------------------------------------------------------
# Single-row driver
# ---------------------------------------------------------------------------


def run_one(
    algorithm: str,
    fixture: str,
    n: int,
    n_chains: int,
    estimator: str,
    seed: int,
    budget: dict,
    hardware_id: str,
    hardware_label: str,
) -> ResultsRow:
    """Run one bench row end to end.

    Loads fixture → invokes runner → computes scorecard → assembles CSV row.
    Caller is responsible for resume skipping and CSV append.

    VRAM caveat: when multiple GPU rows run in the same Python process, JAX's
    ``peak_bytes_in_use`` is a lifetime high-water mark per XLA allocator —
    only the first row's reading reflects only its own demand; subsequent
    rows inherit the historical max. The harness's ``main()`` calls
    ``jax.clear_caches()`` between rows to prevent compile-cache growth, but
    the peak counter itself can only be reset by a fresh process. For
    accurate per-row VRAM, run each row in its own subprocess (e.g. by
    running the harness once per row with ``--resume``).
    """
    fixture_fn: Any = FIXTURES[fixture]
    data: FixtureData = fixture_fn(n, seed)

    runner = RUNNERS[(algorithm, estimator)]

    if estimator == "gpu":
        # Disable XLA preallocation so peak_bytes_in_use reflects actual
        # working set, not the reserved pool. Bump the allocator's ceiling
        # to 95% of physical VRAM (JAX's default cap is ~73%).
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

    t_start = time.perf_counter()
    bench_result: BenchResult = runner(
        data.X, data.Z, data.y, data.propensity,
        n_chains, seed, budget,
    )
    total_wallclock = time.perf_counter() - t_start

    score = compute_scorecard(
        bench_result.cate_estimates,
        bench_result.cate_lower_q05,
        bench_result.cate_upper_q95,
        data.true_cate,
    )

    prov = _provenance()
    return ResultsRow(
        algorithm=algorithm,
        estimator=estimator,
        n=n,
        n_chains=n_chains,
        fixture=fixture,
        seed=seed,
        hardware_id=hardware_id,
        hardware_label=hardware_label,
        total_seconds=total_wallclock,
        fit_seconds=bench_result.fit_seconds,
        gfr_seconds=bench_result.gfr_seconds,
        mcmc_seconds=bench_result.mcmc_seconds,
        peak_vram_mb_jax=bench_result.peak_vram_mb_jax,
        peak_vram_mb_nvidia=bench_result.peak_vram_mb_nvidia,
        cpu_seconds_total=bench_result.cpu_seconds_total,
        vmap_batch_plan=",".join(str(b) for b in bench_result.vmap_batch_plan),
        coverage_90=score["coverage_90"],
        rmse=score["rmse"],
        sign_accuracy=score["sign_accuracy"],
        n_samples_total=bench_result.n_samples_total,
        **prov,
    )


# ---------------------------------------------------------------------------
# Wallclock projection (for warning gate)
# ---------------------------------------------------------------------------


def project_wallclock_seconds(
    grid_row: GridRow, prior_rows: list[ResultsRow]
) -> float | None:
    """Crude per-row wallclock projection from prior CSV rows.

    Looks for prior rows with matching ``(algorithm, estimator, n_chains)``
    and scales by ``n``. If we have at least one prior row at the exact n,
    use it directly. If we have prior rows at other n's for the same
    (algorithm, estimator, n_chains), fit a linear model in n. Returns
    ``None`` if there's no data to extrapolate from.
    """
    algo, _, n, n_chains, estimator, _ = grid_row
    matching = [
        r for r in prior_rows
        if r.algorithm == algo
        and r.estimator == estimator
        and r.n_chains == n_chains
    ]
    if not matching:
        return None
    exact = [r for r in matching if r.n == n]
    if exact:
        return float(np.median([r.total_seconds for r in exact]))
    # Linear extrapolation in n.
    xs = np.array([r.n for r in matching], dtype=float)
    ys = np.array([r.total_seconds for r in matching], dtype=float)
    if len(xs) < 2:
        return float(ys[0] * n / xs[0])
    coef = np.polyfit(xs, ys, deg=1)
    return float(np.polyval(coef, n))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run pytyche BCF bench grid and append rows to a CSV.",
    )
    parser.add_argument(
        "--grid", choices=list(GRIDS.keys()), default="publication",
        help="Which grid to run (default: publication).",
    )
    parser.add_argument(
        "--hardware-id", required=True,
        help="Short identifier for the hardware (e.g. 'rtx5000-32core'). Used "
             "as the natural-key partition for resume.",
    )
    parser.add_argument(
        "--hardware-label", default="",
        help="Human-readable description (e.g. 'RTX 5000 Ada / Ryzen 9 7950X').",
    )
    parser.add_argument(
        "--out-csv", default="bench/results.csv",
        help="Path to CSV (default: bench/results.csv). Appends; creates if "
             "absent.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip rows already present in --out-csv under the natural key.",
    )
    parser.add_argument(
        "--max-wallclock-warning", type=int, default=7200,
        help="Seconds — confirm before running rows projected to exceed this.",
    )
    parser.add_argument(
        "--num-gfr", type=int, default=DEFAULT_BUDGET["num_gfr"],
    )
    parser.add_argument(
        "--num-burnin", type=int, default=DEFAULT_BUDGET["num_burnin"],
    )
    parser.add_argument(
        "--num-mcmc", type=int, default=DEFAULT_BUDGET["num_mcmc"],
    )
    parser.add_argument(
        "--patch-bartz", action="store_true",
        help="Apply pytyche.bcf._bartz_patch (sets traverse_tree unroll=1) "
             "before running. Required for joint_hurdle 4ch rows above ~500k "
             "to fit in VRAM. See bench/README.md for details.",
    )
    args = parser.parse_args(argv)

    if args.patch_bartz:
        from pytyche.bcf import _bartz_patch
        _bartz_patch.apply_patch()
        print("[harness] applied pytyche.bcf._bartz_patch (unroll=1)")

    budget = {
        "num_gfr": args.num_gfr,
        "num_burnin": args.num_burnin,
        "num_mcmc": args.num_mcmc,
    }

    csv_path = Path(args.out_csv)
    grid = GRIDS[args.grid]
    print(f"[harness] grid={args.grid}  rows={len(grid)}  out={csv_path}")
    print(f"[harness] budget={budget}  hardware_id={args.hardware_id}")

    existing_keys: set[tuple] = (
        read_existing_keys(csv_path) if args.resume else set()
    )
    if args.resume and existing_keys:
        print(f"[harness] resume: {len(existing_keys)} rows already present "
              f"will be skipped")

    # Load prior rows (for wallclock projection).
    prior_rows: list[ResultsRow] = []
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for raw in reader:
                try:
                    prior_rows.append(ResultsRow.from_csv_dict(raw))
                except Exception:
                    # Skip malformed rows silently — projector is best-effort.
                    pass

    n_done = 0
    n_skipped = 0
    n_failed = 0
    for grid_row in grid:
        algo, fixture, n, n_chains, estimator, seed = grid_row
        natural_key = (
            algo, estimator, str(n), str(n_chains), fixture, str(seed),
            args.hardware_id,
        )
        if natural_key in existing_keys:
            n_skipped += 1
            continue

        # Wallclock projection gate.
        proj = project_wallclock_seconds(grid_row, prior_rows)
        if proj is not None and proj > args.max_wallclock_warning:
            msg = (
                f"[harness] {grid_row} projected {proj:.0f}s "
                f"(> {args.max_wallclock_warning}s threshold). "
            )
            if sys.stdin.isatty():
                resp = input(msg + "Run anyway? [y/N] ")
                if resp.strip().lower() not in ("y", "yes"):
                    print("[harness] skipped by user")
                    n_skipped += 1
                    continue
            else:
                print(msg + "Skipping (non-TTY).")
                n_skipped += 1
                continue

        print(f"[harness] running {grid_row}  (proj={proj})")
        try:
            row = run_one(
                algorithm=algo,
                fixture=fixture,
                n=n,
                n_chains=n_chains,
                estimator=estimator,
                seed=seed,
                budget=budget,
                hardware_id=args.hardware_id,
                hardware_label=args.hardware_label,
            )
        except Exception as exc:
            n_failed += 1
            print(f"[harness] FAILED {grid_row}: {type(exc).__name__}: {exc}")
            # Surface — never swallow.
            raise

        append_row(csv_path, row)
        prior_rows.append(row)
        n_done += 1
        print(f"[harness] done {grid_row}  total_s={row.total_seconds:.1f}  "
              f"rmse={row.rmse}  vram={row.peak_vram_mb_jax}")

        # Clear JAX compile cache between rows to prevent unbounded growth
        # across rows with different (n, num_trees, num_mcmc) shapes. Matches
        # the pattern used in stoa-stack's calibration sweep. NOTE: this does
        # NOT reset peak_bytes_in_use (that's per-process); see run_one()
        # docstring for the lifetime-monotonic caveat.
        try:
            import jax  # noqa: PLC0415
            jax.clear_caches()
        except ImportError:
            pass

    print(
        f"[harness] complete — done={n_done} skipped={n_skipped} "
        f"failed={n_failed} csv={csv_path}"
    )
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
