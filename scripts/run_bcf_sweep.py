"""BCF parameter sweep runner.

Runs generate_and_fit() across a coarse grid of (N, effect_scale, baseline_rate)
and produces a summary matrix with traffic-light grading. Uses 50/50 assignment
(not Thompson) to measure raw BCF estimation capability.

Usage:
  python scripts/run_bcf_sweep.py                       # full default grid
  python scripts/run_bcf_sweep.py --n 250000 500000     # subset N values
  python scripts/run_bcf_sweep.py --effect-scale 0.20   # subset effect_scale
  python scripts/run_bcf_sweep.py --baseline-rate 0.05  # subset baseline_rate
  python scripts/run_bcf_sweep.py --dry-run             # show grid, estimate time
"""

from __future__ import annotations

import argparse
import io
import itertools
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table
from rich.text import Text

from pytyche.v2.bcf_diagnostics import (
    compute_channel_attribution,
    compute_scorecard,
)

# Import from sibling script (same directory)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_bcf_diagnostics import (  # noqa: E402
    generate_and_fit,
    render_report,
)


# --- Chart dimensions (match run_bcf_diagnostics.py) ---
W = 56
H = 14
UNI_W = 60
CONSOLE_W = 72


# --- Output helpers ---


def capture_rich(render_fn) -> str:
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=True, width=120)
    render_fn(c)
    return buf.getvalue()


def write_chart(run_dir: Path, name: str, content: str) -> Path:
    path = run_dir / name
    path.write_text(content)
    return path


# --- Grid logic ---

DEFAULT_N = [250_000, 500_000, 1_000_000, 2_000_000]
DEFAULT_EFFECT_SCALE = [0.20, 0.50]
DEFAULT_BASELINE_RATE = [0.05, 0.15]

# Time estimate: seconds per 50k visitors (empirical from benchmarks)
SECONDS_PER_50K = 185


def config_label(n: int, effect_scale: float, baseline_rate: float) -> str:
    return f"n{n}_es{effect_scale:.2f}_br{baseline_rate:.2f}"


def estimate_time_seconds(n: int) -> float:
    return SECONDS_PER_50K * (n / 50_000)


# --- Grade styling ---


def grade_style(grade: str) -> str:
    if grade == "green":
        return "bold green"
    elif grade == "yellow":
        return "bold yellow"
    elif grade == "red":
        return "bold red"
    return "dim"


def grade_cell(value: float, grade: str, fmt_str: str = ".4f") -> Text:
    """Create a styled Text cell with value and grade coloring."""
    val_str = f"{value:{fmt_str}}" if not np.isnan(value) else "N/A"
    style = grade_style(grade)
    return Text(val_str, style=style)


# --- Dry run ---


def show_dry_run(
    grid: list[tuple[int, float, float]],
    console: Console,
) -> None:
    """Print the grid and estimated wall-clock time without running anything."""
    total_seconds = sum(estimate_time_seconds(n) for n, _, _ in grid)

    def render(c: Console) -> None:
        t = Table(
            title=f"BCF Sweep Grid ({len(grid)} configs)",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("#", style="bold", justify="right")
        t.add_column("N", justify="right")
        t.add_column("effect_scale", justify="right")
        t.add_column("baseline_rate", justify="right")
        t.add_column("Est. time", justify="right")
        t.add_column("Label", style="dim")

        for i, (n, es, br) in enumerate(grid, 1):
            est = estimate_time_seconds(n)
            hours = est / 3600
            t.add_row(
                str(i),
                f"{n:,d}",
                f"{es:.2f}",
                f"{br:.2f}",
                f"{hours:.1f}h" if hours >= 1.0 else f"{est / 60:.0f}m",
                config_label(n, es, br),
            )

        c.print(t)
        c.print()
        total_h = total_seconds / 3600
        c.print(
            f"  Total estimated wall time: {total_h:.1f}h "
            f"({total_seconds / 60:.0f} min)"
        )
        c.print("  (Estimate based on ~185s per 50k visitors)")

    content = capture_rich(render)
    console.print(content)


# --- Summary matrix ---


def build_summary_table(results: list[dict]) -> str:
    """Build the summary matrix as a rich table with traffic-light grading."""

    def render(c: Console) -> None:
        t = Table(
            title="BCF Sweep Summary",
            show_header=True,
            header_style="bold",
            border_style="dim",
            show_lines=True,
        )
        t.add_column("N", style="bold", justify="right")
        t.add_column("es", justify="right")
        t.add_column("br", justify="right")
        t.add_column("s2 split", justify="right")
        t.add_column("95% cov", justify="right")
        t.add_column("Rank rho", justify="right")
        t.add_column("Sign acc", justify="right")
        t.add_column("Miscal", justify="right")
        t.add_column("CATE RMSE", justify="right")
        t.add_column("Mean bias", justify="right")
        t.add_column("Conv frac", justify="right")
        t.add_column("Fit(s)", justify="right")

        for r in results:
            sc = r["scorecard"]
            attrib = r["channel_attribution"]

            # Extract scorecard values with grade
            def sc_cell(key: str, fmt_str: str = ".4f") -> Text:
                if key in sc:
                    return grade_cell(sc[key]["value"], sc[key]["grade"], fmt_str)
                return Text("--", style="dim")

            # Channel attribution: conv_channel_frac (no grade — informational)
            if attrib is not None:
                conv_frac_text = Text(f"{attrib['conv_channel_frac']:.1%}", style="dim")
            else:
                conv_frac_text = Text("--", style="dim")

            # RMSE and bias are ungraded
            rmse_text = Text(
                f"{sc['rmse']['value']:.4f}" if "rmse" in sc else "--",
                style="dim",
            )
            bias_text = Text(
                f"{sc['bias']['value']:+.4f}" if "bias" in sc else "--",
                style="dim",
            )

            t.add_row(
                f"{r['n']:,d}",
                f"{r['effect_scale']:.2f}",
                f"{r['baseline_rate']:.2f}",
                sc_cell("sigma2_split_half", ".3f"),
                sc_cell("coverage_95", ".4f"),
                sc_cell("rank_corr", ".4f"),
                sc_cell("sign_accuracy", ".4f"),
                sc_cell("miscalibration_area", ".4f"),
                rmse_text,
                bias_text,
                conv_frac_text,
                f"{r['fit_time']:.0f}",
            )

        c.print(t)

    return capture_rich(render)


# --- Main ---


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BCF parameter sweep across (N, effect_scale, baseline_rate) grid",
    )

    # Grid subset flags
    parser.add_argument(
        "--n", type=int, nargs="+", default=None,
        help=f"N values (default: {DEFAULT_N})",
    )
    parser.add_argument(
        "--effect-scale", type=float, nargs="+", default=None,
        help=f"effect_scale values (default: {DEFAULT_EFFECT_SCALE})",
    )
    parser.add_argument(
        "--baseline-rate", type=float, nargs="+", default=None,
        help=f"baseline_rate values (default: {DEFAULT_BASELINE_RATE})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show grid and estimate time without running",
    )

    # Pass-through flags for generate_and_fit
    parser.add_argument(
        "--template", type=str, default="clustered_realistic",
        help="Scenario template (default: clustered_realistic)",
    )
    parser.add_argument(
        "--hte-scale", type=float, default=1.0,
        help="Within-cluster HTE amplitude (default: 1.0)",
    )
    parser.add_argument(
        "--n-nuisance", type=int, default=15,
        help="Independent nuisance features (default: 15)",
    )
    parser.add_argument(
        "--n-correlated", type=int, default=20,
        help="Cluster-correlated nuisance features (default: 20)",
    )
    parser.add_argument(
        "--num-trees-mu", type=int, default=200,
        help="Prognostic forest trees (default: 200)",
    )
    parser.add_argument(
        "--num-trees-tau", type=int, default=50,
        help="Treatment forest trees (default: 50)",
    )
    parser.add_argument(
        "--num-gfr", type=int, default=10,
        help="GFR warmstart iterations (default: 10)",
    )
    parser.add_argument(
        "--num-burnin", type=int, default=100,
        help="Burn-in MCMC iterations (default: 100)",
    )
    parser.add_argument(
        "--num-mcmc", type=int, default=200,
        help="Retained MCMC iterations (default: 200)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args()

    console = Console(stderr=True)

    # Build grid
    n_values = args.n if args.n is not None else DEFAULT_N
    es_values = args.effect_scale if args.effect_scale is not None else DEFAULT_EFFECT_SCALE
    br_values = args.baseline_rate if args.baseline_rate is not None else DEFAULT_BASELINE_RATE

    grid = list(itertools.product(n_values, es_values, br_values))

    console.print("[bold]BCF Parameter Sweep[/]")
    console.print(f"  Template: {args.template}")
    console.print(f"  N values: {n_values}")
    console.print(f"  effect_scale: {es_values}")
    console.print(f"  baseline_rate: {br_values}")
    console.print(f"  Grid size: {len(grid)} configs")
    console.print(f"  Nuisance: {args.n_nuisance} independent + {args.n_correlated} correlated")
    console.print(f"  Trees: mu={args.num_trees_mu}, tau={args.num_trees_tau}")
    console.print(f"  MCMC: gfr={args.num_gfr}, burnin={args.num_burnin}, mcmc={args.num_mcmc}")
    console.print(f"  Seed: {args.seed}")
    console.print()

    if args.dry_run:
        show_dry_run(grid, console)
        return

    # Set up output directory
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    sweep_dir = Path("runs") / f"{timestamp}_bcf_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"  Output: {sweep_dir}/")
    console.print()

    # Run each config
    results: list[dict] = []
    sweep_t0 = time.perf_counter()

    for i, (n, es, br) in enumerate(grid, 1):
        label = config_label(n, es, br)
        config_dir = sweep_dir / label
        config_dir.mkdir(parents=True, exist_ok=True)

        console.print(
            f"[bold]━━━ Config {i}/{len(grid)}: {label} ━━━[/]"
        )
        config_t0 = time.perf_counter()

        diag = generate_and_fit(
            estimator="joint",
            n_visitors=n,
            template_name=args.template,
            effect_scale=es,
            baseline_rate=br,
            hte_scale=args.hte_scale,
            n_nuisance=args.n_nuisance,
            n_correlated=args.n_correlated,
            num_trees_mu=args.num_trees_mu,
            num_trees_tau=args.num_trees_tau,
            num_gfr=args.num_gfr,
            num_burnin=args.num_burnin,
            num_mcmc=args.num_mcmc,
            seed=args.seed,
            console=console,
        )

        fit_time = time.perf_counter() - config_t0

        # Render per-config report
        render_report(diag, config_dir, console)

        # Collect metrics
        scorecard = compute_scorecard(diag)
        attrib = compute_channel_attribution(diag)

        results.append({
            "n": n,
            "effect_scale": es,
            "baseline_rate": br,
            "label": label,
            "scorecard": scorecard,
            "channel_attribution": attrib,
            "fit_time": fit_time,
        })

        elapsed = time.perf_counter() - sweep_t0
        remaining = len(grid) - i
        avg_per_config = elapsed / i
        eta = avg_per_config * remaining
        console.print(
            f"  [dim]Elapsed: {elapsed / 60:.0f}m | "
            f"ETA: {eta / 60:.0f}m ({remaining} remaining)[/]"
        )
        console.print()

    # Build and save summary matrix
    summary_content = build_summary_table(results)
    summary_path = write_chart(sweep_dir, "summary.ans", summary_content)

    console.print()
    console.print("[bold]═══ Summary Matrix ═══[/]")
    console.print(summary_content)

    total_elapsed = time.perf_counter() - sweep_t0
    console.print(
        f"[bold green]Sweep complete:[/] {len(grid)} configs in "
        f"{total_elapsed / 3600:.1f}h ({total_elapsed / 60:.0f}m)"
    )
    console.print(f"[bold green]Results:[/] {sweep_dir}/")
    console.print(f"[bold green]Summary:[/] {summary_path}")


if __name__ == "__main__":
    main()
