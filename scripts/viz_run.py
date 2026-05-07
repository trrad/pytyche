"""Render viz showcase to a run directory for browsing.

Each chart is saved as a separate .ans file (text with ANSI escapes).

Usage:
  python scripts/viz_run.py             # render to runs/<timestamp>/
  python scripts/viz_run.py --view      # render then open each in Zellij floating pane
  python scripts/viz_run.py --view DIR  # view existing run dir

View: yazi runs/<timestamp>/  OR  cat runs/<timestamp>/<file>.ans
"""

import argparse
import contextlib
import io
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotext as plt
import uniplot
from rich.console import Console
from rich.table import Table
from rich.text import Text

# Chart dimensions — tune these to fit your viewer
W = 56   # chart width (columns)
H = 14   # chart height (rows)
CONSOLE_W = 60  # rich console width


# --- Output capture helpers ---


def capture_plotext() -> str:
    """Capture current plotext chart as ANSI string."""
    return plt.build()


def capture_uniplot(**kwargs) -> str:
    """Capture uniplot output as ANSI string."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        uniplot.plot(**kwargs)
    return buf.getvalue()


def capture_rich(render_fn) -> str:
    """Capture rich output as ANSI string. render_fn receives a Console."""
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=True, width=CONSOLE_W)
    render_fn(c)
    return buf.getvalue()


def write_chart(run_dir: Path, num: int, name: str, content: str) -> Path:
    """Write a chart to the run directory."""
    filename = f"{num:02d}_{name}.ans"
    path = run_dir / filename
    path.write_text(content)
    return path


# --- Chart definitions ---

rng = np.random.default_rng(42)


def chart_recovery_scatter() -> str:
    n_points = 100
    truth = rng.uniform(-0.05, 0.15, n_points)
    noise = rng.normal(0, 0.02, n_points)
    estimated = truth + noise

    id_x = np.array([-0.06, 0.16])
    return capture_uniplot(
        ys=[estimated, id_x],
        xs=[truth, id_x],
        title="CATE Recovery: Estimated vs Planted Truth",
        legend_labels=["estimates", "y = x"],
        lines=[False, True],
        character_set="braille",
        width=W,
        height=H,
    )


def chart_cate_ci_uniplot() -> str:
    x = np.linspace(0, 1, 40)
    true_cate = 15 * (x - 0.3)
    mean = true_cate + rng.normal(0, 0.5, len(x))
    std = 2.0 + 1.5 * np.abs(x - 0.5)
    upper = mean + 1.96 * std
    lower = mean - 1.96 * std

    return capture_uniplot(
        ys=[mean, upper, lower, true_cate],
        xs=[x, x, x, x],
        title="CATE with 95% Credible Interval",
        legend_labels=["posterior mean", "95% upper", "95% lower", "truth"],
        lines=True,
        character_set="braille",
        width=W,
        height=H,
    )


def chart_cate_ci_plotext() -> str:
    x = np.linspace(0, 1, 40)
    true_cate = 15 * (x - 0.3)
    mean = true_cate + rng.normal(0, 0.5, len(x))
    std = 2.0 + 1.5 * np.abs(x - 0.5)
    upper = mean + 1.96 * std
    lower = mean - 1.96 * std

    # Observed scatter
    rng2 = np.random.default_rng(99)
    n_obs = 30
    obs_x = rng2.uniform(x[0], x[-1], n_obs)
    obs_y = np.interp(obs_x, x, true_cate) + rng2.normal(0, 3, n_obs)

    plt.clf()
    plt.theme("pro")
    plt.plot(x.tolist(), upper.tolist(), color="gray", marker="braille", label="95% CI")
    plt.plot(x.tolist(), lower.tolist(), color="gray", marker="braille")
    plt.scatter(obs_x.tolist(), obs_y.tolist(), marker="dot", color="yellow+", label="observed")
    plt.plot(x.tolist(), mean.tolist(), color="blue+", label="posterior mean", marker="braille")
    plt.plot(x.tolist(), true_cate.tolist(), color="red", label="truth", marker="braille")
    plt.hline(0, color="gray+")
    plt.title("CATE with 95% CI + observations")
    plt.xlabel("x1 covariate")
    plt.ylabel("CATE ($)")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_cate_errorbars() -> str:
    x = np.linspace(0, 1, 40)
    true_cate = 15 * (x - 0.3)
    mean = true_cate + rng.normal(0, 0.5, len(x))
    std = 2.0 + 1.5 * np.abs(x - 0.5)

    idx = np.linspace(0, len(x) - 1, 12, dtype=int)
    x_pts = x[idx]
    y_pts = mean[idx]
    y_err = 1.96 * std[idx]

    plt.clf()
    plt.theme("pro")
    plt.error(x_pts.tolist(), y_pts.tolist(), yerr=y_err.tolist(), color="blue+", label="mean +/- 95% CI")
    plt.plot(x.tolist(), true_cate.tolist(), color="red", label="truth", marker="braille")
    plt.hline(0, color="gray+")
    plt.title("CATE Point Estimates with Error Bars")
    plt.xlabel("x1 covariate")
    plt.ylabel("CATE ($)")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_hurdle_decomposition() -> str:
    x = np.linspace(0, 1, 40)
    conv_mean = 20 * (x - 0.3)
    conv_std = 1.5 * np.ones_like(x)
    aov_mean = 2 * np.ones_like(x) + rng.normal(0, 0.3, len(x))
    aov_std = 3.0 * np.ones_like(x)

    return capture_uniplot(
        ys=[
            conv_mean, conv_mean + 1.96 * conv_std, conv_mean - 1.96 * conv_std,
            aov_mean, aov_mean + 1.96 * aov_std, aov_mean - 1.96 * aov_std,
        ],
        xs=[x] * 6,
        title="Hurdle CATE +/- 95% CI: Conversion vs AOV",
        legend_labels=[
            "conv mean", "conv upper", "conv lower",
            "aov mean", "aov upper", "aov lower",
        ],
        lines=True,
        character_set="braille",
        width=W,
        height=H + 2,
    )


def chart_mcmc_trace() -> str:
    n_iter = 500
    trace = np.cumsum(rng.normal(0, 0.05, n_iter)) * 0.01 + 1.0
    trace[:50] += np.linspace(0.5, 0, 50)
    window = 20
    running_mean = np.convolve(trace, np.ones(window) / window, mode="valid")
    running_x = np.arange(window - 1, n_iter)

    return capture_uniplot(
        ys=[trace, running_mean, np.ones_like(running_x)],
        xs=[np.arange(n_iter), running_x, running_x],
        title="sigma^2 trace with running mean",
        legend_labels=["raw trace", f"MA({window})", "target"],
        lines=True,
        character_set="braille",
        width=W,
        height=H,
    )


def chart_error_histogram() -> str:
    n_points = 100
    truth = rng.uniform(-0.05, 0.15, n_points)
    noise = rng.normal(0, 0.02, n_points)
    errors = (noise).tolist()

    plt.clf()
    plt.theme("pro")
    plt.hist(errors, bins=25, label="errors", color="blue+")
    plt.vline(0, color="red")
    plt.title("CATE Estimation Error Distribution")
    plt.xlabel("Error (estimated - truth)")
    plt.ylabel("Count")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_power_fpr_bar() -> str:
    scenarios = ["reversal", "sparse", "nonlinear", "heavy_tail", "nuisance"]
    power = [0.82, 0.45, 0.78, 0.65, 0.91]
    fpr = [0.04, 0.06, 0.05, 0.08, 0.03]

    plt.clf()
    plt.theme("pro")
    plt.multiple_bar(scenarios, [power, fpr], labels=["Power", "FPR"])
    plt.title("Power & FPR by Scenario")
    plt.ylabel("Rate")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_rmse_boxplot() -> str:
    rmse_data = {
        "reversal": rng.normal(0.03, 0.008, 50).tolist(),
        "sparse": rng.normal(0.06, 0.015, 50).tolist(),
        "nonlinear": rng.normal(0.04, 0.010, 50).tolist(),
        "heavy_tail": rng.normal(0.05, 0.020, 50).tolist(),
        "nuisance": rng.normal(0.025, 0.005, 50).tolist(),
    }

    plt.clf()
    plt.theme("pro")
    plt.box(
        list(rmse_data.keys()),
        list(rmse_data.values()),
        quintuples=False,
        colors=["cyan", "red"],
    )
    plt.title("RMSE Distribution by Scenario (n=50 seeds)")
    plt.ylabel("RMSE")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_power_curve() -> str:
    sample_sizes = [500, 1000, 2000, 5000, 10000, 20000, 50000]
    n_sims = 50
    power_means = []
    power_ci = []
    for n in sample_sizes:
        p = 1 / (1 + np.exp(-0.0008 * (n - 5000)))
        draws = rng.binomial(1, p, n_sims)
        mean = draws.mean()
        se = np.sqrt(mean * (1 - mean) / n_sims)
        power_means.append(mean)
        power_ci.append(1.96 * se)

    plt.clf()
    plt.theme("pro")
    x_idx = list(range(len(sample_sizes)))
    plt.error(x_idx, power_means, yerr=power_ci, color="blue+", label="power +/- 95% CI")
    plt.hline(0.80, color="green")
    plt.hline(0.05, color="red")
    plt.xticks(x_idx, [str(n) for n in sample_sizes])
    plt.title("Power vs Sample Size (80% target, 5% FPR)")
    plt.ylabel("Rate")
    plt.xlabel("Sample Size")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_confusion_matrix() -> str:
    def render(c: Console) -> None:
        tp, fp, fn, tn = 73, 4, 15, 8
        total = tp + fp + fn + tn

        def color_cell(val: int, good: bool) -> Text:
            pct = val / total * 100
            color = "green" if good else "red"
            return Text(f"{val:>3} ({pct:.0f}%)", style=f"bold {color}")

        table = Table(
            title="Decision Quality (100 simulation runs)",
            show_header=True, header_style="bold", border_style="dim",
        )
        table.add_column("", style="bold", width=14)
        table.add_column("Predicted: Ship", justify="center", width=16)
        table.add_column("Predicted: Hold", justify="center", width=16)
        table.add_column("Total", justify="center", width=10)

        table.add_row("Actual: Ship", color_cell(tp, True), color_cell(fn, False), Text(f"{tp + fn}", style="dim"))
        table.add_row("Actual: Hold", color_cell(fp, False), color_cell(tn, True), Text(f"{fp + tn}", style="dim"))
        table.add_section()
        table.add_row("Total", Text(f"{tp + fp}", style="dim"), Text(f"{fn + tn}", style="dim"), Text(f"{total}", style="bold"))
        c.print(table)
        c.print()

        metrics = Table(show_header=False, border_style="dim", padding=(0, 2))
        metrics.add_column("Metric", style="bold")
        metrics.add_column("Value", justify="right")
        metrics.add_column("Metric", style="bold")
        metrics.add_column("Value", justify="right")

        power_val = tp / (tp + fn)
        fpr_val = fp / (fp + tn)
        precision_val = tp / (tp + fp)
        accuracy_val = (tp + tn) / total

        metrics.add_row("Power (TPR)", f"[green]{power_val:.1%}[/]", "FPR", f"[{'red' if fpr_val > 0.05 else 'green'}]{fpr_val:.1%}[/]")
        metrics.add_row("Precision", f"[green]{precision_val:.1%}[/]", "Accuracy", f"[green]{accuracy_val:.1%}[/]")
        c.print(metrics)

    return capture_rich(render)


def chart_scenario_summary() -> str:
    def render(c: Console) -> None:
        t = Table(
            title="Calibration Summary by Scenario",
            show_header=True, header_style="bold", border_style="dim",
        )
        t.add_column("Scenario", style="bold")
        t.add_column("RMSE", justify="right")
        t.add_column("Bias", justify="right")
        t.add_column("Coverage", justify="right")
        t.add_column("Power", justify="right")
        t.add_column("FPR", justify="right")
        t.add_column("Verdict", justify="center")

        data = [
            ("reversal", 0.031, -0.002, 0.84, 0.82, 0.04),
            ("sparse_benefit", 0.058, 0.011, 0.72, 0.45, 0.06),
            ("nonlinear", 0.039, -0.005, 0.81, 0.78, 0.05),
            ("heavy_tail", 0.052, 0.008, 0.76, 0.65, 0.08),
            ("nuisance_inflation", 0.024, -0.001, 0.88, 0.91, 0.03),
        ]

        for name, rmse, bias, cov, pwr, fpr_val in data:
            rmse_c = "green" if rmse < 0.04 else "yellow" if rmse < 0.06 else "red"
            bias_c = "green" if abs(bias) < 0.005 else "yellow" if abs(bias) < 0.01 else "red"
            cov_c = "green" if cov >= 0.80 else "yellow" if cov >= 0.70 else "red"
            pwr_c = "green" if pwr >= 0.80 else "yellow" if pwr >= 0.60 else "red"
            fpr_c = "green" if fpr_val <= 0.05 else "yellow" if fpr_val <= 0.08 else "red"

            issues = sum([rmse >= 0.06, abs(bias) >= 0.01, cov < 0.70, pwr < 0.60, fpr_val > 0.08])
            warns = sum([rmse >= 0.04, abs(bias) >= 0.005, cov < 0.80, pwr < 0.80, fpr_val > 0.05])
            if issues > 0:
                verdict = "[red bold]FAIL[/]"
            elif warns > 0:
                verdict = f"[yellow]WARN ({warns})[/]"
            else:
                verdict = "[green bold]PASS[/]"

            t.add_row(
                name,
                f"[{rmse_c}]{rmse:.3f}[/]",
                f"[{bias_c}]{bias:+.3f}[/]",
                f"[{cov_c}]{cov:.0%}[/]",
                f"[{pwr_c}]{pwr:.0%}[/]",
                f"[{fpr_c}]{fpr_val:.0%}[/]",
                verdict,
            )
        c.print(t)

    return capture_rich(render)


# --- Main ---

CHARTS = [
    ("recovery_scatter", "Recovery Scatter (uniplot braille)", chart_recovery_scatter),
    ("cate_ci_uniplot", "CATE CI envelope (uniplot braille)", chart_cate_ci_uniplot),
    ("cate_ci_plotext", "CATE CI + observations (plotext)", chart_cate_ci_plotext),
    ("cate_errorbars", "CATE error bars (plotext)", chart_cate_errorbars),
    ("hurdle_decomposition", "Hurdle decomposition (uniplot)", chart_hurdle_decomposition),
    ("mcmc_trace", "MCMC trace (uniplot braille)", chart_mcmc_trace),
    ("error_histogram", "Error distribution (plotext)", chart_error_histogram),
    ("power_fpr_bar", "Power & FPR grouped bar (plotext)", chart_power_fpr_bar),
    ("rmse_boxplot", "RMSE box plots (plotext)", chart_rmse_boxplot),
    ("power_curve", "Power curve with CI (plotext)", chart_power_curve),
    ("confusion_matrix", "Decision confusion matrix (rich)", chart_confusion_matrix),
    ("scenario_summary", "Scenario summary table (rich)", chart_scenario_summary),
]


def main() -> None:
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    console = Console(stderr=True)
    index_lines = []

    for i, (slug, title, fn) in enumerate(CHARTS, 1):
        console.print(f"  [{i:2d}/{len(CHARTS)}] {title}...", style="dim")
        content = fn()
        path = write_chart(run_dir, i, slug, content)
        index_lines.append(f"{path.name:40s}  {title}")

    # Write index
    index_path = run_dir / "_index.txt"
    index_path.write_text("\n".join(index_lines) + "\n")

    console.print()
    console.print(f"[bold green]Wrote {len(CHARTS)} charts to:[/] {run_dir}/")
    console.print(f"[dim]Browse: yazi {run_dir}/[/]")
    console.print(f"[dim]View:   cat {run_dir}/<file>.ans[/]")


if __name__ == "__main__":
    main()
