"""Terminal-native visualization showcase.

Demonstrates optimized display for pytyche dev-cycle outputs using:
  - uniplot (braille): scatter, line, trace, CI envelopes
  - plotext (pro theme): histogram, bar, box, error bars, CI bands
  - rich: confusion matrix, summary tables

Run: podman compose exec pytyche python scripts/viz_showcase.py
"""

import numpy as np
import plotext as plt
import uniplot
from rich.console import Console
from rich.table import Table
from rich.text import Text

console = Console()
rng = np.random.default_rng(42)

DIVIDER = "─" * 76


def section(num: int, title: str) -> None:
    console.print()
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print(f"[bold cyan]  {num}. {title}[/]")
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print()


# =========================================================================== #
#  1. RECOVERY SCATTER — uniplot braille
# =========================================================================== #
section(1, "Recovery Scatter — estimated vs truth (uniplot braille)")

n_points = 100
truth = rng.uniform(-0.05, 0.15, n_points)
noise = rng.normal(0, 0.02, n_points)
estimated = truth + noise

# Identity line as a second series
id_x = np.array([-0.06, 0.16])
id_y = id_x.copy()

uniplot.plot(
    ys=[estimated, id_y],
    xs=[truth, id_x],
    title="CATE Recovery: Estimated vs Planted Truth",
    legend_labels=["estimates", "y = x"],
    lines=[False, True],
    character_set="braille",
    width=76,
    height=22,
)


# =========================================================================== #
#  2. CATE WITH CREDIBLE INTERVALS — uniplot envelope approach
# =========================================================================== #
section(2, "CATE Credible Intervals — envelope lines (uniplot braille)")

x_grid = np.linspace(0, 1, 40)
# Simulated posterior: CATE varies with x1, uncertainty shrinks with more data
true_cate = 15 * (x_grid - 0.3)
posterior_mean = true_cate + rng.normal(0, 0.5, len(x_grid))
posterior_std = 2.0 + 1.5 * np.abs(x_grid - 0.5)  # wider at extremes
ci_upper = posterior_mean + 1.96 * posterior_std
ci_lower = posterior_mean - 1.96 * posterior_std

uniplot.plot(
    ys=[posterior_mean, ci_upper, ci_lower, true_cate],
    xs=[x_grid, x_grid, x_grid, x_grid],
    title="CATE with 95% Credible Interval",
    legend_labels=["posterior mean", "95% upper", "95% lower", "truth"],
    lines=True,
    character_set="braille",
    width=76,
    height=22,
)


# =========================================================================== #
#  3. CATE CI — plotext fill-between approach
# =========================================================================== #
section(3, "CATE Credible Intervals — fill-between (plotext pro)")

plt.clf()
plt.theme("pro")

# Plot CI band as filled region using upper/lower with fillx='internal'
plt.plot(
    x_grid.tolist(), ci_upper.tolist(),
    color="gray", label="95% CI", marker="braille",
)
plt.plot(
    x_grid.tolist(), ci_lower.tolist(),
    color="gray", fillx="internal", marker="braille",
)
plt.plot(
    x_grid.tolist(), posterior_mean.tolist(),
    color="blue+", label="posterior mean", marker="braille",
)
plt.plot(
    x_grid.tolist(), true_cate.tolist(),
    color="red", label="truth", marker="braille",
)
plt.hline(0, color="gray+")
plt.title("CATE with 95% CI (fill-between)")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(76, 22)
plt.show()


# =========================================================================== #
#  4. CATE CI — plotext error bar approach
# =========================================================================== #
section(4, "CATE at discrete points — error bars (plotext pro)")

# Subsample to discrete points (error bars need spacing)
idx = np.linspace(0, len(x_grid) - 1, 12, dtype=int)
x_pts = x_grid[idx]
y_pts = posterior_mean[idx]
y_err = (1.96 * posterior_std[idx])

plt.clf()
plt.theme("pro")
plt.error(x_pts.tolist(), y_pts.tolist(), yerr=y_err.tolist(), color="blue+", label="mean ± 95% CI")
plt.plot(x_grid.tolist(), true_cate.tolist(), color="red", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("CATE Point Estimates with Error Bars")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(76, 22)
plt.show()


# =========================================================================== #
#  5. HURDLE DECOMPOSITION — dual CATEs with CI (uniplot)
# =========================================================================== #
section(5, "Hurdle Decomposition — conversion vs AOV CATE with CI (uniplot)")

conv_mean = 20 * (x_grid - 0.3)
conv_std = 1.5 * np.ones_like(x_grid)
aov_mean = 2 * np.ones_like(x_grid) + rng.normal(0, 0.3, len(x_grid))
aov_std = 3.0 * np.ones_like(x_grid)

uniplot.plot(
    ys=[
        conv_mean,
        conv_mean + 1.96 * conv_std,
        conv_mean - 1.96 * conv_std,
        aov_mean,
        aov_mean + 1.96 * aov_std,
        aov_mean - 1.96 * aov_std,
    ],
    xs=[x_grid] * 6,
    title="Hurdle CATE ± 95% CI: Conversion (blue) vs AOV (green)",
    legend_labels=[
        "conv mean", "conv upper", "conv lower",
        "aov mean", "aov upper", "aov lower",
    ],
    lines=True,
    character_set="braille",
    width=76,
    height=24,
)


# =========================================================================== #
#  6. MCMC TRACE — sigma² convergence (uniplot braille)
# =========================================================================== #
section(6, "MCMC Trace — sigma² convergence (uniplot braille)")

n_iter = 500
trace = np.cumsum(rng.normal(0, 0.05, n_iter)) * 0.01 + 1.0
trace[:50] += np.linspace(0.5, 0, 50)
# Running mean
window = 20
running_mean = np.convolve(trace, np.ones(window) / window, mode="valid")
running_x = np.arange(window - 1, n_iter)
# Target line
target = np.ones_like(running_x)

uniplot.plot(
    ys=[trace, running_mean, target],
    xs=[np.arange(n_iter), running_x, running_x],
    title="sigma² trace with running mean",
    legend_labels=["raw trace", f"MA({window})", "target"],
    lines=True,
    character_set="braille",
    width=76,
    height=20,
)


# =========================================================================== #
#  7. ERROR HISTOGRAM — plotext pro
# =========================================================================== #
section(7, "Error Distribution — estimation errors (plotext pro)")

errors = (estimated - truth).tolist()

plt.clf()
plt.theme("pro")
plt.hist(errors, bins=25, label="errors", color="blue+")
plt.vline(0, color="red")
plt.title("CATE Estimation Error Distribution")
plt.xlabel("Error (estimated - truth)")
plt.ylabel("Count")
plt.plotsize(76, 18)
plt.show()


# =========================================================================== #
#  8. POWER & FPR — grouped bar (plotext pro)
# =========================================================================== #
section(8, "Power & FPR by Scenario — grouped bar (plotext pro)")

scenarios = ["reversal", "sparse", "nonlinear", "heavy_tail", "nuisance"]
power = [0.82, 0.45, 0.78, 0.65, 0.91]
fpr = [0.04, 0.06, 0.05, 0.08, 0.03]

plt.clf()
plt.theme("pro")
plt.multiple_bar(scenarios, [power, fpr], labels=["Power", "FPR"])
plt.title("Power & FPR by Scenario")
plt.ylabel("Rate")
plt.plotsize(76, 18)
plt.show()


# =========================================================================== #
#  9. RMSE BOX PLOTS — improved (plotext pro)
# =========================================================================== #
section(9, "RMSE Distribution — box plot (plotext pro)")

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
plt.plotsize(76, 20)
plt.show()


# =========================================================================== #
# 10. POWER CURVE WITH CI — across sample sizes (plotext error bars)
# =========================================================================== #
section(10, "Power Curve with CI — across sample sizes (plotext error)")

sample_sizes = [500, 1000, 2000, 5000, 10000, 20000, 50000]
n_sims = 50
power_means = []
power_ci = []
for n in sample_sizes:
    # Simulate power increasing with n (logistic)
    p = 1 / (1 + np.exp(-0.0008 * (n - 5000)))
    draws = rng.binomial(1, p, n_sims)
    mean = draws.mean()
    se = np.sqrt(mean * (1 - mean) / n_sims)
    power_means.append(mean)
    power_ci.append(1.96 * se)

plt.clf()
plt.theme("pro")
# plotext error() parses string x-values as dates — use numeric x with custom ticks
x_idx = list(range(len(sample_sizes)))
plt.error(
    x_idx,
    power_means,
    yerr=power_ci,
    color="blue+",
    label="power ± 95% CI",
)
plt.hline(0.80, color="green")
plt.hline(0.05, color="red")
plt.xticks(x_idx, [str(n) for n in sample_sizes])
plt.title("Power vs Sample Size (80% target, 5% FPR)")
plt.ylabel("Rate")
plt.xlabel("Sample Size")
plt.plotsize(76, 20)
plt.show()


# =========================================================================== #
# 11. CONFUSION MATRIX — rich table
# =========================================================================== #
section(11, "Decision Confusion Matrix — rich table")


def color_cell(val: int, total: int, good: bool) -> Text:
    """Color cell green if good outcome, red if bad."""
    pct = val / total * 100
    color = "green" if good else "red"
    return Text(f"{val:>3} ({pct:.0f}%)", style=f"bold {color}")


# Simulated decision outcomes across all scenarios
tp, fp, fn, tn = 73, 4, 15, 8  # out of 100 seeds
total = tp + fp + fn + tn

table = Table(
    title="Decision Quality (100 simulation runs)",
    show_header=True,
    header_style="bold",
    border_style="dim",
)
table.add_column("", style="bold", width=14)
table.add_column("Predicted: Ship", justify="center", width=16)
table.add_column("Predicted: Hold", justify="center", width=16)
table.add_column("Total", justify="center", width=10)

table.add_row(
    "Actual: Ship",
    color_cell(tp, total, good=True),
    color_cell(fn, total, good=False),
    Text(f"{tp + fn}", style="dim"),
)
table.add_row(
    "Actual: Hold",
    color_cell(fp, total, good=False),
    color_cell(tn, total, good=True),
    Text(f"{fp + tn}", style="dim"),
)
table.add_section()
table.add_row(
    "Total",
    Text(f"{tp + fp}", style="dim"),
    Text(f"{fn + tn}", style="dim"),
    Text(f"{total}", style="bold"),
)

console.print(table)
console.print()

# Key metrics below the table
metrics_table = Table(show_header=False, border_style="dim", padding=(0, 2))
metrics_table.add_column("Metric", style="bold")
metrics_table.add_column("Value", justify="right")
metrics_table.add_column("Metric", style="bold")
metrics_table.add_column("Value", justify="right")

power_val = tp / (tp + fn)
fpr_val = fp / (fp + tn)
precision_val = tp / (tp + fp)
accuracy_val = (tp + tn) / total

metrics_table.add_row(
    "Power (TPR)", f"[green]{power_val:.1%}[/]",
    "FPR", f"[{'red' if fpr_val > 0.05 else 'green'}]{fpr_val:.1%}[/]",
)
metrics_table.add_row(
    "Precision", f"[green]{precision_val:.1%}[/]",
    "Accuracy", f"[green]{accuracy_val:.1%}[/]",
)
console.print(metrics_table)


# =========================================================================== #
# 12. SCENARIO SUMMARY TABLE — rich
# =========================================================================== #
section(12, "Per-Scenario Summary — rich table")

summary_table = Table(
    title="Calibration Summary by Scenario",
    show_header=True,
    header_style="bold",
    border_style="dim",
)
summary_table.add_column("Scenario", style="bold")
summary_table.add_column("RMSE", justify="right")
summary_table.add_column("Bias", justify="right")
summary_table.add_column("Coverage", justify="right")
summary_table.add_column("Power", justify="right")
summary_table.add_column("FPR", justify="right")
summary_table.add_column("Verdict", justify="center")

scenario_data = [
    ("reversal", 0.031, -0.002, 0.84, 0.82, 0.04),
    ("sparse_benefit", 0.058, 0.011, 0.72, 0.45, 0.06),
    ("nonlinear", 0.039, -0.005, 0.81, 0.78, 0.05),
    ("heavy_tail", 0.052, 0.008, 0.76, 0.65, 0.08),
    ("nuisance_inflation", 0.024, -0.001, 0.88, 0.91, 0.03),
]

for name, rmse, bias, cov, pwr, fpr_val in scenario_data:
    # Color coding: green if good, yellow if marginal, red if bad
    rmse_c = "green" if rmse < 0.04 else "yellow" if rmse < 0.06 else "red"
    bias_c = "green" if abs(bias) < 0.005 else "yellow" if abs(bias) < 0.01 else "red"
    cov_c = "green" if cov >= 0.80 else "yellow" if cov >= 0.70 else "red"
    pwr_c = "green" if pwr >= 0.80 else "yellow" if pwr >= 0.60 else "red"
    fpr_c = "green" if fpr_val <= 0.05 else "yellow" if fpr_val <= 0.08 else "red"

    # Overall verdict
    issues = sum([rmse >= 0.06, abs(bias) >= 0.01, cov < 0.70, pwr < 0.60, fpr_val > 0.08])
    warns = sum([rmse >= 0.04, abs(bias) >= 0.005, cov < 0.80, pwr < 0.80, fpr_val > 0.05])
    if issues > 0:
        verdict = "[red bold]FAIL[/]"
    elif warns > 0:
        verdict = f"[yellow]WARN ({warns})[/]"
    else:
        verdict = "[green bold]PASS[/]"

    summary_table.add_row(
        name,
        f"[{rmse_c}]{rmse:.3f}[/]",
        f"[{bias_c}]{bias:+.3f}[/]",
        f"[{cov_c}]{cov:.0%}[/]",
        f"[{pwr_c}]{pwr:.0%}[/]",
        f"[{fpr_c}]{fpr_val:.0%}[/]",
        verdict,
    )

console.print(summary_table)

console.print()
console.print("[dim]done — terminal viz showcase complete[/]")
