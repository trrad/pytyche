"""Explore CI band rendering approaches.

Run: podman compose exec pytyche python scripts/viz_ci_explore.py
"""

import numpy as np
import plotext as plt
import uniplot
from rich.console import Console

console = Console()
rng = np.random.default_rng(42)

DIVIDER = "─" * 76

# --- All-RGB palette (bypasses terminal theme remapping) ---
CI_CLOUD = (55, 55, 120)       # dim blue-purple background
OBSERVED = (255, 200, 40)      # bright yellow-gold
MEAN_LINE = (60, 220, 120)     # bright green
TRUTH_LINE = (255, 70, 70)     # bright red
BOUNDS = (100, 100, 170)       # medium blue-purple
ZERO_LINE = (120, 120, 120)    # neutral gray


def section(num: int, title: str) -> None:
    console.print()
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print(f"[bold cyan]  {num}. {title}[/]")
    console.print(f"[bold cyan]{DIVIDER}[/]")
    console.print()


# Shared data
x = np.linspace(0, 1, 40)
true_cate = 15 * (x - 0.3)
mean = true_cate + rng.normal(0, 0.5, len(x))
std = 2.0 + 1.5 * np.abs(x - 0.5)
upper = mean + 1.96 * std
lower = mean - 1.96 * std


# =========================================================================== #
#  1. Approach: scatter fill the CI region with many points
# =========================================================================== #
section(1, "Scatter-fill CI region (plotext)")

# Generate a cloud of points inside the CI band
n_fill = 800
fill_x = rng.uniform(x[0], x[-1], n_fill)
# Interpolate upper/lower at each random x
fill_upper = np.interp(fill_x, x, upper)
fill_lower = np.interp(fill_x, x, lower)
fill_y = rng.uniform(fill_lower, fill_upper)

plt.clf()
plt.theme("pro")
plt.scatter(fill_x.tolist(), fill_y.tolist(), marker=".", color=(80, 80, 140), label="95% CI")
plt.plot(x.tolist(), mean.tolist(), color="blue+", label="posterior mean", marker="braille")
plt.plot(x.tolist(), true_cate.tolist(), color="red", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("CI via scatter fill (n=800 random points)")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(76, 22)
plt.show()


# =========================================================================== #
#  2. Approach: dense horizontal line fill using plotext
# =========================================================================== #
section(2, "Horizontal line fill (plotext)")

plt.clf()
plt.theme("pro")

# Draw many short horizontal segments filling the band
n_slices = 80  # vertical resolution
for i in range(len(x) - 1):
    x_mid = (x[i] + x[i + 1]) / 2
    lo = min(lower[i], lower[i + 1])
    hi = max(upper[i], upper[i + 1])
    ys = np.linspace(lo, hi, n_slices)
    xs = np.full_like(ys, x_mid)
    plt.scatter(xs.tolist(), ys.tolist(), marker=".", color=(70, 70, 130))

plt.plot(x.tolist(), mean.tolist(), color="blue+", label="mean", marker="braille")
plt.plot(x.tolist(), true_cate.tolist(), color="red", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("CI via dense vertical scatter columns")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(76, 22)
plt.show()


# =========================================================================== #
#  3. Approach: plotext plot with fillx=True from upper and lower
# =========================================================================== #
section(3, "fillx=True upper + lower (plotext)")

plt.clf()
plt.theme("pro")

# fillx=True fills from line down to y=0. So if we plot upper with fillx=True
# and lower with fillx=True in a different color, the overlap is the "outside"
# and we can visually get a band effect.
plt.plot(x.tolist(), upper.tolist(), color=(100, 100, 160), fillx=True, label="upper fill")
plt.plot(x.tolist(), lower.tolist(), color="black", fillx=True, label="lower mask")
plt.plot(x.tolist(), mean.tolist(), color="blue+", label="mean", marker="braille")
plt.plot(x.tolist(), true_cate.tolist(), color="red", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("CI via fillx=True (upper fill + lower mask)")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(76, 22)
plt.show()


# =========================================================================== #
#  4. Approach: uniplot with more samples inside the band
# =========================================================================== #
section(4, "Posterior sample spaghetti (uniplot braille)")

# Draw many posterior draws as faint lines — the "spaghetti plot" approach
n_draws = 30
draws = []
for _ in range(n_draws):
    draw = mean + rng.normal(0, 1) * std
    draws.append(draw)

# Plot all draws + mean + truth
all_ys = draws + [mean, true_cate]
all_xs = [x] * len(all_ys)
labels = [None] * n_draws + ["posterior mean", "truth"]

# uniplot doesn't support None labels — use empty strings or skip legend
# Just plot draws as unlabeled, then overlay mean/truth
all_ys = draws + [mean, upper, lower, true_cate]
uniplot.plot(
    ys=all_ys,
    xs=[x] * len(all_ys),
    title="Posterior Spaghetti (30 draws + mean + 95% bounds)",
    legend_labels=(
        [""] * n_draws
        + ["mean", "95% upper", "95% lower", "truth"]
    ),
    lines=True,
    character_set="braille",
    width=76,
    height=22,
)


# =========================================================================== #
#  5. Approach: uniplot scatter cloud inside CI
# =========================================================================== #
section(5, "Scatter cloud inside CI (uniplot braille)")

# Dense scatter inside the band — like a density heatmap approximation
n_cloud = 2000
cloud_x = rng.uniform(x[0], x[-1], n_cloud)
cloud_upper = np.interp(cloud_x, x, upper)
cloud_lower = np.interp(cloud_x, x, lower)
# Weight toward the mean (normal-ish distribution within the band)
cloud_mean = np.interp(cloud_x, x, mean)
cloud_std_local = np.interp(cloud_x, x, std)
cloud_y = cloud_mean + rng.normal(0, 1, n_cloud) * cloud_std_local
# Clip to bounds
cloud_y = np.clip(cloud_y, cloud_lower, cloud_upper)

uniplot.plot(
    ys=[cloud_y, mean, true_cate],
    xs=[cloud_x, x, x],
    title="CI as posterior density cloud (n=2000)",
    legend_labels=["posterior samples", "mean", "truth"],
    lines=[False, True, True],
    character_set="braille",
    width=76,
    height=22,
)


# =========================================================================== #
#  6. Approach: plotext with two series + fillx='internal'
#     but with REVERSED plotting order and explicit color contrast
# =========================================================================== #
section(6, "fillx='internal' with color contrast (plotext)")

plt.clf()
plt.theme("pro")

# Plot lower first, then upper with internal fill — should fill between them
plt.plot(x.tolist(), upper.tolist(), color=(120, 120, 180), marker="braille", label="95% CI")
plt.plot(x.tolist(), lower.tolist(), color=(120, 120, 180), marker="braille", fillx="internal")
plt.plot(x.tolist(), mean.tolist(), color="cyan+", label="mean", marker="braille")
plt.plot(x.tolist(), true_cate.tolist(), color="red+", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("fillx='internal' (upper then lower, matching color)")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(76, 22)
plt.show()


# =========================================================================== #
#  7. Approach: plotext scatter band with braille markers
# =========================================================================== #
section(7, "Braille scatter band (plotext)")

plt.clf()
plt.theme("pro")

# Dense fill at each x position using braille scatter
band_x = []
band_y = []
for i in range(len(x)):
    n_pts = 40
    ys = np.linspace(lower[i], upper[i], n_pts)
    band_x.extend([x[i]] * n_pts)
    band_y.extend(ys.tolist())

plt.scatter(band_x, band_y, marker="braille", color=(90, 90, 150), label="95% CI")
plt.plot(x.tolist(), mean.tolist(), color="cyan+", label="mean", marker="braille")
plt.plot(x.tolist(), true_cate.tolist(), color="red+", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("CI band via braille scatter columns")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(76, 22)
plt.show()


# =========================================================================== #
#  8. Best approach: Gaussian scatter fill + observed data (plotext)
#     with improved color contrast
# =========================================================================== #
section(8, "Gaussian density CI + observed data (plotext, improved colors)")

# Simulated observed CATEs (what you'd get from individual units)
n_obs = 30
obs_x = rng.uniform(x[0], x[-1], n_obs)
obs_truth = np.interp(obs_x, x, true_cate)
obs_y = obs_truth + rng.normal(0, 3, n_obs)  # noisy individual-level

# Gaussian-weighted density cloud
n_fill = 2000
fill_x = rng.uniform(x[0], x[-1], n_fill)
fill_upper = np.interp(fill_x, x, upper)
fill_lower = np.interp(fill_x, x, lower)
fill_mean = np.interp(fill_x, x, mean)
fill_std = np.interp(fill_x, x, std)
fill_y = fill_mean + rng.normal(0, 1, n_fill) * fill_std
fill_y = np.clip(fill_y, fill_lower, fill_upper)

plt.clf()
plt.theme("pro")
plt.scatter(fill_x.tolist(), fill_y.tolist(), marker=".", color=(55, 55, 120), label="95% CI density")
plt.scatter(obs_x.tolist(), obs_y.tolist(), marker="dot", color="yellow+", label="observed CATEs")
plt.plot(x.tolist(), mean.tolist(), color="green+", label="posterior mean", marker="braille")
plt.plot(x.tolist(), true_cate.tolist(), color="red+", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("CATE with Gaussian CI density + observations")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(80, 24)
plt.show()


# =========================================================================== #
#  9. Same approach in uniplot braille
# =========================================================================== #
section(9, "Gaussian density CI + observed data (uniplot braille)")

uniplot.plot(
    ys=[fill_y, obs_y, mean, true_cate],
    xs=[fill_x, obs_x, x, x],
    title="CATE with Gaussian CI density + observations (braille)",
    legend_labels=["95% CI density", "observed", "posterior mean", "truth"],
    lines=[False, False, True, True],
    character_set="braille",
    width=80,
    height=24,
)


# =========================================================================== #
# 10. Plotext: envelope lines + scatter fill (hybrid)
#     Clear color separation: green mean, red truth, blue CI, yellow obs
# =========================================================================== #
section(10, "Hybrid: envelope lines + density fill (plotext)")

plt.clf()
plt.theme("pro")
# Scatter density cloud (dim, background)
plt.scatter(fill_x.tolist(), fill_y.tolist(), marker=".", color=(50, 50, 100), label="posterior density")
# Envelope boundary lines
plt.plot(x.tolist(), upper.tolist(), color=(100, 100, 160), marker="braille", label="95% bounds")
plt.plot(x.tolist(), lower.tolist(), color=(100, 100, 160), marker="braille")
# Observed data
plt.scatter(obs_x.tolist(), obs_y.tolist(), marker="dot", color="yellow+", label="observed")
# Mean and truth — max contrast
plt.plot(x.tolist(), mean.tolist(), color="green+", label="posterior mean", marker="braille")
plt.plot(x.tolist(), true_cate.tolist(), color="red+", label="truth", marker="braille")
plt.hline(0, color="gray+")
plt.title("CATE: density fill + envelope bounds + observations")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(80, 24)
plt.show()


console.print()
console.print("[dim]done — CI exploration complete[/]")
