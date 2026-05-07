"""Showcase the pytyche matplotlib theme.

Generates a panel of charts demonstrating the visual identity.
Saves to /tmp/pytyche_theme_showcase.png for review.

Run: python pytyche/scripts/viz_theme_showcase.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

import sys
sys.path.insert(0, "pytyche/src")
from pytyche.viz.theme import apply_theme, get_palette, watermark, TITLE_FONT

apply_theme()
pal = get_palette()
rng = np.random.default_rng(42)


fig = plt.figure(figsize=(16, 14))
gs = fig.add_gridspec(3, 2)

# ============================================================
# 1. Forest plot — HTE by segment
# ============================================================
ax1 = fig.add_subplot(gs[0, 0])

labels = ["Overall", "High-value", "New visitors", "Mobile", "Returning", "Desktop", "Low-intent"]
estimates = [0.032, 0.078, 0.041, -0.012, 0.055, 0.019, -0.005]
ci_lower = [-0.005, 0.031, -0.008, -0.058, 0.012, -0.022, -0.041]
ci_upper = [0.069, 0.125, 0.090, 0.034, 0.098, 0.060, 0.031]

y_pos = np.arange(len(labels))

for i, (est, lo, hi) in enumerate(zip(estimates, ci_lower, ci_upper)):
    color = pal.blue if est > 0 else pal.red
    xerr_lo = est - lo
    xerr_hi = hi - est
    ax1.errorbar(est, i, xerr=[[xerr_lo], [xerr_hi]], fmt="o", color=color,
                 markersize=8, linewidth=2, capsize=4, capthick=1.5, zorder=5)

ax1.axvline(0, color=pal.overlay0, linewidth=1, linestyle="--", alpha=0.6)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels)
ax1.set_xlabel("Treatment Effect (RPV)")
ax1.set_title("Forest Plot: HTE by Segment", **TITLE_FONT)
ax1.invert_yaxis()
ax1.grid(axis="y", visible=False)

# ============================================================
# 2. CI band — CATE with credible intervals
# ============================================================
ax2 = fig.add_subplot(gs[0, 1])

x = np.linspace(0, 1, 80)
true_cate = 15 * (x - 0.3)
mean = true_cate + rng.normal(0, 0.4, len(x))
std = 2.0 + 1.5 * np.abs(x - 0.5)
upper = mean + 1.96 * std
lower = mean - 1.96 * std

ax2.fill_between(x, lower, upper, alpha=0.15, color=pal.blue, linewidth=0, label="95% CI")
ax2.fill_between(x, mean - 0.67 * std, mean + 0.67 * std, alpha=0.3, color=pal.blue, linewidth=0, label="50% CI")
ax2.plot(x, mean, color=pal.blue, linewidth=2, label="Posterior mean")
ax2.plot(x, true_cate, color=pal.red, linewidth=1.5, linestyle="--", label="Truth")
ax2.axhline(0, color=pal.overlay0, linewidth=0.8, linestyle=":", alpha=0.5)

n_obs = 20
obs_x = rng.uniform(0, 1, n_obs)
obs_y = np.interp(obs_x, x, true_cate) + rng.normal(0, 3, n_obs)
ax2.scatter(obs_x, obs_y, color=pal.yellow, s=25, alpha=0.8, zorder=4, label="Observed")

ax2.set_xlabel("x1 covariate")
ax2.set_ylabel("CATE ($)")
ax2.set_title("CATE with Credible Intervals", **TITLE_FONT)
ax2.legend(loc="upper left")

# ============================================================
# 3. Distribution comparison — violin + box
# ============================================================
ax3 = fig.add_subplot(gs[1, 0])

scenario_names = ["constant", "reversal", "sparse", "nonlinear", "heavy_tail"]
data = [rng.normal(mu, sig, 200) for mu, sig in
        [(0.03, 0.008), (0.06, 0.015), (0.04, 0.010), (0.05, 0.020), (0.025, 0.005)]]

parts = ax3.violinplot(data, positions=range(len(data)), showextrema=False, showmedians=False)
for i, pc in enumerate(parts["bodies"]):
    pc.set_facecolor(pal.cycle[i])
    pc.set_alpha(0.3)
    pc.set_edgecolor(pal.cycle[i])

bp = ax3.boxplot(data, positions=range(len(data)), widths=0.15, patch_artist=True,
                 showfliers=False, medianprops=dict(color=pal.text, linewidth=2))
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(pal.cycle[i])
    patch.set_alpha(0.6)
    patch.set_edgecolor(pal.cycle[i])
for element in ["whiskers", "caps"]:
    for line in bp[element]:
        line.set_color(pal.overlay0)

ax3.set_xticks(range(len(scenario_names)))
ax3.set_xticklabels(scenario_names)
ax3.set_ylabel("RMSE")
ax3.set_title("RMSE Distribution by Scenario", **TITLE_FONT)

# ============================================================
# 4. Density / histogram overlay
# ============================================================
ax4 = fig.add_subplot(gs[1, 1])

for i, (name, mu, sig) in enumerate([
    ("Control", 45, 12),
    ("Treatment A", 52, 10),
    ("Treatment B", 48, 15),
]):
    samples = rng.normal(mu, sig, 500)
    ax4.hist(samples, bins=35, alpha=0.25, color=pal.cycle[i], density=True, label=name)
    xd = np.linspace(samples.min(), samples.max(), 100)
    ax4.plot(xd, stats.norm.pdf(xd, mu, sig), color=pal.cycle[i], linewidth=1.5)

ax4.set_xlabel("Revenue per Visitor ($)")
ax4.set_ylabel("Density")
ax4.set_title("Revenue Distribution by Variant", **TITLE_FONT)
ax4.legend()

# ============================================================
# 5. Power curve with CI
# ============================================================
ax5 = fig.add_subplot(gs[2, 0])

sample_sizes = np.array([500, 1000, 2000, 5000, 10000, 20000, 50000])
n_sims = 50
power_means = []
power_ci = []
for n in sample_sizes:
    p = 1 / (1 + np.exp(-0.0008 * (n - 5000)))
    draws = rng.binomial(1, p, n_sims)
    m = draws.mean()
    se = np.sqrt(m * (1 - m) / n_sims)
    power_means.append(m)
    power_ci.append(1.96 * se)

power_means = np.array(power_means)
power_ci = np.array(power_ci)

ax5.fill_between(sample_sizes, power_means - power_ci, power_means + power_ci,
                 alpha=0.2, color=pal.blue)
ax5.plot(sample_sizes, power_means, "-o", color=pal.blue, markersize=5, label="Power")
ax5.axhline(0.80, color=pal.green, linewidth=1, linestyle="--", alpha=0.7, label="80% target")
ax5.axhline(0.05, color=pal.red, linewidth=1, linestyle="--", alpha=0.7, label="5% FPR")
ax5.set_xscale("log")
ax5.set_xlabel("Sample Size")
ax5.set_ylabel("Rate")
ax5.set_title("Power vs Sample Size", **TITLE_FONT)
ax5.legend(loc="center right")

# ============================================================
# 6. Grouped bar — scenario comparison
# ============================================================
ax6 = fig.add_subplot(gs[2, 1])

scenarios = ["constant", "reversal", "sparse", "nonlinear", "heavy_tail"]
metrics = {
    "Power": [0.82, 0.45, 0.78, 0.65, 0.91],
    "Coverage": [0.84, 0.72, 0.81, 0.76, 0.88],
}
x_pos = np.arange(len(scenarios))
bar_width = 0.35

for i, (metric_name, values) in enumerate(metrics.items()):
    offset = (i - 0.5) * bar_width
    bars = ax6.bar(x_pos + offset, values, bar_width, label=metric_name,
                   color=pal.cycle[i], alpha=0.8, edgecolor=pal.cycle[i])

ax6.axhline(0.80, color=pal.green, linewidth=1, linestyle="--", alpha=0.5, label="80% target")
ax6.set_xticks(x_pos)
ax6.set_xticklabels(scenarios)
ax6.set_ylabel("Rate")
ax6.set_title("Power & Coverage by Scenario", **TITLE_FONT)
ax6.legend()
ax6.set_ylim(0, 1.05)

# ============================================================
# Save
# ============================================================
watermark(fig)

from pathlib import Path

out_dir = Path("pytyche/runs/viz_showcase")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "theme_showcase.png"

fig.savefig(out_path)
fig.savefig("/tmp/pytyche_theme_showcase.png")
plt.close()

print(f"Saved to {out_path}")
print(f"Also at /tmp/pytyche_theme_showcase.png")
