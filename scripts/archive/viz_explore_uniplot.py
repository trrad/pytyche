"""Explore uniplot for terminal-native viz of v2-style outputs.

Run: podman compose exec pytyche python scripts/viz_explore_uniplot.py
"""

import numpy as np
import uniplot

rng = np.random.default_rng(42)

# --------------------------------------------------------------------------- #
# 1. Recovery scatter: estimated CATE vs planted truth
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("1. RECOVERY SCATTER — estimated vs truth")
print("=" * 60)

n_scenarios = 5
n_seeds = 20
n_points = n_scenarios * n_seeds

truth = rng.uniform(-0.05, 0.15, n_points)
noise = rng.normal(0, 0.02, n_points)
estimated = truth + noise

uniplot.plot(
    ys=estimated,
    xs=truth,
    title="CATE Recovery: Estimated vs Truth",
    x_unit=" truth",
    y_unit=" est",
    width=70,
    height=25,
)

# --------------------------------------------------------------------------- #
# 2. Error ECDF — sorted estimation errors
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("2. ERROR ECDF — cumulative error distribution")
print("=" * 60)

errors = estimated - truth
sorted_errors = np.sort(errors)
quantiles = np.linspace(0, 1, len(sorted_errors))

uniplot.plot(
    ys=quantiles,
    xs=sorted_errors,
    title="Error ECDF",
    x_unit=" err",
    y_unit=" P",
    width=70,
    height=20,
)

# --------------------------------------------------------------------------- #
# 3. Multiple series: per-scenario recovery
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("3. PER-SCENARIO RECOVERY — overlaid series")
print("=" * 60)

scenario_names = ["reversal", "sparse", "nonlinear", "heavy_tail", "nuisance"]
series_x = []
series_y = []

for i in range(n_scenarios):
    t = truth[i * n_seeds : (i + 1) * n_seeds]
    e = estimated[i * n_seeds : (i + 1) * n_seeds]
    series_x.append(t)
    series_y.append(e)

uniplot.plot(
    ys=series_y,
    xs=series_x,
    title="Recovery by Scenario",
    legend_labels=scenario_names,
    width=70,
    height=25,
)

# --------------------------------------------------------------------------- #
# 4. MCMC trace: sigma^2 convergence
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("4. MCMC TRACE — sigma^2 convergence")
print("=" * 60)

n_iter = 500
trace = np.cumsum(rng.normal(0, 0.05, n_iter)) * 0.01 + 1.0
trace[:50] += np.linspace(0.5, 0, 50)

uniplot.plot(
    ys=trace,
    title="sigma^2 trace (target ~1.0)",
    y_unit=" sig2",
    width=70,
    height=20,
)

# --------------------------------------------------------------------------- #
# 5. Hurdle decomposition: two overlaid CATEs
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("5. HURDLE DECOMPOSITION — conversion vs AOV CATEs")
print("=" * 60)

x_covariate = np.linspace(0, 1, 50)
conv_cate = 20 * (x_covariate - 0.3)
aov_cate = rng.normal(2, 1, 50)

uniplot.plot(
    ys=[conv_cate, aov_cate],
    xs=[x_covariate, x_covariate],
    title="Hurdle Decomposition: Conversion vs AOV CATE",
    legend_labels=["Conversion CATE", "AOV CATE"],
    y_unit=" $",
    lines=True,
    width=70,
    height=25,
)

# --------------------------------------------------------------------------- #
# 6. Power curve: detection rate vs sample size
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("6. POWER CURVE — detection rate vs sample size")
print("=" * 60)

sample_sizes = np.array([500, 1000, 2000, 5000, 10000, 20000, 50000])
power = 1 / (1 + np.exp(-0.001 * (sample_sizes - 5000)))
fpr = np.full_like(power, 0.05) + rng.normal(0, 0.01, len(sample_sizes))

uniplot.plot(
    ys=[power, fpr],
    xs=[sample_sizes, sample_sizes],
    title="Power & FPR vs Sample Size",
    legend_labels=["Power", "FPR"],
    lines=True,
    width=70,
    height=20,
)

print("\n done — uniplot exploration complete")
