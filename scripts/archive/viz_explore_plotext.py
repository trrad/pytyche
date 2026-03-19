"""Explore plotext for terminal-native viz of v2-style outputs.

Run: podman compose exec pytyche python scripts/viz_explore_plotext.py
"""

import numpy as np
import plotext as plt

rng = np.random.default_rng(42)

# --------------------------------------------------------------------------- #
# 1. Recovery scatter with identity line
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("1. RECOVERY SCATTER — estimated vs truth (with identity line)")
print("=" * 60)

n_points = 100
truth = rng.uniform(-0.05, 0.15, n_points)
noise = rng.normal(0, 0.02, n_points)
estimated = truth + noise

plt.clf()
plt.scatter(truth.tolist(), estimated.tolist(), label="estimates", marker="dot")
# Identity line
line_x = [-0.05, 0.15]
plt.plot(line_x, line_x, label="y=x", color="red")
plt.title("CATE Recovery: Estimated vs Truth")
plt.xlabel("Planted Truth")
plt.ylabel("Estimated")
plt.plotsize(80, 25)
plt.show()

# --------------------------------------------------------------------------- #
# 2. Histogram — error distribution
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("2. ERROR HISTOGRAM — estimation error distribution")
print("=" * 60)

errors = (estimated - truth).tolist()

plt.clf()
plt.hist(errors, bins=25, label="errors")
plt.title("CATE Estimation Error Distribution")
plt.xlabel("Error")
plt.ylabel("Count")
plt.plotsize(80, 20)
plt.show()

# --------------------------------------------------------------------------- #
# 3. Grouped bar chart — power & FPR by scenario
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("3. GROUPED BAR — power & FPR by scenario")
print("=" * 60)

scenarios = ["reversal", "sparse", "nonlinear", "heavy_tail", "nuisance"]
power = [0.82, 0.45, 0.78, 0.65, 0.91]
fpr = [0.04, 0.06, 0.05, 0.08, 0.03]

plt.clf()
plt.multiple_bar(scenarios, [power, fpr], labels=["Power", "FPR"])
plt.title("Power & FPR by Scenario")
plt.ylabel("Rate")
plt.plotsize(80, 20)
plt.show()

# --------------------------------------------------------------------------- #
# 4. Stacked bar — decision quadrants (confusion matrix as bar)
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("4. SIMPLE BAR — decision outcomes per scenario")
print("=" * 60)

# True positive, true negative, false positive, false negative counts
tp = [16, 9, 15, 13, 18]
fn = [4, 11, 5, 7, 2]

plt.clf()
plt.stacked_bar(scenarios, [tp, fn], labels=["Correct", "Missed"])
plt.title("Detection Outcomes by Scenario (n=20 seeds)")
plt.ylabel("Count")
plt.plotsize(80, 20)
plt.show()

# --------------------------------------------------------------------------- #
# 5. MCMC trace with horizontal reference
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("5. MCMC TRACE — sigma² convergence")
print("=" * 60)

n_iter = 500
trace = np.cumsum(rng.normal(0, 0.05, n_iter)) * 0.01 + 1.0
trace[:50] += np.linspace(0.5, 0, 50)

plt.clf()
plt.plot(list(range(n_iter)), trace.tolist(), label="sigma²")
plt.hline(1.0, color="red")
plt.title("sigma² Trace (target = 1.0)")
plt.xlabel("Iteration")
plt.ylabel("sigma²")
plt.plotsize(80, 20)
plt.show()

# --------------------------------------------------------------------------- #
# 6. Hurdle decomposition — two series
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("6. HURDLE DECOMPOSITION — conversion vs AOV CATEs")
print("=" * 60)

x = np.linspace(0, 1, 50)
conv_cate = 20 * (x - 0.3)
aov_cate = rng.normal(2, 1, 50)

plt.clf()
plt.plot(x.tolist(), conv_cate.tolist(), label="Conversion CATE")
plt.scatter(x.tolist(), aov_cate.tolist(), label="AOV CATE", marker="dot")
plt.hline(0, color="gray+")
plt.title("Hurdle Decomposition: Conversion vs AOV")
plt.xlabel("x1 covariate")
plt.ylabel("CATE ($)")
plt.plotsize(80, 25)
plt.show()

# --------------------------------------------------------------------------- #
# 7. Heatmap — confusion matrix
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("7. HEATMAP — confusion matrix")
print("=" * 60)

# 2x2 confusion matrix (but plotext wants a 2D list)
matrix = [[85, 15], [8, 92]]  # [[TN, FP], [FN, TP]]

plt.clf()
plt.matrix_plot(matrix)
plt.title("Decision Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.plotsize(40, 15)
plt.show()

# --------------------------------------------------------------------------- #
# 8. Box plot — RMSE distribution per scenario
# --------------------------------------------------------------------------- #
print("\n" + "=" * 60)
print("8. BOX PLOT — RMSE by scenario")
print("=" * 60)

rmse_data = {
    "reversal": rng.normal(0.03, 0.008, 20).tolist(),
    "sparse": rng.normal(0.06, 0.015, 20).tolist(),
    "nonlinear": rng.normal(0.04, 0.010, 20).tolist(),
    "heavy_tail": rng.normal(0.05, 0.020, 20).tolist(),
    "nuisance": rng.normal(0.025, 0.005, 20).tolist(),
}

plt.clf()
plt.box(list(rmse_data.keys()), list(rmse_data.values()), quintuples=False)
plt.title("RMSE Distribution by Scenario")
plt.ylabel("RMSE")
plt.plotsize(80, 20)
plt.show()

print("\n✓ plotext exploration done")
