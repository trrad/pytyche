# PyTyche Notebooks

Marimo notebooks for interactive experiment analysis. Run with `marimo edit <notebook>.py` or headless with `python <notebook>.py`.

## Notebooks

### prove_loop.py — The Virtuous Experimentation Loop

Curated walkthrough of a complete experiment lifecycle using simulated data with known ground truth. Tests a **Smart upsell widget** on product pages with planted heterogeneous treatment effects (new visitors benefit, returning visitors don't).

**Structure (5 acts, 16 cells):**

1. **Setup** — scenario selection (preset or custom), seed control, segment configuration table
2. **Iteration 1** — broad experiment: simulation, Bayesian analysis with revenue decomposition (frequency/severity), HTE discovery via CausalForest, per-segment posteriors with stacked ridge plot
3. **The Pivot** — targeted treatment delivery: same visitors, same assignment, but non-responsive segments see control content in the treatment arm
4. **Iteration 2** — targeted experiment: re-run with suppressed effects, side-by-side comparison (ridge plot, quantile dotplot, comparison table)
5. **Honest Uncertainty** — realistic scenario with small effects showing appropriate uncertainty (CI spanning zero)

**Primary metric:** Revenue per visitor (RPV), decomposed into frequency (conversion) and severity (AOV) components. All metrics dollar-denominated.

**Key visualizations:** ridge plot (per-segment posterior distributions), decomposition chart (frequency vs severity lift), quantile dotplot (threshold-colored), threshold explorer (P(lift > threshold)), density plots with credible interval shading.

**Headless mode:** `python prove_loop.py` runs all cells without UI. Output includes RPV, dollar lift, decomposition stats, segment posteriors, and iteration comparison.

**Known limitation:** The iter2 > iter1 signal quality improvement is not reliably demonstrated at current effect sizes. The prove loop demonstrates the full pipeline mechanics (simulate, analyze, discover, target, re-analyze) but reliable iter2 improvement requires the `simulation-performance` change for tuned effect sizes against realistic noise.

### analyze.py — Experiment Analysis

Interactive analysis notebook with progressive disclosure: overall results, ridge plot overview, segment drill-downs with decomposition charts, threshold explorer with slider, and ExperimentReport export.

### discover_hte.py — HTE Discovery

Heterogeneous treatment effect discovery notebook. Per-segment density plots alongside GATE table, SQL conditions with posterior context, CATE distribution visualization.

## Running in the pytyche container

```bash
# Interactive (browser)
podman exec -it stoa-main-pytyche marimo edit /workspace/pytyche/notebooks/prove_loop.py --host 0.0.0.0

# Headless
podman exec stoa-main-pytyche python /workspace/pytyche/notebooks/prove_loop.py

# Export to HTML
podman exec stoa-main-pytyche marimo export html /workspace/pytyche/notebooks/prove_loop.py --no-include-code -o /workspace/pytyche/notebooks/prove_loop.html
```
