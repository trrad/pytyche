"""V2 Visual Confidence — at-a-glance generator verification dashboard.

Single dashboard view: one run control cell drives all panels via a shared
payload.  No panel depends on another panel's cell state — each reads directly
from ``payload``.

Run headless:  cd pytyche && python notebooks/v2_visual_confidence.py
"""

import marimo

__generated_with = "0.20.2"
app = marimo.App(width="full")

# Use the Agg backend before any pyplot import to allow headless rendering.
import matplotlib
matplotlib.use("Agg")


# ---------------------------------------------------------------------------
# Cell 1: Imports
# ---------------------------------------------------------------------------


@app.cell
def _():
    import marimo as mo
    import numpy as np

    import matplotlib.pyplot as plt

    from pytyche.v2.generate_core import (
        AssignmentConfig,
        CopulaConfig,
        FeatureSpec,
        MixtureConfig,
        MetricMode,
        SurfaceConfig,
        V2GeneratorConfig,
        sigmoid_surface,
        threshold_surface,
    )
    from pytyche.v2.visual_confidence import (
        VisualConfidencePayload,
        build_visual_confidence_payload,
    )
    from pytyche.v2.generate_core import generate_v2_core
    from pytyche.v2.summarize import summarize_v2

    return (
        AssignmentConfig,
        CopulaConfig,
        FeatureSpec,
        MetricMode,
        MixtureConfig,
        SurfaceConfig,
        V2GeneratorConfig,
        VisualConfidencePayload,
        build_visual_confidence_payload,
        generate_v2_core,
        mo,
        np,
        plt,
        sigmoid_surface,
        summarize_v2,
        threshold_surface,
    )


# ---------------------------------------------------------------------------
# Cell 2: Run controls
# ---------------------------------------------------------------------------



@app.cell
def _(mo):
    seed_slider = mo.ui.slider(
        start=0,
        stop=200,
        step=1,
        value=42,
        label="Seed",
    )
    n_visitors_slider = mo.ui.slider(
        start=500,
        stop=10000,
        step=500,
        value=2000,
        label="n_visitors",
    )
    metric_dropdown = mo.ui.dropdown(
        options=["conversion_rate", "revenue_per_visitor"],
        value="conversion_rate",
        label="Metric",
    )
    feature_sampler_dropdown = mo.ui.dropdown(
        options=["copula", "mixture"],
        value="copula",
        label="Feature sampler",
    )
    noise_slider = mo.ui.slider(
        start=0,
        stop=10,
        step=1,
        value=1,
        label="Noise level (SNR divisor)",
    )
    sparse_benefit_slider = mo.ui.slider(
        start=5,
        stop=100,
        step=5,
        value=50,
        label="Sparse-benefit prevalence (%)",
    )
    nuisance_dims_slider = mo.ui.slider(
        start=0,
        stop=10,
        step=1,
        value=0,
        label="Nuisance dimensions",
    )
    allocation_slider = mo.ui.slider(
        start=10,
        stop=90,
        step=5,
        value=50,
        label="Treatment allocation (%)",
    )

    mo.md(f"""
    ## V2 Generator — Visual Confidence Dashboard

    Configure the generator and all panels update together.

    ### Run Controls

    | Control | Widget |
    |---------|--------|
    | Seed | {seed_slider} |
    | Visitors | {n_visitors_slider} |
    | Metric | {metric_dropdown} |
    | Feature sampler | {feature_sampler_dropdown} |

    ### Stress Knobs

    | Knob | Widget |
    |------|--------|
    | Noise level | {noise_slider} |
    | Sparse-benefit prevalence | {sparse_benefit_slider} |
    | Nuisance dimensions | {nuisance_dims_slider} |
    | Treatment allocation | {allocation_slider} |
    """)

    return (
        allocation_slider,
        feature_sampler_dropdown,
        metric_dropdown,
        n_visitors_slider,
        noise_slider,
        nuisance_dims_slider,
        seed_slider,
        sparse_benefit_slider,
    )


# ---------------------------------------------------------------------------
# Cell 3: Generator — builds V2GeneratorConfig and payload
# ---------------------------------------------------------------------------


@app.cell
def _(
    AssignmentConfig,
    CopulaConfig,
    FeatureSpec,
    MetricMode,
    MixtureConfig,
    SurfaceConfig,
    V2GeneratorConfig,
    allocation_slider,
    build_visual_confidence_payload,
    feature_sampler_dropdown,
    generate_v2_core,
    metric_dropdown,
    mo,
    n_visitors_slider,
    noise_slider,
    np,
    nuisance_dims_slider,
    plt,
    seed_slider,
    sigmoid_surface,
    sparse_benefit_slider,
    summarize_v2,
    threshold_surface,
):
    from scipy import stats as _stats

    _seed = seed_slider.value
    _n_visitors = n_visitors_slider.value
    _metric_id = metric_dropdown.value
    _sampler_kind = feature_sampler_dropdown.value
    _noise_level = noise_slider.value
    _sparse_prevalence = sparse_benefit_slider.value / 100.0
    _n_nuisance = nuisance_dims_slider.value
    _allocation = allocation_slider.value / 100.0

    # Build feature specs: 2 causal + n_nuisance extra
    _causal_features = [
        FeatureSpec(name="x1", kind="continuous"),
        FeatureSpec(name="x2", kind="continuous"),
    ]
    _nuisance_features = [
        FeatureSpec(name=f"z{i}", kind="continuous") for i in range(_n_nuisance)
    ]
    _all_features = tuple(_causal_features + _nuisance_features)
    _n_features = len(_all_features)

    # Build feature sampler
    if _sampler_kind == "copula":
        _feature_sampler = CopulaConfig(
            features=_all_features,
            correlation=np.eye(_n_features),
        )
    else:
        # mixture: two clusters with distinct feature means
        _mixture_params = []
        for _cluster_params in [
            {
                "x1_mean": -1.0, "x1_std": 0.8,
                "x2_mean": 0.5, "x2_std": 0.6,
                **{f"z{i}_mean": 0.0 for i in range(_n_nuisance)},
                **{f"z{i}_std": 1.0 for i in range(_n_nuisance)},
            },
            {
                "x1_mean": 1.0, "x1_std": 0.8,
                "x2_mean": -0.5, "x2_std": 0.6,
                **{f"z{i}_mean": 0.0 for i in range(_n_nuisance)},
                **{f"z{i}_std": 1.0 for i in range(_n_nuisance)},
            },
        ]:
            _mixture_params.append(_cluster_params)
        _feature_sampler = MixtureConfig(
            features=_all_features,
            weights=(0.5, 0.5),
            cluster_params=tuple(_mixture_params),
        )

    # Build surfaces driven by stress knobs:
    # - Sparse-benefit: threshold on x1 above (1 - prevalence) quantile
    # - Noise level: controls SNR via effect size scaling (higher noise = smaller effect)
    _benefit_cutoff = float(_stats.norm.ppf(1.0 - _sparse_prevalence))
    # SNR divisor: noise_level=0 → no noise scaling (full effect), higher → smaller effect
    _snr_divisor = max(1.0, float(_noise_level))
    _lift = 0.30 / _snr_divisor  # base lift scaled by noise

    _p0_surface = SurfaceConfig(fn=lambda X: np.full(len(X), 0.30))
    _p1_surface = threshold_surface(
        SurfaceConfig(fn=lambda X: X["x1"].values.astype(float)),
        cutoff=_benefit_cutoff,
        above=min(0.30 + _lift, 0.99),
        below=0.30,
    )

    if _metric_id == "revenue_per_visitor":
        _m0_surface = SurfaceConfig(fn=lambda X: np.full(len(X), 5.0))
        _m1_surface = SurfaceConfig(fn=lambda X: np.full(len(X), 5.5))
        _sigma0_surface = SurfaceConfig(fn=lambda X: np.full(len(X), 0.5))
        _sigma1_surface = SurfaceConfig(fn=lambda X: np.full(len(X), 0.5))
        _metric_mode = MetricMode(
            metric_id=_metric_id,
            p0_surface=_p0_surface,
            p1_surface=_p1_surface,
            m0_surface=_m0_surface,
            m1_surface=_m1_surface,
            sigma0_surface=_sigma0_surface,
            sigma1_surface=_sigma1_surface,
        )
    else:
        _metric_mode = MetricMode(
            metric_id=_metric_id,
            p0_surface=_p0_surface,
            p1_surface=_p1_surface,
        )

    _config = V2GeneratorConfig(
        n_visitors=_n_visitors,
        feature_sampler=_feature_sampler,
        metric_mode=_metric_mode,
        assignment=AssignmentConfig(treatment_allocation=_allocation),
        seed=_seed,
        experiment_id=f"v2-vc-seed{_seed}",
    )

    bundle = generate_v2_core(_config)
    payload = build_visual_confidence_payload(bundle, bootstrap_seed=_seed)

    mo.md(f"""
    ### Generator Status

    Generated **{_n_visitors:,}** visitors
    Metric: `{_metric_id}`
    Sampler: `{_sampler_kind}`
    Features: {_n_features} ({_n_nuisance} nuisance)
    Allocation: {_allocation:.0%} treatment
    Seed: {_seed}
    """)

    return bundle, payload


# ---------------------------------------------------------------------------
# Cell 4: Invariant badges panel (Task 11.4)
# ---------------------------------------------------------------------------


@app.cell
def _(mo, payload):
    _BADGE_LABELS = {
        "observed_truth_boundary": "Observed / truth boundary",
        "cate_alignment": "CATE alignment",
        "decomposition_identity": "Decomposition identity (|err| <= 1e-10)",
        "effect_equals_mean_cate": "Effect = mean(CATE) (|err| <= 1e-10)",
        "cross_arm_visitor_id_uniqueness": "Cross-arm visitor_id uniqueness",
    }

    def _badge(name: str, passed: bool) -> str:
        label = _BADGE_LABELS.get(name, name)
        icon = "PASS" if passed else "FAIL"
        color = "green" if passed else "red"
        return f'<span style="color:{color};font-weight:bold">[{icon}]</span> {label}'

    _rows = "\n".join(
        f"- {_badge(name, passed)}"
        for name, passed in payload.invariants.items()
    )
    _all_pass = all(payload.invariants.values())
    _summary_color = "green" if _all_pass else "red"
    _summary_text = "All invariants pass." if _all_pass else "One or more invariants FAILED."

    mo.md(f"""
    ## Invariant Badges

    <span style="color:{_summary_color};font-weight:bold">{_summary_text}</span>

    {_rows}
    """)

    return


# ---------------------------------------------------------------------------
# Cell 5: Truth sanity panel
# ---------------------------------------------------------------------------


@app.cell
def _(bundle, mo, np, payload, plt):
    _ts = payload.truth_summary
    _ec = _ts["effect_components"]

    # --- Effect components table ---
    _ec_rows = "\n".join(
        f"| `{k}` | {v:.6f} |" for k, v in _ec.items()
    )

    # --- CATE distribution histogram ---
    _cate_vals = bundle.truth.cate_per_visitor.values

    _fig_hist, _ax_hist = plt.subplots(figsize=(6, 3))
    _ax_hist.hist(_cate_vals, bins=40, color="#4C72B0", edgecolor="white", linewidth=0.4)
    _ax_hist.axvline(float(np.mean(_cate_vals)), color="#C44E52", linewidth=1.5,
                     linestyle="--", label=f"mean = {float(np.mean(_cate_vals)):.4f}")
    _ax_hist.axvline(0.0, color="#555555", linewidth=1.0, linestyle=":", label="zero")
    _ax_hist.set_xlabel("Per-visitor CATE (τᵢ)")
    _ax_hist.set_ylabel("Count")
    _ax_hist.set_title("CATE Distribution")
    _ax_hist.legend(fontsize=8)
    _fig_hist.tight_layout()

    # --- CATE vs first continuous feature scatter ---
    # Gather all feature rows across variants (same order as cate_per_visitor).
    import pandas as _pd
    _all_visitors = _pd.concat(
        [v.visitors for v in bundle.observed.variants], ignore_index=True
    )
    # Find the first continuous numeric feature column (not a schema column).
    _schema_cols = {
        "visitor_id", "experiment_id", "variant", "converted",
        "revenue", "orders_count", "sessions_count", "cluster_id",
    }
    _feature_cols = [
        c for c in _all_visitors.columns
        if c not in _schema_cols
        and _all_visitors[c].dtype in (float, "float64", "float32")
    ]

    if _feature_cols:
        _feat_name = _feature_cols[0]
        _feat_vals = _all_visitors[_feat_name].to_numpy(dtype=float)

        _fig_scatter, _ax_scatter = plt.subplots(figsize=(6, 3))
        _ax_scatter.scatter(
            _feat_vals, _cate_vals,
            alpha=0.15, s=4, color="#4C72B0", rasterized=True,
        )
        _ax_scatter.axhline(0.0, color="#555555", linewidth=0.8, linestyle=":")
        _ax_scatter.set_xlabel(f"Feature: {_feat_name}")
        _ax_scatter.set_ylabel("CATE (τᵢ)")
        _ax_scatter.set_title(f"CATE vs {_feat_name}")
        _fig_scatter.tight_layout()
        _scatter_html = mo.as_html(_fig_scatter)
        plt.close(_fig_scatter)
        _scatter_section = f"\n\n### CATE vs Feature Scatter\n\n{_scatter_html}"
    else:
        _scatter_section = "\n\n*No continuous feature columns found for scatter plot.*"

    _hist_html = mo.as_html(_fig_hist)
    plt.close(_fig_hist)

    mo.md(f"""
    ## Truth Sanity Panel

    ### Planted Effect

    | Statistic | Value |
    |-----------|-------|
    | Planted effect | {_ts['effect']:.6f} |
    | CATE mean | {_ts['cate_mean']:.6f} |
    | CATE std | {_ts['cate_std']:.6f} |
    | CATE min | {_ts['cate_min']:.6f} |
    | CATE max | {_ts['cate_max']:.6f} |

    ### Effect Components

    | Component | Value |
    |-----------|-------|
    {_ec_rows}

    ### CATE Distribution

    {_hist_html}
    {_scatter_section}
    """)

    return


# ---------------------------------------------------------------------------
# Cell 6: Data sanity panel
# ---------------------------------------------------------------------------


@app.cell
def _(bundle, mo, np, payload, plt):
    import pandas as _pd

    _ds = payload.data_summary

    # --- Conversion rate by variant bar chart ---
    _variant_names = list(_ds.keys())
    _conv_rates = [_ds[v]["conversion_rate"] for v in _variant_names]

    _fig_conv, _ax_conv = plt.subplots(figsize=(4, 3))
    _bar_colors = ["#4C72B0", "#DD8452"]
    _ax_conv.bar(_variant_names, _conv_rates, color=_bar_colors[:len(_variant_names)])
    _ax_conv.set_ylabel("Conversion rate")
    _ax_conv.set_title("Conversion Rate by Variant")
    _ax_conv.set_ylim(0, min(1.0, max(_conv_rates) * 1.4 + 0.02))
    for _i, (_vn, _cr) in enumerate(zip(_variant_names, _conv_rates)):
        _ax_conv.text(_i, _cr + 0.005, f"{_cr:.4f}", ha="center", va="bottom", fontsize=8)
    _fig_conv.tight_layout()
    _conv_html = mo.as_html(_fig_conv)
    plt.close(_fig_conv)

    # --- Summary table ---
    _header = "| Variant | n_visitors | Conversion rate |"
    _sep = "|---------|------------|-----------------|"
    _has_revenue = any("mean_revenue" in v for v in _ds.values())
    if _has_revenue:
        _header += " Mean revenue |"
        _sep += "--------------|"

    _rows_list = []
    for _vname, _vstats in _ds.items():
        _row = (
            f"| {_vname} "
            f"| {_vstats['n_visitors']:,} "
            f"| {_vstats['conversion_rate']:.4f} "
        )
        if _has_revenue:
            _row += f"| {_vstats.get('mean_revenue', 0.0):.4f} "
        _row += "|"
        _rows_list.append(_row)

    _summary_table = "\n".join([_header, _sep] + _rows_list)

    # --- Feature distributions by variant (histograms for continuous features) ---
    _schema_cols = {
        "visitor_id", "experiment_id", "variant", "converted",
        "revenue", "orders_count", "sessions_count", "cluster_id",
    }
    _v0 = bundle.observed.variants[0]
    _v1 = bundle.observed.variants[1]
    _cont_cols = [
        c for c in _v0.visitors.columns
        if c not in _schema_cols
        and _v0.visitors[c].dtype in (float, "float64", "float32")
    ]

    _feat_section = ""
    if _cont_cols:
        _n_cols = min(len(_cont_cols), 4)
        _fig_feat, _axes_feat = plt.subplots(1, _n_cols, figsize=(4 * _n_cols, 3))
        if _n_cols == 1:
            _axes_feat = [_axes_feat]
        for _ax_f, _col in zip(_axes_feat, _cont_cols[:_n_cols]):
            _vals0 = _v0.visitors[_col].to_numpy(dtype=float)
            _vals1 = _v1.visitors[_col].to_numpy(dtype=float)
            _all_vals = np.concatenate([_vals0, _vals1])
            _bins = np.linspace(_all_vals.min(), _all_vals.max(), 30)
            _ax_f.hist(_vals0, bins=_bins, alpha=0.6, color="#4C72B0",
                       label=_v0.name, density=True)
            _ax_f.hist(_vals1, bins=_bins, alpha=0.6, color="#DD8452",
                       label=_v1.name, density=True)
            _ax_f.set_title(_col, fontsize=9)
            _ax_f.set_ylabel("Density")
            _ax_f.legend(fontsize=7)
        _fig_feat.suptitle("Feature Distributions by Variant", fontsize=10)
        _fig_feat.tight_layout()
        _feat_html = mo.as_html(_fig_feat)
        plt.close(_fig_feat)
        _feat_section = f"\n\n### Feature Distributions by Variant\n\n{_feat_html}"

    # --- Cluster prevalence (mixture sampler only) ---
    _cluster_section = ""
    if "cluster_id" in _v0.visitors.columns:
        _all_visitors = _pd.concat(
            [v.visitors for v in bundle.observed.variants], ignore_index=True
        )
        _cluster_counts = _all_visitors["cluster_id"].value_counts().sort_index()
        _cluster_ids = [str(c) for c in _cluster_counts.index]
        _cluster_pcts = (_cluster_counts.values / len(_all_visitors) * 100).tolist()

        _fig_cluster, _ax_cluster = plt.subplots(figsize=(4, 3))
        _ax_cluster.bar(_cluster_ids, _cluster_pcts, color="#55A868")
        _ax_cluster.set_xlabel("Cluster ID")
        _ax_cluster.set_ylabel("Prevalence (%)")
        _ax_cluster.set_title("Cluster Prevalence")
        for _ci, (_cid, _cpct) in enumerate(zip(_cluster_ids, _cluster_pcts)):
            _ax_cluster.text(_ci, _cpct + 0.5, f"{_cpct:.1f}%",
                             ha="center", va="bottom", fontsize=8)
        _fig_cluster.tight_layout()
        _cluster_html = mo.as_html(_fig_cluster)
        plt.close(_fig_cluster)
        _cluster_section = f"\n\n### Cluster Prevalence (Mixture Sampler)\n\n{_cluster_html}"

    mo.md(f"""
    ## Data Sanity Panel

    ### Per-Variant Summary

    {_summary_table}

    ### Conversion Rate by Variant

    {_conv_html}
    {_feat_section}
    {_cluster_section}
    """)

    return


# ---------------------------------------------------------------------------
# Cell 7: Outcome panel
# ---------------------------------------------------------------------------


@app.cell
def _(bundle, mo, np, payload, plt, summarize_v2):
    _rec = payload.recovery
    _planted = _rec["planted_effect"]
    _empirical = _rec["empirical_lift"]
    _se = _rec["bootstrap_se"]
    _error = _empirical - _planted
    _z = _error / _se if _se > 0 else float("nan")

    # --- Empirical summaries from summarize_v2 ---
    _summary = summarize_v2(bundle.observed)
    _vs = _summary.variants  # list[VariantSummary], index 0 = control
    _lift = _summary.lift

    # Build variant summary table.
    _vs_header = "| Variant | n | Conversions | Conv. rate | Revenue/visitor |"
    _vs_sep =    "|---------|---|-------------|------------|-----------------|"
    _vs_rows = "\n".join(
        f"| {v.name} | {v.n_visitors:,} | {v.n_conversions:,} "
        f"| {v.conversion_rate:.4f} | {v.revenue_per_visitor:.4f} |"
        for v in _vs
    )
    _vs_table = "\n".join([_vs_header, _vs_sep, _vs_rows])

    _rel_lift_str = (
        f"{_lift.relative_lift * 100:+.2f}%"
        if _lift.relative_lift is not None
        else "N/A (baseline = 0)"
    )

    # --- Lift comparison chart with bootstrap SE bands ---
    # Show planted truth, empirical lift, and ±1 SE / ±2 SE bands.
    _fig_lift, _ax_lift = plt.subplots(figsize=(5, 3.5))

    # Bootstrap SE bands as horizontal spans around empirical lift.
    _ax_lift.axhspan(_empirical - 2 * _se, _empirical + 2 * _se,
                     color="#4C72B0", alpha=0.12, label="±2 SE band")
    _ax_lift.axhspan(_empirical - _se, _empirical + _se,
                     color="#4C72B0", alpha=0.25, label="±1 SE band")

    # Reference lines.
    _ax_lift.axhline(0.0, color="#888888", linewidth=0.8, linestyle=":")
    _ax_lift.axhline(_planted, color="#C44E52", linewidth=2.0,
                     linestyle="--", label=f"Planted truth = {_planted:.4f}")
    _ax_lift.axhline(_empirical, color="#4C72B0", linewidth=2.0,
                     linestyle="-", label=f"Empirical lift = {_empirical:.4f}")

    # Annotate error.
    _ax_lift.annotate(
        f"error = {_error:+.4f}\nz = {_z:.2f}",
        xy=(0.97, 0.05), xycoords="axes fraction",
        ha="right", va="bottom", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc"),
    )

    _ax_lift.set_xlim(-0.5, 0.5)
    _ax_lift.set_xticks([])
    _ax_lift.set_ylabel(f"Lift ({_summary.metric})")
    _ax_lift.set_title("Empirical Lift vs Planted Truth")
    _ax_lift.legend(fontsize=8, loc="upper left")
    _fig_lift.tight_layout()
    _lift_html = mo.as_html(_fig_lift)
    plt.close(_fig_lift)

    # Recovery quality indicator.
    _n_se = abs(_z) if not np.isnan(_z) else float("inf")
    if _n_se <= 1.0:
        _quality = '<span style="color:green;font-weight:bold">GOOD recovery (|z| ≤ 1)</span>'
    elif _n_se <= 2.0:
        _quality = '<span style="color:orange;font-weight:bold">MARGINAL recovery (1 &lt; |z| ≤ 2)</span>'
    else:
        _quality = '<span style="color:red;font-weight:bold">POOR recovery (|z| &gt; 2)</span>'

    # --- Hurdle component recovery table (conditional) ---
    _component_section = ""
    if "empirical_conv_effect" in _rec:
        _pc = _rec["planted_conv_effect"]
        _pa = _rec["planted_aov_effect"]
        _ec_val = _rec["empirical_conv_effect"]
        _ea = _rec["empirical_aov_effect"]
        _et = _rec["empirical_total_effect"]
        _component_section = f"""

    ### Hurdle Component Recovery

    | Component | Planted | Empirical | Error |
    |-----------|---------|-----------|-------|
    | Conversion | {_pc:.6f} | {_ec_val:.6f} | {_ec_val - _pc:+.6f} |
    | AOV | {_pa:.6f} | {_ea:.6f} | {_ea - _pa:+.6f} |
    | **Total** | {_planted:.6f} | {_et:.6f} | {_et - _planted:+.6f} |
    """

    mo.md(f"""
    ## Outcome Panel

    ### Empirical Variant Summaries

    {_vs_table}

    **Lift ({_lift.metric}):** {_lift.absolute_lift:+.6f} absolute, {_rel_lift_str} relative
    *(baseline: `{_lift.baseline}` → comparison: `{_lift.comparison}`)*

    ### Planted Truth vs Empirical Lift

    {_lift_html}

    ### Recovery Diagnostics

    {_quality}

    | Quantity | Value |
    |----------|-------|
    | Planted effect | {_planted:.6f} |
    | Empirical lift | {_empirical:.6f} |
    | Error (empirical − planted) | {_error:+.6f} |
    | Bootstrap SE (seeded) | {_se:.6f} |
    | Z-score (error / SE) | {_z:.2f} |
    {_component_section}
    *Bootstrap SE uses the same seed as the generator run for reproducibility.*
    """)

    return


# ---------------------------------------------------------------------------
# Headless entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Run headless validation: generate payload and assert all invariants pass.
    import numpy as _np
    from scipy import stats as _stats

    from pytyche.v2.generate_core import (
        AssignmentConfig as _AssignmentConfig,
        CopulaConfig as _CopulaConfig,
        FeatureSpec as _FeatureSpec,
        MetricMode as _MetricMode,
        SurfaceConfig as _SurfaceConfig,
        V2GeneratorConfig as _V2GeneratorConfig,
        generate_v2_core as _generate_v2_core,
        threshold_surface as _threshold_surface,
    )
    from pytyche.v2.visual_confidence import (
        build_visual_confidence_payload as _build_payload,
    )

    _seed = 42
    _n_visitors = 2000
    _features = (
        _FeatureSpec(name="x1", kind="continuous"),
        _FeatureSpec(name="x2", kind="continuous"),
    )
    _sampler = _CopulaConfig(features=_features, correlation=_np.eye(2))
    _cutoff = float(_stats.norm.ppf(0.5))  # 50% prevalence
    _p0 = _SurfaceConfig(fn=lambda X: _np.full(len(X), 0.30))
    _p1 = _threshold_surface(
        _SurfaceConfig(fn=lambda X: X["x1"].values.astype(float)),
        cutoff=_cutoff,
        above=0.60,
        below=0.30,
    )
    _metric_mode = _MetricMode(
        metric_id="conversion_rate",
        p0_surface=_p0,
        p1_surface=_p1,
    )
    _config = _V2GeneratorConfig(
        n_visitors=_n_visitors,
        feature_sampler=_sampler,
        metric_mode=_metric_mode,
        assignment=_AssignmentConfig(treatment_allocation=0.5),
        seed=_seed,
        experiment_id="v2-vc-headless",
    )
    _bundle = _generate_v2_core(_config)
    _payload = _build_payload(_bundle, bootstrap_seed=_seed)

    _failed = [name for name, passed in _payload.invariants.items() if not passed]
    if _failed:
        raise AssertionError(
            f"Headless invariant check FAILED for: {_failed}\n"
            f"Full invariants: {_payload.invariants}"
        )

    print("v2_visual_confidence.py headless run OK — all invariants pass.")
    print(f"  Planted effect:  {_payload.recovery['planted_effect']:.6f}")
    print(f"  Empirical lift:  {_payload.recovery['empirical_lift']:.6f}")
    print(f"  Bootstrap SE:    {_payload.recovery['bootstrap_se']:.6f}")
    for _name, _passed in _payload.invariants.items():
        print(f"  {'PASS' if _passed else 'FAIL'}  {_name}")
