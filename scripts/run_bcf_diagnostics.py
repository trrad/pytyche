"""BCF posterior calibration diagnostic runner.

The primary development tool for BCF model work. Generates data from a
template (with known truth), fits the BCF model, extracts diagnostics,
and produces a multi-chart terminal report.

Subsumes: diag_bcf_500k.py, diag_hurdle_stochtree.py, diag_hurdle_simple.py.

Usage:
  python scripts/run_bcf_diagnostics.py                           # defaults
  python scripts/run_bcf_diagnostics.py --estimator joint --n 50000
  python scripts/run_bcf_diagnostics.py --estimator proto --n 20000
  python scripts/run_bcf_diagnostics.py --compare                 # side-by-side
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotext as plt
import uniplot
from rich.console import Console
from rich.table import Table
from rich.text import Text

from pytyche.bcf.diagnostics import (
    BCFDiagnosticData,
    compute_calibration_curve,
    compute_chain_diagnostics,
    compute_channel_attribution,
    compute_channel_calibration,
    compute_coverage,
    compute_decile_calibration,
    compute_miscalibration_area,
    compute_ppc_binary,
    compute_ppc_continuous,
    compute_quintile_calibration,
    compute_scorecard,
    compute_selection_bias,
    compute_sigma2_trace,
    extract_diagnostics_gpu,
    extract_diagnostics_joint,
    extract_diagnostics_proto,
    presort_samples,
)
from pytyche.diagnostics.convergence import compute_ess


# --- Chart dimensions (80-col terminal constraint) ---
# uniplot width=60 → ~74 cols rendered (plot area + axis labels + legend)
# plotext W=56 → ~60 cols rendered
# rich CONSOLE_W=72 → tables fit within 76 cols with border
W = 56     # plotext chart width
H = 14     # chart height
UNI_W = 60  # uniplot plot-area width (renders ~74 total)
CONSOLE_W = 72  # rich console width


# ---------------------------------------------------------------------------
# Output helpers (same pattern as viz_run.py)
# ---------------------------------------------------------------------------


def capture_plotext() -> str:
    return plt.build()


def capture_uniplot(**kwargs) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        uniplot.plot(**kwargs)
    return buf.getvalue()


def capture_rich(render_fn) -> str:
    buf = io.StringIO()
    c = Console(file=buf, force_terminal=True, width=CONSOLE_W)
    render_fn(c)
    return buf.getvalue()


def write_chart(run_dir: Path, num: int, name: str, content: str) -> Path:
    filename = f"{num:02d}_{name}.ans"
    path = run_dir / filename
    path.write_text(content)
    return path


def fmt(val: float, decimals: int = 3) -> str:
    if np.isnan(val):
        return "N/A"
    return f"{val:.{decimals}f}"


# ---------------------------------------------------------------------------
# Chart generators
# ---------------------------------------------------------------------------


def chart_sigma2_trace(diag: BCFDiagnosticData) -> str:
    """01: σ² trace — convergence check."""
    s2 = diag.sigma2_samples
    iters = np.arange(len(s2)).tolist()

    # Running mean
    window = max(len(s2) // 10, 2)
    running = np.convolve(s2, np.ones(window) / window, mode="valid")
    running_x = np.arange(window - 1, len(s2))

    return capture_uniplot(
        ys=[s2.tolist(), running.tolist()],
        xs=[iters, running_x.tolist()],
        title="sigma^2 trace",
        legend_labels=["raw", f"MA({window})"],
        lines=True,
        character_set="braille",
        width=UNI_W,
        height=H,
    )


def chart_coverage(
    diag: BCFDiagnosticData,
    *,
    coverage: dict[str, float] | None = None,
) -> str | None:
    """02: Coverage plot — nominal vs actual at 50/80/90/95%."""
    if diag.true_rpv_cate is None:
        return None

    cov = coverage or compute_coverage(diag.rpv_cate_samples, diag.true_rpv_cate)
    nominals = [50, 80, 90, 95]
    actual_vals = [cov[f"coverage_{n}"] for n in nominals]
    nominal_vals = [n / 100 for n in nominals]

    plt.clf()
    plt.theme("pro")
    labels = [f"{n}%" for n in nominals]
    plt.multiple_bar(
        labels,
        [nominal_vals, actual_vals],
        labels=["nominal", "actual"],
    )
    plt.title("Coverage: Nominal vs Actual")
    plt.ylabel("Coverage")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_calibration_curve(diag: BCFDiagnosticData) -> str | None:
    """03: P(τ>0) calibration curve."""
    if diag.true_rpv_cate is None:
        return None

    p_pos = (diag.rpv_cate_samples > 0).mean(axis=1)
    truly_pos = (diag.true_rpv_cate > 0).astype(float)
    cal = compute_calibration_curve(p_pos, truly_pos, n_bins=10)

    if len(cal["predicted"]) < 3:
        return None

    diagonal = [0.0, 1.0]
    return capture_uniplot(
        ys=[cal["actual"], diagonal],
        xs=[cal["predicted"], diagonal],
        title="P(tau>0) Calibration",
        legend_labels=["actual", "ideal"],
        lines=[False, True],
        character_set="braille",
        width=UNI_W,
        height=H,
    )


def chart_channel_scatter_binary(diag: BCFDiagnosticData) -> str | None:
    """04: Binary channel — estimated vs true conversion CATE."""
    if diag.true_p0 is None or diag.estimator not in ("joint", "gpu"):
        return None

    # Need full samples or pre-computed means
    if diag.p0_samples is not None and diag.p1_samples is not None:
        est_conv = (diag.p1_samples - diag.p0_samples).mean(axis=1)
    elif diag.p0_mean is not None and diag.p1_mean is not None:
        est_conv = diag.p1_mean - diag.p0_mean
    else:
        return None
    true_conv = diag.true_p1 - diag.true_p0

    # Subsample for plotting
    n = len(est_conv)
    idx = np.random.default_rng(42).choice(n, min(n, 2000), replace=False)
    lo = min(true_conv[idx].min(), est_conv[idx].min())
    hi = max(true_conv[idx].max(), est_conv[idx].max())

    return capture_uniplot(
        ys=[est_conv[idx].tolist(), [lo, hi]],
        xs=[true_conv[idx].tolist(), [lo, hi]],
        title="Binary Channel: Est vs True conv CATE",
        legend_labels=["estimates", "y=x"],
        lines=[False, True],
        character_set="braille",
        width=UNI_W,
        height=H,
    )


def chart_channel_scatter_continuous(diag: BCFDiagnosticData) -> str | None:
    """05: Continuous channel — estimated vs true severity CATE."""
    if diag.true_m0 is None or diag.estimator != "joint":
        return None

    # Severity CATE on log scale: tau_c * (b1-b0) = tau_c
    b0, b1 = -0.5, 0.5
    est_sev = diag.tau_cont_samples.mean(axis=1) * (b1 - b0)
    true_sev = np.log(diag.true_m1) - np.log(diag.true_m0)

    n = len(est_sev)
    idx = np.random.default_rng(42).choice(n, min(n, 2000), replace=False)
    lo = min(true_sev[idx].min(), est_sev[idx].min())
    hi = max(true_sev[idx].max(), est_sev[idx].max())

    return capture_uniplot(
        ys=[est_sev[idx].tolist(), [lo, hi]],
        xs=[true_sev[idx].tolist(), [lo, hi]],
        title="Continuous Channel: Est vs True log-sev CATE",
        legend_labels=["estimates", "y=x"],
        lines=[False, True],
        character_set="braille",
        width=UNI_W,
        height=H,
    )


def chart_rpv_scatter(diag: BCFDiagnosticData) -> str | None:
    """06: Composed RPV CATE scatter — the bottom line."""
    if diag.true_rpv_cate is None:
        return None

    est_rpv = diag.rpv_cate_samples.mean(axis=1)
    truth = diag.true_rpv_cate

    n = len(est_rpv)
    idx = np.random.default_rng(42).choice(n, min(n, 2000), replace=False)
    lo = min(truth[idx].min(), est_rpv[idx].min())
    hi = max(truth[idx].max(), est_rpv[idx].max())

    return capture_uniplot(
        ys=[est_rpv[idx].tolist(), [lo, hi]],
        xs=[truth[idx].tolist(), [lo, hi]],
        title="RPV CATE: Estimated vs Truth ($)",
        legend_labels=["estimates", "y=x"],
        lines=[False, True],
        character_set="braille",
        width=UNI_W,
        height=H,
    )


def chart_ppc_conversion(diag: BCFDiagnosticData) -> str | None:
    """07: PPC conversion rate by decile."""
    ppc = compute_ppc_binary(diag, n_bins=10)

    if ppc is None:
        return None

    if not ppc["predicted_rates"]:
        return "[no PPC data]"

    labels = [f"D{i+1}" for i in range(len(ppc["predicted_rates"]))]

    plt.clf()
    plt.theme("pro")
    plt.multiple_bar(
        labels,
        [ppc["predicted_rates"], ppc["observed_rates"]],
        labels=["predicted", "observed"],
    )
    plt.title("PPC: Conversion Rate by Decile")
    plt.ylabel("Conv Rate")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_ppc_log_revenue(diag: BCFDiagnosticData) -> str | None:
    """08: PPC log-revenue distribution for converters."""
    ppc = compute_ppc_continuous(diag)

    if ppc is None:
        return None

    if not ppc["observed_log_y"]:
        return "[no converters for PPC]"

    plt.clf()
    plt.theme("pro")
    plt.hist(ppc["observed_log_y"], bins=30, label="observed", color="blue+")
    if ppc["predicted_log_y"]:
        plt.hist(ppc["predicted_log_y"], bins=30, label="predicted", color="red")
    plt.title("PPC: Log-Revenue (converters)")
    plt.xlabel("log(revenue)")
    plt.ylabel("Count")
    plt.plotsize(W, H)
    return capture_plotext()


def chart_quintile_table(
    diag: BCFDiagnosticData,
    *,
    quintiles: list[dict] | None = None,
) -> str | None:
    """09: Quintile calibration table."""
    if quintiles is None:
        quintiles = compute_quintile_calibration(diag)
    if quintiles is None:
        return None

    def render(c: Console) -> None:
        t = Table(
            title="Quintile Calibration (by estimated CATE rank)",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Q", style="bold", justify="right")
        t.add_column("n", justify="right")
        t.add_column("Est Mean", justify="right")
        t.add_column("True Mean", justify="right")
        t.add_column("Sign Acc", justify="right")
        t.add_column("Cov 90%", justify="right")
        t.add_column("Rank ρ", justify="right")
        t.add_column("% Neg T", justify="right")
        t.add_column("% Neg E", justify="right")

        for q in quintiles:
            sign_c = "green" if q["sign_accuracy"] > 0.8 else "yellow" if q["sign_accuracy"] > 0.65 else "red"
            cov_c = "green" if 0.85 <= q["coverage_90"] <= 0.95 else "yellow" if q["coverage_90"] >= 0.75 else "red"

            t.add_row(
                str(q["quintile"]),
                f"{q['n']:,d}",
                f"{q['est_mean']:+.4f}",
                f"{q['true_mean']:+.4f}",
                Text(f"{q['sign_accuracy']:.0%}", style=sign_c),
                Text(f"{q['coverage_90']:.0%}", style=cov_c),
                fmt(q["rank_corr"]),
                f"{q['frac_neg_true']:.0%}",
                f"{q['frac_neg_est']:.0%}",
            )
        c.print(t)

    return capture_rich(render)


def chart_decile_table(
    diag: BCFDiagnosticData,
    *,
    deciles: list[dict] | None = None,
) -> str | None:
    """10: Decile bucket analysis."""
    if deciles is None:
        deciles = compute_decile_calibration(diag)
    if deciles is None:
        return None

    def render(c: Console) -> None:
        t = Table(
            title="Decile Calibration (by estimated CATE rank)",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("D", style="bold", justify="right")
        t.add_column("n", justify="right")
        t.add_column("Est Mean", justify="right")
        t.add_column("True Mean", justify="right")
        t.add_column("Sign Acc", justify="right")
        t.add_column("% Neg T", justify="right")
        t.add_column("% Neg E", justify="right")

        for q in deciles:
            t.add_row(
                str(q["quintile"]),
                f"{q['n']:,d}",
                f"{q['est_mean']:+.4f}",
                f"{q['true_mean']:+.4f}",
                f"{q['sign_accuracy']:.0%}",
                f"{q['frac_neg_true']:.0%}",
                f"{q['frac_neg_est']:.0%}",
            )
        c.print(t)

    return capture_rich(render)


def chart_scorecard(
    diag: BCFDiagnosticData,
    *,
    scorecard: dict | None = None,
) -> str:
    """11: Summary scorecard with traffic-light coloring."""
    if scorecard is None:
        scorecard = compute_scorecard(diag)

    def render(c: Console) -> None:
        t = Table(
            title=f"Diagnostic Scorecard ({diag.estimator})",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Metric", style="bold")
        t.add_column("Value", justify="right")
        t.add_column("Grade", justify="center")
        t.add_column("Detail", style="dim")

        for _key, info in scorecard.items():
            grade = info["grade"]
            val = info["value"]
            label = info["label"]
            detail = info.get("detail", "")

            if isinstance(val, float):
                val_str = f"{val:.4f}"
            else:
                val_str = str(val)

            grade_style = grade if grade in ("green", "yellow", "red") else "dim"
            grade_text = Text(grade.upper(), style=f"bold {grade_style}")

            t.add_row(label, val_str, grade_text, detail)

        c.print(t)

    return capture_rich(render)


# ---------------------------------------------------------------------------
# Data generation and model fitting
# ---------------------------------------------------------------------------


def generate_and_fit(
    estimator: str,
    n_visitors: int,
    template_name: str,
    effect_scale: float,
    baseline_rate: float,
    hte_scale: float,
    n_nuisance: int,
    n_correlated: int,
    num_trees_mu: int,
    num_trees_tau: int,
    num_gfr: int,
    num_burnin: int,
    num_mcmc: int,
    seed: int,
    console: Console,
    num_chains: int = 1,
    gfr_backend: str = "gpu",
    severity_sigma: float = 0.5,
) -> BCFDiagnosticData:
    """Generate data, fit model, extract diagnostics."""
    from pytyche.generators.core import compute_potential_outcomes, sample_features
    from pytyche.generators.scenarios import TEMPLATES

    t0 = time.perf_counter()

    # 1. Generate features
    console.print(f"  Generating {n_visitors:,d} visitors ({template_name})...")
    template_fn = TEMPLATES[template_name]
    gen_config, _meta = template_fn(
        metric_id="revenue_per_visitor",
        effect_scale=effect_scale,
        baseline_rate=baseline_rate,
        hte_scale=hte_scale,
        severity_sigma=severity_sigma,
        seed=seed,
        n_visitors=n_visitors,
        n_nuisance=n_nuisance,
        n_correlated=n_correlated,
    )

    rng = np.random.default_rng(seed + 1)
    t_sample = time.perf_counter()
    features_df = sample_features(gen_config.feature_sampler, rng, n_visitors)
    t_sample_done = time.perf_counter()

    # 2. Compute truth
    truth = compute_potential_outcomes(
        features_df, gen_config.metric_mode, gen_config.revenue_model,
    )
    t_truth_done = time.perf_counter()
    rpv0 = truth.p0_values * truth.m0_values
    rpv1 = truth.p1_values * truth.m1_values
    true_tau = rpv1 - rpv0

    cluster_id = (
        features_df["cluster_id"].values.copy()
        if "cluster_id" in features_df.columns
        else None
    )

    # 3. Encode features
    import pandas as pd
    features_df = features_df.drop(columns=["cluster_id"], errors="ignore")
    features_encoded = pd.get_dummies(features_df, drop_first=True)
    features_encoded = features_encoded.reindex(
        sorted(features_encoded.columns), axis=1,
    )
    X = features_encoded.values.astype(float)
    t_encode_done = time.perf_counter()
    console.print(
        f"  Features: {X.shape[0]:,d} x {X.shape[1]} cols  "
        f"[dim](sample={t_sample_done - t_sample:.1f}s, "
        f"truth={t_truth_done - t_sample_done:.1f}s, "
        f"encode={t_encode_done - t_truth_done:.1f}s)[/]"
    )

    # 4. 50/50 assignment + outcomes
    Z = rng.integers(0, 2, size=len(X)).astype(float)
    p_convert = np.where(Z, truth.p1_values, truth.p0_values)
    converted = rng.random(len(Z)) < p_convert
    m_z = np.where(Z, truth.m1_values, truth.m0_values)
    sigma_z = np.where(Z, truth.sigma1_values, truth.sigma0_values)
    log_mu = np.log(m_z) - sigma_z**2 / 2
    severity = np.exp(rng.normal(log_mu, sigma_z))
    Y_rev = np.where(converted, severity, 0.0)

    console.print(
        f"  Outcomes: mean rev={Y_rev.mean():.4f}, "
        f"conv rate={converted.mean():.1%}"
    )

    data_gen_seconds = time.perf_counter() - t0

    # 5. Fit model
    pi = np.full(len(X), 0.5)
    console.print(f"  Fitting {estimator} hurdle BCF...")
    t_fit = time.perf_counter()

    if estimator == "joint":
        from stochtree.hurdle_bcf import HurdleBCFModel

        total_iters = num_gfr + num_burnin + num_mcmc
        def _joint_progress(i: int, phase_total: int, s2: float) -> None:
            phase = "burnin" if phase_total == num_burnin else "mcmc"
            elapsed = time.perf_counter() - t_fit
            s_per_iter = elapsed / max(i, 1) if phase == "burnin" else None
            extra = f"  {s_per_iter:.2f}s/iter" if s_per_iter else ""
            console.print(
                f"  [{phase} {i}/{phase_total}] "
                f"sigma2={s2:.4f}  elapsed={elapsed:.0f}s{extra}"
            )

        model = HurdleBCFModel()
        model.sample(
            X_train=X,
            Z_train=Z,
            y_train=Y_rev,
            pi_train=pi,
            num_trees_mu=num_trees_mu,
            num_trees_tau=num_trees_tau,
            alpha_mu=0.95,
            beta_mu=2.0,
            alpha_tau=0.75,
            beta_tau=3.0,
            num_gfr=num_gfr,
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            random_seed=seed,
            on_progress=_joint_progress,
            progress_every=50,
        )
        fit_time = time.perf_counter() - t_fit
        console.print(f"  Fit complete in {fit_time:.1f}s")

        diag = extract_diagnostics_joint(
            model, Z, Y_rev,
            num_gfr=num_gfr,
            num_burnin=0,  # burnin already discarded by model
            true_rpv_cate=true_tau,
            true_p0=truth.p0_values,
            true_p1=truth.p1_values,
            true_m0=truth.m0_values,
            true_m1=truth.m1_values,
            cluster_id=cluster_id,
        )

    elif estimator == "proto":
        from pytyche.research.hurdle_proto import HurdleProtoConfig, fit_hurdle_bcf_proto

        Y_conv = (Y_rev > 0).astype(float)
        proto_config = HurdleProtoConfig(
            num_trees_mu=min(num_trees_mu, 50),
            num_trees_tau=min(num_trees_tau, 25),
            num_gfr=min(num_gfr, 5),
            num_mcmc=min(num_burnin + num_mcmc, 50),
            random_seed=seed,
        )
        proto_result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, proto_config)
        fit_time = time.perf_counter() - t_fit
        console.print(f"  Fit complete in {fit_time:.1f}s")

        diag = extract_diagnostics_proto(
            proto_result, X, Z, Y_rev, proto_config,
            true_rpv_cate=true_tau,
            true_p0=truth.p0_values,
            true_p1=truth.p1_values,
            true_m0=truth.m0_values,
            true_m1=truth.m1_values,
            cluster_id=cluster_id,
        )

    elif estimator == "gpu":
        from pytyche.bcf.config import GPUBCFConfig
        from pytyche.bcf.hurdle.model import _fit_joint_hurdle_bcf

        gpu_config = GPUBCFConfig(
            num_burnin=num_burnin,
            num_mcmc=num_mcmc,
            num_trees_mu=num_trees_mu,
            num_trees_tau=num_trees_tau,
            random_seed=seed,
            num_chains=num_chains,
            num_gfr_sweeps=num_gfr,
            gfr_backend=gfr_backend,
        )
        gpu_result = _fit_joint_hurdle_bcf(X, Z, Y_rev, pi, gpu_config)
        fit_time = time.perf_counter() - t_fit
        console.print(f"  Fit complete in {fit_time:.1f}s")

        diag = extract_diagnostics_gpu(
            gpu_result, Z, Y_rev,
            true_rpv_cate=true_tau,
            true_p0=truth.p0_values,
            true_p1=truth.p1_values,
            true_m0=truth.m0_values,
            true_m1=truth.m1_values,
            cluster_id=cluster_id,
        )
        # gpu_diagnostics is now a proper field, populated by extract_diagnostics_gpu

    else:
        raise ValueError(f"Unknown estimator: {estimator!r}")

    total = time.perf_counter() - t0
    console.print(f"  Total: {total:.1f}s (data gen: {data_gen_seconds:.1f}s, fit: {fit_time:.1f}s)")
    timing: dict = {
        "fit_seconds": round(fit_time, 2),
        "total_seconds": round(total, 2),
        "data_gen_seconds": round(data_gen_seconds, 2),
    }
    # Propagate phase timing from GPU result
    if estimator == "gpu" and hasattr(gpu_result, "phase_timing") and gpu_result.phase_timing:
        timing["phases"] = gpu_result.phase_timing
    diag._timing = timing
    diag._config = {
        "estimator": estimator, "n_visitors": n_visitors,
        "template": template_name, "num_trees_mu": num_trees_mu,
        "num_trees_tau": num_trees_tau, "num_gfr": num_gfr,
        "num_burnin": num_burnin, "num_mcmc": num_mcmc,
        "num_chains": num_chains, "seed": seed,
        "effect_scale": effect_scale, "baseline_rate": baseline_rate,
        "hte_scale": hte_scale,
    }
    return diag


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def render_report(
    diag: BCFDiagnosticData,
    run_dir: Path,
    console: Console,
    label: str = "",
) -> None:
    """Render all diagnostic charts and save to run_dir.

    Computes all expensive results ONCE upfront, then threads them through
    chart functions and JSON emission. This eliminates the redundant
    np.quantile calls that previously dominated diagnostic time.
    """
    prefix = f"{label}_" if label else ""
    chart_num = 0
    index_lines: list[str] = []

    # --- Pre-compute all expensive results ONCE ---
    has_truth = diag.true_rpv_cate is not None
    sorted_rpv = presort_samples(diag.rpv_cate_samples) if has_truth else None
    est_mean = diag.rpv_cate_samples.mean(axis=1) if has_truth else None
    cov = (
        compute_coverage(diag.rpv_cate_samples, diag.true_rpv_cate, sorted_samples=sorted_rpv)
        if has_truth else None
    )
    miscal = (
        compute_miscalibration_area(diag.rpv_cate_samples, diag.true_rpv_cate, sorted_samples=sorted_rpv)
        if has_truth else None
    )
    chain_diag = compute_chain_diagnostics(diag)
    attrib = compute_channel_attribution(diag)
    quintiles = compute_quintile_calibration(
        diag, sorted_samples=sorted_rpv, est_mean=est_mean,
    )
    deciles = compute_quintile_calibration(
        diag, n_quantiles=10, sorted_samples=sorted_rpv, est_mean=est_mean,
    )
    scorecard = compute_scorecard(
        diag, coverage=cov, miscalibration_area=miscal,
        chain_diagnostics=chain_diag, est_mean=est_mean,
        sorted_rpv=sorted_rpv,
    )

    # --- Generate charts using pre-computed data ---
    charts: list[tuple[str, str | None]] = [
        ("sigma2_trace", chart_sigma2_trace(diag)),
        ("coverage", chart_coverage(diag, coverage=cov)),
        ("calibration_curve", chart_calibration_curve(diag)),
        ("channel_binary", chart_channel_scatter_binary(diag)),
        ("channel_continuous", chart_channel_scatter_continuous(diag)),
        ("rpv_scatter", chart_rpv_scatter(diag)),
        ("ppc_conversion", chart_ppc_conversion(diag)),
        ("ppc_log_revenue", chart_ppc_log_revenue(diag)),
        ("quintile_table", chart_quintile_table(diag, quintiles=quintiles)),
        ("decile_table", chart_decile_table(diag, deciles=deciles)),
        ("scorecard", chart_scorecard(diag, scorecard=scorecard)),
    ]

    for name, content in charts:
        if content is None:
            continue
        chart_num += 1
        path = write_chart(run_dir, chart_num, f"{prefix}{name}", content)
        index_lines.append(f"{path.name:50s} {name}")
        console.print(content)

    # Channel attribution summary (text) — already computed above
    if attrib is not None:
        chart_num += 1
        lines = [
            "Channel Attribution Summary",
            "=" * 40,
            f"Conversion channel RMSE: {attrib['conv_channel_rmse']:.4f}  (bias: {attrib['conv_channel_bias']:+.4f})",
            f"AOV channel RMSE:        {attrib['aov_channel_rmse']:.4f}  (bias: {attrib['aov_channel_bias']:+.4f})",
            f"Total RPV CATE RMSE:     {attrib['total_rmse']:.4f}  (bias: {attrib['total_bias']:+.4f})",
            f"Conv channel fraction:   {attrib['conv_channel_frac']:.1%}",
        ]
        content = "\n".join(lines) + "\n"
        path = write_chart(run_dir, chart_num, f"{prefix}channel_attribution", content)
        index_lines.append(f"{path.name:50s} channel_attribution")
        console.print(content)

    # Selection bias
    sel = compute_selection_bias(diag)
    if sel is not None:
        chart_num += 1
        lines = [
            "Selection Bias Check",
            "=" * 40,
            f"Mean log(Y) | convert, Z=1: {sel['mean_log_y_treated']:.4f}  (n={sel['n_treated_conv']:,d})",
            f"Mean log(Y) | convert, Z=0: {sel['mean_log_y_control']:.4f}  (n={sel['n_control_conv']:,d})",
            f"Difference:                 {sel['diff']:+.4f}",
        ]
        content = "\n".join(lines) + "\n"
        path = write_chart(run_dir, chart_num, f"{prefix}selection_bias", content)
        index_lines.append(f"{path.name:50s} selection_bias")
        console.print(content)

    # Write index
    index_path = run_dir / f"{prefix}_index.txt" if prefix else run_dir / "_index.txt"
    index_path.write_text("\n".join(index_lines) + "\n")

    # --- Write machine-readable summary JSON (all pre-computed) ---
    summary: dict = {
        "config": getattr(diag, "_config", {}),
        "timing": getattr(diag, "_timing", {}),
        "scorecard": {
            k: {"value": v["value"], "grade": v["grade"]}
            for k, v in scorecard.items()
        },
        "chain_diagnostics": {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in chain_diag.items()
        },
    }
    if cov is not None:
        summary["coverage"] = {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in cov.items()
        }
    if attrib is not None:
        summary["channel_attribution"] = {
            k: round(v, 6) if isinstance(v, float) else v
            for k, v in attrib.items()
        }
    if quintiles is not None:
        summary["quintiles"] = quintiles

    # GPU diagnostics (trajectory, PPC)
    gpu_diag = diag.gpu_diagnostics
    if gpu_diag and "trajectory" in gpu_diag:
        summary["trajectory"] = gpu_diag["trajectory"]
    if gpu_diag and "ppc" in gpu_diag:
        summary["ppc"] = gpu_diag["ppc"]

    json_path = run_dir / f"{prefix}summary.json" if prefix else run_dir / "summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BCF posterior calibration diagnostics",
    )
    parser.add_argument(
        "--estimator", type=str, default="joint",
        choices=["joint", "proto", "gpu"],
        help="BCF estimator (default: joint)",
    )
    parser.add_argument(
        "--n", type=int, default=20_000,
        help="Number of visitors (default: 20000)",
    )
    parser.add_argument(
        "--template", type=str, default="clustered_realistic",
        help="Scenario template (default: clustered_realistic)",
    )
    parser.add_argument(
        "--effect-scale", type=float, default=0.20,
        help="Effect magnitude multiplier (default: 0.20)",
    )
    parser.add_argument(
        "--baseline-rate", type=float, default=0.05,
        help="Baseline conversion rate (default: 0.05)",
    )
    parser.add_argument(
        "--hte-scale", type=float, default=1.0,
        help="Within-cluster HTE amplitude (default: 1.0)",
    )
    parser.add_argument(
        "--n-nuisance", type=int, default=5,
        help="Independent nuisance features (default: 5)",
    )
    parser.add_argument(
        "--n-correlated", type=int, default=0,
        help="Cluster-correlated nuisance features (default: 0)",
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
    parser.add_argument(
        "--num-chains", type=int, default=1,
        help="Number of parallel MCMC chains for GPU estimator (default: 1)",
    )
    parser.add_argument(
        "--gfr-backend", type=str, default="gpu",
        choices=["gpu", "cpu"],
        help="GFR backend for gpu estimator: gpu (JAX) or cpu (StochTree) (default: gpu)",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Run estimators side-by-side (default: joint,gpu,proto)",
    )
    parser.add_argument(
        "--estimators", type=str, default="joint,gpu,proto",
        help="Comma-separated estimators for --compare (default: joint,gpu,proto)",
    )
    args = parser.parse_args()

    console = Console(stderr=True)

    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / f"{timestamp}_bcf_diag"
    run_dir.mkdir(parents=True, exist_ok=True)

    common_kwargs = dict(
        n_visitors=args.n,
        template_name=args.template,
        effect_scale=args.effect_scale,
        baseline_rate=args.baseline_rate,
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
        num_chains=args.num_chains,
        gfr_backend=args.gfr_backend,
    )

    if args.compare:
        estimators = [e.strip() for e in args.estimators.split(",")]
        console.print("[bold]BCF Diagnostic: Comparison Mode[/]")
        console.print(f"  Estimators: {', '.join(estimators)}")
        console.print(f"  Output: {run_dir}/\n")

        for est in estimators:
            console.print(f"[bold]── {est.upper()} ──[/]")
            diag = generate_and_fit(estimator=est, **common_kwargs)
            render_report(diag, run_dir, console, label=est)

    else:
        est = args.estimator
        console.print(f"[bold]BCF Diagnostic: {est}[/]")
        console.print(f"  Template: {args.template}")
        console.print(f"  Visitors: {args.n:,d}")
        console.print(f"  Output: {run_dir}/\n")

        diag = generate_and_fit(estimator=est, **common_kwargs)
        render_report(diag, run_dir, console)

    console.print(f"\n[bold green]Results:[/] {run_dir}/")


if __name__ == "__main__":
    main()
