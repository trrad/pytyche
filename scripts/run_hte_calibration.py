"""HTE calibration runner — wire scenarios → data gen → hurdle BCF → metrics.

Runs hurdle_proto AND StochTree independent decomposition against the scenario
catalog and measures CATE recovery across three revenue-scale channels
(RPV, conversion, AOV).

Usage:
  podman compose exec pytyche python scripts/run_hte_calibration.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import plotext as plt
import uniplot
from rich.console import Console
from scipy.stats import norm as sp_norm
from scipy.stats import spearmanr

from pytyche.contracts import VISITOR_SCHEMA
from pytyche.generators.core import generate_v2_core
from pytyche.generators.scenarios import PROFILES, TEMPLATES, build_catalog
from pytyche.research.hurdle_proto import HurdleProtoConfig, fit_hurdle_bcf_proto
from pytyche.research.stochtree_bcf import (
    StochTreeBCFConfig,
    fit_binary_bcf_st,
    fit_continuous_bcf_st,
)

try:
    from stochtree.hurdle_bcf import HurdleBCFModel
    HAS_JOINT = True
except ImportError:
    HAS_JOINT = False

# --- Chart dimensions ---
W = 56
H = 14
CONSOLE_W = 80

# Realistic sample size for CATE recovery — matches validate_hurdle_proto.py.
# The validate profile's default_n_visitors=200 is a unit-test smoke size;
# BART needs ~10k+ visitors to learn covariate-treatment interactions.
N_VISITORS = 10_000

# --- Hurdle BCF config (matches StochTree BCF norms: num_gfr=10, num_mcmc=200) ---
BCF_CONFIG = HurdleProtoConfig(
    num_trees_mu=50,
    num_trees_tau=25,
    num_gfr=10,
    num_mcmc=200,
    max_depth=4,
    min_samples_leaf=10,
    random_seed=42,
)

ST_CONFIG = StochTreeBCFConfig(
    num_gfr=10,
    num_burnin=100,
    num_mcmc=200,
    num_trees_mu=200,
    num_trees_tau=50,
    random_seed=42,
)


# --- StochTree hurdle estimator ---


def fit_stochtree_hurdle(X, Z, Y_conv, Y_rev, config):
    """Fit independent probit + Gaussian BCFs via StochTree, return RPV CATEs."""
    n = len(X)
    propensity = np.full(n, 0.5)
    converter_mask = Y_conv.astype(bool)

    # Step 1: Conversion BCF (probit) on all visitors
    bin_result = fit_binary_bcf_st(X, Z, Y_conv, propensity, config)

    # Step 2: Severity BCF (Gaussian) on converters only
    X_conv = X[converter_mask]
    Z_conv = Z[converter_mask]
    prop_conv = propensity[converter_mask]
    Y_log = np.log(np.clip(Y_rev[converter_mask], 1e-10, None))
    cont_result = fit_continuous_bcf_st(Y_log, X_conv, Z_conv, prop_conv, config)

    # Step 3: Compose RPV CATEs from posterior samples
    # CRITICAL: Undo probit standardization before computing Phi()
    # StochTree centers the probit latent at y_bar = Phi^-1(base_rate)
    mu_conv = bin_result.mu_hat
    tau_conv = bin_result.tau_hat
    y_bar = bin_result.model.y_bar
    y_std = bin_result.model.y_std
    mu_probit = (mu_conv - y_bar) / y_std
    tau_probit = tau_conv / y_std
    p0_all = sp_norm.cdf(mu_probit)
    p1_all = sp_norm.cdf(mu_probit + tau_probit)

    # Severity: de-standardize sigma2, compute lognormal means
    mu_sev = cont_result.mu_hat
    tau_sev = cont_result.tau_hat
    y_std_sev = cont_result.y_std
    sigma2_orig = cont_result.sigma2_samples * y_std_sev * y_std_sev
    sev0_conv = np.exp(mu_sev + 0.5 * sigma2_orig[np.newaxis, :])
    sev1_conv = np.exp(mu_sev + tau_sev + 0.5 * sigma2_orig[np.newaxis, :])

    # Align sample counts
    n_samples = min(p0_all.shape[1], sev0_conv.shape[1])

    # Compose for converters
    p0_c = p0_all[converter_mask, :n_samples]
    p1_c = p1_all[converter_mask, :n_samples]
    sev0_s = sev0_conv[:, :n_samples]
    sev1_s = sev1_conv[:, :n_samples]
    rpv_conv = p1_c * sev1_s - p0_c * sev0_s
    conv_rev_conv = (p1_c - p0_c) * sev0_s
    aov_rev_conv = p1_c * (sev1_s - sev0_s)

    # For non-converters: population mean severity
    mean_sev0 = float(sev0_s.mean())
    mean_sev1 = float(sev1_s.mean())
    p0_nc = p0_all[~converter_mask, :n_samples]
    p1_nc = p1_all[~converter_mask, :n_samples]
    rpv_non = p1_nc * mean_sev1 - p0_nc * mean_sev0
    conv_rev_non = (p1_nc - p0_nc) * mean_sev0
    aov_rev_non = p1_nc * (mean_sev1 - mean_sev0)

    rpv_cates = np.zeros(n)
    rpv_cates[converter_mask] = rpv_conv.mean(axis=1)
    rpv_cates[~converter_mask] = rpv_non.mean(axis=1)

    conv_revenue_cates = np.zeros(n)
    conv_revenue_cates[converter_mask] = conv_rev_conv.mean(axis=1)
    conv_revenue_cates[~converter_mask] = conv_rev_non.mean(axis=1)

    aov_revenue_cates = np.zeros(n)
    aov_revenue_cates[converter_mask] = aov_rev_conv.mean(axis=1)
    aov_revenue_cates[~converter_mask] = aov_rev_non.mean(axis=1)

    return {
        "rpv_cates": rpv_cates,
        "conv_revenue_cates": conv_revenue_cates,
        "aov_revenue_cates": aov_revenue_cates,
    }


# --- Joint hurdle estimator (C++ shared-tree model) ---


def fit_joint_hurdle(X, Z, Y_rev, config):
    """Fit joint hurdle BCF via HurdleBCFModel, return RPV CATEs.

    Unlike the independent decomposition, the joint model sees ALL visitors
    for both channels.  No standardization to undo — raw probit and
    log-revenue scales.

    The joint model has no separate burn-in phase, so we over-request MCMC
    iterations and discard the first ``config.num_burnin`` as burn-in
    (matching the independent BCF's warm-up budget).
    """
    n = len(X)
    propensity = np.full(n, 0.5)

    # Over-request MCMC to allow burn-in discard (joint model stores all samples)
    total_mcmc = config.num_burnin + config.num_mcmc

    model = HurdleBCFModel()
    model.sample(
        X_train=X,
        Z_train=Z,
        y_train=Y_rev,
        pi_train=propensity,
        num_trees_mu=config.num_trees_mu,
        num_trees_tau=config.num_trees_tau,
        alpha_mu=0.95,
        beta_mu=2.0,
        alpha_tau=0.25,
        beta_tau=3.0,
        num_gfr=config.num_gfr,
        num_mcmc=total_mcmc,
        random_seed=config.random_seed,
    )

    # Discard GFR + burn-in, retain only post-warmup MCMC samples
    burn_in = model.num_gfr + config.num_burnin
    mu_b = model.mu_binary_samples[:, burn_in:]   # (n, S)
    mu_c = model.mu_cont_samples[:, burn_in:]     # (n, S)
    tau_b = model.tau_binary_samples[:, burn_in:]  # (n, S)
    tau_c = model.tau_cont_samples[:, burn_in:]    # (n, S)
    s2 = model.sigma2_samples[burn_in:]            # (S,)

    # Conversion probabilities — raw probit scale, no de-standardization
    p0 = sp_norm.cdf(mu_b)
    p1 = sp_norm.cdf(mu_b + tau_b)

    # Expected severity — lognormal E[Y] = exp(mu + sigma^2/2)
    sev0 = np.exp(mu_c + s2[np.newaxis, :] / 2.0)
    sev1 = np.exp(mu_c + tau_c + s2[np.newaxis, :] / 2.0)

    # Posterior mean CATEs
    rpv_cates = (p1 * sev1 - p0 * sev0).mean(axis=1)
    conv_revenue_cates = ((p1 - p0) * sev0).mean(axis=1)
    aov_revenue_cates = (p1 * (sev1 - sev0)).mean(axis=1)

    return {
        "rpv_cates": rpv_cates,
        "conv_revenue_cates": conv_revenue_cates,
        "aov_revenue_cates": aov_revenue_cates,
    }


# --- Output capture helpers (from viz_run.py pattern) ---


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


# --- Metrics ---


def compute_metrics(
    est: np.ndarray, true: np.ndarray
) -> dict[str, float]:
    """Compute CATE recovery metrics. NaN-safe for degenerate scenarios."""
    rmse = float(np.sqrt(np.mean((est - true) ** 2)))

    # Degenerate check: constant true CATEs
    if np.std(true) < 1e-12:
        return {"rmse": rmse, "sign_acc": np.nan, "rank_corr": np.nan}

    # Sign accuracy — exclude near-zero true CATEs
    nonzero = np.abs(true) > 1e-12
    if nonzero.sum() > 0:
        sign_acc = float(np.mean(np.sign(est[nonzero]) == np.sign(true[nonzero])))
    else:
        sign_acc = np.nan

    # Spearman rank correlation
    corr, _ = spearmanr(est, true)
    rank_corr = float(corr) if np.isfinite(corr) else np.nan

    return {"rmse": rmse, "sign_acc": sign_acc, "rank_corr": rank_corr}


def fmt_metric(val: float) -> str:
    """Format a metric value, showing N/A for NaN."""
    if np.isnan(val):
        return "N/A"
    return f"{val:.3f}"


# --- Group-level (GATE) metrics via quantile buckets ---

N_QUANTILES = 4  # quartiles


def compute_gate_metrics(
    est_rpv: np.ndarray,
    true_rpv: np.ndarray,
    est_conv: np.ndarray,
    true_conv: np.ndarray,
    est_aov: np.ndarray,
    true_aov: np.ndarray,
    n_quantiles: int = N_QUANTILES,
) -> dict:
    """Bucket visitors by estimated RPV CATE quantiles, compute per-bucket GATEs.

    Returns dict with:
      - buckets: list of per-bucket dicts (label, size, true/est GATE for each channel)
      - gate_rmse: size-weighted RMSE of RPV GATE errors across buckets
      - gate_rank_corr: Spearman rho between est and true RPV GATEs
      - gate_sign_acc: fraction of buckets with matching GATE sign
    """
    n = len(est_rpv)
    # Assign buckets by estimated RPV CATE rank (handles ties via 'first')
    ranks = np.argsort(np.argsort(est_rpv))
    bucket_ids = np.minimum(ranks * n_quantiles // n, n_quantiles - 1)

    buckets = []
    est_gates = []
    true_gates = []

    for q in range(n_quantiles):
        mask = bucket_ids == q
        size = int(mask.sum())
        if size == 0:
            continue
        est_gate = float(est_rpv[mask].mean())
        true_gate = float(true_rpv[mask].mean())
        est_gates.append(est_gate)
        true_gates.append(true_gate)
        buckets.append({
            "label": f"Q{q + 1}",
            "size": size,
            "pct": float(size / n),
            "est_rpv_gate": est_gate,
            "true_rpv_gate": true_gate,
            "gate_error": est_gate - true_gate,
            "est_conv_gate": float(est_conv[mask].mean()),
            "true_conv_gate": float(true_conv[mask].mean()),
            "est_aov_gate": float(est_aov[mask].mean()),
            "true_aov_gate": float(true_aov[mask].mean()),
        })

    est_arr = np.array(est_gates)
    true_arr = np.array(true_gates)

    # GATE RMSE (size-weighted)
    sizes = np.array([b["size"] for b in buckets])
    errors = est_arr - true_arr
    gate_rmse = float(np.sqrt(np.average(errors**2, weights=sizes)))

    # Rank correlation across buckets
    if len(est_arr) > 2 and np.std(true_arr) > 1e-12:
        corr, _ = spearmanr(est_arr, true_arr)
        gate_rank_corr = float(corr) if np.isfinite(corr) else np.nan
    else:
        gate_rank_corr = np.nan

    # Sign accuracy
    nonzero = np.abs(true_arr) > 1e-12
    if nonzero.sum() > 0:
        gate_sign_acc = float(np.mean(
            np.sign(est_arr[nonzero]) == np.sign(true_arr[nonzero])
        ))
    else:
        gate_sign_acc = np.nan

    return {
        "buckets": buckets,
        "gate_rmse": gate_rmse,
        "gate_rank_corr": gate_rank_corr,
        "gate_sign_acc": gate_sign_acc,
    }


# --- Data extraction ---


def _truth_reorder(config) -> np.ndarray:
    """Build index that maps truth (generation order) to concat(control, treatment) order.

    Replays the RNG through sample_features to reach the same state as
    assign_and_observe, then reproduces the treatment_mask to get the
    control/treatment index split.
    """
    from pytyche.generators.core import sample_features

    rng = np.random.default_rng(config.seed)
    sample_features(config.feature_sampler, rng, config.n_visitors)
    treatment_mask = rng.random(config.n_visitors) < config.assignment.treatment_allocation
    return np.concatenate([np.where(~treatment_mask)[0], np.where(treatment_mask)[0]])


def extract_hurdle_inputs(bundle):
    """Extract X, Z, Y_conv, Y_rev from a CalibrationBundle."""
    import pandas as pd

    all_visitors = pd.concat(
        [v.visitors for v in bundle.observed.variants], ignore_index=True
    )
    feature_cols = [c for c in all_visitors.columns if c not in VISITOR_SCHEMA]
    X_raw = all_visitors[feature_cols]
    X_encoded = pd.get_dummies(X_raw, drop_first=True)
    X_encoded = X_encoded.reindex(sorted(X_encoded.columns), axis=1)
    X = X_encoded.values.astype(float)

    # Z from variant names — fail-closed on unexpected arm structure
    variants = bundle.observed.variants
    assert len(variants) == 2, f"Expected exactly 2 arms, got {len(variants)}"
    variant_names = {v.name for v in variants}
    assert variant_names == {"control", "treatment"}, (
        f"Unexpected variant names: {variant_names}"
    )
    Z = all_visitors["variant"].map({"control": 0, "treatment": 1}).values.astype(float)
    assert not np.isnan(Z).any(), "Unmapped variant values in Z"

    Y_conv = all_visitors["converted"].values.astype(float)
    Y_rev = all_visitors["revenue"].values.astype(float)

    return X, Z, Y_conv, Y_rev


# --- Chart generators ---


def make_scatter(est: np.ndarray, true: np.ndarray, title: str) -> str:
    """Braille scatter of estimated vs true CATEs with identity line."""
    lo = min(true.min(), est.min())
    hi = max(true.max(), est.max())
    margin = (hi - lo) * 0.05 or 0.01
    id_x = np.array([lo - margin, hi + margin])
    return capture_uniplot(
        ys=[est, id_x],
        xs=[true, id_x],
        title=title,
        legend_labels=["estimates", "y = x"],
        lines=[False, True],
        character_set="braille",
        width=W,
        height=H,
    )


def make_error_hist(est: np.ndarray, true: np.ndarray, title: str) -> str:
    """Histogram of CATE estimation errors."""
    errors = (est - true).tolist()
    plt.clf()
    plt.theme("pro")
    plt.hist(errors, bins=25, label="errors", color="blue+")
    plt.vline(0, color="red")
    plt.title(title)
    plt.xlabel("Error (est - true)")
    plt.ylabel("Count")
    plt.plotsize(W, H)
    return capture_plotext()


def make_metrics_table(
    template: str,
    metrics_by_channel: dict[str, dict[str, float]],
    wall_time: float,
    n_visitors: int,
) -> str:
    """Rich table with per-channel metrics for one scenario."""
    from rich.table import Table

    def render(c: Console) -> None:
        t = Table(
            title=f"Metrics: {template} (n={n_visitors}, {wall_time:.1f}s)",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Channel", style="bold")
        t.add_column("RMSE", justify="right")
        t.add_column("Sign Acc", justify="right")
        t.add_column("Rank Corr", justify="right")

        for channel, m in metrics_by_channel.items():
            t.add_row(
                channel,
                fmt_metric(m["rmse"]),
                fmt_metric(m["sign_acc"]),
                fmt_metric(m["rank_corr"]),
            )
        c.print(t)

    return capture_rich(render)


def make_gate_table(
    template: str,
    estimator: str,
    gate_result: dict,
) -> str:
    """Rich table with per-quartile GATE estimates vs truth."""
    from rich.table import Table

    def render(c: Console) -> None:
        t = Table(
            title=f"GATE by Quartile: {template} ({estimator})",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Bucket", style="bold")
        t.add_column("Size", justify="right")
        t.add_column("True RPV", justify="right")
        t.add_column("Est RPV", justify="right")
        t.add_column("Error", justify="right")
        t.add_column("True Conv", justify="right")
        t.add_column("True AOV", justify="right")

        for b in gate_result["buckets"]:
            err = b["gate_error"]
            err_str = f"{err:+.3f}"
            t.add_row(
                b["label"],
                f"{b['size']:,d}",
                f"${b['true_rpv_gate']:.3f}",
                f"${b['est_rpv_gate']:.3f}",
                err_str,
                f"${b['true_conv_gate']:.3f}",
                f"${b['true_aov_gate']:.3f}",
            )

        # Summary row
        t.add_section()
        t.add_row(
            "Summary",
            "",
            "",
            "",
            f"RMSE={gate_result['gate_rmse']:.3f}",
            f"Rank={fmt_metric(gate_result['gate_rank_corr'])}",
            f"Sign={fmt_metric(gate_result['gate_sign_acc'])}",
        )
        c.print(t)

    return capture_rich(render)


def make_summary_table(results: list[dict]) -> str:
    """Cross-scenario summary table."""
    from rich.table import Table

    def render(c: Console) -> None:
        t = Table(
            title="HTE Calibration Summary",
            show_header=True,
            header_style="bold",
            border_style="dim",
        )
        t.add_column("Template", style="bold")
        t.add_column("Estimator", style="bold")
        t.add_column("n", justify="right")
        t.add_column("Time", justify="right")
        t.add_column("RPV RMSE", justify="right")
        t.add_column("RPV Rank", justify="right")
        t.add_column("GATE RMSE", justify="right")
        t.add_column("GATE Rank", justify="right")
        t.add_column("Conv RMSE", justify="right")
        t.add_column("AOV RMSE", justify="right")

        for r in results:
            rpv = r["metrics"]["RPV"]
            conv = r["metrics"]["Conv"]
            aov = r["metrics"]["AOV"]
            gate = r.get("gate", {})
            t.add_row(
                r["template"],
                r.get("estimator", ""),
                str(r["n_visitors"]),
                f"{r['wall_time']:.1f}s",
                fmt_metric(rpv["rmse"]),
                fmt_metric(rpv["rank_corr"]),
                fmt_metric(gate.get("gate_rmse", np.nan)),
                fmt_metric(gate.get("gate_rank_corr", np.nan)),
                fmt_metric(conv["rmse"]),
                fmt_metric(aov["rmse"]),
            )
        c.print(t)

    return capture_rich(render)


# --- Main ---


def main() -> None:
    parser = argparse.ArgumentParser(description="HTE calibration runner")
    parser.add_argument("--template", type=str, default=None,
                        help="Run only this template (e.g., 'clustered')")
    parser.add_argument("--n-visitors", type=int, default=None,
                        help="Override N_VISITORS (default: 10000)")
    parser.add_argument("--include-st", action="store_true",
                        help="Include ST-independent estimator (off by default)")
    args = parser.parse_args()

    if args.n_visitors:
        n_visitors_override = args.n_visitors
    else:
        n_visitors_override = N_VISITORS

    console = Console(stderr=True)
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / f"{timestamp}_hte_cal"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Build hurdle-only scenarios from validate profile, overriding n_visitors
    # to a realistic size for CATE recovery.
    profile = {**PROFILES["validate"], "default_n_visitors": n_visitors_override}
    catalog = build_catalog(**profile)
    hurdle_specs = [
        (fn, kwargs)
        for fn, kwargs in catalog
        if kwargs.get("metric_id") == "revenue_per_visitor"
    ]

    if args.template:
        filtered = []
        for fn, kwargs in hurdle_specs:
            config, meta = fn(seed=42, **kwargs)
            if meta.get("scenario_class") == args.template:
                filtered.append((fn, kwargs))
        hurdle_specs = filtered
        if not hurdle_specs:
            console.print(f"[red]No scenarios matching template '{args.template}'[/]")
            return

    console.print(f"[bold]HTE Calibration Runner[/]")
    console.print(f"  Scenarios: {len(hurdle_specs)} hurdle configs from 'validate' profile")
    parts = ["Proto"]
    if args.include_st:
        parts.append("StochTree")
    if HAS_JOINT:
        parts.append("Joint")
    console.print(f"  Estimators: {' + '.join(parts)}")
    console.print(f"  Output: {run_dir}/")
    console.print()

    chart_num = 0
    index_lines: list[str] = []
    all_results: list[dict] = []

    for i, (scenario_fn, kwargs) in enumerate(hurdle_specs):
        # Generate data — meta contains scenario_class
        config, meta = scenario_fn(seed=42, **kwargs)
        template = meta.get("scenario_class", "unknown")
        console.print(
            f"  [{i + 1:2d}/{len(hurdle_specs)}] {template}",
            style="bold",
        )
        bundle = generate_v2_core(config)
        X, Z, Y_conv, Y_rev = extract_hurdle_inputs(bundle)
        n_visitors = len(Z)

        # Extract truth — reorder from generation order to concat(ctrl, treat) order
        reorder = _truth_reorder(config)
        true_rpv = bundle.truth.cate_per_visitor.values[reorder]
        true_conv = bundle.truth.conv_cate_per_visitor.values[reorder]
        true_aov = bundle.truth.aov_cate_per_visitor.values[reorder]

        # --- Proto estimator ---
        console.print(f"    Proto...", style="dim", end="")
        t0 = time.perf_counter()
        proto_result = fit_hurdle_bcf_proto(X, Z, Y_conv, Y_rev, BCF_CONFIG)
        proto_time = time.perf_counter() - t0

        proto_metrics = {
            "RPV": compute_metrics(proto_result.rpv_cates, true_rpv),
            "Conv": compute_metrics(proto_result.conv_revenue_cates, true_conv),
            "AOV": compute_metrics(proto_result.aov_revenue_cates, true_aov),
        }
        console.print(
            f" RMSE={proto_metrics['RPV']['rmse']:.3f} "
            f"rank={fmt_metric(proto_metrics['RPV']['rank_corr'])} "
            f"({proto_time:.1f}s) ",
            style="dim",
            end="",
        )

        # Charts for Proto
        slug_proto = f"{template}-rpv_proto"

        chart_num += 1
        content = make_scatter(
            proto_result.rpv_cates, true_rpv,
            f"CATE Recovery: {template} (RPV, proto)",
        )
        path = write_chart(run_dir, chart_num, f"{slug_proto}_scatter", content)
        index_lines.append(f"{path.name:45s} Est vs true CATE ({template}, rpv, proto)")

        chart_num += 1
        content = make_error_hist(
            proto_result.rpv_cates, true_rpv,
            f"RPV Error: {template} (proto)",
        )
        path = write_chart(run_dir, chart_num, f"{slug_proto}_error_hist", content)
        index_lines.append(f"{path.name:45s} Error distribution ({template}, rpv, proto)")

        chart_num += 1
        content = make_metrics_table(
            f"{template} (proto)", proto_metrics, proto_time, n_visitors,
        )
        path = write_chart(run_dir, chart_num, f"{slug_proto}_metrics", content)
        index_lines.append(f"{path.name:45s} Metrics table ({template}, rpv, proto)")

        # GATE by quartile
        proto_gate = compute_gate_metrics(
            proto_result.rpv_cates, true_rpv,
            proto_result.conv_revenue_cates, true_conv,
            proto_result.aov_revenue_cates, true_aov,
        )
        console.print(
            f"GATE_RMSE={proto_gate['gate_rmse']:.3f} "
            f"GATE_rank={fmt_metric(proto_gate['gate_rank_corr'])}",
            style="dim",
        )
        chart_num += 1
        content = make_gate_table(template, "proto", proto_gate)
        path = write_chart(run_dir, chart_num, f"{slug_proto}_gate", content)
        index_lines.append(f"{path.name:45s} GATE by quartile ({template}, proto)")

        all_results.append({
            "template": template,
            "estimator": "Proto",
            "n_visitors": n_visitors,
            "wall_time": proto_time,
            "metrics": proto_metrics,
            "gate": proto_gate,
        })

        # --- StochTree estimator (off by default, --include-st to enable) ---
        if args.include_st:
            console.print(f"    ST...", style="dim", end="")
            t0 = time.perf_counter()
            try:
                st_raw = fit_stochtree_hurdle(X, Z, Y_conv, Y_rev, ST_CONFIG)
                st_time = time.perf_counter() - t0

                st_metrics = {
                    "RPV": compute_metrics(st_raw["rpv_cates"], true_rpv),
                    "Conv": compute_metrics(st_raw["conv_revenue_cates"], true_conv),
                    "AOV": compute_metrics(st_raw["aov_revenue_cates"], true_aov),
                }
                console.print(
                    f" RMSE={st_metrics['RPV']['rmse']:.3f} "
                    f"rank={fmt_metric(st_metrics['RPV']['rank_corr'])} "
                    f"({st_time:.1f}s) ",
                    style="dim",
                    end="",
                )

                # Charts for StochTree
                slug_st = f"{template}-rpv_st"

                chart_num += 1
                content = make_scatter(
                    st_raw["rpv_cates"], true_rpv,
                    f"CATE Recovery: {template} (RPV, stochtree)",
                )
                path = write_chart(run_dir, chart_num, f"{slug_st}_scatter", content)
                index_lines.append(
                    f"{path.name:45s} Est vs true CATE ({template}, rpv, stochtree)"
                )

                chart_num += 1
                content = make_error_hist(
                    st_raw["rpv_cates"], true_rpv,
                    f"RPV Error: {template} (stochtree)",
                )
                path = write_chart(run_dir, chart_num, f"{slug_st}_error_hist", content)
                index_lines.append(
                    f"{path.name:45s} Error distribution ({template}, rpv, stochtree)"
                )

                chart_num += 1
                content = make_metrics_table(
                    f"{template} (stochtree)", st_metrics, st_time, n_visitors,
                )
                path = write_chart(run_dir, chart_num, f"{slug_st}_metrics", content)
                index_lines.append(
                    f"{path.name:45s} Metrics table ({template}, rpv, stochtree)"
                )

                # GATE by quartile
                st_gate = compute_gate_metrics(
                    st_raw["rpv_cates"], true_rpv,
                    st_raw["conv_revenue_cates"], true_conv,
                    st_raw["aov_revenue_cates"], true_aov,
                )
                console.print(
                    f"GATE_RMSE={st_gate['gate_rmse']:.3f} "
                    f"GATE_rank={fmt_metric(st_gate['gate_rank_corr'])}",
                    style="dim",
                )
                chart_num += 1
                content = make_gate_table(template, "stochtree", st_gate)
                path = write_chart(run_dir, chart_num, f"{slug_st}_gate", content)
                index_lines.append(
                    f"{path.name:45s} GATE by quartile ({template}, stochtree)"
                )

                all_results.append({
                    "template": template,
                    "estimator": "ST",
                    "n_visitors": n_visitors,
                    "wall_time": st_time,
                    "metrics": st_metrics,
                    "gate": st_gate,
                })

            except Exception:
                st_time = time.perf_counter() - t0
                warnings.warn(
                    f"StochTree fit failed for {template} ({st_time:.1f}s): "
                    f"{traceback.format_exc()}",
                    stacklevel=1,
                )
                console.print(
                    f" [red]FAILED[/] ({st_time:.1f}s)",
                    style="dim",
                )

        # --- Joint hurdle estimator ---
        if HAS_JOINT:
            console.print(f"    Joint...", style="dim", end="")
            t0 = time.perf_counter()
            try:
                jt_raw = fit_joint_hurdle(X, Z, Y_rev, ST_CONFIG)
                jt_time = time.perf_counter() - t0

                jt_metrics = {
                    "RPV": compute_metrics(jt_raw["rpv_cates"], true_rpv),
                    "Conv": compute_metrics(jt_raw["conv_revenue_cates"], true_conv),
                    "AOV": compute_metrics(jt_raw["aov_revenue_cates"], true_aov),
                }
                console.print(
                    f" RMSE={jt_metrics['RPV']['rmse']:.3f} "
                    f"rank={fmt_metric(jt_metrics['RPV']['rank_corr'])} "
                    f"({jt_time:.1f}s) ",
                    style="dim",
                    end="",
                )

                # Charts for Joint
                slug_jt = f"{template}-rpv_joint"

                chart_num += 1
                content = make_scatter(
                    jt_raw["rpv_cates"], true_rpv,
                    f"CATE Recovery: {template} (RPV, joint)",
                )
                path = write_chart(run_dir, chart_num, f"{slug_jt}_scatter", content)
                index_lines.append(
                    f"{path.name:45s} Est vs true CATE ({template}, rpv, joint)"
                )

                chart_num += 1
                content = make_error_hist(
                    jt_raw["rpv_cates"], true_rpv,
                    f"RPV Error: {template} (joint)",
                )
                path = write_chart(run_dir, chart_num, f"{slug_jt}_error_hist", content)
                index_lines.append(
                    f"{path.name:45s} Error distribution ({template}, rpv, joint)"
                )

                chart_num += 1
                content = make_metrics_table(
                    f"{template} (joint)", jt_metrics, jt_time, n_visitors,
                )
                path = write_chart(run_dir, chart_num, f"{slug_jt}_metrics", content)
                index_lines.append(
                    f"{path.name:45s} Metrics table ({template}, rpv, joint)"
                )

                # GATE by quartile
                jt_gate = compute_gate_metrics(
                    jt_raw["rpv_cates"], true_rpv,
                    jt_raw["conv_revenue_cates"], true_conv,
                    jt_raw["aov_revenue_cates"], true_aov,
                )
                console.print(
                    f"GATE_RMSE={jt_gate['gate_rmse']:.3f} "
                    f"GATE_rank={fmt_metric(jt_gate['gate_rank_corr'])}",
                    style="dim",
                )
                chart_num += 1
                content = make_gate_table(template, "joint", jt_gate)
                path = write_chart(run_dir, chart_num, f"{slug_jt}_gate", content)
                index_lines.append(
                    f"{path.name:45s} GATE by quartile ({template}, joint)"
                )

                all_results.append({
                    "template": template,
                    "estimator": "Joint",
                    "n_visitors": n_visitors,
                    "wall_time": jt_time,
                    "metrics": jt_metrics,
                    "gate": jt_gate,
                })

            except Exception:
                jt_time = time.perf_counter() - t0
                warnings.warn(
                    f"Joint fit failed for {template} ({jt_time:.1f}s): "
                    f"{traceback.format_exc()}",
                    stacklevel=1,
                )
                console.print(
                    f" [red]FAILED[/] ({jt_time:.1f}s)",
                    style="dim",
                )

    # Summary table
    chart_num += 1
    summary_content = make_summary_table(all_results)
    path = write_chart(run_dir, chart_num, "summary", summary_content)
    index_lines.append(f"{path.name:45s} Cross-scenario summary")

    # Write index
    (run_dir / "_index.txt").write_text("\n".join(index_lines) + "\n")

    # Print summary to console
    console.print()
    console.print(summary_content)
    console.print()
    console.print(f"[bold green]Results:[/] {run_dir}/")


if __name__ == "__main__":
    main()
