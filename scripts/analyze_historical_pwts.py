"""Pooled analysis of historical sweep results, centered on the new diagnostic
panel (post_width / true_spread + miscalibration_area + rank_ks_stat).

Reads every available aggregate.csv under runs/, pools rows, computes derived
metrics, and emits both text tables and matplotlib plots.

Usage:
    PYTHONPATH=src python3 scripts/analyze_historical_pwts.py
    PYTHONPATH=src python3 scripts/analyze_historical_pwts.py --outdir runs/pwts_analysis_$(date +%Y%m%d_%H%M%S)/

The derived metric `pw_ts = post_width / true_spread` measures the fraction of
true CATE spread captured by the posterior. Nominal coverage requires pw_ts
near 1.0; we currently see ~0.1-0.4 across past sweeps.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REQUIRED_METRIC_COLS = (
    "metrics.coverage_90",
    "metrics.post_width",
    "metrics.true_spread",
    "metrics.miscalibration_area",
    "metrics.rank_ks_stat",
    "metrics.rmse",
    "metrics.bias",
)

DGP_COLS = (
    "n_visitors",
    "n_clusters",
    "positive_fraction",
    "effect_contrast",
    "effect_scale",
    "hte_scale",
    "prognostic_scale",
    "alpha_tau",
    "beta_tau",
    "num_trees_tau",
)


def load_all() -> pd.DataFrame:
    """Pool every aggregate.csv we can find with the required columns."""
    paths = sorted(glob.glob("runs/**/aggregate.csv", recursive=True))
    rows = []
    for p in paths:
        try:
            df = pd.read_csv(p)
        except Exception as e:
            print(f"  skipped {p}: {e}", file=sys.stderr)
            continue
        if not all(c in df.columns for c in REQUIRED_METRIC_COLS):
            continue
        df = df.copy()
        df["sweep_path"] = p
        # Some sweeps don't record num_trees_tau / alpha_tau / beta_tau as columns
        # (older schema). Fill with NaN so we don't fail on slicing.
        for c in DGP_COLS:
            if c not in df.columns:
                df[c] = np.nan
        rows.append(df)
    if not rows:
        raise SystemExit("no usable aggregate.csv files found")
    pooled = pd.concat(rows, ignore_index=True)
    # Derived metrics
    pooled["pw_ts"] = pooled["metrics.post_width"] / pooled["metrics.true_spread"]
    pooled["rmse_to_truth"] = pooled["metrics.rmse"] / pooled["metrics.true_spread"]
    return pooled


def filter_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with degenerate truth_spread (DGP with constant truth) or
    obviously broken numbers (very early sweep with pw/ts in the thousands)."""
    out = df.copy()
    n0 = len(out)
    # drop near-zero true_spread (degenerate)
    out = out[out["metrics.true_spread"] > 1e-3]
    # drop very large pw_ts (likely a unit bug in an early pipeline)
    out = out[out["pw_ts"] < 10.0]
    n1 = len(out)
    if n0 - n1:
        print(f"  filter_clean: dropped {n0 - n1} rows ({n0} -> {n1})", file=sys.stderr)
    return out.reset_index(drop=True)


def text_summary(df: pd.DataFrame) -> str:
    """Plain-text aggregate tables."""
    out = []
    out.append("=" * 60)
    out.append(f"Pooled historical sweep diagnostic — N = {len(df)} fits")
    out.append("=" * 60)
    out.append("")

    # Overall
    out.append("Overall distribution (pw_ts = post_width / true_spread):")
    desc = df["pw_ts"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    out.append(desc.to_string())
    out.append("")

    # cov90 distribution
    out.append("Overall cov90:")
    out.append(df["metrics.coverage_90"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_string())
    out.append("")

    # miscalibration_area distribution
    out.append("Overall miscalibration_area:")
    out.append(df["metrics.miscalibration_area"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_string())
    out.append("")

    # By scale
    out.append("By n_visitors (mean across configs at that scale):")
    by_n = df.groupby(pd.cut(df["n_visitors"], bins=[0, 50_000, 100_000, 250_000, 500_000, 750_000, 1_500_000])).agg(
        n=("pw_ts", "count"),
        pw_ts=("pw_ts", "mean"),
        cov90=("metrics.coverage_90", "mean"),
        miscal=("metrics.miscalibration_area", "mean"),
        true_spread=("metrics.true_spread", "mean"),
    )
    out.append(by_n.to_string())
    out.append("")

    # By T_tau (only rows where it's populated)
    has_T = df.dropna(subset=["num_trees_tau"]).copy()
    if len(has_T):
        out.append("By num_trees_tau (where recorded):")
        by_T = has_T.groupby("num_trees_tau").agg(
            n=("pw_ts", "count"),
            pw_ts=("pw_ts", "mean"),
            cov90=("metrics.coverage_90", "mean"),
            miscal=("metrics.miscalibration_area", "mean"),
        )
        out.append(by_T.to_string())
        out.append("")

    # By prior (alpha_tau / beta_tau combos)
    has_prior = df.dropna(subset=["alpha_tau", "beta_tau"]).copy()
    if len(has_prior):
        has_prior["prior_key"] = (
            has_prior["alpha_tau"].round(2).astype(str)
            + "/"
            + has_prior["beta_tau"].round(2).astype(str)
        )
        out.append("By tau prior (alpha/beta, where recorded):")
        by_prior = has_prior.groupby("prior_key").agg(
            n=("pw_ts", "count"),
            pw_ts=("pw_ts", "mean"),
            cov90=("metrics.coverage_90", "mean"),
            miscal=("metrics.miscalibration_area", "mean"),
        )
        out.append(by_prior.to_string())
        out.append("")

    # Correlation table
    out.append("Correlation: pw_ts vs other coverage-related metrics (Pearson):")
    pairs = [
        ("metrics.coverage_90", "cov90"),
        ("metrics.miscalibration_area", "miscal"),
        ("metrics.rank_ks_stat", "rank_ks"),
        ("rmse_to_truth", "rmse/spread"),
        ("metrics.true_spread", "true_spread"),
        ("n_visitors", "n"),
    ]
    for col, label in pairs:
        if col in df.columns:
            rho = df[["pw_ts", col]].dropna().corr().iloc[0, 1]
            out.append(f"  pw_ts <-> {label:20s}: {rho:+.3f}")
    out.append("")
    return "\n".join(out)


def make_plots(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. pw_ts vs cov90 scatter (colored by n)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(
        df["pw_ts"], df["metrics.coverage_90"],
        c=np.log10(df["n_visitors"].clip(lower=1)),
        cmap="viridis", s=20, alpha=0.6, edgecolors="none",
    )
    ax.axhline(0.9, color="red", linestyle="--", lw=1, label="nominal 90% cov")
    ax.axvline(1.0, color="grey", linestyle=":", lw=1, label="pw_ts = 1")
    ax.set_xlabel("post_width / true_spread")
    ax.set_ylabel("coverage_90")
    ax.set_title(f"pw_ts vs cov90 across all historical fits (N={len(df)})")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("log10(n_visitors)")
    plt.tight_layout()
    plt.savefig(outdir / "pwts_vs_cov90.png", dpi=120)
    plt.close()

    # 2. pw_ts distribution by n_visitors band
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = [0, 50_000, 250_000, 500_000, 1_500_000]
    labels = ["<50k", "50k-250k", "250k-500k", "500k+"]
    df_bin = df.copy()
    df_bin["n_band"] = pd.cut(df_bin["n_visitors"], bins=bins, labels=labels)
    data = [df_bin[df_bin["n_band"] == lab]["pw_ts"].dropna() for lab in labels]
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.axhline(1.0, color="grey", linestyle=":", lw=1, label="pw_ts = 1 (nominal)")
    ax.set_yscale("log")
    ax.set_xlabel("n_visitors band")
    ax.set_ylabel("post_width / true_spread")
    ax.set_title("pw_ts shrinks with n — posterior under-dispersion grows")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(outdir / "pwts_by_n_band.png", dpi=120)
    plt.close()

    # 3. pw_ts vs effect_contrast (DGP heterogeneity, where recorded)
    sub = df.dropna(subset=["effect_contrast"])
    if len(sub) > 5:
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(
            sub["effect_contrast"], sub["pw_ts"],
            c=np.log10(sub["n_visitors"].clip(lower=1)),
            cmap="viridis", s=20, alpha=0.6, edgecolors="none",
        )
        ax.axhline(1.0, color="grey", linestyle=":", lw=1)
        ax.set_xlabel("effect_contrast (DGP parameter)")
        ax.set_ylabel("post_width / true_spread")
        ax.set_title(f"pw_ts vs effect_contrast (N={len(sub)})")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("log10(n_visitors)")
        plt.tight_layout()
        plt.savefig(outdir / "pwts_vs_effect_contrast.png", dpi=120)
        plt.close()

    # 4. miscalibration_area vs cov90 scatter (alternative metric sanity)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(
        df["metrics.miscalibration_area"], df["metrics.coverage_90"],
        c=np.log10(df["n_visitors"].clip(lower=1)),
        cmap="viridis", s=20, alpha=0.6, edgecolors="none",
    )
    ax.axhline(0.9, color="red", linestyle="--", lw=1, label="nominal 90% cov")
    ax.set_xlabel("miscalibration_area")
    ax.set_ylabel("coverage_90")
    ax.set_title(f"miscal_area vs cov90 — continuous metric (N={len(df)})")
    ax.grid(alpha=0.3)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("log10(n_visitors)")
    plt.tight_layout()
    plt.savefig(outdir / "miscal_vs_cov90.png", dpi=120)
    plt.close()

    # 5. pw_ts by (T_tau, prior_key) panel — where recorded
    has_T_prior = df.dropna(subset=["num_trees_tau", "alpha_tau", "beta_tau"]).copy()
    if len(has_T_prior) > 10:
        has_T_prior["prior_key"] = (
            has_T_prior["alpha_tau"].round(2).astype(str) + "/"
            + has_T_prior["beta_tau"].round(2).astype(str)
        )
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, metric, label in zip(axes, ["pw_ts", "metrics.coverage_90"], ["pw_ts", "cov90"]):
            piv = has_T_prior.pivot_table(
                values=metric, index="prior_key", columns="num_trees_tau", aggfunc="mean",
            )
            im = ax.imshow(piv.values, aspect="auto", cmap="RdYlGn",
                           vmin=0 if metric != "pw_ts" else None,
                           vmax=1 if metric != "pw_ts" else None)
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels([int(c) for c in piv.columns])
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index)
            ax.set_xlabel("num_trees_tau")
            ax.set_ylabel("alpha/beta")
            ax.set_title(f"mean {label} by (T_tau, prior)")
            for i in range(len(piv.index)):
                for j in range(len(piv.columns)):
                    v = piv.values[i, j]
                    if not np.isnan(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                                color="black", fontsize=8)
            plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(outdir / "pwts_cov90_by_T_prior.png", dpi=120)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="runs/pwts_analysis_latest/")
    args = parser.parse_args()
    outdir = Path(args.outdir)

    raw = load_all()
    print(f"Loaded {len(raw)} rows across past sweeps")
    cleaned = filter_clean(raw)

    # Write CSV with derived metrics
    outdir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(outdir / "pooled_historical.csv", index=False)

    txt = text_summary(cleaned)
    print(txt)
    (outdir / "summary.txt").write_text(txt)

    make_plots(cleaned, outdir)
    print(f"\nOutput: {outdir}")
    print(f"  - pooled_historical.csv ({len(cleaned)} rows)")
    print(f"  - summary.txt")
    print(f"  - 5 plots")


if __name__ == "__main__":
    main()
