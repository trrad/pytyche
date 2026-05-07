"""Sweep diagnostic charts — BCF error shape, policy tree accuracy, regret curves.

Reads paired sweep output (aggregate CSV + per-config summary JSONs) and produces
matplotlib charts using the pytyche theme.

Usage:
  PYTHONPATH=src:scripts python scripts/viz_sweep_diagnostics.py runs/dgp_sweep_20260320_075330/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from pytyche.viz.theme import TITLE_FONT, apply_theme, get_palette, watermark

apply_theme()
pal = get_palette()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_sweep(sweep_dir: Path) -> tuple[list[dict], dict[int, dict]]:
    """Load aggregate CSV and all per-config summary JSONs."""
    rows = []
    with open(sweep_dir / "aggregate.csv") as f:
        for r in csv.DictReader(f):
            if float(r.get("total_seconds", -1)) >= 0:
                rows.append(r)

    summaries: dict[int, dict] = {}
    for r in rows:
        cid = int(r["config_id"])
        p = sweep_dir / f"config_{cid:04d}" / "summary.json"
        if p.exists():
            with open(p) as f:
                summaries[cid] = json.load(f)

    return rows, summaries


def extract_segments(
    summaries: dict[int, dict], basis_filter: str | None = None,
) -> list[dict]:
    """Extract final-round segments, optionally filtered by allocation_basis."""
    segs = []
    for cid, summary in summaries.items():
        sc = summary.get("sweep_config", {})
        if basis_filter and sc.get("allocation_basis") != basis_filter:
            continue
        rounds = summary.get("rounds", [])
        if not rounds:
            continue
        final = rounds[-1]
        for s in final.get("segments", []):
            seg = dict(s)
            seg["_cid"] = cid
            seg["_effect_scale"] = sc.get("effect_scale", 1.0)
            seg["_n_clusters"] = sc.get("n_clusters", 4)
            seg["_positive_fraction"] = sc.get("positive_fraction", 0.5)
            segs.append(seg)
    return segs


# ---------------------------------------------------------------------------
# Chart 1: τ_hat vs τ_true scatter
# ---------------------------------------------------------------------------


def plot_estimation_scatter(segs: list[dict], out_dir: Path) -> None:
    """Scatter of τ_hat vs τ_true, colored by decision correctness."""
    tau_true = np.array([s["tau_true_mean"] for s in segs])
    tau_hat = np.array([s["tau_hat_mean"] for s in segs])
    correct = np.array([
        (s["tau_true_mean"] > 0) == (s["p_treat"] > 0.5) for s in segs
    ])
    sizes = np.array([s["size"] for s in segs])

    fig, ax = plt.subplots(figsize=(8, 8))

    # Size scaling: sqrt of segment size, normalized
    marker_sizes = np.sqrt(sizes / sizes.max()) * 120 + 10

    # Correct decisions
    mask_c = correct
    ax.scatter(
        tau_true[mask_c], tau_hat[mask_c],
        s=marker_sizes[mask_c], alpha=0.5,
        c=pal.blue, label=f"Correct ({mask_c.sum()})",
        edgecolors="none",
    )

    # Wrong decisions
    mask_w = ~correct
    ax.scatter(
        tau_true[mask_w], tau_hat[mask_w],
        s=marker_sizes[mask_w], alpha=0.7,
        c=pal.red, label=f"Wrong ({mask_w.sum()})",
        edgecolors="none", marker="x", linewidths=1.5,
    )

    # Identity line
    lims = [min(tau_true.min(), tau_hat.min()), max(tau_true.max(), tau_hat.max())]
    margin = (lims[1] - lims[0]) * 0.05
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, "--", color=pal.overlay1, linewidth=1, zorder=0)

    # Zero crosshair
    ax.axhline(0, color=pal.surface2, linewidth=0.5, zorder=0)
    ax.axvline(0, color=pal.surface2, linewidth=0.5, zorder=0)

    # Shrinkage regression line
    mask_finite = np.isfinite(tau_true) & np.isfinite(tau_hat)
    if mask_finite.sum() > 10:
        coeffs = np.polyfit(tau_true[mask_finite], tau_hat[mask_finite], 1)
        x_fit = np.linspace(lims[0], lims[1], 100)
        ax.plot(x_fit, np.polyval(coeffs, x_fit), "-",
                color=pal.peach, linewidth=1.5, alpha=0.8,
                label=f"Fit: {coeffs[0]:.2f}x + {coeffs[1]:+.2f}")

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("τ_true (segment mean)")
    ax.set_ylabel("τ_hat (BCF estimate)")
    ax.set_title("BCF Estimation: τ̂ vs τ_true", **TITLE_FONT)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_aspect("equal")
    watermark(fig)
    fig.savefig(out_dir / "estimation_scatter.png")
    plt.close(fig)
    print(f"  estimation_scatter.png", file=sys.stderr)


# ---------------------------------------------------------------------------
# Chart 2: Error distribution by τ_true decile
# ---------------------------------------------------------------------------


def plot_error_by_decile(segs: list[dict], out_dir: Path) -> None:
    """Box plot of estimation error by τ_true decile, with shrinkage overlay."""
    tau_true = np.array([s["tau_true_mean"] for s in segs])
    errors = np.array([s["tau_hat_mean"] - s["tau_true_mean"] for s in segs])

    decile_edges = np.percentile(tau_true, np.arange(0, 110, 10))
    decile_data = []
    decile_labels = []
    decile_means_true = []
    decile_shrinkage = []

    for i in range(10):
        lo, hi = decile_edges[i], decile_edges[i + 1]
        if i == 9:
            mask = (tau_true >= lo) & (tau_true <= hi)
        else:
            mask = (tau_true >= lo) & (tau_true < hi)
        if mask.sum() == 0:
            continue
        decile_data.append(errors[mask])
        decile_labels.append(f"D{i + 1}\n[{lo:+.1f}]")
        tt = tau_true[mask].mean()
        th = (tau_true[mask] + errors[mask]).mean()
        decile_means_true.append(tt)
        decile_shrinkage.append(th / tt if abs(tt) > 0.01 else float("nan"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), height_ratios=[3, 1])

    # Box plot
    bp = ax1.boxplot(
        decile_data, labels=decile_labels,
        patch_artist=True, showfliers=True,
        flierprops=dict(marker=".", markersize=3, alpha=0.3, color=pal.overlay1),
        medianprops=dict(color=pal.peach, linewidth=1.5),
        whiskerprops=dict(color=pal.overlay1),
        capprops=dict(color=pal.overlay1),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(pal.blue)
        patch.set_alpha(0.4)

    ax1.axhline(0, color=pal.peach, linewidth=1, linestyle="--", alpha=0.5)
    ax1.set_ylabel("Estimation error (τ̂ − τ_true)")
    ax1.set_title("BCF Error Distribution by τ_true Decile", **TITLE_FONT)

    # Shrinkage bar chart
    colors = [pal.red if s < 0.8 else pal.yellow if s < 0.95 else pal.green
              for s in decile_shrinkage]
    ax2.bar(range(1, len(decile_shrinkage) + 1), decile_shrinkage, color=colors, alpha=0.7)
    ax2.axhline(1.0, color=pal.peach, linewidth=1, linestyle="--", alpha=0.5)
    ax2.set_ylabel("Shrinkage (τ̂/τ)")
    ax2.set_xlabel("τ_true decile")
    ax2.set_xticks(range(1, len(decile_labels) + 1))
    ax2.set_xticklabels(decile_labels, fontsize=8)
    ax2.set_ylim(0, 1.3)

    watermark(fig)
    fig.savefig(out_dir / "error_by_decile.png")
    plt.close(fig)
    print(f"  error_by_decile.png", file=sys.stderr)


# ---------------------------------------------------------------------------
# Chart 3: Cumulative regret curves
# ---------------------------------------------------------------------------


def plot_cumulative_regret(
    rows: list[dict], summaries: dict[int, dict], out_dir: Path,
) -> None:
    """Cumulative regret curves: segment_mean vs individual, geometric vs fixed."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: segment_mean vs individual (paired)
    ax = axes[0]
    for basis, color, label in [
        ("segment_mean", pal.blue, "Segment mean"),
        ("individual", pal.peach, "Individual"),
    ]:
        trajectories = []
        for cid, summary in summaries.items():
            sc = summary.get("sweep_config", {})
            if sc.get("allocation_basis") != basis:
                continue
            rounds = summary.get("rounds", [])
            cum_visitors = 0
            cum_regret = 0
            trajectory = [(0, 0)]
            for rd in rounds:
                n = rd.get("n_visitors", 0)
                gap = rd.get("oracle_gap", 0)
                cum_visitors += n
                cum_regret += gap * n
                trajectory.append((cum_visitors, cum_regret / cum_visitors))
            trajectories.append(trajectory)

        # Plot individual trajectories (light) and mean (bold)
        max_len = max(len(t) for t in trajectories) if trajectories else 0
        for t in trajectories:
            xs = [p[0] for p in t]
            ys = [p[1] for p in t]
            ax.plot(xs, ys, color=color, alpha=0.08, linewidth=0.5)

        # Compute mean trajectory by interpolating to common x grid
        if trajectories:
            all_x = sorted(set(x for t in trajectories for x, _ in t))
            interp_ys = []
            for t in trajectories:
                xs = [p[0] for p in t]
                ys = [p[1] for p in t]
                interp_y = np.interp(all_x, xs, ys)
                interp_ys.append(interp_y)
            mean_y = np.mean(interp_ys, axis=0)
            ax.plot(all_x, mean_y, color=color, linewidth=2.5, label=label)

    ax.set_xlabel("Cumulative visitors")
    ax.set_ylabel("Cumulative regret / visitor")
    ax.set_title("Regret: Allocation Basis", **TITLE_FONT)
    ax.legend(fontsize=10)

    # Panel B: geometric vs fixed (segment_mean only)
    ax = axes[1]
    for sched, color, label in [
        ("fixed", pal.blue, "Fixed"),
        ("geometric", pal.green, "Geometric"),
    ]:
        trajectories = []
        for cid, summary in summaries.items():
            sc = summary.get("sweep_config", {})
            if sc.get("allocation_basis") != "segment_mean":
                continue
            if sc.get("visitor_schedule") != sched:
                continue
            rounds = summary.get("rounds", [])
            cum_visitors = 0
            cum_regret = 0
            base_n = sc.get("n_visitors_per_round", 50000)
            trajectory = [(0, 0)]
            for ri, rd in enumerate(rounds):
                if sched == "geometric":
                    n = base_n * (2 ** ri)
                else:
                    n = rd.get("n_visitors", base_n)
                gap = rd.get("oracle_gap", 0)
                cum_visitors += n
                cum_regret += gap * n
                trajectory.append((cum_visitors, cum_regret / cum_visitors))
            trajectories.append(trajectory)

        for t in trajectories:
            xs = [p[0] for p in t]
            ys = [p[1] for p in t]
            ax.plot(xs, ys, color=color, alpha=0.12, linewidth=0.5)

        if trajectories:
            all_x = sorted(set(x for t in trajectories for x, _ in t))
            interp_ys = []
            for t in trajectories:
                xs = [p[0] for p in t]
                ys = [p[1] for p in t]
                interp_y = np.interp(all_x, xs, ys)
                interp_ys.append(interp_y)
            mean_y = np.mean(interp_ys, axis=0)
            ax.plot(all_x, mean_y, color=color, linewidth=2.5, label=label)

    ax.set_xlabel("Cumulative visitors")
    ax.set_ylabel("Cumulative regret / visitor")
    ax.set_title("Regret: Schedule (segment_mean)", **TITLE_FONT)
    ax.legend(fontsize=10)

    watermark(fig)
    fig.savefig(out_dir / "cumulative_regret.png")
    plt.close(fig)
    print(f"  cumulative_regret.png", file=sys.stderr)


# ---------------------------------------------------------------------------
# Chart 4: CI coverage as a function of τ_true
# ---------------------------------------------------------------------------


def plot_ci_coverage(segs: list[dict], out_dir: Path) -> None:
    """CI coverage rate and width vs τ_true, binned into deciles (categorical x-axis)."""
    ci_segs = [s for s in segs if "ci_lo" in s and "ci_hi" in s]
    if len(ci_segs) < 20:
        return

    tau_true = np.array([s["tau_true_mean"] for s in ci_segs])
    covers = np.array([s["ci_lo"] <= s["tau_true_mean"] <= s["ci_hi"] for s in ci_segs])
    widths = np.array([s["ci_hi"] - s["ci_lo"] for s in ci_segs])

    decile_edges = np.percentile(tau_true, np.arange(0, 110, 10))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))

    cov_rates = []
    width_means = []
    width_stds = []
    labels = []
    positions = []

    for i in range(10):
        lo, hi = decile_edges[i], decile_edges[i + 1]
        if i == 9:
            mask = (tau_true >= lo) & (tau_true <= hi)
        else:
            mask = (tau_true >= lo) & (tau_true < hi)
        n = mask.sum()
        if n < 3:
            continue
        positions.append(i)
        labels.append(f"D{i+1}\n[{lo:+.1f}]")
        cov_rates.append(covers[mask].mean())
        width_means.append(widths[mask].mean())
        width_stds.append(widths[mask].std())

    # Coverage rate
    bars = ax1.bar(positions, cov_rates, color=pal.blue, alpha=0.6)
    ax1.axhline(0.90, color=pal.peach, linewidth=1.5, linestyle="--", label="90% nominal")
    ax1.set_ylabel("Coverage rate")
    ax1.set_title("CI Coverage & Width by tau_true Decile", **TITLE_FONT)
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.legend(fontsize=9)

    # Color bars by coverage quality
    for bar, rate in zip(bars, cov_rates):
        if rate < 0.5:
            bar.set_facecolor(pal.red)
            bar.set_alpha(0.6)
        elif rate < 0.75:
            bar.set_facecolor(pal.yellow)
            bar.set_alpha(0.6)

    # CI width
    ax2.bar(positions, width_means, color=pal.green, alpha=0.6, label="Mean CI width")
    ax2.errorbar(positions, width_means, yerr=width_stds, fmt="none",
                 ecolor=pal.overlay1, capsize=3, alpha=0.5)
    ax2.set_xlabel("tau_true decile")
    ax2.set_ylabel("CI width")
    ax2.set_xticks(positions)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.legend(fontsize=9)

    watermark(fig)
    fig.savefig(out_dir / "ci_coverage.png")
    plt.close(fig)
    print(f"  ci_coverage.png", file=sys.stderr)


# ---------------------------------------------------------------------------
# Chart 5: Error source decomposition
# ---------------------------------------------------------------------------


def plot_error_decomposition(segs: list[dict], out_dir: Path) -> None:
    """Stacked view: BCF error vs policy tree error for misclassified segments."""
    tau_true = np.array([s["tau_true_mean"] for s in segs])
    tau_hat = np.array([s["tau_hat_mean"] for s in segs])
    p_treat = np.array([s["p_treat"] for s in segs])

    correct = (tau_true > 0) == (p_treat > 0.5)
    bcf_sign_correct = (tau_true > 0) == (tau_hat > 0)

    # Categories:
    # 1. Correct decision (both BCF and tree right)
    # 2. BCF wrong sign → tree inherits
    # 3. BCF right sign but tree wrong (posterior straddles zero)
    cat_correct = correct
    cat_bcf_wrong = ~correct & ~bcf_sign_correct
    cat_tree_wrong = ~correct & bcf_sign_correct

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: scatter colored by error source
    for mask, color, label, marker in [
        (cat_correct, pal.blue, f"Correct ({cat_correct.sum()})", "o"),
        (cat_bcf_wrong, pal.red, f"BCF wrong sign ({cat_bcf_wrong.sum()})", "X"),
        (cat_tree_wrong, pal.yellow, f"Tree wrong ({cat_tree_wrong.sum()})", "s"),
    ]:
        if mask.sum() == 0:
            continue
        ax1.scatter(
            tau_true[mask], tau_hat[mask],
            alpha=0.5, c=color, label=label, marker=marker,
            s=30, edgecolors="none",
        )

    lims = [min(tau_true.min(), tau_hat.min()), max(tau_true.max(), tau_hat.max())]
    margin = (lims[1] - lims[0]) * 0.05
    lims = [lims[0] - margin, lims[1] + margin]
    ax1.plot(lims, lims, "--", color=pal.overlay1, linewidth=1, zorder=0)
    ax1.axhline(0, color=pal.surface2, linewidth=0.5, zorder=0)
    ax1.axvline(0, color=pal.surface2, linewidth=0.5, zorder=0)
    ax1.set_xlabel("τ_true")
    ax1.set_ylabel("τ_hat")
    ax1.set_title("Error Source", **TITLE_FONT)
    ax1.legend(fontsize=8, loc="upper left")
    ax1.set_aspect("equal")

    # Panel B: regret contribution by source
    boundary_bcf = sum(
        abs(s["tau_true_mean"]) * s["size"]
        for s, m in zip(segs, cat_bcf_wrong) if m
    )
    boundary_tree = sum(
        abs(s["tau_true_mean"]) * s["size"]
        for s, m in zip(segs, cat_tree_wrong) if m
    )
    allocation = sum(
        abs(s["p_treat"] - (1.0 if s["tau_true_mean"] > 0 else 0.0)) * abs(s["tau_true_mean"]) * s["size"]
        for s, m in zip(segs, cat_correct) if m
    )

    labels = ["BCF wrong\nsign", "Tree wrong\n(BCF right)", "Allocation\n(correct dir)"]
    values = [boundary_bcf, boundary_tree, allocation]
    colors = [pal.red, pal.yellow, pal.blue]
    total = sum(values)
    pcts = [v / total * 100 if total > 0 else 0 for v in values]

    bars = ax2.bar(labels, values, color=colors, alpha=0.7)
    for bar, pct in zip(bars, pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f"{pct:.1f}%", ha="center", va="bottom", fontsize=10,
                 color=pal.text)
    ax2.set_ylabel("Weighted regret (|τ| × size)")
    ax2.set_title("Regret by Error Source", **TITLE_FONT)

    watermark(fig)
    fig.savefig(out_dir / "error_decomposition.png")
    plt.close(fig)
    print(f"  error_decomposition.png", file=sys.stderr)


# ---------------------------------------------------------------------------
# Chart 6: Paired oracle gap comparison
# ---------------------------------------------------------------------------


def plot_paired_comparison(
    rows: list[dict], summaries: dict[int, dict], out_dir: Path,
) -> None:
    """Paired oracle gap: segment_mean vs individual per DGP config."""
    pairs: dict[int, dict] = {}
    for r in rows:
        cid = int(r["config_id"])
        base_id = cid // 2
        basis = r.get("allocation_basis", "")
        pairs.setdefault(base_id, {})[basis] = r

    sm_gaps = []
    iv_gaps = []
    tpfs = []
    for base_id, p in sorted(pairs.items()):
        sm = p.get("segment_mean")
        iv = p.get("individual")
        if not sm or not iv:
            continue
        sg = sm.get("final_oracle_gap", "")
        ig = iv.get("final_oracle_gap", "")
        tpf = sm.get("true_positive_fraction", "")
        if sg and ig and tpf:
            sm_gaps.append(float(sg))
            iv_gaps.append(float(ig))
            tpfs.append(float(tpf))

    if not sm_gaps:
        return

    sm_gaps = np.array(sm_gaps)
    iv_gaps = np.array(iv_gaps)
    tpfs = np.array(tpfs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Panel A: scatter with identity line
    lim = max(sm_gaps.max(), iv_gaps.max()) * 1.1
    ax1.scatter(iv_gaps, sm_gaps, c=tpfs, cmap="coolwarm", s=50, alpha=0.7,
                edgecolors=pal.overlay0, linewidths=0.5)
    ax1.plot([0, lim], [0, lim], "--", color=pal.overlay1, linewidth=1)
    ax1.set_xlabel("Oracle gap (individual)")
    ax1.set_ylabel("Oracle gap (segment_mean)")
    ax1.set_title("Paired Oracle Gap", **TITLE_FONT)
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_aspect("equal")

    # Annotate: below line = segment_mean wins
    sm_wins = (sm_gaps < iv_gaps).sum()
    ax1.text(0.95, 0.05, f"SM wins: {sm_wins}/{len(sm_gaps)} ({sm_wins / len(sm_gaps):.0%})",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=10,
             color=pal.text, bbox=dict(boxstyle="round,pad=0.3", fc=pal.surface0, alpha=0.8))

    cb = fig.colorbar(ax1.collections[0], ax=ax1, label="True positive fraction")

    # Panel B: paired difference distribution
    diffs = sm_gaps - iv_gaps
    ax2.hist(diffs, bins=25, color=pal.blue, alpha=0.6, edgecolor=pal.surface1)
    ax2.axvline(0, color=pal.peach, linewidth=1.5, linestyle="--")
    ax2.axvline(np.median(diffs), color=pal.green, linewidth=1.5,
                label=f"Median: {np.median(diffs):+.4f}")
    ax2.set_xlabel("Oracle gap difference (SM − individual)")
    ax2.set_ylabel("Count")
    ax2.set_title("Paired Difference Distribution", **TITLE_FONT)
    ax2.legend(fontsize=10)

    watermark(fig)
    fig.savefig(out_dir / "paired_comparison.png")
    plt.close(fig)
    print(f"  paired_comparison.png", file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep diagnostic charts")
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--out-dir", type=str, default="",
                        help="Output directory (default: sweep_dir/charts/)")
    args = parser.parse_args()

    sweep_dir = args.sweep_dir
    out_dir = Path(args.out_dir) if args.out_dir else sweep_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading sweep from {sweep_dir}", file=sys.stderr)
    rows, summaries = load_sweep(sweep_dir)
    print(f"  {len(rows)} configs, {len(summaries)} summaries", file=sys.stderr)

    sm_segs = extract_segments(summaries, basis_filter="segment_mean")
    all_segs = extract_segments(summaries, basis_filter=None)
    print(f"  {len(sm_segs)} segment_mean segments, {len(all_segs)} total", file=sys.stderr)
    print(f"Charts → {out_dir}/", file=sys.stderr)

    plot_estimation_scatter(sm_segs, out_dir)
    plot_error_by_decile(sm_segs, out_dir)
    plot_cumulative_regret(rows, summaries, out_dir)
    plot_ci_coverage(sm_segs, out_dir)
    plot_error_decomposition(sm_segs, out_dir)
    plot_paired_comparison(rows, summaries, out_dir)

    print(f"\nDone — {6} charts in {out_dir}/", file=sys.stderr)


if __name__ == "__main__":
    main()
