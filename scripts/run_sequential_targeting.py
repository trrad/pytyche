"""Sequential targeting simulation runner.

Runs the Thompson sampling flywheel on a chosen scenario template and
produces machine-readable JSON + plain-text summary tables.

Usage:
  python scripts/run_sequential_targeting.py --template clustered_realistic --estimator gpu
  python scripts/run_sequential_targeting.py --template reversal --n-visitors 250000 --n-rounds 5
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.tree import export_text

from pytyche.v2.sequential_targeting import (
    RoundResult,
    SimulationResult,
    TargetingSimConfig,
    run_sequential_targeting,
)


# ---------------------------------------------------------------------------
# Plain-text table formatter (no Rich dependency for output)
# ---------------------------------------------------------------------------


def _fmt(val: float, decimals: int = 3) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return f"{val:.{decimals}f}"


def _table(headers: list[str], rows: list[list[str]], title: str = "") -> str:
    """Minimal fixed-width plain-text table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    hdr = "| " + " | ".join(h.rjust(w) for h, w in zip(headers, widths)) + " |"
    lines = []
    if title:
        lines.append(f"\n=== {title} ===")
    lines.append(sep)
    lines.append(hdr)
    lines.append(sep)
    for row in rows:
        cells = [cell.rjust(w) for cell, w in zip(row, widths)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(sep)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Summary builders
# ---------------------------------------------------------------------------


def build_round_summary(rr: RoundResult) -> dict:
    """Build a machine-readable dict for one round."""
    m = rr.metrics
    d: dict = {
        "round": m.round_idx + 1,
        "n_visitors": m.n_visitors,
        "n_cumulative": m.n_visitors * (m.round_idx + 1),  # approximate
        # Lift
        "rpv_policy": round(m.rpv_policy, 4),
        "rpv_oracle": round(m.rpv_oracle, 4),
        "rpv_uniform": round(m.rpv_uniform, 4),
        "oracle_gap": round(m.rpv_oracle - m.rpv_policy, 4),
        "lift_vs_uniform": round(m.rpv_policy - m.rpv_uniform, 4),
        # Estimation
        "cate_rmse": round(m.cate_rmse, 3),
        "gate_rmse": round(m.gate_rmse, 3),
        "rank_corr": round(m.cate_rank_corr, 3) if np.isfinite(m.cate_rank_corr) else None,
        # Classification (treat/hold)
        "tpr": round(m.tpr, 3) if np.isfinite(m.tpr) else None,
        "fpr": round(m.fpr, 3) if np.isfinite(m.fpr) else None,
        "precision": round(m.precision, 3) if np.isfinite(m.precision) else None,
        "f1": round(m.f1, 3) if np.isfinite(m.f1) else None,
        "policy_accuracy": round(m.policy_accuracy, 3),
        # Allocation
        "treat_pct": round(m.treat_fraction * 100, 1),
        "n_segments": m.n_segments,
        "segment_stability": round(m.segment_stability, 3) if np.isfinite(m.segment_stability) else None,
        "propensity_range": [round(m.propensity_min, 3), round(m.propensity_max, 3)],
        # Timing
        "bcf_seconds": round(m.wall_time, 1),
    }

    # Corrected CI
    if m.corrected_ci_level is not None:
        d["corrected_ci_nominal"] = round(m.corrected_ci_level, 3)
        d["corrected_ci_width_mean"] = round(m.corrected_ci_width_mean, 2) if m.corrected_ci_width_mean else None
        d["segments_ci_excludes_zero"] = m.segments_ci_excludes_zero

    # BCF diagnostics (sign accuracy, decile recovery)
    if m.bcf_diagnostics:
        diag = m.bcf_diagnostics
        d["sign_accuracy"] = round(diag["sign_acc"], 3)
        d["frac_neg_true"] = round(diag["frac_neg_true"], 3)
        d["frac_neg_est"] = round(diag["frac_neg_est"], 3)

    # Segments
    segs = []
    leaf_ids = rr.segments.tree.apply(rr.round_data.X)
    for lid in sorted(rr.segments.leaf_treat_prob.keys()):
        mask = leaf_ids == lid
        size = int(mask.sum())
        seg: dict = {
            "leaf": int(lid),
            "size": size,
            "p_treat": round(rr.segments.leaf_treat_prob[lid], 3),
            "tau_true_mean": round(float(rr.round_data.true_tau[mask].mean()), 4) if size else 0.0,
            "tau_hat_mean": round(float(rr.tau_hat[mask].mean()), 4) if size else 0.0,
        }
        if lid in rr.segments.leaf_corrected_ci:
            ci_lo, ci_hi, ci_excl = rr.segments.leaf_corrected_ci[lid]
            seg["ci_lo"] = round(ci_lo, 2)
            seg["ci_hi"] = round(ci_hi, 2)
            seg["ci_excludes_zero"] = ci_excl
        segs.append(seg)
    d["segments"] = segs

    # Cluster recovery
    if m.bcf_diagnostics and "clusters" in m.bcf_diagnostics:
        d["clusters"] = m.bcf_diagnostics["clusters"]

    return d


def print_summary_table(result: SimulationResult) -> str:
    """Print a compact plain-text summary across rounds."""
    headers = [
        "Rnd", "n", "RPV_pol", "RPV_orc", "gap",
        "RMSE", "GATE", "rank_r",
        "TPR", "FPR", "Prec", "F1",
        "Treat%", "#Seg", "Stab",
        "BCF(s)",
    ]
    has_ci = any(m.corrected_ci_level is not None for m in result.metrics)
    if has_ci:
        headers.extend(["CI_w", "CI_x0"])

    rows = []
    for m in result.metrics:
        row = [
            str(m.round_idx + 1),
            f"{m.n_visitors:,d}",
            _fmt(m.rpv_policy, 2),
            _fmt(m.rpv_oracle, 2),
            _fmt(m.rpv_oracle - m.rpv_policy, 2),
            _fmt(m.cate_rmse, 2),
            _fmt(m.gate_rmse, 2),
            _fmt(m.cate_rank_corr, 3),
            _fmt(m.tpr, 3),
            _fmt(m.fpr, 3),
            _fmt(m.precision, 3),
            _fmt(m.f1, 3),
            f"{m.treat_fraction:.1%}",
            str(m.n_segments),
            _fmt(m.segment_stability, 2),
            f"{m.wall_time:.0f}",
        ]
        if has_ci:
            row.append(_fmt(m.corrected_ci_width_mean, 2) if m.corrected_ci_width_mean else "")
            if m.segments_ci_excludes_zero is not None:
                row.append(f"{m.segments_ci_excludes_zero}/{m.n_segments}")
            else:
                row.append("")
        rows.append(row)

    return _table(
        headers, rows,
        title=f"Sequential Targeting: {result.config.template_name} (ε={result.config.epsilon})",
    )


def print_segment_table(rr: RoundResult) -> str:
    """Per-segment detail for one round."""
    headers = ["Leaf", "Size", "P(treat)", "τ_true", "τ_hat"]
    has_ci = bool(rr.segments.leaf_corrected_ci)
    if has_ci:
        headers.extend(["CI_lo", "CI_hi", "x0?"])

    leaf_ids = rr.segments.tree.apply(rr.round_data.X)
    rows = []
    for lid in sorted(rr.segments.leaf_treat_prob.keys()):
        mask = leaf_ids == lid
        size = int(mask.sum())
        row = [
            str(lid),
            f"{size:,d}",
            _fmt(rr.segments.leaf_treat_prob[lid], 3),
            f"{float(rr.round_data.true_tau[mask].mean()):+.3f}" if size else "",
            f"{float(rr.tau_hat[mask].mean()):+.3f}" if size else "",
        ]
        if has_ci and lid in rr.segments.leaf_corrected_ci:
            ci_lo, ci_hi, ci_excl = rr.segments.leaf_corrected_ci[lid]
            row.extend([f"{ci_lo:+.2f}", f"{ci_hi:+.2f}", "Y" if ci_excl else ""])
        elif has_ci:
            row.extend(["", "", ""])
        rows.append(row)

    return _table(headers, rows, title=f"Round {rr.metrics.round_idx + 1} Segments")


def print_segment_diagnostics(rr: RoundResult) -> str:
    """Per-segment diagnostics: ground truth comparison, calibration, coverage."""
    leaf_ids = rr.segments.tree.apply(rr.round_data.X)
    tau_true = rr.round_data.true_tau
    tau_hat = rr.tau_hat

    lines: list[str] = []

    # --- (a) Policy rules vs ground truth per leaf ---
    headers = [
        "Leaf", "Size", "P(treat)", "Decision",
        "τ_true", "τ_hat", "|err|",
        "Oracle", "Correct?",
        "%τ>0", "CI_w",
    ]
    rows = []
    for lid in sorted(rr.segments.leaf_treat_prob.keys()):
        mask = leaf_ids == lid
        size = int(mask.sum())
        if not size:
            continue

        p_treat = rr.segments.leaf_treat_prob[lid]
        t_true = float(tau_true[mask].mean())
        t_hat = float(tau_hat[mask].mean())
        abs_err = abs(t_hat - t_true)
        decision = "TREAT" if p_treat > 0.5 else "HOLD"
        oracle = "TREAT" if t_true > 0 else "HOLD"
        correct = decision == oracle
        frac_pos = float((tau_true[mask] > 0).mean())

        ci_w = ""
        if lid in rr.segments.leaf_corrected_ci:
            ci_lo, ci_hi, _ = rr.segments.leaf_corrected_ci[lid]
            ci_w = _fmt(ci_hi - ci_lo, 2)

        rows.append([
            str(lid), f"{size:,d}", _fmt(p_treat, 3), decision,
            f"{t_true:+.3f}", f"{t_hat:+.3f}", _fmt(abs_err, 3),
            oracle, "✓" if correct else "✗",
            f"{frac_pos:.0%}", ci_w,
        ])

    lines.append(_table(
        headers, rows,
        title=f"Round {rr.metrics.round_idx + 1} Policy vs Ground Truth",
    ))

    # --- (b) Per-leaf calibration: CI coverage of true segment mean ---
    if rr.segments.leaf_corrected_ci:
        ci_headers = ["Leaf", "Size", "τ_true", "CI_lo", "CI_hi", "Covers?", "CI_w", "Sign_correct?"]
        ci_rows = []
        n_covered = 0
        n_sign_correct = 0
        n_total = 0
        for lid in sorted(rr.segments.leaf_corrected_ci.keys()):
            mask = leaf_ids == lid
            size = int(mask.sum())
            if not size:
                continue
            t_true = float(tau_true[mask].mean())
            ci_lo, ci_hi, ci_excl = rr.segments.leaf_corrected_ci[lid]
            covers = ci_lo <= t_true <= ci_hi
            sign_correct = (ci_excl and ((ci_lo > 0 and t_true > 0) or (ci_hi < 0 and t_true < 0)))
            n_total += 1
            if covers:
                n_covered += 1
            if sign_correct:
                n_sign_correct += 1
            ci_rows.append([
                str(lid), f"{size:,d}", f"{t_true:+.3f}",
                f"{ci_lo:+.2f}", f"{ci_hi:+.2f}",
                "✓" if covers else "✗",
                _fmt(ci_hi - ci_lo, 2),
                "✓" if sign_correct else ("✗" if ci_excl else "—"),
            ])

        lines.append(_table(
            ci_headers, ci_rows,
            title=f"Round {rr.metrics.round_idx + 1} CI Calibration per Leaf",
        ))
        if n_total > 0:
            lines.append(
                f"  Coverage: {n_covered}/{n_total} ({n_covered/n_total:.0%})  "
                f"Sign correct (CI excl zero): {n_sign_correct}/{n_total}"
            )

    # --- (c) Error by CATE quintile (individual-level) ---
    quintile_edges = np.percentile(tau_true, [0, 20, 40, 60, 80, 100])
    q_headers = ["Quintile", "τ_range", "n", "τ_true", "τ_hat", "|err|", "rank_r", "%treat"]
    q_rows = []
    for i in range(5):
        lo, hi = quintile_edges[i], quintile_edges[i + 1]
        if i == 4:
            qmask = (tau_true >= lo) & (tau_true <= hi)
        else:
            qmask = (tau_true >= lo) & (tau_true < hi)
        qn = int(qmask.sum())
        if qn < 10:
            continue
        qt = float(tau_true[qmask].mean())
        qh = float(tau_hat[qmask].mean())
        qerr = float(np.abs(tau_hat[qmask] - tau_true[qmask]).mean())

        # Rank correlation within quintile
        if np.std(tau_true[qmask]) > 1e-10 and np.std(tau_hat[qmask]) > 1e-10:
            sr, _ = spearmanr(tau_true[qmask], tau_hat[qmask])
            sr_str = _fmt(float(sr), 3)
        else:
            sr_str = ""

        # Treatment rate for visitors in this quintile
        q_leaf_ids = leaf_ids[qmask]
        q_p_treats = np.array([rr.segments.leaf_treat_prob[lid] for lid in q_leaf_ids])
        treat_rate = float((q_p_treats > 0.5).mean())

        q_rows.append([
            f"Q{i+1}", f"[{lo:+.1f}, {hi:+.1f}]",
            f"{qn:,d}", f"{qt:+.3f}", f"{qh:+.3f}",
            _fmt(qerr, 3), sr_str, f"{treat_rate:.0%}",
        ])

    lines.append(_table(
        q_headers, q_rows,
        title=f"Round {rr.metrics.round_idx + 1} Error by CATE Quintile",
    ))

    return "\n".join(lines)


def print_cluster_table(rr: RoundResult) -> str:
    """Per-cluster CATE recovery for one round."""
    diag = rr.metrics.bcf_diagnostics
    if not diag or "clusters" not in diag or not diag["clusters"]:
        return ""

    headers = ["Cluster", "n", "τ_true", "τ_hat", "rank_r", "%neg_t", "%neg_e"]
    rows = []
    for cl in diag["clusters"]:
        rows.append([
            str(cl["cluster_id"]),
            f"{cl['n']:,d}",
            f"{cl['true_mean']:+.3f}",
            f"{cl['est_mean']:+.3f}",
            _fmt(cl["rank_corr"], 3),
            f"{cl['frac_neg_true']:.0%}",
            f"{cl['frac_neg_est']:.0%}",
        ])

    sign_acc = _fmt(diag["sign_acc"], 3)
    rank_corr = _fmt(diag["rank_corr"], 3)
    footer = f"  sign_acc={sign_acc}  rank_corr={rank_corr}  neg_true={diag['frac_neg_true']:.1%}  neg_est={diag['frac_neg_est']:.1%}"

    return _table(headers, rows, title=f"Round {rr.metrics.round_idx + 1} Clusters") + "\n" + footer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequential targeting simulation runner"
    )
    parser.add_argument("--template", type=str, default="reversal")
    parser.add_argument("--n-rounds", type=int, default=5)
    parser.add_argument("--n-visitors", type=int, default=10_000)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--tree-depth", type=int, default=3)
    parser.add_argument("--effect-scale", type=float, default=1.0)
    parser.add_argument("--baseline-rate", type=float, default=0.05)
    parser.add_argument("--hte-scale", type=float, default=1.0)
    parser.add_argument("--n-nuisance", type=int, default=5)
    parser.add_argument("--n-correlated", type=int, default=0)
    parser.add_argument(
        "--estimator", type=str, default="joint",
        choices=["joint", "proto", "gpu"],
    )
    parser.add_argument("--geometric", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-arrays", action="store_true")
    parser.add_argument(
        "--diagnostics", action="store_true",
        help="Retain fitted models for posterior diagnostics (slower, more memory)",
    )
    parser.add_argument("--sbc-correction", type=str, default=None)
    parser.add_argument(
        "--allocation-basis", type=str, default="segment_mean",
        choices=["segment_mean", "individual"],
        help="Allocation basis: segment_mean (P(segment-mean τ>0)) or individual (per-visitor fraction)",
    )
    parser.add_argument(
        "--tree-rules", action="store_true",
        help="Print decision tree rules for each round",
    )
    parser.add_argument(
        "--adaptive-tau-trees", action="store_true",
        help="Compute num_trees_tau from coverage formula based on cumulative n",
    )
    parser.add_argument(
        "--max-trees-tau", type=int, default=400,
        help="VRAM ceiling for adaptive tau tree count (default: 400)",
    )
    args = parser.parse_args()

    config = TargetingSimConfig(
        template_name=args.template,
        n_rounds=args.n_rounds,
        n_visitors_per_round=args.n_visitors,
        effect_scale=args.effect_scale,
        baseline_rate=args.baseline_rate,
        hte_scale=args.hte_scale,
        epsilon=args.epsilon,
        tree_depth=args.tree_depth,
        n_nuisance=args.n_nuisance,
        n_correlated=args.n_correlated,
        estimator=args.estimator,
        visitor_schedule="geometric" if args.geometric else "fixed",
        seed=args.seed,
        return_models=args.diagnostics,
        sbc_correction_path=args.sbc_correction,
        allocation_basis=args.allocation_basis,
        adaptive_tau_trees=args.adaptive_tau_trees,
        max_trees_tau=args.max_trees_tau,
    )

    # Output directory
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs") / f"{timestamp}_seq_targeting"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Header (to stderr so JSON on stdout is clean)
    schedule = (
        f"geometric (base {config.n_visitors_per_round:,d})"
        if config.visitor_schedule == "geometric"
        else f"fixed {config.n_visitors_per_round:,d}"
    )
    print(f"Sequential Targeting: {config.template_name}", file=sys.stderr)
    print(f"  estimator={config.estimator}  visitors={schedule}  rounds={config.n_rounds}", file=sys.stderr)
    print(f"  epsilon={config.epsilon}  depth={config.tree_depth}  seed={config.seed}", file=sys.stderr)
    print(f"  output: {run_dir}/", file=sys.stderr)
    print(file=sys.stderr)

    def log_fn(round_idx: int, msg: str) -> None:
        print(f"  [{round_idx + 1}/{config.n_rounds}] {msg}", file=sys.stderr)

    # --- Run simulation ---
    result = run_sequential_targeting(config, log_fn=log_fn)

    # --- Save config ---
    config_dict = dataclasses.asdict(config)
    (run_dir / "config.json").write_text(json.dumps(config_dict, indent=2) + "\n")

    # --- Save arrays (if requested) ---
    if args.save_arrays:
        for rr in result.rounds:
            rd = rr.round_data
            arrays: dict = {
                "tau_hat": rr.tau_hat,
                "true_tau": rd.true_tau,
                "X": rd.X,
                "Z": rd.Z,
                "Y_rev": rd.Y_rev,
                "propensities": rd.propensities,
                "rpv0": rd.rpv0,
                "rpv1": rd.rpv1,
            }
            if rd.cluster_ids is not None:
                arrays["cluster_ids"] = rd.cluster_ids
            npz_path = run_dir / f"round_{rr.metrics.round_idx}_arrays.npz"
            np.savez_compressed(npz_path, **arrays)
            print(f"  saved {npz_path.name} ({npz_path.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)

    # --- Build JSON summary ---
    summary = {
        "config": config_dict,
        "rounds": [build_round_summary(rr) for rr in result.rounds],
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n")

    # --- Print plain-text tables ---
    output_lines: list[str] = []

    # Main summary table
    output_lines.append(print_summary_table(result))

    # Per-round segment + cluster tables (last round only by default, all if verbose)
    for rr in result.rounds:
        output_lines.append(print_segment_table(rr))
        output_lines.append(print_segment_diagnostics(rr))
        output_lines.append(print_cluster_table(rr))
        if args.tree_rules:
            rules = export_text(
                rr.segments.tree,
                feature_names=rr.segments.feature_names,
                decimals=3,
            )
            output_lines.append(f"\n--- Round {rr.metrics.round_idx + 1} Tree Rules ---\n{rules}")

    report = "\n".join(output_lines)

    # Write to file and print
    report_path = run_dir / "report.txt"
    report_path.write_text(report + "\n")
    print(report)

    print(f"\nResults: {run_dir}/", file=sys.stderr)
    print(f"  summary.json  — machine-readable full summary", file=sys.stderr)
    print(f"  report.txt    — plain-text tables", file=sys.stderr)


if __name__ == "__main__":
    main()
