"""Post-hoc analysis of sequential targeting sweep results.

Reads sweep output (aggregate CSV + per-config summary JSONs), produces
plain-text tables + machine-readable JSON across six analysis sections.

Usage:
  python scripts/analyze_sweep.py runs/dgp_sweep_20260319_072728/
  python scripts/analyze_sweep.py runs/targeting_sweep_20260319_022933/ --sections calibration,regret
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Reusable formatting (same patterns as run_sequential_targeting.py)
# ---------------------------------------------------------------------------


def _fmt(val: float | None, decimals: int = 3) -> str:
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


def _safe_float(val: str | None) -> float | None:
    """Parse CSV value to float, returning None for empty/nan/inf."""
    if not val or val.strip() == "":
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def _mean_std(vals: list[float]) -> tuple[float, float]:
    """Mean and std, handling empty lists."""
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def _mean_std_str(vals: list[float], decimals: int = 3) -> str:
    """Format mean±std."""
    if not vals:
        return ""
    m, s = _mean_std(vals)
    return f"{m:.{decimals}f}±{s:.{decimals}f}"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_aggregate(sweep_dir: Path) -> list[dict]:
    """Load aggregate.csv, filtering out failed rows (total_seconds == -1)."""
    csv_path = sweep_dir / "aggregate.csv"
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found", file=sys.stderr)
        sys.exit(1)

    rows = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip failed runs
            ts = _safe_float(row.get("total_seconds", ""))
            if ts is not None and ts < 0:
                continue
            rows.append(row)
    return rows


def detect_sweep_type(rows: list[dict]) -> str:
    """DGP sweep has n_clusters column; fixed-template does not."""
    if rows and "n_clusters" in rows[0]:
        return "dgp"
    return "fixed"


def load_config_summary(sweep_dir: Path, config_id: int) -> dict | None:
    """Load per-config summary.json on demand."""
    p = sweep_dir / f"config_{config_id:04d}" / "summary.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def load_all_summaries(sweep_dir: Path, rows: list[dict]) -> dict[int, dict]:
    """Load all per-config summaries. Returns {config_id: summary_dict}."""
    summaries: dict[int, dict] = {}
    for row in rows:
        cid = int(row["config_id"])
        s = load_config_summary(sweep_dir, cid)
        if s is not None:
            summaries[cid] = s
    return summaries


def _extract_final_segments(summaries: dict[int, dict]) -> list[dict]:
    """Extract final-round segments from all configs, annotated with config_id."""
    segments = []
    for cid, summary in summaries.items():
        rounds = summary.get("rounds", [])
        if not rounds:
            continue
        final = rounds[-1]
        for seg in final.get("segments", []):
            seg_copy = dict(seg)
            seg_copy["config_id"] = cid
            segments.append(seg_copy)
    return segments



# ---------------------------------------------------------------------------
# Section 1: Overview
# ---------------------------------------------------------------------------


def _param_range(rows: list[dict], col: str) -> tuple[float, float, float]:
    """Min, median, max of a numeric column."""
    vals = [float(r[col]) for r in rows if r.get(col) and _safe_float(r[col]) is not None]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    return float(np.min(vals)), float(np.median(vals)), float(np.max(vals))


def section_overview(
    rows: list[dict], sweep_type: str, top_k: int,
) -> tuple[str, dict]:
    """Overview: config count, parameter ranges, metric summary, best/worst."""
    text_parts: list[str] = []
    json_out: dict = {}

    n = len(rows)
    json_out["n_configs"] = n
    json_out["sweep_type"] = sweep_type

    # Parameter ranges
    if sweep_type == "dgp":
        param_cols = [
            "n_clusters", "positive_fraction", "effect_contrast",
            "effect_scale", "baseline_rate", "hte_scale",
            "n_visitors_per_round", "n_rounds", "n_cumulative",
        ]
    else:
        param_cols = [
            "effect_scale", "baseline_rate", "hte_scale",
            "n_nuisance", "n_visitors_per_round", "n_rounds", "n_cumulative",
        ]

    param_ranges = {}
    range_rows = []
    for col in param_cols:
        lo, med, hi = _param_range(rows, col)
        param_ranges[col] = {"min": lo, "median": med, "max": hi}
        range_rows.append([col, _fmt(lo, 3), _fmt(med, 3), _fmt(hi, 3)])
    json_out["param_ranges"] = param_ranges
    text_parts.append(_table(
        ["Parameter", "Min", "Median", "Max"], range_rows,
        title=f"Overview ({n} configs, {sweep_type} sweep)",
    ))

    # Metric summary grouped by key dimension
    metric_cols = ["final_tpr", "final_fpr", "final_f1", "final_rank_corr", "final_oracle_gap"]

    if sweep_type == "dgp":
        # Group by true_positive_fraction buckets
        buckets = [(0, 0.4, "<40%"), (0.4, 0.6, "40-60%"), (0.6, 0.8, "60-80%"), (0.8, 1.01, ">80%")]
        group_col = "true_positive_fraction"
    else:
        # Group by template
        templates = sorted(set(r["template"] for r in rows))
        buckets = [(t, t, t) for t in templates]
        group_col = "template"

    metric_headers = ["Group", "n"] + [c.replace("final_", "") for c in metric_cols]
    metric_rows = []
    json_groups = {}

    for bucket in buckets:
        if sweep_type == "dgp":
            lo, hi, label = bucket
            subset = [r for r in rows if _safe_float(r.get(group_col, "")) is not None
                      and lo < float(r[group_col]) <= hi]
        else:
            label = bucket[0]
            subset = [r for r in rows if r.get("template") == label]

        if not subset:
            continue

        row_cells = [label, str(len(subset))]
        group_json = {"n": len(subset)}
        for mc in metric_cols:
            vals = [float(r[mc]) for r in subset if _safe_float(r.get(mc)) is not None]
            row_cells.append(_mean_std_str(vals))
            m, s = _mean_std(vals)
            group_json[mc.replace("final_", "")] = {"mean": round(m, 4), "std": round(s, 4), "n": len(vals)}
        metric_rows.append(row_cells)
        json_groups[label] = group_json

    json_out["metric_by_group"] = json_groups
    text_parts.append(_table(metric_headers, metric_rows, title="Metrics by Group"))

    # Correction ON vs OFF
    corr_on = [r for r in rows if r.get("correction", "").lower() in ("true", "1", "yes")]
    corr_off = [r for r in rows if r.get("correction", "").lower() in ("false", "0", "no")]

    corr_headers = ["Correction", "n", "TPR", "FPR", "F1", "oracle_gap"]
    corr_rows = []
    corr_json = {}
    for label, subset in [("ON", corr_on), ("OFF", corr_off)]:
        if not subset:
            continue
        tprs = [float(r["final_tpr"]) for r in subset if _safe_float(r.get("final_tpr")) is not None]
        fprs = [float(r["final_fpr"]) for r in subset if _safe_float(r.get("final_fpr")) is not None]
        f1s = [float(r["final_f1"]) for r in subset if _safe_float(r.get("final_f1")) is not None]
        gaps = [float(r["final_oracle_gap"]) for r in subset if _safe_float(r.get("final_oracle_gap")) is not None]
        corr_rows.append([
            label, str(len(subset)),
            _mean_std_str(tprs), _mean_std_str(fprs),
            _mean_std_str(f1s), _mean_std_str(gaps),
        ])
        corr_json[label] = {
            "n": len(subset),
            "tpr": {"mean": round(np.mean(tprs), 4), "std": round(np.std(tprs), 4)} if tprs else None,
            "fpr": {"mean": round(np.mean(fprs), 4), "std": round(np.std(fprs), 4)} if fprs else None,
            "f1": {"mean": round(np.mean(f1s), 4), "std": round(np.std(f1s), 4)} if f1s else None,
            "oracle_gap": {"mean": round(np.mean(gaps), 4), "std": round(np.std(gaps), 4)} if gaps else None,
        }
    json_out["correction_comparison"] = corr_json
    text_parts.append(_table(corr_headers, corr_rows, title="Correction ON vs OFF"))

    # Best/worst by oracle_gap and F1
    def _extremes(metric: str, ascending: bool) -> list[dict]:
        valid = [(r, float(r[metric])) for r in rows if _safe_float(r.get(metric)) is not None]
        valid.sort(key=lambda x: x[1], reverse=not ascending)
        return [
            {
                "config_id": int(r["config_id"]),
                metric: round(v, 4),
                "tpr": _safe_float(r.get("final_tpr")),
                "fpr": _safe_float(r.get("final_fpr")),
            }
            for r, v in valid[:top_k]
        ]

    best_gap = _extremes("final_oracle_gap", ascending=True)
    worst_gap = _extremes("final_oracle_gap", ascending=False)
    best_f1 = _extremes("final_f1", ascending=False)
    worst_f1 = _extremes("final_f1", ascending=True)

    json_out["best_oracle_gap"] = best_gap
    json_out["worst_oracle_gap"] = worst_gap
    json_out["best_f1"] = best_f1
    json_out["worst_f1"] = worst_f1

    extremes_headers = ["Rank", "Config", "Value", "TPR", "FPR"]
    for label, items, metric in [
        ("Best Oracle Gap (smallest)", best_gap, "final_oracle_gap"),
        ("Worst Oracle Gap (largest)", worst_gap, "final_oracle_gap"),
        ("Best F1", best_f1, "final_f1"),
        ("Worst F1", worst_f1, "final_f1"),
    ]:
        ext_rows = []
        for i, item in enumerate(items):
            ext_rows.append([
                str(i + 1),
                str(item["config_id"]),
                _fmt(item[metric], 4),
                _fmt(item.get("tpr"), 3),
                _fmt(item.get("fpr"), 3),
            ])
        text_parts.append(_table(extremes_headers, ext_rows, title=label))

    return "\n".join(text_parts), json_out


# ---------------------------------------------------------------------------
# Section 2: Calibration Across CATE Distribution
# ---------------------------------------------------------------------------


def section_calibration(
    summaries: dict[int, dict], top_k: int,
) -> tuple[str, dict]:
    """Bin segments by tau_true_mean quintile, assess targeting accuracy."""
    segments = _extract_final_segments(summaries)
    if not segments:
        return "No segments found for calibration analysis.", {}

    tau_trues = [s["tau_true_mean"] for s in segments]
    quintile_edges = np.percentile(tau_trues, [0, 20, 40, 60, 80, 100])

    headers = [
        "Bin", "tau_range", "n_seg",
        "correct%", "|err|", "CI_calib%", "mean_p_treat",
    ]
    rows = []
    json_bins = []

    for i in range(5):
        lo, hi = quintile_edges[i], quintile_edges[i + 1]
        if i == 4:
            bin_segs = [s for s in segments if lo <= s["tau_true_mean"] <= hi]
        else:
            bin_segs = [s for s in segments if lo <= s["tau_true_mean"] < hi]

        if not bin_segs:
            continue

        # Targeting accuracy: treat decision vs oracle
        n_correct = 0
        abs_errors = []
        ci_correct = 0
        ci_total = 0
        p_treats = []

        for s in bin_segs:
            tau_true = s["tau_true_mean"]
            p_treat = s["p_treat"]
            tau_hat = s["tau_hat_mean"]
            oracle_treat = tau_true > 0
            actual_treat = p_treat > 0.5
            if oracle_treat == actual_treat:
                n_correct += 1
            abs_errors.append(abs(tau_hat - tau_true))
            p_treats.append(p_treat)

            # CI calibration: does CI-excludes-zero match true sign?
            if "ci_excludes_zero" in s:
                ci_total += 1
                ci_excl = s["ci_excludes_zero"]
                true_nonzero = abs(tau_true) > 0.01  # small tolerance
                if ci_excl == true_nonzero:
                    ci_correct += 1

        n = len(bin_segs)
        correct_pct = n_correct / n * 100
        mean_err = float(np.mean(abs_errors))
        ci_pct = (ci_correct / ci_total * 100) if ci_total > 0 else float("nan")
        mean_p = float(np.mean(p_treats))

        label = f"Q{i + 1}"
        rows.append([
            label, f"[{lo:+.3f}, {hi:+.3f}]", str(n),
            _fmt(correct_pct, 1), _fmt(mean_err, 4),
            _fmt(ci_pct, 1), _fmt(mean_p, 3),
        ])
        json_bins.append({
            "quintile": i + 1,
            "tau_range": [round(lo, 4), round(hi, 4)],
            "n_segments": n,
            "correct_pct": round(correct_pct, 2),
            "mean_abs_error": round(mean_err, 5),
            "ci_calibration_pct": round(ci_pct, 2) if np.isfinite(ci_pct) else None,
            "mean_p_treat": round(mean_p, 4),
        })

    text = _table(headers, rows, title="Calibration by CATE Quintile (final-round segments)")
    return text, {"quintile_bins": json_bins}


# ---------------------------------------------------------------------------
# Section 3: Policy Tree Coarsening Analysis
# ---------------------------------------------------------------------------


def section_policy_vs_raw(
    summaries: dict[int, dict], top_k: int,
) -> tuple[str, dict]:
    """Bin segments by p_treat certainty, assess coarsening cost."""
    segments = _extract_final_segments(summaries)
    if not segments:
        return "No segments found for policy analysis.", {}

    bins_spec = [
        (0.0, 0.2, "0.0-0.2"),
        (0.2, 0.4, "0.2-0.4"),
        (0.4, 0.6, "0.4-0.6"),
        (0.6, 0.8, "0.6-0.8"),
        (0.8, 1.001, "0.8-1.0"),
    ]

    headers = ["p_treat_bin", "n_seg", "mean|τ|", "correct%", "mean_err", "mean_size"]
    rows = []
    json_bins = []

    for lo, hi, label in bins_spec:
        bin_segs = [s for s in segments if lo <= s["p_treat"] < hi]
        if not bin_segs:
            continue

        tau_abs = [abs(s["tau_true_mean"]) for s in bin_segs]
        errors = [abs(s["tau_hat_mean"] - s["tau_true_mean"]) for s in bin_segs]
        sizes = [s["size"] for s in bin_segs]

        n_correct = sum(
            1 for s in bin_segs
            if (s["tau_true_mean"] > 0) == (s["p_treat"] > 0.5)
        )
        correct_pct = n_correct / len(bin_segs) * 100

        rows.append([
            label, str(len(bin_segs)),
            _fmt(float(np.mean(tau_abs)), 4),
            _fmt(correct_pct, 1),
            _fmt(float(np.mean(errors)), 4),
            f"{int(np.mean(sizes)):,d}",
        ])
        json_bins.append({
            "p_treat_range": label,
            "n_segments": len(bin_segs),
            "mean_abs_tau": round(float(np.mean(tau_abs)), 5),
            "correct_pct": round(correct_pct, 2),
            "mean_abs_error": round(float(np.mean(errors)), 5),
            "mean_size": int(np.mean(sizes)),
        })

    text = _table(headers, rows, title="Policy Tree Coarsening (by p_treat certainty)")

    # n_segments vs accuracy tradeoff
    # Group configs by their n_segments count
    seg_count_map: dict[int, list[float]] = {}
    for _cid, summary in summaries.items():
        rounds = summary.get("rounds", [])
        if not rounds:
            continue
        final = rounds[-1]
        n_seg = len(final.get("segments", []))
        final_segs = final.get("segments", [])
        if not final_segs:
            continue
        n_correct = sum(
            1 for s in final_segs
            if (s["tau_true_mean"] > 0) == (s["p_treat"] > 0.5)
        )
        acc = n_correct / len(final_segs) * 100
        seg_count_map.setdefault(n_seg, []).append(acc)

    tradeoff_headers = ["n_segments", "n_configs", "mean_acc%", "std_acc%"]
    tradeoff_rows = []
    json_tradeoff = []
    for n_seg in sorted(seg_count_map):
        accs = seg_count_map[n_seg]
        tradeoff_rows.append([
            str(n_seg), str(len(accs)),
            _fmt(float(np.mean(accs)), 1), _fmt(float(np.std(accs)), 1),
        ])
        json_tradeoff.append({
            "n_segments": n_seg,
            "n_configs": len(accs),
            "mean_accuracy": round(float(np.mean(accs)), 2),
            "std_accuracy": round(float(np.std(accs)), 2),
        })

    text += "\n" + _table(tradeoff_headers, tradeoff_rows, title="Segments vs Accuracy Tradeoff")

    return text, {"p_treat_bins": json_bins, "segments_tradeoff": json_tradeoff}


# ---------------------------------------------------------------------------
# Section 4: Regret Decomposition
# ---------------------------------------------------------------------------


def section_regret(
    rows: list[dict], summaries: dict[int, dict], sweep_type: str, top_k: int,
) -> tuple[str, dict]:
    """Decompose regret into boundary error and estimation error."""
    segments = _extract_final_segments(summaries)
    if not segments:
        return "No segments found for regret analysis.", {}

    total_boundary = 0.0
    total_estimation = 0.0
    total_size = 0
    boundary_details = []
    estimation_details = []

    for s in segments:
        tau_true = s["tau_true_mean"]
        p_treat = s["p_treat"]
        size = s["size"]
        total_size += size

        oracle_treat = tau_true > 0
        actual_treat = p_treat > 0.5

        if oracle_treat != actual_treat:
            # Boundary error: tree decision disagrees with truth
            regret = abs(tau_true) * size
            total_boundary += regret
            boundary_details.append({
                "config_id": s["config_id"],
                "leaf": s["leaf"],
                "tau_true": tau_true,
                "p_treat": p_treat,
                "size": size,
                "regret": round(regret, 2),
            })
        else:
            # Estimation error: correct direction but suboptimal allocation
            p_oracle = 1.0 if oracle_treat else 0.0
            regret = abs(p_treat - p_oracle) * abs(tau_true) * size
            total_estimation += regret
            estimation_details.append({
                "config_id": s["config_id"],
                "leaf": s["leaf"],
                "tau_true": tau_true,
                "p_treat": p_treat,
                "p_oracle": p_oracle,
                "size": size,
                "regret": round(regret, 2),
            })

    total_regret = total_boundary + total_estimation
    boundary_frac = total_boundary / total_regret if total_regret > 0 else 0

    summary_rows = [
        ["Boundary error (wrong direction)", f"{total_boundary:,.0f}", f"{boundary_frac:.1%}"],
        ["Estimation error (suboptimal alloc)", f"{total_estimation:,.0f}", f"{1 - boundary_frac:.1%}"],
        ["Total", f"{total_regret:,.0f}", "100%"],
    ]
    text = _table(
        ["Component", "Weighted Regret", "Fraction"],
        summary_rows,
        title="Regret Decomposition (segment-level approximation)",
    )

    json_out: dict = {
        "total_boundary_regret": round(total_boundary, 2),
        "total_estimation_regret": round(total_estimation, 2),
        "total_regret": round(total_regret, 2),
        "boundary_fraction": round(boundary_frac, 4),
        "n_boundary_segments": len(boundary_details),
        "n_estimation_segments": len(estimation_details),
    }

    # Top-K worst boundary errors
    boundary_details.sort(key=lambda x: x["regret"], reverse=True)
    top_boundary = boundary_details[:top_k]
    json_out["top_boundary_errors"] = top_boundary

    bd_rows = [
        [str(d["config_id"]), str(d["leaf"]), _fmt(d["tau_true"], 4),
         _fmt(d["p_treat"], 3), f"{d['size']:,d}", f"{d['regret']:,.0f}"]
        for d in top_boundary
    ]
    text += "\n" + _table(
        ["Config", "Leaf", "τ_true", "p_treat", "Size", "Regret"],
        bd_rows,
        title=f"Top {top_k} Boundary Errors",
    )

    # Correction distortion: compare oracle_gap correction ON vs OFF
    corr_on = [r for r in rows if r.get("correction", "").lower() in ("true", "1", "yes")]
    corr_off = [r for r in rows if r.get("correction", "").lower() in ("false", "0", "no")]

    on_gaps = [float(r["final_oracle_gap"]) for r in corr_on if _safe_float(r.get("final_oracle_gap")) is not None]
    off_gaps = [float(r["final_oracle_gap"]) for r in corr_off if _safe_float(r.get("final_oracle_gap")) is not None]

    if on_gaps and off_gaps:
        distortion_rows = [
            ["ON", str(len(on_gaps)), _mean_std_str(on_gaps, 4)],
            ["OFF", str(len(off_gaps)), _mean_std_str(off_gaps, 4)],
        ]
        text += "\n" + _table(
            ["Correction", "n", "Oracle Gap (mean±std)"],
            distortion_rows,
            title="Correction Distortion",
        )
        json_out["correction_distortion"] = {
            "on": {"n": len(on_gaps), "mean": round(float(np.mean(on_gaps)), 4), "std": round(float(np.std(on_gaps)), 4)},
            "off": {"n": len(off_gaps), "mean": round(float(np.mean(off_gaps)), 4), "std": round(float(np.std(off_gaps)), 4)},
        }

    return text, json_out


# ---------------------------------------------------------------------------
# Section 5: Loss Curves
# ---------------------------------------------------------------------------


def _bucket_analysis(
    rows: list[dict],
    bucket_col: str,
    edges: list[float],
    labels: list[str],
    metric_cols: list[str],
) -> tuple[str, list[dict]]:
    """Generic bucketed metric analysis."""
    headers = ["Bucket", "n"] + [c.replace("final_", "") for c in metric_cols]
    table_rows = []
    json_buckets = []

    for i, label in enumerate(labels):
        lo, hi = edges[i], edges[i + 1]
        subset = [
            r for r in rows
            if _safe_float(r.get(bucket_col)) is not None
            and lo <= float(r[bucket_col]) < hi
        ]
        # Include right edge in last bucket
        if i == len(labels) - 1:
            subset += [
                r for r in rows
                if _safe_float(r.get(bucket_col)) is not None
                and float(r[bucket_col]) == hi
                and r not in subset
            ]

        if not subset:
            continue

        row_cells = [label, str(len(subset))]
        bucket_json: dict = {"label": label, "n": len(subset)}
        for mc in metric_cols:
            vals = [float(r[mc]) for r in subset if _safe_float(r.get(mc)) is not None]
            row_cells.append(_mean_std_str(vals))
            m, s = _mean_std(vals)
            bucket_json[mc.replace("final_", "")] = {"mean": round(m, 4), "std": round(s, 4)}
        table_rows.append(row_cells)
        json_buckets.append(bucket_json)

    table_text = _table(headers, table_rows, title=f"Loss by {bucket_col}")
    return table_text, json_buckets


def _categorical_analysis(
    rows: list[dict],
    cat_col: str,
    metric_cols: list[str],
) -> tuple[str, list[dict]]:
    """Bucketed analysis for categorical column."""
    categories = sorted(set(r[cat_col] for r in rows if r.get(cat_col)))
    headers = ["Category", "n"] + [c.replace("final_", "") for c in metric_cols]
    table_rows = []
    json_cats = []

    for cat in categories:
        subset = [r for r in rows if r.get(cat_col) == cat]
        if not subset:
            continue

        row_cells = [str(cat), str(len(subset))]
        cat_json: dict = {"category": cat, "n": len(subset)}
        for mc in metric_cols:
            vals = [float(r[mc]) for r in subset if _safe_float(r.get(mc)) is not None]
            row_cells.append(_mean_std_str(vals))
            m, s = _mean_std(vals)
            cat_json[mc.replace("final_", "")] = {"mean": round(m, 4), "std": round(s, 4)}
        table_rows.append(row_cells)
        json_cats.append(cat_json)

    table_text = _table(headers, table_rows, title=f"Loss by {cat_col}")
    return table_text, json_cats


def section_loss_curves(
    rows: list[dict], sweep_type: str, top_k: int,
) -> tuple[str, dict]:
    """Loss curves across key dimensions."""
    metric_cols = ["final_tpr", "final_fpr", "final_f1", "final_rank_corr", "final_oracle_gap"]

    text_parts = []
    json_out: dict = {}

    # n_cumulative buckets
    cums = [float(r["n_cumulative"]) for r in rows if r.get("n_cumulative")]
    if cums:
        lo, hi = min(cums), max(cums)
        edges = list(np.linspace(lo, hi, 6))
        labels = [f"{int(edges[i]/1000)}k-{int(edges[i+1]/1000)}k" for i in range(5)]
        t, j = _bucket_analysis(rows, "n_cumulative", edges, labels, metric_cols)
        text_parts.append(t)
        json_out["by_n_cumulative"] = j

    # effect_scale buckets
    effs = [float(r["effect_scale"]) for r in rows if _safe_float(r.get("effect_scale")) is not None]
    if effs:
        edges = [0.0, 0.5, 1.0, 1.5, 2.0, max(effs) + 0.01]
        labels = ["0-0.5", "0.5-1.0", "1.0-1.5", "1.5-2.0", f"2.0+"]
        t, j = _bucket_analysis(rows, "effect_scale", edges, labels, metric_cols)
        text_parts.append(t)
        json_out["by_effect_scale"] = j

    # DGP-specific: true_positive_fraction and n_clusters
    if sweep_type == "dgp":
        tpfs = [float(r["true_positive_fraction"]) for r in rows if _safe_float(r.get("true_positive_fraction")) is not None]
        if tpfs:
            edges = [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]
            labels = ["<30%", "30-50%", "50-70%", "70-90%", ">90%"]
            t, j = _bucket_analysis(rows, "true_positive_fraction", edges, labels, metric_cols)
            text_parts.append(t)
            json_out["by_true_positive_fraction"] = j

        t, j = _categorical_analysis(rows, "n_clusters", metric_cols)
        text_parts.append(t)
        json_out["by_n_clusters"] = j

    # Fixed-sweep-specific: template
    if sweep_type == "fixed":
        t, j = _categorical_analysis(rows, "template", metric_cols)
        text_parts.append(t)
        json_out["by_template"] = j

    # Correction on/off
    t, j = _categorical_analysis(rows, "correction", metric_cols)
    text_parts.append(t)
    json_out["by_correction"] = j

    return "\n".join(text_parts), json_out


# ---------------------------------------------------------------------------
# Section 6: Flywheel Dynamics
# ---------------------------------------------------------------------------


def section_flywheel(
    summaries: dict[int, dict], top_k: int,
) -> tuple[str, dict]:
    """Flywheel convergence, oscillation, per-round trajectory."""
    text_parts = []
    json_out: dict = {}

    # Per-round trajectory
    round_data: dict[int, dict[str, list[float]]] = {}  # round_idx -> {metric: [values]}

    # Per-config convergence/oscillation
    convergence_rounds = []  # rounds to 50% of gap reduction
    max_oscillations = []  # (config_id, max gap increase round-over-round)

    for cid, summary in summaries.items():
        rounds = summary.get("rounds", [])
        if not rounds:
            continue

        # Collect per-round metrics
        gaps = []
        for rd in rounds:
            ridx = rd["round"] - 1
            if ridx not in round_data:
                round_data[ridx] = {"tpr": [], "fpr": [], "oracle_gap": [], "rank_corr": []}

            if rd.get("tpr") is not None:
                round_data[ridx]["tpr"].append(rd["tpr"])
            if rd.get("fpr") is not None:
                round_data[ridx]["fpr"].append(rd["fpr"])
            if rd.get("oracle_gap") is not None:
                round_data[ridx]["oracle_gap"].append(rd["oracle_gap"])
                gaps.append(rd["oracle_gap"])
            if rd.get("rank_corr") is not None:
                round_data[ridx]["rank_corr"].append(rd["rank_corr"])

        # Convergence: rounds until gap < 50% of round-1 gap
        if len(gaps) >= 2 and gaps[0] > 0:
            threshold = gaps[0] * 0.5
            conv_round = None
            for i, g in enumerate(gaps[1:], 1):
                if g <= threshold:
                    conv_round = i + 1  # 1-indexed
                    break
            if conv_round is not None:
                convergence_rounds.append(conv_round)

        # Oscillation: max round-over-round gap increase
        if len(gaps) >= 2:
            max_increase = 0.0
            for i in range(1, len(gaps)):
                increase = gaps[i] - gaps[i - 1]
                if increase > max_increase:
                    max_increase = increase
            max_oscillations.append((cid, max_increase))

    # Per-round trajectory table
    traj_headers = ["Round", "n_configs", "TPR", "FPR", "oracle_gap", "rank_corr"]
    traj_rows = []
    json_trajectory = []

    for ridx in sorted(round_data):
        rd = round_data[ridx]
        n = max(len(v) for v in rd.values()) if rd else 0
        traj_rows.append([
            str(ridx + 1), str(n),
            _mean_std_str(rd["tpr"]),
            _mean_std_str(rd["fpr"]),
            _mean_std_str(rd["oracle_gap"], 4),
            _mean_std_str(rd["rank_corr"]),
        ])
        json_entry: dict = {"round": ridx + 1, "n_configs": n}
        for metric in ("tpr", "fpr", "oracle_gap", "rank_corr"):
            vals = rd[metric]
            if vals:
                json_entry[metric] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        json_trajectory.append(json_entry)

    json_out["per_round_trajectory"] = json_trajectory
    text_parts.append(_table(traj_headers, traj_rows, title="Per-Round Trajectory (mean±std across configs)"))

    # Convergence speed
    if convergence_rounds:
        mean_conv = float(np.mean(convergence_rounds))
        med_conv = float(np.median(convergence_rounds))
        json_out["convergence"] = {
            "n_converged": len(convergence_rounds),
            "n_total": len(summaries),
            "mean_rounds": round(mean_conv, 2),
            "median_rounds": round(med_conv, 1),
        }
        text_parts.append(
            f"\nConvergence (gap < 50% of round 1): "
            f"{len(convergence_rounds)}/{len(summaries)} configs converged, "
            f"mean {mean_conv:.1f} rounds, median {med_conv:.0f} rounds"
        )
    else:
        json_out["convergence"] = {"n_converged": 0, "n_total": len(summaries)}
        text_parts.append("\nConvergence: no configs reached 50% gap reduction")

    # Worst oscillators
    max_oscillations.sort(key=lambda x: x[1], reverse=True)
    worst = max_oscillations[:top_k]
    json_out["worst_oscillators"] = [
        {"config_id": cid, "max_gap_increase": round(inc, 4)}
        for cid, inc in worst
    ]

    osc_rows = [
        [str(cid), _fmt(inc, 4)]
        for cid, inc in worst
    ]
    text_parts.append(_table(
        ["Config", "Max Gap Increase"],
        osc_rows,
        title=f"Top {top_k} Worst Oscillators (largest round-over-round gap increase)",
    ))

    return "\n".join(text_parts), json_out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALL_SECTIONS = ["overview", "calibration", "policy_vs_raw", "regret", "loss_curves", "flywheel"]

# Sections that only need aggregate.csv (no per-config JSON loading)
CSV_ONLY_SECTIONS = {"overview", "loss_curves"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze sequential targeting sweep results")
    parser.add_argument("sweep_dir", type=Path, help="Sweep output directory")
    parser.add_argument(
        "--sections", type=str, default=",".join(ALL_SECTIONS),
        help=f"Comma-separated sections to generate (default: all). Options: {', '.join(ALL_SECTIONS)}",
    )
    parser.add_argument("--json-out", type=str, default="", help="JSON output path (default: sweep_dir/analysis.json)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of extremes to show (default: 5)")
    args = parser.parse_args()

    sweep_dir = args.sweep_dir
    if not sweep_dir.is_dir():
        print(f"ERROR: {sweep_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    sections = [s.strip() for s in args.sections.split(",")]
    for s in sections:
        if s not in ALL_SECTIONS:
            print(f"ERROR: unknown section '{s}'. Options: {', '.join(ALL_SECTIONS)}", file=sys.stderr)
            sys.exit(1)

    json_path = Path(args.json_out) if args.json_out else sweep_dir / "analysis.json"
    top_k = args.top_k

    # Load aggregate CSV
    rows = load_aggregate(sweep_dir)
    sweep_type = detect_sweep_type(rows)
    print(f"Loaded {len(rows)} configs ({sweep_type} sweep) from {sweep_dir}", file=sys.stderr)

    # Lazy-load summaries only if needed
    needs_summaries = any(s not in CSV_ONLY_SECTIONS for s in sections)
    summaries: dict[int, dict] = {}
    if needs_summaries:
        print("Loading per-config summaries...", file=sys.stderr)
        summaries = load_all_summaries(sweep_dir, rows)
        print(f"  loaded {len(summaries)} summaries", file=sys.stderr)

    # Run sections
    text_parts: list[str] = []
    json_out: dict = {}

    for section in sections:
        print(f"  [{section}]", file=sys.stderr)

        if section == "overview":
            t, j = section_overview(rows, sweep_type, top_k)
        elif section == "calibration":
            t, j = section_calibration(summaries, top_k)
        elif section == "policy_vs_raw":
            t, j = section_policy_vs_raw(summaries, top_k)
        elif section == "regret":
            t, j = section_regret(rows, summaries, sweep_type, top_k)
        elif section == "loss_curves":
            t, j = section_loss_curves(rows, sweep_type, top_k)
        elif section == "flywheel":
            t, j = section_flywheel(summaries, top_k)
        else:
            continue

        text_parts.append(t)
        json_out[section] = j

    # Write outputs
    text_path = sweep_dir / "analysis.txt"
    report = "\n\n".join(text_parts) + "\n"
    text_path.write_text(report)

    json_path.write_text(json.dumps(json_out, indent=2, default=str) + "\n")

    print(f"\nOutput:", file=sys.stderr)
    print(f"  {text_path}", file=sys.stderr)
    print(f"  {json_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
