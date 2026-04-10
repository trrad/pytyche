"""Fit isotonic SBC corrections from calibration sweep output.

Reads aggregate.csv from a calibration sweep, fits two isotonic regressions:
  1. Coverage correction R_cov: nominal → actual coverage
  2. P(τ>0) correction R_ptau: predicted P(τ>0) → actual fraction positive

Saves step functions as JSON for use in sequential targeting. Produces
terminal diagnostic plots.

Usage:
  python scripts/fit_sbc_correction.py runs/cal_sweep_20260310_120000/
  python scripts/fit_sbc_correction.py runs/cal_sweep_20260310_120000/ --output-dir corrections/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import plotext as plt
from sklearn.isotonic import IsotonicRegression


# ---------------------------------------------------------------------------
# Coverage correction
# ---------------------------------------------------------------------------

COVERAGE_LEVELS = (0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995)


# Handle fractional percentages: 97.5% → "975", 99% → "99"
def _level_suffix(lvl: float) -> str:
    pct = lvl * 100
    return str(int(pct)) if pct == int(pct) else str(pct).replace(".", "")


COVERAGE_COLUMNS = [f"coverage_{_level_suffix(lvl)}" for lvl in COVERAGE_LEVELS]
# Sweep aggregates may prefix with "metrics."
COVERAGE_COLUMNS_PREFIXED = [f"metrics.coverage_{_level_suffix(lvl)}" for lvl in COVERAGE_LEVELS]


def fit_coverage_correction(
    rows: list[dict[str, str]],
) -> tuple[IsotonicRegression, list[float], list[float]]:
    """Stack coverage columns across all fits, fit isotonic regression.

    Returns (fitted model, nominal values, actual values) for plotting.
    """
    nominals: list[float] = []
    actuals: list[float] = []

    for row in rows:
        for lvl, col, col_pfx in zip(COVERAGE_LEVELS, COVERAGE_COLUMNS, COVERAGE_COLUMNS_PREFIXED):
            val = row.get(col, "") or row.get(col_pfx, "")
            if val == "" or val is None:
                continue
            actual = float(val)
            if np.isnan(actual):
                continue
            nominals.append(lvl)
            actuals.append(actual)

    nom_arr = np.array(nominals)
    act_arr = np.array(actuals)

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    iso.fit(nom_arr, act_arr)

    return iso, nominals, actuals


# ---------------------------------------------------------------------------
# P(τ>0) correction
# ---------------------------------------------------------------------------


def fit_ptau_correction(
    rows: list[dict[str, str]],
) -> tuple[IsotonicRegression, list[float], list[float]]:
    """Stack ptau_bin columns across all fits, fit isotonic regression.

    Returns (fitted model, predicted values, actual values) for plotting.
    """
    predicted: list[float] = []
    actual: list[float] = []

    for row in rows:
        for k in range(10):
            pred_val = row.get(f"ptau_bin{k}_predicted", "") or row.get(f"metrics.ptau_bin{k}_predicted", "")
            act_val = row.get(f"ptau_bin{k}_actual", "") or row.get(f"metrics.ptau_bin{k}_actual", "")
            if pred_val == "" or act_val == "" or pred_val is None or act_val is None:
                continue
            p = float(pred_val)
            a = float(act_val)
            if np.isnan(p) or np.isnan(a):
                continue
            predicted.append(p)
            actual.append(a)

    pred_arr = np.array(predicted)
    act_arr = np.array(actual)

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    iso.fit(pred_arr, act_arr)

    return iso, predicted, actual


# ---------------------------------------------------------------------------
# Segment-level corrections
# ---------------------------------------------------------------------------


SEG_COVERAGE_COLUMNS = [f"seg.seg_coverage_{_level_suffix(lvl)}" for lvl in COVERAGE_LEVELS]


def fit_segment_coverage_correction(
    rows: list[dict[str, str]],
) -> tuple[IsotonicRegression, list[float], list[float]] | None:
    """Fit segment-mean coverage correction from calibration_sweep_v2 output."""
    nominals: list[float] = []
    actuals: list[float] = []

    for row in rows:
        for lvl in COVERAGE_LEVELS:
            sfx = _level_suffix(lvl)
            val = row.get(f"seg.seg_coverage_{sfx}", "")
            if val == "" or val is None:
                continue
            actual = float(val)
            if np.isnan(actual):
                continue
            nominals.append(lvl)
            actuals.append(actual)

    if len(nominals) < 10:
        return None

    nom_arr = np.array(nominals)
    act_arr = np.array(actuals)

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    iso.fit(nom_arr, act_arr)

    return iso, nominals, actuals


def fit_segment_ptau_correction(
    rows: list[dict[str, str]],
) -> tuple[IsotonicRegression, list[float], list[float]] | None:
    """Fit segment-mean P(τ>0) correction from calibration_sweep_v2 output."""
    predicted: list[float] = []
    actual: list[float] = []

    for row in rows:
        for k in range(10):
            pred_val = row.get(f"seg.seg_ptau_bin{k}_predicted", "")
            act_val = row.get(f"seg.seg_ptau_bin{k}_actual", "")
            if pred_val == "" or act_val == "" or pred_val is None or act_val is None:
                continue
            p = float(pred_val)
            a = float(act_val)
            if np.isnan(p) or np.isnan(a):
                continue
            predicted.append(p)
            actual.append(a)

    if len(predicted) < 10:
        return None

    pred_arr = np.array(predicted)
    act_arr = np.array(actual)

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    iso.fit(pred_arr, act_arr)

    return iso, predicted, actual


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def isotonic_to_dict(iso: IsotonicRegression) -> dict:
    """Serialize isotonic step function to JSON-safe dict.

    The isotonic regression is fully defined by its X/Y breakpoints.
    For prediction: np.interp(x, x_thresholds, y_values, left=y[0], right=y[-1]).
    """
    return {
        "x_thresholds": iso.X_thresholds_.tolist(),
        "y_values": iso.y_thresholds_.tolist(),
    }


def predict_from_dict(correction: dict, x: np.ndarray) -> np.ndarray:
    """Apply a serialized isotonic correction."""
    return np.interp(
        x,
        correction["x_thresholds"],
        correction["y_values"],
    )


def invert_correction(correction: dict, desired_actual: float | np.ndarray) -> np.ndarray:
    """Invert a coverage correction: given desired actual level, find nominal to request.

    The correction maps nominal → actual (e.g., nominal 0.95 → actual 0.76).
    The inverse maps desired actual → nominal (e.g., desired 0.90 actual → request nominal ~0.99).

    Uses the isotonic step function with x↔y swapped. Since the isotonic is
    monotone increasing, the inverse is well-defined (modulo flat regions where
    we take the midpoint).
    """
    x_thresh = np.asarray(correction["x_thresholds"])
    y_vals = np.asarray(correction["y_values"])

    # Swap axes: now maps actual → nominal
    # np.interp requires strictly increasing xp, so deduplicate flat y regions
    _, unique_idx = np.unique(y_vals, return_index=True)
    y_unique = y_vals[unique_idx]
    x_unique = x_thresh[unique_idx]

    result = np.interp(
        np.atleast_1d(desired_actual),
        y_unique,
        x_unique,
    )
    return np.clip(result, 0.01, 0.999)


# ---------------------------------------------------------------------------
# Miscalibration area
# ---------------------------------------------------------------------------


def miscalibration_area(x: np.ndarray, y: np.ndarray) -> float:
    """Area between calibration curve and identity line.

    Uses trapezoidal integration on the (x, |y - x|) curve.
    """
    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]
    return float(np.trapezoid(np.abs(y_sorted - x_sorted), x_sorted))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

W = 56
H = 14


def plot_correction(
    name: str,
    raw_x: list[float],
    raw_y: list[float],
    iso: IsotonicRegression,
) -> str:
    """Terminal plot: raw points, isotonic fit, identity line."""
    # Evaluate isotonic on a fine grid
    grid = np.linspace(0, 1, 50)
    fitted = iso.predict(grid)

    plt.clf()
    plt.theme("pro")
    plt.scatter(raw_x, raw_y, label="raw", marker="dot")
    plt.plot(grid.tolist(), fitted.tolist(), label="isotonic")
    plt.plot([0, 1], [0, 1], label="ideal")
    plt.title(f"{name}: Raw vs Isotonic Correction")
    plt.xlabel("nominal / predicted")
    plt.ylabel("actual")
    plt.plotsize(W, H)
    return plt.build()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    import csv

    parser = argparse.ArgumentParser(
        description="Fit isotonic SBC corrections from sweep output",
    )
    parser.add_argument(
        "sweep_dir", type=str,
        help="Path to calibration sweep output directory (contains aggregate.csv)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="",
        help="Output directory for corrections (default: <sweep_dir>/corrections/)",
    )
    args = parser.parse_args()

    sweep_dir = Path(args.sweep_dir)
    csv_path = sweep_dir / "aggregate.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"No aggregate.csv found at {csv_path}")

    output_dir = Path(args.output_dir) if args.output_dir else sweep_dir / "corrections"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load CSV
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    print(f"Loaded {len(rows)} rows from {csv_path}")

    plots: list[str] = []

    # --- Coverage correction ---
    print("\n=== Coverage Correction (R_cov) ===")
    iso_cov, cov_nominal, cov_actual = fit_coverage_correction(rows)
    cov_dict = isotonic_to_dict(iso_cov)

    # Miscalibration before/after
    nom_arr = np.array(cov_nominal)
    act_arr = np.array(cov_actual)
    area_before = miscalibration_area(nom_arr, act_arr)
    corrected = iso_cov.predict(nom_arr)
    area_after = miscalibration_area(nom_arr, corrected)
    print(f"  Data points: {len(cov_nominal)}")
    print(f"  Miscalibration area: {area_before:.4f} → {area_after:.4f}")
    print(f"  Step function: {len(cov_dict['x_thresholds'])} breakpoints")

    cov_json_path = output_dir / "coverage_correction.json"
    cov_json_path.write_text(json.dumps(cov_dict, indent=2) + "\n")
    print(f"  Saved: {cov_json_path}")

    plots.append(plot_correction("Coverage", cov_nominal, cov_actual, iso_cov))

    # --- P(τ>0) correction ---
    print("\n=== P(τ>0) Correction (R_ptau) ===")
    iso_ptau, ptau_pred, ptau_actual = fit_ptau_correction(rows)
    ptau_dict = isotonic_to_dict(iso_ptau)

    pred_arr = np.array(ptau_pred)
    act_arr_p = np.array(ptau_actual)
    area_before_p = miscalibration_area(pred_arr, act_arr_p)
    corrected_p = iso_ptau.predict(pred_arr)
    area_after_p = miscalibration_area(pred_arr, corrected_p)
    print(f"  Data points: {len(ptau_pred)}")
    print(f"  Miscalibration area: {area_before_p:.4f} → {area_after_p:.4f}")
    print(f"  Step function: {len(ptau_dict['x_thresholds'])} breakpoints")

    ptau_json_path = output_dir / "ptau_correction.json"
    ptau_json_path.write_text(json.dumps(ptau_dict, indent=2) + "\n")
    print(f"  Saved: {ptau_json_path}")

    plots.append(plot_correction("P(τ>0)", ptau_pred, ptau_actual, iso_ptau))

    # --- Segment-level corrections (if data available) ---
    seg_cov_result = fit_segment_coverage_correction(rows)
    if seg_cov_result is not None:
        iso_seg_cov, seg_cov_nominal, seg_cov_actual = seg_cov_result
        seg_cov_dict = isotonic_to_dict(iso_seg_cov)

        print("\n=== Segment Coverage Correction (R_seg_cov) ===")
        print(f"  Data points: {len(seg_cov_nominal)}")
        seg_nom_arr = np.array(seg_cov_nominal)
        seg_act_arr = np.array(seg_cov_actual)
        area_seg = miscalibration_area(seg_nom_arr, seg_act_arr)
        print(f"  Miscalibration area: {area_seg:.4f}")
        print(f"  Step function: {len(seg_cov_dict['x_thresholds'])} breakpoints")

        seg_cov_json = output_dir / "segment_coverage_correction.json"
        seg_cov_json.write_text(json.dumps(seg_cov_dict, indent=2) + "\n")
        print(f"  Saved: {seg_cov_json}")
        plots.append(plot_correction("Seg Coverage", seg_cov_nominal, seg_cov_actual, iso_seg_cov))
    else:
        print("\n  (No segment coverage data found — skipping)")

    seg_ptau_result = fit_segment_ptau_correction(rows)
    if seg_ptau_result is not None:
        iso_seg_ptau, seg_ptau_pred, seg_ptau_actual = seg_ptau_result
        seg_ptau_dict = isotonic_to_dict(iso_seg_ptau)

        print("\n=== Segment P(τ>0) Correction (R_seg_ptau) ===")
        print(f"  Data points: {len(seg_ptau_pred)}")
        seg_pred_arr = np.array(seg_ptau_pred)
        seg_act_arr_p = np.array(seg_ptau_actual)
        area_seg_p = miscalibration_area(seg_pred_arr, seg_act_arr_p)
        print(f"  Miscalibration area: {area_seg_p:.4f}")
        print(f"  Step function: {len(seg_ptau_dict['x_thresholds'])} breakpoints")

        seg_ptau_json = output_dir / "segment_ptau_correction.json"
        seg_ptau_json.write_text(json.dumps(seg_ptau_dict, indent=2) + "\n")
        print(f"  Saved: {seg_ptau_json}")
        plots.append(plot_correction("Seg P(τ>0)", seg_ptau_pred, seg_ptau_actual, iso_seg_ptau))
    else:
        print("\n  (No segment P(τ>0) data found — skipping)")

    # --- Save diagnostic plots ---
    plot_path = output_dir / "sbc_diagnostic_plots.ans"
    plot_path.write_text("\n\n".join(plots) + "\n")
    print(f"\nPlots: {plot_path}")

    # Print plots to terminal
    for p in plots:
        print(p)

    print(f"\nCorrections saved to {output_dir}/")


if __name__ == "__main__":
    main()
