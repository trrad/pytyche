"""Layered calibration evaluation harness.

Reads:
- A train sweep's fitted corrections directory (produced by
  ``scripts/fit_sbc_correction.py``, see task A.6 / 2.6 + the spec
  Requirement "Two-layer correction artifact contract").
- A test sweep directory whose per-config subdirs each contain
  ``rpv_cate_samples.npy`` (posterior CATE draws, shape ``(n, S)``) and
  ``true_cate.npy`` (per-test-point true CATE, shape ``(n,)``). The test
  sweep MUST have been run with ``--save-samples`` (see Z.13); evaluation
  hard-fails with a clear ``FileNotFoundError`` naming the missing file if
  either is absent — no fallback, no re-derivation from ``summary.json``
  quantiles (per CLAUDE.md "one correct path").

For each test config and each desired coverage level it applies
:func:`pytyche.calibrate.layered.apply_layered_calibration` to get the
calibrated intervals, then computes:

- achieved coverage (fraction of test points with ``lower <= true <= upper``),
- mean interval width,
- baseline naive achieved coverage (no correction — naive
  ``np.quantile`` at the desired tails on the raw posterior draws).

Aggregates across configs (median + 5th/95th percentile of achieved-actual)
and emits:

- ``summary.json`` (per-desired aggregates — keyed by desired level string,
  shape consumed by task 4.6's decision-rule classifier).
- ``summary.csv`` (long-format rows ``config_id, desired, method, achieved,
  width, baseline_achieved``).
- ``desired_vs_achieved.png`` (calibration plot: identity line + median
  calibrated curve + median baseline curve + per-config scatter).
- ``per_config.png`` (one panel per config, when ``n_configs <= 16``).

Stdout: tidy table summarizing the decision-rule statistic.

Per task 4.5: this script produces artifacts only; the green/yellow/red
classification is task 4.6's responsibility and reads ``summary.json``.

Invocation (DVC pipeline):

.. code-block:: bash

    dvc repro evaluate_layered

Direct invocation:

.. code-block:: bash

    python scripts/evaluate_layered_calibration.py \\
        --train-corrections runs/<train>/corrections \\
        --test-sweep runs/<test> \\
        --output runs/<test>/evaluation \\
        [--desired-levels 0.50,0.80,0.90,0.95,0.99,0.995,0.999]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")  # headless backend — must precede pyplot import.
import matplotlib.pyplot as plt  # noqa: E402  (after matplotlib.use)
import numpy as np  # noqa: E402

from pytyche.calibrate.layered import (  # noqa: E402
    LayeredCalibrationCorrection,
    apply_layered_calibration,
)


# Default desired levels match the pilot's pre-registered set
# (tasks.md 4.5 / 4.6 — also declared in params.yaml under evaluate.desired_levels).
_DEFAULT_DESIRED_LEVELS = (0.50, 0.80, 0.90, 0.95, 0.99, 0.995, 0.999)

# When the test sweep has more than this many configs, the per-config grid
# panel grows visually unhelpful (>4x4 panels gets cramped) and slows the
# evaluation noticeably. The aggregate plot still captures the per-config
# spread via the scatter overlay.
_PER_CONFIG_GRID_MAX = 16


def _parse_desired_levels(raw: str) -> tuple[float, ...]:
    """Parse a comma-separated list of desired-coverage floats.

    Each value must satisfy ``0 < x < 1`` (matching
    :func:`apply_layered_calibration`'s contract).
    """
    levels = tuple(float(piece.strip()) for piece in raw.split(",") if piece.strip())
    if not levels:
        raise argparse.ArgumentTypeError(
            "--desired-levels must contain at least one comma-separated float."
        )
    for level in levels:
        if not (0.0 < level < 1.0):
            raise argparse.ArgumentTypeError(
                f"--desired-levels entry {level} must lie in the open "
                f"interval (0, 1)."
            )
    return levels


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a fitted layered calibration on a held-out test SBC "
            "sweep. Emits summary.json/csv + matplotlib calibration plots."
        ),
    )
    parser.add_argument(
        "--train-corrections",
        type=Path,
        required=True,
        help=(
            "Path to runs/<train>/corrections/ — must contain "
            "coverage_correction.json and scale_family_correction.json."
        ),
    )
    parser.add_argument(
        "--test-sweep",
        type=Path,
        required=True,
        help=(
            "Path to runs/<test>/ — must contain config_NNNN/ subdirs each "
            "with rpv_cate_samples.npy and true_cate.npy."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for summary.json / summary.csv / plots.",
    )
    parser.add_argument(
        "--desired-levels",
        type=_parse_desired_levels,
        default=_DEFAULT_DESIRED_LEVELS,
        help=(
            "Comma-separated desired coverage levels (each in (0,1)). "
            "Default: %(default)s."
        ),
    )
    return parser


def _discover_config_dirs(test_sweep: Path) -> list[Path]:
    """Return sorted list of ``config_NNNN`` subdirs under ``test_sweep``.

    Hard-fails (``FileNotFoundError``) if no config dirs are found — that
    indicates the caller pointed at the wrong directory.
    """
    config_dirs = sorted(
        p for p in test_sweep.iterdir() if p.is_dir() and p.name.startswith("config_")
    )
    if not config_dirs:
        raise FileNotFoundError(
            f"No config_NNNN/ subdirectories found under {test_sweep}. "
            f"Expected the test sweep root containing per-fit dirs."
        )
    return config_dirs


def _load_config_arrays(config_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load (rpv_cate_samples, true_cate) for one config dir.

    Hard-fails with a ``FileNotFoundError`` naming the missing file if
    either ``.npy`` is absent. No fallback to ``summary.json`` quantiles —
    per CLAUDE.md "one correct path, no fallback chain" and the explicit
    constraint in task 4.5.
    """
    samples_path = config_dir / "rpv_cate_samples.npy"
    truth_path = config_dir / "true_cate.npy"
    if not samples_path.exists():
        raise FileNotFoundError(
            f"Missing rpv_cate_samples.npy for {config_dir.name}: "
            f"{samples_path}. The test sweep must be run with --save-samples "
            f"(see Z.13)."
        )
    if not truth_path.exists():
        raise FileNotFoundError(
            f"Missing true_cate.npy for {config_dir.name}: {truth_path}."
        )
    samples = np.load(samples_path)
    true_cates = np.load(truth_path)
    if samples.ndim != 2:
        raise ValueError(
            f"{samples_path} has shape {samples.shape}; expected 2D "
            f"(n_test_points, n_samples)."
        )
    if true_cates.ndim != 1:
        raise ValueError(
            f"{truth_path} has shape {true_cates.shape}; expected 1D "
            f"(n_test_points,)."
        )
    if samples.shape[0] != true_cates.shape[0]:
        raise ValueError(
            f"Mismatched n_test_points between {samples_path} (n={samples.shape[0]}) "
            f"and {truth_path} (n={true_cates.shape[0]})."
        )
    return samples, true_cates


def _baseline_interval(
    samples: np.ndarray, desired: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the naive (no-correction) symmetric quantile interval.

    Used to show the "before calibration" reference curve on the plots and
    in summary.csv / summary.json.
    """
    tail = (1.0 - desired) / 2.0
    lower = np.quantile(samples, tail, axis=1)
    upper = np.quantile(samples, 1.0 - tail, axis=1)
    return lower, upper


def _coverage_fraction(
    lower: np.ndarray, upper: np.ndarray, truth: np.ndarray
) -> float:
    return float(((truth >= lower) & (truth <= upper)).mean())


def _mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(upper - lower))


def _level_key(desired: float) -> str:
    """Stable string key for desired-coverage levels in summary.json.

    Three decimals to disambiguate 0.99 / 0.995 / 0.999.
    """
    return f"{desired:.3f}"


def _aggregate_summary(
    per_row: list[dict],
    desired_levels: tuple[float, ...],
    n_configs: int,
) -> dict[str, dict]:
    """Compute median + 5th/95th-percentile aggregates per desired level.

    Shape consumed by task 4.6's classifier: keyed by stringified desired
    level, each entry carries calibrated median achieved + spread + baseline
    median achieved + median width + n_configs + method.
    """
    summary: dict[str, dict] = {}
    for desired in desired_levels:
        rows = [r for r in per_row if r["desired"] == desired]
        if not rows:
            continue
        achieved = np.asarray([r["achieved"] for r in rows], dtype=np.float64)
        widths = np.asarray([r["width"] for r in rows], dtype=np.float64)
        baseline = np.asarray(
            [r["baseline_achieved"] for r in rows], dtype=np.float64
        )
        # method is regime-specific to (correction, desired); identical
        # across configs at a fixed desired because the ceiling lives in
        # the correction not in the sample data.
        methods = {r["method"] for r in rows}
        if len(methods) != 1:
            raise RuntimeError(
                f"Inconsistent method across configs at desired={desired}: "
                f"{methods}. Method is fixed by the correction, not the data."
            )
        (method,) = methods
        summary[_level_key(desired)] = {
            "desired": desired,
            "median_achieved": float(np.median(achieved)),
            "p5_achieved": float(np.percentile(achieved, 5)),
            "p95_achieved": float(np.percentile(achieved, 95)),
            "median_baseline_achieved": float(np.median(baseline)),
            "median_width": float(np.median(widths)),
            "n_configs": n_configs,
            "method": method,
        }
    return summary


def _write_csv(
    csv_path: Path,
    per_row: list[dict],
) -> None:
    """Write the long-format per-(config, desired) CSV."""
    fieldnames = [
        "config_id",
        "desired",
        "method",
        "achieved",
        "width",
        "baseline_achieved",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_row:
            writer.writerow(
                {
                    "config_id": row["config_id"],
                    "desired": f"{row['desired']:.6f}",
                    "method": row["method"],
                    "achieved": f"{row['achieved']:.6f}",
                    "width": f"{row['width']:.6f}",
                    "baseline_achieved": f"{row['baseline_achieved']:.6f}",
                }
            )


def _plot_desired_vs_achieved(
    out_path: Path,
    per_row: list[dict],
    summary: dict[str, dict],
    desired_levels: tuple[float, ...],
    title_suffix: str,
) -> None:
    """Render the headline desired-vs-achieved calibration plot."""
    fig, ax = plt.subplots(figsize=(7.0, 6.0))

    # y = x identity (perfect calibration reference).
    ax.plot([0.0, 1.0], [0.0, 1.0], color="lightgrey", linewidth=1.0, label="identity")

    # Per-config scatter (calibrated).
    scatter_x = [r["desired"] for r in per_row]
    scatter_y = [r["achieved"] for r in per_row]
    ax.scatter(
        scatter_x,
        scatter_y,
        s=22,
        color="tab:blue",
        alpha=0.35,
        label="per-config (calibrated)",
    )

    # Median calibrated + baseline curves over the sorted desired levels.
    sorted_levels = sorted(desired_levels)
    median_calibrated = [
        summary[_level_key(d)]["median_achieved"] for d in sorted_levels
    ]
    median_baseline = [
        summary[_level_key(d)]["median_baseline_achieved"] for d in sorted_levels
    ]
    ax.plot(
        sorted_levels,
        median_calibrated,
        color="tab:blue",
        linewidth=2.0,
        marker="o",
        label="median (calibrated)",
    )
    ax.plot(
        sorted_levels,
        median_baseline,
        color="tab:orange",
        linewidth=2.0,
        linestyle="--",
        marker="s",
        label="median (baseline, no correction)",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Desired coverage")
    ax.set_ylabel("Achieved coverage")
    ax.set_title(f"Desired vs achieved coverage{title_suffix}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_per_config(
    out_path: Path,
    per_row: list[dict],
    desired_levels: tuple[float, ...],
    title_suffix: str,
) -> None:
    """Render a grid of per-config calibration panels (skip if too many)."""
    config_ids = sorted({r["config_id"] for r in per_row})
    n = len(config_ids)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.0 * cols, 2.8 * rows),
        squeeze=False,
    )

    sorted_levels = sorted(desired_levels)
    by_config: dict[str, dict[float, dict]] = {cid: {} for cid in config_ids}
    for row in per_row:
        by_config[row["config_id"]][row["desired"]] = row

    for idx, cid in enumerate(config_ids):
        ax = axes[idx // cols][idx % cols]
        ax.plot([0.0, 1.0], [0.0, 1.0], color="lightgrey", linewidth=1.0)
        cal = [by_config[cid][d]["achieved"] for d in sorted_levels]
        base = [by_config[cid][d]["baseline_achieved"] for d in sorted_levels]
        ax.plot(sorted_levels, cal, color="tab:blue", marker="o", linewidth=1.5)
        ax.plot(
            sorted_levels,
            base,
            color="tab:orange",
            linestyle="--",
            marker="s",
            linewidth=1.5,
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(cid, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3)

    # Hide unused subplot cells.
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.suptitle(f"Per-config calibration{title_suffix}", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _print_stdout_report(
    train_id: str,
    test_id: str,
    n_configs: int,
    summary: dict[str, dict],
    desired_levels: tuple[float, ...],
) -> None:
    """Print the tidy decision-rule statistic table to stdout."""
    print(f"Evaluation: {train_id} -> {test_id}")
    print(f"n_configs: {n_configs}")
    print()
    header = (
        f"{'desired':<9} {'method':<14} {'median_achieved':<18} "
        f"{'|diff|':<10} {'baseline_achieved':<18}"
    )
    print(header)
    print("-" * len(header))
    for desired in sorted(desired_levels):
        entry = summary[_level_key(desired)]
        diff = abs(entry["median_achieved"] - desired)
        print(
            f"{desired:<9.3f} {entry['method']:<14} "
            f"{entry['median_achieved']:<18.4f} {diff:<10.4f} "
            f"{entry['median_baseline_achieved']:<18.4f}"
        )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    train_corrections: Path = args.train_corrections
    test_sweep: Path = args.test_sweep
    output: Path = args.output
    desired_levels: tuple[float, ...] = args.desired_levels

    # Load corrections — let FileNotFoundError propagate per task 4.5.
    correction = LayeredCalibrationCorrection.from_directory(
        train_corrections, mode="layered"
    )

    # Discover test config dirs; hard-fail if absent.
    config_dirs = _discover_config_dirs(test_sweep)

    per_row: list[dict] = []
    for config_dir in config_dirs:
        samples, true_cates = _load_config_arrays(config_dir)
        # apply_layered_calibration duck-types ``result.rpv_cate_samples``;
        # SimpleNamespace is the orchestrator-documented stand-in (avoids
        # constructing a real JointGPUBCFResult with all its fields just to
        # surface a single ndarray attribute).
        result = SimpleNamespace(rpv_cate_samples=samples)
        for desired in desired_levels:
            ci = apply_layered_calibration(result, correction, desired)  # pyright: ignore[reportArgumentType]
            cal_achieved = _coverage_fraction(ci.lower, ci.upper, true_cates)
            cal_width = _mean_width(ci.lower, ci.upper)
            base_lower, base_upper = _baseline_interval(samples, desired)
            base_achieved = _coverage_fraction(base_lower, base_upper, true_cates)
            per_row.append(
                {
                    "config_id": config_dir.name,
                    "desired": desired,
                    "method": ci.method,
                    "achieved": cal_achieved,
                    "width": cal_width,
                    "baseline_achieved": base_achieved,
                }
            )

    n_configs = len(config_dirs)
    summary = _aggregate_summary(per_row, desired_levels, n_configs)

    output.mkdir(parents=True, exist_ok=True)

    summary_json_path = output / "summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2) + "\n")

    summary_csv_path = output / "summary.csv"
    _write_csv(summary_csv_path, per_row)

    # Title suffix: train sweep id is the parent dir's name when the
    # corrections dir is laid out as runs/<train>/corrections/.
    train_id = train_corrections.parent.name or train_corrections.name
    test_id = test_sweep.name
    title_suffix = f" ({train_id} -> {test_id})"

    _plot_desired_vs_achieved(
        output / "desired_vs_achieved.png",
        per_row,
        summary,
        desired_levels,
        title_suffix,
    )

    if n_configs <= _PER_CONFIG_GRID_MAX:
        _plot_per_config(
            output / "per_config.png",
            per_row,
            desired_levels,
            title_suffix,
        )
    else:
        print(
            f"per_config.png skipped: n_configs={n_configs} exceeds the "
            f"per-config grid threshold ({_PER_CONFIG_GRID_MAX}). The "
            f"aggregate plot still shows per-config spread via scatter."
        )

    _print_stdout_report(train_id, test_id, n_configs, summary, desired_levels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
