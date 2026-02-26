"""
Scorecard writer for the calibration pipeline.

Produces two artifacts in output_dir:
    records.jsonl  — one JSON line per CalibrationRecord (all modes)
    summary.json   — aggregated per-scenario metrics, decision confusion table,
                     and traceability fields (schema_version, oracle_policy_hash,
                     git_sha, split_ratio, mean_selection_gap)

A human-readable summary is also printed to stdout.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from pytyche.calibration.metrics import compute_scorecard_metrics, oracle_decision
from pytyche.calibration.record import (
    SCHEMA_VERSION,
    CalibrationRecord,
    compute_oracle_policy_hash,
)

# Decision labels — row/column ordering for the confusion table
_DECISIONS = ("ship", "continue", "stop")


def _get_git_sha() -> str | None:
    """Return the current HEAD git SHA, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _build_confusion_table(
    records: list[CalibrationRecord],
    oracle_configs: dict[str, dict],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Build a 3x3 decision confusion table for one scenario's honest_estimate records.

    Outer keys: pipeline decision (rows).
    Inner keys: oracle decision (columns).
    Cell values: {"count": int, "regret_cpm": float (mean)}.

    Args:
        records: Honest_estimate records for a single scenario.
        oracle_configs: Full oracle configs mapping scenario_id -> oracle config.
                        The caller must provide the relevant config for these records.
    """
    # Accumulate counts and regret_cpm sums per (pipeline, oracle) cell
    counts: dict[str, dict[str, int]] = {d: {o: 0 for o in _DECISIONS} for d in _DECISIONS}
    regret_cpm_sums: dict[str, dict[str, float]] = {d: {o: 0.0 for o in _DECISIONS} for d in _DECISIONS}

    for rec in records:
        if rec.scenario_id not in oracle_configs:
            raise KeyError(
                f"oracle_configs missing entry for scenario '{rec.scenario_id}'. "
                f"All scenarios in the records must have oracle configs."
            )
        cfg = oracle_configs[rec.scenario_id]
        ship_threshold = cfg["ship_threshold"]
        null_epsilon = cfg["null_epsilon"]

        oracle = oracle_decision(rec.truth_lift, ship_threshold, null_epsilon)
        pipeline = rec.decision

        counts[pipeline][oracle] += 1
        regret_cpm_sums[pipeline][oracle] += rec.regret_cpm if rec.regret_cpm is not None else 0.0

    # Build output table: mean regret_cpm per cell
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for pipeline_dec in _DECISIONS:
        table[pipeline_dec] = {}
        for oracle_dec in _DECISIONS:
            n = counts[pipeline_dec][oracle_dec]
            mean_regret_cpm = (
                regret_cpm_sums[pipeline_dec][oracle_dec] / n if n > 0 else 0.0
            )
            table[pipeline_dec][oracle_dec] = {
                "count": n,
                "regret_cpm": mean_regret_cpm,
            }
    return table


def _print_human_readable_summary(
    summary: dict[str, Any],
) -> None:
    """Print a human-readable scorecard summary to stdout."""
    print("=" * 70)
    print("CALIBRATION SCORECARD")
    print("=" * 70)
    print(f"  schema_version:    {summary['schema_version']}")
    print(f"  oracle_policy_hash:{summary['oracle_policy_hash']}")
    print(f"  git_sha:           {summary['git_sha']}")
    print(f"  split_ratio:       {summary['split_ratio']}")
    print(f"  mean_selection_gap:{summary['mean_selection_gap']}")
    print()

    for scenario_id, scenario_data in summary["scenarios"].items():
        print(f"  Scenario: {scenario_id}")
        metrics = scenario_data["metrics"]
        print(f"    coverage_rate:    {metrics['coverage_rate']}")
        print(f"    bias:             {metrics['bias']}")
        print(f"    rmse:             {metrics['rmse']}")
        print(f"    false_ship_rate:  {metrics['false_ship_rate']}")
        print(f"    missed_win_rate:  {metrics['missed_win_rate']}")
        print(f"    mean_regret_cpm:  {metrics['mean_regret_cpm']}")
        print(f"    harm_detection:   {metrics['harm_detection_rate']}")
        print()
        table = scenario_data.get("confusion_table", {})
        if table:
            print(f"    Confusion table (pipeline → oracle):")
            header = f"      {'':12s}  {'oracle:ship':>12s}  {'oracle:cont':>12s}  {'oracle:stop':>12s}"
            print(header)
            for pipeline_dec in _DECISIONS:
                row = table[pipeline_dec]
                cells = []
                for oracle_dec in _DECISIONS:
                    cell = row[oracle_dec]
                    cells.append(f"  {cell['count']:>4d} ({cell['regret_cpm']:>6.2f})")
                print(f"      pipe:{pipeline_dec:8s}{''.join(cells)}")
        else:
            print(f"    Confusion table: (no oracle configs provided)")
        print()

    print("=" * 70)


def write_scorecard(
    records: list[CalibrationRecord],
    output_dir: Path,
    oracle_configs: dict[str, dict] | None = None,
) -> Path:
    """Write JSONL per-run records and a JSON summary scorecard.

    Args:
        records: All CalibrationRecords (both explore and honest_estimate modes).
        output_dir: Directory to write artifacts into (created if it does not exist).
        oracle_configs: Mapping of scenario_id -> oracle config dict. Used to
            compute oracle_policy_hash and to build the confusion table. If None
            or empty, oracle_policy_hash is set to None.

    Returns:
        Path to the written summary.json file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if oracle_configs is None:
        oracle_configs = {}

    # ── 1. Write JSONL — one line per record (all modes) ─────────────────
    jsonl_path = output_dir / "records.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict()) + "\n")

    # ── 2. Compute per-scenario metrics (filters to honest_estimate) ──────
    scenario_metrics = compute_scorecard_metrics(records)

    # ── 3. Build confusion tables per scenario ────────────────────────────
    # Group honest_estimate records by scenario_id
    honest_by_scenario: dict[str, list[CalibrationRecord]] = {}
    for rec in records:
        if rec.analysis_mode == "honest_estimate":
            honest_by_scenario.setdefault(rec.scenario_id, []).append(rec)

    confusion_tables: dict[str, dict[str, dict[str, Any]]] = {}
    if oracle_configs:
        for scenario_id, honest_records in honest_by_scenario.items():
            confusion_tables[scenario_id] = _build_confusion_table(
                honest_records, oracle_configs
            )

    # ── 4. Compute summary-level fields ───────────────────────────────────
    oracle_policy_hash: str | None = (
        compute_oracle_policy_hash(oracle_configs) if oracle_configs else None
    )

    git_sha = _get_git_sha()

    # All records from a single run_calibration call share the same split_ratio.
    split_ratio: float | None = records[0].split_ratio if records else None

    gaps = [
        r.selection_gap
        for r in records
        if r.analysis_mode == "honest_estimate" and r.selection_gap is not None
    ]
    mean_selection_gap: float | None = sum(gaps) / len(gaps) if gaps else None

    # ── 5. Assemble summary dict ──────────────────────────────────────────
    scenarios_section: dict[str, Any] = {}
    for scenario_id, metrics in scenario_metrics.items():
        scenarios_section[scenario_id] = {
            "metrics": metrics,
            "confusion_table": confusion_tables.get(scenario_id, {}),
        }

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "oracle_policy_hash": oracle_policy_hash,
        "git_sha": git_sha,
        "split_ratio": split_ratio,
        "mean_selection_gap": mean_selection_gap,
        "scenarios": scenarios_section,
    }

    # ── 6. Write summary JSON ─────────────────────────────────────────────
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ── 7. Print human-readable summary ──────────────────────────────────
    _print_human_readable_summary(summary)

    return summary_path
