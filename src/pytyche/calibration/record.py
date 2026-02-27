"""
CalibrationRecord dataclass — per-run output of the calibration pipeline.

Each row in a calibration run produces one CalibrationRecord. Traceability
fields (schema_version, oracle_policy_hash, git_sha) are summary-level only
and are not stored per-row.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Literal

SCHEMA_VERSION: int = 2


def compute_oracle_policy_hash(config: dict[str, Any]) -> str:
    """Return a 12-character deterministic hash of the policy config dict.

    Changes automatically when any policy threshold or decision rule changes.
    Key order is irrelevant — sort_keys=True ensures determinism.
    """
    serialized = json.dumps(config, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()[:12]


@dataclasses.dataclass
class CalibrationRecord:
    """Per-run record produced by the calibration pipeline.

    All fields are serializable to JSON (no numpy arrays, no callables).
    """

    scenario_id: str
    seed: int
    analysis_mode: Literal["explore", "honest_estimate"]
    split_seed: int
    split_ratio: float
    effect: float
    metric_id: str
    metric_family: str
    effect_components: dict[str, float]
    estimator_id: str
    estimator_config_hash: str | None
    est_lift_mean: float
    ci_low: float
    ci_high: float
    p_positive: float
    expected_loss: float
    decision: Literal["ship", "continue", "stop"]
    decision_correct: bool | None
    regret: float | None
    regret_cpm: float | None
    selection_gap: float | None
    harmful_segment_detected: bool | None
    segment_deployable: bool | None

    def to_dict(self) -> dict[str, Any]:
        """Return all fields as a plain dict suitable for JSON serialization."""
        return dataclasses.asdict(self)
