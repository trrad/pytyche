"""
Export analysis results to portable formats (JSON, CSV, Parquet).

Serializes AnalysisResult and related contracts for downstream consumption
by notebooks, dashboards, and reporting pipelines.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from typing import Any

import numpy as np

from pytyche.contracts import ExperimentReport


def export_report(report: ExperimentReport) -> dict:
    """Serialize an ExperimentReport to a JSON-serializable dict.

    Converts all numpy arrays to Python lists of native floats and all
    datetime objects to ISO 8601 strings. No custom JSON encoders are used —
    the returned dict can be passed directly to json.dumps().

    Args:
        report: The ExperimentReport to serialize.

    Returns:
        A dict with all numpy and datetime types converted to JSON-native types.
    """
    raw = dataclasses.asdict(report)
    return _convert(raw)


def _convert(obj: Any) -> Any:
    """Recursively convert numpy and datetime types to JSON-native types.

    - np.ndarray → list of Python floats (via .tolist(), which converts
      np.float64 elements to native Python float)
    - np.float64 / np.floating → float
    - np.int64 / np.integer → int
    - datetime → ISO 8601 str
    - dict → dict with all values converted
    - list → list with all elements converted
    - None, str, int, float, bool → unchanged
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: _convert(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert(item) for item in obj]
    return obj
