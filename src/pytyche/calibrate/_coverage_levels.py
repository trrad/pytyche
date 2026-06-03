"""Canonical SBC coverage level set + metric-suffix formatter."""

from __future__ import annotations

COVERAGE_LEVELS: tuple[float, ...] = (
    0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9995,
)


def level_suffix(level: float) -> str:
    """Format a coverage level as a column suffix: 0.90 → '90', 0.975 → '975'."""
    pct = level * 100
    return str(int(pct)) if pct == int(pct) else str(pct).replace(".", "")
