"""Locked field inventory for V2GeneratorConfig.

Captured at Stage J of establish-canonical-api. Used by generator-core/spec.md
to lock the public shape of V2GeneratorConfig — any field rename or type change
will be caught by tests importing this snapshot.
"""

from __future__ import annotations

# (field_name, type_annotation_str, default_repr) — matches dataclasses.fields() output
V2_GENERATOR_CONFIG_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("n_visitors", "int", "MISSING"),
    ("feature_sampler", "FeatureSamplerConfig", "MISSING"),
    ("metric_mode", "MetricMode", "MISSING"),
    ("assignment", "AssignmentConfig", "MISSING"),
    ("seed", "int", "MISSING"),
    ("experiment_id", "str", "'sim-v2'"),
    ("revenue_model", "CartRevenueConfig | None", "None"),
)
