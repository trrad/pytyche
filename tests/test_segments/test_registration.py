"""
Tests for pytyche.segments.register — rules_to_definition() and register_segment().

TDD: Tests were written before production code.

Covers Tasks 7.3 (rule conversion tests), 8.2 (feature rule to YAML conversion),
7.1 (register segment tests), 7.2 (registration conflict tests), and
8.1 (register_segment function).

Tests that rules_to_definition() correctly converts SegmentResult.feature_rules
to a SegmentDefinition compatible with the registry YAML schema.

Tests that register_segment() writes valid YAML to the registry path, returns
the Path, populates provenance, and raises SegmentRegistryConflictError on
key collision.
"""

from __future__ import annotations

import pytest

from pytyche.contracts import SegmentResult
from pytyche.segments.register import SegmentRegistryConflictError, register_segment, rules_to_definition
from pytyche.segments.schema import SegmentDefinition
from pytyche.segments.validate import validate_registry


# ---------------------------------------------------------------------------
# Helpers — minimal SegmentResult factory
# ---------------------------------------------------------------------------


def make_segment(feature_rules: dict, description: str = "Test segment") -> SegmentResult:
    return SegmentResult(
        description=description,
        feature_rules=feature_rules,
        gate_estimate=0.15,
        gate_ci_low=0.08,
        gate_ci_high=0.22,
        segment_size=500,
        segment_pct=0.25,
    )


# ---------------------------------------------------------------------------
# Task 7.3: Categorical feature_rules → categorical SegmentDefinition
# ---------------------------------------------------------------------------


class TestCategoricalRuleConversion:
    def test_string_equality_rule_produces_categorical_type(self) -> None:
        segment = make_segment({"lifecycle_stage": "active_buyer"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.type == "categorical"

    def test_single_feature_key_becomes_definition_key(self) -> None:
        segment = make_segment({"lifecycle_stage": "active_buyer"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.key == "lifecycle_stage"

    def test_segment_description_preserved_in_definition(self) -> None:
        segment = make_segment({"lifecycle_stage": "active_buyer"}, description="Active buyer segment")
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.description == "Active buyer segment"

    def test_categorical_rules_has_conditions_list(self) -> None:
        segment = make_segment({"customer_type": "returning"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert "conditions" in result.rules

    def test_categorical_condition_has_signal_and_equals(self) -> None:
        segment = make_segment({"customer_type": "returning"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        condition = result.rules["conditions"][0]["condition"]
        assert condition["signal"] == "customer_type"
        assert condition["equals"] == "returning"

    def test_categorical_condition_value_matches_equality_value(self) -> None:
        segment = make_segment({"customer_type": "returning"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["conditions"][0]["value"] == "returning"

    def test_categorical_rules_has_default_none(self) -> None:
        segment = make_segment({"customer_type": "returning"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["default"] is None

    def test_returns_segment_definition_instance(self) -> None:
        segment = make_segment({"lifecycle_stage": "active_buyer"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert isinstance(result, SegmentDefinition)


# ---------------------------------------------------------------------------
# Task 7.3: Numeric threshold rules → numeric SegmentDefinition
# ---------------------------------------------------------------------------


class TestNumericRuleConversion:
    def test_dict_value_rule_produces_numeric_type(self) -> None:
        segment = make_segment({"sessions_count": {">": 10.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.type == "numeric"

    def test_single_numeric_feature_key_becomes_definition_key(self) -> None:
        segment = make_segment({"sessions_count": {">": 10.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.key == "sessions_count"

    def test_gt_operator_maps_to_gt_in_rules(self) -> None:
        segment = make_segment({"sessions_count": {">": 10.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["condition"]["gt"] == 10.0

    def test_gte_operator_maps_to_gte_in_rules(self) -> None:
        segment = make_segment({"sessions_count": {">=": 5.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["condition"]["gte"] == 5.0

    def test_lt_operator_maps_to_lt_in_rules(self) -> None:
        segment = make_segment({"sessions_count": {"<": 20.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["condition"]["lt"] == 20.0

    def test_lte_operator_maps_to_lte_in_rules(self) -> None:
        segment = make_segment({"sessions_count": {"<=": 15.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["condition"]["lte"] == 15.0

    def test_numeric_condition_has_signal(self) -> None:
        segment = make_segment({"sessions_count": {">": 10.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["condition"]["signal"] == "sessions_count"

    def test_compound_threshold_rule_maps_both_operators(self) -> None:
        segment = make_segment({"sessions_count": {">": 5.0, "<=": 20.0}})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.rules["condition"]["gt"] == 5.0
        assert result.rules["condition"]["lte"] == 20.0


# ---------------------------------------------------------------------------
# Task 7.3: Compound rules (multiple features) → multi-attribute definition
# ---------------------------------------------------------------------------


class TestCompoundRuleConversion:
    """Compound rules_to_definition() now raises NotImplementedError.

    Compound YAML generation was removed in the fail-closed guard (Patch 4).
    These tests verify the rejection behavior. Proper conjunction support
    will be added in Step 2.3 (CausalML adapter).
    """

    def test_two_feature_rules_raises_not_implemented(self) -> None:
        segment = make_segment({"lifecycle_stage": "active_buyer", "sessions_count": {">": 10}})
        with pytest.raises(NotImplementedError):
            rules_to_definition(segment.feature_rules, segment, "exp_001")

    def test_two_categorical_features_raises_not_implemented(self) -> None:
        segment = make_segment({"customer_type": "returning", "device": "mobile"})
        with pytest.raises(NotImplementedError):
            rules_to_definition(segment.feature_rules, segment, "exp_001")


# ---------------------------------------------------------------------------
# Provenance passthrough
# ---------------------------------------------------------------------------


class TestProvenancePassthrough:
    def test_no_provenance_by_default(self) -> None:
        segment = make_segment({"customer_type": "returning"})
        result = rules_to_definition(segment.feature_rules, segment, "exp_001")
        assert result.provenance is None

    def test_provenance_dict_passed_through(self) -> None:
        segment = make_segment({"customer_type": "returning"})
        provenance = {
            "source_experiment_id": "exp_001",
            "discovered_at": "2026-02-25T10:00:00Z",
            "discovery_method": "hte_causal_forest",
            "stability_score": 0.85,
        }
        result = rules_to_definition(
            segment.feature_rules, segment, "exp_001", provenance=provenance
        )
        assert result.provenance == provenance

    def test_provenance_is_stored_in_definition(self) -> None:
        segment = make_segment({"customer_type": "returning"})
        provenance = {
            "source_experiment_id": "exp_001",
            "discovered_at": "2026-02-25T10:00:00Z",
            "discovery_method": "hte_causal_forest",
            "stability_score": 0.9,
        }
        result = rules_to_definition(
            segment.feature_rules, segment, "exp_001", provenance=provenance
        )
        assert result.provenance["source_experiment_id"] == "exp_001"
        assert result.provenance["stability_score"] == 0.9


# ---------------------------------------------------------------------------
# Task 7.1: register_segment() happy path
# ---------------------------------------------------------------------------


def make_segment_with_stability(
    feature_rules: dict,
    description: str = "Test segment",
    stability_score: float | None = 0.82,
) -> SegmentResult:
    return SegmentResult(
        description=description,
        feature_rules=feature_rules,
        gate_estimate=0.15,
        gate_ci_low=0.08,
        gate_ci_high=0.22,
        segment_size=500,
        segment_pct=0.25,
        stability_score=stability_score,
    )


class TestRegisterSegmentHappyPath:
    def test_returns_path_to_written_file(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        result = register_segment(segment, "cta-copy-v1", tmp_path)
        assert result == tmp_path / "lifecycle_stage.yaml"

    def test_writes_yaml_file_to_registry_path(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        register_segment(segment, "cta-copy-v1", tmp_path)
        assert (tmp_path / "lifecycle_stage.yaml").exists()

    def test_written_file_passes_registry_validation(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        register_segment(segment, "cta-copy-v1", tmp_path)
        errors = [r for r in validate_registry(tmp_path) if r.level == "error"]
        assert errors == []

    def test_provenance_source_experiment_id_populated(self, tmp_path: pytest.FixtureRequest) -> None:
        import yaml as _yaml
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        path = register_segment(segment, "cta-copy-v1", tmp_path)
        data = _yaml.safe_load(path.read_text())
        assert data["provenance"]["source_experiment_id"] == "cta-copy-v1"

    def test_provenance_discovery_method_is_hte_causal_forest(self, tmp_path: pytest.FixtureRequest) -> None:
        import yaml as _yaml
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        path = register_segment(segment, "cta-copy-v1", tmp_path)
        data = _yaml.safe_load(path.read_text())
        assert data["provenance"]["discovery_method"] == "hte_causal_forest"

    def test_provenance_stability_score_from_segment(self, tmp_path: pytest.FixtureRequest) -> None:
        import yaml as _yaml
        segment = make_segment_with_stability(
            {"lifecycle_stage": "active_buyer"}, stability_score=0.77
        )
        path = register_segment(segment, "cta-copy-v1", tmp_path)
        data = _yaml.safe_load(path.read_text())
        assert data["provenance"]["stability_score"] == 0.77

    def test_provenance_discovered_at_is_iso8601_string(self, tmp_path: pytest.FixtureRequest) -> None:
        import re
        import yaml as _yaml
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        path = register_segment(segment, "cta-copy-v1", tmp_path)
        data = _yaml.safe_load(path.read_text())
        discovered_at = data["provenance"]["discovered_at"]
        # ISO 8601 basic check: e.g. "2026-02-25T10:00:00+00:00" or "2026-02-25T10:00:00Z"
        assert re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", discovered_at)

    def test_file_name_derived_from_feature_rules_key(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"sessions_count": {">": 10}})
        path = register_segment(segment, "cta-copy-v1", tmp_path)
        assert path.name == "sessions_count.yaml"

    def test_compound_feature_rules_rejected_at_registration(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability(
            {"lifecycle_stage": "active_buyer", "sessions_count": {">": 10}}
        )
        with pytest.raises(ValueError, match="Compound segment registration not yet supported"):
            register_segment(segment, "cta-copy-v1", tmp_path)


# ---------------------------------------------------------------------------
# Task 7.2: register_segment() conflict detection
# ---------------------------------------------------------------------------


class TestRegisterSegmentConflict:
    def test_raises_conflict_error_when_key_already_exists(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        register_segment(segment, "cta-copy-v1", tmp_path)
        with pytest.raises(SegmentRegistryConflictError):
            register_segment(segment, "cta-copy-v2", tmp_path)

    def test_conflict_error_includes_key(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        register_segment(segment, "cta-copy-v1", tmp_path)
        with pytest.raises(SegmentRegistryConflictError) as exc_info:
            register_segment(segment, "cta-copy-v2", tmp_path)
        assert "lifecycle_stage" in str(exc_info.value)

    def test_conflict_error_includes_existing_file_path(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        existing_path = register_segment(segment, "cta-copy-v1", tmp_path)
        with pytest.raises(SegmentRegistryConflictError) as exc_info:
            register_segment(segment, "cta-copy-v2", tmp_path)
        assert str(existing_path) in str(exc_info.value)

    def test_existing_file_not_modified_on_conflict(self, tmp_path: pytest.FixtureRequest) -> None:
        import yaml as _yaml
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        existing_path = register_segment(segment, "cta-copy-v1", tmp_path)
        original_content = existing_path.read_text()
        with pytest.raises(SegmentRegistryConflictError):
            register_segment(segment, "cta-copy-v2", tmp_path)
        assert existing_path.read_text() == original_content

    def test_raises_value_error_when_stability_score_is_none(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability(
            {"lifecycle_stage": "active_buyer"}, stability_score=None
        )
        with pytest.raises(ValueError, match="stability_score"):
            register_segment(segment, "cta-copy-v1", tmp_path)


# ---------------------------------------------------------------------------
# Compound feature_rules guard
# ---------------------------------------------------------------------------


class TestCompoundRegistrationGuard:
    def test_two_feature_rules_raises_value_error(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability(
            {"lifecycle_stage": "active_buyer", "sessions_count": {">": 10}}
        )
        with pytest.raises(ValueError, match="Compound segment registration not yet supported"):
            register_segment(segment, "cta-copy-v1", tmp_path)

    def test_three_feature_rules_raises_value_error(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability(
            {"lifecycle_stage": "active_buyer", "sessions_count": {">": 10}, "device": "mobile"}
        )
        with pytest.raises(ValueError, match="Compound segment registration not yet supported"):
            register_segment(segment, "cta-copy-v1", tmp_path)

    def test_error_message_includes_feature_count(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability(
            {"lifecycle_stage": "active_buyer", "sessions_count": {">": 10}}
        )
        with pytest.raises(ValueError, match="2 features"):
            register_segment(segment, "cta-copy-v1", tmp_path)

    def test_single_feature_rules_still_works(self, tmp_path: pytest.FixtureRequest) -> None:
        segment = make_segment_with_stability({"lifecycle_stage": "active_buyer"})
        path = register_segment(segment, "cta-copy-v1", tmp_path)
        assert path.exists()


# ---------------------------------------------------------------------------
# Notebook registry path resolution
# ---------------------------------------------------------------------------


class TestNotebookRegistryPath:
    """Verify the path expression in discover_hte.py resolves to the right place.

    The notebook uses:
        _Path(__file__).resolve().parents[2] / "segments" / "definitions"

    where __file__ = <repo>/pytyche/notebooks/discover_hte.py
    so parents[2] = <repo>/ and the result = <repo>/segments/definitions/

    These tests use the REAL notebook file to avoid false confidence from
    reconstructed paths.
    """

    @staticmethod
    def _resolve_registry_path() -> "tuple[Path, Path]":
        """Apply the same expression the notebook uses, on the real file."""
        from pathlib import Path

        notebook = Path(__file__).resolve().parents[3] / "pytyche" / "notebooks" / "discover_hte.py"
        assert notebook.exists(), f"Notebook not found at {notebook}"
        resolved = notebook.resolve().parents[2] / "segments" / "definitions"
        return notebook, resolved

    def test_notebook_file_exists(self) -> None:
        notebook, _ = self._resolve_registry_path()
        assert notebook.is_file()

    def test_registry_path_ends_with_segments_definitions(self) -> None:
        _, resolved = self._resolve_registry_path()
        assert resolved.parts[-2:] == ("segments", "definitions")

    def test_registry_path_parent_is_repo_root_not_pytyche(self) -> None:
        """segments/ should be at repo root, not inside pytyche/."""
        _, resolved = self._resolve_registry_path()
        # resolved = <repo>/segments/definitions → parent = <repo>/segments → parent = <repo>
        repo_root = resolved.parent.parent
        assert (repo_root / "pytyche").is_dir(), (
            f"Expected repo root at {repo_root}, but pytyche/ not found there"
        )
        assert resolved.parent.parent.name != "pytyche"
