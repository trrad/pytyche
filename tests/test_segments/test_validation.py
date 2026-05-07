"""
Tests for pytyche.segments.schema — SegmentDefinition dataclass and load_definitions loader.
Also covers pytyche.segments.validate — validate_registry() signal availability checks.

TDD: Tests were written before production code.

Covers Tasks 2.1 (YAML schema validation), 2.2 (provenance field validation),
3.1 (SegmentDefinition dataclass + load_definitions loader),
2.3 (signal availability check tests), and 3.2 (registry validator + CLI).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from pytyche.segments.schema import SegmentDefinition, load_definitions
from pytyche.segments.validate import validate_registry


# ---------------------------------------------------------------------------
# Helpers — build minimal valid YAML content
# ---------------------------------------------------------------------------


VALID_CATEGORICAL_YAML = textwrap.dedent("""\
    key: traffic_source
    description: Origin channel of the visit.
    type: categorical
    rules:
      conditions:
        - condition:
            signal: utm_medium
            equals: email
          value: email
      default: organic
""")

VALID_BOOLEAN_YAML = textwrap.dedent("""\
    key: is_mobile
    description: Whether the visitor is on a mobile device.
    type: boolean
    rules:
      condition:
        signal: device_type
        equals: mobile
""")

VALID_NUMERIC_YAML = textwrap.dedent("""\
    key: session_hour
    description: Hour of day when the session started.
    type: numeric
    rules:
      sql: "EXTRACT(HOUR FROM session_started_at)"
""")

VALID_WITH_PROVENANCE_YAML = textwrap.dedent("""\
    key: high_intent_browser
    description: Visitor is browsing in a pattern associated with purchase intent.
    type: boolean
    rules:
      condition:
        signal: page_view_depth
        gte: 4
    provenance:
      source_experiment_id: exp_2025_q4_homepage_hero
      discovered_at: "2025-11-14T09:22:00Z"
      discovery_method: hte_causal_forest
      stability_score: 0.82
""")


def write_yaml(tmp_path: Path, filename: str, content: str) -> Path:
    """Write YAML content to a file in tmp_path and return the path."""
    p = tmp_path / filename
    p.write_text(content)
    return p


# ---------------------------------------------------------------------------
# Task 2.1: YAML schema validation tests
# ---------------------------------------------------------------------------


class TestValidDefinitionsPass:
    def test_valid_categorical_definition_passes(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "traffic_source.yaml", VALID_CATEGORICAL_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 1
        assert result[0].key == "traffic_source"

    def test_valid_boolean_definition_passes(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 1
        assert result[0].key == "is_mobile"

    def test_valid_numeric_definition_passes(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "session_hour.yaml", VALID_NUMERIC_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 1
        assert result[0].key == "session_hour"

    def test_multiple_valid_definitions_all_pass(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "traffic_source.yaml", VALID_CATEGORICAL_YAML)
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 2


class TestMissingRequiredFieldsFail:
    def test_missing_key_raises_error(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            description: Some segment.
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="key"):
            load_definitions(tmp_path)

    def test_missing_type_raises_error(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Some segment.
            rules:
              condition:
                signal: device_type
                equals: mobile
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="type"):
            load_definitions(tmp_path)

    def test_missing_rules_raises_error(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Some segment.
            type: boolean
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="rules"):
            load_definitions(tmp_path)

    def test_missing_description_raises_error(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="description"):
            load_definitions(tmp_path)

    def test_error_includes_file_path(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            description: Some segment.
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
        """)
        yaml_file = write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match=str(yaml_file)):
            load_definitions(tmp_path)


class TestInvalidKeyFormatFails:
    def test_camel_case_key_raises_error(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: LifecycleStage
            description: Visitor lifecycle stage.
            type: categorical
            rules:
              conditions:
                - condition:
                    signal: visits
                    gte: 5
                  value: returning
              default: new
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="LifecycleStage"):
            load_definitions(tmp_path)

    def test_kebab_case_key_raises_error(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: lifecycle-stage
            description: Visitor lifecycle stage.
            type: categorical
            rules:
              conditions:
                - condition:
                    signal: visits
                    gte: 5
                  value: returning
              default: new
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="lifecycle-stage"):
            load_definitions(tmp_path)

    def test_key_format_error_mentions_snake_case(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: LifecycleStage
            description: Visitor lifecycle stage.
            type: categorical
            rules:
              conditions:
                - condition:
                    signal: visits
                    gte: 5
                  value: returning
              default: new
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="snake_case"):
            load_definitions(tmp_path)

    def test_valid_snake_case_key_passes(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert result[0].key == "is_mobile"

    def test_invalid_type_value_raises_error(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Some segment.
            type: string
            rules:
              condition:
                signal: device_type
                equals: mobile
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="type"):
            load_definitions(tmp_path)


class TestDuplicateKeysFail:
    def test_duplicate_key_across_files_raises_error(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile_a.yaml", VALID_BOOLEAN_YAML)
        write_yaml(tmp_path, "is_mobile_b.yaml", VALID_BOOLEAN_YAML)
        with pytest.raises(ValueError, match="is_mobile"):
            load_definitions(tmp_path)

    def test_duplicate_key_error_identifies_both_files(self, tmp_path: Path) -> None:
        file_a = write_yaml(tmp_path, "is_mobile_a.yaml", VALID_BOOLEAN_YAML)
        file_b = write_yaml(tmp_path, "is_mobile_b.yaml", VALID_BOOLEAN_YAML)
        with pytest.raises(ValueError) as exc_info:
            load_definitions(tmp_path)
        error_msg = str(exc_info.value)
        assert str(file_a) in error_msg and str(file_b) in error_msg

    def test_unique_keys_across_files_pass(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "traffic_source.yaml", VALID_CATEGORICAL_YAML)
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Task 2.2: Provenance field validation tests
# ---------------------------------------------------------------------------


class TestProvenanceValidation:
    def test_definition_with_valid_provenance_passes(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "high_intent.yaml", VALID_WITH_PROVENANCE_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 1
        assert result[0].key == "high_intent_browser"
        assert result[0].provenance is not None

    def test_definition_without_provenance_passes(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 1
        assert result[0].provenance is None

    def test_provenance_missing_source_experiment_id_raises_error(
        self, tmp_path: Path
    ) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Whether visitor is on mobile.
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
            provenance:
              discovered_at: "2025-11-14T09:22:00Z"
              discovery_method: manual
              stability_score: 0.9
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="source_experiment_id"):
            load_definitions(tmp_path)

    def test_provenance_missing_discovered_at_raises_error(
        self, tmp_path: Path
    ) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Whether visitor is on mobile.
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
            provenance:
              source_experiment_id: exp_001
              discovery_method: manual
              stability_score: 0.9
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="discovered_at"):
            load_definitions(tmp_path)

    def test_provenance_missing_discovery_method_raises_error(
        self, tmp_path: Path
    ) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Whether visitor is on mobile.
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
            provenance:
              source_experiment_id: exp_001
              discovered_at: "2025-11-14T09:22:00Z"
              stability_score: 0.9
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="discovery_method"):
            load_definitions(tmp_path)

    def test_provenance_missing_stability_score_raises_error(
        self, tmp_path: Path
    ) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Whether visitor is on mobile.
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
            provenance:
              source_experiment_id: exp_001
              discovered_at: "2025-11-14T09:22:00Z"
              discovery_method: manual
        """)
        write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match="stability_score"):
            load_definitions(tmp_path)

    def test_provenance_error_includes_file_path(self, tmp_path: Path) -> None:
        content = textwrap.dedent("""\
            key: is_mobile
            description: Whether visitor is on mobile.
            type: boolean
            rules:
              condition:
                signal: device_type
                equals: mobile
            provenance:
              discovered_at: "2025-11-14T09:22:00Z"
              discovery_method: manual
              stability_score: 0.9
        """)
        yaml_file = write_yaml(tmp_path, "bad.yaml", content)
        with pytest.raises(ValueError, match=str(yaml_file)):
            load_definitions(tmp_path)


# ---------------------------------------------------------------------------
# Task 3.1: SegmentDefinition dataclass shape
# ---------------------------------------------------------------------------


class TestSegmentDefinitionDataclass:
    def test_schema_yaml_file_is_skipped(self, tmp_path: Path) -> None:
        """_schema.yaml is a reference doc and must not be parsed as a definition."""
        schema_content = "# This is a reference document — not a real definition\n"
        (tmp_path / "_schema.yaml").write_text(schema_content)
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert len(result) == 1

    def test_empty_directory_returns_empty_list(self, tmp_path: Path) -> None:
        result = load_definitions(tmp_path)
        assert result == []

    def test_returns_list_of_segment_definitions(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert all(isinstance(d, SegmentDefinition) for d in result)

    def test_segment_definition_has_key(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert result[0].key == "is_mobile"

    def test_segment_definition_has_description(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert result[0].description == "Whether the visitor is on a mobile device."

    def test_segment_definition_has_type(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert result[0].type == "boolean"

    def test_segment_definition_has_rules(self, tmp_path: Path) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert result[0].rules is not None

    def test_segment_definition_provenance_is_none_when_absent(
        self, tmp_path: Path
    ) -> None:
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        result = load_definitions(tmp_path)
        assert result[0].provenance is None

    def test_segment_definition_provenance_is_populated_when_present(
        self, tmp_path: Path
    ) -> None:
        write_yaml(tmp_path, "high_intent.yaml", VALID_WITH_PROVENANCE_YAML)
        result = load_definitions(tmp_path)
        assert result[0].provenance is not None
        assert result[0].provenance["source_experiment_id"] == "exp_2025_q4_homepage_hero"
        assert result[0].provenance["stability_score"] == 0.82


# ---------------------------------------------------------------------------
# Task 2.3: Signal availability check tests (via validate_registry)
# ---------------------------------------------------------------------------


class TestSignalAvailabilityCheck:
    """validate_registry() checks signal references when known_signals is provided.

    Unknown signals produce warnings (not errors) — validation still passes.
    """

    def test_known_signals_produce_no_warnings(self, tmp_path: Path) -> None:
        """Definitions referencing only known signals return an empty result list."""

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        results = validate_registry(tmp_path, known_signals={"device_type"})
        assert results == []

    def test_unknown_signal_produces_warning(self, tmp_path: Path) -> None:
        """A definition referencing an unknown signal produces a WARNING result."""

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        # device_type is the signal used; lifetime_value is not in the known set
        results = validate_registry(tmp_path, known_signals={"lifetime_value"})
        assert len(results) == 1
        assert results[0].level == "warning"

    def test_unknown_signal_warning_names_the_signal(self, tmp_path: Path) -> None:
        """The warning message identifies the unknown signal by name."""

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        results = validate_registry(tmp_path, known_signals={"lifetime_value"})
        assert "device_type" in results[0].message

    def test_unknown_signal_validation_still_passes(self, tmp_path: Path) -> None:
        """validate_registry with warnings only returns a list containing only warnings.

        Callers determine success by checking whether any result has level == 'error'.
        A list of only warnings is considered a passing validation.
        """

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        results = validate_registry(tmp_path, known_signals={"lifetime_value"})
        assert all(r.level == "warning" for r in results)

    def test_no_signal_check_when_known_signals_is_none(self, tmp_path: Path) -> None:
        """When known_signals is None, signal checking is skipped entirely."""

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        results = validate_registry(tmp_path, known_signals=None)
        assert results == []

    def test_categorical_signal_references_checked(self, tmp_path: Path) -> None:
        """Signals in categorical rules conditions are checked for availability."""

        write_yaml(tmp_path, "traffic_source.yaml", VALID_CATEGORICAL_YAML)
        # utm_medium is the signal used in the categorical rule
        results = validate_registry(tmp_path, known_signals={"utm_medium"})
        assert results == []

    def test_schema_violation_returns_error_result(self, tmp_path: Path) -> None:
        """A schema violation (missing required field) returns an error-level result."""

        bad_yaml = textwrap.dedent("""\
            key: is_mobile
            description: Some segment.
            rules:
              condition:
                signal: device_type
                equals: mobile
        """)
        write_yaml(tmp_path, "bad.yaml", bad_yaml)
        results = validate_registry(tmp_path)
        assert len(results) == 1
        assert results[0].level == "error"

    def test_valid_registry_returns_empty_list(self, tmp_path: Path) -> None:
        """A fully valid registry with no known_signals returns an empty list."""

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        results = validate_registry(tmp_path)
        assert results == []


# ---------------------------------------------------------------------------
# Malformed YAML and CLI behavior
# ---------------------------------------------------------------------------


class TestMalformedYaml:
    """Malformed YAML produces a clean ValueError, not an unhandled traceback."""

    def test_malformed_yaml_raises_value_error(self, tmp_path: Path) -> None:
        """A YAML parse error is caught and re-raised as ValueError."""
        write_yaml(tmp_path, "bad.yaml", "key: [\ninvalid yaml")
        with pytest.raises(ValueError, match="invalid YAML"):
            load_definitions(tmp_path)

    def test_malformed_yaml_error_includes_file_path(self, tmp_path: Path) -> None:
        yaml_file = write_yaml(tmp_path, "bad.yaml", "key: [\ninvalid yaml")
        with pytest.raises(ValueError, match=str(yaml_file)):
            load_definitions(tmp_path)

    def test_malformed_yaml_returns_error_via_validate_registry(
        self, tmp_path: Path
    ) -> None:
        """validate_registry catches the ValueError and returns an error result."""
        write_yaml(tmp_path, "bad.yaml", "key: [\ninvalid yaml")
        results = validate_registry(tmp_path)
        assert len(results) == 1
        assert results[0].level == "error"
        assert "invalid YAML" in results[0].message


class TestCliRunValidate:
    """Tests for the CLI's _run_validate function."""

    def test_valid_registry_exits_zero(self, tmp_path: Path) -> None:
        from pytyche.segments.__main__ import _run_validate

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        assert _run_validate(tmp_path) == 0

    def test_valid_registry_prints_count(self, tmp_path: Path, capsys) -> None:
        from pytyche.segments.__main__ import _run_validate

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        _run_validate(tmp_path)
        captured = capsys.readouterr()
        assert "1 valid definition" in captured.out

    def test_invalid_registry_exits_nonzero(self, tmp_path: Path) -> None:
        from pytyche.segments.__main__ import _run_validate

        bad_yaml = textwrap.dedent("""\
            key: is_mobile
            description: Some segment.
            rules:
              condition:
                signal: device_type
                equals: mobile
        """)
        write_yaml(tmp_path, "bad.yaml", bad_yaml)
        assert _run_validate(tmp_path) == 1

    def test_malformed_yaml_exits_nonzero(self, tmp_path: Path) -> None:
        from pytyche.segments.__main__ import _run_validate

        write_yaml(tmp_path, "bad.yaml", "key: [\ninvalid yaml")
        assert _run_validate(tmp_path) == 1

    def test_malformed_yaml_prints_error(self, tmp_path: Path, capsys) -> None:
        from pytyche.segments.__main__ import _run_validate

        write_yaml(tmp_path, "bad.yaml", "key: [\ninvalid yaml")
        _run_validate(tmp_path)
        captured = capsys.readouterr()
        assert "ERROR" in captured.err
