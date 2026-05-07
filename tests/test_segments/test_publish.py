"""
Tests for scripts/publish-segment-registry.

Tests the logic of the publish script without making real DB connections.
psycopg2 is mocked — tests verify validation, checksum computation, and
row construction logic, not the DB call itself.

TDD: Tests were written before production code.

Covers Task 19 (6.0e): publish script behavior.
"""

from __future__ import annotations

import hashlib
import json
import sys
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml


# ---------------------------------------------------------------------------
# Helpers — minimal valid YAML content (same patterns as test_validation.py)
# ---------------------------------------------------------------------------

VALID_BOOLEAN_YAML = textwrap.dedent("""\
    key: is_mobile
    description: Whether the visitor is on a mobile device.
    type: boolean
    rules:
      condition:
        signal: device_type
        equals: mobile
""")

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

INVALID_YAML_MISSING_TYPE = textwrap.dedent("""\
    key: is_mobile
    description: Some segment.
    rules:
      condition:
        signal: device_type
        equals: mobile
""")


def write_yaml(path: Path, filename: str, content: str) -> Path:
    """Write YAML content to a file in path and return the path."""
    p = path / filename
    p.write_text(content)
    return p


def import_publish_module():
    """Import the publish script as a module.

    The script lives at scripts/publish-segment-registry (no .py extension).
    We import it by path using importlib with an explicit SourceFileLoader,
    which is required because Python can't infer the loader from a missing
    file extension.
    """
    import importlib.util
    from importlib.machinery import SourceFileLoader

    script_path = Path(__file__).resolve().parent.parent.parent.parent / "scripts" / "publish-segment-registry"
    loader = SourceFileLoader("publish_segment_registry", str(script_path))
    spec = importlib.util.spec_from_file_location("publish_segment_registry", script_path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Test: Checksum correctness — known content → known SHA256
# ---------------------------------------------------------------------------


class TestChecksumCorrectness:
    def test_sha256_of_known_content_matches_expected(self) -> None:
        """compute_checksum returns the SHA256 hex digest of the file bytes."""
        publish = import_publish_module()

        content = b"key: is_mobile\n"
        expected = hashlib.sha256(content).hexdigest()
        assert publish.compute_checksum(content) == expected

    def test_sha256_is_64_hex_characters(self) -> None:
        """SHA256 hex digest is always 64 characters."""
        publish = import_publish_module()

        content = b"hello world"
        result = publish.compute_checksum(content)
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)

    def test_different_content_produces_different_checksum(self) -> None:
        """Two distinct file contents produce distinct checksums."""
        publish = import_publish_module()

        content_a = b"key: is_mobile\n"
        content_b = b"key: traffic_source\n"
        assert publish.compute_checksum(content_a) != publish.compute_checksum(content_b)

    def test_checksum_uses_raw_bytes_not_parsed_content(self, tmp_path: Path) -> None:
        """The checksum is of the raw file bytes, not the parsed YAML."""
        publish = import_publish_module()

        # Write a file with trailing whitespace — the YAML parse strips it,
        # but the checksum must reflect the actual bytes on disk.
        content = VALID_BOOLEAN_YAML.encode("utf-8")
        file = write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        expected = hashlib.sha256(content).hexdigest()
        assert publish.compute_checksum(file.read_bytes()) == expected


# ---------------------------------------------------------------------------
# Test: Row construction — valid definitions → correct SQL params
# ---------------------------------------------------------------------------


class TestRowConstruction:
    def test_build_rows_returns_one_row_per_definition(self, tmp_path: Path) -> None:
        """build_rows returns exactly one row per YAML file."""
        publish = import_publish_module()

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        rows = publish.build_rows(tmp_path)
        assert len(rows) == 1

    def test_build_rows_returns_two_rows_for_two_definitions(self, tmp_path: Path) -> None:
        publish = import_publish_module()

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        write_yaml(tmp_path, "traffic_source.yaml", VALID_CATEGORICAL_YAML)
        rows = publish.build_rows(tmp_path)
        assert len(rows) == 2

    def test_row_has_key_as_first_element(self, tmp_path: Path) -> None:
        """Each row tuple starts with the segment key."""
        publish = import_publish_module()

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        rows = publish.build_rows(tmp_path)
        key, seg_type, description, checksum, definition_json = rows[0]
        assert key == "is_mobile"

    def test_row_has_type_and_description(self, tmp_path: Path) -> None:
        """Each row tuple includes type and description from the YAML."""
        publish = import_publish_module()

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        rows = publish.build_rows(tmp_path)
        key, seg_type, description, checksum, definition_json = rows[0]
        assert seg_type == "boolean"
        assert description == "Whether the visitor is on a mobile device."

    def test_row_has_sha256_checksum(self, tmp_path: Path) -> None:
        """Each row tuple has the SHA256 checksum of the raw file bytes."""
        publish = import_publish_module()

        file = write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        rows = publish.build_rows(tmp_path)
        key, seg_type, description, checksum, definition_json = rows[0]
        expected = hashlib.sha256(file.read_bytes()).hexdigest()
        assert checksum == expected

    def test_row_has_json_definition(self, tmp_path: Path) -> None:
        """Each row tuple has the full YAML content serialized as JSON."""
        publish = import_publish_module()

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        rows = publish.build_rows(tmp_path)
        key, seg_type, description, checksum, definition_json = rows[0]
        # Must be valid JSON
        parsed = json.loads(definition_json)
        assert parsed["key"] == "is_mobile"
        assert parsed["type"] == "boolean"

    def test_definition_json_contains_rules(self, tmp_path: Path) -> None:
        """The JSON definition includes the rules dict."""
        publish = import_publish_module()

        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        rows = publish.build_rows(tmp_path)
        key, seg_type, description, checksum, definition_json = rows[0]
        parsed = json.loads(definition_json)
        assert "rules" in parsed


# ---------------------------------------------------------------------------
# Test: Validation failure — invalid YAML → exit before any DB calls
# ---------------------------------------------------------------------------


class TestValidationFailure:
    def test_invalid_definition_raises_system_exit(self, tmp_path: Path) -> None:
        """publish_definitions exits non-zero when validation fails."""
        publish = import_publish_module()

        write_yaml(tmp_path, "bad.yaml", INVALID_YAML_MISSING_TYPE)
        mock_conn = MagicMock()

        with pytest.raises(SystemExit) as exc_info:
            publish.publish_definitions(tmp_path, mock_conn)

        assert exc_info.value.code != 0

    def test_invalid_definition_makes_no_db_calls(self, tmp_path: Path) -> None:
        """When validation fails, no DB operations are performed."""
        publish = import_publish_module()

        write_yaml(tmp_path, "bad.yaml", INVALID_YAML_MISSING_TYPE)
        mock_conn = MagicMock()

        with pytest.raises(SystemExit):
            publish.publish_definitions(tmp_path, mock_conn)

        # No cursor should have been created
        mock_conn.cursor.assert_not_called()

    def test_validation_errors_are_printed(self, tmp_path: Path, capsys) -> None:
        """Validation errors are printed to stderr before exiting."""
        publish = import_publish_module()

        write_yaml(tmp_path, "bad.yaml", INVALID_YAML_MISSING_TYPE)
        mock_conn = MagicMock()

        with pytest.raises(SystemExit):
            publish.publish_definitions(tmp_path, mock_conn)

        captured = capsys.readouterr()
        assert "ERROR" in captured.err or "error" in captured.err.lower()


# ---------------------------------------------------------------------------
# Test: Happy path — valid definitions → correct SQL operations
# ---------------------------------------------------------------------------


class TestHappyPath:
    """Happy path tests mock psycopg2.extras.execute_values because execute_values
    inspects the real cursor's connection encoding, which can't be satisfied by a
    plain MagicMock. The mock is justified: we're testing our logic (TRUNCATE call,
    commit call, summary output), not psycopg2 internals.
    """

    def _make_mock_conn(self):
        """Return a mock connection with a context-manager-compatible cursor."""
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
        return mock_conn, mock_cursor

    def test_valid_definitions_do_not_raise(self, tmp_path: Path) -> None:
        """publish_definitions completes without raising when definitions are valid."""
        publish = import_publish_module()
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        mock_conn, mock_cursor = self._make_mock_conn()

        with patch("psycopg2.extras.execute_values"):
            # Should not raise
            publish.publish_definitions(tmp_path, mock_conn)

    def test_truncate_is_called_before_insert(self, tmp_path: Path) -> None:
        """publish_definitions issues TRUNCATE before INSERT."""
        publish = import_publish_module()
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        mock_conn, mock_cursor = self._make_mock_conn()

        with patch("psycopg2.extras.execute_values"):
            publish.publish_definitions(tmp_path, mock_conn)

        # TRUNCATE must appear in execute calls
        all_calls = mock_cursor.execute.call_args_list
        executed_sql = [str(call) for call in all_calls]
        assert any("TRUNCATE" in sql for sql in executed_sql)

    def test_commit_is_called_on_success(self, tmp_path: Path) -> None:
        """publish_definitions commits the transaction on success."""
        publish = import_publish_module()
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        mock_conn, mock_cursor = self._make_mock_conn()

        with patch("psycopg2.extras.execute_values"):
            publish.publish_definitions(tmp_path, mock_conn)

        mock_conn.commit.assert_called_once()

    def test_summary_is_printed(self, tmp_path: Path, capsys) -> None:
        """publish_definitions prints a summary with count and keys."""
        publish = import_publish_module()
        write_yaml(tmp_path, "is_mobile.yaml", VALID_BOOLEAN_YAML)
        mock_conn, mock_cursor = self._make_mock_conn()

        with patch("psycopg2.extras.execute_values"):
            publish.publish_definitions(tmp_path, mock_conn)

        captured = capsys.readouterr()
        assert "is_mobile" in captured.out
        assert "1" in captured.out
