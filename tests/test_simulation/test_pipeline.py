"""
Tests for run_simulation_pipeline() — pipeline orchestration helper.

Task 13.2: Unit tests covering orchestration logic and error handling.
Tasks 12.1-12.3: @slow E2E tests (added later) will live in this file too.
"""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, call, patch

import pytest
import sqlalchemy as sa

from pytyche.simulation.scenarios import run_simulation_pipeline
from pytyche.simulation.events import SIM_WEBSITE_ID


# ---------------------------------------------------------------------------
# Shared SQLite helpers (reused from test_events.py pattern)
# ---------------------------------------------------------------------------


def _make_sqlite_engine() -> sa.engine.Engine:
    """Create an in-memory SQLite engine with the three Umami tables."""
    engine = sa.create_engine("sqlite:///:memory:")
    meta = sa.MetaData()

    sa.Table(
        "session",
        meta,
        sa.Column("session_id", sa.String, primary_key=True),
        sa.Column("website_id", sa.String, nullable=False),
        sa.Column("created_at", sa.DateTime),
        sa.Column("browser", sa.String),
        sa.Column("os", sa.String),
        sa.Column("device", sa.String),
        sa.Column("screen", sa.String),
        sa.Column("language", sa.String),
        sa.Column("country", sa.String),
        sa.Column("region", sa.String),
        sa.Column("city", sa.String),
    )

    sa.Table(
        "website_event",
        meta,
        sa.Column("event_id", sa.String, primary_key=True),
        sa.Column("website_id", sa.String, nullable=False),
        sa.Column("session_id", sa.String),
        sa.Column("created_at", sa.DateTime),
        sa.Column("url_path", sa.String),
        sa.Column("url_query", sa.String),
        sa.Column("referrer_path", sa.String),
        sa.Column("referrer_query", sa.String),
        sa.Column("referrer_domain", sa.String),
        sa.Column("page_title", sa.String),
        sa.Column("event_type", sa.Integer),
        sa.Column("event_name", sa.String),
        sa.Column("visit_id", sa.String),
        sa.Column("hostname", sa.String),
        sa.Column("utm_source", sa.String),
        sa.Column("utm_medium", sa.String),
        sa.Column("utm_campaign", sa.String),
        sa.Column("utm_content", sa.String),
        sa.Column("utm_term", sa.String),
    )

    sa.Table(
        "event_data",
        meta,
        sa.Column("website_event_id", sa.String),
        sa.Column("data_key", sa.String),
        sa.Column("string_value", sa.String),
        sa.Column("number_value", sa.Float),
        sa.Column("date_value", sa.DateTime),
        sa.Column("data_type", sa.Integer),
    )

    meta.create_all(engine)
    return engine


def _count_rows(engine: sa.engine.Engine, table_name: str) -> int:
    with engine.connect() as conn:
        result = conn.execute(sa.text(f"SELECT COUNT(*) FROM {table_name}"))
        return result.scalar()


_SEGMENTS = {
    "new": {
        "pct": 0.6,
        "base_conv": 0.08,
        "treatment_effect": 0.02,
        "aov_mu": 3.81,
        "aov_sigma": 0.5,
        "session_propensity": 1.2,
        "browse_depth": 2.0,
    },
    "returning": {
        "pct": 0.4,
        "base_conv": 0.15,
        "treatment_effect": 0.08,
        "aov_mu": 4.50,
        "aov_sigma": 0.4,
        "session_propensity": 2.5,
        "browse_depth": 4.0,
    },
}


# ---------------------------------------------------------------------------
# Test: function exists with expected signature
# ---------------------------------------------------------------------------


class TestRunSimulationPipelineSignature:
    """Verify run_simulation_pipeline exists and is importable."""

    def test_function_is_importable(self) -> None:
        from pytyche.simulation.scenarios import run_simulation_pipeline
        assert callable(run_simulation_pipeline)

    def test_function_accepts_engine_keyword_argument(self) -> None:
        """Function must accept engine as a keyword-only argument."""
        import inspect
        from pytyche.simulation.scenarios import run_simulation_pipeline
        sig = inspect.signature(run_simulation_pipeline)
        assert "engine" in sig.parameters
        # All parameters should be keyword-only (the signature uses *)
        for name, param in sig.parameters.items():
            assert param.kind in (
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.VAR_KEYWORD,
            ), f"Parameter {name!r} is not keyword-only"

    def test_function_has_dbt_command_parameter_with_default(self) -> None:
        import inspect
        from pytyche.simulation.scenarios import run_simulation_pipeline
        sig = inspect.signature(run_simulation_pipeline)
        assert "dbt_command" in sig.parameters
        default = sig.parameters["dbt_command"].default
        assert default is not inspect.Parameter.empty
        assert "dbt" in default

    def test_function_has_cleanup_after_parameter(self) -> None:
        import inspect
        from pytyche.simulation.scenarios import run_simulation_pipeline
        sig = inspect.signature(run_simulation_pipeline)
        assert "cleanup_after" in sig.parameters
        assert sig.parameters["cleanup_after"].default is True


# ---------------------------------------------------------------------------
# Test: raises CalledProcessError on dbt failure
# ---------------------------------------------------------------------------


class TestRunSimulationPipelineDbTFailure:
    """Verify that a non-zero dbt exit code propagates as an exception."""

    def test_raises_on_dbt_nonzero_exit(self) -> None:
        engine = _make_sqlite_engine()

        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                returncode=1,
                cmd="dbt run",
                stderr=b"dbt error",
            )
            with pytest.raises(subprocess.CalledProcessError):
                run_simulation_pipeline(
                    engine=engine,
                    segments=_SEGMENTS,
                    n_visitors=10,
                    duration_days=3,
                    dbt_command="dbt run",
                    # We never reach load_experiment, so we don't need
                    # to mock it here.
                )


# ---------------------------------------------------------------------------
# Test: cleanup before write + full orchestration (mocked dbt + load_experiment)
# ---------------------------------------------------------------------------


_MOCK_EXPERIMENT_DATA = MagicMock()
_MOCK_EXPERIMENT_DATA.experiment_id = "sim-exp"


class TestRunSimulationPipelineOrchestration:
    """Verify orchestration: cleanup → write → dbt → load_experiment."""

    def _run_with_mocks(
        self,
        engine: sa.engine.Engine,
        *,
        cleanup_after: bool = True,
    ):
        """Run pipeline with subprocess and load_experiment mocked out."""
        with (
            patch("subprocess.run") as mock_subprocess,
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ) as mock_load,
        ):
            mock_subprocess.return_value = MagicMock(returncode=0)
            result = run_simulation_pipeline(
                engine=engine,
                segments=_SEGMENTS,
                n_visitors=20,
                duration_days=3,
                seed=42,
                dbt_command="dbt run --fake",
                cleanup_after=cleanup_after,
            )
        return result, mock_subprocess, mock_load

    def test_returns_experiment_data(self) -> None:
        engine = _make_sqlite_engine()
        result, _, _ = self._run_with_mocks(engine)
        assert result is _MOCK_EXPERIMENT_DATA

    def test_events_are_written_to_db_before_dbt(self) -> None:
        """Events must be in the DB when dbt is called (write happens before subprocess)."""
        engine = _make_sqlite_engine()
        events_at_dbt_call: list[int] = []

        def capture_event_count(*args, **kwargs):
            events_at_dbt_call.append(_count_rows(engine, "website_event"))
            return MagicMock(returncode=0)

        with (
            patch("subprocess.run", side_effect=capture_event_count),
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ),
        ):
            run_simulation_pipeline(
                engine=engine,
                segments=_SEGMENTS,
                n_visitors=20,
                duration_days=3,
                dbt_command="dbt run",
                cleanup_after=False,
            )

        assert len(events_at_dbt_call) == 1
        assert events_at_dbt_call[0] > 0, (
            "Expected events in DB when dbt was called, but found 0"
        )

    def test_cleanup_before_write_removes_prior_sim_data(self) -> None:
        """Stale sim rows must be removed before the new batch is written."""
        engine = _make_sqlite_engine()

        # Pre-populate stale sim data
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "stale-session", "wid": SIM_WEBSITE_ID},
            )

        assert _count_rows(engine, "session") == 1, "Precondition: stale row exists"

        with (
            patch("subprocess.run") as mock_subprocess,
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ),
        ):
            mock_subprocess.return_value = MagicMock(returncode=0)
            run_simulation_pipeline(
                engine=engine,
                segments=_SEGMENTS,
                n_visitors=10,
                duration_days=2,
                dbt_command="dbt run",
                cleanup_after=False,
            )

        # Stale session row should have been replaced; new rows present
        count = _count_rows(engine, "session")
        assert count > 0, "Expected new session rows after pipeline run"
        # Verify it's fresh data: stale-session must be gone
        with engine.connect() as conn:
            result = conn.execute(
                sa.text("SELECT session_id FROM session WHERE session_id = 'stale-session'")
            )
            rows = result.fetchall()
        assert len(rows) == 0, "Stale session row was not removed by cleanup"

    def test_cleanup_after_load_when_cleanup_after_true(self) -> None:
        """With cleanup_after=True, sim rows are removed after load_experiment."""
        engine = _make_sqlite_engine()

        with (
            patch("subprocess.run") as mock_subprocess,
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ),
        ):
            mock_subprocess.return_value = MagicMock(returncode=0)
            run_simulation_pipeline(
                engine=engine,
                segments=_SEGMENTS,
                n_visitors=10,
                duration_days=2,
                dbt_command="dbt run",
                cleanup_after=True,
            )

        # After cleanup_after=True, sim rows should be gone
        assert _count_rows(engine, "session") == 0
        assert _count_rows(engine, "website_event") == 0

    def test_no_cleanup_after_load_when_cleanup_after_false(self) -> None:
        """With cleanup_after=False, sim rows remain in DB after load."""
        engine = _make_sqlite_engine()

        with (
            patch("subprocess.run") as mock_subprocess,
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ),
        ):
            mock_subprocess.return_value = MagicMock(returncode=0)
            run_simulation_pipeline(
                engine=engine,
                segments=_SEGMENTS,
                n_visitors=10,
                duration_days=2,
                dbt_command="dbt run",
                cleanup_after=False,
            )

        # With cleanup_after=False, sim rows should still be there
        assert _count_rows(engine, "session") > 0

    def test_subprocess_called_with_correct_command(self) -> None:
        """subprocess.run must be called with the dbt_command string."""
        engine = _make_sqlite_engine()
        custom_cmd = "echo dbt-mock-run"

        with (
            patch("subprocess.run") as mock_subprocess,
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ),
        ):
            mock_subprocess.return_value = MagicMock(returncode=0)
            run_simulation_pipeline(
                engine=engine,
                segments=_SEGMENTS,
                n_visitors=10,
                duration_days=2,
                dbt_command=custom_cmd,
            )

        mock_subprocess.assert_called_once()
        call_args = mock_subprocess.call_args
        # First positional arg should be the command string
        assert call_args.args[0] == custom_cmd or call_args.kwargs.get("args") == custom_cmd

    def test_subprocess_called_with_shell_true_and_check_true(self) -> None:
        """subprocess.run must use shell=True and check=True."""
        engine = _make_sqlite_engine()

        with (
            patch("subprocess.run") as mock_subprocess,
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ),
        ):
            mock_subprocess.return_value = MagicMock(returncode=0)
            run_simulation_pipeline(
                engine=engine,
                segments=_SEGMENTS,
                n_visitors=10,
                duration_days=2,
                dbt_command="dbt run",
            )

        mock_subprocess.assert_called_once()
        _, kwargs = mock_subprocess.call_args
        assert kwargs.get("shell") is True, "Expected shell=True"
        assert kwargs.get("check") is True, "Expected check=True"

    def test_load_experiment_called_with_engine_and_experiment_id(self) -> None:
        """load_experiment must be called with the engine and experiment_id."""
        engine = _make_sqlite_engine()

        with (
            patch("subprocess.run") as mock_subprocess,
            patch(
                "pytyche.simulation.scenarios.load_experiment",
                return_value=_MOCK_EXPERIMENT_DATA,
            ) as mock_load,
        ):
            mock_subprocess.return_value = MagicMock(returncode=0)
            run_simulation_pipeline(
                engine=engine,
                experiment_id="test-sim-exp",
                segments=_SEGMENTS,
                n_visitors=10,
                duration_days=2,
                dbt_command="dbt run",
            )

        mock_load.assert_called_once()
        call_kwargs = mock_load.call_args.kwargs
        assert call_kwargs.get("engine") is engine
        assert call_kwargs.get("experiment_id") == "test-sim-exp"
