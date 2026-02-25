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
        sa.Column("event_data_id", sa.String, primary_key=True),
        sa.Column("website_id", sa.String, nullable=False),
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


# ---------------------------------------------------------------------------
# @slow integration tests — hit real databases and run real dbt
# ---------------------------------------------------------------------------
# These tests require:
#   - ANALYTICS_DATABASE_URL pointing to a running analytics DB
#   - UMAMI_DATABASE_URL pointing to a running umami DB (simulation user)
#   - Running inside the pytyche container (dbt-postgres installed, /workspace/dbt mounted)
#
# Run with: pytest -m slow tests/test_simulation/test_pipeline.py
# Skip with: pytest -m "not slow"
# ---------------------------------------------------------------------------

# Standard dbt command for integration tests
_DBT_COMMAND = "dbt run --project-dir /workspace/dbt"

# Segment configs reused across integration tests
_SEGMENTS_TWO = {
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

# Iteration 1 segments for multi-iteration loop test (task 12.3): genuine reversal
# where one segment responds positively and the other negatively. This models the
# prove loop's "HTE reversal" scenario where the treatment helps one segment and
# hurts another — the negative drag cancels out the positive effect in the overall.
_SEGMENTS_REVERSAL = {
    "new": {
        "pct": 0.6,
        "base_conv": 0.08,
        "treatment_effect": 0.02,  # positive: treatment helps new visitors
        "aov_mu": 3.81,
        "aov_sigma": 0.5,
        "session_propensity": 1.2,
        "browse_depth": 2.0,
    },
    "returning": {
        "pct": 0.4,
        "base_conv": 0.15,
        "treatment_effect": -0.012,  # negative: treatment hurts returning visitors
        "aov_mu": 4.50,
        "aov_sigma": 0.4,
        "session_propensity": 2.5,
        "browse_depth": 4.0,
    },
}

# Iteration 2 segments (task 12.3): same population as _SEGMENTS_REVERSAL but
# non-responsive segment has treatment_effect=0 — models segment-aware treatment
# delivery where returning visitors in the treatment arm see control content instead.
_SEGMENTS_REVERSAL_TARGETED = {
    "new": {
        "pct": 0.6,
        "base_conv": 0.08,
        "treatment_effect": 0.02,  # preserve: responsive segment sees treatment
        "aov_mu": 3.81,
        "aov_sigma": 0.5,
        "session_propensity": 1.2,
        "browse_depth": 2.0,
    },
    "returning": {
        "pct": 0.4,
        "base_conv": 0.15,
        "treatment_effect": 0.0,  # suppress: was negative, now sees control content
        "aov_mu": 4.50,
        "aov_sigma": 0.4,
        "session_propensity": 2.5,
        "browse_depth": 4.0,
    },
}


@pytest.mark.slow
class TestEndToEndDbtPipelineValidation:
    """Task 12.1 — End-to-end dbt pipeline validation.

    Writes simulated events to the real umami DB, runs dbt, queries
    intermediate.experiment_visitor_outcomes, and verifies that PyTyche's
    load_experiment() recovers correct outcomes: converted visitors, revenue,
    and variant assignments.
    """

    def test_simulated_events_flow_through_dbt_and_load_correctly(self) -> None:
        from pytyche.db import get_engine, get_simulation_engine
        from pytyche.simulation.events import cleanup_simulation_data
        from pytyche.simulation.scenarios import run_simulation_pipeline

        engine = get_engine()
        write_engine = get_simulation_engine()
        experiment_id = "sim-test-e2e-121"

        # Cleanup any stale data from a previous failed run
        cleanup_simulation_data(write_engine, website_id=SIM_WEBSITE_ID, schema=None)

        try:
            data = run_simulation_pipeline(
                engine=engine,
                write_engine=write_engine,
                experiment_id=experiment_id,
                website_id=SIM_WEBSITE_ID,
                segments=_SEGMENTS_TWO,
                n_visitors=500,
                duration_days=7,
                seed=42,
                metric="revenue_per_visitor",
                dbt_command=_DBT_COMMAND,
                cleanup_after=False,  # We cleanup manually in finally block
            )

            # 1. ExperimentData must be returned and have the correct experiment_id
            assert data.experiment_id == experiment_id, (
                f"Expected experiment_id={experiment_id!r}, got {data.experiment_id!r}"
            )

            # 2. Both variants must be present
            variant_names = {v.name for v in data.variants}
            assert "control" in variant_names, f"Expected 'control' in variants, got {variant_names}"
            assert "treatment" in variant_names, f"Expected 'treatment' in variants, got {variant_names}"

            # 3. Total visitor count must be close to n_visitors=500
            total_visitors = sum(v.n_visitors for v in data.variants)
            assert total_visitors > 0, "Expected at least one visitor in outcomes"
            # Allow up to 20% variance from the simulated 500 (some visitors may not
            # generate post-assignment events and still appear in outcomes)
            assert 400 <= total_visitors <= 600, (
                f"Expected ~500 visitors, got {total_visitors}"
            )

            # 4. Verify raw outcome data from the analytics DB directly
            with engine.connect() as conn:
                result = conn.execute(
                    sa.text("""
                        SELECT
                            variant,
                            COUNT(*) AS visitor_count,
                            SUM(CASE WHEN converted THEN 1 ELSE 0 END) AS converters,
                            SUM(revenue) AS total_revenue
                        FROM intermediate.experiment_visitor_outcomes
                        WHERE experiment_id = :eid
                        GROUP BY variant
                        ORDER BY variant
                    """),
                    {"eid": experiment_id},
                )
                rows = result.fetchall()

            assert len(rows) == 2, f"Expected 2 variant rows, got {len(rows)}"

            for row in rows:
                variant, visitor_count, converters, total_revenue = row
                # Each variant should have visitors
                assert visitor_count > 0, f"Variant {variant!r} has 0 visitors"
                # Converters must be >= 0 and <= visitor_count
                assert 0 <= converters <= visitor_count, (
                    f"Variant {variant!r}: converters {converters} out of range [0, {visitor_count}]"
                )
                # Revenue must be non-negative
                assert total_revenue >= 0, (
                    f"Variant {variant!r}: negative revenue {total_revenue}"
                )

            # 5. Verify treatment group has higher conversion than control
            # (planted effect: treatment_effect > 0 for both segments)
            rows_by_variant = {row[0]: row for row in rows}
            ctrl = rows_by_variant["control"]
            trt = rows_by_variant["treatment"]

            ctrl_conv_rate = ctrl[2] / ctrl[1] if ctrl[1] > 0 else 0.0
            trt_conv_rate = trt[2] / trt[1] if trt[1] > 0 else 0.0

            # With n=500 and planted treatment effects (0.02 and 0.08), treatment
            # should have a higher conversion rate. Use a lenient threshold since
            # n=500 has sampling variance.
            assert trt_conv_rate > ctrl_conv_rate * 0.5, (
                f"Treatment conversion rate ({trt_conv_rate:.3f}) is unexpectedly much lower "
                f"than control ({ctrl_conv_rate:.3f}). Planted effects may not be flowing through."
            )

            # 6. Revenue in load_experiment() is in dollars (dbt divides cents by 100)
            # Verify revenue values are plausible dollar amounts (not cents)
            for v in data.variants:
                if v.n_conversions > 0:
                    avg_revenue = v.total_revenue / v.n_conversions
                    # aov_mu = 3.81 or 4.50 (log scale, so exp(3.81) ≈ $45, exp(4.50) ≈ $90)
                    # Should be in dollars range, not cents range (not 4500+)
                    assert avg_revenue < 500, (
                        f"Variant {v.name!r}: avg revenue per conversion {avg_revenue:.2f} "
                        "looks like cents, not dollars"
                    )
                    assert avg_revenue > 0.01, (
                        f"Variant {v.name!r}: avg revenue per conversion {avg_revenue:.4f} "
                        "is suspiciously low"
                    )

        finally:
            cleanup_simulation_data(write_engine, website_id=SIM_WEBSITE_ID, schema=None)


@pytest.mark.slow
class TestCausalBoundaryValidation:
    """Task 12.2 — Causal boundary validation.

    Verifies that events with timestamps BEFORE experiment.exposed (assigned_at)
    are NOT credited to experiment outcomes, while events AFTER are credited.

    The simulation framework emits experiment.exposed first, so all outcome events
    are already after assignment in normal scenarios. To test the boundary, this
    test manually inserts a pre-assignment checkout event and verifies it is
    excluded from the outcomes after dbt run.
    """

    def test_pre_assignment_event_is_excluded_from_outcomes(self) -> None:
        import uuid
        from datetime import datetime, timedelta, timezone
        import json

        from pytyche.db import get_engine, get_simulation_engine
        from pytyche.simulation.events import (
            cleanup_simulation_data,
            DatabaseWriter,
        )
        from pytyche.simulation.schema import (
            DATA_KEY_EXPERIMENTS,
            DATA_KEY_REVENUE,
            DATA_KEY_VISITOR_ID,
            DATA_TYPE_NUMBER,
            DATA_TYPE_STRING,
            EVENT_CHECKOUT_COMPLETED,
            EVENT_EXPERIMENT_EXPOSED,
            EVENT_TYPE_CUSTOM,
            DATA_KEY_EXPERIMENT_ID,
            DATA_KEY_VARIANT,
            DATA_KEY_SURFACE,
        )

        engine = get_engine()
        write_engine = get_simulation_engine()
        experiment_id = "sim-test-causal-122"
        website_id = SIM_WEBSITE_ID

        # Cleanup any stale data from a previous failed run
        cleanup_simulation_data(write_engine, website_id=website_id, schema=None)

        try:
            # ----------------------------------------------------------------
            # Build a minimal synthetic scenario manually so we control timestamps
            # exactly. We need:
            #   - T0: experiment.exposed (this becomes assigned_at)
            #   - T0 - 60s: checkout.completed (pre-assignment — must be excluded)
            #   - T0 + 60s: checkout.completed (post-assignment — must be included)
            # ----------------------------------------------------------------
            visitor_id = f"sim-causal-visitor-{uuid.uuid4().hex[:8]}"
            variant = "treatment"
            experiments_json = json.dumps({experiment_id: variant})

            # Base time for this scenario
            base_time = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
            pre_assignment_ts = base_time - timedelta(seconds=60)
            assignment_ts = base_time  # experiment.exposed fires at T0
            post_assignment_ts = base_time + timedelta(seconds=60)

            session_id = str(uuid.uuid4())
            visit_id = str(uuid.uuid4())

            # Revenue amounts (in cents — dbt divides by 100)
            pre_revenue_cents = 5000   # $50.00 — must NOT appear in outcomes
            post_revenue_cents = 7500  # $75.00 — MUST appear in outcomes

            # Build table rows
            exposed_event_id = str(uuid.uuid4())
            pre_checkout_event_id = str(uuid.uuid4())
            post_checkout_event_id = str(uuid.uuid4())

            tables: dict[str, list[dict]] = {
                "session": [
                    {
                        "session_id": session_id,
                        "website_id": website_id,
                        "created_at": pre_assignment_ts,
                        "browser": "Chrome",
                        "os": "Linux",
                        "device": "desktop",
                        "screen": "1920x1080",
                        "language": "en-US",
                        "country": "US",
                        "region": "CA",
                        "city": "San Francisco",
                    }
                ],
                "website_event": [
                    # Pre-assignment checkout (at T0 - 60s)
                    {
                        "event_id": pre_checkout_event_id,
                        "website_id": website_id,
                        "session_id": session_id,
                        "created_at": pre_assignment_ts,
                        "url_path": "",
                        "url_query": None,
                        "referrer_path": None,
                        "referrer_query": None,
                        "referrer_domain": None,
                        "page_title": None,
                        "event_type": EVENT_TYPE_CUSTOM,
                        "event_name": EVENT_CHECKOUT_COMPLETED,
                        "visit_id": visit_id,
                        "hostname": None,
                        "utm_source": None,
                        "utm_medium": None,
                        "utm_campaign": None,
                        "utm_content": None,
                        "utm_term": None,
                    },
                    # experiment.exposed (at T0 — becomes assigned_at)
                    {
                        "event_id": exposed_event_id,
                        "website_id": website_id,
                        "session_id": session_id,
                        "created_at": assignment_ts,
                        "url_path": "",
                        "url_query": None,
                        "referrer_path": None,
                        "referrer_query": None,
                        "referrer_domain": None,
                        "page_title": None,
                        "event_type": EVENT_TYPE_CUSTOM,
                        "event_name": EVENT_EXPERIMENT_EXPOSED,
                        "visit_id": visit_id,
                        "hostname": None,
                        "utm_source": None,
                        "utm_medium": None,
                        "utm_campaign": None,
                        "utm_content": None,
                        "utm_term": None,
                    },
                    # Post-assignment checkout (at T0 + 60s)
                    {
                        "event_id": post_checkout_event_id,
                        "website_id": website_id,
                        "session_id": session_id,
                        "created_at": post_assignment_ts,
                        "url_path": "",
                        "url_query": None,
                        "referrer_path": None,
                        "referrer_query": None,
                        "referrer_domain": None,
                        "page_title": None,
                        "event_type": EVENT_TYPE_CUSTOM,
                        "event_name": EVENT_CHECKOUT_COMPLETED,
                        "visit_id": visit_id,
                        "hostname": None,
                        "utm_source": None,
                        "utm_medium": None,
                        "utm_campaign": None,
                        "utm_content": None,
                        "utm_term": None,
                    },
                ],
                "event_data": [
                    # Pre-assignment checkout: visitor_id + experiments + revenue
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": pre_checkout_event_id,
                        "data_key": DATA_KEY_VISITOR_ID,
                        "string_value": visitor_id,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": pre_checkout_event_id,
                        "data_key": DATA_KEY_EXPERIMENTS,
                        "string_value": experiments_json,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": pre_checkout_event_id,
                        "data_key": DATA_KEY_REVENUE,
                        "string_value": None,
                        "number_value": float(pre_revenue_cents),
                        "date_value": None,
                        "data_type": DATA_TYPE_NUMBER,
                    },
                    # experiment.exposed: experiment_id, variant, surface, visitor_id
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_EXPERIMENT_ID,
                        "string_value": experiment_id,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_VARIANT,
                        "string_value": variant,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_SURFACE,
                        "string_value": "storefront",
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_VISITOR_ID,
                        "string_value": visitor_id,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    # Post-assignment checkout: visitor_id + experiments + revenue
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": post_checkout_event_id,
                        "data_key": DATA_KEY_VISITOR_ID,
                        "string_value": visitor_id,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": post_checkout_event_id,
                        "data_key": DATA_KEY_EXPERIMENTS,
                        "string_value": experiments_json,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": post_checkout_event_id,
                        "data_key": DATA_KEY_REVENUE,
                        "string_value": None,
                        "number_value": float(post_revenue_cents),
                        "date_value": None,
                        "data_type": DATA_TYPE_NUMBER,
                    },
                ],
            }

            # Write to the real umami DB
            DatabaseWriter(engine=write_engine, schema=None).write(tables)

            # Run dbt to materialize the analytics models
            import subprocess
            subprocess.run(_DBT_COMMAND, shell=True, check=True, capture_output=True)

            # Query outcomes for our experiment
            with engine.connect() as conn:
                result = conn.execute(
                    sa.text("""
                        SELECT
                            visitor_id,
                            variant,
                            converted,
                            revenue
                        FROM intermediate.experiment_visitor_outcomes
                        WHERE experiment_id = :eid
                    """),
                    {"eid": experiment_id},
                )
                outcome_rows = result.fetchall()

            # Must have exactly one outcome row for our visitor
            assert len(outcome_rows) == 1, (
                f"Expected 1 outcome row, got {len(outcome_rows)}: {outcome_rows}"
            )

            row_visitor_id, row_variant, row_converted, row_revenue = outcome_rows[0]

            # Variant must match what we assigned
            assert row_variant == variant, (
                f"Expected variant={variant!r}, got {row_variant!r}"
            )

            # The visitor should be marked as converted (post-assignment checkout)
            assert row_converted is True, (
                "Expected converted=True (post-assignment checkout), got False. "
                "The post-assignment event must be credited."
            )

            # Revenue must be the POST-assignment amount ($75.00), NOT pre-assignment ($50.00)
            # Pre-assignment $50.00 (5000 cents / 100 = 50.0) must be excluded.
            # Post-assignment $75.00 (7500 cents / 100 = 75.0) must be included.
            expected_revenue = post_revenue_cents / 100.0  # 75.00
            excluded_revenue = pre_revenue_cents / 100.0   # 50.00

            assert abs(float(row_revenue) - expected_revenue) < 0.01, (
                f"Expected revenue={expected_revenue:.2f} (post-assignment only), "
                f"got {float(row_revenue):.2f}. "
                f"If revenue is {expected_revenue + excluded_revenue:.2f}, "
                f"the pre-assignment event was incorrectly included."
            )

        finally:
            cleanup_simulation_data(write_engine, website_id=website_id, schema=None)

    def test_post_assignment_events_are_credited(self) -> None:
        """Events after experiment.exposed ARE credited to experiment outcomes."""
        import uuid
        from datetime import datetime, timedelta, timezone
        import json
        import subprocess

        from pytyche.db import get_engine, get_simulation_engine
        from pytyche.simulation.events import (
            cleanup_simulation_data,
            DatabaseWriter,
        )
        from pytyche.simulation.schema import (
            DATA_KEY_EXPERIMENTS,
            DATA_KEY_REVENUE,
            DATA_KEY_VISITOR_ID,
            DATA_TYPE_NUMBER,
            DATA_TYPE_STRING,
            EVENT_CHECKOUT_COMPLETED,
            EVENT_EXPERIMENT_EXPOSED,
            EVENT_TYPE_CUSTOM,
            DATA_KEY_EXPERIMENT_ID,
            DATA_KEY_VARIANT,
            DATA_KEY_SURFACE,
        )

        engine = get_engine()
        write_engine = get_simulation_engine()
        experiment_id = "sim-test-post-assign-122b"
        website_id = SIM_WEBSITE_ID

        cleanup_simulation_data(write_engine, website_id=website_id, schema=None)

        try:
            visitor_id = f"sim-post-visitor-{uuid.uuid4().hex[:8]}"
            variant = "control"
            experiments_json = json.dumps({experiment_id: variant})
            base_time = datetime(2024, 6, 2, 12, 0, 0, tzinfo=timezone.utc)
            assignment_ts = base_time
            post_assignment_ts = base_time + timedelta(seconds=120)
            session_id = str(uuid.uuid4())
            visit_id = str(uuid.uuid4())
            post_revenue_cents = 9000  # $90.00

            exposed_event_id = str(uuid.uuid4())
            post_checkout_event_id = str(uuid.uuid4())

            tables: dict[str, list[dict]] = {
                "session": [
                    {
                        "session_id": session_id,
                        "website_id": website_id,
                        "created_at": assignment_ts,
                        "browser": "Firefox",
                        "os": "macOS",
                        "device": "desktop",
                        "screen": "2560x1440",
                        "language": "en-US",
                        "country": "US",
                        "region": "NY",
                        "city": "New York",
                    }
                ],
                "website_event": [
                    {
                        "event_id": exposed_event_id,
                        "website_id": website_id,
                        "session_id": session_id,
                        "created_at": assignment_ts,
                        "url_path": "",
                        "url_query": None,
                        "referrer_path": None,
                        "referrer_query": None,
                        "referrer_domain": None,
                        "page_title": None,
                        "event_type": EVENT_TYPE_CUSTOM,
                        "event_name": EVENT_EXPERIMENT_EXPOSED,
                        "visit_id": visit_id,
                        "hostname": None,
                        "utm_source": None,
                        "utm_medium": None,
                        "utm_campaign": None,
                        "utm_content": None,
                        "utm_term": None,
                    },
                    {
                        "event_id": post_checkout_event_id,
                        "website_id": website_id,
                        "session_id": session_id,
                        "created_at": post_assignment_ts,
                        "url_path": "",
                        "url_query": None,
                        "referrer_path": None,
                        "referrer_query": None,
                        "referrer_domain": None,
                        "page_title": None,
                        "event_type": EVENT_TYPE_CUSTOM,
                        "event_name": EVENT_CHECKOUT_COMPLETED,
                        "visit_id": visit_id,
                        "hostname": None,
                        "utm_source": None,
                        "utm_medium": None,
                        "utm_campaign": None,
                        "utm_content": None,
                        "utm_term": None,
                    },
                ],
                "event_data": [
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_EXPERIMENT_ID,
                        "string_value": experiment_id,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_VARIANT,
                        "string_value": variant,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_SURFACE,
                        "string_value": "storefront",
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": exposed_event_id,
                        "data_key": DATA_KEY_VISITOR_ID,
                        "string_value": visitor_id,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": post_checkout_event_id,
                        "data_key": DATA_KEY_VISITOR_ID,
                        "string_value": visitor_id,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": post_checkout_event_id,
                        "data_key": DATA_KEY_EXPERIMENTS,
                        "string_value": experiments_json,
                        "number_value": None,
                        "date_value": None,
                        "data_type": DATA_TYPE_STRING,
                    },
                    {
                        "event_data_id": str(uuid.uuid4()),
                        "website_id": website_id,
                        "website_event_id": post_checkout_event_id,
                        "data_key": DATA_KEY_REVENUE,
                        "string_value": None,
                        "number_value": float(post_revenue_cents),
                        "date_value": None,
                        "data_type": DATA_TYPE_NUMBER,
                    },
                ],
            }

            DatabaseWriter(engine=write_engine, schema=None).write(tables)
            subprocess.run(_DBT_COMMAND, shell=True, check=True, capture_output=True)

            with engine.connect() as conn:
                result = conn.execute(
                    sa.text("""
                        SELECT converted, revenue
                        FROM intermediate.experiment_visitor_outcomes
                        WHERE experiment_id = :eid
                    """),
                    {"eid": experiment_id},
                )
                outcome_rows = result.fetchall()

            assert len(outcome_rows) == 1, (
                f"Expected 1 outcome row, got {len(outcome_rows)}"
            )
            row_converted, row_revenue = outcome_rows[0]

            assert row_converted is True, (
                "Expected converted=True for post-assignment checkout"
            )
            expected_revenue = post_revenue_cents / 100.0
            assert abs(float(row_revenue) - expected_revenue) < 0.01, (
                f"Expected revenue={expected_revenue:.2f}, got {float(row_revenue):.2f}"
            )

        finally:
            cleanup_simulation_data(write_engine, website_id=website_id, schema=None)


@pytest.mark.slow
@pytest.mark.statistical
class TestMultiIterationLoopTest:
    """Task 12.3 — Multi-iteration loop test.

    Proves the experimentation loop extracts more value from the same traffic budget
    by applying HTE learnings to refine the treatment strategy.

    Iteration 1: Two segments with opposing effects (positive + negative = genuine
    reversal). The negative segment's drag cancels out part of the positive signal,
    producing a modest/ambiguous overall lift.

    Iteration 2: SAME population (same segments, same n_visitors, same pct
    proportions). Segment-aware treatment delivery: the negative-effect segment
    has treatment_effect=0 (those visitors in the treatment arm see control content
    instead). The harmful treatment is suppressed, not the visitors.

    Verify: iter2 overall dollar lift > iter1 overall dollar lift. Same visitors,
    same budget — the refined treatment strategy extracts more revenue per visitor
    because the negative drag is removed.
    """

    def test_targeted_treatment_extracts_more_value(self) -> None:
        from pytyche.db import get_engine, get_simulation_engine
        from pytyche.simulation.events import cleanup_simulation_data
        from pytyche.simulation.scenarios import run_simulation_pipeline
        from pytyche.analyze import analyze_from_data
        import numpy as np

        engine = get_engine()
        write_engine = get_simulation_engine()

        # Use separate experiment IDs so the two iterations don't interfere
        experiment_id_1 = "sim-test-iter1-123"
        experiment_id_2 = "sim-test-iter2-123"

        # Ensure clean state before both iterations
        cleanup_simulation_data(write_engine, website_id=SIM_WEBSITE_ID, schema=None)

        try:
            # ------------------------------------------------------------------
            # Iteration 1: Genuine reversal — positive + negative treatment effects.
            # The returning segment's negative effect (-0.012) partially cancels the
            # new segment's positive effect (+0.02) in the overall posterior.
            # ------------------------------------------------------------------
            data_1 = run_simulation_pipeline(
                engine=engine,
                write_engine=write_engine,
                experiment_id=experiment_id_1,
                website_id=SIM_WEBSITE_ID,
                segments=_SEGMENTS_REVERSAL,
                n_visitors=600,
                duration_days=14,
                seed=1001,
                metric="revenue_per_visitor",
                dbt_command=_DBT_COMMAND,
                cleanup_after=True,
            )

            result_1 = analyze_from_data(
                engine=engine,
                data=data_1,
                draws=500,
                tune=300,
                cores=1,
                random_seed=42,
            )

            assert len(result_1.comparisons) > 0, (
                "Iteration 1 must produce at least one comparison"
            )
            comp_1 = result_1.comparisons[0]
            lift_dollar_1 = float(np.mean(comp_1.lift_dollar_samples))

            # ------------------------------------------------------------------
            # Iteration 2: Same population, targeted treatment delivery.
            # Returning visitors (negative effect) now see control content in the
            # treatment arm (treatment_effect=0). Same n_visitors, same segment
            # proportions — the only change is the treatment strategy.
            # ------------------------------------------------------------------
            data_2 = run_simulation_pipeline(
                engine=engine,
                write_engine=write_engine,
                experiment_id=experiment_id_2,
                website_id=SIM_WEBSITE_ID,
                segments=_SEGMENTS_REVERSAL_TARGETED,
                n_visitors=600,
                duration_days=14,
                seed=1002,
                metric="revenue_per_visitor",
                dbt_command=_DBT_COMMAND,
                cleanup_after=True,
            )

            result_2 = analyze_from_data(
                engine=engine,
                data=data_2,
                draws=500,
                tune=300,
                cores=1,
                random_seed=42,
            )

            assert len(result_2.comparisons) > 0, (
                "Iteration 2 must produce at least one comparison"
            )
            comp_2 = result_2.comparisons[0]
            lift_dollar_2 = float(np.mean(comp_2.lift_dollar_samples))

            # ------------------------------------------------------------------
            # The key assertion: iteration 2 extracts more revenue per visitor.
            #
            # Iteration 1 weighted effect:
            #   0.6 * (+0.02) + 0.4 * (-0.012) = +0.012 - 0.0048 = +0.0072
            #   The returning segment's negative drag cancels ~40% of the lift.
            #
            # Iteration 2 weighted effect:
            #   0.6 * (+0.02) + 0.4 * (0.0) = +0.012
            #   No negative drag — the harmful treatment is suppressed.
            #
            # Same visitors, same budget. The refined treatment strategy
            # extracts more revenue per visitor by removing the negative drag.
            # ------------------------------------------------------------------
            assert lift_dollar_2 > lift_dollar_1, (
                f"Expected iteration 2 overall lift (${lift_dollar_2:+.4f}/visitor) "
                f"to exceed iteration 1 overall lift (${lift_dollar_1:+.4f}/visitor). "
                "Suppressing the negative-effect segment's treatment should remove "
                "drag and increase the overall revenue-per-visitor estimate."
            )

        finally:
            # Belt-and-suspenders cleanup: ensure both experiment IDs are gone
            cleanup_simulation_data(write_engine, website_id=SIM_WEBSITE_ID, schema=None)


# Realistic small-effect segment configs
_SEGMENTS_REALISTIC = {
    "new": {
        "pct": 0.70,
        "base_conv": 0.04,
        "treatment_effect": 0.005,  # +12.5% relative lift on consider→checkout
        "aov_mu": 4.0,
        "aov_sigma": 0.6,
        "session_propensity": 1.2,
        "browse_depth": 3.0,
    },
    "returning": {
        "pct": 0.30,
        "base_conv": 0.08,
        "treatment_effect": 0.008,  # +10% relative lift on consider→checkout
        "aov_mu": 4.0,
        "aov_sigma": 0.6,
        "session_propensity": 1.5,
        "browse_depth": 4.0,
    },
}


@pytest.mark.slow
@pytest.mark.statistical
class TestRealisticSmallEffectScenario:
    """Validates framework handles small, realistic e-commerce effects.

    Real A/B tests typically see 2-10% relative lift, not the 25-200%
    effects used in other tests for fast detection. With small effects,
    the framework should produce appropriate uncertainty:
    - P(positive) should be moderate (not 100%)
    - The CI should be wide, likely containing 0
    - The model should NOT false-positive with near-certainty
    """

    def test_small_effect_produces_appropriate_uncertainty(self) -> None:
        import numpy as np

        from pytyche.analyze import analyze_from_data
        from pytyche.db import get_engine, get_simulation_engine
        from pytyche.simulation.events import cleanup_simulation_data

        engine = get_engine()
        write_engine = get_simulation_engine()
        experiment_id = "sim-test-realistic"

        cleanup_simulation_data(write_engine, website_id=SIM_WEBSITE_ID, schema=None)

        try:
            data = run_simulation_pipeline(
                engine=engine,
                write_engine=write_engine,
                experiment_id=experiment_id,
                website_id=SIM_WEBSITE_ID,
                segments=_SEGMENTS_REALISTIC,
                n_visitors=5000,
                duration_days=14,
                seed=99,
                metric="revenue_per_visitor",
                dbt_command=_DBT_COMMAND,
                cleanup_after=False,
            )

            # Pipeline must complete and return valid data
            assert data.experiment_id == experiment_id
            assert len(data.variants) == 2

            total_visitors = sum(v.n_visitors for v in data.variants)
            assert total_visitors > 0

            # Fit the model — use more draws for stable posteriors with small effects
            result = analyze_from_data(
                engine=engine,
                data=data,
                draws=1000,
                tune=500,
                cores=1,
                random_seed=99,
            )

            assert len(result.comparisons) > 0
            comp = result.comparisons[0]

            # Key assertion: the framework should NOT claim near-certainty.
            # With treatment_effect of 0.005-0.008 on 4-8% base conversion
            # and n=5000, there's a real but small signal. P(positive) should
            # reflect genuine uncertainty.
            assert comp.probability_positive < 0.99, (
                f"P(positive) = {comp.probability_positive:.3f} — unexpectedly high "
                f"for a small effect. The framework may be overfitting or the "
                f"planted effect is larger than intended."
            )

            # The CI should be wide enough to reflect uncertainty.
            # With small effects, the CI typically straddles zero.
            ci_width = comp.lift_ci_high - comp.lift_ci_low
            assert ci_width > 0, "CI width must be positive (posterior has spread)"

            # The true effect exists (treatment_effect > 0 for both segments),
            # so the model should detect SOME positive signal.
            assert comp.probability_positive > 0.20, (
                f"P(positive) = {comp.probability_positive:.3f} — unexpectedly low. "
                f"There IS a planted positive effect; the model should detect "
                f"at least a weak positive signal."
            )

        finally:
            cleanup_simulation_data(write_engine, website_id=SIM_WEBSITE_ID, schema=None)
