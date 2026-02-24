"""
Tests for pytyche.simulation.events — SessionWriter and output strategies.

Task 8.1: Session row generation tests
Task 8.2: Pageview event tests
Task 8.3: Custom event generation tests
Task 8.4: Experiment assignment event tests
Task 8.5: Revenue encoding tests
Task 8.6: Output mode tests

These tests define the contract for SessionWriter, DataFrameWriter, CsvWriter,
and DatabaseWriter. They fail with ImportError until the implementation is written.
"""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from pytyche.simulation.behavior import (
    Action,
    AddToCart,
    Checkout,
    Land,
    ViewProduct,
)
from pytyche.simulation.events import (
    CsvWriter,
    DataFrameWriter,
    DatabaseWriter,
    SessionWriter,
    SIM_WEBSITE_ID,
    cleanup_simulation_data,
)
from pytyche.simulation.profiles import VisitorProfile
from pytyche.simulation.schema import (
    DATA_KEY_EXPERIMENT_ID,
    DATA_KEY_EXPERIMENTS,
    DATA_KEY_REVENUE,
    DATA_KEY_SURFACE,
    DATA_KEY_VARIANT,
    DATA_KEY_VISITOR_ID,
    DATA_TYPE_NUMBER,
    DATA_TYPE_STRING,
    EVENT_CART_ITEM_ADDED,
    EVENT_CHECKOUT_COMPLETED,
    EVENT_EXPERIMENT_EXPOSED,
    EVENT_PRODUCT_VIEWED,
    EVENT_TYPE_CUSTOM,
    EVENT_TYPE_PAGEVIEW,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_BASE_TIMESTAMP = datetime(2024, 1, 15, 10, 0, 0, tzinfo=timezone.utc)
_WEBSITE_ID = "test-website-uuid"
_EXPERIMENT_ID = "test-exp"
_SURFACE = "product_page_cta"


def _make_profile(variant: str = "control") -> VisitorProfile:
    """Create a minimal VisitorProfile for testing."""
    return VisitorProfile(
        visitor_id="test-exp-v0",
        segment="new",
        variant=variant,
        device="desktop",
        browser="TestBrowser/1.0",
        os="Linux x86_64",
        language="en_US",
        country="US",
        region="California",
        city="San Francisco",
        screen="1920x1080",
        session_propensity=1.0,
        browse_depth=2.0,
        purchase_propensity=0.3,
        aov_mu=4.0,
        aov_sigma=0.5,
        treatment_effect=0.1,
    )


def _make_writer(
    actions: list[Action],
    variant: str = "control",
    experiment_id: str = _EXPERIMENT_ID,
    surface: str = _SURFACE,
    website_id: str = _WEBSITE_ID,
) -> SessionWriter:
    """Build a SessionWriter with a single session of the given actions."""
    profile = _make_profile(variant=variant)
    rng = np.random.default_rng(42)
    return SessionWriter(
        profile=profile,
        sessions=[actions],
        experiment_id=experiment_id,
        surface=surface,
        website_id=website_id,
        base_timestamp=_BASE_TIMESTAMP,
        rng=rng,
    )


def _write_rows(
    actions: list[Action],
    variant: str = "control",
    experiment_id: str = _EXPERIMENT_ID,
    surface: str = _SURFACE,
) -> dict[str, list[dict]]:
    """Build a SessionWriter and call write(), returning the row dict."""
    return _make_writer(actions, variant=variant, experiment_id=experiment_id, surface=surface).write()


# ---------------------------------------------------------------------------
# Task 8.1: Session row generation tests
# ---------------------------------------------------------------------------


class TestSessionRowGeneration:
    """Tests that session table rows are produced with correct structure."""

    def test_write_returns_dict_with_required_keys(self) -> None:
        rows = _write_rows([Land()])
        assert set(rows.keys()) == {"session", "website_event", "event_data"}

    def test_one_session_row_per_session(self) -> None:
        rows = _write_rows([Land()])
        assert len(rows["session"]) == 1

    def test_session_row_has_valid_uuid_session_id(self) -> None:
        rows = _write_rows([Land()])
        session_id = rows["session"][0]["session_id"]
        # Must parse as a valid UUID without raising
        parsed = uuid.UUID(session_id)
        assert str(parsed) == session_id

    def test_session_row_website_id_matches_input(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["website_id"] == _WEBSITE_ID

    def test_session_row_created_at_is_datetime(self) -> None:
        rows = _write_rows([Land()])
        created_at = rows["session"][0]["created_at"]
        assert isinstance(created_at, datetime)

    def test_session_row_created_at_not_before_base_timestamp(self) -> None:
        rows = _write_rows([Land()])
        created_at = rows["session"][0]["created_at"]
        assert created_at >= _BASE_TIMESTAMP

    def test_session_row_device_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["device"] == "desktop"

    def test_session_row_browser_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["browser"] == "TestBrowser/1.0"

    def test_session_row_os_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["os"] == "Linux x86_64"

    def test_session_row_screen_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["screen"] == "1920x1080"

    def test_session_row_language_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["language"] == "en_US"

    def test_session_row_country_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["country"] == "US"

    def test_session_row_region_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["region"] == "California"

    def test_session_row_city_from_profile(self) -> None:
        rows = _write_rows([Land()])
        assert rows["session"][0]["city"] == "San Francisco"

    def test_two_sessions_produce_two_session_rows(self) -> None:
        profile = _make_profile()
        rng = np.random.default_rng(42)
        writer = SessionWriter(
            profile=profile,
            sessions=[[Land()], [Land()]],
            experiment_id=_EXPERIMENT_ID,
            surface=_SURFACE,
            website_id=_WEBSITE_ID,
            base_timestamp=_BASE_TIMESTAMP,
            rng=rng,
        )
        rows = writer.write()
        assert len(rows["session"]) == 2

    def test_two_sessions_have_different_session_ids(self) -> None:
        profile = _make_profile()
        rng = np.random.default_rng(42)
        writer = SessionWriter(
            profile=profile,
            sessions=[[Land()], [Land()]],
            experiment_id=_EXPERIMENT_ID,
            surface=_SURFACE,
            website_id=_WEBSITE_ID,
            base_timestamp=_BASE_TIMESTAMP,
            rng=rng,
        )
        rows = writer.write()
        ids = [s["session_id"] for s in rows["session"]]
        assert ids[0] != ids[1]


# ---------------------------------------------------------------------------
# Task 8.2: Pageview event tests
# ---------------------------------------------------------------------------


class TestPageviewEvents:
    """Tests that pageview rows (event_type=1) are correct."""

    def test_land_action_produces_pageview_event(self) -> None:
        rows = _write_rows([Land()])
        events = rows["website_event"]
        pageviews = [e for e in events if e["event_type"] == EVENT_TYPE_PAGEVIEW]
        assert len(pageviews) >= 1

    def test_land_pageview_url_path_is_slash(self) -> None:
        rows = _write_rows([Land()])
        events = rows["website_event"]
        # Find the pageview for Land
        land_pv = next(e for e in events if e["event_type"] == EVENT_TYPE_PAGEVIEW and e["url_path"] == "/")
        assert land_pv["url_path"] == "/"

    def test_view_product_produces_pageview_with_product_url(self) -> None:
        actions = [Land(), ViewProduct(product_id="prod-001", url="/products/kayak")]
        rows = _write_rows(actions)
        events = rows["website_event"]
        pageviews = [e for e in events if e["event_type"] == EVENT_TYPE_PAGEVIEW]
        urls = [e["url_path"] for e in pageviews]
        assert "/products/kayak" in urls

    def test_pageview_event_name_is_null(self) -> None:
        rows = _write_rows([Land()])
        events = rows["website_event"]
        pageviews = [e for e in events if e["event_type"] == EVENT_TYPE_PAGEVIEW]
        for pv in pageviews:
            assert pv["event_name"] is None

    def test_pageview_event_id_is_valid_uuid(self) -> None:
        rows = _write_rows([Land()])
        events = rows["website_event"]
        pageviews = [e for e in events if e["event_type"] == EVENT_TYPE_PAGEVIEW]
        for pv in pageviews:
            parsed = uuid.UUID(pv["event_id"])
            assert str(parsed) == pv["event_id"]

    def test_pageview_session_id_matches_session_row(self) -> None:
        rows = _write_rows([Land()])
        session_id = rows["session"][0]["session_id"]
        events = rows["website_event"]
        for event in events:
            assert event["session_id"] == session_id

    def test_pageview_website_id_matches_input(self) -> None:
        rows = _write_rows([Land()])
        events = rows["website_event"]
        for event in events:
            assert event["website_id"] == _WEBSITE_ID

    def test_pageview_created_at_not_before_session_created_at(self) -> None:
        rows = _write_rows([Land()])
        session_ts = rows["session"][0]["created_at"]
        events = rows["website_event"]
        for event in events:
            assert event["created_at"] >= session_ts

    def test_timestamps_progress_forward_within_session(self) -> None:
        """Events within a session must have strictly increasing timestamps."""
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
        ]
        rows = _write_rows(actions)
        events = sorted(rows["website_event"], key=lambda e: e["created_at"])
        timestamps = [e["created_at"] for e in events]
        for i in range(1, len(timestamps)):
            assert timestamps[i] > timestamps[i - 1], (
                f"Timestamp not increasing: {timestamps[i-1]} >= {timestamps[i]}"
            )

    def test_timestamp_gap_is_between_5_and_30_seconds(self) -> None:
        """Gaps between consecutive events must be 5-30 seconds."""
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
        ]
        rows = _write_rows(actions)
        # Sort events by timestamp to check consecutive gaps
        events = sorted(rows["website_event"], key=lambda e: e["created_at"])
        for i in range(1, len(events)):
            delta = (events[i]["created_at"] - events[i - 1]["created_at"]).total_seconds()
            assert 5 <= delta <= 30, (
                f"Gap of {delta}s between events {i-1} and {i}; expected 5-30s"
            )


# ---------------------------------------------------------------------------
# Task 8.3: Custom event generation tests
# ---------------------------------------------------------------------------


class TestCustomEvents:
    """Tests that custom events (event_type=2) map correctly from action types."""

    def test_view_product_generates_product_viewed_custom_event(self) -> None:
        actions = [Land(), ViewProduct(product_id="prod-001", url="/products/kayak")]
        rows = _write_rows(actions)
        events = rows["website_event"]
        custom = [e for e in events if e["event_type"] == EVENT_TYPE_CUSTOM]
        event_names = [e["event_name"] for e in custom]
        assert EVENT_PRODUCT_VIEWED in event_names

    def test_add_to_cart_generates_cart_item_added_custom_event(self) -> None:
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        custom = [e for e in events if e["event_type"] == EVENT_TYPE_CUSTOM]
        event_names = [e["event_name"] for e in custom]
        assert EVENT_CART_ITEM_ADDED in event_names

    def test_checkout_generates_checkout_completed_custom_event(self) -> None:
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
            Checkout(revenue_cents=4990),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        custom = [e for e in events if e["event_type"] == EVENT_TYPE_CUSTOM]
        event_names = [e["event_name"] for e in custom]
        assert EVENT_CHECKOUT_COMPLETED in event_names

    def test_land_action_does_not_produce_custom_event(self) -> None:
        """Land action should produce only a pageview, no custom event."""
        rows = _write_rows([Land()])
        events = rows["website_event"]
        custom = [e for e in events if e["event_type"] == EVENT_TYPE_CUSTOM]
        # Only experiment.exposed custom event is expected (no action-level custom for Land)
        non_exposed_custom = [
            e for e in custom if e["event_name"] != EVENT_EXPERIMENT_EXPOSED
        ]
        assert len(non_exposed_custom) == 0

    def test_custom_event_id_is_valid_uuid(self) -> None:
        actions = [Land(), ViewProduct(product_id="prod-001", url="/products/kayak")]
        rows = _write_rows(actions)
        events = rows["website_event"]
        custom = [e for e in events if e["event_type"] == EVENT_TYPE_CUSTOM]
        for event in custom:
            parsed = uuid.UUID(event["event_id"])
            assert str(parsed) == event["event_id"]

    def test_event_data_rows_reference_valid_event_id(self) -> None:
        """All event_data rows must reference an event_id that exists."""
        actions = [Land(), ViewProduct(product_id="prod-001", url="/products/kayak")]
        rows = _write_rows(actions)
        event_ids = {e["event_id"] for e in rows["website_event"]}
        for row in rows["event_data"]:
            assert row["website_event_id"] in event_ids, (
                f"event_data references unknown event_id: {row['website_event_id']}"
            )

    def test_event_data_has_data_key_string_value_and_data_type(self) -> None:
        """event_data rows must have data_key and data_type fields."""
        actions = [Land(), ViewProduct(product_id="prod-001", url="/products/kayak")]
        rows = _write_rows(actions)
        for row in rows["event_data"]:
            assert "data_key" in row
            assert "data_type" in row


# ---------------------------------------------------------------------------
# Task 8.4: Experiment assignment event tests
# ---------------------------------------------------------------------------


class TestExperimentAssignmentEvents:
    """Tests that experiment.exposed fires first, and subsequent events carry metadata."""

    def test_experiment_exposed_event_is_generated(self) -> None:
        rows = _write_rows([Land()])
        events = rows["website_event"]
        exposed_events = [e for e in events if e["event_name"] == EVENT_EXPERIMENT_EXPOSED]
        assert len(exposed_events) == 1

    def test_experiment_exposed_appears_before_action_custom_events(self) -> None:
        """experiment.exposed must have the earliest timestamp among custom events."""
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        exposed = next(e for e in events if e["event_name"] == EVENT_EXPERIMENT_EXPOSED)
        other_custom = [
            e for e in events
            if e["event_type"] == EVENT_TYPE_CUSTOM and e["event_name"] != EVENT_EXPERIMENT_EXPOSED
        ]
        for ev in other_custom:
            assert exposed["created_at"] <= ev["created_at"], (
                f"experiment.exposed at {exposed['created_at']} is after {ev['event_name']} at {ev['created_at']}"
            )

    def test_experiment_exposed_event_data_has_experiment_id(self) -> None:
        rows = _write_rows([Land()], experiment_id="my-exp")
        events = rows["website_event"]
        exposed = next(e for e in events if e["event_name"] == EVENT_EXPERIMENT_EXPOSED)
        ed_rows = [r for r in rows["event_data"] if r["website_event_id"] == exposed["event_id"]]
        exp_id_row = next((r for r in ed_rows if r["data_key"] == DATA_KEY_EXPERIMENT_ID), None)
        assert exp_id_row is not None
        assert exp_id_row["string_value"] == "my-exp"
        assert exp_id_row["data_type"] == DATA_TYPE_STRING

    def test_experiment_exposed_event_data_has_variant(self) -> None:
        rows = _write_rows([Land()], variant="treatment")
        events = rows["website_event"]
        exposed = next(e for e in events if e["event_name"] == EVENT_EXPERIMENT_EXPOSED)
        ed_rows = [r for r in rows["event_data"] if r["website_event_id"] == exposed["event_id"]]
        variant_row = next((r for r in ed_rows if r["data_key"] == DATA_KEY_VARIANT), None)
        assert variant_row is not None
        assert variant_row["string_value"] == "treatment"
        assert variant_row["data_type"] == DATA_TYPE_STRING

    def test_experiment_exposed_event_data_has_surface(self) -> None:
        rows = _write_rows([Land()], surface="homepage_hero")
        events = rows["website_event"]
        exposed = next(e for e in events if e["event_name"] == EVENT_EXPERIMENT_EXPOSED)
        ed_rows = [r for r in rows["event_data"] if r["website_event_id"] == exposed["event_id"]]
        surface_row = next((r for r in ed_rows if r["data_key"] == DATA_KEY_SURFACE), None)
        assert surface_row is not None
        assert surface_row["string_value"] == "homepage_hero"
        assert surface_row["data_type"] == DATA_TYPE_STRING

    def test_experiment_exposed_event_data_has_visitor_id(self) -> None:
        rows = _write_rows([Land()])
        events = rows["website_event"]
        exposed = next(e for e in events if e["event_name"] == EVENT_EXPERIMENT_EXPOSED)
        ed_rows = [r for r in rows["event_data"] if r["website_event_id"] == exposed["event_id"]]
        visitor_row = next((r for r in ed_rows if r["data_key"] == DATA_KEY_VISITOR_ID), None)
        assert visitor_row is not None
        assert visitor_row["string_value"] == "test-exp-v0"
        assert visitor_row["data_type"] == DATA_TYPE_STRING

    def test_all_custom_events_carry_visitor_id(self) -> None:
        """Every custom event (including experiment.exposed) must have visitor_id event_data."""
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
        ]
        rows = _write_rows(actions)
        custom_events = [e for e in rows["website_event"] if e["event_type"] == EVENT_TYPE_CUSTOM]
        for event in custom_events:
            ed_rows = [r for r in rows["event_data"] if r["website_event_id"] == event["event_id"]]
            visitor_id_keys = [r for r in ed_rows if r["data_key"] == DATA_KEY_VISITOR_ID]
            assert len(visitor_id_keys) >= 1, (
                f"Event {event['event_name']} missing visitor_id event_data"
            )

    def test_non_exposed_custom_events_carry_experiments_json(self) -> None:
        """Custom events after experiment.exposed must carry 'experiments' event_data."""
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
        ]
        rows = _write_rows(actions, experiment_id="exp-abc", variant="control")
        custom_events = [
            e for e in rows["website_event"]
            if e["event_type"] == EVENT_TYPE_CUSTOM and e["event_name"] != EVENT_EXPERIMENT_EXPOSED
        ]
        for event in custom_events:
            ed_rows = [r for r in rows["event_data"] if r["website_event_id"] == event["event_id"]]
            experiments_row = next((r for r in ed_rows if r["data_key"] == DATA_KEY_EXPERIMENTS), None)
            assert experiments_row is not None, (
                f"Event {event['event_name']} missing 'experiments' event_data"
            )
            # Verify it's valid JSON with the experiment_id -> variant mapping
            parsed = json.loads(experiments_row["string_value"])
            assert "exp-abc" in parsed
            assert parsed["exp-abc"] == "control"
            assert experiments_row["data_type"] == DATA_TYPE_STRING

    def test_only_one_experiment_exposed_per_visitor_across_sessions(self) -> None:
        """experiment.exposed fires exactly once per visitor, even with multiple sessions."""
        profile = _make_profile()
        rng = np.random.default_rng(42)
        writer = SessionWriter(
            profile=profile,
            sessions=[[Land()], [Land()]],
            experiment_id=_EXPERIMENT_ID,
            surface=_SURFACE,
            website_id=_WEBSITE_ID,
            base_timestamp=_BASE_TIMESTAMP,
            rng=rng,
        )
        rows = writer.write()
        exposed_events = [e for e in rows["website_event"] if e["event_name"] == EVENT_EXPERIMENT_EXPOSED]
        assert len(exposed_events) == 1, (
            f"Expected exactly 1 experiment.exposed event, got {len(exposed_events)}"
        )


# ---------------------------------------------------------------------------
# Task 8.5: Revenue encoding tests
# ---------------------------------------------------------------------------


class TestRevenueEncoding:
    """Tests that Checkout revenue is encoded as cents in number_value."""

    def test_checkout_completed_produces_revenue_event_data(self) -> None:
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
            Checkout(revenue_cents=4990),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        checkout_event = next(
            e for e in events if e["event_name"] == EVENT_CHECKOUT_COMPLETED
        )
        ed_rows = [
            r for r in rows["event_data"] if r["website_event_id"] == checkout_event["event_id"]
        ]
        revenue_row = next((r for r in ed_rows if r["data_key"] == DATA_KEY_REVENUE), None)
        assert revenue_row is not None, "Checkout event missing revenue event_data row"

    def test_revenue_stored_as_cents_in_number_value(self) -> None:
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
            Checkout(revenue_cents=4990),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        checkout_event = next(
            e for e in events if e["event_name"] == EVENT_CHECKOUT_COMPLETED
        )
        ed_rows = [
            r for r in rows["event_data"] if r["website_event_id"] == checkout_event["event_id"]
        ]
        revenue_row = next(r for r in ed_rows if r["data_key"] == DATA_KEY_REVENUE)
        assert revenue_row["number_value"] == 4990

    def test_revenue_data_type_is_number(self) -> None:
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
            Checkout(revenue_cents=4990),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        checkout_event = next(
            e for e in events if e["event_name"] == EVENT_CHECKOUT_COMPLETED
        )
        ed_rows = [
            r for r in rows["event_data"] if r["website_event_id"] == checkout_event["event_id"]
        ]
        revenue_row = next(r for r in ed_rows if r["data_key"] == DATA_KEY_REVENUE)
        assert revenue_row["data_type"] == DATA_TYPE_NUMBER

    def test_revenue_string_value_is_none(self) -> None:
        """Revenue event_data must not have a string_value (it uses number_value)."""
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
            Checkout(revenue_cents=4990),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        checkout_event = next(
            e for e in events if e["event_name"] == EVENT_CHECKOUT_COMPLETED
        )
        ed_rows = [
            r for r in rows["event_data"] if r["website_event_id"] == checkout_event["event_id"]
        ]
        revenue_row = next(r for r in ed_rows if r["data_key"] == DATA_KEY_REVENUE)
        assert revenue_row.get("string_value") is None

    def test_visitor_id_on_checkout_completed(self) -> None:
        """checkout.completed must carry visitor_id event_data."""
        actions = [
            Land(),
            ViewProduct(product_id="prod-001", url="/products/kayak"),
            AddToCart(product_id="prod-001"),
            Checkout(revenue_cents=4990),
        ]
        rows = _write_rows(actions)
        events = rows["website_event"]
        checkout_event = next(
            e for e in events if e["event_name"] == EVENT_CHECKOUT_COMPLETED
        )
        ed_rows = [
            r for r in rows["event_data"] if r["website_event_id"] == checkout_event["event_id"]
        ]
        visitor_id_rows = [r for r in ed_rows if r["data_key"] == DATA_KEY_VISITOR_ID]
        assert len(visitor_id_rows) == 1
        assert visitor_id_rows[0]["string_value"] == "test-exp-v0"


# ---------------------------------------------------------------------------
# Task 8.6: Output mode tests
# ---------------------------------------------------------------------------


class TestDataFrameWriter:
    """Tests for DataFrameWriter — returns dict of DataFrames."""

    def test_dataframe_writer_returns_dict_of_dataframes(self) -> None:
        import pandas as pd

        rows = _write_rows([Land(), ViewProduct(product_id="prod-001", url="/products/kayak")])
        writer = DataFrameWriter()
        result = writer.write(rows)
        assert isinstance(result, dict)
        for key, df in result.items():
            assert isinstance(df, pd.DataFrame), (
                f"Expected DataFrame for key {key!r}, got {type(df).__name__}"
            )

    def test_dataframe_writer_has_required_table_keys(self) -> None:
        rows = _write_rows([Land()])
        writer = DataFrameWriter()
        result = writer.write(rows)
        assert set(result.keys()) == {"session", "website_event", "event_data"}

    def test_dataframe_session_has_correct_row_count(self) -> None:
        rows = _write_rows([Land()])
        writer = DataFrameWriter()
        result = writer.write(rows)
        assert len(result["session"]) == 1

    def test_dataframe_website_event_has_events(self) -> None:
        rows = _write_rows([Land(), ViewProduct(product_id="prod-001", url="/products/kayak")])
        writer = DataFrameWriter()
        result = writer.write(rows)
        assert len(result["website_event"]) > 0


class TestCsvWriter:
    """Tests for CsvWriter — writes CSV files to a directory."""

    def test_csv_writer_creates_session_csv(self, tmp_path: Path) -> None:
        rows = _write_rows([Land()])
        writer = CsvWriter(tmp_path)
        writer.write(rows)
        assert (tmp_path / "session.csv").exists()

    def test_csv_writer_creates_website_event_csv(self, tmp_path: Path) -> None:
        rows = _write_rows([Land()])
        writer = CsvWriter(tmp_path)
        writer.write(rows)
        assert (tmp_path / "website_event.csv").exists()

    def test_csv_writer_creates_event_data_csv(self, tmp_path: Path) -> None:
        rows = _write_rows([Land()])
        writer = CsvWriter(tmp_path)
        writer.write(rows)
        assert (tmp_path / "event_data.csv").exists()

    def test_csv_session_file_has_correct_row_count(self, tmp_path: Path) -> None:
        rows = _write_rows([Land()])
        writer = CsvWriter(tmp_path)
        writer.write(rows)
        with open(tmp_path / "session.csv") as f:
            reader = csv.DictReader(f)
            data_rows = list(reader)
        assert len(data_rows) == 1

    def test_csv_session_file_has_session_id_column(self, tmp_path: Path) -> None:
        rows = _write_rows([Land()])
        writer = CsvWriter(tmp_path)
        writer.write(rows)
        with open(tmp_path / "session.csv") as f:
            reader = csv.DictReader(f)
            first_row = next(reader)
        assert "session_id" in first_row

    def test_csv_writer_accepts_path_string(self, tmp_path: Path) -> None:
        """CsvWriter should accept both str and Path for output_dir."""
        rows = _write_rows([Land()])
        writer = CsvWriter(str(tmp_path))
        writer.write(rows)
        assert (tmp_path / "session.csv").exists()


class TestDatabaseWriter:
    """Tests for DatabaseWriter interface — mocked to avoid real DB connections."""

    def test_database_writer_accepts_engine_argument(self) -> None:
        """DatabaseWriter can be instantiated with a mock engine."""
        mock_engine = MagicMock()
        # Should not raise
        writer = DatabaseWriter(engine=mock_engine)
        assert writer is not None

    def test_database_writer_write_calls_engine(self) -> None:
        """DatabaseWriter.write() should use the engine to insert rows."""
        mock_engine = MagicMock()
        mock_conn = MagicMock()
        mock_engine.begin.return_value.__enter__ = MagicMock(return_value=mock_conn)
        mock_engine.begin.return_value.__exit__ = MagicMock(return_value=False)

        rows = _write_rows([Land()])
        writer = DatabaseWriter(engine=mock_engine)
        # Should not raise — exercise the write path
        writer.write(rows)
        # Engine context manager was entered
        mock_engine.begin.assert_called_once()


# ---------------------------------------------------------------------------
# Task 13.1: DatabaseWriter real insertion tests + cleanup helper
# ---------------------------------------------------------------------------


def _make_sqlite_engine():
    """Create an in-memory SQLite engine with the three Umami tables."""
    import sqlalchemy as sa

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


def _count_rows(engine, table_name: str) -> int:
    import sqlalchemy as sa

    with engine.connect() as conn:
        result = conn.execute(sa.text(f"SELECT COUNT(*) FROM {table_name}"))
        return result.scalar()


class TestSimWebsiteId:
    """Tests for the SIM_WEBSITE_ID constant."""

    def test_sim_website_id_is_string(self) -> None:
        assert isinstance(SIM_WEBSITE_ID, str)

    def test_sim_website_id_is_valid_uuid(self) -> None:
        import uuid
        uuid.UUID(SIM_WEBSITE_ID)  # raises ValueError if not valid


class TestDatabaseWriterRealInsertion:
    """Tests for DatabaseWriter using an in-memory SQLite database.

    SQLite has no schemas, so DatabaseWriter accepts a schema parameter
    (default "umami") — with schema=None the table names are used directly,
    which is what we use for SQLite tests.
    """

    def test_write_inserts_one_session_row(self) -> None:
        engine = _make_sqlite_engine()
        rows = _write_rows([Land()])
        writer = DatabaseWriter(engine=engine, schema=None)
        writer.write(rows)
        assert _count_rows(engine, "session") == 1

    def test_write_inserts_correct_number_of_website_event_rows(self) -> None:
        engine = _make_sqlite_engine()
        # Land produces 1 pageview + experiment.exposed = 2 events
        rows = _write_rows([Land()])
        writer = DatabaseWriter(engine=engine, schema=None)
        writer.write(rows)
        assert _count_rows(engine, "website_event") == len(rows["website_event"])

    def test_write_inserts_correct_number_of_event_data_rows(self) -> None:
        engine = _make_sqlite_engine()
        rows = _write_rows([Land()])
        writer = DatabaseWriter(engine=engine, schema=None)
        writer.write(rows)
        assert _count_rows(engine, "event_data") == len(rows["event_data"])

    def test_write_preserves_session_website_id(self) -> None:
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        rows = _write_rows([Land()])
        writer = DatabaseWriter(engine=engine, schema=None)
        writer.write(rows)
        with engine.connect() as conn:
            result = conn.execute(sa.text("SELECT website_id FROM session"))
            stored_website_ids = [r[0] for r in result]
        assert stored_website_ids == [_WEBSITE_ID]

    def test_write_preserves_session_id_in_events(self) -> None:
        """website_event rows reference the session_id inserted into session."""
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        rows = _write_rows([Land()])
        writer = DatabaseWriter(engine=engine, schema=None)
        writer.write(rows)
        expected_session_id = rows["session"][0]["session_id"]
        with engine.connect() as conn:
            result = conn.execute(sa.text("SELECT DISTINCT session_id FROM website_event"))
            stored_session_ids = [r[0] for r in result]
        assert stored_session_ids == [expected_session_id]

    def test_write_skips_empty_tables(self) -> None:
        """Passing empty lists for a table should not raise and insert nothing."""
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        rows = {"session": [], "website_event": [], "event_data": []}
        writer = DatabaseWriter(engine=engine, schema=None)
        writer.write(rows)  # should not raise
        assert _count_rows(engine, "session") == 0

    def test_write_with_default_schema_uses_umami_prefix(self) -> None:
        """Default schema='umami' means SQL targets 'umami.session' etc.

        This can't be fully verified in SQLite (no schemas), but we confirm
        that DatabaseWriter defaults to schema='umami'.
        """
        writer = DatabaseWriter(engine=MagicMock())
        assert writer._schema == "umami"


class TestCleanupSimulationData:
    """Tests for cleanup_simulation_data() helper."""

    def test_cleanup_removes_sim_session_rows(self) -> None:
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        # Insert a sim-website session row directly
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "sim-session-1", "wid": SIM_WEBSITE_ID},
            )
        cleanup_simulation_data(engine, schema=None)
        assert _count_rows(engine, "session") == 0

    def test_cleanup_leaves_non_sim_session_rows(self) -> None:
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "prod-session-1", "wid": "prod-website"},
            )
        cleanup_simulation_data(engine, schema=None)
        assert _count_rows(engine, "session") == 1

    def test_cleanup_removes_sim_website_event_rows(self) -> None:
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "sim-session-1", "wid": SIM_WEBSITE_ID},
            )
            conn.execute(
                sa.text(
                    "INSERT INTO website_event (event_id, website_id, session_id) "
                    "VALUES (:eid, :wid, :sid)"
                ),
                {"eid": "sim-event-1", "wid": SIM_WEBSITE_ID, "sid": "sim-session-1"},
            )
        cleanup_simulation_data(engine, schema=None)
        assert _count_rows(engine, "website_event") == 0

    def test_cleanup_removes_event_data_for_sim_events(self) -> None:
        """event_data rows linked to sim website_event rows are removed."""
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "sim-session-1", "wid": SIM_WEBSITE_ID},
            )
            conn.execute(
                sa.text(
                    "INSERT INTO website_event (event_id, website_id, session_id) "
                    "VALUES (:eid, :wid, :sid)"
                ),
                {"eid": "sim-event-1", "wid": SIM_WEBSITE_ID, "sid": "sim-session-1"},
            )
            conn.execute(
                sa.text(
                    "INSERT INTO event_data (event_data_id, website_id, website_event_id, data_key, data_type) "
                    "VALUES (:edid, :wid, :eid, :key, :dtype)"
                ),
                {"edid": "ed-1", "wid": SIM_WEBSITE_ID, "eid": "sim-event-1", "key": "variant", "dtype": 1},
            )
        cleanup_simulation_data(engine, schema=None)
        assert _count_rows(engine, "event_data") == 0

    def test_cleanup_leaves_event_data_for_non_sim_events(self) -> None:
        """event_data rows linked to non-sim events are not removed."""
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "prod-session-1", "wid": "prod-website"},
            )
            conn.execute(
                sa.text(
                    "INSERT INTO website_event (event_id, website_id, session_id) "
                    "VALUES (:eid, :wid, :sid)"
                ),
                {"eid": "prod-event-1", "wid": "prod-website", "sid": "prod-session-1"},
            )
            conn.execute(
                sa.text(
                    "INSERT INTO event_data (event_data_id, website_id, website_event_id, data_key, data_type) "
                    "VALUES (:edid, :wid, :eid, :key, :dtype)"
                ),
                {"edid": "ed-1", "wid": "prod-website", "eid": "prod-event-1", "key": "variant", "dtype": 1},
            )
        cleanup_simulation_data(engine, schema=None)
        assert _count_rows(engine, "event_data") == 1

    def test_cleanup_uses_sim_website_id_by_default(self) -> None:
        """cleanup_simulation_data() defaults to SIM_WEBSITE_ID when website_id is omitted."""
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "sim-session-1", "wid": SIM_WEBSITE_ID},
            )
        # Call without explicit website_id
        cleanup_simulation_data(engine, schema=None)
        assert _count_rows(engine, "session") == 0

    def test_cleanup_accepts_custom_website_id(self) -> None:
        """cleanup_simulation_data() deletes rows matching the provided website_id."""
        import sqlalchemy as sa

        engine = _make_sqlite_engine()
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "custom-session", "wid": "custom-sim"},
            )
            # Also a prod row that should survive
            conn.execute(
                sa.text(
                    "INSERT INTO session (session_id, website_id) VALUES (:sid, :wid)"
                ),
                {"sid": "prod-session", "wid": "prod-website"},
            )
        cleanup_simulation_data(engine, website_id="custom-sim", schema=None)
        assert _count_rows(engine, "session") == 1
