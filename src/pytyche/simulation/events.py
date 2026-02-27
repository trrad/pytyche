"""
Event generator for simulation (Layer 2).

Constructs individual Umami event records (pageviews and custom events)
from session and visitor context. Depends on behavior (Action types),
profiles (VisitorProfile), and schema constants.
"""

from __future__ import annotations

import csv
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from pytyche.simulation.behavior import Action, AddToCart, Checkout, Land, ViewProduct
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
# Internal helpers
# ---------------------------------------------------------------------------

def _new_uuid() -> str:
    return str(uuid.uuid4())


def _string_event_data(event_id: str, key: str, value: str, website_id: str) -> dict:
    return {
        "event_data_id": _new_uuid(),
        "website_id": website_id,
        "website_event_id": event_id,
        "data_key": key,
        "string_value": value,
        "number_value": None,
        "date_value": None,
        "data_type": DATA_TYPE_STRING,
    }


def _number_event_data(event_id: str, key: str, value: int | float, website_id: str) -> dict:
    return {
        "event_data_id": _new_uuid(),
        "website_id": website_id,
        "website_event_id": event_id,
        "data_key": key,
        "string_value": None,
        "number_value": value,
        "date_value": None,
        "data_type": DATA_TYPE_NUMBER,
    }


def _common_custom_event_data(
    event_id: str,
    visitor_id: str,
    experiments_json: str,
    website_id: str,
) -> list[dict]:
    """Return the visitor_id and experiments event_data rows common to all custom events."""
    return [
        _string_event_data(event_id, DATA_KEY_VISITOR_ID, visitor_id, website_id),
        _string_event_data(event_id, DATA_KEY_EXPERIMENTS, experiments_json, website_id),
    ]


# ---------------------------------------------------------------------------
# SessionWriter
# ---------------------------------------------------------------------------


class SessionWriter:
    """Converts action sequences to Umami table rows."""

    def __init__(
        self,
        profile: VisitorProfile,
        sessions: list[list[Action]],
        experiment_id: str,
        surface: str,
        website_id: str,
        base_timestamp: datetime,
        rng: np.random.Generator,
    ) -> None:
        self._profile = profile
        self._sessions = sessions
        self._experiment_id = experiment_id
        self._surface = surface
        self._website_id = website_id
        self._base_timestamp = base_timestamp
        self._rng = rng

    def write(self) -> dict[str, list[dict]]:
        """Generate all rows for session, website_event, event_data tables.

        Returns dict with keys "session", "website_event", "event_data".
        """
        session_rows: list[dict] = []
        event_rows: list[dict] = []
        event_data_rows: list[dict] = []

        # experiment.exposed fires exactly once — track whether it has been emitted
        experiment_exposed_emitted = False
        experiments_json = json.dumps({self._experiment_id: self._profile.variant})

        current_timestamp = self._base_timestamp

        for session_actions in self._sessions:
            session_id = _new_uuid()
            visit_id = _new_uuid()  # Umami visit_id is NOT NULL UUID
            session_created_at = current_timestamp

            session_rows.append({
                "session_id": session_id,
                "website_id": self._website_id,
                "created_at": session_created_at,
                "browser": self._profile.browser,
                "os": self._profile.os,
                "device": self._profile.device,
                "screen": self._profile.screen,
                "language": self._profile.language,
                "country": self._profile.country,
                "region": self._profile.region,
                "city": self._profile.city,
            })

            # Emit experiment.exposed before any events in the first session
            if not experiment_exposed_emitted:
                exposed_event_id = _new_uuid()
                event_rows.append({
                    "event_id": exposed_event_id,
                    "website_id": self._website_id,
                    "session_id": session_id,
                    "created_at": current_timestamp,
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
                })
                event_data_rows.extend([
                    _string_event_data(exposed_event_id, DATA_KEY_EXPERIMENT_ID, self._experiment_id, self._website_id),
                    _string_event_data(exposed_event_id, DATA_KEY_VARIANT, self._profile.variant, self._website_id),
                    _string_event_data(exposed_event_id, DATA_KEY_SURFACE, self._surface, self._website_id),
                    _string_event_data(exposed_event_id, DATA_KEY_VISITOR_ID, self._profile.visitor_id, self._website_id),
                ])
                experiment_exposed_emitted = True
                # Advance timestamp after experiment.exposed
                current_timestamp = current_timestamp + timedelta(
                    seconds=int(self._rng.integers(5, 31))
                )

            # Process each action in the session
            for action in session_actions:
                event_id = _new_uuid()
                event_timestamp = current_timestamp

                if isinstance(action, Land):
                    # Pageview only — no custom event
                    event_rows.append(self._pageview_row(
                        event_id, session_id, visit_id, event_timestamp, action.url
                    ))
                    # No event_data for pageviews

                elif isinstance(action, ViewProduct):
                    # Pageview row
                    event_rows.append(self._pageview_row(
                        event_id, session_id, visit_id, event_timestamp, action.url
                    ))
                    # Advance time; emit custom event
                    current_timestamp = current_timestamp + timedelta(
                        seconds=int(self._rng.integers(5, 31))
                    )
                    custom_event_id = _new_uuid()
                    event_rows.append(self._custom_event_row(
                        custom_event_id, session_id, visit_id, current_timestamp,
                        action.url, EVENT_PRODUCT_VIEWED
                    ))
                    event_data_rows.extend(
                        _common_custom_event_data(
                            custom_event_id, self._profile.visitor_id, experiments_json, self._website_id
                        )
                    )

                elif isinstance(action, AddToCart):
                    custom_event_id = _new_uuid()
                    event_rows.append(self._custom_event_row(
                        custom_event_id, session_id, visit_id, event_timestamp,
                        None, EVENT_CART_ITEM_ADDED
                    ))
                    event_data_rows.extend(
                        _common_custom_event_data(
                            custom_event_id, self._profile.visitor_id, experiments_json, self._website_id
                        )
                    )

                elif isinstance(action, Checkout):
                    custom_event_id = _new_uuid()
                    event_rows.append(self._custom_event_row(
                        custom_event_id, session_id, visit_id, event_timestamp,
                        None, EVENT_CHECKOUT_COMPLETED
                    ))
                    event_data_rows.extend(
                        _common_custom_event_data(
                            custom_event_id, self._profile.visitor_id, experiments_json, self._website_id
                        )
                    )
                    event_data_rows.append(
                        _number_event_data(custom_event_id, DATA_KEY_REVENUE, action.revenue_cents, self._website_id)
                    )

                # Advance timestamp for next action
                current_timestamp = current_timestamp + timedelta(
                    seconds=int(self._rng.integers(5, 31))
                )

        return {
            "session": session_rows,
            "website_event": event_rows,
            "event_data": event_data_rows,
        }

    def _pageview_row(
        self,
        event_id: str,
        session_id: str,
        visit_id: str,
        created_at: datetime,
        url_path: str | None,
    ) -> dict:
        return {
            "event_id": event_id,
            "website_id": self._website_id,
            "session_id": session_id,
            "created_at": created_at,
            "url_path": url_path or "",
            "url_query": None,
            "referrer_path": None,
            "referrer_query": None,
            "referrer_domain": None,
            "page_title": None,
            "event_type": EVENT_TYPE_PAGEVIEW,
            "event_name": None,
            "visit_id": visit_id,
            "hostname": None,
            "utm_source": None,
            "utm_medium": None,
            "utm_campaign": None,
            "utm_content": None,
            "utm_term": None,
        }

    def _custom_event_row(
        self,
        event_id: str,
        session_id: str,
        visit_id: str,
        created_at: datetime,
        url_path: str | None,
        event_name: str,
    ) -> dict:
        return {
            "event_id": event_id,
            "website_id": self._website_id,
            "session_id": session_id,
            "created_at": created_at,
            "url_path": url_path or "",
            "url_query": None,
            "referrer_path": None,
            "referrer_query": None,
            "referrer_domain": None,
            "page_title": None,
            "event_type": EVENT_TYPE_CUSTOM,
            "event_name": event_name,
            "visit_id": visit_id,
            "hostname": None,
            "utm_source": None,
            "utm_medium": None,
            "utm_campaign": None,
            "utm_content": None,
            "utm_term": None,
        }


# ---------------------------------------------------------------------------
# Output strategies
# ---------------------------------------------------------------------------


class OutputWriter(Protocol):
    def write(self, tables: dict[str, list[dict]]) -> Any: ...


class DataFrameWriter:
    """Returns dict[str, pd.DataFrame]."""

    def write(self, tables: dict[str, list[dict]]) -> dict:
        import pandas as pd

        return {name: pd.DataFrame(rows) for name, rows in tables.items()}


class CsvWriter:
    """Writes CSV files to a directory, one file per table."""

    def __init__(self, output_dir: str | Path) -> None:
        self._output_dir = Path(output_dir)

    def write(self, tables: dict[str, list[dict]]) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        for table_name, rows in tables.items():
            path = self._output_dir / f"{table_name}.csv"
            if not rows:
                path.write_text("")
                continue
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


# Website ID used for all simulated data — a fixed UUID distinct from any
# production website.  Must be a valid UUID because Umami's schema enforces
# the uuid type on website_id columns.
SIM_WEBSITE_ID = "00000000-0000-4000-a000-000000000001"

# Mapping from logical table name (used in the tables dict) to SQL table name.
# Allows DatabaseWriter to qualify names with a schema (e.g., "umami.session")
# or use them unqualified for SQLite tests (schema=None).
_TABLE_COLUMNS: dict[str, list[str]] = {
    "session": [
        "session_id", "website_id", "created_at", "browser", "os", "device",
        "screen", "language", "country", "region", "city",
    ],
    "website_event": [
        "event_id", "website_id", "session_id", "created_at", "url_path",
        "url_query", "referrer_path", "referrer_query", "referrer_domain",
        "page_title", "event_type", "event_name", "visit_id", "hostname",
        "utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term",
    ],
    "event_data": [
        "event_data_id", "website_id", "website_event_id", "data_key",
        "string_value", "number_value", "date_value", "data_type",
    ],
}


class DatabaseWriter:
    """Inserts rows into Umami tables via SQLAlchemy.

    Parameters
    ----------
    engine:
        A SQLAlchemy engine.
    schema:
        Schema qualifier prepended to table names (e.g., ``"umami"`` produces
        ``"umami.session"``). Pass ``None`` for unqualified names (useful for
        SQLite, which has no schema support).
    """

    def __init__(self, engine: Any, schema: str | None = "umami") -> None:
        self._engine = engine
        self._schema = schema

    def _qualified(self, table_name: str) -> str:
        if self._schema is None:
            return table_name
        return f"{self._schema}.{table_name}"

    def write(self, tables: dict[str, list[dict]]) -> None:
        dialect = self._engine.dialect.name

        if dialect == "postgresql":
            self._write_copy(tables)
        else:
            self._write_executemany(tables)

    def _write_copy(self, tables: dict[str, list[dict]]) -> None:
        """Bulk-load rows using PostgreSQL COPY FROM (via psycopg2).

        Streams tab-separated values through ``cursor.copy_from()``, which is
        ~13x faster than executemany for large batches.
        """
        from io import StringIO

        with self._engine.begin() as conn:
            raw_conn = conn.connection.dbapi_connection
            cursor = raw_conn.cursor()

            for logical_name, rows in tables.items():
                if not rows:
                    continue
                sql_table = self._qualified(logical_name)
                columns = _TABLE_COLUMNS[logical_name]

                buf = StringIO()
                for row in rows:
                    values = []
                    for col in columns:
                        v = row[col]
                        if v is None:
                            values.append("\\N")
                        else:
                            values.append(str(v).replace("\t", " ").replace("\n", " "))
                    buf.write("\t".join(values) + "\n")

                buf.seek(0)
                cursor.copy_from(buf, sql_table, columns=columns, null="\\N")

    def _write_executemany(self, tables: dict[str, list[dict]]) -> None:
        """Insert rows using SQLAlchemy text + executemany (SQLite fallback)."""
        import sqlalchemy as sa

        with self._engine.begin() as conn:
            for logical_name, rows in tables.items():
                if not rows:
                    continue
                sql_table = self._qualified(logical_name)
                columns = _TABLE_COLUMNS[logical_name]
                col_list = ", ".join(columns)
                bind_list = ", ".join(f":{col}" for col in columns)
                stmt = sa.text(
                    f"INSERT INTO {sql_table} ({col_list}) VALUES ({bind_list})"
                )
                conn.execute(stmt, rows)


def cleanup_simulation_data(
    engine: Any,
    website_id: str = SIM_WEBSITE_ID,
    schema: str | None = "umami",
) -> None:
    """Delete all rows associated with the simulation website_id.

    Deletes in FK-safe order: event_data first (via subquery join to
    website_event), then website_event, then session.

    Parameters
    ----------
    engine:
        A SQLAlchemy engine.
    website_id:
        The website_id to remove. Defaults to :data:`SIM_WEBSITE_ID`.
    schema:
        Schema qualifier for table names. Pass ``None`` for unqualified names.
    """
    import sqlalchemy as sa

    def _q(name: str) -> str:
        return name if schema is None else f"{schema}.{name}"

    session_t = _q("session")
    event_t = _q("website_event")
    data_t = _q("event_data")

    with engine.begin() as conn:
        # 1. Delete event_data rows whose parent website_event has the sim website_id.
        conn.execute(
            sa.text(
                f"DELETE FROM {data_t} WHERE website_event_id IN ("
                f"  SELECT event_id FROM {event_t} WHERE website_id = :wid"
                f")"
            ),
            {"wid": website_id},
        )
        # 2. Delete website_event rows.
        conn.execute(
            sa.text(f"DELETE FROM {event_t} WHERE website_id = :wid"),
            {"wid": website_id},
        )
        # 3. Delete session rows.
        conn.execute(
            sa.text(f"DELETE FROM {session_t} WHERE website_id = :wid"),
            {"wid": website_id},
        )
