"""
SQLAlchemy models and database connectivity for pytyche.

All tables live in the `pytyche` schema in the analytics database.
The connection URL is read from the ANALYTICS_DATABASE_URL environment
variable, defaulting to the local dev URL if unset.

CLI entry point:
  pytyche-db-init  →  init_cli()  — creates schema and tables
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, mapped_column, Mapped


_DEFAULT_URL = "postgresql://analytics:analytics@localhost:5432/analytics"
_DEFAULT_UMAMI_URL = "postgresql://simulation:simulation@localhost:5432/umami"

SCHEMA = "pytyche"


def get_engine() -> sa.engine.Engine:
    """Return a SQLAlchemy engine from ANALYTICS_DATABASE_URL env var."""
    url = os.environ.get("ANALYTICS_DATABASE_URL", _DEFAULT_URL)
    return sa.create_engine(url)


def get_simulation_engine() -> sa.engine.Engine:
    """Return a SQLAlchemy engine for writing simulation data to the umami DB.

    Reads the ``UMAMI_DATABASE_URL`` environment variable, defaulting to
    ``postgresql://simulation:simulation@localhost:5432/umami``.

    The simulation user has INSERT/DELETE on the three Umami event tables
    (session, website_event, event_data) — just enough for the simulation
    framework to write and clean up simulated events.
    """
    url = os.environ.get("UMAMI_DATABASE_URL", _DEFAULT_UMAMI_URL)
    return sa.create_engine(url)


# ---------------------------------------------------------------------------
# ORM base
# ---------------------------------------------------------------------------


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class ExperimentAnalysis(Base):
    """One analysis run for a single experiment + metric combination."""

    __tablename__ = "experiment_analyses"
    __table_args__ = {"schema": SCHEMA}

    analysis_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    experiment_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    metric: Mapped[str] = mapped_column(sa.Text, nullable=False)
    comparison_method: Mapped[str] = mapped_column(sa.Text, nullable=False)
    n_variants: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    total_visitors: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    analyzed_at: Mapped[datetime] = mapped_column(sa.DateTime, nullable=False)
    model_params: Mapped[dict] = mapped_column(sa.JSON, nullable=True)


class VariantPosterior(Base):
    """Per-variant posterior summary for one analysis."""

    __tablename__ = "variant_posteriors"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        sa.ForeignKey(f"{SCHEMA}.experiment_analyses.analysis_id"),
        nullable=False,
    )
    variant_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    posterior_mean: Mapped[float] = mapped_column(sa.Float, nullable=False)
    posterior_median: Mapped[float] = mapped_column(sa.Float, nullable=False)
    ci_low: Mapped[float] = mapped_column(sa.Float, nullable=False)
    ci_high: Mapped[float] = mapped_column(sa.Float, nullable=False)
    ci_level: Mapped[float] = mapped_column(sa.Float, nullable=False, default=0.80)
    n_visitors: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    n_conversions: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    total_revenue: Mapped[float] = mapped_column(sa.Float, nullable=False)
    extra: Mapped[dict] = mapped_column(sa.JSON, nullable=True)


class VariantComparison(Base):
    """Pairwise comparison result between two variants."""

    __tablename__ = "variant_comparisons"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        sa.ForeignKey(f"{SCHEMA}.experiment_analyses.analysis_id"),
        nullable=False,
    )
    variant_a: Mapped[str] = mapped_column(sa.Text, nullable=False)
    variant_b: Mapped[str] = mapped_column(sa.Text, nullable=False)
    method: Mapped[str] = mapped_column(sa.Text, nullable=False)
    probability_positive: Mapped[float] = mapped_column(sa.Float, nullable=False)
    probability_better: Mapped[float] = mapped_column("probability_meaningful", sa.Float, nullable=False)
    probability_harmful: Mapped[float] = mapped_column(sa.Float, nullable=False, default=0.0)
    expected_loss_a: Mapped[float] = mapped_column(sa.Float, nullable=False)
    expected_loss_b: Mapped[float] = mapped_column(sa.Float, nullable=False)
    lift_mean: Mapped[float] = mapped_column(sa.Float, nullable=False)
    lift_ci_low: Mapped[float] = mapped_column(sa.Float, nullable=False)
    lift_ci_high: Mapped[float] = mapped_column(sa.Float, nullable=False)
    lift_ci_level: Mapped[float] = mapped_column(sa.Float, nullable=False, default=0.80)
    recommendation: Mapped[str | None] = mapped_column(sa.Text, nullable=True)


class HTESegment(Base):
    """Heterogeneous treatment effect segment discovered during analysis."""

    __tablename__ = "hte_segments"
    __table_args__ = {"schema": SCHEMA}

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    analysis_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        sa.ForeignKey(f"{SCHEMA}.experiment_analyses.analysis_id"),
        nullable=False,
    )
    experiment_id: Mapped[str] = mapped_column(sa.Text, nullable=False)
    description: Mapped[str] = mapped_column(sa.Text, nullable=False)
    feature_rules: Mapped[dict] = mapped_column(sa.JSON, nullable=False)
    gate_estimate: Mapped[float] = mapped_column(sa.Float, nullable=False)
    gate_ci_low: Mapped[float] = mapped_column(sa.Float, nullable=False)
    gate_ci_high: Mapped[float] = mapped_column(sa.Float, nullable=False)
    segment_size: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    segment_pct: Mapped[float] = mapped_column(sa.Float, nullable=False)
    stability_score: Mapped[float | None] = mapped_column(sa.Float, nullable=True)
    sql_condition: Mapped[str | None] = mapped_column(sa.Text, nullable=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def init_cli() -> None:
    """Create the pytyche schema and all tables in the analytics database."""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(sa.text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}"))
        conn.commit()
    Base.metadata.create_all(engine)
    print(f"pytyche schema and tables created in {engine.url.database!r}.")
