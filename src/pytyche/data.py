"""
Data loading for pytyche analysis pipeline.

Reads experiment data exclusively from dbt models in the analytics database.
Raw Umami event tables are NOT accessed here.

Primary data source: intermediate.experiment_visitor_outcomes
Segment enrichment (current scope): analytics.segment_cache (LEFT JOIN on visitor_id)
Segment enrichment (pre-experiment scope): intermediate.experiment_pre_segments (LEFT JOIN on visitor_id, experiment_id)
"""

from __future__ import annotations

import pandas as pd
import sqlalchemy as sa

from pytyche.contracts import CausalGateError, ExperimentData, VariantData

# Segment attribute columns produced by the pivot queries. Used to detect
# whether the pre-experiment LEFT JOIN matched any rows. Update this when
# the segment registry adds/removes attribute keys.
_SEGMENT_ATTR_COLUMNS = ("lifecycle_stage", "engagement_level")


_QUERY = sa.text("""
    SELECT
        o.visitor_id,
        o.variant,
        o.assigned_at,
        o.surface,
        o.converted,
        o.revenue,
        o.orders_count,
        o.sessions_count,
        o.viewed_product,
        o.added_to_cart,
        o.started_checkout,
        o.submitted_review,
        o.review_rating,
        o.shared_product,
        s.lifecycle_stage,
        s.engagement_level,
        CAST(COALESCE(s.order_count_30d, '0') AS INTEGER) AS order_count_30d
    FROM intermediate.experiment_visitor_outcomes o
    LEFT JOIN analytics.segment_cache s
        ON o.visitor_id = s.visitor_id
    WHERE o.experiment_id = :experiment_id
""")

_PRE_EXPERIMENT_QUERY = sa.text("""
    SELECT
        o.visitor_id,
        o.variant,
        o.assigned_at,
        o.surface,
        o.converted,
        o.revenue,
        o.orders_count,
        o.sessions_count,
        o.viewed_product,
        o.added_to_cart,
        o.started_checkout,
        o.submitted_review,
        o.review_rating,
        o.shared_product,
        MAX(CASE WHEN s.attribute_key = 'lifecycle_stage' THEN s.attribute_value END) AS lifecycle_stage,
        MAX(CASE WHEN s.attribute_key = 'engagement_level' THEN s.attribute_value END) AS engagement_level,
        CAST(COALESCE(MAX(CASE WHEN s.attribute_key = 'order_count_30d' THEN s.attribute_value END), '0') AS INTEGER) AS order_count_30d
    FROM intermediate.experiment_visitor_outcomes o
    LEFT JOIN intermediate.experiment_pre_segments s
        ON o.visitor_id = s.visitor_id AND o.experiment_id = s.experiment_id
    WHERE o.experiment_id = :experiment_id
    -- Keep GROUP BY in sync with SELECT columns from _QUERY
    GROUP BY o.visitor_id, o.variant, o.assigned_at, o.surface, o.converted,
             o.revenue, o.orders_count, o.sessions_count, o.viewed_product,
             o.added_to_cart, o.started_checkout, o.submitted_review,
             o.review_rating, o.shared_product
""")


def load_experiment(
    engine: sa.engine.Engine,
    experiment_id: str,
    metric: str = "revenue_per_visitor",
    segment_scope: str = "current",
) -> ExperimentData:
    """Load experiment data from dbt analytics models.

    Queries ``experiment_visitor_outcomes`` joined with a segment table
    for the given experiment and returns a typed ``ExperimentData`` with
    per-variant ``VariantData`` (visitor-level DataFrames).

    Args:
        engine: SQLAlchemy engine connected to the analytics database.
        experiment_id: The experiment identifier to load.
        metric: Metric name to attach to the returned ``ExperimentData``.
            Defaults to ``'revenue_per_visitor'``.
        segment_scope: Which segment table to join for enrichment.
            ``'current'`` (default) joins ``analytics.segment_cache`` on
            ``visitor_id`` — reflects the visitor's current-state attributes.
            ``'pre_experiment'`` joins ``intermediate.experiment_pre_segments``
            on ``(visitor_id, experiment_id)`` — segment values are frozen at
            ``assigned_at``.

    Returns:
        ``ExperimentData`` with one ``VariantData`` per variant.

    Raises:
        ValueError: If no rows are found for the given experiment_id.
        CausalGateError: If ``segment_scope='pre_experiment'`` is requested but
            ``experiment_pre_segments`` has no rows for the experiment. Run the
            dbt pipeline to populate pre-experiment segment data before analysis.
    """
    if segment_scope not in ("current", "pre_experiment"):
        raise ValueError(
            f"Invalid segment_scope={segment_scope!r}. "
            "Must be 'current' or 'pre_experiment'."
        )

    if segment_scope == "pre_experiment":
        query = _PRE_EXPERIMENT_QUERY
    else:
        query = _QUERY

    if segment_scope == "pre_experiment":
        try:
            df = pd.read_sql(query, engine, params={"experiment_id": experiment_id})
        except pd.errors.DatabaseError as exc:
            if "experiment_pre_segments" in str(exc).lower():
                raise CausalGateError(
                    "Table intermediate.experiment_pre_segments does not exist. "
                    "Run the dbt pipeline before using segment_scope='pre_experiment'."
                ) from exc
            raise
    else:
        df = pd.read_sql(query, engine, params={"experiment_id": experiment_id})

    if df.empty:
        raise ValueError(
            f"No data found for experiment_id={experiment_id!r}. "
            "Verify the experiment exists in intermediate.experiment_visitor_outcomes."
        )

    if segment_scope == "pre_experiment" and all(
        df[col].isna().all() for col in _SEGMENT_ATTR_COLUMNS
    ):
        raise CausalGateError(
            f"No pre-experiment segment data found for experiment_id={experiment_id!r}. "
            "Run the dbt pipeline to populate intermediate.experiment_pre_segments "
            "before using segment_scope='pre_experiment'."
        )

    variants: list[VariantData] = []
    for variant_name, group in df.groupby("variant"):
        visitors = group.reset_index(drop=True)
        variants.append(
            VariantData(
                name=str(variant_name),
                visitors=visitors,
                n_visitors=len(visitors),
                n_conversions=int(visitors["converted"].sum()),
                total_revenue=float(visitors["revenue"].sum()),
            )
        )

    return ExperimentData(
        experiment_id=experiment_id,
        metric=metric,
        variants=variants,
    )
