"""
Data loading for pytyche analysis pipeline.

Reads experiment data exclusively from dbt models in the analytics database.
Raw Umami event tables are NOT accessed here.

Primary data source: intermediate.experiment_visitor_outcomes
Segment enrichment: analytics.segment_cache (LEFT JOIN on visitor_id)
"""

from __future__ import annotations

import pandas as pd
import sqlalchemy as sa

from pytyche.contracts import ExperimentData, VariantData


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


def load_experiment(
    engine: sa.engine.Engine,
    experiment_id: str,
    metric: str = "revenue_per_visitor",
) -> ExperimentData:
    """Load experiment data from dbt analytics models.

    Queries ``experiment_visitor_outcomes`` joined with ``segment_cache``
    for the given experiment and returns a typed ``ExperimentData`` with
    per-variant ``VariantData`` (visitor-level DataFrames).

    Args:
        engine: SQLAlchemy engine connected to the analytics database.
        experiment_id: The experiment identifier to load.
        metric: Metric name to attach to the returned ``ExperimentData``.
            Defaults to ``'revenue_per_visitor'``.

    Returns:
        ``ExperimentData`` with one ``VariantData`` per variant.

    Raises:
        ValueError: If no rows are found for the given experiment_id.
    """
    df = pd.read_sql(
        _QUERY,
        engine,
        params={"experiment_id": experiment_id},
    )

    if df.empty:
        raise ValueError(
            f"No data found for experiment_id={experiment_id!r}. "
            "Verify the experiment exists in intermediate.experiment_visitor_outcomes."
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
