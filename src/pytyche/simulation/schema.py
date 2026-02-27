"""
Umami schema constants for simulation.

Single reference module for all column names, event types, data types,
and event/data-key constants used across the simulation package.
All other simulation modules import from here.
"""

# ---------------------------------------------------------------------------
# Session table columns
# ---------------------------------------------------------------------------
SESSION_COLUMNS = (
    "session_id",
    "website_id",
    "created_at",
    "browser",
    "os",
    "device",
    "screen",
    "language",
    "country",
    "region",
    "city",
)

# ---------------------------------------------------------------------------
# website_event table columns
# ---------------------------------------------------------------------------
WEBSITE_EVENT_COLUMNS = (
    "event_id",
    "website_id",
    "session_id",
    "created_at",
    "url_path",
    "url_query",
    "referrer_path",
    "referrer_query",
    "referrer_domain",
    "page_title",
    "event_type",
    "event_name",
    "visit_id",
    "hostname",
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_content",
    "utm_term",
)

# ---------------------------------------------------------------------------
# event_data table columns
# ---------------------------------------------------------------------------
EVENT_DATA_COLUMNS = (
    "website_event_id",
    "data_key",
    "string_value",
    "number_value",
    "date_value",
    "data_type",
)

# ---------------------------------------------------------------------------
# Event type constants (website_event.event_type)
# ---------------------------------------------------------------------------
EVENT_TYPE_PAGEVIEW = 1
EVENT_TYPE_CUSTOM = 2

# ---------------------------------------------------------------------------
# Data type constants (event_data.data_type)
# ---------------------------------------------------------------------------
DATA_TYPE_STRING = 1
DATA_TYPE_NUMBER = 2
DATA_TYPE_DATE = 3

# ---------------------------------------------------------------------------
# Storefront event names (website_event.event_name for custom events)
# ---------------------------------------------------------------------------
EVENT_EXPERIMENT_EXPOSED = "experiment.exposed"
EVENT_PRODUCT_VIEWED = "product.viewed"
EVENT_CART_ITEM_ADDED = "cart.item_added"
EVENT_CHECKOUT_STARTED = "checkout.started"
EVENT_CHECKOUT_COMPLETED = "checkout.completed"
EVENT_REVIEW_SUBMITTED = "review.submitted"
EVENT_PRODUCT_SHARED = "product.shared"

# ---------------------------------------------------------------------------
# Event data keys (event_data.data_key)
# ---------------------------------------------------------------------------
DATA_KEY_EXPERIMENT_ID = "experiment_id"
DATA_KEY_VARIANT = "variant"
DATA_KEY_SURFACE = "surface"
DATA_KEY_VISITOR_ID = "visitor_id"
DATA_KEY_EXPERIMENTS = "experiments"
DATA_KEY_REVENUE = "revenue"
