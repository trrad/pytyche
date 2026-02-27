"""
Behavior model for simulation (Layer 3).

Models visitor browsing and purchase behavior: funnel progression,
session structure, and experiment response. Depends on profiles.
"""

from __future__ import annotations

import dataclasses
import enum

import numpy as np

from pytyche.simulation.profiles import VisitorProfile


# ---------------------------------------------------------------------------
# Action types
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Land:
    url: str = "/"


@dataclasses.dataclass
class ViewProduct:
    product_id: str
    url: str


@dataclasses.dataclass
class AddToCart:
    product_id: str


@dataclasses.dataclass
class Checkout:
    revenue_cents: int


# Union type for all actions
Action = Land | ViewProduct | AddToCart | Checkout


# ---------------------------------------------------------------------------
# Product catalog
# ---------------------------------------------------------------------------

PRODUCT_CATALOG = [
    {"id": "prod-001", "slug": "kayak", "price_cents": 49900},
    {"id": "prod-002", "slug": "paddle", "price_cents": 7500},
    {"id": "prod-003", "slug": "life-vest", "price_cents": 8900},
    {"id": "prod-004", "slug": "dry-bag", "price_cents": 2500},
    {"id": "prod-005", "slug": "wetsuit", "price_cents": 18900},
    {"id": "prod-006", "slug": "helmet", "price_cents": 6500},
    {"id": "prod-007", "slug": "water-shoes", "price_cents": 4900},
    {"id": "prod-008", "slug": "sunscreen", "price_cents": 1500},
    {"id": "prod-009", "slug": "waterproof-camera", "price_cents": 29900},
    {"id": "prod-010", "slug": "cooler", "price_cents": 12500},
]


# ---------------------------------------------------------------------------
# Funnel state machine
# ---------------------------------------------------------------------------


class FunnelState(enum.Enum):
    LAND = "land"
    BROWSE = "browse"
    CONSIDER = "consider"
    CHECKOUT = "checkout"
    PURCHASE = "purchase"
    EXIT = "exit"


class FunnelStateMachine:
    """
    Parameterized funnel state machine driven by a VisitorProfile.

    Transition probabilities are derived from the profile, with treatment
    effects applied only to the CONSIDER -> CHECKOUT transition.
    """

    def __init__(self, profile: VisitorProfile, rng: np.random.Generator) -> None:
        self._profile = profile
        self._rng = rng

    def run(self) -> list[Action]:
        """Run one session through the funnel, return action sequence."""
        profile = self._profile
        rng = self._rng
        actions: list[Action] = []

        # LAND -> BROWSE probability: very high — not the bottleneck
        segment_browse_boost = {"new": 0.0, "returning": 0.02, "lapsed": -0.02}
        browse_boost = segment_browse_boost.get(profile.segment, 0.0)
        p_land_to_browse = float(np.clip(0.97 + browse_boost, 0.0, 1.0))

        # BROWSE -> CONSIDER: very high — not the bottleneck
        # browse_depth shapes how many products are viewed, not whether they consider
        p_browse_to_consider = 0.97

        # CONSIDER -> CHECKOUT: this IS the bottleneck — equals purchase_propensity
        # Modified by treatment_effect for treatment variant only
        base_consider_to_checkout = profile.purchase_propensity
        if profile.variant == "treatment":
            base_consider_to_checkout = float(
                np.clip(base_consider_to_checkout + profile.treatment_effect, 0.0, 1.0)
            )
        p_consider_to_checkout = base_consider_to_checkout

        # CHECKOUT -> PURCHASE: near-certain — represents form submission completion
        p_checkout_to_purchase = 0.99

        # State: LAND
        actions.append(Land(url="/"))
        state = FunnelState.LAND

        # LAND -> BROWSE or EXIT
        if rng.random() >= p_land_to_browse:
            return actions  # EXIT at LAND
        state = FunnelState.BROWSE

        # In BROWSE: view some products, then potentially move to CONSIDER
        n_products = max(1, int(rng.poisson(profile.browse_depth)))
        n_catalog = len(PRODUCT_CATALOG)
        viewed_indices = rng.integers(0, n_catalog, size=n_products)
        for idx in viewed_indices:
            product = PRODUCT_CATALOG[int(idx)]
            actions.append(
                ViewProduct(
                    product_id=product["id"],
                    url=f"/products/{product['slug']}",
                )
            )

        # BROWSE -> CONSIDER or EXIT
        if rng.random() >= p_browse_to_consider:
            return actions  # EXIT at BROWSE

        state = FunnelState.CONSIDER

        # In CONSIDER: pick the last viewed product to add to cart
        last_viewed_idx = int(viewed_indices[-1])
        considered_product = PRODUCT_CATALOG[last_viewed_idx]
        actions.append(AddToCart(product_id=considered_product["id"]))

        # CONSIDER -> CHECKOUT or EXIT
        if rng.random() >= p_consider_to_checkout:
            return actions  # EXIT at CONSIDER

        state = FunnelState.CHECKOUT

        # CHECKOUT -> PURCHASE or EXIT (cart abandonment)
        if rng.random() >= p_checkout_to_purchase:
            return actions  # EXIT at CHECKOUT

        state = FunnelState.PURCHASE

        # Generate revenue from lognormal AOV
        aov = float(rng.lognormal(mean=profile.aov_mu, sigma=profile.aov_sigma))
        revenue_cents = max(1, int(round(aov * 100)))
        actions.append(Checkout(revenue_cents=revenue_cents))

        return actions


# ---------------------------------------------------------------------------
# Multi-session generation
# ---------------------------------------------------------------------------


def generate_visitor_sessions(
    profile: VisitorProfile,
    rng: np.random.Generator,
) -> list[list[Action]]:
    """
    Generate sessions for a visitor.

    Returns a list of action sequences (one per session). The number of sessions
    is drawn from a Poisson distribution with mean = profile.session_propensity,
    with a minimum of 1.
    """
    n_sessions = max(1, int(rng.poisson(profile.session_propensity)))
    sessions = []
    for _ in range(n_sessions):
        machine = FunnelStateMachine(profile, rng)
        sessions.append(machine.run())
    return sessions
