"""
Tests for pytyche.simulation.behavior — funnel state machine and action generation.

Task 6.1: Funnel state machine tests
Task 6.2: Treatment effect on transitions tests
Task 6.3: Multi-session visitor tests
Task 6.4: Action sequence structure tests

These tests define the contract for FunnelStateMachine and generate_visitor_sessions().
They will fail with ImportError until the implementation is written (RED phase).

Tolerance constants:
    RECOVERY = 0.1  — statistical parameter recovery with large N
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tests.conftest import RECOVERY
from pytyche.simulation.profiles import VisitorProfile
from pytyche.simulation.behavior import (
    Action,
    AddToCart,
    Checkout,
    FunnelState,
    FunnelStateMachine,
    Land,
    ViewProduct,
    generate_visitor_sessions,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_profile(
    *,
    segment: str = "new",
    variant: str = "control",
    session_propensity: float = 1.0,
    browse_depth: float = 2.0,
    purchase_propensity: float = 0.3,
    treatment_effect: float = 0.1,
) -> VisitorProfile:
    """Create a minimal VisitorProfile for testing."""
    return VisitorProfile(
        visitor_id="test-v0",
        segment=segment,
        variant=variant,
        device="desktop",
        browser="TestBrowser/1.0",
        os="Linux x86_64",
        language="en_US",
        country="US",
        region="California",
        city="San Francisco",
        screen="1920x1080",
        session_propensity=session_propensity,
        browse_depth=browse_depth,
        purchase_propensity=purchase_propensity,
        aov_mu=4.0,
        aov_sigma=0.5,
        treatment_effect=treatment_effect,
    )


# ---------------------------------------------------------------------------
# Task 6.4: Action sequence structure tests
# ---------------------------------------------------------------------------


class TestActionTypes:
    """Tests that action types are well-formed dataclasses."""

    def test_land_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(Land)

    def test_view_product_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(ViewProduct)

    def test_add_to_cart_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(AddToCart)

    def test_checkout_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(Checkout)

    def test_land_has_url_field(self) -> None:
        action = Land()
        assert hasattr(action, "url")
        assert action.url == "/"

    def test_view_product_has_product_id_and_url(self) -> None:
        action = ViewProduct(product_id="prod-001", url="/products/kayak")
        assert action.product_id == "prod-001"
        assert action.url == "/products/kayak"

    def test_add_to_cart_has_product_id(self) -> None:
        action = AddToCart(product_id="prod-001")
        assert action.product_id == "prod-001"

    def test_checkout_has_revenue_cents(self) -> None:
        action = Checkout(revenue_cents=4990)
        assert action.revenue_cents == 4990


# ---------------------------------------------------------------------------
# Task 6.1: Funnel state machine tests
# ---------------------------------------------------------------------------


class TestFunnelStateMachine:
    """Tests for FunnelStateMachine — state transitions and action sequence."""

    def test_run_returns_list(self) -> None:
        profile = _make_profile()
        rng = np.random.default_rng(42)
        machine = FunnelStateMachine(profile, rng)
        result = machine.run()
        assert isinstance(result, list)

    def test_sequence_starts_with_land(self) -> None:
        """Every session must begin with a Land action."""
        profile = _make_profile()
        rng = np.random.default_rng(42)
        machine = FunnelStateMachine(profile, rng)
        actions = machine.run()
        assert len(actions) >= 1
        assert isinstance(actions[0], Land)

    def test_sequence_contains_typed_action_objects(self) -> None:
        """All items in the action sequence must be typed Action instances."""
        profile = _make_profile()
        rng = np.random.default_rng(42)
        machine = FunnelStateMachine(profile, rng)
        actions = machine.run()
        valid_types = (Land, ViewProduct, AddToCart, Checkout)
        for action in actions:
            assert isinstance(action, valid_types), (
                f"Expected Action type, got {type(action).__name__}"
            )

    def test_land_appears_before_view_product(self) -> None:
        """Land must precede any ViewProduct in the sequence."""
        profile = _make_profile(purchase_propensity=0.9, browse_depth=5.0)
        rng = np.random.default_rng(0)
        # Run enough sessions to get a ViewProduct
        for seed in range(50):
            rng2 = np.random.default_rng(seed)
            machine = FunnelStateMachine(profile, rng2)
            actions = machine.run()
            if any(isinstance(a, ViewProduct) for a in actions):
                land_idx = next(i for i, a in enumerate(actions) if isinstance(a, Land))
                vp_idx = next(i for i, a in enumerate(actions) if isinstance(a, ViewProduct))
                assert land_idx < vp_idx
                break

    def test_view_product_appears_before_add_to_cart(self) -> None:
        """ViewProduct must precede AddToCart in the sequence."""
        profile = _make_profile(purchase_propensity=0.9, browse_depth=5.0)
        # Run enough sessions to get AddToCart
        for seed in range(100):
            rng = np.random.default_rng(seed)
            machine = FunnelStateMachine(profile, rng)
            actions = machine.run()
            if any(isinstance(a, AddToCart) for a in actions):
                vp_idx = next(i for i, a in enumerate(actions) if isinstance(a, ViewProduct))
                cart_idx = next(i for i, a in enumerate(actions) if isinstance(a, AddToCart))
                assert vp_idx < cart_idx
                break

    def test_add_to_cart_appears_before_checkout(self) -> None:
        """AddToCart must precede Checkout in the sequence."""
        profile = _make_profile(purchase_propensity=0.9, browse_depth=5.0)
        for seed in range(200):
            rng = np.random.default_rng(seed)
            machine = FunnelStateMachine(profile, rng)
            actions = machine.run()
            if any(isinstance(a, Checkout) for a in actions):
                cart_idx = next(i for i, a in enumerate(actions) if isinstance(a, AddToCart))
                checkout_idx = next(i for i, a in enumerate(actions) if isinstance(a, Checkout))
                assert cart_idx < checkout_idx
                break

    def test_exit_is_possible_without_purchase(self) -> None:
        """With low purchase_propensity, most sessions should exit without Checkout."""
        profile = _make_profile(purchase_propensity=0.01)
        n_no_checkout = 0
        for seed in range(50):
            rng = np.random.default_rng(seed)
            machine = FunnelStateMachine(profile, rng)
            actions = machine.run()
            if not any(isinstance(a, Checkout) for a in actions):
                n_no_checkout += 1
        # With propensity=0.01, far more than half should exit without purchase
        assert n_no_checkout > 25

    def test_high_propensity_produces_checkouts(self) -> None:
        """With high purchase_propensity, some sessions should produce Checkout."""
        profile = _make_profile(purchase_propensity=0.95, browse_depth=5.0)
        n_checkout = 0
        for seed in range(50):
            rng = np.random.default_rng(seed)
            machine = FunnelStateMachine(profile, rng)
            actions = machine.run()
            if any(isinstance(a, Checkout) for a in actions):
                n_checkout += 1
        assert n_checkout > 0

    def test_checkout_has_positive_revenue_cents(self) -> None:
        """Checkout action must have revenue_cents > 0."""
        profile = _make_profile(purchase_propensity=0.95, browse_depth=5.0)
        for seed in range(200):
            rng = np.random.default_rng(seed)
            machine = FunnelStateMachine(profile, rng)
            actions = machine.run()
            for action in actions:
                if isinstance(action, Checkout):
                    assert action.revenue_cents > 0
                    return
        pytest.fail("No Checkout produced in 200 seeds with high propensity")

    def test_funnel_state_enum_has_required_states(self) -> None:
        """FunnelState must define LAND, BROWSE, CONSIDER, CHECKOUT, PURCHASE, EXIT."""
        required = {"LAND", "BROWSE", "CONSIDER", "CHECKOUT", "PURCHASE", "EXIT"}
        actual = {s.name for s in FunnelState}
        assert required.issubset(actual), (
            f"Missing FunnelState members: {required - actual}"
        )

    def test_at_most_one_checkout_per_session(self) -> None:
        """A session can produce at most one Checkout action."""
        profile = _make_profile(purchase_propensity=0.9)
        for seed in range(50):
            rng = np.random.default_rng(seed)
            machine = FunnelStateMachine(profile, rng)
            actions = machine.run()
            checkouts = [a for a in actions if isinstance(a, Checkout)]
            assert len(checkouts) <= 1, (
                f"Session produced {len(checkouts)} Checkout actions; expected at most 1"
            )


# ---------------------------------------------------------------------------
# Task 6.2: Treatment effect on transitions tests
# ---------------------------------------------------------------------------


class TestTreatmentEffect:
    """Tests that treatment effect modifies CONSIDER→CHECKOUT transition only."""

    N = 5_000  # large enough for RECOVERY tolerance

    def _conversion_rate(
        self,
        variant: str,
        purchase_propensity: float,
        treatment_effect: float,
        seed: int = 42,
    ) -> float:
        """Generate N sessions and return conversion rate."""
        rng = np.random.default_rng(seed)
        n_converted = 0
        for _ in range(self.N):
            profile = _make_profile(
                variant=variant,
                purchase_propensity=purchase_propensity,
                treatment_effect=treatment_effect,
                browse_depth=3.0,
            )
            machine = FunnelStateMachine(profile, rng)
            actions = machine.run()
            if any(isinstance(a, Checkout) for a in actions):
                n_converted += 1
        return n_converted / self.N

    def test_treatment_conversion_rate_higher_than_control(self) -> None:
        """Treatment group with positive treatment_effect should convert at a higher rate."""
        control_rate = self._conversion_rate(
            variant="control",
            purchase_propensity=0.20,
            treatment_effect=0.10,
        )
        treatment_rate = self._conversion_rate(
            variant="treatment",
            purchase_propensity=0.20,
            treatment_effect=0.10,
        )
        assert treatment_rate > control_rate, (
            f"treatment_rate={treatment_rate:.4f} should exceed control_rate={control_rate:.4f}"
        )

    def test_control_conversion_rate_unaffected_by_treatment_effect(self) -> None:
        """Control group conversion rate should not be shifted by treatment_effect."""
        base_conv = 0.15
        treatment_effect = 0.10
        # Control rate should recover base purchase_propensity, not base+effect
        control_rate = self._conversion_rate(
            variant="control",
            purchase_propensity=base_conv,
            treatment_effect=treatment_effect,
        )
        # The control rate should be close to base_conv (within RECOVERY)
        # and NOT close to base_conv + treatment_effect
        assert abs(control_rate - base_conv) < RECOVERY, (
            f"control_rate={control_rate:.4f} should be within RECOVERY of base_conv={base_conv}"
        )

    def test_treatment_conversion_rate_approximately_matches_base_plus_effect(
        self,
    ) -> None:
        """Treatment conversion rate should recover purchase_propensity + treatment_effect."""
        base_conv = 0.15
        treatment_effect = 0.10
        treatment_rate = self._conversion_rate(
            variant="treatment",
            purchase_propensity=base_conv,
            treatment_effect=treatment_effect,
        )
        expected = base_conv + treatment_effect
        assert abs(treatment_rate - expected) < RECOVERY, (
            f"treatment_rate={treatment_rate:.4f} should be within RECOVERY of "
            f"expected={expected:.4f}"
        )

    def test_negative_treatment_effect_reduces_conversion(self) -> None:
        """Negative treatment_effect should reduce treatment conversion below control."""
        control_rate = self._conversion_rate(
            variant="control",
            purchase_propensity=0.20,
            treatment_effect=-0.10,
            seed=99,
        )
        treatment_rate = self._conversion_rate(
            variant="treatment",
            purchase_propensity=0.20,
            treatment_effect=-0.10,
            seed=99,
        )
        assert treatment_rate < control_rate, (
            f"treatment_rate={treatment_rate:.4f} should be below "
            f"control_rate={control_rate:.4f} for negative effect"
        )

    def test_zero_treatment_effect_means_equal_rates(self) -> None:
        """Zero treatment_effect: treatment and control should have equal conversion rates."""
        control_rate = self._conversion_rate(
            variant="control",
            purchase_propensity=0.20,
            treatment_effect=0.0,
            seed=7,
        )
        treatment_rate = self._conversion_rate(
            variant="treatment",
            purchase_propensity=0.20,
            treatment_effect=0.0,
            seed=7,
        )
        # With zero effect, both should recover base_conv within RECOVERY
        assert abs(control_rate - 0.20) < RECOVERY
        assert abs(treatment_rate - 0.20) < RECOVERY


# ---------------------------------------------------------------------------
# Task 6.3: Multi-session visitor tests
# ---------------------------------------------------------------------------


class TestMultiSession:
    """Tests for generate_visitor_sessions() — multi-session generation."""

    def test_returns_list_of_lists(self) -> None:
        """generate_visitor_sessions must return a list of action sequences."""
        profile = _make_profile(session_propensity=1.0)
        rng = np.random.default_rng(42)
        sessions = generate_visitor_sessions(profile, rng)
        assert isinstance(sessions, list)
        for session in sessions:
            assert isinstance(session, list)

    def test_minimum_one_session_generated(self) -> None:
        """Every visitor must have at least one session."""
        profile = _make_profile(session_propensity=0.1)  # very low, but still >= 1
        for seed in range(20):
            rng = np.random.default_rng(seed)
            sessions = generate_visitor_sessions(profile, rng)
            assert len(sessions) >= 1, (
                f"Expected at least 1 session, got {len(sessions)}"
            )

    def test_session_propensity_3_generates_roughly_3_sessions(self) -> None:
        """Mean session count across many visitors should recover session_propensity=3."""
        n_visitors = 5_000
        rng = np.random.default_rng(42)
        session_counts = []
        for _ in range(n_visitors):
            profile = _make_profile(session_propensity=3.0)
            sessions = generate_visitor_sessions(profile, rng)
            session_counts.append(len(sessions))
        mean_sessions = sum(session_counts) / len(session_counts)
        assert abs(mean_sessions - 3.0) < RECOVERY, (
            f"mean_sessions={mean_sessions:.3f}, expected~3.0, tol={RECOVERY}"
        )

    def test_each_session_starts_with_land(self) -> None:
        """Each session in the returned list must begin with a Land action."""
        profile = _make_profile(session_propensity=3.0)
        rng = np.random.default_rng(42)
        sessions = generate_visitor_sessions(profile, rng)
        for i, session in enumerate(sessions):
            assert len(session) >= 1, f"Session {i} is empty"
            assert isinstance(session[0], Land), (
                f"Session {i} does not start with Land: {type(session[0]).__name__}"
            )

    def test_sessions_are_independent(self) -> None:
        """Multiple sessions should not share state — each is a fresh funnel run."""
        # Verify by checking that actions in one session don't bleed into another.
        # A simple check: each session has its own Land action.
        profile = _make_profile(session_propensity=3.0, purchase_propensity=0.5)
        rng = np.random.default_rng(42)
        sessions = generate_visitor_sessions(profile, rng)
        # Each session should have exactly one Land (at the start)
        for i, session in enumerate(sessions):
            land_count = sum(1 for a in session if isinstance(a, Land))
            assert land_count == 1, (
                f"Session {i} has {land_count} Land actions; expected exactly 1"
            )

    def test_conversion_in_any_session_is_possible(self) -> None:
        """A visitor with multiple sessions can convert in any of them."""
        n_visitors = 500
        rng = np.random.default_rng(42)
        any_conversion_found = False
        for _ in range(n_visitors):
            profile = _make_profile(
                session_propensity=3.0,
                purchase_propensity=0.3,
                browse_depth=3.0,
            )
            sessions = generate_visitor_sessions(profile, rng)
            for session in sessions:
                if any(isinstance(a, Checkout) for a in session):
                    any_conversion_found = True
                    break
            if any_conversion_found:
                break
        assert any_conversion_found, (
            "No conversion found across 500 visitors with 3 sessions each at 30% propensity"
        )

    def test_high_session_propensity_produces_more_sessions_than_low(self) -> None:
        """Visitors with higher session_propensity should average more sessions."""
        n_visitors = 1_000
        rng_low = np.random.default_rng(42)
        rng_high = np.random.default_rng(42)

        low_counts = []
        high_counts = []

        for _ in range(n_visitors):
            profile_low = _make_profile(session_propensity=1.0)
            profile_high = _make_profile(session_propensity=4.0)
            low_counts.append(len(generate_visitor_sessions(profile_low, rng_low)))
            high_counts.append(len(generate_visitor_sessions(profile_high, rng_high)))

        assert sum(high_counts) / len(high_counts) > sum(low_counts) / len(low_counts)
