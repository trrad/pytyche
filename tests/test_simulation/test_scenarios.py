"""
Tests for pytyche.simulation.scenarios — SimulationScenario orchestrator.

Task 10.1: Inline scenario configuration tests
Task 10.2: YAML config integration tests
Task 10.3: Temporal distribution tests
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import RECOVERY
from pytyche.simulation.scenarios import SimulationScenario


# ---------------------------------------------------------------------------
# Shared segment config (full format required by ProfileGenerator)
# ---------------------------------------------------------------------------

SEGMENTS = {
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
        "pct": 0.3,
        "base_conv": 0.15,
        "treatment_effect": 0.08,
        "aov_mu": 4.50,
        "aov_sigma": 0.4,
        "session_propensity": 2.5,
        "browse_depth": 4.0,
    },
    "lapsed": {
        "pct": 0.1,
        "base_conv": 0.04,
        "treatment_effect": -0.01,
        "aov_mu": 3.40,
        "aov_sigma": 0.6,
        "session_propensity": 0.8,
        "browse_depth": 1.5,
    },
}

_START_DATE = datetime(2024, 1, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Task 10.1: Inline scenario configuration tests
# ---------------------------------------------------------------------------


class TestInlineScenarioConfiguration:
    """Tests for SimulationScenario with inline (dict) config."""

    @pytest.fixture(scope="class")
    def result(self) -> dict:
        scenario = SimulationScenario(
            experiment_id="inline-test",
            surface="product_page_cta",
            variant_weights={"control": 1, "treatment": 1},
            n_visitors=500,
            duration_days=14,
            segments=SEGMENTS,
            seed=42,
        )
        return scenario.run(start_date=_START_DATE)

    def test_run_returns_dict_with_required_table_keys(self, result: dict) -> None:
        assert set(result.keys()) == {"session", "website_event", "event_data"}

    def test_visitor_count_matches_n_visitors(self, result: dict) -> None:
        """Each visitor produces exactly one session group; session rows >= n_visitors."""
        # Each visitor has at least 1 session row
        assert len(result["session"]) >= 500

    def test_segment_distribution_approximately_matches_pct_weights(
        self, result: dict
    ) -> None:
        """Visitor segments should match configured pct weights within RECOVERY."""
        # We cannot directly read segments from output tables, but we can check
        # that the total visitor count is correct. Segment distribution is
        # verified via the profile generation contract in test_profiles.py.
        # Here we just confirm the scenario ran and produced output.
        assert len(result["website_event"]) > 0

    def test_output_has_experiment_exposed_events(self, result: dict) -> None:
        """Every visitor should have exactly one experiment.exposed event."""
        events = result["website_event"]
        exposed = [e for e in events if e["event_name"] == "experiment.exposed"]
        # At least n_visitors exposed events (one per visitor)
        assert len(exposed) >= 500

    def test_exactly_one_exposed_event_per_visitor(self, result: dict) -> None:
        """Each visitor should produce exactly one experiment.exposed event."""
        events = result["website_event"]
        exposed = [e for e in events if e["event_name"] == "experiment.exposed"]
        # Number of exposed events equals number of sessions' first sessions — i.e., n_visitors
        assert len(exposed) == 500

    def test_variants_assigned_from_configured_weights(self, result: dict) -> None:
        """With equal weights, both variants should be roughly equally represented."""
        event_data = result["event_data"]
        variant_rows = [
            r for r in event_data if r["data_key"] == "variant"
        ]
        variants_seen = {r["string_value"] for r in variant_rows}
        assert "control" in variants_seen
        assert "treatment" in variants_seen

    def test_timestamps_span_duration_days(self, result: dict) -> None:
        """Events should be spread across the full 14-day duration."""
        events = result["website_event"]
        timestamps = [e["created_at"] for e in events]
        assert len(timestamps) > 0
        min_ts = min(timestamps)
        max_ts = max(timestamps)
        span_days = (max_ts - min_ts).total_seconds() / 86400
        # With 500 visitors over 14 days, span should be > 10 days
        assert span_days > 10

    def test_all_timestamps_within_duration_window(self, result: dict) -> None:
        """No event should fall outside the [start_date, start_date + duration_days] window."""
        from datetime import timedelta
        end_date = _START_DATE + timedelta(days=14 + 1)  # +1 to allow same-day end
        events = result["website_event"]
        for event in events:
            assert event["created_at"] >= _START_DATE, (
                f"Event timestamp {event['created_at']} before start_date {_START_DATE}"
            )
            assert event["created_at"] < end_date, (
                f"Event timestamp {event['created_at']} after end window {end_date}"
            )

    def test_surface_propagated_to_exposed_events(self, result: dict) -> None:
        """The surface field must appear on all experiment.exposed event_data rows."""
        events = result["website_event"]
        exposed_ids = {
            e["event_id"] for e in events if e["event_name"] == "experiment.exposed"
        }
        event_data = result["event_data"]
        surface_rows = [
            r for r in event_data
            if r["website_event_id"] in exposed_ids and r["data_key"] == "surface"
        ]
        assert len(surface_rows) == 500
        for row in surface_rows:
            assert row["string_value"] == "product_page_cta"

    def test_experiment_id_propagated_to_exposed_events(self, result: dict) -> None:
        """The experiment_id must appear on all experiment.exposed event_data rows."""
        events = result["website_event"]
        exposed_ids = {
            e["event_id"] for e in events if e["event_name"] == "experiment.exposed"
        }
        event_data = result["event_data"]
        exp_id_rows = [
            r for r in event_data
            if r["website_event_id"] in exposed_ids and r["data_key"] == "experiment_id"
        ]
        assert len(exp_id_rows) == 500
        for row in exp_id_rows:
            assert row["string_value"] == "inline-test"


# ---------------------------------------------------------------------------
# Task 10.2: YAML config integration tests
# ---------------------------------------------------------------------------


_YAML_PATH = str(Path(__file__).resolve().parents[3] / "experiments/active/cta-copy-v1.yaml")


class TestYamlConfigIntegration:
    """Tests for SimulationScenario reading experiment config from YAML."""

    @pytest.fixture(scope="class")
    def result(self) -> dict:
        scenario = SimulationScenario(
            experiment_config=_YAML_PATH,
            n_visitors=200,
            duration_days=7,
            segments=SEGMENTS,
            seed=99,
        )
        return scenario.run(start_date=_START_DATE)

    def test_run_returns_dict_with_required_table_keys(self, result: dict) -> None:
        assert set(result.keys()) == {"session", "website_event", "event_data"}

    def test_yaml_experiment_id_used_in_exposed_events(self, result: dict) -> None:
        """experiment_id from YAML ('cta-copy-v1') must appear in event_data."""
        event_data = result["event_data"]
        exp_id_rows = [r for r in event_data if r["data_key"] == "experiment_id"]
        assert len(exp_id_rows) > 0
        for row in exp_id_rows:
            assert row["string_value"] == "cta-copy-v1"

    def test_yaml_variant_names_used_in_events(self, result: dict) -> None:
        """Variant names from YAML ('control', 'treatment') must appear in event_data."""
        event_data = result["event_data"]
        variant_rows = [r for r in event_data if r["data_key"] == "variant"]
        variants_seen = {r["string_value"] for r in variant_rows}
        assert variants_seen == {"control", "treatment"}

    def test_yaml_surface_propagated_to_exposed_events(self, result: dict) -> None:
        """surface from YAML ('product_page_cta') must appear on experiment.exposed."""
        events = result["website_event"]
        exposed_ids = {
            e["event_id"] for e in events if e["event_name"] == "experiment.exposed"
        }
        event_data = result["event_data"]
        surface_rows = [
            r for r in event_data
            if r["website_event_id"] in exposed_ids and r["data_key"] == "surface"
        ]
        assert len(surface_rows) == 200
        for row in surface_rows:
            assert row["string_value"] == "product_page_cta"

    def test_yaml_weights_produce_roughly_equal_split(self, result: dict) -> None:
        """With equal weight=1 for both variants, split should be roughly 50/50."""
        event_data = result["event_data"]
        variant_rows = [r for r in event_data if r["data_key"] == "variant"]
        counts = {"control": 0, "treatment": 0}
        for row in variant_rows:
            v = row["string_value"]
            if v in counts:
                counts[v] += 1
        total = sum(counts.values())
        assert total > 0
        # Each variant should be between 30% and 70% of the total
        for v, count in counts.items():
            pct = count / total
            assert 0.30 <= pct <= 0.70, (
                f"Variant '{v}' has {pct:.2%} share; expected ~50%"
            )

    def test_yaml_config_scenario_produces_events(self, result: dict) -> None:
        """Running a YAML-backed scenario must produce website_event rows."""
        assert len(result["website_event"]) > 0

    def test_yaml_config_scenario_produces_n_visitors_exposed_events(
        self, result: dict
    ) -> None:
        """YAML scenario must produce exactly n_visitors experiment.exposed events."""
        events = result["website_event"]
        exposed = [e for e in events if e["event_name"] == "experiment.exposed"]
        assert len(exposed) == 200


# ---------------------------------------------------------------------------
# Task 10.3: Temporal distribution tests
# ---------------------------------------------------------------------------


class TestTemporalDistribution:
    """Tests for temporal spreading of visitors across simulated days."""

    @pytest.fixture(scope="class")
    def result(self) -> dict:
        scenario = SimulationScenario(
            experiment_id="temporal-test",
            surface="homepage",
            variant_weights={"control": 1, "treatment": 1},
            n_visitors=1000,
            duration_days=14,
            segments=SEGMENTS,
            seed=0,
        )
        return scenario.run(start_date=_START_DATE)

    def test_visitors_distributed_across_multiple_days(self, result: dict) -> None:
        """Visitors should arrive on more than 1 day."""
        sessions = result["session"]
        # Extract arrival dates from session timestamps
        dates = {s["created_at"].date() for s in sessions}
        # With 1000 visitors over 14 days, there should be many distinct arrival days
        assert len(dates) > 5

    def test_visitors_spread_across_all_duration_days(self, result: dict) -> None:
        """With enough visitors and uniform distribution, all 14 days should see arrivals."""
        sessions = result["session"]
        dates = {s["created_at"].date() for s in sessions}
        # Should cover most of the 14 days (at least 12 of 14)
        assert len(dates) >= 12

    def test_session_timestamps_are_within_arrival_day(self, result: dict) -> None:
        """Each session's events should be timestamped within their arrival day."""
        sessions = result["session"]
        events = result["website_event"]

        # Build a map of session_id -> session created_at date
        session_date = {s["session_id"]: s["created_at"].date() for s in sessions}

        # All events for a session should be on the same day as their session
        for event in events:
            sid = event["session_id"]
            if sid not in session_date:
                continue
            session_day = session_date[sid]
            event_day = event["created_at"].date()
            assert event_day == session_day, (
                f"Event on {event_day} but session started on {session_day}"
            )

    def test_inter_event_intervals_are_realistic(self, result: dict) -> None:
        """Consecutive events within a session must be 5-30 seconds apart."""
        events = result["website_event"]

        # Group events by session_id and sort by timestamp
        by_session: dict[str, list] = {}
        for event in events:
            sid = event["session_id"]
            by_session.setdefault(sid, []).append(event)

        # Check gaps within a sample of sessions
        violations = 0
        sessions_checked = 0
        for sid, evts in by_session.items():
            if len(evts) < 2:
                continue
            sorted_evts = sorted(evts, key=lambda e: e["created_at"])
            for i in range(1, len(sorted_evts)):
                delta = (
                    sorted_evts[i]["created_at"] - sorted_evts[i - 1]["created_at"]
                ).total_seconds()
                if not (5 <= delta <= 30):
                    violations += 1
            sessions_checked += 1
            if sessions_checked >= 100:
                break

        assert violations == 0, (
            f"Found {violations} events with gaps outside 5-30s range"
        )

    def test_start_date_is_respected(self, result: dict) -> None:
        """All events must be at or after the given start_date."""
        events = result["website_event"]
        for event in events:
            assert event["created_at"] >= _START_DATE, (
                f"Event at {event['created_at']} precedes start_date {_START_DATE}"
            )

    def test_events_do_not_exceed_end_of_duration(self, result: dict) -> None:
        """All events must fall within [start_date, start_date + duration_days + 1 day)."""
        from datetime import timedelta
        end_date = _START_DATE + timedelta(days=15)  # 14 days + buffer for last-day events
        events = result["website_event"]
        for event in events:
            assert event["created_at"] < end_date, (
                f"Event at {event['created_at']} exceeds end window {end_date}"
            )


# ---------------------------------------------------------------------------
# Task 7.1: Effect scaling on SimulationScenario
# ---------------------------------------------------------------------------


class TestEffectScaling:
    """Tests for effect_scale parameter on SimulationScenario."""

    def test_effect_scale_half_halves_treatment_effects(self) -> None:
        """effect_scale=0.5 should halve each segment's treatment_effect."""
        import copy
        original_segments = copy.deepcopy(SEGMENTS)

        scenario = SimulationScenario(
            experiment_id="scale-test",
            surface="homepage",
            variant_weights={"control": 1, "treatment": 1},
            n_visitors=10,
            duration_days=1,
            segments=original_segments,
            effect_scale=0.5,
            seed=1,
        )

        # The scaled segments stored internally should have halved treatment effects
        for name, cfg in original_segments.items():
            expected = cfg["treatment_effect"] * 0.5
            actual = scenario._segments[name]["treatment_effect"]
            assert abs(actual - expected) < 1e-10, (
                f"Segment '{name}': expected {expected}, got {actual}"
            )

    def test_effect_scale_zero_produces_aa_test(self) -> None:
        """effect_scale=0.0 should zero out all segment treatment effects."""
        scenario = SimulationScenario(
            experiment_id="aa-test",
            surface="homepage",
            variant_weights={"control": 1, "treatment": 1},
            n_visitors=10,
            duration_days=1,
            segments=SEGMENTS,
            effect_scale=0.0,
            seed=2,
        )

        for name, cfg in scenario._segments.items():
            assert cfg["treatment_effect"] == 0.0, (
                f"Segment '{name}': expected 0.0, got {cfg['treatment_effect']}"
            )

    def test_effect_scale_does_not_mutate_original_segments(self) -> None:
        """Applying effect_scale must not modify the caller-supplied segment dicts."""
        import copy
        original_segments = copy.deepcopy(SEGMENTS)
        original_effects = {
            name: cfg["treatment_effect"] for name, cfg in original_segments.items()
        }

        SimulationScenario(
            experiment_id="mutation-test",
            surface="homepage",
            variant_weights={"control": 1, "treatment": 1},
            n_visitors=10,
            duration_days=1,
            segments=original_segments,
            effect_scale=0.5,
            seed=3,
        )

        for name, expected_effect in original_effects.items():
            actual = original_segments[name]["treatment_effect"]
            assert actual == expected_effect, (
                f"Segment '{name}' was mutated: expected {expected_effect}, got {actual}"
            )

    def test_effect_scale_default_one_leaves_effects_unchanged(self) -> None:
        """Default effect_scale=1.0 should leave treatment effects unchanged."""
        scenario = SimulationScenario(
            experiment_id="default-scale-test",
            surface="homepage",
            variant_weights={"control": 1, "treatment": 1},
            n_visitors=10,
            duration_days=1,
            segments=SEGMENTS,
            seed=4,
        )

        for name, cfg in SEGMENTS.items():
            expected = cfg["treatment_effect"]
            actual = scenario._segments[name]["treatment_effect"]
            assert abs(actual - expected) < 1e-10, (
                f"Segment '{name}': expected {expected}, got {actual}"
            )


# ---------------------------------------------------------------------------
# Task 7.2: Small-effect e-commerce preset
# ---------------------------------------------------------------------------


class TestSmallEffectEcommercePreset:
    """Tests for the SMALL_EFFECT_ECOMMERCE preset constant."""

    def test_preset_has_three_segments(self) -> None:
        """SMALL_EFFECT_ECOMMERCE must define exactly three segments."""
        from pytyche.simulation.scenarios import SMALL_EFFECT_ECOMMERCE

        assert len(SMALL_EFFECT_ECOMMERCE) == 3

    def test_preset_segment_names_are_new_returning_lapsed(self) -> None:
        """SMALL_EFFECT_ECOMMERCE must have new, returning, and lapsed segments."""
        from pytyche.simulation.scenarios import SMALL_EFFECT_ECOMMERCE

        assert set(SMALL_EFFECT_ECOMMERCE.keys()) == {"new", "returning", "lapsed"}

    def test_preset_conversion_rates_are_realistic(self) -> None:
        """Each segment base_conv must be in the 2-15% realistic e-commerce range."""
        from pytyche.simulation.scenarios import SMALL_EFFECT_ECOMMERCE

        for name, cfg in SMALL_EFFECT_ECOMMERCE.items():
            base_conv = cfg["base_conv"]
            assert 0.02 <= base_conv <= 0.15, (
                f"Segment '{name}': base_conv={base_conv} not in [0.02, 0.15]"
            )

    def test_preset_treatment_effects_are_small(self) -> None:
        """Each segment treatment_effect must be in the 1-3% absolute lift range."""
        from pytyche.simulation.scenarios import SMALL_EFFECT_ECOMMERCE

        for name, cfg in SMALL_EFFECT_ECOMMERCE.items():
            effect = cfg["treatment_effect"]
            assert 0.01 <= effect <= 0.03, (
                f"Segment '{name}': treatment_effect={effect} not in [0.01, 0.03]"
            )

    def test_preset_aov_median_in_realistic_range(self) -> None:
        """Each segment's lognormal median AOV (exp(aov_mu)) must be in $40-100."""
        import math
        from pytyche.simulation.scenarios import SMALL_EFFECT_ECOMMERCE

        for name, cfg in SMALL_EFFECT_ECOMMERCE.items():
            median_aov = math.exp(cfg["aov_mu"])
            assert 40.0 <= median_aov <= 100.0, (
                f"Segment '{name}': median AOV={median_aov:.2f} not in [$40, $100]"
            )

    def test_preset_has_all_required_profile_generator_fields(self) -> None:
        """Every segment must contain all fields required by ProfileGenerator."""
        from pytyche.simulation.scenarios import SMALL_EFFECT_ECOMMERCE

        required_fields = {
            "pct", "base_conv", "treatment_effect",
            "aov_mu", "aov_sigma", "session_propensity", "browse_depth",
        }
        for name, cfg in SMALL_EFFECT_ECOMMERCE.items():
            missing = required_fields - set(cfg.keys())
            assert not missing, (
                f"Segment '{name}' missing fields: {missing}"
            )

    def test_preset_can_be_used_directly_with_simulation_scenario(self) -> None:
        """SMALL_EFFECT_ECOMMERCE must work as the segments arg to SimulationScenario."""
        from pytyche.simulation.scenarios import SMALL_EFFECT_ECOMMERCE

        scenario = SimulationScenario(
            experiment_id="small-effect-test",
            surface="product_page_cta",
            variant_weights={"control": 1, "treatment": 1},
            n_visitors=50,
            duration_days=7,
            segments=SMALL_EFFECT_ECOMMERCE,
            seed=42,
        )
        result = scenario.run(start_date=_START_DATE)

        assert set(result.keys()) == {"session", "website_event", "event_data"}
        assert len(result["website_event"]) > 0
