"""
Tests for pytyche.simulation.profiles — visitor profile generation.

Task 4.1: Profile generation tests
Task 4.2: Profile parameterization tests

These tests define the contract for VisitorProfile and ProfileGenerator.
They will fail with ImportError until the implementation is written (RED phase).

Tolerance constants:
    RECOVERY = 0.1  — statistical parameter recovery with n >= 1000
"""

from __future__ import annotations

import pytest

from tests.conftest import RECOVERY
from pytyche.simulation.profiles import ProfileGenerator, VisitorProfile


# ---------------------------------------------------------------------------
# Shared segment config (same format as core.py)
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
        "session_propensity": 1.0,
        "browse_depth": 1.5,
    },
}

N_VISITORS = 2_000  # large enough for RECOVERY tolerance


# ---------------------------------------------------------------------------
# Task 4.1: Profile generation tests
# ---------------------------------------------------------------------------


class TestProfileGeneration:
    """Tests for ProfileGenerator.generate() — structural and distributional properties."""

    @pytest.fixture(scope="class")
    def profiles(self) -> list[VisitorProfile]:
        gen = ProfileGenerator(seed=42)
        return gen.generate(
            n_visitors=N_VISITORS,
            segments=SEGMENTS,
            experiment_id="test-exp",
        )

    def test_correct_number_of_profiles_generated(
        self, profiles: list[VisitorProfile]
    ) -> None:
        assert len(profiles) == N_VISITORS

    def test_visitor_ids_are_unique(self, profiles: list[VisitorProfile]) -> None:
        ids = [p.visitor_id for p in profiles]
        assert len(ids) == len(set(ids))

    def test_all_profiles_are_visitor_profile_instances(
        self, profiles: list[VisitorProfile]
    ) -> None:
        for p in profiles:
            assert isinstance(p, VisitorProfile)

    def test_no_none_fields_on_any_profile(self, profiles: list[VisitorProfile]) -> None:
        """Every field on every profile must be populated (not None)."""
        import dataclasses

        field_names = [f.name for f in dataclasses.fields(VisitorProfile)]
        for p in profiles:
            for field in field_names:
                value = getattr(p, field)
                assert value is not None, (
                    f"visitor_id={p.visitor_id!r}: field {field!r} is None"
                )

    def test_segment_distribution_respects_pct_weights(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """Each segment's share should be within RECOVERY of its configured pct."""
        n = len(profiles)
        for seg_name, cfg in SEGMENTS.items():
            count = sum(1 for p in profiles if p.segment == seg_name)
            observed_pct = count / n
            assert abs(observed_pct - cfg["pct"]) < RECOVERY, (
                f"segment '{seg_name}': observed={observed_pct:.3f}, "
                f"expected={cfg['pct']:.3f}, tol={RECOVERY}"
            )

    def test_device_distribution_is_realistic(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """desktop, mobile, and tablet must all be present; desktop must be dominant."""
        devices = [p.device for p in profiles]
        unique_devices = set(devices)
        assert "desktop" in unique_devices, "desktop must be present"
        assert "mobile" in unique_devices, "mobile must be present"
        assert "tablet" in unique_devices, "tablet must be present"

        n = len(devices)
        desktop_pct = devices.count("desktop") / n
        mobile_pct = devices.count("mobile") / n
        tablet_pct = devices.count("tablet") / n

        # Desktop should be dominant
        assert desktop_pct > mobile_pct, "desktop should be more common than mobile"
        assert desktop_pct > tablet_pct, "desktop should be more common than tablet"

    def test_variant_assignment_is_roughly_50_50(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """Variant split should be within RECOVERY of 50/50."""
        n = len(profiles)
        control_count = sum(1 for p in profiles if p.variant == "control")
        treatment_count = sum(1 for p in profiles if p.variant == "treatment")

        control_pct = control_count / n
        treatment_pct = treatment_count / n

        assert abs(control_pct - 0.5) < RECOVERY, (
            f"control: observed={control_pct:.3f}, expected=0.5"
        )
        assert abs(treatment_pct - 0.5) < RECOVERY, (
            f"treatment: observed={treatment_pct:.3f}, expected=0.5"
        )

    def test_only_valid_variant_values(self, profiles: list[VisitorProfile]) -> None:
        """Variant must be either 'control' or 'treatment' for every profile."""
        valid_variants = {"control", "treatment"}
        for p in profiles:
            assert p.variant in valid_variants, (
                f"visitor_id={p.visitor_id!r}: invalid variant {p.variant!r}"
            )

    def test_only_valid_segment_values(self, profiles: list[VisitorProfile]) -> None:
        """Segment must be one of the configured segment names."""
        valid_segments = set(SEGMENTS.keys())
        for p in profiles:
            assert p.segment in valid_segments, (
                f"visitor_id={p.visitor_id!r}: invalid segment {p.segment!r}"
            )

    def test_only_valid_device_values(self, profiles: list[VisitorProfile]) -> None:
        """Device must be one of desktop, mobile, or tablet."""
        valid_devices = {"desktop", "mobile", "tablet"}
        for p in profiles:
            assert p.device in valid_devices, (
                f"visitor_id={p.visitor_id!r}: invalid device {p.device!r}"
            )


# ---------------------------------------------------------------------------
# Task 4.2: Profile parameterization tests
# ---------------------------------------------------------------------------


class TestProfileParameterization:
    """Tests that segment-specific parameters are applied correctly to profiles."""

    @pytest.fixture(scope="class")
    def profiles(self) -> list[VisitorProfile]:
        gen = ProfileGenerator(seed=42)
        return gen.generate(
            n_visitors=N_VISITORS,
            segments=SEGMENTS,
            experiment_id="test-exp",
        )

    def test_purchase_propensity_matches_base_conv_per_segment(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """purchase_propensity must equal base_conv from the segment config."""
        for p in profiles:
            expected = SEGMENTS[p.segment]["base_conv"]
            assert abs(p.purchase_propensity - expected) < 1e-10, (
                f"visitor_id={p.visitor_id!r}, segment={p.segment!r}: "
                f"purchase_propensity={p.purchase_propensity}, expected={expected}"
            )

    def test_aov_mu_matches_config_per_segment(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """aov_mu must equal the segment config's aov_mu."""
        for p in profiles:
            expected = SEGMENTS[p.segment]["aov_mu"]
            assert abs(p.aov_mu - expected) < 1e-10, (
                f"visitor_id={p.visitor_id!r}, segment={p.segment!r}: "
                f"aov_mu={p.aov_mu}, expected={expected}"
            )

    def test_aov_sigma_matches_config_per_segment(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """aov_sigma must equal the segment config's aov_sigma."""
        for p in profiles:
            expected = SEGMENTS[p.segment]["aov_sigma"]
            assert abs(p.aov_sigma - expected) < 1e-10, (
                f"visitor_id={p.visitor_id!r}, segment={p.segment!r}: "
                f"aov_sigma={p.aov_sigma}, expected={expected}"
            )

    def test_treatment_effect_matches_config_per_segment(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """treatment_effect must equal the segment config's treatment_effect."""
        for p in profiles:
            expected = SEGMENTS[p.segment]["treatment_effect"]
            assert abs(p.treatment_effect - expected) < 1e-10, (
                f"visitor_id={p.visitor_id!r}, segment={p.segment!r}: "
                f"treatment_effect={p.treatment_effect}, expected={expected}"
            )

    def test_profiles_in_same_segment_share_purchase_propensity(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """All profiles in the same segment must have the same purchase_propensity."""
        for seg_name in SEGMENTS:
            seg_profiles = [p for p in profiles if p.segment == seg_name]
            if not seg_profiles:
                continue
            first_val = seg_profiles[0].purchase_propensity
            for p in seg_profiles[1:]:
                assert p.purchase_propensity == first_val, (
                    f"segment={seg_name!r}: inconsistent purchase_propensity "
                    f"{p.purchase_propensity} vs {first_val}"
                )

    def test_profiles_in_same_segment_share_aov_mu(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """All profiles in the same segment must have the same aov_mu."""
        for seg_name in SEGMENTS:
            seg_profiles = [p for p in profiles if p.segment == seg_name]
            if not seg_profiles:
                continue
            first_val = seg_profiles[0].aov_mu
            for p in seg_profiles[1:]:
                assert p.aov_mu == first_val, (
                    f"segment={seg_name!r}: inconsistent aov_mu "
                    f"{p.aov_mu} vs {first_val}"
                )

    def test_profiles_in_same_segment_share_aov_sigma(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """All profiles in the same segment must have the same aov_sigma."""
        for seg_name in SEGMENTS:
            seg_profiles = [p for p in profiles if p.segment == seg_name]
            if not seg_profiles:
                continue
            first_val = seg_profiles[0].aov_sigma
            for p in seg_profiles[1:]:
                assert p.aov_sigma == first_val, (
                    f"segment={seg_name!r}: inconsistent aov_sigma "
                    f"{p.aov_sigma} vs {first_val}"
                )

    def test_profiles_in_same_segment_share_treatment_effect(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """All profiles in the same segment must have the same treatment_effect."""
        for seg_name in SEGMENTS:
            seg_profiles = [p for p in profiles if p.segment == seg_name]
            if not seg_profiles:
                continue
            first_val = seg_profiles[0].treatment_effect
            for p in seg_profiles[1:]:
                assert p.treatment_effect == first_val, (
                    f"segment={seg_name!r}: inconsistent treatment_effect "
                    f"{p.treatment_effect} vs {first_val}"
                )

    def test_metadata_browser_is_string(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """browser field must be a non-empty string."""
        for p in profiles:
            assert isinstance(p.browser, str), (
                f"visitor_id={p.visitor_id!r}: browser is {type(p.browser).__name__}"
            )
            assert len(p.browser) > 0, (
                f"visitor_id={p.visitor_id!r}: browser is empty string"
            )

    def test_metadata_os_is_string(self, profiles: list[VisitorProfile]) -> None:
        """os field must be a non-empty string."""
        for p in profiles:
            assert isinstance(p.os, str), (
                f"visitor_id={p.visitor_id!r}: os is {type(p.os).__name__}"
            )
            assert len(p.os) > 0, (
                f"visitor_id={p.visitor_id!r}: os is empty string"
            )

    def test_metadata_language_is_string(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """language field must be a non-empty string."""
        for p in profiles:
            assert isinstance(p.language, str), (
                f"visitor_id={p.visitor_id!r}: language is {type(p.language).__name__}"
            )
            assert len(p.language) > 0, (
                f"visitor_id={p.visitor_id!r}: language is empty string"
            )

    def test_metadata_country_is_string(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """country field must be a non-empty string."""
        for p in profiles:
            assert isinstance(p.country, str), (
                f"visitor_id={p.visitor_id!r}: country is {type(p.country).__name__}"
            )
            assert len(p.country) > 0, (
                f"visitor_id={p.visitor_id!r}: country is empty string"
            )

    def test_metadata_region_is_string(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """region field must be a non-empty string."""
        for p in profiles:
            assert isinstance(p.region, str), (
                f"visitor_id={p.visitor_id!r}: region is {type(p.region).__name__}"
            )

    def test_metadata_city_is_string(self, profiles: list[VisitorProfile]) -> None:
        """city field must be a non-empty string."""
        for p in profiles:
            assert isinstance(p.city, str), (
                f"visitor_id={p.visitor_id!r}: city is {type(p.city).__name__}"
            )
            assert len(p.city) > 0, (
                f"visitor_id={p.visitor_id!r}: city is empty string"
            )

    def test_screen_resolution_format_is_valid(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """screen must be in 'WxH' format with positive integers."""
        import re

        pattern = re.compile(r"^\d+x\d+$")
        for p in profiles:
            assert pattern.match(p.screen), (
                f"visitor_id={p.visitor_id!r}: screen {p.screen!r} does not match WxH format"
            )

    def test_session_propensity_matches_config_per_segment(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """session_propensity must equal the segment config's session_propensity."""
        for p in profiles:
            expected = SEGMENTS[p.segment]["session_propensity"]
            assert abs(p.session_propensity - expected) < 1e-10, (
                f"visitor_id={p.visitor_id!r}, segment={p.segment!r}: "
                f"session_propensity={p.session_propensity}, expected={expected}"
            )

    def test_browse_depth_matches_config_per_segment(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """browse_depth must equal the segment config's browse_depth."""
        for p in profiles:
            expected = SEGMENTS[p.segment]["browse_depth"]
            assert abs(p.browse_depth - expected) < 1e-10, (
                f"visitor_id={p.visitor_id!r}, segment={p.segment!r}: "
                f"browse_depth={p.browse_depth}, expected={expected}"
            )

    def test_visitor_id_contains_experiment_id(
        self, profiles: list[VisitorProfile]
    ) -> None:
        """visitor_id must contain the experiment_id prefix."""
        for p in profiles:
            assert p.visitor_id.startswith("test-exp-"), (
                f"visitor_id={p.visitor_id!r} does not start with 'test-exp-'"
            )


# ---------------------------------------------------------------------------
# Geo bundle pool tests
# ---------------------------------------------------------------------------


class TestGeoBundlePool:
    """Tests for static geo bundle pool: variety, coherence, performance, schema fit."""

    def test_geo_variety_with_large_population(self) -> None:
        """At least 10 unique countries and 10 unique regions when N >= 1000."""
        gen = ProfileGenerator(seed=99)
        profiles = gen.generate(n_visitors=1000, segments=SEGMENTS, experiment_id="variety")
        countries = {p.country for p in profiles}
        regions = {p.region for p in profiles}
        assert len(countries) >= 10
        assert len(regions) >= 10

    def test_geo_fields_are_coherent(self) -> None:
        """Each profile's (language, country, region, city) must be a known bundle."""
        from pytyche.simulation.profiles import _GEO_BUNDLES

        gen = ProfileGenerator(seed=42)
        profiles = gen.generate(n_visitors=100, segments=SEGMENTS, experiment_id="coherent")
        bundle_set = set(_GEO_BUNDLES)
        for p in profiles:
            assert (p.language, p.country, p.region, p.city) in bundle_set

    def test_profile_generation_performance(self) -> None:
        """10,000 profiles in under 0.5 seconds (regression guard)."""
        import time

        gen = ProfileGenerator(seed=42)
        start = time.perf_counter()
        gen.generate(n_visitors=10_000, segments=SEGMENTS, experiment_id="perf")
        elapsed = time.perf_counter() - start
        assert elapsed < 0.5, f"generation took {elapsed:.2f}s, expected < 0.5s"

    def test_umami_field_length_constraints(self) -> None:
        """region <= 20 chars, city <= 50 chars (Umami varchar limits)."""
        gen = ProfileGenerator(seed=42)
        profiles = gen.generate(n_visitors=500, segments=SEGMENTS, experiment_id="lengths")
        for p in profiles:
            assert len(p.region) <= 20, f"region too long: {p.region!r} ({len(p.region)})"
            assert len(p.city) <= 50, f"city too long: {p.city!r} ({len(p.city)})"
