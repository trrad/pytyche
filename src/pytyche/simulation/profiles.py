"""
Visitor profiles for simulation.

Defines visitor archetypes (demographic and behavioral attributes) used
to parameterize behavior models during scenario runs.
"""

from __future__ import annotations

import dataclasses

import faker as faker_module
import numpy as np


_DEVICE_CHOICES = ["desktop", "mobile", "tablet"]
_DEVICE_WEIGHTS = [0.55, 0.35, 0.10]

_SCREEN_BY_DEVICE = {
    "desktop": "1920x1080",
    "mobile": "390x844",
    "tablet": "1024x768",
}


@dataclasses.dataclass
class VisitorProfile:
    visitor_id: str
    segment: str                # "new", "returning", "lapsed"
    variant: str                # "control", "treatment"
    device: str                 # "desktop", "mobile", "tablet"
    browser: str                # from Faker
    os: str                     # from Faker
    language: str               # locale code from Faker
    country: str                # country code from Faker
    region: str                 # from Faker
    city: str                   # from Faker
    screen: str                 # e.g. "1920x1080"
    session_propensity: float   # expected number of sessions
    browse_depth: float         # expected products viewed per session
    purchase_propensity: float  # base conversion probability
    aov_mu: float               # log-scale AOV location
    aov_sigma: float            # log-scale AOV spread
    treatment_effect: float     # applied to this visitor's segment


class ProfileGenerator:
    """Generate visitor profiles distributed across segments according to pct weights."""

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed

    def generate(
        self,
        n_visitors: int,
        segments: dict[str, dict],
        experiment_id: str = "sim-exp",
    ) -> list[VisitorProfile]:
        """Generate N profiles distributed across segments according to pct weights."""
        rng = np.random.default_rng(self._seed)
        fake = faker_module.Faker()
        fake.seed_instance(self._seed)

        seg_names = list(segments.keys())
        pcts = np.array([segments[s]["pct"] for s in seg_names], dtype=float)
        pcts = pcts / pcts.sum()

        assigned_segments = rng.choice(seg_names, size=n_visitors, p=pcts)

        variant_choices = ["control", "treatment"]
        assigned_variants = rng.choice(variant_choices, size=n_visitors, p=[0.5, 0.5])

        device_arr = np.array(_DEVICE_CHOICES)
        device_weights = np.array(_DEVICE_WEIGHTS, dtype=float)
        assigned_devices = rng.choice(device_arr, size=n_visitors, p=device_weights)

        profiles: list[VisitorProfile] = []
        for i in range(n_visitors):
            seg_name = assigned_segments[i]
            cfg = segments[seg_name]
            device = assigned_devices[i]

            profile = VisitorProfile(
                visitor_id=f"{experiment_id}-v{i}",
                segment=seg_name,
                variant=assigned_variants[i],
                device=device,
                browser=fake.user_agent(),
                os=fake.linux_platform_token(),
                language=fake.locale(),
                country=fake.country_code(),
                region=fake.state(),
                city=fake.city(),
                screen=_SCREEN_BY_DEVICE[device],
                session_propensity=float(cfg["session_propensity"]),
                browse_depth=float(cfg["browse_depth"]),
                purchase_propensity=float(cfg["base_conv"]),
                aov_mu=float(cfg["aov_mu"]),
                aov_sigma=float(cfg["aov_sigma"]),
                treatment_effect=float(cfg["treatment_effect"]),
            )
            profiles.append(profile)

        return profiles
