"""
Visitor profiles for simulation.

Defines visitor archetypes (demographic and behavioral attributes) used
to parameterize behavior models during scenario runs.
"""

from __future__ import annotations

import dataclasses

import numpy as np


# Coherent (language, country, region, city) bundles — realistic e-commerce traffic mix.
# Weights approximate real-world storefront traffic via repetition; exact values don't
# matter, only that the distribution looks plausible in integration data.
_GEO_BUNDLES: list[tuple[str, str, str, str]] = [
    # US (~28% of pool)
    ("en_US", "US", "California", "Los Angeles"),
    ("en_US", "US", "California", "San Francisco"),
    ("en_US", "US", "New York", "New York"),
    ("en_US", "US", "Texas", "Houston"),
    ("en_US", "US", "Texas", "Austin"),
    ("en_US", "US", "Illinois", "Chicago"),
    ("en_US", "US", "Florida", "Miami"),
    ("en_US", "US", "Washington", "Seattle"),
    # UK
    ("en_GB", "GB", "England", "London"),
    ("en_GB", "GB", "England", "Manchester"),
    # DE
    ("de_DE", "DE", "Bavaria", "Munich"),
    ("de_DE", "DE", "Berlin", "Berlin"),
    # FR
    ("fr_FR", "FR", "Ile-de-France", "Paris"),
    ("fr_FR", "FR", "Auvergne-RA", "Lyon"),
    # JP
    ("ja_JP", "JP", "Tokyo", "Tokyo"),
    ("ja_JP", "JP", "Osaka", "Osaka"),
    # AU
    ("en_AU", "AU", "New South Wales", "Sydney"),
    ("en_AU", "AU", "Victoria", "Melbourne"),
    # CA
    ("en_CA", "CA", "Ontario", "Toronto"),
    ("fr_CA", "CA", "Quebec", "Montreal"),
    # BR
    ("pt_BR", "BR", "Sao Paulo", "Sao Paulo"),
    ("pt_BR", "BR", "Rio de Janeiro", "Rio de Janeiro"),
    # IN
    ("en_IN", "IN", "Maharashtra", "Mumbai"),
    ("en_IN", "IN", "Karnataka", "Bangalore"),
    # NL, ES, IT, KR, SE
    ("nl_NL", "NL", "North Holland", "Amsterdam"),
    ("es_ES", "ES", "Madrid", "Madrid"),
    ("it_IT", "IT", "Lazio", "Rome"),
    ("ko_KR", "KR", "Seoul", "Seoul"),
    ("sv_SE", "SE", "Stockholm", "Stockholm"),
]

_DEVICE_CHOICES = ["desktop", "mobile", "tablet"]
_DEVICE_WEIGHTS = [0.55, 0.35, 0.10]

_SCREEN_BY_DEVICE = {
    "desktop": "1920x1080",
    "mobile": "390x844",
    "tablet": "1024x768",
}

# Short browser and OS names compatible with the Umami schema column constraints
# (browser varchar(20), os varchar(20)).  Umami stores parsed UA components,
# not full user-agent strings.
_BROWSER_CHOICES = ["chrome", "firefox", "safari", "edge", "opera"]
_BROWSER_WEIGHTS = [0.65, 0.15, 0.12, 0.06, 0.02]

_OS_CHOICES = ["Windows 10", "Mac OS", "Linux", "iOS", "Android"]
_OS_WEIGHTS = [0.45, 0.25, 0.15, 0.10, 0.05]


@dataclasses.dataclass
class VisitorProfile:
    visitor_id: str
    segment: str                # "new", "returning", "lapsed"
    variant: str                # "control", "treatment"
    device: str                 # "desktop", "mobile", "tablet"
    browser: str                # e.g. "chrome", "safari"
    os: str                     # e.g. "Windows 10", "Mac OS"
    language: str               # locale code, e.g. "en_US"
    country: str                # ISO country code, e.g. "US"
    region: str                 # e.g. "California"
    city: str                   # e.g. "Los Angeles"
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

        seg_names = list(segments.keys())
        pcts = np.array([segments[s]["pct"] for s in seg_names], dtype=float)
        pcts = pcts / pcts.sum()

        assigned_segments = rng.choice(seg_names, size=n_visitors, p=pcts)

        variant_choices = ["control", "treatment"]
        assigned_variants = rng.choice(variant_choices, size=n_visitors, p=[0.5, 0.5])

        device_arr = np.array(_DEVICE_CHOICES)
        device_weights = np.array(_DEVICE_WEIGHTS, dtype=float)
        assigned_devices = rng.choice(device_arr, size=n_visitors, p=device_weights)

        browser_arr = np.array(_BROWSER_CHOICES)
        browser_weights = np.array(_BROWSER_WEIGHTS, dtype=float)
        assigned_browsers = rng.choice(browser_arr, size=n_visitors, p=browser_weights)

        os_arr = np.array(_OS_CHOICES)
        os_weights = np.array(_OS_WEIGHTS, dtype=float)
        assigned_os = rng.choice(os_arr, size=n_visitors, p=os_weights)

        _geo_indices = rng.choice(len(_GEO_BUNDLES), size=n_visitors)

        profiles: list[VisitorProfile] = []
        for i in range(n_visitors):
            seg_name = assigned_segments[i]
            cfg = segments[seg_name]
            # Cast to Python str: rng.choice returns np.str_, which psycopg2
            # cannot bind to Postgres varchar columns.
            device = str(assigned_devices[i])

            _lang, _country, _region, _city = _GEO_BUNDLES[_geo_indices[i]]

            profile = VisitorProfile(
                visitor_id=f"{experiment_id}-v{i}",
                segment=seg_name,
                variant=assigned_variants[i],
                device=device,
                browser=str(assigned_browsers[i]),
                os=str(assigned_os[i]),
                language=_lang,
                country=_country,
                region=_region,
                city=_city,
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
