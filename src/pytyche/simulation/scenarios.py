"""
Scenario orchestrator for simulation (Layer 4).

Coordinates full simulation runs: generates populations of visitors,
drives them through behavior models, and writes output to the database.
Depends on Layer 3 (behavior).
"""

from __future__ import annotations

import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sqlalchemy as sa

from pytyche.data import load_experiment
from pytyche.simulation.behavior import generate_visitor_sessions
from pytyche.simulation.events import (
    DatabaseWriter,
    DataFrameWriter,
    SessionWriter,
    SIM_WEBSITE_ID,
    cleanup_simulation_data,
)
from pytyche.simulation.profiles import ProfileGenerator


# ---------------------------------------------------------------------------
# YAML config reader (Task 11.2)
# ---------------------------------------------------------------------------


def _load_experiment_config(yaml_path: str) -> dict[str, Any]:
    """Parse a storefront ExperimentConfig YAML file.

    Extracts: experiment_id, variants (name -> weight), surface, allocation,
    targeting (preserved if present).

    Returns a dict with keys:
        experiment_id: str
        surface: str | None
        variant_weights: dict[str, int | float]
        allocation_pct: int
        targeting: dict | None
    """
    import yaml  # pyyaml, available as transitive dep

    path = Path(yaml_path)
    with path.open() as f:
        raw = yaml.safe_load(f)

    experiment_id: str = raw["id"]
    surface: str | None = raw.get("surface")
    allocation_pct: int = raw.get("allocation", {}).get("percentage", 100)
    targeting: dict | None = raw.get("targeting")

    variants_raw: dict[str, dict] = raw["variants"]
    variant_weights: dict[str, int | float] = {
        name: cfg["weight"] for name, cfg in variants_raw.items()
    }

    return {
        "experiment_id": experiment_id,
        "surface": surface,
        "variant_weights": variant_weights,
        "allocation_pct": allocation_pct,
        "targeting": targeting,
    }


# ---------------------------------------------------------------------------
# Preset segment configs
# ---------------------------------------------------------------------------

#: Realistic e-commerce segment config with small (1-3%) treatment effects.
#: Suitable for statistical power calibration studies.
#: aov_mu values are math.log(median_aov) so the LogNormal median equals the
#: target AOV: new=$55, returning=$75, lapsed=$45.
SMALL_EFFECT_ECOMMERCE: dict[str, dict] = {
    "new": {
        "pct": 0.6,
        "base_conv": 0.04,
        "treatment_effect": 0.01,
        "aov_mu": math.log(55),
        "aov_sigma": 0.5,
        "session_propensity": 1.2,
        "browse_depth": 2.0,
    },
    "returning": {
        "pct": 0.3,
        "base_conv": 0.12,
        "treatment_effect": 0.02,
        "aov_mu": math.log(75),
        "aov_sigma": 0.4,
        "session_propensity": 2.5,
        "browse_depth": 4.0,
    },
    "lapsed": {
        "pct": 0.1,
        "base_conv": 0.03,
        "treatment_effect": 0.01,
        "aov_mu": math.log(45),
        "aov_sigma": 0.6,
        "session_propensity": 0.8,
        "browse_depth": 1.5,
    },
}


# ---------------------------------------------------------------------------
# SimulationScenario (Tasks 11.1, 11.3)
# ---------------------------------------------------------------------------


class SimulationScenario:
    """Orchestrates a complete simulation run.

    Accepts either inline parameters or a reference to a storefront YAML config,
    generates visitor profiles, runs the behavior model per visitor, timestamps
    events across the simulated duration, and writes output via DataFrameWriter.

    Args:
        experiment_id: Experiment identifier (inline mode).
        surface: Surface field propagated to experiment.exposed events (inline mode).
        variant_weights: Mapping of variant name to weight (inline mode).
        experiment_config: Path to a storefront ExperimentConfig YAML file. When
            provided, experiment_id, surface, and variant_weights are read from
            the file and the corresponding inline args are ignored.
        n_visitors: Total number of simulated visitors.
        duration_days: Number of simulated days to spread visitors across.
        segments: Segment config dict (same format as ProfileGenerator.generate()).
        website_id: Umami website_id written to all rows.
        seed: RNG seed for reproducibility.
    """

    def __init__(
        self,
        *,
        n_visitors: int,
        duration_days: int,
        segments: dict[str, dict],
        experiment_id: str = "sim-exp",
        surface: str = "unknown",
        variant_weights: dict[str, int | float] | None = None,
        experiment_config: str | None = None,
        website_id: str = SIM_WEBSITE_ID,
        seed: int = 42,
        effect_scale: float = 1.0,
    ) -> None:
        self._n_visitors = n_visitors
        self._duration_days = duration_days
        self._effect_scale = effect_scale
        self._segments = {
            name: {**cfg, "treatment_effect": cfg["treatment_effect"] * effect_scale}
            for name, cfg in segments.items()
        }
        self._website_id = website_id
        self._seed = seed

        if experiment_config is not None:
            cfg = _load_experiment_config(experiment_config)
            self._experiment_id = cfg["experiment_id"]
            self._surface = cfg["surface"] or "unknown"
            self._variant_weights = cfg["variant_weights"]
        else:
            self._experiment_id = experiment_id
            self._surface = surface
            self._variant_weights = variant_weights or {"control": 1, "treatment": 1}

    def run(self, start_date: datetime | None = None) -> dict[str, list[dict]]:
        """Run the scenario and return raw table rows.

        Args:
            start_date: UTC datetime for the start of the simulated period.
                Defaults to 2024-01-01T00:00:00Z.

        Returns:
            Dict with keys "session", "website_event", "event_data" containing
            lists of row dicts ready for DataFrameWriter or DatabaseWriter.
        """
        if start_date is None:
            start_date = datetime(2024, 1, 1, tzinfo=timezone.utc)

        rng = np.random.default_rng(self._seed)

        # Step 1: Generate visitor profiles using segment config
        generator = ProfileGenerator(seed=int(rng.integers(0, 2**31)))
        profiles = generator.generate(
            n_visitors=self._n_visitors,
            segments=self._segments,
            experiment_id=self._experiment_id,
        )

        # Override variant assignment using configured variant_weights
        profiles = self._assign_variants(profiles, rng)

        # Step 2: Assign each visitor an arrival day (uniform across duration_days)
        arrival_days = rng.integers(0, self._duration_days, size=self._n_visitors)

        # Step 3: For each visitor, run behavior model and produce events
        all_session_rows: list[dict] = []
        all_event_rows: list[dict] = []
        all_event_data_rows: list[dict] = []

        for i, profile in enumerate(profiles):
            visitor_rng = np.random.default_rng(int(rng.integers(0, 2**31)))

            # Temporal: base timestamp = start_date + arrival_day (at midnight UTC)
            arrival_day = int(arrival_days[i])
            base_timestamp = start_date + timedelta(days=arrival_day)

            # Generate sessions via behavior model
            sessions = generate_visitor_sessions(profile, visitor_rng)

            # Write events for this visitor
            writer = SessionWriter(
                profile=profile,
                sessions=sessions,
                experiment_id=self._experiment_id,
                surface=self._surface,
                website_id=self._website_id,
                base_timestamp=base_timestamp,
                rng=visitor_rng,
            )
            rows = writer.write()

            all_session_rows.extend(rows["session"])
            all_event_rows.extend(rows["website_event"])
            all_event_data_rows.extend(rows["event_data"])

        return {
            "session": all_session_rows,
            "website_event": all_event_rows,
            "event_data": all_event_data_rows,
        }

    def run_dataframes(self, start_date: datetime | None = None) -> dict:
        """Run the scenario and return pandas DataFrames.

        Convenience wrapper around run() that passes output through DataFrameWriter.
        """
        rows = self.run(start_date=start_date)
        return DataFrameWriter().write(rows)

    # ---------------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------------

    def _assign_variants(
        self,
        profiles: list,
        rng: np.random.Generator,
    ) -> list:
        """Re-assign variants according to self._variant_weights.

        ProfileGenerator uses a fixed 50/50 split. This method re-assigns
        variants from the configured variant_weights so that unequal splits
        are respected.
        """
        import dataclasses

        variant_names = list(self._variant_weights.keys())
        raw_weights = np.array(
            [self._variant_weights[v] for v in variant_names], dtype=float
        )
        probs = raw_weights / raw_weights.sum()

        assigned = rng.choice(variant_names, size=len(profiles), p=probs)

        reassigned = []
        for profile, variant in zip(profiles, assigned):
            reassigned.append(dataclasses.replace(profile, variant=variant))
        return reassigned


# ---------------------------------------------------------------------------
# Pipeline orchestration helper (Task 13.2)
# ---------------------------------------------------------------------------


def run_simulation_pipeline(
    *,
    engine: sa.engine.Engine,
    write_engine: sa.engine.Engine | None = None,
    experiment_id: str = "sim-exp",
    surface: str = "unknown",
    variant_weights: dict[str, int | float] | None = None,
    experiment_config: str | None = None,
    n_visitors: int = 2000,
    duration_days: int = 14,
    segments: dict[str, dict],
    website_id: str = SIM_WEBSITE_ID,
    seed: int = 42,
    metric: str = "revenue_per_visitor",
    dbt_command: str = "dbt run --project-dir /workspace/dbt",
    cleanup_after: bool = True,
    start_date: datetime | None = None,
):
    """Run the full simulation pipeline: generate → write → dbt → load.

    Combines SimulationScenario, DatabaseWriter, dbt run, and load_experiment
    into a single convenience call for use in notebooks and integration tests.

    Steps:
        1. Clean up any existing simulation data (fresh state).
        2. Run SimulationScenario to generate events.
        3. Write events to the database via DatabaseWriter.
        4. Run dbt via subprocess to materialize analytics models.
        5. Load the resulting experiment via load_experiment().
        6. Optionally clean up simulation data after loading.

    Args:
        engine: SQLAlchemy engine connected to the analytics database (reads).
        write_engine: SQLAlchemy engine for writing simulation events directly
            to the umami database. When ``None``, falls back to ``engine``
            (useful for SQLite-based unit tests where a single DB handles both).
        experiment_id: Experiment identifier (used when experiment_config is None).
        surface: Surface field for experiment.exposed events.
        variant_weights: Mapping of variant name to weight.
        experiment_config: Path to a storefront ExperimentConfig YAML file.
        n_visitors: Total number of simulated visitors.
        duration_days: Number of simulated days.
        segments: Segment config dict for ProfileGenerator.
        website_id: Umami website_id written to all simulated rows.
        seed: RNG seed for reproducibility.
        metric: Metric name passed to load_experiment().
        dbt_command: Shell command to run dbt. Override in tests/CI.
        cleanup_after: If True, remove simulation rows after loading.
        start_date: UTC datetime for the start of the simulated period.

    Returns:
        ExperimentData loaded via load_experiment().

    Raises:
        subprocess.CalledProcessError: If dbt exits with a non-zero code.
        ValueError: If load_experiment finds no data for the experiment_id.
    """
    # When write_engine is not provided, use engine for both reads and writes.
    # This supports SQLite-based unit tests where a single DB handles everything.
    _write = write_engine if write_engine is not None else engine

    # Determine the schema from the write engine dialect.
    # SQLite has no schema support; Postgres writes go to umami.public directly
    # (schema=None because we connect to the umami DB, not through FDW).
    dialect = _write.dialect.name
    schema: str | None = None

    # Step 1: Clean up any prior simulation data so we start fresh.
    cleanup_simulation_data(_write, website_id=website_id, schema=schema)

    # Step 2: Run the scenario to generate event rows.
    scenario = SimulationScenario(
        experiment_id=experiment_id,
        surface=surface,
        variant_weights=variant_weights,
        experiment_config=experiment_config,
        n_visitors=n_visitors,
        duration_days=duration_days,
        segments=segments,
        website_id=website_id,
        seed=seed,
    )
    tables = scenario.run(start_date=start_date)

    # Step 3: Write events to the umami database.
    DatabaseWriter(engine=_write, schema=schema).write(tables)

    # Step 4: Run dbt to materialise analytics models.
    subprocess.run(dbt_command, shell=True, check=True, capture_output=True)

    # Step 5: Load the experiment data from the analytics database.
    result = load_experiment(engine=engine, experiment_id=experiment_id, metric=metric)

    # Step 6: Optionally remove simulation rows now that we have the data.
    if cleanup_after:
        cleanup_simulation_data(_write, website_id=website_id, schema=schema)

    return result
